"""End-to-end experiment runner (simulate -> ingest -> retrieve -> answer -> score -> stats -> write).

Includes a strict publishing guard:
- By default, outputs go to `research/out/<name>/` (gitignored).
- Writing to `/results/<name>.json` and `/results/runs/<run_id>/` requires `publish=True`.
- `publish=True` is refused if `cfg.publishable` is False (e.g. `smoke.yaml`) or if any role uses
  the `fake` LLM provider or the `HashingEmbedder`.
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from memlab.answer import answer_probe
from memlab.config import PROBE_TYPES, ExperimentConfig
from memlab.llm.base import LLM, UsageTracker
from memlab.llm.providers import any_role_is_fake, get_llm
from memlab.memory import (
    ConsolidatedGraphMemory,
    EpisodicRAGMemory,
    FullHistoryMemory,
    MemorySystem,
    NoMemory,
)
from memlab.probes import generate_probes
from memlab.retrieval.dense import Embedder, HashingEmbedder, SentenceTransformerEmbedder
from memlab.schemas import ExcludedProbe, Persona, Probe, Session, Timeline
from memlab.scoring import (
    JudgeDecision,
    ScoreRecord,
    deterministic_match,
    judge_answer,
    write_judge_sample_csv,
)
from memlab.sim.session_writer import write_session
from memlab.sim.timeline import generate_ground_truth
from memlab.stats import compute_metrics, compute_significance


class PublishError(RuntimeError):
    pass


def _git_commit(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "uncommitted"


def _write_jsonl(path: Path, items: list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            row = item.model_dump(by_alias=True) if hasattr(item, "model_dump") else item
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def simulate_or_load_persona(
    *,
    seed: int,
    persona_index: int,
    cfg: ExperimentConfig,
    sim_llm: LLM,
    data_dir: Path,
) -> tuple[Persona, Timeline, list[Session]]:
    persona, timeline = generate_ground_truth(seed, persona_index, cfg.sim)
    seed_dir = data_dir / f"seed_{seed}" / persona.persona_id
    persona_path = seed_dir / "persona.json"
    timeline_path = seed_dir / "timeline.json"
    sessions_path = seed_dir / "sessions.jsonl"

    if persona_path.exists() and timeline_path.exists():
        loaded_p = Persona.model_validate_json(persona_path.read_text(encoding="utf-8"))
        loaded_tl = Timeline.model_validate_json(timeline_path.read_text(encoding="utf-8"))
        if loaded_p.model_dump() == persona.model_dump():
            existing_sessions = [Session.model_validate(d) for d in _read_jsonl(sessions_path)]
            if len(existing_sessions) == len(timeline.sessions):
                return loaded_p, loaded_tl, existing_sessions
        else:
            existing_sessions = []
    else:
        existing_sessions = []

    seed_dir.mkdir(parents=True, exist_ok=True)
    persona_path.write_text(json.dumps(persona.model_dump(), indent=2), encoding="utf-8")
    timeline_path.write_text(json.dumps(timeline.model_dump(), indent=2), encoding="utf-8")

    sessions: list[Session] = list(existing_sessions)
    start_idx = len(sessions) + 1
    for idx in range(start_idx, len(timeline.sessions) + 1):
        tl_s = timeline.sessions[idx - 1]
        print(
            f"  [sim] {persona.persona_id} session {idx}/{len(timeline.sessions)} "
            f"({len(tl_s.events)} events) via {sim_llm.provider}/{sim_llm.model}...",
            flush=True,
        )
        s_out = write_session(sim_llm, persona, tl_s, cfg.sim)
        n_ok = sum(1 for v in s_out.realization.values() if v)
        print(
            f"        -> done in {s_out.generation.attempts} attempt(s), realized {n_ok}/{len(s_out.realization)} events",
            flush=True,
        )
        sessions.append(s_out)
        _write_jsonl(sessions_path, sessions)
    return persona, timeline, sessions


def _build_memory_system(
    name: str,
    cfg: ExperimentConfig,
    *,
    embedder: Embedder | None,
    extractor_llm: LLM,
) -> MemorySystem:
    if name == "none":
        return NoMemory()
    if name == "full_history":
        return FullHistoryMemory(budget_tokens=cfg.memory.budget_tokens)
    if name == "episodic_rag":
        if embedder is None:
            raise RuntimeError("episodic_rag requires an embedder instance")
        return EpisodicRAGMemory(cfg.memory, embedder=embedder)
    if name == "consolidated_graph":
        return ConsolidatedGraphMemory(cfg.memory, extractor_llm=extractor_llm)
    raise ValueError(f"unknown system {name}")


def build_embedder(cfg: ExperimentConfig, cache_dir: Path, *, allow_hashing_for_fake: bool) -> Embedder:
    if allow_hashing_for_fake and any_role_is_fake():
        return HashingEmbedder()
    return SentenceTransformerEmbedder(cfg.memory.embedding_model, cache_dir=cache_dir / "embeddings")


def run_experiment(
    cfg: ExperimentConfig,
    *,
    repo_root: Path,
    publish: bool = False,
    embedder: Embedder | None = None,
) -> tuple[dict[str, Any], Path]:
    if publish:
        if not cfg.publishable:
            raise PublishError(f"config {cfg.name!r} has publishable=false; refuse to write to /results")
        if any_role_is_fake():
            raise PublishError("cannot --publish when any LLM role uses provider='fake'")

    research_dir = repo_root / "research"
    cache_dir = research_dir / ".cache" / "llm"
    data_dir = research_dir / "data" / "generated" / cfg.name

    tracker = UsageTracker()
    sim_llm = get_llm("SIM", cache_dir, tracker)
    answer_llm = get_llm("ANSWER", cache_dir, tracker)
    extract_llm = get_llm("EXTRACT", cache_dir, tracker)
    judge_llm = get_llm("JUDGE", cache_dir, tracker)

    if "episodic_rag" in cfg.systems and embedder is None:
        print(
            f"[init] Initializing low-memory streaming embedder ({cfg.memory.embedding_model})...",
            flush=True,
        )
        embedder = build_embedder(cfg, cache_dir, allow_hashing_for_fake=not publish)
    if publish and embedder is not None and embedder.name == HashingEmbedder.name:
        raise PublishError("cannot --publish with test-only HashingEmbedder")

    now = datetime.now(UTC)
    run_id = f"{cfg.name}_{now.strftime('%Y%m%dT%H%M%SZ')}"
    checkpoints = cfg.probes.resolved(cfg.sim.n_sessions)

    all_probes: list[Probe] = []
    all_excluded: list[ExcludedProbe] = []
    all_answers: list[dict[str, Any]] = []
    all_scores: list[ScoreRecord] = []
    all_judge: list[JudgeDecision] = []

    for seed in cfg.seeds:
        for p_idx in range(cfg.sim.n_personas):
            print(
                f"[run] seed={seed} persona={p_idx + 1}/{cfg.sim.n_personas}: simulating/loading {cfg.sim.n_sessions} sessions...",
                flush=True,
            )
            persona, timeline, sessions = simulate_or_load_persona(
                seed=seed,
                persona_index=p_idx,
                cfg=cfg,
                sim_llm=sim_llm,
                data_dir=data_dir,
            )
            probes, excluded = generate_probes(persona, timeline, sessions, checkpoints=checkpoints)
            all_probes.extend(probes)
            all_excluded.extend(excluded)

            probes_by_cp: dict[int, list[Probe]] = {}
            for pr in probes:
                probes_by_cp.setdefault(pr.asked_after_session, []).append(pr)

            for sys_name in cfg.systems:
                print(
                    f"  [eval] {persona.persona_id} | system={sys_name} ({len(probes)} probes)...",
                    flush=True,
                )
                mem = _build_memory_system(
                    sys_name,
                    cfg,
                    embedder=embedder,
                    extractor_llm=extract_llm,
                )
                for s in sessions:
                    mem.ingest_session(s)
                    cp_probes = probes_by_cp.get(s.index, [])
                    for pr in cp_probes:
                        ctx = mem.retrieve(pr.question)
                        ans = answer_probe(answer_llm, pr, ctx, cfg.answer)
                        all_answers.append(
                            {
                                "run_id": run_id,
                                "seed": seed,
                                "persona_id": persona.persona_id,
                                "probe_id": pr.probe_id,
                                "probe_type": pr.type,
                                "asked_after_session": pr.asked_after_session,
                                "system": sys_name,
                                "question": pr.question,
                                "answer": ans,
                                "memory_tokens": ctx.tokens,
                                "trace": ctx.trace,
                            }
                        )

                        m_res = deterministic_match(pr, ans)
                        if m_res.outcome in ("CORRECT", "INCORRECT"):
                            all_scores.append(
                                ScoreRecord(
                                    run_id=run_id,
                                    seed=seed,
                                    persona_id=persona.persona_id,
                                    probe_id=pr.probe_id,
                                    probe_type=pr.type,
                                    system=sys_name,
                                    question=pr.question,
                                    answer=ans,
                                    match=m_res.outcome,
                                    match_reason=m_res.reason,
                                    final=m_res.outcome,
                                    decided_by="deterministic",
                                    judge_id=None,
                                )
                            )
                        else:
                            jid = f"j_{len(all_judge) + 1:04d}"
                            j_dec = judge_answer(
                                judge_llm,
                                judge_id=jid,
                                run_id=run_id,
                                probe=pr,
                                system=sys_name,
                                answer=ans,
                                cfg=cfg.scoring,
                            )
                            all_judge.append(j_dec)
                            all_scores.append(
                                ScoreRecord(
                                    run_id=run_id,
                                    seed=seed,
                                    persona_id=persona.persona_id,
                                    probe_id=pr.probe_id,
                                    probe_type=pr.type,
                                    system=sys_name,
                                    question=pr.question,
                                    answer=ans,
                                    match="UNDECIDED",
                                    match_reason=m_res.reason,
                                    final=j_dec.verdict,
                                    decided_by="judge",
                                    judge_id=jid,
                                )
                            )

            active_seeds = sorted({s.seed for s in all_scores}) or [seed]
            metrics = compute_metrics(all_scores, systems=cfg.systems, seeds=active_seeds)
            significance = compute_significance(all_scores, systems=cfg.systems)

            n_probes_by_type = {t: sum(1 for p in all_probes if p.type == t) for t in PROBE_TYPES}
            n_probes_by_type["all"] = len(all_probes)

            excl_reasons: dict[str, int] = {}
            for ex in all_excluded:
                bucket = ex.reason.split(":")[0]
                excl_reasons[bucket] = excl_reasons.get(bucket, 0) + 1

            n_total_scores = len(all_scores)
            n_det = sum(1 for s in all_scores if s.decided_by == "deterministic")
            n_jdg = sum(1 for s in all_scores if s.decided_by == "judge")

            summary = {
                "schema_version": 1,
                "experiment": cfg.name,
                "run_id": run_id,
                "created_at": now.isoformat().replace("+00:00", "Z"),
                "git_commit": _git_commit(repo_root),
                "config": cfg.model_dump(),
                "models": {
                    "simulator": f"{sim_llm.provider}/{sim_llm.model}",
                    "answerer": f"{answer_llm.provider}/{answer_llm.model}",
                    "extractor": f"{extract_llm.provider}/{extract_llm.model}",
                    "judge": f"{judge_llm.provider}/{judge_llm.model}",
                    "embedding": embedder.name if embedder is not None else "none",
                },
                "seeds": active_seeds,
                "n_personas_per_seed": cfg.sim.n_personas,
                "n_sessions": cfg.sim.n_sessions,
                "memory_budget_tokens": cfg.memory.budget_tokens,
                "systems": cfg.systems,
                "probe_types": list(PROBE_TYPES),
                "n_probes": n_probes_by_type,
                "excluded_probes": {
                    "count": len(all_excluded),
                    "reasons": excl_reasons,
                },
                "metrics": metrics,
                "significance": significance,
                "scoring": {
                    "total_evaluations": n_total_scores,
                    "deterministic_count": n_det,
                    "judge_count": n_jdg,
                    "deterministic_share": round(n_det / n_total_scores, 4) if n_total_scores else 1.0,
                    "judge_share": round(n_jdg / n_total_scores, 4) if n_total_scores else 0.0,
                    "judge_sample_size": min(cfg.scoring.judge_sample_size, len(all_judge)),
                    "judge_agreement": None,
                },
                "usage": tracker.as_dict(),
            }

            if publish:
                base_out = repo_root / "results"
                summary_path = base_out / f"{cfg.name}.json"
                run_dir = base_out / "runs" / run_id
            else:
                base_out = research_dir / "out" / cfg.name
                summary_path = base_out / f"{cfg.name}.json"
                run_dir = base_out / "runs" / run_id

            run_dir.mkdir(parents=True, exist_ok=True)
            summary_path.parent.mkdir(parents=True, exist_ok=True)

            (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.model_dump(), sort_keys=False), encoding="utf-8")
            _write_jsonl(run_dir / "probes.jsonl", all_probes)
            _write_jsonl(run_dir / "excluded_probes.jsonl", all_excluded)
            _write_jsonl(run_dir / "answers.jsonl", all_answers)
            _write_jsonl(run_dir / "scores.jsonl", all_scores)
            _write_jsonl(run_dir / "judge_decisions.jsonl", all_judge)
            write_judge_sample_csv(
                all_judge,
                run_dir / "judge_sample_50.csv",
                sample_size=cfg.scoring.judge_sample_size,
                seed=cfg.scoring.judge_sample_seed,
            )
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary, summary_path
