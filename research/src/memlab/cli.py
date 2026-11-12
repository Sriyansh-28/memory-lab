"""Command-line interface for `memlab`:

memlab simulate --config configs/smoke.yaml
memlab run --config configs/smoke.yaml [--publish]
memlab sample-judgments --decisions <path> --out <csv>
memlab agreement --csv <labelled_csv> --summary <results_json>
memlab report --summary <results_json>
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import typer

from memlab.config import load_config
from memlab.llm.base import UsageTracker
from memlab.llm.providers import get_llm
from memlab.run import run_experiment, simulate_or_load_persona
from memlab.scoring import JudgeDecision, compute_agreement_from_csv, write_judge_sample_csv

app = typer.Typer(add_completion=False, help="memory-lab research harness CLI")


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _load_dotenv_if_present(repo_root: Path) -> None:
    for candidate in (repo_root / ".env", repo_root / "research" / ".env"):
        if not candidate.exists():
            continue
        for raw_line in candidate.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip().lstrip("\ufeff")
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            key = k.strip().lstrip("\ufeff")
            val = v.strip().strip('"').strip("'").strip("<").strip(">")
            if key and val:
                os.environ[key] = val


@app.command("simulate")
def cmd_simulate(
    config: Path = typer.Option(..., "--config", "-c", exists=True, help="Path to YAML config"),
    repo_root: Path | None = typer.Option(None, "--repo-root", help="Repository root directory"),
) -> None:
    """Generate personas, timelines, and simulated conversation sessions."""
    root = repo_root or _default_repo_root()
    _load_dotenv_if_present(root)
    cfg = load_config(config)
    cache_dir = root / "research" / ".cache" / "llm"
    data_dir = root / "research" / "data" / "generated" / cfg.name
    tracker = UsageTracker()
    sim_llm = get_llm("SIM", cache_dir, tracker)

    total_sessions = 0
    for seed in cfg.seeds:
        for p_idx in range(cfg.sim.n_personas):
            _, _, sessions = simulate_or_load_persona(
                seed=seed,
                persona_index=p_idx,
                cfg=cfg,
                sim_llm=sim_llm,
                data_dir=data_dir,
            )
            total_sessions += len(sessions)
    typer.echo(
        f"Simulated {len(cfg.seeds)} seed(s) x {cfg.sim.n_personas} persona(s) "
        f"({total_sessions} sessions) -> {data_dir}"
    )


@app.command("run")
def cmd_run(
    config: Path = typer.Option(..., "--config", "-c", exists=True, help="Path to YAML config"),
    publish: bool = typer.Option(False, "--publish", help="Write summary to /results/<name>.json"),
    repo_root: Path | None = typer.Option(None, "--repo-root", help="Repository root directory"),
) -> None:
    """Run the full harness (simulate -> ingest -> retrieve -> answer -> score -> stats)."""
    root = repo_root or _default_repo_root()
    _load_dotenv_if_present(root)
    cfg = load_config(config)
    summary, out_path = run_experiment(cfg, repo_root=root, publish=publish)
    typer.echo(f"Wrote summary ({summary['experiment']}, run_id={summary['run_id']}) -> {out_path}")
    for m in summary["metrics"]:
        if m["probe_type"] == "all":
            typer.echo(
                f"  {m['system']:20s} overall: mean={m['mean']:.4f} std={m['std']:.4f} (n_probes={m['n_probes']})"
            )


@app.command("sample-judgments")
def cmd_sample_judgments(
    decisions: Path = typer.Option(..., "--decisions", exists=True, help="Path to judge_decisions.jsonl"),
    out: Path = typer.Option(..., "--out", help="Output CSV path"),
    sample_size: int = typer.Option(50, "--n", help="Sample size"),
    seed: int = typer.Option(12345, "--seed", help="Random seed"),
) -> None:
    """Sample up to N judge decisions from judge_decisions.jsonl into a CSV for manual labeling."""
    rows = [
        JudgeDecision.model_validate_json(line)
        for line in decisions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    n = write_judge_sample_csv(rows, out, sample_size=sample_size, seed=seed)
    typer.echo(f"Wrote {n} judge decision(s) to {out}")


@app.command("agreement")
def cmd_agreement(
    csv_path: Path = typer.Option(..., "--csv", exists=True, help="Hand-labeled judge_sample_50.csv"),
    summary_path: Path | None = typer.Option(
        None, "--summary", help="Optional results/*.json summary file to update in-place"
    ),
) -> None:
    """Compute human-vs-LLM-judge percent agreement and Cohen's kappa from a labeled CSV."""
    res = compute_agreement_from_csv(csv_path)
    typer.echo(
        f"n={res['n']} | percent_agreement={res['percent_agreement']:.4f} | cohens_kappa={res['cohens_kappa']:.4f}"
    )
    if summary_path is not None:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        data.setdefault("scoring", {})["judge_agreement"] = res
        summary_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        typer.echo(f"Updated judge_agreement in {summary_path}")


@app.command("report")
def cmd_report(
    summary_path: Path = typer.Option(..., "--summary", "-s", exists=True, help="Path to summary JSON"),
) -> None:
    """Print a markdown summary table of metrics and paired Wilcoxon tests from a summary JSON."""
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    typer.echo(f"# Experiment `{data['experiment']}` (`{data['run_id']}`)")
    typer.echo(
        f"- Seeds: `{data['seeds']}` | Personas/seed: `{data['n_personas_per_seed']}` | "
        f"Sessions/persona: `{data['n_sessions']}` | Budget: `{data['memory_budget_tokens']}` tokens\n"
    )
    typer.echo("| System | Probe Type | Mean | Std | N Seeds | N Probes |")
    typer.echo("|---|---|---:|---:|---:|---:|")
    for m in data["metrics"]:
        typer.echo(
            f"| `{m['system']}` | `{m['probe_type']}` | {m['mean']:.4f} | {m['std']:.4f} | "
            f"{m['n_seeds']} | {m['n_probes']} |"
        )


if __name__ == "__main__":
    app()
