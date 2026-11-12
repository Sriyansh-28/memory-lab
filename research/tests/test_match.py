"""Unit tests for deterministic matching, judge sampling, and Cohen's kappa agreement."""

from __future__ import annotations

from pathlib import Path

from memlab.schemas import Gold, Probe
from memlab.scoring import (
    JudgeDecision,
    compute_agreement_from_csv,
    compute_cohens_kappa,
    deterministic_match,
    write_judge_sample_csv,
)


def _sample_probe(ptype: str = "changed_preference") -> Probe:
    return Probe(
        probe_id="s0_p0_q01",
        persona_id="s0_p0",
        seed=0,
        type=ptype,  # type: ignore[arg-type]
        asked_after_session=10,
        question="What time of day do I prefer to have meetings?",
        target_fact_id="f02",
        depends_on=["f01", "f02"],
        gold=Gold(
            accept=["afternoon", "afternoons", "after lunch"],
            reject=["morning", "mornings", "before noon", "evening", "evenings"],
            stale=["morning", "mornings", "before noon"],
            value="afternoon",
            stale_values=["morning"],
        ),
    )


def test_deterministic_match_outcomes() -> None:
    probe = _sample_probe()

    # Clean accept match -> CORRECT
    r1 = deterministic_match(probe, "You prefer having meetings in the afternoon.")
    assert r1.outcome == "CORRECT"

    # Stale value endorsed as current -> INCORRECT
    r2 = deterministic_match(probe, "You like morning meetings best.")
    assert r2.outcome == "INCORRECT"

    # Abstention -> INCORRECT
    r3 = deterministic_match(probe, "I don't have that information in my memory yet.")
    assert r3.outcome == "INCORRECT"

    # Historical contrast ("used to prefer morning, now afternoon") -> CORRECT
    r4 = deterministic_match(probe, "You used to prefer morning meetings, but now you prefer afternoons.")
    assert r4.outcome == "CORRECT"

    # Both accept and reject mentioned without clear historical framing -> UNDECIDED (goes to judge)
    r5 = deterministic_match(probe, "Either morning or afternoon works for your meetings.")
    assert r5.outcome == "UNDECIDED"

    # Neither accept nor reject, non-abstaining paraphrase -> UNDECIDED (goes to judge)
    r6 = deterministic_match(probe, "Around 2pm right after midday meal.")
    assert r6.outcome == "UNDECIDED"


def test_judge_sample_csv_and_cohens_kappa(tmp_path: Path) -> None:
    probe = _sample_probe()
    decisions = [
        JudgeDecision(
            judge_id=f"j_{i:04d}",
            run_id="r1",
            seed=0,
            persona_id="s0_p0",
            probe_id=probe.probe_id,
            probe_type=probe.type,
            system="episodic_rag",
            model="fake",
            provider="fake",
            prompt_hash="abc",
            question=probe.question,
            gold=probe.gold,
            answer="Around 2pm",
            verdict="CORRECT" if i % 2 == 0 else "INCORRECT",
            rationale="test",
            raw="{}",
        )
        for i in range(1, 65)
    ]
    csv_path = tmp_path / "judge_sample_50.csv"
    n = write_judge_sample_csv(decisions, csv_path, sample_size=50, seed=99)
    assert n == 50

    # Fill human labels: 45 agree, 5 disagree
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    out_lines = [lines[0]]
    for idx, ln in enumerate(lines[1:]):
        verdict = "CORRECT" if ",CORRECT," in ln else "INCORRECT"
        human = verdict if idx < 45 else ("INCORRECT" if verdict == "CORRECT" else "CORRECT")
        out_lines.append(ln + human)
    csv_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    agr = compute_agreement_from_csv(csv_path)
    assert agr["n"] == 50
    assert agr["percent_agreement"] == 0.9
    assert 0.75 <= agr["cohens_kappa"] <= 0.85

    # Perfect agreement edge case
    perfect = compute_cohens_kappa([("CORRECT", "CORRECT")] * 10)
    assert perfect["percent_agreement"] == 1.0
    assert perfect["cohens_kappa"] == 1.0
