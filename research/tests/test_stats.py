"""Unit tests for accuracy metrics, paired Wilcoxon signed-rank tests, and Holm adjustment."""

from __future__ import annotations

from memlab.scoring import ScoreRecord
from memlab.stats import compute_metrics, compute_significance, holm_adjust


def _make_record(seed: int, persona_idx: int, probe_idx: int, system: str, correct: bool) -> ScoreRecord:
    return ScoreRecord(
        run_id="r",
        seed=seed,
        persona_id=f"s{seed}_p{persona_idx}",
        probe_id=f"s{seed}_p{persona_idx}_q{probe_idx}",
        probe_type="changed_preference",
        system=system,
        question="q",
        answer="a",
        match="CORRECT" if correct else "INCORRECT",
        match_reason="test",
        final="CORRECT" if correct else "INCORRECT",
        decided_by="deterministic",
    )


def test_metrics_and_paired_wilcoxon_on_known_inputs() -> None:
    scores: list[ScoreRecord] = []
    # 3 seeds x 3 personas = 9 paired units; system_b beats system_a on every unit
    for seed in (0, 1, 2):
        for p in range(3):
            for q in range(4):
                scores.append(_make_record(seed, p, q, "none", correct=False))
                scores.append(_make_record(seed, p, q, "consolidated_graph", correct=(q < 3)))

    metrics = compute_metrics(
        scores,
        systems=["none", "consolidated_graph"],
        seeds=[0, 1, 2],
        probe_types=("changed_preference",),
    )
    m_map = {(m["system"], m["probe_type"]): m for m in metrics}
    assert m_map[("none", "changed_preference")]["mean"] == 0.0
    assert m_map[("consolidated_graph", "changed_preference")]["mean"] == 0.75
    assert m_map[("consolidated_graph", "changed_preference")]["std"] == 0.0

    sig = compute_significance(
        scores,
        systems=["none", "consolidated_graph"],
        probe_types=("changed_preference",),
    )
    row = next(r for r in sig if r["probe_type"] == "changed_preference")
    assert row["n_pairs"] == 9
    assert row["underpowered"] is False
    assert row["mean_diff"] == 0.75
    assert row["p_value"] < 0.01
    assert row["rank_biserial"] == 1.0


def test_holm_adjust_monotonicity() -> None:
    adj = holm_adjust([0.01, 0.04, 0.03, 0.20])
    # Sorted raw p: 0.01 * 4 = 0.04, 0.03 * 3 = 0.09, 0.04 * 2 = 0.08 -> bumped to 0.09, 0.20 * 1 = 0.20
    assert adj == [0.04, 0.09, 0.09, 0.2]
