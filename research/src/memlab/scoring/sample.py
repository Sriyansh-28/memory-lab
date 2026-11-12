"""Random sampling of up to 50 LLM judge decisions for human labeling, plus agreement calculation."""

from __future__ import annotations

import csv
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from memlab.scoring.judge import JudgeDecision

CSV_COLUMNS = (
    "judge_id",
    "probe_id",
    "probe_type",
    "system",
    "question",
    "gold_value",
    "gold_accept",
    "gold_stale_values",
    "answer",
    "judge_verdict",
    "judge_rationale",
    "human_label",
)


def write_judge_sample_csv(
    decisions: list[JudgeDecision],
    out_csv: str | Path,
    *,
    sample_size: int = 50,
    seed: int = 12345,
) -> int:
    rng = random.Random(seed)
    ordered = sorted(decisions, key=lambda d: d.judge_id)
    chosen = ordered if len(ordered) <= sample_size else rng.sample(ordered, k=sample_size)
    chosen.sort(key=lambda d: d.judge_id)

    path = Path(out_csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for d in chosen:
            writer.writerow(
                {
                    "judge_id": d.judge_id,
                    "probe_id": d.probe_id,
                    "probe_type": d.probe_type,
                    "system": d.system,
                    "question": d.question,
                    "gold_value": d.gold.value,
                    "gold_accept": " | ".join(d.gold.accept),
                    "gold_stale_values": " | ".join(d.gold.stale_values),
                    "answer": d.answer,
                    "judge_verdict": d.verdict,
                    "judge_rationale": d.rationale,
                    "human_label": "",
                }
            )
    return len(chosen)


def compute_cohens_kappa(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """Compute percent agreement and Cohen's kappa for binary labels ('CORRECT' vs 'INCORRECT')."""
    if not pairs:
        raise ValueError("no labeled rows found in CSV (fill in the `human_label` column with CORRECT or INCORRECT)")
    n = len(pairs)
    agree = sum(1 for j, h in pairs if j == h)
    p_o = agree / n

    j_pos = sum(1 for j, _ in pairs if j == "CORRECT") / n
    j_neg = 1.0 - j_pos
    h_pos = sum(1 for _, h in pairs if h == "CORRECT") / n
    h_neg = 1.0 - h_pos
    p_e = j_pos * h_pos + j_neg * h_neg

    if abs(1.0 - p_e) < 1e-12:
        kappa = 1.0 if abs(1.0 - p_o) < 1e-12 else 0.0
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)

    return {
        "n": n,
        "percent_agreement": round(p_o, 4),
        "cohens_kappa": round(kappa, 4),
        "labelled_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    }


def compute_agreement_from_csv(csv_path: str | Path) -> dict[str, Any]:
    pairs: list[tuple[str, str]] = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            j = (row.get("judge_verdict") or "").strip().upper()
            h = (row.get("human_label") or "").strip().upper()
            if not h:
                continue
            if h in ("1", "TRUE", "YES", "C"):
                h = "CORRECT"
            elif h in ("0", "FALSE", "NO", "I"):
                h = "INCORRECT"
            if j not in ("CORRECT", "INCORRECT") or h not in ("CORRECT", "INCORRECT"):
                raise ValueError(f"invalid label in row judge_id={row.get('judge_id')}: judge={j!r}, human={h!r}")
            pairs.append((j, h))
    return compute_cohens_kappa(pairs)
