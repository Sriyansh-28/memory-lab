"""Statistical aggregation: per-seed accuracy, mean/std, paired Wilcoxon signed-rank tests, and Holm correction."""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any

import numpy as np

from memlab.config import PROBE_TYPES
from memlab.scoring.judge import ScoreRecord


def _safe_mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return round(mean, 4), round(std, 4)


def compute_metrics(
    scores: list[ScoreRecord],
    *,
    systems: list[str],
    seeds: list[int],
    probe_types: tuple[str, ...] = PROBE_TYPES,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    buckets = [*probe_types, "all"]

    for sys in systems:
        for ptype in buckets:
            per_seed: list[float] = []
            total_probes = 0
            for s in seeds:
                sub = [
                    r for r in scores if r.system == sys and r.seed == s and (ptype == "all" or r.probe_type == ptype)
                ]
                if not sub:
                    continue
                total_probes += len(sub)
                acc = sum(1 for r in sub if r.final == "CORRECT") / len(sub)
                per_seed.append(round(acc, 4))
            mean, std = _safe_mean_std(per_seed)
            rows.append(
                {
                    "system": sys,
                    "probe_type": ptype,
                    "mean": mean,
                    "std": std,
                    "per_seed": per_seed,
                    "n_seeds": len(per_seed),
                    "n_probes": total_probes,
                }
            )
    return rows


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down p-value adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = round(running_max, 6)
    return adjusted


def _rank_biserial(diffs: np.ndarray) -> float:
    nonzero = diffs[np.abs(diffs) > 1e-12]
    if len(nonzero) == 0:
        return 0.0
    abs_d = np.abs(nonzero)
    order = np.argsort(abs_d)
    ranks = np.empty_like(abs_d, dtype=np.float64)
    i = 0
    n = len(abs_d)
    while i < n:
        j = i
        while j + 1 < n and abs(abs_d[order[j + 1]] - abs_d[order[i]]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (i + 1 + j + 1)
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    w_pos = float(np.sum(ranks[nonzero > 0]))
    w_neg = float(np.sum(ranks[nonzero < 0]))
    total = w_pos + w_neg
    return round((w_pos - w_neg) / total, 4) if total > 0 else 0.0


def _wilcoxon_pratt_two_sided(diffs: np.ndarray) -> tuple[float, float]:
    """Paired Wilcoxon signed-rank test with Pratt (1959) zero handling and tie correction.
    Implemented in pure numpy + math.erfc so scipy's 300 MB DLL tree does not need to be loaded.
    """
    n = len(diffs)
    abs_d = np.abs(diffs)
    zero_mask = abs_d <= 1e-12
    n_zero = int(np.sum(zero_mask))
    if n < 2 or n_zero == n:
        return 0.0, 1.0

    # Pratt method: rank all |diffs| (including zeros), then zero out the ranks of exact zeros
    order = np.argsort(abs_d)
    ranks = np.zeros(n, dtype=np.float64)
    tie_counts: list[int] = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_d[order[j + 1]] - abs_d[order[i]]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (i + 1 + j + 1)
        is_zero_group = abs_d[order[i]] <= 1e-12
        for k in range(i, j + 1):
            ranks[order[k]] = 0.0 if is_zero_group else avg_rank
        if not is_zero_group and (j - i + 1) > 1:
            tie_counts.append(j - i + 1)
        i = j + 1

    w_pos = float(np.sum(ranks[diffs > 1e-12]))
    w_neg = float(np.sum(ranks[diffs < -1e-12]))
    stat = min(w_pos, w_neg)

    mean_w = (n * (n + 1) - n_zero * (n_zero + 1)) / 4.0
    tie_term = 0.5 * sum(t * (t * t - 1) for t in tie_counts)
    var_w = (
        n * (n + 1) * (2 * n + 1)
        - n_zero * (n_zero + 1) * (2 * n_zero + 1)
        - tie_term
    ) / 24.0
    if var_w <= 0.0:
        return round(stat, 4), 1.0
    z = abs(stat - mean_w) / math.sqrt(var_w)
    p = min(1.0, max(0.0, math.erfc(z / math.sqrt(2.0))))
    return round(stat, 4), round(p, 6)


def compute_significance(
    scores: list[ScoreRecord],
    *,
    systems: list[str],
    probe_types: tuple[str, ...] = PROBE_TYPES,
) -> list[dict[str, Any]]:
    """Paired Wilcoxon signed-rank tests on (seed, persona_id) accuracy per probe type."""
    units = sorted({(r.seed, r.persona_id) for r in scores})
    buckets = [*probe_types, "all"]
    raw_rows: list[dict[str, Any]] = []

    for ptype in buckets:
        unit_acc: dict[tuple[int, str], dict[str, float]] = {}
        for u in units:
            seed, pid = u
            sys_map: dict[str, float] = {}
            for sys in systems:
                sub = [
                    r
                    for r in scores
                    if r.seed == seed
                    and r.persona_id == pid
                    and r.system == sys
                    and (ptype == "all" or r.probe_type == ptype)
                ]
                if sub:
                    sys_map[sys] = sum(1 for r in sub if r.final == "CORRECT") / len(sub)
            unit_acc[u] = sys_map

        for sys_a, sys_b in combinations(systems, 2):
            paired_a: list[float] = []
            paired_b: list[float] = []
            for u in units:
                m = unit_acc[u]
                if sys_a in m and sys_b in m:
                    paired_a.append(m[sys_a])
                    paired_b.append(m[sys_b])

            arr_a = np.asarray(paired_a, dtype=np.float64)
            arr_b = np.asarray(paired_b, dtype=np.float64)
            diffs = arr_b - arr_a  # positive => system_b > system_a
            n_pairs = len(diffs)
            n_nonzero = int(np.sum(np.abs(diffs) > 1e-12))
            mean_diff = round(float(np.mean(diffs)), 4) if n_pairs else 0.0

            stat_val, p_val = _wilcoxon_pratt_two_sided(diffs)

            raw_rows.append(
                {
                    "probe_type": ptype,
                    "system_a": sys_a,
                    "system_b": sys_b,
                    "unit": "seed_x_persona",
                    "n_pairs": n_pairs,
                    "n_nonzero": n_nonzero,
                    "underpowered": n_pairs < 6,
                    "mean_diff": mean_diff,
                    "statistic": stat_val,
                    "p_value": p_val,
                    "p_holm": 1.0,
                    "rank_biserial": _rank_biserial(diffs),
                    "zero_method": "pratt",
                }
            )

    for ptype in buckets:
        idxs = [i for i, r in enumerate(raw_rows) if r["probe_type"] == ptype]
        adj = holm_adjust([raw_rows[i]["p_value"] for i in idxs])
        for i, p_h in zip(idxs, adj, strict=True):
            raw_rows[i]["p_holm"] = p_h

    return raw_rows
