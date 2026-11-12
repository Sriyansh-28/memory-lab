"""Deterministic surface-form matcher against ground-truth `Gold`.

Returns one of:
- `"CORRECT"`: an `accept` surface form is present without negation, and no `reject` form is
  endorsed as current.
- `"INCORRECT"`:
  - the answer explicitly abstains ("I don't know", "no information", ...), OR
  - a `reject`/`stale` form is present without contrastive historical framing, and no `accept`
    form is present, OR
  - the `accept` form is explicitly negated.
- `"UNDECIDED"`: everything else (e.g. both `accept` and `reject` appear without clear historical
  contrast, or neither `accept` nor `reject` appears in a non-abstaining answer). Only `UNDECIDED`
  cases are sent to the LLM judge.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from memlab.schemas import Probe
from memlab.textmatch import contains_form, matched_forms, normalize

MatchOutcome = Literal["CORRECT", "INCORRECT", "UNDECIDED"]

_ABSTAIN_PATTERNS = (
    r"\bi don't know\b",
    r"\bi do not know\b",
    r"\bdon't have (?:that|any) information\b",
    r"\bdo not have (?:that|any) information\b",
    r"\bno (?:record|memory|information|mention)\b",
    r"\bnot mentioned\b",
    r"\byou haven't (?:mentioned|shared|told)\b",
    r"\bcannot determine\b",
)
_ABSTAIN_RE = re.compile("|".join(_ABSTAIN_PATTERNS), re.IGNORECASE)

# Historical / contrastive markers that legitimately accompany a stale value when the model
# explains "you used to prefer X, but now prefer Y" or "avoid X".
_HISTORICAL_MARKERS = (
    "used to",
    "previously",
    "formerly",
    "before",
    "no longer",
    "not ",
    "instead of",
    "rather than",
    "avoid",
    "changed from",
    "switched from",
)

_NEGATION_PREFIX = re.compile(
    r"\b(?:not|no longer|never|don't|do not|doesn't|does not|avoid|instead of|rather than|"
    r"used to(?:\s+\w+){0,3}|previously(?:\s+\w+){0,3}|formerly(?:\s+\w+){0,3})\s+$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MatchResult:
    outcome: MatchOutcome
    matched_accept: list[str]
    matched_reject: list[str]
    reason: str


def _is_negated_or_historical_occurrence(text: str, form: str) -> bool:
    norm_text = normalize(text)
    norm_form = normalize(form)
    pat = re.compile(r"(?<![a-z0-9])" + re.escape(norm_form) + r"(?![a-z0-9])")
    matches = list(pat.finditer(norm_text))
    if not matches:
        return False
    # Only treat the form as negated/historical if EVERY occurrence has a negation/historical prefix nearby
    for m in matches:
        window_start = max(0, m.start() - 45)
        prefix = norm_text[window_start : m.start()]
        if not (_NEGATION_PREFIX.search(prefix) or any(marker in prefix for marker in _HISTORICAL_MARKERS)):
            return False
    return True


def deterministic_match(probe: Probe, answer: str) -> MatchResult:
    norm = normalize(answer)
    if not norm:
        return MatchResult("INCORRECT", [], [], "empty_answer")

    acc = matched_forms(answer, probe.gold.accept)
    rej = matched_forms(answer, probe.gold.reject)

    if not acc and not rej:
        if _ABSTAIN_RE.search(norm):
            return MatchResult("INCORRECT", [], [], "abstained")
        return MatchResult("UNDECIDED", [], [], "neither_accept_nor_reject_matched")

    if acc and not rej:
        if all(_is_negated_or_historical_occurrence(answer, f) for f in acc):
            return MatchResult("INCORRECT", acc, [], "accept_form_negated_or_marked_past")
        return MatchResult("CORRECT", acc, [], "accept_matched_cleanly")

    if rej and not acc:
        if probe.type == "stale_fact_avoidance" and all(_is_negated_or_historical_occurrence(answer, f) for f in rej):
            # Avoided the stale value, but didn't name the new canonical surface form -> let judge decide
            return MatchResult("UNDECIDED", [], rej, "reject_negated_without_accept")
        return MatchResult("INCORRECT", [], rej, "reject_matched_without_accept")

    # Both accept and reject forms appear in the answer.
    acc_positive = any(not _is_negated_or_historical_occurrence(answer, f) for f in acc)
    rej_all_historical = all(_is_negated_or_historical_occurrence(answer, f) for f in rej)
    if acc_positive and rej_all_historical:
        return MatchResult("CORRECT", acc, rej, "accept_current_and_reject_marked_historical")

    return MatchResult("UNDECIDED", acc, rej, "both_accept_and_reject_present_ambiguously")


def has_form(text: str, form: str) -> bool:
    return contains_form(text, form)
