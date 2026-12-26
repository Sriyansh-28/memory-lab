"""Deterministic fact insertion, contradiction supersession, and post-merge deduplication.

Rules (mirrored in web/lib/graph.ts and verified by fixtures/graph_ops/*.json):
- Each fact has `(subject, predicate, object, cardinality, status)`.
- Object comparison is case-insensitive and whitespace-normalized (`normalize_object`).
- `timestamp` is when the user said it. Sessions may be processed out of order, so recency is decided
  by timestamps and never by processing order.
- Restating an object that is already known for that time creates no duplicate: it updates
  `last_confirmed` (or moves `valid_from` back if the restatement is older).
- For `single` cardinality on `(subject, predicate)`:
  - A different object that is at least as recent as everything known becomes `current`, and prior
    active facts are marked `superseded` with `valid_to = timestamp`, `superseded_by = new_fact.id`.
  - A different object from an older session is recorded directly as `superseded` by the next newer
    fact, and never replaces the current one.
- `negated=True` marks the active matching fact `retracted` with `valid_to = timestamp`, unless that
  fact was stated or confirmed after `timestamp`. (A negation that arrives before the older statement
  it refers to leaves no record, so that statement is still accepted.)
- After an entity merge re-points facts from `drop_id` to `keep_id`, `reconcile_facts_after_merge`
  ensures at most one active fact per `(keep_id, single_predicate)` by keeping the one with the
  latest `(last_confirmed, valid_from, id)` and superseding older ones.
"""

from __future__ import annotations

import re

from memlab.memory.graph.predicates import canonical_predicate, cardinality_of
from memlab.memory.graph.resolve import (
    USER_ALIASES,
    USER_NODE_ID,
    ensure_user_node,
    find_entity_by_alias,
    normalize_alias,
    resolve_redirect,
    upsert_entity,
)
from memlab.schemas import ExtractedFact, Extraction, GraphFact, GraphState

_WS = re.compile(r"\s+")


def _fact_num(fact_id: str) -> int:
    if fact_id.startswith("x") and fact_id[1:].isdigit():
        return int(fact_id[1:])
    return 0


def normalize_object(value: str) -> str:
    return _WS.sub(" ", value.strip().lower())


def _resolve_subject_id(
    state: GraphState,
    raw_subject: str,
    ref_map: dict[str, str],
    timestamp: str,
) -> str:
    s = raw_subject.strip()
    norm = normalize_alias(s)
    if norm in USER_ALIASES:
        ensure_user_node(state, timestamp)
        return USER_NODE_ID
    if s in ref_map:
        return resolve_redirect(state, ref_map[s])
    if norm in ref_map:
        return resolve_redirect(state, ref_map[norm])
    found = find_entity_by_alias(state, s)
    if found is not None:
        return found.id
    created = upsert_entity(state, s, "person", [s], timestamp)
    return created.id


def _end_earlier_facts(history: list[GraphFact], fact: GraphFact, timestamp: str) -> None:
    """Shorten superseded facts whose validity ran past `timestamp`, where `fact` now takes over."""
    for old in history:
        if (
            old is not fact
            and old.status == "superseded"
            and old.last_confirmed <= timestamp
            and old.valid_to is not None
            and old.valid_to > timestamp
        ):
            old.valid_to = timestamp
            old.superseded_by = fact.id


def assert_fact(
    state: GraphState,
    subject_id: str,
    predicate: str,
    obj: str,
    session_id: str,
    timestamp: str,
    *,
    negated: bool = False,
) -> GraphFact | None:
    subject_id = resolve_redirect(state, subject_id)
    pred = canonical_predicate(predicate)
    clean_obj = _WS.sub(" ", obj.strip())
    norm_obj = normalize_object(clean_obj)
    if not pred or not norm_obj:
        return None
    card = cardinality_of(pred)

    # Multi-valued objects are independent, so only the same object's history matters for them
    history = [
        f
        for f in state.facts
        if f.subject == subject_id
        and f.predicate == pred
        and (card == "single" or normalize_object(f.object) == norm_obj)
    ]
    active = [f for f in history if f.status == "current"]

    if negated:
        for f in active:
            if normalize_object(f.object) == norm_obj and f.last_confirmed <= timestamp:
                f.status = "retracted"
                f.valid_to = timestamp
        return None

    # Already known to hold at `timestamp`: confirm it
    for f in sorted(history, key=lambda x: x.status != "current"):
        if (
            normalize_object(f.object) == norm_obj
            and f.valid_from <= timestamp
            and (f.status == "current" or (f.valid_to is not None and timestamp < f.valid_to))
        ):
            f.last_confirmed = max(f.last_confirmed, timestamp)
            return f

    # The next statement after `timestamp`, if this session is being processed late
    def stated_after(f: GraphFact) -> str:
        return f.valid_from if f.valid_from > timestamp else f.last_confirmed

    newer = min(
        (f for f in history if stated_after(f) > timestamp),
        key=lambda f: (stated_after(f), _fact_num(f.id)),
        default=None,
    )
    if newer is not None and normalize_object(newer.object) == norm_obj:
        newer.valid_from = timestamp
        _end_earlier_facts(history, newer, timestamp)
        return newer

    state.counters.fact += 1
    new_fact = GraphFact(
        id=f"x{state.counters.fact}",
        subject=subject_id,
        predicate=pred,
        object=clean_obj,
        cardinality=card,
        status="current" if newer is None else "superseded",
        valid_from=timestamp,
        valid_to=None if newer is None else stated_after(newer),
        superseded_by=None if newer is None else newer.id,
        source_session=session_id,
        last_confirmed=timestamp,
    )
    if card == "single":
        if newer is None:
            for old in active:
                old.status = "superseded"
                old.valid_to = timestamp
                old.superseded_by = new_fact.id
        else:
            _end_earlier_facts(history, new_fact, timestamp)
    state.facts.append(new_fact)
    return new_fact


def reconcile_facts_after_merge(state: GraphState, subject_id: str) -> None:
    subject_id = resolve_redirect(state, subject_id)
    by_pred: dict[str, list[GraphFact]] = {}
    for f in state.facts:
        if f.subject == subject_id and f.status == "current":
            by_pred.setdefault(f.predicate, []).append(f)

    for pred, group in by_pred.items():
        if len(group) <= 1:
            continue
        # Deduplicate identical object values first
        by_obj: dict[str, list[GraphFact]] = {}
        for f in group:
            by_obj.setdefault(normalize_object(f.object), []).append(f)
        survivors: list[GraphFact] = []
        for same_obj in by_obj.values():
            same_obj.sort(key=lambda x: (x.valid_from, x.last_confirmed, _fact_num(x.id)))
            winner = same_obj[-1]
            for dup in same_obj[:-1]:
                dup.status = "superseded"
                dup.valid_to = winner.valid_from
                dup.superseded_by = winner.id
                winner.valid_from = min(winner.valid_from, dup.valid_from)
                winner.last_confirmed = max(winner.last_confirmed, dup.last_confirmed)
            survivors.append(winner)

        if cardinality_of(pred) == "single" and len(survivors) > 1:
            survivors.sort(key=lambda x: (x.last_confirmed, x.valid_from, _fact_num(x.id)))
            newest = survivors[-1]
            for older in survivors[:-1]:
                older.status = "superseded"
                older.valid_to = newest.valid_from if newest.valid_from >= older.valid_from else newest.last_confirmed
                older.superseded_by = newest.id


def apply_extraction(
    state: GraphState,
    extraction: Extraction,
    session_id: str,
    timestamp: str,
) -> GraphState:
    """Apply an Extraction batch (entities, alias_links, facts) deterministically to `state`."""
    from memlab.memory.graph.resolve import apply_alias_link, resolve_extracted_entities

    ensure_user_node(state, timestamp)
    n_merges = len(state.merges)
    ref_map = resolve_extracted_entities(state, extraction.entities, timestamp, extraction.alias_links)
    touched_subjects: set[str] = set()
    for link in extraction.alias_links:
        merged = apply_alias_link(state, link.alias, link.same_as, timestamp)
        if merged is not None:
            touched_subjects.add(merged.id)
            ref_map.setdefault(normalize_alias(link.alias), merged.id)
            ref_map.setdefault(normalize_alias(link.same_as), merged.id)
    # Entity upserts can merge nodes too, not only alias links
    touched_subjects.update(resolve_redirect(state, m.into) for m in state.merges[n_merges:])
    for sid in touched_subjects:
        reconcile_facts_after_merge(state, sid)

    for ef in extraction.facts:
        subj_id = _resolve_subject_id(state, ef.subject, ref_map, timestamp)
        assert_fact(
            state,
            subj_id,
            ef.predicate,
            ef.object,
            session_id=session_id,
            timestamp=timestamp,
            negated=ef.negated,
        )
    return state


def apply_extracted_facts(
    state: GraphState,
    facts: list[ExtractedFact],
    session_id: str,
    timestamp: str,
) -> None:
    apply_extraction(state, Extraction(facts=facts), session_id=session_id, timestamp=timestamp)
