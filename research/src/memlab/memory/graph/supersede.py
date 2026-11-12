"""Deterministic fact insertion, contradiction supersession, and post-merge deduplication.

Rules (mirrored in web/lib/graph.ts and verified by fixtures/graph_ops/*.json):
- Each fact has `(subject, predicate, object, cardinality, status)`.
- Object comparison is case-insensitive and whitespace-normalized (`normalize_object`).
- For `single` cardinality on `(subject, predicate)`:
  - If an active (`status == "current"`) fact already has the same normalized `object`, we do NOT
    create a duplicate; we update its `last_confirmed = max(last_confirmed, timestamp)`.
  - If one or more active facts have a different `object`, a new `current` fact is created and all
    prior active facts on `(subject, predicate)` are marked `status = "superseded"`,
    `valid_to = timestamp`, `superseded_by = new_fact.id`.
  - If `negated=True` is passed for a `single` or `multi` fact, any active matching fact on
    `(subject, predicate, object)` is marked `status = "retracted"`, `valid_to = timestamp`.
- After an entity merge re-points facts from `drop_id` to `keep_id`, `reconcile_facts_after_merge`
  ensures at most one active fact per `(keep_id, single_predicate)` by keeping the one with the
  latest `(valid_from, last_confirmed, id)` and superseding older ones.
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

    active = [f for f in state.facts if f.subject == subject_id and f.predicate == pred and f.status == "current"]

    if negated:
        for f in active:
            if normalize_object(f.object) == norm_obj:
                f.status = "retracted"
                f.valid_to = timestamp
        return None

    for f in active:
        if normalize_object(f.object) == norm_obj:
            f.last_confirmed = max(f.last_confirmed, timestamp)
            return f

    state.counters.fact += 1
    new_fact = GraphFact(
        id=f"x{state.counters.fact}",
        subject=subject_id,
        predicate=pred,
        object=clean_obj,
        cardinality=card,
        status="current",
        valid_from=timestamp,
        valid_to=None,
        superseded_by=None,
        source_session=session_id,
        last_confirmed=timestamp,
    )
    if card == "single":
        for old in active:
            old.status = "superseded"
            old.valid_to = timestamp
            old.superseded_by = new_fact.id
    state.facts.append(new_fact)
    return new_fact


def _fact_num(fact_id: str) -> int:
    if fact_id.startswith("x") and fact_id[1:].isdigit():
        return int(fact_id[1:])
    return 0


def reconcile_facts_after_merge(state: GraphState, subject_id: str, timestamp: str) -> None:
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
            survivors.append(winner)

        if cardinality_of(pred) == "single" and len(survivors) > 1:
            survivors.sort(key=lambda x: (x.valid_from, x.last_confirmed, _fact_num(x.id)))
            newest = survivors[-1]
            for older in survivors[:-1]:
                older.status = "superseded"
                older.valid_to = newest.valid_from or timestamp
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
    ref_map = resolve_extracted_entities(state, extraction.entities, timestamp)
    touched_subjects: set[str] = set()
    for link in extraction.alias_links:
        merged = apply_alias_link(state, link.alias, link.same_as, timestamp)
        if merged is not None:
            touched_subjects.add(merged.id)
    for sid in touched_subjects:
        reconcile_facts_after_merge(state, sid, timestamp)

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
