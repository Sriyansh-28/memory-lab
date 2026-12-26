"""Unit tests for fact supersession, restatements, and post-merge conflict reconciliation."""

from __future__ import annotations

from itertools import permutations

from memlab.memory.graph import apply_extraction, assert_fact, ensure_user_node, retrieve_from_graph
from memlab.schemas import AliasLink, ExtractedEntity, ExtractedFact, Extraction, GraphState


def test_single_cardinality_supersedes_old_fact_with_timestamps() -> None:
    state = GraphState()
    ensure_user_node(state, "2026-01-01T09:00:00Z")
    f1 = assert_fact(state, "n0", "prefers_meeting_time", "morning", "s1", "2026-01-01T09:00:00Z")
    assert f1 is not None and f1.status == "current"

    # Restating the same value updates last_confirmed without creating a new fact
    f_restate = assert_fact(state, "n0", "prefers_meeting_time", "Morning", "s2", "2026-01-04T09:00:00Z")
    assert f_restate is f1
    assert len(state.facts) == 1
    assert f1.last_confirmed == "2026-01-04T09:00:00Z"

    # Contradicting value supersedes f1 and creates f2
    f2 = assert_fact(state, "n0", "prefers_meeting_time", "afternoon", "s3", "2026-01-10T09:00:00Z")
    assert f2 is not None and f2.id == "x2"
    assert f2.status == "current" and f2.valid_from == "2026-01-10T09:00:00Z"
    assert f1.status == "superseded"
    assert f1.valid_to == "2026-01-10T09:00:00Z"
    assert f1.superseded_by == "x2"

    # Second change supersedes f2 and creates f3
    f3 = assert_fact(state, "n0", "prefers_meeting_time", "evening", "s4", "2026-01-20T09:00:00Z")
    assert f3 is not None and f3.id == "x3" and f3.status == "current"
    assert f2.status == "superseded" and f2.superseded_by == "x3"
    assert [f.id for f in state.facts if f.status == "current"] == ["x3"]


def test_multi_cardinality_accumulates_until_negated() -> None:
    state = GraphState()
    ensure_user_node(state, "2026-01-01T09:00:00Z")
    a = assert_fact(state, "n0", "allergic_to", "peanuts", "s1", "2026-01-01T09:00:00Z")
    b = assert_fact(state, "n0", "allergic_to", "shellfish", "s2", "2026-01-02T09:00:00Z")
    assert a is not None and b is not None
    assert a.status == "current" and b.status == "current"

    # Explicit negation retracts only the negated object
    assert_fact(state, "n0", "allergic_to", "peanuts", "s3", "2026-01-05T09:00:00Z", negated=True)
    assert a.status == "retracted" and a.valid_to == "2026-01-05T09:00:00Z"
    assert b.status == "current"


def test_merge_reconciles_conflicting_single_valued_facts_by_recency() -> None:
    state = GraphState()
    apply_extraction(
        state,
        Extraction(
            entities=[ExtractedEntity(ref="e1", name="my sister", aliases=["my sister"])],
            facts=[ExtractedFact(subject="e1", predicate="lives_in", object="Toronto")],
        ),
        session_id="s1",
        timestamp="2026-01-01T09:00:00Z",
    )
    apply_extraction(
        state,
        Extraction(
            entities=[ExtractedEntity(ref="e2", name="Priya", aliases=["Priya"])],
            facts=[ExtractedFact(subject="e2", predicate="lives_in", object="Lisbon")],
        ),
        session_id="s2",
        timestamp="2026-01-08T09:00:00Z",
    )
    # Merging "my sister" and "Priya" brings two active `lives_in` facts onto n1;
    # the older one (Toronto) must be marked superseded by the newer one (Lisbon).
    apply_extraction(
        state,
        Extraction(alias_links=[AliasLink(alias="my sister", same_as="Priya")]),
        session_id="s3",
        timestamp="2026-01-12T09:00:00Z",
    )
    current = [f for f in state.facts if f.status == "current"]
    superseded = [f for f in state.facts if f.status == "superseded"]
    assert len(current) == 1 and current[0].object == "Lisbon"
    assert len(superseded) == 1 and superseded[0].object == "Toronto"
    assert superseded[0].superseded_by == current[0].id

    ctx = retrieve_from_graph(state, "Which city does Priya live in?")
    assert "[CURRENT as of 2026-01-08] Priya | lives_in: Lisbon" in ctx.text
    assert "[SUPERSEDED: DO NOT USE AS CURRENT" in ctx.text


def test_current_fact_does_not_depend_on_processing_order() -> None:
    said = [("Oslo", 1), ("Paris", 2), ("Oslo", 3), ("Rome", 4), ("Lima", 5)]
    for order in permutations(said):
        state = GraphState()
        for city, day in order:
            assert_fact(state, "n0", "lives_in", city, f"s{day}", f"2026-01-0{day}T09:00:00Z")
        assert [f.object for f in state.facts if f.status == "current"] == ["Lima"], order
        for f in state.facts:
            if f.status == "superseded":
                assert f.valid_to is not None and f.valid_from < f.valid_to, order
                assert f.superseded_by in {g.id for g in state.facts}, order


def test_stale_negation_does_not_retract_a_newer_statement() -> None:
    state = GraphState()
    fact = assert_fact(state, "n0", "likes", "coffee", "s2", "2026-01-05T09:00:00Z")
    assert_fact(state, "n0", "likes", "coffee", "s1", "2026-01-02T09:00:00Z", negated=True)
    assert fact is not None and fact.status == "current"


def test_merge_keeps_the_most_recently_confirmed_value() -> None:
    state = GraphState()
    for alias, city, day in (("my sister", "Delhi", 1), ("Priya", "Pune", 5), ("my sister", "Delhi", 9)):
        apply_extraction(
            state,
            Extraction(facts=[ExtractedFact(subject=alias, predicate="lives_in", object=city)]),
            session_id=f"s{day}",
            timestamp=f"2026-01-0{day}T09:00:00Z",
        )
    link = Extraction(alias_links=[AliasLink(alias="my sister", same_as="Priya")])
    apply_extraction(state, link, session_id="s10", timestamp="2026-01-10T09:00:00Z")
    assert [f.object for f in state.facts if f.status == "current"] == ["Delhi"]
