"""Unit tests for entity resolution and alias merging (`consolidated_graph`)."""

from __future__ import annotations

import pytest

from memlab.memory.graph import (
    USER_NODE_ID,
    apply_alias_link,
    apply_extraction,
    find_entity_by_alias,
    merge_entities,
    retrieve_from_graph,
    upsert_entity,
)
from memlab.memory.graph.resolve import names_compatible
from memlab.schemas import AliasLink, ExtractedEntity, ExtractedFact, Extraction, GraphState


def test_alias_merge_unions_aliases_and_repoints_facts() -> None:
    state = GraphState()
    apply_extraction(
        state,
        Extraction(
            entities=[ExtractedEntity(ref="e1", name="my sister", aliases=["my sister"])],
            facts=[ExtractedFact(subject="e1", predicate="favorite_cuisine", object="Thai")],
        ),
        session_id="s1",
        timestamp="2026-01-01T10:00:00Z",
    )
    apply_extraction(
        state,
        Extraction(
            entities=[ExtractedEntity(ref="e2", name="Priya", aliases=["Priya", "Pri"])],
            facts=[ExtractedFact(subject="e2", predicate="lives_in", object="Toronto")],
        ),
        session_id="s2",
        timestamp="2026-01-03T10:00:00Z",
    )
    assert len([e for e in state.entities if e.id != USER_NODE_ID]) == 2

    # Bridge "my sister" <-> "Priya"
    apply_extraction(
        state,
        Extraction(alias_links=[AliasLink(alias="my sister", same_as="Priya")]),
        session_id="s3",
        timestamp="2026-01-05T10:00:00Z",
    )

    people = [e for e in state.entities if e.id != USER_NODE_ID]
    assert len(people) == 1
    sister = people[0]
    assert sister.id == "n1"
    assert sister.canonical == "Priya"  # relational canonical upgraded to proper name
    assert sister.aliases == ["my sister", "Priya", "Pri"]
    assert all(f.subject == "n1" for f in state.facts)
    assert state.redirects.get("n2") == "n1"
    assert len(state.merges) == 1
    assert state.merges[0].from_ == "n2" and state.merges[0].into == "n1"


def test_transitive_alias_chain_and_idempotency() -> None:
    state = GraphState()
    e1 = upsert_entity(state, "my sister", "person", ["my sister"], "2026-01-01T00:00:00Z")
    e2 = upsert_entity(state, "Priya", "person", ["Priya"], "2026-01-02T00:00:00Z")
    e3 = upsert_entity(state, "Pri", "person", ["Pri"], "2026-01-03T00:00:00Z")
    assert (e1.id, e2.id, e3.id) == ("n1", "n2", "n3")

    apply_alias_link(state, "my sister", "Priya", "2026-01-04T00:00:00Z")
    apply_alias_link(state, "Priya", "Pri", "2026-01-05T00:00:00Z")
    # Re-applying the same link is idempotent
    apply_alias_link(state, "my sister", "Pri", "2026-01-06T00:00:00Z")

    people = [e for e in state.entities if e.id != USER_NODE_ID]
    assert len(people) == 1
    assert people[0].id == "n1"
    assert people[0].aliases == ["my sister", "Priya", "Pri"]
    assert state.redirects == {"n2": "n1", "n3": "n1"}
    assert len(state.merges) == 2

    # All three aliases resolve to n1
    for alias in ("my sister", "PRIYA", "pri", "Priya's"):
        found = find_entity_by_alias(state, alias)
        assert found is not None and found.id == "n1"


def test_user_node_is_never_merged_with_person() -> None:
    state = GraphState()
    upsert_entity(state, "Priya", "person", ["Priya"], "2026-01-01T00:00:00Z")
    apply_alias_link(state, "user", "Priya", "2026-01-02T00:00:00Z")
    merge_entities(state, USER_NODE_ID, "n1", "2026-01-02T00:00:00Z")
    ids = [e.id for e in state.entities]
    assert USER_NODE_ID in ids and "n1" in ids


def test_query_by_alternate_alias_retrieves_merged_entity_facts() -> None:
    state = GraphState()
    apply_extraction(
        state,
        Extraction(
            entities=[ExtractedEntity(ref="e1", name="my sister", aliases=["my sister"])],
            facts=[ExtractedFact(subject="e1", predicate="favorite_cuisine", object="Thai")],
        ),
        session_id="s1",
        timestamp="2026-01-01T10:00:00Z",
    )
    apply_extraction(
        state,
        Extraction(alias_links=[AliasLink(alias="my sister", same_as="Priya")]),
        session_id="s2",
        timestamp="2026-01-02T10:00:00Z",
    )
    ctx = retrieve_from_graph(state, "What is Priya's favorite cuisine?")
    assert "n1" in ctx.trace["matched_entities"]
    assert "Thai" in ctx.text
    assert "Priya" in ctx.text


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        ("Priya", "Pri", True),
        ("Elizabeth", "Liz", True),
        ("Margaret", "Maggie", True),
        ("Priya", "Priya Sharma", True),
        ("Ana", "Bob", False),
        ("Mark", "Mary", False),
        ("Priya Sharma", "Priya Patel", False),
    ],
)
def test_names_compatible(a: str, b: str, same: bool) -> None:
    assert names_compatible([a, "my coworker"], [b]) is same
    assert names_compatible([b], [a, "my coworker"]) is same


def test_unknown_matches_existing_id_is_ignored() -> None:
    state = GraphState()
    upsert_entity(state, "my sister", "person", ["my sister"], "2026-01-01T00:00:00Z")
    upsert_entity(state, "Priya", "person", ["my sister"], "2026-01-02T00:00:00Z", matches_existing="n99")
    people = [e for e in state.entities if e.id != USER_NODE_ID]
    assert [(p.canonical, p.aliases) for p in people] == [("Priya", ["my sister", "Priya"])]


def test_query_by_shared_role_returns_both_people() -> None:
    state = GraphState()
    for day, name, city in ((1, "Ana", "Delhi"), (2, "Bob", "Pune")):
        apply_extraction(
            state,
            Extraction(
                alias_links=[AliasLink(alias="my coworker", same_as=name)],
                facts=[ExtractedFact(subject="my coworker", predicate="lives_in", object=city)],
            ),
            session_id=f"s{day}",
            timestamp=f"2026-01-0{day}T10:00:00Z",
        )
    text = retrieve_from_graph(state, "Where does my coworker live?").text
    assert "Ana | lives_in: Delhi" in text and "Bob | lives_in: Pune" in text
