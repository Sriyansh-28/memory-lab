"""NetworkX MultiDiGraph wrapper around GraphState."""

from __future__ import annotations

import networkx as nx

from memlab.memory.graph.supersede import apply_extraction
from memlab.schemas import Extraction, GraphEntity, GraphFact, GraphState


class GraphStore:
    def __init__(self, state: GraphState | None = None):
        self.state = state if state is not None else GraphState()
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self._rebuild_nx()

    def _rebuild_nx(self) -> None:
        self.graph.clear()
        for ent in self.state.entities:
            self.graph.add_node(
                ent.id,
                type=ent.type,
                canonical=ent.canonical,
                aliases=list(ent.aliases),
                first_seen=ent.first_seen,
                last_seen=ent.last_seen,
            )
        for fact in self.state.facts:
            obj_node = f"val:{fact.predicate}:{fact.object.lower()}"
            if not self.graph.has_node(obj_node):
                self.graph.add_node(obj_node, type="value", value=fact.object)
            self.graph.add_edge(
                fact.subject,
                obj_node,
                key=fact.id,
                fact_id=fact.id,
                predicate=fact.predicate,
                object=fact.object,
                cardinality=fact.cardinality,
                status=fact.status,
                valid_from=fact.valid_from,
                valid_to=fact.valid_to,
                superseded_by=fact.superseded_by,
                source_session=fact.source_session,
                last_confirmed=fact.last_confirmed,
            )

    def apply(self, extraction: Extraction, session_id: str, timestamp: str) -> None:
        apply_extraction(self.state, extraction, session_id=session_id, timestamp=timestamp)
        self._rebuild_nx()

    def entity_map(self) -> dict[str, GraphEntity]:
        return {e.id: e for e in self.state.entities}

    def facts_for_subject(self, subject_id: str, *, include_superseded: bool = True) -> list[GraphFact]:
        out = [f for f in self.state.facts if f.subject == subject_id]
        if not include_superseded:
            out = [f for f in out if f.status == "current"]
        return out

    def to_json_dict(self) -> dict:
        return self.state.model_dump(by_alias=True)

    @classmethod
    def from_json_dict(cls, data: dict) -> GraphStore:
        return cls(GraphState.model_validate(data))
