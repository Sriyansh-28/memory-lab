"""Entity-and-recency retrieval over GraphStore, plus the `ConsolidatedGraphMemory` class."""

from __future__ import annotations

from memlab.config import MemoryConfig
from memlab.llm.base import LLM
from memlab.memory.base import MemoryContext, MemorySystem, estimate_tokens
from memlab.memory.graph.extract import extract_session
from memlab.memory.graph.resolve import USER_NODE_ID, normalize_alias
from memlab.memory.graph.store import GraphStore
from memlab.retrieval.bm25 import tokenize
from memlab.schemas import GraphEntity, GraphFact, GraphState, Session
from memlab.textmatch import contains_form


def match_entities_in_query(state: GraphState, query: str) -> list[GraphEntity]:
    matched: list[GraphEntity] = []
    for ent in state.entities:
        if ent.id == USER_NODE_ID:
            continue
        candidates = [ent.canonical, *ent.aliases]
        if any(contains_form(query, c) for c in candidates if normalize_alias(c)):
            matched.append(ent)
    return matched


def _format_entity_header(ent: GraphEntity) -> str:
    if ent.id == USER_NODE_ID:
        return "Entity: user"
    other = [a for a in ent.aliases if normalize_alias(a) != normalize_alias(ent.canonical)]
    alias_str = f" (also referred to as: {', '.join(other)})" if other else ""
    return f"Entity: {ent.canonical}{alias_str}"


def _format_fact_line(fact: GraphFact, ent: GraphEntity) -> str:
    subj = "user" if ent.id == USER_NODE_ID else ent.canonical
    date = fact.valid_from[:10] if fact.valid_from else "unknown"
    if fact.status == "current":
        return f"- [CURRENT as of {date}] {subj} | {fact.predicate}: {fact.object}"
    end = fact.valid_to[:10] if fact.valid_to else "later"
    return f"- [SUPERSEDED: DO NOT USE AS CURRENT | valid {date}..{end}] {subj} | {fact.predicate}: {fact.object}"


def retrieve_from_graph(
    state: GraphState,
    query: str,
    *,
    budget_tokens: int = 4000,
    include_history: bool = True,
    max_facts: int = 60,
) -> MemoryContext:
    if not state.entities and not state.facts:
        return MemoryContext(
            system="consolidated_graph",
            text="",
            tokens=0,
            trace={"matched_entities": [], "facts_returned": 0},
        )

    by_id = {e.id: e for e in state.entities}
    matched_people = match_entities_in_query(state, query)
    matched_ids = {e.id for e in matched_people}
    q_tokens = set(tokenize(query))

    def score_fact(f: GraphFact) -> tuple[int, int, int, str]:
        # Higher priority for:
        # 1. Active (`current`) facts over `superseded`
        # 2. Facts belonging to an entity explicitly mentioned in the query (or user if no person matched)
        # 3. Lexical overlap between query tokens and predicate/object tokens
        # 4. Recency (`last_confirmed` / `valid_from` ISO timestamp string)
        is_current = 1 if f.status == "current" else 0
        if matched_ids:
            entity_hit = 2 if f.subject in matched_ids else (1 if f.subject == USER_NODE_ID else 0)
        else:
            entity_hit = 2 if f.subject == USER_NODE_ID else 1
        f_tokens = set(tokenize(f"{f.predicate.replace('_', ' ')} {f.object}"))
        overlap = len(q_tokens & f_tokens)
        return (entity_hit, is_current, overlap, f.last_confirmed or f.valid_from)

    candidates = [f for f in state.facts if f.status == "current" or (include_history and f.status == "superseded")]
    candidates.sort(key=score_fact, reverse=True)
    candidates = candidates[:max_facts]

    # Group chosen facts by subject while keeping entity priority order
    ordered_subjects: list[str] = []
    for f in candidates:
        if f.subject not in ordered_subjects and f.subject in by_id:
            ordered_subjects.append(f.subject)

    blocks: list[str] = []
    used = 0
    returned_fact_ids: list[str] = []
    for sid in ordered_subjects:
        ent = by_id[sid]
        subj_facts = [f for f in candidates if f.subject == sid]
        # Render current facts first (newest first), then superseded history
        subj_facts.sort(
            key=lambda f: (1 if f.status == "current" else 0, f.last_confirmed or f.valid_from),
            reverse=True,
        )
        lines = [_format_entity_header(ent)]
        for f in subj_facts:
            line = _format_fact_line(f, ent)
            cand_block = "\n".join([*lines, line])
            if used + estimate_tokens(cand_block) > budget_tokens:
                break
            lines.append(line)
            returned_fact_ids.append(f.id)
        if len(lines) > 1:
            block = "\n".join(lines)
            blocks.append(block)
            used += estimate_tokens(block)

    text = "\n\n".join(blocks)
    return MemoryContext(
        system="consolidated_graph",
        text=text,
        tokens=estimate_tokens(text),
        trace={
            "matched_entities": [e.id for e in matched_people],
            "facts_returned": len(returned_fact_ids),
            "fact_ids": returned_fact_ids,
        },
    )


class ConsolidatedGraphMemory(MemorySystem):
    name = "consolidated_graph"

    def __init__(self, cfg: MemoryConfig, extractor_llm: LLM):
        self.cfg = cfg
        self.extractor_llm = extractor_llm
        self.store = GraphStore()

    def ingest_session(self, session: Session) -> None:
        extraction = extract_session(
            self.extractor_llm,
            session,
            self.store.state,
            max_tokens=self.cfg.extract_max_tokens,
        )
        self.store.apply(extraction, session_id=session.session_id, timestamp=session.timestamp)

    def retrieve(self, query: str) -> MemoryContext:
        return retrieve_from_graph(
            self.store.state,
            query,
            budget_tokens=self.cfg.budget_tokens,
            include_history=self.cfg.graph_include_history,
            max_facts=self.cfg.graph_max_facts,
        )
