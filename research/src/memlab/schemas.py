"""Pydantic models for every on-disk schema (see implementation plan section 2).

Ground-truth models (Persona, GTFact, TimelineEvent, ...) are produced from the seed alone.
The memory-graph models (GraphState, ...) are the schema shared with /web.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION = 1

# --------------------------------------------------------------------------- ground truth


class UserProfile(BaseModel):
    name: str
    occupation: str
    city: str


class GTEntity(BaseModel):
    entity_id: str
    type: Literal["person"] = "person"
    canonical_name: str
    relation: str
    relation_aliases: list[str]  # e.g. ["my sister"]
    name_aliases: list[str]  # e.g. ["Priya", "Pri"]
    pronoun: str

    @property
    def aliases(self) -> list[str]:
        """All non-pronoun aliases."""
        return [*self.relation_aliases, *self.name_aliases]


class GTFact(BaseModel):
    fact_id: str
    chain_id: str  # (subject, attribute); versions of the same chain supersede each other
    subject: str  # "user" or an entity_id
    attribute: str
    value: str
    cardinality: Literal["single"] = "single"
    surface_forms: list[str]
    valid_from_session: int
    valid_to_session: int | None = None
    supersedes: str | None = None
    superseded_by: str | None = None


class Persona(BaseModel):
    schema_version: int = SCHEMA_VERSION
    persona_id: str
    seed: int
    user: UserProfile
    entities: list[GTEntity]
    facts: list[GTFact]

    def fact(self, fact_id: str) -> GTFact:
        for f in self.facts:
            if f.fact_id == fact_id:
                return f
        raise KeyError(fact_id)

    def entity(self, entity_id: str) -> GTEntity:
        for e in self.entities:
            if e.entity_id == entity_id:
                return e
        raise KeyError(entity_id)


EventType = Literal["introduce", "restate", "change", "alias_bridge"]


class TimelineEvent(BaseModel):
    type: EventType
    event_id: str
    fact_id: str | None = None
    supersedes: str | None = None
    mention_old: bool = False  # change events: user explicitly mentions the previous value
    entity_id: str | None = None
    alias_used: str | None = None  # how the person is referred to (may be a pronoun)
    antecedent_alias: str | None = None  # set when alias_used is a pronoun
    bridge_aliases: list[str] = Field(default_factory=list)  # alias_bridge: aliases stated as the same person


class TimelineSession(BaseModel):
    persona_id: str
    session: int  # 1-based
    timestamp: str  # ISO-8601 UTC
    events: list[TimelineEvent]
    filler_topics: list[str]


class Timeline(BaseModel):
    schema_version: int = SCHEMA_VERSION
    persona_id: str
    seed: int
    sessions: list[TimelineSession]


# --------------------------------------------------------------------------- generated sessions


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    text: str


class GenerationInfo(BaseModel):
    model: str
    provider: str
    attempts: int
    cache_keys: list[str] = Field(default_factory=list)


class Session(BaseModel):
    schema_version: int = SCHEMA_VERSION
    session_id: str
    persona_id: str
    index: int
    timestamp: str
    turns: list[Turn]
    realization: dict[str, bool]  # event_id -> realized?
    realization_notes: dict[str, str] = Field(default_factory=dict)
    generation: GenerationInfo


# --------------------------------------------------------------------------- probes

ProbeType = Literal["current_preference", "changed_preference", "stale_fact_avoidance", "alias_resolution"]


class Gold(BaseModel):
    accept: list[str]  # surface forms of the correct (current) value
    reject: list[str]  # surface forms of every other value of the attribute
    stale: list[str] = Field(default_factory=list)  # forms of superseded values (subset of reject)
    value: str
    stale_values: list[str] = Field(default_factory=list)
    alias_in_question: str | None = None
    mention_aliases: list[str] = Field(default_factory=list)


class Probe(BaseModel):
    schema_version: int = SCHEMA_VERSION
    probe_id: str
    persona_id: str
    seed: int
    type: ProbeType
    asked_after_session: int
    question: str
    target_fact_id: str
    depends_on: list[str]
    gold: Gold


class ExcludedProbe(BaseModel):
    persona_id: str
    chain_id: str
    asked_after_session: int
    reason: str


# --------------------------------------------------------------------------- memory graph (shared with /web)

EntityType = Literal["user", "person", "place", "organization", "thing", "other"]
FactStatus = Literal["current", "superseded", "retracted"]


class GraphEntity(BaseModel):
    id: str
    type: EntityType
    canonical: str
    aliases: list[str]
    first_seen: str
    last_seen: str


class GraphFact(BaseModel):
    id: str
    subject: str
    predicate: str
    object: str
    cardinality: Literal["single", "multi"]
    status: FactStatus
    valid_from: str
    valid_to: str | None = None
    superseded_by: str | None = None
    source_session: str
    last_confirmed: str


class GraphMerge(BaseModel):
    from_: str = Field(alias="from")
    into: str
    at: str
    reason: str

    model_config = {"populate_by_name": True}


class GraphCounters(BaseModel):
    entity: int = 0
    fact: int = 0


class GraphState(BaseModel):
    schema_version: int = SCHEMA_VERSION
    entities: list[GraphEntity] = Field(default_factory=list)
    facts: list[GraphFact] = Field(default_factory=list)
    merges: list[GraphMerge] = Field(default_factory=list)
    redirects: dict[str, str] = Field(default_factory=dict)  # merged-away id -> surviving id
    counters: GraphCounters = Field(default_factory=GraphCounters)


# Extraction / consolidation ops (LLM output, applied deterministically). Same shape in /web.


class ExtractedEntity(BaseModel):
    ref: str
    name: str
    type: EntityType = "person"
    aliases: list[str] = Field(default_factory=list)
    matches_existing: str | None = None


class AliasLink(BaseModel):
    alias: str
    same_as: str


class ExtractedFact(BaseModel):
    subject: str  # "user", an extracted ref, an existing entity id, or an alias
    predicate: str
    object: str
    negated: bool = False


class Extraction(BaseModel):
    entities: list[ExtractedEntity] = Field(default_factory=list)
    alias_links: list[AliasLink] = Field(default_factory=list)
    facts: list[ExtractedFact] = Field(default_factory=list)
