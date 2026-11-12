"""Seeded ground truth: persona (people, aliases, attribute values) and the session timeline.

Everything here is a pure function of (seed, persona index, SimConfig). No LLM calls.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from memlab.config import SimConfig
from memlab.schemas import GTEntity, GTFact, Persona, Timeline, TimelineEvent, TimelineSession, UserProfile
from memlab.sim import catalog
from memlab.sim.catalog import ATTRIBUTES, Attribute

MAX_EVENTS_PER_SESSION = 4
PRONOUN_PROB = 0.2
MENTION_OLD_PROB = 0.5


def rng_for(*parts: object) -> random.Random:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return random.Random(int(digest[:16], 16))


@dataclass
class _Chain:
    subject: str  # "user" | entity_id
    attribute: Attribute
    values: list[str]
    sessions: list[int] = field(default_factory=list)


def _draft_people(rng: random.Random, cfg: SimConfig) -> list[GTEntity]:
    relations = rng.sample(sorted(catalog.RELATIONS), k=min(cfg.n_people, len(catalog.RELATIONS)))
    names = sorted(catalog.PERSON_NAMES)
    rng.shuffle(names)
    used_tokens: set[str] = set()
    people: list[GTEntity] = []
    for i, rel in enumerate(relations, start=1):
        rel_aliases, pronouns = catalog.RELATIONS[rel]
        for name in names:
            pronoun, nick = catalog.PERSON_NAMES[name]
            tokens = {name.lower(), (nick or "").lower()} - {""}
            if pronoun in pronouns and not (tokens & used_tokens):
                break
        else:  # pragma: no cover - pools are large enough for the configured sizes
            raise RuntimeError("ran out of compatible names")
        names.remove(name)
        used_tokens |= tokens
        people.append(
            GTEntity(
                entity_id=f"e{i}",
                canonical_name=name,
                relation=rel,
                relation_aliases=list(rel_aliases),
                name_aliases=[name] + ([nick] if nick else []),
                pronoun=pronoun,
            )
        )
    return people


def _draft_chains(rng: random.Random, cfg: SimConfig, people: list[GTEntity]) -> list[_Chain]:
    chains: list[_Chain] = []
    user_attrs = rng.sample(catalog.USER_ATTRIBUTES, k=min(cfg.n_user_attributes, len(catalog.USER_ATTRIBUTES)))
    for attr in user_attrs:
        chains.append(_Chain("user", attr, [rng.choice(sorted(attr.values))]))
    used_values: dict[str, set[str]] = {}
    for p in people:
        k = min(cfg.attributes_per_person, len(catalog.PERSON_ATTRIBUTES))
        for attr in rng.sample(catalog.PERSON_ATTRIBUTES, k=k):
            pool = sorted(set(attr.values) - used_values.setdefault(attr.key, set())) or sorted(attr.values)
            v = rng.choice(pool)
            used_values[attr.key].add(v)
            chains.append(_Chain(p.entity_id, attr, [v]))

    changeable = [c for c in chains if c.attribute.changeable]
    n_change = round(cfg.change_fraction * len(changeable))
    if cfg.change_fraction > 0 and changeable:
        n_change = max(1, n_change)
    changed = rng.sample(changeable, k=n_change)
    n_double = round(cfg.double_change_fraction * len(changed))
    doubles = set(map(id, rng.sample(changed, k=n_double)))
    for c in changed:
        for _ in range(2 if id(c) in doubles else 1):
            options = sorted(set(c.attribute.values) - {c.values[-1]} - set(c.values))
            options = options or sorted(set(c.attribute.values) - {c.values[-1]})
            c.values.append(rng.choice(options))
    return chains


class _Load:
    def __init__(self, content_sessions: list[int]):
        self.content = sorted(content_sessions)
        self.count = {s: 0 for s in self.content}

    def pick(self, rng: random.Random, lo: int, hi: int) -> int | None:
        cands = [s for s in self.content if lo <= s <= hi]
        if not cands:
            return None
        free = [s for s in cands if self.count[s] < MAX_EVENTS_PER_SESSION] or cands
        s = rng.choice(free)
        self.count[s] += 1
        return s


def generate_ground_truth(seed: int, index: int, cfg: SimConfig) -> tuple[Persona, Timeline]:
    persona_id = f"s{seed}_p{index}"
    rng = rng_for("persona", seed, index)
    S = cfg.n_sessions
    gap = cfg.min_change_gap

    user = UserProfile(
        name=rng.choice(catalog.USER_NAMES),
        occupation=rng.choice(catalog.OCCUPATIONS),
        city=rng.choice(catalog.USER_CITIES),
    )
    people = _draft_people(rng, cfg)
    chains = _draft_chains(rng, cfg, people)

    n_distractor = round(cfg.distractor_fraction * S)
    distractors = set(rng.sample(range(2, S + 1), k=min(n_distractor, S - 1)))
    load = _Load([s for s in range(1, S + 1) if s not in distractors])

    # --- schedule fact versions -------------------------------------------------------------
    for c in chains:
        k = len(c.values)
        upper = min(S - gap * (k - 1), math.ceil((0.4 if k > 1 else 0.6) * S))
        i0 = load.pick(rng, 1, max(1, upper))
        if i0 is None:  # pragma: no cover
            raise RuntimeError("no content session available for an introduction")
        c.sessions = [i0]
        for j in range(1, k):
            remaining = k - 1 - j
            s = load.pick(rng, c.sessions[-1] + gap, S - gap * remaining)
            if s is None:
                c.values = c.values[: len(c.sessions)]  # not enough room: drop remaining changes
                break
            c.sessions.append(s)

    # --- materialise GT facts -----------------------------------------------------------------
    facts: list[GTFact] = []
    chain_facts: list[list[GTFact]] = []
    n = 0
    for c in chains:
        versions: list[GTFact] = []
        for j, (value, sess) in enumerate(zip(c.values, c.sessions, strict=True)):
            n += 1
            versions.append(
                GTFact(
                    fact_id=f"f{n:02d}",
                    chain_id=f"{c.subject}:{c.attribute.key}",
                    subject=c.subject,
                    attribute=c.attribute.key,
                    value=value,
                    surface_forms=list(c.attribute.values[value]),
                    valid_from_session=sess,
                    supersedes=versions[j - 1].fact_id if j else None,
                )
            )
        for a, b in zip(versions, versions[1:], strict=False):
            a.valid_to_session, a.superseded_by = b.valid_from_session, b.fact_id
        facts.extend(versions)
        chain_facts.append(versions)

    events_by_session: dict[int, list[TimelineEvent]] = {s: [] for s in range(1, S + 1)}
    people_by_id = {p.entity_id: p for p in people}

    def person_ref(entity_id: str) -> tuple[str, str | None]:
        p = people_by_id[entity_id]
        if rng.random() < PRONOUN_PROB:
            return p.pronoun, rng.choice(p.aliases)
        return rng.choice(p.aliases), None

    def add_fact_event(kind: str, f: GTFact, session: int, supersedes: str | None = None) -> None:
        ev = dict(type=kind, fact_id=f.fact_id, supersedes=supersedes)
        if kind == "change":
            ev["mention_old"] = rng.random() < MENTION_OLD_PROB
        if f.subject != "user":
            alias, antecedent = person_ref(f.subject)
            ev.update(entity_id=f.subject, alias_used=alias, antecedent_alias=antecedent)
        events_by_session[session].append(TimelineEvent(event_id="", **ev))

    for versions in chain_facts:
        for j, f in enumerate(versions):
            add_fact_event("introduce" if j == 0 else "change", f, f.valid_from_session, f.supersedes)
            # restatements of this version, strictly inside its validity window
            hi = (f.valid_to_session - 1) if f.valid_to_session else S
            n_restate = rng.randint(0, cfg.max_restates_per_version)
            for _ in range(n_restate):
                s = load.pick(rng, f.valid_from_session + 1, hi)
                if s is not None:
                    add_fact_event("restate", f, s)

    # --- alias bridges: link consecutive aliases of each person ------------------------------
    for p in people:
        aliases = list(p.aliases)
        rng.shuffle(aliases)
        for a, b in zip(aliases, aliases[1:], strict=False):
            s = load.pick(rng, 2, max(2, math.ceil(0.75 * S)))
            if s is not None:
                events_by_session[s].append(
                    TimelineEvent(type="alias_bridge", event_id="", entity_id=p.entity_id, bridge_aliases=[a, b])
                )

    # --- timestamps, filler, event ids ------------------------------------------------------
    t = datetime.fromisoformat(cfg.start_date).replace(tzinfo=UTC)
    sessions: list[TimelineSession] = []
    for s in range(1, S + 1):
        t = t + timedelta(days=rng.randint(1, 4))
        ts = t.replace(hour=rng.randint(8, 21), minute=rng.choice([0, 15, 30, 45]))
        evs = events_by_session[s]
        for k, ev in enumerate(evs):
            ev.event_id = f"{persona_id}_s{s:02d}_e{k}"
        n_filler = 2 if (s in distractors or not evs) else 1
        sessions.append(
            TimelineSession(
                persona_id=persona_id,
                session=s,
                timestamp=ts.isoformat().replace("+00:00", "Z"),
                events=evs,
                filler_topics=rng.sample(catalog.FILLER_TOPICS, k=n_filler),
            )
        )

    persona = Persona(persona_id=persona_id, seed=seed, user=user, entities=people, facts=facts)
    return persona, Timeline(persona_id=persona_id, seed=seed, sessions=sessions)


def attribute_of(fact: GTFact) -> Attribute:
    return ATTRIBUTES[fact.attribute]
