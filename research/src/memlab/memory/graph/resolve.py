"""Deterministic entity resolution and alias merging on GraphState.

Rules (mirrored in web/lib/graph.ts and verified by fixtures/graph_ops/*.json):
- Node `n0` is always the `user` entity (aliases: `["user", "i", "me", "myself"]`).
- `user` is never merged with another entity.
- Alias comparisons use `normalize_alias`: lowercase, trim, collapse whitespace, strip leading
  possessive determiner only when matching against non-relational names is NOT done (we keep
  "my sister" as "my sister" so relational aliases stay distinct per relation).
- When two non-user entities are merged, the lower-numbered id (`n1` < `n2`) survives:
  - `aliases` becomes the deduplicated union (case-preserving first-seen order).
  - `first_seen` is `min(a.first_seen, b.first_seen)` and `last_seen` is `max(a.last_seen, b.last_seen)`.
  - If `surviving.canonical` is a relational phrase (starts with `"my "`) and the absorbed node's
    `canonical` is a proper name (does not start with `"my "`), `surviving.canonical` is upgraded
    to the proper name.
  - All facts with `subject == absorbed.id` are re-pointed to `surviving.id`.
  - `redirects[absorbed.id] = surviving.id` (transitively flattened).
  - A `GraphMerge` record is appended.
  - Merging a node with itself is a no-op (idempotent).
- Relational aliases ("my coworker") are weak evidence, because several people can share a role:
  - A shared relational alias only identifies two nodes if their proper names are compatible
    (`names_compatible`: equal, one contained in the other, or a common nickname) or if one side has
    no proper name yet. Otherwise the people stay separate and each keeps the alias.
  - A relational alias held by several nodes refers to the most recently seen one.
  - Shared proper names, `matches_existing` ids, and links between two proper names always identify.
"""

from __future__ import annotations

import re

from memlab.schemas import AliasLink, EntityType, ExtractedEntity, GraphEntity, GraphMerge, GraphState

USER_NODE_ID = "n0"
USER_ALIASES = ("user", "i", "me", "myself")
_WS = re.compile(r"\s+")


def normalize_alias(alias: str) -> str:
    s = _WS.sub(" ", alias.strip().lower())
    if s.endswith("'s"):
        s = s[:-2].strip()
    elif s.endswith("\u2019s"):
        s = s[:-2].strip()
    return s


def _entity_num(entity_id: str) -> int:
    if entity_id.startswith("n") and entity_id[1:].isdigit():
        return int(entity_id[1:])
    return 10**9


def ensure_user_node(state: GraphState, timestamp: str) -> GraphEntity:
    for e in state.entities:
        if e.id == USER_NODE_ID:
            e.last_seen = max(e.last_seen, timestamp)
            return e
    user_ent = GraphEntity(
        id=USER_NODE_ID,
        type="user",
        canonical="user",
        aliases=["user"],
        first_seen=timestamp,
        last_seen=timestamp,
    )
    state.entities.insert(0, user_ent)
    return user_ent


def resolve_redirect(state: GraphState, entity_id: str) -> str:
    seen: set[str] = set()
    cur = entity_id
    while cur in state.redirects and cur not in seen:
        seen.add(cur)
        cur = state.redirects[cur]
    return cur


def _entities_with_alias(state: GraphState, alias: str) -> list[GraphEntity]:
    """All entities known by `alias`, most recently seen first (ties: newest id first)."""
    norm = normalize_alias(alias)
    if not norm:
        return []
    found = [e for e in state.entities if any(normalize_alias(a) == norm for a in (e.canonical, *e.aliases))]
    return sorted(found, key=lambda e: (e.last_seen, _entity_num(e.id)), reverse=True)


def _find_entity_by_id(state: GraphState, entity_id: str) -> GraphEntity | None:
    target_id = resolve_redirect(state, entity_id.strip())
    return next((e for e in state.entities if e.id == target_id), None)


def find_entity_by_alias(state: GraphState, alias: str) -> GraphEntity | None:
    norm = normalize_alias(alias)
    if not norm:
        return None
    if norm in USER_ALIASES:
        return _find_entity_by_id(state, USER_NODE_ID)
    # Also support direct node id lookup (or redirected node id)
    by_id = _find_entity_by_id(state, alias)
    if by_id is not None:
        return by_id
    holders = _entities_with_alias(state, alias)
    return holders[0] if holders else None


def _add_aliases(entity: GraphEntity, new_aliases: list[str]) -> None:
    existing = {normalize_alias(a) for a in entity.aliases}
    for raw in new_aliases:
        cleaned = _WS.sub(" ", raw.strip())
        norm = normalize_alias(cleaned)
        if not norm or norm in USER_ALIASES or norm in existing:
            continue
        entity.aliases.append(cleaned)
        existing.add(norm)


def _is_relational(name: str) -> bool:
    return normalize_alias(name).startswith("my ")


def _proper_names(names: list[str]) -> list[str]:
    return [n for n in names if normalize_alias(n) and not _is_relational(n)]


# Common English nicknames that are not contained in the full name ("Liz" in "Elizabeth" needs no entry).
_NICKNAMES: dict[str, tuple[str, ...]] = {
    "andrew": ("drew", "andy"),
    "anthony": ("tony",),
    "catherine": ("kate", "katie", "cathy"),
    "charles": ("charlie", "chuck"),
    "edward": ("ed", "ted", "ned"),
    "elizabeth": ("betty", "lizzie", "libby"),
    "james": ("jim", "jimmy", "jamie"),
    "jennifer": ("jenny",),
    "john": ("jack", "johnny"),
    "katherine": ("kate", "katie", "kathy"),
    "lawrence": ("larry",),
    "margaret": ("maggie", "meg", "peggy"),
    "michael": ("mike", "mikey"),
    "richard": ("rick", "dick"),
    "robert": ("bob", "bobby", "robbie"),
    "stephen": ("steve",),
    "steven": ("steve",),
    "susan": ("suzie",),
    "theodore": ("ted", "teddy"),
    "william": ("bill", "billy", "willie"),
}


def _tokens_compatible(a: str, b: str) -> bool:
    short, full = sorted((a, b), key=len)
    if not short or full.startswith(short) or (len(short) >= 3 and short in full):
        return True
    return b in _NICKNAMES.get(a, ()) or a in _NICKNAMES.get(b, ())


def names_compatible(names_a: list[str], names_b: list[str]) -> bool:
    """Could these name lists describe one person? Unnamed ("my coworker") is compatible with anyone."""
    proper_a, proper_b = _proper_names(names_a), _proper_names(names_b)
    if not proper_a or not proper_b:
        return True

    def tokens(name: str) -> list[str]:
        return normalize_alias(name).replace(".", "").split(" ")

    return any(
        all(_tokens_compatible(x, y) for x, y in zip(tokens(a), tokens(b), strict=False))
        for a in proper_a
        for b in proper_b
    )


def _compatible_holder(state: GraphState, alias: str, names: list[str]) -> GraphEntity | None:
    """Most recently seen entity with `alias` whose proper names do not contradict `names`."""
    return next(
        (e for e in _entities_with_alias(state, alias) if names_compatible(names, [e.canonical, *e.aliases])),
        None,
    )


def upsert_entity(
    state: GraphState,
    name: str,
    entity_type: EntityType,
    aliases: list[str],
    timestamp: str,
    matches_existing: str | None = None,
) -> GraphEntity:
    ensure_user_node(state, timestamp)
    names = [name, *aliases]
    all_candidates = [c for c in [matches_existing, *names] if c]
    if any(normalize_alias(c) in USER_ALIASES for c in all_candidates):
        return ensure_user_node(state, timestamp)

    matched_nodes: list[GraphEntity] = []

    def add_match(found: GraphEntity | None) -> None:
        if found is not None and found.id != USER_NODE_ID and all(found.id != m.id for m in matched_nodes):
            matched_nodes.append(found)

    # Strong evidence first: an explicit node id, then proper names
    if matches_existing:
        add_match(_find_entity_by_id(state, matches_existing))
        if not matched_nodes and _entity_num(matches_existing.strip()) == 10**9:
            names.append(matches_existing)  # the model gave a name instead of an id
    for cand in _proper_names(names):
        add_match(find_entity_by_alias(state, cand))
    # Weak evidence: a relational alias only matches someone whose proper names do not contradict
    for cand in names:
        if _is_relational(cand):
            known = [*names, *(a for m in matched_nodes for a in (m.canonical, *m.aliases))]
            add_match(_compatible_holder(state, cand, known))

    if not matched_nodes:
        state.counters.entity += 1
        ent_id = f"n{state.counters.entity}"
        canonical = _WS.sub(" ", name.strip()) or ent_id
        ent = GraphEntity(
            id=ent_id,
            type="person" if entity_type == "user" else entity_type,
            canonical=canonical,
            aliases=[],
            first_seen=timestamp,
            last_seen=timestamp,
        )
        _add_aliases(ent, [canonical, *aliases])
        state.entities.append(ent)
        return ent

    primary = matched_nodes[0]
    for other in matched_nodes[1:]:
        primary = merge_entities(state, primary.id, other.id, timestamp, reason="shared_alias_in_upsert")

    cleaned_name = _WS.sub(" ", name.strip())
    if cleaned_name and _is_relational(primary.canonical) and not _is_relational(cleaned_name):
        primary.canonical = cleaned_name
    _add_aliases(primary, [cleaned_name, *aliases])
    primary.last_seen = max(primary.last_seen, timestamp)
    return primary


def merge_entities(
    state: GraphState,
    id_a: str,
    id_b: str,
    timestamp: str,
    reason: str = "alias_assertion",
) -> GraphEntity:
    target_a = resolve_redirect(state, id_a)
    target_b = resolve_redirect(state, id_b)
    by_id = {e.id: e for e in state.entities}
    if target_a not in by_id or target_b not in by_id:
        raise KeyError(f"cannot merge unknown entity ids: {id_a!r} -> {target_a!r}, {id_b!r} -> {target_b!r}")
    if target_a == target_b:
        return by_id[target_a]
    if target_a == USER_NODE_ID or target_b == USER_NODE_ID:
        # Never merge user with another entity
        return by_id[target_a if target_a != USER_NODE_ID else target_b]

    if _entity_num(target_a) <= _entity_num(target_b):
        keep_id, drop_id = target_a, target_b
    else:
        keep_id, drop_id = target_b, target_a

    keep = by_id[keep_id]
    drop = by_id[drop_id]

    if _is_relational(keep.canonical) and not _is_relational(drop.canonical):
        keep.canonical = drop.canonical
    _add_aliases(keep, [drop.canonical, *drop.aliases])
    keep.first_seen = min(keep.first_seen, drop.first_seen)
    keep.last_seen = max(keep.last_seen, drop.last_seen, timestamp)

    state.entities = [e for e in state.entities if e.id != drop_id]
    for f in state.facts:
        if f.subject == drop_id:
            f.subject = keep_id

    state.redirects[drop_id] = keep_id
    for k, v in list(state.redirects.items()):
        if v == drop_id:
            state.redirects[k] = keep_id

    state.merges.append(GraphMerge(**{"from": drop_id, "into": keep_id, "at": timestamp, "reason": reason}))
    return keep


def apply_alias_link(state: GraphState, alias: str, same_as: str, timestamp: str) -> GraphEntity | None:
    a_clean = _WS.sub(" ", alias.strip())
    b_clean = _WS.sub(" ", same_as.strip())
    if not a_clean or not b_clean:
        return None
    if normalize_alias(a_clean) in USER_ALIASES or normalize_alias(b_clean) in USER_ALIASES:
        return None

    # Resolve proper names first, then relational aliases among people compatible with that name
    a_rel, b_rel = _is_relational(a_clean), _is_relational(b_clean)
    ent_a = find_entity_by_alias(state, a_clean) if not a_rel or b_rel else None
    ent_b = find_entity_by_alias(state, b_clean) if not b_rel or a_rel else None
    if a_rel and not b_rel:
        ent_a = _compatible_holder(state, a_clean, [b_clean, *([ent_b.canonical, *ent_b.aliases] if ent_b else [])])
    elif b_rel and not a_rel:
        ent_b = _compatible_holder(state, b_clean, [a_clean, *([ent_a.canonical, *ent_a.aliases] if ent_a else [])])
    elif a_rel and b_rel and ent_a is not None and ent_b is not None:
        # "my coworker" = "my best friend": pick the most recent pair that can be one person
        ent_a, ent_b = next(
            (
                (x, y)
                for x in _entities_with_alias(state, a_clean)
                for y in _entities_with_alias(state, b_clean)
                if names_compatible([x.canonical, *x.aliases], [y.canonical, *y.aliases])
            ),
            (None, None),
        )
        if ent_a is None:
            return None

    if ent_a is not None and ent_b is not None:
        merged = merge_entities(state, ent_a.id, ent_b.id, timestamp, reason="alias_assertion")
        _add_aliases(merged, [a_clean, b_clean])
        return merged
    if ent_a is not None:
        if _is_relational(ent_a.canonical) and not _is_relational(b_clean):
            ent_a.canonical = b_clean
        _add_aliases(ent_a, [a_clean, b_clean])
        ent_a.last_seen = max(ent_a.last_seen, timestamp)
        return ent_a
    if ent_b is not None:
        if _is_relational(ent_b.canonical) and not _is_relational(a_clean):
            ent_b.canonical = a_clean
        _add_aliases(ent_b, [a_clean, b_clean])
        ent_b.last_seen = max(ent_b.last_seen, timestamp)
        return ent_b
    # Neither exists yet: create one person entity uniting both aliases
    canonical = b_clean if (_is_relational(a_clean) and not _is_relational(b_clean)) else a_clean
    return upsert_entity(state, canonical, "person", [a_clean, b_clean], timestamp)


def resolve_extracted_entities(
    state: GraphState,
    entities: list[ExtractedEntity],
    timestamp: str,
    alias_links: list[AliasLink] | None = None,
) -> dict[str, str]:
    """Upsert extracted entities and return a map from `ref` (and aliases) to resolved entity id."""
    linked_names: dict[str, list[str]] = {}
    for link in alias_links or []:
        for role, other in ((link.alias, link.same_as), (link.same_as, link.alias)):
            if _is_relational(role) and _proper_names([other]):
                linked_names.setdefault(normalize_alias(role), []).append(other)

    refs: dict[str, str] = {"user": USER_NODE_ID}
    by_alias: dict[str, str] = {}
    for item in entities:
        name, aliases = item.name, list(item.aliases)
        roles = [n for n in (name, *aliases) if _is_relational(n)]
        if roles and not item.matches_existing and not _proper_names([name, *aliases]):
            # "my coworker" is linked to "Carol" in this session, but is so far only known as Bob:
            # resolve it as Carol instead of attaching Carol's facts to Bob.
            hints = [h for r in roles for h in linked_names.get(normalize_alias(r), [])]
            if (
                hints
                and any(_entities_with_alias(state, r) for r in roles)
                and not any(_compatible_holder(state, r, hints) for r in roles)
            ):
                name, aliases = hints[0], [*roles, *hints[1:]]
        ent = upsert_entity(
            state,
            name=name,
            entity_type=item.type,
            aliases=aliases,
            timestamp=timestamp,
            matches_existing=item.matches_existing,
        )
        if item.ref:
            refs[item.ref] = ent.id
            refs[normalize_alias(item.ref)] = ent.id
        for alias in (name, *aliases):
            by_alias.setdefault(normalize_alias(alias), ent.id)
    return {**by_alias, **refs}
