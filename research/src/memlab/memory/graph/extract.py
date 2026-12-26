"""LLM-based session-to-graph extraction with schema validation."""

from __future__ import annotations

import re

from memlab.llm.base import LLM, Message, parse_json_loose
from memlab.memory.graph.predicates import PREDICATE_CARDINALITY, canonical_predicate
from memlab.schemas import (
    AliasLink,
    ExtractedEntity,
    ExtractedFact,
    Extraction,
    GraphState,
    Session,
)

EXTRACT_SYSTEM = """TASK: extract
You extract personal entities, alias links, and structured facts about the user and the people they \
mention from a single conversation transcript.
Output ONLY a JSON object with this schema:
{
  "entities": [
    {"ref": "e1", "name": "Priya", "type": "person", "aliases": ["Priya", "my sister"], "matches_existing": "n1" | null}
  ],
  "alias_links": [
    {"alias": "my sister", "same_as": "Priya"}
  ],
  "facts": [
    {"subject": "user" | "e1" | "my sister", "predicate": "prefers_meeting_time", "object": "afternoon", "negated": false}
  ]
}

Allowed predicates (use these exact names whenever applicable):
- user preferences/routines: prefers_meeting_time, follows_diet, prefers_drink, main_exercise, \
commute_mode, work_music, prefers_vacation, prefers_contact
- person attributes: favorite_cuisine, lives_in, works_as, main_hobby, allergic_to
- general: likes, dislikes

Rules:
- Only extract facts stated by the USER (never assistant suggestions unless the user confirms them).
- If the user states that a preference or fact has changed (e.g. "now I prefer afternoon meetings, used to be morning"), \
extract ONLY the NEW current value ("afternoon") with negated=false. The graph store automatically marks the prior \
value as superseded.
- If the user refers to the same person by two aliases in the conversation (e.g. "my sister, Priya" or \
"Priya (my sister)"), emit an entry in `alias_links` linking those two strings.
- Set `matches_existing` only when it is the same person, including under a nickname. Sharing a role is not enough: \
two coworkers with different names are two separate entities.
- For a predicate outside the allowed list, earlier values are kept. If the user says a new value replaces an old one, \
also emit the old value with negated=true.
- Resolve pronouns ("she", "he", "they") to the person alias introduced earlier in the same conversation.
"""


def _existing_entities_summary(state: GraphState) -> str:
    non_user = [e for e in state.entities if e.id != "n0"]
    if not non_user:
        return "None yet."
    lines = [f"- {e.id}: canonical={e.canonical!r}, aliases={e.aliases}" for e in non_user]
    return "\n".join(lines)


def build_extract_messages(session: Session, state: GraphState) -> list[Message]:
    transcript = "\n".join(f"{t.role.upper()}: {t.text}" for t in session.turns)
    preds = ", ".join(sorted(PREDICATE_CARDINALITY))
    user_msg = f"""Session ID: {session.session_id}
Date: {session.timestamp[:10]}

Existing known entities in the graph:
{_existing_entities_summary(state)}

Allowed predicates: {preds}

Conversation transcript:
{transcript}"""
    return [{"role": "system", "content": EXTRACT_SYSTEM}, {"role": "user", "content": user_msg}]


# Template patterns emitted by FakeLLM's `template_session` so offline smoke runs exercise the full pipeline.
_BRIDGE_RE = re.compile(r"^Quick note:\s*(.+?)\s+is\s+(.+?)\.$", re.IGNORECASE)
_FACT_RE = re.compile(
    r"^(?:Update, this changed:\s*)?(.+?)\s+-\s+(.+?):\s+(.+?)\.$",
    re.IGNORECASE,
)
_CATCHUP_RE = re.compile(r"^I caught up with\s+(.+?)\s+yesterday\.$", re.IGNORECASE)

_LABEL_TO_PRED: dict[str, str] = {
    "preferred time of day for meetings": "prefers_meeting_time",
    "diet": "follows_diet",
    "go-to drink": "prefers_drink",
    "main form of exercise": "main_exercise",
    "usual way of getting to work": "commute_mode",
    "favorite music to work to": "work_music",
    "favorite kind of vacation": "prefers_vacation",
    "preferred way to be contacted": "prefers_contact",
    "favorite cuisine": "favorite_cuisine",
    "city they live in": "lives_in",
    "job": "works_as",
    "main hobby": "main_hobby",
    "food allergy": "allergic_to",
}


def heuristic_extract_from_template(session: Session) -> Extraction:
    """Deterministic parser for `template_session` turns (used only when `llm.provider == 'fake'`)."""
    entities: list[ExtractedEntity] = []
    alias_links: list[AliasLink] = []
    facts: list[ExtractedFact] = []
    last_person_alias: str | None = None

    for t in session.turns:
        if t.role != "user":
            continue
        line = t.text.strip()
        m_catch = _CATCHUP_RE.match(line)
        if m_catch:
            last_person_alias = m_catch.group(1).strip()
            entities.append(ExtractedEntity(ref=last_person_alias, name=last_person_alias, aliases=[last_person_alias]))
            continue
        m_bridge = _BRIDGE_RE.match(line)
        if m_bridge:
            first = m_bridge.group(1).strip()
            rest = [p.strip() for p in m_bridge.group(2).split(", also known as ")]
            for other in rest:
                alias_links.append(AliasLink(alias=first, same_as=other))
            continue
        m_fact = _FACT_RE.match(line)
        if m_fact:
            who, label, val = m_fact.group(1).strip(), m_fact.group(2).strip().lower(), m_fact.group(3).strip()
            pred = _LABEL_TO_PRED.get(label, canonical_predicate(label))
            if who.lower() == "i":
                subj = "user"
            elif who.lower() in ("she", "he", "they") and last_person_alias:
                subj = last_person_alias
            else:
                subj = who
                last_person_alias = who
                entities.append(ExtractedEntity(ref=who, name=who, aliases=[who]))
            facts.append(ExtractedFact(subject=subj, predicate=pred, object=val))
    return Extraction(entities=entities, alias_links=alias_links, facts=facts)


def parse_extraction(raw_text: str) -> Extraction:
    data = parse_json_loose(raw_text)
    if not isinstance(data, dict):
        return Extraction()
    entities: list[ExtractedEntity] = []
    for e in data.get("entities") or []:
        if isinstance(e, dict) and e.get("name"):
            entities.append(
                ExtractedEntity(
                    ref=str(e.get("ref") or e["name"]),
                    name=str(e["name"]),
                    type=e.get("type")
                    if e.get("type") in ("user", "person", "place", "organization", "thing", "other")
                    else "person",
                    aliases=[str(a) for a in (e.get("aliases") or []) if a],
                    matches_existing=str(e["matches_existing"]) if e.get("matches_existing") else None,
                )
            )
    alias_links: list[AliasLink] = []
    for a in data.get("alias_links") or []:
        if isinstance(a, dict) and a.get("alias") and a.get("same_as"):
            alias_links.append(AliasLink(alias=str(a["alias"]), same_as=str(a["same_as"])))
    facts: list[ExtractedFact] = []
    for f in data.get("facts") or []:
        if isinstance(f, dict) and f.get("subject") and f.get("predicate") and f.get("object") is not None:
            facts.append(
                ExtractedFact(
                    subject=str(f["subject"]),
                    predicate=canonical_predicate(str(f["predicate"])),
                    object=str(f["object"]),
                    negated=bool(f.get("negated", False)),
                )
            )
    return Extraction(entities=entities, alias_links=alias_links, facts=facts)


def extract_session(llm: LLM, session: Session, state: GraphState, max_tokens: int = 2048) -> Extraction:
    if llm.provider == "fake":
        # Allow custom FakeLLM responders in tests to return explicit extraction JSON
        resp = llm.complete(
            build_extract_messages(session, state), temperature=0.0, max_tokens=max_tokens, json_mode=True
        )
        try:
            parsed = parse_extraction(resp.text)
            if parsed.entities or parsed.alias_links or parsed.facts:
                return parsed
        except Exception:
            pass
        return heuristic_extract_from_template(session)

    resp = llm.complete(
        build_extract_messages(session, state),
        temperature=0.0,
        max_tokens=max_tokens,
        json_mode=True,
    )
    try:
        return parse_extraction(resp.text)
    except Exception:
        return Extraction()
