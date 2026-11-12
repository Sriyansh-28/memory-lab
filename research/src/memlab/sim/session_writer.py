"""LLM writes one session (user side + brief memory-less assistant replies) from the timeline.

The prompt for session k only contains the user's profile and the events of session k: the simulator
never sees past or future facts, so it cannot leak them.
"""

from __future__ import annotations

import json
from typing import Any

from memlab.config import SimConfig
from memlab.llm.base import LLM, Message, parse_json_loose
from memlab.schemas import GenerationInfo, Persona, Session, TimelineEvent, TimelineSession, Turn
from memlab.sim.catalog import ATTRIBUTES
from memlab.sim.realization import RealizationResult, check_session
from memlab.sim.timeline import rng_for

SYSTEM = """TASK: session_writer
You write realistic chat transcripts between a person (role "user") and a general-purpose AI assistant \
(role "assistant"). You write both sides, but the user's messages matter most. The assistant has no memory \
of earlier conversations, replies briefly and helpfully, and never invents personal facts about the user.
Output ONLY a JSON object of the form {"turns": [{"role": "user", "text": "..."}, \
{"role": "assistant", "text": "..."}, ...]}. Turns alternate and start with the user."""


def _instruction(ev: TimelineEvent, persona: Persona) -> tuple[str, dict[str, Any]]:
    if ev.type == "alias_bridge":
        a, b = ev.bridge_aliases
        text = (
            f'In a single message, refer to one person as both "{a}" and "{b}" so it is clear they are the '
            f'same person (for example "{a}, {b}," or "{b} ({a})").'
        )
        return text, {"kind": "alias_bridge", "bridge_aliases": [a, b]}

    fact = persona.fact(ev.fact_id or "")
    attr = ATTRIBUTES[fact.attribute]
    value = fact.value
    script = {
        "kind": ev.type,
        "attribute_label": attr.label,
        "value_form": value,
        "alias_used": None,
        "antecedent_alias": None,
    }
    old = ""
    if ev.type == "change":
        prev = persona.fact(ev.supersedes or "")
        old = (
            f' Mention that it used to be "{prev.value}".'
            if ev.mention_old
            else " Make clear it is a change, without saying what it was before."
        )
    if fact.subject == "user":
        if ev.type == "change":
            return f'Say that your {attr.label} has changed: it is now "{value}".{old}', script
        return f'Mention that your {attr.label} is "{value}".', script

    script["alias_used"] = ev.alias_used
    if ev.antecedent_alias:
        script["antecedent_alias"] = ev.antecedent_alias
        who = (
            f'First mention "{ev.antecedent_alias}" in passing; then, in a LATER sentence of the same message or a '
            f'later message, refer to them only with the pronoun "{ev.alias_used}" and say that their'
        )
    else:
        who = f'Refer to a person only as "{ev.alias_used}" and say that their'
    if ev.type == "change":
        return f'{who} {attr.label} has changed: it is now "{value}".{old}', script
    return f'{who} {attr.label} is "{value}".', script


def build_messages(persona: Persona, tl: TimelineSession, cfg: SimConfig, attempt_feedback: str = "") -> list[Message]:
    items, script_events = [], []
    for i, ev in enumerate(tl.events, start=1):
        text, script = _instruction(ev, persona)
        items.append(f"{i}. {text}")
        script_events.append(script)
    details = (
        "While chatting, the user must naturally mention the following personal details, casually and in their "
        "own words (e.g. as context for a request), at most one detail per user message:\n" + "\n".join(items)
        if items
        else "The user does not mention any personal details in this conversation."
    )
    script = {"events": script_events, "filler_topics": tl.filler_topics}
    u = persona.user
    content = f"""The user is {u.name}, a {u.occupation} living in {u.city}. Date: {tl.timestamp[:10]}. \
This is conversation number {tl.session} with the assistant.

What the user wants help with in this conversation: {"; ".join(tl.filler_topics)}.

{details}

Rules:
- Write between {cfg.turns_min} and {cfg.turns_max} turns in total.
- Use the exact quoted wording for each value (you may add words around it).
- Refer to each person exactly as instructed. Do NOT mention any other name, nickname or relationship for them.
- Do not mention any personal details or preferences other than those listed.
- The user never announces that they are sharing preferences; it should read like a normal conversation.
{attempt_feedback}
<script_json>{json.dumps(script)}</script_json>"""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


def parse_turns(text: str) -> list[Turn]:
    data = parse_json_loose(text)
    raw = data.get("turns") if isinstance(data, dict) else None
    if not isinstance(raw, list):
        raise ValueError("missing 'turns' list")
    turns = [
        Turn(role=t["role"], text=str(t["text"]).strip())
        for t in raw
        if isinstance(t, dict) and t.get("role") in ("user", "assistant") and str(t.get("text", "")).strip()
    ]
    if not any(t.role == "user" for t in turns):
        raise ValueError("no user turns")
    return turns


def _feedback(res: RealizationResult) -> str:
    lines = [f"- {n}" for n in res.notes.values()]
    lines += [f"- do not use {', '.join(map(repr, v))} in this conversation" for v in res.leaks.values()]
    return "\nA previous draft had these problems; avoid them:\n" + "\n".join(lines) if lines else ""


def write_session(llm: LLM, persona: Persona, tl: TimelineSession, cfg: SimConfig) -> Session:
    llm_seed = rng_for("session", persona.seed, persona.persona_id, tl.session).randrange(2**31)
    best: tuple[tuple[int, int], list[Turn], RealizationResult] | None = None
    keys: list[str] = []
    feedback = ""
    attempts = 0
    for attempt in range(cfg.max_realization_attempts):
        attempts = attempt + 1
        resp = llm.complete(
            build_messages(persona, tl, cfg, feedback),
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            seed=llm_seed,
            json_mode=True,
            attempt=attempt,
        )
        if resp.cache_key:
            keys.append(resp.cache_key)
        try:
            turns = parse_turns(resp.text)
        except (ValueError, KeyError, TypeError):
            feedback = "\nThe previous draft was not valid JSON in the required format."
            continue
        res = check_session(turns, tl, persona)
        score = (0 if res.leaks else 1, res.n_realized)
        if best is None or score > best[0]:
            best = (score, turns, res)
        if res.ok:
            break
        feedback = _feedback(res)

    if best is None:
        turns, res = [], RealizationResult(realized={ev.event_id: False for ev in tl.events})
        res.notes["_session"] = "no parsable output after all attempts"
    else:
        _, turns, res = best
    notes = dict(res.notes)
    for ent, aliases in res.leaks.items():
        notes[f"leak:{ent}"] = ",".join(aliases)
    return Session(
        session_id=f"{persona.persona_id}_{tl.session:03d}",
        persona_id=persona.persona_id,
        index=tl.session,
        timestamp=tl.timestamp,
        turns=turns,
        realization=res.realized,
        realization_notes=notes,
        generation=GenerationInfo(model=llm.model, provider=llm.provider, attempts=attempts, cache_keys=keys),
    )
