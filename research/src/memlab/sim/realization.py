"""Checks that an LLM-written session actually contains what the timeline scripted.

A fact event is realized when a USER turn contains a surface form of the value together with the
scripted alias (or the scripted pronoun, with its antecedent alias earlier in the session).
A bridge is realized when one user turn contains both aliases.
A leak is any alias of a person appearing in the session without being scripted for it; leaks would
silently bridge aliases, so probes that depend on that person's aliases are excluded downstream.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from memlab.schemas import Persona, TimelineSession, Turn
from memlab.textmatch import contains_any, contains_form


@dataclass
class RealizationResult:
    realized: dict[str, bool]
    notes: dict[str, str] = field(default_factory=dict)
    leaks: dict[str, list[str]] = field(default_factory=dict)  # entity_id -> leaked aliases

    @property
    def n_realized(self) -> int:
        return sum(self.realized.values())

    @property
    def ok(self) -> bool:
        return all(self.realized.values()) and not self.leaks


def check_session(turns: list[Turn], tl: TimelineSession, persona: Persona) -> RealizationResult:
    user_turns = [t.text for t in turns if t.role == "user"]
    all_text = [t.text for t in turns]
    res = RealizationResult(realized={})
    allowed: dict[str, set[str]] = {}

    for ev in tl.events:
        if ev.type == "alias_bridge":
            a, b = ev.bridge_aliases
            allowed.setdefault(ev.entity_id or "", set()).update({a, b})
            ok = any(contains_form(u, a) and contains_form(u, b) for u in user_turns)
            res.realized[ev.event_id] = ok
            if not ok:
                res.notes[ev.event_id] = f"bridge aliases {a!r} and {b!r} not found together in one user turn"
            continue

        fact = persona.fact(ev.fact_id or "")
        forms = fact.surface_forms
        if fact.subject == "user":
            ok = any(contains_any(u, forms) for u in user_turns)
            if not ok:
                res.notes[ev.event_id] = f"value {fact.value!r} not found in user turns"
        elif ev.antecedent_alias:  # pronoun reference
            allowed.setdefault(fact.subject, set()).add(ev.antecedent_alias)
            ok = False
            for i, u in enumerate(user_turns):
                if contains_form(u, ev.alias_used or "") and contains_any(u, forms):
                    if any(contains_form(prev, ev.antecedent_alias) for prev in user_turns[: i + 1]):
                        ok = True
                        break
            if not ok:
                res.notes[ev.event_id] = (
                    f"pronoun {ev.alias_used!r} + value {fact.value!r} with antecedent {ev.antecedent_alias!r} not found"
                )
        else:
            allowed.setdefault(fact.subject, set()).add(ev.alias_used or "")
            ok = any(contains_form(u, ev.alias_used or "") and contains_any(u, forms) for u in user_turns)
            if not ok:
                res.notes[ev.event_id] = f"alias {ev.alias_used!r} + value {fact.value!r} not found in one user turn"
        res.realized[ev.event_id] = ok

    for p in persona.entities:
        ok_aliases = allowed.get(p.entity_id, set())
        leaked = [a for a in p.aliases if a not in ok_aliases and any(contains_form(t, a) for t in all_text)]
        if leaked:
            res.leaks[p.entity_id] = leaked
    return res
