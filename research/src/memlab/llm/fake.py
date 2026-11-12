"""Deterministic offline backend for tests and plumbing checks.

Output from the fake backend is NOT research data: `memlab` refuses to publish anything produced
while any role uses LLM_PROVIDER=fake (see providers.any_role_is_fake and cli.py).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable

from memlab.llm.base import LLMResponse, Message

Responder = Callable[[list[Message]], str]


class FakeLLM:
    provider = "fake"

    def __init__(self, responder: Responder, model: str = "fake"):
        self.responder = responder
        self.model = model
        self.calls: list[list[Message]] = []

    def complete(self, messages: list[Message], **_: object) -> LLMResponse:
        self.calls.append(messages)
        return LLMResponse(text=self.responder(messages), provider="fake", model=self.model)


_TASK = re.compile(r"^TASK:\s*(\w+)", re.MULTILINE)
_SCRIPT = re.compile(r"<script_json>(.*?)</script_json>", re.DOTALL)


def _task(messages: list[Message]) -> str:
    for m in messages:
        hit = _TASK.search(m["content"])
        if hit:
            return hit.group(1)
    return "unknown"


def template_session(script: dict) -> str:
    """Write a session that realizes every scripted event with template sentences."""
    turns: list[dict[str, str]] = []
    for topic in script.get("filler_topics", []):
        turns.append({"role": "user", "text": f"Can you help me think about {topic}?"})
        turns.append({"role": "assistant", "text": "Sure, happy to help with that."})
    for ev in script.get("events", []):
        kind = ev["kind"]
        if kind == "alias_bridge":
            a = ev["bridge_aliases"]
            text = f"Quick note: {a[0]} is " + ", also known as ".join(a[1:]) + "."
        else:
            who = ev.get("alias_used") or "I"
            if ev.get("antecedent_alias"):
                turns.append({"role": "user", "text": f"I caught up with {ev['antecedent_alias']} yesterday."})
                turns.append({"role": "assistant", "text": "That sounds nice."})
            prefix = "Update, this changed: " if kind == "change" else ""
            text = f"{prefix}{who} - {ev['attribute_label']}: {ev['value_form']}."
        turns.append({"role": "user", "text": text})
        turns.append({"role": "assistant", "text": "Thanks for letting me know."})
    if not turns:
        turns = [{"role": "user", "text": "Hi!"}, {"role": "assistant", "text": "Hello!"}]
    return json.dumps({"turns": turns})


def default_fake_responder(messages: list[Message]) -> str:
    task = _task(messages)
    if task == "session_writer":
        joined = "\n".join(m["content"] for m in messages)
        m = _SCRIPT.search(joined)
        return template_session(json.loads(m.group(1)) if m else {})
    if task == "extract":
        return json.dumps({"entities": [], "alias_links": [], "facts": []})
    if task == "judge":
        return json.dumps({"verdict": "INCORRECT", "rationale": "fake backend"})
    return "I don't know."
