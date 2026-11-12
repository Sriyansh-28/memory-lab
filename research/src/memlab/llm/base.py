from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Protocol, TypedDict


class Message(TypedDict):
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    cached: bool = False
    cache_key: str | None = None
    usage: dict[str, int] = field(default_factory=dict)


class LLM(Protocol):
    provider: str
    model: str

    def complete(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        seed: int | None = None,
        json_mode: bool = False,
        attempt: int = 0,
    ) -> LLMResponse: ...


@dataclass
class UsageTracker:
    """Counts calls per role; written into run outputs for cost transparency."""

    calls: dict[str, int] = field(default_factory=dict)
    cache_hits: dict[str, int] = field(default_factory=dict)
    prompt_tokens: dict[str, int] = field(default_factory=dict)
    completion_tokens: dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, role: str, resp: LLMResponse) -> None:
        with self._lock:
            self.calls[role] = self.calls.get(role, 0) + 1
            if resp.cached:
                self.cache_hits[role] = self.cache_hits.get(role, 0) + 1
            for src, dst in (("prompt_tokens", self.prompt_tokens), ("completion_tokens", self.completion_tokens)):
                if src in resp.usage:
                    dst[role] = dst.get(role, 0) + int(resp.usage[src])

    def as_dict(self) -> dict[str, Any]:
        return {
            "calls": dict(self.calls),
            "cache_hits": dict(self.cache_hits),
            "prompt_tokens": dict(self.prompt_tokens),
            "completion_tokens": dict(self.completion_tokens),
        }


class TrackedLLM:
    def __init__(self, inner: LLM, role: str, tracker: UsageTracker):
        self.inner, self.role, self.tracker = inner, role, tracker
        self.provider, self.model = inner.provider, inner.model

    def complete(self, messages: list[Message], **kw: Any) -> LLMResponse:
        resp = self.inner.complete(messages, **kw)
        self.model = self.inner.model
        self.tracker.record(self.role, resp)
        return resp


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def parse_json_loose(text: str) -> Any:
    """Parse JSON from a model response: plain JSON, fenced JSON, or the first {...} block."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = _FENCE.search(text)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start : end + 1])
    raise ValueError("no JSON object found in model output")
