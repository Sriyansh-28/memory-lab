"""MemorySystem interface and token-budget helpers."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from memlab.schemas import Session


def estimate_tokens(text: str) -> int:
    """Deterministic ~4 chars/token heuristic so all systems share an identical budget unit."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def format_session(session: Session) -> str:
    header = f"[Session {session.index} | {session.timestamp[:10]}]"
    lines = [header] + [f"{t.role.capitalize()}: {t.text}" for t in session.turns]
    return "\n".join(lines)


@dataclass
class MemoryContext:
    system: str
    text: str
    tokens: int
    trace: dict[str, Any] = field(default_factory=dict)


class MemorySystem(ABC):
    name: str

    @abstractmethod
    def ingest_session(self, session: Session) -> None: ...

    @abstractmethod
    def retrieve(self, query: str) -> MemoryContext: ...
