"""`none` memory baseline: stores nothing, returns empty memory context."""

from __future__ import annotations

from memlab.memory.base import MemoryContext, MemorySystem
from memlab.schemas import Session


class NoMemory(MemorySystem):
    name = "none"

    def ingest_session(self, session: Session) -> None:
        return None

    def retrieve(self, query: str) -> MemoryContext:
        return MemoryContext(system=self.name, text="", tokens=0, trace={"retrieved": 0})
