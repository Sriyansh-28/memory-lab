"""`full_history` baseline: includes raw past sessions truncated to the token budget.

Selects newest sessions first until the budget is reached, then renders them in chronological order.
"""

from __future__ import annotations

from memlab.memory.base import MemoryContext, MemorySystem, estimate_tokens, format_session
from memlab.schemas import Session


class FullHistoryMemory(MemorySystem):
    name = "full_history"

    def __init__(self, budget_tokens: int = 4000):
        self.budget_tokens = budget_tokens
        self._sessions: list[Session] = []

    def ingest_session(self, session: Session) -> None:
        self._sessions.append(session)

    def retrieve(self, query: str) -> MemoryContext:
        picked: list[tuple[int, str, int]] = []
        used = 0
        for s in reversed(self._sessions):
            block = format_session(s)
            toks = estimate_tokens(block)
            if used + toks > self.budget_tokens:
                if not picked:
                    # Even the newest session exceeds budget; truncate its tail to fit
                    max_chars = self.budget_tokens * 4
                    clipped = block[-max_chars:]
                    picked.append((s.index, clipped, estimate_tokens(clipped)))
                    used = picked[0][2]
                break
            picked.append((s.index, block, toks))
            used += toks
        picked.reverse()
        text = "\n\n".join(b for _, b, _ in picked)
        return MemoryContext(
            system=self.name,
            text=text,
            tokens=estimate_tokens(text),
            trace={
                "total_sessions": len(self._sessions),
                "included_sessions": [idx for idx, _, _ in picked],
            },
        )
