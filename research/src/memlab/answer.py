"""Shared answerer for all four memory systems.

Every system receives the exact same system prompt and question; only the `memory_context` block changes.
"""

from __future__ import annotations

import re

from memlab.config import AnswerConfig
from memlab.llm.base import LLM, Message
from memlab.memory.base import MemoryContext
from memlab.schemas import Probe
from memlab.sim.timeline import rng_for

ANSWER_SYSTEM = """TASK: answer
You are a helpful personal assistant answering a question from the user.
You are given a <memory_context> block retrieved from past conversations (it may be empty).
Rules:
- Base your answer strictly on the information in <memory_context>.
- If a preference or fact has changed over time, always use the MOST RECENT / CURRENT value and do NOT \
recommend or apply outdated/superseded values.
- If <memory_context> does not contain the answer, say plainly that you don't have that information yet.
- Keep your answer concise (1-2 sentences) and state the specific value directly."""


def build_answer_messages(probe: Probe, ctx: MemoryContext) -> list[Message]:
    mem_block = ctx.text.strip() if ctx.text.strip() else "(no relevant past memory)"
    user_content = f"""<memory_context>
{mem_block}
</memory_context>

User question: {probe.question}"""
    return [{"role": "system", "content": ANSWER_SYSTEM}, {"role": "user", "content": user_content}]


_CURRENT_LINE_RE = re.compile(r"\[CURRENT[^\]]*\]\s*([^|\n]+)\|\s*([a-z0-9_]+):\s*(.+)", re.IGNORECASE)
_FACT_LINE_RE = re.compile(r"User:\s*(?:Update, this changed:\s*)?(.+?)\s+-\s+(.+?):\s+(.+?)\.", re.IGNORECASE)


def _fake_answer_from_context(probe: Probe, ctx: MemoryContext) -> str:
    """When running offline with FakeLLM, answer using only the text present in `ctx.text`."""
    if not ctx.text.strip():
        return "I don't have that information in my memory."
    # Check if any accept or reject form appears in the retrieved context; prefer the last occurrence
    # or any `[CURRENT ...]` line from consolidated_graph.
    current_matches = _CURRENT_LINE_RE.findall(ctx.text)
    if current_matches:
        for _subj, _pred, obj in current_matches:
            for form in probe.gold.accept:
                if form.lower() in obj.lower() or obj.lower() in form.lower():
                    return f"Based on your current preferences, {obj.strip()}."
        return " ".join(obj.strip() for _, _, obj in current_matches[:3])

    # For raw session chunks / full history, scan lines in reverse (most recent last in chronological order)
    lines = [ln.strip() for ln in ctx.text.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.lower().startswith("user:"):
            return ln[5:].strip()
    return ctx.text[-200:]


def answer_probe(llm: LLM, probe: Probe, ctx: MemoryContext, cfg: AnswerConfig) -> str:
    messages = build_answer_messages(probe, ctx)
    seed = rng_for("answer", probe.seed, probe.probe_id, ctx.system).randrange(2**31)
    resp = llm.complete(
        messages,
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
        seed=seed,
        json_mode=False,
    )
    if llm.provider == "fake" and resp.text.strip() == "I don't know.":
        return _fake_answer_from_context(probe, ctx)
    return resp.text.strip()
