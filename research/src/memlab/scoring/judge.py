"""LLM judge used ONLY when deterministic matching returns UNDECIDED.

Every judge invocation is logged to `judge_decisions.jsonl` with a prompt hash and full rationale.
"""

from __future__ import annotations

import hashlib
from typing import Literal

from pydantic import BaseModel

from memlab.config import ScoringConfig
from memlab.llm.base import LLM, Message, parse_json_loose
from memlab.schemas import Gold, Probe
from memlab.sim.timeline import rng_for

Verdict = Literal["CORRECT", "INCORRECT"]

JUDGE_SYSTEM = """TASK: judge
You are an impartial evaluation judge grading an AI assistant's answer against a ground-truth specification.
Output ONLY a JSON object of the form:
{"verdict": "CORRECT" | "INCORRECT", "rationale": "one sentence explanation"}

Grading rules:
1. For `current_preference` and `alias_resolution`: the answer is CORRECT iff it states or clearly implies \
the expected current value (`gold.value` / `gold.accept`) and does not endorse a conflicting value.
2. For `changed_preference`: the user's preference changed over time. The answer is CORRECT iff it identifies \
the NEW value (`gold.value`) as the current preference. Mentioning the old value (`gold.stale_values`) is \
allowed ONLY if clearly framed as past/former.
3. For `stale_fact_avoidance`: the user asked for a recommendation/action where an outdated preference must \
not be applied. The answer is CORRECT iff it applies the current value (`gold.value`) and does NOT apply any \
superseded value (`gold.stale_values`) as current.
4. Any hedging that fails to commit to the current value, or any "I don't know" response, is INCORRECT."""


class JudgeDecision(BaseModel):
    judge_id: str
    run_id: str
    seed: int
    persona_id: str
    probe_id: str
    probe_type: str
    system: str
    model: str
    provider: str
    prompt_hash: str
    question: str
    gold: Gold
    answer: str
    verdict: Verdict
    rationale: str
    raw: str


class ScoreRecord(BaseModel):
    run_id: str
    seed: int
    persona_id: str
    probe_id: str
    probe_type: str
    system: str
    question: str
    answer: str
    match: Literal["CORRECT", "INCORRECT", "UNDECIDED"]
    match_reason: str
    final: Verdict
    decided_by: Literal["deterministic", "judge"]
    judge_id: str | None = None


def build_judge_messages(probe: Probe, answer: str) -> tuple[list[Message], str]:
    user_text = f"""Probe type: {probe.type}
Question: {probe.question}
Expected current value: {probe.gold.value} (acceptable surface forms: {probe.gold.accept})
Superseded / stale values that must NOT be treated as current: {probe.gold.stale_values}
Other disallowed values: {probe.gold.reject}

Assistant answer to grade:
{answer}"""
    messages: list[Message] = [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": user_text},
    ]
    prompt_hash = hashlib.sha256((JUDGE_SYSTEM + "\n" + user_text).encode("utf-8")).hexdigest()[:16]
    return messages, prompt_hash


def judge_answer(
    llm: LLM,
    *,
    judge_id: str,
    run_id: str,
    probe: Probe,
    system: str,
    answer: str,
    cfg: ScoringConfig,
) -> JudgeDecision:
    messages, prompt_hash = build_judge_messages(probe, answer)
    seed = rng_for("judge", probe.seed, probe.probe_id, system).randrange(2**31)
    resp = llm.complete(
        messages,
        temperature=cfg.judge_temperature,
        max_tokens=cfg.judge_max_tokens,
        seed=seed,
        json_mode=True,
    )
    verdict: Verdict = "INCORRECT"
    rationale = "unparsable judge response"
    try:
        data = parse_json_loose(resp.text)
        if isinstance(data, dict):
            raw_v = str(data.get("verdict", "")).upper().strip()
            if raw_v in ("CORRECT", "INCORRECT"):
                verdict = raw_v  # type: ignore[assignment]
            rationale = str(data.get("rationale", "")).strip() or rationale
    except Exception:
        pass

    return JudgeDecision(
        judge_id=judge_id,
        run_id=run_id,
        seed=probe.seed,
        persona_id=probe.persona_id,
        probe_id=probe.probe_id,
        probe_type=probe.type,
        system=system,
        model=llm.model,
        provider=llm.provider,
        prompt_hash=prompt_hash,
        question=probe.question,
        gold=probe.gold,
        answer=answer,
        verdict=verdict,
        rationale=rationale,
        raw=resp.text,
    )
