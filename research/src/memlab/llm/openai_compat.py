"""OpenAI-compatible chat client used for gemini, groq, openrouter and local endpoints."""

from __future__ import annotations

import random
import threading
import time
from typing import Any

from memlab.llm.base import LLMResponse, Message


class OpenAICompatLLM:
    def __init__(
        self,
        provider: str,
        model: str,
        base_url: str,
        api_key: str,
        *,
        supports_seed: bool = True,
        supports_json_mode: bool = True,
        rpm: float | None = None,
        max_retries: int = 6,
        timeout_s: float = 120.0,
    ):
        from openai import OpenAI  # imported lazily so tests never need network clients

        self.provider, self.model = provider, model
        self.supports_seed, self.supports_json_mode = supports_seed, supports_json_mode
        self.max_retries = max_retries
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s, max_retries=0)
        self._min_interval = 60.0 / rpm if rpm else 0.0
        self._last_call = 0.0
        self._lock = threading.Lock()

    def _throttle(self) -> None:
        if not self._min_interval:
            return
        with self._lock:
            wait = self._last_call + self._min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()

    def complete(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        seed: int | None = None,
        json_mode: bool = False,
        attempt: int = 0,  # only part of the cache key; lets retries get fresh samples
    ) -> LLMResponse:
        import openai

        kwargs: dict[str, Any] = dict(
            model=self.model, messages=messages, temperature=temperature, max_tokens=max_tokens
        )
        if seed is not None and self.supports_seed:
            kwargs["seed"] = seed + attempt
        if json_mode and self.supports_json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        retryable = (
            openai.RateLimitError,
            openai.APIConnectionError,
            openai.APITimeoutError,
            openai.InternalServerError,
        )
        delay = 2.0
        for i in range(self.max_retries + 1):
            self._throttle()
            try:
                resp = self._client.chat.completions.create(**kwargs)
                break
            except retryable:
                if i == self.max_retries:
                    raise
                time.sleep(delay + random.random())
                delay = min(delay * 2, 60.0)
        text = resp.choices[0].message.content or ""
        usage = {}
        if resp.usage is not None:
            usage = {"prompt_tokens": resp.usage.prompt_tokens, "completion_tokens": resp.usage.completion_tokens}
        return LLMResponse(text=text, provider=self.provider, model=self.model, usage=usage)
