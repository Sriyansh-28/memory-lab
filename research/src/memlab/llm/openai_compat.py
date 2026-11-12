"""OpenAI-compatible chat client used for gemini, groq, openrouter and local endpoints."""

from __future__ import annotations

import random
import threading
import time
from typing import Any

from memlab.llm.base import LLMResponse, Message

GEMINI_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.1-flash-lite",
    "gemini-3.1-flash-lite-preview",
    "gemini-robotics-er-2-preview",
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3-flash-preview",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
)

# Shared across SIM / ANSWER / EXTRACT / JUDGE instances so a model that hits its daily
# 429 quota is never retried again during the process lifetime.
_EXHAUSTED_GEMINI_MODELS: set[str] = set()
_MODEL_429_STREAK: dict[str, int] = {}
_EXHAUSTED_LOCK = threading.Lock()


def _next_available_gemini_model(current: str) -> str:
    with _EXHAUSTED_LOCK:
        available = [m for m in GEMINI_FALLBACK_MODELS if m not in _EXHAUSTED_GEMINI_MODELS]
    pool = available if available else list(GEMINI_FALLBACK_MODELS)
    if current in pool and len(pool) > 1:
        idx = pool.index(current)
        return pool[(idx + 1) % len(pool)]
    return pool[0]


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
        max_retries: int = 40,
        timeout_s: float = 45.0,
    ):
        if provider == "gemini" and model.startswith("models/"):
            model = model[len("models/") :]
        self.provider, self.model = provider, model
        self.base_url = base_url
        self._api_key = api_key
        self._timeout_s = timeout_s
        self.supports_seed, self.supports_json_mode = supports_seed, supports_json_mode
        self.max_retries = max_retries
        self._client = self._make_client()
        self._min_interval = 60.0 / rpm if rpm else 0.0
        self._last_call = 0.0
        self._lock = threading.Lock()

    def _make_client(self) -> Any:
        from openai import OpenAI  # imported lazily so tests never need network clients

        return OpenAI(base_url=self.base_url, api_key=self._api_key, timeout=self._timeout_s, max_retries=0)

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

        if self.provider == "gemini":
            with _EXHAUSTED_LOCK:
                is_exhausted = self.model in _EXHAUSTED_GEMINI_MODELS
            if is_exhausted:
                self.model = _next_available_gemini_model(self.model)

        # Gemini 3.x thinking models share max_tokens between internal reasoning and output;
        # set reasoning_effort="low" and a generous ceiling so JSON output is never truncated.
        effective_max_tokens = max(max_tokens, 8192) if self.provider == "gemini" else max_tokens
        kwargs: dict[str, Any] = dict(
            model=self.model, messages=messages, temperature=temperature, max_tokens=effective_max_tokens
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
        resp = None
        for i in range(self.max_retries + 1):
            self._throttle()
            kwargs["model"] = self.model
            if self.provider == "gemini":
                if "robotics" in self.model:
                    kwargs.pop("reasoning_effort", None)
                else:
                    kwargs["reasoning_effort"] = "low"
            try:
                resp = self._client.chat.completions.create(**kwargs)
                if self.provider == "gemini":
                    with _EXHAUSTED_LOCK:
                        _MODEL_429_STREAK[self.model] = 0
                break
            except openai.BadRequestError:
                if "reasoning_effort" in kwargs:
                    kwargs.pop("reasoning_effort", None)
                    resp = self._client.chat.completions.create(**kwargs)
                    break
                raise
            except openai.NotFoundError as err:
                hint = ""
                if self.provider == "gemini":
                    hint = (
                        " Hint: check exact model ID (e.g. 'gemini-3.1-flash-lite', 'gemini-3.5-flash-lite', "
                        "or 'gemini-3.5-flash')."
                    )
                elif self.provider == "openai_compatible":
                    hint = " Hint: ensure LOCAL_LLM_BASE_URL ends with '/v1' and the model name is pulled/loaded."
                raise RuntimeError(
                    f"404 NotFoundError from provider={self.provider!r} model={self.model!r} "
                    f"base_url={self.base_url!r}: {err}.{hint}"
                ) from err
            except retryable as err:
                if i == self.max_retries:
                    raise
                if isinstance(
                    err,
                    (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError),
                ):
                    try:
                        self._client.close()
                    except Exception:
                        pass
                    self._client = self._make_client()

                if self.provider == "gemini":
                    old_model = self.model
                    if isinstance(err, openai.RateLimitError):
                        err_lower = str(err).lower()
                        with _EXHAUSTED_LOCK:
                            streak = _MODEL_429_STREAK.get(old_model, 0) + 1
                            _MODEL_429_STREAK[old_model] = streak
                            is_daily = "perday" in err_lower or "per day" in err_lower or streak >= 2
                            if is_daily:
                                _EXHAUSTED_GEMINI_MODELS.add(old_model)
                        self.model = _next_available_gemini_model(old_model)
                        wait_s = (2.0 if is_daily else 6.0) + random.random()
                        tag = "marked daily-exhausted" if is_daily else "rate-limited"
                        print(
                            f"    [llm quota] {old_model} hit 429 ({tag}); "
                            f"switching to {self.model} (waiting {wait_s:.1f}s)...",
                            flush=True,
                        )
                        time.sleep(wait_s)
                        continue
                    if isinstance(err, (openai.InternalServerError, openai.APITimeoutError)):
                        self.model = _next_available_gemini_model(old_model)
                        wait_s = min(3.0 * (1.35 ** min(i, 7)), 20.0) + random.random()
                        print(
                            f"    [llm retry {i + 1}/{self.max_retries}] {type(err).__name__} on {old_model}; "
                            f"trying {self.model} in {wait_s:.1f}s...",
                            flush=True,
                        )
                        time.sleep(wait_s)
                        continue

                wait_s = min(3.0 * (1.5 ** min(i, 6)), 20.0) + random.random()
                print(
                    f"    [llm retry {i + 1}/{self.max_retries}] {type(err).__name__} on "
                    f"{self.provider}/{self.model}: {err} (waiting {wait_s:.1f}s)...",
                    flush=True,
                )
                time.sleep(wait_s)
        assert resp is not None
        text = resp.choices[0].message.content or ""
        usage = {}
        if resp.usage is not None:
            usage = {"prompt_tokens": resp.usage.prompt_tokens, "completion_tokens": resp.usage.completion_tokens}
        return LLMResponse(text=text, provider=self.provider, model=self.model, usage=usage)
