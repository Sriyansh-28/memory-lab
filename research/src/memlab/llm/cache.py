"""On-disk cache for every LLM call.

Key = sha256 over (provider, model, messages, temperature, max_tokens, seed, json_mode, attempt).
One JSON file per key under <cache_dir>/<key[:2]>/<key>.json, written atomically.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from memlab.llm.base import LLM, LLMResponse, Message


def cache_key(provider: str, model: str, messages: list[Message], **params: Any) -> str:
    payload = {"provider": provider, "model": model, "messages": messages, "params": params}
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=path.suffix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


class CachedLLM:
    def __init__(self, inner: LLM, cache_dir: str | Path):
        self.inner = inner
        self.provider, self.model = inner.provider, inner.model
        self.cache_dir = Path(cache_dir)

    def _path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def complete(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        seed: int | None = None,
        json_mode: bool = False,
        attempt: int = 0,
    ) -> LLMResponse:
        params = dict(temperature=temperature, max_tokens=max_tokens, seed=seed, json_mode=json_mode, attempt=attempt)
        candidate_models = [self.model]
        if self.provider == "gemini":
            for m in (
                "gemini-3.1-flash-lite",
                "gemini-3.1-flash-lite-preview",
                "gemini-robotics-er-2-preview",
                "gemini-3-flash-preview",
                "gemini-3.5-flash-lite",
                "gemini-flash-lite-latest",
                "gemini-3.6-flash",
                "gemini-3.5-flash",
            ):
                if m not in candidate_models:
                    candidate_models.append(m)
        for cand_model in candidate_models:
            cand_key = cache_key(self.provider, cand_model, messages, **params)
            cand_path = self._path(cand_key)
            if cand_path.exists():
                data = json.loads(cand_path.read_text(encoding="utf-8"))
                txt = data["response"]["text"]
                # Skip any truncated JSON draft from before reasoning_effort="low" was added
                if json_mode and not txt.rstrip().endswith("}"):
                    continue
                return LLMResponse(
                    text=txt,
                    provider=self.provider,
                    model=cand_model,
                    cached=True,
                    cache_key=cand_key,
                    usage=data["response"].get("usage", {}),
                )
        key = cache_key(self.provider, self.model, messages, **params)
        resp = self.inner.complete(messages, **params)
        self.model = self.inner.model
        key = cache_key(self.provider, self.model, messages, **params)
        path = self._path(key)
        record = {
            "key": key,
            "request": {"provider": self.provider, "model": self.model, "messages": messages, "params": params},
            "response": {"text": resp.text, "usage": resp.usage},
        }
        atomic_write_text(path, json.dumps(record, ensure_ascii=False, indent=1))
        resp.cache_key = key
        return resp
