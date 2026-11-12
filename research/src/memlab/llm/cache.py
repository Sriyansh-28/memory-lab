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
        key = cache_key(self.provider, self.model, messages, **params)
        path = self._path(key)
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return LLMResponse(
                text=data["response"]["text"],
                provider=self.provider,
                model=self.model,
                cached=True,
                cache_key=key,
                usage=data["response"].get("usage", {}),
            )
        resp = self.inner.complete(messages, **params)
        record = {
            "key": key,
            "request": {"provider": self.provider, "model": self.model, "messages": messages, "params": params},
            "response": {"text": resp.text, "usage": resp.usage},
        }
        atomic_write_text(path, json.dumps(record, ensure_ascii=False, indent=1))
        resp.cache_key = key
        return resp
