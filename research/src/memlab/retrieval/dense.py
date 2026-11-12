"""Dense embeddings. SentenceTransformerEmbedder is the research default; HashingEmbedder is test-only."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray:  # (n, d), L2-normalised rows
        ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, cache_dir: str | Path | None = None, device: str | None = None):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # no silent fallback to BM25-only
            raise RuntimeError("episodic_rag needs dense embeddings: install with `uv sync --extra dense`") from e
        self.name = model_name
        self._model = SentenceTransformer(model_name, device=device)
        self._cache = Path(cache_dir) / re.sub(r"[^A-Za-z0-9_.-]", "_", model_name) if cache_dir else None

    def _key(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def embed(self, texts: list[str]) -> np.ndarray:
        out: list[np.ndarray | None] = [None] * len(texts)
        missing: list[int] = []
        for i, t in enumerate(texts):
            p = self._cache / self._key(t)[:2] / f"{self._key(t)}.npy" if self._cache else None
            if p is not None and p.exists():
                out[i] = np.load(p)
            else:
                missing.append(i)
        if missing:
            vecs = self._model.encode(
                [texts[i] for i in missing], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
            )
            for i, v in zip(missing, vecs, strict=True):
                out[i] = v.astype(np.float32)
                if self._cache is not None:
                    p = self._cache / self._key(texts[i])[:2] / f"{self._key(texts[i])}.npy"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    np.save(p, out[i])
        return np.vstack(out) if out else np.zeros((0, 1), dtype=np.float32)


class HashingEmbedder:
    """Feature-hashed bag of words. TEST ONLY: deterministic and dependency-free, not a real embedding."""

    name = "hashing-test-only"

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in re.findall(r"[a-z0-9]+", t.lower()):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                m[i, h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(norms == 0, 1, norms)


def dense_rank(query_vec: np.ndarray, doc_vecs: np.ndarray, top_n: int | None = None) -> list[tuple[int, float]]:
    if doc_vecs.shape[0] == 0:
        return []
    sims = doc_vecs @ query_vec
    order = sorted(range(len(sims)), key=lambda i: (-float(sims[i]), i))
    return [(i, float(sims[i])) for i in order[:top_n]]
