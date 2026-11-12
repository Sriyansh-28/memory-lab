"""Dense embeddings. SentenceTransformerEmbedder is the research default; HashingEmbedder is test-only."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import struct
from pathlib import Path
from typing import Any, BinaryIO, Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray:  # (n, d), L2-normalised rows
        ...


_DTYPE_MAP = {
    "F32": np.float32,
    "F16": np.float16,
    "I64": np.int64,
    "I32": np.int32,
}


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * weight + bias


def _gelu(x: np.ndarray) -> np.ndarray:
    z = x / np.sqrt(2.0)
    sign = np.sign(z)
    az = np.abs(z)
    t = 1.0 / (1.0 + 0.3275911 * az)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf_val = sign * (1.0 - poly * np.exp(-az * az))
    return 0.5 * x * (1.0 + erf_val)


class _NumpyBertBackend:
    """Low-memory (<10 MB peak RAM) exact float32 BERT forward pass (e.g. BAAI/bge-small-en-v1.5).

    Streams weights layer-by-layer from `model.safetensors` using standard file I/O (no `torch_cpu.dll`,
    no `mmap`, and never holds the full 133 MB checkpoint in memory at once), avoiding Windows
    pagefile exhaustion (`os error 1455` / `WinError 1114` / `MemoryError`).
    """

    def __init__(self, model_name: str):
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from huggingface_hub import snapshot_download
        from tokenizers import Tokenizer

        try:
            snap = Path(snapshot_download(model_name, local_files_only=True))
        except Exception:
            snap = Path(snapshot_download(model_name))

        self.cfg: dict[str, Any] = json.loads((snap / "config.json").read_text(encoding="utf-8"))
        if self.cfg.get("model_type") != "bert":
            raise ValueError(f"Unsupported model_type for _NumpyBertBackend: {self.cfg.get('model_type')}")
        self.tokenizer = Tokenizer.from_file(str(snap / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=self.cfg.get("max_position_embeddings", 512))
        self.tokenizer.enable_padding(pad_id=self.cfg.get("pad_token_id", 0), pad_token="[PAD]")
        self.safetensors_path = snap / "model.safetensors"
        with open(self.safetensors_path, "rb") as f:
            header_size = struct.unpack("<Q", f.read(8))[0]
            raw_header = json.loads(f.read(header_size).decode("utf-8"))
        self.data_start = 8 + header_size
        self.header: dict[str, dict[str, Any]] = {}
        for k, v in raw_header.items():
            if k == "__metadata__":
                continue
            clean_k = k[5:] if k.startswith("bert.") else k
            self.header[clean_k] = v

        self.num_layers = int(self.cfg["num_hidden_layers"])
        self.num_heads = int(self.cfg["num_attention_heads"])
        self.hidden_size = int(self.cfg["hidden_size"])
        self.head_dim = self.hidden_size // self.num_heads
        self.eps = float(self.cfg.get("layer_norm_eps", 1e-12))

    def _read_tensor(self, f: BinaryIO, name: str) -> np.ndarray:
        meta = self.header[name]
        start, end = meta["data_offsets"]
        dtype = _DTYPE_MAP[meta["dtype"]]
        count = (end - start) // np.dtype(dtype).itemsize
        f.seek(self.data_start + start)
        arr = np.fromfile(f, dtype=dtype, count=count).reshape(meta["shape"])
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)
        return arr

    def _read_embedding_rows(self, f: BinaryIO, name: str, ids: np.ndarray) -> np.ndarray:
        meta = self.header[name]
        start, _ = meta["data_offsets"]
        dtype = _DTYPE_MAP[meta["dtype"]]
        row_size = self.hidden_size * np.dtype(dtype).itemsize
        base = self.data_start + start
        uniq, inv = np.unique(ids, return_inverse=True)
        rows = np.empty((len(uniq), self.hidden_size), dtype=np.float32)
        for idx, token_id in enumerate(uniq):
            f.seek(base + int(token_id) * row_size)
            row = np.fromfile(f, dtype=dtype, count=self.hidden_size)
            rows[idx] = row
        return rows[inv.reshape(ids.shape)]

    def encode(self, texts: list[str], batch_size: int = 16, **_kwargs: Any) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.hidden_size), dtype=np.float32)
        all_vecs: list[np.ndarray] = []
        with open(self.safetensors_path, "rb") as f:
            pos_weight = self._read_tensor(f, "embeddings.position_embeddings.weight")
            type_weight = self._read_tensor(f, "embeddings.token_type_embeddings.weight")
            emb_ln_w = self._read_tensor(f, "embeddings.LayerNorm.weight")
            emb_ln_b = self._read_tensor(f, "embeddings.LayerNorm.bias")

            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                encs = self.tokenizer.encode_batch(batch)
                input_ids = np.array([e.ids for e in encs], dtype=np.int64)
                type_ids = np.array([e.type_ids for e in encs], dtype=np.int64)
                attn_mask = np.array([e.attention_mask for e in encs], dtype=np.float32)
                bsz, seq_len = input_ids.shape
                pos_ids = np.arange(seq_len, dtype=np.int64)[None, :]

                word_emb = self._read_embedding_rows(f, "embeddings.word_embeddings.weight", input_ids)
                x = word_emb + pos_weight[pos_ids] + type_weight[type_ids]
                x = _layer_norm(x, emb_ln_w, emb_ln_b, self.eps)
                mask_add = (1.0 - attn_mask[:, None, None, :]) * -10000.0

                for i in range(self.num_layers):
                    p = f"encoder.layer.{i}."
                    qw = self._read_tensor(f, p + "attention.self.query.weight")
                    qb = self._read_tensor(f, p + "attention.self.query.bias")
                    kw = self._read_tensor(f, p + "attention.self.key.weight")
                    kb = self._read_tensor(f, p + "attention.self.key.bias")
                    vw = self._read_tensor(f, p + "attention.self.value.weight")
                    vb = self._read_tensor(f, p + "attention.self.value.bias")

                    q = (x @ qw.T + qb).reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
                    k = (x @ kw.T + kb).reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
                    v = (x @ vw.T + vb).reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
                    del qw, qb, kw, kb, vw, vb

                    scores = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(float(self.head_dim)) + mask_add
                    scores_max = scores.max(axis=-1, keepdims=True)
                    exp_scores = np.exp(scores - scores_max)
                    probs = exp_scores / exp_scores.sum(axis=-1, keepdims=True)
                    ctx = (probs @ v).transpose(0, 2, 1, 3).reshape(bsz, seq_len, -1)
                    del q, k, v, scores, exp_scores, probs

                    ow = self._read_tensor(f, p + "attention.output.dense.weight")
                    ob = self._read_tensor(f, p + "attention.output.dense.bias")
                    ln1_w = self._read_tensor(f, p + "attention.output.LayerNorm.weight")
                    ln1_b = self._read_tensor(f, p + "attention.output.LayerNorm.bias")
                    x = _layer_norm(x + (ctx @ ow.T + ob), ln1_w, ln1_b, self.eps)
                    del ctx, ow, ob, ln1_w, ln1_b

                    iw = self._read_tensor(f, p + "intermediate.dense.weight")
                    ib = self._read_tensor(f, p + "intermediate.dense.bias")
                    inter = _gelu(x @ iw.T + ib)
                    del iw, ib

                    fw = self._read_tensor(f, p + "output.dense.weight")
                    fb = self._read_tensor(f, p + "output.dense.bias")
                    ln2_w = self._read_tensor(f, p + "output.LayerNorm.weight")
                    ln2_b = self._read_tensor(f, p + "output.LayerNorm.bias")
                    x = _layer_norm(x + (inter @ fw.T + fb), ln2_w, ln2_b, self.eps)
                    del inter, fw, fb, ln2_w, ln2_b

                cls = x[:, 0, :]
                norms = np.linalg.norm(cls, axis=1, keepdims=True)
                cls = cls / np.where(norms == 0, 1.0, norms)
                all_vecs.append(cls.astype(np.float32))
                del x
                gc.collect()
        return np.vstack(all_vecs)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, cache_dir: str | Path | None = None, device: str | None = None):
        try:
            import huggingface_hub  # noqa: F401
            import tokenizers  # noqa: F401
        except ImportError as e:
            raise RuntimeError("episodic_rag needs dense embeddings: install with `uv sync --extra dense`") from e
        self.name = model_name
        self._device = device
        self._model: Any = None
        self._cache = Path(cache_dir) / re.sub(r"[^A-Za-z0-9_.-]", "_", model_name) if cache_dir else None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        self._model = _NumpyBertBackend(self.name)
        return self._model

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
            model = self._ensure_model()
            vecs = model.encode(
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
