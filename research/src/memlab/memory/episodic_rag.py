"""`episodic_rag`: stores sessions as timestamped turn-window chunks and retrieves via
BM25 + dense embeddings fused with Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from memlab.config import MemoryConfig
from memlab.memory.base import MemoryContext, MemorySystem, estimate_tokens
from memlab.retrieval.bm25 import BM25Index
from memlab.retrieval.dense import Embedder, dense_rank
from memlab.retrieval.rrf import rrf_fuse
from memlab.schemas import Session


@dataclass
class EpisodeChunk:
    chunk_id: str
    session_id: str
    session_index: int
    timestamp: str
    text: str


def chunk_session(session: Session, window: int = 4, overlap: int = 1) -> list[EpisodeChunk]:
    turns = session.turns
    if not turns:
        return []
    step = max(1, window - overlap)
    chunks: list[EpisodeChunk] = []
    for start in range(0, len(turns), step):
        sub = turns[start : start + window]
        if not sub:
            break
        header = f"[Session {session.index} | {session.timestamp[:10]}]"
        body = "\n".join(f"{t.role.capitalize()}: {t.text}" for t in sub)
        chunks.append(
            EpisodeChunk(
                chunk_id=f"{session.session_id}_c{len(chunks)}",
                session_id=session.session_id,
                session_index=session.index,
                timestamp=session.timestamp,
                text=f"{header}\n{body}",
            )
        )
        if start + window >= len(turns):
            break
    return chunks


class EpisodicRAGMemory(MemorySystem):
    name = "episodic_rag"

    def __init__(self, cfg: MemoryConfig, embedder: Embedder):
        self.cfg = cfg
        self.embedder = embedder
        self.chunks: list[EpisodeChunk] = []
        self._bm25: BM25Index | None = None
        self._vecs: np.ndarray | None = None

    def ingest_session(self, session: Session) -> None:
        new_chunks = chunk_session(session, self.cfg.rag_chunk_turns, self.cfg.rag_chunk_overlap)
        if not new_chunks:
            return
        self.chunks.extend(new_chunks)
        self._bm25 = None
        new_vecs = self.embedder.embed([c.text for c in new_chunks])
        self._vecs = new_vecs if self._vecs is None else np.vstack([self._vecs, new_vecs])

    def retrieve(self, query: str) -> MemoryContext:
        if not self.chunks:
            return MemoryContext(system=self.name, text="", tokens=0, trace={"chunks": []})
        if self._bm25 is None:
            self._bm25 = BM25Index([c.text for c in self.chunks])
        assert self._vecs is not None

        bm25_hits = self._bm25.rank(query, top_n=self.cfg.rag_candidates)
        q_vec = self.embedder.embed([query])[0]
        dense_hits = dense_rank(q_vec, self._vecs, top_n=self.cfg.rag_candidates)

        fused = rrf_fuse(
            [[i for i, _ in bm25_hits], [i for i, _ in dense_hits]],
            k=self.cfg.rrf_k,
        )
        bm25_map = dict(bm25_hits)
        dense_map = dict(dense_hits)

        selected: list[tuple[EpisodeChunk, float]] = []
        used = 0
        for doc_idx, score in fused:
            if len(selected) >= self.cfg.rag_top_k:
                break
            ch = self.chunks[doc_idx]
            toks = estimate_tokens(ch.text)
            if used + toks > self.cfg.budget_tokens:
                continue
            selected.append((ch, score))
            used += toks

        text = "\n\n".join(c.text for c, _ in selected)
        return MemoryContext(
            system=self.name,
            text=text,
            tokens=estimate_tokens(text),
            trace={
                "embedder": self.embedder.name,
                "chunks": [
                    {
                        "chunk_id": c.chunk_id,
                        "session_index": c.session_index,
                        "rrf_score": round(score, 6),
                        "bm25_score": round(bm25_map.get(self.chunks.index(c), 0.0), 4),
                        "dense_score": round(dense_map.get(self.chunks.index(c), 0.0), 4),
                    }
                    for c, score in selected
                ],
            },
        )
