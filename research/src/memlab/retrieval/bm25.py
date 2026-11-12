from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an the and or but if of to in on at for with by from as is are was were be been being it its this that "
    "these those i me my you your we our he she they them his her their do does did so not no can could would "
    "should will just about what which who whom how when where why".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    """Okapi BM25 (k1=1.5, b=0.75 as in rank_bm25 defaults) over a list of documents."""

    def __init__(self, docs: list[str]):
        self.n = len(docs)
        self._bm25 = BM25Okapi([tokenize(d) or ["<empty>"] for d in docs]) if docs else None

    def rank(self, query: str, top_n: int | None = None) -> list[tuple[int, float]]:
        """Returns [(doc_index, score)] sorted by score desc, ties broken by index (deterministic)."""
        if self._bm25 is None:
            return []
        q = tokenize(query)
        if not q:
            return []
        scores = self._bm25.get_scores(q)
        order = sorted(range(self.n), key=lambda i: (-scores[i], i))
        order = [i for i in order if scores[i] > 0]
        return [(i, float(scores[i])) for i in order[:top_n]]
