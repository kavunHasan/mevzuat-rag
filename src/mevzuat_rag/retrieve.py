"""Hybrid retrieval: BM25 + dense (Qdrant) -> reciprocal rank fusion -> rerank.

Modes, so every stage can be measured on its own:

* ``bm25``           lexical only
* ``dense``          Qdrant nearest neighbours only
* ``hybrid``         RRF of the two candidate lists
* ``hybrid_rerank``  hybrid candidates re-scored by the cross-encoder
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from . import config
from .bm25 import BM25
from .chunk import Chunk, load_chunks
from .embed import Embedder, make_embedder
from .rerank import CrossEncoderReranker, OverlapReranker, Reranker, sigmoid
from .vectorstore import QdrantStore, collection_name, fingerprint

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")
RRF_K = 60


@dataclass
class Hit:
    chunk: Chunk
    score: float
    ranks: dict[str, int] = field(default_factory=dict)
    rerank_prob: float | None = None

    def to_json(self) -> dict:
        c = self.chunk
        return {
            "chunk_id": c.chunk_id,
            "article_id": c.article_id,
            "law": c.law,
            "number": c.number,
            "title": c.title,
            "header": c.header,
            "text": c.text,
            "score": round(self.score, 4),
            "ranks": self.ranks,
            "rerank_prob": None if self.rerank_prob is None else round(self.rerank_prob, 4),
        }


class Retriever:
    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedder: Embedder | None,
        store: QdrantStore | None,
        reranker: Reranker | None,
        candidates: int = 50,
        rerank_top: int = 30,
    ) -> None:
        self.chunks = list(chunks)
        self.by_id = {c.chunk_id: i for i, c in enumerate(self.chunks)}
        self.doc_ids = np.array([c.doc_id for c in self.chunks])
        self.bm25 = BM25([c.embed_text for c in self.chunks])
        self.embedder = embedder
        self.store = store
        self.reranker = reranker
        self.candidates = candidates
        self.rerank_top = rerank_top

    # ---------------------------------------------------------------- build
    @classmethod
    def build(
        cls,
        embed_model: str | None = None,
        rerank_model: str | None = None,
        qdrant_url: str | None = None,
        qdrant_path: str | None = None,
        chunks: Sequence[Chunk] | None = None,
    ) -> Retriever:
        chunks = list(chunks) if chunks is not None else load_chunks()
        embed_model = embed_model or config.EMBED_MODEL
        embedder = make_embedder(embed_model)
        url = qdrant_url if qdrant_url is not None else config.QDRANT_URL
        path = qdrant_path or str(config.QDRANT_PATH)
        store = QdrantStore.connect(collection_name(config.QDRANT_COLLECTION, embedder.name), url=url, path=path)
        ensure_index(store, chunks, embedder)
        rr_name = rerank_model or config.RERANK_MODEL
        reranker: Reranker | None
        if rr_name == "none":
            reranker = None
        elif rr_name == "overlap":
            reranker = OverlapReranker()
        else:
            reranker = CrossEncoderReranker(rr_name)
        return cls(chunks, embedder, store, reranker)

    # ---------------------------------------------------------------- search
    def _allowed(self, doc_ids: Sequence[str] | None) -> np.ndarray | None:
        return np.isin(self.doc_ids, list(doc_ids)) if doc_ids else None

    def bm25_ranked(self, query: str, k: int, doc_ids=None) -> list[tuple[int, float]]:
        return self.bm25.top(query, k, self._allowed(doc_ids))

    def dense_ranked(self, query: str, k: int, doc_ids=None) -> list[tuple[int, float]]:
        if self.embedder is None or self.store is None:
            return []
        qv = self.embedder.encode_queries([query])[0]
        return [(self.by_id[cid], s) for cid, s in self.store.search(qv, k, doc_ids) if cid in self.by_id]

    def search(
        self, query: str, k: int = 8, mode: str = "hybrid_rerank", doc_ids: Sequence[str] | None = None
    ) -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        n = self.candidates
        if mode == "bm25":
            return [Hit(self.chunks[i], s, {"bm25": r}) for r, (i, s) in enumerate(self.bm25_ranked(query, k, doc_ids))]
        if mode == "dense":
            ranked = self.dense_ranked(query, k, doc_ids)
            return [Hit(self.chunks[i], s, {"dense": r}) for r, (i, s) in enumerate(ranked)]

        lists = {"bm25": self.bm25_ranked(query, n, doc_ids), "dense": self.dense_ranked(query, n, doc_ids)}
        fused: dict[int, Hit] = {}
        for name, ranked in lists.items():
            for r, (i, _) in enumerate(ranked):
                hit = fused.setdefault(i, Hit(self.chunks[i], 0.0))
                hit.score += 1.0 / (RRF_K + r + 1)
                hit.ranks[name] = r
        hits = sorted(fused.values(), key=lambda h: -h.score)
        if mode == "hybrid" or self.reranker is None:
            return hits[:k]

        pool = hits[: self.rerank_top]
        scores = self.reranker.score(query, [h.chunk.embed_text for h in pool])
        for h, s in zip(pool, scores, strict=True):
            h.ranks["fused"] = hits.index(h)
            h.score = s
            h.rerank_prob = sigmoid(s)
        return sorted(pool, key=lambda h: -h.score)[:k]


def to_articles(hits: Sequence[Hit]) -> list[str]:
    """Article ids in rank order, each once (a split article may match twice)."""
    seen: list[str] = []
    for h in hits:
        if h.chunk.article_id not in seen:
            seen.append(h.chunk.article_id)
    return seen


def ensure_index(store: QdrantStore, chunks: Sequence[Chunk], embedder: Embedder) -> bool:
    """(Re)build the collection if it is missing or stale. Returns True if built."""
    fp = fingerprint(chunks, embedder.name)
    if store.current_fingerprint() == fp:
        return False
    vectors = embedder.encode_docs([c.embed_text for c in chunks])
    store.rebuild(chunks, vectors, fp)
    return True
