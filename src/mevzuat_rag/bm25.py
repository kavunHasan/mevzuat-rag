"""Okapi BM25 over Turkish-normalized tokens (see ``text.tokens``)."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from .text import tokens


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.doc_tokens = [tokens(d) for d in docs]
        self.doc_len = np.array([len(t) for t in self.doc_tokens], dtype=np.float32)
        self.avgdl = float(self.doc_len.mean()) if len(docs) else 0.0
        self.tf: list[Counter] = [Counter(t) for t in self.doc_tokens]
        df: Counter = Counter()
        for t in self.tf:
            df.update(t.keys())
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        # inverted index: term -> list of (doc, tf)
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, t in enumerate(self.tf):
            for w, f in t.items():
                self.postings.setdefault(w, []).append((i, f))

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.doc_tokens), dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / max(self.avgdl, 1e-9))
        for w in set(tokens(query)):
            idf = self.idf.get(w)
            if idf is None:
                continue
            for i, f in self.postings[w]:
                out[i] += idf * f * (self.k1 + 1) / (f + norm[i])
        return out

    def top(self, query: str, k: int, allowed: np.ndarray | None = None) -> list[tuple[int, float]]:
        s = self.scores(query)
        if allowed is not None:
            s = np.where(allowed, s, 0.0)
        idx = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in idx if s[i] > 0]
