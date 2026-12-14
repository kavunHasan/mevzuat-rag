"""Rerankers: a local multilingual cross-encoder, or a cheap lexical fallback."""

from __future__ import annotations

import math
from typing import Protocol

from .text import tokens


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: list[str]) -> list[float]: ...


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class CrossEncoderReranker:
    """mMiniLM cross-encoder trained on mMARCO (multilingual, includes Turkish
    in its training languages' family; ~118M parameters, fine on CPU for 30
    candidates). Scores are logits; ``sigmoid`` maps them to (0, 1)."""

    def __init__(self, model: str, max_length: int = 512) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model, max_length=max_length, device="cpu")
        self.name = model

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self.model.predict([(query, p) for p in passages], batch_size=16)]


class OverlapReranker:
    """Fraction of query stems found in the passage, as a logit-like score.
    Used in tests and when no model is available."""

    name = "overlap"

    def score(self, query: str, passages: list[str]) -> list[float]:
        q = set(tokens(query))
        out = []
        for p in passages:
            frac = len(q & set(tokens(p))) / max(len(q), 1)
            out.append(10.0 * frac - 6.0)
        return out
