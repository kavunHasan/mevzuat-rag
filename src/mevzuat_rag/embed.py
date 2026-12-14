"""Dense embedders.

* ``E5Embedder``: multilingual-e5 (base or fine-tuned) via sentence-transformers.
  e5 expects ``query: `` / ``passage: `` prefixes.
* ``HashEmbedder``: a deterministic bag of hashed word stems and character
  trigrams. No download, no torch; used by unit tests and the CI smoke run so
  the whole pipeline is exercised without a model. It is a lexical method, so
  its numbers are never reported as "dense" results.
"""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

from .text import fold, tokens


class Embedder(Protocol):
    name: str
    dim: int

    def encode_queries(self, texts: list[str]) -> np.ndarray: ...

    def encode_docs(self, texts: list[str]) -> np.ndarray: ...


class HashEmbedder:
    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.name = f"hash-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        feats = tokens(text)
        folded = fold(text)
        feats += [folded[i : i + 3] for i in range(0, max(len(folded) - 2, 0), 2)]
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    encode_docs = encode_queries


class E5Embedder:
    def __init__(self, model: str, batch_size: int = 32, device: str = "cpu") -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model, device=device)
        self.model.max_seq_length = 512
        self.dim = self.model.get_sentence_embedding_dimension()
        self.name = model
        self.batch_size = batch_size

    def _encode(self, texts: list[str], show: bool = False) -> np.ndarray:
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show,
        ).astype(np.float32)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode([f"query: {t}" for t in texts])

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        return self._encode([f"passage: {t}" for t in texts], show=len(texts) > 200)


def make_embedder(name: str) -> Embedder:
    if name.startswith("hash"):
        return HashEmbedder()
    return E5Embedder(name)
