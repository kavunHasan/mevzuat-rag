"""Qdrant vector store.

Runs against a Qdrant server when ``QDRANT_URL`` is set (docker compose), and
otherwise in Qdrant's embedded local mode (an on-disk path, or ``:memory:``
for tests), with the same client API either way.

One collection per embedding model (the model name is part of the collection
name), so the base and fine-tuned embedders can be compared side by side. A
fingerprint of the chunk ids and the model is stored in a marker point; when it
does not match the current corpus the collection is rebuilt.
"""

from __future__ import annotations

import hashlib
import re
import time
import uuid
import warnings
from collections.abc import Sequence

import numpy as np
from qdrant_client import QdrantClient, models

from .chunk import Chunk

MARKER_ID = str(uuid.UUID(int=0))


def collection_name(base: str, model: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")[-40:]
    return f"{base}__{slug}"


def fingerprint(chunks: Sequence[Chunk], model: str) -> str:
    h = hashlib.sha256(model.encode())
    for c in chunks:
        h.update(c.chunk_id.encode())
        h.update(hashlib.md5(c.embed_text.encode()).digest())
    return h.hexdigest()[:16]


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class QdrantStore:
    def __init__(self, client: QdrantClient, collection: str) -> None:
        self.client = client
        self.collection = collection

    @classmethod
    def connect(cls, collection: str, url: str | None = None, path: str | None = None) -> QdrantStore:
        if url:
            client = QdrantClient(url=url, timeout=60)
            for attempt in range(30):  # the server container may still be starting
                try:
                    client.get_collections()
                    break
                except Exception:  # connection refused / not ready
                    if attempt == 29:
                        raise
                    time.sleep(2)
        elif path and path != ":memory:":
            client = QdrantClient(path=path)
        else:
            client = QdrantClient(location=":memory:")
        return cls(client, collection)

    def current_fingerprint(self) -> str | None:
        if not self.client.collection_exists(self.collection):
            return None
        got = self.client.retrieve(self.collection, ids=[MARKER_ID], with_payload=True)
        return got[0].payload.get("fingerprint") if got else None

    def rebuild(self, chunks: Sequence[Chunk], vectors: np.ndarray, fp: str, batch: int = 256) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        dim = int(vectors.shape[1])
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
        with warnings.catch_warnings():  # embedded mode ignores payload indexes and warns
            warnings.simplefilter("ignore")
            self.client.create_payload_index(self.collection, "doc_id", models.PayloadSchemaType.KEYWORD)
        for start in range(0, len(chunks), batch):
            part = chunks[start : start + batch]
            self.client.upsert(
                self.collection,
                points=[
                    models.PointStruct(
                        id=point_id(c.chunk_id),
                        vector=vectors[start + j].tolist(),
                        payload={"chunk_id": c.chunk_id, "article_id": c.article_id, "doc_id": c.doc_id},
                    )
                    for j, c in enumerate(part)
                ],
            )
        # marker point: zero vector is not allowed for cosine, use a unit vector
        marker = np.zeros(dim, dtype=np.float32)
        marker[0] = 1.0
        self.client.upsert(
            self.collection,
            points=[
                models.PointStruct(id=MARKER_ID, vector=marker.tolist(), payload={"fingerprint": fp, "marker": True})
            ],
        )

    def search(self, vector: np.ndarray, k: int, doc_ids: Sequence[str] | None = None) -> list[tuple[str, float]]:
        must = [models.FieldCondition(key="doc_id", match=models.MatchAny(any=list(doc_ids)))] if doc_ids else []
        flt = models.Filter(must=must, must_not=[models.HasIdCondition(has_id=[MARKER_ID])])
        res = self.client.query_points(self.collection, query=vector.tolist(), limit=k, query_filter=flt)
        return [(p.payload["chunk_id"], float(p.score)) for p in res.points]

    def count(self) -> int:
        """Indexed chunks (the fingerprint marker point excluded)."""
        flt = models.Filter(must_not=[models.HasIdCondition(has_id=[MARKER_ID])])
        return self.client.count(self.collection, count_filter=flt).count
