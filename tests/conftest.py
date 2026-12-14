import os

import pytest

os.environ.setdefault("MEVZUAT_LLM", "extractive")


@pytest.fixture(scope="session")
def corpus():
    from mevzuat_rag.corpus import Corpus

    return Corpus()


@pytest.fixture(scope="session")
def retriever():
    """Full corpus, no model downloads: hashing embedder, lexical reranker,
    in-memory Qdrant."""
    from mevzuat_rag.retrieve import Retriever

    return Retriever.build(embed_model="hash", rerank_model="overlap", qdrant_path=":memory:")


class ScriptedProvider:
    """A fake LLM that plays back a fixed list of turns."""

    name = "scripted"
    model = "test"

    def __init__(self, turns):
        self.turns = list(turns)
        self.calls = []

    def available(self):
        return True

    def turn(self, system, transcript, tools, on_text=None):
        self.calls.append({"system": system, "transcript": list(transcript), "tools": [t.name for t in tools]})
        t = self.turns.pop(0)
        if on_text and t.text and not t.tool_calls:
            on_text(t.text)
        return t


@pytest.fixture
def scripted():
    return ScriptedProvider
