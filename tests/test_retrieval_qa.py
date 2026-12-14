import json

import pytest

from mevzuat_rag.evaluate import main as eval_main
from mevzuat_rag.llm import ToolCall, Turn
from mevzuat_rag.qa import MAX_STEPS, QA, TOOLS
from mevzuat_rag.retrieve import Retriever, to_articles
from mevzuat_rag.verify import ABSTAIN


def test_retrieval_modes(retriever):
    q = "Beş yıldan fazla çalışan işçinin yıllık ücretli izni kaç gündür?"
    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        arts = to_articles(retriever.search(q, k=10, mode=mode))
        assert {"is/m53", "yillik-izin/m9"} & set(arts), mode
    hits = retriever.search(q, k=5, mode="hybrid")
    assert all({"bm25", "dense"} & set(h.ranks) for h in hits)
    only = retriever.search(q, k=5, mode="hybrid", doc_ids=["tbk"])
    assert only and all(h.chunk.doc_id == "tbk" for h in only)


def test_qdrant_index_is_reused(retriever):
    from mevzuat_rag.retrieve import ensure_index

    assert ensure_index(retriever.store, retriever.chunks, retriever.embedder) is False
    assert retriever.store.count() == len(retriever.chunks)


def test_extractive_agent_follows_cross_reference(retriever, corpus):
    qa = QA(retriever, corpus, provider=None, abstain_logit=-99)
    ans = qa.ask("İlgili kişi kişisel verilerinin silinmesini hangi şartlar çerçevesinde isteyebilir?", mode="agent")
    tools = [t for t in ans.trace if t.get("tool") == "get_article"]
    assert tools, "baseline agent should follow '7 nci maddede' style references"
    assert not ans.abstained and ans.citations
    assert ans.verification["faithfulness"] == 1.0  # quotes are always supported


def test_abstains_on_low_confidence(retriever, corpus):
    qa = QA(retriever, corpus, provider=None, abstain_logit=100.0)
    events = []
    ans = qa.ask("Mars kolonisinde vergi oranı nedir?", mode="rag", on_event=events.append)
    assert ans.abstained and ans.answer == ABSTAIN
    assert [e["type"] for e in events] == ["retrieval", "token", "verification", "final"]


def test_llm_agent_loop_with_tools(retriever, corpus, scripted):
    provider = scripted(
        [
            Turn("", [ToolCall("c1", "get_article", {"law": "kvkk", "madde": "7"})], stop_reason="tool_use"),
            Turn(
                "", [ToolCall("c2", "define", {"term": "anonim hale getirme", "law": "kvkk"})], stop_reason="tool_use"
            ),
            Turn(
                "İşlenmesini gerektiren sebepler ortadan kalkınca kişisel veriler silinir veya yok edilir [kvkk/m7/f1]. "
                "Bu süre 45 gündür [kvkk/m7/f1].",
                stop_reason="end_turn",
            ),
        ]
    )
    qa = QA(retriever, corpus, provider=provider, abstain_logit=-99)
    events = []
    ans = qa.ask("Kişisel veriler ne zaman silinir?", mode="agent", on_event=events.append)
    steps = [t for t in ans.trace if "tool" in t]
    assert [s["tool"] for s in steps] == ["get_article", "define"]
    assert provider.calls[0]["tools"] == [t.name for t in TOOLS]
    # the tool result is sent back as a "tool" message before the next turn
    assert provider.calls[1]["transcript"][-1]["role"] == "tool"
    assert "kvkk/m7/f1" in ans.citations  # shown via get_article, so the citation is valid
    assert "45" not in ans.answer  # invented number removed by the verifier
    assert any(e["type"] == "step" for e in events)


def test_agent_step_cap(retriever, corpus, scripted):
    loop = [
        Turn("", [ToolCall(f"c{i}", "search", {"query": "kira", "law": "tbk"})], stop_reason="tool_use")
        for i in range(MAX_STEPS + 1)
    ]
    provider = scripted(loop)
    qa = QA(retriever, corpus, provider=provider, abstain_logit=-99)
    ans = qa.ask("Kira artışı?", mode="agent")
    assert sum(1 for t in ans.trace if "tool" in t) == MAX_STEPS
    assert any(t.get("step") == "cap" for t in ans.trace) and ans.abstained


def test_tool_errors_are_returned_not_raised(retriever, corpus):
    qa = QA(retriever, corpus)
    res = qa.run_tool(ToolCall("x", "get_article", {"law": "kvkk", "madde": "999"}))
    assert res.is_error and "999" in res.content
    res = qa.run_tool(ToolCall("x", "effective_date", {"law": "kvkk"}))
    assert not res.is_error and "kvkk/m32" in res.content


def test_eval_gate(tmp_path, monkeypatch):
    results = {"embedders": {"emb": {"modes": {"hybrid": {"summary": {"recall@5": 0.8, "mrr": 0.6}}}}}}
    path = tmp_path / "r.json"
    path.write_text(json.dumps(results))
    th = tmp_path / "t.json"
    th.write_text(json.dumps({"emb": {"hybrid": {"recall@5": 0.75}}}))
    monkeypatch.setattr("mevzuat_rag.evaluate.THRESHOLDS", th)
    assert eval_main(["gate", "--results", str(path)]) == 0
    th.write_text(json.dumps({"emb": {"hybrid": {"recall@5": 0.85}}}))
    assert eval_main(["gate", "--results", str(path)]) == 1


def test_eval_set_is_valid():
    assert eval_main(["check"]) == 0


@pytest.fixture
def client(retriever, corpus, monkeypatch):
    monkeypatch.setenv("MEVZUAT_LAZY", "1")
    from fastapi.testclient import TestClient

    from mevzuat_rag import api

    api.state.qa = QA(retriever, corpus, provider=None, abstain_logit=-99)
    api.state.info = {"provider": "extractive"}
    with TestClient(api.app) as c:
        yield c


def test_api(client):
    assert client.get("/api/health").json()["status"] == "ok"
    r = client.get("/api/search", params={"q": "kira bedeli artışı", "k": 3})
    assert r.status_code == 200 and len(r.json()["hits"]) == 3
    assert client.get("/api/search", params={"q": "kira", "mode": "nope"}).status_code == 400
    art = client.get("/api/article", params={"id": "kvkk/m11"}).json()
    assert art["fikralar"][0]["id"] == "kvkk/m11/f1" and any(x["article_id"] == "kvkk/m7" for x in art["references"])
    assert client.get("/api/article", params={"id": "kvkk/m999"}).status_code == 404


def test_api_sse_stream(client):
    with client.stream(
        "GET", "/api/ask", params={"q": "Mesafeli satışta cayma hakkı süresi nedir?", "mode": "rag"}
    ) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        body = "".join(r.iter_text())
    events = [line.split(": ", 1)[1] for line in body.splitlines() if line.startswith("event: ")]
    assert events[0] == "retrieval" and events[-1] == "final" and "verification" in events
    final = json.loads(body.strip().split("data: ")[-1])
    assert final["answer"]["citations"]
    r = client.post("/api/ask", json={"question": "Kira artışı neye göre sınırlıdır?", "mode": "agent"})
    assert "event: final" in r.text


def test_retriever_build_rejects_bad_mode(retriever):
    with pytest.raises(ValueError):
        retriever.search("x", mode="bogus")
    assert isinstance(retriever, Retriever)
