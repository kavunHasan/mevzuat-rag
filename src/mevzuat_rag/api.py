"""REST API with server-sent events.

    GET  /api/health                 status, models, provider
    GET  /api/search?q=...&k=8       retrieved passages (mode, law optional)
    GET  /api/article?id=kvkk/m5     one article with its fıkras
    GET  /api/ask?q=...&mode=agent   SSE stream (EventSource-friendly)
    POST /api/ask {"question", "mode"} the same stream for fetch() clients

SSE events: ``retrieval`` (passages), ``step`` (agent tool call), ``token``
(answer text as it is generated), ``verification`` (citation check),
``final`` (the verified answer), ``error``.

    uvicorn mevzuat_rag.api:app --port 8000     # UI at http://localhost:8000
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config
from .corpus import Corpus
from .qa import DEFAULT_ABSTAIN_LOGIT, QA, fikra_lines
from .retrieve import MODES, Retriever
from .sources import BY_ID, DOCUMENTS

WEB_DIR = Path(os.environ.get("MEVZUAT_WEB_DIR", config.ROOT / "web"))


class State:
    qa: QA | None = None
    lock = threading.Lock()  # the models are not shared across threads
    info: dict = {}


state = State()


def build_qa() -> QA:
    from .llm import make_provider

    retriever = Retriever.build()
    provider = make_provider()
    threshold = float(os.environ.get("MEVZUAT_ABSTAIN_LOGIT", DEFAULT_ABSTAIN_LOGIT))
    trace_dir = os.environ.get("MEVZUAT_TRACE_DIR")
    qa = QA(retriever, Corpus(), provider, abstain_logit=threshold, trace_dir=Path(trace_dir) if trace_dir else None)
    state.info = {
        "chunks": len(retriever.chunks),
        "embedder": retriever.embedder.name if retriever.embedder else None,
        "reranker": getattr(retriever.reranker, "name", None),
        "qdrant": "server" if config.QDRANT_URL else "embedded",
        "provider": qa.provider_name,
        "abstain_logit": threshold,
        "documents": [{"doc_id": d.doc_id, "name": d.name, "short": d.short} for d in DOCUMENTS],
    }
    return qa


@asynccontextmanager
async def lifespan(app: FastAPI):
    if state.qa is None and os.environ.get("MEVZUAT_LAZY") != "1":
        state.qa = await asyncio.to_thread(build_qa)
    yield


app = FastAPI(title="mevzuat-rag", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


def get_qa() -> QA:
    if state.qa is None:
        state.qa = build_qa()
    return state.qa


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    mode: str = Field(default="agent", pattern="^(agent|rag)$")


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok" if state.qa is not None else "starting", **state.info}


@app.get("/api/search")
def search(
    q: str = Query(min_length=2, max_length=500),
    k: int = Query(default=8, ge=1, le=30),
    mode: str = Query(default="hybrid_rerank"),
    law: str | None = None,
) -> dict:
    if mode not in MODES:
        raise HTTPException(400, f"mode must be one of {MODES}")
    if law and law not in BY_ID:
        raise HTTPException(400, f"unknown law {law}")
    qa = get_qa()
    with state.lock:
        hits = qa.retriever.search(q, k=k, mode=mode, doc_ids=[law] if law else None)
    return {"query": q, "mode": mode, "hits": [h.to_json() for h in hits]}


@app.get("/api/article")
def article(id: str = Query(min_length=3, max_length=60)) -> dict:
    qa = get_qa()
    a = qa.corpus.get(id)
    if a is None:
        raise HTTPException(404, f"no article {id}")
    return {
        **{
            k: a[k]
            for k in ("id", "doc_id", "law", "number", "title", "section", "repealed", "source_url", "retrieved_at")
        },
        "fikralar": [{"id": fid, "text": t} for fid, t in fikra_lines(a)],
        "references": [r.__dict__ for r in qa.corpus.find_references(a)],
    }


def _sse(event: dict) -> str:
    return f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"


async def _stream(question: str, mode: str):
    qa = get_qa()
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def emit(event: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def work() -> None:
        try:
            with state.lock:
                qa.ask(question, mode=mode, on_event=emit)
        except Exception as exc:  # report to the client instead of dropping the stream
            emit({"type": "error", "error": f"{type(exc).__name__}: {exc}"})
        finally:
            emit({"type": "_done"})

    threading.Thread(target=work, daemon=True).start()
    while True:
        event = await queue.get()
        if event["type"] == "_done":
            break
        yield _sse(event)


SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


@app.get("/api/ask")
async def ask_get(
    q: str = Query(min_length=3, max_length=500), mode: str = Query(default="agent", pattern="^(agent|rag)$")
):
    return StreamingResponse(_stream(q, mode), media_type="text/event-stream", headers=SSE_HEADERS)


@app.post("/api/ask")
async def ask_post(req: AskRequest):
    return StreamingResponse(_stream(req.question, req.mode), media_type="text/event-stream", headers=SSE_HEADERS)


if WEB_DIR.exists() and os.environ.get("MEVZUAT_SERVE_UI", "1") == "1":
    # mounted last, so every /api route above takes precedence
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="ui")
