"""Question answering: single-shot RAG and a tool-using agent.

Both start from the same hybrid retrieval. The agent can then call tools to
follow cross-references ("7 nci maddede belirtilen..."), look up statutory
definitions, search again (e.g. in another law) and check when a law came
into force, for at most ``MAX_STEPS`` tool rounds. Every answer goes through
the citation verifier; low retrieval confidence makes the system abstain
before any model is called.

Without an LLM (no key, no Ollama) the same pipeline runs with an extractive
baseline: it copies the best-matching fıkras with their citations, and the
baseline agent follows cross-references and definitions with fixed rules.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .corpus import Corpus, article_part
from .llm import ProviderError, ToolCall, ToolResult, ToolSpec, Turn
from .parse import AMEND_RE
from .retrieve import Hit, Retriever
from .sources import BY_ID, DOCUMENTS
from .text import fold, tokens
from .verify import ABSTAIN, Verification, split_sentences, verify

MAX_STEPS = 6
TOP_K = 6
# Abstain when the best reranked passage has a cross-encoder logit below this.
# Calibrated on the dev half of the eval set (see reports/eval.md).
DEFAULT_ABSTAIN_LOGIT = -0.37

Event = dict
EventCallback = Callable[[Event], None] | None

LAW_IDS = [d.doc_id for d in DOCUMENTS]
LAW_LIST = "\n".join(f"- {d.doc_id}: {d.name} ({d.short})" for d in DOCUMENTS)

RULES = f"""Kurallar:
- Yalnızca sana verilen mevzuat metinlerine dayan. Genel bilgini, içtihadı ya da yorumunu ekleme.
- Her cümlenin sonuna, noktadan önce, dayandığın fıkranın kimliğini köşeli parantezle yaz: [kvkk/m5/f2].
  Kimlikleri metinde gördüğün gibi aynen kullan; uydurma kimlik yazma. Birden fazla kaynak: [is/m53/f1][is/m53/f4].
- Sayıları, süreleri ve tutarları metindeki gibi aktar; hesap yapman gerekiyorsa adımı açıkça yaz.
- Metinler soruyu yanıtlamaya yetmiyorsa yalnızca şunu yaz: "{ABSTAIN}"
- Türkçe, sade ve kısa yaz: 2-6 cümle. Başlık, tablo ya da markdown kullanma.
- Bu bir hukuki danışmanlık değildir; bunu ayrıca yazmana gerek yok, arayüz gösteriyor."""

SYSTEM_RAG = f"""Sen Türk mevzuatı hakkında soruları yanıtlayan bir asistansın.
Sana soruyla ilgili mevzuat parçalarını veriyorum.

{RULES}"""

SYSTEM_AGENT = f"""Sen Türk mevzuatı hakkında soruları yanıtlayan bir araştırma asistanısın.
Sorunun yanında bir ilk arama sonucu var. Gerekirse araçları kullan:
- Bir madde başka bir maddeye atıf yapıyorsa ("5 inci maddede belirtilen şartlar") get_article ile o maddeyi getir.
- Bir kavramın kanuni tanımı gerekiyorsa define kullan.
- İlk sonuçlar yetmiyorsa ya da başka bir kanun gerekiyorsa search ile yeniden ara.
- Yürürlük tarihi sorulursa effective_date kullan.
En fazla {MAX_STEPS} araç turu kullanabilirsin; gereksiz araç çağırma. Yeterli bilgi toplayınca yanıtı yaz.

Derlemdeki mevzuat:
{LAW_LIST}

{RULES}"""

_LAW_ENUM = {"type": "string", "enum": LAW_IDS}
TOOLS = [
    ToolSpec(
        "search",
        "Mevzuatta hibrit arama (BM25 + vektör + yeniden sıralama). En ilgili madde parçalarını kimlikleriyle döndürür.",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Türkçe arama ifadesi"},
                "law": {"type": "string", "enum": [*LAW_IDS, "all"], "description": "Bir kanunla sınırla ya da all"},
            },
            "required": ["query", "law"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        "get_article",
        "Bir maddenin tam metnini getirir. Atıf yapılan maddeleri okumak için kullan. madde: '5', '7/A', 'Geçici 1', 'Ek 2'.",
        {
            "type": "object",
            "properties": {"law": _LAW_ENUM, "madde": {"type": "string"}},
            "required": ["law", "madde"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        "define",
        "Bir kavramın kanuni tanımını 'Tanımlar' maddelerinde arar (ör. 'açık rıza', 'veri sorumlusu', 'mesafeli sözleşme').",
        {
            "type": "object",
            "properties": {"term": {"type": "string"}, "law": {"type": "string", "enum": [*LAW_IDS, "all"]}},
            "required": ["term", "law"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        "effective_date",
        "Bir kanunun ya da yönetmeliğin kabul ve Resmî Gazete tarihini, yürürlük maddesini ve son değişiklik notlarını verir.",
        {
            "type": "object",
            "properties": {"law": _LAW_ENUM},
            "required": ["law"],
            "additionalProperties": False,
        },
    ),
]


@dataclass
class Answer:
    question: str
    mode: str
    provider: str
    answer: str
    abstained: bool
    citations: list[str]
    passages: list[dict]
    verification: dict
    trace: list[dict] = field(default_factory=list)
    retrieval_confidence: float | None = None
    latency_s: float = 0.0
    raw_answer: str = ""

    def to_json(self) -> dict:
        return self.__dict__.copy()


# ------------------------------------------------------------------ helpers
def fikra_lines(article: dict, start: int = 1, end: int | None = None) -> list[tuple[str, str]]:
    end = end or len(article["fikralar"])
    return [(f"{article['id']}/f{k}", article["fikralar"][k - 1]) for k in range(start, end + 1)]


def render_article(article: dict, start: int = 1, end: int | None = None) -> str:
    num = article["number"]
    label = f"{num}. Madde" if num.startswith(("Geçici", "Ek")) else f"Madde {num}"
    head = f"### [{article['id']}] {article['law']} {label}" + (f" – {article['title']}" if article["title"] else "")
    if article["repealed"]:
        head += " (mülga)"
    body = "\n".join(f"[{fid}] {text}" for fid, text in fikra_lines(article, start, end))
    return f"{head}\n{body}"


def render_hits(hits: list[Hit], corpus: Corpus) -> tuple[str, list[str]]:
    parts, shown = [], []
    for h in hits:
        a = corpus.get(h.chunk.article_id)
        parts.append(render_article(a, h.chunk.fikra_start, h.chunk.fikra_end))
        shown += [h.chunk.article_id] + [fid for fid, _ in fikra_lines(a, h.chunk.fikra_start, h.chunk.fikra_end)]
    return "\n\n".join(parts), shown


def passage_json(h: Hit, corpus: Corpus) -> dict:
    d = h.to_json()
    a = corpus.get(h.chunk.article_id)
    d["source_url"] = a["source_url"]
    d["fikralar"] = [{"id": fid, "text": t} for fid, t in fikra_lines(a, h.chunk.fikra_start, h.chunk.fikra_end)]
    return d


DEFINITION_Q = re.compile(
    r"\b(nedir|ne demek(tir)?|ne anlama gel\w*|tanımı\w*|kime denir|kimdir|neyi ifade eder)\b", re.I
)


# ----------------------------------------------------------------- the system
class QA:
    def __init__(
        self,
        retriever: Retriever,
        corpus: Corpus | None = None,
        provider=None,
        abstain_logit: float = DEFAULT_ABSTAIN_LOGIT,
        retrieval_mode: str = "hybrid_rerank",
        trace_dir: Path | None = None,
    ) -> None:
        self.retriever = retriever
        self.corpus = corpus or Corpus()
        self.provider = provider
        self.abstain_logit = abstain_logit
        self.retrieval_mode = retrieval_mode
        self.trace_dir = trace_dir

    @property
    def provider_name(self) -> str:
        if self.provider is None:
            return "extractive"
        return f"{self.provider.name}:{getattr(self.provider, 'model', '')}"

    # ----------------------------------------------------------- retrieval
    def retrieve(self, question: str, k: int = TOP_K, doc_ids=None) -> list[Hit]:
        return self.retriever.search(question, k=k, mode=self.retrieval_mode, doc_ids=doc_ids)

    def confident(self, hits: list[Hit]) -> tuple[bool, float | None]:
        if not hits:
            return False, None
        top = hits[0]
        if top.rerank_prob is None:  # no reranker: no calibrated signal, never abstain early
            return True, None
        return top.score >= self.abstain_logit, top.score

    # ----------------------------------------------------------------- tools
    def run_tool(self, call: ToolCall) -> ToolResult:
        args = call.args or {}
        try:
            if call.name == "search":
                q = str(args.get("query", "")).strip()
                if not q:
                    raise ValueError("query is required")
                law = args.get("law") or "all"
                hits = self.retrieve(q, k=5, doc_ids=None if law == "all" else [law])
                text, shown = render_hits(hits, self.corpus)
                return ToolResult(call.id, call.name, text or "Sonuç yok.", {"hits": hits, "shown": shown})
            if call.name == "get_article":
                law, madde = args.get("law"), str(args.get("madde", ""))
                if law not in BY_ID:
                    raise ValueError(f"unknown law {law!r}")
                a = self.corpus.lookup(law, madde)
                if a is None:
                    raise ValueError(f"{BY_ID[law].short} içinde '{madde}' maddesi yok")
                shown = [a["id"]] + [fid for fid, _ in fikra_lines(a)]
                return ToolResult(call.id, call.name, render_article(a), {"article": a, "shown": shown})
            if call.name == "define":
                term = str(args.get("term", "")).strip()
                law = args.get("law") or "all"
                defs = self.corpus.define(term, None if law == "all" else law)
                if not defs:
                    return ToolResult(call.id, call.name, f"'{term}' için tanım bulunamadı.", {"definitions": []})
                text = "\n".join(f"[{d['ref']}] {d['law']} – {d['term']}: {d['definition']}" for d in defs)
                shown = [d["ref"] for d in defs] + [d["article_id"] for d in defs]
                return ToolResult(call.id, call.name, text, {"definitions": defs, "shown": shown})
            if call.name == "effective_date":
                law = args.get("law")
                if law not in BY_ID:
                    raise ValueError(f"unknown law {law!r}")
                info = self.corpus.effective(law)
                shown = []
                if info["yururluk_article"]:
                    a = self.corpus.get(info["yururluk_article"])
                    shown = [a["id"]] + [fid for fid, _ in fikra_lines(a)]
                    info["yururluk_text"] = render_article(a)
                return ToolResult(
                    call.id, call.name, json.dumps(info, ensure_ascii=False, indent=1), {**info, "shown": shown}
                )
            raise ValueError(f"unknown tool {call.name!r}")
        except (ValueError, KeyError, TypeError) as exc:
            return ToolResult(call.id, call.name, f"Hata: {exc}", None, is_error=True)

    # ------------------------------------------------------------ pipelines
    def ask(self, question: str, mode: str = "agent", on_event: EventCallback = None) -> Answer:
        t0 = time.perf_counter()
        emit = on_event or (lambda e: None)
        question = question.strip()
        hits = self.retrieve(question)
        passages = [passage_json(h, self.corpus) for h in hits]
        emit({"type": "retrieval", "passages": passages})
        ok, conf = self.confident(hits)
        trace: list[dict] = [
            {"step": "retrieve", "mode": self.retrieval_mode, "hits": [h.chunk.chunk_id for h in hits]}
        ]
        if not ok:
            trace.append({"step": "abstain", "reason": f"top rerank logit {conf:.2f} < {self.abstain_logit}"})
            v = verify(ABSTAIN, self.corpus, [])
            emit({"type": "token", "text": ABSTAIN})
            return self._finish(question, mode, ABSTAIN, v, passages, trace, conf, t0, emit)

        context, shown = render_hits(hits, self.corpus)
        if mode == "rag":
            raw = self._rag_answer(question, hits, context, emit)
        elif mode == "agent":
            raw, extra_shown = self._agent_answer(question, hits, context, emit, trace)
            shown += extra_shown
        else:
            raise ValueError("mode must be 'rag' or 'agent'")
        v = verify(raw, self.corpus, shown)
        return self._finish(question, mode, raw, v, passages, trace, conf, t0, emit)

    def _finish(self, question, mode, raw, v: Verification, passages, trace, conf, t0, emit) -> Answer:
        emit({"type": "verification", "verification": v.to_json()})
        ans = Answer(
            question=question,
            mode=mode,
            provider=self.provider_name,
            answer=v.answer,
            abstained=v.abstained,
            citations=v.citations,
            passages=passages,
            verification=v.to_json(),
            trace=trace,
            retrieval_confidence=conf,
            latency_s=round(time.perf_counter() - t0, 3),
            raw_answer=raw,
        )
        if self.trace_dir:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            path = self.trace_dir / f"{time.strftime('%Y%m%d')}.jsonl"
            with path.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps({"id": uuid.uuid4().hex[:8], **ans.to_json()}, ensure_ascii=False, default=str) + "\n"
                )
        emit({"type": "final", "answer": ans.to_json()})
        return ans

    def _user_message(self, question: str, context: str) -> str:
        return f"Mevzuat parçaları:\n\n{context}\n\nSoru: {question}"

    def _rag_answer(self, question: str, hits: list[Hit], context: str, emit) -> str:
        if self.provider is None:
            text = extractive_answer(question, hits, self.corpus)
            emit({"type": "token", "text": text})
            return text
        transcript = [{"role": "user", "content": self._user_message(question, context)}]
        turn = self.provider.turn(SYSTEM_RAG, transcript, [], lambda t: emit({"type": "token", "text": t}))
        return turn.text

    def _agent_answer(self, question, hits, context, emit, trace) -> tuple[str, list[str]]:
        if self.provider is None:
            return self._baseline_agent(question, hits, emit, trace)
        transcript: list[dict] = [{"role": "user", "content": self._user_message(question, context)}]
        shown: list[str] = []
        tokens_cb = lambda t: emit({"type": "token", "text": t})  # noqa: E731
        for step in range(1, MAX_STEPS + 2):
            final_round = step > MAX_STEPS
            if final_round:
                transcript.append(
                    {"role": "user", "content": "Araç sınırına ulaşıldı. Elindeki metinlerle yanıtı şimdi yaz."}
                )
            try:
                turn: Turn = self.provider.turn(SYSTEM_AGENT, transcript, TOOLS, tokens_cb)
            except ProviderError as exc:
                trace.append({"step": "error", "error": str(exc)})
                return ABSTAIN, shown
            transcript.append({"role": "assistant", "turn": turn})
            if not turn.tool_calls:
                return turn.text, shown
            if final_round:
                trace.append({"step": "cap", "note": "model kept calling tools after the cap"})
                return turn.text or ABSTAIN, shown
            results = []
            for call in turn.tool_calls:
                res = self.run_tool(call)
                results.append(res)
                if isinstance(res.data, dict):
                    shown += res.data.get("shown", [])
                ev = {
                    "step": step,
                    "tool": call.name,
                    "args": call.args,
                    "error": res.is_error,
                    "result": res.content[:400],
                }
                trace.append(ev)
                emit({"type": "step", **ev})
            transcript.append({"role": "tool", "results": results})
        return ABSTAIN, shown

    def _baseline_agent(self, question, hits, emit, trace) -> tuple[str, list[str]]:
        """Rule-based agent used without an LLM: follow the cross-references of
        the top two articles and look up a definition for 'X nedir' questions."""
        shown: list[str] = []
        extra: list[tuple[str, str]] = []  # (fikra id, text) candidates from tools
        step = 0
        if DEFINITION_Q.search(question):
            term = DEFINITION_Q.sub(" ", question)
            term = re.sub(
                r"(?i)\b(kvkk|tkhk|iş kanunu|borçlar kanunu|kanun\w*|yönetmeli\w*|göre|'?(da|de)ki|\?)\b", " ", term
            )
            term = " ".join(term.replace("?", " ").split())
            step += 1
            res = self.run_tool(ToolCall(f"b{step}", "define", {"term": term, "law": "all"}))
            ev = {"step": step, "tool": "define", "args": {"term": term, "law": "all"}, "error": res.is_error}
            trace.append(ev)
            emit({"type": "step", **ev})
            if res.data:
                shown += res.data.get("shown", [])
                extra += [(d["ref"], f"{d['term']}: {d['definition']}") for d in res.data.get("definitions", [])[:2]]
        for h in hits[:2]:
            for ref in self.corpus.find_references(self.corpus.get(h.chunk.article_id))[:2]:
                if step >= MAX_STEPS:
                    break
                target = self.corpus.get(ref.article_id)
                step += 1
                args = {"law": target["doc_id"], "madde": target["number"]}
                res = self.run_tool(ToolCall(f"b{step}", "get_article", args))
                ev = {"step": step, "tool": "get_article", "args": args, "error": res.is_error, "via": ref.phrase}
                trace.append(ev)
                emit({"type": "step", **ev})
                if res.data:
                    shown += res.data.get("shown", [])
                    lines = fikra_lines(target)
                    if ref.fikra and 0 < ref.fikra <= len(lines):
                        lines = [lines[ref.fikra - 1]]
                    extra += lines
        text = extractive_answer(question, hits, self.corpus, extra=extra)
        emit({"type": "token", "text": text})
        return text, shown


# --------------------------------------------------------------- extractive
BENT_LABEL = re.compile(r"^(?:[a-zçğıöşü]{1,2}|\d{1,2})\)\s*")


def _units(text: str) -> list[str]:
    """Split a fıkra into quotable units. A bent ("b) Beş yıldan fazla...") is
    quoted together with the fıkra's lead line so it reads as a sentence."""
    out = []
    lines = [x.strip() for x in text.split("\n") if x.strip()]
    lead = re.sub(r"^\(\d+\)\s*", "", lines[0]) if lines else ""
    for i, line in enumerate(lines):
        if i > 0 and BENT_LABEL.match(line) and lead.endswith((":", ";")):
            out.append(f"{lead.rstrip(':;')} … {BENT_LABEL.sub('', line)}")
            continue
        for sent in re.split(r"(?<=[.;])\s+(?=[A-ZÇĞİÖŞÜ(])", line):
            if len(sent.strip()) > 15:
                out.append(sent.strip())
    return out


def extractive_answer(
    question: str, hits: list[Hit], corpus: Corpus, extra: list[tuple[str, str]] | None = None
) -> str:
    """Quote the 2-3 units with the highest overlap with the question, each with
    its fıkra citation. No model, no paraphrase: a floor for the LLM providers."""
    q = set(tokens(question))
    cands: list[tuple[float, str, str]] = []
    for rank, h in enumerate(hits[:4]):
        a = corpus.get(h.chunk.article_id)
        for fid, ftext in fikra_lines(a, h.chunk.fikra_start, h.chunk.fikra_end):
            for u in _units(ftext):
                ov = len(q & set(tokens(u))) / max(len(q), 1)
                cands.append((ov + 0.15 / (rank + 1), fid, u))
    for fid, ftext in extra or []:
        for u in _units(ftext):
            ov = len(q & set(tokens(u))) / max(len(q), 1)
            cands.append((ov + 0.05, fid, u))
    cands.sort(key=lambda x: -x[0])
    picked, seen_text = [], set()
    for score, fid, u in cands:
        clean = BENT_LABEL.sub("", re.sub(r"^\(\d+\)\s*", "", u)).rstrip(" ,;:")
        key = fold(clean)[:80]
        if key in seen_text or score < 0.2:
            continue
        seen_text.add(key)
        clean = " ".join(AMEND_RE.sub(" ", clean).split())
        if not clean:
            continue
        clean = clean[0].upper() + clean[1:]
        # one citation per sentence, so the verifier can check each of them
        picked.append(" ".join(f"{part.rstrip('.')} [{fid}]." for part in split_sentences(clean)))
        if len(picked) == 3:
            break
    return " ".join(picked) if picked else ABSTAIN


def shown_articles(ids: list[str]) -> set[str]:
    return {article_part(i) for i in ids}
