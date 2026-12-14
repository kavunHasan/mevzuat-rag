"""Evaluation.

    python -m mevzuat_rag.evaluate check                 # validate eval/questions.jsonl against the corpus
    python -m mevzuat_rag.evaluate retrieval             # recall@k / MRR per retrieval mode and embedder
    python -m mevzuat_rag.evaluate answers --mode agent  # answers: citations, facts, faithfulness, abstention
    python -m mevzuat_rag.evaluate gate                  # fail if retrieval is below eval/thresholds.json

Retrieval metrics are at article level: a split article counts once, at the
rank of its best chunk.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import config
from .corpus import Corpus
from .metrics import KS, abstention_scores, answer_scores, fact_present, mean, retrieval_scores
from .retrieve import MODES, Retriever, to_articles

QUESTIONS = config.EVAL_DIR / "questions.jsonl"
THRESHOLDS = config.EVAL_DIR / "thresholds.json"
RETRIEVAL_JSON = config.REPORTS_DIR / "retrieval.json"


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def dev_test_split(items: list[dict]) -> tuple[list[dict], list[dict]]:
    """Deterministic halves (odd/even ids) used to calibrate the abstention
    threshold on one half and report it on the other."""
    dev = [x for x in items if int(x["id"][1:]) % 2 == 1]
    test = [x for x in items if int(x["id"][1:]) % 2 == 0]
    return dev, test


# --------------------------------------------------------------------- check
def check(questions: list[dict], corpus: Corpus) -> int:
    problems = 0
    for item in questions:
        for g in item["gold"]:
            if corpus.get(g) is None or corpus.get(g)["id"] != g:
                print(f"{item['id']}: gold {g} does not exist")
                problems += 1
        texts = [corpus.get(g)["text"] for g in item["gold"] if corpus.get(g)]
        for fact in item["facts"]:
            hits = [g for g, t in zip(item["gold"], texts, strict=False) if fact_present(fact, t)]
            if not hits:
                print(f"{item['id']}: fact {fact!r} not found in gold {item['gold']}")
                problems += 1
        if item["type"] == "unanswerable" and item["gold"]:
            print(f"{item['id']}: unanswerable question with gold")
            problems += 1
    ids = [x["id"] for x in questions]
    if len(ids) != len(set(ids)):
        print("duplicate ids")
        problems += 1
    print(f"{len(questions)} questions, {problems} problems")
    return problems


# ----------------------------------------------------------------- retrieval
def eval_retrieval(retriever: Retriever, questions: list[dict], modes=MODES, k: int = 10) -> dict:
    answerable = [q for q in questions if q["gold"]]
    out: dict = {}
    for mode in modes:
        if mode.startswith("hybrid_rerank") and retriever.reranker is None:
            continue
        rows, t0 = [], time.perf_counter()
        for item in answerable:
            hits = retriever.search(item["question"], k=k + 5, mode=mode)
            ranked = to_articles(hits)[:k]
            rows.append(
                {
                    "id": item["id"],
                    "type": item["type"],
                    "ranked": ranked,
                    **retrieval_scores(ranked, item["gold"], item["match"]),
                }
            )
        secs = (time.perf_counter() - t0) / max(len(answerable), 1)
        summary = {m: round(mean(r[m] for r in rows), 4) for m in [f"recall@{k_}" for k_ in KS] + ["mrr"]}
        by_type = {}
        for t in sorted({r["type"] for r in rows}):
            sub = [r for r in rows if r["type"] == t]
            by_type[t] = {
                "n": len(sub),
                "recall@5": round(mean(r["recall@5"] for r in sub), 4),
                "mrr": round(mean(r["mrr"] for r in sub), 4),
            }
        out[mode] = {"summary": summary, "by_type": by_type, "seconds_per_query": round(secs, 3), "rows": rows}
        print(f"  {mode:14s} " + "  ".join(f"{m}={v:.3f}" for m, v in summary.items()) + f"  ({secs:.2f}s/q)")
    return out


def run_retrieval(args) -> None:
    questions = load_questions()
    results = (
        json.loads(RETRIEVAL_JSON.read_text(encoding="utf-8")) if RETRIEVAL_JSON.exists() and not args.fresh else {}
    )
    results.setdefault("embedders", {})
    for model in args.embedders:
        label = Path(model).name if Path(model).exists() else model
        print(f"embedder {label}")
        retriever = Retriever.build(embed_model=model, rerank_model=args.reranker, qdrant_path=args.qdrant_path)
        modes = args.modes or (MODES if model == args.embedders[0] else ("dense", "hybrid", "hybrid_rerank"))
        res = eval_retrieval(retriever, questions, modes)
        results["embedders"][label] = {"model": model, "reranker": args.reranker, "modes": res}
        retriever.store.client.close()
    results["questions"] = len([q for q in questions if q["gold"]])
    results["generated_at"] = time.strftime("%Y-%m-%d")
    config.REPORTS_DIR.mkdir(exist_ok=True)
    out = Path(args.out) if args.out else RETRIEVAL_JSON
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"-> {out}")


# ------------------------------------------------------------------- answers
def calibrate_abstention(retriever: Retriever, questions: list[dict]) -> dict:
    """Pick the rerank-logit threshold that maximises abstention F1 on the dev
    half; report it on both halves."""
    rows = []
    for item in questions:
        hits = retriever.search(item["question"], k=1, mode="hybrid_rerank")
        rows.append({"id": item["id"], "top": hits[0].score if hits else -99.0, "unanswerable": not item["gold"]})
    dev_ids = {x["id"] for x in dev_test_split(questions)[0]}

    def f1(th, subset):
        sub = [r for r in rows if r["id"] in subset]
        tp = sum(r["top"] < th and r["unanswerable"] for r in sub)
        fp = sum(r["top"] < th and not r["unanswerable"] for r in sub)
        fn = sum(r["top"] >= th and r["unanswerable"] for r in sub)
        p = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        return (2 * p * rc / (p + rc) if p + rc else 0.0), p, rc

    candidates = sorted({round(r["top"], 2) for r in rows})
    best = max(candidates + [-99.0], key=lambda th: (f1(th, dev_ids)[0], -abs(th)))
    test_ids = {r["id"] for r in rows} - dev_ids
    return {
        "threshold": best,
        "dev": dict(zip(("f1", "precision", "recall"), f1(best, dev_ids), strict=True)),
        "test": dict(zip(("f1", "precision", "recall"), f1(best, test_ids), strict=True)),
        "scores": rows,
    }


def run_answers(args) -> None:
    from .llm import make_provider
    from .qa import QA

    questions = load_questions()
    if args.limit:
        questions = questions[: args.limit]
    retriever = Retriever.build(embed_model=args.embedder, rerank_model=args.reranker, qdrant_path=args.qdrant_path)
    corpus = Corpus()
    provider = make_provider(args.provider)
    threshold = args.threshold
    calib = None
    if threshold is None and retriever.reranker is not None:
        calib = calibrate_abstention(retriever, load_questions())
        threshold = calib["threshold"]
        print(f"abstention threshold (dev half) = {threshold:.2f}  test F1 = {calib['test']['f1']:.2f}")
    qa = QA(retriever, corpus, provider, abstain_logit=threshold if threshold is not None else -99.0)
    rows = []
    for item in questions:
        ans = qa.ask(item["question"], mode=args.mode)
        sc = answer_scores(item, ans.answer, ans.citations, ans.abstained)
        rows.append(
            {
                "id": item["id"],
                "type": item["type"],
                "question": item["question"],
                "gold": item["gold"],
                "answer": ans.answer,
                "raw_answer": ans.raw_answer,
                "citations": ans.citations,
                "faithfulness": ans.verification["faithfulness"],
                "rejected_sentences": [
                    s["text"] for s in ans.verification["sentences"] if s["status"] not in ("supported", "weak", "meta")
                ],
                "tools": [t["tool"] for t in ans.trace if "tool" in t],
                "latency_s": ans.latency_s,
                **sc,
            }
        )
        mark = "ABST" if ans.abstained else f"cp={sc['citation_precision']}"
        print(f"  {item['id']} {item['type'][:5]:5s} {mark}  {ans.answer[:90]!r}")
    answered = [r for r in rows if not r["abstained"] and not r["unanswerable"]]
    summary = {
        "provider": qa.provider_name,
        "mode": args.mode,
        "questions": len(rows),
        "answered": len(answered),
        "citation_precision": mean(r["citation_precision"] for r in answered),
        "citation_recall": mean(r["citation_recall"] for r in answered),
        "fact_recall": mean(r["facts"] for r in answered),
        "faithfulness": mean(r["faithfulness"] for r in rows if not r["abstained"]),
        "answerable_abstained": sum(r["abstained"] for r in rows if not r["unanswerable"]),
        "abstention": abstention_scores(rows),
        "mean_tool_calls": mean(len(r["tools"]) for r in rows),
        "mean_latency_s": mean(r["latency_s"] for r in rows),
        "abstain_threshold": threshold,
    }
    if calib:
        summary["abstention_calibration"] = {k: calib[k] for k in ("threshold", "dev", "test")}
    name = summary["provider"].split(":")[0]
    out = config.REPORTS_DIR / f"answers_{name}_{args.mode}.json"
    out.write_text(
        json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"-> {out}")


# ---------------------------------------------------------------------- gate
def run_gate(args) -> int:
    th = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    failures = []
    for emb, modes in th.items():
        if emb.startswith("_"):
            continue
        got = results["embedders"].get(emb)
        if got is None:
            failures.append(f"{emb}: no results")
            continue
        for mode, metrics in modes.items():
            for metric, minimum in metrics.items():
                value = got["modes"].get(mode, {}).get("summary", {}).get(metric)
                ok = value is not None and value + 1e-9 >= minimum
                print(f"{'ok  ' if ok else 'FAIL'} {emb} {mode} {metric}: {value} (min {minimum})")
                if not ok:
                    failures.append(f"{emb}/{mode}/{metric}")
    if failures:
        print(f"eval gate failed: {', '.join(failures)}")
        return 1
    print("eval gate passed")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="mevzuat-rag evaluation")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    r = sub.add_parser("retrieval")
    r.add_argument("--embedders", nargs="+", default=[config.BASE_EMBED_MODEL])
    r.add_argument("--reranker", default=config.RERANK_MODEL)
    r.add_argument("--modes", nargs="*")
    r.add_argument("--qdrant-path", default=None)
    r.add_argument("--out", default=None)
    r.add_argument("--fresh", action="store_true", help="do not merge into the existing results file")
    a = sub.add_parser("answers")
    a.add_argument("--mode", choices=("rag", "agent"), default="agent")
    a.add_argument("--provider", default=None, help="claude | ollama | extractive (default: auto)")
    a.add_argument("--embedder", default=config.EMBED_MODEL)
    a.add_argument("--reranker", default=config.RERANK_MODEL)
    a.add_argument("--threshold", type=float, default=None)
    a.add_argument("--qdrant-path", default=None)
    a.add_argument("--limit", type=int, default=0)
    g = sub.add_parser("gate")
    g.add_argument("--results", default=str(RETRIEVAL_JSON))
    args = ap.parse_args(argv)
    if args.cmd == "check":
        return 1 if check(load_questions(), Corpus()) else 0
    if args.cmd == "retrieval":
        run_retrieval(args)
    elif args.cmd == "answers":
        run_answers(args)
    elif args.cmd == "gate":
        return run_gate(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
