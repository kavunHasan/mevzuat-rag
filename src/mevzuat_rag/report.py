"""Reports, recorded demo answers and the static site.

python -m mevzuat_rag.report examples   # run the QA system on the demo questions -> reports/examples.json
python -m mevzuat_rag.report markdown   # reports/eval.md + docs/*.png from the JSON results
python -m mevzuat_rag.report site       # _site/: the web app in static mode + data (no models needed)
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from . import config
from .corpus import Corpus, article_part

DEMO_QUESTIONS = [
    ("q030", "agent"),  # internet alışverişi cayma
    ("q079", "agent"),  # aydınlatma -> art. 11 (xref)
    ("q015", "agent"),  # silme şartları -> art. 7 (xref)
    ("q065", "agent"),  # kira artışı TÜFE
    ("q045", "agent"),  # bildirim süresi, 2 yıl
    ("q001", "agent"),  # açık rıza tanımı
    ("q085", "agent"),  # iş arama izni + bildirim süresi (multi-hop)
    ("q076", "rag"),  # işyeri devri, iki kanun
    ("q091", "agent"),  # kıdem tazminatı tavanı (old Law 1475, not in the corpus) -> abstain
    ("q092", "agent"),  # nafaka -> abstain
]
SITE_DIR = config.ROOT / "_site"
DOCS_DIR = config.ROOT / "docs"


def _load(name: str) -> dict | None:
    p = config.REPORTS_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


# ------------------------------------------------------------------ examples
def run_examples(args) -> None:
    from .evaluate import load_questions
    from .llm import make_provider
    from .qa import QA
    from .retrieve import Retriever

    questions = {q["id"]: q for q in load_questions()}
    retriever = Retriever.build(embed_model=args.embedder)
    corpus = Corpus()
    qa = QA(retriever, corpus, make_provider(args.provider), abstain_logit=args.threshold)
    examples, article_ids = [], set()
    for qid, mode in DEMO_QUESTIONS:
        item = questions[qid]
        ans = qa.ask(item["question"], mode=mode).to_json()
        ans.update(id=qid, type=item["type"], gold=item["gold"])
        examples.append(ans)
        article_ids |= {p["article_id"] for p in ans["passages"]} | {article_part(c) for c in ans["citations"]}
        for t in ans["trace"]:
            if t.get("tool") == "get_article":
                a = corpus.lookup(t["args"].get("law"), t["args"].get("madde", ""))
                if a:
                    article_ids.add(a["id"])
        print(f"{qid} {mode}: {ans['answer'][:100]!r}")
    articles = {}
    for aid in sorted(article_ids):
        a = corpus.get(aid)
        articles[aid] = {
            **{k: a[k] for k in ("id", "law", "number", "title", "section", "source_url", "retrieved_at")},
            "fikralar": [{"id": f"{aid}/f{k}", "text": t} for k, t in enumerate(a["fikralar"], start=1)],
        }
    docs = json.loads((config.CORPUS_DIR / "documents.json").read_text(encoding="utf-8"))
    _write(
        config.REPORTS_DIR / "examples.json",
        {
            "generated_at": time.strftime("%Y-%m-%d"),
            "provider": qa.provider_name,
            "embedder": args.embedder,
            "abstain_logit": args.threshold,
            "documents": docs,
            "examples": examples,
            "articles": articles,
        },
    )


# ------------------------------------------------------------------ markdown
MODE_NAMES = {"bm25": "BM25", "dense": "Dense (Qdrant)", "hybrid": "Hybrid (RRF)", "hybrid_rerank": "Hybrid + rerank"}


def _f(v, pct=True) -> str:
    if v is None:
        return "–"
    return f"{100 * v:.1f}" if pct else f"{v:.3f}"


def answer_summaries() -> list[dict]:
    out = []
    for p in sorted(config.REPORTS_DIR.glob("answers_*.json")):
        out.append(json.loads(p.read_text(encoding="utf-8"))["summary"])
    return out


def markdown(args) -> None:
    ret = _load("retrieval.json")
    ft = _load("finetune.json")
    lines = [
        "# Evaluation report",
        "",
        f"Generated {time.strftime('%Y-%m-%d')} by `python -m mevzuat_rag.report markdown`.",
        "",
    ]
    if ret:
        lines += [
            "## Retrieval",
            "",
            f"{ret['questions']} answerable questions from `eval/questions.jsonl`, article level "
            "(a split article counts once, at its best chunk). Recall@k for multi-hop questions is the "
            "fraction of the required articles found.",
            "",
            "| Embedder | Method | R@1 | R@3 | R@5 | R@10 | MRR | s/query |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for emb, res in ret["embedders"].items():
            for mode, r in res["modes"].items():
                s = r["summary"]
                lines.append(
                    f"| {emb} | {MODE_NAMES.get(mode, mode)} | {_f(s['recall@1'])} | {_f(s['recall@3'])} | "
                    f"{_f(s['recall@5'])} | {_f(s['recall@10'])} | {_f(s['mrr'], False)} | {r['seconds_per_query']} |"
                )
        lines += ["", "Recall@5 by question type:", "", "| Embedder | Method | " + " | ".join(_types(ret)) + " |"]
        lines.append("|---|---|" + "---|" * len(_types(ret)))
        for emb, res in ret["embedders"].items():
            for mode, r in res["modes"].items():
                bt = r["by_type"]
                cells = [f"{_f(bt[t]['recall@5'])} (n={bt[t]['n']})" if t in bt else "–" for t in _types(ret)]
                lines.append(f"| {emb} | {MODE_NAMES.get(mode, mode)} | " + " | ".join(cells) + " |")
        lines.append("")
    if ft and "finetuned" in ft.get("models", {}):
        b, f = ft["models"]["base"], ft["models"]["finetuned"]
        tr = ft.get("training", {})
        lines += [
            "## Embedding fine-tuning",
            "",
            f"multilingual-e5-small fine-tuned on {tr.get('train_pairs')} synthetic question→article pairs from "
            f"{', '.join(tr.get('train_laws', []))}; {tr.get('epochs')} epoch, batch {tr.get('batch_size')}, lr "
            f"{tr.get('lr')}, InfoNCE with in-batch + BM25 hard negatives, {round(tr.get('train_seconds', 0) / 60, 1)} "
            f"min on CPU (torch {tr.get('torch')}). Held out: {', '.join(ft['heldout_laws'])} "
            f"({ft['heldout_pairs']} synthetic pairs, never seen in training), searched against the whole corpus.",
            "",
            "| Set | Model | R@1 | R@5 | R@10 | MRR |",
            "|---|---|---|---|---|---|",
        ]
        for key, label in (("heldout", "held-out laws"), ("train_sample", "training laws (sample)")):
            for name, m in (("base", b), ("fine-tuned", f)):
                s = m[key]
                lines.append(
                    f"| {label} | {name} | {_f(s['recall@1'])} | {_f(s['recall@5'])} | {_f(s['recall@10'])} | {_f(s['mrr'], False)} |"
                )
        lines += [
            "",
            "Held-out by query source:",
            "",
            "| Source | Base R@5 | Fine-tuned R@5 | Base MRR | Fine-tuned MRR |",
            "|---|---|---|---|---|",
        ]
        for src in b["heldout_by_source"]:
            bs, fs = b["heldout_by_source"][src], f["heldout_by_source"][src]
            lines.append(
                f"| {src} | {_f(bs['recall@5'])} | {_f(fs['recall@5'])} | {_f(bs['mrr'], False)} | {_f(fs['mrr'], False)} |"
            )
        lines.append("")
    answers = answer_summaries()
    if answers:
        lines += [
            "## Answers",
            "",
            "Citation precision: cited articles that are gold. Citation recall: gold articles cited (any one for "
            "'any' questions). Facts: expected facts (durations, numbers, key terms) present in the answer. "
            "Faithfulness: answer sentences the citation verifier accepted, before removal. Abstention: on the "
            "12 unanswerable questions vs. the 89 answerable ones.",
            "",
            "| Provider | Mode | Answered | Cit. precision | Cit. recall | Facts | Faithfulness | Abstain P | Abstain R | Answerable abstained | Tool calls/q |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for a in answers:
            ab = a["abstention"]
            lines.append(
                f"| {a['provider']} | {a['mode']} | {a['answered']}/{a['questions']} | {_f(a['citation_precision'])} | "
                f"{_f(a['citation_recall'])} | {_f(a['fact_recall'])} | {_f(a['faithfulness'])} | {_f(ab['precision'])} | "
                f"{_f(ab['recall'])} | {a['answerable_abstained']} | {a['mean_tool_calls']:.2f} |"
            )
        cal = next((a.get("abstention_calibration") for a in answers if a.get("abstention_calibration")), None)
        if cal:
            lines += [
                "",
                f"Abstention threshold: rerank logit {cal['threshold']:.2f}, chosen on the odd-numbered half of the "
                f"questions (F1 {cal['dev']['f1']:.2f}) and reported on the even half: F1 {cal['test']['f1']:.2f}, "
                f"precision {cal['test']['precision']:.2f}, recall {cal['test']['recall']:.2f}.",
            ]
        lines.append("")
    out = config.REPORTS_DIR / "eval.md"
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"-> {out}")
    if not args.no_charts:
        charts(ret, ft)


def _types(ret) -> list[str]:
    order = ["direct", "definition", "xref", "multihop"]
    first = next(iter(ret["embedders"].values()))
    found = {t for r in first["modes"].values() for t in r["by_type"]}
    return [t for t in order if t in found]


def charts(ret, ft) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    DOCS_DIR.mkdir(exist_ok=True)
    colors = ["#257de0", "#f47230", "#00b894"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    if ret:
        embs = list(ret["embedders"])[:3]
        modes = ["bm25", "dense", "hybrid", "hybrid_rerank"]
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
        for ax, metric in zip(axes, ("recall@5", "mrr"), strict=True):
            width = 0.8 / len(embs)
            for j, emb in enumerate(embs):
                vals = [ret["embedders"][emb]["modes"].get(m, {}).get("summary", {}).get(metric) for m in modes]
                xs = [i + (j - (len(embs) - 1) / 2) * width for i in range(len(modes))]
                bars = ax.bar(xs, [v or 0 for v in vals], width * 0.92, color=colors[j], label=emb)
                for bar, v in zip(bars, vals, strict=True):
                    if v is not None:
                        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
            ax.set_xticks(range(len(modes)), [MODE_NAMES[m] for m in modes], fontsize=8)
            ax.set_ylim(0, 1.08)
            ax.set_title(metric.replace("mrr", "MRR"))
            ax.grid(axis="y", color="#e4e2dc", linewidth=0.8)
            ax.set_axisbelow(True)
        axes[0].legend(frameon=False, fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(DOCS_DIR / "retrieval.png", dpi=150)
        plt.close(fig)
    if ft and "finetuned" in ft.get("models", {}):
        metrics = ["recall@1", "recall@5", "recall@10", "mrr"]
        fig, ax = plt.subplots(figsize=(6, 3.2))
        for j, (name, label) in enumerate((("base", "e5-small"), ("finetuned", "fine-tuned"))):
            vals = [ft["models"][name]["heldout"][m] for m in metrics]
            xs = [i + (j - 0.5) * 0.38 for i in range(len(metrics))]
            bars = ax.bar(xs, vals, 0.35, color=colors[j], label=label)
            for bar, v in zip(bars, vals, strict=True):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
        ax.set_xticks(range(len(metrics)), [m.replace("mrr", "MRR") for m in metrics])
        ax.set_ylim(0, 1.08)
        ax.set_title(f"Held-out laws ({', '.join(ft['heldout_laws'])})", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y", color="#e4e2dc", linewidth=0.8)
        ax.set_axisbelow(True)
        fig.tight_layout()
        fig.savefig(DOCS_DIR / "finetune.png", dpi=150)
        plt.close(fig)
    print(f"-> {DOCS_DIR}/*.png")


# ---------------------------------------------------------------------- site
def build_site(args) -> None:
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(config.ROOT / "web", out)
    data = out / "data"
    data.mkdir()
    ex = _load("examples.json")
    if ex:
        _write(data / "examples.json", ex)
    ret = _load("retrieval.json")
    results = {"retrieval": None, "finetune": _load("finetune.json"), "answers": answer_summaries()}
    if ret:  # summaries only; the per-question rows stay in the repo
        results["retrieval"] = {
            "questions": ret["questions"],
            "embedders": {
                e: {"modes": {m: {"summary": r["summary"], "by_type": r["by_type"]} for m, r in v["modes"].items()}}
                for e, v in ret["embedders"].items()
            },
        }
    _write(data / "results.json", results)
    (out / ".nojekyll").write_text("", encoding="utf-8")
    print(f"site -> {out} ({sum(1 for _ in out.rglob('*'))} files)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("examples")
    e.add_argument("--provider", default=None)
    e.add_argument("--embedder", default=config.EMBED_MODEL)
    e.add_argument("--threshold", type=float, default=-0.37)
    m = sub.add_parser("markdown")
    m.add_argument("--no-charts", action="store_true")
    s = sub.add_parser("site")
    s.add_argument("--out", default=str(SITE_DIR))
    args = ap.parse_args(argv)
    {"examples": run_examples, "markdown": markdown, "site": build_site}[args.cmd](args)


if __name__ == "__main__":
    main()
