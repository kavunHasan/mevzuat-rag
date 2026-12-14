"""Fine-tune the embedder (multilingual-e5-small) on the legislation corpus.

1. Pairs. Synthetic (query, chunk) pairs, made without an LLM by default:
   * title queries: "Ayıplı maldan sorumluluk nedir?" -> the article with that title
   * definition queries: "Veri sorumlusu ne demektir?" -> the Tanımlar article
   * inverse-cloze queries: a 6-14 word span of a sentence -> its chunk, with
     the sentence removed from the passage half of the time, so the model has
     to match meaning rather than copy text
   With ``--llm`` and an ``ANTHROPIC_API_KEY``, Claude also writes natural
   questions per article (``source="llm"``).
2. Split by law. Training uses only TBK, İş Kanunu, TKHK and two regulations;
   KVKK, its deletion regulation and the distance-contracts regulation are held
   out entirely, so the held-out score measures transfer to unseen laws and no
   held-out article text is seen in training.
3. Training. Plain PyTorch: InfoNCE over in-batch negatives plus one BM25 hard
   negative per query (temperature 0.05), AdamW, linear warmup/decay, 1 epoch
   on CPU.
4. Report. recall@k / MRR before and after, on held-out synthetic pairs
   (article level, searched against the whole corpus).

    python -m mevzuat_rag.finetune pairs
    python -m mevzuat_rag.finetune train            # ~10-15 min on a laptop CPU
    python -m mevzuat_rag.finetune report
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np

from . import config
from .bm25 import BM25
from .chunk import Chunk, load_articles, load_chunks
from .corpus import Corpus
from .metrics import KS, mean, retrieval_scores
from .text import tokens

TRAIN_LAWS = ("tbk", "is", "tkhk", "garanti", "yillik-izin")
HELDOUT_LAWS = ("kvkk", "kvkk-imha", "mesafeli")
PAIRS_PATH = config.DATA_DIR / "finetune" / "pairs.jsonl"
OUT_DIR = config.MODELS_DIR / "e5-small-mevzuat"
REPORT_JSON = config.REPORTS_DIR / "finetune.json"

TITLE_TEMPLATES = (
    "{t} nedir?",
    "{t} nasıl düzenlenmiştir?",
    "{law} {t} hakkında ne diyor?",
    "{t} ile ilgili kurallar nelerdir?",
    "{t} konusunda hüküm",
)
DEF_TEMPLATES = ("{t} nedir?", "{t} ne demektir?", "Kanuna göre {t} kime denir?", "{t} tanımı")


def clean_title(title: str) -> str:
    t = re.sub(r"^(?:[A-ZÇĞİÖŞÜ]{1,4}|\d{1,2}|[a-zçğıöşü]{1,2})\.\s*", "", title).strip()
    return t[0].lower() + t[1:] if t and not t[:2].isupper() else t


def chunk_for(chunks_by_article: dict[str, list[Chunk]], article_id: str, fikra: int) -> Chunk:
    for c in chunks_by_article[article_id]:
        if c.fikra_start <= fikra <= c.fikra_end:
            return c
    return chunks_by_article[article_id][0]


def make_pairs(seed: int = 13) -> list[dict]:
    rng = random.Random(seed)
    articles = [a for a in load_articles() if not a["repealed"] and a["fikralar"]]
    chunks = load_chunks()
    by_article: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_article.setdefault(c.article_id, []).append(c)
    corpus = Corpus()
    pairs: list[dict] = []

    def add(query, chunk: Chunk, source, passage=None):
        pairs.append(
            {
                "query": query,
                "chunk_id": chunk.chunk_id,
                "article_id": chunk.article_id,
                "doc_id": chunk.doc_id,
                "passage": passage or chunk.embed_text,
                "source": source,
            }
        )

    for a in articles:
        if a["id"] not in by_article:
            continue
        law = a["law"].split(" (")[0]
        t = clean_title(a["title"])
        if len(tokens(t)) >= 2 and not t.lower().startswith(("yürürlük", "yürütme", "amaç", "dayanak", "kapsam")):
            for tpl in rng.sample(TITLE_TEMPLATES, 2):
                add(tpl.format(t=t, law=law), by_article[a["id"]][0], "title")
        # inverse cloze: up to two sentences per article
        sents = []
        for k, f in enumerate(a["fikralar"], start=1):
            for s in re.split(r"(?<=[.;:])\s+", f):
                words = s.split()
                if len(words) >= 10:
                    sents.append((k, s, words))
        for k, s, words in rng.sample(sents, min(2, len(sents))):
            n = rng.randint(6, min(14, len(words)))
            start = rng.randint(0, len(words) - n)
            query = re.sub(r"^\(\d+\)\s*|[.,;:()]", " ", " ".join(words[start : start + n]))
            query = " ".join(query.split()).lower()
            c = chunk_for(by_article, a["id"], k)
            passage = c.embed_text
            if rng.random() < 0.5 and len(c.text) > len(s) * 2:
                passage = passage.replace(s, " ")
            add(query, c, "cloze", passage)
    for d in corpus.definitions:
        art = d["article_id"]
        if art not in by_article:
            continue
        k = int(d["ref"].rsplit("/f", 1)[1])
        for tpl in rng.sample(DEF_TEMPLATES, 2):
            add(tpl.format(t=d["term"]), chunk_for(by_article, art, k), "definition")
    rng.shuffle(pairs)
    return pairs


def llm_pairs(articles: list[dict], per_article: int = 3) -> list[dict]:
    """Natural questions written by Claude (only with ANTHROPIC_API_KEY)."""
    from .llm import ClaudeProvider

    provider = ClaudeProvider(effort="low")
    if not provider.available():
        raise SystemExit("--llm needs ANTHROPIC_API_KEY and the anthropic package")
    out = []
    system = (
        f"Verilen kanun maddesine dayanarak, sıradan bir vatandaşın soracağı {per_article} farklı Türkçe soru yaz. "
        "Maddenin numarasını ya da başlığını soruda kullanma. Her satıra bir soru yaz, başka bir şey yazma."
    )
    for a in articles:
        turn = provider.turn(system, [{"role": "user", "content": a["text"][:3000]}], [])
        for line in turn.text.splitlines():
            line = line.strip(" -•0123456789.)")
            if len(line) > 10:
                out.append({"query": line, "article_id": a["id"], "doc_id": a["doc_id"], "source": "llm"})
    return out


def write_pairs(args) -> None:
    pairs = make_pairs()
    if args.llm:
        chunks = {c.article_id: c for c in load_chunks()}
        arts = [a for a in load_articles() if a["doc_id"] in TRAIN_LAWS and not a["repealed"] and a["id"] in chunks]
        for p in llm_pairs(arts):
            c = chunks[p["article_id"]]
            pairs.append({**p, "chunk_id": c.chunk_id, "passage": c.embed_text})
    PAIRS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PAIRS_PATH.open("w", encoding="utf-8", newline="\n") as fh:
        for p in pairs:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    train = [p for p in pairs if p["doc_id"] in TRAIN_LAWS]
    held = [p for p in pairs if p["doc_id"] in HELDOUT_LAWS]
    by_src = {}
    for p in train:
        by_src[p["source"]] = by_src.get(p["source"], 0) + 1
    print(f"{len(pairs)} pairs: train {len(train)} {by_src}, held-out {len(held)} -> {PAIRS_PATH}")


def load_pairs() -> list[dict]:
    with PAIRS_PATH.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


# ------------------------------------------------------------------- training
def mine_hard_negatives(train: list[dict], chunks: list[Chunk]) -> list[str]:
    """For each query, the best BM25 chunk from the training laws that belongs
    to a different article."""
    pool = [c for c in chunks if c.doc_id in TRAIN_LAWS]
    bm = BM25([c.embed_text for c in pool])
    negs = []
    for p in train:
        neg = None
        for i, _ in bm.top(p["query"], 8):
            if pool[i].article_id != p["article_id"]:
                neg = pool[i].embed_text
                break
        negs.append(neg or pool[random.randrange(len(pool))].embed_text)
    return negs


def train(args) -> None:
    import torch
    import torch.nn.functional as F
    from sentence_transformers import SentenceTransformer

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    pairs = [p for p in load_pairs() if p["doc_id"] in TRAIN_LAWS]
    if args.max_pairs:
        pairs = pairs[: args.max_pairs]
    chunks = load_chunks()
    negatives = mine_hard_negatives(pairs, chunks)
    model = SentenceTransformer(config.BASE_EMBED_MODEL, device="cpu")
    model.max_seq_length = args.max_len
    model.train()

    steps_per_epoch = math.ceil(len(pairs) / args.batch_size)
    total = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warmup = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, max(0.0, (total - s) / max(1, total - warmup)))
    )

    def embed(texts: list[str]):
        feats = (getattr(model, "preprocess", None) or model.tokenize)(texts)
        feats = {k: (v.to("cpu") if hasattr(v, "to") else v) for k, v in feats.items()}
        return F.normalize(model(feats)["sentence_embedding"], dim=-1)

    log = []
    t0 = time.time()
    step = 0
    for epoch in range(args.epochs):
        order = list(range(len(pairs)))
        random.shuffle(order)
        for b in range(0, len(order), args.batch_size):
            idx = order[b : b + args.batch_size]
            # skip batches with two queries for the same article: they would be false negatives
            seen, keep = set(), []
            for i in idx:
                if pairs[i]["article_id"] not in seen:
                    seen.add(pairs[i]["article_id"])
                    keep.append(i)
            q = embed([f"query: {pairs[i]['query']}" for i in keep])
            docs = embed([f"passage: {pairs[i]['passage']}" for i in keep] + [f"passage: {negatives[i]}" for i in keep])
            logits = q @ docs.T / args.temperature
            labels = torch.arange(len(keep))
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            log.append({"step": step, "loss": round(float(loss), 4), "lr": sched.get_last_lr()[0]})
            if step % 10 == 0 or step == total:
                el = time.time() - t0
                print(f"epoch {epoch + 1} step {step}/{total} loss {float(loss):.4f} ({el:.0f}s)", flush=True)
    model.eval()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save(str(OUT_DIR))
    meta = {
        "base_model": config.BASE_EMBED_MODEL,
        "train_pairs": len(pairs),
        "train_laws": TRAIN_LAWS,
        "heldout_laws": HELDOUT_LAWS,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "temperature": args.temperature,
        "max_len": args.max_len,
        "seed": args.seed,
        "train_seconds": round(time.time() - t0, 1),
        "torch": torch.__version__,
        "loss_first10": mean(x["loss"] for x in log[:10]),
        "loss_last10": mean(x["loss"] for x in log[-10:]),
    }
    (OUT_DIR / "training_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (config.REPORTS_DIR / "finetune_loss.json").write_text(json.dumps(log), encoding="utf-8")
    print(json.dumps(meta, indent=1))


# --------------------------------------------------------------------- report
def eval_embedder(model_name: str, queries: list[dict], chunks: list[Chunk]) -> dict:
    from .embed import E5Embedder

    emb = E5Embedder(model_name)
    doc_vecs = emb.encode_docs([c.embed_text for c in chunks])
    q_vecs = emb.encode_queries([q["query"] for q in queries])
    sims = q_vecs @ doc_vecs.T
    rows = []
    for i, q in enumerate(queries):
        order = np.argsort(-sims[i])[:40]
        ranked: list[str] = []
        for j in order:
            if chunks[j].article_id not in ranked:
                ranked.append(chunks[j].article_id)
        rows.append(retrieval_scores(ranked[:10], [q["article_id"]]))
    return {m: round(mean(r[m] for r in rows), 4) for m in [f"recall@{k}" for k in KS] + ["mrr"]}


def report(args) -> None:
    pairs = load_pairs()
    chunks = load_chunks()
    held = [p for p in pairs if p["doc_id"] in HELDOUT_LAWS]
    rng = random.Random(7)
    sample_train = rng.sample([p for p in pairs if p["doc_id"] in TRAIN_LAWS], min(300, len(held)))
    out = {"heldout_pairs": len(held), "heldout_laws": HELDOUT_LAWS, "models": {}}
    for label, name in (("base", config.BASE_EMBED_MODEL), ("finetuned", str(OUT_DIR))):
        if label == "finetuned" and not OUT_DIR.exists():
            print("no fine-tuned model; run: python -m mevzuat_rag.finetune train")
            continue
        res = {"heldout": eval_embedder(name, held, chunks), "train_sample": eval_embedder(name, sample_train, chunks)}
        by_src = {}
        for src in sorted({p["source"] for p in held}):
            by_src[src] = eval_embedder(name, [p for p in held if p["source"] == src], chunks)
        res["heldout_by_source"] = by_src
        out["models"][label] = res
        print(label, json.dumps(res["heldout"]))
    meta = OUT_DIR / "training_meta.json"
    if meta.exists():
        out["training"] = json.loads(meta.read_text(encoding="utf-8"))
    REPORT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"-> {REPORT_JSON}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="fine-tune the embedder")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pairs")
    p.add_argument("--llm", action="store_true", help="add Claude-written questions (needs a key)")
    t = sub.add_parser("train")
    t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--batch-size", type=int, default=32)
    t.add_argument("--lr", type=float, default=3e-5)
    t.add_argument("--temperature", type=float, default=0.05)
    t.add_argument("--max-len", type=int, default=192)
    t.add_argument("--max-pairs", type=int, default=0)
    t.add_argument("--seed", type=int, default=13)
    sub.add_parser("report")
    args = ap.parse_args(argv)
    {"pairs": write_pairs, "train": train, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()


__all__ = ["make_pairs", "Path"]
