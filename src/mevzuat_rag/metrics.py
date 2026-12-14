"""Metrics for retrieval and answers."""

from __future__ import annotations

import re
from collections.abc import Sequence

from .corpus import article_part
from .text import fold
from .verify import numbers

KS = (1, 3, 5, 10)


def retrieval_scores(ranked: Sequence[str], gold: Sequence[str], match: str = "all") -> dict:
    """Article-level recall@k and reciprocal rank.

    For ``match="all"`` recall@k is the fraction of gold articles in the top k;
    for ``"any"`` it is 1 if at least one is. The reciprocal rank uses the first
    gold article found."""
    gold_set = set(gold)
    out = {}
    for k in KS:
        found = gold_set & set(ranked[:k])
        out[f"recall@{k}"] = (len(found) / len(gold_set)) if match == "all" else float(bool(found))
    rr = 0.0
    for i, a in enumerate(ranked, start=1):
        if a in gold_set:
            rr = 1.0 / i
            break
    out["mrr"] = rr
    return out


def fact_present(fact: str, text: str) -> bool:
    """A fact is 'a|b|c' alternatives. A purely numeric alternative ("14",
    "1,5") is compared as a value against digits and Turkish number words; any
    other alternative is a diacritic-insensitive substring match."""
    folded = fold(text)
    for alt in fact.split("|"):
        alt = alt.strip()
        if re.fullmatch(r"\d+(?:,\d+)?", alt):
            if "," in alt:  # 1,5 -> "bir buçuk" or "1,5"
                if alt in text or fold("buçuk") in folded:
                    return True
                continue
            if int(alt) in numbers(text) or re.search(rf"(?<!\d){alt}(?!\d)", text):
                return True
        elif fold(alt) in folded:
            return True
    return False


def answer_scores(item: dict, answer: str, citations: Sequence[str], abstained: bool) -> dict:
    """Answer-level metrics for one question."""
    gold = set(item["gold"])
    cited_articles = {article_part(c) for c in citations}
    unanswerable = not gold
    out: dict = {"abstained": abstained, "unanswerable": unanswerable}
    if unanswerable or abstained:
        out.update(citation_precision=None, citation_recall=None, facts=None)
        return out
    correct = cited_articles & gold
    out["citation_precision"] = len(correct) / len(cited_articles) if cited_articles else 0.0
    if item.get("match") == "any":
        out["citation_recall"] = float(bool(correct))
    else:
        out["citation_recall"] = len(correct) / len(gold)
    facts = item.get("facts") or []
    out["facts"] = (sum(fact_present(f, answer) for f in facts) / len(facts)) if facts else None
    return out


def abstention_scores(rows: Sequence[dict]) -> dict:
    """Abstention as a classifier for 'the corpus cannot answer this'."""
    tp = sum(r["abstained"] and r["unanswerable"] for r in rows)
    fp = sum(r["abstained"] and not r["unanswerable"] for r in rows)
    fn = sum((not r["abstained"]) and r["unanswerable"] for r in rows)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    return {"precision": precision, "recall": recall, "tp": tp, "fp": fp, "fn": fn}


def mean(values) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None
