"""Citation verifier.

Every sentence of an answer must carry at least one citation like
``[kvkk/m5/f2]`` and be supported by the text it cites. For each sentence:

1. the cited ids must exist and must have been shown to the model (in the
   retrieved context or a tool result) - a model cannot cite what it did not see;
2. every number in the claim (digits or Turkish number words: "ondört gün" is
   14) must occur in the cited text, except article/law numbers;
3. enough of the claim's content words (stemmed) must occur in the cited text.

Sentences that fail are removed from the answer and reported. If nothing
supported is left, the answer becomes the abstention message.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field

from .corpus import Corpus, article_part
from .text import fold, tokens

ABSTAIN = "Mevzuatta bunu bulamadım."
CITE_RE = re.compile(
    r"\[((?:[a-z][a-z-]*/[a-z]*\d+[a-z]?(?:/f\d+)?)(?:\s*[,;]\s*[a-z][a-z-]*/[a-z]*\d+[a-z]?(?:/f\d+)?)*)\]"
)
SUPPORTED, WEAK = 0.5, 0.34

_UNITS = {"bir": 1, "iki": 2, "uc": 3, "dort": 4, "bes": 5, "alti": 6, "yedi": 7, "sekiz": 8, "dokuz": 9}
_TENS = {
    "on": 10,
    "yirmi": 20,
    "otuz": 30,
    "kirk": 40,
    "elli": 50,
    "altmis": 60,
    "yetmis": 70,
    "seksen": 80,
    "doksan": 90,
}
_MULT = {"yuz": 100, "bin": 1000, "milyon": 1_000_000}
_MORPHEMES = sorted({**_UNITS, **_TENS, **_MULT}, key=len, reverse=True)
_CASE = (
    "",
    "da",
    "de",
    "dan",
    "den",
    "ta",
    "te",
    "tan",
    "ten",
    "a",
    "e",
    "ya",
    "ye",
    "i",
    "u",
    "yi",
    "yu",
    "in",
    "un",
    "nin",
    "nun",
)  # noqa: E501


def _split_number_word(w: str) -> list[str] | None:
    """'ondort' -> ['on', 'dort']; returns None when w is not a number word."""
    for suffix in _CASE:
        if suffix and not w.endswith(suffix):
            continue
        core = w[: len(w) - len(suffix)] if suffix else w
        parts: list[str] = []
        rest = core
        while rest:
            m = next((x for x in _MORPHEMES if rest.startswith(x)), None)
            if m is None:
                break
            parts.append(m)
            rest = rest[len(m) :]
        if parts and not rest:
            return parts
    return None


def _value(parts: list[str]) -> int:
    total, cur = 0, 0
    for p in parts:
        if p in _UNITS:
            cur += _UNITS[p]
        elif p in _TENS:
            cur += _TENS[p]
        elif p == "yuz":
            cur = max(cur, 1) * 100
        else:  # bin, milyon
            total += max(cur, 1) * _MULT[p]
            cur = 0
    return total + cur


_REF_AFTER = re.compile(
    r"^\s*(?:'|’)?\s*(?:\.|inci|nci|ıncı|ncı|uncu|ncu|üncü|ncü)?\s*(?:madde|fıkra|bent|sayılı)", re.I
)


def numbers(text: str) -> set[int]:
    """Numeric values in Turkish text, excluding article/fıkra/law numbers and
    the ubiquitous 'bir' (also the indefinite article)."""
    text = CITE_RE.sub(" ", text)
    out: set[int] = set()
    for m in re.finditer(r"\d+(?:[.,]\d+)*", text):
        if _REF_AFTER.match(text[m.end() :]) or re.match(r"\s*\)", text[m.end() :]):
            continue
        out.add(int(re.sub(r"[.,]\d{1,2}$", "", m.group()).replace(".", "").replace(",", "")))
    words = re.findall(r"[a-zçğıöşüâîû]+", fold(text))
    i = 0
    while i < len(words):
        parts = _split_number_word(words[i])
        if parts is None:
            i += 1
            continue
        seq = list(parts)
        j = i + 1
        while j < len(words) and (nxt := _split_number_word(words[j])) is not None:
            seq += nxt
            j += 1
        val = _value(seq)
        tail = " ".join(words[j : j + 1])
        if val > 1 and not tail.startswith(("madde", "fikra", "bent")):
            out.add(val)
        i = j
    return out


@dataclass
class SentenceCheck:
    text: str
    citations: list[str]
    status: str  # supported | weak | unsupported | uncited | unknown_citation | number_mismatch
    support: float = 0.0
    missing_numbers: list[int] = field(default_factory=list)


@dataclass
class Verification:
    answer: str  # the answer after removing rejected sentences
    original: str
    abstained: bool
    sentences: list[SentenceCheck]
    citations: list[str]  # cited ids kept in the final answer

    @property
    def faithfulness(self) -> float | None:
        judged = [s for s in self.sentences if s.status != "meta"]
        if not judged:
            return None
        return sum(s.status in ("supported", "weak") for s in judged) / len(judged)

    def to_json(self) -> dict:
        d = asdict(self)
        d["faithfulness"] = self.faithfulness
        return d


def split_sentences(answer: str) -> list[str]:
    out: list[str] = []
    for line in answer.splitlines():
        line = line.strip().lstrip("-•* ").strip()
        if not line:
            continue
        parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÇĞİÖŞÜ0-9(\[])|(?<=\])\s+(?=[A-ZÇĞİÖŞÜ])", line)
        for p in parts:
            p = p.strip()
            if not p:
                continue
            if CITE_RE.fullmatch(p.rstrip(".")) and out:  # a citation that slipped past the period
                out[-1] += " " + p
            else:
                out.append(p)
    return out


def cited_ids(sentence: str) -> list[str]:
    ids: list[str] = []
    for m in CITE_RE.finditer(sentence):
        for x in re.split(r"\s*[,;]\s*", m.group(1)):
            if x and x not in ids:
                ids.append(x)
    return ids


def _support(claim: str, evidence: str) -> float:
    c = {t for t in tokens(CITE_RE.sub(" ", claim)) if not t.isdigit()}
    if not c:
        return 1.0
    e = set(tokens(evidence))
    return len(c & e) / len(c)


def verify(answer: str, corpus: Corpus, shown: Iterable[str]) -> Verification:
    shown_articles = {article_part(s) for s in shown}
    if fold(ABSTAIN.rstrip(".")) in fold(answer):
        return Verification(ABSTAIN, answer, True, [SentenceCheck(answer, [], "meta", 1.0)], [])
    checks: list[SentenceCheck] = []
    kept: list[str] = []
    for s in split_sentences(answer):
        ids = cited_ids(s)
        if not ids:
            # short connective lines ("Buna göre:") are not claims
            status = "meta" if len(tokens(s)) <= 3 else "uncited"
            checks.append(SentenceCheck(s, [], status, 0.0))
            if status == "meta":
                kept.append(s)
            continue
        valid = [i for i in ids if corpus.exists(i) and article_part(i) in shown_articles]
        if not valid:
            checks.append(SentenceCheck(s, ids, "unknown_citation"))
            continue
        span = "\n".join(corpus.fikra_text(i) or "" for i in valid)
        whole = "\n".join(corpus.get(i)["text"] for i in valid)
        claim_nums = numbers(s)
        missing = sorted(claim_nums - numbers(whole) - {int(x) for x in re.findall(r"\d+", whole)})
        score = max(_support(s, span), _support(s, whole) - 0.05)
        if missing:
            status = "number_mismatch"
        elif score >= SUPPORTED:
            status = "supported"
        elif score >= WEAK:
            status = "weak"
        else:
            status = "unsupported"
        checks.append(SentenceCheck(s, valid, status, round(score, 3), missing))
        if status in ("supported", "weak"):
            kept.append(s)
    claims_kept = [c for c in checks if c.status in ("supported", "weak")]
    if not claims_kept:
        return Verification(ABSTAIN, answer, True, checks, [])
    final_ids: list[str] = []
    for c in claims_kept:
        for i in c.citations:
            if i not in final_ids:
                final_ids.append(i)
    return Verification(" ".join(kept), answer, False, checks, final_ids)
