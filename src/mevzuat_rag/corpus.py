"""Article store: lookup by id or (law, madde), cross-references, definitions.

Cross-references are how legislation is written: "5 inci maddede belirtilen
şartlar", "6698 sayılı Kanunun 7 nci maddesi", "bu Kanunun 17 nci maddesinin
ikinci fıkrası". ``find_references`` turns those phrases into article ids so
the agent can fetch the referenced text.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import cached_property

from .chunk import load_articles
from .config import CORPUS_DIR
from .parse import AMEND_RE
from .sources import BY_ID, DOCUMENTS
from .text import fold, tokens

# A regulation's "Kanun" is the law it was issued under.
PARENT_LAW = {"kvkk-imha": "kvkk", "mesafeli": "tkhk", "garanti": "tkhk", "yillik-izin": "is"}
BY_NUMBER = {str(d.mevzuat_no): d.doc_id for d in DOCUMENTS if d.kind == "kanun"}

ORDINAL_WORDS = {
    "birinci": 1, "ikinci": 2, "üçüncü": 3, "dördüncü": 4, "beşinci": 5, "altıncı": 6,
    "yedinci": 7, "sekizinci": 8, "dokuzuncu": 9, "onuncu": 10, "on birinci": 11, "on ikinci": 12,
    "son": -1,
}  # fmt: skip
_SUFFIX = r"(?:'?\s*(?:inci|nci|ıncı|ncı|uncu|ncu|üncü|ncü|ünci|nci|üncu|\.))"
REF_RE = re.compile(
    rf"(?:(?P<lawno>\d{{4}})\s+sayılı\s+[^.;,]{{0,80}}?(?:Kanun|Kanunu|Kanunun)\w*\s+|"
    rf"(?P<this>[Bb]u\s+(?:Kanun|Yönetmeli[kğ])\w*)\s+|(?P<kanun>Kanunun)\s+)?"
    rf"(?P<num>\d+)\s*{_SUFFIX}?\s*(?:ve\s+(?P<num2>\d+)\s*{_SUFFIX}?\s*)?"
    rf"(?P<ek>(?:geçici|ek)\s+)?madde(?:si|sinde|sinin|sine|sinden|lerinde|leri|lerine|lerinin|de|ye|nin|ler)?"
    rf"(?:nin\s+|\w*\s+)?(?:(?P<fik>birinci|ikinci|üçüncü|dördüncü|beşinci|altıncı|yedinci|sekizinci|"
    rf"dokuzuncu|onuncu|son)\s+fıkra)?",
    re.IGNORECASE,
)
TERM_RE = re.compile(r"^(?P<b>[a-zçğıöşü]{1,2})\)\s*(?:\([^)]*\)\s*)*(?P<term>[^:]{2,80}):\s*(?P<defn>.+)$")


@dataclass
class Reference:
    article_id: str
    fikra: int | None
    phrase: str


class Corpus:
    def __init__(self, articles: list[dict] | None = None) -> None:
        self.articles = articles if articles is not None else load_articles()
        self.by_id = {a["id"]: a for a in self.articles}
        self.by_number: dict[tuple[str, str], dict] = {}
        for a in self.articles:
            self.by_number[(a["doc_id"], fold(a["number"]).replace(" ", ""))] = a

    # ------------------------------------------------------------- lookups
    def get(self, ref: str) -> dict | None:
        """``kvkk/m5`` or ``kvkk/m5/f2`` (the fıkra part is ignored here)."""
        return self.by_id.get(article_part(ref))

    def fikra_text(self, ref: str) -> str | None:
        a = self.get(ref)
        if a is None:
            return None
        m = re.search(r"/f(\d+)$", ref)
        if not m:
            return a["text"]
        k = int(m.group(1))
        return a["fikralar"][k - 1] if 0 < k <= len(a["fikralar"]) else None

    def exists(self, ref: str) -> bool:
        return self.fikra_text(ref) is not None

    def lookup(self, doc_id: str, madde: str) -> dict | None:
        key = fold(str(madde)).replace(" ", "").replace("madde", "").strip(".")
        key = key.replace("gecici", "gecici").replace("/", "/")
        a = self.by_number.get((doc_id, key))
        if a is None and key.isdigit():
            a = self.by_id.get(f"{doc_id}/m{key}")
        if a is None and key.startswith("gecici"):
            a = self.by_id.get(f"{doc_id}/gm{key[6:]}")
        if a is None and key.startswith("ek"):
            a = self.by_id.get(f"{doc_id}/em{key[2:]}")
        if a is None and re.fullmatch(r"\d+/?[a-z]", key):
            a = self.by_id.get(f"{doc_id}/m{key.replace('/', '')}")
        return a

    # ------------------------------------------------------ cross-references
    def find_references(self, article: dict) -> list[Reference]:
        refs: list[Reference] = []
        seen: set[str] = set()
        text = AMEND_RE.sub(" ", article["text"])
        for m in REF_RE.finditer(text):
            if m["lawno"]:
                doc = BY_NUMBER.get(m["lawno"])
                if doc is None:
                    continue  # a law outside the corpus
            elif m["kanun"] and article["doc_id"] in PARENT_LAW:
                doc = PARENT_LAW[article["doc_id"]]
            else:
                doc = article["doc_id"]
            prefix = "gecici" if m["ek"] and fold(m["ek"]).startswith("gecici") else ("ek" if m["ek"] else "")
            for num in filter(None, (m["num"], m["num2"])):
                target = self.lookup(doc, f"{prefix}{num}")
                if target is None or target["id"] == article["id"] or target["id"] in seen:
                    continue
                seen.add(target["id"])
                fik = ORDINAL_WORDS.get((m["fik"] or "").lower())
                if fik == -1:
                    fik = len(target["fikralar"])
                refs.append(Reference(target["id"], fik, m.group(0).strip()))
        return refs

    # ----------------------------------------------------------- definitions
    @cached_property
    def definitions(self) -> list[dict]:
        out = []
        for a in self.articles:
            if "tanım" not in fold(a["title"]) and "tanim" not in fold(a["title"]):
                continue
            for k, fik in enumerate(a["fikralar"], start=1):
                for line in fik.split("\n"):
                    m = TERM_RE.match(line.strip())
                    if m:
                        term = re.sub(r"\(\d+\)\s*", "", m["term"]).strip()
                        out.append(
                            {
                                "term": term,
                                "definition": m["defn"].strip(),
                                "article_id": a["id"],
                                "ref": f"{a['id']}/f{k}",
                                "law": a["law"],
                            }
                        )
        return out

    def define(self, term: str, doc_id: str | None = None) -> list[dict]:
        q = set(tokens(term))
        scored = []
        for d in self.definitions:
            if doc_id and d["article_id"].split("/")[0] != doc_id:
                continue
            t = set(tokens(d["term"]))
            if not t:
                continue
            overlap = len(q & t) / len(t | q)
            if overlap > 0:
                scored.append((overlap, d))
        scored.sort(key=lambda x: -x[0])
        return [d for s, d in scored if s >= scored[0][0] - 0.25][:5] if scored else []

    # ------------------------------------------------------------ yürürlük
    def effective(self, doc_id: str) -> dict:
        docs = {d["doc_id"]: d for d in json.loads((CORPUS_DIR / "documents.json").read_text(encoding="utf-8"))}
        info = docs.get(doc_id, {})
        arts = [a for a in self.articles if a["doc_id"] == doc_id]
        yur = next((a for a in arts if fold(a["title"]).startswith("yururluk")), None)
        amended = sorted({x for a in arts for x in a["amendments"]})
        return {
            "law": BY_ID[doc_id].short,
            "accepted": info.get("accepted"),
            "gazette_date": info.get("gazette_date"),
            "gazette_no": info.get("gazette_no"),
            "retrieved_at": info.get("retrieved_at"),
            "yururluk_article": yur["id"] if yur else None,
            "yururluk_text": yur["text"] if yur else None,
            "amendment_notes": len(amended),
            "latest_amendments": amended[-5:],
        }


def article_part(ref: str) -> str:
    ref = ref.split("#", 1)[0]
    return re.sub(r"/f\d+$", "", ref)
