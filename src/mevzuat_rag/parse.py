"""Parse the cached legislation pages into articles with stable ids.

Structure: document -> section (kısım/bölüm) -> madde -> fıkra -> bent.

Stable ids, used in every citation:

* ``kvkk/m5``      madde 5 of KVKK
* ``kvkk/m5/f2``   its second fıkra (paragraph)
* ``is/gm1``       geçici madde 1, ``is/em2`` ek madde 2, ``is/m7a`` madde 7/A

Laws written after ~2005 number their fıkras ``(1)``, ``(2)``; older-style
texts (the Code of Obligations) do not, so every paragraph of a madde that is
not a bent (``a)``, ``b)``) starts a new fıkra.

    python -m mevzuat_rag.parse   # data/raw/*.html.gz -> data/corpus/articles.jsonl
"""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import asdict, dataclass, field

from bs4 import BeautifulSoup

from .config import ARTICLES_PATH, CORPUS_DIR, RAW_DIR
from .sources import DOCUMENTS, Document
from .text import fold

ORDINALS = (
    "BİRİNCİ|İKİNCİ|ÜÇÜNCÜ|DÖRDÜNCÜ|BEŞİNCİ|ALTINCI|YEDİNCİ|SEKİZİNCİ|DOKUZUNCU|ONUNCU|"
    "ON BİRİNCİ|ON İKİNCİ|ON ÜÇÜNCÜ|ON DÖRDÜNCÜ|ON BEŞİNCİ|ON ALTINCI|ON YEDİNCİ|ON SEKİZİNCİ|"
    "ON DOKUZUNCU|YİRMİNCİ|YİRMİ BİRİNCİ|YİRMİ İKİNCİ|YİRMİ ÜÇÜNCÜ"
)
SECTION_RE = re.compile(rf"^(?:(?:{ORDINALS})\s+(?:KİTAP|KISIM|BÖLÜM|AYIRIM)|GENEL HÜKÜMLER|ÖZEL HÜKÜMLER)\b")
MADDE_RE = re.compile(
    r"^(?P<kind>GEÇİCİ\s+MADDE|Geçici\s+Madde|EK\s+MADDE|Ek\s+Madde|MADDE|Madde)\s+"
    r"(?P<num>\d+)\s*(?:/\s*(?P<suf>[A-ZÇĞİÖŞÜ]))?\s*(?:[-–—−]|\.\s*[-–—−]?|(?=\s+[A-ZÇĞİÖŞÜ(]))\s*(?P<rest>.*)$"
)
FIKRA_RE = re.compile(r"^\((?P<n>\d+)\)\s*(?P<rest>.*)$")
BENT_RE = re.compile(r"^(?P<b>[a-zçğıöşü]{1,2})\)\s")
AMEND_RE = re.compile(r"\((?:Değişik|Ek|Mülga|İptal)[^()]*?(?:\([^()]*\)[^()]*?)*\)")
REPEALED_RE = re.compile(r"^\s*\((?:Mülga|İptal)[^)]*\)\s*$")
# Tables appended after the last article (amendment lists, footnotes) end the text.
STOP_RE = re.compile(
    r"YÜRÜRLÜĞE GİRİŞ TARİHİNİ GÖSTERİR|İŞLENEMEYEN HÜKÜMLER|Yönetmeliğin Yayımlandığı Resmî Gazete|"
    r"YÖNETMELİĞİN YAYIMLANDIĞI RESMÎ GAZETE|Yönetmelikte Değişiklik Yapan Yönetmeliklerin|^Kanun/KHK$|^\[\d+\]\s",
    re.IGNORECASE,
)


@dataclass
class Article:
    id: str
    doc_id: str
    law: str  # display name, e.g. "KVKK (6698)"
    number: str  # "5", "7/A", "Geçici 1", "Ek 2"
    kind: str  # madde | gecici | ek
    title: str
    section: str
    fikralar: list[str] = field(default_factory=list)
    repealed: bool = False
    amendments: list[str] = field(default_factory=list)
    source_url: str = ""
    retrieved_at: str = ""

    @property
    def text(self) -> str:
        return "\n".join(self.fikralar)

    def to_json(self) -> dict:
        d = asdict(self)
        d["text"] = self.text
        return d


def decode(raw: bytes) -> str:
    """The pages are UTF-8, but declare Windows-1254 and occasionally contain
    stray bytes from it; decode as UTF-8 and repair any invalid run as cp1254."""
    s = raw.decode("utf-8", errors="surrogateescape")
    return re.sub(
        r"[\udc80-\udcff]+",
        lambda m: bytes(ord(c) - 0xDC00 for c in m.group()).decode("cp1254", errors="replace"),
        s,
    )


def clean(text: str) -> str:
    text = text.replace("\xa0", " ").replace("­", "")
    text = re.sub(r"(?<=\S)\s*\[\d+\]", "", text.strip())  # footnote markers (a leading one marks a footnote)
    text = re.sub(r"\s+", " ", text).strip()
    # Word exports put a space before punctuation when a line was wrapped.
    return re.sub(r"\s+([,.;:])", r"\1", text)


BLOCKS = ("p", "h1", "h2", "h3", "h4", "h5", "h6", "li")


def paragraphs(html: str) -> list[str]:
    """Text of every block element in document order. Word exports put some
    article starts in <h2>/<h8-styled p> elements, so headings count too.
    The page declares Windows-1254 in a meta tag; pass explicit UTF-8 bytes so
    the parser does not re-decode part of the text with that charset."""
    soup = BeautifulSoup(html.encode("utf-8"), "lxml", from_encoding="utf-8")
    for bad in soup(["script", "style"]):
        bad.decompose()
    out = []
    for el in soup.find_all(BLOCKS):
        if el.find_parent(BLOCKS):
            continue
        t = clean(el.get_text(" "))
        if t:
            out.append(t)
    return out


def is_heading_like(p: str) -> bool:
    if len(p) > 140 or MADDE_RE.match(p) or FIKRA_RE.match(p) or BENT_RE.match(p):
        return False
    if p.endswith((".", ":", ";", ",")) and not re.match(r"^[A-ZÇĞİÖŞÜ0-9]{1,4}\.\s", p):
        return False
    return not REPEALED_RE.match(p)


def article_id(doc_id: str, kind: str, num: str, suf: str | None) -> tuple[str, str, str]:
    k = fold(kind).replace(" ", "")
    if k.startswith("gecici"):
        return f"{doc_id}/gm{num}", "gecici", f"Geçici {num}"
    if k.startswith("ek"):
        return f"{doc_id}/em{num}", "ek", f"Ek {num}"
    s = (suf or "").lower().translate(str.maketrans("çğıöşü", "cgiosu"))
    return f"{doc_id}/m{num}{s}", "madde", f"{num}/{suf}" if suf else num


def parse_document(doc: Document, html: str, meta: dict | None = None) -> tuple[dict, list[Article]]:
    meta = meta or {}
    paras = paragraphs(html)
    info = {"doc_id": doc.doc_id, "name": doc.name, "short": doc.short, "kind": doc.kind}
    for p in paras[:12]:
        if m := re.search(r"Kabul Tarihi\s*:\s*([\d/]+)", p):
            info["accepted"] = m.group(1)
        if m := re.search(r"Tarih\s*:\s*([\d/.]+)\s*Say[ıi]\s*:\s*(\d+)", p):
            info["gazette_date"], info["gazette_no"] = m.group(1), m.group(2)

    articles: list[Article] = []
    seen: set[str] = set()
    section_parts: list[str] = []
    pending_titles: list[str] = []
    current: Article | None = None
    numbered = False  # does the current madde use (1), (2) fıkra numbers?
    expect_section_title = False

    def next_text(i: int) -> str:
        return paras[i + 1] if i + 1 < len(paras) else ""

    for i, p in enumerate(paras):
        if STOP_RE.search(p) and articles:
            break
        if SECTION_RE.match(p) and len(p) < 80:
            section_parts = [p]
            expect_section_title = True
            pending_titles = []
            continue
        if expect_section_title:
            expect_section_title = False
            if is_heading_like(p) and not MADDE_RE.match(p):
                section_parts.append(p)
                continue
        m = MADDE_RE.match(p)
        if m:
            aid, kind, number = article_id(doc.doc_id, m["kind"], m["num"], m["suf"])
            if aid in seen:  # e.g. an article repeated in an annex: keep the first
                base, k = aid, 2
                while f"{base}-{k}" in seen:
                    k += 1
                aid = f"{base}-{k}"
            seen.add(aid)
            rest = m["rest"].strip()
            title = re.sub(r"\s+\d+$", "", pending_titles[-1]) if pending_titles else ""
            current = Article(
                id=aid,
                doc_id=doc.doc_id,
                law=doc.short,
                number=number,
                kind=kind,
                title=title,
                section=" — ".join(section_parts),
                source_url=meta.get("source_url", doc.page_url),
                retrieved_at=meta.get("retrieved_at", ""),
            )
            articles.append(current)
            pending_titles = []
            fm = FIKRA_RE.match(rest)
            numbered = bool(fm)
            if rest:
                current.fikralar.append(rest)
            continue
        if current is None:
            if is_heading_like(p):
                pending_titles.append(p)
            continue
        # A heading-like paragraph followed by a madde (or another heading) is
        # the title of the next madde, not part of the current one.
        if is_heading_like(p):
            nxt = next_text(i)
            if MADDE_RE.match(nxt) or SECTION_RE.match(nxt) or (is_heading_like(nxt) and not BENT_RE.match(nxt)):
                pending_titles.append(p)
                continue
        if FIKRA_RE.match(p):
            numbered = True
            current.fikralar.append(p)
        elif BENT_RE.match(p) or re.match(r"^\d+\)\s", p) or not current.fikralar:
            if current.fikralar:
                current.fikralar[-1] += "\n" + p
            else:
                current.fikralar.append(p)
        elif numbered:
            current.fikralar[-1] += "\n" + p
        else:
            current.fikralar.append(p)

    for a in articles:
        # an amendment note on its own line belongs to the paragraph after it
        merged: list[str] = []
        for f in a.fikralar:
            if merged and AMEND_RE.fullmatch(merged[-1].strip()):
                merged[-1] = merged[-1] + " " + f
            else:
                merged.append(f)
        a.fikralar = merged
        a.amendments = sorted(set(AMEND_RE.findall(a.text)))
        stripped = AMEND_RE.sub("", a.text).strip(" .\n")
        a.repealed = not stripped or bool(re.fullmatch(r"\(\d+\)", stripped))
    return info, articles


def fikra_ids(article: Article) -> list[tuple[str, str]]:
    return [(f"{article.id}/f{k}", t) for k, t in enumerate(article.fikralar, start=1)]


def load_raw(doc: Document) -> str:
    return decode(gzip.decompress((RAW_DIR / doc.raw_name).read_bytes()))


def main() -> None:
    manifest = json.loads((RAW_DIR / "manifest.json").read_text(encoding="utf-8"))
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    docs = []
    n = 0
    with ARTICLES_PATH.open("w", encoding="utf-8", newline="\n") as fh:
        for doc in DOCUMENTS:
            if doc.doc_id not in manifest:
                print(f"missing raw file for {doc.doc_id}; run python -m mevzuat_rag.fetch")
                continue
            info, arts = parse_document(doc, load_raw(doc), manifest[doc.doc_id])
            info.update(
                articles=len(arts),
                repealed=sum(a.repealed for a in arts),
                source_url=manifest[doc.doc_id]["source_url"],
                retrieved_at=manifest[doc.doc_id]["retrieved_at"],
                characters=sum(len(a.text) for a in arts),
            )
            docs.append(info)
            for a in arts:
                fh.write(json.dumps(a.to_json(), ensure_ascii=False) + "\n")
            n += len(arts)
            print(f"{doc.doc_id:12s} {len(arts):4d} articles ({info['repealed']} repealed)")
    (CORPUS_DIR / "documents.json").write_text(
        json.dumps(docs, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"total {n} articles -> {ARTICLES_PATH}")


if __name__ == "__main__":
    main()
