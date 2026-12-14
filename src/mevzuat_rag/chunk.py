"""Structure-aware chunking.

The retrieval unit is the madde. A madde up to ``MAX_CHARS`` long is one
chunk; a longer one is split at fıkra boundaries into consecutive groups, so a
chunk never cuts a fıkra (or its bents) in half. Every chunk carries a header
with the law, article number and title, because a fıkra like "(3) Bu süre
otuz gündür." means nothing without it.

Repealed articles (``(Mülga: ...)``) are kept in the article store for
``get_article`` but not indexed.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from .config import ARTICLES_PATH, CHUNKS_PATH
from .parse import strip_marker
from .text import fold

MAX_CHARS = 1500
TARGET_CHARS = 1100


@dataclass
class Chunk:
    chunk_id: str
    article_id: str
    doc_id: str
    law: str
    number: str
    title: str
    context: str  # section and heading path, for the embedding header
    fikra_start: int
    fikra_end: int
    text: str

    @property
    def header(self) -> str:
        num = self.number if not self.number[0].isdigit() else f"Madde {self.number}"
        if self.number.startswith(("Geçici", "Ek")):
            num = f"{self.number}. Madde"
        return f"{self.law} {num}" + (f" – {self.title}" if self.title else "")

    @property
    def embed_text(self) -> str:
        ctx = f"\n[{self.context}]" if self.context else ""
        return f"{self.header}{ctx}\n{self.text}"


def article_context(article: dict) -> str:
    """Enclosing section titles plus the heading path inside the section."""
    parts = [x for x in article.get("section_path", "").split(" › ") if x]
    if not parts:
        section = article.get("section", "").split(" — ", 1)
        parts = [section[1]] if len(section) == 2 else []
    path = article.get("path", "")
    if path and fold(path) != fold(strip_marker(article["title"])):
        parts.append(path)
    return " › ".join(parts)


def article_label(article: dict) -> str:
    number = article["number"]
    num = f"{number}. Madde" if number.startswith(("Geçici", "Ek")) else f"Madde {number}"
    return f"{article['law']} {num}"


def chunk_article(article: dict) -> list[Chunk]:
    fik: list[str] = article["fikralar"]
    base = dict(
        article_id=article["id"],
        doc_id=article["doc_id"],
        law=article["law"],
        number=article["number"],
        title=article["title"],
        context=article_context(article),
    )
    if sum(len(f) for f in fik) <= MAX_CHARS or len(fik) == 1:
        return [Chunk(chunk_id=article["id"], fikra_start=1, fikra_end=len(fik), text="\n".join(fik), **base)]
    chunks: list[Chunk] = []
    start, buf = 1, []
    for k, f in enumerate(fik, start=1):
        if buf and sum(len(x) for x in buf) + len(f) > TARGET_CHARS:
            chunks.append(Chunk(f"{article['id']}#f{start}-{k - 1}", fikra_start=start, fikra_end=k - 1,
                                text="\n".join(buf), **base))  # fmt: skip
            start, buf = k, []
        buf.append(f)
    chunks.append(Chunk(f"{article['id']}#f{start}-{len(fik)}", fikra_start=start, fikra_end=len(fik),
                        text="\n".join(buf), **base))  # fmt: skip
    return chunks


def load_articles(path=ARTICLES_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def build_chunks(articles: list[dict]) -> list[Chunk]:
    out: list[Chunk] = []
    for a in articles:
        if a["repealed"] or not a["fikralar"]:
            continue
        out.extend(chunk_article(a))
    return out


def load_chunks(path=CHUNKS_PATH) -> list[Chunk]:
    with open(path, encoding="utf-8") as fh:
        return [Chunk(**json.loads(line)) for line in fh if line.strip()]


def main() -> None:
    chunks = build_chunks(load_articles())
    with CHUNKS_PATH.open("w", encoding="utf-8", newline="\n") as fh:
        for c in chunks:
            fh.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    multi = len({c.article_id for c in chunks if "#" in c.chunk_id})
    print(f"{len(chunks)} chunks from {len({c.article_id for c in chunks})} articles ({multi} split) -> {CHUNKS_PATH}")


if __name__ == "__main__":
    main()
