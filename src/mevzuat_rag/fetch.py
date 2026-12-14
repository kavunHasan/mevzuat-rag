"""Polite fetcher for the official texts.

* checks robots.txt first and skips any URL it disallows or marks ``Noindex``
* one request at a time, with a pause between requests
* caches the raw bytes gzip-compressed in ``data/raw`` and records the source
  URL, retrieval time and SHA-256 in ``data/raw/manifest.json``; cached files
  are not fetched again unless ``--refresh`` is given

The site drops connections from clients without a browser-like User-Agent, so
the UA string is a browser string followed by this project's name.

    python -m mevzuat_rag.fetch            # fetch what is missing
    python -m mevzuat_rag.fetch --refresh  # fetch everything again
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from datetime import UTC, datetime
from urllib.parse import urlsplit

import requests

from .config import RAW_DIR
from .sources import BASE, DOCUMENTS, Document

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0 Safari/537.36 mevzuat-rag/0.1 (research; one request every few seconds)"
)
PAUSE_SECONDS = 3.0
MANIFEST = RAW_DIR / "manifest.json"


def parse_robots(text: str) -> dict[str, list[str]]:
    """Rules that apply to us: groups for ``*`` (and, conservatively, every
    ``Noindex``/``Disallow`` line in any group, since we would rather skip a
    page than fetch one the site asked crawlers to leave alone)."""
    blocked: list[str] = []
    allowed: list[str] = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if ":" not in line:
            continue
        key, value = (p.strip() for p in line.split(":", 1))
        key = key.lower()
        if key in ("disallow", "noindex") and value:
            blocked.append(value)
        elif key == "allow" and value:
            allowed.append(value)
    return {"blocked": blocked, "allowed": allowed}


def is_blocked(url: str, rules: dict[str, list[str]]) -> bool:
    parts = urlsplit(url)
    path = parts.path + (f"?{parts.query}" if parts.query else "")
    low = path.lower()
    hit = max((len(r) for r in rules["blocked"] if low.startswith(r.lower())), default=-1)
    allow = max((len(r) for r in rules["allowed"] if low.startswith(r.lower())), default=-1)
    return hit > allow


def load_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {}


def fetch_document(session: requests.Session, doc: Document, rules: dict) -> dict | None:
    for url in (doc.page_url, doc.text_url):
        if is_blocked(url, rules):
            print(f"skip {doc.doc_id}: robots.txt blocks {url}")
            return None
    resp = session.get(doc.text_url, timeout=90)
    resp.raise_for_status()
    body = resp.content
    if b"MADDE" not in body.upper() and b"Madde" not in body:
        raise RuntimeError(f"{doc.doc_id}: response does not look like a legislative text")
    path = RAW_DIR / doc.raw_name
    path.write_bytes(gzip.compress(body, mtime=0))
    return {
        "doc_id": doc.doc_id,
        "file": doc.raw_name,
        "source_url": doc.page_url,
        "text_url": doc.text_url,
        "retrieved_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sha256": hashlib.sha256(body).hexdigest(),
        "bytes": len(body),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--refresh", action="store_true", help="fetch every document again")
    ap.add_argument("--only", nargs="*", help="doc ids to fetch")
    args = ap.parse_args(argv)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "tr-TR,tr;q=0.9"})
    robots = session.get(f"{BASE}/robots.txt", timeout=60)
    rules = parse_robots(robots.text if robots.ok else "")
    print(f"robots.txt: {len(rules['blocked'])} blocked paths")

    manifest = load_manifest()
    for doc in DOCUMENTS:
        if args.only and doc.doc_id not in args.only:
            continue
        if not args.refresh and doc.doc_id in manifest and (RAW_DIR / doc.raw_name).exists():
            continue
        entry = fetch_document(session, doc, rules)
        if entry:
            manifest[doc.doc_id] = entry
            print(f"fetched {doc.doc_id}: {entry['bytes']:,} bytes")
            MANIFEST.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
            )
        time.sleep(PAUSE_SECONDS)


if __name__ == "__main__":
    main()
