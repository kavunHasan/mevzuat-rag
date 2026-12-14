"""Paths and settings. Everything can be overridden with environment variables."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("MEVZUAT_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CORPUS_DIR = DATA_DIR / "corpus"
ARTICLES_PATH = CORPUS_DIR / "articles.jsonl"
CHUNKS_PATH = CORPUS_DIR / "chunks.jsonl"
INDEX_DIR = Path(os.environ.get("MEVZUAT_INDEX_DIR", DATA_DIR / "index"))
MODELS_DIR = Path(os.environ.get("MEVZUAT_MODELS_DIR", ROOT / "models"))
EVAL_DIR = ROOT / "eval"
REPORTS_DIR = ROOT / "reports"

# Embedding model: the base model, or a fine-tuned copy in models/.
BASE_EMBED_MODEL = "intfloat/multilingual-e5-small"
EMBED_MODEL = os.environ.get("MEVZUAT_EMBED_MODEL", BASE_EMBED_MODEL)
RERANK_MODEL = os.environ.get("MEVZUAT_RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")

# Qdrant: a server URL (docker compose sets this) or a local on-disk path.
QDRANT_URL = os.environ.get("QDRANT_URL")
QDRANT_PATH = Path(os.environ.get("QDRANT_PATH", INDEX_DIR / "qdrant"))
QDRANT_COLLECTION = os.environ.get("QDRANT_COLLECTION", "mevzuat")

# LLM providers
CLAUDE_MODEL = os.environ.get("MEVZUAT_CLAUDE_MODEL", "claude-opus-5-5")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
LLM_CHOICE = os.environ.get("MEVZUAT_LLM", "auto")  # auto | claude | ollama | mock
