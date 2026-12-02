from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

PDF_DIR = BASE_DIR / "pdfs"
DATA_DIR = BASE_DIR / "data"
INDEX_DIR = DATA_DIR / "index"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
FAISS_INDEX_PATH = INDEX_DIR / "chunks.faiss"
BM25_PATH = INDEX_DIR / "bm25.pkl"

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Retrieval settings (spec: hybrid top 15 -> rerank -> best 5)
VECTOR_CANDIDATES = 20
BM25_CANDIDATES = 20
HYBRID_TOP_K = 15
FINAL_TOP_K = 5

# Missing-evidence guardrail thresholds
MIN_VECTOR_SIMILARITY = 0.46
MIN_RERANK_SCORE = -3.5  # cross-encoder raw logit threshold


@dataclass(frozen=True)
class BookSpec:
    short_id: str
    title: str
    filename_hints: tuple[str, ...]
    page_offset: int = 0  # PDF page 1 matches printed page numbers in both Fiore texts


BOOKS: tuple[BookSpec, ...] = (
    BookSpec(
        short_id="fiore_dc",
        title="DC Electrical Circuit Analysis: A Practical Approach",
        filename_hints=("dc", "circuit", "3b7c5a92"),
    ),
    BookSpec(
        short_id="fiore_semi",
        title="Semiconductor Devices: Theory and Application, 2E",
        filename_hints=("semiconductor", "devices", "326fa761"),
    ),
)