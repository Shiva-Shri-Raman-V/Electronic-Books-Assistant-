from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.config import BM25_PATH, CHUNKS_PATH, EMBEDDING_MODEL, FAISS_INDEX_PATH


def tokenize_for_bm25(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9_']+", text.lower())


def load_chunks(chunks_path: Path) -> list[dict]:
    chunks: list[dict] = []
    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def build_indexes(chunks_path: Path, faiss_path: Path, bm25_path: Path, model_name: str) -> None:
    chunks = load_chunks(chunks_path)
    if not chunks:
        raise ValueError(f"No chunks found in {chunks_path}")

    # Prefix each chunk with book & section metadata for stronger semantic & lexical matching
    passages = [
        f"{c['document']} | {c['section']} (PDF p. {c['page']})\n{c['text']}"
        for c in chunks
    ]

    print(f"Loading embedding model: {model_name}")
    embedder = SentenceTransformer(model_name)
    embeddings = embedder.encode(
        passages,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype("float32")

    faiss_path.parent.mkdir(parents=True, exist_ok=True)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(faiss_path))
    print(f"Saved FAISS index ({index.ntotal} vectors) to {faiss_path}")

    tokenized_corpus = [tokenize_for_bm25(p) for p in passages]
    bm25 = BM25Okapi(tokenized_corpus)
    with bm25_path.open("wb") as f:
        pickle.dump({"bm25": bm25, "chunks": chunks}, f)
    print(f"Saved BM25 index + chunk metadata to {bm25_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FAISS + BM25 indexes from chunks.jsonl")
    parser.add_argument("--chunks", type=Path, default=CHUNKS_PATH)
    parser.add_argument("--faiss-out", type=Path, default=FAISS_INDEX_PATH)
    parser.add_argument("--bm25-out", type=Path, default=BM25_PATH)
    parser.add_argument("--model", type=str, default=EMBEDDING_MODEL)
    args = parser.parse_args()
    build_indexes(args.chunks, args.faiss_out, args.bm25_out, args.model)


if __name__ == "__main__":
    main()