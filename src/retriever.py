from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.config import (
    BGE_QUERY_PREFIX,
    BM25_CANDIDATES,
    BM25_PATH,
    EMBEDDING_MODEL,
    FAISS_INDEX_PATH,
    FINAL_TOP_K,
    HYBRID_TOP_K,
    RERANKER_MODEL,
    VECTOR_CANDIDATES,
)
from src.index_builder import tokenize_for_bm25


@dataclass
class RetrievedChunk:
    chunk: dict[str, Any]
    vector_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float | None = None


class HybridRetriever:
    def __init__(
        self,
        faiss_path: Path = FAISS_INDEX_PATH,
        bm25_path: Path = BM25_PATH,
        embed_model: str = EMBEDDING_MODEL,
        reranker_model: str = RERANKER_MODEL,
        load_reranker: bool = True,
    ) -> None:
        self.index = faiss.read_index(str(faiss_path))
        with bm25_path.open("rb") as f:
            payload = pickle.load(f)
        self.bm25 = payload["bm25"]
        self.chunks: list[dict[str, Any]] = payload["chunks"]
        self.embedder = SentenceTransformer(embed_model)
        self.embed_model_name = embed_model
        self.reranker = CrossEncoder(reranker_model) if load_reranker else None

    def _encode_query(self, query: str) -> np.ndarray:
        text = f"{BGE_QUERY_PREFIX}{query}" if "bge" in self.embed_model_name.lower() else query
        vec = self.embedder.encode([text], normalize_embeddings=True, convert_to_numpy=True)
        return vec.astype("float32")

    def search_vector_only(self, query: str, top_k: int = FINAL_TOP_K) -> list[RetrievedChunk]:
        q_vec = self._encode_query(query)
        scores, indices = self.index.search(q_vec, top_k)
        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            results.append(RetrievedChunk(chunk=self.chunks[int(idx)], vector_score=float(score)))
        return results

    def search_hybrid_rerank(
        self,
        query: str,
        vector_k: int = VECTOR_CANDIDATES,
        bm25_k: int = BM25_CANDIDATES,
        hybrid_k: int = HYBRID_TOP_K,
        final_k: int = FINAL_TOP_K,
    ) -> list[RetrievedChunk]:
        # 1. Vector candidates
        q_vec = self._encode_query(query)
        v_scores, v_indices = self.index.search(q_vec, vector_k)
        vec_rank: dict[int, tuple[int, float]] = {}
        for rank, (score, idx) in enumerate(zip(v_scores[0], v_indices[0]), start=1):
            if idx >= 0:
                vec_rank[int(idx)] = (rank, float(score))

        # 2. BM25 candidates
        tokens = tokenize_for_bm25(query)
        bm25_all = self.bm25.get_scores(tokens)
        top_bm25_idx = np.argsort(bm25_all)[::-1][:bm25_k]
        bm25_rank: dict[int, tuple[int, float]] = {
            int(idx): (rank, float(bm25_all[int(idx)]))
            for rank, idx in enumerate(top_bm25_idx, start=1)
            if bm25_all[int(idx)] > 0
        }

        # 3. Reciprocal Rank Fusion (RRF) -> top 15 candidates
        candidate_ids = set(vec_rank) | set(bm25_rank)
        fused: list[tuple[int, float]] = []
        k_rrf = 60.0
        for idx in candidate_ids:
            rrf = 0.0
            if idx in vec_rank:
                rrf += 1.0 / (k_rrf + vec_rank[idx][0])
            if idx in bm25_rank:
                rrf += 1.0 / (k_rrf + bm25_rank[idx][0])
            fused.append((idx, rrf))
        fused.sort(key=lambda x: x[1], reverse=True)
        top_candidates = fused[:hybrid_k]

        candidates: list[RetrievedChunk] = []
        for idx, rrf in top_candidates:
            candidates.append(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    vector_score=vec_rank.get(idx, (0, 0.0))[1],
                    bm25_score=bm25_rank.get(idx, (0, 0.0))[1],
                    rrf_score=rrf,
                )
            )

        # 4. Cross-Encoder reranking of top 15 -> best 5
        if self.reranker is not None and candidates:
            pairs = [
                (query, f"{c.chunk['section']}\n{c.chunk['text']}") for c in candidates
            ]
            rerank_scores = self.reranker.predict(pairs)
            for cand, r_score in zip(candidates, rerank_scores):
                cand.rerank_score = float(r_score)
            candidates.sort(key=lambda c: c.rerank_score if c.rerank_score is not None else -999.0, reverse=True)

        return candidates[:final_k]