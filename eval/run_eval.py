from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import BASE_DIR
from src.retriever import HybridRetriever, RetrievedChunk

QUESTIONS_PATH = BASE_DIR / "eval" / "questions.json"
RESULTS_MD_PATH = BASE_DIR / "eval" / "eval_results.md"


def is_top5_hit(results: list[RetrievedChunk], expected_book: str, expected_pages: list[int]) -> tuple[bool, int | None]:
    exp_set = set(expected_pages)
    for rank, item in enumerate(results[:5], start=1):
        if item.chunk["book_id"] == expected_book and item.chunk["page"] in exp_set:
            return True, rank
    return False, None


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare vector-only vs hybrid+rerank Top-5 Hit Rate.")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--out-md", type=Path, default=RESULTS_MD_PATH)
    args = parser.parse_args()

    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    retriever = HybridRetriever(load_reranker=True)

    vec_hits = 0
    hyb_hits = 0
    rows_md: list[str] = [
        "| ID | Category | Expected Book & Pages | Vector-Only Top-5 Pages | Vec Hit | Hybrid+Rerank Top-5 Pages | Hyb Hit |",
        "|---|---|---|---|---|---|---|",
    ]

    for q in questions:
        v_res = retriever.search_vector_only(q["question"], top_k=5)
        h_res = retriever.search_hybrid_rerank(q["question"], final_k=5)

        v_hit, v_rank = is_top5_hit(v_res, q["expected_book"], q["expected_pages"])
        h_hit, h_rank = is_top5_hit(h_res, q["expected_book"], q["expected_pages"])
        vec_hits += int(v_hit)
        hyb_hits += int(h_hit)

        v_pages = ", ".join(f"{r.chunk['book_id'].replace('fiore_', '')}:p{r.chunk['page']}" for r in v_res)
        h_pages = ", ".join(f"{r.chunk['book_id'].replace('fiore_', '')}:p{r.chunk['page']}" for r in h_res)
        exp_str = f"{q['expected_book']} {q['expected_pages']}"
        rows_md.append(
            f"| {q['id']} | {q['category']} | `{exp_str}` | {v_pages} | "
            f"{'YES (#' + str(v_rank) + ')' if v_hit else 'NO'} | {h_pages} | "
            f"{'YES (#' + str(h_rank) + ')' if h_hit else 'NO'} |"
        )

    n = len(questions)
    summary = [
        "# Evaluation Results: Vector-Only vs. Hybrid (BM25 + Vector Top-15 -> Rerank Top-5)\n",
        f"- Questions evaluated: **{n}**",
        f"- **Vector-Only Top-5 Hit Rate:** {vec_hits}/{n} (**{100*vec_hits/n:.1f}%**)",
        f"- **Improved (Hybrid + Rerank) Top-5 Hit Rate:** {hyb_hits}/{n} (**{100*hyb_hits/n:.1f}%**)\n",
        "| Method | Top-5 Hits | Total Questions | Top-5 Hit Rate |",
        "|---|---:|---:|---:|",
        f"| Vector-Only (BGE + FAISS) | {vec_hits} | {n} | {100*vec_hits/n:.1f}% |",
        f"| Hybrid (BM25 + Vector RRF Top-15) -> Rerank Top-5 | {hyb_hits} | {n} | {100*hyb_hits/n:.1f}% |\n",
        "## Per-Question Breakdown\n",
        *rows_md,
    ]
    report = "\n".join(summary)
    args.out_md.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved report to {args.out_md}")


if __name__ == "__main__":
    main()