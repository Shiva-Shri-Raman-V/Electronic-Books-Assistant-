from __future__ import annotations

from dataclasses import dataclass

from src.calculator import CalcResult, maybe_calculate
from src.config import MIN_RERANK_SCORE, MIN_VECTOR_SIMILARITY
from src.llm import generate_answer
from src.retriever import HybridRetriever, RetrievedChunk


@dataclass
class AssistantResponse:
    answer: str
    sources: list[RetrievedChunk]
    calc_result: CalcResult | None
    has_evidence: bool


class BookAssistant:
    def __init__(self, retriever: HybridRetriever) -> None:
        self.retriever = retriever

    @staticmethod
    def _has_sufficient_evidence(results: list[RetrievedChunk], mode: str) -> bool:
        if not results:
            return False
        best_vec = max(r.vector_score for r in results)
        if mode == "vector":
            return best_vec >= MIN_VECTOR_SIMILARITY
        best_rerank = max((r.rerank_score for r in results if r.rerank_score is not None), default=-999.0)
        return not (best_vec < MIN_VECTOR_SIMILARITY and best_rerank < MIN_RERANK_SCORE)

    @staticmethod
    def _format_context(results: list[RetrievedChunk]) -> str:
        blocks = []
        for idx, item in enumerate(results, start=1):
            c = item.chunk
            blocks.append(
                f"[{idx}] [{c['document']}, PDF p. {c['page']}] | Section: {c['section']}\n{c['text']}"
            )
        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def _format_calc(calc: CalcResult | None) -> str | None:
        if calc is None:
            return None
        return (
            f"Formula: {calc.formula_name}\n"
            f"Textbook Source: {calc.citation}\n"
            f"Symbolic: {calc.symbolic_equation}\n"
            f"Substitution: {calc.substitution}\n"
            f"Result: {calc.result_text}"
        )

    def answer(
        self,
        question: str,
        retrieval_mode: str = "hybrid",
        llm_provider: str | None = None,
    ) -> AssistantResponse:
        if retrieval_mode == "vector":
            sources = self.retriever.search_vector_only(question, top_k=5)
        else:
            sources = self.retriever.search_hybrid_rerank(question, final_k=5)

        calc_result = maybe_calculate(question)
        has_evidence = self._has_sufficient_evidence(sources, retrieval_mode)

        if not has_evidence and calc_result is None:
            return AssistantResponse(
                answer=(
                    "I could not find reliable supporting evidence for this question in the two "
                    "provided James M. Fiore textbooks (*DC Electrical Circuit Analysis* and "
                    "*Semiconductor Devices: Theory and Application, 2E*). Please rephrase using "
                    "DC circuit or discrete semiconductor topics covered in the texts."
                ),
                sources=sources,
                calc_result=None,
                has_evidence=False,
            )

        context_block = self._format_context(sources)
        calc_block = self._format_calc(calc_result)
        answer_text = generate_answer(
            question=question,
            context_block=context_block,
            calc_block=calc_block,
            provider=llm_provider,
        )
        return AssistantResponse(
            answer=answer_text,
            sources=sources,
            calc_result=calc_result,
            has_evidence=has_evidence,
        )