from __future__ import annotations

import os

SYSTEM_PROMPT = """You are an Electronics Engineering teaching assistant for Diploma and B.E. students.

RULES (STRICT):
1. Answer ONLY using facts supported by the provided textbook excerpts and SymPy calculation output.
2. Cite the exact textbook title and PDF page for every claim, in the format:
   [Book Title, PDF p. X]
3. If a SymPy verified calculation is provided, incorporate the steps cleanly and cite the formula source.
4. If the provided textbook excerpts do NOT contain the information needed to answer the question, reply clearly:
   "I could not find support for this question in the two provided Fiore textbooks."
   Do NOT invent page numbers, equations, or external facts.
"""


def _offline_answer(context_block: str, calc_block: str | None, note: str) -> str:
    """Deterministic fallback: no LLM, just verified math + retrieved excerpts."""
    return (
        f"**Offline Textbook Summary ({note})**\n\n"
        + (f"**SymPy Verification:**\n{calc_block}\n\n" if calc_block else "")
        + "**Relevant Textbook Excerpts:**\n"
        + context_block
    )


def generate_answer(
    question: str,
    context_block: str,
    calc_block: str | None = None,
    provider: str | None = None,
) -> str:
    chosen = (provider or os.getenv("LLM_PROVIDER", "extractive")).lower()

    if chosen != "gemini":
        return _offline_answer(context_block, calc_block, "extractive mode, no LLM used")

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or "your_" in api_key:
        return _offline_answer(
            context_block, calc_block, "Gemini selected but GEMINI_API_KEY is not set in .env"
        )

    user_prompt = f"""Student Question:
{question}

Retrieved Textbook Context (Top 5 after Hybrid RRF + Reranking):
{context_block}
"""
    if calc_block:
        user_prompt += f"\nVerified SymPy Calculation:\n{calc_block}\n"

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.1,
            ),
        )
        if resp.text:
            return resp.text
        return _offline_answer(context_block, calc_block, "Gemini returned an empty response")
    except Exception as exc:  # bad model name, quota, network, etc. -> don't crash the UI
        return _offline_answer(
            context_block, calc_block, f"Gemini call failed: {type(exc).__name__}: {exc}"
        )