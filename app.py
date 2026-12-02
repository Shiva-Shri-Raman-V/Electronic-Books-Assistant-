from __future__ import annotations

import os
import streamlit as st

from src.assistant import AssistantResponse, BookAssistant
from src.config import BM25_PATH, FAISS_INDEX_PATH
from src.retriever import HybridRetriever

st.set_page_config(
    page_title="Fiore Electronics Book Assistant",
    page_icon="⚡",
    layout="wide",
)


@st.cache_resource
def load_assistant() -> BookAssistant:
    retriever = HybridRetriever(load_reranker=True)
    return BookAssistant(retriever)


st.title("⚡ Electronics Book Assistant (James M. Fiore)")
st.caption(
    "Grounded Q&A with PDF page citations + SymPy numerical verification using "
    "*DC Electrical Circuit Analysis* and *Semiconductor Devices, 2E*."
)

if not FAISS_INDEX_PATH.exists() or not BM25_PATH.exists():
    st.error(
        "Search indexes not found. Run `python -m src.ingest` and "
        "`python -m src.index_builder` first."
    )
    st.stop()

PROVIDERS = ["gemini", "extractive"]

with st.sidebar:
    st.header("Settings")
    retrieval_mode = st.radio(
        "Retrieval Mode",
        options=["hybrid", "vector"],
        format_func=lambda m: "Hybrid (Vector + BM25 Top-15 -> Rerank Top-5)" if m == "hybrid" else "Baseline (Vector-Only Top-5)",
    )
    env_provider = os.getenv("LLM_PROVIDER", "extractive").lower()
    llm_provider = st.selectbox(
        "Answer Generator",
        options=PROVIDERS,
        index=PROVIDERS.index(env_provider if env_provider in PROVIDERS else "extractive"),
    )
    st.markdown("---")
    st.markdown(
        "**Sample Questions**\n"
        "- What is the Voltage Divider Rule formula?\n"
        "- A 9 V source drives 200 ohm and 400 ohm in series. Find the current.\n"
        "- How is BJT r'e calculated from collector current IC?\n"
        "- What is the maximum efficiency of Class A vs Class B amplifiers?\n"
        "- Tip: prefix custom math with `calc: 100*400/(100+400)` or `solve: 12 = I*2200`"
    )

assistant = load_assistant()

if "history" not in st.session_state:
    st.session_state.history = []
if "latest_response" not in st.session_state:
    st.session_state.latest_response = None  # AssistantResponse | None

col_chat, col_sources = st.columns([1.25, 1.0], gap="large")

with col_chat:
    st.subheader("Book Chat & Answer")
    question = st.chat_input("Ask a question or enter a numerical circuit problem...")

    if question:
        with st.spinner("Searching the textbooks..."):
            resp: AssistantResponse = assistant.answer(
                question=question,
                retrieval_mode=retrieval_mode,
                llm_provider=llm_provider,
            )
        st.session_state.history.append({"q": question, "a": resp.answer, "has_evidence": resp.has_evidence})
        st.session_state.latest_response = resp

    for turn in st.session_state.history:
        with st.chat_message("user"):
            st.write(turn["q"])
        with st.chat_message("assistant"):
            if not turn["has_evidence"]:
                st.warning("Insufficient textbook evidence fallback triggered.")
            st.markdown(turn["a"])

with col_sources:
    st.subheader("Sources & SymPy Verification")
    latest = st.session_state.latest_response
    if latest is None:
        st.info("Ask a question to inspect the top-5 cited PDF pages and SymPy steps.")
    else:
        if latest.calc_result:
            c = latest.calc_result
            with st.container(border=True):
                st.markdown(f"### SymPy Verified Calculation: {c.formula_name}")
                st.markdown(f"**Formula Source:** `{c.citation}`")
                st.code(f"{c.symbolic_equation}\n{c.substitution}\n=> {c.result_text}")

        st.markdown("### Top-5 Retrieved Textbook Pages")
        for rank, item in enumerate(latest.sources, start=1):
            meta = item.chunk
            rerank_txt = f" | Rerank: `{item.rerank_score:.3f}`" if item.rerank_score is not None else ""
            header = f"#{rank} — {meta['document']} — **PDF p. {meta['page']}**"
            with st.expander(header, expanded=(rank <= 2)):
                st.caption(
                    f"Chapter: {meta['chapter']} | Section: {meta['section']} | "
                    f"Type: `{meta['chunk_type']}` | Vec: `{item.vector_score:.3f}` | "
                    f"BM25: `{item.bm25_score:.2f}`{rerank_txt}"
                )
                st.write(meta["text"])