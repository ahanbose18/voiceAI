"""
ui/stage_upload.py
──────────────────────────────────────────────────────────────────────────────
VoiceVerse Pro — Stage ①: Document Upload & RAG Index Building

Responsibilities:
  - Render file uploader widget
  - On "Build Index": parse docs → chunk → embed → FAISS
  - Mutate PipelineState with results
  - Display indexed-file summary cards

Knows about: DocumentProcessor, RAGEngine, PipelineState, SidebarConfig
Does NOT know about: LLM, TTS, other stages
"""

from __future__ import annotations

import logging

import streamlit as st

from modules import DocumentProcessor, RAGEngine, RAGConfig
from ui.components import file_card
from ui.state import PipelineState, SidebarConfig

logger = logging.getLogger(__name__)


def render(state: PipelineState, config: SidebarConfig) -> None:
    """
    Render the upload stage UI and update `state` in-place on success.

    Args:
        state:  Shared pipeline state (mutated on successful index build).
        config: Sidebar configuration values.
    """
    st.markdown("#### 📁 Document Upload")

    uploaded_files = st.file_uploader(
        "Upload PDFs or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        help="Drop PDFs or plain-text documents here. Multiple files supported.",
    )

    build_btn = st.button("⚡ Build RAG Index", use_container_width=True)

    if build_btn:
        _handle_build(uploaded_files, state, config)

    # ── Results summary ───────────────────────────────────────────────────────
    if state.has_index:
        st.markdown("")
        c1, c2 = st.columns(2)
        c1.metric("Files Indexed", len(state.ingested_files))
        c2.metric("Total Chunks", state.total_chunks)

        with st.expander("📄 Indexed Files Detail"):
            for inf in state.ingested_files:
                file_card(
                    label=inf.file_type.upper(),
                    filename=inf.filename,
                    detail=f"{inf.page_count} page(s) · {inf.char_count:,} characters",
                )


# ──────────────────────────────────────────────────────────────────────────────
# Internal handler (keeps render() readable)
# ──────────────────────────────────────────────────────────────────────────────

def _handle_build(uploaded_files, state: PipelineState, config: SidebarConfig) -> None:
    if not uploaded_files:
        st.warning("Please upload at least one PDF or TXT file first.")
        return

    with st.status("Building RAG index…", expanded=True) as status:
        try:
            st.write("🔄 Parsing documents…")
            processor = DocumentProcessor()
            all_docs = []
            ingested = []

            for uf in uploaded_files:
                result = processor.ingest(uf.read(), uf.name)
                all_docs.extend(result.documents)
                ingested.append(result)
                st.write(
                    f"✅ `{uf.name}` — "
                    f"{result.page_count} page(s), "
                    f"{result.char_count:,} chars"
                )

            st.write("🧩 Chunking & embedding…")
            rag_config = RAGConfig(
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
                top_k=config.top_k,
            )
            engine = RAGEngine(rag_config)
            n_chunks = engine.build_index(all_docs)

            # Persist engine to session (RAGEngine holds the FAISS index)
            st.session_state["rag_engine"] = engine

            # Mutate pipeline state
            state.reset_from(1)               # clear all downstream results
            state.ingested_files = ingested
            state.total_chunks = n_chunks
            state.stage = 1

            status.update(
                label=f"✅ Index ready — {n_chunks} chunks from {len(uploaded_files)} file(s)",
                state="complete",
            )
        except Exception as exc:
            status.update(label=f"❌ Indexing failed: {exc}", state="error")
            logger.exception("Index build error")
