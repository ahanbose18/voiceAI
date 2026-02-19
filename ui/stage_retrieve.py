"""
ui/stage_retrieve.py
──────────────────────────────────────────────────────────────────────────────
VoiceVerse Pro — Stage ②: Retrieval Query & Context Viewer

Responsibilities:
  - Render the query text area
  - On "Retrieve": call RAGEngine.retrieve() with user query
  - Mutate PipelineState with RetrievedContext
  - Display retrieved chunks in an expander with metadata

Knows about: RAGEngine (via session_state), PipelineState, SidebarConfig
Does NOT know about: DocumentProcessor, LLM, TTS
"""

from __future__ import annotations

import logging

import streamlit as st

from modules import RAGEngine
from ui.components import chunk_card
from ui.state import PipelineState, SidebarConfig

logger = logging.getLogger(__name__)


def render(state: PipelineState, config: SidebarConfig) -> None:
    """
    Render the retrieval stage UI and update `state` in-place on success.

    Args:
        state:  Shared pipeline state (mutated on successful retrieval).
        config: Sidebar configuration (provides top_k).
    """
    st.divider()
    st.markdown("#### 🔍 Retrieval Query")

    query = st.text_area(
        "Describe what the script should cover",
        placeholder=(
            "e.g. Explain the key findings about climate change and "
            "their implications for coastal cities…"
        ),
        height=100,
        label_visibility="collapsed",
        disabled=not state.has_index,
        help="The RAG engine will find the most relevant passages from your documents.",
    )

    retrieve_btn = st.button(
        "🔍 Retrieve Context",
        use_container_width=True,
        disabled=not state.has_index,
    )

    if retrieve_btn:
        _handle_retrieve(query, state, config)

    # ── Context viewer ────────────────────────────────────────────────────────
    if state.has_context:
        ctx = state.retrieved_context
        with st.expander(
            f"📚 Retrieved Context — {ctx.chunk_count} chunks "
            f"from: {', '.join(ctx.source_files)}",
            expanded=False,
        ):
            for i, chunk in enumerate(ctx.chunks, start=1):
                meta = chunk.metadata
                chunk_card(
                    index=i,
                    source=meta.get("source", "?"),
                    page=meta.get("page", "N/A"),
                    chunk_id=meta.get("chunk_id", "N/A"),
                    content=chunk.page_content,
                )


# ──────────────────────────────────────────────────────────────────────────────
# Internal handler
# ──────────────────────────────────────────────────────────────────────────────

def _handle_retrieve(query: str, state: PipelineState, config: SidebarConfig) -> None:
    if not query.strip():
        st.warning("Enter a retrieval query first.")
        return

    engine: RAGEngine = st.session_state.get("rag_engine")
    if engine is None:
        st.error("No RAG index found — please build the index first.")
        return

    with st.status("Retrieving relevant chunks…", expanded=False) as status:
        try:
            ctx = engine.retrieve(query, top_k=config.top_k)

            # Mutate state
            state.reset_from(2)           # clear script + audio
            state.retrieved_context = ctx
            state.stage = 2

            status.update(
                label=f"✅ Retrieved {ctx.chunk_count} chunks",
                state="complete",
            )
        except Exception as exc:
            status.update(label=f"❌ Retrieval failed: {exc}", state="error")
            logger.exception("Retrieval error")
