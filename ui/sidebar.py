"""
ui/sidebar.py
──────────────────────────────────────────────────────────────────────────────
VoiceVerse Pro — Configuration Sidebar

Renders all user-tunable controls and returns a typed SidebarConfig.
Has zero knowledge of pipeline state — it only produces config.
"""

from __future__ import annotations

import os

import streamlit as st

from modules.tts_engine import TTSBackend
from ui.state import SidebarConfig


def render(current_stage: int) -> SidebarConfig:
    """
    Render the sidebar and return the current SidebarConfig.

    Args:
        current_stage: Used to show pipeline progress summary.

    Returns:
        SidebarConfig populated from widget values.
    """
    with st.sidebar:
        st.markdown("### ⚙️ Configuration")
        st.divider()

        # ── Auth ──────────────────────────────────────────────────────────────
        st.markdown("**🔑 Hugging Face API Token**")
        hf_token = st.text_input(
            "HF Token",
            value=os.getenv("HUGGINGFACEHUB_API_TOKEN", ""),
            type="password",
            label_visibility="collapsed",
            placeholder="hf_…",
            help="Required for Mistral inference. huggingface.co/settings/tokens",
        )
        if hf_token:
            os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token

        st.divider()

        # ── RAG ───────────────────────────────────────────────────────────────
        st.markdown("**🔍 RAG Parameters**")
        top_k = st.slider(
            "Top-K Chunks", 1, 8, 4,
            help="Number of document chunks retrieved per query.",
        )
        chunk_size = st.slider("Chunk Size", 400, 2000, 1000, step=100)
        chunk_overlap = st.slider("Chunk Overlap", 0, 300, 100, step=50)

        st.divider()

        # ── LLM ───────────────────────────────────────────────────────────────
        st.markdown("**🧠 LLM Settings**")

        from modules.llm_backbone import SUPPORTED_MODELS, DEFAULT_MODEL
        model_id = st.selectbox(
            "Model",
            options=SUPPORTED_MODELS,
            index=0,
            help="All models routed via HF Inference API (provider=auto).",
        )
        temperature = st.slider("Temperature", 0.1, 1.2, 0.65, step=0.05)
        max_tokens = st.slider("Max New Tokens", 256, 2048, 1024, step=128)
        target_words = st.slider("Target Script Words", 100, 800, 400, step=50)

        st.divider()

        # ── TTS ───────────────────────────────────────────────────────────────
        st.markdown("**🔊 TTS Backend**")
        tts_label = st.selectbox(
            "TTS Engine",
            options=[b.value for b in TTSBackend],
            index=0,
            label_visibility="collapsed",
        )
        tts_backend = TTSBackend(tts_label)

        speaker_id = 7306
        if tts_backend == TTSBackend.SPEECHT5:
            speaker_id = st.slider(
                "Speaker ID (xvector)", 0, 7500, 7306, step=100,
                help="Speaker embedding index from CMU Arctic dataset.",
            )

        st.divider()

        # ── Pipeline status summary ───────────────────────────────────────────
        _stage_icons = ["⭕", "🔵", "🟡", "🟠", "🟢"]
        st.markdown(
            f"**Pipeline:** {_stage_icons[current_stage]} Stage {current_stage}/4"
        )
        st.markdown(
            "<small style='color:#555'>VoiceVerse Pro · 2026 Stable</small>",
            unsafe_allow_html=True,
        )

    return SidebarConfig(
        hf_token=hf_token,
        top_k=top_k,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        model_id=model_id,
        temperature=temperature,
        max_tokens=max_tokens,
        target_words=target_words,
        tts_backend=tts_backend,
        speaker_id=speaker_id,
    )