"""
ui/state.py
──────────────────────────────────────────────────────────────────────────────
VoiceVerse Pro — Centralised Session State & Config Contracts

All UI modules share these typed dataclasses instead of reading
st.session_state keys directly. This makes every stage independently
testable and the data-flow explicit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from modules import RetrievedContext, IngestedFile
from modules.tts_engine import TTSBackend


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar configuration — produced by ui/sidebar.py, consumed by all stages
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class SidebarConfig:
    # Auth
    hf_token: str = ""

    # RAG
    top_k: int = 4
    chunk_size: int = 1000
    chunk_overlap: int = 100

    # LLM
    model_id: str = "meta-llama/Llama-3.1-8B-Instruct"
    temperature: float = 0.65
    max_tokens: int = 1024
    target_words: int = 400

    # TTS
    tts_backend: TTSBackend = TTSBackend.SPEECHT5
    speaker_id: int = 7306


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline state — persisted in st.session_state, mutated by each stage
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class PipelineState:
    """
    Single source of truth for pipeline progress.

    stage:
        0 → idle
        1 → documents indexed
        2 → context retrieved
        3 → script generated
        4 → audio synthesised
    """
    stage: int = 0

    # Stage ① outputs
    ingested_files: List[IngestedFile] = field(default_factory=list)
    total_chunks: int = 0

    # Stage ② outputs
    retrieved_context: Optional[RetrievedContext] = None

    # Stage ③ outputs
    generated_script: Optional[str] = None

    # Stage ④ outputs
    audio_bytes: Optional[bytes] = None
    audio_format: str = "audio/wav"

    # ── Helpers ───────────────────────────────────────────────────────────────

    def reset_from(self, stage: int) -> None:
        """Clear all state at and after `stage`."""
        if stage <= 1:
            self.ingested_files = []
            self.total_chunks = 0
            self.stage = 0
        if stage <= 2:
            self.retrieved_context = None
            if self.stage >= 2:
                self.stage = 1
        if stage <= 3:
            self.generated_script = None
            if self.stage >= 3:
                self.stage = 2
        if stage <= 4:
            self.audio_bytes = None
            self.audio_format = "audio/wav"
            if self.stage >= 4:
                self.stage = 3

    @property
    def has_index(self) -> bool:
        return self.stage >= 1

    @property
    def has_context(self) -> bool:
        return self.stage >= 2 and self.retrieved_context is not None

    @property
    def has_script(self) -> bool:
        return self.stage >= 3 and self.generated_script is not None

    @property
    def has_audio(self) -> bool:
        return self.stage >= 4 and self.audio_bytes is not None


# ──────────────────────────────────────────────────────────────────────────────
# Session state bootstrap (call once in app.py)
# ──────────────────────────────────────────────────────────────────────────────

def get_pipeline_state() -> PipelineState:
    """
    Retrieve or initialise PipelineState from st.session_state.
    Always returns the same object within a session.
    """
    import streamlit as st
    if "pipeline_state" not in st.session_state:
        st.session_state["pipeline_state"] = PipelineState()
    if "rag_engine" not in st.session_state:
        st.session_state["rag_engine"] = None
    return st.session_state["pipeline_state"]