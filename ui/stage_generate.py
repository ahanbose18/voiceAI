"""
ui/stage_generate.py
──────────────────────────────────────────────────────────────────────────────
VoiceVerse Pro — Stage ③: Grounded Script Generation

Responsibilities:
  - Render task-description input and generation controls
  - On "Generate": instantiate LLMBackbone and call generate_script()
    with the retrieved context (NEVER without it)
  - Mutate PipelineState with the generated script
  - Display the script with word-count metrics and an inline editor

Knows about: LLMBackbone, PipelineState, SidebarConfig
Does NOT know about: DocumentProcessor, RAGEngine, TTS
"""

from __future__ import annotations

import logging

import streamlit as st

from modules import LLMBackbone, LLMConfig
from ui.components import script_box
from ui.state import PipelineState, SidebarConfig

logger = logging.getLogger(__name__)

_DEFAULT_TASK = (
    "Create a compelling 3-minute podcast narration for a general audience. "
    "Open with a hook, develop the topic clearly using the provided context, "
    "and close with a memorable insight."
)


def render(state: PipelineState, config: SidebarConfig) -> None:
    """
    Render the generation stage UI and update `state` in-place on success.

    Args:
        state:  Shared pipeline state (mutated on successful generation).
        config: Sidebar configuration (LLM params + HF token).
    """
    st.markdown("#### ✍️ Script Generation")

    task_desc = st.text_area(
        "Specify the script style / format",
        value=_DEFAULT_TASK,
        height=90,
        label_visibility="collapsed",
        disabled=not state.has_context,
        help="Describe the tone, format, or target audience for the script.",
    )

    generate_btn = st.button(
        "🧠 Generate Script",
        use_container_width=True,
        disabled=not state.has_context,
    )

    if generate_btn:
        _handle_generate(task_desc, state, config)

    # ── Script display ────────────────────────────────────────────────────────
    if state.has_script:
        _render_script_panel(state)


# ──────────────────────────────────────────────────────────────────────────────
# Internal handlers
# ──────────────────────────────────────────────────────────────────────────────

def _handle_generate(task_desc: str, state: PipelineState, config: SidebarConfig) -> None:
    """Validate → instantiate LLM → generate → mutate state."""
    if state.retrieved_context is None:
        st.error("Retrieve context first — the LLM cannot generate without it.")
        return

    if not config.hf_token:
        st.error("A Hugging Face API token is required. Add it in the sidebar.")
        return

    with st.status("Generating script with Mistral-24B…", expanded=True) as status:
        try:
            st.write("📡 Connecting to HuggingFace Inference API…")
            llm = LLMBackbone(LLMConfig(
                model_id=config.model_id,
                temperature=config.temperature,
                max_new_tokens=config.max_tokens,
                hf_token=config.hf_token,
            ))

            st.write("✍️ Generating grounded script…")
            script = llm.generate_script(
                context_text=state.retrieved_context.combined_text,
                task_description=task_desc,
                target_words=config.target_words,
            )

            # Mutate state
            state.reset_from(3)           # clear audio only
            state.generated_script = script
            state.stage = 3

            word_count = len(script.split())
            status.update(
                label=f"✅ Script ready — {word_count} words",
                state="complete",
            )
        except Exception as exc:
            status.update(label=f"❌ Generation failed: {exc}", state="error")
            logger.exception("Script generation error")


def _render_script_panel(state: PipelineState) -> None:
    """Display the script, word-count metrics, and the inline editor."""
    script = state.generated_script
    word_count = len(script.split())
    est_minutes = max(1, word_count // 140)

    c1, c2 = st.columns(2)
    c1.metric("Word Count", f"{word_count:,}")
    c2.metric("Est. Duration", f"~{est_minutes} min")

    script_box(script)

    with st.expander("✏️ Edit Script Before Synthesis"):
        edited = st.text_area(
            "Edited Script",
            value=script,
            height=250,
            label_visibility="collapsed",
        )
        if st.button("💾 Apply Edits"):
            state.generated_script = edited
            state.audio_bytes = None        # invalidate stale audio
            state.audio_format = "audio/wav"
            if state.stage > 3:
                state.stage = 3
            st.success("Script updated. Re-synthesize audio below.")