"""Branding header and CSS injection helpers for CaptionVision AI."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from app.utils.model_manager import VIT_MODEL_SPEC, get_hardware_status


ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
STYLE_PATH = ASSETS_DIR / "style.css"


def inject_custom_css() -> None:
    """Load custom CSS stylesheet cleanly into the Streamlit app."""
    if STYLE_PATH.is_file():
        css = STYLE_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_brand_header() -> None:
    """Render minimal CaptionVision AI hero header with live hardware & model badge."""
    hw = get_hardware_status()
    if hw["cuda_available"]:
        hw_pill = f'<span class="cv-status-pill">GPU Ready: {html.escape(hw["gpu_name"])} ({hw["vram_gb"]:.1f} GB)</span>'
    else:
        hw_pill = '<span class="cv-status-pill cv-status-pill-cpu">CPU Mode (CUDA Unavailable)</span>'

    ckpt_ok = VIT_MODEL_SPEC["checkpoint_path"].is_file()
    ckpt_label = "Epoch 26 Ready" if ckpt_ok else "Checkpoint Missing"

    st.markdown(
        f"""
        <div class="cv-hero">
            <div class="cv-hero-top">
                <span class="cv-hero-badge">ViT-Transformer ({html.escape(ckpt_label)})</span>
                {hw_pill}
            </div>
            <h1 class="cv-hero-title">CaptionVision AI</h1>
            <p class="cv-hero-tagline">Turn images into words. &mdash; Automatic Image Caption Generation Using Deep Learning</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
