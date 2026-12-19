"""Main entrypoint for CaptionVision AI Streamlit application (ViT-Transformer)."""

from __future__ import annotations

import io
import mimetypes
import sys
from pathlib import Path

import streamlit as st


def _ensure_safe_mimetypes() -> None:
    """Ensure mimetypes initializes cleanly even if Windows Registry access is restricted."""
    if mimetypes.inited:
        return
    try:
        mimetypes.init()
    except PermissionError:
        mimetypes.inited = True
        db = mimetypes.MimeTypes(filenames=())
        db.readfp(
            io.StringIO(
                "image/png png\n"
                "image/jpeg jpg jpeg\n"
                "image/webp webp\n"
                "text/plain txt\n"
                "application/json json\n"
            )
        )
        mimetypes._db = db  # type: ignore[attr-defined]


_ensure_safe_mimetypes()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.branding import inject_custom_css, render_brand_header  # noqa: E402
from app.utils.session import init_session_state  # noqa: E402
from app.views.generate_caption import render_generate_caption_page  # noqa: E402


def main() -> None:
    """Configure and render the dedicated ViT-Transformer CaptionVision AI app."""
    st.set_page_config(
        page_title="CaptionVision AI",
        page_icon="🖼️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_custom_css()
    init_session_state()
    render_brand_header()
    render_generate_caption_page()


if __name__ == "__main__":
    main()
