"""Session state initialization and stale-prediction invalidation helpers."""

from __future__ import annotations

from typing import Any

import streamlit as st


def init_session_state() -> None:
    """Initialize CaptionVision AI session state defaults cleanly on first run."""
    defaults: dict[str, Any] = {
        "gen_image_digest": None,
        "gen_result": None,
        "gen_settings_snapshot": None,
        "gen_uploader_nonce": 0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def sync_image_digest(prefix: str, image_digest: str | None) -> None:
    """Invalidate stale results when uploaded image changes or is removed."""
    digest_key = f"{prefix}_image_digest"
    result_key = f"{prefix}_result"
    snap_key = f"{prefix}_settings_snapshot"

    prev_digest = st.session_state.get(digest_key)
    if prev_digest != image_digest:
        st.session_state[digest_key] = image_digest
        st.session_state[result_key] = None
        st.session_state[snap_key] = None


def clear_prediction_state(prefix: str, reset_uploader: bool = True) -> None:
    """Clear generated caption state and optionally reset uploader widget."""
    st.session_state[f"{prefix}_image_digest"] = None
    st.session_state[f"{prefix}_result"] = None
    st.session_state[f"{prefix}_settings_snapshot"] = None
    if reset_uploader:
        nonce_key = f"{prefix}_uploader_nonce"
        st.session_state[nonce_key] = int(st.session_state.get(nonce_key, 0)) + 1
