"""Shared image upload, validation, preview, and session-synchronization widget."""

from __future__ import annotations

import streamlit as st

from app.utils.image_validation import (
    ALLOWED_EXTENSIONS,
    ImageValidationError,
    ValidatedImage,
    validate_uploaded_image,
)
from app.utils.session import sync_image_digest


def render_validated_image_uploader(
    prefix: str,
    label: str = "Upload an image (JPG, JPEG, PNG, or WEBP)",
) -> ValidatedImage | None:
    """Render uploader, validate bytes, sync session state, and preview image cleanly."""
    nonce = int(st.session_state.get(f"{prefix}_uploader_nonce", 0))
    uploaded = st.file_uploader(
        label,
        type=list(ALLOWED_EXTENSIONS),
        key=f"{prefix}_file_uploader_{nonce}",
        help="Images are verified with Pillow headers, EXIF-oriented, converted to RGB, and kept locally.",
    )

    if uploaded is None:
        sync_image_digest(prefix, None)
        return None

    try:
        validated = validate_uploaded_image(uploaded)
    except ImageValidationError as exc:
        sync_image_digest(prefix, None)
        st.error(str(exc))
        return None

    sync_image_digest(prefix, validated.sha256)
    st.image(
        validated.pil_image,
        caption=f"{validated.filename} ({validated.width} × {validated.height} px • {validated.detected_format} • {validated.file_size_label})",
        width="stretch",
    )
    return validated
