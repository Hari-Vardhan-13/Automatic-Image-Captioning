"""Caption presentation cards, image metadata strip, and TXT/JSON export helpers."""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from typing import Any

import streamlit as st

from app.utils.image_validation import ValidatedImage


def _decoding_label(method: str, beam_width: int | None) -> str:
    if method == "beam":
        return f"Beam Search (width={beam_width or 3})"
    return "Greedy Decoding"


def render_image_metadata_bar(validated: ValidatedImage) -> None:
    """Render clean non-truncated image dimensions, format, and file size cards."""
    st.markdown(
        f"""
        <div class="cv-img-meta-bar">
            <div class="cv-img-meta-item">
                <div class="cv-img-meta-label">Dimensions</div>
                <div class="cv-img-meta-value">{validated.width} &times; {validated.height} px</div>
            </div>
            <div class="cv-img-meta-item">
                <div class="cv-img-meta-label">Format</div>
                <div class="cv-img-meta-value">{html.escape(validated.detected_format)}</div>
            </div>
            <div class="cv-img-meta-item">
                <div class="cv-img-meta-label">File Size</div>
                <div class="cv-img-meta-value">{html.escape(validated.file_size_label)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_caption_card(result: dict[str, Any]) -> None:
    """Render a prominent caption card displaying the ViT-Transformer prediction and timings."""
    caption_display = result["caption"].strip() if result.get("caption") else "(empty caption)"
    dec_label = _decoding_label(result["method"], result.get("beam_width"))
    params = result["parameter_counts"]

    st.markdown(
        f"""
        <div class="cv-card">
            <div class="cv-card-label">
                Generated Caption &bull; {html.escape(result['display_name'])} (Epoch {result['checkpoint_epoch']})
            </div>
            <p class="cv-caption-text">&ldquo;{html.escape(caption_display)}&rdquo;</p>
            <div>
                <span class="cv-meta-pill">Device: {html.escape(result['device'].upper())}</span>
                <span class="cv-meta-pill">{html.escape(dec_label)}</span>
                <span class="cv-meta-pill">Max Length: {result['max_length']}</span>
                <span class="cv-meta-pill">Inference: {result['inference_time_ms']:.2f} ms</span>
                <span class="cv-meta-pill">Total: {result['total_time_ms']:.2f} ms</span>
                <span class="cv-meta-pill">Words: {result['num_words']}</span>
            </div>
            <div style="margin-top:0.55rem;font-size:0.83rem;color:#475569;">
                <strong>Architecture:</strong> {html.escape(result['short_label'])} &bull;
                {params['total']:,} parameters ({params['trainable']:,} trainable)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_single_result_txt(result: dict[str, Any], image_info: ValidatedImage) -> str:
    """Build plain-text export payload for a generated caption."""
    dec_label = _decoding_label(result["method"], result.get("beam_width"))
    lines = [
        "CaptionVision AI — Generated Caption",
        f"Image: {image_info.filename} ({image_info.width}x{image_info.height}, {image_info.detected_format})",
        f"Model: {result['display_name']} ({result['short_label']}, Epoch {result['checkpoint_epoch']})",
        f"Decoding: {dec_label}, max_length={result['max_length']}",
        f"Device: {result['device']}",
        f"Timing: preprocess={result['preprocess_time_ms']:.2f} ms, inference={result['inference_time_ms']:.2f} ms, total={result['total_time_ms']:.2f} ms",
        "",
        f"Caption: {result['caption']}",
    ]
    return "\n".join(lines) + "\n"


def build_single_result_json(result: dict[str, Any], image_info: ValidatedImage) -> str:
    """Build structured JSON export payload for a single prediction."""
    payload = {
        "application": "CaptionVision AI",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "image": {
            "filename": image_info.filename,
            "detected_format": image_info.detected_format,
            "width": image_info.width,
            "height": image_info.height,
            "file_size_bytes": image_info.file_size_bytes,
            "sha256": image_info.sha256,
        },
        "prediction": {
            "caption": result["caption"],
            "token_ids": result["token_ids"],
            "num_words": result["num_words"],
            "architecture": result["arch"],
            "model_name": result["display_name"],
            "checkpoint_epoch": result["checkpoint_epoch"],
            "decoding_method": result["method"],
            "beam_width": result["beam_width"],
            "max_length": result["max_length"],
            "device": result["device"],
            "preprocess_time_ms": result["preprocess_time_ms"],
            "inference_time_ms": result["inference_time_ms"],
            "total_time_ms": result["total_time_ms"],
            "parameter_counts": result["parameter_counts"],
        },
    }
    return json.dumps(payload, indent=2)
