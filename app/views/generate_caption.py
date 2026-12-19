"""Dedicated ViT-Transformer Generate Caption view for CaptionVision AI."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from app.components.cards import (
    build_single_result_json,
    build_single_result_txt,
    render_caption_card,
    render_image_metadata_bar,
)
from app.components.upload_widget import render_validated_image_uploader
from app.utils.model_manager import get_hardware_status, run_vit_prediction
from app.utils.session import clear_prediction_state


def render_generate_caption_page() -> None:
    """Render the dedicated ViT-Transformer image captioning interface."""
    col_left, col_right = st.columns([1.0, 1.08], gap="large")

    with col_left:
        validated = render_validated_image_uploader(prefix="gen")
        if validated is not None:
            render_image_metadata_bar(validated)

    with col_right:
        st.markdown("### Generate Caption")
        st.caption(
            "Powered locally by the trained ViT-B/16 + Transformer Text Decoder (Epoch 26 checkpoint). "
            "Images remain strictly on your machine."
        )

        btn_col1, btn_col2 = st.columns([2.2, 1.0])
        with btn_col1:
            generate_clicked = st.button(
                "Generate Caption",
                type="primary",
                width="stretch",
                disabled=(validated is None),
                key="gen_run_btn",
            )
        with btn_col2:
            reset_clicked = st.button(
                "Reset / Clear",
                type="secondary",
                width="stretch",
                key="gen_reset_btn",
            )

        with st.expander("Advanced Inference Settings", expanded=False):
            dec_col1, dec_col2 = st.columns(2)
            with dec_col1:
                method = st.radio(
                    "Decoding Strategy",
                    options=["beam", "greedy"],
                    index=0,
                    format_func=lambda m: "Beam Search" if m == "beam" else "Greedy Decoding",
                    key="gen_method",
                )
            with dec_col2:
                beam_width = st.slider(
                    "Beam Width",
                    min_value=2,
                    max_value=7,
                    value=3,
                    disabled=(method != "beam"),
                    key="gen_beam_width",
                )

            cfg_col1, cfg_col2 = st.columns(2)
            with cfg_col1:
                max_length = st.slider(
                    "Max Caption Length",
                    min_value=10,
                    max_value=40,
                    value=30,
                    key="gen_max_length",
                )
            with cfg_col2:
                hw = get_hardware_status()
                device_options = ["auto", "cuda", "cpu"] if hw["cuda_available"] else ["auto", "cpu"]
                device_choice = st.selectbox(
                    "Compute Device",
                    options=device_options,
                    index=0,
                    format_func=lambda d: {
                        "auto": f"Auto ({hw['recommended_device'].upper()})",
                        "cuda": "CUDA GPU",
                        "cpu": "CPU",
                    }[d],
                    key="gen_device",
                )

            if not hw["cuda_available"]:
                st.info("CUDA GPU is not available; inference will run on CPU.")

        if reset_clicked:
            clear_prediction_state("gen", reset_uploader=True)
            st.rerun()

        if generate_clicked and validated is not None:
            try:
                with st.spinner("Generating caption with ViT-Transformer..."):
                    result = run_vit_prediction(
                        pil_image=validated.pil_image,
                        method=method,
                        beam_width=beam_width,
                        max_length=max_length,
                        device_choice=device_choice,
                    )
                st.session_state["gen_result"] = result
                st.session_state["gen_settings_snapshot"] = {
                    "method": method,
                    "beam_width": beam_width if method == "beam" else None,
                    "max_length": max_length,
                    "device_choice": device_choice,
                }
            except FileNotFoundError as exc:
                st.error(f"Model checkpoint or vocabulary file missing: {exc}")
            except Exception as exc:
                st.error(f"Caption generation failed: {exc}")

        stored_result = st.session_state.get("gen_result")
        stored_snapshot = st.session_state.get("gen_settings_snapshot")
        if stored_result is not None and validated is not None:
            current_snapshot = {
                "method": method,
                "beam_width": beam_width if method == "beam" else None,
                "max_length": max_length,
                "device_choice": device_choice,
            }
            if stored_snapshot != current_snapshot:
                st.info(
                    "Displayed caption reflects the previous settings. "
                    "Click **Generate Caption** to run with your updated settings."
                )

            if stored_result.get("device_notice"):
                st.warning(stored_result["device_notice"])

            render_caption_card(stored_result)

            stem = Path(validated.filename).stem or "caption"
            dl1, dl2 = st.columns(2)
            with dl1:
                st.download_button(
                    "Download Caption (.txt)",
                    data=build_single_result_txt(stored_result, validated),
                    file_name=f"{stem}_vit_transformer_caption.txt",
                    mime="text/plain",
                    width="stretch",
                    key="gen_dl_txt",
                )
            with dl2:
                st.download_button(
                    "Download Result (.json)",
                    data=build_single_result_json(stored_result, validated),
                    file_name=f"{stem}_vit_transformer_result.json",
                    mime="application/json",
                    width="stretch",
                    key="gen_dl_json",
                )
        elif validated is None:
            st.info("Upload a JPG, JPEG, PNG, or WEBP image on the left, then click **Generate Caption**.")

    with st.expander("About CaptionVision AI", expanded=False):
        st.markdown(
            "**Automatic Image Caption Generation Using Deep Learning** — CaptionVision AI pairs a frozen "
            "ImageNet-pretrained **ViT-B/16** spatial patch encoder (`196` tokens × `768`-D → `256`-D) with a "
            "`2`-layer cross-attentive **Transformer Text Decoder**, trained on the official Flickr8k split "
            "(`6,000` train / `1,000` val / `1,000` test images, `3,478`-token vocabulary). Both CNN-LSTM and "
            "ViT-Transformer were evaluated experimentally on the held-out Flickr8k test set, and ViT-Transformer "
            "(Epoch `26`, `23.23%` BLEU-4 / `42.95%` METEOR / `46.56%` ROUGE-L with beam width `3`) was selected "
            "for deployment based on superior measured caption quality."
        )
