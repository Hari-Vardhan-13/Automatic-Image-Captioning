"""Unit and integration tests for dedicated ViT-Transformer CaptionVision AI app."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

from app.components.cards import build_single_result_json, build_single_result_txt
from app.utils.image_validation import ImageValidationError, validate_uploaded_image
from app.utils.model_manager import VIT_MODEL_SPEC, resolve_requested_device, run_vit_prediction
from app.utils.session import clear_prediction_state, init_session_state, sync_image_digest


PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = PROJECT_ROOT / "app" / "streamlit_app.py"
FLICKR_IMAGES_DIR = PROJECT_ROOT / "data" / "raw" / "flickr8k" / "Flicker8k_Dataset"
VIT_CKPT = VIT_MODEL_SPEC["checkpoint_path"]


@dataclass
class _FakeUpload:
    name: str
    data: bytes

    def getvalue(self) -> bytes:
        return self.data


def _encode_image_bytes(img: Image.Image, fmt: str = "JPEG", exif_bytes: bytes | None = None) -> bytes:
    buf = io.BytesIO()
    save_kwargs = {"format": fmt}
    if exif_bytes is not None:
        save_kwargs["exif"] = exif_bytes
    img.save(buf, **save_kwargs)
    return buf.getvalue()


def test_vit_app_startup_defaults_and_minimal_ui() -> None:
    """Verify dedicated ViT-only app starts cleanly without CNN-LSTM or dashboard navigation."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=40).run()
    assert len(at.exception) == 0

    # Minimal single-interface defaults
    assert len(at.sidebar) == 0
    assert at.radio[0].value == "beam"
    assert at.slider[0].value == 3
    assert at.slider[1].value == 30
    assert at.selectbox[0].value == "auto"
    button_labels = [b.label for b in at.button]
    assert "Generate Caption" in button_labels
    assert "Reset / Clear" in button_labels

    # Ensure no CNN-LSTM / multi-page dashboard selectors appear anywhere in frontend
    assert len(at.selectbox) == 1  # Only Compute Device
    assert len(at.radio) == 1      # Only Decoding Strategy

    # Toggle greedy decoding & reset button cleanly without errors
    at.radio[0].set_value("greedy").run()
    assert len(at.exception) == 0
    assert at.radio[0].value == "greedy"
    at.button[1].click().run()
    assert len(at.exception) == 0


def test_image_validation_exif_and_error_handling() -> None:
    """Verify Pillow validation rejects invalid inputs and handles EXIF orientation."""
    with pytest.raises(ImageValidationError, match="No image file"):
        validate_uploaded_image(None)

    with pytest.raises(ImageValidationError, match="empty"):
        validate_uploaded_image(_FakeUpload("empty.jpg", b""))

    with pytest.raises(ImageValidationError, match="exceeding"):
        validate_uploaded_image(_FakeUpload("huge.jpg", b"x" * 1024), max_bytes=512)

    with pytest.raises(ImageValidationError, match="could not be decoded"):
        validate_uploaded_image(_FakeUpload("corrupt.jpg", b"not-an-image"))

    gif_bytes = _encode_image_bytes(Image.new("RGB", (64, 64), color=(10, 20, 30)), fmt="GIF")
    with pytest.raises(ImageValidationError, match="Unsupported image format"):
        validate_uploaded_image(_FakeUpload("disguised.jpg", gif_bytes))

    tiny_png = _encode_image_bytes(Image.new("RGB", (8, 8), color=(10, 20, 30)), fmt="PNG")
    with pytest.raises(ImageValidationError, match="too small"):
        validate_uploaded_image(_FakeUpload("tiny.png", tiny_png))

    raw_img = Image.new("RGBA", (80, 40), color=(40, 120, 200, 255))
    exif = Image.Exif()
    exif[274] = 6
    png_bytes = _encode_image_bytes(raw_img, fmt="PNG", exif_bytes=exif.tobytes())
    validated = validate_uploaded_image(_FakeUpload("rotated.png", png_bytes))
    assert validated.detected_format == "PNG"
    assert (validated.width, validated.height) == (40, 80)
    assert validated.pil_image.mode == "RGB"

    webp_bytes = _encode_image_bytes(Image.new("RGB", (64, 48), color=(90, 80, 70)), fmt="WEBP")
    assert validate_uploaded_image(_FakeUpload("sample.webp", webp_bytes)).detected_format == "WEBP"


def test_missing_checkpoint_and_session_state_behavior(tmp_path: Path) -> None:
    """Verify missing checkpoint raises FileNotFoundError and stale session state invalidates cleanly."""
    import streamlit as st

    img = Image.new("RGB", (64, 64), color=(100, 100, 100))
    with pytest.raises(FileNotFoundError, match="(?i)checkpoint"):
        run_vit_prediction(
            pil_image=img,
            method="beam",
            beam_width=3,
            max_length=15,
            device_choice="cpu",
            checkpoint_path=tmp_path / "does_not_exist.pth",
        )

    for k in ("gen_image_digest", "gen_result", "gen_settings_snapshot", "gen_uploader_nonce"):
        st.session_state.pop(k, None)

    init_session_state()
    sync_image_digest("gen", "digest_A")
    st.session_state["gen_result"] = {"caption": "sample A"}
    st.session_state["gen_settings_snapshot"] = {"method": "beam"}

    # Same digest keeps persisted result across reruns
    sync_image_digest("gen", "digest_A")
    assert st.session_state["gen_result"] == {"caption": "sample A"}

    # New image invalidates stale result
    sync_image_digest("gen", "digest_B")
    assert st.session_state["gen_result"] is None
    assert st.session_state["gen_settings_snapshot"] is None

    st.session_state["gen_result"] = {"caption": "sample B"}
    clear_prediction_state("gen", reset_uploader=True)
    assert st.session_state["gen_result"] is None
    assert st.session_state["gen_uploader_nonce"] == 1

    dev_cpu, note_cpu = resolve_requested_device("cpu")
    assert dev_cpu == "cpu" and note_cpu is None
    dev_auto, _ = resolve_requested_device("auto")
    assert dev_auto in ("cpu", "cuda")


@pytest.mark.skipif(
    not (VIT_CKPT.is_file() and FLICKR_IMAGES_DIR.is_dir()),
    reason="Trained ViT-Transformer checkpoint or Flickr8k images not present",
)
def test_real_vit_inference_cpu_cuda_and_downloads() -> None:
    """Verify real Epoch 26 ViT-Transformer inference on CPU/CUDA and TXT/JSON exports."""
    sample_names = [
        "2677656448_6b7e7702af.jpg",
        "1167669558_87a8a467d6.jpg",
        "3072172967_630e9c69d0.jpg",
    ]
    uploads = [
        validate_uploaded_image(_FakeUpload(name, (FLICKR_IMAGES_DIR / name).read_bytes()))
        for name in sample_names
    ]

    # CPU greedy & beam checks
    cpu_beam = run_vit_prediction(
        pil_image=uploads[0].pil_image,
        method="beam",
        beam_width=3,
        max_length=30,
        device_choice="cpu",
    )
    cpu_greedy = run_vit_prediction(
        pil_image=uploads[0].pil_image,
        method="greedy",
        beam_width=3,
        max_length=30,
        device_choice="cpu",
    )
    assert cpu_beam["checkpoint_epoch"] == 26
    assert cpu_beam["device"] == "cpu"
    assert cpu_greedy["device"] == "cpu"
    assert len(cpu_beam["caption"]) > 0 and len(cpu_greedy["caption"]) > 0

    # Download format checks
    txt_out = build_single_result_txt(cpu_beam, uploads[0])
    json_out = json.loads(build_single_result_json(cpu_beam, uploads[0]))
    assert cpu_beam["caption"] in txt_out
    assert json_out["prediction"]["checkpoint_epoch"] == 26
    assert json_out["prediction"]["architecture"] == "vit_transformer"
    assert json_out["image"]["width"] == uploads[0].width

    # Auto (CUDA if available) inference across 3 real Flickr8k images
    for uploaded in uploads:
        res = run_vit_prediction(
            pil_image=uploaded.pil_image,
            method="beam",
            beam_width=3,
            max_length=30,
            device_choice="auto",
        )
        assert res["checkpoint_epoch"] == 26
        assert len(res["caption"]) > 0
        assert res["inference_time_ms"] > 0
        if torch.cuda.is_available():
            assert "cuda" in res["device"]
