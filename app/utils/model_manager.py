"""Lazy cached ViT-Transformer model loading, device selection, and OOM-safe inference."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import streamlit as st
import torch
from PIL import Image

from src.inference.predictor import CaptionPredictor, PredictionResult


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_VOCAB_PATH = PROJECT_ROOT / "data" / "processed" / "vocab.json"
DEFAULT_VIT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "vit_transformer" / "best_model.pth"

VIT_MODEL_SPEC: dict[str, Any] = {
    "key": "vit_transformer",
    "display_name": "ViT-Transformer",
    "short_label": "ViT-B/16 + Transformer Decoder",
    "checkpoint_path": DEFAULT_VIT_CHECKPOINT,
    "expected_epoch": 26,
    "encoder_desc": "Frozen ImageNet ViT-B/16 (196 spatial patch tokens, 768 -> 256)",
    "decoder_desc": "2-layer cross-attentive Transformer (d_model=256, 4 heads, ffn=1024)",
}


def get_hardware_status() -> dict[str, Any]:
    """Return runtime PyTorch CUDA availability and GPU details."""
    cuda_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "Unavailable"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if cuda_ok
        else 0.0
    )
    return {
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "recommended_device": "cuda" if cuda_ok else "cpu",
    }


def resolve_requested_device(device_choice: str) -> tuple[str, str | None]:
    """Resolve user device selector ('auto', 'cuda', 'cpu') into a concrete device string."""
    choice = device_choice.lower().strip()
    cuda_ok = torch.cuda.is_available()
    if choice == "auto":
        if cuda_ok:
            return "cuda", None
        return "cpu", "CUDA GPU is not available; automatically using CPU."
    if choice == "cuda":
        if cuda_ok:
            return "cuda", None
        return "cpu", "CUDA was requested but no GPU is available; falling back to CPU."
    if choice == "cpu":
        return "cpu", None
    return ("cuda" if cuda_ok else "cpu"), f"Unknown device option '{device_choice}'; using default."


@st.cache_resource(show_spinner=False, max_entries=2)
def get_cached_vit_predictor(
    device_str: str,
    checkpoint_path: str,
    vocab_path: str,
) -> CaptionPredictor:
    """Lazily load and cache the ViT-Transformer ``CaptionPredictor`` across reruns."""
    ckpt = Path(checkpoint_path)
    if not ckpt.is_file():
        raise FileNotFoundError(
            f"Trained ViT-Transformer checkpoint missing at: {ckpt}"
        )
    vocab = Path(vocab_path)
    if not vocab.is_file():
        raise FileNotFoundError(f"Vocabulary file missing at: {vocab}")
    return CaptionPredictor(
        checkpoint_path=ckpt,
        vocab_path=vocab,
        device=device_str,
        arch="vit_transformer",
    )


def release_cached_predictors() -> None:
    """Clear cached predictor resources and empty CUDA cache if GPU memory is tight."""
    get_cached_vit_predictor.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg and "cuda" in msg


def run_vit_prediction(
    pil_image: Image.Image,
    method: str = "beam",
    beam_width: int = 3,
    max_length: int = 30,
    device_choice: str = "auto",
    checkpoint_path: Path | None = None,
    vocab_path: Path | None = None,
) -> dict[str, Any]:
    """Run ViT-Transformer inference safely with lazy caching and CUDA OOM fallback."""
    ckpt_str = str(checkpoint_path or VIT_MODEL_SPEC["checkpoint_path"])
    vocab_str = str(vocab_path or DEFAULT_VOCAB_PATH)
    resolved_dev, device_notice = resolve_requested_device(device_choice)
    fallback_note = device_notice

    try:
        predictor = get_cached_vit_predictor(
            device_str=resolved_dev,
            checkpoint_path=ckpt_str,
            vocab_path=vocab_str,
        )
        result: PredictionResult = predictor.predict_image(
            pil_image,
            method=method,
            beam_width=beam_width if method == "beam" else None,
            max_length=max_length,
        )
    except Exception as exc:
        if resolved_dev == "cuda" and _is_cuda_oom(exc):
            release_cached_predictors()
            cpu_pred = get_cached_vit_predictor(
                device_str="cpu",
                checkpoint_path=ckpt_str,
                vocab_path=vocab_str,
            )
            result = cpu_pred.predict_image(
                pil_image,
                method=method,
                beam_width=beam_width if method == "beam" else None,
                max_length=max_length,
            )
            predictor = cpu_pred
            fallback_note = (
                "CUDA out-of-memory occurred during GPU inference; cleared GPU cache and "
                "completed prediction automatically on CPU."
            )
        else:
            raise

    params = predictor.model.parameter_counts()
    epoch = int(predictor.checkpoint_payload.get("epoch", -1))
    return {
        "arch": "vit_transformer",
        "display_name": VIT_MODEL_SPEC["display_name"],
        "short_label": VIT_MODEL_SPEC["short_label"],
        "encoder_desc": VIT_MODEL_SPEC["encoder_desc"],
        "decoder_desc": VIT_MODEL_SPEC["decoder_desc"],
        "checkpoint_path": str(predictor.checkpoint_path),
        "checkpoint_epoch": epoch,
        "parameter_counts": params,
        "vocab_size": len(predictor.vocab),
        "caption": result.caption,
        "token_ids": result.token_ids,
        "num_words": len(result.caption.split()) if result.caption else 0,
        "method": result.method,
        "beam_width": result.beam_width,
        "max_length": result.max_length,
        "device": result.device,
        "preprocess_time_ms": result.preprocess_time_ms,
        "inference_time_ms": result.inference_time_ms,
        "total_time_ms": result.total_time_ms,
        "model_load_time_ms": predictor.load_time_ms,
        "device_notice": fallback_note,
    }
