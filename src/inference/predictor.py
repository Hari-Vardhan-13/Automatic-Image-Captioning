"""Reusable checkpoint loading and image caption inference engine."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image, UnidentifiedImageError

from src.data.dataset import build_image_transforms
from src.data.preprocessing import Vocabulary
from src.evaluation.metrics import strip_special_tokens
from src.models.cnn_lstm_model import build_cnn_lstm_from_config
from src.models.vit_captioner import build_vit_captioner_from_config
from src.training.trainer import compute_vocab_fingerprint
from src.utils.config import resolve_device


@dataclass
class PredictionResult:
    """Structured output returned by ``CaptionPredictor``."""

    caption: str
    token_ids: list[int]
    method: str
    beam_width: int | None
    max_length: int
    device: str
    preprocess_time_ms: float
    inference_time_ms: float
    total_time_ms: float


def infer_architecture_type(config: dict[str, Any]) -> str:
    """Detect captioning architecture type ('cnn_lstm' or 'vit_transformer') from config."""
    model_type = str(config.get("model", {}).get("type", "")).lower()
    if "vit" in model_type or "transformer" in model_type:
        return "vit_transformer"
    backbone = str(config.get("encoder", {}).get("backbone", "")).lower()
    if "vit" in backbone:
        return "vit_transformer"
    return "cnn_lstm"


def load_captioner_checkpoint(
    checkpoint_path: Path | str,
    vocab_path: Path | str | None = None,
    device: str = "auto",
    arch: str = "auto",
) -> tuple[torch.nn.Module, Vocabulary, dict[str, Any], torch.device]:
    """Load a trained CNN-LSTM or ViT-Transformer checkpoint without pretrained downloads."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    resolved_device = resolve_device(device)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if "config" not in payload or "model_state_dict" not in payload:
        raise ValueError(f"Invalid checkpoint structure in {ckpt_path}")

    config = payload["config"]
    resolved_vocab_path = Path(vocab_path or config["paths"]["vocab_path"])
    if not resolved_vocab_path.is_file():
        raise FileNotFoundError(f"Vocabulary file not found: {resolved_vocab_path}")

    vocab = Vocabulary.load(resolved_vocab_path)
    stored_vocab_info = payload.get("vocab_info")
    if stored_vocab_info is not None:
        current_vocab_info = compute_vocab_fingerprint(vocab)
        if stored_vocab_info.get("vocab_size") != current_vocab_info["vocab_size"]:
            raise ValueError(
                f"Vocabulary size mismatch: checkpoint expects {stored_vocab_info.get('vocab_size')}, "
                f"got {current_vocab_info['vocab_size']}."
            )
        if (
            "sha256" in stored_vocab_info
            and stored_vocab_info["sha256"] != current_vocab_info["sha256"]
        ):
            raise ValueError(
                "Vocabulary SHA-256 mismatch between checkpoint and loaded vocab.json."
            )

    detected_arch = infer_architecture_type(config) if arch == "auto" else arch
    if detected_arch == "vit_transformer":
        model: torch.nn.Module = build_vit_captioner_from_config(
            config,
            vocab_size=len(vocab),
            pretrained_override=False,
        )
    elif detected_arch == "cnn_lstm":
        model = build_cnn_lstm_from_config(
            config,
            vocab_size=len(vocab),
            pretrained_override=False,
        )
    else:
        raise ValueError(f"Unsupported architecture '{detected_arch}'.")

    model.load_state_dict(payload["model_state_dict"])
    model.to(resolved_device)
    model.eval()
    return model, vocab, payload, resolved_device


load_cnn_lstm_checkpoint = load_captioner_checkpoint


class CaptionPredictor:
    """Reusable inference engine supporting file paths, PIL Images, greedy, and beam search."""

    def __init__(
        self,
        checkpoint_path: Path | str = Path("checkpoints/cnn_lstm/best_model.pth"),
        vocab_path: Path | str | None = None,
        device: str = "auto",
        arch: str = "auto",
    ) -> None:
        t0 = time.perf_counter()
        self.checkpoint_path = Path(checkpoint_path)
        model, vocab, payload, resolved_device = load_captioner_checkpoint(
            checkpoint_path=self.checkpoint_path,
            vocab_path=vocab_path,
            device=device,
            arch=arch,
        )
        self.model = model
        self.vocab = vocab
        self.checkpoint_payload = payload
        self.config = payload["config"]
        self.arch = infer_architecture_type(self.config)
        self.device = resolved_device

        data_cfg = self.config["data"]
        self.transform = build_image_transforms(
            image_size=int(data_cfg["image_size"]),
            mean=data_cfg["normalization"]["mean"],
            std=data_cfg["normalization"]["std"],
            is_train=False,
            augment=False,
        )
        self.default_max_length = int(self.config.get("decoding", {}).get("max_gen_length", 30))
        self.default_beam_width = int(self.config.get("decoding", {}).get("beam_width", 3))
        self.default_length_penalty = float(
            self.config.get("decoding", {}).get("length_penalty", 0.7)
        )
        self.load_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    def _load_and_preprocess(self, image_input: Path | str | Image.Image) -> torch.Tensor:
        if isinstance(image_input, (Path, str)):
            path = Path(image_input)
            if not path.is_file():
                raise FileNotFoundError(f"Image file not found: {path}")
            try:
                with Image.open(path) as img:
                    rgb = img.convert("RGB")
                    return self.transform(rgb)
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                raise ValueError(f"Invalid or corrupted image file '{path}': {exc}") from exc

        if isinstance(image_input, Image.Image):
            try:
                rgb = image_input.convert("RGB")
                return self.transform(rgb)
            except (OSError, ValueError) as exc:
                raise ValueError(f"Failed to preprocess PIL Image: {exc}") from exc

        raise TypeError(
            f"Unsupported image_input type: {type(image_input).__name__}. "
            "Expected str, Path, or PIL.Image.Image."
        )

    def _sync_cuda(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def predict_image(
        self,
        image_input: Path | str | Image.Image,
        method: str = "beam",
        beam_width: int | None = None,
        max_length: int | None = None,
        length_penalty: float | None = None,
    ) -> PredictionResult:
        """Generate a natural-language caption for a single image input."""
        method_norm = method.lower().strip()
        if method_norm not in ("greedy", "beam"):
            raise ValueError(f"Unsupported decoding method '{method}'. Choose 'greedy' or 'beam'.")

        eff_max_len = int(max_length if max_length is not None else self.default_max_length)
        eff_beam = int(beam_width if beam_width is not None else self.default_beam_width)
        eff_penalty = float(
            length_penalty if length_penalty is not None else self.default_length_penalty
        )

        total_start = time.perf_counter()
        prep_start = time.perf_counter()
        tensor = self._load_and_preprocess(image_input).unsqueeze(0).to(self.device)
        self._sync_cuda()
        preprocess_ms = (time.perf_counter() - prep_start) * 1000.0

        inf_start = time.perf_counter()
        self.model.eval()
        with torch.inference_mode():
            if method_norm == "greedy":
                token_ids = self.model.generate_greedy(tensor, max_length=eff_max_len)[0]
                used_beam: int | None = None
            else:
                token_ids = self.model.generate_beam(
                    tensor,
                    beam_width=eff_beam,
                    max_length=eff_max_len,
                    length_penalty=eff_penalty,
                )
                used_beam = eff_beam
        self._sync_cuda()
        inference_ms = (time.perf_counter() - inf_start) * 1000.0
        total_ms = (time.perf_counter() - total_start) * 1000.0

        caption = strip_special_tokens(self.vocab.decode(token_ids, skip_special_tokens=True))
        return PredictionResult(
            caption=caption,
            token_ids=token_ids,
            method=method_norm,
            beam_width=used_beam,
            max_length=eff_max_len,
            device=str(self.device),
            preprocess_time_ms=round(preprocess_ms, 2),
            inference_time_ms=round(inference_ms, 2),
            total_time_ms=round(total_ms, 2),
        )
