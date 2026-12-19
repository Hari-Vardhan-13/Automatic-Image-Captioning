"""Phase 4 architecture, tensor shape, AMP, gradient, and GPU memory verification."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import torch

from src.data.dataset import create_dataloaders
from src.data.preprocessing import Vocabulary
from src.data.splits import load_split_manifest
from src.models.cnn_lstm_model import build_cnn_lstm_from_config
from src.training.losses import CaptionCrossEntropyLoss
from src.utils.config import load_config, resolve_device, set_seed


def _mb(num_bytes: int) -> float:
    return round(num_bytes / (1024**2), 2)


def _run_step_check(
    model: torch.nn.Module,
    criterion: CaptionCrossEntropyLoss,
    batch: dict[str, Any],
    device: torch.device,
    use_amp: bool,
) -> dict[str, Any]:
    """Run one forward + loss + backward pass and return shapes, gradients, and VRAM stats."""
    model.train()
    model.zero_grad(set_to_none=True)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    images = batch["images"].to(device, non_blocking=True)
    caption_ids = batch["caption_ids"].to(device, non_blocking=True)

    try:
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))
        with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
            details = model(images, caption_ids, return_details=True)
            logits = details["logits"]
            targets = details["targets"]
            loss, valid_tokens = criterion.compute_with_token_count(logits, targets)

        scaler.scale(loss).backward()

        trainable_grads = [
            p.grad for p in model.parameters() if p.requires_grad and p.grad is not None
        ]
        frozen_with_grad = sum(
            1 for p in model.parameters() if not p.requires_grad and p.grad is not None
        )
        grads_finite = all(bool(torch.isfinite(g).all().item()) for g in trainable_grads)

        result: dict[str, Any] = {
            "status": "ok",
            "mode": "FP16_AMP" if (use_amp and device.type == "cuda") else "FP32",
            "batch_size": int(images.size(0)),
            "shapes": {
                "images": list(images.shape),
                "raw_features": list(details["raw_features"].shape),
                "image_embeds": list(details["image_embeds"].shape),
                "caption_ids": list(caption_ids.shape),
                "decoder_inputs": list(details["decoder_inputs"].shape),
                "lstm_outputs": list(details["lstm_outputs"].shape),
                "logits": list(logits.shape),
                "targets": list(targets.shape),
            },
            "loss": round(float(loss.item()), 4),
            "valid_tokens": valid_tokens,
            "trainable_tensors_with_grad": len(trainable_grads),
            "frozen_tensors_with_grad": frozen_with_grad,
            "all_gradients_finite": grads_finite,
            "backbone_in_eval_mode": not model.encoder.backbone.training,
        }

        if device.type == "cuda":
            torch.cuda.synchronize()
            result["gpu_memory_mb"] = {
                "peak_allocated_mb": _mb(torch.cuda.max_memory_allocated(device)),
                "peak_reserved_mb": _mb(torch.cuda.max_memory_reserved(device)),
            }

        return result
    except torch.cuda.OutOfMemoryError as exc:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "status": "oom",
            "mode": "FP16_AMP" if use_amp else "FP32",
            "batch_size": int(images.size(0)),
            "error": str(exc),
        }
    finally:
        model.zero_grad(set_to_none=True)
        del images, caption_ids
        gc.collect()


def verify_model(config_path: Path | str = "configs/cnn_lstm.yaml") -> dict[str, Any]:
    """Verify CNN+LSTM architecture on real Flickr8k batches."""
    config = load_config(config_path)
    set_seed(int(config["project"]["seed"]))

    paths_cfg = config["paths"]
    vocab = Vocabulary.load(Path(paths_cfg["vocab_path"]))
    manifests = {
        "train": load_split_manifest(Path(paths_cfg["train_manifest"])),
        "val": load_split_manifest(Path(paths_cfg["val_manifest"])),
        "test": load_split_manifest(Path(paths_cfg["test_manifest"])),
    }

    device = resolve_device(config["hardware"].get("device", "auto"))
    model = build_cnn_lstm_from_config(config, vocab_size=len(vocab)).to(device)
    criterion = CaptionCrossEntropyLoss(
        label_smoothing=float(config["loss"].get("label_smoothing", 0.0))
    )

    param_counts = model.parameter_counts()
    encoder_trainable = sum(p.numel() for p in model.encoder.parameters() if p.requires_grad)
    decoder_trainable = sum(p.numel() for p in model.decoder.parameters() if p.requires_grad)

    # Test batch sizes 8 and 16 under FP32 and FP16 AMP (if CUDA available).
    batch_results: dict[str, Any] = {}
    for bs in (8, 16):
        loaders = create_dataloaders(manifests, vocab, config, batch_size_override=bs)
        sample_batch = next(iter(loaders["train"]))
        batch_results[f"bs_{bs}_fp32"] = _run_step_check(
            model, criterion, sample_batch, device, use_amp=False
        )
        if device.type == "cuda":
            batch_results[f"bs_{bs}_amp"] = _run_step_check(
                model, criterion, sample_batch, device, use_amp=True
            )

    # Greedy and Beam decoding structural verification (untrained weights).
    eval_loader = create_dataloaders(manifests, vocab, config, batch_size_override=4)["val_eval"]
    eval_batch = next(iter(eval_loader))
    eval_images = eval_batch["images"].to(device)

    max_gen_len = int(config["decoding"]["max_gen_length"])
    beam_width = int(config["decoding"]["beam_width"])
    length_penalty = float(config["decoding"].get("length_penalty", 0.7))

    greedy_ids = model.generate_greedy(eval_images, max_length=max_gen_len)
    beam_ids = model.generate_beam(
        eval_images[0],
        beam_width=beam_width,
        max_length=max_gen_len,
        length_penalty=length_penalty,
    )

    bs16_amp_ok = batch_results.get("bs_16_amp", batch_results["bs_16_fp32"])["status"] == "ok"
    recommended_bs = 16 if bs16_amp_ok else 8

    report = {
        "config_path": str(config_path),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "vocab_size_dynamic": len(vocab),
        "parameters": {
            **param_counts,
            "encoder_trainable_projection": encoder_trainable,
            "decoder_trainable": decoder_trainable,
        },
        "step_verifications": batch_results,
        "decoding_smoke_test_untrained": {
            "note": "Untrained random decoder weights; verifies token IDs and termination only.",
            "greedy_batch_size": len(greedy_ids),
            "greedy_lengths": [len(seq) for seq in greedy_ids],
            "greedy_first_ids": greedy_ids[0],
            "greedy_first_decoded": vocab.decode(greedy_ids[0], skip_special_tokens=True),
            "beam_width": beam_width,
            "beam_length": len(beam_ids),
            "beam_ids": beam_ids,
            "beam_decoded": vocab.decode(beam_ids, skip_special_tokens=True),
        },
        "recommended_training_batch_size": recommended_bs,
    }

    output_path = Path(paths_cfg["outputs_dir"]) / "phase4_model_verification.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    """CLI entrypoint for Phase 4 model verification."""
    parser = argparse.ArgumentParser(description="Verify CNN+LSTM architecture on Flickr8k batches.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/cnn_lstm.yaml"),
        help="Path to CNN+LSTM YAML configuration.",
    )
    args = parser.parse_args()
    report = verify_model(args.config)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
