"""Phase 7A verification for ViT-B/16 + Transformer Text Decoder architecture."""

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
from src.models.vit_captioner import build_vit_captioner_from_config
from src.training.losses import CaptionCrossEntropyLoss
from src.utils.config import load_config, resolve_device, set_seed


def _mb(num_bytes: int) -> float:
    return round(num_bytes / (1024**2), 2)


def _verify_causal_and_cross_attention(
    model: torch.nn.Module,
    batch: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Verify causal mask blocks future-token leakage and visual memory affects logits."""
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            images = batch["images"][:2].to(device)
            captions = batch["caption_ids"][:2].clone().to(device)
            if captions.size(1) < 5:
                raise RuntimeError("Need caption length >= 5 for causal leakage check.")

            logits_base = model(images, captions)
            # Mutate future token at index 3 (affects decoder input index 3 -> output step >= 3).
            captions_mut = captions.clone()
            captions_mut[:, 3] = (captions_mut[:, 3] + 5) % 100 + 4
            logits_mut = model(images, captions_mut)

            earlier_diff = float((logits_base[:, :3, :] - logits_mut[:, :3, :]).abs().max().item())
            later_diff = float((logits_base[:, 3:, :] - logits_mut[:, 3:, :]).abs().max().item())

            # Mutate image pixels to confirm visual cross-attention actively conditions output.
            images_zero = torch.zeros_like(images)
            logits_zero_img = model(images_zero, captions)
            visual_diff = float((logits_base - logits_zero_img).abs().max().item())

        return {
            "earlier_positions_max_diff": earlier_diff,
            "later_positions_max_diff": later_diff,
            "causal_no_future_leakage": earlier_diff <= 1e-6,
            "visual_cross_attention_max_diff": visual_diff,
            "visual_cross_attention_active": visual_diff > 1e-4,
        }
    finally:
        model.train(was_training)


def _run_step_check(
    model: torch.nn.Module,
    criterion: CaptionCrossEntropyLoss,
    batch: dict[str, Any],
    device: torch.device,
    use_amp: bool,
) -> dict[str, Any]:
    """Run one forward + loss + backward pass and measure GPU memory."""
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

        res: dict[str, Any] = {
            "status": "ok",
            "mode": "FP16_AMP" if (use_amp and device.type == "cuda") else "FP32",
            "batch_size": int(images.size(0)),
            "shapes": {
                "images": list(images.shape),
                "raw_features": list(details["raw_features"].shape),
                "visual_memory": list(details["visual_memory"].shape),
                "caption_ids": list(caption_ids.shape),
                "decoder_inputs": list(details["decoder_inputs"].shape),
                "decoder_outputs": list(details["decoder_outputs"].shape),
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
            res["gpu_memory_mb"] = {
                "peak_allocated_mb": _mb(torch.cuda.max_memory_allocated(device)),
                "peak_reserved_mb": _mb(torch.cuda.max_memory_reserved(device)),
            }
        return res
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


def verify_vit_model(config_path: Path | str = "configs/vit_transformer.yaml") -> dict[str, Any]:
    """Run full Phase 7A verification on real preprocessed Flickr8k batches."""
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
    model = build_vit_captioner_from_config(config, vocab_size=len(vocab)).to(device)
    criterion = CaptionCrossEntropyLoss(
        label_smoothing=float(config["loss"].get("label_smoothing", 0.0))
    )

    param_counts = model.parameter_counts()
    enc_trainable = sum(p.numel() for p in model.encoder.parameters() if p.requires_grad)
    dec_trainable = sum(p.numel() for p in model.decoder.parameters() if p.requires_grad)

    batch_results: dict[str, Any] = {}
    sample_for_causal = None
    for bs in (4, 8, 16):
        loaders = create_dataloaders(manifests, vocab, config, batch_size_override=bs)
        sample_batch = next(iter(loaders["train"]))
        if sample_for_causal is None:
            sample_for_causal = sample_batch
        batch_results[f"bs_{bs}_fp32"] = _run_step_check(
            model, criterion, sample_batch, device, use_amp=False
        )
        if device.type == "cuda":
            batch_results[f"bs_{bs}_amp"] = _run_step_check(
                model, criterion, sample_batch, device, use_amp=True
            )

    assert sample_for_causal is not None
    causal_and_xattn = _verify_causal_and_cross_attention(model, sample_for_causal, device)

    # Greedy and beam decoding structural check (untrained decoder)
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

    # Select recommended training batch size based on measured AMP peak memory
    if batch_results.get("bs_8_amp", batch_results["bs_8_fp32"])["status"] == "ok":
        recommended_bs = 8
    else:
        recommended_bs = 4

    report = {
        "config_path": str(config_path),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "vocab_size_dynamic": len(vocab),
        "parameters": {
            **param_counts,
            "encoder_trainable_projection": enc_trainable,
            "decoder_trainable": dec_trainable,
        },
        "causal_and_cross_attention": causal_and_xattn,
        "step_verifications": batch_results,
        "decoding_smoke_test_untrained": {
            "note": "Untrained random decoder weights; verifies token IDs and termination only.",
            "greedy_batch_size": len(greedy_ids),
            "greedy_lengths": [len(s) for s in greedy_ids],
            "beam_width": beam_width,
            "beam_length": len(beam_ids),
        },
        "recommended_training_batch_size": recommended_bs,
    }

    output_path = Path(paths_cfg["outputs_dir"]) / "vit_transformer" / "phase7a_model_verification.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    """CLI entrypoint for Phase 7A ViT-Transformer verification."""
    parser = argparse.ArgumentParser(description="Verify ViT-B/16 + Transformer architecture.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/vit_transformer.yaml"),
    )
    args = parser.parse_args()
    report = verify_vit_model(args.config)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
