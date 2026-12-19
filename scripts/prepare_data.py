"""Execute the Phase 3 Flickr8k preprocessing pipeline and save artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from src.data.dataset import create_dataloaders
from src.data.preprocessing import (
    SPECIAL_TOKENS,
    Vocabulary,
    analyze_min_freq_thresholds,
    tokenize_caption,
)
from src.data.splits import build_official_splits, save_split_manifests
from src.utils.config import DEFAULT_CONFIG_PATH, load_config, resolve_device, set_seed


def _flatten_captions(manifest: list[dict[str, Any]]) -> list[str]:
    return [cap for entry in manifest for cap in entry["captions"]]


def run_preprocessing(config_path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Run splits, vocabulary construction, threshold analysis, and batch checks."""
    config = load_config(config_path)
    set_seed(int(config["project"]["seed"]))

    raw_dir = Path(config["paths"]["raw_data_dir"])
    processed_dir = Path(config["paths"]["processed_data_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build and save official train/val/test manifests.
    manifests, split_summary = build_official_splits(raw_dir)
    manifest_paths = save_split_manifests(manifests, processed_dir)

    train_captions = _flatten_captions(manifests["train"])
    val_captions = _flatten_captions(manifests["val"])
    test_captions = _flatten_captions(manifests["test"])

    # 2. Build vocabulary exclusively from training captions using configured min_freq.
    min_freq = int(config["data"]["min_word_freq"])
    max_caption_length = int(config["data"]["max_caption_length"])
    vocab = Vocabulary.build_from_captions(train_captions, min_freq=min_freq)
    vocab_path = vocab.save(processed_dir / "vocab.json")

    coverage = {
        "train": vocab.evaluate_coverage(train_captions),
        "val": vocab.evaluate_coverage(val_captions),
        "test": vocab.evaluate_coverage(test_captions),
    }

    # 3. Analyze min_freq thresholds (2, 3, 5) without changing default config.
    threshold_analysis = analyze_min_freq_thresholds(
        train_captions,
        val_captions,
        test_captions,
        thresholds=(2, 3, 5),
    )

    # 4. Capture representative caption preprocessing examples.
    sample_examples = []
    for entry in manifests["train"][:3]:
        raw_caption = entry["captions"][0]
        tokens = tokenize_caption(raw_caption)
        encoded = vocab.encode(raw_caption, max_length=max_caption_length, add_special_tokens=True)
        decoded = vocab.decode(encoded, skip_special_tokens=True)
        sample_examples.append(
            {
                "image_id": entry["image_id"],
                "original": raw_caption,
                "tokens": tokens,
                "encoded_ids": encoded,
                "decoded": decoded,
            }
        )

    # 5. Verify DataLoaders and CPU/GPU batch transfer.
    loaders = create_dataloaders(manifests, vocab, config)
    device = resolve_device(config["hardware"].get("device", "auto"))

    train_batch = next(iter(loaders["train"]))
    val_loss_batch = next(iter(loaders["val_loss"]))
    val_eval_batch = next(iter(loaders["val_eval"]))
    test_eval_batch = next(iter(loaders["test_eval"]))

    batch_verification: dict[str, Any] = {
        "device_tested": str(device),
        "pin_memory": bool(loaders["train"].pin_memory),
        "num_workers": int(loaders["train"].num_workers),
        "train_batch": {
            "images_shape": list(train_batch["images"].shape),
            "images_dtype": str(train_batch["images"].dtype),
            "caption_ids_shape": list(train_batch["caption_ids"].shape),
            "lengths_shape": list(train_batch["lengths"].shape),
            "padding_mask_shape": list(train_batch["padding_mask"].shape),
            "attention_mask_shape": list(train_batch["attention_mask"].shape),
            "images_finite": bool(torch.isfinite(train_batch["images"]).all().item()),
        },
        "val_loss_batch": {
            "images_shape": list(val_loss_batch["images"].shape),
            "caption_ids_shape": list(val_loss_batch["caption_ids"].shape),
        },
        "val_eval_batch": {
            "images_shape": list(val_eval_batch["images"].shape),
            "num_images": len(val_eval_batch["image_ids"]),
            "refs_per_image": [len(r) for r in val_eval_batch["reference_captions"]],
        },
        "test_eval_batch": {
            "images_shape": list(test_eval_batch["images"].shape),
            "num_images": len(test_eval_batch["image_ids"]),
            "refs_per_image": [len(r) for r in test_eval_batch["reference_captions"]],
        },
    }

    if device.type == "cuda":
        gpu_images = train_batch["images"].to(device, non_blocking=True)
        gpu_captions = train_batch["caption_ids"].to(device, non_blocking=True)
        gpu_mask = train_batch["padding_mask"].to(device, non_blocking=True)
        torch.cuda.synchronize()
        batch_verification["gpu_transfer"] = {
            "images_device": str(gpu_images.device),
            "captions_device": str(gpu_captions.device),
            "padding_mask_device": str(gpu_mask.device),
            "images_finite_on_gpu": bool(torch.isfinite(gpu_images).all().item()),
        }

    summary = {
        "config_path": str(config_path),
        "seed": int(config["project"]["seed"]),
        "artifacts": {
            "vocab_path": str(vocab_path),
            "manifests": {k: str(v) for k, v in manifest_paths.items()},
        },
        "split_summary": split_summary,
        "vocabulary": {
            "vocab_size": len(vocab),
            "min_word_freq": min_freq,
            "max_caption_length": max_caption_length,
            "special_tokens": SPECIAL_TOKENS,
            "coverage": coverage,
            "threshold_analysis": threshold_analysis,
        },
        "sample_captions": sample_examples,
        "batch_verification": batch_verification,
    }

    summary_path = processed_dir / "preprocessing_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    """CLI entrypoint for Phase 3 data preparation."""
    parser = argparse.ArgumentParser(description="Prepare Flickr8k splits, vocab, and metadata.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to YAML configuration file.",
    )
    args = parser.parse_args()

    summary = run_preprocessing(args.config)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
