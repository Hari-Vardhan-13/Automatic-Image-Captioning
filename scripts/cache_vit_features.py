"""CLI script to cache raw ViT-B/16 patch tokens [196, 768] via disk-backed memmap."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from src.data.dataset import build_image_transforms
from src.data.feature_cache import (
    MemmapFeatureStore,
    build_cache_fingerprint,
    extract_memmap_features,
    verify_memmap_vs_online,
)
from src.data.preprocessing import START_ID, END_ID, Vocabulary
from src.data.splits import load_split_manifest
from src.models.vit_captioner import build_vit_captioner_from_config
from src.utils.config import load_config, resolve_device, set_seed


def run_vit_feature_caching(
    config_path: Path | str = "configs/vit_transformer.yaml",
    force: bool = False,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Extract and verify disk-backed ViT-B/16 patch features for train and val only."""
    config = load_config(config_path)
    set_seed(int(config["project"]["seed"]))

    device = resolve_device(config["hardware"].get("device", "auto"))
    paths_cfg = config["paths"]
    cache_dir = Path(paths_cfg.get("feature_cache_dir", "data/processed/features/vit_b16"))
    dtype_str = str(config["training"].get("feature_cache_dtype", "float16"))

    vocab = Vocabulary.load(Path(paths_cfg["vocab_path"]))
    captioner = build_vit_captioner_from_config(config, vocab_size=len(vocab)).to(device)
    captioner.eval()

    train_manifest = load_split_manifest(Path(paths_cfg["train_manifest"]))
    val_manifest = load_split_manifest(Path(paths_cfg["val_manifest"]))

    train_summary = extract_memmap_features(
        encoder=captioner.encoder,
        manifest=train_manifest,
        cache_dir=cache_dir,
        split_name="train",
        config=config,
        device=device,
        batch_size=batch_size,
        dtype_str=dtype_str,
        force=force,
    )
    val_summary = extract_memmap_features(
        encoder=captioner.encoder,
        manifest=val_manifest,
        cache_dir=cache_dir,
        split_name="val",
        config=config,
        device=device,
        batch_size=batch_size,
        dtype_str=dtype_str,
        force=force,
    )

    train_store = MemmapFeatureStore(cache_dir, "train")
    val_store = MemmapFeatureStore(cache_dir, "val")
    try:
        train_equiv = verify_memmap_vs_online(
            captioner.encoder, train_manifest, train_store, config, device, num_samples=8
        )
        val_equiv = verify_memmap_vs_online(
            captioner.encoder, val_manifest, val_store, config, device, num_samples=8
        )

        # Verify end-to-end model logit equivalence between online images and FP16 memmap features
        data_cfg = config["data"]
        tf = build_image_transforms(
            image_size=int(data_cfg["image_size"]),
            mean=data_cfg["normalization"]["mean"],
            std=data_cfg["normalization"]["std"],
            is_train=False,
            augment=False,
        )
        from PIL import Image

        sample_entry = val_manifest[0]
        with Image.open(sample_entry["image_path"]) as img:
            sample_img = tf(img.convert("RGB")).unsqueeze(0).to(device)
        sample_cached = val_store[sample_entry["image_id"]].unsqueeze(0).to(device)
        dummy_caps = torch.tensor([[START_ID, 4, 5, 6, END_ID]], dtype=torch.long, device=device)

        with torch.inference_mode():
            logits_online = captioner(sample_img, dummy_caps)
            logits_cached = captioner.forward_from_features(sample_cached, dummy_caps)
            logit_diff = float((logits_online - logits_cached).abs().max().item())
    finally:
        train_store.close()
        val_store.close()

    total_size_mb = round(train_summary["file_size_mb"] + val_summary["file_size_mb"], 2)
    report = {
        "cache_dir": str(cache_dir),
        "device": str(device),
        "dtype": dtype_str,
        "total_cache_size_mb": total_size_mb,
        "total_cache_size_gib": round(total_size_mb / 1024.0, 3),
        "train": train_summary,
        "val": val_summary,
        "equivalence_checks": {
            "train_features": train_equiv,
            "val_features": val_equiv,
            "model_logit_max_abs_diff": logit_diff,
            "model_logit_equiv_passed": logit_diff <= 1e-2,
        },
    }

    report_path = Path(paths_cfg["outputs_dir"]) / "vit_transformer" / "feature_cache_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    """CLI entrypoint for ViT-B/16 memmap feature caching."""
    parser = argparse.ArgumentParser(
        description="Cache raw ViT-B/16 [196, 768] patch features for train and val splits."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/vit_transformer.yaml"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    report = run_vit_feature_caching(args.config, force=args.force, batch_size=args.batch_size)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
