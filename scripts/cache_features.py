"""CLI script to extract, cache, and verify ResNet50 features for train and val splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.data.feature_cache import (
    build_cache_fingerprint,
    extract_split_features,
    load_feature_cache,
    verify_cached_vs_online,
)
from src.data.splits import load_split_manifest
from src.models.cnn_encoder import CNNEncoder
from src.utils.config import load_config, resolve_device, set_seed


def run_feature_caching(
    config_path: Path | str = "configs/cnn_lstm.yaml",
    force: bool = False,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Cache frozen ResNet50 features for train and val splits only (never test)."""
    config = load_config(config_path)
    set_seed(int(config["project"]["seed"]))

    device = resolve_device(config["hardware"].get("device", "auto"))
    enc_cfg = config["encoder"]
    paths_cfg = config["paths"]
    cache_dir = Path(
        paths_cfg.get("feature_cache_dir", "data/processed/features/resnet50")
    )

    encoder = CNNEncoder(
        embed_dim=int(config["decoder"]["embed_dim"]),
        pretrained=bool(enc_cfg.get("pretrained", True)),
        freeze_backbone=True,
    ).to(device)
    encoder.eval()

    train_manifest = load_split_manifest(Path(paths_cfg["train_manifest"]))
    val_manifest = load_split_manifest(Path(paths_cfg["val_manifest"]))

    train_summary = extract_split_features(
        encoder=encoder,
        manifest=train_manifest,
        cache_dir=cache_dir,
        split_name="train",
        config=config,
        device=device,
        batch_size=batch_size,
        force=force,
    )
    val_summary = extract_split_features(
        encoder=encoder,
        manifest=val_manifest,
        cache_dir=cache_dir,
        split_name="val",
        config=config,
        device=device,
        batch_size=batch_size,
        force=force,
    )

    train_cache = load_feature_cache(
        cache_dir, "train", expected_fingerprint=build_cache_fingerprint(config, train_manifest)
    )
    val_cache = load_feature_cache(
        cache_dir, "val", expected_fingerprint=build_cache_fingerprint(config, val_manifest)
    )

    train_equiv = verify_cached_vs_online(
        encoder, train_manifest, train_cache, config, device, num_samples=16
    )
    val_equiv = verify_cached_vs_online(
        encoder, val_manifest, val_cache, config, device, num_samples=16
    )

    report = {
        "cache_dir": str(cache_dir),
        "device": str(device),
        "train": train_summary,
        "val": val_summary,
        "equivalence_checks": {
            "train": train_equiv,
            "val": val_equiv,
        },
    }

    report_path = Path(paths_cfg["outputs_dir"]) / "cnn_lstm" / "feature_cache_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    """CLI entrypoint for ResNet50 feature caching."""
    parser = argparse.ArgumentParser(
        description="Extract and verify cached ResNet50 features for train and val splits."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/cnn_lstm.yaml"),
        help="Path to model configuration YAML.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size used for feature extraction.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force recomputation even if valid caches already exist.",
    )
    args = parser.parse_args()

    report = run_feature_caching(args.config, force=args.force, batch_size=args.batch_size)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
