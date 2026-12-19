"""Official Flickr8k split construction, verification, and manifest export."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.data.download import (
    IMAGE_EXTENSIONS,
    load_split_ids,
    parse_flickr8k_captions,
    resolve_flickr8k_paths,
)


SPLIT_ORDER = ("train", "val", "test")


def build_official_splits(raw_dir: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Build train/val/test manifests strictly from official Flickr8k split files.

    Excludes images outside the official benchmark splits and filters out any
    invalid or missing image references (e.g., ``2258277193_586949ec62.jpg.1``),
    while preserving all five official reference captions per valid image.
    """
    paths = resolve_flickr8k_paths(raw_dir)
    if set(paths.split_files.keys()) != set(SPLIT_ORDER):
        missing = sorted(set(SPLIT_ORDER) - set(paths.split_files.keys()))
        raise FileNotFoundError(f"Missing official Flickr8k split files: {missing}")

    disk_images = {
        p.name
        for p in paths.images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }

    all_records = parse_flickr8k_captions(paths.captions_file)
    captions_by_image: dict[str, list[tuple[int, str]]] = defaultdict(list)
    excluded_caption_records = 0
    invalid_image_ids: set[str] = set()

    for rec in all_records:
        if rec.image_id not in disk_images:
            invalid_image_ids.add(rec.image_id)
            excluded_caption_records += 1
            continue
        if rec.caption.strip():
            captions_by_image[rec.image_id].append((rec.caption_idx, rec.caption.strip()))

    split_image_sets: dict[str, list[str]] = {}
    manifests: dict[str, list[dict[str, Any]]] = {}
    split_stats: dict[str, Any] = {}

    for split_name in SPLIT_ORDER:
        raw_ids = load_split_ids(paths.split_files[split_name])
        # Deduplicate while preserving file order and verify image + captions exist.
        seen: set[str] = set()
        valid_ids: list[str] = []
        skipped_ids: list[str] = []

        for img_id in raw_ids:
            if img_id in seen:
                continue
            seen.add(img_id)
            if img_id in disk_images and img_id in captions_by_image:
                valid_ids.append(img_id)
            else:
                skipped_ids.append(img_id)

        split_image_sets[split_name] = valid_ids
        entries: list[dict[str, Any]] = []
        caption_count = 0

        for img_id in valid_ids:
            ordered_caps = [
                cap for _, cap in sorted(captions_by_image[img_id], key=lambda pair: pair[0])
            ]
            caption_count += len(ordered_caps)
            entries.append(
                {
                    "image_id": img_id,
                    "image_path": str((paths.images_dir / img_id).as_posix()),
                    "captions": ordered_caps,
                }
            )

        manifests[split_name] = entries
        split_stats[split_name] = {
            "images": len(entries),
            "captions": caption_count,
            "skipped_ids": skipped_ids,
        }

    # Verify zero image-level overlap across splits.
    train_set = set(split_image_sets["train"])
    val_set = set(split_image_sets["val"])
    test_set = set(split_image_sets["test"])
    overlaps = {
        "train_vs_val": len(train_set & val_set),
        "train_vs_test": len(train_set & test_set),
        "val_vs_test": len(val_set & test_set),
    }
    if any(count > 0 for count in overlaps.values()):
        raise ValueError(f"Image leakage detected across splits: {overlaps}")

    official_union = train_set | val_set | test_set
    excluded_disk_images = sorted(disk_images - official_union)

    summary = {
        "splits": split_stats,
        "overlaps": overlaps,
        "total_official_images": len(official_union),
        "total_official_captions": sum(s["captions"] for s in split_stats.values()),
        "excluded_invalid_caption_image_ids": sorted(invalid_image_ids),
        "excluded_invalid_caption_records": excluded_caption_records,
        "excluded_non_split_disk_images_count": len(excluded_disk_images),
    }
    return manifests, summary


def save_split_manifests(
    manifests: dict[str, list[dict[str, Any]]],
    processed_dir: Path,
) -> dict[str, Path]:
    """Persist train/val/test split manifests as JSON files."""
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: dict[str, Path] = {}

    for split_name, entries in manifests.items():
        out_path = processed_dir / f"{split_name}_manifest.json"
        out_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
        saved_paths[split_name] = out_path

    return saved_paths


def load_split_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    """Load a saved split manifest JSON file."""
    with Path(manifest_path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"Expected list in split manifest: {manifest_path}")
    return data
