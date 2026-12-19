"""Unit and integration tests for Flickr8k dataset validation and EDA utilities."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from scripts.explore_data import tokenize_words
from src.data.download import (
    parse_flickr8k_captions,
    resolve_flickr8k_paths,
    validate_flickr8k,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FLICKR8K_DIR = PROJECT_ROOT / "data" / "raw" / "flickr8k"


def _create_mini_dataset(base_dir: Path) -> Path:
    """Create a small local fixture directory for unit testing validation logic."""
    images_dir = base_dir / "Flicker8k_Dataset"
    images_dir.mkdir(parents=True, exist_ok=True)

    # Valid JPEG image
    Image.new("RGB", (64, 48), color=(120, 80, 40)).save(images_dir / "img1.jpg")
    # Corrupted image file
    (images_dir / "corrupt.jpg").write_bytes(b"not-a-valid-jpeg")

    captions_file = base_dir / "Flickr8k.token.txt"
    captions_file.write_text(
        "\n".join(
            [
                "img1.jpg#0\tA brown dog runs on grass.",
                "img1.jpg#1\tA brown dog runs on grass.",
                "img1.jpg#2\t   ",
                "missing.jpg#0\tA cat sits on a mat.",
            ]
        ),
        encoding="utf-8",
    )

    (base_dir / "Flickr_8k.trainImages.txt").write_text("img1.jpg\n", encoding="utf-8")
    (base_dir / "Flickr_8k.devImages.txt").write_text("img1.jpg\n", encoding="utf-8")
    (base_dir / "Flickr_8k.testImages.txt").write_text("missing.jpg\n", encoding="utf-8")
    return base_dir


def test_parse_flickr8k_captions_and_validation_catches_anomalies(tmp_path: Path) -> None:
    """Verify validation detects corrupted, missing, empty, duplicate, and overlapping records."""
    dataset_dir = _create_mini_dataset(tmp_path)
    records = parse_flickr8k_captions(dataset_dir / "Flickr8k.token.txt")
    assert len(records) == 4
    assert records[0].image_id == "img1.jpg"
    assert records[0].caption_idx == 0

    report = validate_flickr8k(dataset_dir, verify_images=True)
    assert report["images"]["total_image_files_on_disk"] == 2
    assert report["images"]["corrupted_image_count"] == 1
    assert report["captions"]["empty_caption_count"] == 1
    assert report["captions"]["duplicate_image_caption_pair_count"] == 1
    assert report["cross_reference"]["missing_referenced_images"] == ["missing.jpg"]
    assert report["cross_reference"]["unreferenced_images_on_disk"] == ["corrupt.jpg"]
    assert report["official_splits"]["available"] is True
    assert report["official_splits"]["image_overlaps"]["train_vs_val"] == 1


def test_tokenize_words() -> None:
    """Ensure EDA word tokenizer normalizes case and strips punctuation."""
    tokens = tokenize_words("A dog's ball, rolling fast!")
    assert tokens == ["a", "dog's", "ball", "rolling", "fast"]


@pytest.mark.skipif(
    not FLICKR8K_DIR.exists() or not (FLICKR8K_DIR / "Flickr8k.token.txt").exists(),
    reason="Flickr8k raw dataset not yet downloaded in data/raw/flickr8k",
)
def test_flickr8k_dataset_integrity() -> None:
    """Validate the acquired Flickr8k dataset on disk without corruption or split leakage."""
    paths = resolve_flickr8k_paths(FLICKR8K_DIR)
    assert paths.images_dir.is_dir()
    assert paths.captions_file.is_file()

    report = validate_flickr8k(FLICKR8K_DIR, verify_images=False)
    assert report["images"]["total_image_files_on_disk"] > 8000
    assert report["captions"]["total_caption_records"] > 40000
    assert report["captions"]["empty_caption_count"] == 0
    assert report["official_splits"]["available"] is True
    assert all(v == 0 for v in report["official_splits"]["image_overlaps"].values())
