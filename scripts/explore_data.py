"""Incremental Exploratory Data Analysis (EDA) for the Flickr8k dataset.

Processes image headers incrementally (without loading all images into RAM),
computes image and caption statistics using Pandas, saves structured JSON
metrics, and exports six EDA visualizations under ``outputs/eda/``.
"""

from __future__ import annotations

import argparse
import json
import re
import textwrap
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

from src.data.download import (
    IMAGE_EXTENSIONS,
    parse_flickr8k_captions,
    resolve_flickr8k_paths,
    validate_flickr8k,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


WORD_PATTERN = re.compile(r"[A-Za-z0-9']+")


def tokenize_words(caption: str) -> list[str]:
    """Tokenize a caption into lowercase word tokens for EDA statistics."""
    return WORD_PATTERN.findall(caption.lower())


def collect_image_metadata(images_dir: Path) -> pd.DataFrame:
    """Inspect image dimensions, aspect ratios, and formats incrementally."""
    image_files = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    rows: list[dict[str, Any]] = []

    for img_path in tqdm(image_files, desc="Scanning image metadata", unit="img"):
        try:
            with Image.open(img_path) as img:
                width, height = img.size
                rows.append(
                    {
                        "image_id": img_path.name,
                        "extension": img_path.suffix.lower(),
                        "format": str(img.format),
                        "mode": str(img.mode),
                        "width": int(width),
                        "height": int(height),
                        "aspect_ratio": round(width / height, 4) if height > 0 else np.nan,
                        "file_size_kb": round(img_path.stat().st_size / 1024.0, 2),
                    }
                )
        except (UnidentifiedImageError, OSError):
            continue

    return pd.DataFrame(rows)


def collect_caption_metadata(captions_file: Path) -> tuple[pd.DataFrame, Counter[str]]:
    """Parse captions into a Pandas DataFrame and compute word frequencies."""
    records = parse_flickr8k_captions(captions_file)
    word_counts: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []

    for rec in records:
        tokens = tokenize_words(rec.caption)
        word_counts.update(tokens)
        rows.append(
            {
                "image_id": rec.image_id,
                "caption_idx": rec.caption_idx,
                "caption": rec.caption,
                "word_count": len(tokens),
                "char_count": len(rec.caption),
            }
        )

    return pd.DataFrame(rows), word_counts


def save_sample_grid(
    images_dir: Path,
    captions_df: pd.DataFrame,
    output_path: Path,
    num_samples: int = 6,
    seed: int = 42,
) -> None:
    """Save a 2x3 sample image grid annotated with ground-truth captions."""
    grouped: dict[str, list[str]] = defaultdict(list)
    for row in captions_df.itertuples(index=False):
        grouped[row.image_id].append(row.caption)

    valid_ids = sorted(
        img_id for img_id in grouped.keys() if (images_dir / img_id).is_file()
    )
    rng = np.random.default_rng(seed)
    chosen_ids = rng.choice(valid_ids, size=min(num_samples, len(valid_ids)), replace=False)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for ax, img_id in zip(axes.flat, chosen_ids):
        with Image.open(images_dir / img_id) as img:
            ax.imshow(img.convert("RGB"))
        sample_caps = grouped[img_id][:2]
        wrapped = "\n".join(textwrap.fill(f"- {c}", width=44) for c in sample_caps)
        ax.set_title(f"{img_id}\n{wrapped}", fontsize=8.5, loc="left")
        ax.axis("off")

    for ax in axes.flat[len(chosen_ids) :]:
        ax.axis("off")

    fig.suptitle("Flickr8k Sample Images & Ground-Truth Captions", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_caption_length_plot(captions_df: pd.DataFrame, output_path: Path) -> None:
    """Save histogram of caption lengths (in words)."""
    lengths = captions_df["word_count"]
    mean_len = float(lengths.mean())
    median_len = float(lengths.median())

    fig, ax = plt.subplots(figsize=(9, 5))
    bins = range(int(lengths.min()), int(lengths.max()) + 2)
    ax.hist(lengths, bins=bins, color="#3b82f6", edgecolor="white", alpha=0.85)
    ax.axvline(mean_len, color="#ef4444", linestyle="--", linewidth=1.8, label=f"Mean: {mean_len:.2f}")
    ax.axvline(
        median_len, color="#10b981", linestyle="-.", linewidth=1.8, label=f"Median: {median_len:.1f}"
    )
    ax.set_title("Caption Length Distribution (Word Count)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Words per Caption")
    ax.set_ylabel("Number of Captions")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_top_words_plot(word_counts: Counter[str], output_path: Path, top_n: int = 20) -> None:
    """Save horizontal bar chart of the top N most frequent words."""
    top_items = word_counts.most_common(top_n)
    words = [item[0] for item in reversed(top_items)]
    counts = [item[1] for item in reversed(top_items)]

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(words, counts, color="#6366f1", alpha=0.9)
    for bar, count in zip(bars, counts):
        ax.text(
            count + max(counts) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{count:,}",
            va="center",
            fontsize=8.5,
        )
    ax.set_title(f"Top {top_n} Most Frequent Caption Words", fontsize=13, fontweight="bold")
    ax.set_xlabel("Frequency")
    ax.set_xlim(0, max(counts) * 1.14)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_dimensions_plot(images_df: pd.DataFrame, output_path: Path) -> None:
    """Save side-by-side histograms for image width and height."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].hist(images_df["width"], bins=30, color="#0ea5e9", edgecolor="white", alpha=0.85)
    axes[0].set_title("Image Width Distribution")
    axes[0].set_xlabel("Width (px)")
    axes[0].set_ylabel("Number of Images")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].hist(images_df["height"], bins=30, color="#14b8a6", edgecolor="white", alpha=0.85)
    axes[1].set_title("Image Height Distribution")
    axes[1].set_xlabel("Height (px)")
    axes[1].set_ylabel("Number of Images")
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("Flickr8k Image Dimension Distributions", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_aspect_ratio_plot(images_df: pd.DataFrame, output_path: Path) -> None:
    """Save histogram of image aspect ratios (width / height)."""
    ratios = images_df["aspect_ratio"].dropna()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(ratios, bins=35, color="#f59e0b", edgecolor="white", alpha=0.85)
    ax.axvline(1.0, color="#ef4444", linestyle="--", linewidth=1.6, label="Square (1.0)")
    ax.axvline(
        float(ratios.median()),
        color="#1d4ed8",
        linestyle="-.",
        linewidth=1.6,
        label=f"Median ({ratios.median():.2f})",
    )
    ax.set_title("Image Aspect Ratio Distribution (Width / Height)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Aspect Ratio")
    ax.set_ylabel("Number of Images")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_captions_per_image_plot(captions_df: pd.DataFrame, output_path: Path) -> None:
    """Save bar chart of captions-per-image counts."""
    counts_per_img = captions_df.groupby("image_id")["caption"].count().value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar([str(k) for k in counts_per_img.index], counts_per_img.values, color="#8b5cf6")
    for bar, val in zip(bars, counts_per_img.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(counts_per_img.values) * 0.015,
            f"{val:,}",
            ha="center",
            fontsize=9.5,
        )
    ax.set_title("Captions per Image Distribution", fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Captions")
    ax.set_ylabel("Number of Images")
    ax.set_ylim(0, max(counts_per_img.values) * 1.12)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def build_eda_summary(
    raw_dir: Path,
    images_df: pd.DataFrame,
    captions_df: pd.DataFrame,
    word_counts: Counter[str],
    validation_report: dict[str, Any],
) -> dict[str, Any]:
    """Assemble structured EDA metrics dictionary for JSON export."""
    word_lengths = captions_df["word_count"]
    char_lengths = captions_df["char_count"]
    captions_per_img = captions_df.groupby("image_id")["caption"].count()

    aspect_ratios = images_df["aspect_ratio"]
    orientation = {
        "landscape_w_gt_h": int((images_df["width"] > images_df["height"]).sum()),
        "portrait_h_gt_w": int((images_df["height"] > images_df["width"]).sum()),
        "square_w_eq_h": int((images_df["width"] == images_df["height"]).sum()),
    }

    return {
        "dataset": "Flickr8k",
        "raw_dir": str(raw_dir),
        "validation": validation_report,
        "image_statistics": {
            "count": int(len(images_df)),
            "formats": {str(k): int(v) for k, v in images_df["format"].value_counts().items()},
            "color_modes": {str(k): int(v) for k, v in images_df["mode"].value_counts().items()},
            "width_px": {
                "min": int(images_df["width"].min()),
                "max": int(images_df["width"].max()),
                "mean": round(float(images_df["width"].mean()), 2),
                "median": round(float(images_df["width"].median()), 2),
                "std": round(float(images_df["width"].std()), 2),
            },
            "height_px": {
                "min": int(images_df["height"].min()),
                "max": int(images_df["height"].max()),
                "mean": round(float(images_df["height"].mean()), 2),
                "median": round(float(images_df["height"].median()), 2),
                "std": round(float(images_df["height"].std()), 2),
            },
            "aspect_ratio": {
                "min": round(float(aspect_ratios.min()), 4),
                "max": round(float(aspect_ratios.max()), 4),
                "mean": round(float(aspect_ratios.mean()), 4),
                "median": round(float(aspect_ratios.median()), 4),
                "std": round(float(aspect_ratios.std()), 4),
            },
            "orientation": orientation,
            "top_5_resolutions": {
                f"{w}x{h}": int(cnt)
                for (w, h), cnt in images_df.groupby(["width", "height"])
                .size()
                .sort_values(ascending=False)
                .head(5)
                .items()
            },
        },
        "caption_statistics": {
            "total_captions": int(len(captions_df)),
            "unique_images_with_captions": int(captions_df["image_id"].nunique()),
            "captions_per_image_distribution": {
                str(k): int(v) for k, v in captions_per_img.value_counts().sort_index().items()
            },
            "word_length": {
                "min": int(word_lengths.min()),
                "max": int(word_lengths.max()),
                "mean": round(float(word_lengths.mean()), 2),
                "median": round(float(word_lengths.median()), 2),
                "std": round(float(word_lengths.std()), 2),
                "p90": round(float(np.percentile(word_lengths, 90)), 2),
                "p95": round(float(np.percentile(word_lengths, 95)), 2),
                "p99": round(float(np.percentile(word_lengths, 99)), 2),
            },
            "char_length": {
                "min": int(char_lengths.min()),
                "max": int(char_lengths.max()),
                "mean": round(float(char_lengths.mean()), 2),
                "median": round(float(char_lengths.median()), 2),
            },
        },
        "vocabulary_statistics": {
            "total_word_tokens": int(sum(word_counts.values())),
            "unique_words": int(len(word_counts)),
            "words_with_freq_ge_2": int(sum(1 for c in word_counts.values() if c >= 2)),
            "words_with_freq_ge_3": int(sum(1 for c in word_counts.values() if c >= 3)),
            "words_with_freq_ge_5": int(sum(1 for c in word_counts.values() if c >= 5)),
            "top_20_words": [
                {"word": word, "count": int(count)} for word, count in word_counts.most_common(20)
            ],
        },
    }


def run_eda(raw_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Execute full validation, incremental EDA, plotting, and JSON export."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = resolve_flickr8k_paths(raw_dir)

    validation_report = validate_flickr8k(raw_dir, verify_images=True)
    images_df = collect_image_metadata(paths.images_dir)
    captions_df, word_counts = collect_caption_metadata(paths.captions_file)

    save_sample_grid(paths.images_dir, captions_df, output_dir / "sample_grid.png")
    save_caption_length_plot(captions_df, output_dir / "caption_length_distribution.png")
    save_top_words_plot(word_counts, output_dir / "top_20_words.png")
    save_dimensions_plot(images_df, output_dir / "image_dimensions_distribution.png")
    save_aspect_ratio_plot(images_df, output_dir / "image_aspect_ratio_distribution.png")
    save_captions_per_image_plot(captions_df, output_dir / "captions_per_image_distribution.png")

    summary = build_eda_summary(raw_dir, images_df, captions_df, word_counts, validation_report)
    summary_path = output_dir / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    """CLI entrypoint for Phase 2 EDA."""
    parser = argparse.ArgumentParser(description="Run incremental EDA on Flickr8k dataset.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw/flickr8k"),
        help="Path to raw Flickr8k directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/eda"),
        help="Directory where EDA charts and JSON summary are saved.",
    )
    args = parser.parse_args()

    summary = run_eda(args.raw_dir, args.output_dir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
