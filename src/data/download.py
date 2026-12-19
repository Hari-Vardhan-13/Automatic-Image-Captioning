"""Flickr8k dataset acquisition, extraction, and integrity validation."""

from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import requests
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm


FLICKR8K_URLS = {
    "Flickr8k_Dataset.zip": (
        "https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_Dataset.zip"
    ),
    "Flickr8k_text.zip": (
        "https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip"
    ),
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

SPLIT_FILENAMES = {
    "train": "Flickr_8k.trainImages.txt",
    "val": "Flickr_8k.devImages.txt",
    "test": "Flickr_8k.testImages.txt",
}


@dataclass(frozen=True)
class CaptionRecord:
    """Single image-caption entry parsed from the Flickr8k annotation file."""

    image_id: str
    caption_idx: int
    caption: str


@dataclass
class DatasetPaths:
    """Resolved paths inside the extracted Flickr8k directory."""

    root_dir: Path
    images_dir: Path
    captions_file: Path
    split_files: dict[str, Path]


def download_file(url: str, dest_path: Path, chunk_size: int = 1024 * 1024) -> Path:
    """Stream a file from ``url`` to ``dest_path`` with a progress bar."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total_bytes = int(response.headers.get("content-length", 0))
        with (
            temp_path.open("wb") as file_handle,
            tqdm(
                total=total_bytes if total_bytes > 0 else None,
                unit="B",
                unit_scale=True,
                desc=dest_path.name,
            ) as progress,
        ):
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    file_handle.write(chunk)
                    progress.update(len(chunk))

    temp_path.replace(dest_path)
    return dest_path


def extract_zip(zip_path: Path, extract_dir: Path) -> None:
    """Extract ``zip_path`` into ``extract_dir``, skipping macOS metadata."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [
            member
            for member in zf.infolist()
            if not member.filename.startswith("__MACOSX/")
            and not Path(member.filename).name.startswith("._")
        ]
        for member in tqdm(members, desc=f"Extracting {zip_path.name}", unit="file"):
            zf.extract(member, extract_dir)


def download_flickr8k(raw_dir: Path, force: bool = False) -> Path:
    """Download and extract Flickr8k archives into ``raw_dir``.

    Preserves downloaded `.zip` archives and extracted source files.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    for archive_name, url in FLICKR8K_URLS.items():
        archive_path = raw_dir / archive_name
        if force or not archive_path.exists():
            download_file(url, archive_path)

    # Extract only when expected artifacts are not already present or force=True.
    has_images = any(
        (raw_dir / candidate).is_dir()
        for candidate in ("Flicker8k_Dataset", "Flickr8k_Dataset", "Images")
    )
    has_captions = (raw_dir / "Flickr8k.token.txt").exists()

    if force or not has_images:
        extract_zip(raw_dir / "Flickr8k_Dataset.zip", raw_dir)
    if force or not has_captions:
        extract_zip(raw_dir / "Flickr8k_text.zip", raw_dir)

    return raw_dir


def resolve_flickr8k_paths(raw_dir: Path) -> DatasetPaths:
    """Locate the image folder, captions file, and official split files."""
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {raw_dir}")

    images_dir: Path | None = None
    for candidate in ("Flicker8k_Dataset", "Flickr8k_Dataset", "Images", "images"):
        candidate_path = raw_dir / candidate
        if candidate_path.is_dir():
            images_dir = candidate_path
            break
    if images_dir is None:
        raise FileNotFoundError(f"Could not find extracted Flickr8k images directory under {raw_dir}")

    captions_file: Path | None = None
    for candidate in ("Flickr8k.token.txt", "captions.txt"):
        candidate_path = raw_dir / candidate
        if candidate_path.is_file():
            captions_file = candidate_path
            break
    if captions_file is None:
        raise FileNotFoundError(f"Could not find Flickr8k captions file under {raw_dir}")

    split_files: dict[str, Path] = {}
    for split_name, filename in SPLIT_FILENAMES.items():
        split_path = raw_dir / filename
        if split_path.is_file():
            split_files[split_name] = split_path

    return DatasetPaths(
        root_dir=raw_dir,
        images_dir=images_dir,
        captions_file=captions_file,
        split_files=split_files,
    )


def parse_flickr8k_captions(captions_file: Path) -> list[CaptionRecord]:
    """Parse ``Flickr8k.token.txt`` (tab-separated ``image#idx\\tcaption``) or CSV."""
    records: list[CaptionRecord] = []
    with Path(captions_file).open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                continue

            if "\t" in line:
                key, caption = line.split("\t", 1)
                if "#" in key:
                    image_id, idx_str = key.rsplit("#", 1)
                    caption_idx = int(idx_str)
                else:
                    image_id, caption_idx = key, 0
            elif "," in line and line_num == 1 and line.lower().startswith("image,caption"):
                continue
            elif "," in line:
                image_id, caption = line.split(",", 1)
                caption_idx = 0
            else:
                raise ValueError(f"Unrecognized caption line format at line {line_num}: {line!r}")

            records.append(
                CaptionRecord(
                    image_id=image_id.strip(),
                    caption_idx=caption_idx,
                    caption=caption.strip(),
                )
            )
    return records


def load_split_ids(split_file: Path) -> list[str]:
    """Load non-empty image filenames from an official Flickr8k split file."""
    with Path(split_file).open("r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def validate_flickr8k(raw_dir: Path, verify_images: bool = True) -> dict[str, Any]:
    """Run integrity checks on the Flickr8k dataset and return observed metrics."""
    paths = resolve_flickr8k_paths(raw_dir)
    records = parse_flickr8k_captions(paths.captions_file)

    all_files = [p for p in paths.images_dir.iterdir() if p.is_file()]
    image_files = [p for p in all_files if p.suffix.lower() in IMAGE_EXTENSIONS]
    non_image_files = [p.name for p in all_files if p.suffix.lower() not in IMAGE_EXTENSIONS]

    disk_image_names = {p.name for p in image_files}
    ext_counts = Counter(p.suffix.lower() for p in image_files)

    captions_by_image: dict[str, list[str]] = defaultdict(list)
    empty_captions: list[dict[str, Any]] = []
    pair_counts: Counter[tuple[str, str]] = Counter()
    text_counts: Counter[str] = Counter()

    for rec in records:
        captions_by_image[rec.image_id].append(rec.caption)
        if not rec.caption:
            empty_captions.append({"image_id": rec.image_id, "caption_idx": rec.caption_idx})
        pair_counts[(rec.image_id, rec.caption.lower())] += 1
        text_counts[rec.caption.lower()] += 1

    caption_image_ids = set(captions_by_image.keys())
    missing_images = sorted(caption_image_ids - disk_image_names)
    unreferenced_images = sorted(disk_image_names - caption_image_ids)

    corrupted_images: list[dict[str, str]] = []
    pil_formats: Counter[str] = Counter()
    if verify_images:
        for img_path in tqdm(image_files, desc="Verifying images", unit="img"):
            try:
                with Image.open(img_path) as img:
                    pil_formats[str(img.format)] += 1
                    img.verify()
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                corrupted_images.append({"file": img_path.name, "error": str(exc)})

    captions_per_img_dist = Counter(len(caps) for caps in captions_by_image.values())
    duplicate_image_caption_pairs = [
        {"image_id": img_id, "caption": cap, "count": cnt}
        for (img_id, cap), cnt in pair_counts.items()
        if cnt > 1
    ]
    repeated_caption_texts = sum(1 for cnt in text_counts.values() if cnt > 1)

    split_summary: dict[str, Any] = {}
    split_sets: dict[str, set[str]] = {}
    for split_name, split_path in paths.split_files.items():
        ids = load_split_ids(split_path)
        id_set = set(ids)
        split_sets[split_name] = id_set
        split_summary[split_name] = {
            "file": split_path.name,
            "total_entries": len(ids),
            "unique_images": len(id_set),
            "missing_on_disk": sorted(id_set - disk_image_names),
            "missing_in_captions": sorted(id_set - caption_image_ids),
        }

    split_overlaps: dict[str, int] = {}
    split_names = list(split_sets.keys())
    for i, left in enumerate(split_names):
        for right in split_names[i + 1 :]:
            split_overlaps[f"{left}_vs_{right}"] = len(split_sets[left] & split_sets[right])

    directory_entries = sorted(p.name for p in paths.root_dir.iterdir())

    return {
        "paths": {
            "root_dir": str(paths.root_dir),
            "images_dir": str(paths.images_dir),
            "captions_file": str(paths.captions_file),
            "root_entries": directory_entries,
        },
        "images": {
            "total_image_files_on_disk": len(image_files),
            "non_image_files_in_images_dir": non_image_files,
            "extension_counts": dict(ext_counts),
            "pil_format_counts": dict(pil_formats),
            "corrupted_image_count": len(corrupted_images),
            "corrupted_images": corrupted_images,
        },
        "captions": {
            "total_caption_records": len(records),
            "unique_image_ids_in_captions": len(caption_image_ids),
            "captions_per_image_distribution": {
                str(k): v for k, v in sorted(captions_per_img_dist.items())
            },
            "empty_caption_count": len(empty_captions),
            "empty_captions": empty_captions,
            "duplicate_image_caption_pair_count": len(duplicate_image_caption_pairs),
            "duplicate_image_caption_pairs": duplicate_image_caption_pairs,
            "unique_caption_texts_repeated_across_dataset": repeated_caption_texts,
        },
        "cross_reference": {
            "missing_referenced_images_count": len(missing_images),
            "missing_referenced_images": missing_images,
            "unreferenced_images_on_disk_count": len(unreferenced_images),
            "unreferenced_images_on_disk": unreferenced_images,
        },
        "official_splits": {
            "available": len(paths.split_files) == 3,
            "splits": split_summary,
            "image_overlaps": split_overlaps,
        },
    }


def main() -> int:
    """CLI entrypoint to download and validate Flickr8k."""
    parser = argparse.ArgumentParser(description="Download and validate the Flickr8k dataset.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw/flickr8k"),
        help="Target directory for raw Flickr8k files.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip downloading and validate an already-extracted dataset.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download and re-extraction of archives.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save validation results as JSON.",
    )
    args = parser.parse_args()

    if not args.skip_download:
        download_flickr8k(args.raw_dir, force=args.force)

    report = validate_flickr8k(args.raw_dir, verify_images=True)
    print(json.dumps(report, indent=2))

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
