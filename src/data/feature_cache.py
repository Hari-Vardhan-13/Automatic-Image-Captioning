"""Frozen CNN feature caching, validation, equivalence check, and cached Datasets."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.data.dataset import (
    ImageEvalDataset,
    build_image_transforms,
    collate_caption_fields,
    image_eval_collate_fn,
)
from src.data.preprocessing import Vocabulary
from src.models.cnn_encoder import CNNEncoder
from src.models.vit_encoder import ViTEncoder


ALLOWED_CACHE_SPLITS = ("train", "val")


def compute_manifest_fingerprint(manifest: Sequence[dict[str, Any]]) -> str:
    """Compute a deterministic SHA-256 fingerprint over split image IDs and paths."""
    hasher = hashlib.sha256()
    for entry in manifest:
        hasher.update(f"{entry['image_id']}|{entry['image_path']}\n".encode("utf-8"))
    return hasher.hexdigest()


def build_cache_fingerprint(
    config: dict[str, Any],
    manifest: Sequence[dict[str, Any]],
    dtype_str: str = "float32",
) -> dict[str, Any]:
    """Construct expected metadata fingerprint for cache compatibility checks."""
    enc_cfg = config["encoder"]
    data_cfg = config["data"]
    fp: dict[str, Any] = {
        "backbone": str(enc_cfg["backbone"]),
        "weights": str(enc_cfg.get("weights", "ImageNet")),
        "feature_dim": int(enc_cfg["feature_dim"]),
        "image_size": int(data_cfg["image_size"]),
        "normalization": {
            "mean": [float(x) for x in data_cfg["normalization"]["mean"]],
            "std": [float(x) for x in data_cfg["normalization"]["std"]],
        },
        "train_augmentation": False,
        "num_images": len(manifest),
        "manifest_sha256": compute_manifest_fingerprint(manifest),
    }
    if "num_patch_tokens" in enc_cfg:
        fp["num_patch_tokens"] = int(enc_cfg["num_patch_tokens"])
        fp["dtype"] = str(dtype_str)
    return fp


def _cache_paths(cache_dir: Path, split_name: str) -> tuple[Path, Path, Path]:
    cache_dir = Path(cache_dir)
    features_path = cache_dir / f"{split_name}_features.pt"
    meta_path = cache_dir / f"{split_name}_meta.json"
    partial_dir = cache_dir / f".partial_{split_name}"
    return features_path, meta_path, partial_dir


def _atomic_torch_save(payload: Any, dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(dest_path)


def _atomic_json_save(payload: Any, dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(dest_path)


def validate_feature_cache(
    cache_dir: Path,
    split_name: str,
    expected_fingerprint: dict[str, Any],
) -> tuple[bool, str]:
    """Check whether a saved feature cache exists and matches the expected config."""
    if split_name not in ALLOWED_CACHE_SPLITS:
        return False, f"Split '{split_name}' is not allowed for caching (allowed: {ALLOWED_CACHE_SPLITS})."

    features_path, meta_path, _ = _cache_paths(cache_dir, split_name)
    if not features_path.is_file() or not meta_path.is_file():
        return False, "Cache files missing."

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        return False, f"Failed to read metadata: {exc}"

    stored_fp = meta.get("fingerprint")
    if stored_fp != expected_fingerprint:
        return False, "Cache fingerprint mismatch (config, weights, or manifest changed)."

    try:
        payload = torch.load(features_path, map_location="cpu", weights_only=True)
        features = payload["features"]
        image_ids = payload["image_ids"]
    except Exception as exc:  # pragma: no cover - defensive file check
        return False, f"Corrupted feature payload: {exc}"

    expected_shape = (expected_fingerprint["num_images"], expected_fingerprint["feature_dim"])
    if tuple(features.shape) != expected_shape:
        return False, f"Shape mismatch: expected {expected_shape}, got {tuple(features.shape)}."
    if len(image_ids) != expected_fingerprint["num_images"]:
        return False, "Image ID count mismatch."
    if not torch.isfinite(features).all():
        return False, "Feature tensor contains NaN or Inf values."

    return True, "Valid cache."


def extract_split_features(
    encoder: CNNEncoder,
    manifest: Sequence[dict[str, Any]],
    cache_dir: Path,
    split_name: str,
    config: dict[str, Any],
    device: torch.device,
    batch_size: int = 32,
    chunk_batches: int = 16,
    force: bool = False,
) -> dict[str, Any]:
    """Extract raw 2048-D ResNet50 features with incremental chunk recovery."""
    if split_name not in ALLOWED_CACHE_SPLITS:
        raise ValueError(
            f"Refusing to cache '{split_name}' split; only {ALLOWED_CACHE_SPLITS} are permitted."
        )

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    expected_fp = build_cache_fingerprint(config, manifest)
    features_path, meta_path, partial_dir = _cache_paths(cache_dir, split_name)

    if not force:
        valid, reason = validate_feature_cache(cache_dir, split_name, expected_fp)
        if valid:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            return {
                "split": split_name,
                "status": "reused",
                "reason": reason,
                "features_path": str(features_path),
                "meta_path": str(meta_path),
                "num_images": expected_fp["num_images"],
                "feature_dim": expected_fp["feature_dim"],
                "file_size_mb": round(features_path.stat().st_size / (1024**2), 2),
                "duration_sec": 0.0,
                "extraction_metadata": meta,
            }

    if force and partial_dir.exists():
        shutil.rmtree(partial_dir)

    # Check partial directory fingerprint before resuming interrupted chunks.
    partial_fp_file = partial_dir / "fingerprint.json"
    if partial_dir.exists() and partial_fp_file.is_file():
        stored_partial_fp = json.loads(partial_fp_file.read_text(encoding="utf-8"))
        if stored_partial_fp != expected_fp:
            shutil.rmtree(partial_dir)

    partial_dir.mkdir(parents=True, exist_ok=True)
    if not partial_fp_file.is_file():
        _atomic_json_save(expected_fp, partial_fp_file)

    data_cfg = config["data"]
    eval_transform = build_image_transforms(
        image_size=int(data_cfg["image_size"]),
        mean=data_cfg["normalization"]["mean"],
        std=data_cfg["normalization"]["std"],
        is_train=False,
        augment=False,
    )
    dataset = ImageEvalDataset(manifest, transform=eval_transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(config["hardware"].get("num_workers", 0)),
        pin_memory=(device.type == "cuda"),
        collate_fn=image_eval_collate_fn,
    )

    was_training = encoder.training
    encoder.eval()
    start_time = time.perf_counter()

    chunk_idx = 0
    chunk_ids: list[str] = []
    chunk_tensors: list[torch.Tensor] = []
    all_ids: list[str] = []
    all_tensors: list[torch.Tensor] = []
    resumed_chunks = 0

    try:
        with torch.inference_mode():
            total_batches = len(loader)
            for batch_idx, batch in enumerate(
                tqdm(loader, desc=f"Caching {split_name} features", unit="batch")
            ):
                current_chunk_file = partial_dir / f"chunk_{chunk_idx:04d}.pt"
                is_chunk_end = ((batch_idx + 1) % chunk_batches == 0) or (
                    batch_idx + 1 == total_batches
                )

                # If this chunk file already exists on disk from a prior run, skip compute at chunk boundary.
                if current_chunk_file.is_file():
                    if is_chunk_end:
                        loaded_chunk = torch.load(
                            current_chunk_file, map_location="cpu", weights_only=True
                        )
                        all_ids.extend(loaded_chunk["image_ids"])
                        all_tensors.append(loaded_chunk["features"])
                        resumed_chunks += 1
                        chunk_idx += 1
                        chunk_ids = []
                        chunk_tensors = []
                    continue

                images = batch["images"].to(device, non_blocking=True)
                raw_feats = encoder.extract_features(images).cpu().to(torch.float32)
                chunk_ids.extend(batch["image_ids"])
                chunk_tensors.append(raw_feats)

                if is_chunk_end:
                    chunk_tensor = torch.cat(chunk_tensors, dim=0)
                    _atomic_torch_save(
                        {"image_ids": chunk_ids, "features": chunk_tensor},
                        current_chunk_file,
                    )
                    all_ids.extend(chunk_ids)
                    all_tensors.append(chunk_tensor)
                    chunk_idx += 1
                    chunk_ids = []
                    chunk_tensors = []
    finally:
        encoder.train(was_training)

    full_features = torch.cat(all_tensors, dim=0)
    duration_sec = round(time.perf_counter() - start_time, 2)

    _atomic_torch_save({"image_ids": all_ids, "features": full_features}, features_path)
    meta_payload = {
        "split": split_name,
        "fingerprint": expected_fp,
        "device": str(device),
        "dtype": str(full_features.dtype),
        "shape": list(full_features.shape),
        "duration_sec": duration_sec,
        "resumed_chunks": resumed_chunks,
    }
    _atomic_json_save(meta_payload, meta_path)

    if partial_dir.exists():
        shutil.rmtree(partial_dir)

    return {
        "split": split_name,
        "status": "extracted",
        "features_path": str(features_path),
        "meta_path": str(meta_path),
        "num_images": len(all_ids),
        "feature_dim": int(full_features.size(1)),
        "file_size_mb": round(features_path.stat().st_size / (1024**2), 2),
        "duration_sec": duration_sec,
        "resumed_chunks": resumed_chunks,
        "extraction_metadata": meta_payload,
    }


def load_feature_cache(
    cache_dir: Path,
    split_name: str,
    expected_fingerprint: dict[str, Any] | None = None,
) -> dict[str, torch.Tensor]:
    """Load cached features into an ``image_id -> FloatTensor[2048]`` mapping."""
    if expected_fingerprint is not None:
        valid, reason = validate_feature_cache(cache_dir, split_name, expected_fingerprint)
        if not valid:
            raise ValueError(f"Invalid feature cache for '{split_name}': {reason}")

    features_path, _, _ = _cache_paths(cache_dir, split_name)
    payload = torch.load(features_path, map_location="cpu", weights_only=True)
    image_ids: list[str] = payload["image_ids"]
    features: torch.Tensor = payload["features"]
    return {img_id: features[idx] for idx, img_id in enumerate(image_ids)}


def verify_cached_vs_online(
    encoder: CNNEncoder,
    manifest: Sequence[dict[str, Any]],
    feature_map: dict[str, torch.Tensor],
    config: dict[str, Any],
    device: torch.device,
    num_samples: int = 16,
    atol: float = 5e-3,
    min_cosine: float = 0.9999,
) -> dict[str, Any]:
    """Compare cached 2048-D features against fresh online ResNet50 extraction.

    Allows ``atol=5e-3`` (with ``min_cosine >= 0.9999``) to accommodate
    cuDNN batch-size-dependent FP32 accumulation differences across batches.
    """
    data_cfg = config["data"]
    eval_transform = build_image_transforms(
        image_size=int(data_cfg["image_size"]),
        mean=data_cfg["normalization"]["mean"],
        std=data_cfg["normalization"]["std"],
        is_train=False,
        augment=False,
    )
    sample_entries = list(manifest[:num_samples])
    dataset = ImageEvalDataset(sample_entries, transform=eval_transform)
    loader = DataLoader(
        dataset,
        batch_size=len(sample_entries),
        shuffle=False,
        collate_fn=image_eval_collate_fn,
    )
    batch = next(iter(loader))

    was_training = encoder.training
    encoder.eval()
    try:
        with torch.inference_mode():
            online_feats = encoder.extract_features(batch["images"].to(device)).cpu()
    finally:
        encoder.train(was_training)

    cached_feats = torch.stack([feature_map[img_id] for img_id in batch["image_ids"]], dim=0)
    abs_diff = (online_feats - cached_feats).abs()
    max_abs_diff = float(abs_diff.max().item())
    mean_abs_diff = float(abs_diff.mean().item())
    min_cosine_val = float(
        torch.nn.functional.cosine_similarity(online_feats, cached_feats, dim=-1).min().item()
    )

    return {
        "samples_checked": len(sample_entries),
        "tolerance_atol": atol,
        "min_cosine_threshold": min_cosine,
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "min_cosine_similarity": min_cosine_val,
        "passed": (max_abs_diff <= atol) and (min_cosine_val >= min_cosine),
    }


class CachedFeaturePairDataset(Dataset):
    """Caption-pair dataset backed by pre-extracted 2048-D CNN features."""

    def __init__(
        self,
        manifest: Sequence[dict[str, Any]],
        feature_map: dict[str, torch.Tensor],
        vocabulary: Vocabulary,
        max_caption_length: int = 40,
    ) -> None:
        self.feature_map = feature_map
        self.vocabulary = vocabulary
        self.max_caption_length = int(max_caption_length)
        self.samples: list[tuple[str, str]] = []

        for entry in manifest:
            image_id = entry["image_id"]
            if image_id not in self.feature_map:
                raise KeyError(f"Missing cached feature for image_id={image_id}")
            for caption in entry["captions"]:
                self.samples.append((image_id, caption))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        image_id, raw_caption = self.samples[index]
        encoded_ids = self.vocabulary.encode(
            raw_caption,
            max_length=self.max_caption_length,
            add_special_tokens=True,
        )
        return {
            "feature": self.feature_map[image_id],
            "caption_ids": torch.tensor(encoded_ids, dtype=torch.long),
            "length": len(encoded_ids),
            "image_id": image_id,
            "raw_caption": raw_caption,
        }


class CachedFeatureEvalDataset(Dataset):
    """Image-level evaluation dataset backed by pre-extracted 2048-D CNN features."""

    def __init__(
        self,
        manifest: Sequence[dict[str, Any]],
        feature_map: dict[str, torch.Tensor],
    ) -> None:
        self.manifest = list(manifest)
        self.feature_map = feature_map

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, index: int) -> dict[str, Any]:
        entry = self.manifest[index]
        image_id = entry["image_id"]
        return {
            "feature": self.feature_map[image_id],
            "image_id": image_id,
            "reference_captions": list(entry["captions"]),
        }


def cached_feature_pair_collate_fn(batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Collate cached 2048-D features with dynamically padded captions."""
    features = torch.stack([item["feature"] for item in batch], dim=0)
    return {"features": features, **collate_caption_fields(batch)}


def cached_feature_eval_collate_fn(batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Collate cached 2048-D features and reference captions for validation evaluation."""
    features = torch.stack([item["feature"] for item in batch], dim=0)
    return {
        "features": features,
        "image_ids": [item["image_id"] for item in batch],
        "reference_captions": [item["reference_captions"] for item in batch],
    }


def _memmap_paths(cache_dir: Path, split_name: str) -> tuple[Path, Path, Path, Path]:
    cache_dir = Path(cache_dir)
    dat_path = cache_dir / f"{split_name}_features.dat"
    meta_path = cache_dir / f"{split_name}_meta.json"
    partial_dat = cache_dir / f"{split_name}_features.dat.partial"
    progress_path = cache_dir / f"{split_name}_progress.json"
    return dat_path, meta_path, partial_dat, progress_path


def _close_memmap(arr: np.memmap | None) -> None:
    if arr is None:
        return
    mmap_obj = getattr(arr, "_mmap", None)
    if mmap_obj is not None:
        mmap_obj.close()


class MemmapFeatureStore:
    """Disk-backed memory-mapped feature lookup mapping ``image_id -> Tensor``."""

    def __init__(self, cache_dir: Path, split_name: str) -> None:
        dat_path, meta_path, _, _ = _memmap_paths(cache_dir, split_name)
        if not dat_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(f"Memmap cache missing for '{split_name}' in {cache_dir}")

        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.shape = tuple(self.meta["shape"])
        self.dtype = np.dtype(self.meta["dtype"])
        self.image_ids: list[str] = list(self.meta["image_ids"])
        self.id_to_index = {img_id: idx for idx, img_id in enumerate(self.image_ids)}
        self._mmap = np.memmap(dat_path, dtype=self.dtype, mode="r", shape=self.shape)

    def __len__(self) -> int:
        return len(self.image_ids)

    def __contains__(self, image_id: str) -> bool:
        return image_id in self.id_to_index

    def __getitem__(self, image_id: str) -> torch.Tensor:
        idx = self.id_to_index[image_id]
        # Copy single slice out of OS-backed memmap without loading full array into RAM.
        slice_np = np.array(self._mmap[idx], copy=True)
        return torch.from_numpy(slice_np)

    def close(self) -> None:
        """Close underlying file mapping cleanly (important on Windows)."""
        _close_memmap(self._mmap)
        self._mmap = None  # type: ignore[assignment]

    def __del__(self) -> None:  # pragma: no cover - defensive cleanup
        _close_memmap(getattr(self, "_mmap", None))


def validate_memmap_cache(
    cache_dir: Path,
    split_name: str,
    expected_fingerprint: dict[str, Any],
) -> tuple[bool, str]:
    """Validate disk-backed memmap cache existence, fingerprint, byte size, and finiteness."""
    if split_name not in ALLOWED_CACHE_SPLITS:
        return False, f"Split '{split_name}' is not allowed for caching."

    dat_path, meta_path, _, _ = _memmap_paths(cache_dir, split_name)
    if not dat_path.is_file() or not meta_path.is_file():
        return False, "Memmap cache files missing."

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        return False, f"Failed to read memmap metadata: {exc}"

    if meta.get("fingerprint") != expected_fingerprint:
        return False, "Memmap cache fingerprint mismatch."

    expected_shape = (
        int(expected_fingerprint["num_images"]),
        int(expected_fingerprint["num_patch_tokens"]),
        int(expected_fingerprint["feature_dim"]),
    )
    if tuple(meta.get("shape", ())) != expected_shape:
        return False, f"Shape mismatch: expected {expected_shape}, got {meta.get('shape')}."

    dtype = np.dtype(meta["dtype"])
    expected_bytes = int(np.prod(expected_shape)) * dtype.itemsize
    actual_bytes = dat_path.stat().st_size
    if actual_bytes != expected_bytes:
        return False, f"Byte size mismatch: expected {expected_bytes}, got {actual_bytes}."

    # Incrementally verify finiteness in chunks to keep RAM footprint bounded.
    mm = np.memmap(dat_path, dtype=dtype, mode="r", shape=expected_shape)
    try:
        for start in range(0, expected_shape[0], 250):
            chunk = mm[start : start + 250]
            if not np.isfinite(chunk).all():
                return False, f"Non-finite values detected in rows {start}:{start + 250}."
    finally:
        _close_memmap(mm)

    return True, "Valid memmap cache."


def extract_memmap_features(
    encoder: ViTEncoder,
    manifest: Sequence[dict[str, Any]],
    cache_dir: Path,
    split_name: str,
    config: dict[str, Any],
    device: torch.device,
    batch_size: int = 16,
    dtype_str: str = "float16",
    flush_every_batches: int = 16,
    force: bool = False,
) -> dict[str, Any]:
    """Extract raw ViT patch tokens ``[N, 196, 768]`` into a disk-backed memmap."""
    if split_name not in ALLOWED_CACHE_SPLITS:
        raise ValueError(
            f"Refusing to cache '{split_name}' split; only {ALLOWED_CACHE_SPLITS} are permitted."
        )

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    expected_fp = build_cache_fingerprint(config, manifest, dtype_str=dtype_str)
    dat_path, meta_path, partial_dat, progress_path = _memmap_paths(cache_dir, split_name)

    if not force:
        valid, reason = validate_memmap_cache(cache_dir, split_name, expected_fp)
        if valid:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            return {
                "split": split_name,
                "status": "reused",
                "reason": reason,
                "features_path": str(dat_path),
                "meta_path": str(meta_path),
                "num_images": expected_fp["num_images"],
                "shape": meta["shape"],
                "dtype": meta["dtype"],
                "file_size_mb": round(dat_path.stat().st_size / (1024**2), 2),
                "duration_sec": 0.0,
                "extraction_metadata": meta,
            }

    if force:
        for path in (partial_dat, progress_path):
            if path.is_file():
                path.unlink()

    np_dtype = np.dtype(dtype_str)
    num_images = len(manifest)
    num_patches = int(expected_fp["num_patch_tokens"])
    feat_dim = int(expected_fp["feature_dim"])
    target_shape = (num_images, num_patches, feat_dim)

    completed_batches: set[int] = set()
    if partial_dat.is_file() and progress_path.is_file():
        prog = json.loads(progress_path.read_text(encoding="utf-8"))
        if prog.get("fingerprint") == expected_fp and partial_dat.stat().st_size == (
            int(np.prod(target_shape)) * np_dtype.itemsize
        ):
            completed_batches = set(int(b) for b in prog.get("completed_batches", []))
            mmap_arr = np.memmap(partial_dat, dtype=np_dtype, mode="r+", shape=target_shape)
        else:
            partial_dat.unlink()
            progress_path.unlink()
            mmap_arr = np.memmap(partial_dat, dtype=np_dtype, mode="w+", shape=target_shape)
    else:
        mmap_arr = np.memmap(partial_dat, dtype=np_dtype, mode="w+", shape=target_shape)

    data_cfg = config["data"]
    eval_transform = build_image_transforms(
        image_size=int(data_cfg["image_size"]),
        mean=data_cfg["normalization"]["mean"],
        std=data_cfg["normalization"]["std"],
        is_train=False,
        augment=False,
    )
    dataset = ImageEvalDataset(manifest, transform=eval_transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(config["hardware"].get("num_workers", 0)),
        pin_memory=(device.type == "cuda"),
        collate_fn=image_eval_collate_fn,
    )

    was_training = encoder.training
    encoder.eval()
    start_time = time.perf_counter()
    resumed_batches = len(completed_batches)
    ordered_ids = [entry["image_id"] for entry in manifest]

    try:
        with torch.inference_mode():
            row_offset = 0
            for batch_idx, batch in enumerate(
                tqdm(loader, desc=f"Caching {split_name} ViT patches", unit="batch")
            ):
                bsz = len(batch["image_ids"])
                if batch_idx in completed_batches:
                    row_offset += bsz
                    continue

                images = batch["images"].to(device, non_blocking=True)
                raw_feats = encoder.extract_features(images).cpu()
                arr_np = raw_feats.numpy().astype(np_dtype, copy=False)
                mmap_arr[row_offset : row_offset + bsz] = arr_np
                completed_batches.add(batch_idx)
                row_offset += bsz

                if (batch_idx + 1) % flush_every_batches == 0 or (batch_idx + 1) == len(loader):
                    mmap_arr.flush()
                    _atomic_json_save(
                        {"fingerprint": expected_fp, "completed_batches": sorted(completed_batches)},
                        progress_path,
                    )
    finally:
        mmap_arr.flush()
        _close_memmap(mmap_arr)
        encoder.train(was_training)

    duration_sec = round(time.perf_counter() - start_time, 2)
    partial_dat.replace(dat_path)
    if progress_path.is_file():
        progress_path.unlink()

    meta_payload = {
        "split": split_name,
        "fingerprint": expected_fp,
        "device": str(device),
        "dtype": str(np_dtype),
        "shape": list(target_shape),
        "image_ids": ordered_ids,
        "duration_sec": duration_sec,
        "resumed_batches": resumed_batches,
    }
    _atomic_json_save(meta_payload, meta_path)

    return {
        "split": split_name,
        "status": "extracted",
        "features_path": str(dat_path),
        "meta_path": str(meta_path),
        "num_images": num_images,
        "shape": list(target_shape),
        "dtype": str(np_dtype),
        "file_size_mb": round(dat_path.stat().st_size / (1024**2), 2),
        "duration_sec": duration_sec,
        "resumed_batches": resumed_batches,
        "extraction_metadata": meta_payload,
    }


def verify_memmap_vs_online(
    encoder: ViTEncoder,
    manifest: Sequence[dict[str, Any]],
    feature_store: MemmapFeatureStore,
    config: dict[str, Any],
    device: torch.device,
    num_samples: int = 8,
    atol: float = 1e-2,
    min_cosine: float = 0.9999,
) -> dict[str, Any]:
    """Verify disk-backed ViT memmap features against fresh online ViT extraction."""
    data_cfg = config["data"]
    eval_transform = build_image_transforms(
        image_size=int(data_cfg["image_size"]),
        mean=data_cfg["normalization"]["mean"],
        std=data_cfg["normalization"]["std"],
        is_train=False,
        augment=False,
    )
    sample_entries = list(manifest[:num_samples])
    dataset = ImageEvalDataset(sample_entries, transform=eval_transform)
    loader = DataLoader(
        dataset,
        batch_size=len(sample_entries),
        shuffle=False,
        collate_fn=image_eval_collate_fn,
    )
    batch = next(iter(loader))

    was_training = encoder.training
    encoder.eval()
    try:
        with torch.inference_mode():
            online_feats = encoder.extract_features(batch["images"].to(device)).cpu().float()
    finally:
        encoder.train(was_training)

    cached_feats = torch.stack(
        [feature_store[img_id].float() for img_id in batch["image_ids"]], dim=0
    )
    abs_diff = (online_feats - cached_feats).abs()
    max_abs_diff = float(abs_diff.max().item())
    mean_abs_diff = float(abs_diff.mean().item())
    min_cos_val = float(
        torch.nn.functional.cosine_similarity(
            online_feats.flatten(1), cached_feats.flatten(1), dim=-1
        )
        .min()
        .item()
    )

    return {
        "samples_checked": len(sample_entries),
        "cached_dtype": str(feature_store.dtype),
        "tolerance_atol": atol,
        "min_cosine_threshold": min_cosine,
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "min_cosine_similarity": min_cos_val,
        "passed": (max_abs_diff <= atol) and (min_cos_val >= min_cosine),
    }
