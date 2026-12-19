"""Image transforms, PyTorch Datasets, dynamic padding collate, and DataLoader factory."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from src.data.preprocessing import PAD_ID, Vocabulary


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ConvertToRGB:
    """Picklable PIL transform ensuring 3-channel RGB mode."""

    def __call__(self, image: Image.Image) -> Image.Image:
        return image.convert("RGB") if image.mode != "RGB" else image


def build_image_transforms(
    image_size: int = 224,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    is_train: bool = False,
    augment: bool = False,
) -> transforms.Compose:
    """Build deterministic or conservatively augmented torchvision transforms.

    Avoids cropping or horizontal flipping by default so spatial and color
    descriptions in captions remain faithful to the image.
    """
    ops: list[Any] = [
        ConvertToRGB(),
        transforms.Resize(
            (image_size, image_size),
            interpolation=InterpolationMode.BILINEAR,
        ),
    ]

    if is_train and augment:
        ops.append(
            transforms.RandomApply(
                [transforms.ColorJitter(brightness=0.1, contrast=0.1)],
                p=0.3,
            )
        )

    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )
    return transforms.Compose(ops)


def _load_image_tensor(image_path: Path, transform: transforms.Compose) -> torch.Tensor:
    """Lazily read an image from disk and apply preprocessing transforms."""
    with Image.open(image_path) as img:
        rgb_img = img.convert("RGB")
        return transform(rgb_img)


class CaptionPairDataset(Dataset):
    """Image-caption pair dataset for training and validation loss computation."""

    def __init__(
        self,
        manifest: Sequence[dict[str, Any]],
        vocabulary: Vocabulary,
        transform: transforms.Compose,
        max_caption_length: int = 40,
    ) -> None:
        self.vocabulary = vocabulary
        self.transform = transform
        self.max_caption_length = int(max_caption_length)
        self.samples: list[tuple[str, Path, str]] = []

        for entry in manifest:
            image_id = entry["image_id"]
            image_path = Path(entry["image_path"])
            for caption in entry["captions"]:
                self.samples.append((image_id, image_path, caption))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        image_id, image_path, raw_caption = self.samples[index]
        image_tensor = _load_image_tensor(image_path, self.transform)
        encoded_ids = self.vocabulary.encode(
            raw_caption,
            max_length=self.max_caption_length,
            add_special_tokens=True,
        )
        caption_tensor = torch.tensor(encoded_ids, dtype=torch.long)

        return {
            "image": image_tensor,
            "caption_ids": caption_tensor,
            "length": len(encoded_ids),
            "image_id": image_id,
            "raw_caption": raw_caption,
        }


class ImageEvalDataset(Dataset):
    """Image-level dataset preserving all reference captions for metric evaluation."""

    def __init__(
        self,
        manifest: Sequence[dict[str, Any]],
        transform: transforms.Compose,
    ) -> None:
        self.manifest = list(manifest)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, index: int) -> dict[str, Any]:
        entry = self.manifest[index]
        image_tensor = _load_image_tensor(Path(entry["image_path"]), self.transform)
        return {
            "image": image_tensor,
            "image_id": entry["image_id"],
            "reference_captions": list(entry["captions"]),
        }


def collate_caption_fields(batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Dynamically pad caption sequences and build padding/attention masks."""
    lengths = torch.tensor([item["length"] for item in batch], dtype=torch.long)
    max_len = int(lengths.max().item())

    padded_captions = torch.full((len(batch), max_len), fill_value=PAD_ID, dtype=torch.long)
    for row_idx, item in enumerate(batch):
        seq = item["caption_ids"]
        padded_captions[row_idx, : seq.size(0)] = seq

    # padding_mask=True indicates <pad> tokens (for PyTorch Transformer key_padding_mask);
    # attention_mask=True indicates valid non-pad tokens.
    padding_mask = padded_captions == PAD_ID
    attention_mask = padded_captions != PAD_ID

    return {
        "caption_ids": padded_captions,
        "lengths": lengths,
        "padding_mask": padding_mask,
        "attention_mask": attention_mask,
        "image_ids": [item["image_id"] for item in batch],
        "raw_captions": [item["raw_caption"] for item in batch],
    }


def caption_pair_collate_fn(batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Collate image-caption pairs with dynamic sequence padding to batch max length."""
    images = torch.stack([item["image"] for item in batch], dim=0)
    return {"images": images, **collate_caption_fields(batch)}


def image_eval_collate_fn(batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Collate unique images and their multi-reference caption lists."""
    images = torch.stack([item["image"] for item in batch], dim=0)
    return {
        "images": images,
        "image_ids": [item["image_id"] for item in batch],
        "reference_captions": [item["reference_captions"] for item in batch],
    }


def create_dataloaders(
    manifests: dict[str, Sequence[dict[str, Any]]],
    vocabulary: Vocabulary,
    config: dict[str, Any],
    batch_size_override: int | None = None,
) -> dict[str, DataLoader]:
    """Build train, val_loss, val_eval, and test_eval DataLoaders from config."""
    data_cfg = config["data"]
    dl_cfg = config["dataloader"]
    hw_cfg = config["hardware"]

    image_size = int(data_cfg["image_size"])
    mean = data_cfg["normalization"]["mean"]
    std = data_cfg["normalization"]["std"]
    augment = bool(data_cfg.get("train_augmentation", False))
    max_caption_length = int(data_cfg["max_caption_length"])

    batch_size = int(batch_size_override or dl_cfg["batch_size"])
    num_workers = int(dl_cfg.get("num_workers", hw_cfg.get("num_workers", 0)))
    pin_memory = bool(dl_cfg.get("pin_memory", hw_cfg.get("pin_memory", True))) and torch.cuda.is_available()

    train_transform = build_image_transforms(
        image_size=image_size,
        mean=mean,
        std=std,
        is_train=True,
        augment=augment,
    )
    eval_transform = build_image_transforms(
        image_size=image_size,
        mean=mean,
        std=std,
        is_train=False,
        augment=False,
    )

    train_dataset = CaptionPairDataset(
        manifests["train"],
        vocabulary=vocabulary,
        transform=train_transform,
        max_caption_length=max_caption_length,
    )
    val_loss_dataset = CaptionPairDataset(
        manifests["val"],
        vocabulary=vocabulary,
        transform=eval_transform,
        max_caption_length=max_caption_length,
    )
    val_eval_dataset = ImageEvalDataset(manifests["val"], transform=eval_transform)
    test_eval_dataset = ImageEvalDataset(manifests["test"], transform=eval_transform)

    common_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }

    return {
        "train": DataLoader(
            train_dataset,
            shuffle=True,
            collate_fn=caption_pair_collate_fn,
            **common_kwargs,
        ),
        "val_loss": DataLoader(
            val_loss_dataset,
            shuffle=False,
            collate_fn=caption_pair_collate_fn,
            **common_kwargs,
        ),
        "val_eval": DataLoader(
            val_eval_dataset,
            shuffle=False,
            collate_fn=image_eval_collate_fn,
            **common_kwargs,
        ),
        "test_eval": DataLoader(
            test_eval_dataset,
            shuffle=False,
            collate_fn=image_eval_collate_fn,
            **common_kwargs,
        ),
    }
