"""Unit and integration tests for Phase 3 preprocessing, Vocabulary, and DataLoaders."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image

from src.data.dataset import (
    CaptionPairDataset,
    ImageEvalDataset,
    build_image_transforms,
    caption_pair_collate_fn,
    create_dataloaders,
    image_eval_collate_fn,
)
from src.data.preprocessing import (
    END_ID,
    PAD_ID,
    START_ID,
    UNK_ID,
    Vocabulary,
    clean_caption,
    tokenize_caption,
)
from src.data.splits import build_official_splits
from src.utils.config import load_config


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FLICKR8K_DIR = PROJECT_ROOT / "data" / "raw" / "flickr8k"


def test_special_token_ids_and_cleaning() -> None:
    """Verify fixed special token IDs and caption cleaning rules."""
    assert PAD_ID == 0
    assert START_ID == 1
    assert END_ID == 2
    assert UNK_ID == 3

    cleaned = clean_caption("  A Dog's  red-ball,  is   HERE! . ")
    assert cleaned == "a dog's red ball is here"
    # Stopwords ("a", "is") and inflections must not be stripped/lemmatized.
    assert tokenize_caption(cleaned) == ["a", "dog's", "red", "ball", "is", "here"]


def test_vocabulary_determinism_train_only_and_oov(tmp_path: Path) -> None:
    """Verify deterministic vocab construction, train-only scoping, and <unk> mapping."""
    train_caps = [
        "a brown dog runs",
        "a brown dog jumps",
        "a brown cat runs",
    ]
    vocab_a = Vocabulary.build_from_captions(train_caps, min_freq=2)
    vocab_b = Vocabulary.build_from_captions(list(reversed(train_caps)), min_freq=2)

    assert vocab_a.itos == vocab_b.itos
    assert vocab_a.stoi == vocab_b.stoi
    assert vocab_a.itos[:4] == ["<pad>", "<start>", "<end>", "<unk>"]

    # "jumps" and "cat" occur once -> excluded at min_freq=2 -> mapped to <unk>
    assert "brown" in vocab_a
    assert "jumps" not in vocab_a
    assert vocab_a.word_to_index("jumps") == UNK_ID
    assert vocab_a.word_to_index("unseen_val_word") == UNK_ID

    # Save/load round-trip
    saved_path = vocab_a.save(tmp_path / "vocab.json")
    loaded = Vocabulary.load(saved_path)
    assert loaded.itos == vocab_a.itos
    assert loaded.stoi == vocab_a.stoi


def test_encode_decode_and_truncation() -> None:
    """Verify caption encoding, truncation preserving <end>, and decoding."""
    vocab = Vocabulary.build_from_captions(
        ["one two three four five"] * 3,
        min_freq=1,
    )
    encoded = vocab.encode("one two three four five", max_length=5, add_special_tokens=True)
    assert len(encoded) == 5
    assert encoded[0] == START_ID
    assert encoded[-1] == END_ID
    assert vocab.decode(encoded, skip_special_tokens=True) == "one two three"

    encoded_oov = vocab.encode("one unseen two", max_length=10, add_special_tokens=True)
    assert UNK_ID in encoded_oov
    assert vocab.decode(encoded_oov, skip_special_tokens=True) == "one <unk> two"


def test_datasets_dynamic_padding_and_eval_references(tmp_path: Path) -> None:
    """Verify lazy image loading, tensor shapes, dynamic padding, and 5 eval references."""
    img_paths = []
    for idx in range(2):
        path = tmp_path / f"sample_{idx}.jpg"
        Image.new("RGB", (300, 200), color=(40 * (idx + 1), 100, 150)).save(path)
        img_paths.append(path)

    manifest = [
        {
            "image_id": "sample_0.jpg",
            "image_path": str(img_paths[0]),
            "captions": ["a dog runs", "dog on grass", "brown dog", "happy dog", "dog outside"],
        },
        {
            "image_id": "sample_1.jpg",
            "image_path": str(img_paths[1]),
            "captions": [
                "two cats sleeping on a blue couch",
                "cats resting",
                "two cats",
                "sleepy cats",
                "indoor cats",
            ],
        },
    ]

    vocab = Vocabulary.build_from_captions(
        [c for item in manifest for c in item["captions"]],
        min_freq=1,
    )
    transform = build_image_transforms(image_size=224, is_train=False, augment=False)

    pair_ds = CaptionPairDataset(manifest, vocab, transform, max_caption_length=40)
    assert len(pair_ds) == 10
    sample = pair_ds[0]
    assert sample["image"].shape == (3, 224, 224)
    assert sample["image"].dtype == torch.float32
    assert torch.isfinite(sample["image"]).all()

    # Collate two items of different lengths: sample 0 ("a dog runs", len=5) & sample 5 (len=9)
    batch = caption_pair_collate_fn([pair_ds[0], pair_ds[5]])
    assert batch["images"].shape == (2, 3, 224, 224)
    assert batch["caption_ids"].shape == (2, 9)
    assert batch["lengths"].tolist() == [5, 9]
    assert batch["padding_mask"].shape == (2, 9)
    assert batch["padding_mask"][0, :5].tolist() == [False] * 5
    assert batch["padding_mask"][0, 5:].tolist() == [True] * 4
    assert batch["attention_mask"][0, :5].tolist() == [True] * 5
    assert batch["attention_mask"][0, 5:].tolist() == [False] * 4
    assert torch.equal(batch["caption_ids"][0, 5:], torch.full((4,), PAD_ID, dtype=torch.long))
    assert batch["images"].device.type == "cpu"

    eval_ds = ImageEvalDataset(manifest, transform)
    assert len(eval_ds) == 2
    eval_batch = image_eval_collate_fn([eval_ds[0], eval_ds[1]])
    assert eval_batch["images"].shape == (2, 3, 224, 224)
    assert [len(refs) for refs in eval_batch["reference_captions"]] == [5, 5]


@pytest.mark.skipif(
    not FLICKR8K_DIR.exists() or not (FLICKR8K_DIR / "Flickr8k.token.txt").exists(),
    reason="Flickr8k raw dataset not present in data/raw/flickr8k",
)
def test_flickr8k_splits_dataloaders_and_gpu_transfer() -> None:
    """Verify official split counts, zero leakage, DataLoader batching, and GPU transfer."""
    config = load_config(PROJECT_ROOT / "configs" / "base.yaml")
    manifests, summary = build_official_splits(FLICKR8K_DIR)

    assert summary["splits"]["train"]["images"] == 6000
    assert summary["splits"]["val"]["images"] == 1000
    assert summary["splits"]["test"]["images"] == 1000
    assert summary["splits"]["train"]["captions"] == 30000
    assert summary["splits"]["val"]["captions"] == 5000
    assert summary["splits"]["test"]["captions"] == 5000
    assert all(v == 0 for v in summary["overlaps"].values())
    assert "2258277193_586949ec62.jpg.1" in summary["excluded_invalid_caption_image_ids"]

    train_captions = [c for entry in manifests["train"] for c in entry["captions"]]
    vocab = Vocabulary.build_from_captions(
        train_captions,
        min_freq=int(config["data"]["min_word_freq"]),
    )

    loaders = create_dataloaders(manifests, vocab, config)
    train_batch = next(iter(loaders["train"]))
    assert train_batch["images"].shape == (16, 3, 224, 224)
    assert train_batch["caption_ids"].shape[0] == 16
    assert train_batch["images"].device.type == "cpu"
    assert torch.isfinite(train_batch["images"]).all()

    val_eval_batch = next(iter(loaders["val_eval"]))
    assert val_eval_batch["images"].shape == (16, 3, 224, 224)
    assert all(len(refs) == 5 for refs in val_eval_batch["reference_captions"])

    # Fallback batch size 8 check
    fallback_loaders = create_dataloaders(manifests, vocab, config, batch_size_override=8)
    fb_batch = next(iter(fallback_loaders["train"]))
    assert fb_batch["images"].shape == (8, 3, 224, 224)

    # CPU-to-GPU transfer verification
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")
    gpu_images = train_batch["images"].to(device, non_blocking=True)
    gpu_captions = train_batch["caption_ids"].to(device, non_blocking=True)
    torch.cuda.synchronize()
    assert gpu_images.device.type == "cuda"
    assert gpu_captions.device.type == "cuda"
    assert torch.isfinite(gpu_images).all()
