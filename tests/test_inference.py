"""Unit and integration tests for checkpoint loading, CaptionPredictor, and evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from src.data.preprocessing import Vocabulary
from src.evaluation.evaluate import evaluate_model_on_split
from src.inference.predictor import (
    CaptionPredictor,
    infer_architecture_type,
    load_captioner_checkpoint,
    load_cnn_lstm_checkpoint,
)
from src.models.cnn_lstm_model import CNNLSTMModel
from src.models.vit_captioner import ViTCaptioner
from src.training.trainer import compute_vocab_fingerprint


PROJECT_ROOT = Path(__file__).resolve().parent.parent
BEST_CKPT = PROJECT_ROOT / "checkpoints" / "cnn_lstm" / "best_model.pth"
VOCAB_PATH = PROJECT_ROOT / "data" / "processed" / "vocab.json"
TEST_MANIFEST = PROJECT_ROOT / "data" / "processed" / "test_manifest.json"
TEST_PREDS_BEAM = PROJECT_ROOT / "outputs" / "cnn_lstm" / "evaluation" / "test_predictions_beam.json"


def _save_synthetic_checkpoint(tmp_path: Path) -> tuple[Path, Path, list[dict]]:
    vocab = Vocabulary.build_from_captions(
        ["a dog runs in grass", "a cat sleeps on sofa", "two boys play ball"] * 2,
        min_freq=1,
    )
    vocab_path = vocab.save(tmp_path / "vocab.json")
    img_path = tmp_path / "test_img.jpg"
    Image.new("RGB", (240, 180), color=(90, 130, 170)).save(img_path)

    config = {
        "hardware": {"num_workers": 0},
        "paths": {"vocab_path": str(vocab_path)},
        "data": {
            "image_size": 224,
            "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        },
        "encoder": {"backbone": "resnet50", "pretrained": False, "freeze_backbone": True},
        "decoder": {"embed_dim": 64, "hidden_dim": 128, "num_layers": 1, "dropout": 0.0},
        "decoding": {"max_gen_length": 8, "beam_width": 3, "length_penalty": 0.7},
    }
    model = CNNLSTMModel(
        vocab_size=len(vocab),
        embed_dim=64,
        hidden_dim=128,
        num_layers=1,
        dropout=0.0,
        pretrained=False,
        freeze_backbone=True,
    )
    ckpt_path = tmp_path / "best_model.pth"
    torch.save(
        {
            "epoch": 1,
            "best_val_loss": 2.5,
            "model_state_dict": model.state_dict(),
            "config": config,
            "vocab_info": compute_vocab_fingerprint(vocab),
        },
        ckpt_path,
    )
    manifest = [
        {
            "image_id": "test_img.jpg",
            "image_path": str(img_path),
            "captions": ["a dog runs in grass"] * 5,
        }
    ]
    return ckpt_path, vocab_path, manifest


def test_checkpoint_loading_vocab_mismatch_and_invalid_images(tmp_path: Path) -> None:
    """Verify vocab compatibility validation and error handling for invalid inputs."""
    ckpt_path, vocab_path, manifest = _save_synthetic_checkpoint(tmp_path)

    # Incompatible vocabulary must raise ValueError
    wrong_vocab = Vocabulary.build_from_captions(["completely different words"], min_freq=1)
    wrong_vocab_path = wrong_vocab.save(tmp_path / "wrong_vocab.json")
    with pytest.raises(ValueError, match="Vocabulary"):
        load_cnn_lstm_checkpoint(ckpt_path, vocab_path=wrong_vocab_path, device="cpu")

    predictor = CaptionPredictor(ckpt_path, vocab_path=vocab_path, device="cpu")
    assert predictor.model.training is False

    # Missing image path
    with pytest.raises(FileNotFoundError):
        predictor.predict_image(tmp_path / "does_not_exist.jpg")

    # Corrupted image file
    bad_img = tmp_path / "corrupt.jpg"
    bad_img.write_bytes(b"corrupted-bytes")
    with pytest.raises(ValueError, match="Invalid or corrupted"):
        predictor.predict_image(bad_img)

    # Unsupported object type
    with pytest.raises(TypeError):
        predictor.predict_image(12345)  # type: ignore[arg-type]

    # Valid path & PIL Image input under greedy and beam search
    pil_img = Image.open(manifest[0]["image_path"])
    res_greedy = predictor.predict_image(pil_img, method="greedy", max_length=6)
    res_beam = predictor.predict_image(manifest[0]["image_path"], method="beam", beam_width=3, max_length=6)
    assert isinstance(res_greedy.caption, str)
    assert isinstance(res_beam.caption, str)
    for special in ("<pad>", "<start>", "<end>", "<unk>"):
        assert special not in res_greedy.caption
        assert special not in res_beam.caption


def test_evaluation_uniqueness_and_standalone_consistency(tmp_path: Path) -> None:
    """Verify duplicate image rejection and identical predictions between eval and predictor."""
    ckpt_path, vocab_path, manifest = _save_synthetic_checkpoint(tmp_path)
    model, vocab, payload, device = load_cnn_lstm_checkpoint(ckpt_path, vocab_path, device="cpu")
    predictor = CaptionPredictor(ckpt_path, vocab_path=vocab_path, device="cpu")

    # Duplicate image IDs in manifest must be caught
    with pytest.raises(ValueError, match="Duplicate image ID"):
        evaluate_model_on_split(
            model=model,
            manifest=[manifest[0], manifest[0]],
            vocab=vocab,
            config=payload["config"],
            device=device,
            method="greedy",
            max_length=6,
        )

    # Standalone predictor output must match evaluate_model_on_split output exactly
    summary, preds = evaluate_model_on_split(
        model=model,
        manifest=manifest,
        vocab=vocab,
        config=payload["config"],
        device=device,
        method="beam",
        beam_width=3,
        max_length=6,
        expected_count=1,
    )
    assert summary["num_unique_images"] == 1
    standalone = predictor.predict_image(manifest[0]["image_path"], method="beam", beam_width=3, max_length=6)
    assert preds[0]["predicted_caption"] == standalone.caption


@pytest.mark.skipif(not BEST_CKPT.is_file() or not VOCAB_PATH.is_file(), reason="Trained checkpoint not present")
def test_trained_checkpoint_cpu_cuda_and_eval_consistency() -> None:
    """Verify trained Epoch 6 checkpoint loads cleanly on CPU/CUDA and matches eval outputs."""
    cpu_pred = CaptionPredictor(BEST_CKPT, VOCAB_PATH, device="cpu")
    assert cpu_pred.checkpoint_payload["epoch"] == 6

    test_entries = json.loads(TEST_MANIFEST.read_text(encoding="utf-8"))
    sample_entry = test_entries[0]
    res_cpu = cpu_pred.predict_image(sample_entry["image_path"], method="beam", beam_width=3)
    assert len(res_cpu.caption) > 0

    if torch.cuda.is_available():
        gpu_pred = CaptionPredictor(BEST_CKPT, VOCAB_PATH, device="cuda")
        res_gpu = gpu_pred.predict_image(sample_entry["image_path"], method="beam", beam_width=3)
        assert len(res_gpu.caption) > 0

    if TEST_PREDS_BEAM.is_file():
        eval_records = json.loads(TEST_PREDS_BEAM.read_text(encoding="utf-8"))
        assert len(eval_records) == 1000
        assert len({r["image_id"] for r in eval_records}) == 1000
        if torch.cuda.is_available():
            assert eval_records[0]["predicted_caption"] == res_gpu.caption


def test_vit_checkpoint_loading_and_predictor_dispatch(tmp_path: Path) -> None:
    """Verify ViT-Transformer checkpoint detection, CaptionPredictor loading, and eval consistency."""
    vocab = Vocabulary.build_from_captions(
        ["a dog runs in grass", "a cat sleeps on sofa", "two boys play ball"] * 2,
        min_freq=1,
    )
    vocab_path = vocab.save(tmp_path / "vocab.json")
    img_path = tmp_path / "vit_test_img.jpg"
    Image.new("RGB", (240, 180), color=(90, 130, 170)).save(img_path)

    config = {
        "hardware": {"num_workers": 0},
        "paths": {"vocab_path": str(vocab_path)},
        "data": {
            "image_size": 224,
            "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
            "max_caption_length": 40,
        },
        "encoder": {"backbone": "vit_b_16", "pretrained": False, "freeze_backbone": True},
        "decoder": {
            "embed_dim": 64,
            "num_heads": 4,
            "num_layers": 1,
            "ffn_dim": 128,
            "dropout": 0.0,
        },
        "decoding": {"max_gen_length": 8, "beam_width": 3, "length_penalty": 0.7},
    }
    assert infer_architecture_type(config) == "vit_transformer"

    model = ViTCaptioner(
        vocab_size=len(vocab),
        embed_dim=64,
        nhead=4,
        num_layers=1,
        dim_feedforward=128,
        dropout=0.0,
        pretrained=False,
        freeze_backbone=True,
    )
    ckpt_path = tmp_path / "vit_best_model.pth"
    torch.save(
        {
            "epoch": 2,
            "best_val_loss": 2.4,
            "model_state_dict": model.state_dict(),
            "config": config,
            "vocab_info": compute_vocab_fingerprint(vocab),
        },
        ckpt_path,
    )

    loaded_model, loaded_vocab, payload, device = load_captioner_checkpoint(
        ckpt_path, vocab_path=vocab_path, device="cpu", arch="auto"
    )
    assert isinstance(loaded_model, ViTCaptioner)
    assert loaded_model.training is False
    assert len(loaded_vocab) == len(vocab)

    predictor = CaptionPredictor(ckpt_path, vocab_path=vocab_path, device="cpu", arch="vit_transformer")
    assert predictor.arch == "vit_transformer"

    manifest = [
        {
            "image_id": "vit_test_img.jpg",
            "image_path": str(img_path),
            "captions": ["a dog runs in grass"] * 5,
        }
    ]
    summary, preds = evaluate_model_on_split(
        model=loaded_model,
        manifest=manifest,
        vocab=loaded_vocab,
        config=payload["config"],
        device=device,
        method="beam",
        beam_width=3,
        max_length=8,
        expected_count=1,
    )
    assert summary["num_unique_images"] == 1
    standalone = predictor.predict_image(img_path, method="beam", beam_width=3, max_length=8)
    assert preds[0]["predicted_caption"] == standalone.caption
    for special in ("<pad>", "<start>", "<end>", "<unk>"):
        assert special not in standalone.caption
