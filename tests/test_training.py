"""Unit tests for Phase 5 feature caching, trainer, checkpoints, and early stopping."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.dataset import CaptionPairDataset, build_image_transforms, caption_pair_collate_fn
from src.data.feature_cache import (
    CachedFeaturePairDataset,
    MemmapFeatureStore,
    build_cache_fingerprint,
    cached_feature_pair_collate_fn,
    extract_memmap_features,
    extract_split_features,
    load_feature_cache,
    validate_feature_cache,
    validate_memmap_cache,
    verify_cached_vs_online,
    verify_memmap_vs_online,
)
from src.data.preprocessing import END_ID, PAD_ID, START_ID, Vocabulary
from src.models.cnn_encoder import CNNEncoder
from src.models.cnn_lstm_model import CNNLSTMModel
from src.models.vit_encoder import ViTEncoder
from src.training.losses import CaptionCrossEntropyLoss
from src.training.trainer import (
    EarlyStoppingState,
    evaluate_val_loss,
    fit_cnn_lstm,
    load_checkpoint,
    save_checkpoint_atomic,
    train_one_epoch,
)
from src.utils.config import load_config


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_synthetic_manifests(tmp_path: Path, n_train: int = 4, n_val: int = 2) -> dict[str, list[dict]]:
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    manifests: dict[str, list[dict]] = {"train": [], "val": []}

    for split, count, offset in (("train", n_train, 0), ("val", n_val, 100)):
        for i in range(count):
            img_id = f"{split}_{i}.jpg"
            img_path = img_dir / img_id
            Image.new("RGB", (128, 128), color=((i * 50 + offset) % 255, 100, 160)).save(img_path)
            manifests[split].append(
                {
                    "image_id": img_id,
                    "image_path": str(img_path),
                    "captions": [
                        "a dog runs on green grass",
                        "two cats play in a yard",
                    ],
                }
            )
    return manifests


def _mini_config(tmp_path: Path) -> dict:
    return {
        "project": {"name": "test", "seed": 42},
        "hardware": {"device": "cpu", "use_amp": False, "num_workers": 0, "pin_memory": False},
        "paths": {
            "checkpoints_dir": str(tmp_path / "checkpoints"),
            "outputs_dir": str(tmp_path / "outputs"),
        },
        "data": {
            "image_size": 224,
            "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
            "train_augmentation": False,
            "max_caption_length": 20,
        },
        "encoder": {
            "backbone": "resnet50",
            "weights": "ImageNet",
            "pretrained": False,
            "freeze_backbone": True,
            "feature_dim": 2048,
        },
        "decoder": {"embed_dim": 256, "hidden_dim": 512, "num_layers": 1, "dropout": 0.0},
        "loss": {"label_smoothing": 0.0},
        "training": {
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "max_epochs": 4,
            "batch_size": 2,
            "grad_accum_steps": 2,
            "grad_clip_norm": 1.0,
            "early_stopping_patience": 2,
            "use_amp": False,
            "eval_bleu_every_n_epochs": 0,
            "scheduler": {"type": "ReduceLROnPlateau", "factor": 0.5, "patience": 1},
        },
        "decoding": {"max_gen_length": 10},
    }


def test_config_phase5_hyperparameters() -> None:
    """Verify configs/cnn_lstm.yaml matches Phase 5 hyperparameters."""
    cfg = load_config(PROJECT_ROOT / "configs" / "cnn_lstm.yaml")
    train_cfg = cfg["training"]
    assert train_cfg["optimizer"] == "AdamW"
    assert train_cfg["learning_rate"] == 0.001
    assert train_cfg["weight_decay"] == 0.0001
    assert train_cfg["max_epochs"] == 30
    assert train_cfg["batch_size"] == 16
    assert train_cfg["grad_accum_steps"] == 2
    assert train_cfg["grad_clip_norm"] == 1.0
    assert train_cfg["early_stopping_patience"] == 5
    assert train_cfg["scheduler"]["type"] == "ReduceLROnPlateau"
    assert train_cfg["scheduler"]["factor"] == 0.5
    assert train_cfg["scheduler"]["patience"] == 2
    assert train_cfg["use_amp"] is True
    assert train_cfg["use_feature_cache"] is True
    assert cfg["encoder"]["freeze_backbone"] is True
    assert cfg["project"]["seed"] == 42
    assert cfg["hardware"]["num_workers"] == 0
    assert cfg["dataloader"]["num_workers"] == 0


def test_token_weighted_gradient_accumulation_exactness() -> None:
    """Verify accumulated micro-batches match exact single-batch token-weighted gradients."""
    torch.manual_seed(7)
    model_full = CNNLSTMModel(
        vocab_size=25, embed_dim=64, hidden_dim=128, num_layers=1, dropout=0.0, pretrained=False
    )
    model_accum = CNNLSTMModel(
        vocab_size=25, embed_dim=64, hidden_dim=128, num_layers=1, dropout=0.0, pretrained=False
    )
    model_accum.load_state_dict(model_full.state_dict())

    # Batch 1 has 3 valid target tokens; Batch 2 (partial group) has 6 valid target tokens.
    feats = torch.randn(3, 2048)
    caps = torch.tensor(
        [
            [START_ID, 4, 5, END_ID, PAD_ID, PAD_ID, PAD_ID],
            [START_ID, 6, 7, 8, 9, 10, END_ID],
            [START_ID, 11, 12, END_ID, PAD_ID, PAD_ID, PAD_ID],
        ],
        dtype=torch.long,
    )
    # Single combined batch of size 3 vs two micro-batches of sizes (1, 2)
    criterion = CaptionCrossEntropyLoss(pad_id=PAD_ID)
    logits_full = model_full.forward_from_features(feats, caps)
    loss_full = criterion(logits_full, caps[:, 1:])
    loss_full.backward()

    loader = [
        {"features": feats[:1], "caption_ids": caps[:1]},
        {"features": feats[1:], "caption_ids": caps[1:]},
    ]
    opt_accum = torch.optim.SGD([p for p in model_accum.parameters() if p.requires_grad], lr=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    # Run with grad_accum_steps=3 so the 2 batches form a partial final group (< 3).
    model_accum.train()
    window_tokens = sum(int((b["caption_ids"][:, 1:] != PAD_ID).sum().item()) for b in loader)
    for b in loader:
        logits_b = model_accum.forward_from_features(b["features"], b["caption_ids"])
        loss_b, n_tok = criterion.compute_with_token_count(logits_b, b["caption_ids"][:, 1:])
        (loss_b * (n_tok / window_tokens)).backward()

    for p_full, p_acc in zip(model_full.parameters(), model_accum.parameters()):
        if p_full.requires_grad:
            assert torch.allclose(p_full.grad, p_acc.grad, atol=1e-6)
        else:
            assert p_acc.grad is None
    opt_accum.zero_grad()


def test_optimizer_updates_and_frozen_backbone_integrity(tmp_path: Path) -> None:
    """Verify trainable parameters update while frozen ResNet50 weights stay unchanged."""
    manifests = _make_synthetic_manifests(tmp_path, n_train=4, n_val=2)
    vocab = Vocabulary.build_from_captions(
        [c for e in manifests["train"] for c in e["captions"]], min_freq=1
    )
    transform = build_image_transforms(image_size=224, is_train=False, augment=False)
    ds = CaptionPairDataset(manifests["train"], vocab, transform, max_caption_length=20)
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=caption_pair_collate_fn)

    model = CNNLSTMModel(vocab_size=len(vocab), pretrained=False, freeze_backbone=True, dropout=0.0)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=0.01)
    criterion = CaptionCrossEntropyLoss(pad_id=PAD_ID)
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    backbone_param_before = next(model.encoder.backbone.parameters()).detach().clone()
    first_bn = next(m for m in model.encoder.backbone.modules() if isinstance(m, torch.nn.BatchNorm2d))
    bn_mean_before = first_bn.running_mean.clone()
    proj_before = model.encoder.projection.weight.detach().clone()

    res = train_one_epoch(
        model=model,
        train_loader=loader,
        optimizer=optimizer,
        criterion=criterion,
        scaler=scaler,
        device=torch.device("cpu"),
        grad_accum_steps=3,  # Tests partial final accumulation group (4 batches -> 3 + 1)
        grad_clip_norm=1.0,
        use_amp=False,
        show_progress=False,
    )
    assert res["optimizer_steps"] == 2
    assert torch.isfinite(torch.tensor(res["train_loss"]))
    assert torch.equal(next(model.encoder.backbone.parameters()).detach(), backbone_param_before)
    assert torch.equal(first_bn.running_mean, bn_mean_before)
    assert not torch.equal(model.encoder.projection.weight.detach(), proj_before)


def test_feature_cache_extraction_equivalence_and_stale_detection(tmp_path: Path) -> None:
    """Verify feature caching, chunk recovery, online equivalence, and stale detection."""
    manifests = _make_synthetic_manifests(tmp_path, n_train=5, n_val=2)
    cfg = _mini_config(tmp_path)
    cache_dir = tmp_path / "cache"
    device = torch.device("cpu")

    encoder = CNNEncoder(embed_dim=256, pretrained=False, freeze_backbone=True)
    encoder.eval()

    # Extract with small chunk_batches=1 to exercise chunk saving and cleanup.
    summary = extract_split_features(
        encoder=encoder,
        manifest=manifests["train"],
        cache_dir=cache_dir,
        split_name="train",
        config=cfg,
        device=device,
        batch_size=2,
        chunk_batches=1,
    )
    assert summary["status"] == "extracted"
    assert summary["num_images"] == 5

    # Refusing test split caching
    with pytest.raises(ValueError):
        extract_split_features(encoder, manifests["val"], cache_dir, "test", cfg, device)

    # Reusing valid cache
    reused = extract_split_features(encoder, manifests["train"], cache_dir, "train", cfg, device)
    assert reused["status"] == "reused"

    expected_fp = build_cache_fingerprint(cfg, manifests["train"])
    feature_map = load_feature_cache(cache_dir, "train", expected_fingerprint=expected_fp)
    equiv = verify_cached_vs_online(encoder, manifests["train"], feature_map, cfg, device, num_samples=5)
    assert equiv["passed"] is True
    assert equiv["max_abs_diff"] <= 1e-4

    # Stale cache detection when config changes
    stale_cfg = _mini_config(tmp_path)
    stale_cfg["data"]["image_size"] = 256
    stale_fp = build_cache_fingerprint(stale_cfg, manifests["train"])
    valid, _ = validate_feature_cache(cache_dir, "train", stale_fp)
    assert valid is False


def test_checkpoint_save_resume_and_early_stopping(tmp_path: Path) -> None:
    """Verify atomic checkpoint resume, EarlyStoppingState, and artifact export."""
    es = EarlyStoppingState(patience=2)
    assert es.step(4.0) is True
    assert es.step(4.1) is False
    assert es.should_stop is False
    assert es.step(3.9) is True  # Resets counter
    assert es.counter == 0
    assert es.step(4.0) is False
    assert es.step(4.2) is False
    assert es.should_stop is True

    manifests = _make_synthetic_manifests(tmp_path, n_train=4, n_val=2)
    vocab = Vocabulary.build_from_captions(
        [c for e in manifests["train"] for c in e["captions"]], min_freq=1
    )
    cfg = _mini_config(tmp_path)
    device = torch.device("cpu")

    encoder = CNNEncoder(embed_dim=256, pretrained=False, freeze_backbone=True)
    cache_dir = tmp_path / "cache"
    extract_split_features(encoder, manifests["train"], cache_dir, "train", cfg, device, batch_size=2)
    extract_split_features(encoder, manifests["val"], cache_dir, "val", cfg, device, batch_size=2)

    train_map = load_feature_cache(cache_dir, "train")
    val_map = load_feature_cache(cache_dir, "val")

    train_loader = DataLoader(
        CachedFeaturePairDataset(manifests["train"], train_map, vocab, 20),
        batch_size=2,
        shuffle=True,
        collate_fn=cached_feature_pair_collate_fn,
    )
    val_loader = DataLoader(
        CachedFeaturePairDataset(manifests["val"], val_map, vocab, 20),
        batch_size=2,
        shuffle=False,
        collate_fn=cached_feature_pair_collate_fn,
    )

    model = CNNLSTMModel(vocab_size=len(vocab), pretrained=False, freeze_backbone=True, dropout=0.0)
    ckpt_dir = tmp_path / "checkpoints"
    out_dir = tmp_path / "outputs"

    run1 = fit_cnn_lstm(
        model=model,
        train_loader=train_loader,
        val_loss_loader=val_loader,
        val_eval_loader=None,
        vocab=vocab,
        config=cfg,
        device=device,
        checkpoints_dir=ckpt_dir,
        outputs_dir=out_dir,
        max_epochs_override=2,
    )
    assert run1["epochs_completed"] == 2
    assert (ckpt_dir / "best_model.pth").is_file()
    assert (ckpt_dir / "latest_model.pth").is_file()

    # Resume from epoch 2 to epoch 4
    resumed_model = CNNLSTMModel(
        vocab_size=len(vocab), pretrained=False, freeze_backbone=True, dropout=0.0
    )
    run2 = fit_cnn_lstm(
        model=resumed_model,
        train_loader=train_loader,
        val_loss_loader=val_loader,
        val_eval_loader=None,
        vocab=vocab,
        config=cfg,
        device=device,
        checkpoints_dir=ckpt_dir,
        outputs_dir=out_dir,
        resume_path=ckpt_dir / "latest_model.pth",
        max_epochs_override=4,
    )
    assert run2["epochs_completed"] <= 4
    assert run2["history"][0]["epoch"] == 1
    assert (out_dir / "training_history.csv").is_file()
    assert (out_dir / "loss_curves.png").is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_amp_training_step() -> None:
    """Verify AMP training step with GradScaler and unscaled gradient clipping on CUDA."""
    device = torch.device("cuda:0")
    model = CNNLSTMModel(vocab_size=30, pretrained=False, freeze_backbone=True).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    criterion = CaptionCrossEntropyLoss(pad_id=PAD_ID)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    batch = [
        {
            "features": torch.randn(4, 2048),
            "caption_ids": torch.tensor(
                [[START_ID, 4, 5, END_ID], [START_ID, 6, END_ID, PAD_ID]] * 2,
                dtype=torch.long,
            ),
        }
    ]
    res = train_one_epoch(
        model=model,
        train_loader=batch,  # type: ignore[arg-type]
        optimizer=optimizer,
        criterion=criterion,
        scaler=scaler,
        device=device,
        grad_accum_steps=1,
        grad_clip_norm=1.0,
        use_amp=True,
        show_progress=False,
    )
    assert torch.isfinite(torch.tensor(res["train_loss"]))
    assert res["peak_allocated_mb"] > 0


def test_vit_memmap_cache_extraction_equivalence_and_stale_detection(tmp_path: Path) -> None:
    """Verify ViT memmap feature caching, store indexing, equivalence, and stale detection."""
    manifests = _make_synthetic_manifests(tmp_path, n_train=4, n_val=2)
    cfg = _mini_config(tmp_path)
    cfg["encoder"] = {
        "backbone": "vit_b_16",
        "weights": "ImageNet",
        "pretrained": False,
        "freeze_backbone": True,
        "feature_dim": 768,
        "num_patch_tokens": 196,
    }
    cache_dir = tmp_path / "vit_cache"
    device = torch.device("cpu")

    encoder = ViTEncoder(embed_dim=256, pretrained=False, freeze_backbone=True)
    encoder.eval()

    summary = extract_memmap_features(
        encoder=encoder,
        manifest=manifests["train"],
        cache_dir=cache_dir,
        split_name="train",
        config=cfg,
        device=device,
        batch_size=2,
        dtype_str="float16",
        flush_every_batches=1,
    )
    assert summary["status"] == "extracted"
    assert summary["num_images"] == 4
    assert summary["shape"] == [4, 196, 768]

    with pytest.raises(ValueError):
        extract_memmap_features(encoder, manifests["val"], cache_dir, "test", cfg, device)

    reused = extract_memmap_features(
        encoder, manifests["train"], cache_dir, "train", cfg, device, batch_size=2, dtype_str="float16"
    )
    assert reused["status"] == "reused"

    expected_fp = build_cache_fingerprint(cfg, manifests["train"], dtype_str="float16")
    valid, _ = validate_memmap_cache(cache_dir, "train", expected_fp)
    assert valid is True

    store = MemmapFeatureStore(cache_dir, "train")
    try:
        assert len(store) == 4
        assert manifests["train"][0]["image_id"] in store
        sample_tensor = store[manifests["train"][0]["image_id"]]
        assert tuple(sample_tensor.shape) == (196, 768)
        assert sample_tensor.dtype == torch.float16

        equiv = verify_memmap_vs_online(
            encoder, manifests["train"], store, cfg, device, num_samples=4
        )
        assert equiv["passed"] is True
    finally:
        store.close()

    stale_cfg = _mini_config(tmp_path)
    stale_cfg["encoder"] = dict(cfg["encoder"])
    stale_cfg["data"]["image_size"] = 256
    stale_fp = build_cache_fingerprint(stale_cfg, manifests["train"], dtype_str="float16")
    stale_valid, _ = validate_memmap_cache(cache_dir, "train", stale_fp)
    assert stale_valid is False
