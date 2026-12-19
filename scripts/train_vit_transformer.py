"""CLI script for Phase 7B verification and Phase 7C ViT-Transformer training."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.data.dataset import create_dataloaders
from src.data.feature_cache import (
    CachedFeatureEvalDataset,
    CachedFeaturePairDataset,
    MemmapFeatureStore,
    build_cache_fingerprint,
    cached_feature_eval_collate_fn,
    cached_feature_pair_collate_fn,
    extract_memmap_features,
    validate_memmap_cache,
    verify_memmap_vs_online,
)
from src.data.preprocessing import PAD_ID, Vocabulary
from src.data.splits import load_split_manifest
from src.models.vit_captioner import build_vit_captioner_from_config
from src.training.losses import CaptionCrossEntropyLoss
from src.training.trainer import (
    EarlyStoppingState,
    fit_captioner,
    load_checkpoint,
    save_checkpoint_atomic,
    train_one_epoch,
)
from src.utils.config import load_config, resolve_device, set_seed


def _build_vit_training_loaders(
    manifests: dict[str, list[dict[str, Any]]],
    vocab: Vocabulary,
    config: dict[str, Any],
    use_cache: bool,
    batch_size: int,
    device: torch.device,
) -> tuple[DataLoader, DataLoader, DataLoader, list[MemmapFeatureStore]]:
    if not use_cache:
        loaders = create_dataloaders(manifests, vocab, config, batch_size_override=batch_size)
        return loaders["train"], loaders["val_loss"], loaders["val_eval"], []

    cache_dir = Path(config["paths"].get("feature_cache_dir", "data/processed/features/vit_b16"))
    dtype_str = str(config["training"].get("feature_cache_dtype", "float16"))

    train_fp = build_cache_fingerprint(config, manifests["train"], dtype_str=dtype_str)
    val_fp = build_cache_fingerprint(config, manifests["val"], dtype_str=dtype_str)

    for split_name, fp in (("train", train_fp), ("val", val_fp)):
        valid, reason = validate_memmap_cache(cache_dir, split_name, fp)
        if not valid:
            raise RuntimeError(f"ViT memmap cache invalid for '{split_name}': {reason}")

    train_store = MemmapFeatureStore(cache_dir, "train")
    val_store = MemmapFeatureStore(cache_dir, "val")

    max_len = int(config["data"]["max_caption_length"])
    num_workers = int(config["hardware"].get("num_workers", 0))
    pin_memory = bool(config["hardware"].get("pin_memory", True)) and device.type == "cuda"

    train_ds = CachedFeaturePairDataset(manifests["train"], train_store, vocab, max_len)
    val_loss_ds = CachedFeaturePairDataset(manifests["val"], val_store, vocab, max_len)
    val_eval_ds = CachedFeatureEvalDataset(manifests["val"], val_store)

    common = {"batch_size": batch_size, "num_workers": num_workers, "pin_memory": pin_memory}
    train_loader = DataLoader(
        train_ds, shuffle=True, collate_fn=cached_feature_pair_collate_fn, **common
    )
    val_loss_loader = DataLoader(
        val_loss_ds, shuffle=False, collate_fn=cached_feature_pair_collate_fn, **common
    )
    val_eval_loader = DataLoader(
        val_eval_ds, shuffle=False, collate_fn=cached_feature_eval_collate_fn, **common
    )
    return train_loader, val_loss_loader, val_eval_loader, [train_store, val_store]


def run_vit_pretraining_verification(
    config: dict[str, Any],
    manifests: dict[str, list[dict[str, Any]]],
    vocab: Vocabulary,
    device: torch.device,
    use_cache: bool,
    batch_size: int,
) -> dict[str, Any]:
    """Execute Phase 7B pre-training checks using temporary checkpoints."""
    set_seed(int(config["project"]["seed"]))
    cache_dir = Path(config["paths"].get("feature_cache_dir", "data/processed/features/vit_b16"))
    dtype_str = str(config["training"].get("feature_cache_dtype", "float16"))
    use_amp = bool(config["training"].get("use_amp", True))

    model = build_vit_captioner_from_config(config, vocab_size=len(vocab)).to(device)
    report: dict[str, Any] = {
        "device": str(device),
        "use_cache": use_cache,
        "batch_size": batch_size,
        "grad_accum_steps": int(config["training"]["grad_accum_steps"]),
    }

    if use_cache:
        for split_name in ("train", "val"):
            fp = build_cache_fingerprint(config, manifests[split_name], dtype_str=dtype_str)
            valid, reason = validate_memmap_cache(cache_dir, split_name, fp)
            if not valid:
                raise RuntimeError(f"ViT feature cache invalid for '{split_name}': {reason}")
        train_store = MemmapFeatureStore(cache_dir, "train")
        val_store = MemmapFeatureStore(cache_dir, "val")
        try:
            report["cache_integrity"] = {"train": "valid", "val": "valid"}
            report["equivalence"] = {
                "train": verify_memmap_vs_online(
                    model.encoder, manifests["train"], train_store, config, device, num_samples=8
                ),
                "val": verify_memmap_vs_online(
                    model.encoder, manifests["val"], val_store, config, device, num_samples=8
                ),
            }
        finally:
            train_store.close()
            val_store.close()

        if not (
            report["equivalence"]["train"]["passed"] and report["equivalence"]["val"]["passed"]
        ):
            raise RuntimeError("Cached vs online ViT feature equivalence check failed.")

    train_loader, _, _, stores = _build_vit_training_loaders(
        manifests, vocab, config, use_cache=use_cache, batch_size=batch_size, device=device
    )
    try:
        smoke_batches = []
        for idx, batch in enumerate(train_loader):
            smoke_batches.append(batch)
            if idx >= 7:
                break

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=float(config["training"]["learning_rate"]),
            weight_decay=float(config["training"]["weight_decay"]),
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2
        )
        scaler = torch.amp.GradScaler("cuda", enabled=bool(use_amp and device.type == "cuda"))
        criterion = CaptionCrossEntropyLoss(pad_id=PAD_ID)

        backbone_before = next(model.encoder.backbone.parameters()).detach().clone()
        proj_before = model.encoder.projection.weight.detach().clone()
        fc_before = model.decoder.fc_out.weight.detach().clone()

        smoke_metrics = train_one_epoch(
            model=model,
            train_loader=smoke_batches,  # type: ignore[arg-type]
            optimizer=optimizer,
            criterion=criterion,
            scaler=scaler,
            device=device,
            grad_accum_steps=int(config["training"]["grad_accum_steps"]),
            grad_clip_norm=float(config["training"]["grad_clip_norm"]),
            use_amp=use_amp,
            show_progress=False,
        )

        backbone_changed = not torch.equal(
            next(model.encoder.backbone.parameters()).detach(), backbone_before
        )
        proj_changed = not torch.equal(model.encoder.projection.weight.detach(), proj_before)
        fc_changed = not torch.equal(model.decoder.fc_out.weight.detach(), fc_before)
        if backbone_changed or not (proj_changed and fc_changed):
            raise RuntimeError(
                f"Weight update check failed: backbone_changed={backbone_changed}, "
                f"proj_changed={proj_changed}, fc_changed={fc_changed}"
            )

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_ckpt = Path(tmp_dir) / "vit_smoke.pth"
            es = EarlyStoppingState(patience=5, best_val_loss=smoke_metrics["train_loss"])
            save_checkpoint_atomic(
                tmp_ckpt,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=1,
                early_stopping=es,
                history=[{"epoch": 1, "val_loss": smoke_metrics["train_loss"]}],
                config=config,
                vocab=vocab,
            )
            reloaded = build_vit_captioner_from_config(
                config, vocab_size=len(vocab), pretrained_override=False
            ).to(device)
            reloaded_opt = torch.optim.AdamW(
                [p for p in reloaded.parameters() if p.requires_grad], lr=0.0003
            )
            ckpt_loaded = load_checkpoint(tmp_ckpt, reloaded, optimizer=reloaded_opt, map_location=device)
            if ckpt_loaded["epoch"] != 1 or not torch.equal(
                reloaded.decoder.fc_out.weight.detach(), model.decoder.fc_out.weight.detach()
            ):
                raise RuntimeError("ViT checkpoint save/resume verification failed.")

        # Small-subset overfitting sanity check (2 batches / 16 samples over 30 steps)
        overfit_model = build_vit_captioner_from_config(
            config, vocab_size=len(vocab), pretrained_override=False
        ).to(device)
        overfit_opt = torch.optim.AdamW(
            [p for p in overfit_model.parameters() if p.requires_grad], lr=0.001
        )
        overfit_scaler = torch.amp.GradScaler("cuda", enabled=bool(use_amp and device.type == "cuda"))
        tiny_batches = smoke_batches[:2]
        overfit_losses: list[float] = []
        for _ in range(30):
            res = train_one_epoch(
                model=overfit_model,
                train_loader=tiny_batches,  # type: ignore[arg-type]
                optimizer=overfit_opt,
                criterion=criterion,
                scaler=overfit_scaler,
                device=device,
                grad_accum_steps=1,
                grad_clip_norm=1.0,
                use_amp=use_amp,
                show_progress=False,
            )
            overfit_losses.append(round(res["train_loss"], 4))

        if overfit_losses[-1] >= overfit_losses[0]:
            raise RuntimeError(
                f"ViT overfitting sanity check failed: {overfit_losses[0]} -> {overfit_losses[-1]}"
            )

        report["smoke_step"] = {
            "loss": round(smoke_metrics["train_loss"], 4),
            "optimizer_steps": smoke_metrics["optimizer_steps"],
            "trainable_weights_changed": True,
            "frozen_backbone_unchanged": True,
            "peak_allocated_mb": smoke_metrics["peak_allocated_mb"],
            "peak_reserved_mb": smoke_metrics["peak_reserved_mb"],
            "checkpoint_save_resume": "passed",
        }
        report["overfit_sanity_check"] = {
            "initial_loss": overfit_losses[0],
            "final_loss": overfit_losses[-1],
            "steps": len(overfit_losses),
            "passed": overfit_losses[-1] < overfit_losses[0] * 0.5,
        }
        return report
    finally:
        for store in stores:
            store.close()


def main() -> int:
    """CLI entrypoint for Phase 7B checks and Phase 7C ViT-Transformer training."""
    parser = argparse.ArgumentParser(description="Train or smoke-test the ViT-Transformer captioner.")
    parser.add_argument("--config", type=Path, default=Path("configs/vit_transformer.yaml"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--use-cache", dest="use_cache", action="store_true", default=None)
    parser.add_argument("--no-cache", dest="use_cache", action="store_false")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--verify-before-train", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(int(config["project"]["seed"]))

    device = resolve_device(args.device or config["hardware"].get("device", "auto"))
    batch_size = int(args.batch_size or config["training"]["batch_size"])
    use_cache = (
        bool(config["training"].get("use_feature_cache", True))
        if args.use_cache is None
        else bool(args.use_cache)
    )

    paths_cfg = config["paths"]
    vocab = Vocabulary.load(Path(paths_cfg["vocab_path"]))
    manifests = {
        "train": load_split_manifest(Path(paths_cfg["train_manifest"])),
        "val": load_split_manifest(Path(paths_cfg["val_manifest"])),
    }

    if use_cache:
        cache_dir = Path(paths_cfg.get("feature_cache_dir", "data/processed/features/vit_b16"))
        dtype_str = str(config["training"].get("feature_cache_dtype", "float16"))
        for split_name in ("train", "val"):
            valid, _ = validate_memmap_cache(
                cache_dir,
                split_name,
                build_cache_fingerprint(config, manifests[split_name], dtype_str=dtype_str),
            )
            if not valid:
                temp_model = build_vit_captioner_from_config(config, vocab_size=len(vocab)).to(device)
                extract_memmap_features(
                    encoder=temp_model.encoder,
                    manifest=manifests[split_name],
                    cache_dir=cache_dir,
                    split_name=split_name,
                    config=config,
                    device=device,
                    batch_size=16,
                    dtype_str=dtype_str,
                )

    if args.smoke_test or args.verify_before_train:
        ver_report = run_vit_pretraining_verification(
            config=config,
            manifests=manifests,
            vocab=vocab,
            device=device,
            use_cache=use_cache,
            batch_size=batch_size,
        )
        ver_path = Path(paths_cfg["outputs_dir"]) / "vit_transformer" / "pretraining_verification.json"
        ver_path.parent.mkdir(parents=True, exist_ok=True)
        ver_path.write_text(json.dumps(ver_report, indent=2), encoding="utf-8")
        print(json.dumps(ver_report, indent=2))
        if args.smoke_test:
            return 0

    train_loader, val_loss_loader, val_eval_loader, stores = _build_vit_training_loaders(
        manifests, vocab, config, use_cache=use_cache, batch_size=batch_size, device=device
    )
    try:
        model = build_vit_captioner_from_config(config, vocab_size=len(vocab)).to(device)
        summary = fit_captioner(
            model=model,
            train_loader=train_loader,
            val_loss_loader=val_loss_loader,
            val_eval_loader=val_eval_loader,
            vocab=vocab,
            config=config,
            device=device,
            checkpoints_dir=Path(paths_cfg["checkpoints_dir"]),
            outputs_dir=Path(paths_cfg["outputs_dir"]) / "vit_transformer" / "training",
            resume_path=args.resume,
            max_epochs_override=args.epochs,
            lr_override=args.lr,
            model_label="ViT-Transformer",
        )
    finally:
        for store in stores:
            store.close()

    summary_path = (
        Path(paths_cfg["outputs_dir"]) / "vit_transformer" / "training" / "training_summary.json"
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Training finished. Best epoch: {summary['best_epoch']} | "
        f"Best val_loss: {summary['best_val_loss']:.4f} | "
        f"Total time: {summary['total_duration_sec']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
