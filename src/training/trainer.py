"""Training, validation, atomic checkpointing, early stopping, and plotting utilities."""

from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import matplotlib
import numpy as np
import pandas as pd
import torch
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.preprocessing import PAD_ID, Vocabulary, tokenize_caption
from src.training.losses import CaptionCrossEntropyLoss

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass
class EarlyStoppingState:
    """Tracks validation loss improvements for early stopping."""

    patience: int = 5
    best_val_loss: float = float("inf")
    counter: int = 0
    should_stop: bool = False

    def step(self, val_loss: float) -> bool:
        """Update state with ``val_loss`` and return True if this is a new best."""
        if val_loss < self.best_val_loss:
            self.best_val_loss = float(val_loss)
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False


def iter_batch_windows(loader: DataLoader, grad_accum_steps: int) -> Iterator[list[dict[str, Any]]]:
    """Yield consecutive windows of up to ``grad_accum_steps`` batches."""
    if grad_accum_steps < 1:
        raise ValueError(f"grad_accum_steps must be >= 1, got {grad_accum_steps}")
    window: list[dict[str, Any]] = []
    for batch in loader:
        window.append(batch)
        if len(window) == grad_accum_steps:
            yield window
            window = []
    if window:
        yield window


def compute_vocab_fingerprint(vocab: Vocabulary) -> dict[str, Any]:
    """Compute a deterministic fingerprint of vocabulary contents."""
    hasher = hashlib.sha256("\n".join(vocab.itos).encode("utf-8"))
    return {"vocab_size": len(vocab), "sha256": hasher.hexdigest()}


def _capture_rng_states() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_states(rng_states: dict[str, Any] | None) -> None:
    if not rng_states:
        return
    if "python" in rng_states:
        random.setstate(rng_states["python"])
    if "numpy" in rng_states:
        np.random.set_state(rng_states["numpy"])
    if "torch" in rng_states:
        torch.set_rng_state(rng_states["torch"].cpu())
    if torch.cuda.is_available() and "cuda" in rng_states:
        torch.cuda.set_rng_state_all([s.cpu() for s in rng_states["cuda"]])


def save_checkpoint_atomic(
    checkpoint_path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    scaler: torch.amp.GradScaler,
    epoch: int,
    early_stopping: EarlyStoppingState,
    history: list[dict[str, Any]],
    config: dict[str, Any],
    vocab: Vocabulary,
) -> Path:
    """Atomically write a full training checkpoint to disk."""
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")

    payload = {
        "epoch": int(epoch),
        "best_val_loss": float(early_stopping.best_val_loss),
        "early_stopping_state": asdict(early_stopping),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "history": history,
        "config": config,
        "vocab_info": compute_vocab_fingerprint(vocab),
        "rng_states": _capture_rng_states(),
    }
    torch.save(payload, tmp_path)
    tmp_path.replace(checkpoint_path)
    return checkpoint_path


def load_checkpoint(
    checkpoint_path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau | None = None,
    scaler: torch.amp.GradScaler | None = None,
    map_location: torch.device | str = "cpu",
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Load a checkpoint and restore model, optimizer, scheduler, scaler, and RNG states."""
    payload = torch.load(Path(checkpoint_path), map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in payload:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if scaler is not None and "scaler_state_dict" in payload:
        scaler.load_state_dict(payload["scaler_state_dict"])
    if restore_rng and "rng_states" in payload:
        _restore_rng_states(payload["rng_states"])
    return payload


def _forward_batch(
    model: torch.nn.Module,
    batch: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    caption_ids = batch["caption_ids"].to(device, non_blocking=True)
    targets = caption_ids[:, 1:]
    if "features" in batch:
        features = batch["features"].to(device, non_blocking=True)
        logits = model.forward_from_features(features, caption_ids)
    else:
        images = batch["images"].to(device, non_blocking=True)
        logits = model(images, caption_ids)
    assert isinstance(logits, torch.Tensor)
    return logits, targets


def train_one_epoch(
    model: torch.nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: CaptionCrossEntropyLoss,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    grad_accum_steps: int = 2,
    grad_clip_norm: float = 1.0,
    use_amp: bool = True,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Run one training epoch with exact token-weighted gradient accumulation."""
    model.train()
    amp_enabled = bool(use_amp and device.type == "cuda")
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    optimizer.zero_grad(set_to_none=True)
    total_loss_sum = 0.0
    total_tokens = 0
    optimizer_steps = 0

    total_windows = (len(train_loader) + grad_accum_steps - 1) // grad_accum_steps
    windows = iter_batch_windows(train_loader, grad_accum_steps)
    iterator = tqdm(windows, total=total_windows, desc="Train", leave=False) if show_progress else windows

    for window in iterator:
        window_valid_tokens = sum(
            int((b["caption_ids"][:, 1:] != PAD_ID).sum().item()) for b in window
        )
        if window_valid_tokens == 0:
            continue

        for micro_batch in window:
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits, targets = _forward_batch(model, micro_batch, device)
                loss_mean, n_tokens = criterion.compute_with_token_count(logits, targets)
                # Exact token-weighted scaling so micro-batches sum to the true window mean.
                scaled_loss = loss_mean * (n_tokens / window_valid_tokens)

            scaler.scale(scaled_loss).backward()
            total_loss_sum += float(loss_mean.detach().item()) * n_tokens
            total_tokens += n_tokens

        scaler.unscale_(optimizer)
        if grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        optimizer_steps += 1

    avg_loss = total_loss_sum / total_tokens if total_tokens > 0 else 0.0
    peak_alloc_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
        if device.type == "cuda"
        else 0.0
    )
    peak_reserved_mb = (
        round(torch.cuda.max_memory_reserved(device) / (1024**2), 2)
        if device.type == "cuda"
        else 0.0
    )

    return {
        "train_loss": avg_loss,
        "train_tokens": total_tokens,
        "optimizer_steps": optimizer_steps,
        "peak_allocated_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_reserved_mb,
    }


def evaluate_val_loss(
    model: torch.nn.Module,
    val_loader: DataLoader,
    criterion: CaptionCrossEntropyLoss,
    device: torch.device,
    use_amp: bool = True,
    show_progress: bool = False,
) -> dict[str, Any]:
    """Compute token-weighted validation loss across all validation caption pairs."""
    was_training = model.training
    model.eval()
    amp_enabled = bool(use_amp and device.type == "cuda")
    total_loss_sum = 0.0
    total_tokens = 0

    iterator = tqdm(val_loader, desc="Val Loss", leave=False) if show_progress else val_loader
    try:
        with torch.inference_mode():
            for batch in iterator:
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    logits, targets = _forward_batch(model, batch, device)
                    loss_mean, n_tokens = criterion.compute_with_token_count(logits, targets)
                total_loss_sum += float(loss_mean.item()) * n_tokens
                total_tokens += n_tokens
    finally:
        model.train(was_training)

    val_loss = total_loss_sum / total_tokens if total_tokens > 0 else 0.0
    return {"val_loss": val_loss, "val_tokens": total_tokens}


def evaluate_val_bleu4_and_samples(
    model: torch.nn.Module,
    val_eval_loader: DataLoader,
    vocab: Vocabulary,
    device: torch.device,
    max_gen_length: int = 30,
    num_samples: int = 5,
) -> tuple[float, list[dict[str, Any]]]:
    """Generate greedy validation captions and compute NLTK corpus BLEU-4.

    Uses ``tokenize_caption`` for both generated captions and all 5 reference
    captions, with ``SmoothingFunction().method1``.
    """
    was_training = model.training
    model.eval()
    references_corpus: list[list[list[str]]] = []
    hypotheses_corpus: list[list[str]] = []
    sample_records: list[dict[str, Any]] = []

    try:
        with torch.inference_mode():
            for batch in val_eval_loader:
                if "features" in batch:
                    feats = batch["features"].to(device, non_blocking=True)
                    pred_ids_list = model.generate_greedy_from_features(
                        feats, max_length=max_gen_length
                    )
                else:
                    imgs = batch["images"].to(device, non_blocking=True)
                    pred_ids_list = model.generate_greedy(imgs, max_length=max_gen_length)

                for img_id, pred_ids, refs in zip(
                    batch["image_ids"], pred_ids_list, batch["reference_captions"]
                ):
                    pred_text = vocab.decode(pred_ids, skip_special_tokens=True)
                    hyp_tokens = tokenize_caption(pred_text)
                    ref_tokens_list = [tokenize_caption(r) for r in refs]

                    hypotheses_corpus.append(hyp_tokens)
                    references_corpus.append(ref_tokens_list)

                    if len(sample_records) < num_samples:
                        sample_records.append(
                            {
                                "image_id": img_id,
                                "predicted_greedy": pred_text,
                                "references": list(refs),
                            }
                        )
    finally:
        model.train(was_training)

    smoother = SmoothingFunction().method1
    bleu4 = float(
        corpus_bleu(
            references_corpus,
            hypotheses_corpus,
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=smoother,
        )
    )
    return bleu4, sample_records


def export_training_artifacts(
    history: list[dict[str, Any]],
    validation_samples_by_epoch: list[dict[str, Any]],
    output_dir: Path,
    model_label: str = "CNN-LSTM",
) -> dict[str, str]:
    """Save training CSV/JSON history, sample captions, and training plots."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, str] = {}

    df = pd.DataFrame(history)
    csv_path = output_dir / "training_history.csv"
    json_path = output_dir / "training_history.json"
    samples_path = output_dir / "validation_samples.json"

    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    samples_path.write_text(
        json.dumps(validation_samples_by_epoch, indent=2), encoding="utf-8"
    )
    artifacts["training_history_csv"] = str(csv_path)
    artifacts["training_history_json"] = str(json_path)
    artifacts["validation_samples_json"] = str(samples_path)

    if df.empty:
        return artifacts

    epochs = df["epoch"]

    # 1. Train & Validation Loss Curves
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(epochs, df["train_loss"], marker="o", label="Train Loss", linewidth=2)
    ax.plot(epochs, df["val_loss"], marker="s", label="Validation Loss", linewidth=2)
    best_idx = int(df["val_loss"].idxmin())
    ax.scatter(
        [df.loc[best_idx, "epoch"]],
        [df.loc[best_idx, "val_loss"]],
        color="#ef4444",
        s=90,
        zorder=5,
        label=f"Best Val Loss ({df.loc[best_idx, 'val_loss']:.4f} @ ep {int(df.loc[best_idx, 'epoch'])})",
    )
    ax.set_title(f"{model_label} Training vs. Validation Loss", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Token-Weighted Cross-Entropy Loss")
    ax.grid(alpha=0.25)
    ax.legend()
    loss_plot = output_dir / "loss_curves.png"
    fig.tight_layout()
    fig.savefig(loss_plot, dpi=150)
    plt.close(fig)
    artifacts["loss_curves_png"] = str(loss_plot)

    # 2. Learning Rate Schedule
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(epochs, df["lr"], marker="o", color="#8b5cf6", linewidth=2)
    ax.set_title("Learning Rate vs. Epoch", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.grid(alpha=0.25)
    lr_plot = output_dir / "learning_rate_curve.png"
    fig.tight_layout()
    fig.savefig(lr_plot, dpi=150)
    plt.close(fig)
    artifacts["learning_rate_curve_png"] = str(lr_plot)

    # 3. Epoch Duration
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(epochs, df["epoch_duration_sec"], color="#0ea5e9", alpha=0.85)
    ax.set_title("Epoch Duration (Seconds)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Duration (s)")
    ax.grid(axis="y", alpha=0.25)
    dur_plot = output_dir / "epoch_duration.png"
    fig.tight_layout()
    fig.savefig(dur_plot, dpi=150)
    plt.close(fig)
    artifacts["epoch_duration_png"] = str(dur_plot)

    # 4. GPU Memory Consumption
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.plot(epochs, df["peak_allocated_mb"], marker="o", label="Peak Allocated (MB)", linewidth=2)
    ax.plot(epochs, df["peak_reserved_mb"], marker="s", label="Peak Reserved (MB)", linewidth=2)
    ax.set_title("GPU Peak Memory per Epoch", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Memory (MB)")
    ax.grid(alpha=0.25)
    ax.legend()
    mem_plot = output_dir / "gpu_memory.png"
    fig.tight_layout()
    fig.savefig(mem_plot, dpi=150)
    plt.close(fig)
    artifacts["gpu_memory_png"] = str(mem_plot)

    # 5. Validation BLEU-4 Curve (if recorded)
    if "val_bleu4" in df.columns and df["val_bleu4"].notna().any():
        bleu_df = df[df["val_bleu4"].notna()]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(bleu_df["epoch"], bleu_df["val_bleu4"] * 100.0, marker="o", color="#10b981", linewidth=2)
        ax.set_title("Validation Greedy BLEU-4 (%) vs. Epoch", fontsize=13, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Corpus BLEU-4 (%)")
        ax.grid(alpha=0.25)
        bleu_plot = output_dir / "val_bleu4_curve.png"
        fig.tight_layout()
        fig.savefig(bleu_plot, dpi=150)
        plt.close(fig)
        artifacts["val_bleu4_curve_png"] = str(bleu_plot)

    return artifacts


def fit_captioner(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loss_loader: DataLoader,
    val_eval_loader: DataLoader | None,
    vocab: Vocabulary,
    config: dict[str, Any],
    device: torch.device,
    checkpoints_dir: Path,
    outputs_dir: Path,
    resume_path: Path | None = None,
    max_epochs_override: int | None = None,
    lr_override: float | None = None,
    model_label: str = "CNN-LSTM",
) -> dict[str, Any]:
    """Full training loop with ReduceLROnPlateau, early stopping, and resume support."""
    train_cfg = config["training"]
    sched_cfg = train_cfg["scheduler"]
    dec_cfg = config["decoding"]

    lr = float(lr_override if lr_override is not None else train_cfg["learning_rate"])
    weight_decay = float(train_cfg["weight_decay"])
    max_epochs = int(max_epochs_override if max_epochs_override is not None else train_cfg["max_epochs"])
    grad_accum_steps = int(train_cfg["grad_accum_steps"])
    grad_clip_norm = float(train_cfg["grad_clip_norm"])
    use_amp = bool(train_cfg.get("use_amp", True))
    patience = int(train_cfg["early_stopping_patience"])
    eval_bleu_every = int(train_cfg.get("eval_bleu_every_n_epochs", 1))
    max_gen_length = int(dec_cfg.get("max_gen_length", 30))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(sched_cfg["factor"]),
        patience=int(sched_cfg["patience"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=bool(use_amp and device.type == "cuda"))
    criterion = CaptionCrossEntropyLoss(
        pad_id=PAD_ID,
        label_smoothing=float(config["loss"].get("label_smoothing", 0.0)),
    )

    early_stopping = EarlyStoppingState(patience=patience)
    history: list[dict[str, Any]] = []
    validation_samples_by_epoch: list[dict[str, Any]] = []
    start_epoch = 1

    if resume_path is not None:
        ckpt = load_checkpoint(
            resume_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            map_location=device,
            restore_rng=True,
        )
        start_epoch = int(ckpt["epoch"]) + 1
        es_dict = ckpt.get("early_stopping_state", {})
        early_stopping = EarlyStoppingState(
            patience=int(es_dict.get("patience", patience)),
            best_val_loss=float(es_dict.get("best_val_loss", ckpt.get("best_val_loss", float("inf")))),
            counter=int(es_dict.get("counter", 0)),
            should_stop=bool(es_dict.get("should_stop", False)),
        )
        history = list(ckpt.get("history", []))

    checkpoints_dir = Path(checkpoints_dir)
    best_ckpt_path = checkpoints_dir / "best_model.pth"
    latest_ckpt_path = checkpoints_dir / "latest_model.pth"

    total_start = time.perf_counter()
    best_epoch = int(min(history, key=lambda r: r["val_loss"])["epoch"]) if history else 0

    for epoch in range(start_epoch, max_epochs + 1):
        epoch_start = time.perf_counter()

        train_metrics = train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            scaler=scaler,
            device=device,
            grad_accum_steps=grad_accum_steps,
            grad_clip_norm=grad_clip_norm,
            use_amp=use_amp,
            show_progress=True,
        )
        val_metrics = evaluate_val_loss(
            model=model,
            val_loader=val_loss_loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            show_progress=False,
        )

        val_bleu4: float | None = None
        if val_eval_loader is not None and eval_bleu_every > 0 and (epoch % eval_bleu_every == 0):
            val_bleu4, sample_preds = evaluate_val_bleu4_and_samples(
                model=model,
                val_eval_loader=val_eval_loader,
                vocab=vocab,
                device=device,
                max_gen_length=max_gen_length,
                num_samples=5,
            )
            validation_samples_by_epoch.append({"epoch": epoch, "samples": sample_preds})

        current_lr = float(optimizer.param_groups[0]["lr"])
        val_loss = float(val_metrics["val_loss"])
        scheduler.step(val_loss)
        next_lr = float(optimizer.param_groups[0]["lr"])

        is_best = early_stopping.step(val_loss)
        if is_best:
            best_epoch = epoch

        epoch_duration = round(time.perf_counter() - epoch_start, 2)
        record = {
            "epoch": epoch,
            "train_loss": round(float(train_metrics["train_loss"]), 4),
            "val_loss": round(val_loss, 4),
            "val_bleu4": round(val_bleu4, 4) if val_bleu4 is not None else None,
            "lr": current_lr,
            "next_lr": next_lr,
            "epoch_duration_sec": epoch_duration,
            "peak_allocated_mb": train_metrics["peak_allocated_mb"],
            "peak_reserved_mb": train_metrics["peak_reserved_mb"],
            "is_best": is_best,
            "early_stop_counter": early_stopping.counter,
        }
        history.append(record)

        bleu_str = f" | val_bleu4={val_bleu4 * 100:.2f}%" if val_bleu4 is not None else ""
        print(
            f"[Epoch {epoch:02d}/{max_epochs:02d}] "
            f"train_loss={record['train_loss']:.4f} | val_loss={record['val_loss']:.4f}"
            f"{bleu_str} | lr={current_lr:.6g} | time={epoch_duration:.1f}s "
            f"| vram_alloc={record['peak_allocated_mb']:.1f}MB"
            + (" [BEST]" if is_best else "")
        )

        save_checkpoint_atomic(
            latest_ckpt_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            early_stopping=early_stopping,
            history=history,
            config=config,
            vocab=vocab,
        )
        if is_best:
            save_checkpoint_atomic(
                best_ckpt_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                early_stopping=early_stopping,
                history=history,
                config=config,
                vocab=vocab,
            )

        if early_stopping.should_stop:
            print(f"Early stopping triggered at epoch {epoch} (patience={early_stopping.patience}).")
            break

    total_duration_sec = round(time.perf_counter() - total_start, 2)
    artifacts = export_training_artifacts(
        history=history,
        validation_samples_by_epoch=validation_samples_by_epoch,
        output_dir=outputs_dir,
        model_label=model_label,
    )

    return {
        "best_epoch": best_epoch,
        "best_val_loss": round(float(early_stopping.best_val_loss), 4),
        "epochs_completed": len(history),
        "stopped_early": early_stopping.should_stop,
        "total_duration_sec": total_duration_sec,
        "best_checkpoint": str(best_ckpt_path),
        "latest_checkpoint": str(latest_ckpt_path),
        "history": history,
        "artifacts": artifacts,
        "validation_samples": validation_samples_by_epoch,
    }


fit_cnn_lstm = fit_captioner
