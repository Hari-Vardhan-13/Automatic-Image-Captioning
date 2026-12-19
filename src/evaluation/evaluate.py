"""Model-agnostic evaluation, decoding comparison, benchmarking, and plotting."""

from __future__ import annotations

import json
import textwrap
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import ImageEvalDataset, build_image_transforms, image_eval_collate_fn
from src.data.preprocessing import Vocabulary
from src.evaluation.metrics import evaluate_caption_metrics, strip_special_tokens
from src.inference.predictor import CaptionPredictor, load_cnn_lstm_checkpoint
from src.training.trainer import compute_vocab_fingerprint

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def evaluate_model_on_split(
    model: torch.nn.Module,
    manifest: Sequence[dict[str, Any]],
    vocab: Vocabulary,
    config: dict[str, Any],
    device: torch.device,
    method: str = "greedy",
    beam_width: int = 3,
    max_length: int = 30,
    length_penalty: float = 0.7,
    batch_size: int = 16,
    expected_count: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run end-to-end image caption evaluation on a split manifest.

    Verifies unique image counts (no skipped or duplicated images) and evaluates
    generated captions against all five original reference captions.
    """
    method_norm = method.lower().strip()
    if method_norm not in ("greedy", "beam"):
        raise ValueError(f"Unsupported decoding method: {method}")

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
        batch_size=batch_size if method_norm == "greedy" else 1,
        shuffle=False,
        num_workers=int(config.get("hardware", {}).get("num_workers", 0)),
        pin_memory=(device.type == "cuda"),
        collate_fn=image_eval_collate_fn,
    )

    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    predictions: list[str] = []
    references_per_image: list[list[str]] = []
    prediction_records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    _sync_cuda(device)
    start_time = time.perf_counter()

    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"Eval ({method_norm}" + (f"-b{beam_width}" if method_norm == "beam" else "") + ")", unit="batch"):
            images = batch["images"].to(device, non_blocking=True)
            if method_norm == "greedy":
                token_seqs = model.generate_greedy(images, max_length=max_length)
            else:
                token_seqs = [
                    model.generate_beam(
                        images,
                        beam_width=beam_width,
                        max_length=max_length,
                        length_penalty=length_penalty,
                    )
                ]

            for img_id, token_ids, refs in zip(
                batch["image_ids"], token_seqs, batch["reference_captions"]
            ):
                if img_id in seen_ids:
                    raise ValueError(f"Duplicate image ID encountered during evaluation: {img_id}")
                seen_ids.add(img_id)

                caption = strip_special_tokens(vocab.decode(token_ids, skip_special_tokens=True))
                predictions.append(caption)
                references_per_image.append(list(refs))
                prediction_records.append(
                    {
                        "image_id": img_id,
                        "predicted_caption": caption,
                        "token_ids": token_ids,
                        "reference_captions": list(refs),
                    }
                )

    _sync_cuda(device)
    duration_sec = round(time.perf_counter() - start_time, 2)

    if expected_count is not None and len(seen_ids) != expected_count:
        raise ValueError(
            f"Expected {expected_count} unique images, evaluated {len(seen_ids)}."
        )

    metrics = evaluate_caption_metrics(predictions, references_per_image)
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

    summary = {
        "method": method_norm,
        "beam_width": beam_width if method_norm == "beam" else None,
        "max_length": max_length,
        "length_penalty": length_penalty if method_norm == "beam" else None,
        "num_unique_images": len(seen_ids),
        "duration_sec": duration_sec,
        "avg_latency_ms_per_image": round((duration_sec * 1000.0) / len(seen_ids), 2),
        "gpu_peak_allocated_mb": peak_alloc_mb,
        "gpu_peak_reserved_mb": peak_reserved_mb,
        **metrics,
    }
    return summary, prediction_records


def compare_decoding_on_validation(
    model: torch.nn.Module,
    val_manifest: Sequence[dict[str, Any]],
    vocab: Vocabulary,
    config: dict[str, Any],
    device: torch.device,
    max_length: int = 30,
    length_penalty: float = 0.7,
) -> tuple[list[dict[str, Any]], int]:
    """Compare greedy, beam=3, and beam=5 on validation split and select best beam width."""
    candidates = [
        ("greedy", 1),
        ("beam", 3),
        ("beam", 5),
    ]
    results: list[dict[str, Any]] = []
    for method, bw in candidates:
        summary, _ = evaluate_model_on_split(
            model=model,
            manifest=val_manifest,
            vocab=vocab,
            config=config,
            device=device,
            method=method,
            beam_width=bw,
            max_length=max_length,
            length_penalty=length_penalty,
            batch_size=16,
            expected_count=len(val_manifest),
        )
        results.append(summary)

    # Select best beam width strictly using validation BLEU-4 (tie-break by METEOR, ROUGE-L).
    beam_results = [r for r in results if r["method"] == "beam"]
    best_beam = max(
        beam_results,
        key=lambda r: (r["bleu_4"], r["meteor"], r["rouge_l"]),
    )
    selected_beam_width = int(best_beam["beam_width"])
    return results, selected_beam_width


def benchmark_inference_latency(
    checkpoint_path: Path,
    vocab_path: Path,
    sample_image_paths: Sequence[Path],
    beam_width: int = 3,
    max_length: int = 30,
    length_penalty: float = 0.7,
    warmup_runs: int = 5,
) -> dict[str, Any]:
    """Benchmark end-to-end single-image inference across CPU/GPU and greedy/beam."""
    devices_to_test = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    scenarios: list[dict[str, Any]] = []

    for dev_str in devices_to_test:
        predictor = CaptionPredictor(
            checkpoint_path=checkpoint_path,
            vocab_path=vocab_path,
            device=dev_str,
        )
        for method in ("greedy", "beam"):
            bw = beam_width if method == "beam" else None

            # Warm-up runs
            for idx in range(min(warmup_runs, len(sample_image_paths))):
                predictor.predict_image(
                    sample_image_paths[idx],
                    method=method,
                    beam_width=bw,
                    max_length=max_length,
                    length_penalty=length_penalty,
                )

            if predictor.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(predictor.device)

            prep_times: list[float] = []
            gen_times: list[float] = []
            total_times: list[float] = []

            for img_path in sample_image_paths:
                res = predictor.predict_image(
                    img_path,
                    method=method,
                    beam_width=bw,
                    max_length=max_length,
                    length_penalty=length_penalty,
                )
                prep_times.append(res.preprocess_time_ms)
                gen_times.append(res.inference_time_ms)
                total_times.append(res.total_time_ms)

            total_arr = np.array(total_times, dtype=np.float64)
            gen_arr = np.array(gen_times, dtype=np.float64)
            prep_arr = np.array(prep_times, dtype=np.float64)
            mean_total_ms = float(total_arr.mean())

            entry: dict[str, Any] = {
                "device": dev_str,
                "method": method,
                "beam_width": bw,
                "num_images": len(sample_image_paths),
                "warmup_runs": min(warmup_runs, len(sample_image_paths)),
                "model_load_time_ms": predictor.load_time_ms,
                "preprocess_mean_ms": round(float(prep_arr.mean()), 2),
                "generation_mean_ms": round(float(gen_arr.mean()), 2),
                "total_mean_ms": round(mean_total_ms, 2),
                "total_median_ms": round(float(np.median(total_arr)), 2),
                "total_p95_ms": round(float(np.percentile(total_arr, 95)), 2),
                "images_per_sec": round(1000.0 / mean_total_ms, 2) if mean_total_ms > 0 else 0.0,
                "gpu_peak_allocated_mb": (
                    round(torch.cuda.max_memory_allocated(predictor.device) / (1024**2), 2)
                    if predictor.device.type == "cuda"
                    else 0.0
                ),
                "gpu_peak_reserved_mb": (
                    round(torch.cuda.max_memory_reserved(predictor.device) / (1024**2), 2)
                    if predictor.device.type == "cuda"
                    else 0.0
                ),
            }
            scenarios.append(entry)

    return {
        "note": "End-to-end single-image inference from disk (excludes cached-feature shortcuts).",
        "num_benchmark_images": len(sample_image_paths),
        "max_length": max_length,
        "beam_width": beam_width,
        "scenarios": scenarios,
    }


def export_evaluation_charts(
    val_comparison: list[dict[str, Any]],
    test_results: list[dict[str, Any]],
    benchmark_report: dict[str, Any],
    test_predictions_greedy: list[dict[str, Any]],
    test_predictions_beam: list[dict[str, Any]],
    output_dir: Path,
) -> dict[str, str]:
    """Generate evaluation charts under ``outputs/cnn_lstm/evaluation/``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    metric_keys = ["bleu_1_pct", "bleu_2_pct", "bleu_3_pct", "bleu_4_pct", "meteor_pct", "rouge_l_pct"]
    metric_labels = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L"]

    # 1. Validation Decoding Comparison Chart
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(metric_labels))
    width = 0.25
    for idx, res in enumerate(val_comparison):
        label = (
            "Greedy"
            if res["method"] == "greedy"
            else f"Beam (w={res['beam_width']})"
        )
        vals = [res[k] for k in metric_keys]
        ax.bar(x + (idx - 1) * width, vals, width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylabel("Score (%)")
    ax.set_title("Validation Split Decoding Strategy Comparison", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    p1 = output_dir / "decoding_comparison.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    paths["decoding_comparison_png"] = str(p1)

    # 2. Held-out Test Metrics Chart (Greedy vs Selected Beam)
    fig, ax = plt.subplots(figsize=(9.5, 5))
    width = 0.34
    for idx, res in enumerate(test_results):
        label = (
            "Greedy"
            if res["method"] == "greedy"
            else f"Beam (w={res['beam_width']})"
        )
        vals = [res[k] for k in metric_keys]
        bars = ax.bar(x + (idx - 0.5) * width, vals, width, label=label)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.6,
                f"{v:.1f}",
                ha="center",
                fontsize=8,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, max(max(r[k] for k in metric_keys) for r in test_results) + 8)
    ax.set_title("Held-Out Test Metrics (1,000 Images): Greedy vs. Beam Search", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    p2 = output_dir / "evaluation_metrics.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    paths["evaluation_metrics_png"] = str(p2)

    # 3. Inference Latency Chart (CPU vs GPU, Greedy vs Beam)
    scenarios = benchmark_report["scenarios"]
    labels = [
        f"{s['device'].upper()}\n{'Greedy' if s['method'] == 'greedy' else 'Beam w=' + str(s['beam_width'])}"
        for s in scenarios
    ]
    means = [s["total_mean_ms"] for s in scenarios]
    p95s = [s["total_p95_ms"] for s in scenarios]
    sx = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.bar(sx - 0.18, means, 0.35, label="Mean Latency (ms)", color="#3b82f6")
    ax.bar(sx + 0.18, p95s, 0.35, label="P95 Latency (ms)", color="#f59e0b")
    for i, (m, p95) in enumerate(zip(means, p95s)):
        ax.text(i - 0.18, m + 1.0, f"{m:.1f}", ha="center", fontsize=8)
        ax.text(i + 0.18, p95 + 1.0, f"{p95:.1f}", ha="center", fontsize=8)
    ax.set_xticks(sx)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Latency (ms / image)")
    ax.set_title("End-to-End Single-Image Inference Latency", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    p3 = output_dir / "inference_latency.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    paths["inference_latency_png"] = str(p3)

    # 4. Generated vs Reference Caption Length Distribution
    greedy_lens = [len(r["predicted_caption"].split()) for r in test_predictions_greedy]
    beam_lens = [len(r["predicted_caption"].split()) for r in test_predictions_beam]
    ref_lens = [
        len(ref.split())
        for r in test_predictions_beam
        for ref in r["reference_captions"]
    ]
    fig, ax = plt.subplots(figsize=(9, 5))
    max_bin = max(max(greedy_lens), max(beam_lens), max(ref_lens)) + 2
    bins = range(1, max_bin)
    ax.hist(ref_lens, bins=bins, density=True, alpha=0.45, label="Human References (5x)", color="#94a3b8")
    ax.hist(greedy_lens, bins=bins, density=True, histtype="step", linewidth=2, label="Greedy Predictions", color="#2563eb")
    ax.hist(beam_lens, bins=bins, density=True, histtype="step", linewidth=2, label="Beam Predictions", color="#10b981")
    ax.set_title("Test Caption Word Length Distribution", fontsize=13, fontweight="bold")
    ax.set_xlabel("Word Count")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(alpha=0.25)
    p4 = output_dir / "caption_length_distribution.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    paths["caption_length_distribution_png"] = str(p4)

    return paths


def save_qualitative_grid(
    records: Sequence[dict[str, Any]],
    images_dir: Path,
    output_path: Path,
    title: str = "CNN-LSTM Test Predictions vs. Ground-Truth References",
) -> Path:
    """Save a visual grid of images annotated with predicted and reference captions."""
    n = len(records)
    cols = 3
    rows = max(1, (n + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(16, 5.5 * rows))
    axes_list = list(np.atleast_1d(axes).flat)

    for ax, rec in zip(axes_list, records):
        img_path = images_dir / rec["image_id"]
        with Image.open(img_path) as img:
            ax.imshow(img.convert("RGB"))
        pred_line = textwrap.fill(f"Pred: {rec['predicted_caption']}", width=44)
        ref_line = textwrap.fill(f"Ref1: {rec['reference_captions'][0]}", width=44)
        tag = f"[{rec.get('category', 'sample')}] " if "category" in rec else ""
        ax.set_title(f"{tag}{rec['image_id']}\n{pred_line}\n{ref_line}", fontsize=8.5, loc="left")
        ax.axis("off")

    for ax in axes_list[n:]:
        ax.axis("off")

    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.965])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_full_evaluation_pipeline(
    checkpoint_path: Path,
    output_dir: Path,
    vocab_path: Path | None = None,
    device_pref: str = "auto",
    benchmark_images: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Task 3 (val comparison), Task 4 (test eval), Task 7 (benchmark), and Task 9 exports."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, vocab, payload, device = load_cnn_lstm_checkpoint(
        checkpoint_path=checkpoint_path,
        vocab_path=vocab_path,
        device=device_pref,
    )
    config = payload["config"]
    paths_cfg = config["paths"]

    val_manifest = json.loads(Path(paths_cfg["val_manifest"]).read_text(encoding="utf-8"))
    test_manifest = json.loads(Path(paths_cfg["test_manifest"]).read_text(encoding="utf-8"))

    max_len = int(config.get("decoding", {}).get("max_gen_length", 30))
    length_penalty = float(config.get("decoding", {}).get("length_penalty", 0.7))

    # 1. Validation decoding comparison (greedy vs beam=3 vs beam=5)
    val_comparison, selected_beam_width = compare_decoding_on_validation(
        model=model,
        val_manifest=val_manifest,
        vocab=vocab,
        config=config,
        device=device,
        max_length=max_len,
        length_penalty=length_penalty,
    )
    val_df = pd.DataFrame(
        [
            {
                "method": r["method"],
                "beam_width": r["beam_width"],
                "bleu_1": r["bleu_1"],
                "bleu_2": r["bleu_2"],
                "bleu_3": r["bleu_3"],
                "bleu_4": r["bleu_4"],
                "meteor": r["meteor"],
                "rouge_l": r["rouge_l"],
                "bleu_1_pct": r["bleu_1_pct"],
                "bleu_2_pct": r["bleu_2_pct"],
                "bleu_3_pct": r["bleu_3_pct"],
                "bleu_4_pct": r["bleu_4_pct"],
                "meteor_pct": r["meteor_pct"],
                "rouge_l_pct": r["rouge_l_pct"],
                "avg_caption_length_words": r["diagnostics"]["avg_caption_length_words"],
                "consecutive_repeat_rate_pct": r["diagnostics"]["consecutive_repeat_rate_pct"],
                "repeated_bigram_rate_pct": r["diagnostics"]["repeated_bigram_rate_pct"],
                "duration_sec": r["duration_sec"],
                "avg_latency_ms_per_image": r["avg_latency_ms_per_image"],
            }
            for r in val_comparison
        ]
    )
    val_csv_path = output_dir / "validation_decoding_comparison.csv"
    val_df.to_csv(val_csv_path, index=False)

    # 2. Held-out test evaluation (1,000 images) using greedy and selected beam width
    greedy_bs = int(config.get("dataloader", {}).get("batch_size", 16))
    test_greedy_summary, test_greedy_preds = evaluate_model_on_split(
        model=model,
        manifest=test_manifest,
        vocab=vocab,
        config=config,
        device=device,
        method="greedy",
        beam_width=1,
        max_length=max_len,
        length_penalty=length_penalty,
        batch_size=greedy_bs,
        expected_count=1000,
    )
    test_beam_summary, test_beam_preds = evaluate_model_on_split(
        model=model,
        manifest=test_manifest,
        vocab=vocab,
        config=config,
        device=device,
        method="beam",
        beam_width=selected_beam_width,
        max_length=max_len,
        length_penalty=length_penalty,
        batch_size=1,
        expected_count=1000,
    )

    greedy_preds_path = output_dir / "test_predictions_greedy.json"
    beam_preds_path = output_dir / "test_predictions_beam.json"
    greedy_preds_path.write_text(json.dumps(test_greedy_preds, indent=2), encoding="utf-8")
    beam_preds_path.write_text(json.dumps(test_beam_preds, indent=2), encoding="utf-8")

    test_results = [test_greedy_summary, test_beam_summary]
    metrics_df = pd.DataFrame(
        [
            {
                "split": "test",
                "method": r["method"],
                "beam_width": r["beam_width"],
                "num_unique_images": r["num_unique_images"],
                "bleu_1": r["bleu_1"],
                "bleu_2": r["bleu_2"],
                "bleu_3": r["bleu_3"],
                "bleu_4": r["bleu_4"],
                "meteor": r["meteor"],
                "rouge_l": r["rouge_l"],
                "bleu_1_pct": r["bleu_1_pct"],
                "bleu_2_pct": r["bleu_2_pct"],
                "bleu_3_pct": r["bleu_3_pct"],
                "bleu_4_pct": r["bleu_4_pct"],
                "meteor_pct": r["meteor_pct"],
                "rouge_l_pct": r["rouge_l_pct"],
                "avg_caption_length_words": r["diagnostics"]["avg_caption_length_words"],
                "consecutive_repeat_rate_pct": r["diagnostics"]["consecutive_repeat_rate_pct"],
                "repeated_bigram_rate_pct": r["diagnostics"]["repeated_bigram_rate_pct"],
                "duration_sec": r["duration_sec"],
                "gpu_peak_allocated_mb": r["gpu_peak_allocated_mb"],
                "gpu_peak_reserved_mb": r["gpu_peak_reserved_mb"],
            }
            for r in test_results
        ]
    )
    metrics_csv_path = output_dir / "evaluation_metrics.csv"
    metrics_df.to_csv(metrics_csv_path, index=False)

    # 3. Inference Latency Benchmark on a fixed validation image subset
    rng = np.random.default_rng(seed)
    bench_indices = sorted(
        rng.choice(len(val_manifest), size=min(benchmark_images, len(val_manifest)), replace=False)
    )
    sample_image_paths = [Path(val_manifest[i]["image_path"]) for i in bench_indices]
    resolved_vocab_path = Path(vocab_path or paths_cfg["vocab_path"])

    # Free GPU memory from evaluation model before benchmark loads fresh predictors
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    benchmark_report = benchmark_inference_latency(
        checkpoint_path=Path(checkpoint_path),
        vocab_path=resolved_vocab_path,
        sample_image_paths=sample_image_paths,
        beam_width=selected_beam_width,
        max_length=max_len,
        length_penalty=length_penalty,
        warmup_runs=5,
    )
    bench_path = output_dir / "inference_benchmark.json"
    bench_path.write_text(json.dumps(benchmark_report, indent=2), encoding="utf-8")

    # 4. Generate quantitative charts
    chart_paths = export_evaluation_charts(
        val_comparison=val_comparison,
        test_results=test_results,
        benchmark_report=benchmark_report,
        test_predictions_greedy=test_greedy_preds,
        test_predictions_beam=test_beam_preds,
        output_dir=output_dir,
    )

    # Reload model briefly to report exact parameter counts cleanly
    eval_model, _, _, _ = load_cnn_lstm_checkpoint(
        checkpoint_path=checkpoint_path, vocab_path=resolved_vocab_path, device="cpu"
    )
    param_counts = eval_model.parameter_counts()

    summary = {
        "checkpoint": {
            "path": str(checkpoint_path),
            "epoch": int(payload.get("epoch", -1)),
            "best_val_loss": float(payload.get("best_val_loss", -1.0)),
            "file_size_bytes": Path(checkpoint_path).stat().st_size,
            "file_size_mb": round(Path(checkpoint_path).stat().st_size / (1024**2), 2),
        },
        "model_parameters": param_counts,
        "vocab_fingerprint": compute_vocab_fingerprint(vocab),
        "config": config,
        "selected_beam_width_from_val": selected_beam_width,
        "validation_decoding_comparison": val_comparison,
        "test_evaluation": {
            "greedy": test_greedy_summary,
            "beam": test_beam_summary,
        },
        "inference_benchmark": benchmark_report,
        "artifacts": {
            "validation_decoding_comparison_csv": str(val_csv_path),
            "evaluation_metrics_csv": str(metrics_csv_path),
            "test_predictions_greedy_json": str(greedy_preds_path),
            "test_predictions_beam_json": str(beam_preds_path),
            "inference_benchmark_json": str(bench_path),
            **chart_paths,
        },
    }
    summary_path = output_dir / "evaluation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
