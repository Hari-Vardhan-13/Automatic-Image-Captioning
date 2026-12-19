"""Unit and integration tests for Phase 8 comparative performance analysis."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from src.evaluation.compare import (
    build_paired_qualitative_cases,
    compute_epoch_timing_stats,
    compute_metric_deltas,
    load_and_validate_model_artifacts,
    paired_bootstrap_corpus_bleu4,
    run_comparative_analysis,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _write_synthetic_model_dir(
    root: Path,
    arch: str,
    best_epoch: int,
    num_epochs: int,
    epoch_durations: list[float],
    greedy_bleu4: float,
    beam_bleu4: float,
    preds_greedy: list[dict],
    preds_beam: list[dict],
    vocab_sha: str = "abc123",
) -> tuple[Path, Path]:
    tr_dir = root / "training"
    ev_dir = root / "evaluation"
    tr_dir.mkdir(parents=True, exist_ok=True)
    ev_dir.mkdir(parents=True, exist_ok=True)

    history = [
        {
            "epoch": idx + 1,
            "train_loss": 3.5 - 0.1 * idx,
            "val_loss": 3.2 - 0.05 * idx,
            "val_bleu4": 0.15 + 0.01 * idx,
            "lr": 0.0003 if arch == "vit_transformer" else 0.001,
            "next_lr": 0.0003 if arch == "vit_transformer" else 0.001,
            "epoch_duration_sec": epoch_durations[idx],
            "peak_allocated_mb": 200.0 if arch == "cnn_lstm" else 400.0,
            "peak_reserved_mb": 250.0 if arch == "cnn_lstm" else 480.0,
            "is_best": (idx + 1) == best_epoch,
            "early_stop_counter": 0,
        }
        for idx in range(num_epochs)
    ]
    ts = {
        "best_epoch": best_epoch,
        "best_val_loss": history[best_epoch - 1]["val_loss"],
        "epochs_completed": num_epochs,
        "stopped_early": arch == "cnn_lstm",
        "total_duration_sec": round(sum(epoch_durations), 2),
        "history": history,
    }
    (tr_dir / "training_summary.json").write_text(json.dumps(ts), encoding="utf-8")
    (tr_dir / "training_history.json").write_text(json.dumps(history), encoding="utf-8")
    csv_lines = ["epoch,train_loss,val_loss,val_bleu4,lr,epoch_duration_sec,peak_allocated_mb"]
    for h in history:
        csv_lines.append(
            f"{h['epoch']},{h['train_loss']},{h['val_loss']},{h['val_bleu4']},{h['lr']},{h['epoch_duration_sec']},{h['peak_allocated_mb']}"
        )
    (tr_dir / "training_history.csv").write_text("\n".join(csv_lines), encoding="utf-8")

    benchmark = {
        "num_benchmark_images": 32,
        "max_length": 30,
        "beam_width": 3,
        "scenarios": [
            {"device": "cpu", "method": "greedy", "total_mean_ms": 100.0, "total_p95_ms": 120.0, "images_per_sec": 10.0, "gpu_peak_allocated_mb": 0.0},
            {"device": "cpu", "method": "beam", "total_mean_ms": 150.0, "total_p95_ms": 180.0, "images_per_sec": 6.67, "gpu_peak_allocated_mb": 0.0},
            {"device": "cuda", "method": "greedy", "total_mean_ms": 40.0, "total_p95_ms": 50.0, "images_per_sec": 25.0, "gpu_peak_allocated_mb": 130.0},
            {"device": "cuda", "method": "beam", "total_mean_ms": 55.0, "total_p95_ms": 70.0, "images_per_sec": 18.18, "gpu_peak_allocated_mb": 130.0},
        ],
    }
    backbone = "resnet50" if arch == "cnn_lstm" else "vit_b_16"
    es = {
        "checkpoint": {"epoch": best_epoch, "file_size_mb": 140.0 if arch == "cnn_lstm" else 370.0, "file_size_bytes": 140_000_000},
        "model_parameters": {"total": 28_000_000 if arch == "cnn_lstm" else 89_000_000, "trainable": 5_000_000, "frozen": 23_000_000},
        "vocab_fingerprint": {"vocab_size": 3478, "sha256": vocab_sha},
        "config": {
            "encoder": {"backbone": backbone},
            "decoder": {"hidden_dim": 512, "num_layers": 2, "num_heads": 4, "ffn_dim": 1024},
            "training": {"batch_size": 16 if arch == "cnn_lstm" else 8, "grad_accum_steps": 2 if arch == "cnn_lstm" else 4, "learning_rate": 0.001 if arch == "cnn_lstm" else 0.0003},
        },
        "selected_beam_width_from_val": 3,
        "validation_decoding_comparison": [],
        "test_evaluation": {
            "beam": {
                "bleu_4_pct": beam_bleu4,
                "metric_settings": {"tokenizer": "src.data.preprocessing.tokenize_caption"},
            }
        },
        "inference_benchmark": benchmark,
    }
    (ev_dir / "evaluation_summary.json").write_text(json.dumps(es), encoding="utf-8")
    (ev_dir / "inference_benchmark.json").write_text(json.dumps(benchmark), encoding="utf-8")
    (ev_dir / "validation_decoding_comparison.csv").write_text(
        f"method,beam_width,bleu_4_pct\ngreedy,,{greedy_bleu4}\nbeam,3,{beam_bleu4}\n",
        encoding="utf-8",
    )
    (ev_dir / "evaluation_metrics.csv").write_text(
        "\n".join(
            [
                "split,method,bleu_1_pct,bleu_2_pct,bleu_3_pct,bleu_4_pct,meteor_pct,rouge_l_pct,avg_caption_length_words,repeated_bigram_rate_pct",
                f"test,greedy,57.0,39.0,26.0,{greedy_bleu4},38.0,42.0,10.0,8.0",
                f"test,beam,59.0,41.0,28.0,{beam_bleu4},39.5,43.0,10.2,3.0",
            ]
        ),
        encoding="utf-8",
    )
    (ev_dir / "test_predictions_greedy.json").write_text(json.dumps(preds_greedy), encoding="utf-8")
    (ev_dir / "test_predictions_beam.json").write_text(json.dumps(preds_beam), encoding="utf-8")
    return tr_dir, ev_dir


def test_metric_deltas_timing_stats_and_invalid_artifacts(tmp_path: Path) -> None:
    """Verify percentage-point/relative calculations, anomaly detection, and schema validation."""
    delta = compute_metric_deltas(19.61, 23.23, is_percentage_metric=True)
    assert delta["abs_diff"] == pytest.approx(3.62, abs=1e-6)
    assert delta["relative_change_pct"] == pytest.approx(18.46, abs=1e-2)
    assert delta["abs_diff_unit"] == "percentage_points"

    zero_base = compute_metric_deltas(0.0, 5.0, is_percentage_metric=True)
    assert zero_base["relative_change_pct"] is None

    hist = [
        {"epoch": 1, "epoch_duration_sec": 150.0},
        {"epoch": 2, "epoch_duration_sec": 160.0},
        {"epoch": 3, "epoch_duration_sec": 2672.99},
        {"epoch": 4, "epoch_duration_sec": 155.0},
    ]
    timing = compute_epoch_timing_stats(hist, anomaly_multiplier=5.0)
    assert len(timing["anomalous_epochs"]) == 1
    assert timing["anomalous_epochs"][0]["epoch"] == 3
    assert timing["excluding_anomalous_epochs"]["num_epochs"] == 3
    assert timing["excluding_anomalous_epochs"]["mean_sec"] == pytest.approx(155.0, abs=1e-6)

    with pytest.raises(FileNotFoundError):
        load_and_validate_model_artifacts("cnn_lstm", tmp_path / "missing", tmp_path / "missing_ev")

    bad_tr = tmp_path / "bad_tr"
    bad_ev = tmp_path / "bad_ev"
    bad_tr.mkdir()
    bad_ev.mkdir()
    (bad_tr / "training_summary.json").write_text("{bad json", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON"):
        load_and_validate_model_artifacts("cnn_lstm", bad_tr, bad_ev)


def test_paired_bootstrap_reproducible_selection_and_end_to_end_export(tmp_path: Path) -> None:
    """Verify paired bootstrap CIs, reproducible image sampling, and synthetic full comparison export."""
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    refs = [
        "a black dog runs in the park today",
        "a black dog runs across green grass in a park",
        "the black dog runs fast through the park",
        "black dog running in the park",
        "a dark dog runs through a grassy park",
    ]
    cnn_preds = []
    vit_preds = []
    for i in range(6):
        img_id = f"img_{i}.jpg"
        Image.new("RGB", (64, 64), color=(20 * i, 100, 150)).save(img_dir / img_id)
        cnn_preds.append({"image_id": img_id, "predicted_caption": "a dog runs in park", "reference_captions": refs})
        vit_preds.append(
            {
                "image_id": img_id,
                "predicted_caption": "a black dog runs in the park",
                "reference_captions": refs,
            }
        )

    boot1 = paired_bootstrap_corpus_bleu4(cnn_preds, vit_preds, n_bootstrap=100, seed=42)
    boot2 = paired_bootstrap_corpus_bleu4(cnn_preds, vit_preds, n_bootstrap=100, seed=42)
    assert boot1 == boot2
    assert boot1["paired_diff_vit_minus_cnn_pp"]["point_pct"] > 0.0

    sel1 = build_paired_qualitative_cases(cnn_preds, vit_preds, cnn_preds, vit_preds, seed=42, random_count=4)
    sel2 = build_paired_qualitative_cases(cnn_preds, vit_preds, cnn_preds, vit_preds, seed=42, random_count=4)
    assert [r["image_id"] for r in sel1] == [r["image_id"] for r in sel2]
    assert len(sel1) == 4

    cnn_tr, cnn_ev = _write_synthetic_model_dir(
        tmp_path / "cnn", "cnn_lstm", best_epoch=2, num_epochs=3, epoch_durations=[30.0, 32.0, 31.0],
        greedy_bleu4=17.5, beam_bleu4=19.6, preds_greedy=cnn_preds, preds_beam=cnn_preds
    )
    vit_tr, vit_ev = _write_synthetic_model_dir(
        tmp_path / "vit", "vit_transformer", best_epoch=3, num_epochs=4, epoch_durations=[150.0, 160.0, 1000.0, 155.0],
        greedy_bleu4=21.1, beam_bleu4=23.2, preds_greedy=vit_preds, preds_beam=vit_preds
    )

    out_dir = tmp_path / "comparison_out"
    summary = run_comparative_analysis(
        cnn_training_dir=cnn_tr,
        cnn_eval_dir=cnn_ev,
        vit_training_dir=vit_tr,
        vit_eval_dir=vit_ev,
        cnn_cache_report=None,
        vit_cache_report=None,
        processed_dir=None,
        images_dir=img_dir,
        output_dir=out_dir,
        n_bootstrap=50,
        seed=42,
    )
    assert summary["experimental_integrity"]["all_checks_passed"] is True
    for expected_name in (
        "comparison_summary.json",
        "model_comparison.csv",
        "caption_metrics_comparison.csv",
        "computational_efficiency.csv",
        "training_time_analysis.csv",
        "comparative_analysis.md",
        "caption_quality_comparison.png",
        "validation_loss_comparison.png",
        "epoch_duration_analysis.png",
        "qualitative_comparison.png",
    ):
        assert (out_dir / expected_name).is_file()


def test_real_phase8_comparison_artifacts_integrity() -> None:
    """Verify real generated outputs/comparison/ files match experimental integrity rules."""
    summary_path = PROJECT_ROOT / "outputs" / "comparison" / "comparison_summary.json"
    if not summary_path.is_file():
        pytest.skip("Real Phase 8 comparison outputs not generated yet.")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["experimental_integrity"]["all_checks_passed"] is True
    assert summary["training_summary"]["cnn_lstm"]["best_epoch"] == 6
    assert summary["test_metrics"]["beam"]["bleu_4_pct"]["cnn_lstm"] == pytest.approx(19.61, abs=1e-6)
    assert len(summary["qualitative_comparison"]) >= 20
    vit_anom = summary["efficiency"]["vit_transformer"]["epoch_timing"]["anomalous_epochs"]
    assert any(a["epoch"] == 16 for a in vit_anom)
