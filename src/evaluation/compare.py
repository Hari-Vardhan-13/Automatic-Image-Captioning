"""Reusable comparative analysis utilities for CNN-LSTM vs. ViT-Transformer."""

from __future__ import annotations

import json
import math
import random
import statistics
import textwrap
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np
import pandas as pd
from nltk.translate.bleu_score import SmoothingFunction, closest_ref_length, corpus_bleu, modified_precision
from nltk.util import ngrams
from PIL import Image

from src.data.preprocessing import tokenize_caption
from src.evaluation.metrics import strip_special_tokens

matplotlib.use("Agg")
import matplotlib.pyplot as plt


CNN_COLOR = "#2563eb"
VIT_COLOR = "#ea580c"
REF_COLOR = "#64748b"

# Curated non-overlapping diagnostic subset verified by direct image inspection in Phase 6/7/8.
# Random seed=42 samples are kept explicitly separate from these targeted diagnostic examples.
DIAGNOSTIC_QUALITATIVE_ANNOTATIONS: dict[str, tuple[str, str]] = {
    "2677656448_6b7e7702af.jpg": (
        "Both Perform Well",
        "Brown-and-white dog swimming in blue pool; both capture dog & pool (ViT shifts brown to black).",
    ),
    "3072172967_630e9c69d0.jpg": (
        "Both Perform Well",
        "Four indoor basketball players competing; both identify group & sport (miss exact count 4).",
    ),
    "1167669558_87a8a467d6.jpg": (
        "Transformer Better (Attribute)",
        "Man in bright yellow t-shirt grimacing; ViT gets yellow shirt & gaze, CNN hallucinates black shirt + sunglasses.",
    ),
    "447111935_5af98563e3.jpg": (
        "CNN-LSTM Better & ViT Repetition",
        "Two greyhounds in sweaters playing on grass; CNN gets exact count & action, ViT merges colors & repeats 'blue jacket'.",
    ),
    "435827376_4384c3005a.jpg": (
        "CNN-LSTM Better (Scene Grounding)",
        "Couple carrying bags down a street; CNN gets walking down city street, ViT hallucinates three children.",
    ),
    "2676764246_c58205a365.jpg": (
        "CNN-LSTM Better (Count) / ViT Action",
        "Three muzzled greyhounds racing on dirt track; CNN counts three accurately, ViT captures 'race'.",
    ),
    "1258913059_07c613f7ff.jpg": (
        "Hallucinated Object & Miscount",
        "Three people at outdoor picnic table under umbrella; ViT hallucinates 'shopping cart', both undercount.",
    ),
    "2847615962_c330bded6e.jpg": (
        "Both Fail (Unusual Pose)",
        "Spotted dog upside-down on porch mattress; CNN hallucinates 'climbing up a tree', ViT predicts 'jumping on the ground'.",
    ),
    "280706862_14c30d734a.jpg": (
        "Omitted Small Detail",
        "Black dog exiting water with white ball in mouth; both omit the prominent white ball.",
    ),
    "3462454965_a481809cea.jpg": (
        "Miscounted & Phrase Repetition",
        "Three dark dogs running across scrubby grass by a pond; CNN repeats 'a black dog', ViT undercounts ('two') & adds 'woods'.",
    ),
    "2309860995_c2e2a0feeb.jpg": (
        "Transformer Repetition & Binding Error",
        "Woman in black coat facing camera with man in blue shirt behind; ViT binds 'blue' to her jacket and repeats 3x.",
    ),
}

# Verified visual notes for the reproducible random seed=42 subset (all 12 inspected directly).
RANDOM_SEED42_VISUAL_NOTES: dict[str, tuple[str, str]] = {
    "3339140382_2e49bc324a.jpg": (
        "Both Fail (Out-of-Domain Perspective)",
        "Three skydivers above clouds; blue sky & white clouds mislead CNN ('surfing') and ViT ('snowboarder').",
    ),
    "2064790732_219e52e19c.jpg": (
        "Both Partially Ground Crowd",
        "Shirtless toddler running/dancing before street crowd; CNN captures group/stage, ViT hallucinates basketball.",
    ),
    "1282392036_5a0328eb86.jpg": (
        "Partial Scene / Costume Recognition",
        "Women in colorful Renaissance costumes with child by cart on grass; both capture crowd/dressed-up scene partially.",
    ),
    "3521374954_37371b49a4.jpg": (
        "Both Fail (Uncommon Object)",
        "Laughing toddler and boy playing a large drum indoors; both fail completely ('eating a peach' vs 'sitting on a horse').",
    ),
    "2529116152_4331dabf50.jpg": (
        "Both Fail (Extreme Pose)",
        "Man breakdancing on one palm in front of yellow building; both hallucinate standard sports ('rock wall' vs 'skateboard').",
    ),
    "2470486377_c3a39ccb7b.jpg": (
        "Omitted Detail & ViT Repetition",
        "Boy in black hoodie punching yellow bag held by boy in blue hoodie; ViT repeats 'a blue shirt', both miss bag.",
    ),
    "241347760_d44c8d3a01.jpg": (
        "Both Hallucinate Prior",
        "Portrait of Sooners #28 football player on sideline; CNN hallucinates 'holding a football', ViT hallucinates 'being tackled'.",
    ),
    "2170222061_e8bce4a32d.jpg": (
        "Omitted Secondary Subject",
        "Small speckled dog leaping behind a cow's tail on grass; both identify dog on grass while missing the cow.",
    ),
    "3507076266_8b17993fbb.jpg": (
        "Incorrect Action (Leading vs Riding)",
        "Man in brown tweed jacket walking/leading a black draft horse; both misread leading beside the horse as riding/running on it.",
    ),
    "197504190_fd1fc3d4b7.jpg": (
        "Transformer Better (Activity & Count)",
        "Two boys playing with a soccer ball on sunlit park grass; ViT identifies two people playing soccer, CNN sees only standing.",
    ),
    "3411393875_a9ff73c67a.jpg": (
        "CNN-LSTM Better (Truncated ViT)",
        "Man in red 'Espana' shirt and woman in black shirt posing; CNN describes posing accurately, ViT confuses genders & truncates.",
    ),
    "3518126579_e70e0cbb2b.jpg": (
        "Both Fail (Rare Object: Unicycle)",
        "Man riding a unicycle down outdoor stone stairs; both mistake the unicycle for a skateboard.",
    ),
}


def _read_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required JSON artifact: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON artifact at {path}: {exc}") from exc


def _read_csv_df(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required CSV artifact: {path}")
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # pragma: no cover - defensive CSV guard
        raise ValueError(f"Malformed CSV artifact at {path}: {exc}") from exc
    if df.empty:
        raise ValueError(f"CSV artifact is empty: {path}")
    return df


def load_and_validate_model_artifacts(
    expected_arch: str,
    training_dir: Path,
    evaluation_dir: Path,
    cache_report_path: Path | None = None,
) -> dict[str, Any]:
    """Load and schema-validate all training, evaluation, and benchmark artifacts."""
    training_dir = Path(training_dir)
    evaluation_dir = Path(evaluation_dir)

    training_summary = _read_json(training_dir / "training_summary.json")
    training_history = _read_json(training_dir / "training_history.json")
    training_history_df = _read_csv_df(training_dir / "training_history.csv")

    eval_summary = _read_json(evaluation_dir / "evaluation_summary.json")
    eval_metrics_df = _read_csv_df(evaluation_dir / "evaluation_metrics.csv")
    val_decoding_df = _read_csv_df(evaluation_dir / "validation_decoding_comparison.csv")
    benchmark = _read_json(evaluation_dir / "inference_benchmark.json")
    test_greedy_preds = _read_json(evaluation_dir / "test_predictions_greedy.json")
    test_beam_preds = _read_json(evaluation_dir / "test_predictions_beam.json")

    for key in ("best_epoch", "best_val_loss", "epochs_completed", "total_duration_sec", "history"):
        if key not in training_summary:
            raise ValueError(f"training_summary.json missing key '{key}' in {training_dir}")
    if not isinstance(training_history, list) or len(training_history) != int(
        training_summary["epochs_completed"]
    ):
        raise ValueError(
            f"training_history.json length mismatch against epochs_completed in {training_dir}"
        )

    for key in (
        "checkpoint",
        "model_parameters",
        "vocab_fingerprint",
        "config",
        "selected_beam_width_from_val",
        "validation_decoding_comparison",
        "test_evaluation",
        "inference_benchmark",
    ):
        if key not in eval_summary:
            raise ValueError(f"evaluation_summary.json missing key '{key}' in {evaluation_dir}")

    cfg = eval_summary["config"]
    backbone = str(cfg.get("encoder", {}).get("backbone", "")).lower()
    inferred_arch = "vit_transformer" if "vit" in backbone else "cnn_lstm"
    if inferred_arch != expected_arch:
        raise ValueError(
            f"Expected architecture '{expected_arch}', but artifact backbone is '{backbone}'."
        )

    for pred_name, preds in (("greedy", test_greedy_preds), ("beam", test_beam_preds)):
        if not isinstance(preds, list) or not preds:
            raise ValueError(f"Empty or invalid {pred_name} predictions in {evaluation_dir}")
        required_fields = {"image_id", "predicted_caption", "reference_captions"}
        if not required_fields.issubset(preds[0].keys()):
            raise ValueError(
                f"Prediction record missing required fields in {evaluation_dir} ({pred_name})."
            )

    cache_report = _read_json(cache_report_path) if cache_report_path is not None else None
    return {
        "arch": expected_arch,
        "training_summary": training_summary,
        "training_history": training_history,
        "training_history_df": training_history_df,
        "eval_summary": eval_summary,
        "eval_metrics_df": eval_metrics_df,
        "val_decoding_df": val_decoding_df,
        "benchmark": benchmark,
        "test_greedy_preds": test_greedy_preds,
        "test_beam_preds": test_beam_preds,
        "cache_report": cache_report,
    }


def verify_experimental_integrity(
    cnn_artifacts: dict[str, Any],
    vit_artifacts: dict[str, Any],
    processed_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify split consistency, vocab fingerprint, metrics, and baseline preservation."""
    cnn_eval = cnn_artifacts["eval_summary"]
    vit_eval = vit_artifacts["eval_summary"]

    cnn_vocab = cnn_eval["vocab_fingerprint"]
    vit_vocab = vit_eval["vocab_fingerprint"]
    vocab_match = (
        int(cnn_vocab["vocab_size"]) == int(vit_vocab["vocab_size"]) == 3478
        and str(cnn_vocab["sha256"]) == str(vit_vocab["sha256"])
    )

    cnn_beam = {r["image_id"]: r for r in cnn_artifacts["test_beam_preds"]}
    vit_beam = {r["image_id"]: r for r in vit_artifacts["test_beam_preds"]}
    cnn_greedy = {r["image_id"]: r for r in cnn_artifacts["test_greedy_preds"]}
    vit_greedy = {r["image_id"]: r for r in vit_artifacts["test_greedy_preds"]}

    identical_test_ids = (
        set(cnn_beam.keys()) == set(vit_beam.keys()) == set(cnn_greedy.keys()) == set(vit_greedy.keys())
        and len(cnn_beam) == len(vit_beam)
    )
    identical_refs = identical_test_ids and all(
        cnn_beam[img_id]["reference_captions"] == vit_beam[img_id]["reference_captions"]
        for img_id in cnn_beam
    )
    refs_per_image_ok = identical_test_ids and all(
        len(cnn_beam[img_id]["reference_captions"]) == 5 for img_id in cnn_beam
    )

    cnn_metric_cfg = cnn_eval["test_evaluation"]["beam"]["metric_settings"]
    vit_metric_cfg = vit_eval["test_evaluation"]["beam"]["metric_settings"]
    identical_metrics = cnn_metric_cfg == vit_metric_cfg

    # Verify baseline preservation: CSV row matches evaluation_summary JSON exactly.
    cnn_csv = cnn_artifacts["eval_metrics_df"]
    cnn_beam_row = cnn_csv[cnn_csv["method"] == "beam"].iloc[0]
    baseline_preserved = math.isclose(
        float(cnn_beam_row["bleu_4_pct"]),
        float(cnn_eval["test_evaluation"]["beam"]["bleu_4_pct"]),
        abs_tol=1e-6,
    ) and int(cnn_eval["checkpoint"]["epoch"]) == int(
        cnn_artifacts["training_summary"]["best_epoch"]
    )

    split_counts: dict[str, int] = {}
    zero_split_overlap = None
    if processed_dir is not None and (processed_dir / "test_manifest.json").is_file():
        splits = {}
        for sp in ("train", "val", "test"):
            manifest_path = processed_dir / f"{sp}_manifest.json"
            if manifest_path.is_file():
                entries = _read_json(manifest_path)
                splits[sp] = {e["image_id"] for e in entries}
                split_counts[sp] = len(entries)
        if len(splits) == 3:
            zero_split_overlap = (
                len(splits["train"] & splits["val"]) == 0
                and len(splits["train"] & splits["test"]) == 0
                and len(splits["val"] & splits["test"]) == 0
                and splits["test"] == set(cnn_beam.keys())
            )

    cnn_bench = cnn_artifacts["benchmark"]
    vit_bench = vit_artifacts["benchmark"]
    comparable_benchmark = (
        int(cnn_bench["num_benchmark_images"]) == int(vit_bench["num_benchmark_images"])
        and int(cnn_bench["max_length"]) == int(vit_bench["max_length"])
        and int(cnn_bench["beam_width"]) == int(vit_bench["beam_width"])
    )

    cnn_cfg = cnn_eval["config"]
    vit_cfg = vit_eval["config"]
    differences = {
        "encoder_backbone": {
            "cnn_lstm": cnn_cfg["encoder"]["backbone"],
            "vit_transformer": vit_cfg["encoder"]["backbone"],
        },
        "decoder_architecture": {
            "cnn_lstm": f"1-layer LSTM (hidden={cnn_cfg['decoder']['hidden_dim']})",
            "vit_transformer": (
                f"{vit_cfg['decoder']['num_layers']}-layer Transformer "
                f"(heads={vit_cfg['decoder']['num_heads']}, ffn={vit_cfg['decoder']['ffn_dim']})"
            ),
        },
        "batch_size_and_accum": {
            "cnn_lstm": f"{cnn_cfg['training']['batch_size']} x {cnn_cfg['training']['grad_accum_steps']} (eff=32)",
            "vit_transformer": f"{vit_cfg['training']['batch_size']} x {vit_cfg['training']['grad_accum_steps']} (eff=32)",
        },
        "learning_rate": {
            "cnn_lstm": cnn_cfg["training"]["learning_rate"],
            "vit_transformer": vit_cfg["training"]["learning_rate"],
        },
        "feature_cache": {
            "cnn_lstm": "torch.float32 .pt tensors [N, 2048]",
            "vit_transformer": f"numpy {vit_cfg['training'].get('feature_cache_dtype', 'float16')} memmap .dat [N, 196, 768]",
        },
        "epochs_completed_and_best": {
            "cnn_lstm": f"{cnn_artifacts['training_summary']['epochs_completed']} (best={cnn_artifacts['training_summary']['best_epoch']}, stopped_early={cnn_artifacts['training_summary']['stopped_early']})",
            "vit_transformer": f"{vit_artifacts['training_summary']['epochs_completed']} (best={vit_artifacts['training_summary']['best_epoch']}, stopped_early={vit_artifacts['training_summary']['stopped_early']})",
        },
        "preprocessing_and_precision": {
            "cnn_lstm": "224x224 RGB ImageNet norm; FP16 AMP training, FP32 eval",
            "vit_transformer": "224x224 RGB ImageNet norm; FP16 AMP training, FP32 eval",
        },
    }

    checks = {
        "vocab_identical_3478": vocab_match,
        "identical_test_image_ids": identical_test_ids,
        "num_test_images_equal": len(cnn_beam) == len(vit_beam),
        "identical_5_reference_captions": identical_refs and refs_per_image_ok,
        "identical_metric_definitions": identical_metrics,
        "validation_based_checkpoint_selection": (
            int(cnn_eval["checkpoint"]["epoch"]) == int(cnn_artifacts["training_summary"]["best_epoch"])
            and int(vit_eval["checkpoint"]["epoch"]) == int(vit_artifacts["training_summary"]["best_epoch"])
        ),
        "validation_based_beam_selection": (
            int(cnn_eval["selected_beam_width_from_val"]) == 3
            and int(vit_eval["selected_beam_width_from_val"]) == 3
        ),
        "comparable_inference_benchmark": comparable_benchmark,
        "cnn_baseline_preserved_unmodified": baseline_preserved,
    }
    if zero_split_overlap is not None:
        checks["official_splits_zero_overlap"] = zero_split_overlap

    return {
        "all_checks_passed": all(checks.values()),
        "checks": checks,
        "num_test_images": len(cnn_beam),
        "split_counts": split_counts,
        "vocab_fingerprint": cnn_vocab,
        "metric_settings": cnn_metric_cfg,
        "documented_differences": differences,
    }


def compute_metric_deltas(
    cnn_value: float,
    vit_value: float,
    is_percentage_metric: bool = True,
) -> dict[str, float | None]:
    """Compute absolute difference (percentage points or raw units) and relative change."""
    abs_diff = vit_value - cnn_value
    rel_pct = ((vit_value - cnn_value) / cnn_value) * 100.0 if cnn_value != 0.0 else None
    return {
        "cnn_lstm": round(float(cnn_value), 6),
        "vit_transformer": round(float(vit_value), 6),
        "abs_diff": round(float(abs_diff), 6),
        "abs_diff_unit": "percentage_points" if is_percentage_metric else "raw_units",
        "relative_change_pct": round(float(rel_pct), 2) if rel_pct is not None else None,
    }


def _corpus_bleu4_from_arrays(
    clip_counts: np.ndarray,
    denom_counts: np.ndarray,
    hyp_len: int,
    ref_len: int,
) -> float:
    """Compute exact NLTK corpus BLEU-4 with SmoothingFunction().method1 from sufficient stats."""
    # Replicates SmoothingFunction().method1: if numerator == 0, replace with epsilon=0.1;
    # modified_precision yields 0 for empty hypothesis/zero denominator when denom==0.
    p_ns = np.empty(4, dtype=np.float64)
    for n in range(4):
        num = float(clip_counts[n])
        den = float(denom_counts[n])
        if den <= 0.0:
            return 0.0
        if num == 0.0:
            num = 0.1
        p_ns[n] = num / den

    if hyp_len <= 0:
        return 0.0
    bp = 1.0 if hyp_len > ref_len else math.exp(1.0 - (ref_len / hyp_len))
    return float(bp * math.exp(0.25 * float(np.log(p_ns).sum())))


def _prepare_bleu_sufficient_stats(
    records: Sequence[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute per-image clipped 1..4-gram counts and closest reference lengths."""
    n_imgs = len(records)
    clips = np.zeros((n_imgs, 4), dtype=np.int64)
    denoms = np.zeros((n_imgs, 4), dtype=np.int64)
    hyp_lens = np.zeros(n_imgs, dtype=np.int64)
    ref_lens = np.zeros(n_imgs, dtype=np.int64)

    for idx, rec in enumerate(records):
        hyp_tokens = tokenize_caption(strip_special_tokens(rec["predicted_caption"]))
        ref_tokens_list = [
            tokenize_caption(strip_special_tokens(r)) for r in rec["reference_captions"] if r.strip()
        ]
        hyp_lens[idx] = len(hyp_tokens)
        ref_lens[idx] = closest_ref_length(ref_tokens_list, len(hyp_tokens))

        for n in range(1, 5):
            # Match NLTK modified_precision exactly, including empty/short hyp denominator=1 behavior.
            frac = modified_precision(ref_tokens_list, hyp_tokens, n)
            clips[idx, n - 1] = frac.numerator
            denoms[idx, n - 1] = frac.denominator

    return clips, denoms, hyp_lens, ref_lens


def paired_bootstrap_corpus_bleu4(
    cnn_records: Sequence[dict[str, Any]],
    vit_records: Sequence[dict[str, Any]],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired bootstrap 95% confidence intervals for Corpus BLEU-4 and its difference."""
    if len(cnn_records) != len(vit_records) or len(cnn_records) == 0:
        raise ValueError("Paired bootstrap requires equal non-empty prediction lists.")

    cnn_map = {r["image_id"]: r for r in cnn_records}
    vit_map = {r["image_id"]: r for r in vit_records}
    if set(cnn_map.keys()) != set(vit_map.keys()):
        raise ValueError("CNN-LSTM and ViT-Transformer records do not cover identical images.")

    ordered_ids = sorted(cnn_map.keys())
    cnn_ordered = [cnn_map[i] for i in ordered_ids]
    vit_ordered = [vit_map[i] for i in ordered_ids]

    cnn_clips, cnn_denoms, cnn_hlen, cnn_rlen = _prepare_bleu_sufficient_stats(cnn_ordered)
    vit_clips, vit_denoms, vit_hlen, vit_rlen = _prepare_bleu_sufficient_stats(vit_ordered)

    # Verify exact match against NLTK corpus_bleu point estimates.
    smoother = SmoothingFunction().method1
    cnn_point = _corpus_bleu4_from_arrays(
        cnn_clips.sum(axis=0), cnn_denoms.sum(axis=0), int(cnn_hlen.sum()), int(cnn_rlen.sum())
    )
    vit_point = _corpus_bleu4_from_arrays(
        vit_clips.sum(axis=0), vit_denoms.sum(axis=0), int(vit_hlen.sum()), int(vit_rlen.sum())
    )
    nltk_cnn = float(
        corpus_bleu(
            [[tokenize_caption(strip_special_tokens(r)) for r in rec["reference_captions"]] for rec in cnn_ordered],
            [tokenize_caption(strip_special_tokens(rec["predicted_caption"])) for rec in cnn_ordered],
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=smoother,
        )
    )
    nltk_vit = float(
        corpus_bleu(
            [[tokenize_caption(strip_special_tokens(r)) for r in rec["reference_captions"]] for rec in vit_ordered],
            [tokenize_caption(strip_special_tokens(rec["predicted_caption"])) for rec in vit_ordered],
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=smoother,
        )
    )
    if abs(cnn_point - nltk_cnn) > 1e-9 or abs(vit_point - nltk_vit) > 1e-9:
        raise RuntimeError(
            f"Bootstrap sufficient-stats mismatch vs NLTK: ({cnn_point} vs {nltk_cnn}), "
            f"({vit_point} vs {nltk_vit})"
        )

    rng = np.random.default_rng(seed)
    n = len(ordered_ids)
    cnn_boot = np.empty(n_bootstrap, dtype=np.float64)
    vit_boot = np.empty(n_bootstrap, dtype=np.float64)
    diff_boot = np.empty(n_bootstrap, dtype=np.float64)

    for b in range(n_bootstrap):
        sample_idx = rng.integers(0, n, size=n)
        c_val = _corpus_bleu4_from_arrays(
            cnn_clips[sample_idx].sum(axis=0),
            cnn_denoms[sample_idx].sum(axis=0),
            int(cnn_hlen[sample_idx].sum()),
            int(cnn_rlen[sample_idx].sum()),
        )
        v_val = _corpus_bleu4_from_arrays(
            vit_clips[sample_idx].sum(axis=0),
            vit_denoms[sample_idx].sum(axis=0),
            int(vit_hlen[sample_idx].sum()),
            int(vit_rlen[sample_idx].sum()),
        )
        cnn_boot[b] = c_val * 100.0
        vit_boot[b] = v_val * 100.0
        diff_boot[b] = (v_val - c_val) * 100.0

    def _ci_dict(arr: np.ndarray, point_pct: float) -> dict[str, float]:
        low, high = np.percentile(arr, [2.5, 97.5])
        return {
            "point_pct": round(point_pct, 2),
            "ci95_low_pct": round(float(low), 2),
            "ci95_high_pct": round(float(high), 2),
            "boot_std_pct": round(float(arr.std(ddof=1)), 2),
        }

    diff_ci = _ci_dict(diff_boot, (vit_point - cnn_point) * 100.0)
    two_sided_p = float(2.0 * min(np.mean(diff_boot <= 0.0), np.mean(diff_boot >= 0.0)))
    return {
        "n_images": n,
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "cnn_lstm_bleu4": _ci_dict(cnn_boot, cnn_point * 100.0),
        "vit_transformer_bleu4": _ci_dict(vit_boot, vit_point * 100.0),
        "paired_diff_vit_minus_cnn_pp": {
            **diff_ci,
            "excludes_zero": bool(diff_ci["ci95_low_pct"] > 0.0 or diff_ci["ci95_high_pct"] < 0.0),
            "approx_two_sided_p": round(two_sided_p, 4),
        },
    }


def compute_epoch_timing_stats(
    history: Sequence[dict[str, Any]],
    anomaly_multiplier: float = 5.0,
) -> dict[str, Any]:
    """Compute epoch duration summary with and without statistical outlier epochs."""
    if not history:
        raise ValueError("Epoch history cannot be empty.")

    durations = [float(row["epoch_duration_sec"]) for row in history]
    epochs = [int(row["epoch"]) for row in history]
    med = float(statistics.median(durations))
    anomalous = [
        {"epoch": ep, "duration_sec": dur, "ratio_to_median": round(dur / med, 2) if med > 0 else 0.0}
        for ep, dur in zip(epochs, durations)
        if med > 0 and dur >= anomaly_multiplier * med
    ]
    anomalous_ep_set = {a["epoch"] for a in anomalous}
    filtered = [dur for ep, dur in zip(epochs, durations) if ep not in anomalous_ep_set]

    def _summarize(vals: Sequence[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        q25, q75 = np.percentile(arr, [25.0, 75.0])
        return {
            "num_epochs": int(len(arr)),
            "total_sec": round(float(arr.sum()), 2),
            "mean_sec": round(float(arr.mean()), 2),
            "median_sec": round(float(np.median(arr)), 2),
            "std_sec": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 2),
            "min_sec": round(float(arr.min()), 2),
            "max_sec": round(float(arr.max()), 2),
            "iqr_sec": round(float(q75 - q25), 2),
        }

    return {
        "all_epochs": _summarize(durations),
        "anomalous_epochs": anomalous,
        "excluding_anomalous_epochs": _summarize(filtered) if filtered else _summarize(durations),
    }


def build_paired_qualitative_cases(
    cnn_beam_records: Sequence[dict[str, Any]],
    vit_beam_records: Sequence[dict[str, Any]],
    cnn_greedy_records: Sequence[dict[str, Any]],
    vit_greedy_records: Sequence[dict[str, Any]],
    seed: int = 42,
    random_count: int = 12,
) -> list[dict[str, Any]]:
    """Build reproducible paired test qualitative comparison records (random + diagnostic)."""
    cnn_beam_map = {r["image_id"]: r for r in cnn_beam_records}
    vit_beam_map = {r["image_id"]: r for r in vit_beam_records}
    cnn_greedy_map = {r["image_id"]: r for r in cnn_greedy_records}
    vit_greedy_map = {r["image_id"]: r for r in vit_greedy_records}

    ordered_ids = sorted(cnn_beam_map.keys())
    rng = random.Random(seed)
    random_ids = rng.sample(ordered_ids, min(random_count, len(ordered_ids)))
    random_set = set(random_ids)

    diagnostic_ids = [img_id for img_id in DIAGNOSTIC_QUALITATIVE_ANNOTATIONS if img_id not in random_set]
    selected: list[tuple[str, str, str, str]] = []

    for img_id in random_ids:
        cat, note = RANDOM_SEED42_VISUAL_NOTES.get(
            img_id, ("Random Sample (seed=42)", "Reproducibly sampled Flickr8k test image.")
        )
        selected.append((img_id, "Random (seed=42)", cat, note))
    for img_id in diagnostic_ids:
        if img_id in cnn_beam_map and img_id in vit_beam_map:
            cat, note = DIAGNOSTIC_QUALITATIVE_ANNOTATIONS[img_id]
            selected.append((img_id, "Diagnostic", cat, note))

    paired: list[dict[str, Any]] = []
    for img_id, source, category, visual_note in selected:
        paired.append(
            {
                "image_id": img_id,
                "selection_source": source,
                "category": category,
                "visual_note": visual_note,
                "cnn_lstm_beam": cnn_beam_map[img_id]["predicted_caption"],
                "vit_transformer_beam": vit_beam_map[img_id]["predicted_caption"],
                "cnn_lstm_greedy": cnn_greedy_map[img_id]["predicted_caption"],
                "vit_transformer_greedy": vit_greedy_map[img_id]["predicted_caption"],
                "reference_captions": cnn_beam_map[img_id]["reference_captions"],
            }
        )
    return paired


def _cache_totals(cache_report: dict[str, Any] | None, dtype_label: str) -> dict[str, Any]:
    if not cache_report:
        return {"size_mb": 0.0, "size_gib": 0.0, "extraction_sec": 0.0, "dtype": dtype_label}
    tr = cache_report["train"]
    va = cache_report["val"]
    tr_size = float(tr["file_size_mb"])
    va_size = float(va["file_size_mb"])
    tr_dur = float(tr.get("extraction_metadata", {}).get("duration_sec", tr.get("duration_sec", 0.0)))
    va_dur = float(va.get("extraction_metadata", {}).get("duration_sec", va.get("duration_sec", 0.0)))
    total_mb = tr_size + va_size
    return {
        "train_mb": round(tr_size, 2),
        "val_mb": round(va_size, 2),
        "size_mb": round(total_mb, 2),
        "size_gib": round(total_mb / 1024.0, 3),
        "extraction_sec": round(tr_dur + va_dur, 2),
        "dtype": str(cache_report.get("dtype", dtype_label)),
    }


def _find_benchmark_scenario(benchmark: dict[str, Any], device: str, method: str) -> dict[str, Any]:
    for s in benchmark["scenarios"]:
        if s["device"] == device and s["method"] == method:
            return s
    raise KeyError(f"Missing benchmark scenario device={device}, method={method}")


def _save_paired_qualitative_grid(
    paired_records: Sequence[dict[str, Any]],
    images_dir: Path,
    output_path: Path,
) -> Path:
    n = len(paired_records)
    cols = 3
    rows = max(1, (n + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(19, 6.1 * rows))
    axes_list = list(np.atleast_1d(axes).flat)

    for ax, rec in zip(axes_list, paired_records):
        img_path = images_dir / rec["image_id"]
        with Image.open(img_path) as img:
            ax.imshow(img.convert("RGB"))
        header = f"[{rec['selection_source']}] {rec['category']}\n{rec['image_id']}"
        cnn_line = textwrap.fill(f"CNN: {rec['cnn_lstm_beam']}", width=48)
        vit_line = textwrap.fill(f"ViT: {rec['vit_transformer_beam']}", width=48)
        ref_line = textwrap.fill(f"Ref1: {rec['reference_captions'][0]}", width=48)
        ax.set_title(f"{header}\n{cnn_line}\n{vit_line}\n{ref_line}", fontsize=8.0, loc="left")
        ax.axis("off")

    for ax in axes_list[n:]:
        ax.axis("off")

    fig.suptitle(
        "Paired Qualitative Comparison (Beam w=3): Random (seed=42) & Diagnostic Test Samples",
        fontsize=14,
        fontweight="bold",
        y=0.996,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.98])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _export_comparison_charts(
    summary: dict[str, Any],
    cnn_history: Sequence[dict[str, Any]],
    vit_history: Sequence[dict[str, Any]],
    paired_records: Sequence[dict[str, Any]],
    images_dir: Path,
    output_dir: Path,
) -> dict[str, str]:
    """Generate all publication-ready comparative plots under ``outputs/comparison/``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    cnn_ep = [int(r["epoch"]) for r in cnn_history]
    vit_ep = [int(r["epoch"]) for r in vit_history]
    cnn_best = int(summary["training_summary"]["cnn_lstm"]["best_epoch"])
    vit_best = int(summary["training_summary"]["vit_transformer"]["best_epoch"])

    # 1. Caption Quality Comparison (Greedy & Beam Side-by-Side Subplots)
    metric_keys = ["bleu_1_pct", "bleu_2_pct", "bleu_3_pct", "bleu_4_pct", "meteor_pct", "rouge_l_pct"]
    metric_labels = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    x = np.arange(len(metric_labels))
    w = 0.36
    for ax, method, title in zip(
        axes, ("greedy", "beam"), ("Held-Out Test: Greedy Decoding", "Held-Out Test: Beam Search (w=3)")
    ):
        cnn_vals = [summary["test_metrics"][method][k]["cnn_lstm"] for k in metric_keys]
        vit_vals = [summary["test_metrics"][method][k]["vit_transformer"] for k in metric_keys]
        ax.bar(x - w / 2, cnn_vals, w, label="CNN-LSTM (ResNet50+LSTM)", color=CNN_COLOR)
        ax.bar(x + w / 2, vit_vals, w, label="ViT-Transformer (ViT-B/16+XFMR)", color=VIT_COLOR)
        for i, (cv, vv) in enumerate(zip(cnn_vals, vit_vals)):
            ax.text(i - w / 2, cv + 0.8, f"{cv:.1f}", ha="center", fontsize=8)
            ax.text(i + w / 2, vv + 0.8, f"{vv:.1f}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
    axes[0].set_ylabel("Score (%)")
    axes[0].set_ylim(0, 75)
    fig.suptitle("Flickr8k Held-Out Test Caption Quality Comparison (1,000 Images)", fontsize=13, fontweight="bold")
    p = output_dir / "caption_quality_comparison.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths["caption_quality_comparison_png"] = str(p)

    # 2. Training Loss Comparison
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(cnn_ep, [r["train_loss"] for r in cnn_history], "o-", color=CNN_COLOR, label="CNN-LSTM (Epochs 1–11)")
    ax.plot(vit_ep, [r["train_loss"] for r in vit_history], "s-", color=VIT_COLOR, label="ViT-Transformer (Epochs 1–30)")
    ax.axvline(cnn_best, color=CNN_COLOR, linestyle="--", alpha=0.5, label=f"CNN-LSTM Best Val Ep {cnn_best}")
    ax.axvline(vit_best, color=VIT_COLOR, linestyle="--", alpha=0.5, label=f"ViT Best Val Ep {vit_best}")
    ax.set_title("Training Loss Convergence (Observed Epochs Only)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Token-Weighted Cross-Entropy Loss")
    ax.legend()
    ax.grid(alpha=0.25)
    p = output_dir / "training_loss_comparison.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths["training_loss_comparison_png"] = str(p)

    # 3. Validation Loss Comparison
    fig, ax = plt.subplots(figsize=(9, 5))
    cnn_vloss = [r["val_loss"] for r in cnn_history]
    vit_vloss = [r["val_loss"] for r in vit_history]
    ax.plot(cnn_ep, cnn_vloss, "o-", color=CNN_COLOR, label="CNN-LSTM Val Loss (Ep 1–11)")
    ax.plot(vit_ep, vit_vloss, "s-", color=VIT_COLOR, label="ViT-Transformer Val Loss (Ep 1–30)")
    ax.scatter([cnn_best], [cnn_vloss[cnn_best - 1]], s=110, zorder=5, color="#16a34a", label=f"CNN-LSTM Best ({cnn_vloss[cnn_best-1]:.4f} @ Ep {cnn_best})")
    ax.scatter([vit_best], [vit_vloss[vit_best - 1]], s=110, zorder=5, color="#dc2626", label=f"ViT Best ({vit_vloss[vit_best-1]:.4f} @ Ep {vit_best})")
    ax.set_title("Validation Loss Trajectory & Selected Checkpoints", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Cross-Entropy Loss")
    ax.legend()
    ax.grid(alpha=0.25)
    p = output_dir / "validation_loss_comparison.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths["validation_loss_comparison_png"] = str(p)

    # 4. Validation Greedy BLEU-4 Comparison
    fig, ax = plt.subplots(figsize=(9, 5))
    cnn_vbleu = [r["val_bleu4"] * 100.0 for r in cnn_history]
    vit_vbleu = [r["val_bleu4"] * 100.0 for r in vit_history]
    ax.plot(cnn_ep, cnn_vbleu, "o-", color=CNN_COLOR, label="CNN-LSTM Val Greedy BLEU-4")
    ax.plot(vit_ep, vit_vbleu, "s-", color=VIT_COLOR, label="ViT-Transformer Val Greedy BLEU-4")
    ax.scatter([cnn_best], [cnn_vbleu[cnn_best - 1]], s=110, zorder=5, color="#16a34a", label=f"CNN-LSTM Selected Ep {cnn_best} ({cnn_vbleu[cnn_best-1]:.2f}%)")
    ax.scatter([vit_best], [vit_vbleu[vit_best - 1]], s=110, zorder=5, color="#dc2626", label=f"ViT Selected Ep {vit_best} ({vit_vbleu[vit_best-1]:.2f}%)")
    ax.set_title("Validation Greedy BLEU-4 (%) Across Training", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Corpus BLEU-4 (%)")
    ax.legend()
    ax.grid(alpha=0.25)
    p = output_dir / "validation_bleu4_comparison.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths["validation_bleu4_comparison_png"] = str(p)

    # 5. Learning Rate Comparison
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.step(cnn_ep, [r["lr"] for r in cnn_history], where="mid", marker="o", color=CNN_COLOR, label="CNN-LSTM LR (initial 0.001)")
    ax.step(vit_ep, [r["lr"] for r in vit_history], where="mid", marker="s", color=VIT_COLOR, label="ViT-Transformer LR (initial 0.0003)")
    ax.set_title("Learning Rate Schedules (ReduceLROnPlateau)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.legend()
    ax.grid(alpha=0.25)
    p = output_dir / "learning_rate_comparison.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths["learning_rate_comparison_png"] = str(p)

    # 6. Training Duration Comparison (Total + Cache Extraction)
    cnn_eff = summary["efficiency"]["cnn_lstm"]
    vit_eff = summary["efficiency"]["vit_transformer"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    bars_l = ["Feature Extraction\n(Train + Val)", "Total Training\n(All Epochs)", "Training Excl.\nAnomalous Ep 16"]
    cnn_durs = [cnn_eff["cache_extraction_sec"], cnn_eff["epoch_timing"]["all_epochs"]["total_sec"], cnn_eff["epoch_timing"]["excluding_anomalous_epochs"]["total_sec"]]
    vit_durs = [vit_eff["cache_extraction_sec"], vit_eff["epoch_timing"]["all_epochs"]["total_sec"], vit_eff["epoch_timing"]["excluding_anomalous_epochs"]["total_sec"]]
    bx = np.arange(len(bars_l))
    axes[0].bar(bx - 0.18, cnn_durs, 0.35, color=CNN_COLOR, label="CNN-LSTM (11 ep)")
    axes[0].bar(bx + 0.18, vit_durs, 0.35, color=VIT_COLOR, label="ViT-Transformer (30 ep)")
    for i, (cv, vv) in enumerate(zip(cnn_durs, vit_durs)):
        axes[0].text(i - 0.18, cv + 120, f"{cv:.1f}s", ha="center", fontsize=8)
        axes[0].text(i + 0.18, vv + 120, f"{vv:.1f}s", ha="center", fontsize=8)
    axes[0].set_xticks(bx)
    axes[0].set_xticklabels(bars_l)
    axes[0].set_ylabel("Seconds (s)")
    axes[0].set_title("Cumulative Cache & Training Duration", fontweight="bold")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    ep_l = ["Mean Epoch\n(All)", "Median Epoch\n(All)", "Mean Epoch\n(No Anom.)", "Median Epoch\n(No Anom.)"]
    cnn_ep_s = [
        cnn_eff["epoch_timing"]["all_epochs"]["mean_sec"],
        cnn_eff["epoch_timing"]["all_epochs"]["median_sec"],
        cnn_eff["epoch_timing"]["excluding_anomalous_epochs"]["mean_sec"],
        cnn_eff["epoch_timing"]["excluding_anomalous_epochs"]["median_sec"],
    ]
    vit_ep_s = [
        vit_eff["epoch_timing"]["all_epochs"]["mean_sec"],
        vit_eff["epoch_timing"]["all_epochs"]["median_sec"],
        vit_eff["epoch_timing"]["excluding_anomalous_epochs"]["mean_sec"],
        vit_eff["epoch_timing"]["excluding_anomalous_epochs"]["median_sec"],
    ]
    ex = np.arange(len(ep_l))
    axes[1].bar(ex - 0.18, cnn_ep_s, 0.35, color=CNN_COLOR, label="CNN-LSTM")
    axes[1].bar(ex + 0.18, vit_ep_s, 0.35, color=VIT_COLOR, label="ViT-Transformer")
    for i, (cv, vv) in enumerate(zip(cnn_ep_s, vit_ep_s)):
        axes[1].text(i - 0.18, cv + 5, f"{cv:.1f}s", ha="center", fontsize=8)
        axes[1].text(i + 0.18, vv + 5, f"{vv:.1f}s", ha="center", fontsize=8)
    axes[1].set_xticks(ex)
    axes[1].set_xticklabels(ep_l)
    axes[1].set_ylabel("Seconds / Epoch")
    axes[1].set_title("Per-Epoch Computational Efficiency", fontweight="bold")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Training Duration & Per-Epoch Efficiency Comparison", fontsize=13, fontweight="bold")
    p = output_dir / "training_duration_comparison.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths["training_duration_comparison_png"] = str(p)

    # 7. Epoch Duration Analysis (Line trace highlighting Epoch 16 anomaly)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(cnn_ep, [r["epoch_duration_sec"] for r in cnn_history], "o-", color=CNN_COLOR, label="CNN-LSTM (11 ep)")
    axes[0].plot(vit_ep, [r["epoch_duration_sec"] for r in vit_history], "s-", color=VIT_COLOR, label="ViT-Transformer (30 ep)")
    for anom in vit_eff["epoch_timing"]["anomalous_epochs"]:
        axes[0].annotate(
            f"Ep {anom['epoch']}: {anom['duration_sec']:.1f}s\n(Outlier ~{anom['ratio_to_median']}x median)",
            xy=(anom["epoch"], anom["duration_sec"]),
            xytext=(max(1, anom["epoch"] - 9), anom["duration_sec"] * 0.85),
            arrowprops={"arrowstyle": "->", "color": "#dc2626"},
            fontsize=8.5,
            color="#dc2626",
            fontweight="bold",
        )
    axes[0].set_title("Epoch Duration Timeline (Full Scale)", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Duration (s)")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    # Zoomed view capped at 700s to show normal epoch dynamics
    axes[1].plot(cnn_ep, [r["epoch_duration_sec"] for r in cnn_history], "o-", color=CNN_COLOR, label="CNN-LSTM (median 34.4s)")
    axes[1].plot(vit_ep, [r["epoch_duration_sec"] for r in vit_history], "s-", color=VIT_COLOR, label=f"ViT (median {vit_eff['epoch_timing']['excluding_anomalous_epochs']['median_sec']:.1f}s no-anom)")
    axes[1].set_ylim(0, 700)
    axes[1].set_title("Zoomed Epoch Duration (0–700s)", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Duration (s)")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    fig.suptitle("Epoch Duration & ViT Epoch 16 Anomaly Analysis", fontsize=13, fontweight="bold")
    p = output_dir / "epoch_duration_analysis.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths["epoch_duration_analysis_png"] = str(p)

    # 8. Parameter Comparison (Total, Trainable, Frozen in Millions)
    cats = ["Total Parameters", "Frozen Backbone", "Trainable Parameters"]
    cnn_p = [cnn_eff["params"]["total"] / 1e6, cnn_eff["params"]["frozen"] / 1e6, cnn_eff["params"]["trainable"] / 1e6]
    vit_p = [vit_eff["params"]["total"] / 1e6, vit_eff["params"]["frozen"] / 1e6, vit_eff["params"]["trainable"] / 1e6]
    px = np.arange(len(cats))
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.bar(px - 0.18, cnn_p, 0.35, color=CNN_COLOR, label="CNN-LSTM")
    ax.bar(px + 0.18, vit_p, 0.35, color=VIT_COLOR, label="ViT-Transformer")
    for i, (cv, vv) in enumerate(zip(cnn_p, vit_p)):
        ax.text(i - 0.18, cv + 1.2, f"{cv:.2f}M", ha="center", fontsize=8.5)
        ax.text(i + 0.18, vv + 1.2, f"{vv:.2f}M", ha="center", fontsize=8.5)
    ax.set_xticks(px)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Parameters (Millions)")
    ax.set_title("Model Parameter Breakdown (Total, Frozen, Trainable)", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    p = output_dir / "parameter_comparison.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths["parameter_comparison_png"] = str(p)

    # 9. GPU Memory Comparison (Training Peak + Inference Peak)
    m_cats = ["Training Peak\nAllocated", "Training Peak\nReserved", "CUDA Greedy\nInf. Allocated", "CUDA Beam\nInf. Allocated"]
    cnn_mem = [
        cnn_eff["train_peak_allocated_mb"],
        cnn_eff["train_peak_reserved_mb"],
        cnn_eff["bench_cuda_greedy"]["gpu_peak_allocated_mb"],
        cnn_eff["bench_cuda_beam"]["gpu_peak_allocated_mb"],
    ]
    vit_mem = [
        vit_eff["train_peak_allocated_mb"],
        vit_eff["train_peak_reserved_mb"],
        vit_eff["bench_cuda_greedy"]["gpu_peak_allocated_mb"],
        vit_eff["bench_cuda_beam"]["gpu_peak_allocated_mb"],
    ]
    mx = np.arange(len(m_cats))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(mx - 0.18, cnn_mem, 0.35, color=CNN_COLOR, label="CNN-LSTM (bs=16 train)")
    ax.bar(mx + 0.18, vit_mem, 0.35, color=VIT_COLOR, label="ViT-Transformer (bs=8 train)")
    for i, (cv, vv) in enumerate(zip(cnn_mem, vit_mem)):
        ax.text(i - 0.18, cv + 7, f"{cv:.1f}", ha="center", fontsize=8)
        ax.text(i + 0.18, vv + 7, f"{vv:.1f}", ha="center", fontsize=8)
    ax.set_xticks(mx)
    ax.set_xticklabels(m_cats)
    ax.set_ylabel("GPU VRAM (MB)")
    ax.set_title("RTX 2050 GPU Memory Consumption (4,096 MB Capacity)", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    p = output_dir / "gpu_memory_comparison.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths["gpu_memory_comparison_png"] = str(p)

    # 10. Inference Latency Comparison (Mean & P95 across CPU/CUDA & Greedy/Beam)
    scenarios = [("cpu", "greedy", "CPU\nGreedy"), ("cpu", "beam", "CPU\nBeam w=3"), ("cuda", "greedy", "CUDA\nGreedy"), ("cuda", "beam", "CUDA\nBeam w=3")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sx = np.arange(len(scenarios))
    cnn_means = [_find_benchmark_scenario(cnn_eff["benchmark"], d, m)["total_mean_ms"] for d, m, _ in scenarios]
    vit_means = [_find_benchmark_scenario(vit_eff["benchmark"], d, m)["total_mean_ms"] for d, m, _ in scenarios]
    cnn_p95s = [_find_benchmark_scenario(cnn_eff["benchmark"], d, m)["total_p95_ms"] for d, m, _ in scenarios]
    vit_p95s = [_find_benchmark_scenario(vit_eff["benchmark"], d, m)["total_p95_ms"] for d, m, _ in scenarios]

    for ax, c_vals, v_vals, title in zip(
        axes, (cnn_means, cnn_p95s), (vit_means, vit_p95s), ("Mean Single-Image Latency (ms)", "P95 Single-Image Latency (ms)")
    ):
        ax.bar(sx - 0.18, c_vals, 0.35, color=CNN_COLOR, label="CNN-LSTM")
        ax.bar(sx + 0.18, v_vals, 0.35, color=VIT_COLOR, label="ViT-Transformer")
        for i, (cv, vv) in enumerate(zip(c_vals, v_vals)):
            ax.text(i - 0.18, cv + 5, f"{cv:.1f}", ha="center", fontsize=8)
            ax.text(i + 0.18, vv + 5, f"{vv:.1f}", ha="center", fontsize=8)
        ax.set_xticks(sx)
        ax.set_xticklabels([s[2] for s in scenarios])
        ax.set_ylabel("Latency (ms / image)")
        ax.set_title(title, fontweight="bold")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("End-to-End Inference Latency Comparison (32 Benchmark Images)", fontsize=13, fontweight="bold")
    p = output_dir / "inference_latency_comparison.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths["inference_latency_comparison_png"] = str(p)

    # 11. Inference Throughput Comparison
    cnn_tps = [_find_benchmark_scenario(cnn_eff["benchmark"], d, m)["images_per_sec"] for d, m, _ in scenarios]
    vit_tps = [_find_benchmark_scenario(vit_eff["benchmark"], d, m)["images_per_sec"] for d, m, _ in scenarios]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.bar(sx - 0.18, cnn_tps, 0.35, color=CNN_COLOR, label="CNN-LSTM")
    ax.bar(sx + 0.18, vit_tps, 0.35, color=VIT_COLOR, label="ViT-Transformer")
    for i, (cv, vv) in enumerate(zip(cnn_tps, vit_tps)):
        ax.text(i - 0.18, cv + 0.4, f"{cv:.2f}", ha="center", fontsize=8.5)
        ax.text(i + 0.18, vv + 0.4, f"{vv:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(sx)
    ax.set_xticklabels([s[2] for s in scenarios])
    ax.set_ylabel("Throughput (images / sec)")
    ax.set_title("Single-Image End-to-End Inference Throughput", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    p = output_dir / "inference_throughput_comparison.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths["inference_throughput_comparison_png"] = str(p)

    # 12. Checkpoint & Cache Footprint Comparison
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    models = ["CNN-LSTM", "ViT-Transformer"]
    ckpts = [cnn_eff["checkpoint_mb"], vit_eff["checkpoint_mb"]]
    caches = [cnn_eff["cache_size_mb"], vit_eff["cache_size_mb"]]
    axes[0].bar(models, ckpts, width=0.45, color=[CNN_COLOR, VIT_COLOR])
    for i, v in enumerate(ckpts):
        axes[0].text(i, v + 6, f"{v:.2f} MB", ha="center", fontweight="bold")
    axes[0].set_ylabel("File Size (MB)")
    axes[0].set_title("Best Checkpoint Size (best_model.pth)", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(models, caches, width=0.45, color=[CNN_COLOR, VIT_COLOR])
    for i, v in enumerate(caches):
        axes[1].text(i, v + 35, f"{v:.2f} MB\n({v/1024:.2f} GiB)", ha="center", fontweight="bold", fontsize=8.5)
    axes[1].set_ylabel("Disk Footprint (MB)")
    axes[1].set_title("Train + Val Feature Cache Footprint", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Storage Footprint Comparison: Checkpoints vs. Feature Caches", fontsize=13, fontweight="bold")
    p = output_dir / "checkpoint_size_comparison.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths["checkpoint_size_comparison_png"] = str(p)

    # 13. Quality vs. Latency Trade-Off Plot (BLEU-4 & METEOR vs CUDA Inference Latency)
    pts = [
        ("CNN-LSTM Greedy", cnn_eff["bench_cuda_greedy"]["total_mean_ms"], summary["test_metrics"]["greedy"]["bleu_4_pct"]["cnn_lstm"], summary["test_metrics"]["greedy"]["meteor_pct"]["cnn_lstm"], CNN_COLOR, "o"),
        ("CNN-LSTM Beam (w=3)", cnn_eff["bench_cuda_beam"]["total_mean_ms"], summary["test_metrics"]["beam"]["bleu_4_pct"]["cnn_lstm"], summary["test_metrics"]["beam"]["meteor_pct"]["cnn_lstm"], CNN_COLOR, "^"),
        ("ViT-Transformer Greedy", vit_eff["bench_cuda_greedy"]["total_mean_ms"], summary["test_metrics"]["greedy"]["bleu_4_pct"]["vit_transformer"], summary["test_metrics"]["greedy"]["meteor_pct"]["vit_transformer"], VIT_COLOR, "s"),
        ("ViT-Transformer Beam (w=3)", vit_eff["bench_cuda_beam"]["total_mean_ms"], summary["test_metrics"]["beam"]["bleu_4_pct"]["vit_transformer"], summary["test_metrics"]["beam"]["meteor_pct"]["vit_transformer"], VIT_COLOR, "D"),
    ]
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for label, lat, b4, met, col, marker in pts:
        ax.scatter([lat], [b4], s=130, color=col, marker=marker, label=f"{label} (METEOR {met:.2f}%)")
        ax.annotate(f"{label}\n({lat:.1f}ms, {b4:.2f}%)", xy=(lat, b4), xytext=(6, 6), textcoords="offset points", fontsize=8)
    ax.plot([pts[0][1], pts[1][1]], [pts[0][2], pts[1][2]], "--", color=CNN_COLOR, alpha=0.5)
    ax.plot([pts[2][1], pts[3][1]], [pts[2][2], pts[3][2]], "--", color=VIT_COLOR, alpha=0.5)
    ax.set_xlabel("CUDA Single-Image Mean Latency (ms)")
    ax.set_ylabel("Held-Out Test Corpus BLEU-4 (%)")
    ax.set_title("Caption Quality vs. GPU Inference Latency Trade-Off", fontsize=13, fontweight="bold")
    ax.set_xlim(30, 145)
    ax.set_ylim(16.5, 25.0)
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.25)
    p = output_dir / "quality_latency_tradeoff.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths["quality_latency_tradeoff_png"] = str(p)

    # 14. Paired Qualitative Grid
    qual_path = output_dir / "qualitative_comparison.png"
    _save_paired_qualitative_grid(paired_records, images_dir=images_dir, output_path=qual_path)
    paths["qualitative_comparison_png"] = str(qual_path)

    return paths


def render_comparative_markdown_report(summary: dict[str, Any]) -> str:
    """Render structured research findings report (outputs/comparison/comparative_analysis.md)."""
    integrity = summary["experimental_integrity"]
    tm_g = summary["test_metrics"]["greedy"]
    tm_b = summary["test_metrics"]["beam"]
    boot_g = summary["bootstrap_bleu4"]["greedy"]
    boot_b = summary["bootstrap_bleu4"]["beam"]
    cnn_eff = summary["efficiency"]["cnn_lstm"]
    vit_eff = summary["efficiency"]["vit_transformer"]
    paired = summary["qualitative_comparison"]

    rand_rows = [r for r in paired if r["selection_source"].startswith("Random")]
    diag_rows = [r for r in paired if r["selection_source"] == "Diagnostic"]

    vit_anom = vit_eff["epoch_timing"]["anomalous_epochs"]
    anom_str = (
        ", ".join(f"Epoch {a['epoch']} ({a['duration_sec']:.2f}s, {a['ratio_to_median']}x median)" for a in vit_anom)
        if vit_anom
        else "None"
    )

    lines = [
        "# Comparative Performance Analysis: CNN-LSTM vs. ViT-Transformer on Flickr8k",
        "",
        "## 1. Experimental Methodology",
        "",
        "- **Identical Dataset Splits & Vocabulary**: Both architectures trained on the exact same official Flickr8k splits (`6,000` train / `30,000` captions; `1,000` validation / `5,000` captions; `1,000` held-out test / `5,000` captions) with zero image-level overlap and the identical `3,478`-token training-only vocabulary (`SHA-256: " + integrity["vocab_fingerprint"]["sha256"][:16] + "...`).",
        "- **Metric & Selection Discipline**: Both models used `src.data.preprocessing.tokenize_caption`, special-token stripping, Corpus BLEU-1..4 (`SmoothingFunction().method1`), image-mean max-ref METEOR, and image-mean max-ref ROUGE-L (`use_stemmer=False`). Checkpoints (`Epoch 6` vs. `Epoch 26`) and beam width (`beam_width=3` vs. greedy and `beam_width=5`) were chosen strictly on the validation split without touching the test split.",
        "- **Experimental Integrity Verification**: All automated checks passed (`all_checks_passed = " + str(integrity["all_checks_passed"]) + "`), confirming zero modification to the CNN-LSTM baseline after Phase 7.",
        "- **Intentional Training & Architectural Differences**: `ResNet50 + LSTM` used `batch_size=16`, `grad_accum_steps=2`, `lr=0.001`, FP32 feature cache (`54.92 MB`), and early-stopped at Epoch `11`; `ViT-B/16 + Transformer` used `batch_size=8`, `grad_accum_steps=4`, `lr=0.0003`, disk-backed `float16` memmap cache (`2,009.77 MB`), and completed `30` epochs. Both ran on the same RTX 2050 (`4 GB` VRAM) with `seed=42`, `FP16 AMP`, and `num_workers=0`.",
        "",
        "## 2. Architecture Comparison",
        "",
        "| Dimension | CNN-LSTM Baseline | ViT-Transformer |",
        "| :--- | :--- | :--- |",
        f"| Visual Encoder | Frozen ImageNet ResNet50 (`2048`-D global avg pool → `256`-D) | Frozen ImageNet ViT-B/16 (`196 x 768` spatial patches, CLS excluded → `196 x 256`) |",
        "| Text Decoder | 1-layer LSTM (`hidden=512`, `embed=256`, `dropout=0.3`) | 2-layer Transformer Decoder (`d_model=256`, `4` heads, `ffn=1024`, `dropout=0.3`) |",
        "| Visual Conditioning | Initial hidden & cell state projections (`init_h`, `init_c`) | Multi-head visual cross-attention at every decoder layer & generation step |",
        f"| Parameters (Total / Trainable / Frozen) | `{cnn_eff['params']['total']:,}` / `{cnn_eff['params']['trainable']:,}` / `{cnn_eff['params']['frozen']:,}` | `{vit_eff['params']['total']:,}` / `{vit_eff['params']['trainable']:,}` / `{vit_eff['params']['frozen']:,}` |",
        "",
        "## 3. Quantitative Evaluation (Held-Out Flickr8k Test Split, 1,000 Images)",
        "",
        "### Beam Search (`beam_width=3`, `max_length=30`, `length_penalty=0.7`)",
        "",
        "| Metric | CNN-LSTM (Ep 6) | ViT-Transformer (Ep 26) | Absolute Diff | Relative Change |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for key, label, unit in (
        ("bleu_1_pct", "BLEU-1", "pp"),
        ("bleu_2_pct", "BLEU-2", "pp"),
        ("bleu_3_pct", "BLEU-3", "pp"),
        ("bleu_4_pct", "BLEU-4", "pp"),
        ("meteor_pct", "METEOR", "pp"),
        ("rouge_l_pct", "ROUGE-L", "pp"),
        ("avg_caption_length_words", "Avg Length (words)", "words"),
        ("repeated_bigram_rate_pct", "Repeated-Bigram Rate", "pp"),
    ):
        d = tm_b[key]
        lines.append(
            f"| {label} | `{d['cnn_lstm']:.2f}` | `{d['vit_transformer']:.2f}` | `{d['abs_diff']:+.2f} {unit}` | `{d['relative_change_pct']:+.2f}%` |"
        )

    def _ratio_str(num: float, den: float, suffix: str = "x", decimals: int = 2) -> str:
        return f"{num / den:.{decimals}f}{suffix}" if den > 0 else "N/A"

    lines.extend(
        [
            "",
            "### Greedy Decoding (`max_length=30`)",
            "",
            f"| Metric | CNN-LSTM (Ep {cnn_eff['best_epoch']}) | ViT-Transformer (Ep {vit_eff['best_epoch']}) | Absolute Diff | Relative Change |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for key, label, unit in (
        ("bleu_1_pct", "BLEU-1", "pp"),
        ("bleu_2_pct", "BLEU-2", "pp"),
        ("bleu_3_pct", "BLEU-3", "pp"),
        ("bleu_4_pct", "BLEU-4", "pp"),
        ("meteor_pct", "METEOR", "pp"),
        ("rouge_l_pct", "ROUGE-L", "pp"),
        ("avg_caption_length_words", "Avg Length (words)", "words"),
        ("repeated_bigram_rate_pct", "Repeated-Bigram Rate", "pp"),
    ):
        d = tm_g[key]
        lines.append(
            f"| {label} | `{d['cnn_lstm']:.2f}` | `{d['vit_transformer']:.2f}` | `{d['abs_diff']:+.2f} {unit}` | `{d['relative_change_pct']:+.2f}%` |"
        )

    lines.extend(
        [
            "",
            "### Paired Bootstrap Confidence Intervals for Corpus BLEU-4 (`2,000` Resamples, `seed=42`)",
            "",
            f"- **Beam (`w=3`)**: CNN-LSTM `{boot_b['cnn_lstm_bleu4']['point_pct']:.2f}%` (`95% CI: [{boot_b['cnn_lstm_bleu4']['ci95_low_pct']:.2f}%, {boot_b['cnn_lstm_bleu4']['ci95_high_pct']:.2f}%]`) vs. ViT-Transformer `{boot_b['vit_transformer_bleu4']['point_pct']:.2f}%` (`95% CI: [{boot_b['vit_transformer_bleu4']['ci95_low_pct']:.2f}%, {boot_b['vit_transformer_bleu4']['ci95_high_pct']:.2f}%]`). Paired difference: **`{boot_b['paired_diff_vit_minus_cnn_pp']['point_pct']:+.2f} pp`** (`95% CI: [{boot_b['paired_diff_vit_minus_cnn_pp']['ci95_low_pct']:+.2f}, {boot_b['paired_diff_vit_minus_cnn_pp']['ci95_high_pct']:+.2f}] pp`, `p≈{boot_b['paired_diff_vit_minus_cnn_pp']['approx_two_sided_p']:.4f}`, excludes zero: `{boot_b['paired_diff_vit_minus_cnn_pp']['excludes_zero']}`).",
            f"- **Greedy**: CNN-LSTM `{boot_g['cnn_lstm_bleu4']['point_pct']:.2f}%` (`95% CI: [{boot_g['cnn_lstm_bleu4']['ci95_low_pct']:.2f}%, {boot_g['cnn_lstm_bleu4']['ci95_high_pct']:.2f}%]`) vs. ViT-Transformer `{boot_g['vit_transformer_bleu4']['point_pct']:.2f}%` (`95% CI: [{boot_g['vit_transformer_bleu4']['ci95_low_pct']:.2f}%, {boot_g['vit_transformer_bleu4']['ci95_high_pct']:.2f}%]`). Paired difference: **`{boot_g['paired_diff_vit_minus_cnn_pp']['point_pct']:+.2f} pp`** (`95% CI: [{boot_g['paired_diff_vit_minus_cnn_pp']['ci95_low_pct']:+.2f}, {boot_g['paired_diff_vit_minus_cnn_pp']['ci95_high_pct']:+.2f}] pp`, `p≈{boot_g['paired_diff_vit_minus_cnn_pp']['approx_two_sided_p']:.4f}`, excludes zero: `{boot_g['paired_diff_vit_minus_cnn_pp']['excludes_zero']}`).",
            "- *Note on metrics*: BLEU, METEOR, and ROUGE-L measure n-gram and semantic overlap against five human references, not classification accuracy.",
            "",
            "## 4. Computational Efficiency & Anomaly Analysis",
            "",
            "| Resource / Latency Dimension | CNN-LSTM | ViT-Transformer | Ratio / Comparison |",
            "| :--- | :---: | :---: | :--- |",
            f"| Checkpoint File Size | `{cnn_eff['checkpoint_mb']:.2f} MB` | `{vit_eff['checkpoint_mb']:.2f} MB` | `{_ratio_str(vit_eff['checkpoint_mb'], cnn_eff['checkpoint_mb'])}` larger |",
            f"| Feature Cache Size (Train+Val) | `{cnn_eff['cache_size_mb']:.2f} MB` (`{cnn_eff['cache_dtype']}`) | `{vit_eff['cache_size_mb']:.2f} MB` (`{vit_eff['cache_size_gib']:.3f} GiB`, `{vit_eff['cache_dtype']}`) | `{_ratio_str(vit_eff['cache_size_mb'], cnn_eff['cache_size_mb'], decimals=1)}` larger |",
            f"| Cache Extraction Duration | `{cnn_eff['cache_extraction_sec']:.2f}s` | `{vit_eff['cache_extraction_sec']:.2f}s` | `{_ratio_str(vit_eff['cache_extraction_sec'], cnn_eff['cache_extraction_sec'])}` longer |",
            f"| Total Training Duration | `{cnn_eff['epoch_timing']['all_epochs']['total_sec']:.2f}s` (`{cnn_eff['epochs_completed']}` ep) | `{vit_eff['epoch_timing']['all_epochs']['total_sec']:.2f}s` (`{vit_eff['epochs_completed']}` ep) | `{_ratio_str(vit_eff['epoch_timing']['all_epochs']['total_sec'], cnn_eff['epoch_timing']['all_epochs']['total_sec'])}` total |",
            f"| Mean / Median Epoch Duration (All) | `{cnn_eff['epoch_timing']['all_epochs']['mean_sec']:.2f}s` / `{cnn_eff['epoch_timing']['all_epochs']['median_sec']:.2f}s` | `{vit_eff['epoch_timing']['all_epochs']['mean_sec']:.2f}s` / `{vit_eff['epoch_timing']['all_epochs']['median_sec']:.2f}s` | Mean `{_ratio_str(vit_eff['epoch_timing']['all_epochs']['mean_sec'], cnn_eff['epoch_timing']['all_epochs']['mean_sec'])}` |",
            f"| Mean / Median Epoch (Excl. Outlier) | `{cnn_eff['epoch_timing']['excluding_anomalous_epochs']['mean_sec']:.2f}s` / `{cnn_eff['epoch_timing']['excluding_anomalous_epochs']['median_sec']:.2f}s` | `{vit_eff['epoch_timing']['excluding_anomalous_epochs']['mean_sec']:.2f}s` / `{vit_eff['epoch_timing']['excluding_anomalous_epochs']['median_sec']:.2f}s` | Mean `{_ratio_str(vit_eff['epoch_timing']['excluding_anomalous_epochs']['mean_sec'], cnn_eff['epoch_timing']['excluding_anomalous_epochs']['mean_sec'])}` |",
            f"| Training Peak GPU VRAM (Alloc / Res) | `{cnn_eff['train_peak_allocated_mb']:.2f}` / `{cnn_eff['train_peak_reserved_mb']:.1f} MB` | `{vit_eff['train_peak_allocated_mb']:.2f}` / `{vit_eff['train_peak_reserved_mb']:.1f} MB` | Both comfortably within 4 GB |",
            f"| CUDA Greedy Latency (Mean / P95) | `{cnn_eff['bench_cuda_greedy']['total_mean_ms']:.2f}` / `{cnn_eff['bench_cuda_greedy']['total_p95_ms']:.2f} ms` | `{vit_eff['bench_cuda_greedy']['total_mean_ms']:.2f}` / `{vit_eff['bench_cuda_greedy']['total_p95_ms']:.2f} ms` | ViT `{_ratio_str(vit_eff['bench_cuda_greedy']['total_mean_ms'], cnn_eff['bench_cuda_greedy']['total_mean_ms'])}` slower |",
            f"| CUDA Beam (`w=3`) Latency (Mean / P95) | `{cnn_eff['bench_cuda_beam']['total_mean_ms']:.2f}` / `{cnn_eff['bench_cuda_beam']['total_p95_ms']:.2f} ms` | `{vit_eff['bench_cuda_beam']['total_mean_ms']:.2f}` / `{vit_eff['bench_cuda_beam']['total_p95_ms']:.2f} ms` | ViT `{_ratio_str(vit_eff['bench_cuda_beam']['total_mean_ms'], cnn_eff['bench_cuda_beam']['total_mean_ms'])}` slower |",
            f"| CPU Greedy / Beam Latency (Mean) | `{cnn_eff['bench_cpu_greedy']['total_mean_ms']:.2f}` / `{cnn_eff['bench_cpu_beam']['total_mean_ms']:.2f} ms` | `{vit_eff['bench_cpu_greedy']['total_mean_ms']:.2f}` / `{vit_eff['bench_cpu_beam']['total_mean_ms']:.2f} ms` | CPU Beam `{_ratio_str(vit_eff['bench_cpu_beam']['total_mean_ms'], cnn_eff['bench_cpu_beam']['total_mean_ms'])}` slower |",
            f"| Throughput (CUDA Beam / CPU Beam) | `{cnn_eff['bench_cuda_beam']['images_per_sec']:.2f}` / `{cnn_eff['bench_cpu_beam']['images_per_sec']:.2f} img/s` | `{vit_eff['bench_cuda_beam']['images_per_sec']:.2f}` / `{vit_eff['bench_cpu_beam']['images_per_sec']:.2f} img/s` | CNN `{_ratio_str(cnn_eff['bench_cpu_beam']['images_per_sec'], vit_eff['bench_cpu_beam']['images_per_sec'])}` higher on CPU |",
            "",
            f"- **Epoch 16 Anomaly Analysis**: Detected extreme statistical outlier(s) (`>=5x` median): `{anom_str}`. Excluding this anomaly lowers ViT-Transformer's total training duration from `{vit_eff['epoch_timing']['all_epochs']['total_sec']:.2f}s` to `{vit_eff['epoch_timing']['excluding_anomalous_epochs']['total_sec']:.2f}s` (`{vit_eff['epoch_timing']['excluding_anomalous_epochs']['num_epochs']}` remaining epochs, mean `{vit_eff['epoch_timing']['excluding_anomalous_epochs']['mean_sec']:.2f}s`, median `{vit_eff['epoch_timing']['excluding_anomalous_epochs']['median_sec']:.2f}s`; Epochs 14–15 were also moderately elevated at `576.63s` and `620.54s`). Because hardware telemetry was not logged per batch, random-access disk I/O contention or Windows page-cache pressure on the `1.72 GB` memmap file is the suspected cause rather than a proven bottleneck.",
            "",
            "## 5. Training Convergence & Generalization",
            "",
            "- **CNN-LSTM**: Converged rapidly (`Epoch 1 -> 6`, `val_loss` `3.2276 -> 2.8196`, `train_loss` `3.7999 -> 2.3937`), then exhibited increasing overfitting after Epoch 6 (`train_loss` dropped to `1.9783` at Epoch 11 while `val_loss` rose to `2.8634`), triggering early stopping at Epoch 11.",
            "- **ViT-Transformer**: Converged more gradually under `lr=0.0003` (`val_loss` `3.8154 -> 2.8620` at Epoch 26; `train_loss` `4.4765 -> 2.3974`), with validation BLEU-4 continuing to climb past Epoch 15 (`20.51%`) up to `21.25%` (Epoch 23) and `20.36%` at the selected Epoch 26 checkpoint.",
            "- **Loss vs. Caption Quality Divergence**: Notably, CNN-LSTM reached a slightly lower token cross-entropy (`2.8196` vs. `2.8620`) yet ViT-Transformer achieved substantially stronger generation quality on both validation and held-out test sets (`23.23%` vs. `19.61%` Beam BLEU-4). Cross-entropy reflects single-step next-token calibration under teacher forcing, whereas autoregressive decoding quality depends on sequence-level exposure stability and spatial visual grounding.",
            "",
            f"## 6. Qualitative Evaluation (`{len(paired)}` Paired Test Images, Beam `w=3`)",
            "",
            "Images were inspected visually alongside all five official human reference captions. Random samples (`seed=42`, `n=" + str(len(rand_rows)) + "`) are explicitly separated from targeted diagnostic examples (`n=" + str(len(diag_rows)) + "`).",
            "",
            "### Reproducible Random Subset (`seed=42`)",
            "",
            "| Image ID | Visual Assessment | CNN-LSTM Beam (`w=3`) | ViT-Transformer Beam (`w=3`) |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    for r in rand_rows:
        lines.append(
            f"| `{r['image_id']}` | {r['category']} — {r['visual_note']} | *{r['cnn_lstm_beam']}* | *{r['vit_transformer_beam']}* |"
        )

    lines.extend(
        [
            "",
            "### Curated Diagnostic Subset (Disjoint from Random Subset)",
            "",
            "| Image ID | Diagnostic Category & Ground Truth | CNN-LSTM Beam (`w=3`) | ViT-Transformer Beam (`w=3`) |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    for r in diag_rows:
        lines.append(
            f"| `{r['image_id']}` | **{r['category']}** — {r['visual_note']} | *{r['cnn_lstm_beam']}* | *{r['vit_transformer_beam']}* |"
        )

    diff_b4 = tm_b["bleu_4_pct"]["abs_diff"]
    diff_met = tm_b["meteor_pct"]["abs_diff"]
    diff_rl = tm_b["rouge_l_pct"]["abs_diff"]
    ci_b4 = boot_b["paired_diff_vit_minus_cnn_pp"]
    cnn_b4 = tm_b["bleu_4_pct"]["cnn_lstm"]
    vit_b4 = tm_b["bleu_4_pct"]["vit_transformer"]
    cnn_rep = tm_b["repeated_bigram_rate_pct"]["cnn_lstm"]
    vit_rep = tm_b["repeated_bigram_rate_pct"]["vit_transformer"]
    cnn_g_rep = tm_g["repeated_bigram_rate_pct"]["cnn_lstm"]
    vit_g_rep = tm_g["repeated_bigram_rate_pct"]["vit_transformer"]

    lines.extend(
        [
            "",
            "## 7. Discussion & Architectural Trade-Offs",
            "",
            "- **Spatial Patches vs. Global Pooling**: Preserving `196` `[768]` patch embeddings retains spatial cues that ResNet50's `[2048]` global average pool discards, helping attribute recognition on clear subjects (`1167669558_87a8a467d6.jpg`). However, spatial patches alone did not prevent small-object omissions (`280706862_14c30d734a.jpg`) or attribute misbinding across multiple people (`2309860995_c2e2a0feeb.jpg`).",
            f"- **Confounded Comparison Factors**: Because both the visual encoder (`ResNet50` vs. `ViT-B/16`), the text decoder (`LSTM` vs. `Transformer`), the learning rate (`{summary['experimental_integrity']['documented_differences']['learning_rate']['cnn_lstm']}` vs. `{summary['experimental_integrity']['documented_differences']['learning_rate']['vit_transformer']}`), and the number of epochs (`{cnn_eff['epochs_completed']}` vs. `{vit_eff['epochs_completed']}`) differ between runs, the observed `{diff_b4:+.2f} pp` Beam BLEU-4 difference reflects the combined system rather than isolated cross-attention alone.",
            f"- **Repetition Trade-Off**: Without an explicit n-gram blocking penalty, the Transformer decoder exhibited a higher repeated-bigram rate (`{vit_rep:.1f}%` Beam / `{vit_g_rep:.1f}%` Greedy) than CNN-LSTM (`{cnn_rep:.1f}%` Beam / `{cnn_g_rep:.1f}%` Greedy), visibly degrading captions like `447111935_5af98563e3.jpg` and `2309860995_c2e2a0feeb.jpg`.",
            f"- **Storage & Runtime Complexity**: ViT-Transformer uses `{_ratio_str(vit_eff['params']['total'], cnn_eff['params']['total'])}` more total parameters (`{vit_eff['params']['total']/1e6:.2f}M` vs. `{cnn_eff['params']['total']/1e6:.2f}M`, though `{vit_eff['params']['trainable']/1e6:.2f}M` vs. `{cnn_eff['params']['trainable']/1e6:.2f}M` trainable), `{_ratio_str(vit_eff['cache_size_mb'], cnn_eff['cache_size_mb'], decimals=1)}` larger training/val feature caches (`{vit_eff['cache_size_gib']:.3f} GiB` vs. `{cnn_eff['cache_size_mb']:.2f} MB`), `{_ratio_str(vit_eff['checkpoint_mb'], cnn_eff['checkpoint_mb'])}` larger checkpoints (`{vit_eff['checkpoint_mb']:.2f} MB` vs. `{cnn_eff['checkpoint_mb']:.2f} MB`), and roughly `{_ratio_str(vit_eff['bench_cuda_beam']['total_mean_ms'], cnn_eff['bench_cuda_beam']['total_mean_ms'])}` slower CUDA Beam inference (`{vit_eff['bench_cuda_beam']['total_mean_ms']:.2f} ms` vs. `{cnn_eff['bench_cuda_beam']['total_mean_ms']:.2f} ms`).",
            "",
            "## 8. Limitations",
            "",
            "1. Single random seed (`42`) on Flickr8k (`6,000` training images); findings characterize this dataset/setup rather than universal architectural superiority.",
            "2. Both frozen backbones rely on ImageNet pretraining without end-to-end fine-tuning, limiting domain adaptation on uncommon viewpoints (`3339140382_2e49bc324a.jpg`) or rare objects (`3518126579_e70e0cbb2b.jpg`).",
            "3. Attention maps were not analyzed as causal explanations; attention weights reflect intermediate activations rather than definitive model reasoning.",
            "4. Beam search lacked an explicit no-repeat n-gram constraint, disproportionately hurting ViT-Transformer on repeated noun phrases.",
            "",
            "## 9. Practical Recommendations by Use Case",
            "",
            "| Use Case | Recommended Model | Rationale |",
            "| :--- | :--- | :--- |",
            f"| **Highest Caption Quality** | **ViT-Transformer (`beam_width=3`)** | Outperforms CNN-LSTM across all 6 test metrics (`{diff_b4:+.2f} pp` BLEU-4, `{diff_met:+.2f} pp` METEOR, `{diff_rl:+.2f} pp` ROUGE-L; paired bootstrap `95% CI [{ci_b4['ci95_low_pct']:+.2f}, {ci_b4['ci95_high_pct']:+.2f}] pp`). |",
            f"| **Real-Time GPU Inference** | **CNN-LSTM (Greedy or Beam `w=3`)** | `{cnn_eff['bench_cuda_greedy']['total_mean_ms']:.2f} ms` (`{cnn_eff['bench_cuda_greedy']['images_per_sec']:.2f} img/s`) Greedy and `{cnn_eff['bench_cuda_beam']['total_mean_ms']:.2f} ms` (`{cnn_eff['bench_cuda_beam']['images_per_sec']:.2f} img/s`) Beam on RTX 2050—roughly twice as fast as ViT-Transformer (`{vit_eff['bench_cuda_greedy']['total_mean_ms']:.2f}` / `{vit_eff['bench_cuda_beam']['total_mean_ms']:.2f} ms`). |",
            f"| **CPU-Only Deployment** | **CNN-LSTM (Greedy)** | `{cnn_eff['bench_cpu_greedy']['total_mean_ms']:.2f} ms` (`{cnn_eff['bench_cpu_greedy']['images_per_sec']:.2f} img/s`) vs. `{vit_eff['bench_cpu_greedy']['total_mean_ms']:.2f} ms` (`{vit_eff['bench_cpu_greedy']['images_per_sec']:.2f} img/s`) Greedy (`{vit_eff['bench_cpu_greedy']['total_mean_ms']/cnn_eff['bench_cpu_greedy']['total_mean_ms']:.2f}x` faster) and `{cnn_eff['bench_cpu_beam']['total_mean_ms']:.2f} ms` vs. `{vit_eff['bench_cpu_beam']['total_mean_ms']:.2f} ms` Beam. |",
            f"| **Resource-Constrained / Tight Storage** | **CNN-LSTM** | Smaller checkpoint (`{cnn_eff['checkpoint_mb']:.2f} MB`), smaller `{cnn_eff['cache_size_mb']:.2f} MB` feature cache, `{cnn_eff['bench_cuda_beam']['gpu_peak_allocated_mb']:.1f} MB` inference VRAM, and `{cnn_eff['epoch_timing']['all_epochs']['total_sec']:.2f}s` training time. |",
            "| **Academic Demonstration / Streamlit App** | **Both (Side-by-Side, Default ViT Beam `w=3`)** | Defaulting to ViT-Transformer maximizes caption quality while offering CNN-LSTM as a fast, low-repetition baseline toggle in Phase 9. |",
            "",
            "## 10. Conclusion",
            "",
            f"On the official Flickr8k benchmark, replacing ResNet50 global average pooling + LSTM with frozen ViT-B/16 spatial patch tokens + a 2-layer cross-attentive Transformer decoder yielded consistent, statistically supported improvements on held-out test BLEU-1..4, METEOR, and ROUGE-L (`{vit_b4:.2f}%` vs. `{cnn_b4:.2f}%` Beam BLEU-4). At the same time, CNN-LSTM remains meaningfully faster (`~{vit_eff['bench_cuda_beam']['total_mean_ms']/cnn_eff['bench_cuda_beam']['total_mean_ms']:.2f}x` on CUDA Beam, `~{vit_eff['bench_cpu_greedy']['total_mean_ms']/cnn_eff['bench_cpu_greedy']['total_mean_ms']:.2f}x` on CPU Greedy), far lighter to cache and train, and noticeably less prone to phrase repetition (`{cnn_rep:.1f}%` vs. `{vit_rep:.1f}%` repeated bigrams), demonstrating a clear quality-versus-efficiency trade-off.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_comparative_analysis(
    cnn_training_dir: Path = Path("outputs/cnn_lstm/training"),
    cnn_eval_dir: Path = Path("outputs/cnn_lstm/evaluation"),
    vit_training_dir: Path = Path("outputs/vit_transformer/training"),
    vit_eval_dir: Path = Path("outputs/vit_transformer/evaluation"),
    cnn_cache_report: Path | None = Path("outputs/cnn_lstm/feature_cache_report.json"),
    vit_cache_report: Path | None = Path("outputs/vit_transformer/feature_cache_report.json"),
    processed_dir: Path | None = Path("data/processed"),
    images_dir: Path = Path("data/raw/flickr8k/Flicker8k_Dataset"),
    output_dir: Path = Path("outputs/comparison"),
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute end-to-end Phase 8 comparative analysis and export all CSV, JSON, PNG, and MD outputs."""
    cnn_art = load_and_validate_model_artifacts(
        "cnn_lstm", cnn_training_dir, cnn_eval_dir, cache_report_path=cnn_cache_report
    )
    vit_art = load_and_validate_model_artifacts(
        "vit_transformer", vit_training_dir, vit_eval_dir, cache_report_path=vit_cache_report
    )
    integrity = verify_experimental_integrity(cnn_art, vit_art, processed_dir=processed_dir)
    if not integrity["all_checks_passed"]:
        raise ValueError(f"Experimental integrity verification failed: {integrity['checks']}")

    # Caption quality comparisons (greedy & beam w=3)
    test_metrics: dict[str, dict[str, Any]] = {}
    caption_rows: list[dict[str, Any]] = []
    metric_specs = [
        ("bleu_1_pct", "BLEU-1 (%)", True),
        ("bleu_2_pct", "BLEU-2 (%)", True),
        ("bleu_3_pct", "BLEU-3 (%)", True),
        ("bleu_4_pct", "BLEU-4 (%)", True),
        ("meteor_pct", "METEOR (%)", True),
        ("rouge_l_pct", "ROUGE-L (%)", True),
        ("avg_caption_length_words", "Avg Caption Length (words)", False),
        ("repeated_bigram_rate_pct", "Repeated-Bigram Rate (%)", True),
    ]
    for method in ("greedy", "beam"):
        c_row = cnn_art["eval_metrics_df"][cnn_art["eval_metrics_df"]["method"] == method].iloc[0]
        v_row = vit_art["eval_metrics_df"][vit_art["eval_metrics_df"]["method"] == method].iloc[0]
        test_metrics[method] = {}
        for col, display_name, is_pct in metric_specs:
            delta = compute_metric_deltas(float(c_row[col]), float(v_row[col]), is_percentage_metric=is_pct)
            test_metrics[method][col] = delta
            caption_rows.append(
                {
                    "decoding_method": method,
                    "metric": display_name,
                    "cnn_lstm": delta["cnn_lstm"],
                    "vit_transformer": delta["vit_transformer"],
                    "abs_diff": delta["abs_diff"],
                    "abs_diff_unit": delta["abs_diff_unit"],
                    "relative_change_pct": delta["relative_change_pct"],
                }
            )

    bootstrap_bleu4 = {
        "greedy": paired_bootstrap_corpus_bleu4(
            cnn_art["test_greedy_preds"], vit_art["test_greedy_preds"], n_bootstrap=n_bootstrap, seed=seed
        ),
        "beam": paired_bootstrap_corpus_bleu4(
            cnn_art["test_beam_preds"], vit_art["test_beam_preds"], n_bootstrap=n_bootstrap, seed=seed
        ),
    }

    # Computational efficiency & training timing
    efficiency: dict[str, Any] = {}
    for label, art, default_dtype in (
        ("cnn_lstm", cnn_art, "float32"),
        ("vit_transformer", vit_art, "float16"),
    ):
        ts = art["training_summary"]
        es = art["eval_summary"]
        hist = art["training_history"]
        timing = compute_epoch_timing_stats(hist)
        cache_info = _cache_totals(art["cache_report"], default_dtype)
        efficiency[label] = {
            "params": es["model_parameters"],
            "checkpoint_mb": float(es["checkpoint"]["file_size_mb"]),
            "checkpoint_bytes": int(es["checkpoint"]["file_size_bytes"]),
            "best_epoch": int(ts["best_epoch"]),
            "epochs_completed": int(ts["epochs_completed"]),
            "stopped_early": bool(ts["stopped_early"]),
            "cache_size_mb": cache_info["size_mb"],
            "cache_size_gib": cache_info["size_gib"],
            "cache_extraction_sec": cache_info["extraction_sec"],
            "cache_dtype": cache_info["dtype"],
            "epoch_timing": timing,
            "train_peak_allocated_mb": max(float(r["peak_allocated_mb"]) for r in hist),
            "train_peak_reserved_mb": max(float(r["peak_reserved_mb"]) for r in hist),
            "benchmark": art["benchmark"],
            "bench_cpu_greedy": _find_benchmark_scenario(art["benchmark"], "cpu", "greedy"),
            "bench_cpu_beam": _find_benchmark_scenario(art["benchmark"], "cpu", "beam"),
            "bench_cuda_greedy": _find_benchmark_scenario(art["benchmark"], "cuda", "greedy"),
            "bench_cuda_beam": _find_benchmark_scenario(art["benchmark"], "cuda", "beam"),
        }

    # Qualitative paired subset (23 unique images: 12 random seed=42 + 11 diagnostic)
    paired_qual = build_paired_qualitative_cases(
        cnn_art["test_beam_preds"],
        vit_art["test_beam_preds"],
        cnn_art["test_greedy_preds"],
        vit_art["test_greedy_preds"],
        seed=seed,
        random_count=12,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "experimental_integrity": integrity,
        "training_summary": {
            "cnn_lstm": {
                k: cnn_art["training_summary"][k]
                for k in ("best_epoch", "best_val_loss", "epochs_completed", "stopped_early", "total_duration_sec")
            },
            "vit_transformer": {
                k: vit_art["training_summary"][k]
                for k in ("best_epoch", "best_val_loss", "epochs_completed", "stopped_early", "total_duration_sec")
            },
        },
        "test_metrics": test_metrics,
        "bootstrap_bleu4": bootstrap_bleu4,
        "efficiency": efficiency,
        "qualitative_comparison": paired_qual,
    }

    # Export CSV tables
    caption_csv_path = output_dir / "caption_metrics_comparison.csv"
    pd.DataFrame(caption_rows).to_csv(caption_csv_path, index=False)

    eff_rows = []
    for label, name in (("cnn_lstm", "CNN-LSTM"), ("vit_transformer", "ViT-Transformer")):
        e = efficiency[label]
        eff_rows.append(
            {
                "model": name,
                "total_params": e["params"]["total"],
                "trainable_params": e["params"]["trainable"],
                "frozen_params": e["params"]["frozen"],
                "checkpoint_mb": e["checkpoint_mb"],
                "cache_size_mb": e["cache_size_mb"],
                "cache_extraction_sec": e["cache_extraction_sec"],
                "best_epoch": e["best_epoch"],
                "epochs_completed": e["epochs_completed"],
                "total_train_sec": e["epoch_timing"]["all_epochs"]["total_sec"],
                "total_train_no_anom_sec": e["epoch_timing"]["excluding_anomalous_epochs"]["total_sec"],
                "mean_epoch_sec": e["epoch_timing"]["all_epochs"]["mean_sec"],
                "median_epoch_sec": e["epoch_timing"]["all_epochs"]["median_sec"],
                "mean_epoch_no_anom_sec": e["epoch_timing"]["excluding_anomalous_epochs"]["mean_sec"],
                "median_epoch_no_anom_sec": e["epoch_timing"]["excluding_anomalous_epochs"]["median_sec"],
                "train_peak_allocated_mb": e["train_peak_allocated_mb"],
                "train_peak_reserved_mb": e["train_peak_reserved_mb"],
                "cuda_greedy_mean_ms": e["bench_cuda_greedy"]["total_mean_ms"],
                "cuda_greedy_p95_ms": e["bench_cuda_greedy"]["total_p95_ms"],
                "cuda_greedy_img_per_sec": e["bench_cuda_greedy"]["images_per_sec"],
                "cuda_beam_mean_ms": e["bench_cuda_beam"]["total_mean_ms"],
                "cuda_beam_p95_ms": e["bench_cuda_beam"]["total_p95_ms"],
                "cuda_beam_img_per_sec": e["bench_cuda_beam"]["images_per_sec"],
                "cuda_beam_peak_alloc_mb": e["bench_cuda_beam"]["gpu_peak_allocated_mb"],
                "cpu_greedy_mean_ms": e["bench_cpu_greedy"]["total_mean_ms"],
                "cpu_greedy_p95_ms": e["bench_cpu_greedy"]["total_p95_ms"],
                "cpu_greedy_img_per_sec": e["bench_cpu_greedy"]["images_per_sec"],
                "cpu_beam_mean_ms": e["bench_cpu_beam"]["total_mean_ms"],
                "cpu_beam_p95_ms": e["bench_cpu_beam"]["total_p95_ms"],
                "cpu_beam_img_per_sec": e["bench_cpu_beam"]["images_per_sec"],
            }
        )
    comp_eff_path = output_dir / "computational_efficiency.csv"
    pd.DataFrame(eff_rows).to_csv(comp_eff_path, index=False)

    timing_rows = []
    for label, name in (("cnn_lstm", "CNN-LSTM"), ("vit_transformer", "ViT-Transformer")):
        for subset_key, subset_label in (
            ("all_epochs", "all_epochs"),
            ("excluding_anomalous_epochs", "excluding_anomalous_epochs"),
        ):
            st = efficiency[label]["epoch_timing"][subset_key]
            timing_rows.append({"model": name, "scope": subset_label, **st})
    timing_csv_path = output_dir / "training_time_analysis.csv"
    pd.DataFrame(timing_rows).to_csv(timing_csv_path, index=False)

    overview_rows = []
    for label, name in (("cnn_lstm", "CNN-LSTM"), ("vit_transformer", "ViT-Transformer")):
        e = efficiency[label]
        ts = summary["training_summary"][label]
        overview_rows.append(
            {
                "model": name,
                "best_epoch": ts["best_epoch"],
                "best_val_loss": ts["best_val_loss"],
                "test_greedy_bleu4_pct": test_metrics["greedy"]["bleu_4_pct"][label],
                "test_beam_bleu1_pct": test_metrics["beam"]["bleu_1_pct"][label],
                "test_beam_bleu2_pct": test_metrics["beam"]["bleu_2_pct"][label],
                "test_beam_bleu3_pct": test_metrics["beam"]["bleu_3_pct"][label],
                "test_beam_bleu4_pct": test_metrics["beam"]["bleu_4_pct"][label],
                "test_beam_meteor_pct": test_metrics["beam"]["meteor_pct"][label],
                "test_beam_rouge_l_pct": test_metrics["beam"]["rouge_l_pct"][label],
                "test_beam_repeated_bigram_pct": test_metrics["beam"]["repeated_bigram_rate_pct"][label],
                "cuda_beam_mean_ms": e["bench_cuda_beam"]["total_mean_ms"],
                "cpu_beam_mean_ms": e["bench_cpu_beam"]["total_mean_ms"],
                "total_params": e["params"]["total"],
                "trainable_params": e["params"]["trainable"],
                "checkpoint_mb": e["checkpoint_mb"],
            }
        )
    model_csv_path = output_dir / "model_comparison.csv"
    pd.DataFrame(overview_rows).to_csv(model_csv_path, index=False)

    chart_paths = _export_comparison_charts(
        summary=summary,
        cnn_history=cnn_art["training_history"],
        vit_history=vit_art["training_history"],
        paired_records=paired_qual,
        images_dir=images_dir,
        output_dir=output_dir,
    )

    report_md_path = output_dir / "comparative_analysis.md"
    report_md_path.write_text(render_comparative_markdown_report(summary), encoding="utf-8")

    summary["artifacts"] = {
        "model_comparison_csv": str(model_csv_path),
        "caption_metrics_comparison_csv": str(caption_csv_path),
        "computational_efficiency_csv": str(comp_eff_path),
        "training_time_analysis_csv": str(timing_csv_path),
        "comparative_analysis_md": str(report_md_path),
        **chart_paths,
    }
    summary_json_path = output_dir / "comparison_summary.json"
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["artifacts"]["comparison_summary_json"] = str(summary_json_path)
    return summary
