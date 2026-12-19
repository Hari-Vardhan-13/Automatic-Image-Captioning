"""CLI script for Phase 8 comparative analysis: CNN-LSTM vs. ViT-Transformer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.evaluation.compare import run_comparative_analysis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare CNN-LSTM and ViT-Transformer models using saved training and evaluation outputs."
    )
    parser.add_argument("--cnn-training-dir", type=Path, default=Path("outputs/cnn_lstm/training"))
    parser.add_argument("--cnn-eval-dir", type=Path, default=Path("outputs/cnn_lstm/evaluation"))
    parser.add_argument("--vit-training-dir", type=Path, default=Path("outputs/vit_transformer/training"))
    parser.add_argument("--vit-eval-dir", type=Path, default=Path("outputs/vit_transformer/evaluation"))
    parser.add_argument("--cnn-cache-report", type=Path, default=Path("outputs/cnn_lstm/feature_cache_report.json"))
    parser.add_argument("--vit-cache-report", type=Path, default=Path("outputs/vit_transformer/feature_cache_report.json"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--images-dir", type=Path, default=Path("data/raw/flickr8k/Flicker8k_Dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/comparison"))
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_comparative_analysis(
        cnn_training_dir=args.cnn_training_dir,
        cnn_eval_dir=args.cnn_eval_dir,
        vit_training_dir=args.vit_training_dir,
        vit_eval_dir=args.vit_eval_dir,
        cnn_cache_report=args.cnn_cache_report if args.cnn_cache_report.is_file() else None,
        vit_cache_report=args.vit_cache_report if args.vit_cache_report.is_file() else None,
        processed_dir=args.processed_dir if args.processed_dir.is_dir() else None,
        images_dir=args.images_dir,
        output_dir=args.output_dir,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    compact = {
        "experimental_integrity_passed": summary["experimental_integrity"]["all_checks_passed"],
        "beam_bleu4_cnn_pct": summary["test_metrics"]["beam"]["bleu_4_pct"]["cnn_lstm"],
        "beam_bleu4_vit_pct": summary["test_metrics"]["beam"]["bleu_4_pct"]["vit_transformer"],
        "beam_bleu4_bootstrap": summary["bootstrap_bleu4"]["beam"]["paired_diff_vit_minus_cnn_pp"],
        "num_paired_qualitative_images": len(summary["qualitative_comparison"]),
        "output_dir": str(args.output_dir),
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
