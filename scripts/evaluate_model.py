"""CLI entrypoint for Phase 6 CNN-LSTM validation comparison, test evaluation, and benchmarking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.evaluation.evaluate import run_full_evaluation_pipeline


def main() -> int:
    """Run validation decoding comparison, held-out test evaluation, and latency benchmarks."""
    parser = argparse.ArgumentParser(
        description="Evaluate trained CNN-LSTM checkpoint on Flickr8k validation and test splits."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/cnn_lstm/best_model.pth"),
        help="Path to trained model checkpoint.",
    )
    parser.add_argument(
        "--vocab",
        type=Path,
        default=None,
        help="Optional override path to vocab.json (defaults to checkpoint config).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/cnn_lstm/evaluation"),
        help="Directory to write evaluation summaries, CSVs, predictions, and charts.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Computation device ('auto', 'cpu', or 'cuda').",
    )
    parser.add_argument(
        "--benchmark-images",
        type=int,
        default=32,
        help="Number of fixed validation images to use for CPU/GPU latency benchmarking.",
    )
    args = parser.parse_args()

    summary = run_full_evaluation_pipeline(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        vocab_path=args.vocab,
        device_pref=args.device,
        benchmark_images=args.benchmark_images,
    )
    print(json.dumps(
        {
            "checkpoint": summary["checkpoint"],
            "selected_beam_width_from_val": summary["selected_beam_width_from_val"],
            "test_greedy": {
                k: summary["test_evaluation"]["greedy"][k]
                for k in ("bleu_1_pct", "bleu_2_pct", "bleu_3_pct", "bleu_4_pct", "meteor_pct", "rouge_l_pct")
            },
            "test_beam": {
                k: summary["test_evaluation"]["beam"][k]
                for k in ("bleu_1_pct", "bleu_2_pct", "bleu_3_pct", "bleu_4_pct", "meteor_pct", "rouge_l_pct")
            },
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
