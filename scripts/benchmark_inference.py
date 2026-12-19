"""Standalone CLI for CPU vs. GPU and Greedy vs. Beam Search latency benchmarking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.evaluation.evaluate import benchmark_inference_latency
from src.utils.config import load_config


def main() -> int:
    """Run end-to-end single-image inference latency benchmarking."""
    parser = argparse.ArgumentParser(description="Benchmark CNN-LSTM single-image inference latency.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/cnn_lstm/best_model.pth"),
    )
    parser.add_argument("--vocab", type=Path, default=Path("data/processed/vocab.json"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/val_manifest.json"))
    parser.add_argument("--beam-width", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=30)
    parser.add_argument("--num-images", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("outputs/cnn_lstm/evaluation/inference_benchmark.json"),
    )
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rng = np.random.default_rng(args.seed)
    indices = sorted(rng.choice(len(manifest), size=min(args.num_images, len(manifest)), replace=False))
    image_paths = [Path(manifest[i]["image_path"]) for i in indices]

    report = benchmark_inference_latency(
        checkpoint_path=args.checkpoint,
        vocab_path=args.vocab,
        sample_image_paths=image_paths,
        beam_width=args.beam_width,
        max_length=args.max_length,
        warmup_runs=5,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
