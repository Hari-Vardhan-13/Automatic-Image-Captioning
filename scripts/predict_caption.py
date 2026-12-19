"""Standalone CLI for generating a caption from an image using a trained checkpoint."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from src.inference.predictor import CaptionPredictor


def main() -> int:
    """CLI entrypoint for single-image caption generation."""
    parser = argparse.ArgumentParser(
        description="Generate a natural-language caption for a single image."
    )
    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Path to input image file.",
    )
    parser.add_argument(
        "--arch",
        type=str,
        choices=["auto", "cnn_lstm", "vit_transformer"],
        default="auto",
        help="Model architecture ('auto' detects from checkpoint config).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to trained model checkpoint (defaults by --arch).",
    )
    parser.add_argument(
        "--vocab",
        type=Path,
        default=None,
        help="Optional override path to vocab.json.",
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["greedy", "beam"],
        default="beam",
        help="Decoding strategy ('greedy' or 'beam').",
    )
    parser.add_argument(
        "--beam-width",
        type=int,
        default=3,
        help="Beam width when --method beam is selected.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=30,
        help="Maximum generated caption token length.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to run inference on ('auto', 'cpu', or 'cuda').",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output full structured prediction metadata as JSON.",
    )
    args = parser.parse_args()

    default_ckpt = (
        Path("checkpoints/vit_transformer/best_model.pth")
        if args.arch == "vit_transformer"
        else Path("checkpoints/cnn_lstm/best_model.pth")
    )
    ckpt_path = args.checkpoint or default_ckpt

    predictor = CaptionPredictor(
        checkpoint_path=ckpt_path,
        vocab_path=args.vocab,
        device=args.device,
        arch=args.arch,
    )
    result = predictor.predict_image(
        image_input=args.image,
        method=args.method,
        beam_width=args.beam_width,
        max_length=args.max_length,
    )

    if args.json:
        print(json.dumps(asdict(result), indent=2))
    else:
        print(f"Image      : {args.image}")
        print(f"Model      : {predictor.arch} ({ckpt_path})")
        print(f"Device     : {result.device}")
        print(f"Method     : {result.method}" + (f" (beam_width={result.beam_width})" if result.beam_width else ""))
        print(f"Caption    : {result.caption}")
        print(
            f"Timing     : preprocess={result.preprocess_time_ms:.2f}ms, "
            f"inference={result.inference_time_ms:.2f}ms, total={result.total_time_ms:.2f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
