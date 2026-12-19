"""Unit tests for Phase 6 captioning evaluation metrics and text diagnostics."""

from __future__ import annotations

import pytest

from src.evaluation.metrics import (
    compute_text_diagnostics,
    evaluate_caption_metrics,
    strip_special_tokens,
)


def test_strip_special_tokens() -> None:
    """Ensure <pad>, <start>, <end>, and <unk> tokens are stripped cleanly."""
    raw = "<start> a brown <unk> dog runs <end> <pad> <pad>"
    assert strip_special_tokens(raw) == "a brown dog runs"


def test_perfect_match_and_unrelated_metrics() -> None:
    """Verify high scores on exact matches and near-zero scores on unrelated captions."""
    refs = [
        [
            "A brown dog runs across the green grass .",
            "A dog running on grass .",
            "Brown dog in a yard .",
            "A happy dog outdoors .",
            "The brown dog runs fast .",
        ]
    ]
    perfect = evaluate_caption_metrics(["a brown dog runs across the green grass"], refs)
    assert perfect["bleu_1"] == pytest.approx(1.0, abs=1e-5)
    assert perfect["bleu_4"] == pytest.approx(1.0, abs=1e-5)
    assert perfect["rouge_l"] == pytest.approx(1.0, abs=1e-5)
    assert perfect["meteor"] > 0.95
    assert perfect["bleu_4_pct"] == pytest.approx(100.0, abs=1e-2)

    unrelated = evaluate_caption_metrics(["purple airplane flying underwater"], refs)
    assert unrelated["bleu_1"] == pytest.approx(0.0, abs=1e-5)
    assert unrelated["bleu_4"] == pytest.approx(0.0, abs=1e-5)
    assert unrelated["meteor"] == pytest.approx(0.0, abs=1e-5)
    assert unrelated["rouge_l"] == pytest.approx(0.0, abs=1e-5)


def test_empty_prediction_and_multi_reference_aggregation() -> None:
    """Verify empty predictions do not crash and max-reference matching works."""
    refs = [
        [
            "a cat sleeps on a sofa",
            "two children play outside",
            "a red car is parked",
            "a bird sits on a wire",
            "a silver bicycle on pavement",
        ],
        [
            "a man rides a bike",
            "person cycling down street",
            "bicyclist on road",
            "man on bicycle",
            "cyclist riding fast",
        ],
    ]
    # Prediction 0 is empty; Prediction 1 matches reference #4 ("a silver bicycle on pavement") / #1 ("a man rides a bike")
    res = evaluate_caption_metrics(["", "a man rides a bike"], refs)
    assert res["diagnostics"]["empty_prediction_count"] == 1
    assert 0.0 < res["bleu_4"] < 1.0
    assert res["rouge_l"] == pytest.approx(0.5, abs=1e-4)  # average of 0.0 and 1.0


def test_consistent_tokenization_and_repetition_diagnostics() -> None:
    """Verify punctuation/case normalization and repetition rate calculation."""
    refs = [["A Dog's red ball!"] * 5]
    res = evaluate_caption_metrics(["a dog's red ball"], refs)
    assert res["bleu_4"] == pytest.approx(1.0, abs=1e-5)
    assert res["rouge_l"] == pytest.approx(1.0, abs=1e-5)

    diag = compute_text_diagnostics(
        [
            "a dog dog runs",
            "a man on the beach on the sand",
            "a child plays outside",
        ]
    )
    assert diag["num_predictions"] == 3
    assert diag["consecutive_repeat_caption_count"] == 1
    assert diag["repeated_bigram_caption_count"] == 1
