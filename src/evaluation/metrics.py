"""Reusable image captioning evaluation metrics (BLEU-1..4, METEOR, ROUGE-L).

Metric Aggregation & Tokenization Conventions:
- Tokenization: Uses ``src.data.preprocessing.tokenize_caption`` (lowercase,
  alphanumeric + internal apostrophes, whitespace-normalized) consistently
  across BLEU, METEOR, and ROUGE-L, matching Phase 5 validation BLEU-4.
- Special token removal: ``<pad>``, ``<start>``, ``<end>``, and ``<unk>``
  are stripped before metric scoring.
- BLEU-1..4: Corpus-level aggregation via ``nltk.translate.bleu_score.corpus_bleu``
  with ``SmoothingFunction().method1`` against all 5 reference captions per image.
- METEOR: Image-level ``nltk.translate.meteor_score.meteor_score`` (maximum score
  across the 5 references per image), averaged across all evaluated images.
  Requires NLTK ``wordnet`` and ``omw-1.4`` corpora.
- ROUGE-L: Image-level ``rouge_score.rouge_scorer.RougeScorer(['rougeL'])``
  taking the maximum F-measure across the 5 reference captions per image, then
  averaging across all evaluated images.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Sequence

import nltk
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer

from src.data.preprocessing import (
    END_TOKEN,
    PAD_TOKEN,
    START_TOKEN,
    UNK_TOKEN,
    tokenize_caption,
)


_SPECIAL_TOKEN_RE = re.compile(
    r"\b(?:"
    + "|".join(re.escape(tok.strip("<>")) for tok in (PAD_TOKEN, START_TOKEN, END_TOKEN, UNK_TOKEN))
    + r")\b",
    flags=re.IGNORECASE,
)
_BRACKET_SPECIAL_RE = re.compile(
    r"(?:"
    + "|".join(re.escape(tok) for tok in (PAD_TOKEN, START_TOKEN, END_TOKEN, UNK_TOKEN))
    + r")",
    flags=re.IGNORECASE,
)


def strip_special_tokens(text: str) -> str:
    """Remove special tokens such as <pad>, <start>, <end>, and <unk>."""
    cleaned = _BRACKET_SPECIAL_RE.sub(" ", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def ensure_meteor_resources() -> None:
    """Verify NLTK WordNet resources (unzipped or .zip) required for METEOR."""
    missing: list[str] = []
    for name in ("wordnet", "omw-1.4"):
        found = False
        for candidate in (f"corpora/{name}", f"corpora/{name}.zip"):
            try:
                nltk.data.find(candidate)
                found = True
                break
            except LookupError:
                continue
        if not found:
            missing.append(name)
    if missing:
        raise LookupError(
            f"Missing NLTK resources for METEOR: {missing}. "
            "Install them with: python -m nltk.downloader wordnet omw-1.4 -d .venv\\nltk_data"
        )


def compute_text_diagnostics(predictions: Sequence[str]) -> dict[str, Any]:
    """Compute caption length and repetition diagnostics over predicted strings."""
    lengths: list[int] = []
    empty_count = 0
    consecutive_repeat_count = 0
    repeated_bigram_count = 0

    for raw_pred in predictions:
        tokens = tokenize_caption(strip_special_tokens(raw_pred))
        lengths.append(len(tokens))
        if not tokens:
            empty_count += 1
            continue

        if any(tokens[i] == tokens[i - 1] for i in range(1, len(tokens))):
            consecutive_repeat_count += 1

        if len(tokens) >= 2:
            bigrams = Counter(zip(tokens[:-1], tokens[1:]))
            if any(cnt > 1 for cnt in bigrams.values()):
                repeated_bigram_count += 1

    n = len(predictions)
    return {
        "num_predictions": n,
        "empty_prediction_count": empty_count,
        "avg_caption_length_words": round(sum(lengths) / n, 2) if n > 0 else 0.0,
        "min_caption_length_words": min(lengths) if lengths else 0,
        "max_caption_length_words": max(lengths) if lengths else 0,
        "consecutive_repeat_caption_count": consecutive_repeat_count,
        "consecutive_repeat_rate_pct": round((consecutive_repeat_count / n) * 100.0, 2)
        if n > 0
        else 0.0,
        "repeated_bigram_caption_count": repeated_bigram_count,
        "repeated_bigram_rate_pct": round((repeated_bigram_count / n) * 100.0, 2)
        if n > 0
        else 0.0,
    }


def evaluate_caption_metrics(
    predictions: Sequence[str],
    references_per_image: Sequence[Sequence[str]],
) -> dict[str, Any]:
    """Compute Corpus BLEU-1..4, image-mean METEOR, and image-mean max-ref ROUGE-L.

    Returns metrics on both 0-1 and percentage (0-100) scales along with
    aggregation metadata and text diagnostics.
    """
    if len(predictions) != len(references_per_image):
        raise ValueError(
            f"Prediction count ({len(predictions)}) does not match reference count "
            f"({len(references_per_image)})."
        )
    if len(predictions) == 0:
        raise ValueError("Cannot evaluate metrics on zero predictions.")

    ensure_meteor_resources()
    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    smoother = SmoothingFunction().method1

    corpus_refs: list[list[list[str]]] = []
    corpus_hyps: list[list[str]] = []
    meteor_scores: list[float] = []
    rouge_l_scores: list[float] = []

    for pred, refs in zip(predictions, references_per_image):
        clean_pred = strip_special_tokens(pred)
        hyp_tokens = tokenize_caption(clean_pred)
        ref_tokens_list = [tokenize_caption(strip_special_tokens(r)) for r in refs if r.strip()]
        if not ref_tokens_list:
            raise ValueError("Every image must have at least one non-empty reference caption.")

        corpus_hyps.append(hyp_tokens)
        corpus_refs.append(ref_tokens_list)

        if not hyp_tokens:
            meteor_scores.append(0.0)
            rouge_l_scores.append(0.0)
            continue

        meteor_scores.append(float(meteor_score(ref_tokens_list, hyp_tokens)))

        hyp_norm = " ".join(hyp_tokens)
        best_rouge = max(
            rouge.score(" ".join(ref_toks), hyp_norm)["rougeL"].fmeasure
            for ref_toks in ref_tokens_list
        )
        rouge_l_scores.append(float(best_rouge))

    bleu_weights = {
        "bleu_1": (1.0, 0.0, 0.0, 0.0),
        "bleu_2": (0.5, 0.5, 0.0, 0.0),
        "bleu_3": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0),
        "bleu_4": (0.25, 0.25, 0.25, 0.25),
    }
    scores_01: dict[str, float] = {
        name: round(
            float(
                corpus_bleu(
                    corpus_refs,
                    corpus_hyps,
                    weights=weights,
                    smoothing_function=smoother,
                )
            ),
            6,
        )
        for name, weights in bleu_weights.items()
    }
    scores_01["meteor"] = round(sum(meteor_scores) / len(meteor_scores), 6)
    scores_01["rouge_l"] = round(sum(rouge_l_scores) / len(rouge_l_scores), 6)

    scores_pct = {f"{k}_pct": round(v * 100.0, 2) for k, v in scores_01.items()}

    return {
        **scores_01,
        **scores_pct,
        "diagnostics": compute_text_diagnostics(predictions),
        "metric_settings": {
            "tokenizer": "src.data.preprocessing.tokenize_caption",
            "bleu_aggregation": "corpus_bleu with SmoothingFunction().method1 across 5 references",
            "meteor_aggregation": "image-level mean of nltk.meteor_score (max across 5 references)",
            "rouge_l_aggregation": "image-level mean of max F-measure across 5 references (use_stemmer=False)",
        },
    }
