"""Caption cleaning, tokenization, encoding/decoding, and deterministic Vocabulary."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence


PAD_TOKEN = "<pad>"
START_TOKEN = "<start>"
END_TOKEN = "<end>"
UNK_TOKEN = "<unk>"

PAD_ID = 0
START_ID = 1
END_ID = 2
UNK_ID = 3

SPECIAL_TOKENS: dict[str, int] = {
    PAD_TOKEN: PAD_ID,
    START_TOKEN: START_ID,
    END_TOKEN: END_ID,
    UNK_TOKEN: UNK_ID,
}

# Preserve alphanumeric sequences and internal apostrophes (e.g., "dog's");
# replace punctuation and separators with spaces.
_NON_TOKEN_CHARS_RE = re.compile(r"[^a-z0-9']+")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_caption(caption: str) -> str:
    """Normalize a raw caption string without stopword removal or lemmatization.

    Steps:
    1. Convert to lowercase.
    2. Replace punctuation (except internal apostrophes) with spaces.
    3. Strip stray leading/trailing apostrophes from tokens.
    4. Collapse consecutive whitespace.
    """
    text = caption.lower()
    text = _NON_TOKEN_CHARS_RE.sub(" ", text)
    tokens = [tok.strip("'") for tok in text.split()]
    tokens = [tok for tok in tokens if tok]
    return _WHITESPACE_RE.sub(" ", " ".join(tokens)).strip()


def tokenize_caption(caption: str) -> list[str]:
    """Clean and split a caption into a list of word tokens."""
    cleaned = clean_caption(caption)
    return cleaned.split() if cleaned else []


class Vocabulary:
    """Deterministic word-level vocabulary with fixed special token IDs."""

    def __init__(
        self,
        itos: list[str] | None = None,
        min_freq: int = 3,
        word_freqs: dict[str, int] | None = None,
    ) -> None:
        self.min_freq = int(min_freq)
        if itos is None:
            self.itos: list[str] = [PAD_TOKEN, START_TOKEN, END_TOKEN, UNK_TOKEN]
        else:
            if len(itos) < 4 or itos[:4] != [PAD_TOKEN, START_TOKEN, END_TOKEN, UNK_TOKEN]:
                raise ValueError(
                    "Vocabulary index 0..3 must be [<pad>, <start>, <end>, <unk>]."
                )
            self.itos = list(itos)

        self.stoi: dict[str, int] = {token: idx for idx, token in enumerate(self.itos)}
        self.word_freqs: dict[str, int] = dict(word_freqs or {})

    def __len__(self) -> int:
        return len(self.itos)

    def __contains__(self, word: str) -> bool:
        return word in self.stoi

    @classmethod
    def build_from_captions(
        cls,
        train_captions: Iterable[str],
        min_freq: int = 3,
    ) -> Vocabulary:
        """Construct vocabulary exclusively from training captions."""
        counter: Counter[str] = Counter()
        for caption in train_captions:
            counter.update(tokenize_caption(caption))

        # Deterministic ordering: highest frequency first, then lexicographical.
        eligible_words = sorted(
            (
                (word, freq)
                for word, freq in counter.items()
                if freq >= min_freq and word not in SPECIAL_TOKENS
            ),
            key=lambda item: (-item[1], item[0]),
        )

        itos = [PAD_TOKEN, START_TOKEN, END_TOKEN, UNK_TOKEN] + [
            word for word, _ in eligible_words
        ]
        word_freqs = {word: int(freq) for word, freq in eligible_words}
        return cls(itos=itos, min_freq=min_freq, word_freqs=word_freqs)

    def word_to_index(self, word: str) -> int:
        """Map a word token to its integer ID, defaulting to ``<unk>`` (3)."""
        return self.stoi.get(word, UNK_ID)

    def index_to_word(self, index: int) -> str:
        """Map an integer ID back to its token string, defaulting to ``<unk>``."""
        if 0 <= index < len(self.itos):
            return self.itos[index]
        return UNK_TOKEN

    def encode(
        self,
        caption_or_tokens: str | Sequence[str],
        max_length: int | None = 40,
        add_special_tokens: bool = True,
    ) -> list[int]:
        """Encode a caption or token sequence into integer token IDs.

        When ``add_special_tokens=True`` and ``max_length`` is set, truncates
        content tokens to ``max_length - 2`` so ``<start>`` and ``<end>`` are
        always preserved within the maximum length budget.
        """
        if isinstance(caption_or_tokens, str):
            tokens = tokenize_caption(caption_or_tokens)
        else:
            tokens = list(caption_or_tokens)

        if max_length is not None:
            if max_length < (2 if add_special_tokens else 1):
                raise ValueError(f"max_length={max_length} is too small.")
            content_limit = max_length - 2 if add_special_tokens else max_length
            tokens = tokens[:content_limit]

        ids = [self.word_to_index(tok) for tok in tokens]
        if add_special_tokens:
            return [START_ID] + ids + [END_ID]
        return ids

    def decode(
        self,
        token_ids: Sequence[int],
        skip_special_tokens: bool = True,
        stop_at_end: bool = True,
    ) -> str:
        """Decode integer token IDs back into a natural-language caption string."""
        words: list[str] = []
        skip_set = {PAD_ID, START_ID, END_ID} if skip_special_tokens else set()

        for raw_id in token_ids:
            idx = int(raw_id)
            if stop_at_end and idx == END_ID:
                break
            if idx in skip_set:
                continue
            words.append(self.index_to_word(idx))

        return " ".join(words)

    def evaluate_coverage(self, captions: Iterable[str]) -> dict[str, Any]:
        """Compute token coverage and out-of-vocabulary rates on a caption set."""
        total_tokens = 0
        in_vocab_tokens = 0
        unique_tokens: set[str] = set()
        oov_unique_tokens: set[str] = set()
        total_captions = 0
        fully_covered_captions = 0

        for caption in captions:
            total_captions += 1
            tokens = tokenize_caption(caption)
            caption_has_oov = False
            for tok in tokens:
                total_tokens += 1
                unique_tokens.add(tok)
                if tok in self.stoi and self.stoi[tok] != UNK_ID:
                    in_vocab_tokens += 1
                else:
                    oov_unique_tokens.add(tok)
                    caption_has_oov = True
            if not caption_has_oov:
                fully_covered_captions += 1

        oov_tokens = total_tokens - in_vocab_tokens
        coverage_rate = (in_vocab_tokens / total_tokens) if total_tokens > 0 else 0.0
        oov_rate = (oov_tokens / total_tokens) if total_tokens > 0 else 0.0
        full_caption_rate = (
            (fully_covered_captions / total_captions) if total_captions > 0 else 0.0
        )

        return {
            "total_captions": total_captions,
            "total_tokens": total_tokens,
            "unique_tokens": len(unique_tokens),
            "in_vocab_tokens": in_vocab_tokens,
            "oov_tokens": oov_tokens,
            "unique_oov_tokens": len(oov_unique_tokens),
            "token_coverage_pct": round(coverage_rate * 100.0, 2),
            "oov_rate_pct": round(oov_rate * 100.0, 2),
            "captions_without_oov_pct": round(full_caption_rate * 100.0, 2),
        }

    def save(self, output_path: Path) -> Path:
        """Persist vocabulary and metadata to JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "vocab_size": len(self),
            "min_freq": self.min_freq,
            "special_tokens": SPECIAL_TOKENS,
            "itos": self.itos,
            "word_freqs": self.word_freqs,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, vocab_path: Path) -> Vocabulary:
        """Load a saved vocabulary JSON file."""
        with Path(vocab_path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls(
            itos=payload["itos"],
            min_freq=int(payload.get("min_freq", 3)),
            word_freqs=payload.get("word_freqs", {}),
        )


def analyze_min_freq_thresholds(
    train_captions: Sequence[str],
    val_captions: Sequence[str],
    test_captions: Sequence[str],
    thresholds: Sequence[int] = (2, 3, 5),
) -> list[dict[str, Any]]:
    """Compare vocabulary size and coverage across candidate min_freq thresholds."""
    results: list[dict[str, Any]] = []
    for threshold in thresholds:
        vocab = Vocabulary.build_from_captions(train_captions, min_freq=threshold)
        results.append(
            {
                "min_freq": int(threshold),
                "vocab_size": len(vocab),
                "train": vocab.evaluate_coverage(train_captions),
                "val": vocab.evaluate_coverage(val_captions),
                "test": vocab.evaluate_coverage(test_captions),
            }
        )
    return results
