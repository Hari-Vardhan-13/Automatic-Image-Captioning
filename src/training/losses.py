"""Padding-aware caption loss functions."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.preprocessing import PAD_ID


class CaptionCrossEntropyLoss(nn.Module):
    """Cross-entropy loss ignoring ``PAD_ID`` with optional label smoothing.

    Supports both standard mean loss over valid (non-pad) tokens and returning
    the valid token count for exact corpus-level token-weighted aggregation
    across variable-length batches.
    """

    def __init__(
        self,
        pad_id: int = PAD_ID,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.pad_id = int(pad_id)
        self.label_smoothing = float(label_smoothing)

    def compute_with_token_count(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> tuple[torch.Tensor, int]:
        """Compute mean loss over non-pad tokens and return ``(loss, valid_tokens)``.

        Args:
            logits: Model output logits of shape ``[B, T, V]``.
            targets: Shifted ground-truth token IDs of shape ``[B, T]``.
        """
        vocab_size = logits.size(-1)
        flat_logits = logits.reshape(-1, vocab_size)
        flat_targets = targets.reshape(-1)

        valid_mask = flat_targets != self.pad_id
        valid_tokens = int(valid_mask.sum().item())

        loss_sum = F.cross_entropy(
            flat_logits,
            flat_targets,
            ignore_index=self.pad_id,
            label_smoothing=self.label_smoothing,
            reduction="sum",
        )
        if valid_tokens == 0:
            return loss_sum * 0.0, 0
        return loss_sum / valid_tokens, valid_tokens

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute mean cross-entropy loss over non-padded target tokens."""
        loss, _ = self.compute_with_token_count(logits, targets)
        return loss
