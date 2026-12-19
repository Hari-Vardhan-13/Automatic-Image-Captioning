"""End-to-end ViT-B/16 + Transformer Text Decoder image captioning model."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.preprocessing import END_ID, PAD_ID, START_ID
from src.models.transformer_decoder import TransformerCaptionDecoder
from src.models.vit_encoder import ViTEncoder


class ViTCaptioner(nn.Module):
    """Integrates ViT-B/16 spatial encoder with cross-attentive Transformer decoder."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 1024,
        dropout: float = 0.3,
        max_len: int = 64,
        pretrained: bool = True,
        freeze_backbone: bool = True,
        pad_id: int = PAD_ID,
    ) -> None:
        super().__init__()
        self.encoder = ViTEncoder(
            embed_dim=embed_dim,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
        )
        self.decoder = TransformerCaptionDecoder(
            vocab_size=vocab_size,
            d_model=embed_dim,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_len=max_len,
            pad_id=pad_id,
        )

    def forward(
        self,
        images: torch.Tensor,
        caption_ids: torch.Tensor,
        return_details: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Compute teacher-forced caption logits ``[B, L - 1, vocab_size]``."""
        visual_memory, raw_features = self.encoder(images, return_raw_features=True)
        return self._decode_with_memory(
            visual_memory=visual_memory,
            raw_features=raw_features,
            caption_ids=caption_ids,
            return_details=return_details,
        )

    def forward_from_features(
        self,
        raw_features: torch.Tensor,
        caption_ids: torch.Tensor,
        return_details: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Compute logits from cached raw ViT patch features ``[B, 196, 768]``."""
        visual_memory = self.encoder.project_features(raw_features.float())
        return self._decode_with_memory(
            visual_memory=visual_memory,
            raw_features=raw_features,
            caption_ids=caption_ids,
            return_details=return_details,
        )

    def _decode_with_memory(
        self,
        visual_memory: torch.Tensor,
        raw_features: torch.Tensor,
        caption_ids: torch.Tensor,
        return_details: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        decoder_out = self.decoder(visual_memory, caption_ids, return_details=return_details)
        if not return_details:
            return decoder_out

        assert isinstance(decoder_out, dict)
        return {
            "raw_features": raw_features,
            "visual_memory": visual_memory,
            **decoder_out,
        }

    def parameter_counts(self) -> dict[str, int]:
        """Return total, trainable, and frozen parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total": total,
            "trainable": trainable,
            "frozen": total - trainable,
        }

    @staticmethod
    def _mask_disallowed_tokens(logits: torch.Tensor) -> torch.Tensor:
        """Prevent predicting <pad> or <start> tokens during autoregressive decoding."""
        masked = logits.clone()
        masked[:, PAD_ID] = float("-inf")
        masked[:, START_ID] = float("-inf")
        return masked

    def generate_greedy(
        self,
        images: torch.Tensor,
        max_length: int = 30,
    ) -> list[list[int]]:
        """Generate captions via batched greedy decoding under ``eval()`` and inference mode."""
        was_training = self.training
        self.eval()
        try:
            with torch.inference_mode():
                visual_memory = self.encoder(images)
                return self._greedy_from_memory(visual_memory, max_length=max_length)
        finally:
            self.train(was_training)

    def generate_greedy_from_features(
        self,
        raw_features: torch.Tensor,
        max_length: int = 30,
    ) -> list[list[int]]:
        """Generate captions via batched greedy decoding from cached ``[B, 196, 768]`` features."""
        was_training = self.training
        self.eval()
        try:
            with torch.inference_mode():
                visual_memory = self.encoder.project_features(raw_features.float())
                return self._greedy_from_memory(visual_memory, max_length=max_length)
        finally:
            self.train(was_training)

    def _greedy_from_memory(
        self,
        visual_memory: torch.Tensor,
        max_length: int = 30,
    ) -> list[list[int]]:
        batch_size = visual_memory.size(0)
        device = visual_memory.device

        prefix = torch.full((batch_size, 1), fill_value=START_ID, dtype=torch.long, device=device)
        sequences: list[list[int]] = [[START_ID] for _ in range(batch_size)]
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for _ in range(max_length):
            logits = self.decoder.next_token_logits(visual_memory, prefix)
            logits = self._mask_disallowed_tokens(logits)
            next_tokens = torch.argmax(logits, dim=-1)

            for idx in range(batch_size):
                if not finished[idx]:
                    tok = int(next_tokens[idx].item())
                    sequences[idx].append(tok)
                    if tok == END_ID:
                        finished[idx] = True

            if finished.all():
                break

            step_col = torch.where(finished, torch.full_like(next_tokens, PAD_ID), next_tokens).unsqueeze(1)
            prefix = torch.cat([prefix, step_col], dim=1)

        return sequences

    def generate_beam(
        self,
        image: torch.Tensor,
        beam_width: int = 3,
        max_length: int = 30,
        length_penalty: float = 0.7,
    ) -> list[int]:
        """Generate a caption for a single image using length-normalized beam search."""
        if beam_width < 1:
            raise ValueError(f"beam_width must be >= 1, got {beam_width}")
        if image.dim() == 3:
            image = image.unsqueeze(0)
        if image.size(0) != 1:
            raise ValueError(
                f"generate_beam expects a single image [3, H, W] or [1, 3, H, W], got {tuple(image.shape)}"
            )

        was_training = self.training
        self.eval()
        try:
            with torch.inference_mode():
                device = image.device
                visual_memory = self.encoder(image)  # [1, 196, 256]

                # Beam tuple: (tokens, cumulative_log_prob, is_finished)
                beams: list[tuple[list[int], float, bool]] = [([START_ID], 0.0, False)]

                def _norm_score(tokens: list[int], log_prob: float) -> float:
                    gen_len = max(1, len(tokens) - 1)
                    return log_prob / (gen_len**length_penalty)

                for _ in range(max_length):
                    if all(b[2] for b in beams):
                        break

                    active_indices = [idx for idx, b in enumerate(beams) if not b[2]]
                    candidates: list[tuple[list[int], float, bool]] = [
                        b for b in beams if b[2]
                    ]

                    if active_indices:
                        # All active beams share identical sequence length at step t.
                        prefix_batch = torch.tensor(
                            [beams[idx][0] for idx in active_indices],
                            dtype=torch.long,
                            device=device,
                        )
                        mem_batch = visual_memory.expand(len(active_indices), -1, -1)
                        logits_batch = self.decoder.next_token_logits(mem_batch, prefix_batch)
                        logits_batch = self._mask_disallowed_tokens(logits_batch)
                        log_probs_batch = F.log_softmax(logits_batch, dim=-1)

                        for row_idx, beam_idx in enumerate(active_indices):
                            tokens, score, _ = beams[beam_idx]
                            top_lps, top_ids = torch.topk(log_probs_batch[row_idx], k=beam_width)
                            for lp, tok_id in zip(top_lps.tolist(), top_ids.tolist()):
                                tok_int = int(tok_id)
                                candidates.append(
                                    (tokens + [tok_int], score + float(lp), tok_int == END_ID)
                                )

                    candidates.sort(key=lambda item: _norm_score(item[0], item[1]), reverse=True)
                    beams = candidates[:beam_width]

                best_tokens, _, _ = max(beams, key=lambda item: _norm_score(item[0], item[1]))
                return best_tokens
        finally:
            self.train(was_training)


def build_vit_captioner_from_config(
    config: dict[str, Any],
    vocab_size: int,
    pretrained_override: bool | None = None,
) -> ViTCaptioner:
    """Instantiate ``ViTCaptioner`` from a loaded YAML configuration."""
    enc_cfg = config["encoder"]
    dec_cfg = config["decoder"]
    data_cfg = config["data"]
    pretrained = (
        bool(enc_cfg.get("pretrained", True))
        if pretrained_override is None
        else bool(pretrained_override)
    )
    return ViTCaptioner(
        vocab_size=vocab_size,
        embed_dim=int(dec_cfg["embed_dim"]),
        nhead=int(dec_cfg["num_heads"]),
        num_layers=int(dec_cfg["num_layers"]),
        dim_feedforward=int(dec_cfg["ffn_dim"]),
        dropout=float(dec_cfg["dropout"]),
        max_len=max(64, int(data_cfg.get("max_caption_length", 40)) + 16),
        pretrained=pretrained,
        freeze_backbone=bool(enc_cfg.get("freeze_backbone", True)),
        pad_id=PAD_ID,
    )
