"""End-to-end CNN + LSTM image captioning model with greedy and beam search."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.preprocessing import END_ID, PAD_ID, START_ID
from src.models.cnn_encoder import CNNEncoder
from src.models.lstm_decoder import LSTMDecoder


class CNNLSTMModel(nn.Module):
    """Integrates ResNet50 ``CNNEncoder`` with ``LSTMDecoder`` for training and inference."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 1,
        dropout: float = 0.3,
        pretrained: bool = True,
        freeze_backbone: bool = True,
        pad_id: int = PAD_ID,
    ) -> None:
        super().__init__()
        self.encoder = CNNEncoder(
            embed_dim=embed_dim,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
        )
        self.decoder = LSTMDecoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            pad_id=pad_id,
        )

    def forward(
        self,
        images: torch.Tensor,
        caption_ids: torch.Tensor,
        return_details: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Compute teacher-forced caption logits ``[B, L - 1, vocab_size]``."""
        image_embeds, raw_features = self.encoder(images, return_raw_features=True)
        return self._decode_with_embeds(
            image_embeds=image_embeds,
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
        """Compute logits from pre-extracted 2048-D backbone features."""
        image_embeds = self.encoder.project_features(raw_features)
        return self._decode_with_embeds(
            image_embeds=image_embeds,
            raw_features=raw_features,
            caption_ids=caption_ids,
            return_details=return_details,
        )

    def _decode_with_embeds(
        self,
        image_embeds: torch.Tensor,
        raw_features: torch.Tensor,
        caption_ids: torch.Tensor,
        return_details: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        decoder_out = self.decoder(image_embeds, caption_ids, return_details=return_details)
        if not return_details:
            return decoder_out

        assert isinstance(decoder_out, dict)
        return {
            "raw_features": raw_features,
            "image_embeds": image_embeds,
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
        """Prevent generating <pad> or <start> tokens after sequence initialization."""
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
                image_embeds = self.encoder(images)
                return self._greedy_from_embeds(image_embeds, max_length=max_length)
        finally:
            self.train(was_training)

    def generate_greedy_from_features(
        self,
        raw_features: torch.Tensor,
        max_length: int = 30,
    ) -> list[list[int]]:
        """Generate captions via batched greedy decoding from cached 2048-D features."""
        was_training = self.training
        self.eval()
        try:
            with torch.inference_mode():
                image_embeds = self.encoder.project_features(raw_features)
                return self._greedy_from_embeds(image_embeds, max_length=max_length)
        finally:
            self.train(was_training)

    def _greedy_from_embeds(
        self,
        image_embeds: torch.Tensor,
        max_length: int = 30,
    ) -> list[list[int]]:
        batch_size = image_embeds.size(0)
        device = image_embeds.device
        state = self.decoder.init_hidden(image_embeds)

        current_tokens = torch.full(
            (batch_size, 1), fill_value=START_ID, dtype=torch.long, device=device
        )
        sequences: list[list[int]] = [[START_ID] for _ in range(batch_size)]
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for _ in range(max_length):
            logits, state = self.decoder.forward_step(current_tokens, state)
            logits = self._mask_disallowed_tokens(logits)
            next_tokens = torch.argmax(logits, dim=-1)

            for idx in range(batch_size):
                if not finished[idx]:
                    token_id = int(next_tokens[idx].item())
                    sequences[idx].append(token_id)
                    if token_id == END_ID:
                        finished[idx] = True

            if finished.all():
                break

            current_tokens = next_tokens.unsqueeze(1)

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
                image_embeds = self.encoder(image)
                init_state = self.decoder.init_hidden(image_embeds)

                # Beam tuple: (tokens, cumulative_log_prob, (h, c), is_finished)
                beams: list[tuple[list[int], float, tuple[torch.Tensor, torch.Tensor], bool]] = [
                    ([START_ID], 0.0, init_state, False)
                ]

                def _normalized_score(tokens: list[int], log_prob: float) -> float:
                    # Exclude initial <start> when measuring generated length (min 1).
                    gen_len = max(1, len(tokens) - 1)
                    return log_prob / (gen_len**length_penalty)

                for _ in range(max_length):
                    if all(beam[3] for beam in beams):
                        break

                    candidates: list[
                        tuple[list[int], float, tuple[torch.Tensor, torch.Tensor], bool]
                    ] = []

                    for tokens, score, state, is_finished in beams:
                        if is_finished:
                            candidates.append((tokens, score, state, True))
                            continue

                        last_token = torch.tensor([[tokens[-1]]], dtype=torch.long, device=device)
                        logits, next_state = self.decoder.forward_step(last_token, state)
                        logits = self._mask_disallowed_tokens(logits)
                        log_probs = F.log_softmax(logits, dim=-1).squeeze(0)

                        top_log_probs, top_indices = torch.topk(log_probs, k=beam_width)
                        for lp, tok_tensor in zip(top_log_probs.tolist(), top_indices.tolist()):
                            new_tokens = tokens + [int(tok_tensor)]
                            new_score = score + float(lp)
                            done = int(tok_tensor) == END_ID
                            candidates.append((new_tokens, new_score, next_state, done))

                    candidates.sort(
                        key=lambda item: _normalized_score(item[0], item[1]),
                        reverse=True,
                    )
                    beams = candidates[:beam_width]

                best_tokens, _, _, _ = max(
                    beams, key=lambda item: _normalized_score(item[0], item[1])
                )
                return best_tokens
        finally:
            self.train(was_training)


def build_cnn_lstm_from_config(
    config: dict[str, Any],
    vocab_size: int,
    pretrained_override: bool | None = None,
) -> CNNLSTMModel:
    """Instantiate ``CNNLSTMModel`` from a loaded YAML configuration."""
    enc_cfg = config["encoder"]
    dec_cfg = config["decoder"]
    pretrained = (
        bool(enc_cfg.get("pretrained", True))
        if pretrained_override is None
        else bool(pretrained_override)
    )
    return CNNLSTMModel(
        vocab_size=vocab_size,
        embed_dim=int(dec_cfg["embed_dim"]),
        hidden_dim=int(dec_cfg["hidden_dim"]),
        num_layers=int(dec_cfg["num_layers"]),
        dropout=float(dec_cfg["dropout"]),
        pretrained=pretrained,
        freeze_backbone=bool(enc_cfg.get("freeze_backbone", True)),
        pad_id=PAD_ID,
    )
