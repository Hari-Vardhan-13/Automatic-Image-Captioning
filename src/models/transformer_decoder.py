"""Transformer text decoder with masked self-attention and visual cross-attention."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from src.data.preprocessing import PAD_ID


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding for decoder token embeddings."""

    def __init__(self, d_model: int, max_len: int = 128, dropout: float = 0.3) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encodings to ``[B, T, d_model]`` token embeddings."""
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            raise ValueError(f"Sequence length {seq_len} exceeds max_len {self.pe.size(1)}.")
        return self.dropout(x + self.pe[:, :seq_len, :].to(dtype=x.dtype))


class TransformerCaptionDecoder(nn.Module):
    """Autoregressive Transformer decoder attending over ViT visual patch tokens."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 1024,
        dropout: float = 0.3,
        max_len: int = 64,
        pad_id: int = PAD_ID,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.num_layers = int(num_layers)
        self.dim_feedforward = int(dim_feedforward)
        self.dropout_rate = float(dropout)
        self.pad_id = int(pad_id)

        self.embedding = nn.Embedding(
            num_embeddings=self.vocab_size,
            embedding_dim=self.d_model,
            padding_idx=self.pad_id,
        )
        self.embed_scale = math.sqrt(self.d_model)
        self.pos_encoding = SinusoidalPositionalEncoding(
            d_model=self.d_model,
            max_len=max_len,
            dropout=self.dropout_rate,
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout_rate,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer=decoder_layer,
            num_layers=self.num_layers,
            norm=nn.LayerNorm(self.d_model),
        )
        self.output_dropout = nn.Dropout(self.dropout_rate)
        self.fc_out = nn.Linear(self.d_model, self.vocab_size)

    @staticmethod
    def build_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        """Boolean upper-triangular causal mask (``True`` blocks future positions)."""
        return torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=device),
            diagonal=1,
        )

    def decode_sequence(
        self,
        visual_memory: torch.Tensor,
        decoder_inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run causal masked self-attention and visual cross-attention.

        Returns ``(logits, hidden_states, causal_mask, tgt_key_padding_mask)``.
        """
        seq_len = decoder_inputs.size(1)
        device = decoder_inputs.device

        causal_mask = self.build_causal_mask(seq_len, device=device)
        tgt_key_padding_mask = decoder_inputs == self.pad_id

        embedded = self.embedding(decoder_inputs) * self.embed_scale
        tgt = self.pos_encoding(embedded)

        hidden_states = self.transformer_decoder(
            tgt=tgt,
            memory=visual_memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            tgt_is_causal=True,
        )
        logits = self.fc_out(self.output_dropout(hidden_states))
        return logits, hidden_states, causal_mask, tgt_key_padding_mask

    def forward(
        self,
        visual_memory: torch.Tensor,
        caption_ids: torch.Tensor,
        return_details: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Teacher-forced forward pass shifting ``caption_ids`` into inputs and targets."""
        if caption_ids.size(1) < 2:
            raise ValueError(
                f"caption_ids sequence length must be >= 2 for shifting, got {caption_ids.size(1)}."
            )

        decoder_inputs = caption_ids[:, :-1]
        targets = caption_ids[:, 1:]
        logits, hidden_states, causal_mask, tgt_pad_mask = self.decode_sequence(
            visual_memory=visual_memory,
            decoder_inputs=decoder_inputs,
        )

        if return_details:
            return {
                "decoder_inputs": decoder_inputs,
                "targets": targets,
                "decoder_outputs": hidden_states,
                "causal_mask": causal_mask,
                "tgt_key_padding_mask": tgt_pad_mask,
                "logits": logits,
            }
        return logits

    def next_token_logits(
        self,
        visual_memory: torch.Tensor,
        prefix_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Compute next-token vocabulary logits ``[B, vocab_size]`` from ``prefix_ids``."""
        logits, _, _, _ = self.decode_sequence(visual_memory=visual_memory, decoder_inputs=prefix_ids)
        return logits[:, -1, :]
