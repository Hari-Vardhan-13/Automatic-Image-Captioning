"""LSTM caption decoder with image-conditioned initial states and teacher forcing."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.data.preprocessing import PAD_ID


class LSTMDecoder(nn.Module):
    """Autoregressive LSTM decoder conditioned on projected image embeddings."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 1,
        dropout: float = 0.3,
        pad_id: int = PAD_ID,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout_rate = float(dropout)
        self.pad_id = int(pad_id)

        self.embedding = nn.Embedding(
            num_embeddings=self.vocab_size,
            embedding_dim=self.embed_dim,
            padding_idx=self.pad_id,
        )
        self.embed_dropout = nn.Dropout(self.dropout_rate)

        # Separate trainable projections for initial LSTM hidden (h0) and cell (c0) states.
        self.init_h = nn.Linear(self.embed_dim, self.num_layers * self.hidden_dim)
        self.init_c = nn.Linear(self.embed_dim, self.num_layers * self.hidden_dim)

        lstm_dropout = self.dropout_rate if self.num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=self.embed_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.output_dropout = nn.Dropout(self.dropout_rate)
        self.fc_out = nn.Linear(self.hidden_dim, self.vocab_size)

    def init_hidden(self, image_embeds: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project image embeddings ``[B, embed_dim]`` to ``(h0, c0)`` states."""
        batch_size = image_embeds.size(0)
        h0 = torch.tanh(self.init_h(image_embeds))
        c0 = torch.tanh(self.init_c(image_embeds))
        h0 = h0.view(batch_size, self.num_layers, self.hidden_dim).permute(1, 0, 2).contiguous()
        c0 = c0.view(batch_size, self.num_layers, self.hidden_dim).permute(1, 0, 2).contiguous()
        return h0, c0

    def forward(
        self,
        image_embeds: torch.Tensor,
        caption_ids: torch.Tensor,
        return_details: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Teacher-forced forward pass.

        Shifts ``caption_ids`` of shape ``[B, L]`` into:
        - ``decoder_inputs = caption_ids[:, :-1]`` (``[B, L - 1]``)
        - ``targets = caption_ids[:, 1:]`` (``[B, L - 1]``)
        Returns raw vocabulary logits ``[B, L - 1, vocab_size]`` (no softmax).
        """
        if caption_ids.size(1) < 2:
            raise ValueError(
                f"caption_ids sequence length must be >= 2 for shifting, got {caption_ids.size(1)}."
            )

        decoder_inputs = caption_ids[:, :-1]
        targets = caption_ids[:, 1:]

        embedded = self.embed_dropout(self.embedding(decoder_inputs))
        initial_state = self.init_hidden(image_embeds)
        lstm_outputs, _ = self.lstm(embedded, initial_state)
        logits = self.fc_out(self.output_dropout(lstm_outputs))

        if return_details:
            return {
                "decoder_inputs": decoder_inputs,
                "targets": targets,
                "lstm_outputs": lstm_outputs,
                "logits": logits,
            }
        return logits

    def forward_step(
        self,
        token_ids: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Run a single autoregressive decoding step for tokens ``[B, 1]``."""
        embedded = self.embed_dropout(self.embedding(token_ids))
        lstm_output, next_state = self.lstm(embedded, state)
        logits = self.fc_out(self.output_dropout(lstm_output[:, -1, :]))
        return logits, next_state
