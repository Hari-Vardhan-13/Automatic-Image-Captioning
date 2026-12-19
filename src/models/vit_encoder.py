"""Vision Transformer (ViT-B/16) spatial patch encoder."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ViT_B_16_Weights, vit_b_16


class ViTEncoder(nn.Module):
    """Pretrained ViT-B/16 encoder preserving all 196 spatial patch tokens.

    Removes the original classification head, extracts final transformer encoder
    patch representations ``[B, 196, 768]`` (excluding the ``[CLS]`` token), and
    projects them through a trainable linear layer to ``[B, 196, embed_dim]``.
    When ``freeze_backbone=True``, backbone parameters remain frozen and the
    backbone is forced into ``eval()`` mode even during ``model.train()``.
    """

    RAW_FEATURE_DIM = 768
    NUM_PATCH_TOKENS = 196

    def __init__(
        self,
        embed_dim: int = 256,
        pretrained: bool = True,
        freeze_backbone: bool = True,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.pretrained = bool(pretrained)
        self.freeze_backbone = bool(freeze_backbone)

        weights = ViT_B_16_Weights.DEFAULT if self.pretrained else None
        vit = vit_b_16(weights=weights)
        # Remove classification head so only patch feature extraction remains.
        vit.heads = nn.Identity()

        self.backbone = vit
        self.projection = nn.Linear(self.RAW_FEATURE_DIM, self.embed_dim)

        self.set_backbone_frozen(self.freeze_backbone)

    def set_backbone_frozen(self, freeze: bool) -> None:
        """Freeze or unfreeze all ViT-B/16 backbone parameters."""
        self.freeze_backbone = bool(freeze)
        for param in self.backbone.parameters():
            param.requires_grad = not self.freeze_backbone
        if self.freeze_backbone:
            self.backbone.eval()

    def train(self, mode: bool = True) -> ViTEncoder:
        """Keep frozen ViT backbone in eval mode to disable internal dropout."""
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def _encode_patch_tokens(self, images: torch.Tensor) -> torch.Tensor:
        x = self.backbone._process_input(images)
        batch_size = x.shape[0]
        batch_class_token = self.backbone.class_token.expand(batch_size, -1, -1)
        x = torch.cat([batch_class_token, x], dim=1)
        x = self.backbone.encoder(x)
        # Exclude CLS token (index 0) and retain all 196 spatial patch tokens.
        return x[:, 1:, :]

    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        """Extract raw spatial patch features ``[B, 196, 768]`` (cacheable)."""
        if self.freeze_backbone:
            with torch.no_grad():
                return self._encode_patch_tokens(images)
        return self._encode_patch_tokens(images)

    def project_features(self, features: torch.Tensor) -> torch.Tensor:
        """Project patch tokens ``[B, 196, 768]`` to ``[B, 196, embed_dim]``."""
        return self.projection(features)

    def forward(
        self,
        images: torch.Tensor,
        return_raw_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Encode images ``[B, 3, 224, 224]`` into visual memory ``[B, 196, embed_dim]``."""
        raw_features = self.extract_features(images)
        projected = self.project_features(raw_features)
        if return_raw_features:
            return projected, raw_features
        return projected
