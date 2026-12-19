"""CNN image encoder built on pretrained torchvision ResNet50."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50


class CNNEncoder(nn.Module):
    """Pretrained ResNet50 feature extractor with trainable linear projection.

    Extracts 2048-D global-average-pooled features from ResNet50 and projects
    them to ``embed_dim`` (256 by default). When ``freeze_backbone=True``,
    all ResNet50 parameters are frozen and the backbone stays in ``eval()``
    mode even when ``model.train()`` is called, preserving pretrained BatchNorm
    running statistics.
    """

    RAW_FEATURE_DIM = 2048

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

        weights = ResNet50_Weights.DEFAULT if self.pretrained else None
        resnet = resnet50(weights=weights)

        # Keep all layers up through adaptive global average pooling (outputs [B, 2048, 1, 1]).
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.projection = nn.Linear(self.RAW_FEATURE_DIM, self.embed_dim)

        self.set_backbone_frozen(self.freeze_backbone)

    def set_backbone_frozen(self, freeze: bool) -> None:
        """Freeze or unfreeze the ResNet50 backbone parameters."""
        self.freeze_backbone = bool(freeze)
        for param in self.backbone.parameters():
            param.requires_grad = not self.freeze_backbone
        if self.freeze_backbone:
            self.backbone.eval()

    def train(self, mode: bool = True) -> CNNEncoder:
        """Keep frozen backbone in eval mode to protect BatchNorm statistics."""
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        """Extract 2048-D pooled CNN features (supports future feature caching)."""
        if self.freeze_backbone:
            with torch.no_grad():
                features = self.backbone(images)
        else:
            features = self.backbone(images)
        return torch.flatten(features, start_dim=1)

    def project_features(self, features: torch.Tensor) -> torch.Tensor:
        """Project 2048-D CNN features into the ``embed_dim`` caption space."""
        return self.projection(features)

    def forward(
        self,
        images: torch.Tensor,
        return_raw_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Encode images ``[B, 3, 224, 224]`` to embeddings ``[B, embed_dim]``."""
        raw_features = self.extract_features(images)
        embeddings = self.project_features(raw_features)
        if return_raw_features:
            return embeddings, raw_features
        return embeddings
