"""
2D Slice Classifier for ICH detection and classification.

Takes a 3-channel image (multi-window or adjacent-slice context) and
outputs 6 logits for the hemorrhage types:
  [any, epidural, intraparenchymal, intraventricular, subarachnoid, subdural]

Architecture:
  backbone (timm) → AdaptiveAvgPool2d(1) → Dropout → Linear(feat_dim, 6)

The model also returns intermediate features for the sequence model stage.
"""

import logging

import torch
import torch.nn as nn

from ..backbones.factory import create_backbone

logger = logging.getLogger("ich_pipeline")


class SliceClassifier(nn.Module):
    """2D slice-level ICH classifier.

    Args:
        backbone_name: timm model name for the backbone.
        num_classes: Number of output classes (6 for ICH).
        pretrained: Use ImageNet pretrained weights.
        drop_rate: Dropout rate before the classification head.
        in_channels: Number of input channels.
    """

    def __init__(
        self,
        backbone_name: str = "tf_efficientnetv2_m",
        num_classes: int = 6,
        pretrained: bool = True,
        drop_rate: float = 0.3,
        in_channels: int = 3,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = num_classes

        # Create backbone (returns features, no classification head)
        self.backbone = create_backbone(
            backbone_name, pretrained=pretrained, in_channels=in_channels
        )
        feat_dim = self.backbone.num_features

        # Classification head
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=drop_rate)
        self.classifier = nn.Linear(feat_dim, num_classes)

        # Store feature dimension for downstream use
        self.feat_dim = feat_dim

        logger.info(
            f"SliceClassifier: {backbone_name} → {feat_dim} → {num_classes} classes"
        )

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input images, shape (B, C, H, W).
            return_features: If True, also return pooled features.

        Returns:
            Logits (B, num_classes), and optionally features (B, feat_dim).
        """
        features = self.backbone(x)

        # Handle different backbone output formats
        if isinstance(features, (list, tuple)):
            features = features[-1]  # Use last feature map

        # Global average pooling
        pooled = self.pool(features).flatten(1)  # (B, feat_dim)

        # Classification
        logits = self.classifier(self.dropout(pooled))

        if return_features:
            return logits, pooled
        return logits

    def get_feature_dim(self) -> int:
        """Return the feature dimension of the backbone output."""
        return self.feat_dim


class SliceClassifierWithAux(nn.Module):
    """Slice classifier with an auxiliary classification head.

    The auxiliary head can be used for deep supervision or
    multi-task learning (e.g., predicting hemorrhage + metadata).

    Args:
        backbone_name: timm model name.
        num_classes: Primary output classes.
        num_aux_classes: Auxiliary output classes.
        pretrained: Use pretrained weights.
        drop_rate: Dropout rate.
    """

    def __init__(
        self,
        backbone_name: str = "tf_efficientnetv2_m",
        num_classes: int = 6,
        num_aux_classes: int = 6,
        pretrained: bool = True,
        drop_rate: float = 0.3,
    ):
        super().__init__()
        self.backbone = create_backbone(backbone_name, pretrained=pretrained)
        feat_dim = self.backbone.num_features

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=drop_rate)

        self.primary_head = nn.Linear(feat_dim, num_classes)
        self.aux_head = nn.Linear(feat_dim, num_aux_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        if isinstance(features, (list, tuple)):
            features = features[-1]
        pooled = self.pool(features).flatten(1)
        pooled = self.dropout(pooled)
        return self.primary_head(pooled), self.aux_head(pooled)
