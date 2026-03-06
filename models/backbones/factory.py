"""
Backbone factory using timm for flexible model creation.

Supports any model from the timm library, with special handling for
medical imaging (3-channel multi-window input, feature extraction).

Key backbones for ICH detection:
  - tf_efficientnetv2_m: Strong accuracy/speed tradeoff
  - convnext_base: Modern pure-CNN with strong performance
  - seresnextaa101d_32x8d: SE-ResNeXt (continuity with SeuTao's approach)
"""

import logging
from typing import Optional

import timm
import torch
import torch.nn as nn

logger = logging.getLogger("ich_pipeline")

# Recommended backbones for ICH detection, ordered by accuracy/speed tradeoff
RECOMMENDED_BACKBONES = [
    "tf_efficientnetv2_m",
    "convnext_base",
    "seresnextaa101d_32x8d",
    "tf_efficientnetv2_s",
    "convnext_small",
    "resnet50d",
]


def create_backbone(
    name: str,
    pretrained: bool = True,
    in_channels: int = 3,
    features_only: bool = False,
) -> nn.Module:
    """Create a backbone model from timm.

    Args:
        name: timm model name (e.g., "tf_efficientnetv2_m").
        pretrained: Use ImageNet-pretrained weights.
        in_channels: Number of input channels (3 for multi-window).
        features_only: If True, return feature maps instead of classification output.

    Returns:
        Backbone model with no classification head (num_classes=0).
    """
    model = timm.create_model(
        name,
        pretrained=pretrained,
        num_classes=0,  # Remove classification head
        in_chans=in_channels,
        features_only=features_only,
    )
    logger.info(
        f"Created backbone: {name} "
        f"(pretrained={pretrained}, features={model.num_features})"
    )
    return model


def get_backbone_feature_dim(name: str) -> int:
    """Get the output feature dimension of a backbone.

    Args:
        name: timm model name.

    Returns:
        Number of output features.
    """
    model = timm.create_model(name, pretrained=False, num_classes=0)
    return model.num_features


def list_available_backbones(filter_str: str = "") -> list[str]:
    """List available timm models, optionally filtered.

    Args:
        filter_str: Filter string (e.g., "efficientnet", "convnext").

    Returns:
        List of matching model names.
    """
    if filter_str:
        return timm.list_models(f"*{filter_str}*", pretrained=True)
    return timm.list_models(pretrained=True)
