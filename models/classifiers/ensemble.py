"""
Multi-backbone ensemble manager for ICH classification.

Manages multiple SliceClassifier instances, each with a different backbone,
and combines their predictions through configurable strategies.
"""

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .slice_classifier import SliceClassifier

logger = logging.getLogger("ich_pipeline")


class ClassifierEnsemble:
    """Ensemble of multiple SliceClassifier models.

    Manages loading, inference, and prediction aggregation across
    multiple backbone architectures and folds.

    Args:
        backbone_names: List of backbone names.
        num_classes: Number of output classes.
        device: Torch device.
        aggregation: How to combine predictions ("mean", "weighted_mean", "max").
    """

    def __init__(
        self,
        backbone_names: list[str],
        num_classes: int = 6,
        device: torch.device = torch.device("cpu"),
        aggregation: str = "mean",
    ):
        self.backbone_names = backbone_names
        self.num_classes = num_classes
        self.device = device
        self.aggregation = aggregation
        self.models: list[nn.Module] = []
        self.weights: list[float] = [1.0] * len(backbone_names)

    def load_models(
        self,
        checkpoint_dir: str,
        fold: int | None = None,
    ) -> None:
        """Load trained model checkpoints.

        Args:
            checkpoint_dir: Directory containing model checkpoints.
            fold: Specific fold to load, or None for best model.
        """
        self.models = []
        for name in self.backbone_names:
            model = SliceClassifier(backbone_name=name, num_classes=self.num_classes)

            ckpt_pattern = f"{name}_fold{fold}_best.pth" if fold is not None else f"{name}_best.pth"
            ckpt_path = Path(checkpoint_dir) / ckpt_pattern

            if ckpt_path.exists():
                state = torch.load(str(ckpt_path), map_location=self.device, weights_only=True)
                if "state_dict" in state:
                    state = state["state_dict"]
                # Remove DataParallel prefix if present
                state = {
                    k.replace("module.", ""): v for k, v in state.items()
                }
                model.load_state_dict(state, strict=False)
                logger.info(f"Loaded checkpoint: {ckpt_path}")
            else:
                logger.warning(f"Checkpoint not found: {ckpt_path}")

            model = model.eval().to(self.device)
            self.models.append(model)

    def set_weights(self, weights: list[float]) -> None:
        """Set per-model weights for weighted averaging."""
        assert len(weights) == len(self.models)
        self.weights = weights

    @torch.no_grad()
    def predict(
        self, images: torch.Tensor, return_individual: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Run ensemble prediction on a batch of images.

        Args:
            images: Input tensor (B, C, H, W).
            return_individual: Also return per-model predictions.

        Returns:
            Aggregated probabilities (B, num_classes), and optionally
            list of per-model probabilities.
        """
        images = images.to(self.device)
        all_probs = []

        for model in self.models:
            logits = model(images)
            if isinstance(logits, tuple):
                logits = logits[0]
            probs = torch.sigmoid(logits)
            all_probs.append(probs)

        # Aggregate
        if self.aggregation == "mean":
            ensemble_probs = torch.stack(all_probs).mean(dim=0)
        elif self.aggregation == "weighted_mean":
            weights = torch.tensor(self.weights, device=self.device).view(-1, 1, 1)
            stacked = torch.stack(all_probs)
            ensemble_probs = (stacked * weights).sum(dim=0) / weights.sum()
        elif self.aggregation == "max":
            ensemble_probs = torch.stack(all_probs).max(dim=0).values
        else:
            raise ValueError(f"Unknown aggregation: {self.aggregation}")

        if return_individual:
            return ensemble_probs, all_probs
        return ensemble_probs

    @torch.no_grad()
    def predict_with_features(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run prediction and also extract features from each model.

        Args:
            images: Input tensor (B, C, H, W).

        Returns:
            Tuple of (ensemble_probs, list_of_features_per_model).
        """
        images = images.to(self.device)
        all_probs = []
        all_features = []

        for model in self.models:
            logits, features = model(images, return_features=True)
            probs = torch.sigmoid(logits)
            all_probs.append(probs)
            all_features.append(features)

        ensemble_probs = torch.stack(all_probs).mean(dim=0)
        return ensemble_probs, all_features
