"""
Feature extractor wrapper for extracting intermediate features
from trained 2D classifiers for the sequence model stage.

Uses forward hooks to capture penultimate-layer activations during inference.
"""

import logging
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

logger = logging.getLogger("ich_pipeline")


class FeatureExtractor:
    """Extract features from a trained SliceClassifier's backbone.

    Uses a forward hook on the backbone's global average pooling output
    to capture feature vectors without modifying the model.

    Args:
        model: Trained SliceClassifier model.
        device: Device to run on.
    """

    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model.eval().to(device)
        self.device = device
        self.features = []
        self._hook = None

    def _hook_fn(self, module, input, output):
        """Forward hook to capture features."""
        # Output is (batch, feat_dim) after global pooling
        if isinstance(output, torch.Tensor):
            self.features.append(output.detach().cpu())
        elif isinstance(output, (tuple, list)):
            self.features.append(output[0].detach().cpu())

    def register_hook(self, layer_name: str = "backbone") -> None:
        """Register forward hook on specified layer.

        Args:
            layer_name: Name of the module to hook into.
        """
        target_module = None
        for name, module in self.model.named_modules():
            if name == layer_name:
                target_module = module
                break

        if target_module is None:
            # Fallback: hook the backbone's last layer
            if hasattr(self.model, "backbone"):
                target_module = self.model.backbone
            else:
                raise ValueError(f"Cannot find layer '{layer_name}' in model")

        self._hook = target_module.register_forward_hook(self._hook_fn)
        logger.info(f"Registered feature hook on: {layer_name}")

    def extract(
        self,
        dataloader: torch.utils.data.DataLoader,
        return_predictions: bool = True,
    ) -> dict[str, np.ndarray]:
        """Extract features and predictions from a dataloader.

        Args:
            dataloader: DataLoader yielding (images, labels).
            return_predictions: Also return model predictions.

        Returns:
            Dict with "features" (N, feat_dim) and optionally "predictions" (N, 6).
        """
        self.features = []
        all_predictions = []
        all_labels = []

        with torch.no_grad():
            for images, labels in tqdm(dataloader, desc="Extracting features"):
                images = images.to(self.device)
                outputs = self.model(images)

                if isinstance(outputs, tuple):
                    logits = outputs[0]
                else:
                    logits = outputs

                if return_predictions:
                    all_predictions.append(logits.sigmoid().cpu().numpy())
                all_labels.append(labels.numpy())

        result = {
            "features": torch.cat(self.features, dim=0).numpy(),
            "labels": np.concatenate(all_labels, axis=0),
        }
        if return_predictions:
            result["predictions"] = np.concatenate(all_predictions, axis=0)

        logger.info(f"Extracted features shape: {result['features'].shape}")
        return result

    def cleanup(self) -> None:
        """Remove the forward hook."""
        if self._hook is not None:
            self._hook.remove()
            self._hook = None
