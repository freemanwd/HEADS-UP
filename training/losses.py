"""
Loss functions for ICH classification and sequence model training.

Includes:
  - Weighted BCEWithLogitsLoss (primary loss for 2D classifiers)
  - FocalLoss (for handling class imbalance)
  - WeightedLogLoss (RSNA competition metric)
  - OHEM BCE loss (for sequence model hard example mining)

Reference: SeuTao's tuils/loss_function.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedBCEWithLogitsLoss(nn.Module):
    """BCE loss with per-class weights.

    Applies different weights to each of the 6 hemorrhage classes,
    commonly giving 2x weight to the "any" class since it's the
    catch-all indicator.

    Args:
        class_weights: Per-class weights, length must match num_classes.
        pos_weight: Per-class positive weights for BCEWithLogitsLoss.
    """

    def __init__(
        self,
        class_weights: list[float] | None = None,
        pos_weight: list[float] | None = None,
    ):
        super().__init__()
        if class_weights is None:
            class_weights = [2.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        self.register_buffer(
            "class_weights", torch.tensor(class_weights, dtype=torch.float32)
        )
        pw = torch.tensor(pos_weight) if pos_weight else None
        self.bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pw)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (B, C) raw logits.
            targets: (B, C) binary labels.
        """
        loss = self.bce(logits, targets)  # (B, C)
        weighted = loss * self.class_weights.to(logits.device)
        return weighted.mean()


class FocalLoss(nn.Module):
    """Focal Loss for addressing class imbalance.

    Reduces loss for well-classified examples, focusing training
    on hard misclassified samples.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        alpha: Weighting factor (scalar or per-class).
        gamma: Focusing parameter (higher = more focus on hard examples).
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1 - probs) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma

        if self.alpha is not None:
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            focal_weight = focal_weight * alpha_t

        return (focal_weight * bce_loss).mean()


class OHEMBCELoss(nn.Module):
    """Online Hard Example Mining BCE loss.

    Computes BCE loss for all samples, then backpropagates only
    through the top-k% hardest examples.

    Used primarily in the sequence model training.

    Args:
        ohem_fraction: Fraction of hardest examples to keep (0.0-1.0).
    """

    def __init__(self, ohem_fraction: float = 0.7):
        super().__init__()
        self.ohem_fraction = ohem_fraction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )

        # Keep top-k hardest per class
        batch_size = loss.size(0)
        k = max(1, int(batch_size * self.ohem_fraction))

        if k < batch_size:
            # Sort by loss, keep top-k
            loss_sorted, _ = loss.sort(dim=0, descending=True)
            loss = loss_sorted[:k]

        return loss.mean()


class SequenceModelLoss(nn.Module):
    """Combined loss for the dual-output sequence model.

    The sequence model has two prediction heads:
      - Main output: primary predictions
      - Auxiliary output: intermediate predictions for deep supervision

    Loss = weighted_bce(main) + weighted_bce(aux)

    Args:
        class_weights: Per-class weights.
        ohem_fraction: OHEM fraction (None to disable).
    """

    def __init__(
        self,
        class_weights: list[float] | None = None,
        ohem_fraction: float | None = None,
    ):
        super().__init__()
        if class_weights is None:
            class_weights = [2.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        self.register_buffer(
            "class_weights", torch.tensor(class_weights, dtype=torch.float32)
        )
        self.ohem_fraction = ohem_fraction

    def _weighted_bce(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute per-class weighted BCE.

        Args:
            logits: (B, channels, seq_len, 6) or similar.
            targets: Same shape as logits.
        """
        loss = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )

        # Apply class weights to the last dimension (6 classes)
        weights = self.class_weights.to(logits.device)
        # Reshape weights to broadcast: (1, 1, 1, 6) or appropriate
        while weights.dim() < loss.dim():
            weights = weights.unsqueeze(0)

        weighted_loss = loss * weights

        if self.ohem_fraction is not None:
            # Flatten, sort, keep top fraction
            flat = weighted_loss.flatten()
            k = max(1, int(flat.numel() * self.ohem_fraction))
            topk, _ = flat.topk(k)
            return topk.mean()

        return weighted_loss.mean()

    def forward(
        self,
        main_logits: torch.Tensor,
        aux_logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            main_logits: Primary output from sequence model.
            aux_logits: Auxiliary output from first path.
            targets: Ground truth labels.
        """
        main_loss = self._weighted_bce(main_logits, targets)
        aux_loss = self._weighted_bce(aux_logits, targets)
        return main_loss + aux_loss
