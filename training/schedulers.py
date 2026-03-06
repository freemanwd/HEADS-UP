"""
Learning rate schedulers for ICH training.

Includes cosine annealing with warm restarts (from SeuTao's WarmRestart),
modernized to use PyTorch's built-in CosineAnnealingWarmRestarts.
"""

import math

import torch
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    MultiStepLR,
    OneCycleLR,
    _LRScheduler,
)


class WarmupCosineScheduler(_LRScheduler):
    """Cosine annealing with linear warmup.

    Warms up linearly for `warmup_epochs`, then follows cosine annealing
    with warm restarts (SGDR).

    Args:
        optimizer: Wrapped optimizer.
        warmup_epochs: Number of warmup epochs.
        T_0: Initial cycle length after warmup.
        T_mult: Cycle length multiplier.
        eta_min: Minimum learning rate.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int = 5,
        T_0: int = 5,
        T_mult: int = 2,
        eta_min: float = 1e-6,
        last_epoch: int = -1,
    ):
        self.warmup_epochs = warmup_epochs
        self.T_0 = T_0
        self.T_mult = T_mult
        self.eta_min = eta_min
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            # Linear warmup
            alpha = self.last_epoch / max(self.warmup_epochs, 1)
            return [base_lr * alpha for base_lr in self.base_lrs]
        else:
            # Cosine annealing with warm restarts
            epoch = self.last_epoch - self.warmup_epochs
            T_cur = self.T_0
            T_i = 0

            while epoch >= T_cur:
                epoch -= T_cur
                T_i += 1
                T_cur = self.T_0 * (self.T_mult ** T_i)

            cos_value = math.cos(math.pi * epoch / T_cur)
            return [
                self.eta_min + (base_lr - self.eta_min) * (1 + cos_value) / 2
                for base_lr in self.base_lrs
            ]


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg,
    steps_per_epoch: int | None = None,
) -> _LRScheduler:
    """Create a learning rate scheduler from config.

    Args:
        optimizer: The optimizer.
        cfg: Configuration with scheduler parameters.
        steps_per_epoch: Required for OneCycleLR.

    Returns:
        Learning rate scheduler.
    """
    name = cfg.training.scheduler.name

    if name == "cosine_warm_restart":
        return WarmupCosineScheduler(
            optimizer,
            warmup_epochs=10,
            T_0=cfg.training.scheduler.T_0,
            T_mult=cfg.training.scheduler.T_mult,
            eta_min=cfg.training.scheduler.eta_min,
        )
    elif name == "cosine":
        return CosineAnnealingLR(
            optimizer,
            T_max=cfg.training.epochs,
            eta_min=cfg.training.scheduler.eta_min,
        )
    elif name == "multistep":
        return MultiStepLR(
            optimizer,
            milestones=cfg.training.scheduler.get("milestones", [30, 60]),
            gamma=cfg.training.scheduler.get("gamma", 0.1),
        )
    elif name == "onecycle":
        assert steps_per_epoch is not None
        return OneCycleLR(
            optimizer,
            max_lr=cfg.training.optimizer.lr,
            steps_per_epoch=steps_per_epoch,
            epochs=cfg.training.epochs,
        )
    else:
        raise ValueError(f"Unknown scheduler: {name}")
