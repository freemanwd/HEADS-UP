"""
Optimizer factory for ICH training.
"""

import torch
from torch.optim import SGD, Adam, AdamW


def create_optimizer(
    params,
    cfg,
) -> torch.optim.Optimizer:
    """Create an optimizer from config.

    Args:
        params: Model parameters.
        cfg: Configuration with optimizer settings.

    Returns:
        Optimizer instance.
    """
    opt_cfg = cfg.training.optimizer
    name = opt_cfg.name.lower()

    if name == "adamw":
        return AdamW(
            params,
            lr=opt_cfg.lr,
            betas=tuple(opt_cfg.betas),
            weight_decay=opt_cfg.weight_decay,
        )
    elif name == "adam":
        return Adam(
            params,
            lr=opt_cfg.lr,
            betas=tuple(opt_cfg.betas),
            weight_decay=opt_cfg.get("weight_decay", 0),
        )
    elif name == "sgd":
        return SGD(
            params,
            lr=opt_cfg.lr,
            momentum=opt_cfg.get("momentum", 0.9),
            weight_decay=opt_cfg.weight_decay,
            nesterov=True,
        )
    else:
        raise ValueError(f"Unknown optimizer: {name}")
