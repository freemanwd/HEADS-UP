"""
Reproducibility utilities — seed everything for deterministic training.
"""

import os
import random

import numpy as np
import torch


def seed_everything(seed: int = 42) -> None:
    """Set random seeds for full reproducibility.

    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    # Deterministic algorithms (may reduce performance slightly)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(mode=True, warn_only=True)


def enable_benchmark_mode() -> None:
    """Enable cuDNN benchmark for faster training (non-deterministic)."""
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def get_device() -> torch.device:
    """Get the best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def print_gpu_info() -> None:
    """Print GPU information if available."""
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            mem_gb = props.total_mem / (1024**3)
            print(f"GPU {i}: {props.name} ({mem_gb:.1f} GB)")
    else:
        print("No GPU available, using CPU")
