"""
Configuration management using OmegaConf.
Supports YAML files with CLI overrides.
"""

import os
import sys
from pathlib import Path
from typing import Any, Optional

from omegaconf import DictConfig, OmegaConf


def load_config(
    config_path: str = "configs/default.yaml",
    overrides: Optional[list[str]] = None,
) -> DictConfig:
    """Load YAML config with optional CLI overrides.

    Args:
        config_path: Path to the YAML config file.
        overrides: List of dotlist overrides, e.g. ["training.lr=0.001", "model.backbone=resnet50"].

    Returns:
        Merged OmegaConf DictConfig.
    """
    base_cfg = OmegaConf.load(config_path)

    if overrides:
        cli_cfg = OmegaConf.from_dotlist(overrides)
        cfg = OmegaConf.merge(base_cfg, cli_cfg)
    else:
        cfg = base_cfg

    # Resolve interpolations
    OmegaConf.resolve(cfg)
    return cfg


def load_config_from_cli(default_config: str = "configs/default.yaml") -> DictConfig:
    """Load config using CLI arguments.

    Usage:
        python script.py --config configs/custom.yaml training.lr=0.001
    """
    args = sys.argv[1:]
    config_path = default_config
    overrides = []

    i = 0
    while i < len(args):
        if args[i] == "--config" and i + 1 < len(args):
            config_path = args[i + 1]
            i += 2
        else:
            overrides.append(args[i])
            i += 1

    return load_config(config_path, overrides if overrides else None)


def save_config(cfg: DictConfig, path: str) -> None:
    """Save config to YAML file for reproducibility."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        OmegaConf.save(cfg, f)


def ensure_dirs(cfg: DictConfig) -> None:
    """Create all directories specified in config paths."""
    if hasattr(cfg, "paths"):
        for key, path in cfg.paths.items():
            if isinstance(path, str) and not path.startswith("$"):
                Path(path).mkdir(parents=True, exist_ok=True)
