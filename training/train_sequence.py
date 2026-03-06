"""
Training loop for the Sequence Model.

Takes OOF predictions and features from the 2D classifiers,
trains the dual-path sequence model with k-fold CV.

Reference: SeuTao's SequenceModel/main.py
"""

import gc
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..data.datasets.sequence_dataset import SequenceDataset
from ..models.sequence.sequence_model import SequenceModel
from ..training.losses import SequenceModelLoss
from ..utils.reproducibility import seed_everything

logger = logging.getLogger("ich_pipeline")


def train_sequence_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> float:
    """Train sequence model for one epoch."""
    model.train()
    total_loss = 0.0
    num_samples = 0

    for features, predictions, labels in tqdm(dataloader, desc="Seq Train", leave=False):
        features = features.float().to(device)
        predictions = predictions.float().to(device)
        labels = labels.float().to(device)

        optimizer.zero_grad()
        main_out, aux_out = model(features, predictions)
        loss = criterion(main_out, aux_out, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * predictions.size(0)
        num_samples += predictions.size(0)

    return total_loss / max(num_samples, 1)


@torch.no_grad()
def validate_sequence(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Validate sequence model."""
    model.eval()
    total_loss = 0.0
    num_samples = 0

    for features, predictions, labels in tqdm(dataloader, desc="Seq Val", leave=False):
        features = features.float().to(device)
        predictions = predictions.float().to(device)
        labels = labels.float().to(device)

        main_out, _ = model(features, predictions)
        # Use only main output for validation loss
        loss = nn.functional.binary_cross_entropy_with_logits(
            main_out, labels, reduction="mean"
        )

        batch_seq_len = predictions.size(2)
        total_loss += loss.item() * batch_seq_len
        num_samples += batch_seq_len

    return total_loss / max(num_samples, 1)


def train_sequence_model(
    study_dict: dict,
    cfg,
    device: torch.device,
) -> dict:
    """Train the sequence model across all folds.

    Args:
        study_dict: Dict mapping study_id → {features, predictions, labels}.
        cfg: Configuration.
        device: Device.

    Returns:
        Dictionary with fold metrics and model paths.
    """
    seed_everything(cfg.training.seed)
    seq_cfg = cfg.sequence_training
    model_cfg = cfg.sequence

    study_ids = list(study_dict.keys())
    kf = KFold(n_splits=cfg.training.num_folds, shuffle=True, random_state=48)

    save_dir = Path(cfg.paths.checkpoint_dir) / "sequence_model"
    save_dir.mkdir(parents=True, exist_ok=True)

    fold_metrics = {}

    # Determine model dimensions from data
    sample = next(iter(study_dict.values()))
    num_models = sample["predictions"].shape[2]
    feature_dim = sample["features"].shape[1]
    num_feature_channels = sample["features"].shape[2] if sample["features"].ndim > 2 else num_models

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(study_ids)):
        logger.info(f"Sequence Model — Fold {fold_idx}")

        train_ids = [study_ids[i] for i in train_idx]
        val_ids = [study_ids[i] for i in val_idx]

        # Datasets
        train_data = SequenceDataset(
            study_dict, train_ids,
            seq_len=model_cfg.max_seq_len,
            mode="train",
            add_position=model_cfg.add_position,
        )
        val_data = SequenceDataset(
            study_dict, val_ids,
            seq_len=-1,  # Variable length for validation
            mode="valid",
            add_position=model_cfg.add_position,
        )

        train_loader = DataLoader(
            train_data, batch_size=seq_cfg.batch_size,
            shuffle=True, num_workers=8, pin_memory=True, drop_last=True,
        )
        val_loader = DataLoader(
            val_data, batch_size=1,
            shuffle=False, num_workers=8, pin_memory=True,
        )

        # Model
        ensemble_channels = num_models + 1  # +1 for path1 output
        if model_cfg.add_position:
            ensemble_channels += 2

        model = SequenceModel(
            num_models=ensemble_channels - 1 - (2 if model_cfg.add_position else 0),
            feature_dim=model_cfg.feature_dim,
            num_feature_channels=num_feature_channels,
            hidden_dim=model_cfg.hidden_dim,
            lstm_layers=model_cfg.lstm_layers,
            dropout=model_cfg.dropout,
            add_position=model_cfg.add_position,
        ).to(device)

        optimizer = optim.Adam(model.parameters(), lr=seq_cfg.lr)
        scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=list(seq_cfg.scheduler_milestones),
            gamma=seq_cfg.scheduler_gamma,
        )

        criterion = SequenceModelLoss(
            class_weights=[2.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        )

        best_val_loss = float("inf")

        for epoch in range(seq_cfg.epochs):
            train_loss = train_sequence_one_epoch(
                model, train_loader, criterion, optimizer, device
            )
            val_loss = validate_sequence(model, val_loader, criterion, device)
            scheduler.step()

            logger.info(
                f"  Epoch {epoch+1:3d} | Train: {train_loss:.5f} | Val: {val_loss:.5f}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    model.state_dict(),
                    str(save_dir / f"fold_{fold_idx}.pt"),
                )
                logger.info(f"    → Saved best (val_loss={val_loss:.5f})")

        fold_metrics[fold_idx] = {"val_loss": best_val_loss}

        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

    logger.info(f"Sequence training complete. Results: {fold_metrics}")
    return {"fold_metrics": fold_metrics, "save_dir": str(save_dir)}
