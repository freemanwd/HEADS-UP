"""
Training loop for 2D Slice Classifiers.

Trains multiple backbone architectures with k-fold cross-validation,
mixed precision, and saves OOF predictions + features for the sequence model.

Reference: SeuTao's 2DNet/src/train.py, modernized for PyTorch 2.x.
"""

import gc
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from ..data.datasets.slice_dataset import (
    LABEL_COLS,
    SliceTrainDataset,
    SliceValDataset,
    build_train_augmentation,
    build_val_augmentation,
)
from ..models.classifiers.slice_classifier import SliceClassifier
from ..training.losses import FocalLoss, WeightedBCEWithLogitsLoss
from ..training.metrics import compute_auroc, weighted_log_loss
from ..training.optimizers import create_optimizer
from ..training.schedulers import create_scheduler
from ..utils.reproducibility import seed_everything

logger = logging.getLogger("ich_pipeline")


def train_one_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: GradScaler | None = None,
    accumulation_steps: int = 1,
) -> float:
    """Train for one epoch.

    Args:
        model: The classifier model.
        dataloader: Training DataLoader.
        criterion: Loss function.
        optimizer: Optimizer.
        device: Device.
        scaler: GradScaler for mixed precision.
        accumulation_steps: Gradient accumulation steps.

    Returns:
        Average training loss.
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    optimizer.zero_grad()

    for batch_idx, (images, targets) in enumerate(
        tqdm(dataloader, desc="Training", leave=False)
    ):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if scaler is not None:
            with autocast():
                logits = model(images)
                if isinstance(logits, tuple):
                    logits = logits[0]
                loss = criterion(logits, targets) / accumulation_steps

            scaler.scale(loss).backward()

            if (batch_idx + 1) % accumulation_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        else:
            logits = model(images)
            if isinstance(logits, tuple):
                logits = logits[0]
            loss = criterion(logits, targets) / accumulation_steps
            loss.backward()

            if (batch_idx + 1) % accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()

        total_loss += loss.item() * accumulation_steps
        num_batches += 1

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Validate and compute metrics.

    Args:
        model: The classifier model.
        dataloader: Validation DataLoader.
        criterion: Loss function.
        device: Device.

    Returns:
        Tuple of (val_loss, all_predictions, all_targets).
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_preds = []
    all_targets = []

    for images, targets in tqdm(dataloader, desc="Validating", leave=False):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits = model(images)
        if isinstance(logits, tuple):
            logits = logits[0]

        loss = criterion(logits, targets)
        total_loss += loss.item()
        num_batches += 1

        probs = torch.sigmoid(logits)
        all_preds.append(probs.cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    val_loss = total_loss / max(num_batches, 1)

    return val_loss, all_preds, all_targets


@torch.no_grad()
def extract_features_and_predictions(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract features and predictions from trained model.

    Args:
        model: Trained SliceClassifier.
        dataloader: DataLoader.
        device: Device.

    Returns:
        Tuple of (features [N, feat_dim], predictions [N, 6]).
    """
    model.eval()
    all_features = []
    all_preds = []

    for images, _ in tqdm(dataloader, desc="Extracting", leave=False):
        images = images.to(device, non_blocking=True)
        logits, features = model(images, return_features=True)
        probs = torch.sigmoid(logits)

        all_features.append(features.cpu().numpy())
        all_preds.append(probs.cpu().numpy())

    return (
        np.concatenate(all_features, axis=0),
        np.concatenate(all_preds, axis=0),
    )


def train_single_backbone(
    backbone_name: str,
    df: pd.DataFrame,
    png_dir: str,
    cfg,
    device: torch.device,
) -> dict:
    """Train a single backbone across all folds.

    Args:
        backbone_name: timm model name.
        df: DataFrame with fold assignments and labels.
        png_dir: PNG directory.
        cfg: Configuration.
        device: Device.

    Returns:
        Dictionary with OOF predictions, features, and fold metrics.
    """
    seed_everything(cfg.training.seed)
    num_folds = cfg.training.num_folds
    checkpoint_dir = Path(cfg.paths.checkpoint_dir) / backbone_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    oof_predictions = np.zeros((len(df), 6))
    oof_features = []
    fold_metrics = {}

    for fold in range(num_folds):
        logger.info(f"{'='*60}")
        logger.info(f"Training {backbone_name} — Fold {fold}/{num_folds}")
        logger.info(f"{'='*60}")

        # Split data
        train_studies = df[df["fold"] != fold]["study_instance_uid"].unique().tolist()
        val_mask = df["fold"] == fold
        val_filenames = df[val_mask]["filename"].tolist()

        # Build transforms and datasets
        train_transform = build_train_augmentation(cfg)
        val_transform = build_val_augmentation(cfg)

        train_dataset = SliceTrainDataset(df, train_studies, png_dir, train_transform)
        val_dataset = SliceValDataset(df, val_filenames, png_dir, val_transform)

        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=cfg.training.batch_size,
            shuffle=True,
            num_workers=cfg.hardware.num_workers,
            pin_memory=cfg.hardware.pin_memory,
            drop_last=True,
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=cfg.training.val_batch_size,
            shuffle=False,
            num_workers=cfg.hardware.num_workers,
            pin_memory=cfg.hardware.pin_memory,
            drop_last=False,
        )

        # Create model
        model = SliceClassifier(
            backbone_name=backbone_name,
            num_classes=cfg.model.num_classes,
            pretrained=cfg.model.pretrained,
            drop_rate=cfg.model.drop_rate,
        ).to(device)

        if torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)

        # Loss, optimizer, scheduler
        criterion = WeightedBCEWithLogitsLoss(
            class_weights=list(cfg.training.loss.class_weights)
        )
        optimizer = create_optimizer(model.parameters(), cfg)
        scheduler = create_scheduler(optimizer, cfg)

        # Mixed precision
        scaler = GradScaler() if cfg.training.amp and device.type == "cuda" else None

        # Training loop
        best_loss = float("inf")
        patience_counter = 0

        for epoch in range(cfg.training.epochs):
            start = time.time()

            train_loss = train_one_epoch(
                model, train_loader, criterion, optimizer, device, scaler,
                cfg.training.gradient_accumulation_steps,
            )

            val_loss, val_preds, val_targets = validate(
                model, val_loader, criterion, device
            )

            scheduler.step()
            elapsed = time.time() - start

            # Metrics
            aurocs = compute_auroc(val_targets, val_preds)
            _, wll = weighted_log_loss(val_preds, val_targets)
            mean_auc = np.mean(aurocs)

            logger.info(
                f"Epoch {epoch+1:3d} | "
                f"Train Loss: {train_loss:.5f} | "
                f"Val Loss: {val_loss:.5f} | "
                f"WLL: {wll:.5f} | "
                f"mAUC: {mean_auc:.4f} | "
                f"Time: {elapsed:.0f}s"
            )

            # Save best model
            if val_loss < best_loss:
                best_loss = val_loss
                patience_counter = 0
                save_path = checkpoint_dir / f"{backbone_name}_fold{fold}_best.pth"
                state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
                torch.save(
                    {
                        "epoch": epoch,
                        "state_dict": state,
                        "val_loss": val_loss,
                        "aurocs": aurocs,
                    },
                    str(save_path),
                )
                logger.info(f"  → Saved best model (val_loss={val_loss:.5f})")
            else:
                patience_counter += 1
                if patience_counter >= cfg.training.early_stopping_patience:
                    logger.info(f"  → Early stopping at epoch {epoch+1}")
                    break

        # Load best model and extract OOF predictions + features
        best_ckpt = checkpoint_dir / f"{backbone_name}_fold{fold}_best.pth"
        state = torch.load(str(best_ckpt), map_location=device, weights_only=True)
        if hasattr(model, "module"):
            model.module.load_state_dict(state["state_dict"])
        else:
            model.load_state_dict(state["state_dict"])

        # Extract OOF features and predictions
        features, predictions = extract_features_and_predictions(
            model if not hasattr(model, "module") else model.module,
            val_loader,
            device,
        )

        val_indices = df[val_mask].index.tolist()
        oof_predictions[val_indices] = predictions
        oof_features.append((val_indices, features))

        fold_metrics[fold] = {
            "val_loss": best_loss,
            "aurocs": aurocs,
            "wll": wll,
        }

        # Cleanup
        del model, optimizer, scheduler, scaler
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Save OOF predictions
    oof_dir = Path(cfg.paths.feature_dir) / backbone_name
    oof_dir.mkdir(parents=True, exist_ok=True)
    np.save(str(oof_dir / "oof_predictions.npy"), oof_predictions)

    # Save features per study
    all_features = np.zeros((len(df), features.shape[1]))
    for indices, feats in oof_features:
        all_features[indices] = feats
    np.save(str(oof_dir / "oof_features.npy"), all_features)

    logger.info(f"Saved OOF predictions and features to {oof_dir}")

    return {
        "oof_predictions": oof_predictions,
        "fold_metrics": fold_metrics,
    }


def train_all_backbones(
    df: pd.DataFrame,
    png_dir: str,
    cfg,
    device: torch.device,
) -> dict:
    """Train all configured backbones.

    Args:
        df: DataFrame with fold assignments and labels.
        png_dir: PNG directory.
        cfg: Configuration.
        device: Device.

    Returns:
        Dictionary with results per backbone.
    """
    results = {}
    for backbone_name in cfg.model.backbones:
        logger.info(f"\n{'#'*60}")
        logger.info(f"# Training backbone: {backbone_name}")
        logger.info(f"{'#'*60}\n")
        results[backbone_name] = train_single_backbone(
            backbone_name, df, png_dir, cfg, device
        )
    return results
