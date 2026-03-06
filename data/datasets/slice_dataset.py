"""
2D Slice Dataset with adjacent-slice context.

Loads multi-window PNG images and stacks the current slice with its
neighbors (slice[i-1], slice[i], slice[i+1]) to provide spatial context,
following SeuTao's approach.

Supports two input modes:
  1. Multi-window PNG (3-ch): Each PNG already has brain/subdural/bone windows
  2. Adjacent-slice stacking (3-ch): Grayscale PNGs from neighboring slices

The training dataset samples by study with position-weighted selection
to oversample central slices (which more often contain hemorrhage).
"""

import logging
import math
import random
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger("ich_pipeline")

# Label columns in order
LABEL_COLS = ["any", "epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]


def _generate_position_weights(length: int) -> list[int]:
    """Generate position-weighted sampling indices.

    Central slices get higher weight since hemorrhage is more common there.
    Mirrors SeuTao's generate_random_list approach.
    """
    weights = []
    for i in range(length):
        if i <= length / 2:
            w = max(1, int(i / 4))
        else:
            w = max(1, int((length - i) / 4))
        weights.extend([i] * w)
    return weights


def build_train_augmentation(cfg) -> A.Compose:
    """Build training augmentation pipeline from config."""
    aug_cfg = cfg.augmentation.train
    return A.Compose([
        A.HorizontalFlip(p=aug_cfg.horizontal_flip_p),
        A.ShiftScaleRotate(
            shift_limit=aug_cfg.shift_limit,
            scale_limit=aug_cfg.scale_limit,
            rotate_limit=aug_cfg.rotate_limit,
            border_mode=cv2.BORDER_CONSTANT,
            value=0,
            p=0.7,
        ),
        A.RandomResizedCrop(
            size=(cfg.preprocessing.image_size, cfg.preprocessing.image_size),
            scale=tuple(aug_cfg.random_crop_scale),
            ratio=(0.9, 1.1),
            p=0.5,
        ),
        A.CoarseDropout(
            max_holes=aug_cfg.coarse_dropout_max_holes,
            max_height=32,
            max_width=32,
            fill=0,
            p=aug_cfg.coarse_dropout_p,
        ),
        A.Resize(cfg.preprocessing.image_size, cfg.preprocessing.image_size),
        A.Normalize(
            mean=(0.456, 0.456, 0.456),
            std=(0.224, 0.224, 0.224),
            max_pixel_value=255.0,
        ),
    ])


def build_val_augmentation(cfg) -> A.Compose:
    """Build validation augmentation pipeline from config."""
    return A.Compose([
        A.Resize(cfg.preprocessing.image_size, cfg.preprocessing.image_size),
        A.CenterCrop(
            int(cfg.preprocessing.image_size * cfg.augmentation.val.center_crop_ratio),
            int(cfg.preprocessing.image_size * cfg.augmentation.val.center_crop_ratio),
        ),
        A.Resize(cfg.preprocessing.image_size, cfg.preprocessing.image_size),
        A.Normalize(
            mean=(0.456, 0.456, 0.456),
            std=(0.224, 0.224, 0.224),
            max_pixel_value=255.0,
        ),
    ])


class SliceTrainDataset(Dataset):
    """Training dataset that samples by study with adjacent-slice context.

    For each sample:
      1. Randomly selects a study
      2. Samples a slice (position-weighted toward center)
      3. Loads the slice and its neighbors as 3 channels
      4. Applies augmentation

    Args:
        df: DataFrame with columns: study_instance_uid, slice_index, filename, + label columns.
        study_ids: List of study UIDs to include.
        png_dir: Directory containing PNG files.
        transform: Albumentations transform pipeline.
        use_multiwindow_png: If True, PNGs are already 3-channel. If False, stack neighbors.
        samples_per_study: How many samples per study per epoch.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        study_ids: list[str],
        png_dir: str,
        transform: A.Compose | None = None,
        use_multiwindow_png: bool = True,
        samples_per_study: int = 4,
    ):
        self.df = df[df["study_instance_uid"].isin(study_ids)].copy()
        self.study_ids = study_ids
        self.png_dir = Path(png_dir)
        self.transform = transform
        self.use_multiwindow = use_multiwindow_png
        self.samples_per_study = samples_per_study

        # Pre-group by study for fast lookup
        self.study_groups = {
            sid: group.sort_values("slice_index").reset_index(drop=True)
            for sid, group in self.df.groupby("study_instance_uid")
        }

    def __len__(self) -> int:
        return len(self.study_ids) * self.samples_per_study

    def _load_image(self, filename: str) -> np.ndarray:
        """Load a PNG image, handling both color and grayscale."""
        path = self.png_dir / filename
        if self.use_multiwindow:
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        else:
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            logger.warning(f"Cannot read {path}, returning zeros")
            if self.use_multiwindow:
                return np.zeros((512, 512, 3), dtype=np.uint8)
            return np.zeros((512, 512), dtype=np.uint8)
        return img

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        study_id = self.study_ids[idx % len(self.study_ids)]
        study_df = self.study_groups[study_id]
        num_slices = len(study_df)

        # Position-weighted sampling
        position_pool = _generate_position_weights(num_slices)
        slice_idx = random.choice(position_pool)
        slice_idx = min(slice_idx, num_slices - 1)

        row = study_df.iloc[slice_idx]

        if self.use_multiwindow:
            # PNG is already 3-channel (brain/subdural/bone)
            image = self._load_image(row["filename"])
        else:
            # Stack adjacent slices as 3 channels
            curr = self._load_image(row["filename"])
            prev_idx = max(0, slice_idx - 1)
            next_idx = min(num_slices - 1, slice_idx + 1)
            prev_img = self._load_image(study_df.iloc[prev_idx]["filename"])
            next_img = self._load_image(study_df.iloc[next_idx]["filename"])
            image = np.stack([prev_img, curr, next_img], axis=-1)

        # Random horizontal flip of channel order (augmentation from SeuTao)
        if random.random() < 0.5:
            image = image[:, :, ::-1].copy()

        # Apply augmentations
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]

        # Convert to tensor: (H, W, C) → (C, H, W)
        image = torch.from_numpy(image.transpose(2, 0, 1)).float()

        # Extract labels
        labels = torch.tensor(
            row[LABEL_COLS].values.astype(np.float32), dtype=torch.float32
        )

        return image, labels


class SliceValDataset(Dataset):
    """Validation dataset — iterates over all slices deterministically.

    Args:
        df: DataFrame with all slice metadata and labels.
        filenames: List of filenames to include.
        png_dir: Directory containing PNG files.
        transform: Validation augmentation pipeline.
        use_multiwindow_png: If True, PNGs are already 3-channel.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        filenames: list[str],
        png_dir: str,
        transform: A.Compose | None = None,
        use_multiwindow_png: bool = True,
    ):
        self.df = df[df["filename"].isin(filenames)].copy()
        self.filenames = filenames
        self.png_dir = Path(png_dir)
        self.transform = transform
        self.use_multiwindow = use_multiwindow_png

        # Pre-group by study
        self.study_groups = {
            sid: group.sort_values("slice_index").reset_index(drop=True)
            for sid, group in self.df.groupby("study_instance_uid")
        }

    def __len__(self) -> int:
        return len(self.filenames)

    def _load_image(self, filename: str) -> np.ndarray:
        path = self.png_dir / filename
        if self.use_multiwindow:
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        else:
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            if self.use_multiwindow:
                return np.zeros((512, 512, 3), dtype=np.uint8)
            return np.zeros((512, 512), dtype=np.uint8)
        return img

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        filename = self.filenames[idx]
        row = self.df[self.df["filename"] == filename].iloc[0]
        study_id = row["study_instance_uid"]
        slice_idx = int(row["slice_index"])
        study_df = self.study_groups[study_id]

        if self.use_multiwindow:
            image = self._load_image(filename)
        else:
            curr = self._load_image(filename)
            prev_idx = max(0, slice_idx - 1)
            next_idx = min(len(study_df) - 1, slice_idx + 1)
            prev_img = self._load_image(study_df.iloc[prev_idx]["filename"])
            next_img = self._load_image(study_df.iloc[next_idx]["filename"])
            image = np.stack([prev_img, curr, next_img], axis=-1)

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]

        image = torch.from_numpy(image.transpose(2, 0, 1)).float()
        labels = torch.tensor(
            row[LABEL_COLS].values.astype(np.float32), dtype=torch.float32
        )

        return image, labels


def create_dataloaders(
    df: pd.DataFrame,
    train_study_ids: list[str],
    val_filenames: list[str],
    png_dir: str,
    cfg,
) -> tuple[DataLoader, DataLoader]:
    """Create train and validation DataLoaders.

    Args:
        df: Full metadata DataFrame with labels.
        train_study_ids: Study UIDs for training.
        val_filenames: Filenames for validation.
        png_dir: PNG directory.
        cfg: OmegaConf config.

    Returns:
        Tuple of (train_loader, val_loader).
    """
    train_transform = build_train_augmentation(cfg)
    val_transform = build_val_augmentation(cfg)

    train_dataset = SliceTrainDataset(
        df, train_study_ids, png_dir, train_transform
    )
    val_dataset = SliceValDataset(
        df, val_filenames, png_dir, val_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.hardware.num_workers,
        pin_memory=cfg.hardware.pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.training.val_batch_size,
        shuffle=False,
        num_workers=cfg.hardware.num_workers,
        pin_memory=cfg.hardware.pin_memory,
        drop_last=False,
    )

    return train_loader, val_loader
