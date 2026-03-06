"""
Sequence Dataset for the stacking/sequence model.

Loads pre-extracted features and OOF predictions from the 2D classifier stage,
organizing them as study-level sequences for the BiGRU sequence model.

The sequence model receives:
  - CNN features: (seq_len, feature_dim, num_models) — penultimate-layer outputs
  - CNN predictions: (seq_len, 6, num_models) — per-slice logits from each backbone
  - Position encoding: (seq_len, 2) — normalized slice position + total slice count

Reference: SeuTao's SequenceModel/seq_dataset.py (StackingDataset_study)
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger("ich_pipeline")

LABEL_COLS = ["any", "epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]


class SequenceDataset(Dataset):
    """Study-level sequence dataset for the stacking model.

    Each item represents one CT study, with predictions and features
    from all 2D classifier backbones arranged as a sequence of slices.

    Args:
        study_dict: Dict mapping study_id → {
            "features": np.ndarray (num_slices, feature_dim, num_models),
            "predictions": np.ndarray (num_slices, 6, num_models),
            "labels": np.ndarray (num_slices, 6) or None for test
        }
        study_ids: List of study IDs to include.
        seq_len: Max sequence length (-1 for variable length). Training uses fixed, val/test use -1.
        mode: "train", "valid", or "test".
        add_position: If True, add positional encoding.
        reverse: If True, reverse slice ordering (for TTA).
    """

    def __init__(
        self,
        study_dict: dict,
        study_ids: list[str],
        seq_len: int = 64,
        mode: str = "train",
        add_position: bool = True,
        reverse: bool = False,
    ):
        self.study_dict = study_dict
        self.study_ids = [sid for sid in study_ids if sid in study_dict]
        self.seq_len = seq_len
        self.mode = mode
        self.add_position = add_position
        self.reverse = reverse

    def __len__(self) -> int:
        return len(self.study_ids)

    def _pad_or_crop(self, arr: np.ndarray, target_len: int) -> np.ndarray:
        """Pad with zeros or randomly crop to target sequence length."""
        curr_len = arr.shape[0]
        if curr_len == target_len:
            return arr
        elif curr_len > target_len:
            if self.mode == "train":
                start = np.random.randint(0, curr_len - target_len)
            else:
                start = 0
            return arr[start : start + target_len]
        else:
            # Pad with zeros
            pad_shape = list(arr.shape)
            pad_shape[0] = target_len - curr_len
            padding = np.zeros(pad_shape, dtype=arr.dtype)
            return np.concatenate([arr, padding], axis=0)

    def __getitem__(self, idx: int):
        study_id = self.study_ids[idx]
        study_data = self.study_dict[study_id]

        features = study_data["features"]      # (num_slices, feat_dim, num_models)
        predictions = study_data["predictions"]  # (num_slices, 6, num_models)
        num_slices = features.shape[0]

        # Reverse for TTA
        if self.reverse:
            features = features[::-1].copy()
            predictions = predictions[::-1].copy()

        # Add positional encoding
        if self.add_position:
            positions = np.arange(num_slices, dtype=np.float32) / max(num_slices - 1, 1)
            total_norm = np.full(num_slices, num_slices / 100.0, dtype=np.float32)
            pos_encoding = np.stack([positions, total_norm], axis=-1)  # (num_slices, 2)
        else:
            pos_encoding = None

        # Handle sequence length
        if self.seq_len > 0:
            features = self._pad_or_crop(features, self.seq_len)
            predictions = self._pad_or_crop(predictions, self.seq_len)
            if pos_encoding is not None:
                pos_encoding = self._pad_or_crop(pos_encoding, self.seq_len)

        # Build the model input tensor:
        # predictions shape: (seq_len, 6, num_models)
        # We reshape to (num_models, seq_len, 6) for the conv layers
        pred_tensor = torch.from_numpy(predictions).float()
        pred_tensor = pred_tensor.permute(2, 0, 1)  # (num_models, seq_len, 6)

        if pos_encoding is not None:
            pos_tensor = torch.from_numpy(pos_encoding).float()
            pos_tensor = pos_tensor.unsqueeze(0).expand(
                pos_tensor.shape[-1], -1, 6
            )  # (2, seq_len, 6) — broadcast position across classes
            # Pad position to match 6 classes
            pos_expanded = torch.zeros(2, predictions.shape[0], 6)
            pos_expanded[0, :, :] = torch.from_numpy(
                pos_encoding[:, 0:1] * np.ones((1, 6))
            ).float()
            pos_expanded[1, :, :] = torch.from_numpy(
                pos_encoding[:, 1:2] * np.ones((1, 6))
            ).float()
            pred_tensor = torch.cat([pred_tensor, pos_expanded], dim=0)

        # Features tensor: (feat_dim, num_models, seq_len)
        feat_tensor = torch.from_numpy(features).float()
        feat_tensor = feat_tensor.permute(1, 2, 0)  # (feat_dim, num_models, seq_len)

        if self.mode == "test":
            return study_id, feat_tensor, pred_tensor

        # Labels: (num_slices, 6)
        labels = study_data["labels"]
        if self.reverse:
            labels = labels[::-1].copy()
        if self.seq_len > 0:
            labels = self._pad_or_crop(labels, self.seq_len)
        label_tensor = torch.from_numpy(labels).float()
        label_tensor = label_tensor.unsqueeze(0)  # (1, seq_len, 6)

        return feat_tensor, pred_tensor, label_tensor


def load_study_dict(
    feature_dir: str,
    prediction_csvs: list[str],
    metadata_csv: str,
    label_csv: str | None = None,
) -> dict:
    """Load pre-extracted features and predictions into a study dictionary.

    Args:
        feature_dir: Directory with .npy feature files per study per model.
        prediction_csvs: List of CSV files with OOF predictions from each backbone.
        metadata_csv: CSV with study_instance_uid, filename, slice_index.
        label_csv: Optional CSV with ground truth labels.

    Returns:
        Dict mapping study_id → {features, predictions, labels}.
    """
    meta_df = pd.read_csv(metadata_csv)

    # Load predictions from each model
    pred_dfs = [pd.read_csv(csv) for csv in prediction_csvs]

    # Load labels if available
    if label_csv:
        label_df = pd.read_csv(label_csv)
    else:
        label_df = None

    study_dict = {}
    feature_dir = Path(feature_dir)

    for study_id, study_meta in meta_df.groupby("study_instance_uid"):
        study_meta = study_meta.sort_values("slice_index")
        num_slices = len(study_meta)

        # Load features from each model
        model_features = []
        for model_dir in sorted(feature_dir.iterdir()):
            if model_dir.is_dir():
                feat_path = model_dir / f"{study_id}.npy"
                if feat_path.exists():
                    feat = np.load(str(feat_path))  # (num_slices, feat_dim)
                    model_features.append(feat)

        if not model_features:
            continue

        # Stack features: (num_slices, feat_dim, num_models)
        feat_dim = model_features[0].shape[1]
        features = np.stack(model_features, axis=-1)

        # Load predictions from each model
        model_predictions = []
        for pdf in pred_dfs:
            merged = study_meta.merge(
                pdf, on="filename", how="left", suffixes=("", "_pred")
            )
            pred_cols = [f"{c}_pred" if f"{c}_pred" in merged.columns else c
                         for c in LABEL_COLS]
            # Fallback if column naming differs
            available_pred_cols = []
            for c in LABEL_COLS:
                if f"{c}_pred" in merged.columns:
                    available_pred_cols.append(f"{c}_pred")
                elif c in merged.columns:
                    available_pred_cols.append(c)
            preds = merged[available_pred_cols].values.astype(np.float32)
            model_predictions.append(preds)

        predictions = np.stack(model_predictions, axis=-1)  # (num_slices, 6, num_models)

        # Load labels
        labels = None
        if label_df is not None:
            merged = study_meta.merge(label_df, on="filename", how="left", suffixes=("", "_lbl"))
            lbl_cols = []
            for c in LABEL_COLS:
                if f"{c}_lbl" in merged.columns:
                    lbl_cols.append(f"{c}_lbl")
                elif c in merged.columns:
                    lbl_cols.append(c)
            labels = merged[lbl_cols].values.astype(np.float32)

        study_dict[study_id] = {
            "features": features,
            "predictions": predictions,
            "labels": labels,
        }

    logger.info(f"Loaded {len(study_dict)} studies from {feature_dir}")
    return study_dict
