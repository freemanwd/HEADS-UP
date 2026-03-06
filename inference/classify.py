"""
Classification inference pipeline.

Runs the full classification ensemble on a CT study:
  1. Load multi-window PNGs
  2. Run all backbone classifiers
  3. Run sequence model for temporal refinement
  4. Output per-slice and per-study probabilities
"""

import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..models.classifiers.ensemble import ClassifierEnsemble
from ..models.sequence.sequence_model import SequenceModel

logger = logging.getLogger("ich_pipeline")

LABEL_NAMES = ["any", "epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]


class InferenceSliceDataset(Dataset):
    """Simple dataset for inference on a single study's PNG files."""

    def __init__(self, png_paths: list[str], transform=None):
        import cv2
        self.png_paths = sorted(png_paths)
        self.transform = transform
        self._cv2 = cv2

    def __len__(self):
        return len(self.png_paths)

    def __getitem__(self, idx):
        img = self._cv2.imread(self.png_paths[idx], self._cv2.IMREAD_COLOR)
        if img is None:
            img = np.zeros((256, 256, 3), dtype=np.uint8)

        if self.transform:
            augmented = self.transform(image=img)
            img = augmented["image"]

        img = torch.from_numpy(img.transpose(2, 0, 1)).float()
        return img, self.png_paths[idx]


def classify_study(
    png_paths: list[str],
    ensemble: ClassifierEnsemble,
    sequence_model: SequenceModel | None = None,
    transform=None,
    device: torch.device = torch.device("cpu"),
    batch_size: int = 32,
) -> dict:
    """Classify a single CT study.

    Args:
        png_paths: Sorted list of PNG file paths for the study.
        ensemble: Loaded classifier ensemble.
        sequence_model: Optional loaded sequence model.
        transform: Validation transform.
        device: Device.
        batch_size: Inference batch size.

    Returns:
        Classification results dict.
    """
    dataset = InferenceSliceDataset(png_paths, transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # Run 2D classifiers
    all_probs = []
    all_features = []

    for images, _ in loader:
        images = images.to(device)
        probs, features = ensemble.predict_with_features(images)
        all_probs.append(probs.cpu().numpy())
        all_features.append([f.cpu().numpy() for f in features])

    slice_probs = np.concatenate(all_probs, axis=0)  # (num_slices, 6)

    # Optionally refine with sequence model
    if sequence_model is not None:
        # Stack features per model
        num_models = len(all_features[0])
        model_features = []
        for m_idx in range(num_models):
            m_feats = np.concatenate(
                [batch_feats[m_idx] for batch_feats in all_features], axis=0
            )
            model_features.append(m_feats)

        features_stacked = np.stack(model_features, axis=-1)  # (N, feat_dim, M)
        # TODO: Build proper sequence input and run sequence model
        # For now, use CNN ensemble predictions directly
        refined_probs = slice_probs
    else:
        refined_probs = slice_probs

    # Study-level aggregation
    study_probs = refined_probs.max(axis=0)  # Max probability across slices

    result = {
        "per_slice_probabilities": refined_probs.tolist(),
        "study_probabilities": {},
        "num_slices": len(png_paths),
    }

    for i, name in enumerate(LABEL_NAMES):
        result["study_probabilities"][name] = {
            "probability": round(float(study_probs[i]), 4),
            "max_slice_idx": int(refined_probs[:, i].argmax()),
        }

    return result
