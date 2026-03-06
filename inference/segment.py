"""
Segmentation inference — runs nnU-Net on studies classified as positive.
"""

import logging
import tempfile
from pathlib import Path

import numpy as np

from ..models.segmentation.nnunet_wrapper import NNUNetWrapper
from ..models.segmentation.volume_quantifier import (
    compute_volumes_from_mask,
    generate_volume_report,
)

logger = logging.getLogger("ich_pipeline")


def segment_positive_study(
    study_nifti_paths: list[str],
    nnunet: NNUNetWrapper,
    output_dir: str,
    fold: int | str = "all",
) -> dict:
    """Run segmentation on a study classified as positive.

    Args:
        study_nifti_paths: NIfTI channel files for the study.
        nnunet: Configured NNUNetWrapper.
        output_dir: Directory for segmentation outputs.
        fold: nnU-Net fold to use.

    Returns:
        Dict with segmentation mask path and volume quantification.
    """
    mask_path = nnunet.predict_single_study(
        study_nifti_paths, output_dir, fold=fold
    )

    if mask_path is None:
        logger.error("Segmentation failed — no output produced")
        return {"error": "Segmentation failed"}

    # Compute volumes
    volumes = compute_volumes_from_mask(mask_path)

    return {
        "mask_path": mask_path,
        "volumes": volumes,
        "report": generate_volume_report(volumes),
    }
