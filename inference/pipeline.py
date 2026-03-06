"""
End-to-end ICH detection, classification, and segmentation pipeline.

DICOM folder in → JSON report out.

Two-stage pipeline:
  Stage 1: Classification — detect and classify 5 ICH subtypes per study
  Stage 2: Segmentation — run nnU-Net on positive studies, quantify volumes

Usage:
    from ich_pipeline.inference.pipeline import ICHPipeline

    pipeline = ICHPipeline(config_path="configs/inference.yaml")
    results = pipeline.run(dicom_dir="/path/to/study/dicoms")
"""

import json
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from ..data.preprocessing.dicom_to_nifti import convert_study_to_nifti
from ..data.preprocessing.dicom_to_png import convert_dicom_directory
from ..data.preprocessing.metadata_extract import build_study_dataframe
from ..data.datasets.slice_dataset import build_val_augmentation
from ..models.classifiers.ensemble import ClassifierEnsemble
from ..models.segmentation.nnunet_wrapper import NNUNetWrapper
from ..models.segmentation.volume_quantifier import compute_volumes_from_mask
from ..utils.config import load_config
from ..utils.reproducibility import get_device
from .classify import LABEL_NAMES, classify_study

logger = logging.getLogger("ich_pipeline")


class ICHPipeline:
    """End-to-end ICH detection, classification, and segmentation.

    Args:
        config_path: Path to inference config YAML.
        device: Torch device (auto-detected if None).
    """

    def __init__(
        self,
        config_path: str = "configs/default.yaml",
        device: torch.device | None = None,
    ):
        self.cfg = load_config(config_path)
        self.device = device or get_device()

        self.ensemble: Optional[ClassifierEnsemble] = None
        self.nnunet: Optional[NNUNetWrapper] = None
        self._loaded = False

    def load_models(self) -> None:
        """Load all model components."""
        logger.info("Loading classification ensemble...")
        self.ensemble = ClassifierEnsemble(
            backbone_names=list(self.cfg.model.backbones),
            num_classes=self.cfg.model.num_classes,
            device=self.device,
        )
        self.ensemble.load_models(self.cfg.paths.checkpoint_dir)

        if self.cfg.inference.run_segmentation:
            logger.info("Loading nnU-Net segmentation model...")
            seg_cfg = self.cfg.segmentation
            self.nnunet = NNUNetWrapper(
                dataset_id=seg_cfg.dataset_id,
                dataset_name=seg_cfg.dataset_name,
                raw_dir=self.cfg.paths.nnunet_raw,
                preprocessed_dir=self.cfg.paths.nnunet_preprocessed,
                results_dir=self.cfg.paths.nnunet_results,
                configuration=seg_cfg.configuration,
                trainer=seg_cfg.trainer,
            )

        self._loaded = True
        logger.info("All models loaded")

    def run(
        self,
        dicom_dir: str,
        output_dir: str | None = None,
        classification_only: bool = False,
    ) -> dict:
        """Run the full pipeline on a DICOM directory.

        Args:
            dicom_dir: Directory containing DICOM files (one or multiple studies).
            output_dir: Output directory for results. Defaults to cfg.paths.output_dir.
            classification_only: If True, skip segmentation even for positive cases.

        Returns:
            Results dictionary with per-study classification and segmentation.
        """
        if not self._loaded:
            self.load_models()

        output_dir = output_dir or self.cfg.paths.output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        start_time = time.time()
        logger.info(f"Processing DICOM directory: {dicom_dir}")

        # Step 1: Extract metadata and build study DataFrame
        logger.info("Step 1/4: Extracting DICOM metadata...")
        metadata_csv = str(Path(output_dir) / "metadata.csv")
        df = build_study_dataframe(dicom_dir, output_csv=metadata_csv)
        studies = df["study_instance_uid"].unique()
        logger.info(f"Found {len(studies)} studies, {len(df)} slices")

        # Step 2: Convert DICOM to PNG (multi-window)
        logger.info("Step 2/4: Converting DICOM → multi-window PNG...")
        png_dir = str(Path(output_dir) / "png")
        convert_dicom_directory(
            dicom_dir, png_dir,
            image_size=self.cfg.preprocessing.image_size,
            use_multiwindow=True,
        )

        # Step 3: Run classification on each study
        logger.info("Step 3/4: Running classification...")
        transform = build_val_augmentation(self.cfg)
        all_results = {}

        for study_id in studies:
            study_df = df[df["study_instance_uid"] == study_id]
            study_pngs = [
                str(Path(png_dir) / f"{row['sop_instance_uid']}.png")
                for _, row in study_df.iterrows()
            ]
            study_pngs = [p for p in study_pngs if Path(p).exists()]

            if not study_pngs:
                logger.warning(f"No PNGs found for study {study_id}")
                continue

            cls_result = classify_study(
                study_pngs, self.ensemble,
                transform=transform,
                device=self.device,
            )

            # Determine if study is positive
            thresholds = self.cfg.inference.classification_thresholds
            is_positive = any(
                cls_result["study_probabilities"][name]["probability"]
                >= getattr(thresholds, name, 0.5)
                for name in LABEL_NAMES
                if name != "any"
            )

            study_result = {
                "study_id": study_id,
                "num_slices": len(study_pngs),
                "classification": cls_result["study_probabilities"],
                "is_positive": is_positive,
            }

            # Step 4: Run segmentation on positive studies
            if (
                is_positive
                and not classification_only
                and self.nnunet is not None
            ):
                logger.info(f"  Study {study_id}: POSITIVE — running segmentation...")

                # Convert to NIfTI for nnU-Net
                study_dicoms = study_df["filepath"].tolist()
                nifti_dir = str(Path(output_dir) / "nifti" / study_id)
                nifti_paths = convert_study_to_nifti(
                    study_dicoms, nifti_dir, case_id=study_id
                )

                # Run nnU-Net
                seg_output = str(Path(output_dir) / "segmentation" / study_id)
                from .segment import segment_positive_study
                seg_result = segment_positive_study(
                    list(nifti_paths.values()),
                    self.nnunet,
                    seg_output,
                )
                study_result["segmentation"] = seg_result.get("volumes", {})
            else:
                if is_positive:
                    study_result["segmentation"] = "skipped (classification_only mode)"
                else:
                    study_result["segmentation"] = None

            all_results[study_id] = study_result

        elapsed = time.time() - start_time

        # Save results
        final_output = {
            "pipeline_version": "1.0.0",
            "processing_time_seconds": round(elapsed, 1),
            "num_studies": len(studies),
            "num_positive": sum(
                1 for r in all_results.values() if r.get("is_positive", False)
            ),
            "studies": all_results,
        }

        output_json = str(Path(output_dir) / "results.json")
        with open(output_json, "w") as f:
            json.dump(final_output, f, indent=2, default=str)

        logger.info(
            f"Pipeline complete: {len(studies)} studies processed in {elapsed:.1f}s. "
            f"Results saved to {output_json}"
        )

        return final_output

    def run_classification_only(self, dicom_dir: str, output_dir: str | None = None) -> dict:
        """Convenience method for classification without segmentation."""
        return self.run(dicom_dir, output_dir, classification_only=True)
