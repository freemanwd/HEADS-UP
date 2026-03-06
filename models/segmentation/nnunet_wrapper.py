"""
nnU-Net v2 wrapper for ICH segmentation.

Provides a clean interface to nnU-Net's training and inference pipelines
for multi-class hemorrhage segmentation (5 ICH subtypes + background).

nnU-Net is self-configuring: it automatically determines the best
architecture, preprocessing, and training schedule based on the dataset.

This wrapper handles:
  - Dataset preparation in nnU-Net format
  - Training orchestration
  - Inference on positive studies (from Stage 1 classifier)
  - Post-processing of segmentation masks

Requirements:
  - nnunetv2 >= 2.2.0
  - Environment variables: nnUNet_raw, nnUNet_preprocessed, nnUNet_results
"""

import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger("ich_pipeline")

# ICH segmentation labels
ICH_LABELS = {
    0: "background",
    1: "epidural",
    2: "intraparenchymal",
    3: "intraventricular",
    4: "subarachnoid",
    5: "subdural",
}


class NNUNetWrapper:
    """Wrapper for nnU-Net v2 training and inference.

    Args:
        dataset_id: nnU-Net dataset ID (e.g., 100).
        dataset_name: Dataset name (e.g., "Dataset100_ICH").
        raw_dir: Path to nnUNet_raw directory.
        preprocessed_dir: Path to nnUNet_preprocessed directory.
        results_dir: Path to nnUNet_results directory.
        configuration: nnU-Net configuration ("2d", "3d_fullres", "3d_lowres").
        trainer: nnU-Net trainer class name.
    """

    def __init__(
        self,
        dataset_id: int = 100,
        dataset_name: str = "Dataset100_ICH",
        raw_dir: str = "./data/nnUNet_raw",
        preprocessed_dir: str = "./data/nnUNet_preprocessed",
        results_dir: str = "./nnUNet_results",
        configuration: str = "3d_fullres",
        trainer: str = "nnUNetTrainer",
    ):
        self.dataset_id = dataset_id
        self.dataset_name = dataset_name
        self.raw_dir = Path(raw_dir)
        self.preprocessed_dir = Path(preprocessed_dir)
        self.results_dir = Path(results_dir)
        self.configuration = configuration
        self.trainer = trainer

        # Set environment variables for nnU-Net
        os.environ["nnUNet_raw"] = str(self.raw_dir)
        os.environ["nnUNet_preprocessed"] = str(self.preprocessed_dir)
        os.environ["nnUNet_results"] = str(self.results_dir)

    def verify_dataset(self) -> bool:
        """Verify that the dataset is properly formatted."""
        dataset_dir = self.raw_dir / self.dataset_name
        required = ["imagesTr", "labelsTr", "dataset.json"]

        for item in required:
            if not (dataset_dir / item).exists():
                logger.error(f"Missing: {dataset_dir / item}")
                return False

        # Check dataset.json
        with open(dataset_dir / "dataset.json") as f:
            ds_json = json.load(f)

        logger.info(
            f"Dataset verified: {ds_json.get('numTraining', 0)} training cases, "
            f"{len(ds_json.get('labels', {}))} labels"
        )
        return True

    def plan_and_preprocess(self, verify_integrity: bool = True) -> None:
        """Run nnU-Net planning and preprocessing.

        This step:
          - Analyzes the dataset properties
          - Determines optimal architecture and training parameters
          - Preprocesses all training data
        """
        logger.info("Running nnU-Net planning and preprocessing...")
        cmd = [
            "nnUNetv2_plan_and_preprocess",
            "-d", str(self.dataset_id),
            "--verify_dataset_integrity" if verify_integrity else "",
        ]
        cmd = [c for c in cmd if c]  # Remove empty strings

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            logger.error(f"Preprocessing failed: {result.stderr}")
            raise RuntimeError(f"nnU-Net preprocessing failed: {result.stderr}")
        logger.info("Preprocessing complete")

    def train(self, fold: int | str = "all", num_gpus: int = 1) -> None:
        """Train nnU-Net model.

        Args:
            fold: Fold number (0-4) or "all" for 5-fold training.
            num_gpus: Number of GPUs for distributed training.
        """
        if fold == "all":
            folds = range(5)
        else:
            folds = [int(fold)]

        for f in folds:
            logger.info(f"Training nnU-Net fold {f}...")
            cmd = [
                "nnUNetv2_train",
                str(self.dataset_id),
                self.configuration,
                str(f),
                "-tr", self.trainer,
            ]

            if num_gpus > 1:
                # Use distributed training
                cmd = [
                    "nnUNetv2_train",
                    str(self.dataset_id),
                    self.configuration,
                    str(f),
                    "-tr", self.trainer,
                    "-num_gpus", str(num_gpus),
                ]

            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                logger.error(f"Training fold {f} failed: {result.stderr}")
            else:
                logger.info(f"Fold {f} training complete")

    def predict(
        self,
        input_dir: str,
        output_dir: str,
        fold: int | str = "all",
        use_tta: bool = True,
    ) -> None:
        """Run nnU-Net inference.

        Args:
            input_dir: Directory with NIfTI input images.
            output_dir: Directory for segmentation output.
            fold: Fold to use (or "all" for ensemble).
            use_tta: Use test-time augmentation.
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        cmd = [
            "nnUNetv2_predict",
            "-i", input_dir,
            "-o", output_dir,
            "-d", str(self.dataset_id),
            "-c", self.configuration,
            "-tr", self.trainer,
        ]

        if fold != "all":
            cmd.extend(["-f", str(fold)])

        if not use_tta:
            cmd.append("--disable_tta")

        logger.info(f"Running nnU-Net prediction: {input_dir} → {output_dir}")
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            logger.error(f"Prediction failed: {result.stderr}")
            raise RuntimeError(f"nnU-Net prediction failed: {result.stderr}")

        logger.info(f"Prediction complete. Output in {output_dir}")

    def predict_single_study(
        self,
        nifti_paths: list[str],
        output_dir: str,
        fold: int | str = "all",
    ) -> str | None:
        """Predict segmentation for a single study.

        Args:
            nifti_paths: List of NIfTI channel files for one study.
            output_dir: Output directory.
            fold: Fold to use.

        Returns:
            Path to the output segmentation NIfTI, or None on failure.
        """
        try:
            import tempfile

            # Create temporary input directory with the study files
            with tempfile.TemporaryDirectory() as tmp_input:
                for src in nifti_paths:
                    dst = Path(tmp_input) / Path(src).name
                    import shutil
                    shutil.copy2(src, dst)

                self.predict(tmp_input, output_dir, fold=fold)

            # Find the output file
            output_files = list(Path(output_dir).glob("*.nii.gz"))
            return str(output_files[0]) if output_files else None

        except Exception as e:
            logger.error(f"Single study prediction failed: {e}")
            return None
