"""
DICOM → NIfTI conversion for nnU-Net segmentation.

Converts study-level DICOM series into 3D NIfTI volumes, organized
in the nnU-Net expected folder structure:

    nnUNet_raw/DatasetXXX_ICH/
    ├── imagesTr/
    │   ├── ICH_001_0000.nii.gz   # Brain window channel
    │   ├── ICH_001_0001.nii.gz   # Subdural window channel
    │   └── ICH_001_0002.nii.gz   # Bone window channel
    ├── labelsTr/
    │   └── ICH_001.nii.gz        # Segmentation mask (0=bg, 1-5=subtypes)
    └── dataset.json
"""

import json
import logging
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
from tqdm import tqdm

from .windowing import BONE_WINDOW, BRAIN_WINDOW, SUBDURAL_WINDOW, apply_window

logger = logging.getLogger("ich_pipeline")


def _load_dicom_series(dicom_paths: list[str]) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load and sort a DICOM series into a 3D volume.

    Args:
        dicom_paths: List of DICOM file paths for one series.

    Returns:
        Tuple of (pixel_volume, affine_matrix, metadata_dict).
    """
    slices = []
    for p in dicom_paths:
        dcm = pydicom.dcmread(p)
        slices.append(dcm)

    # Sort by ImagePositionPatient z-coordinate
    slices.sort(key=lambda s: float(s.ImagePositionPatient[2]))

    # Build volume
    pixel_arrays = []
    for s in slices:
        pixel_arrays.append(s.pixel_array.astype(np.float32))
    volume = np.stack(pixel_arrays, axis=0)  # (D, H, W)

    # Build affine from DICOM geometry
    first = slices[0]
    ps = [float(x) for x in first.PixelSpacing]
    pos = [float(x) for x in first.ImagePositionPatient]

    if len(slices) > 1:
        dz = abs(
            float(slices[1].ImagePositionPatient[2])
            - float(slices[0].ImagePositionPatient[2])
        )
    else:
        dz = float(getattr(first, "SliceThickness", 5.0))

    affine = np.eye(4)
    affine[0, 0] = ps[0]
    affine[1, 1] = ps[1]
    affine[2, 2] = dz
    affine[0, 3] = pos[0]
    affine[1, 3] = pos[1]
    affine[2, 3] = pos[2]

    metadata = {
        "intercept": float(getattr(first, "RescaleIntercept", 0)),
        "slope": float(getattr(first, "RescaleSlope", 1)),
        "spacing": [ps[0], ps[1], dz],
    }

    return volume, affine, metadata


def convert_study_to_nifti(
    study_dicom_paths: list[str],
    output_dir: str,
    case_id: str,
    save_multiwindow_channels: bool = True,
) -> dict[str, str]:
    """Convert a study's DICOM series to NIfTI for nnU-Net.

    Args:
        study_dicom_paths: List of DICOM file paths for one study.
        output_dir: Base output directory (e.g., nnUNet_raw/Dataset100_ICH/).
        case_id: Case identifier (e.g., "ICH_001").
        save_multiwindow_channels: If True, save each window as a separate channel.

    Returns:
        Dictionary mapping channel names to output NIfTI paths.
    """
    images_dir = Path(output_dir) / "imagesTr"
    images_dir.mkdir(parents=True, exist_ok=True)

    volume, affine, meta = _load_dicom_series(study_dicom_paths)
    intercept = meta["intercept"]
    slope = meta["slope"]

    output_paths = {}

    if save_multiwindow_channels:
        windows = [
            (BRAIN_WINDOW, "0000"),
            (SUBDURAL_WINDOW, "0001"),
            (BONE_WINDOW, "0002"),
        ]
        for window, channel_suffix in windows:
            windowed = np.zeros_like(volume, dtype=np.float32)
            for i in range(volume.shape[0]):
                windowed[i] = apply_window(
                    volume[i], window, intercept, slope
                ).astype(np.float32)

            nii = nib.Nifti1Image(windowed, affine)
            out_path = str(images_dir / f"{case_id}_{channel_suffix}.nii.gz")
            nib.save(nii, out_path)
            output_paths[window.name] = out_path
    else:
        # Single channel: HU values
        hu_volume = volume * slope + intercept
        nii = nib.Nifti1Image(hu_volume, affine)
        out_path = str(images_dir / f"{case_id}_0000.nii.gz")
        nib.save(nii, out_path)
        output_paths["hu"] = out_path

    return output_paths


def create_nnunet_dataset_json(
    output_dir: str,
    dataset_name: str = "Dataset100_ICH",
    num_training: int = 0,
    channel_names: dict | None = None,
    labels: dict | None = None,
) -> None:
    """Create the dataset.json file required by nnU-Net.

    Args:
        output_dir: Base nnU-Net raw data directory.
        dataset_name: Dataset folder name.
        num_training: Number of training cases.
        channel_names: Mapping of channel index to name.
        labels: Mapping of label index to name.
    """
    if channel_names is None:
        channel_names = {
            "0": "brain_window",
            "1": "subdural_window",
            "2": "bone_window",
        }

    if labels is None:
        labels = {
            "background": 0,
            "epidural": 1,
            "intraparenchymal": 2,
            "intraventricular": 3,
            "subarachnoid": 4,
            "subdural": 5,
        }

    dataset_json = {
        "channel_names": channel_names,
        "labels": labels,
        "numTraining": num_training,
        "file_ending": ".nii.gz",
        "name": dataset_name,
        "description": "Intracranial Hemorrhage Detection and Segmentation",
        "reference": "RSNA 2019 ICH Detection Challenge + PhysioNet CT-ICH",
        "licence": "Research use only",
    }

    out_path = Path(output_dir) / "dataset.json"
    with open(out_path, "w") as f:
        json.dump(dataset_json, f, indent=2)
    logger.info(f"Created dataset.json at {out_path}")
