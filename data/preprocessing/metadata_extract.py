"""
DICOM metadata extraction and study-level CSV generation.

Extracts key DICOM tags needed for:
  - Slice ordering within studies (ImagePositionPatient, InstanceNumber)
  - Windowing (RescaleSlope, RescaleIntercept, WindowCenter, WindowWidth)
  - Study/Series grouping (StudyInstanceUID, SeriesInstanceUID)
  - Patient info (PatientID)
"""

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import pydicom
from joblib import Parallel, delayed
from tqdm import tqdm

logger = logging.getLogger("ich_pipeline")


def _safe_get(dcm: pydicom.Dataset, tag: str, default: Any = None) -> Any:
    """Safely extract a DICOM tag value."""
    val = getattr(dcm, tag, default)
    if val is None:
        return default
    if isinstance(val, pydicom.multival.MultiValue):
        return float(val[0]) if len(val) > 0 else default
    return val


def extract_metadata_from_dicom(dcm_path: str) -> dict | None:
    """Extract relevant metadata from a single DICOM file.

    Args:
        dcm_path: Path to DICOM file.

    Returns:
        Dictionary of metadata or None if file cannot be read.
    """
    try:
        dcm = pydicom.dcmread(dcm_path, stop_before_pixels=True)

        # Get slice position for ordering
        pos = _safe_get(dcm, "ImagePositionPatient", [0, 0, 0])
        if isinstance(pos, pydicom.multival.MultiValue):
            slice_z = float(pos[2])
        elif isinstance(pos, (list, tuple)) and len(pos) >= 3:
            slice_z = float(pos[2])
        else:
            slice_z = 0.0

        return {
            "filename": Path(dcm_path).name,
            "filepath": str(dcm_path),
            "sop_instance_uid": str(_safe_get(dcm, "SOPInstanceUID", "")),
            "study_instance_uid": str(_safe_get(dcm, "StudyInstanceUID", "")),
            "series_instance_uid": str(_safe_get(dcm, "SeriesInstanceUID", "")),
            "patient_id": str(_safe_get(dcm, "PatientID", "")),
            "instance_number": int(_safe_get(dcm, "InstanceNumber", 0)),
            "slice_location": float(_safe_get(dcm, "SliceLocation", slice_z)),
            "image_position_z": slice_z,
            "rescale_intercept": float(_safe_get(dcm, "RescaleIntercept", 0)),
            "rescale_slope": float(_safe_get(dcm, "RescaleSlope", 1)),
            "window_center": float(_safe_get(dcm, "WindowCenter", 40)),
            "window_width": float(_safe_get(dcm, "WindowWidth", 80)),
            "rows": int(_safe_get(dcm, "Rows", 512)),
            "columns": int(_safe_get(dcm, "Columns", 512)),
            "pixel_spacing_x": float(
                _safe_get(dcm, "PixelSpacing", [1.0, 1.0])[0]
                if _safe_get(dcm, "PixelSpacing") is not None
                else 1.0
            ),
            "pixel_spacing_y": float(
                _safe_get(dcm, "PixelSpacing", [1.0, 1.0])[1]
                if _safe_get(dcm, "PixelSpacing") is not None
                else 1.0
            ),
            "slice_thickness": float(_safe_get(dcm, "SliceThickness", 5.0)),
        }
    except Exception as e:
        logger.warning(f"Error reading {dcm_path}: {e}")
        return None


def build_study_dataframe(
    dicom_dir: str,
    n_jobs: int = -1,
    output_csv: str | None = None,
) -> pd.DataFrame:
    """Scan a directory of DICOM files and build a study-level DataFrame.

    The DataFrame is sorted by study_instance_uid and then by slice position,
    with a slice_index column indicating the order within each study.

    Args:
        dicom_dir: Directory containing DICOM files (searched recursively).
        n_jobs: Number of parallel jobs for metadata extraction.
        output_csv: Optional path to save the DataFrame as CSV.

    Returns:
        DataFrame with one row per DICOM slice, sorted by study and position.
    """
    dicom_paths = list(Path(dicom_dir).rglob("*.dcm"))
    if not dicom_paths:
        # Try without extension (some RSNA files have no .dcm extension)
        dicom_paths = [
            p for p in Path(dicom_dir).rglob("*")
            if p.is_file() and not p.suffix
        ]

    logger.info(f"Found {len(dicom_paths)} DICOM files in {dicom_dir}")

    # Extract metadata in parallel
    results = Parallel(n_jobs=n_jobs)(
        delayed(extract_metadata_from_dicom)(str(p))
        for p in tqdm(dicom_paths, desc="Extracting metadata")
    )

    # Filter out failures
    records = [r for r in results if r is not None]
    logger.info(f"Successfully read {len(records)}/{len(dicom_paths)} files")

    df = pd.DataFrame(records)

    # Sort by study, then by slice position (z-coordinate)
    df = df.sort_values(
        ["study_instance_uid", "image_position_z"],
        ascending=[True, True],
    ).reset_index(drop=True)

    # Add slice_index within each study
    df["slice_index"] = df.groupby("study_instance_uid").cumcount()
    df["study_num_slices"] = df.groupby("study_instance_uid")[
        "study_instance_uid"
    ].transform("count")

    # Create slice_id for referencing
    df["slice_id"] = (
        df["study_instance_uid"] + "_" + df["slice_index"].astype(str)
    )

    if output_csv:
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
        logger.info(f"Saved metadata CSV to {output_csv}")

    return df
