"""
DICOM → Multi-window PNG conversion.

Converts DICOM CT slices into 3-channel PNG images using the triple-window
strategy from SeuTao's solution (brain/subdural/bone windows).

This module produces the input images for the 2D classification stage.
"""

import logging
from pathlib import Path

import cv2
import numpy as np
import pydicom
from joblib import Parallel, delayed
from tqdm import tqdm

from .windowing import ICH_WINDOWS, create_multiwindow_image

logger = logging.getLogger("ich_pipeline")


def convert_single_dicom_to_png(
    dcm_path: str,
    output_dir: str,
    image_size: int = 512,
    use_multiwindow: bool = True,
) -> str | None:
    """Convert a single DICOM file to a multi-window PNG.

    Args:
        dcm_path: Path to DICOM file.
        output_dir: Directory to save PNG output.
        image_size: Output image size (square).
        use_multiwindow: If True, use 3-window approach. Otherwise use native window.

    Returns:
        Output PNG path, or None on failure.
    """
    try:
        dcm = pydicom.dcmread(dcm_path)
        pixel_array = dcm.pixel_array.astype(np.float32)

        intercept = float(getattr(dcm, "RescaleIntercept", 0))
        slope = float(getattr(dcm, "RescaleSlope", 1))

        if use_multiwindow:
            img = create_multiwindow_image(
                pixel_array, intercept=intercept, slope=slope
            )
        else:
            from .windowing import apply_single_window_normalize
            gray = apply_single_window_normalize(pixel_array, intercept, slope)
            img = np.stack([gray, gray, gray], axis=-1)

        # Resize
        if img.shape[0] != image_size or img.shape[1] != image_size:
            img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_LINEAR)

        # Save
        sop_uid = str(dcm.SOPInstanceUID)
        out_path = str(Path(output_dir) / f"{sop_uid}.png")
        cv2.imwrite(out_path, img)
        return out_path

    except Exception as e:
        logger.warning(f"Failed to convert {dcm_path}: {e}")
        return None


def convert_dicom_directory(
    dicom_dir: str,
    output_dir: str,
    image_size: int = 512,
    use_multiwindow: bool = True,
    n_jobs: int = -1,
) -> list[str]:
    """Convert all DICOM files in a directory to PNGs.

    Args:
        dicom_dir: Source directory with DICOM files.
        output_dir: Destination directory for PNGs.
        image_size: Output image size.
        use_multiwindow: Use 3-window approach.
        n_jobs: Parallel jobs (-1 = all cores).

    Returns:
        List of successfully converted PNG paths.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    dcm_paths = list(Path(dicom_dir).rglob("*.dcm"))
    if not dcm_paths:
        dcm_paths = [
            p for p in Path(dicom_dir).rglob("*")
            if p.is_file() and not p.suffix
        ]

    logger.info(f"Converting {len(dcm_paths)} DICOM files to PNG...")

    results = Parallel(n_jobs=n_jobs)(
        delayed(convert_single_dicom_to_png)(
            str(p), output_dir, image_size, use_multiwindow
        )
        for p in tqdm(dcm_paths, desc="DICOM → PNG")
    )

    successful = [r for r in results if r is not None]
    logger.info(f"Converted {len(successful)}/{len(dcm_paths)} files")
    return successful
