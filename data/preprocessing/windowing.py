"""
CT windowing functions for hemorrhage visualization.

Three standard windows are used to create a 3-channel pseudo-RGB image:
  - Brain window  (WC=40, WW=80):   General brain tissue + hemorrhage
  - Subdural window (WC=175, WW=50): Optimized for subdural/epidural bleeding
  - Bone window  (WC=500, WW=3000): Shows bone and dense structures (calcified blood)

Reference: SeuTao's RSNA 2019 1st-place solution preprocessing.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class CTWindow:
    """CT window/level parameters."""
    center: int
    width: int
    name: str = ""


# Standard ICH windows
BRAIN_WINDOW = CTWindow(center=40, width=80, name="brain")
SUBDURAL_WINDOW = CTWindow(center=175, width=50, name="subdural")
BONE_WINDOW = CTWindow(center=500, width=3000, name="bone")
STROKE_WINDOW = CTWindow(center=40, width=40, name="stroke")

ICH_WINDOWS = [BRAIN_WINDOW, SUBDURAL_WINDOW, BONE_WINDOW]


def apply_window(
    img: np.ndarray,
    window: CTWindow,
    intercept: float = 0.0,
    slope: float = 1.0,
) -> np.ndarray:
    """Apply CT windowing to a raw pixel array.

    Converts raw DICOM pixel values to Hounsfield Units (HU) using
    slope/intercept, then clips to the specified window.

    Args:
        img: Raw pixel array from DICOM.
        window: CTWindow with center and width.
        intercept: RescaleIntercept from DICOM header.
        slope: RescaleSlope from DICOM header.

    Returns:
        Windowed image normalized to [0, 255] as uint8.
    """
    # Convert to Hounsfield Units
    hu = img.astype(np.float32) * slope + intercept

    # Apply window
    img_min = window.center - window.width // 2
    img_max = window.center + window.width // 2
    hu = np.clip(hu, img_min, img_max)

    # Normalize to [0, 255]
    hu = (hu - img_min) / (img_max - img_min + 1e-8) * 255.0
    return hu.astype(np.uint8)


def create_multiwindow_image(
    pixel_array: np.ndarray,
    intercept: float = 0.0,
    slope: float = 1.0,
    windows: list[CTWindow] | None = None,
) -> np.ndarray:
    """Create a 3-channel image from multiple CT windows.

    Each channel uses a different window to highlight different tissue types,
    producing a pseudo-RGB image optimized for hemorrhage detection.

    Args:
        pixel_array: Raw pixel data from DICOM.
        intercept: DICOM RescaleIntercept.
        slope: DICOM RescaleSlope.
        windows: List of 3 CTWindow objects. Defaults to ICH_WINDOWS.

    Returns:
        3-channel uint8 image of shape (H, W, 3).
    """
    if windows is None:
        windows = ICH_WINDOWS

    assert len(windows) == 3, "Exactly 3 windows required for 3-channel image"

    channels = []
    for w in windows:
        ch = apply_window(pixel_array, w, intercept, slope)
        channels.append(ch)

    return np.stack(channels, axis=-1)


def apply_single_window_normalize(
    pixel_array: np.ndarray,
    intercept: float = 0.0,
    slope: float = 1.0,
) -> np.ndarray:
    """Apply DICOM's own window center/width and normalize to [0, 255].

    Fallback for when we want to use the DICOM header's native window.

    Args:
        pixel_array: Raw pixel data.
        intercept: RescaleIntercept.
        slope: RescaleSlope.

    Returns:
        Normalized uint8 image.
    """
    hu = pixel_array.astype(np.float32) * slope + intercept
    mi, ma = hu.min(), hu.max()
    if ma - mi < 1e-8:
        return np.zeros_like(hu, dtype=np.uint8)
    normalized = (hu - mi) / (ma - mi) * 255.0
    return normalized.astype(np.uint8)
