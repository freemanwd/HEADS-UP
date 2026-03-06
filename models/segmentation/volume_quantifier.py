"""
Hemorrhage volume quantification from segmentation masks.

Computes per-class hemorrhage volumes in milliliters (mL) from
nnU-Net segmentation output, with connected component analysis.
"""

import logging
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

logger = logging.getLogger("ich_pipeline")

ICH_LABELS = {
    1: "epidural",
    2: "intraparenchymal",
    3: "intraventricular",
    4: "subarachnoid",
    5: "subdural",
}


def compute_volumes_from_mask(
    mask_path: str,
    voxel_spacing: tuple[float, float, float] | None = None,
) -> dict:
    """Compute hemorrhage volumes from a segmentation mask.

    Args:
        mask_path: Path to NIfTI segmentation mask.
        voxel_spacing: (dx, dy, dz) in mm. If None, read from NIfTI header.

    Returns:
        Dict with per-class volume info:
        {
            "epidural": {"volume_ml": 5.2, "num_components": 1, "voxel_count": 1040},
            ...
            "total_hemorrhage_ml": 15.8
        }
    """
    nii = nib.load(mask_path)
    mask = np.asarray(nii.dataobj, dtype=np.int16)

    if voxel_spacing is None:
        # Extract from NIfTI header
        header = nii.header
        pixdim = header.get_zooms()
        voxel_spacing = (float(pixdim[0]), float(pixdim[1]), float(pixdim[2]))

    voxel_volume_mm3 = voxel_spacing[0] * voxel_spacing[1] * voxel_spacing[2]
    voxel_volume_ml = voxel_volume_mm3 / 1000.0  # 1 mL = 1000 mm³

    results = {}
    total_volume = 0.0

    for label_id, label_name in ICH_LABELS.items():
        binary_mask = (mask == label_id).astype(np.uint8)
        voxel_count = int(binary_mask.sum())

        # Connected component analysis
        if voxel_count > 0:
            labeled, num_components = ndimage.label(binary_mask)

            # Per-component volumes
            component_volumes = []
            for comp_id in range(1, num_components + 1):
                comp_voxels = int((labeled == comp_id).sum())
                comp_vol = comp_voxels * voxel_volume_ml
                component_volumes.append(round(comp_vol, 2))
        else:
            num_components = 0
            component_volumes = []

        volume_ml = voxel_count * voxel_volume_ml
        total_volume += volume_ml

        results[label_name] = {
            "volume_ml": round(volume_ml, 2),
            "voxel_count": voxel_count,
            "num_components": num_components,
            "component_volumes_ml": component_volumes,
            "present": voxel_count > 0,
        }

    results["total_hemorrhage_ml"] = round(total_volume, 2)

    # ABC/2 estimation for comparison (if intraparenchymal is present)
    if results.get("intraparenchymal", {}).get("present", False):
        results["iph_abc2_estimate_ml"] = _estimate_abc2(
            mask, label_id=2, voxel_spacing=voxel_spacing
        )

    return results


def _estimate_abc2(
    mask: np.ndarray,
    label_id: int = 2,
    voxel_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> float:
    """Estimate hemorrhage volume using ABC/2 method.

    A = max anteroposterior diameter (mm)
    B = max lateral diameter perpendicular to A (mm)
    C = number of slices with hemorrhage × slice thickness (mm)
    Volume ≈ (A × B × C) / 2 / 1000 mL

    Args:
        mask: 3D segmentation mask.
        label_id: Label for the hemorrhage type.
        voxel_spacing: (dx, dy, dz) in mm.

    Returns:
        Estimated volume in mL.
    """
    binary = (mask == label_id).astype(np.uint8)

    if binary.sum() == 0:
        return 0.0

    # Find slices containing hemorrhage
    slice_has_hem = binary.sum(axis=(1, 2)) > 0
    C = float(slice_has_hem.sum()) * voxel_spacing[2]

    # Find maximum extent in each axial slice
    max_a = 0.0  # anteroposterior (y-axis)
    max_b = 0.0  # lateral (x-axis)

    for z in range(binary.shape[0]):
        if not slice_has_hem[z]:
            continue
        slice_2d = binary[z]
        rows = np.any(slice_2d, axis=1)
        cols = np.any(slice_2d, axis=0)
        if rows.any():
            a = (np.where(rows)[0][-1] - np.where(rows)[0][0] + 1) * voxel_spacing[1]
            max_a = max(max_a, a)
        if cols.any():
            b = (np.where(cols)[0][-1] - np.where(cols)[0][0] + 1) * voxel_spacing[0]
            max_b = max(max_b, b)

    volume_ml = (max_a * max_b * C) / 2.0 / 1000.0
    return round(volume_ml, 2)


def generate_volume_report(volumes: dict, study_id: str = "") -> str:
    """Generate a human-readable volume report.

    Args:
        volumes: Output from compute_volumes_from_mask.
        study_id: Optional study identifier.

    Returns:
        Formatted report string.
    """
    lines = ["=" * 50]
    lines.append(f"ICH Segmentation Volume Report")
    if study_id:
        lines.append(f"Study: {study_id}")
    lines.append("=" * 50)
    lines.append(f"Total Hemorrhage Volume: {volumes['total_hemorrhage_ml']:.1f} mL")
    lines.append("")

    for label_name in ICH_LABELS.values():
        info = volumes.get(label_name, {})
        status = "PRESENT" if info.get("present", False) else "absent"
        vol = info.get("volume_ml", 0)
        comps = info.get("num_components", 0)
        lines.append(
            f"  {label_name:<25} {status:>8}  "
            f"Volume: {vol:>8.1f} mL  "
            f"Components: {comps}"
        )

    if "iph_abc2_estimate_ml" in volumes:
        lines.append("")
        lines.append(f"  IPH ABC/2 Estimate: {volumes['iph_abc2_estimate_ml']:.1f} mL")

    lines.append("=" * 50)
    return "\n".join(lines)
