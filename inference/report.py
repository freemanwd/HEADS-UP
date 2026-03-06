"""
Structured report generation from pipeline results.

Generates JSON, CSV, and human-readable text reports from the
classification and segmentation pipeline outputs.
"""

import csv
import json
import logging
from pathlib import Path

logger = logging.getLogger("ich_pipeline")

LABEL_NAMES = ["any", "epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]


def generate_csv_report(results: dict, output_path: str) -> None:
    """Generate a CSV report from pipeline results.

    One row per study with columns for each hemorrhage type probability
    and volume (if segmentation was performed).

    Args:
        results: Pipeline output dictionary.
        output_path: Path to save CSV.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="") as f:
        fieldnames = ["study_id", "num_slices", "is_positive"]
        for name in LABEL_NAMES:
            fieldnames.append(f"{name}_probability")
        for name in LABEL_NAMES[1:]:  # Skip "any" for segmentation
            fieldnames.append(f"{name}_volume_ml")
        fieldnames.append("total_volume_ml")

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for study_id, study_data in results.get("studies", {}).items():
            row = {
                "study_id": study_id,
                "num_slices": study_data.get("num_slices", 0),
                "is_positive": study_data.get("is_positive", False),
            }

            cls = study_data.get("classification", {})
            for name in LABEL_NAMES:
                row[f"{name}_probability"] = cls.get(name, {}).get("probability", 0)

            seg = study_data.get("segmentation", {})
            if isinstance(seg, dict):
                for name in LABEL_NAMES[1:]:
                    row[f"{name}_volume_ml"] = seg.get(name, {}).get("volume_ml", 0)
                row["total_volume_ml"] = seg.get("total_hemorrhage_ml", 0)
            else:
                for name in LABEL_NAMES[1:]:
                    row[f"{name}_volume_ml"] = ""
                row["total_volume_ml"] = ""

            writer.writerow(row)

    logger.info(f"CSV report saved to {output_path}")


def generate_text_report(results: dict) -> str:
    """Generate a human-readable text report.

    Args:
        results: Pipeline output dictionary.

    Returns:
        Formatted text report.
    """
    lines = ["=" * 70]
    lines.append("INTRACRANIAL HEMORRHAGE DETECTION REPORT")
    lines.append("=" * 70)
    lines.append(f"Studies processed: {results.get('num_studies', 0)}")
    lines.append(f"Positive studies:  {results.get('num_positive', 0)}")
    lines.append(f"Processing time:   {results.get('processing_time_seconds', 0):.1f}s")
    lines.append("")

    for study_id, study_data in results.get("studies", {}).items():
        status = "POSITIVE" if study_data.get("is_positive") else "NEGATIVE"
        lines.append(f"--- Study: {study_id} [{status}] ---")
        lines.append(f"  Slices: {study_data.get('num_slices', 0)}")

        cls = study_data.get("classification", {})
        lines.append("  Classification:")
        for name in LABEL_NAMES:
            prob = cls.get(name, {}).get("probability", 0)
            marker = " <<<" if prob >= 0.5 and name != "any" else ""
            lines.append(f"    {name:<25} {prob:.4f}{marker}")

        seg = study_data.get("segmentation", {})
        if isinstance(seg, dict) and "total_hemorrhage_ml" in seg:
            lines.append(f"  Segmentation:")
            lines.append(f"    Total volume: {seg['total_hemorrhage_ml']:.1f} mL")
            for name in LABEL_NAMES[1:]:
                vol = seg.get(name, {}).get("volume_ml", 0)
                if vol > 0:
                    comps = seg.get(name, {}).get("num_components", 0)
                    lines.append(f"    {name:<25} {vol:.1f} mL ({comps} component(s))")
        lines.append("")

    lines.append("=" * 70)
    return "\n".join(lines)
