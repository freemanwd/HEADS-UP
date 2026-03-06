#!/usr/bin/env bash
# ============================================================================
# ICH Pipeline — Inference
# ============================================================================
# Run the full pipeline on new DICOM data.
#
# Usage:
#   bash scripts/run_inference.sh /path/to/dicom/dir [/path/to/output/dir]
# ============================================================================

set -euo pipefail

DICOM_DIR="${1:?Usage: run_inference.sh <dicom_dir> [output_dir]}"
OUTPUT_DIR="${2:-./outputs/$(date +%Y%m%d_%H%M%S)}"

echo "============================================"
echo "ICH Pipeline — Inference"
echo "Input:  $DICOM_DIR"
echo "Output: $OUTPUT_DIR"
echo "============================================"

python -c "
from ich_pipeline.inference.pipeline import ICHPipeline
from ich_pipeline.inference.report import generate_csv_report, generate_text_report

pipeline = ICHPipeline(config_path='configs/default.yaml')
results = pipeline.run(
    dicom_dir='$DICOM_DIR',
    output_dir='$OUTPUT_DIR',
)

# Generate reports
generate_csv_report(results, '$OUTPUT_DIR/report.csv')
text_report = generate_text_report(results)
print(text_report)

with open('$OUTPUT_DIR/report.txt', 'w') as f:
    f.write(text_report)
"

echo ""
echo "Results saved to: $OUTPUT_DIR"
