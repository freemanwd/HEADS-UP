#!/usr/bin/env bash
# ============================================================================
# ICH Pipeline — Full Training Pipeline
# ============================================================================
# Runs all training stages in sequence:
#   1. DICOM preprocessing
#   2. 2D classifier training (all backbones, 5-fold)
#   3. Feature extraction & OOF prediction generation
#   4. Sequence model training
#   5. (Optional) nnU-Net segmentation training
#
# Usage:
#   bash scripts/run_training.sh [--config configs/custom.yaml]
# ============================================================================

set -euo pipefail

CONFIG="${1:---config}"
CONFIG_PATH="${2:-configs/default.yaml}"

echo "============================================"
echo "ICH Pipeline — Training"
echo "Config: $CONFIG_PATH"
echo "============================================"

# Stage 1: Preprocess DICOM data
echo ""
echo "=== Stage 1: DICOM Preprocessing ==="
python -m ich_pipeline.scripts.preprocess --config "$CONFIG_PATH"

# Stage 2: Train 2D classifiers
echo ""
echo "=== Stage 2: 2D Classifier Training ==="
python -m ich_pipeline.scripts.train_classifiers --config "$CONFIG_PATH"

# Stage 3: Train sequence model
echo ""
echo "=== Stage 3: Sequence Model Training ==="
python -m ich_pipeline.scripts.train_sequence --config "$CONFIG_PATH"

echo ""
echo "============================================"
echo "Training complete!"
echo "============================================"
