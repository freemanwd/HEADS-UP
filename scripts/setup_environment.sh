#!/usr/bin/env bash
# ============================================================================
# ICH Pipeline — Environment Setup
# ============================================================================
# Installs all dependencies and configures nnU-Net paths.
#
# Usage: bash scripts/setup_environment.sh [--gpu]
# ============================================================================

set -euo pipefail

echo "============================================"
echo "ICH Pipeline — Environment Setup"
echo "============================================"

# Parse args
USE_GPU=false
if [[ "${1:-}" == "--gpu" ]]; then
    USE_GPU=true
fi

# Install Python dependencies
echo ""
echo "Installing Python dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Install PyTorch with CUDA if GPU
if $USE_GPU; then
    echo ""
    echo "Installing PyTorch with CUDA support..."
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
fi

# Set up nnU-Net directory structure
echo ""
echo "Setting up nnU-Net directories..."
export nnUNet_raw="$(pwd)/data/nnUNet_raw"
export nnUNet_preprocessed="$(pwd)/data/nnUNet_preprocessed"
export nnUNet_results="$(pwd)/nnUNet_results"

mkdir -p "$nnUNet_raw"
mkdir -p "$nnUNet_preprocessed"
mkdir -p "$nnUNet_results"
mkdir -p data/processed/png
mkdir -p data/processed/nifti
mkdir -p data/csv
mkdir -p data/features
mkdir -p checkpoints
mkdir -p outputs

echo ""
echo "Add these to your .bashrc or .zshrc:"
echo "  export nnUNet_raw=$nnUNet_raw"
echo "  export nnUNet_preprocessed=$nnUNet_preprocessed"
echo "  export nnUNet_results=$nnUNet_results"

echo ""
echo "Setup complete!"
