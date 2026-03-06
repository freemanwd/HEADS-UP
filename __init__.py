"""
ICH Pipeline — Intracranial Hemorrhage Detection, Classification & Segmentation.

A two-stage pipeline based on SeuTao's 1st-place RSNA 2019 solution,
modernized for PyTorch 2.x with nnU-Net segmentation.

Stage 1: Multi-model ensemble (2D CNNs + Sequence Model) for 5-type ICH classification
Stage 2: nnU-Net segmentation on positive studies with volume quantification

Usage:
    from ich_pipeline.inference.pipeline import ICHPipeline

    pipeline = ICHPipeline(config_path="configs/default.yaml")
    results = pipeline.run(dicom_dir="/path/to/dicoms")
"""

__version__ = "1.0.0"
