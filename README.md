# HEADS-UP: ICH Detection and Classification

**H**emorrhage **E**nsemble **A**rchitecture for **D**etection, **S**egmentation & **U**nified **P**rediction

A high-precision, two-stage pipeline for intracranial hemorrhage (ICH) detection, 5-subtype classification, and volumetric segmentation from non-contrast head CT scans.

Built on SeuTao's [1st-place RSNA 2019 solution](https://github.com/SeuTao/RSNA2019_Intracranial-Hemorrhage-Detection), modernized for PyTorch 2.x, Google Cloud, and clinical deployment.

---

## ICH Subtypes Detected

| Subtype | Abbreviation | Location |
|---------|-------------|----------|
| Intraparenchymal | IPH | Within brain tissue |
| Intraventricular | IVH | Within ventricles |
| Subarachnoid | SAH | Subarachnoid space |
| Subdural | SDH | Between dura and arachnoid |
| Epidural | EDH | Between skull and dura |

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                    STAGE 1: CLASSIFICATION                       │
│                                                                  │
│  DICOM ──► Multi-Window PNG ──► 2D CNN Ensemble ──► Sequence    │
│            (brain/subdural/     (EfficientNetV2    Model         │
│             bone windows)        ConvNeXt           (BiGRU +     │
│                                  SE-ResNeXt)        Dilated      │
│                                                     Conv1D)      │
│                                       │                  │       │
│                                       ▼                  ▼       │
│                              Per-slice probs ──► Study-level     │
│                                                  classification  │
├──────────────────────────────────────────────────────────────────┤
│                    STAGE 2: SEGMENTATION                         │
│                    (positive studies only)                        │
│                                                                  │
│  DICOM ──► NIfTI ──► nnU-Net v2 ──► 5-class masks ──► Volume   │
│            (3-channel)  (3d_fullres)   (per subtype)    (mL)    │
└──────────────────────────────────────────────────────────────────┘
```

## Key Features

- **Multi-window DICOM preprocessing** — Brain (WC=40/WW=80), Subdural (WC=175/WW=50), Bone (WC=500/WW=3000) stacked as 3-channel pseudo-RGB
- **Multi-backbone ensemble** — EfficientNetV2-M, ConvNeXt-Base, SE-ResNeXt101 via `timm`
- **Temporal sequence modeling** — Dual-path BiGRU + dilated convolutions capture inter-slice hemorrhage patterns
- **Self-configuring segmentation** — nnU-Net v2 automatically optimizes architecture for the dataset
- **Volume quantification** — Connected component analysis with ABC/2 estimation for IPH
- **Mixed precision training** — PyTorch AMP for 2× training speed on modern GPUs
- **YAML-driven configuration** — Single config file controls all hyperparameters

## Project Structure

```
ich_pipeline/
├── configs/default.yaml           # Master configuration
├── data/
│   ├── preprocessing/             # DICOM → PNG/NIfTI conversion
│   │   ├── windowing.py           # CT window functions (brain/subdural/bone)
│   │   ├── dicom_to_png.py        # Multi-window PNG generation
│   │   ├── dicom_to_nifti.py      # NIfTI for nnU-Net
│   │   └── metadata_extract.py    # Study-level metadata extraction
│   ├── datasets/
│   │   ├── slice_dataset.py       # 2D slice dataset with adjacent-context
│   │   └── sequence_dataset.py    # Study-level sequence dataset
│   └── splits/create_folds.py     # Stratified k-fold by study
├── models/
│   ├── backbones/factory.py       # timm backbone factory
│   ├── classifiers/
│   │   ├── slice_classifier.py    # Per-slice 6-class classifier
│   │   └── ensemble.py            # Multi-backbone ensemble manager
│   ├── sequence/
│   │   └── sequence_model.py      # Dual-path BiGRU + dilated conv
│   └── segmentation/
│       ├── nnunet_wrapper.py       # nnU-Net v2 training/inference
│       └── volume_quantifier.py    # Volume computation + ABC/2
├── training/
│   ├── train_classifier.py        # 2D classifier training (5-fold, AMP)
│   ├── train_sequence.py          # Sequence model training
│   ├── losses.py                  # BCE, Focal, OHEM, Sequence losses
│   ├── metrics.py                 # AUROC, log loss, sensitivity/specificity
│   ├── schedulers.py              # Cosine warm restart, warmup
│   └── optimizers.py              # AdamW, Adam, SGD
├── inference/
│   ├── pipeline.py                # End-to-end: DICOM → JSON report
│   ├── classify.py                # Classification inference
│   ├── segment.py                 # Segmentation inference
│   └── report.py                  # CSV/text report generation
├── utils/                         # Config, logging, reproducibility
├── scripts/                       # Setup, training, inference scripts
├── requirements.txt
└── pyproject.toml
```

## Quick Start

### 1. Setup
```bash
git clone https://github.com/YOUR_USERNAME/HEADS-UP-ICH-Detection-and-Classification.git
cd HEADS-UP-ICH-Detection-and-Classification/ich_pipeline
bash scripts/setup_environment.sh --gpu
```

### 2. Prepare Data
```bash
# Convert DICOM to multi-window PNG
python -c "
from data.preprocessing.dicom_to_png import convert_dicom_directory
convert_dicom_directory('path/to/dicoms', 'data/processed/png')
"
```

### 3. Train
```bash
bash scripts/run_training.sh --config configs/default.yaml
```

### 4. Inference
```bash
bash scripts/run_inference.sh /path/to/dicom/dir ./outputs
```

### 5. Python API
```python
from ich_pipeline.inference.pipeline import ICHPipeline

pipeline = ICHPipeline(config_path="configs/default.yaml")
results = pipeline.run(dicom_dir="/path/to/study")

# Results include per-study classification + segmentation volumes
for study_id, data in results["studies"].items():
    print(f"Study {study_id}: {'POSITIVE' if data['is_positive'] else 'NEGATIVE'}")
    for subtype, info in data["classification"].items():
        print(f"  {subtype}: {info['probability']:.3f}")
```

## Requirements

- Python ≥ 3.10
- PyTorch ≥ 2.1
- CUDA-capable GPU (recommended: NVIDIA V100/A100/T4 on Google Cloud)
- ~50GB disk for RSNA dataset + preprocessed data

### Core Dependencies
```
torch>=2.1.0          torchvision>=0.16.0
timm>=0.9.12          albumentations>=1.3.1
nnunetv2>=2.2.0       monai>=1.3.0
pydicom>=2.4.0        nibabel>=5.2.0
omegaconf>=2.3.0      scikit-learn>=1.3.0
```

## Training Pipeline

```
Step 1: DICOM → Multi-window PNG (parallel, ~30 min for 700K slices)
Step 2: Train 3 backbone classifiers × 5 folds (each ~6h on A100)
Step 3: Extract OOF features + predictions
Step 4: Train sequence model × 5 folds (~2h)
Step 5: (Optional) Train nnU-Net segmentation (~24h, requires masks)
```

## Performance (SeuTao's original, target baseline)

| Metric | Value |
|--------|-------|
| Private LB Score | 0.04383 (weighted log loss) |
| Mean AUROC | 0.988 |
| IPH AUROC | 0.992 |
| IVH AUROC | 0.996 |
| SAH AUROC | 0.985 |
| SDH AUROC | 0.983 |
| EDH AUROC | 0.984 |

## Citation

Based on the 1st-place RSNA 2019 solution:
```bibtex
@article{wang2021deep,
  title={A deep learning algorithm for automatic detection and classification
         of acute intracranial hemorrhages in head CT scans},
  author={Wang, Xiyue and Shen, Tao and Yang, Sen and Lan, Jun and
          Xu, Yanming and Wang, Minghui and Zhang, Jing and Han, Xiao},
  journal={NeuroImage: Clinical},
  volume={32},
  pages={102785},
  year={2021},
  publisher={Elsevier}
}
```

## License

Research use only. See original RSNA competition terms for data usage.
