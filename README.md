# HEADS-UP: ICH Detection and Classification

**H**emorrhage **E**nsemble **A**rchitecture for **D**etection, **S**egmentation & **U**nified **P**rediction

A high-precision, two-stage pipeline for intracranial hemorrhage (ICH) detection, 5-subtype classification, and volumetric segmentation from non-contrast head CT scans.

Built on SeuTao's [1st-place RSNA 2019 solution](https://github.com/SeuTao/RSNA2019_Intracranial-Hemorrhage-Detection), modernized for PyTorch 2.x, Google Cloud, and clinical deployment.

> ### ▶ Use HEADS-UP now: [sahvai-lab.github.io/SAHVAI-Calculator/#headsup](https://sahvai-lab.github.io/SAHVAI-Calculator/#headsup)
>
> The **HEADS-UP Detector** runs entirely in your browser (desktop or phone; nothing is uploaded). Drop in a head CT (DICOM, NIfTI or NRRD) to detect intracranial hemorrhage and classify EDH, IPH, IVH, SAH and SDH slice by slice, then hand the scan on to the SAHVAI volumetric tools. It runs SeuTao's RSNA 2019 2D CNNs (fold 0, converted to ONNX), **hosted with the written permission of Tao Shen (1 November 2026)** ([LICENSE.md](https://github.com/SAHVAI-Lab/SAHVAI-Calculator/blob/main/sahvai-web/LICENSE.md)), with attribution to Wang, Shen et al. 2021 and the original repository. Research and education use only; not for clinical decision-making.

## Original HEADS-UP publication and code

HEADS-UP was first described in:

> Salman S, Gu Q, Dherin B, Reddy S, Vanderboom P, Sharma R, Lancaster L, Tawk R, Freeman WD. **Hemorrhage Evaluation and Detector System for Underserved Populations: HEADS-UP.** *Mayo Clin Proc Digit Health* 2023;1(4):547–556. [doi:10.1016/j.mcpdig.2023.08.009](https://doi.org/10.1016/j.mcpdig.2023.08.009) · PMID [40206311](https://pubmed.ncbi.nlm.nih.gov/40206311/) · [PMC11975646](https://pmc.ncbi.nlm.nih.gov/articles/PMC11975646/)

The paper's *Model Training and Testing* section cites the data-preprocessing source code (DICOM → PNG, brain/subdural/soft-tissue windowing, 3-channel RGB combination) by Qiangqiang "Quincy" Gu:

- **[github.com/quincy-125/MG-HEADSUP](https://github.com/quincy-125/MG-HEADSUP)** (Apache-2.0)

The 2023 classifier itself was trained with Google Cloud Vertex AI AutoML and cannot be exported, so it is not available to run. To use HEADS-UP today, go to the **[HEADS-UP Detector](https://sahvai-lab.github.io/SAHVAI-Calculator/#headsup)** above.

| What you want | Where to go |
|---|---|
| Run HEADS-UP on a scan | [HEADS-UP Detector (SAHVAI Calculator)](https://sahvai-lab.github.io/SAHVAI-Calculator/#headsup) |
| Reproduce the 2023 paper's preprocessing | [quincy-125/MG-HEADSUP](https://github.com/quincy-125/MG-HEADSUP) |
| Train the next-generation pipeline (this repository) | [Quick Start](#quick-start) below; no trained weights are published here |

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
git clone https://github.com/freemanwd/HEADS-UP.git
cd HEADS-UP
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

If you use HEADS-UP, please cite the original paper:
```bibtex
@article{salman2023headsup,
  title={Hemorrhage Evaluation and Detector System for Underserved
         Populations: HEADS-UP},
  author={Salman, Saif and Gu, Qiangqiang and Dherin, Benoit and Reddy, Sanjana and
          Vanderboom, Patrick and Sharma, Rohan and Lancaster, Lin and
          Tawk, Rabih and Freeman, William David},
  journal={Mayo Clinic Proceedings: Digital Health},
  volume={1},
  number={4},
  pages={547--556},
  year={2023},
  doi={10.1016/j.mcpdig.2023.08.009}
}
```

The browser HEADS-UP Detector and this pipeline build on the 1st-place RSNA 2019 solution:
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

Research use only. See original RSNA competition terms for data usage (RSNA Brain CT Hemorrhage dataset: non-commercial use; cite Flanders et al., *Radiol Artif Intell* 2020, doi:10.1148/ryai.2020190211).

- Preprocessing code from the 2023 paper: [quincy-125/MG-HEADSUP](https://github.com/quincy-125/MG-HEADSUP), Apache-2.0.
- SeuTao RSNA 2019 weights used by the [HEADS-UP Detector](https://sahvai-lab.github.io/SAHVAI-Calculator/#headsup): hosted with the written permission of Tao Shen (1 November 2026); see [LICENSE.md](https://github.com/SAHVAI-Lab/SAHVAI-Calculator/blob/main/sahvai-web/LICENSE.md) and [THIRD_PARTY_LICENSES.md](https://github.com/SAHVAI-Lab/SAHVAI-Calculator/blob/main/sahvai-web/THIRD_PARTY_LICENSES.md).
