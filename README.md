# Adaptive Dual-Stream Vision Transformer for Multimodal Skin Cancer Diagnosis

This repository provides a complete PyTorch implementation scaffold for the paper idea discussed in our chat:
an adaptive dual-stream Vision Transformer that learns from dermoscopic images and clinical metadata, with dynamic cross-modal fusion and consistency regularization.

## Project structure

```text
skin_multimodal_project/
├── configs/
│   └── config.yaml
├── data/
│   └── sample_metadata_schema.csv
├── datasets/
│   ├── __init__.py
│   ├── transforms.py
│   ├── preprocessing.py
│   ├── isic_dataset.py
│   └── pad_dataset.py
├── models/
│   ├── __init__.py
│   ├── patch_embed.py
│   ├── metadata_encoder.py
│   ├── image_transformer.py
│   ├── fusion.py
│   ├── prediction_head.py
│   └── dual_stream_model.py
├── losses/
│   ├── __init__.py
│   └── losses.py
├── engine/
│   ├── __init__.py
│   ├── train.py
│   ├── validate.py
│   └── test.py
├── utils/
│   ├── __init__.py
│   ├── seed.py
│   ├── logger.py
│   ├── metrics.py
│   └── visualization.py
├── main.py
├── run_ablation.py
├── run_cross_dataset.py
├── run_feature_viz.py
└── requirements.txt
```

## Main features

- Image branch using patch embedding and transformer encoder
- Metadata branch using learnable metadata projection and transformer encoder
- Dynamic cross-modal fusion using cross-attention and adaptive gating
- Prediction head for multiclass classification
- Cross-entropy plus consistency regularization
- Train / validation / test loops
- Class-wise metrics, AUC, confusion matrix
- t-SNE / PCA visualization of learned features
- Ablation runner
- Cross-dataset evaluation runner

## Installation

Create a Python environment and install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset assumptions

### ISIC 2019 CSV
Expected columns:
- `image_path`
- `label`

### PAD-UFES-20 CSV
Expected columns:
- `image_path`
- `label`
- metadata columns such as:
  - `age`
  - `sex`
  - `anatomical_site`
  - `lesion_type`
  - `background_family_history`
  - etc.

You can adapt the list of metadata columns in:
- `configs/config.yaml`
- `datasets/preprocessing.py`

## Example training commands

### Train on ISIC 2019
```bash
python main.py --config configs/config.yaml --dataset isic --mode train
```

### Train on PAD-UFES-20
```bash
python main.py --config configs/config.yaml --dataset pad --mode train
```

### Test a trained checkpoint
```bash
python main.py --config configs/config.yaml --dataset pad --mode test --checkpoint outputs/best_model.pt
```

### Run ablation studies
```bash
python run_ablation.py --config configs/config.yaml --dataset pad
```

### Run cross-dataset evaluation
```bash
python run_cross_dataset.py --config configs/config.yaml
```

### Run feature visualization
```bash
python run_feature_viz.py --config configs/config.yaml --dataset isic --checkpoint outputs/best_model.pt
```

## Important implementation notes

1. The code is written to be complete and practical, but dataset-specific field names may need small adaptation.
2. Cross-dataset testing between ISIC 2019 and PAD-UFES-20 may require label harmonization if your class subsets differ.
3. For reproducible paper tables, run each experiment 3 times with different seeds and average the results.

## Suggested workflow

1. Prepare CSV files and image folders
2. Update config paths
3. Train image-only baseline
4. Train proposed multimodal model
5. Run ablation experiments
6. Run cross-dataset experiments
7. Generate figures and tables

## Outputs
The scripts save:
- checkpoints
- metrics JSON
- confusion matrices
- ROC curves
- t-SNE / PCA plots

## Disclaimer
This repository is a full implementation scaffold intended to get you running quickly. Depending on your exact dataset format and label taxonomy, you may still need light path or column-name adjustments.
