# DH-GAT

Minimal implementation of **DH-GAT** (Dynamic Hidden Graph Attention Network) for subject-independent EEG emotion recognition using official SEED Differential Entropy (DE) features.

This repository is intended to reproduce the main SEED 1s DE movingAve result reported in the manuscript:

**DH-GAT: A Dynamic Hidden Graph Attention Network for Subject-Independent EEG Emotion Recognition Using Differential Entropy Features**

## What is included

```text
configs/seed1s_dhgat_final.json     Final model/training configuration
scripts/build_seed1s_cache.py       Builds the SEED 1s DE cache from official .mat files
src/model_dhgat.py                  DH-GAT model implementation
src/train_seed1s_loso.py            Strict LOSO training and evaluation script
results/seed1s_reported_result.csv  Reported result summary
requirements.txt                    Python package requirements
```

## Dataset

The SEED dataset is not redistributed in this repository. Download the official SEED extracted features from the BCMI laboratory dataset page:

https://bcmi.sjtu.edu.cn/home/seed/index.html

For the main experiment, use the official `ExtractedFeatures_1s` folder. It should contain 45 subject/session `.mat` files and `label.mat`.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Install the PyTorch build suitable for your CUDA/CPU environment if the default `pip install` does not match your system.

## Step 1: Build the cache

```bash
python scripts/build_seed1s_cache.py \
  --feature-folder /path/to/ExtractedFeatures_1s \
  --output-cache cache/v4_loso_cache_DE_movingAve_pad265_pernode0.pt \
  --mode movingAve \
  --pad-len 265
```

Expected cache shape:

```text
X: (675, 62, 1325)
y: (675,)
Each subject: 45 samples
```

## Step 2: Run strict LOSO training

```bash
python src/train_seed1s_loso.py --config configs/seed1s_dhgat_final.json
```

The script performs strict Leave-One-Subject-Out evaluation. For each fold, the held-out subject is excluded from training, validation, model selection, and normalization-statistic computation.

## Reported main result

| Setting | Protocol | Seeds | Accuracy (%) | Macro-F1 |
|---|---|---:|---:|---:|
| SEED 1s DE movingAve | Strict LOSO | 123, 456, 789 | 90.42 ± 0.18 | 0.9036 ± 0.0019 |

Small differences may occur across hardware, CUDA versions, and PyTorch versions.

## Notes

- Do not commit the SEED dataset, generated `.pt` cache files, or model checkpoints to GitHub.
- The code uses train-fold-only z-score normalization to avoid test-subject leakage.
- The model name used in this repository is **DH-GAT**.

## Citation

If you use this code, please cite the associated DH-GAT manuscript.
