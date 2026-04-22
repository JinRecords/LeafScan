# LeafScan Pipeline Specification

This document specifies the end-to-end pipeline for the Plant Disease Detection project. It is written for Claude Code to implement against the `LeafScan` repository on branch `dev/ModelExperimental`.

## Project Overview

- **Platform:** Google Colab Pro+ (A100/L4 access, persistent sessions)
- **Goal:** Plant disease classification trained on merged PlantVillage + PlantDoc + PlantWild datasets, evaluated with per-dataset slices
- **MLOps:** wandb for experiment tracking, artifact storage, and hyperparameter sweeps
- **Workflow:** Setup notebook in Colab, then all subsequent commands run in the Colab terminal

## Library Stack & Justifications

| Choice | Selected | Rationale |
|---|---|---|
| Training framework | **PyTorch Lightning** | Removes boilerplate for mixed precision, gradient accumulation, DDP, checkpointing. Native wandb integration. Plays cleanly with timm. |
| Augmentations | **Albumentations (primary) + torchvision (fallback)** | Albumentations is faster and has more transforms. Torchvision is needed for `TrivialAugmentWide` and native CutMix/MixUp. Pipeline supports both via config. |
| Models | **timm** | Standard for pretrained vision backbones. Supports ConvNeXt v1/v2, ResNet variants, and easy head modification. |
| Config management | **Hydra + OmegaConf** | YAML-based, composable (`python train.py model=convnext_v2 aug=cutmix`), sweep-friendly. |
| Experiment tracking | **wandb** | Handles metrics, artifacts (weights), sweeps with Bayesian optimization, model registry. |
| Data handling | **PyTorch Datasets + WeightedRandomSampler** | Custom dataset classes for unified labeling; weighted sampling for long-tail. |
| Dedup | **imagehash (pHash)** | Perceptual hashing catches resized/recompressed duplicates that SHA-256 misses. |

## Directory Structure

```
LeafScan/
├── notebooks/
│   └── setup.ipynb              # Colab entry point
├── configs/
│   ├── config.yaml              # Top-level default
│   ├── model/
│   │   ├── resnet50.yaml
│   │   ├── convnext_v1.yaml
│   │   └── convnext_v2.yaml
│   ├── aug/
│   │   ├── baseline.yaml
│   │   ├── trivialaugmentwide.yaml
│   │   ├── cutmix.yaml
│   │   └── heavy_albumentations.yaml
│   ├── head/
│   │   ├── single.yaml
│   │   ├── single_aux_plant.yaml
│   │   └── two_head.yaml
│   ├── imbalance/
│   │   ├── plain_ce.yaml
│   │   ├── class_weighted_ce.yaml
│   │   ├── weighted_sampler.yaml
│   │   ├── logit_adjustment.yaml
│   │   └── focal.yaml
│   ├── data/
│   │   └── default.yaml
│   └── sweep/
│       └── bayesian_default.yaml
├── src/
│   ├── data/
│   │   ├── cleaning/            # Cleaning pipeline steps (see below)
│   │   ├── datasets.py          # PyTorch Dataset classes
│   │   ├── datamodule.py        # LightningDataModule
│   │   ├── transforms.py        # Albumentations + torchvision composition
│   │   └── sampling.py          # WeightedRandomSampler logic
│   ├── models/
│   │   ├── backbone.py          # timm wrapper
│   │   ├── heads.py             # single / aux / two-head modules
│   │   └── lightning_module.py  # LightningModule
│   ├── losses/
│   │   ├── weighted_ce.py
│   │   ├── focal.py
│   │   └── logit_adjustment.py
│   ├── utils/
│   │   ├── metrics.py           # macro-F1, sliced metrics, confusion matrix
│   │   └── wandb_logging.py
│   └── cli/
│       ├── clean.py             # Entry point: python -m src.cli.clean
│       ├── train.py             # Entry point: python -m src.cli.train
│       ├── eval.py              # Entry point: python -m src.cli.eval
│       └── sweep.py             # Entry point: python -m src.cli.sweep
├── data/                        # Gitignored. Populated by setup.ipynb
│   ├── raw/
│   │   ├── plantvillage/
│   │   ├── plantdoc/
│   │   └── plantwild/
│   ├── interim/                 # After folder standardization + mapping
│   └── processed/               # After dedup + threshold filter; train-ready
├── artifacts/                   # Gitignored. Local wandb artifact cache
├── .env.example                 # WANDB_API_KEY, GITHUB_TOKEN placeholders
├── pyproject.toml               # Dependencies
└── README.md
```

## Setup Notebook (`notebooks/setup.ipynb`)

The notebook is the **only manual step** per Colab session. It must:

1. **Clone the repo**
   ```python
   !git clone -b dev/ModelProd https://NotHLee:{GITHUB_TOKEN}@github.com/IzuckDigital/LeafScan.git
   %cd LeafScan
   ```

2. **Install dependencies**
   ```python
   !pip install -e . -q
   ```

3. **Authenticate wandb**
   ```python
   import wandb
   wandb.login()  # prompts once per session
   ```

4. **Download the three datasets from Google Drive using `gdown`**
   Use file IDs extracted from the provided URLs. Download to `data/raw/`, unzip in place, remove the zip.
   ```python
   import gdown, zipfile, os
   datasets = {
       "plantvillage": "1byEHpku21xWPqXSRpzAFlB-VHZ_gH8b9",
       "plantdoc":     "1CbVxSwAusZTZNSNGz4SGLGtPjy4Evupn",
       "plantwild":    "1wJEMRaNNuYGDqq2IQraQVtkCRHTOIDLD",
   }
   for name, fid in datasets.items():
       out = f"data/raw/{name}.zip"
       gdown.download(f"https://drive.google.com/uc?id={fid}", out, quiet=False)
       with zipfile.ZipFile(out) as z:
           z.extractall(f"data/raw/{name}")
       os.remove(out)
   ```

5. **Print a summary** of what's in `data/raw/` so the user can confirm before proceeding.

6. **Open a terminal** — all subsequent work happens there.

After setup, the user works entirely in the Colab terminal.

## Data Cleaning Pipeline

Run as: `python -m src.cli.clean`

The cleaning pipeline runs as sequential stages, each producing an auditable output. All intermediate outputs should be logged as wandb artifacts for reproducibility.

### Stage 1: Folder Name Standardization

**Input:** `data/raw/{plantvillage,plantdoc,plantwild}/`
**Output:** `data/interim/stage1_standardized/<plant_name> <disease_name>/`

Rules:
- Lowercase everything
- Replace `___`, `__`, `_`, `-` within a token with spaces first, then collapse multi-word plant/disease names back with underscores
- Target format: `<plant_name> <disease_name>` where both `plant_name` and `disease_name` may contain underscores internally
- **Strip redundant plant prefix from disease portion** (e.g., `Tomato___Tomato_Yellow_Leaf_Curl_Virus` → `tomato yellow_leaf_curl_virus`, not `tomato tomato_yellow_leaf_curl_virus`)
- Dump all unique folder names pre- and post-standardization to `data/interim/stage1_audit.csv` for manual review

### Stage 2: Plant & Disease Name Mapping

**Input:** `data/interim/stage1_standardized/`
**Output:** `data/interim/stage2_mapped/`

Apply a mapping table stored at `configs/data/label_mapping.yaml`:

```yaml
plant_aliases:
  soyabean: soybean
  grapevine: grape
  # orange → citrus? decide per project policy; default: keep orange as separate plant
  # but unify "orange/citrus greening" + "citrus/greening disease" → "citrus/greening disease"

plant_merges:
  # Moves entire class under a different parent, standardizing disease name too
  "orange/citrus_greening": "citrus/greening_disease"
  "grapevine/leafroll_disease": "grape/leafroll_disease"

disease_aliases:
  # common disease-name typos and variants
  septoria_leafspot: septoria_leaf_spot
  # ... extend as needed
```

Pipeline loads the mapping, applies it, and writes an audit CSV at `data/interim/stage2_audit.csv` showing every folder rename.

### Stage 3: Cross-Dataset Deduplication

**Input:** `data/interim/stage2_mapped/` (with each image tagged by source dataset)
**Output:** `data/interim/stage3_deduped/`

- Compute **perceptual hash (pHash)** for every image
- Group by (plant, disease) class
- Within each class, find pairs with Hamming distance ≤ 4 and keep one (prefer PlantVillage → PlantDoc → PlantWild for keeping, configurable)
- Log number of duplicates removed per class to wandb
- Write `data/interim/stage3_dedup_report.csv` listing every removed file and its kept duplicate

Make the Hamming threshold a config option (default 4; 0 = exact match only).

### Stage 4: Class Threshold Filter

**Input:** `data/interim/stage3_deduped/`
**Output:** `data/processed/`

- Drop classes with image count < threshold (default 100, config-driven)
- Log the drop list to wandb and to `data/processed/dropped_classes.csv`
- Write final `data/processed/class_distribution.csv` — this is what the model trains on

### Stage 5: Splits

**Input:** `data/processed/`
**Output:** `data/processed/splits.json`

- **Stratified 80/10/10 per (source_dataset, class)** — critical for per-dataset sliced evaluation
- Minimum of 10 images per class in test if possible; if class has <30 images total, split 60/20/20 with a minimum of 5 test
- Store splits as a single JSON file mapping `{image_path: split}` so the `Dataset` class reads it at runtime
- Deterministic seed (config-driven)

### Stage 6: Label Schema Generation

**Input:** `data/processed/`
**Output:** `data/processed/label_schema.json`

Generates all three label spaces in one file so training can switch head types without reprocessing:

```json
{
  "single": {"apple/scab": 0, "apple/rust": 1, ...},
  "plant": {"apple": 0, "tomato": 1, ...},
  "disease": {"scab": 0, "rust": 1, "healthy": 2, ...},
  "pathogen_type": {"fungal": 0, "bacterial": 1, "viral": 2, "healthy": 3, "pest": 4, "abiotic": 5, "oomycete": 6}
}
```

Pathogen-type mapping lives at `configs/data/pathogen_mapping.yaml` and is keyed by disease common name. **This is a TODO for manual curation** — pipeline ships with a stub that marks everything as `unknown` and warns.

## Training Pipeline

Run as:
```bash
python -m src.cli.train \
  model=convnext_v2 \
  aug=cutmix \
  head=two_head \
  imbalance=logit_adjustment \
  trainer.max_epochs=50
```

### Config Structure (top-level)

```yaml
# configs/config.yaml
defaults:
  - model: resnet50
  - aug: baseline
  - head: single
  - imbalance: class_weighted_ce
  - data: default
  - _self_

seed: 42
experiment_name: ???  # required at CLI
project: leafscan

trainer:
  max_epochs: 30
  precision: "16-mixed"
  accumulate_grad_batches: 1
  gradient_clip_val: 1.0
  early_stopping:
    monitor: val/macro_f1
    mode: max
    patience: 7

optimizer:
  name: adamw
  lr: 1e-3
  weight_decay: 0.05

scheduler:
  name: cosine
  warmup_epochs: 3

data:
  batch_size: 64
  num_workers: 4
  image_size: 224

wandb:
  log_model: true  # uploads best checkpoint as artifact
  watch_gradients: false  # true for debugging only
```

### Head Types (`configs/head/`)

All three are first-class. Training code branches on `cfg.head.type`.

**`single.yaml`** — baseline
```yaml
type: single
num_classes: ${data.num_single_classes}  # ~120
```

**`single_aux_plant.yaml`** — single head with auxiliary plant head
```yaml
type: single_aux_plant
num_classes: ${data.num_single_classes}
aux_plant_classes: ${data.num_plants}
aux_loss_weight: 0.1
```

**`two_head.yaml`** — plant + disease
```yaml
type: two_head
num_plants: ${data.num_plants}
num_diseases: ${data.num_diseases}
plant_loss_weight: 0.5
disease_loss_weight: 0.5
# Optional: mask invalid (plant, disease) combos at eval time
mask_invalid_combos: true
```

**`three_head.yaml`** — plant + disease + pathogen_type (if you want to revisit)
```yaml
type: three_head
num_plants: ${data.num_plants}
num_diseases: ${data.num_diseases}
num_pathogen_types: 7
plant_loss_weight: 0.4
disease_loss_weight: 0.4
pathogen_loss_weight: 0.2
```

### Imbalance Strategies (`configs/imbalance/`)

Each strategy defines both loss and sampler behavior:

- **`plain_ce.yaml`** — baseline, uniform sampler
- **`class_weighted_ce.yaml`** — CE with `weight = 1 / count^power` (default power=0.5)
- **`weighted_sampler.yaml`** — `WeightedRandomSampler` + plain CE
- **`logit_adjustment.yaml`** — plain CE with `logit_adjustment = tau * log(prior)`; subtract at inference (default tau=1.0)
- **`focal.yaml`** — focal loss (gamma=2.0, alpha from class freq)

### Augmentation Strategies (`configs/aug/`)

- **`baseline.yaml`** — resize + normalize + horizontal flip only
- **`trivialaugmentwide.yaml`** — torchvision's TrivialAugmentWide (your resnet-50 experiment)
- **`cutmix.yaml`** — MixUp/CutMix via torchvision's batch-level transform (your convnext-v1 experiment)
- **`heavy_albumentations.yaml`** — shift/scale/rotate + RandomBrightnessContrast + HueSaturationValue + CoarseDropout + GaussNoise (your convnext-v2 experiment)

Augmentation compose happens in `src/data/transforms.py` which handles the Albumentations ↔ torchvision hand-off cleanly.

### Metrics (logged to wandb every epoch)

**Always log:**
- `train/loss`, `val/loss`
- `val/macro_f1` (primary validation metric for early stopping & checkpointing)
- `val/balanced_accuracy`
- `val/top1_accuracy` (reference only)

**Logged per-slice at validation & test time:**
- `val/macro_f1_head` (classes > 1000 images)
- `val/macro_f1_body` (100–1000)
- `val/macro_f1_tail` (< 100)
- `test/macro_f1__plantvillage`, `test/macro_f1__plantdoc`, `test/macro_f1__plantwild` — **this is the real generalization test**
- Per-class F1 table (wandb Table)
- Confusion matrix (wandb Image)

For multi-head models, log each head's metrics separately plus the combined label metric.

### Checkpointing & Resumption

- Save best checkpoint by `val/macro_f1` locally and to wandb as an artifact every epoch it improves
- On training start, check for `cfg.resume_from` (a wandb artifact reference); if provided, load weights + optimizer state
- Colab-safe: periodic checkpoint every N epochs to wandb regardless of improvement (prevents loss from disconnects)

## Hyperparameter Sweeps

Run as: `python -m src.cli.sweep sweep=bayesian_default`

Sweeps use wandb's native sweep API with Bayesian optimization.

### Example Sweep Config (`configs/sweep/bayesian_default.yaml`)

```yaml
program: src/cli/train.py
method: bayes
metric:
  name: val/macro_f1
  goal: maximize
parameters:
  optimizer.lr:
    distribution: log_uniform_values
    min: 1e-5
    max: 1e-2
  optimizer.weight_decay:
    distribution: log_uniform_values
    min: 1e-4
    max: 1e-1
  data.batch_size:
    values: [32, 64, 128]
  scheduler.warmup_epochs:
    values: [0, 2, 5]
  trainer.gradient_clip_val:
    distribution: uniform
    min: 0.0
    max: 2.0
early_terminate:
  type: hyperband
  min_iter: 5
command:
  - ${env}
  - python
  - -m
  - src.cli.train
  - ${args_no_hyphens}
```

The `sweep.py` CLI wraps `wandb sweep` + `wandb agent` so a single command launches N runs.

## Experiment Plan (suggested first pass)

Run these in order to build a baseline ladder before sweeping:

| # | Model | Aug | Head | Imbalance | Goal |
|---|---|---|---|---|---|
| 1 | resnet50 | baseline | single | plain_ce | Dumbest baseline — confirms pipeline works |
| 2 | resnet50 | trivialaugmentwide | single | weighted_sampler | Your resnet-50 experiment |
| 3 | convnext_v1 | cutmix | single | logit_adjustment | Your convnext-v1 experiment |
| 4 | convnext_v2 | heavy_albumentations | two_head | class_weighted_ce | Your two-head experiment |
| 5 | convnext_v2 | heavy_albumentations | single_aux_plant | logit_adjustment | Auxiliary plant head ablation |
| 6 | convnext_v2 | heavy_albumentations | single | logit_adjustment | Control for #5 |

Then sweep hyperparameters on whichever of #2–#6 wins on `val/macro_f1_tail` + `test/macro_f1__plantdoc` (the hard metrics).

## Evaluation

Run as: `python -m src.cli.eval run_id=<wandb_run_id>` or `checkpoint=<local_path>`

- Loads model from wandb artifact or local checkpoint
- Runs on full test split
- Produces a wandb report with all sliced metrics, confusion matrices per slice, and sample mispredictions
- For multi-head models, also reports per-head agreement analysis

## Environment Variables

`.env` (loaded by `python-dotenv`):

```
WANDB_API_KEY=...
GITHUB_TOKEN=...       # for private repo cloning in setup.ipynb
WANDB_PROJECT=leafscan
WANDB_ENTITY=...
```

## Dependencies (`pyproject.toml` core list)

```
torch>=2.1
pytorch-lightning>=2.1
timm>=0.9
albumentations>=1.3
torchvision>=0.16
wandb>=0.16
hydra-core>=1.3
omegaconf>=2.3
imagehash>=4.3
gdown>=5.0
pillow>=10.0
pandas>=2.0
scikit-learn>=1.3
torchmetrics>=1.2
python-dotenv>=1.0
```

## Implementation Order for Claude Code

Build in this order so each piece is testable before the next depends on it:

1. Repo skeleton + `pyproject.toml` + `.env.example`
2. `notebooks/setup.ipynb`
3. Data cleaning pipeline stages 1–6 (each with its own CLI subcommand)
4. `src/data/datasets.py` + `datamodule.py` + `transforms.py`
5. `src/models/` — backbone + head variants + LightningModule
6. `src/losses/` — all imbalance strategies
7. `src/utils/metrics.py` — sliced metrics with wandb logging
8. `src/cli/train.py` end-to-end with config composition
9. `src/cli/eval.py`
10. `src/cli/sweep.py` + example sweep config
11. README with usage examples

Each step should be a separate commit with a smoke test where feasible.