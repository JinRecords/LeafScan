# LeafScan

Plant disease classification trained on merged **PlantVillage + Banana + Papaya**, with **PlantDoc** held out as a cross-domain eval source. Per-dataset sliced metrics in wandb.

Project phases and status live in [ROADMAP.md](ROADMAP.md).

## Stack

- **PyTorch Lightning** training loop
- **timm** backbones (ResNet, ConvNeXt v1/v2)
- **Albumentations** + torchvision augmentations (CutMix/MixUp, TrivialAugmentWide)
- **Hydra + OmegaConf** for composable configs
- **wandb** for metrics, artifacts, and Bayesian sweeps
- **imagehash** (pHash) for cross-dataset deduplication

## Layout

```
configs/          Hydra configs (clean.yaml, data/, model/, aug/, head/, imbalance/, sweep/)
src/
  data/cleaning/  Cleaning pipeline stages 1–6
  data/           Datasets, datamodule, transforms, sampling
  models/         timm backbone + head variants + LightningModule
  losses/         Weighted CE, focal, logit adjustment
  cli/            clean | train | eval | sweep entry points
notebooks/        Colab setup notebook
data/             Gitignored; populated by setup.ipynb (raw/ → interim/ → processed/)
weights/          Gitignored; local checkpoint cache
```

## Setup

Primary workflow is Google Colab Pro+. [notebooks/setup.ipynb](notebooks/setup.ipynb) clones the repo, installs deps, authenticates wandb, and pulls the three raw datasets from Google Drive. After running it, all further commands go through the Colab terminal.

Local dev:

```bash
pip install -e ".[dev]"
cp .env.example .env   # fill in WANDB_API_KEY (and GITHUB_TOKEN if cloning privately)
```

## Data Cleaning

Run all six stages:

```bash
python -m src.cli.clean
```

Run a subset or override any config knob:

```bash
python -m src.cli.clean stages='[3,4]'
python -m src.cli.clean wandb.enabled=true wandb.entity=my-team
```

| Stage | Purpose | Output |
|---|---|---|
| 1 | Folder-name standardization across all sources | `data/interim/stage1_standardized/` + `stage1_audit.csv` |
| 2 | Plant / disease alias + merge mapping ([configs/data/label_mapping.yaml](configs/data/label_mapping.yaml)) | `data/interim/stage2_mapped/` + `stage2_audit.csv` |
| 3 | Copy to `processed/` + stratified 80/10/10 splits per `(source_dataset, class)` | `data/processed/` + `splits.json` + `splits_summary.csv` + `class_distribution.csv` |
| 4 | Build single / plant / disease / pathogen_type label spaces | `data/processed/label_schema.json` |

`configs/data/pathogen_mapping.yaml` is the one file that needs manual curation — stage 4 prints a warning listing any classes still mapped to `unknown`.

## Training

```bash
python -m src.cli.train \
  experiment_name=convnext_v2_cutmix_twohead \
  model=convnext_v2 \
  aug=cutmix \
  head=two_head \
  imbalance=logit_adjustment \
  trainer.max_epochs=50
```

Config groups (each a YAML in the matching `configs/` subdir):

- **model**: `resnet50`, `convnext_v1`, `convnext_v2`
- **aug**: `baseline`, `trivialaugmentwide`, `cutmix`, `heavy_albumentations`
- **head**: `single`, `single_aux_plant`, `two_head`
- **imbalance**: `plain_ce`, `class_weighted_ce`, `weighted_sampler`, `logit_adjustment`, `focal`

Validation metric for early stopping and best-checkpoint selection is `val/acc`. wandb logs:

- **train**: `train/loss`, `train/acc` (scalars per epoch)
- **val**: `val/acc` plus `val/acc__<plant>` (one scalar per plant species — tomato, grape, banana, …)
- **test**: two wandb Tables — `test/per_plant_metrics` (rows = plants, cols = accuracy / precision / recall / f1) and `test/overall_metrics` (single-row summary)

## Sweeps

```bash
python -m src.cli.sweep sweep=bayesian_default
```

Wraps `wandb sweep` + `wandb agent` with Bayesian optimization and Hyperband early termination.

## Evaluation

```bash
python -m src.cli.eval run_id=<wandb_run_id>     # or: checkpoint=<local_path>
```

Loads weights, runs the test split, and writes the per-plant and overall metric tables back to wandb.

## Environment

`.env`:

```
WANDB_API_KEY=...
GITHUB_TOKEN=...
WANDB_PROJECT=leafscan
WANDB_ENTITY=...
```
