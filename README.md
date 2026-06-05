# LeafScan

Plant‑disease image classification built around a **ConvNeXt‑V2** backbone with a **dual prediction head** (plant species + disease). Models are trained on a merged, cleaned corpus of **PlantVillage + Banana + Papaya**, with **PlantDoc** held out as a cross‑domain (field) evaluation source. Everything is config‑driven (Hydra), logged to **Weights & Biases**, and reproducible end‑to‑end from a single Colab notebook.

This README covers, in order:

1. [The model architecture](#model-architecture-convnext-v2) — ConvNeXt‑V2, why it was chosen
2. [How the repo works](#how-the-repo-works) — datasets → cleaning → training → wandb logging
3. [Quick start & commands](#quick-start) — replicate the experiments
4. [The finalized model](#the-finalized-model-convnext-v2--dual-head) — ConvNeXt‑V2 + dual head + augmentations, in depth

---

## Model architecture: ConvNeXt‑V2

The selected backbone is **ConvNeXt‑V2 (base)**, loaded from `timm` as
`convnextv2_base.fcmae_ft_in22k_in1k`.

ConvNeXt‑V2 is a pure‑convolutional architecture that modernizes the ResNet/ConvNeXt
lineage with two key ingredients:

- **FCMAE pretraining** — the weights start from *Fully Convolutional Masked
  Autoencoder* self‑supervised pretraining, then a supervised fine‑tune on
  ImageNet‑22k → ImageNet‑1k. This self‑supervised + large‑scale‑supervised combo
  gives strong, transferable features for fine‑grained visual tasks like leaf‑lesion
  recognition.
- **Global Response Normalization (GRN)** — a lightweight per‑channel
  normalization that improves feature diversity, which pairs well with the masked
  pretraining.

Why ConvNeXt‑V2 for LeafScan:

- **Fine‑grained discrimination.** Disease classes differ by subtle texture cues
  (lesion shape, chlorosis, spotting). ConvNeXt‑V2's convolutional inductive bias
  and high‑quality pretraining transfer well to this regime, beating the ResNet‑50
  and ViT‑small baselines we benchmarked.
- **Drop‑in via `timm`.** The backbone wrapper ([src/models/backbone.py](src/models/backbone.py))
  builds it with `num_classes=0` so it emits a pooled `(B, feat_dim)` embedding that
  any of our heads can sit on top of.
- **Comparable family available.** The repo also ships `convnext_v1`, `convnext_v2_tiny`,
  `resnet50`, `efficientnetv2_s`, `vit_small`, and `dinov2_base` configs so the choice
  is an ablation, not an assumption.

In the backbone wrapper, `drop_path_rate=0.1` (stochastic depth) is the only
regularization baked into the model config; the rest of the regularization comes from
the augmentation and imbalance strategies described below.

---

## How the repo works

```
raw datasets  ──►  cleaning pipeline  ──►  data/processed  ──►  training  ──►  wandb
(4 sources)        (4 Hydra stages)        splits + schema      (Lightning)    metrics + ckpt artifacts
```

### Stack

| Concern | Tool |
|---|---|
| Training loop | PyTorch Lightning |
| Backbones | `timm` (ConvNeXt v1/v2, ResNet, EfficientNetV2, ViT, DINOv2) |
| Augmentation | torchvision (`TrivialAugmentWide`, CutMix/MixUp) + Albumentations (heavy / field‑robust) |
| Config | Hydra + OmegaConf (composable config groups) |
| Tracking | Weights & Biases (scalars, per‑plant/per‑source tables, model artifacts) |
| Losses / imbalance | weighted CE, focal, logit adjustment, weighted sampler |

### Repository layout

```
configs/              Hydra configs (composable groups)
  config.yaml         top-level training config + defaults list
  clean.yaml          cleaning-pipeline config
  data/               dataset paths, label/pathogen mappings
  model/              backbone choices (convnext_v2, resnet50, dinov2_base, …)
  aug/                augmentation recipes (baseline, cutmix, field_robust, …)
  head/               head variants (single, single_aux_plant, two_head)
  imbalance/          loss / sampling strategies
src/
  data/cleaning/      stages 1–4 + shared helpers
  data/               datamodule, datasets, transforms, sampling, bg substitution
  models/             timm backbone + heads + LightningModule
  losses/             focal, logit-adjusted CE
  cli/                clean | train | eval | inspect_labels entry points
notebooks/setup.ipynb Colab bootstrap + end-to-end pipeline walkthrough
data/                 gitignored; raw/ → interim/ → processed/
weights/              gitignored; local checkpoint cache
```

### 1. Datasets

Four sources (download links in [datasets.txt](datasets.txt)):

| Source | Role | Raw images | Provenance |
|---|---|---|---|
| **PlantVillage** | train / val / test | ~54,300 | lab/curated leaves on plain backgrounds |
| **Banana** (NM‑AIST) | train / val / test | ~8,000 | Harvard Dataverse |
| **Papaya** | train / val / test | ~3,600 | Mendeley Data |
| **PlantDoc** | **eval‑only** (cross‑domain) | ~2,600 | in‑the‑wild field photos |

PlantDoc is deliberately kept *out* of training (via `data.sources=[plantvillage,banana,papaya]`)
so it serves as an honest cross‑domain robustness probe rather than a leaked test set.

The label space is **global** — the schema is built across *all* cleaned sources, so a
checkpoint trained on one source set can be evaluated on any other and the output
indices line up.

### 2. Cleaning pipeline

`python -m src.cli.clean` runs four stages (config: [configs/clean.yaml](configs/clean.yaml))
and writes `data/processed/{splits.json, label_schema.json}` plus per‑stage audit CSVs.

| Stage | Purpose | Key output |
|---|---|---|
| **1 — standardize** | Normalize folder names into `<plant> <disease>` form across all sources | `data/interim/stage1_standardized/` + `stage1_audit.csv` |
| **2 — map** | Apply alias / merge rules ([configs/data/label_mapping.yaml](configs/data/label_mapping.yaml)) to dedupe and canonicalize classes | `data/interim/stage2_mapped/` + `stage2_audit.csv` |
| **3 — split** | Copy to `processed/` + stratified **80/10/10** split per `(source, class)` (small classes use 60/20/20 below a 30‑image cutoff) | `data/processed/` + `splits.json` + summaries |
| **4 — label schema** | Build the four label spaces: `single` (plant+disease), `plant`, `disease`, `pathogen_type` | `data/processed/label_schema.json` |

Inspect label quality between stages with the diagnostics utility:

```bash
python -m src.cli.inspect_labels --stage stage2_mapped --csv labels_report.csv
```

### 3. Training procedure

`python -m src.cli.train` ([src/cli/train.py](src/cli/train.py)) composes a run from the
config groups, then:

1. Builds the `LeafScanDataModule` (loads `label_schema.json` + `splits.json`, applies the
   chosen augmentation/transform, optional weighted sampler / background substitution).
2. Assembles the `LeafScanLitModule` = **backbone + head + loss + metrics**.
3. Trains with AdamW + cosine schedule (3 warm‑up epochs), mixed precision (`16-mixed`),
   gradient clipping, and **early stopping on `val/acc`** (patience 7).
4. Keeps the **best‑by‑`val/acc`** checkpoint and runs `trainer.test(...)` on it at the end.

Defaults (overridable from the CLI, see [configs/config.yaml](configs/config.yaml)):

| Knob | Default |
|---|---|
| optimizer | AdamW, `lr=2e-3` (tuned for batch 256 on H100 — halve LR with the batch size), `weight_decay=0.05` |
| scheduler | cosine, `warmup_epochs=3` |
| epochs | 30 |
| precision | `16-mixed` |
| batch size | 256 (`data.batch_size`; use 64 on Colab T4/L4/A100) |
| seed | 42 |

### 4. Logging in wandb

Logging is on by default (`wandb.enabled=true`). What lands in a run:

- **Train (per epoch):** `train/loss`, `train/acc`.
- **Val (per epoch):** `val/acc`, plus `val/acc__<plant>` per species and
  `val/acc__<source>` for any source in `data.source_metrics` (defaults to `plantvillage`,
  the canonical cross‑paper benchmark slice).
- **Test (end of run):** wandb **Tables** — `test/per_plant_metrics` (acc/precision/recall/f1
  per plant), `test/overall_metrics` (single‑row summary), and `test/per_source_metrics`.
  For the dual head, masked‑decoder variants of each table are also logged for A/B comparison.
- **Artifacts:** the `label_schema` table + JSON artifact at fit start, and the best
  checkpoint uploaded as a `model-best` artifact (`wandb.log_model="all"` uploads each
  improvement as it happens, so the durable copy lives in wandb). The local checkpoint dir
  is scratch (`/tmp` on Colab; override with `checkpoint.dirpath=weights` on Windows).

---

## Quick start

### Colab (primary workflow)

Open [notebooks/setup.ipynb](notebooks/setup.ipynb) — it clones the repo, `pip install -e .`,
logs into wandb, pulls all four datasets from Google Drive, and then walks the full
pipeline (clean → single‑head baseline → dual‑head → cross‑domain eval → segmentation →
farm spot‑check) cell by cell. After the bootstrap cells, all further commands go through
a Colab terminal.

### Local

```bash
pip install -e ".[dev]"           # editable install + dev tools (pytest, ruff)
# Authenticate with wandb either way:
#   echo "WANDB_API_KEY=<key>" > .env   # load_dotenv reads it at train/eval start
#   wandb login                          # or log in once interactively
```

### Run the pipeline

```bash
# 1. Clean (all four stages). Run a subset with stages='[3,4]'.
python -m src.cli.clean

# 2. Train. experiment_name is REQUIRED.
python -m src.cli.train \
  experiment_name=convnextv2_dualhead \
  model=convnext_v2 \
  head=two_head \
  aug=trivialaugmentwide \
  imbalance=plain_ce \
  data.sources=[plantvillage,banana,papaya] \
  data.batch_size=64 \
  trainer.max_epochs=30 \
  optimizer.lr=5e-4

# Smoke test before a real run:
python -m src.cli.train experiment_name=smoke trainer.max_epochs=1
```

### Config groups (mix and match)

| Group | Options |
|---|---|
| `model` | `convnext_v2` ⭐, `convnext_v2_tiny`, `convnext_v1`, `resnet50`, `efficientnetv2_s`, `vit_small`, `dinov2_base` |
| `head` | `single`, `single_aux_plant`, `two_head` ⭐ |
| `aug` | `baseline`, `trivialaugmentwide`, `cutmix`, `heavy_albumentations`, `field_robust` |
| `imbalance` | `plain_ce`, `class_weighted_ce`, `weighted_sampler`, `logit_adjustment`, `focal` |

⭐ = the finalized choice.

### Evaluate a trained checkpoint on a different source

The model/aug/imbalance/head overrides **must match** what the checkpoint was trained
with; only `data.sources` should change.

```bash
python -m src.cli.eval \
  experiment_name=eval_on_plantvillage \
  ckpt=weights/convnextv2_dualhead/best-26-0.9968.ckpt \
  model=convnext_v2 head=two_head aug=trivialaugmentwide imbalance=plain_ce \
  data.sources=[plantvillage] \
  wandb.enabled=false
```

Checkpoints stored in wandb can be pulled via `wandb.Api().artifact("<entity>/leafscan/model-best:latest")`
(see the notebook's Phase 4 cell).

---

## The finalized model: ConvNeXt‑V2 + dual head

The shipped configuration is **`model=convnext_v2 head=two_head`** with a strong
augmentation recipe. The three pieces:

### Backbone

`convnextv2_base.fcmae_ft_in22k_in1k` via `timm`, `num_classes=0`, average pooling,
`drop_path_rate=0.1`. See [src/models/backbone.py](src/models/backbone.py).

### Dual head (`two_head`)

Instead of one classifier over the flat `(plant × disease)` label space, the dual head
([src/models/heads.py](src/models/heads.py)) puts **two linear heads** on the shared
embedding:

- a **plant head** over 16 species, and
- a **disease head** over 28 conditions.

Training loss is a weighted sum of two cross‑entropies
(`plant_loss_weight=0.5`, `disease_loss_weight=0.5`, [configs/head/two_head.yaml](configs/head/two_head.yaml)).

The benefit: the disease signal is shared across plants (e.g. "rust" looks related across
species), and the factorized heads are smaller and better‑conditioned than one big softmax
over every valid combination.

**Decoding back to a single prediction.** So the dual head reports the same metrics as a
single‑head model, the LightningModule
([src/models/lightning_module.py](src/models/lightning_module.py)) reassembles a
single‑space class from the two heads using a precomputed
`(plant, disease) → single` validity map. Two decoders are evaluated:

- **joint** (default everywhere — train/val acc, early stopping, test): argmax over *valid*
  pairs using `logit_plant[p] + logit_disease[d]`, with impossible combinations masked to
  `-inf`.
- **masked** (test only, for comparison): pick the plant first, then argmax the disease head
  restricted to that plant's valid diseases.

Both are guaranteed to return a real, in‑schema class. The test tables log both so the two
strategies can be A/B'd on the same checkpoint.

> The other head options are control conditions: `single` (one flat classifier — the
> baseline the dual head is ablated against) and `single_aux_plant` (a flat head with an
> auxiliary plant head at `aux_loss_weight=0.1`).

### Augmentations

Augmentations are selected by the `aug=` group and resolve to a `(train_tf, eval_tf)` pair
in [src/data/transforms.py](src/data/transforms.py). Eval is always deterministic
(resize → center‑crop → ImageNet normalize). The train recipes:

| `aug` | What it does | Intended use |
|---|---|---|
| `baseline` | resize + random crop + horizontal flip | sanity / lower bound |
| `trivialaugmentwide` | baseline + `TrivialAugmentWide` (parameter‑free RandAugment‑style policy) | strong default for in‑distribution training |
| `cutmix` | per‑image `TrivialAugmentWide` **plus** batch‑level CutMix/MixUp (random choice) | regularize the **single** head (soft labels; batch mixing is single‑head only) |
| `heavy_albumentations` | affine, brightness/contrast, hue/sat, coarse dropout, gaussian noise | heavier color/geometry robustness |
| `field_robust` | heavy aug + explicit `RandomShadow`, `RandomSunFlare`, gamma jitter | **outdoor deployment** — narrows the lab→field gap |

`field_robust` is designed to pair with **background substitution**
(`data.bg_sub.enabled=true`): for the segmented PlantVillage release (leaf on a black
backdrop), a foreground mask is derived on the fly and the leaf is composited onto a random
natural background, so the simulated shadows and sun flare land on a realistic scene instead
of black. Backgrounds are managed under `data/processed/backgrounds`.

### Imbalance handling

Class counts are long‑tailed, so the loss/sampling strategy is its own config group
([src/losses/](src/losses/)): `plain_ce` (optionally label‑smoothed), `class_weighted_ce`
(inverse‑frequency weights), `weighted_sampler` (rebalances in the DataLoader, loss stays
plain CE), `logit_adjustment` (Menon et al. — adds `tau·log(prior)` at train time, removes
it at inference; dead classes masked out), and `focal`.

### Putting it together

```bash
python -m src.cli.train \
  experiment_name=convnextv2_dualhead_final \
  model=convnext_v2 head=two_head \
  aug=trivialaugmentwide imbalance=plain_ce \
  data.sources=[plantvillage,banana,papaya] \
  trainer.max_epochs=30
```

In‑distribution this recipe reaches very high accuracy (best checkpoints land around
`val/acc ≈ 0.99` on the held‑out PV+banana+papaya test split). Cross‑domain PlantDoc is
substantially harder by design — the notebook's Phase 4/5 cells quantify the lab→field drop
and the effect of segmenting leaves at inference, which is the honest measure of real‑world
robustness rather than a SOTA claim.

---

## Testing

```bash
pytest                 # unit tests (e.g. label-mapping invariants)
ruff check .           # lint
```
