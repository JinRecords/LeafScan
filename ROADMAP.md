# LeafScan Roadmap

## Phase 1: Dataset Ready
- [x] Implement cleaning stages 1-6
- [x] Apply mapping fixes from stage2_audit review
- [x] Run full cleaning pipeline
- [x] Review class_distribution.csv
- [x] Confirm splits.json and label_schema.json generate correctly

## Phase 2: Pipeline Validation
- [ ] Experiment 01: resnet50 + baseline aug + single head + plain_ce (10 epochs)
- [ ] Confirm wandb logging, sliced metrics, and checkpoint artifacts work end-to-end

## Phase 3: Core Experiments
- [ ] Experiment 02: resnet50 + trivialaugmentwide + single + weighted_sampler
- [ ] Experiment 03: convnext_v1 + cutmix + single + logit_adjustment
- [ ] Experiment 06: convnext_v2 + heavy_albumentations + single + logit_adjustment (control)
- [ ] Experiment 05: convnext_v2 + heavy_albumentations + single_aux_plant + logit_adjustment
- [ ] Experiment 04: convnext_v2 + heavy_albumentations + two_head + class_weighted_ce

## Phase 4: CLIP Leaf Filter Ablation
- [ ] Implement optional Stage 3.5 leaf filter (`src/data/cleaning/leaf_filter.py`)
- [ ] Enable leaf_filter stage in config
- [ ] Re-run cleaning → `data/processed_leaffiltered/`
- [ ] Re-run best Phase 3 experiment on filtered data
- [ ] Compare `test/macro_f1__plantwild` and `test/macro_f1__plantdoc`

## Phase 5: Hyperparameter Sweep
- [ ] Identify winner from Phase 3/4
- [ ] Run bayesian sweep (30 runs) on winner config
- [ ] Final evaluation run

## Rules
- Every training run must have an `experiment_name` and log to wandb.
- Run a 1-epoch smoke test when changing configs.
- Do not add new cleaning features until Phase 3 is complete.
