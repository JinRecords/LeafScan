# LeafScan Roadmap

ConvNeXtV2 + dual-head plant disease classifier. Trained on PlantVillage + Banana + Papaya.
PlantDoc is held out as cross-domain eval. A small set of hand-taken farm images is the final real-world spot check.

## Phase 1: Data swap
- [ ] Run [notebooks/setup.ipynb](notebooks/setup.ipynb) to pull all four datasets
- [ ] Run `python -m src.cli.clean`
- [ ] Review `class_distribution.csv`, `splits_summary.csv`, `stage2_audit.csv`; resolve any `unknown` pathogen warnings from stage 4

## Phase 2: Single-head baseline
- [ ] Train `model=convnext_v2 head=single imbalance=plain_ce` on PV + banana + papaya
  (set `data.sources=[plantvillage,banana,papaya]` so PlantDoc stays out of train/val/test)
- [ ] Record `test/overall_metrics` + `test/per_plant_metrics` from wandb

## Phase 3: Dual-head ablation
- [ ] Same recipe, `head=two_head` (plant species + disease)
- [ ] Compare per-plant and overall test tables against Phase 2; compare to published per-dataset SOTA

## Phase 4: Cross-domain eval (PlantDoc overlap)
- [ ] Build an eval script that filters PlantDoc to classes overlapping with the trained label schema
  (realistically the tomato / potato / pepper / corn / grape classes)
- [ ] Run Phase 2 and Phase 3 checkpoints on the overlap subset; report per-class accuracy

## Phase 5: Segmentation at inference
- [ ] Reuse the Grounding-DINO + SAM `segment_leaves` helper from [notebooks/setup.ipynb](notebooks/setup.ipynb) POC Step 2
- [ ] Re-run Phase 4 with cropped inputs; compare raw vs cropped

## Phase 6: Farm-image spot check
- [ ] Curate ~30–50 hand-taken farm images with ground-truth labels
- [ ] Run the best Phase 3/5 model; report qualitatively

## Rules
- Every training run uses `experiment_name=<name>` and logs to wandb.
- Run a 1-epoch smoke test when changing configs.
- Phase 4–6 are robustness studies, **not** SOTA claims. The SOTA comparison lives in Phase 2/3 in-distribution numbers.
