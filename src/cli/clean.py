"""Cleaning pipeline entry point.

Usage:
    python -m src.cli.clean
    python -m src.cli.clean stages='[3,4]' dedup.hamming_threshold=2
    python -m src.cli.clean wandb.enabled=true wandb.entity=my-team
"""
from __future__ import annotations

from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from src.data.cleaning import (
    stage1_standardize,
    stage2_map,
    stage3_dedup,
    stage4_threshold,
    stage5_splits,
    stage6_label_schema,
)
from src.data.cleaning._common import maybe_init_wandb

STAGES = {
    1: stage1_standardize.run,
    2: stage2_map.run,
    3: stage3_dedup.run,
    4: stage4_threshold.run,
    5: stage5_splits.run,
    6: stage6_label_schema.run,
}


@hydra.main(version_base=None, config_path="../../configs", config_name="clean")
def main(cfg: DictConfig) -> None:
    print("[clean] config:")
    print(OmegaConf.to_yaml(cfg))

    Path(cfg.paths.interim).mkdir(parents=True, exist_ok=True)
    Path(cfg.paths.processed).mkdir(parents=True, exist_ok=True)

    run = maybe_init_wandb(cfg)
    try:
        for s in cfg.stages:
            fn = STAGES.get(int(s))
            if fn is None:
                raise ValueError(f"Unknown stage: {s}. Valid: {sorted(STAGES)}")
            print(f"\n=== Stage {s} ===")
            fn(cfg, run=run)
    finally:
        if run is not None:
            run.finish()


if __name__ == "__main__":
    main()
