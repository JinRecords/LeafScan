"""Eval-only entry point. Test a trained checkpoint on a chosen source set.

The label schema is global (built across all cleaned sources at stage 6), so a
checkpoint trained on one set of sources can be evaluated on any other source —
the model's output indices line up. Classes that exist in the eval source but
were never seen in training will have 0 accuracy by construction.

Usage:
    python -m src.cli.eval \\
        experiment_name=eval_D_on_plantvillage \\
        ckpt=weights/D_final_convnextv2_cutmix_logitadj_v2/best-XX-XXXX.ckpt \\
        model=convnext_v2 aug=cutmix imbalance=logit_adjustment \\
        data.sources=[plantvillage] \\
        wandb.enabled=false

The model/aug/imbalance/head overrides MUST match what the checkpoint was
trained with (so the architecture and loss buffers line up). Only data.sources
should change.
"""
from __future__ import annotations

import hydra
import numpy as np
import pytorch_lightning as pl
import torch
from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.loggers import WandbLogger

from src.data.datamodule import LeafScanDataModule
from src.models.lightning_module import LeafScanLitModule


def _build_logger(cfg: DictConfig) -> WandbLogger | bool:
    if not cfg.wandb.enabled:
        return False
    return WandbLogger(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        name=cfg.experiment_name,
        id=cfg.wandb.run_id,
        log_model=False,
        save_dir="artifacts",
    )


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    load_dotenv()
    if cfg.experiment_name in (None, "???"):
        raise ValueError("experiment_name=<name> is required.")
    ckpt = cfg.get("ckpt", None)
    if not ckpt:
        raise ValueError("ckpt=<path-to-.ckpt> is required.")

    print("[eval] config:")
    print(OmegaConf.to_yaml(cfg))

    pl.seed_everything(int(cfg.seed), workers=True)
    torch.set_float32_matmul_precision("high")

    dm = LeafScanDataModule(cfg)
    dm.setup("test")

    # train_counts only feeds the LogitAdjustedCE bias buffer; the real values
    # are restored from the checkpoint state_dict at trainer.test time.
    dummy_counts = np.ones(len(dm.label_schema["single"]), dtype=np.int64)
    model = LeafScanLitModule(cfg, dm.label_schema, dummy_counts)

    logger = _build_logger(cfg)
    trainer = pl.Trainer(
        precision=cfg.trainer.precision,
        logger=logger,
        default_root_dir="artifacts",
    )
    trainer.test(model, datamodule=dm, ckpt_path=ckpt, weights_only=False)


if __name__ == "__main__":
    main()
