"""Training entry point.

Usage:
    python -m src.cli.train experiment_name=exp01_rn50_baseline
    python -m src.cli.train experiment_name=exp04 model=convnext_v2 aug=heavy_albumentations \\
        head=two_head imbalance=class_weighted_ce trainer.max_epochs=50
    python -m src.cli.train experiment_name=smoke trainer.max_epochs=1   # smoke test
"""
from __future__ import annotations

from pathlib import Path

import hydra
import pytorch_lightning as pl
import torch
from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

from src.data.datamodule import LeafScanDataModule
from src.models.lightning_module import LeafScanLitModule
from src.utils.wandb_logging import log_checkpoint_artifact


def _build_callbacks(cfg: DictConfig) -> list[pl.Callback]:
    ckpt_dir = Path(cfg.checkpoint.dirpath) / cfg.experiment_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    monitor = str(cfg.trainer.early_stopping.monitor)
    # Filename embeds whichever metric is being monitored — keeps the filename
    # informative when monitor changes (e.g. val/acc__plantdoc).
    filename = "best-{epoch:02d}-{" + monitor + ":.4f}"
    every_n = int(cfg.checkpoint.get("every_n_epochs", 5))
    save_top_k_periodic = int(cfg.checkpoint.get("save_top_k_periodic", -1))
    cbs: list[pl.Callback] = [
        # Best checkpoint by validation metric. Always uploaded to wandb when
        # log_model in {"all", True}.
        ModelCheckpoint(
            dirpath=str(ckpt_dir),
            filename=filename,
            monitor=monitor,
            mode=cfg.trainer.early_stopping.mode,
            save_top_k=int(cfg.checkpoint.save_top_k),
            auto_insert_metric_name=False,
        ),
        # Periodic snapshot every N epochs — independent of validation. Safety
        # net for Colab crashes: pick the latest periodic from wandb and pass
        # it as resume_from=<path> to pick up where training stopped.
        ModelCheckpoint(
            dirpath=str(ckpt_dir),
            filename="periodic-{epoch:02d}",
            every_n_epochs=every_n,
            save_top_k=save_top_k_periodic,
            save_on_train_epoch_end=True,
            auto_insert_metric_name=False,
        ),
        EarlyStopping(
            monitor=cfg.trainer.early_stopping.monitor,
            mode=cfg.trainer.early_stopping.mode,
            patience=int(cfg.trainer.early_stopping.patience),
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]
    return cbs


def _build_logger(cfg: DictConfig) -> WandbLogger | bool:
    if not cfg.wandb.enabled:
        return False
    # log_model accepts True/False/"all" — pass through so the YAML can use the
    # string form ("all" = upload every checkpoint as it's saved).
    return WandbLogger(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        name=cfg.experiment_name,
        id=cfg.wandb.run_id,
        log_model=cfg.wandb.log_model,
        save_dir="artifacts",
    )


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    load_dotenv()
    if cfg.experiment_name in (None, "???"):
        raise ValueError("experiment_name=<name> is required (see README).")

    print("[train] config:")
    print(OmegaConf.to_yaml(cfg))

    pl.seed_everything(int(cfg.seed), workers=True)
    # Tensor Cores: enable TF32 for f32 matmuls. Roughly 2-3x speedup on
    # Ampere/Hopper, no measurable accuracy loss for vision training.
    torch.set_float32_matmul_precision("high")

    dm = LeafScanDataModule(cfg)
    dm.setup("fit")

    import numpy as np
    train_counts = dm.train_ds.class_counts_single().astype(np.int64)

    model = LeafScanLitModule(cfg, dm.label_schema, train_counts)

    logger = _build_logger(cfg)
    if cfg.wandb.enabled and cfg.wandb.watch_gradients and logger:
        logger.watch(model, log="gradients", log_freq=100)

    trainer = pl.Trainer(
        max_epochs=int(cfg.trainer.max_epochs),
        precision=cfg.trainer.precision,
        accumulate_grad_batches=int(cfg.trainer.accumulate_grad_batches),
        gradient_clip_val=float(cfg.trainer.gradient_clip_val),
        log_every_n_steps=int(cfg.trainer.log_every_n_steps),
        deterministic=bool(cfg.trainer.deterministic),
        callbacks=_build_callbacks(cfg),
        logger=logger,
        default_root_dir="artifacts",
    )

    ckpt_path = cfg.resume_from if cfg.resume_from else None
    fit_kwargs = {"ckpt_path": ckpt_path} if ckpt_path else {}
    if ckpt_path:
        fit_kwargs["weights_only"] = False
    trainer.fit(model, datamodule=dm, **fit_kwargs)

    best_ckpt = trainer.checkpoint_callback.best_model_path if trainer.checkpoint_callback else None
    if best_ckpt:
        print(f"[train] best checkpoint: {best_ckpt}")
        # weights_only=False because Lightning callbacks serialize numpy scalars
        # and OmegaConf types that torch>=2.6 won't allowlist by default.
        # Safe: we just wrote this checkpoint ourselves.
        trainer.test(model, datamodule=dm, ckpt_path=best_ckpt, weights_only=False)
        if cfg.wandb.enabled and logger:
            log_checkpoint_artifact(trainer, logger.experiment, best_ckpt, name="best")
    else:
        trainer.test(model, datamodule=dm)


if __name__ == "__main__":
    main()
