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
from pytorch_lightning.callbacks import Callback, EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

from src.data.datamodule import LeafScanDataModule
from src.models.lightning_module import LeafScanLitModule
from src.utils.wandb_logging import log_checkpoint_artifact


class EpochSummary(Callback):
    """One-line per-epoch summary to stdout. Replaces the per-step tqdm bar
    so Colab cell output stays short."""

    _KEYS = ("train/loss", "train/acc", "val/acc")

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        m = trainer.callback_metrics
        parts = []
        for k in self._KEYS:
            v = m.get(k)
            if v is not None:
                parts.append(f"{k}={float(v):.4f}")
        if parts:
            print(f"[epoch {trainer.current_epoch:>3}/{trainer.max_epochs - 1}] " + "  ".join(parts))


def _build_callbacks(cfg: DictConfig) -> list[pl.Callback]:
    ckpt_dir = Path(cfg.checkpoint.dirpath) / cfg.experiment_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    monitor = str(cfg.trainer.early_stopping.monitor)
    filename = "best-{epoch:02d}-{" + monitor + ":.4f}"
    return [
        # Best-only checkpoint. Local file lives under cfg.checkpoint.dirpath
        # (defaults to /tmp on Colab so the repo dir stays clean); wandb
        # uploads it whenever val/acc improves via log_model="all".
        ModelCheckpoint(
            dirpath=str(ckpt_dir),
            filename=filename,
            monitor=monitor,
            mode=cfg.trainer.early_stopping.mode,
            save_top_k=int(cfg.checkpoint.save_top_k),
            auto_insert_metric_name=False,
        ),
        EarlyStopping(
            monitor=cfg.trainer.early_stopping.monitor,
            mode=cfg.trainer.early_stopping.mode,
            patience=int(cfg.trainer.early_stopping.patience),
        ),
        LearningRateMonitor(logging_interval="epoch"),
        EpochSummary(),
    ]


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
        enable_progress_bar=False,  # epoch-only output; EpochSummary prints one line per epoch
    )

    ckpt_path = cfg.resume_from if cfg.resume_from else None
    fit_kwargs = {"ckpt_path": ckpt_path} if ckpt_path else {}
    if ckpt_path:
        fit_kwargs["weights_only"] = False
    trainer.fit(model, datamodule=dm, **fit_kwargs)

    best_ckpt = trainer.checkpoint_callback.best_model_path if trainer.checkpoint_callback else None
    if best_ckpt and Path(best_ckpt).exists():
        print(f"[train] best checkpoint: {best_ckpt}")
        # weights_only=False because Lightning callbacks serialize numpy scalars
        # and OmegaConf types that torch>=2.6 won't allowlist by default.
        # Safe: we just wrote this checkpoint ourselves.
        trainer.test(model, datamodule=dm, ckpt_path=best_ckpt, weights_only=False)
        if cfg.wandb.enabled and logger:
            log_checkpoint_artifact(trainer, logger.experiment, best_ckpt, name="best")
    else:
        # Best path is unknown or missing on disk (common after resuming from a
        # checkpoint on a fresh Colab session — the previous session's best
        # file is gone). Test the in-memory weights we ended training with.
        # To test the true best instead, download model-best from wandb and
        # run `python -m src.cli.eval ckpt=<downloaded>`.
        if best_ckpt:
            print(f"[train] best ckpt {best_ckpt} not on disk; testing in-memory "
                  f"weights from epoch {trainer.current_epoch}.")
        trainer.test(model, datamodule=dm)


if __name__ == "__main__":
    main()
