"""Tiny wandb helpers shared between train and eval."""
from __future__ import annotations

from pathlib import Path


def log_checkpoint_artifact(trainer, run, ckpt_path: str | Path, name: str = "best") -> None:
    if run is None:
        return
    try:
        import wandb
        art = wandb.Artifact(name=f"model-{name}", type="model",
                             metadata={"epoch": int(trainer.current_epoch)})
        art.add_file(str(ckpt_path))
        run.log_artifact(art)
    except Exception as e:  # pragma: no cover
        print(f"[wandb] checkpoint log failed: {e}")
