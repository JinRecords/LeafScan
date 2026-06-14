"""LightningModule assembling backbone + head + loss + metrics.

Metrics policy:
  train  loss + acc (scalars)
  val    overall acc + per-plant acc (scalars, plotted as graphs in wandb)
  test   two wandb Tables: per-plant (acc/precision/recall/f1) and overall

For `two_head` the single-space prediction is reassembled from
`argmax(plant) ⊗ argmax(disease)` via `_combo_to_single`, so the same metrics
apply to single- and two-head models without per-head special-casing.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from torchmetrics.functional.classification import (
    multiclass_f1_score,
    multiclass_precision,
    multiclass_recall,
)

from src.losses import build_loss
from src.losses.logit_adjustment import LogitAdjustedCE
from src.models.backbone import build_backbone
from src.models.heads import build_head


def _is_wandb_logger(logger) -> bool:
    return logger is not None and logger.__class__.__name__ == "WandbLogger"


class LeafScanLitModule(pl.LightningModule):
    """Lightning module wiring backbone + head + loss + metrics for LeafScan.

    Supports three head types (``single``, ``single_aux_plant``, ``two_head``)
    behind a uniform interface: every head's outputs are decoded to a single
    combined {plant disease} class index (see ``_decode_outputs``), so train/val/
    test metrics are identical across heads. Handles class imbalance via the
    configured ``loss_single`` (optionally logit-adjusted), optional CutMix/MixUp,
    and per-plant / per-source metric slicing logged to Weights & Biases.
    """

    def __init__(self, cfg, label_schema: dict, train_class_counts: np.ndarray) -> None:
        """Build the model from config and label schema.

        Args:
            cfg: resolved config (model/head/imbalance/aug/optimizer/scheduler/
                trainer/data sections).
            label_schema: name→index maps for the ``single``, ``plant`` and
                ``disease`` label spaces (plus optional pathogen metadata).
            train_class_counts: per-single-class training-set counts, used by the
                imbalance-aware loss (e.g. logit adjustment / focal).
        """
        super().__init__()
        # Plain dict in hparams so checkpoints load cleanly under
        # torch>=2.6 `weights_only=True` (DictConfig is not a safe global).
        self.save_hyperparameters(
            {"cfg": OmegaConf.to_container(cfg, resolve=True)},
            ignore=["label_schema", "train_class_counts"],
        )
        self.cfg = cfg
        self.label_schema = label_schema
        self.train_class_counts = train_class_counts

        self.num_single = len(label_schema["single"])
        self.num_plants = len(label_schema["plant"])
        self.num_diseases = len(label_schema["disease"])

        self.backbone, feat_dim = build_backbone(cfg.model)     # ConvNeXt-V2 backbone
        self.head = build_head(cfg.head, feat_dim, self.num_single, self.num_plants, self.num_diseases) # dual head
        self.head_type = cfg.head.type

        self.loss_single = build_loss(cfg.imbalance, train_class_counts)
        self.loss_plant = nn.CrossEntropyLoss()
        self.loss_disease = nn.CrossEntropyLoss()

        self._single_names: list[str] = [
            name for name, _ in sorted(label_schema["single"].items(), key=lambda kv: kv[1])
        ]
        self._plant_names_by_idx: dict[int, str] = {
            idx: name for name, idx in label_schema["plant"].items()
        }

        self._cutmix = None
        if cfg.aug.name == "cutmix":
            try:
                from torchvision.transforms.v2 import CutMix, MixUp, RandomChoice
                self._cutmix = RandomChoice([
                    CutMix(num_classes=self.num_single),
                    MixUp(num_classes=self.num_single),
                ])
            except Exception as e:
                print(f"[cutmix] disabled: {e}")

        self._combo_to_single = self._build_combo_map()

        # Sources to additionally slice eval metrics on (e.g. ["plantvillage"]
        # for cross-paper comparison). Pulled from data.source_metrics; empty
        # list disables source slicing entirely.
        self._source_metrics: list[str] = list(cfg.data.get("source_metrics", []) or [])

        # Eval buffers. For two_head, _test_preds_masked holds the alternate
        # decoder's predictions so we can log a side-by-side comparison table.
        self._val_preds: list[torch.Tensor] = []
        self._val_targets: list[torch.Tensor] = []
        self._val_plants: list[torch.Tensor] = []
        self._val_sources: list[str] = []
        self._test_preds: list[torch.Tensor] = []
        self._test_preds_masked: list[torch.Tensor] = []
        self._test_targets: list[torch.Tensor] = []
        self._test_plants: list[torch.Tensor] = []
        self._test_sources: list[str] = []

    def _build_combo_map(self) -> torch.Tensor:
        """Map (plant_idx, disease_idx) -> single_idx; -1 if combo is invalid."""
        single = self.label_schema["single"]
        plant = self.label_schema["plant"]
        disease = self.label_schema["disease"]
        m = torch.full((self.num_plants, self.num_diseases), -1, dtype=torch.long)
        for cls_name, idx in single.items():
            p, _, d = cls_name.partition(" ")
            if p in plant and d in disease:
                m[plant[p], disease[d]] = idx
        return m

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run backbone then head, returning the head's dict of named logits."""
        return self.head(self.backbone(x))

    def _inference_logits(self, logits: torch.Tensor, key: str) -> torch.Tensor:
        """Apply inference-time logit adjustment to the ``single`` head if used.

        When ``loss_single`` is ``LogitAdjustedCE``, the per-class adjustment is
        removed before argmax so predictions are decorrelated from the train
        prior; all other heads/keys pass through unchanged.
        """
        if key == "single" and isinstance(self.loss_single, LogitAdjustedCE):
            return self.loss_single.adjust_for_inference(logits)
        return logits

    def _decode_outputs(self, out: dict[str, torch.Tensor], mode: str = "joint") -> torch.Tensor:
        """Decode head outputs to single-space class indices.

        For two_head:
          - "joint"  argmaxes over valid (plant, disease) pairs using
                     `logit_plant[p] + logit_disease[d]`. Default everywhere
                     (train acc, val acc, test/acc, early stopping).
          - "masked" picks plant first via argmax, then argmaxes the disease
                     head restricted to that plant's valid diseases.
        Both decoders are guaranteed to return a valid class index. For
        single-head and single_aux_plant, `mode` is ignored.
        """
        if self.head_type == "two_head":
            p_logits = self._inference_logits(out["plant"], "plant")
            d_logits = self._inference_logits(out["disease"], "disease")
            combo = self._combo_to_single.to(p_logits.device)
            if mode == "joint":
                joint = p_logits.unsqueeze(2) + d_logits.unsqueeze(1)  # (B, P, D)
                joint = joint.masked_fill(combo < 0, float("-inf"))
                flat_idx = joint.flatten(1).argmax(-1)
                num_d = d_logits.size(-1)
                p = flat_idx // num_d
                d = flat_idx % num_d
                return combo[p, d]
            if mode == "masked":
                p = p_logits.argmax(-1)
                valid = combo[p] >= 0  # (B, D)
                d = d_logits.masked_fill(~valid, float("-inf")).argmax(-1)
                return combo[p, d]
            raise ValueError(f"Unknown decode mode: {mode}")
        return self._inference_logits(out["single"], "single").argmax(-1)

    def _single_pred_from_outputs(self, out: dict[str, torch.Tensor]) -> torch.Tensor:
        """Default single-space prediction (joint argmax for two_head)."""
        return self._decode_outputs(out, mode="joint")

    # ------------------------------------------------------------------    # Steps
    # ------------------------------------------------------------------
    def training_step(self, batch: dict[str, Any], _: int) -> torch.Tensor:
        """One training step: forward pass, head-specific loss, and logging.

        Loss depends on ``head_type``:
          - ``single``           cross-entropy on the combined head.
          - ``single_aux_plant`` combined CE plus ``aux_loss_weight`` times the
                                 auxiliary plant CE.
          - ``two_head``         weighted sum of plant and disease CE
                                 (``plant_loss_weight``/``disease_loss_weight``).

        When CutMix/MixUp is active (single head only) the batch is mixed and
        trained against soft targets; logit adjustment, if used, is folded into
        the logits before cross-entropy. In that path train accuracy is skipped
        (undefined under soft labels), otherwise per-epoch ``train/loss`` and
        ``train/acc`` are logged. Returns the scalar loss for the optimizer.
        """
        x = batch["image"]
        y_single = batch["y_single"]
        y_plant = batch["y_plant"]
        y_disease = batch["y_disease"]
        bs = x.size(0)

        if self._cutmix is not None and self.head_type == "single":
            x_aug, y_aug = self._cutmix(x, y_single)  # y_aug is soft targets
            logits = self(x_aug)["single"]
            if isinstance(self.loss_single, LogitAdjustedCE):
                logits = logits + self.loss_single.adjustment
            loss = F.cross_entropy(logits, y_aug)
            self.log("train/loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=bs)
            return loss  # acc undefined with soft labels

        out = self.head(self.backbone(x))
        if self.head_type == "single":
            loss = self.loss_single(out["single"], y_single)
        elif self.head_type == "single_aux_plant":
            w = float(self.cfg.head.get("aux_loss_weight", 0.1))
            loss = self.loss_single(out["single"], y_single) + w * self.loss_plant(out["plant"], y_plant)
        else:  # two_head
            wp = float(self.cfg.head.get("plant_loss_weight", 0.5))
            wd = float(self.cfg.head.get("disease_loss_weight", 0.5))
            loss = wp * self.loss_plant(out["plant"], y_plant) + wd * self.loss_disease(out["disease"], y_disease)

        with torch.no_grad():
            preds = self._single_pred_from_outputs(out)
            acc = float((preds == y_single).float().mean())

        self.log("train/loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=bs)
        self.log("train/acc", acc, prog_bar=True, on_step=False, on_epoch=True, batch_size=bs)
        return loss

    def _eval_step(self, batch, preds_buf, tgts_buf, plants_buf, sources_buf) -> dict[str, torch.Tensor]:
        """Shared val/test step: predict and append to the given CPU buffers.

        Decodes the joint prediction, stashes preds/targets/plants/sources for
        aggregation at epoch end, and returns the raw head outputs so callers
        (e.g. ``test_step``) can compute alternate decodings.
        """
        out = self(batch["image"])
        preds = self._decode_outputs(out, mode="joint")
        preds_buf.append(preds.detach().cpu())
        tgts_buf.append(batch["y_single"].detach().cpu())
        plants_buf.append(batch["y_plant"].detach().cpu())
        sources_buf.extend(batch["source"])
        return out

    def validation_step(self, batch, _: int) -> None:
        """Buffer joint-decoded predictions for the validation epoch-end reduce."""
        self._eval_step(batch, self._val_preds, self._val_targets, self._val_plants, self._val_sources)

    def test_step(self, batch, _: int) -> None:
        """Buffer test predictions; for two_head also buffer the masked decoding.

        The masked decoder's predictions are kept separately so epoch-end can
        report a side-by-side joint-vs-masked comparison on the same checkpoint.
        """
        out = self._eval_step(batch, self._test_preds, self._test_targets, self._test_plants, self._test_sources)
        # Two-head: also compute the masked decoder's prediction so we can
        # report a side-by-side comparison at epoch end.
        if self.head_type == "two_head":
            preds_masked = self._decode_outputs(out, mode="masked")
            self._test_preds_masked.append(preds_masked.detach().cpu())

    # ------------------------------------------------------------------
    # Epoch ends
    # ------------------------------------------------------------------
    def on_validation_epoch_end(self) -> None:
        """Reduce buffered val predictions to overall, per-plant and per-source acc.

        Logs ``val/acc`` (used for checkpointing/early stopping) plus one scalar
        per plant and per configured source, then clears the buffers.
        """
        if not self._val_preds:
            return
        preds = torch.cat(self._val_preds)
        targets = torch.cat(self._val_targets)
        plants = torch.cat(self._val_plants)
        sources = self._val_sources

        acc = float((preds == targets).float().mean())
        self.log("val/acc", acc, prog_bar=True)

        # Per-plant val acc as separate scalars — wandb auto-groups them in the workspace
        for plant_idx in sorted(set(plants.tolist())):
            mask = plants == plant_idx
            if not mask.any():
                continue
            plant_acc = float((preds[mask] == targets[mask]).float().mean())
            plant_name = self._plant_names_by_idx.get(int(plant_idx), f"plant_{plant_idx}")
            self.log(f"val/acc__{plant_name}", plant_acc)

        # Per-source val acc for the configured source_metrics (e.g. plantvillage)
        for src in self._source_metrics:
            idx = [i for i, s in enumerate(sources) if s == src]
            if not idx:
                continue
            idx_t = torch.as_tensor(idx)
            src_acc = float((preds[idx_t] == targets[idx_t]).float().mean())
            self.log(f"val/acc__{src}", src_acc)

        self._val_preds.clear()
        self._val_targets.clear()
        self._val_plants.clear()
        self._val_sources.clear()

    def on_test_epoch_end(self) -> None:
        """Reduce buffered test predictions and log metric tables to wandb.

        Logs ``test/acc`` and (when a wandb logger is present) per-plant, overall
        and optional per-source metric tables. For two_head, repeats the tables
        for the masked decoder (``*_masked``) to A/B both decoding strategies,
        then clears all buffers.
        """
        if not self._test_preds:
            return
        preds = torch.cat(self._test_preds)
        targets = torch.cat(self._test_targets)
        plants = torch.cat(self._test_plants)
        sources = list(self._test_sources)

        acc = float((preds == targets).float().mean())
        self.log("test/acc", acc, prog_bar=True)

        if _is_wandb_logger(self.logger):
            self._log_per_plant_test_table(preds, targets, plants)
            self._log_overall_test_table(preds, targets)
            if self._source_metrics:
                self._log_per_source_test_table(preds, targets, sources)

        # Two-head: log a side-by-side comparison from the masked decoder so
        # we can A/B the two strategies on the same checkpoint.
        if self.head_type == "two_head" and self._test_preds_masked:
            preds_masked = torch.cat(self._test_preds_masked)
            acc_masked = float((preds_masked == targets).float().mean())
            self.log("test/acc_masked", acc_masked)
            if _is_wandb_logger(self.logger):
                self._log_per_plant_test_table(
                    preds_masked, targets, plants,
                    wandb_key="test/per_plant_metrics_masked",
                )
                self._log_overall_test_table(
                    preds_masked, targets,
                    wandb_key="test/overall_metrics_masked",
                )
                if self._source_metrics:
                    self._log_per_source_test_table(
                        preds_masked, targets, sources,
                        wandb_key="test/per_source_metrics_masked",
                    )

        self._test_preds.clear()
        self._test_preds_masked.clear()
        self._test_targets.clear()
        self._test_plants.clear()
        self._test_sources.clear()

    def _macro_prf(self, preds: torch.Tensor, targets: torch.Tensor) -> tuple[float, float, float]:
        """Macro-averaged (precision, recall, f1) over the single label space."""
        n = self.num_single
        prec = float(multiclass_precision(preds, targets, num_classes=n, average="macro"))
        rec = float(multiclass_recall(preds, targets, num_classes=n, average="macro"))
        f1 = float(multiclass_f1_score(preds, targets, num_classes=n, average="macro"))
        return prec, rec, f1

    def _log_per_plant_test_table(self, preds, targets, plants,
                                   wandb_key: str = "test/per_plant_metrics") -> None:
        """Log a wandb table of per-plant accuracy/precision/recall/f1 + n_samples."""
        import wandb
        rows = []
        for plant_idx in sorted(set(plants.tolist())):
            mask = plants == plant_idx
            p, t = preds[mask], targets[mask]
            if len(p) == 0:
                continue
            acc = float((p == t).float().mean())
            prec, rec, f1 = self._macro_prf(p, t)
            plant_name = self._plant_names_by_idx.get(int(plant_idx), f"plant_{plant_idx}")
            rows.append([plant_name, int(len(p)), acc, prec, rec, f1])

        cols = ["plant", "n_samples", "accuracy", "precision", "recall", "f1"]
        try:
            self.logger.experiment.log({wandb_key: wandb.Table(columns=cols, data=rows)})
        except Exception as e:
            print(f"[wandb] {wandb_key} log failed: {e}")

    def _log_overall_test_table(self, preds, targets,
                                 wandb_key: str = "test/overall_metrics") -> None:
        """Log a single-row wandb table of overall accuracy/precision/recall/f1."""
        import wandb
        acc = float((preds == targets).float().mean())
        prec, rec, f1 = self._macro_prf(preds, targets)
        cols = ["accuracy", "precision", "recall", "f1"]
        try:
            self.logger.experiment.log({
                wandb_key: wandb.Table(columns=cols, data=[[acc, prec, rec, f1]]),
            })
        except Exception as e:
            print(f"[wandb] {wandb_key} log failed: {e}")

    def _log_per_source_test_table(self, preds, targets, sources,
                                    wandb_key: str = "test/per_source_metrics") -> None:
        """Log a wandb table of metrics sliced by dataset source (``source_metrics``)."""
        import wandb
        rows = []
        for src in self._source_metrics:
            idx = [i for i, s in enumerate(sources) if s == src]
            if not idx:
                continue
            idx_t = torch.as_tensor(idx)
            p, t = preds[idx_t], targets[idx_t]
            acc = float((p == t).float().mean())
            prec, rec, f1 = self._macro_prf(p, t)
            rows.append([src, len(idx), acc, prec, rec, f1])

        cols = ["source", "n_samples", "accuracy", "precision", "recall", "f1"]
        try:
            self.logger.experiment.log({wandb_key: wandb.Table(columns=cols, data=rows)})
        except Exception as e:
            print(f"[wandb] {wandb_key} log failed: {e}")

    def on_fit_start(self) -> None:
        """Log the label schema (table + JSON artifact) to wandb at fit start."""
        if not _is_wandb_logger(self.logger):
            return
        import wandb
        cols = ["class_id", "class_name", "plant", "disease", "pathogen_type"]
        c2p = self.label_schema.get("class_to_pathogen_type", {})
        rows = []
        for name, idx in sorted(self.label_schema["single"].items(), key=lambda kv: kv[1]):
            plant, _, disease = name.partition(" ")
            rows.append([idx, name, plant, disease, c2p.get(name, "unknown")])
        try:
            self.logger.experiment.log({"label_schema": wandb.Table(columns=cols, data=rows)})
            schema_path = Path(self.cfg.data.processed_root) / "label_schema.json"
            if schema_path.exists():
                art = wandb.Artifact(name="label_schema", type="dataset")
                art.add_file(str(schema_path))
                self.logger.experiment.log_artifact(art)
        except Exception as e:
            print(f"[wandb] label schema log failed: {e}")

    # ------------------------------------------------------------------
    # Optim
    # ------------------------------------------------------------------
    def configure_optimizers(self):
        """Build the optimizer (AdamW/SGD) and optional warmup+cosine LR schedule.

        Optimizes only parameters with ``requires_grad``. With ``scheduler.cosine``,
        wraps a per-epoch LambdaLR that linearly warms up for ``warmup_epochs``
        then cosine-decays to zero over the remaining epochs.
        """
        opt_cfg = self.cfg.optimizer
        sch_cfg = self.cfg.scheduler
        params = [p for p in self.parameters() if p.requires_grad]

        if opt_cfg.name == "adamw":
            opt = torch.optim.AdamW(params, lr=float(opt_cfg.lr), weight_decay=float(opt_cfg.weight_decay))
        elif opt_cfg.name == "sgd":
            opt = torch.optim.SGD(params, lr=float(opt_cfg.lr), momentum=0.9,
                                  weight_decay=float(opt_cfg.weight_decay), nesterov=True)
        else:
            raise ValueError(f"Unknown optimizer: {opt_cfg.name}")

        if sch_cfg.name == "cosine":
            max_epochs = int(self.cfg.trainer.max_epochs)
            warmup = int(sch_cfg.get("warmup_epochs", 0))

            def lr_lambda(ep: int) -> float:
                if ep < warmup:
                    return (ep + 1) / max(1, warmup)
                t = (ep - warmup) / max(1, max_epochs - warmup)
                return 0.5 * (1 + np.cos(np.pi * min(max(t, 0.0), 1.0)))

            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
            return [opt], [{"scheduler": sched, "interval": "epoch"}]
        return opt
