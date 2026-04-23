"""LightningModule assembling backbone + head + loss + metrics.

Supports the three head types (`single`, `single_aux_plant`, `two_head`) and all
imbalance strategies via the loss registry. For `two_head` the reported
`single`-space prediction is `argmax(plant) * num_diseases + argmax(disease)`
mapped back through `label_schema` — the DataModule exposes a precomputed
(plant, disease) -> single map for this.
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

from src.losses import build_loss
from src.losses.logit_adjustment import LogitAdjustedCE
from src.models.backbone import build_backbone
from src.models.heads import build_head
from src.utils.metrics import (
    balanced_accuracy,
    macro_f1,
    per_class_metrics,
    per_source_macro_f1,
    slice_by_frequency,
    sliced_macro_f1,
)


def _is_wandb_logger(logger) -> bool:
    return logger is not None and logger.__class__.__name__ == "WandbLogger"


class LeafScanLitModule(pl.LightningModule):
    def __init__(self, cfg, label_schema: dict, train_class_counts: np.ndarray) -> None:
        super().__init__()
        # Store cfg as a plain dict in hparams so checkpoints load cleanly under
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

        self.backbone, feat_dim = build_backbone(cfg.model)
        self.head = build_head(cfg.head, feat_dim, self.num_single, self.num_plants, self.num_diseases)
        self.head_type = cfg.head.type

        self.loss_single = build_loss(cfg.imbalance, train_class_counts)
        self.loss_plant = nn.CrossEntropyLoss()
        self.loss_disease = nn.CrossEntropyLoss()

        self._class_slices = slice_by_frequency(train_class_counts)

        # Sorted class names for the single-label space, indexable by class id.
        self._single_names: list[str] = [
            name for name, _ in sorted(label_schema["single"].items(), key=lambda kv: kv[1])
        ]

        # CutMix/MixUp (batch-level, only applied if aug == cutmix)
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

        # For single-space reporting from two_head, build a plant-disease → single map.
        self._combo_to_single = self._build_combo_map()

        # Validation buffers
        self._val_preds: list[torch.Tensor] = []
        self._val_targets: list[torch.Tensor] = []
        self._val_sources: list[str] = []
        self._test_preds: list[torch.Tensor] = []
        self._test_targets: list[torch.Tensor] = []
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
        return self.head(self.backbone(x))

    def _inference_logits(self, logits: torch.Tensor, key: str) -> torch.Tensor:
        """Subtract logit adjustment before argmax for the single-head case."""
        if key == "single" and isinstance(self.loss_single, LogitAdjustedCE):
            return self.loss_single.adjust_for_inference(logits)
        return logits

    def _single_pred_from_outputs(self, out: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.head_type == "two_head":
            p = self._inference_logits(out["plant"], "plant").argmax(-1)
            d = self._inference_logits(out["disease"], "disease").argmax(-1)
            combo = self._combo_to_single.to(p.device)
            return combo[p, d].clamp_min(0)  # -1s (invalid combos) become 0; rare
        return self._inference_logits(out["single"], "single").argmax(-1)

    # ------------------------------------------------------------------
    # Steps
    # ------------------------------------------------------------------
    def training_step(self, batch: dict[str, Any], _: int) -> torch.Tensor:
        x = batch["image"]
        y_single = batch["y_single"]
        y_plant = batch["y_plant"]
        y_disease = batch["y_disease"]

        bs = x.size(0)
        if self._cutmix is not None and self.head_type == "single":
            x, y_single = self._cutmix(x, y_single)  # y_single becomes soft targets
            logits = self(x)["single"]
            loss = F.cross_entropy(logits, y_single)
            self.log("train/loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=bs)
            return loss

        out = self(x)
        if self.head_type == "single":
            loss = self.loss_single(out["single"], y_single)
        elif self.head_type == "single_aux_plant":
            w = float(self.cfg.head.get("aux_loss_weight", 0.1))
            loss = self.loss_single(out["single"], y_single) + w * self.loss_plant(out["plant"], y_plant)
        else:  # two_head
            wp = float(self.cfg.head.get("plant_loss_weight", 0.5))
            wd = float(self.cfg.head.get("disease_loss_weight", 0.5))
            loss = wp * self.loss_plant(out["plant"], y_plant) + wd * self.loss_disease(out["disease"], y_disease)

        self.log("train/loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=bs)
        return loss

    def _eval_step(self, batch, preds_buf, tgts_buf, srcs_buf, prefix: str) -> None:
        x = batch["image"]
        bs = x.size(0)
        out = self(x)
        y_single = batch["y_single"]
        preds = self._single_pred_from_outputs(out)
        preds_buf.append(preds.detach().cpu())
        tgts_buf.append(y_single.detach().cpu())
        srcs_buf.extend(batch["source"])

        # Loss on appropriate head(s) for logging
        if self.head_type == "two_head":
            loss = self.loss_plant(out["plant"], batch["y_plant"]) + self.loss_disease(out["disease"], batch["y_disease"])
        else:
            loss = self.loss_single(out["single"], y_single)
        self.log(f"{prefix}/loss", loss, on_step=False, on_epoch=True, prog_bar=(prefix == "val"), batch_size=bs)

    def validation_step(self, batch, _: int) -> None:
        self._eval_step(batch, self._val_preds, self._val_targets, self._val_sources, "val")

    def test_step(self, batch, _: int) -> None:
        self._eval_step(batch, self._test_preds, self._test_targets, self._test_sources, "test")

    def _epoch_end(self, preds_buf, tgts_buf, srcs_buf, prefix: str) -> None:
        if not preds_buf:
            return
        preds = torch.cat(preds_buf)
        targets = torch.cat(tgts_buf)
        sources = list(srcs_buf)
        n_cls = self.num_single

        self.log(f"{prefix}/macro_f1", macro_f1(preds, targets, n_cls), prog_bar=True)
        self.log(f"{prefix}/balanced_accuracy", balanced_accuracy(preds, targets, n_cls))
        self.log(f"{prefix}/top1_accuracy", float((preds == targets).float().mean()))

        for slice_name, mask in self._class_slices.items():
            self.log(f"{prefix}/macro_f1_{slice_name}", sliced_macro_f1(preds, targets, n_cls, mask))

        for src, f1 in per_source_macro_f1(preds, targets, sources, n_cls).items():
            self.log(f"{prefix}/macro_f1__{src}", f1)

        # Rich tables / plots (wandb only). Per-class table every val + test;
        # confusion diagnostics at test only.
        if _is_wandb_logger(self.logger):
            self._log_per_class_table(preds, targets, sources, prefix)
            if prefix == "test":
                self._log_top_confused_pairs(preds, targets, top_k=30)
                self._log_plant_confusion_matrix(preds, targets)

        preds_buf.clear()
        tgts_buf.clear()
        srcs_buf.clear()

    def _log_per_class_table(
        self, preds: torch.Tensor, targets: torch.Tensor, sources: list[str], prefix: str,
    ) -> None:
        import wandb
        m = per_class_metrics(preds, targets, self.num_single)
        # Build per-(class, source) support so the table shows the per-source breakdown.
        src_arr = np.asarray(sources)
        tgt_arr = targets.cpu().numpy()
        unique_sources = sorted(set(sources))
        per_src_support: dict[str, np.ndarray] = {
            s: np.bincount(tgt_arr[src_arr == s], minlength=self.num_single)
            for s in unique_sources
        }

        cols = ["class_id", "class_name", "support", "f1", "precision", "recall"] + \
               [f"support__{s}" for s in unique_sources]
        rows = []
        for c in range(self.num_single):
            row = [
                c, self._single_names[c],
                int(m["support"][c]),
                float(m["f1"][c]),
                float(m["precision"][c]),
                float(m["recall"][c]),
            ] + [int(per_src_support[s][c]) for s in unique_sources]
            rows.append(row)

        table = wandb.Table(columns=cols, data=rows)
        self.logger.experiment.log(
            {f"{prefix}/per_class_metrics": table, "epoch": int(self.current_epoch)}
        )

    def _log_top_confused_pairs(
        self, preds: torch.Tensor, targets: torch.Tensor, top_k: int = 30,
    ) -> None:
        """Top-K (true_class, pred_class) misclassification pairs by count.

        Far more useful than a 60x60 confusion matrix: directly answers
        "which mistakes is the model making most often?".
        """
        import wandb
        p = preds.cpu().numpy()
        t = targets.cpu().numpy()
        wrong = p != t
        if not wrong.any():
            return

        # Count each (true, pred) pair.
        n = self.num_single
        true_w = t[wrong]
        pred_w = p[wrong]
        flat = true_w.astype(np.int64) * n + pred_w.astype(np.int64)
        codes, counts = np.unique(flat, return_counts=True)
        order = np.argsort(-counts)[:top_k]

        # Per-class support so we can express the mistake as a fraction of true class.
        support = np.bincount(t, minlength=n)

        cols = ["true_class", "pred_class", "count", "frac_of_true_support",
                "true_support", "same_plant"]
        rows = []
        for i in order:
            code = codes[i]
            true_id, pred_id = int(code // n), int(code % n)
            true_name = self._single_names[true_id]
            pred_name = self._single_names[pred_id]
            same_plant = true_name.split(" ", 1)[0] == pred_name.split(" ", 1)[0]
            sup = int(support[true_id])
            rows.append([
                true_name, pred_name, int(counts[i]),
                float(counts[i] / max(sup, 1)),
                sup, bool(same_plant),
            ])

        try:
            self.logger.experiment.log({
                "test/top_confused_pairs": wandb.Table(columns=cols, data=rows),
            })
        except Exception as e:
            print(f"[wandb] top confused pairs log failed: {e}")

    def _log_plant_confusion_matrix(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """Plant-level confusion matrix (~12 plants instead of 60+ classes).

        Reveals whether errors are within-plant (disease confusion) or
        cross-plant (the harder failure mode).
        """
        import wandb
        plant_to_idx = self.label_schema["plant"]
        idx_to_plant = sorted(plant_to_idx, key=lambda k: plant_to_idx[k])

        # Map every single-class id to its plant id.
        single_to_plant = np.zeros(self.num_single, dtype=np.int64)
        for cls_name, cid in self.label_schema["single"].items():
            plant = cls_name.partition(" ")[0]
            single_to_plant[cid] = plant_to_idx.get(plant, 0)

        p_plant = single_to_plant[preds.cpu().numpy()]
        t_plant = single_to_plant[targets.cpu().numpy()]
        try:
            cm = wandb.plot.confusion_matrix(
                y_true=t_plant,
                preds=p_plant,
                class_names=idx_to_plant,
                title="Test confusion matrix (plant-level)",
            )
            self.logger.experiment.log({"test/plant_confusion_matrix": cm})
        except Exception as e:
            print(f"[wandb] plant confusion matrix log failed: {e}")

    def on_fit_start(self) -> None:
        # One-shot: log the label space so the run is self-describing.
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

    def on_validation_epoch_end(self) -> None:
        self._epoch_end(self._val_preds, self._val_targets, self._val_sources, "val")

    def on_test_epoch_end(self) -> None:
        self._epoch_end(self._test_preds, self._test_targets, self._test_sources, "test")

    # ------------------------------------------------------------------
    # Optim
    # ------------------------------------------------------------------
    def configure_optimizers(self):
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
