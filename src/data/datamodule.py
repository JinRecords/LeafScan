"""LightningDataModule wiring dataset + transforms + (optional) weighted sampler."""
from __future__ import annotations

import json
from pathlib import Path

import pytorch_lightning as pl
from torch.utils.data import DataLoader

from src.data.datasets import LeafScanDataset
from src.data.sampling import make_source_class_weighted_sampler, make_weighted_sampler
from src.data.transforms import build_transforms


class LeafScanDataModule(pl.LightningDataModule):
    def __init__(self, cfg) -> None:
        super().__init__()
        self.cfg = cfg
        self.processed_root = Path(cfg.data.processed_root)
        self.batch_size = int(cfg.data.batch_size)
        self.num_workers = int(cfg.data.num_workers)
        self.image_size = int(cfg.data.image_size)
        self.aug_name = cfg.aug.name
        self.imbalance_name = cfg.imbalance.name
        self.head_type = cfg.head.type
        sources = cfg.data.get("sources", None)
        self.sources = list(sources) if sources else None
        target_sources = cfg.data.get("target_sources", None)
        self.target_sources = list(target_sources) if target_sources else None

        with open(self.processed_root / "label_schema.json") as f:
            self.label_schema = json.load(f)

        self.num_single_classes = len(self.label_schema["single"])
        self.num_plants = len(self.label_schema["plant"])
        self.num_diseases = len(self.label_schema["disease"])

    def setup(self, stage: str | None = None) -> None:
        train_tf, eval_tf = build_transforms(self.aug_name, self.image_size)
        self.train_ds = LeafScanDataset(
            self.processed_root, "train", self.label_schema, train_tf, self.head_type,
            sources=self.sources, target_sources=self.target_sources,
        )
        self.val_ds = LeafScanDataset(
            self.processed_root, "val", self.label_schema, eval_tf, self.head_type,
            sources=self.sources, target_sources=self.target_sources,
        )
        self.test_ds = LeafScanDataset(
            self.processed_root, "test", self.label_schema, eval_tf, self.head_type,
            sources=self.sources, target_sources=self.target_sources,
        )

    def train_dataloader(self) -> DataLoader:
        sampler = None
        shuffle = True
        src_weights = self.cfg.data.get("source_weights", None)
        if src_weights:
            sampler = make_source_class_weighted_sampler(
                self.train_ds.samples,
                source_weights=dict(src_weights),
                use_class_balance=(self.imbalance_name == "weighted_sampler"),
            )
            shuffle = False
        elif self.imbalance_name == "weighted_sampler":
            y = [s["y_single"] for s in self.train_ds.samples]
            import numpy as np
            sampler = make_weighted_sampler(np.asarray(y), power=1.0)
            shuffle = False
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            drop_last=True,
        )

    def _eval_loader(self, ds) -> DataLoader:
        return DataLoader(
            ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader:
        return self._eval_loader(self.val_ds)

    def test_dataloader(self) -> DataLoader:
        return self._eval_loader(self.test_ds)
