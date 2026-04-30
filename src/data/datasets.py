"""PyTorch Datasets for LeafScan.

Reads `data/processed/splits.json` and `label_schema.json` produced by the cleaning
pipeline. Each image's source dataset is recovered from its filename prefix
(`<source>__<basename>`), exposing per-source slicing for test-time metrics.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from src.data.cleaning._common import parse_class_dirname, parse_source


class LeafScanDataset(Dataset):
    def __init__(
        self,
        processed_root: str | Path,
        split: str,
        label_schema: dict,
        transform: Callable | None = None,
        head_type: str = "single",
        sources: list[str] | None = None,
        target_sources: list[str] | None = None,
    ) -> None:
        self.root = Path(processed_root)
        self.split = split
        self.transform = transform
        self.head_type = head_type
        source_filter = set(sources) if sources else None
        target_set = set(target_sources) if target_sources else set()

        self.single_idx: dict[str, int] = label_schema["single"]
        self.plant_idx: dict[str, int] = label_schema["plant"]
        self.disease_idx: dict[str, int] = label_schema["disease"]
        self.class_to_pathogen: dict[str, str] = label_schema.get("class_to_pathogen_type", {})
        self.pathogen_idx: dict[str, int] = label_schema["pathogen_type"]

        splits_path = self.root / "splits.json"
        with open(splits_path) as f:
            splits = json.load(f)

        self.samples: list[dict] = []
        for relpath, s in splits.items():
            if s != split:
                continue
            cls = Path(relpath).parts[0]
            if cls not in self.single_idx:
                continue  # class dropped by stage 4 after splits.json was older
            plant, disease = parse_class_dirname(cls)
            source, _ = parse_source(Path(relpath).name)
            if source_filter is not None and source not in source_filter:
                continue
            self.samples.append({
                "path": self.root / relpath,
                "class": cls,
                "plant": plant,
                "disease": disease,
                "source": source,
                "y_single": self.single_idx[cls],
                "y_plant": self.plant_idx.get(plant, -1),
                "y_disease": self.disease_idx.get(disease, -1),
                "y_pathogen": self.pathogen_idx.get(
                    self.class_to_pathogen.get(cls, "unknown"), -1
                ),
                # Domain label for DANN: 0 = source domain, 1 = target domain.
                "domain_label": 1 if source in target_set else 0,
            })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        with Image.open(s["path"]) as im:
            img = im.convert("RGB")

        if self.transform is not None:
            img = self.transform(img)

        out = {
            "image": img,
            "y_single": s["y_single"],
            "y_plant": s["y_plant"],
            "y_disease": s["y_disease"],
            "y_pathogen": s["y_pathogen"],
            "source": s["source"],
            "class": s["class"],
            "domain_label": s["domain_label"],
        }
        return out

    def class_counts_single(self) -> np.ndarray:
        """Histogram over the single-label space at this split's samples."""
        counts = np.zeros(len(self.single_idx), dtype=np.int64)
        for s in self.samples:
            counts[s["y_single"]] += 1
        return counts
