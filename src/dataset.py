"""
dataset.py — unified dataset loader for PlantVillage + PlantWild.

Reads a mapping file (data/dataset_mapping.json) that maps each source
class folder to a canonical (plant_id, disease_id) pair, and a splits file
(data/splits.json) that contains fixed train/val/test indices.

Usage:
    from src.dataset import build_dataloaders
    loaders = build_dataloaders(cfg, transform_train, transform_val)
"""

import json
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


class LeafDataset(Dataset):
    """
    Unified leaf image dataset.

    Each item: (image_tensor, plant_label, disease_label)

    Args:
        samples: list of (image_path, plant_id, disease_id)
        transform: torchvision transform applied to PIL image
    """

    def __init__(self, samples: list[tuple[str, int, int]], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, plant_id, disease_id = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, torch.tensor(plant_id, dtype=torch.long), torch.tensor(disease_id, dtype=torch.long)


def _load_mapping(mapping_path: str) -> dict:
    """
    Load dataset_mapping.json.

    Expected format:
    {
        "classes": {
            "<source>/<folder_name>": {"plant_id": int, "disease_id": int}
        },
        "plant_names": ["apple", ...],
        "disease_names": ["healthy", "early_blight", ...]
    }
    """
    with open(mapping_path) as f:
        return json.load(f)


def _load_splits(splits_path: str) -> dict:
    """
    Load splits.json.

    Expected format:
    {
        "train": ["plantvillage/Apple___healthy/image1.jpg", ...],
        "val":   [...],
        "test_lab":   [...],
        "test_field": [...],
        "test_wild":  [...]   // PlantDoc — NEVER used for train/val
    }
    Each entry is a relative path from data.root.
    """
    with open(splits_path) as f:
        return json.load(f)


def _build_samples(
    root: Path,
    file_list: list[str],
    mapping: dict,
) -> list[tuple[str, int, int]]:
    """Resolve relative paths to absolute and attach labels from mapping."""
    class_map = mapping["classes"]
    samples = []
    missing = 0
    for rel_path in file_list:
        p = root / rel_path
        if not p.exists():
            missing += 1
            continue
        # derive source key: first two path components (e.g. "plantvillage/Apple___healthy")
        parts = Path(rel_path).parts
        source_key = f"{parts[0]}/{parts[1]}"
        if source_key not in class_map:
            continue
        entry = class_map[source_key]
        samples.append((str(p), entry["plant_id"], entry["disease_id"]))
    if missing:
        print(f"[dataset] Warning: {missing} files not found on disk (skipped)")
    return samples


def _sqrt_freq_sampler(samples: list[tuple]) -> WeightedRandomSampler:
    """Square-root frequency weighted sampler to mitigate class imbalance."""
    import numpy as np
    disease_ids = [s[2] for s in samples]
    counts = np.bincount(disease_ids)
    weights_per_class = 1.0 / np.sqrt(counts + 1)
    sample_weights = torch.tensor([weights_per_class[d] for _, _, d in samples], dtype=torch.float)
    return WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)


def build_dataloaders(
    cfg: dict,
    transform_train,
    transform_val,
    splits_override: Optional[dict] = None,
) -> dict[str, DataLoader]:
    """
    Build train/val/test_lab/test_field DataLoaders.

    test_wild (PlantDoc) is intentionally excluded — load it manually
    only in src/evaluate.py during Phase 7 final evaluation.

    Args:
        cfg: merged config dict
        transform_train: training transform
        transform_val: val/test transform
        splits_override: pass a splits dict directly (skips splits_file)

    Returns:
        dict with keys "train", "val", "test_lab", "test_field"
    """
    data_cfg = cfg["data"]
    root = Path(data_cfg["root"])
    mapping = _load_mapping(data_cfg["mapping_file"])
    splits = splits_override or _load_splits(data_cfg["splits_file"])

    datasets = {}
    for split_name in ("train", "val", "test_lab", "test_field"):
        file_list = splits.get(split_name, [])
        samples = _build_samples(root, file_list, mapping)
        transform = transform_train if split_name == "train" else transform_val
        datasets[split_name] = LeafDataset(samples, transform=transform)

    sampler_name = cfg["training"].get("sampler", {}).get("name", "default")
    train_sampler = None
    train_shuffle = True
    if sampler_name == "sqrt_freq":
        train_sampler = _sqrt_freq_sampler(datasets["train"].samples)
        train_shuffle = False   # sampler handles ordering

    bs = cfg["training"]["batch_size"]
    nw = data_cfg.get("num_workers", 4)
    pm = data_cfg.get("pin_memory", True)

    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=bs,
            shuffle=train_shuffle,
            sampler=train_sampler,
            num_workers=nw,
            pin_memory=pm,
            drop_last=True,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=bs,
            shuffle=False,
            num_workers=nw,
            pin_memory=pm,
        ),
        "test_lab": DataLoader(
            datasets["test_lab"],
            batch_size=bs,
            shuffle=False,
            num_workers=nw,
            pin_memory=pm,
        ),
        "test_field": DataLoader(
            datasets["test_field"],
            batch_size=bs,
            shuffle=False,
            num_workers=nw,
            pin_memory=pm,
        ),
    }
    return loaders
