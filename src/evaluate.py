"""
evaluate.py — test-set evaluation, metrics, and confusion matrices.

Called during Phase 7 ONLY after all training and selection is done.

Usage:
    from src.evaluate import evaluate_all_test_sets
    results = evaluate_all_test_sets(model, cfg, device)
"""

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader

import wandb


# ── Per-split evaluation ──────────────────────────────────────────────────

@torch.no_grad()
def evaluate_split(
    model: torch.nn.Module,
    loader: DataLoader,
    cfg: dict,
    device: torch.device,
    split_name: str,
) -> dict:
    """
    Evaluate model on a single DataLoader.

    Returns a dict with accuracy, per-class precision/recall/F1,
    and raw predictions for confusion matrix generation.
    """
    from sklearn.metrics import classification_report, confusion_matrix

    model.eval()
    amp_enabled = cfg["training"].get("amp", True)
    amp_ctx = autocast() if amp_enabled else nullcontext()

    all_plant_preds, all_plant_true = [], []
    all_disease_preds, all_disease_true = [], []

    for images, plant_labels, disease_labels in loader:
        images = images.to(device, non_blocking=True)
        with amp_ctx:
            plant_logits, disease_logits = model(images)
        all_plant_preds.extend(plant_logits.argmax(1).cpu().numpy())
        all_plant_true.extend(plant_labels.numpy())
        all_disease_preds.extend(disease_logits.argmax(1).cpu().numpy())
        all_disease_true.extend(disease_labels.numpy())

    all_plant_preds = np.array(all_plant_preds)
    all_plant_true = np.array(all_plant_true)
    all_disease_preds = np.array(all_disease_preds)
    all_disease_true = np.array(all_disease_true)

    plant_acc = (all_plant_preds == all_plant_true).mean()
    disease_acc = (all_disease_preds == all_disease_true).mean()

    # Per-class metrics
    plant_report = classification_report(all_plant_true, all_plant_preds, output_dict=True, zero_division=0)
    disease_report = classification_report(all_disease_true, all_disease_preds, output_dict=True, zero_division=0)

    plant_cm = confusion_matrix(all_plant_true, all_plant_preds)
    disease_cm = confusion_matrix(all_disease_true, all_disease_preds)

    return {
        "split": split_name,
        "plant_acc": float(plant_acc),
        "disease_acc": float(disease_acc),
        "combined_acc": float((plant_acc + disease_acc) / 2),
        "plant_report": plant_report,
        "disease_report": disease_report,
        "plant_cm": plant_cm,
        "disease_cm": disease_cm,
        "plant_preds": all_plant_preds,
        "plant_true": all_plant_true,
        "disease_preds": all_disease_preds,
        "disease_true": all_disease_true,
    }


# ── Load PlantDoc (test_wild) ─────────────────────────────────────────────

def _load_plantdoc_loader(cfg: dict, transform_val) -> DataLoader:
    """
    Load PlantDoc (Test-Wild).

    This is ONLY called from evaluate_all_test_sets — never during training.
    """
    from src.dataset import LeafDataset, _load_mapping, _build_samples
    import json

    data_cfg = cfg["data"]
    root = Path(data_cfg["root"])
    mapping = _load_mapping(data_cfg["mapping_file"])

    # PlantDoc splits are in splits.json under "test_wild"
    with open(data_cfg["splits_file"]) as f:
        splits = json.load(f)

    file_list = splits.get("test_wild", [])
    samples = _build_samples(root, file_list, mapping)
    dataset = LeafDataset(samples, transform=transform_val)

    return DataLoader(
        dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"].get("num_workers", 4),
        pin_memory=cfg["data"].get("pin_memory", True),
    )


# ── Full Phase 7 evaluation ───────────────────────────────────────────────

def evaluate_all_test_sets(
    model: torch.nn.Module,
    cfg: dict,
    device: torch.device,
    transform_val=None,
    loaders: dict | None = None,
) -> dict:
    """
    Run 3-tier test evaluation (Phase 7).

    Args:
        model: trained model
        cfg: merged config dict
        device: torch.device
        transform_val: val transform (if loaders is None, used to build loaders)
        loaders: pre-built dict with keys "test_lab", "test_field"
                 (test_wild is always loaded here from splits.json)

    Returns:
        dict: split_name → metrics dict
    """
    from src.augmentations import build_transforms

    if transform_val is None:
        _, transform_val = build_transforms(cfg)

    if loaders is None:
        from src.dataset import build_dataloaders
        loaders = build_dataloaders(cfg, transform_val, transform_val)

    results = {}

    for split_name in ("test_lab", "test_field"):
        loader = loaders.get(split_name)
        if loader is None or len(loader.dataset) == 0:
            print(f"[evaluate] Skipping {split_name}: no data")
            continue
        print(f"[evaluate] Evaluating {split_name} ({len(loader.dataset)} samples)...")
        results[split_name] = evaluate_split(model, loader, cfg, device, split_name)

    # test_wild: PlantDoc — load separately to keep it isolated
    print("[evaluate] Evaluating test_wild (PlantDoc)...")
    try:
        wild_loader = _load_plantdoc_loader(cfg, transform_val)
        results["test_wild"] = evaluate_split(model, wild_loader, cfg, device, "test_wild")
    except (FileNotFoundError, KeyError) as e:
        print(f"[evaluate] Skipping test_wild: {e}")

    _print_summary(results)
    _log_to_wandb(results)

    return results


# ── Reporting helpers ─────────────────────────────────────────────────────

def _print_summary(results: dict):
    print("\n" + "=" * 60)
    print(f"{'Split':<14} {'Plant Acc':>10} {'Disease Acc':>12} {'Combined':>10}")
    print("-" * 60)
    for split, r in results.items():
        print(
            f"{split:<14} {r['plant_acc']:>10.4f} {r['disease_acc']:>12.4f} {r['combined_acc']:>10.4f}"
        )
    print("=" * 60)


def _log_to_wandb(results: dict):
    if not wandb.run:
        return
    for split, r in results.items():
        wandb.summary[f"{split}/plant_acc"] = r["plant_acc"]
        wandb.summary[f"{split}/disease_acc"] = r["disease_acc"]
        wandb.summary[f"{split}/combined_acc"] = r["combined_acc"]


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], title: str, figsize=(12, 10)):
    """Plot a confusion matrix with matplotlib/seaborn."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm,
        annot=len(cm) <= 20,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.tight_layout()
    return fig


def top_k_worst_classes(report: dict, k: int = 5) -> list[dict]:
    """Return k classes with lowest F1 score (excluding avg rows)."""
    rows = [
        {"class": cls, **stats}
        for cls, stats in report.items()
        if cls not in ("accuracy", "macro avg", "weighted avg")
    ]
    rows.sort(key=lambda x: x.get("f1-score", 1.0))
    return rows[:k]
