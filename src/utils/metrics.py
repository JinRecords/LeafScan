"""Metric helpers: macro-F1, balanced accuracy, and sliced metrics."""
from __future__ import annotations

import numpy as np
import torch
from torchmetrics.functional.classification import (
    multiclass_f1_score,
    multiclass_precision,
    multiclass_recall,
)


def macro_f1(preds: torch.Tensor, targets: torch.Tensor, num_classes: int) -> float:
    return float(multiclass_f1_score(preds, targets, num_classes=num_classes, average="macro"))


def balanced_accuracy(preds: torch.Tensor, targets: torch.Tensor, num_classes: int) -> float:
    # Per-class recall, then unweighted mean.
    recalls = []
    for c in range(num_classes):
        mask = targets == c
        n = int(mask.sum())
        if n == 0:
            continue
        recalls.append(float((preds[mask] == c).sum()) / n)
    return float(np.mean(recalls)) if recalls else 0.0


def slice_by_frequency(
    class_counts: np.ndarray, head_cutoff: int = 1000, body_cutoff: int = 100
) -> dict[str, np.ndarray]:
    """Returns head/body/tail boolean masks over the class index."""
    head = class_counts >= head_cutoff
    tail = class_counts < body_cutoff
    body = ~(head | tail)
    return {"head": head, "body": body, "tail": tail}


def sliced_macro_f1(
    preds: torch.Tensor, targets: torch.Tensor, num_classes: int,
    class_mask: np.ndarray,
) -> float:
    """Macro-F1 restricted to classes where `class_mask[c]` is True."""
    keep = np.where(class_mask)[0]
    if len(keep) == 0:
        return float("nan")
    keep_set = set(int(c) for c in keep)
    idx = torch.as_tensor([i for i, t in enumerate(targets.tolist()) if t in keep_set])
    if len(idx) == 0:
        return float("nan")
    return macro_f1(preds[idx], targets[idx], num_classes=num_classes)


def per_class_metrics(
    preds: torch.Tensor, targets: torch.Tensor, num_classes: int,
) -> dict[str, np.ndarray]:
    """Per-class F1 / precision / recall / support, all shape (num_classes,)."""
    f1 = multiclass_f1_score(preds, targets, num_classes=num_classes, average="none").cpu().numpy()
    p = multiclass_precision(preds, targets, num_classes=num_classes, average="none").cpu().numpy()
    r = multiclass_recall(preds, targets, num_classes=num_classes, average="none").cpu().numpy()
    support = np.bincount(targets.cpu().numpy(), minlength=num_classes)
    return {"f1": f1, "precision": p, "recall": r, "support": support}


def per_source_macro_f1(
    preds: torch.Tensor, targets: torch.Tensor, sources: list[str], num_classes: int
) -> dict[str, float]:
    out: dict[str, float] = {}
    src_arr = np.asarray(sources)
    for src in sorted(set(sources)):
        mask = src_arr == src
        if not mask.any():
            continue
        idx = torch.as_tensor(np.where(mask)[0].tolist())
        out[src] = macro_f1(preds[idx], targets[idx], num_classes=num_classes)
    return out


def per_source_accuracy(
    preds: torch.Tensor, targets: torch.Tensor, sources: list[str], num_classes: int,
) -> dict[str, dict[str, float]]:
    """Per-source top1 and balanced accuracy, keyed by source name."""
    out: dict[str, dict[str, float]] = {}
    src_arr = np.asarray(sources)
    for src in sorted(set(sources)):
        mask = src_arr == src
        if not mask.any():
            continue
        idx = torch.as_tensor(np.where(mask)[0].tolist())
        p, t = preds[idx], targets[idx]
        out[src] = {
            "top1": float((p == t).float().mean()),
            "balanced": balanced_accuracy(p, t, num_classes),
        }
    return out
