"""WeightedRandomSampler helpers for long-tail and cross-domain training."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler


def make_weighted_sampler(
    y_single: np.ndarray,
    num_samples: int | None = None,
    power: float = 1.0,
) -> WeightedRandomSampler:
    """Sample inversely proportional to class frequency.

    Args:
        y_single: per-sample int labels in the `single` space.
        num_samples: number of draws per epoch (default: len(y_single)).
        power: 1.0 == pure inverse frequency; 0.5 is a softer reweighting.
    """
    counts = np.bincount(y_single)
    class_w = 1.0 / np.power(np.maximum(counts, 1), power)
    weights = class_w[y_single]
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=num_samples or len(y_single),
        replacement=True,
    )


def make_source_class_weighted_sampler(
    samples: list[dict],
    source_weights: dict[str, float],
    use_class_balance: bool = False,
    class_balance_power: float = 1.0,
    num_samples: int | None = None,
) -> WeightedRandomSampler:
    """Sample with per-source weights, optionally combined with class balancing.

    Per-sample weight = source_weights[sample.source] * (class_freq_weight if enabled).
    Sources not present in `source_weights` get weight 0 (effectively excluded).

    Args:
        samples: list of dicts from LeafScanDataset.samples; each must have
                 keys "source" (str) and "y_single" (int).
        source_weights: per-source multipliers, e.g. {plantvillage: 1.0, plantdoc_crops: 4.0}.
        use_class_balance: if True, also apply inverse-frequency class weights.
        class_balance_power: 1.0 = pure inverse, 0.5 = softer.
        num_samples: draws per epoch (default: len(samples)).
    """
    sources = np.asarray([s["source"] for s in samples])
    y = np.asarray([s["y_single"] for s in samples], dtype=np.int64)
    src_w = np.asarray(
        [float(source_weights.get(s, 0.0)) for s in sources], dtype=np.float64
    )

    if use_class_balance:
        counts = np.bincount(y)
        cls_w = 1.0 / np.power(np.maximum(counts, 1), class_balance_power)
        weights = src_w * cls_w[y]
    else:
        weights = src_w

    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=num_samples or len(samples),
        replacement=True,
    )
