"""WeightedRandomSampler helper for long-tail class balancing."""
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
