"""Loss/imbalance-strategy registry."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.losses.focal import FocalLoss
from src.losses.logit_adjustment import LogitAdjustedCE


def build_loss(cfg_imbalance, class_counts: np.ndarray | None) -> nn.Module:
    name = cfg_imbalance.name
    if name in ("plain_ce", "weighted_sampler"):
        # weighted_sampler rebalances via the DataLoader; loss stays plain CE.
        return nn.CrossEntropyLoss(label_smoothing=float(cfg_imbalance.get("label_smoothing", 0.0)))
    if name == "class_weighted_ce":
        assert class_counts is not None
        power = float(cfg_imbalance.get("power", 0.5))
        w = 1.0 / np.power(np.maximum(class_counts, 1), power)
        w = w * (len(w) / w.sum())
        return nn.CrossEntropyLoss(weight=torch.as_tensor(w, dtype=torch.float32))
    if name == "logit_adjustment":
        assert class_counts is not None
        tau = float(cfg_imbalance.get("tau", 1.0))
        return LogitAdjustedCE(class_counts, tau=tau)
    if name == "focal":
        gamma = float(cfg_imbalance.get("gamma", 2.0))
        return FocalLoss(gamma=gamma, class_counts=class_counts)
    raise ValueError(f"Unknown imbalance strategy: {name}")
