"""Logit-adjusted cross-entropy (Menon et al. 2021).

Adds `tau * log(prior)` to logits at train time so gradients mimic a balanced
prior. At inference the adjustment is removed — subtract `tau * log(prior)`
before taking argmax.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LogitAdjustedCE(nn.Module):
    def __init__(self, class_counts: np.ndarray, tau: float = 1.0) -> None:
        super().__init__()
        prior = class_counts / max(class_counts.sum(), 1)
        log_prior = np.log(np.maximum(prior, 1e-12))
        self.register_buffer("adjustment", torch.as_tensor(tau * log_prior, dtype=torch.float32))
        # Classes with zero training samples have an inflated negative
        # adjustment (log(1e-12) ≈ -27.6). adjust_for_inference would otherwise
        # add +27.6 to those dead classes and collapse every prediction onto
        # them. Mask them to -inf at inference so they can never win argmax.
        dead = torch.as_tensor(class_counts == 0, dtype=torch.bool)
        self.register_buffer("dead_mask", dead)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits + self.adjustment, target)

    def adjust_for_inference(self, logits: torch.Tensor) -> torch.Tensor:
        """Subtract the train-time adjustment before argmax at eval."""
        out = logits - self.adjustment
        out = out.masked_fill(self.dead_mask, float("-inf"))
        return out
