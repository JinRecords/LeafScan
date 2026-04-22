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

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits + self.adjustment, target)

    def adjust_for_inference(self, logits: torch.Tensor) -> torch.Tensor:
        """Subtract the train-time adjustment before argmax at eval."""
        return logits - self.adjustment
