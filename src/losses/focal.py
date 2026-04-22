"""Focal loss (Lin et al.), optionally with class-frequency alpha weighting."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, class_counts: np.ndarray | None = None) -> None:
        super().__init__()
        self.gamma = gamma
        if class_counts is not None:
            alpha = 1.0 / np.sqrt(np.maximum(class_counts, 1))
            alpha = alpha * (len(alpha) / alpha.sum())
            self.register_buffer("alpha", torch.as_tensor(alpha, dtype=torch.float32))
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits, dim=-1)
        p = logp.exp()
        logp_t = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
        p_t = p.gather(-1, target.unsqueeze(-1)).squeeze(-1)
        loss = -((1 - p_t) ** self.gamma) * logp_t
        if self.alpha is not None:
            loss = loss * self.alpha[target]
        return loss.mean()
