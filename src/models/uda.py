"""Unsupervised Domain Adaptation building blocks (DANN-style)."""
from __future__ import annotations

import torch
import torch.nn as nn


class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_: float) -> torch.Tensor:
        ctx.lambda_ = float(lambda_)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambda_ * grad_output, None


def grad_reverse(x: torch.Tensor, lambda_: float = 1.0) -> torch.Tensor:
    """Identity in forward, multiplies gradient by -lambda in backward."""
    return _GradReverseFn.apply(x, lambda_)


class DomainDiscriminator(nn.Module):
    """MLP that scores features as source (0) vs target (1).

    Matches the paper's DANN discriminator: 1 hidden ReLU layer of 256 by default.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 256, num_domains: int = 2,
                 dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_domains),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_uda(cfg_uda, feat_dim: int) -> nn.Module | None:
    """Returns the domain discriminator if UDA is enabled, else None."""
    name = cfg_uda.get("name", "none")
    if name == "none":
        return None
    if name == "dann":
        return DomainDiscriminator(
            in_dim=feat_dim,
            hidden_dim=int(cfg_uda.get("hidden_dim", 256)),
            num_domains=2,
            dropout=float(cfg_uda.get("dropout", 0.1)),
        )
    raise ValueError(f"Unknown UDA method: {name}")
