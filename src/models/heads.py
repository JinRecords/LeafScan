"""Prediction heads. Each forward returns a dict of named logits."""
from __future__ import annotations

import torch
import torch.nn as nn


class SingleHead(nn.Module):
    def __init__(self, in_dim: int, num_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, feats: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"single": self.fc(feats)}


class SingleAuxPlantHead(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, num_plants: int) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)
        self.plant_fc = nn.Linear(in_dim, num_plants)

    def forward(self, feats: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"single": self.fc(feats), "plant": self.plant_fc(feats)}


class TwoHead(nn.Module):
    def __init__(self, in_dim: int, num_plants: int, num_diseases: int) -> None:
        super().__init__()
        self.plant_fc = nn.Linear(in_dim, num_plants)
        self.disease_fc = nn.Linear(in_dim, num_diseases)

    def forward(self, feats: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"plant": self.plant_fc(feats), "disease": self.disease_fc(feats)}


def build_head(cfg_head, in_dim: int, num_single: int, num_plants: int, num_diseases: int) -> nn.Module:
    t = cfg_head.type
    if t == "single":
        return SingleHead(in_dim, num_single)
    if t == "single_aux_plant":
        return SingleAuxPlantHead(in_dim, num_single, num_plants)
    if t == "two_head":
        return TwoHead(in_dim, num_plants, num_diseases)
    raise ValueError(f"Unknown head type: {t}")
