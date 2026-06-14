"""Prediction heads. Each forward returns a dict of named logits."""
from __future__ import annotations

import torch
import torch.nn as nn


class SingleHead(nn.Module):
    """Flat classifier: one linear layer over the full {plant disease} label space.

    Maps the backbone embedding directly to `num_classes` combined-label logits,
    returned under the key ``"single"``.
    """

    def __init__(self, in_dim: int, num_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, feats: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"single": self.fc(feats)}


class SingleAuxPlantHead(nn.Module):
    """Flat classifier with an auxiliary plant head.

    The main ``"single"`` head predicts the combined {plant disease} label; the
    ``"plant"`` head is an auxiliary plant-only classifier whose loss regularizes
    the shared features (weighted by ``head.aux_loss_weight``). Prediction still
    comes from the ``"single"`` head.
    """

    def __init__(self, in_dim: int, num_classes: int, num_plants: int) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)
        self.plant_fc = nn.Linear(in_dim, num_plants)

    def forward(self, feats: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"single": self.fc(feats), "plant": self.plant_fc(feats)}


class TwoHead(nn.Module):
    """Factorized dual head: parallel plant and disease classifiers.

    Two independent linear heads over the shared backbone embedding produce
    ``"plant"`` and ``"disease"`` logits separately. The combined {plant disease}
    prediction is reassembled downstream by argmaxing over valid (plant, disease)
    pairs (see ``LeafScanLitModule._decode_outputs``), so the factorization is
    internal to the model rather than the label space.
    """

    def __init__(self, in_dim: int, num_plants: int, num_diseases: int) -> None:
        super().__init__()
        self.plant_fc = nn.Linear(in_dim, num_plants)
        self.disease_fc = nn.Linear(in_dim, num_diseases)

    def forward(self, feats: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"plant": self.plant_fc(feats), "disease": self.disease_fc(feats)}


def build_head(cfg_head, in_dim: int, num_single: int, num_plants: int, num_diseases: int) -> nn.Module:
    """Factory mapping ``cfg_head.type`` to a prediction head.

    Args:
        cfg_head: head config; ``cfg_head.type`` selects the variant
            (``"single"``, ``"single_aux_plant"``, or ``"two_head"``).
        in_dim: backbone feature dimension feeding the head.
        num_single: number of combined {plant disease} classes.
        num_plants: number of plant classes.
        num_diseases: number of disease classes.

    Returns:
        The instantiated head module.

    Raises:
        ValueError: if ``cfg_head.type`` is not a known head type.
    """
    t = cfg_head.type
    if t == "single":
        return SingleHead(in_dim, num_single)
    if t == "single_aux_plant":
        return SingleAuxPlantHead(in_dim, num_single, num_plants)
    if t == "two_head":
        return TwoHead(in_dim, num_plants, num_diseases)
    raise ValueError(f"Unknown head type: {t}")
