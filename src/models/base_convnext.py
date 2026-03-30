"""
base_convnext.py — dual-head ConvNeXt for joint plant + disease classification.

Architecture:
    ConvNeXt backbone (timm) → global avg pool → [plant_head, disease_head]

Checkpoint format (matches existing weights/plantvillage+doc_v2.pth):
    {
        "model_state": state_dict,
        "epoch": int,
        "val_plant_acc": float,
        "val_disease_acc": float,
    }
"""

import timm
import torch
import torch.nn as nn


class MultiHeadConvNeXt(nn.Module):
    """Dual-head ConvNeXt for joint plant species + disease classification."""

    def __init__(
        self,
        backbone: str = "convnext_tiny.fb_in22k_ft_in1k",
        num_plant_classes: int = 14,
        num_disease_classes: int = 20,
        pretrained: bool = True,
        drop_path_rate: float = 0.1,
    ):
        super().__init__()
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,          # remove classifier
            drop_path_rate=drop_path_rate,
        )
        feat_dim = self.backbone.num_features   # 768 for convnext_tiny

        self.plant_head = nn.Linear(feat_dim, num_plant_classes)
        self.disease_head = nn.Linear(feat_dim, num_disease_classes)

    def forward(self, x: torch.Tensor):
        features = self.backbone(x)             # (B, feat_dim)
        return self.plant_head(features), self.disease_head(features)

    @classmethod
    def from_checkpoint(cls, ckpt_path: str, **kwargs) -> "MultiHeadConvNeXt":
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model = cls(**kwargs)
        model.load_state_dict(ckpt["model_state"])
        return model


# Alias used by the existing demo/train notebooks
PlantDiseaseConvNeXt = MultiHeadConvNeXt
