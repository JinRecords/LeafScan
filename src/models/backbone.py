"""timm backbone wrapper exposing pooled features."""
from __future__ import annotations

import timm
import torch.nn as nn


def build_backbone(cfg_model) -> tuple[nn.Module, int]:
    """Returns (feature_extractor, feature_dim).

    `feature_extractor(x)` returns a (B, feature_dim) pooled embedding.
    Optional cfg fields:
        img_size: pass-through to timm for ViTs whose pretraining size differs
                  from the configured data.image_size (e.g. DINOv2 trained at 518).
    """
    extra: dict = {}
    if cfg_model.get("img_size", None) is not None:
        extra["img_size"] = int(cfg_model.img_size)
    model = timm.create_model(
        cfg_model.name,
        pretrained=bool(cfg_model.pretrained),
        num_classes=0,      # drop timm's classifier
        global_pool="avg",  # (B, C) output
        drop_rate=float(cfg_model.get("drop_rate", 0.0)),
        drop_path_rate=float(cfg_model.get("drop_path_rate", 0.0)),
        **extra,
    )
    return model, model.num_features
