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
    # Some pretrained ViTs (e.g. DINOv2) require keeping their native pool to
    # load weights cleanly — overriding "avg" renames the final norm layer and
    # breaks state_dict loading. Default "avg" works for ConvNeXt/EfficientNet.
    global_pool = str(cfg_model.get("global_pool", "avg"))
    model = timm.create_model(
        cfg_model.name,
        pretrained=bool(cfg_model.pretrained),
        num_classes=0,      # drop timm's classifier
        global_pool=global_pool,
        drop_rate=float(cfg_model.get("drop_rate", 0.0)),
        drop_path_rate=float(cfg_model.get("drop_path_rate", 0.0)),
        **extra,
    )
    return model, model.num_features
