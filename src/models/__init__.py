"""
Model registry — maps config model.name → class constructor.

Usage:
    from src.models import build_model
    model = build_model(cfg["model"])
"""

from src.models.base_convnext import MultiHeadConvNeXt

_REGISTRY: dict[str, type] = {
    "base_convnext": MultiHeadConvNeXt,
}

# Lazily import experimental models to avoid hard dependencies at import time
def _lazy_import(name: str):
    if name == "cross_attn_convnext":
        from src.models.cross_attn import CrossAttnConvNeXt
        return CrossAttnConvNeXt
    if name == "freq_branch_convnext":
        from src.models.freq_branch import FreqBranchConvNeXt
        return FreqBranchConvNeXt
    if name == "multi_scale_convnext":
        from src.models.multi_scale import MultiScaleConvNeXt
        return MultiScaleConvNeXt
    raise KeyError(f"Unknown model: {name!r}. Available: {list(_REGISTRY) + ['cross_attn_convnext', 'freq_branch_convnext', 'multi_scale_convnext']}")


def build_model(model_cfg: dict):
    """Instantiate a model from a config dict (the model: section of base.yaml)."""
    name = model_cfg["name"]
    cls = _REGISTRY.get(name) or _lazy_import(name)

    kwargs = {
        "backbone": model_cfg.get("backbone", "convnext_tiny.fb_in22k_ft_in1k"),
        "num_plant_classes": model_cfg.get("num_plant_classes", 14),
        "num_disease_classes": model_cfg.get("num_disease_classes", 20),
        "pretrained": model_cfg.get("pretrained", True),
        "drop_path_rate": model_cfg.get("drop_path_rate", 0.1),
    }

    # Pass through architecture-specific sub-configs if present
    for extra_key in ("cross_attn", "freq_branch", "multi_scale"):
        if extra_key in model_cfg:
            kwargs[extra_key] = model_cfg[extra_key]

    return cls(**{k: v for k, v in kwargs.items() if _accepts(cls, k)})


def _accepts(cls, key: str) -> bool:
    import inspect
    sig = inspect.signature(cls.__init__)
    return key in sig.parameters
