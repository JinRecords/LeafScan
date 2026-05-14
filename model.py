"""
LeafScan AI Model — model.py
============================

Standalone inference module for the LeafScan FastAPI container.

Architecture: ConvNeXtV2 backbone + two linear heads (plant + disease).
This must match the training-time graph in `src/models/` so the
Lightning checkpoint's state_dict loads cleanly:

    backbone.*              (timm convnextv2 weights)
    head.plant_fc.weight    head.plant_fc.bias
    head.disease_fc.weight  head.disease_fc.bias

Inputs the container expects at runtime:
    MODEL_WEIGHTS_PATH    Lightning .ckpt produced by LeafScanLitModule
    LABEL_SCHEMA_PATH     label_schema.json with {"plant": {...}, "disease": {...}}

Both files are baked into the image at build time via gsutil (see Dockerfile).
If either is missing the container falls back to simulated inference so
local dev without weights still boots.

Output (identical to demo.ipynb / previous app.py):
    {
        "plant":   {"label": str, "confidence": float, "top_k": [...]},
        "disease": {"label": str, "confidence": float, "top_k": [...]}
    }
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
from typing import Dict, List

import httpx

logger = logging.getLogger(__name__)

# ── Environment Configuration ─────────────────────────────────────────────────
MODEL_WEIGHTS_PATH = os.environ.get("MODEL_WEIGHTS_PATH", "/app/weights/model.ckpt")
LABEL_SCHEMA_PATH  = os.environ.get("LABEL_SCHEMA_PATH",  "/app/weights/label_schema.json")

# Fallback backbone if hyper_parameters are missing from the ckpt.
DEFAULT_BACKBONE = "convnextv2_base.fcmae_ft_in22k_in1k"

# ── Image Preprocessing (must match training eval transform) ──────────────────
_transform = None


def _get_transform():
    """Standard ImageNet-style eval transform — matches `eval_tf` from training."""
    global _transform
    if _transform is None:
        from torchvision import transforms
        _transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
    return _transform


# ── Model Architecture ────────────────────────────────────────────────────────
def build_backbone(backbone_name: str, drop_rate: float = 0.0, drop_path_rate: float = 0.0):
    """Wraps timm.create_model with num_classes=0 to expose pooled features."""
    import timm
    model = timm.create_model(
        backbone_name,
        pretrained=False,          # weights come from the ckpt, not the timm hub
        num_classes=0,
        global_pool="avg",
        drop_rate=drop_rate,
        drop_path_rate=drop_path_rate,
    )
    return model, model.num_features


def build_two_head(in_dim: int, num_plants: int, num_diseases: int):
    """Two-head module — attribute names match `src/models/heads.py:TwoHead`."""
    import torch.nn as nn

    class TwoHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.plant_fc   = nn.Linear(in_dim, num_plants)
            self.disease_fc = nn.Linear(in_dim, num_diseases)

        def forward(self, feats):
            return self.plant_fc(feats), self.disease_fc(feats)

    return TwoHead()


def build_model(backbone_name: str, num_plants: int, num_diseases: int,
                drop_rate: float = 0.0, drop_path_rate: float = 0.0):
    """Assembles `LeafScanLitModule`-compatible inference graph.

    Submodule names (`backbone`, `head`) and head attribute names
    (`plant_fc`, `disease_fc`) are chosen to match the Lightning state_dict
    so we can load it without any key remapping.
    """
    import torch.nn as nn

    backbone, feat_dim = build_backbone(backbone_name, drop_rate, drop_path_rate)
    head = build_two_head(feat_dim, num_plants, num_diseases)

    class LeafScanInference(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.head     = head

        def forward(self, x):
            return self.head(self.backbone(x))

    return LeafScanInference()


# ── Checkpoint Helpers ────────────────────────────────────────────────────────
def _strip_lightning_prefix(state_dict: dict) -> dict:
    """Lightning saves params under the LitModule's own attribute names
    (`backbone.*`, `head.*`) which is already what our inference module
    expects. Any unexpected leading prefix is stripped just in case."""
    keys = list(state_dict.keys())
    if keys and not any(k.startswith(("backbone.", "head.")) for k in keys):
        # Strip a single common prefix (e.g. "model.") if present.
        prefix = keys[0].split(".")[0] + "."
        if all(k.startswith(prefix) for k in keys):
            return {k[len(prefix):]: v for k, v in state_dict.items()}
    return state_dict


def _read_backbone_cfg(ckpt: dict) -> dict:
    """Pulls backbone name + dropout from Lightning's hyper_parameters.

    LeafScanLitModule saves cfg as a plain dict (OmegaConf.to_container), so
    `ckpt['hyper_parameters']['cfg']['model']` is a regular dict here.
    Falls back to DEFAULT_BACKBONE if the structure is missing.
    """
    try:
        m = ckpt["hyper_parameters"]["cfg"]["model"]
        return {
            "name":           m.get("name", DEFAULT_BACKBONE),
            "drop_rate":      float(m.get("drop_rate", 0.0)),
            "drop_path_rate": float(m.get("drop_path_rate", 0.0)),
        }
    except (KeyError, TypeError):
        logger.warning(f"No model cfg in ckpt hyper_parameters — using {DEFAULT_BACKBONE}")
        return {"name": DEFAULT_BACKBONE, "drop_rate": 0.0, "drop_path_rate": 0.0}


def _load_label_schema(path: str) -> dict:
    """Loads label_schema.json and returns plant/disease idx-to-name maps."""
    with open(path) as f:
        schema = json.load(f)
    plant_to_idx   = schema["plant"]
    disease_to_idx = schema["disease"]
    return {
        "plant_to_idx":   plant_to_idx,
        "disease_to_idx": disease_to_idx,
        "idx_to_plant":   {v: k for k, v in plant_to_idx.items()},
        "idx_to_disease": {v: k for k, v in disease_to_idx.items()},
    }


# ── LeafModel Class ───────────────────────────────────────────────────────────
class LeafModel:
    """Singleton inference wrapper. Loaded once at container startup."""

    def __init__(self):
        self.is_ready       = False
        self.model          = None
        self.device         = None
        self.idx_to_plant   = {}
        self.idx_to_disease = {}
        self._load()

    def _load(self):
        if not os.path.exists(MODEL_WEIGHTS_PATH):
            logger.warning(
                f"Weights not found at '{MODEL_WEIGHTS_PATH}'. "
                "Running with SIMULATED inference."
            )
            return
        if not os.path.exists(LABEL_SCHEMA_PATH):
            logger.warning(
                f"Label schema not found at '{LABEL_SCHEMA_PATH}'. "
                "Running with SIMULATED inference."
            )
            return

        try:
            import torch

            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            logger.info(f"Loading model on {self.device} ...")

            labels = _load_label_schema(LABEL_SCHEMA_PATH)
            self.idx_to_plant   = labels["idx_to_plant"]
            self.idx_to_disease = labels["idx_to_disease"]

            # weights_only=False because Lightning ckpts include the cfg dict.
            ckpt = torch.load(MODEL_WEIGHTS_PATH, map_location=self.device, weights_only=False)
            state_dict = _strip_lightning_prefix(ckpt["state_dict"])

            # Cross-check class counts: ckpt head shape must equal schema length,
            # otherwise the schema doesn't belong to this checkpoint.
            ckpt_plants   = state_dict["head.plant_fc.weight"].shape[0]
            ckpt_diseases = state_dict["head.disease_fc.weight"].shape[0]
            if ckpt_plants != len(labels["plant_to_idx"]):
                raise RuntimeError(
                    f"Plant count mismatch: ckpt={ckpt_plants}, schema={len(labels['plant_to_idx'])}"
                )
            if ckpt_diseases != len(labels["disease_to_idx"]):
                raise RuntimeError(
                    f"Disease count mismatch: ckpt={ckpt_diseases}, schema={len(labels['disease_to_idx'])}"
                )

            bb_cfg = _read_backbone_cfg(ckpt)
            self.model = build_model(
                backbone_name=bb_cfg["name"],
                num_plants=ckpt_plants,
                num_diseases=ckpt_diseases,
                drop_rate=bb_cfg["drop_rate"],
                drop_path_rate=bb_cfg["drop_path_rate"],
            )
            self.model.load_state_dict(state_dict, strict=True)
            self.model.to(self.device).eval()

            logger.info(
                f"Model ready | backbone={bb_cfg['name']} | "
                f"plants={ckpt_plants} | diseases={ckpt_diseases} | "
                f"epoch={ckpt.get('epoch', '?')} | device={self.device}"
            )
            self.is_ready = True

        except Exception as e:
            logger.error(f"Failed to load model: {e}", exc_info=True)
            self.is_ready = False

    # ── Inference ─────────────────────────────────────────────────────────────
    def _top_k_list(self, probs, idx_to_label: dict, k: int) -> List[Dict]:
        values, indices = probs.topk(min(k, len(probs)))
        return [
            {
                "label":      idx_to_label.get(i.item(), f"unknown_{i.item()}"),
                "confidence": round(v.item(), 4),
            }
            for v, i in zip(values, indices)
        ]

    def _run_inference(self, x):
        import torch
        with torch.no_grad():
            return self.model(x)

    async def _real_predict(self, image_url: str, top_k: int) -> Dict:
        import torch.nn.functional as F
        from PIL import Image

        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.get(image_url)
            response.raise_for_status()

        image = Image.open(io.BytesIO(response.content)).convert("RGB")
        x = _get_transform()(image).unsqueeze(0).to(self.device)

        loop = asyncio.get_event_loop()
        plant_logits, disease_logits = await loop.run_in_executor(
            None, lambda: self._run_inference(x)
        )

        plant_probs   = F.softmax(plant_logits,   dim=1).squeeze().cpu()
        disease_probs = F.softmax(disease_logits, dim=1).squeeze().cpu()

        return {
            "plant": {
                "label":      self.idx_to_plant.get(plant_probs.argmax().item(), "unknown"),
                "confidence": round(plant_probs.max().item(), 4),
                "top_k":      self._top_k_list(plant_probs, self.idx_to_plant, top_k),
            },
            "disease": {
                "label":      self.idx_to_disease.get(disease_probs.argmax().item(), "unknown"),
                "confidence": round(disease_probs.max().item(), 4),
                "top_k":      self._top_k_list(disease_probs, self.idx_to_disease, top_k),
            },
        }

    def _simulated_predict(self) -> Dict:
        return {
            "plant": {
                "label": "tomato",
                "confidence": 0.9732,
                "top_k": [
                    {"label": "tomato",      "confidence": 0.9732},
                    {"label": "potato",      "confidence": 0.0183},
                    {"label": "bell_pepper", "confidence": 0.0051},
                ],
            },
            "disease": {
                "label": "late_blight",
                "confidence": 0.8811,
                "top_k": [
                    {"label": "late_blight",  "confidence": 0.8811},
                    {"label": "early_blight", "confidence": 0.0724},
                    {"label": "healthy",      "confidence": 0.0201},
                ],
            },
        }

    async def predict(self, image_url: str, top_k: int = 3) -> Dict:
        if self.is_ready and self.model is not None:
            return await self._real_predict(image_url, top_k)
        return self._simulated_predict()


# Singleton — initialised once when the container starts
leaf_model = LeafModel()
