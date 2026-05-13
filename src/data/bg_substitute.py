"""Train-time background substitution for black-background segmented images.

Designed for sources where the leaf already sits on a uniform black backdrop
(e.g. the segmented PlantVillage release). The foreground mask is derived on
the fly via threshold + optional erosion, so no precomputation step is needed.

Gated by sample source: only samples whose `source` is in `apply_to_sources`
go through substitution.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image

_IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


class BackgroundSubstituter:
    def __init__(
        self,
        bg_root: str | Path,
        p: float,
        apply_to_sources: list[str] | tuple[str, ...] = ("plantvillage_segmented",),
        threshold: int = 10,
        erode: int = 1,
    ) -> None:
        self.bg_root = Path(bg_root)
        self.p = float(p)
        self.apply_to_sources = set(apply_to_sources)
        self.threshold = int(threshold)
        self.erode = int(erode)
        if not self.bg_root.is_dir():
            raise FileNotFoundError(f"bg_root does not exist: {self.bg_root}")
        self._bg_paths: list[Path] = sorted(
            p for p in self.bg_root.iterdir() if p.suffix.lower() in _IMG_EXTS
        )
        if not self._bg_paths:
            raise FileNotFoundError(f"no background images in {self.bg_root}")

    def should_apply(self, source: str) -> bool:
        return source in self.apply_to_sources and random.random() < self.p

    def _derive_mask(self, seg_rgb: np.ndarray) -> np.ndarray:
        mask = seg_rgb.max(axis=-1) > self.threshold
        k = self.erode
        if k <= 0:
            return mask
        m = mask.astype(np.uint8)
        H, W = m.shape
        pad = np.pad(m, k, mode="constant", constant_values=0)
        out = np.ones_like(m)
        for dy in range(-k, k + 1):
            for dx in range(-k, k + 1):
                out &= pad[k + dy : k + dy + H, k + dx : k + dx + W]
        return out.astype(bool)

    def substitute(self, seg_img: Image.Image) -> Image.Image:
        seg_rgb = np.array(seg_img)
        mask = self._derive_mask(seg_rgb)
        W, H = seg_img.size
        bg_path = random.choice(self._bg_paths)
        with Image.open(bg_path) as bg_im:
            bg = np.array(bg_im.convert("RGB").resize((W, H), Image.BILINEAR))
        out = np.where(mask[..., None], seg_rgb, bg).astype(np.uint8)
        return Image.fromarray(out)
