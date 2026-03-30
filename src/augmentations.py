"""
augmentations.py — augmentation pipeline registry.

Usage:
    from src.augmentations import build_transforms
    transform_train, transform_val = build_transforms(cfg)
"""

import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image, ImageFilter


# ── ImageNet normalization stats ──────────────────────────────────────────
_MEAN = [0.485, 0.456, 0.406]
_STD  = [0.229, 0.224, 0.225]

_NORMALIZE = T.Normalize(mean=_MEAN, std=_STD)


# ── Standard (Phase 3 baseline) ───────────────────────────────────────────

def _standard_train(aug_cfg: dict) -> T.Compose:
    size = aug_cfg.get("input_size", 224)
    scale = aug_cfg.get("random_resized_crop_scale", [0.08, 1.0])
    flip_p = aug_cfg.get("horizontal_flip_p", 0.5)
    return T.Compose([
        T.RandomResizedCrop(size, scale=tuple(scale)),
        T.RandomHorizontalFlip(p=flip_p),
        T.ToTensor(),
        _NORMALIZE,
    ])


def _val_transform(size: int = 224) -> T.Compose:
    return T.Compose([
        T.Resize(size),
        T.CenterCrop(size),
        T.ToTensor(),
        _NORMALIZE,
    ])


# ── TrivialAugmentWide (Phase 4 / A3) ────────────────────────────────────

def _trivial_augment_train(aug_cfg: dict) -> T.Compose:
    size = aug_cfg.get("input_size", 224)
    scale = aug_cfg.get("random_resized_crop_scale", [0.08, 1.0])
    flip_p = aug_cfg.get("horizontal_flip_p", 0.5)
    return T.Compose([
        T.RandomResizedCrop(size, scale=tuple(scale)),
        T.RandomHorizontalFlip(p=flip_p),
        T.TrivialAugmentWide(),
        T.ToTensor(),
        _NORMALIZE,
    ])


# ── Places365 background paste (Phase 4 / A4) ────────────────────────────

class BackgroundPasteTransform:
    """
    Replace the pure black background of a PlantVillage image with a
    random crop from a pool of field/farm background images.

    Assumes input is a PIL Image (applied BEFORE ToTensor).
    """

    def __init__(
        self,
        pool_dir: str,
        paste_p: float = 0.4,
        leaf_threshold: int = 15,
        feather_sigma: float = 2.5,
        offset_jitter: int = 10,
        input_size: int = 224,
    ):
        self.pool_dir = Path(pool_dir)
        self.paste_p = paste_p
        self.leaf_threshold = leaf_threshold
        self.feather_sigma = feather_sigma
        self.offset_jitter = offset_jitter
        self.input_size = input_size

        # Cache list of background image paths
        self._bg_paths = list(self.pool_dir.glob("**/*.jpg")) + list(self.pool_dir.glob("**/*.png"))
        if not self._bg_paths:
            raise FileNotFoundError(f"No background images found in {pool_dir}")

    def _extract_leaf_mask(self, img_arr: np.ndarray) -> np.ndarray:
        """Boolean mask: True where pixel is leaf (not black background)."""
        return img_arr.max(axis=2) > self.leaf_threshold

    def _load_random_bg_crop(self) -> np.ndarray:
        """Load a random 224x224 crop from the background pool."""
        bg_path = random.choice(self._bg_paths)
        bg = Image.open(bg_path).convert("RGB")
        # Ensure background is large enough to crop from
        if bg.width < self.input_size or bg.height < self.input_size:
            bg = bg.resize(
                (max(bg.width, self.input_size), max(bg.height, self.input_size)),
                Image.BILINEAR,
            )
        x = random.randint(0, bg.width - self.input_size)
        y = random.randint(0, bg.height - self.input_size)
        crop = bg.crop((x, y, x + self.input_size, y + self.input_size))
        return np.array(crop)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.paste_p:
            return img

        img_arr = np.array(img.convert("RGB").resize((self.input_size, self.input_size)))
        mask = self._extract_leaf_mask(img_arr)

        # If image has little/no black background, skip paste
        bg_fraction = 1.0 - mask.mean()
        if bg_fraction < 0.05:
            return img

        bg_arr = self._load_random_bg_crop()

        # Random centering jitter
        jitter_x = random.randint(-self.offset_jitter, self.offset_jitter)
        jitter_y = random.randint(-self.offset_jitter, self.offset_jitter)

        # Build feathered alpha mask
        mask_img = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
        if self.feather_sigma > 0:
            mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=self.feather_sigma))
        alpha = np.array(mask_img).astype(np.float32) / 255.0

        # Shift leaf within frame (clamp to valid region)
        rolled = np.roll(img_arr, (jitter_y, jitter_x), axis=(0, 1))
        alpha_rolled = np.roll(alpha, (jitter_y, jitter_x), axis=(0, 1))

        # Composite: leaf over background
        alpha3 = alpha_rolled[:, :, None]
        composite = (rolled * alpha3 + bg_arr * (1 - alpha3)).astype(np.uint8)

        return Image.fromarray(composite)


def _bg_paste_train(aug_cfg: dict) -> T.Compose:
    size = aug_cfg.get("input_size", 224)
    scale = aug_cfg.get("random_resized_crop_scale", [0.08, 1.0])
    flip_p = aug_cfg.get("horizontal_flip_p", 0.5)
    pool_dir = aug_cfg["bg_paste_pool_dir"]

    return T.Compose([
        T.RandomResizedCrop(size, scale=tuple(scale)),
        T.RandomHorizontalFlip(p=flip_p),
        BackgroundPasteTransform(
            pool_dir=pool_dir,
            paste_p=aug_cfg.get("bg_paste_p", 0.4),
            leaf_threshold=aug_cfg.get("leaf_mask_threshold", 15),
            feather_sigma=aug_cfg.get("bg_paste_feather_sigma", 2.5),
            offset_jitter=aug_cfg.get("bg_paste_offset_jitter", 10),
            input_size=size,
        ),
        T.ToTensor(),
        _NORMALIZE,
    ])


# ── Full stack (Phase 4 / A5-A6) ─────────────────────────────────────────

class JPEGArtifact:
    """Simulate JPEG compression artifacts (A6)."""
    def __init__(self, quality_range=(50, 95)):
        self.quality_range = quality_range

    def __call__(self, img: Image.Image) -> Image.Image:
        import io
        quality = random.randint(*self.quality_range)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).copy()


def _full_stack_train(aug_cfg: dict) -> T.Compose:
    size = aug_cfg.get("input_size", 224)
    scale = aug_cfg.get("random_resized_crop_scale", [0.08, 1.0])
    flip_p = aug_cfg.get("horizontal_flip_p", 0.5)
    pool_dir = aug_cfg.get("bg_paste_pool_dir")

    steps = [
        T.RandomResizedCrop(size, scale=tuple(scale)),
        T.RandomHorizontalFlip(p=flip_p),
    ]

    if aug_cfg.get("trivial_augment_wide", False):
        steps.append(T.TrivialAugmentWide())

    if pool_dir and aug_cfg.get("bg_paste_p", 0) > 0:
        steps.append(BackgroundPasteTransform(
            pool_dir=pool_dir,
            paste_p=aug_cfg.get("bg_paste_p", 0.4),
            leaf_threshold=aug_cfg.get("leaf_mask_threshold", 15),
            feather_sigma=aug_cfg.get("bg_paste_feather_sigma", 2.5),
            offset_jitter=aug_cfg.get("bg_paste_offset_jitter", 10),
            input_size=size,
        ))

    jpeg_range = aug_cfg.get("jpeg_quality_range")
    if jpeg_range:
        steps.append(JPEGArtifact(quality_range=tuple(jpeg_range)))

    blur_sigma = aug_cfg.get("gaussian_blur_sigma")
    if blur_sigma:
        steps.append(T.GaussianBlur(kernel_size=3, sigma=tuple(blur_sigma)))

    steps += [T.ToTensor(), _NORMALIZE]
    return T.Compose(steps)


# ── Registry ──────────────────────────────────────────────────────────────

_TRAIN_REGISTRY = {
    "standard": _standard_train,
    "trivial_augment": _trivial_augment_train,
    "bg_paste": _bg_paste_train,
    "full_stack": _full_stack_train,
}


def build_transforms(cfg: dict) -> tuple:
    """
    Build (transform_train, transform_val) from config.

    Returns:
        (train_transform, val_transform)
    """
    aug_cfg = cfg["augmentation"]
    name = aug_cfg.get("name", "standard")
    size = aug_cfg.get("input_size", 224)

    if name not in _TRAIN_REGISTRY:
        raise KeyError(f"Unknown augmentation: {name!r}. Available: {list(_TRAIN_REGISTRY)}")

    transform_train = _TRAIN_REGISTRY[name](aug_cfg)
    transform_val = _val_transform(size)
    return transform_train, transform_val
