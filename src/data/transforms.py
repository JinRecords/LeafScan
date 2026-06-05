"""Augmentation strategies. One function per config name in `configs/aug/`.

Each strategy returns a `(train_transform, eval_transform)` pair that maps a
PIL.Image to a normalized CHW float32 tensor.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _torchvision_eval(image_size: int) -> Callable:
    import torchvision.transforms as T
    return T.Compose([
        T.Resize(int(image_size * 256 / 224)),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def _baseline(image_size: int) -> tuple[Callable, Callable]:
    import torchvision.transforms as T
    train = T.Compose([
        T.Resize(int(image_size * 256 / 224)),
        T.RandomCrop(image_size),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train, _torchvision_eval(image_size)


def _trivialaugmentwide(image_size: int) -> tuple[Callable, Callable]:
    """Baseline crop/flip stack plus TrivialAugmentWide for stronger train-time
    augmentation; eval transform is the standard resize/center-crop pipeline.
    """
    import torchvision.transforms as T
    train = T.Compose([
        T.Resize(int(image_size * 256 / 224)),
        T.RandomCrop(image_size),
        T.RandomHorizontalFlip(),
        T.TrivialAugmentWide(),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train, _torchvision_eval(image_size)


def _cutmix(image_size: int) -> tuple[Callable, Callable]:
    """CutMix/MixUp happens at batch level (see lightning_module.py).
    Per-image transform here is the TrivialAugmentWide stack as a strong prior.
    """
    return _trivialaugmentwide(image_size)


def _heavy_albumentations(image_size: int) -> tuple[Callable, Callable]:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    train_alb = A.Compose([
        A.Resize(int(image_size * 256 / 224), int(image_size * 256 / 224)),
        A.RandomCrop(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.Affine(translate_percent=(-0.05, 0.05), scale=(0.9, 1.1), rotate=(-20, 20), p=0.5),
        A.RandomBrightnessContrast(p=0.5),
        A.HueSaturationValue(p=0.3),
        A.CoarseDropout(num_holes_range=(1, 4), hole_height_range=(8, 32), hole_width_range=(8, 32), p=0.3),
        A.GaussNoise(p=0.2),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])

    def train(img: Image.Image) -> torch.Tensor:
        return train_alb(image=np.array(img))["image"]

    return train, _torchvision_eval(image_size)


def _field_robust(image_size: int) -> tuple[Callable, Callable]:
    """Outdoor-deployment-oriented augs: heavy lighting variation plus explicit
    shadow casts and sun flare. Pair with `data.bg_sub.enabled=true` so the
    shadows/flare land on the substituted natural background, not on black.
    """
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    train_alb = A.Compose([
        A.Resize(int(image_size * 256 / 224), int(image_size * 256 / 224)),
        A.RandomCrop(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.Affine(translate_percent=(-0.05, 0.05), scale=(0.9, 1.1), rotate=(-20, 20), p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
        A.RandomGamma(gamma_limit=(70, 130), p=0.4),
        A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=25, val_shift_limit=20, p=0.4),
        A.RandomShadow(shadow_roi=(0, 0.5, 1, 1), num_shadows_limit=(1, 2), shadow_dimension=5, p=0.5),
        A.RandomSunFlare(flare_roi=(0, 0, 1, 0.5), num_flare_circles_range=(2, 6), src_radius=image_size // 3, p=0.25),
        A.CoarseDropout(num_holes_range=(1, 4), hole_height_range=(8, 32), hole_width_range=(8, 32), p=0.3),
        A.GaussNoise(p=0.2),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])

    def train(img: Image.Image) -> torch.Tensor:
        return train_alb(image=np.array(img))["image"]

    return train, _torchvision_eval(image_size)


_REGISTRY: dict[str, Callable[[int], tuple[Callable, Callable]]] = {
    "baseline": _baseline,
    "trivialaugmentwide": _trivialaugmentwide,
    "cutmix": _cutmix,
    "heavy_albumentations": _heavy_albumentations,
    "field_robust": _field_robust,
}


def build_transforms(aug_name: str, image_size: int) -> tuple[Callable, Callable]:
    if aug_name not in _REGISTRY:
        raise ValueError(f"Unknown aug '{aug_name}'. Choices: {sorted(_REGISTRY)}")
    return _REGISTRY[aug_name](image_size)
