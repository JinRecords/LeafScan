"""Sanity check for segmented-PV background substitution.

Usage:
    python scripts/sanity_check_bg_sub.py --seg path/to/segmented_leaf.jpg
    python scripts/sanity_check_bg_sub.py --seg leaf.jpg --bg some_bg.jpg --threshold 15 --erode 1

Saves a side-by-side panel (segmented | mask | background | composite) to --out.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def derive_mask(seg_rgb: np.ndarray, threshold: int, erode: int) -> np.ndarray:
    """Foreground mask from a black-background segmented image."""
    # Any channel above threshold counts as foreground; tolerates JPEG ringing.
    mask = seg_rgb.max(axis=-1) > threshold
    if erode > 0:
        # Cheap binary erosion: a pixel survives only if all neighbours in a
        # (2*erode+1) square are also foreground. Implemented via min-pooling.
        m = mask.astype(np.uint8)
        k = erode
        H, W = m.shape
        pad = np.pad(m, k, mode="constant", constant_values=0)
        out = np.ones_like(m)
        for dy in range(-k, k + 1):
            for dx in range(-k, k + 1):
                out &= pad[k + dy : k + dy + H, k + dx : k + dx + W]
        mask = out.astype(bool)
    return mask


def synth_background(size: tuple[int, int]) -> Image.Image:
    """Cheap stand-in background if the user doesn't pass one."""
    W, H = size
    bg = Image.new("RGB", (W, H), (90, 130, 70))
    draw = ImageDraw.Draw(bg)
    rng = np.random.default_rng(0)
    for _ in range(400):
        x, y = rng.integers(0, W), rng.integers(0, H)
        r = int(rng.integers(2, 10))
        c = tuple(int(v) for v in rng.integers(40, 200, size=3))
        draw.ellipse((x - r, y - r, x + r, y + r), fill=c)
    return bg


def composite(seg_rgb: np.ndarray, mask: np.ndarray, bg_rgb: np.ndarray) -> np.ndarray:
    return np.where(mask[..., None], seg_rgb, bg_rgb).astype(np.uint8)


def panel(images: list[Image.Image], labels: list[str]) -> Image.Image:
    """Stack PIL images horizontally with labels above each tile."""
    assert len(images) == len(labels)
    W, H = images[0].size
    label_h = 24
    out = Image.new("RGB", (W * len(images), H + label_h), (20, 20, 20))
    draw = ImageDraw.Draw(out)
    for i, (im, lab) in enumerate(zip(images, labels)):
        out.paste(im.resize((W, H)), (i * W, label_h))
        draw.text((i * W + 6, 4), lab, fill=(230, 230, 230))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True, help="Path to a segmented-PV image (black bg).")
    ap.add_argument("--bg", default=None, help="Optional background image. If omitted, a synthetic one is used.")
    ap.add_argument("--threshold", type=int, default=10, help="Per-channel max value treated as 'black'.")
    ap.add_argument("--erode", type=int, default=1, help="Mask erosion in pixels (0 to disable).")
    ap.add_argument("--out", default="bg_sub_sanity.png")
    args = ap.parse_args()

    seg_path = Path(args.seg)
    seg = Image.open(seg_path).convert("RGB")
    seg_rgb = np.array(seg)

    mask = derive_mask(seg_rgb, threshold=args.threshold, erode=args.erode)
    fg_frac = float(mask.mean())
    print(f"image: {seg_path.name}  size={seg.size}  foreground fraction={fg_frac:.3f}")
    if fg_frac < 0.01:
        print("WARNING: <1% foreground — threshold likely too high, or this isn't a segmented image.")
    if fg_frac > 0.99:
        print("WARNING: >99% foreground — image probably isn't black-background segmented.")

    if args.bg is not None:
        bg = Image.open(args.bg).convert("RGB").resize(seg.size, Image.BILINEAR)
    else:
        bg = synth_background(seg.size)
    bg_rgb = np.array(bg)

    comp_rgb = composite(seg_rgb, mask, bg_rgb)

    mask_img = Image.fromarray((mask.astype(np.uint8) * 255)).convert("RGB")
    comp_img = Image.fromarray(comp_rgb)
    out_img = panel(
        [seg, mask_img, bg, comp_img],
        ["segmented", "mask", "background", "composite"],
    )
    out_path = Path(args.out)
    out_img.save(out_path)
    print(f"wrote {out_path.resolve()}")


if __name__ == "__main__":
    main()
