"""Shared helpers for the cleaning pipeline stages."""
from __future__ import annotations

import os
import re
import shutil
from collections.abc import Iterable
from pathlib import Path

IMAGE_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
SOURCE_SEP = "__"  # filename prefix separator: "<source>__<orig_basename>"


def is_image(p: str | os.PathLike) -> bool:
    return Path(p).suffix.lower() in IMAGE_EXTS


def iter_images(root: str | os.PathLike) -> Iterable[Path]:
    for dirpath, _, files in os.walk(root):
        for f in files:
            if is_image(f):
                yield Path(dirpath) / f


def tagged_filename(source: str, original_basename: str) -> str:
    """Embed source dataset into the filename so it survives stage transitions."""
    return f"{source}{SOURCE_SEP}{original_basename}"


def parse_source(filename: str, fallback: str = "unknown") -> tuple[str, str]:
    """Recover (source_dataset, original_basename) from a tagged filename."""
    base = os.path.basename(filename)
    if SOURCE_SEP in base:
        src, orig = base.split(SOURCE_SEP, 1)
        return src, orig
    return fallback, base


def safe_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    shutil.copy2(src, dst)


def reset_dir(path: str | os.PathLike) -> Path:
    p = Path(path)
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


_NAME_NORMALIZE_RE = re.compile(r"[_\-\s]+")
_PUNCT_DROP_RE = re.compile(r"[,\.\'\"\(\)]")


def _norm_token(s: str) -> str:
    return _NAME_NORMALIZE_RE.sub("_", s.strip()).strip("_")


def standardize_class_name(raw: str) -> tuple[str, str]:
    """Convert a raw dataset folder name to (plant, disease) tokens.

    Rules (per README Stage 1):
      - Lowercase, drop punctuation
      - Split plant/disease on '___' (PlantVillage convention) or first hyphen/space
      - Collapse internal whitespace/hyphens to single '_'
      - Strip redundant plant prefix from disease
      - Empty disease becomes 'healthy'
    """
    s = _PUNCT_DROP_RE.sub("", raw.strip().lower())

    if "___" in s:
        plant_raw, disease_raw = s.split("___", 1)
    else:
        # PlantDoc-style: "Apple Scab Leaf" -> split on first space/hyphen
        parts = re.split(r"\s*-\s*|\s+", s, maxsplit=1)
        if len(parts) == 2:
            plant_raw, disease_raw = parts
        else:
            plant_raw, disease_raw = parts[0], "healthy"

    plant = _norm_token(plant_raw)
    disease = _norm_token(disease_raw)

    if disease.startswith(plant + "_"):
        disease = disease[len(plant) + 1:]
    if not disease or disease == plant:
        disease = "healthy"
    return plant, disease


def class_dirname(plant: str, disease: str) -> str:
    """Folder name for an interim class. plant_name and disease_name may contain '_' internally."""
    return f"{plant} {disease}"


def parse_class_dirname(name: str) -> tuple[str, str]:
    plant, _, disease = name.partition(" ")
    return plant, disease


def find_leaf_class_dirs(root: str | os.PathLike) -> list[Path]:
    """Find directories that directly contain image files (i.e., class folders)."""
    out: list[Path] = []
    for dirpath, _, files in os.walk(root):
        if any(is_image(f) for f in files):
            out.append(Path(dirpath))
    return out


def maybe_init_wandb(cfg) -> object | None:
    """Optionally initialize a wandb run for the cleaning pipeline."""
    wb_cfg = getattr(cfg, "wandb", None)
    if wb_cfg is None or not getattr(wb_cfg, "enabled", False):
        return None
    try:
        import wandb
    except ImportError:
        print("[wandb] not installed; skipping logging")
        return None
    return wandb.init(
        project=getattr(wb_cfg, "project", "leafscan"),
        entity=getattr(wb_cfg, "entity", None),
        name=getattr(wb_cfg, "run_name", "clean"),
        job_type="clean",
        config=dict(cfg) if hasattr(cfg, "__iter__") else None,
        reinit=True,
    )


def log_artifact(run, name: str, path: str | os.PathLike, artifact_type: str = "dataset") -> None:
    if run is None:
        return
    import wandb
    art = wandb.Artifact(name=name, type=artifact_type)
    p = Path(path)
    if p.is_file():
        art.add_file(str(p))
    else:
        art.add_dir(str(p))
    run.log_artifact(art)
