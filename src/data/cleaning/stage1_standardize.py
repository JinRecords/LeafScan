"""Stage 1: folder name standardization across the three source datasets."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ._common import (
    class_dirname,
    find_leaf_class_dirs,
    iter_images,
    log_artifact,
    reset_dir,
    safe_copy,
    standardize_class_name,
    tagged_filename,
)


def run(cfg, run=None) -> Path:
    raw_root = Path(cfg.paths.raw)
    out_root = reset_dir(Path(cfg.paths.interim) / "stage1_standardized")
    audit_path = Path(cfg.paths.interim) / "stage1_audit.csv"

    audit_rows: list[dict] = []
    n_files = 0

    for source in sorted(p.name for p in raw_root.iterdir() if p.is_dir()):
        src_root = raw_root / source
        leaf_dirs = find_leaf_class_dirs(src_root)
        for cdir in leaf_dirs:
            raw_name = cdir.name
            plant, disease = standardize_class_name(raw_name)
            new_name = class_dirname(plant, disease)
            dst_dir = out_root / new_name

            audit_rows.append({
                "source_dataset": source,
                "raw_relative_path": str(cdir.relative_to(raw_root)),
                "raw_class_name": raw_name,
                "plant": plant,
                "disease": disease,
                "standardized_class_name": new_name,
            })

            for img in iter_images(cdir):
                safe_copy(img, dst_dir / tagged_filename(source, img.name))
                n_files += 1

    pd.DataFrame(audit_rows).sort_values(
        ["source_dataset", "raw_class_name"]
    ).to_csv(audit_path, index=False)

    n_classes = len({r["standardized_class_name"] for r in audit_rows})
    print(f"[stage1] {len(audit_rows)} raw class dirs -> {n_classes} standardized; {n_files} images copied")
    print(f"[stage1] audit -> {audit_path}")

    log_artifact(run, "stage1_standardized", out_root)
    log_artifact(run, "stage1_audit", audit_path, artifact_type="report")
    return out_root
