"""Stage 2: apply plant/disease alias and merge mappings."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from ._common import (
    class_dirname,
    iter_images,
    log_artifact,
    parse_class_dirname,
    reset_dir,
    safe_copy,
)


def _load_mapping(path: str | Path) -> dict:
    with open(path) as f:
        m = yaml.safe_load(f) or {}
    return {
        "plant_aliases":   {k.lower(): v.lower() for k, v in (m.get("plant_aliases") or {}).items()},
        "plant_merges":    {k.lower(): v.lower() for k, v in (m.get("plant_merges") or {}).items()},
        "disease_aliases": {k.lower(): v.lower() for k, v in (m.get("disease_aliases") or {}).items()},
    }


def _remap(plant: str, disease: str, mapping: dict) -> tuple[str, str]:
    plant = mapping["plant_aliases"].get(plant, plant)
    key = f"{plant}/{disease}"
    if key in mapping["plant_merges"]:
        new_plant, new_disease = mapping["plant_merges"][key].split("/", 1)
        plant, disease = new_plant, new_disease
    disease = mapping["disease_aliases"].get(disease, disease)
    return plant, disease


def run(cfg, run=None) -> Path:
    in_root = Path(cfg.paths.interim) / "stage1_standardized"
    out_root = reset_dir(Path(cfg.paths.interim) / "stage2_mapped")
    audit_path = Path(cfg.paths.interim) / "stage2_audit.csv"
    mapping = _load_mapping(cfg.paths.label_mapping)

    audit_rows: list[dict] = []
    n_files = 0
    n_renamed = 0

    for cdir in sorted(in_root.iterdir()):
        if not cdir.is_dir():
            continue
        plant, disease = parse_class_dirname(cdir.name)
        new_plant, new_disease = _remap(plant, disease, mapping)
        new_name = class_dirname(new_plant, new_disease)
        renamed = new_name != cdir.name
        n_renamed += int(renamed)

        audit_rows.append({
            "old_class_name": cdir.name,
            "old_plant": plant,
            "old_disease": disease,
            "new_class_name": new_name,
            "new_plant": new_plant,
            "new_disease": new_disease,
            "renamed": renamed,
        })

        dst_dir = out_root / new_name
        for img in iter_images(cdir):
            safe_copy(img, dst_dir / img.name)
            n_files += 1

    pd.DataFrame(audit_rows).sort_values("old_class_name").to_csv(audit_path, index=False)

    n_classes = len({r["new_class_name"] for r in audit_rows})
    print(f"[stage2] {len(audit_rows)} input dirs -> {n_classes} mapped classes "
          f"({n_renamed} renamed/merged); {n_files} images")
    print(f"[stage2] audit -> {audit_path}")

    log_artifact(run, "stage2_mapped", out_root)
    log_artifact(run, "stage2_audit", audit_path, artifact_type="report")
    return out_root
