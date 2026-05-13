"""Stage 4: build single/plant/disease/pathogen_type label spaces."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from ._common import (
    log_artifact,
    parse_class_dirname,
)


def _load_pathogen_map(path: str | Path) -> dict[str, str]:
    p = Path(path)
    if not p.exists():
        return {}
    with open(p) as f:
        m = yaml.safe_load(f) or {}
    return {k.lower(): v.lower() for k, v in m.items()}


def run(cfg, run=None) -> Path:
    processed = Path(cfg.paths.processed)
    out_path = processed / "label_schema.json"

    classes = sorted([d.name for d in processed.iterdir() if d.is_dir()])
    pathogen_map = _load_pathogen_map(cfg.paths.pathogen_mapping)

    single: dict[str, int] = {}
    plants: list[str] = []
    diseases: list[str] = []
    pathogen_per_class: dict[str, str] = {}
    n_unknown = 0

    seen_plants: set[str] = set()
    seen_diseases: set[str] = set()

    for i, cls in enumerate(classes):
        single[cls] = i
        plant, disease = parse_class_dirname(cls)
        if plant not in seen_plants:
            seen_plants.add(plant)
            plants.append(plant)
        if disease not in seen_diseases:
            seen_diseases.add(disease)
            diseases.append(disease)
        ptype = pathogen_map.get(disease, "unknown")
        pathogen_per_class[cls] = ptype
        if ptype == "unknown":
            print(plant, disease, "-> unknown pathogen type")
            n_unknown += 1

    plant_idx = {p: i for i, p in enumerate(sorted(plants))}
    disease_idx = {d: i for i, d in enumerate(sorted(diseases))}
    pathogen_idx = {
        "fungal": 0, "bacterial": 1, "viral": 2, "healthy": 3,
        "pest": 4, "abiotic": 5, "oomycete": 6,
    }

    schema = {
        "single": single,
        "plant": plant_idx,
        "disease": disease_idx,
        "pathogen_type": pathogen_idx,
        "class_to_pathogen_type": pathogen_per_class,
    }
    out_path.write_text(json.dumps(schema, indent=2))

    print(f"[stage4] {len(classes)} single classes, {len(plant_idx)} plants, "
          f"{len(disease_idx)} diseases")
    print(f"[stage4] -> {out_path}")
    if n_unknown:
        print(f"[stage4] WARNING: {n_unknown}/{len(classes)} classes have pathogen_type=unknown. "
              f"Edit {cfg.paths.pathogen_mapping} and re-run stage 4.")

    log_artifact(run, "label_schema", out_path, artifact_type="dataset")
    return out_path
