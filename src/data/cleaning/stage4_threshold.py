"""Stage 4: drop classes with too few images."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ._common import (
    iter_images,
    log_artifact,
    reset_dir,
    safe_copy,
)


def run(cfg, run=None) -> Path:
    in_root = Path(cfg.paths.interim) / "stage3_deduped"
    out_root = reset_dir(Path(cfg.paths.processed))
    threshold = int(cfg.threshold.min_images_per_class)

    rows: list[dict] = []
    dropped: list[dict] = []

    for cdir in sorted(d for d in in_root.iterdir() if d.is_dir()):
        files = list(iter_images(cdir))
        n = len(files)
        if n < threshold:
            dropped.append({"class": cdir.name, "image_count": n, "threshold": threshold})
            continue
        rows.append({"class": cdir.name, "image_count": n})
        for f in files:
            safe_copy(f, out_root / cdir.name / f.name)

    dist_path = out_root / "class_distribution.csv"
    pd.DataFrame(rows).sort_values("image_count", ascending=False).to_csv(dist_path, index=False)
    drop_path = out_root / "dropped_classes.csv"
    pd.DataFrame(dropped).sort_values("image_count", ascending=False).to_csv(drop_path, index=False)

    print(f"[stage4] kept {len(rows)} classes, dropped {len(dropped)} (threshold={threshold})")
    print(f"[stage4] distribution -> {dist_path}")

    log_artifact(run, "processed_dataset", out_root)
    log_artifact(run, "stage4_distribution", dist_path, artifact_type="report")
    if run is not None:
        try:
            import wandb
            run.log({
                "stage4/n_kept_classes": len(rows),
                "stage4/n_dropped_classes": len(dropped),
                "stage4/distribution": wandb.Table(dataframe=pd.DataFrame(rows)),
            })
        except Exception as e:
            print(f"[stage4] wandb log failed: {e}")
    return out_root
