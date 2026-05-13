"""Stage 3: copy mapped classes into processed/ and produce stratified train/val/test splits.

Reads from `interim/stage2_mapped/`, copies every image into `processed/<class>/`,
and writes `splits.json` + `splits_summary.csv` + `class_distribution.csv`.
Splits are computed per (source_dataset, class) so each source keeps its own
train/val/test ratio — required for per-plant / per-source eval slicing later.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd

from ._common import (
    iter_images,
    log_artifact,
    parse_source,
    reset_dir,
    safe_copy,
)


def _split_counts(n: int, ratios: dict, min_test: int) -> tuple[int, int, int]:
    n_test = max(int(round(n * ratios["test"])), min(min_test, n))
    n_val = int(round(n * ratios["val"]))
    n_train = n - n_test - n_val
    if n_train < 0:
        # Pathological tiny class; give everything to train, leave at least 1 for test.
        n_train = max(0, n - 1)
        n_val = 0
        n_test = n - n_train
    return n_train, n_val, n_test


def run(cfg, run=None) -> Path:
    in_root = Path(cfg.paths.interim) / "stage2_mapped"
    processed = reset_dir(Path(cfg.paths.processed))
    splits_path = processed / "splits.json"
    summary_path = processed / "splits_summary.csv"
    dist_path = processed / "class_distribution.csv"
    rng = random.Random(int(cfg.seed))

    big_ratios = dict(cfg.split.ratios)
    small_ratios = dict(cfg.split.small_class_ratios)
    cutoff = int(cfg.split.small_class_cutoff)
    min_test_big = int(cfg.split.min_test_per_class)
    min_test_small = int(cfg.split.min_test_small_class)

    splits: dict[str, str] = {}
    rows: list[dict] = []
    dist_rows: list[dict] = []

    for cdir in sorted(d for d in in_root.iterdir() if d.is_dir()):
        files = sorted(iter_images(cdir))
        for f in files:
            safe_copy(f, processed / cdir.name / f.name)
        dist_rows.append({"class": cdir.name, "image_count": len(files)})

        by_source: dict[str, list[Path]] = defaultdict(list)
        for f in files:
            src, _ = parse_source(f.name)
            by_source[src].append(f)

        for src, src_files in by_source.items():
            n = len(src_files)
            ratios = small_ratios if n < cutoff else big_ratios
            min_test = min_test_small if n < cutoff else min_test_big
            n_train, n_val, n_test = _split_counts(n, ratios, min_test)
            shuffled = src_files[:]
            rng.shuffle(shuffled)
            assignments = (
                [("train", f) for f in shuffled[:n_train]]
                + [("val", f) for f in shuffled[n_train:n_train + n_val]]
                + [("test", f) for f in shuffled[n_train + n_val:]]
            )
            for split, f in assignments:
                splits[f"{cdir.name}/{f.name}"] = split
            rows.append({
                "class": cdir.name, "source": src, "n": n,
                "train": n_train, "val": n_val, "test": n_test,
            })

    splits_path.write_text(json.dumps(splits, indent=2))
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    pd.DataFrame(dist_rows).sort_values("image_count", ascending=False).to_csv(dist_path, index=False)

    n_classes = len(dist_rows)
    n_images = sum(r["image_count"] for r in dist_rows)
    print(f"[stage3] {n_classes} classes, {n_images} images -> {splits_path}")

    # Per-source totals so missing/silent sources are obvious in the log.
    src_totals: dict[str, int] = defaultdict(int)
    for r in rows:
        src_totals[r["source"]] += r["n"]
    print("[stage3] per-source image counts:")
    for s, n in sorted(src_totals.items()):
        print(f"  {s:<14}  images={n:>7}")

    log_artifact(run, "processed_dataset", processed)
    log_artifact(run, "splits", splits_path, artifact_type="dataset")
    log_artifact(run, "splits_summary", summary_path, artifact_type="report")
    return splits_path
