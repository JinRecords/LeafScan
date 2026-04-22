"""Stage 5: stratified train/val/test splits per (source_dataset, class)."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from ._common import (
    iter_images,
    log_artifact,
    parse_source,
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
    processed = Path(cfg.paths.processed)
    out_path = processed / "splits.json"
    rng = random.Random(int(cfg.seed))

    big_ratios = dict(cfg.split.ratios)
    small_ratios = dict(cfg.split.small_class_ratios)
    cutoff = int(cfg.split.small_class_cutoff)
    min_test_big = int(cfg.split.min_test_per_class)
    min_test_small = int(cfg.split.min_test_small_class)

    splits: dict[str, str] = {}
    rows = []

    for cdir in sorted(d for d in processed.iterdir() if d.is_dir()):
        files = sorted(iter_images(cdir))
        # Group by source dataset for true per-(source, class) stratification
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
                rel = str(f.relative_to(processed)).replace("\\", "/")
                splits[rel] = split

            rows.append({
                "class": cdir.name, "source": src, "n": n,
                "train": n_train, "val": n_val, "test": n_test,
            })

    out_path.write_text(json.dumps(splits, indent=2))

    import pandas as pd
    summary_path = processed / "splits_summary.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False)

    print(f"[stage5] wrote {len(splits)} split assignments across {len(rows)} (class, source) cells")
    print(f"[stage5] -> {out_path}")

    log_artifact(run, "splits", out_path, artifact_type="dataset")
    log_artifact(run, "splits_summary", summary_path, artifact_type="report")
    return out_path
