"""Sample N test images per class from splits.json into an output dir.

Usage:
    python scripts/sample_test_images.py \
        --splits data/processed/splits.json \
        --processed data/processed \
        --out data/test_sample \
        --per-class 5
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=Path, required=True, help="Path to splits.json")
    ap.add_argument("--processed", type=Path, required=True, help="Processed dataset root (contains <class>/<file>)")
    ap.add_argument("--out", type=Path, required=True, help="Output directory")
    ap.add_argument("--per-class", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--flat", action="store_true", help="Copy into a single flat dir instead of per-class subdirs")
    args = ap.parse_args()

    splits = json.loads(args.splits.read_text())
    by_class: dict[str, list[str]] = defaultdict(list)
    for rel, split in splits.items():
        if split == "test":
            cls = rel.split("/", 1)[0]
            by_class[cls].append(rel)

    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    total, missing = 0, 0
    for cls, rels in sorted(by_class.items()):
        rng.shuffle(rels)
        for rel in rels[: args.per_class]:
            src = args.processed / rel
            if not src.exists():
                missing += 1
                continue
            if args.flat:
                dst = args.out / f"{cls}__{src.name}"
            else:
                dst = args.out / cls / src.name
                dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            total += 1

    print(f"copied {total} images across {len(by_class)} classes -> {args.out}")
    if missing:
        print(f"  (skipped {missing} missing files)")


if __name__ == "__main__":
    main()
