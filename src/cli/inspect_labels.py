"""Inspect plant/disease labels after a cleaning stage to spot quality issues.

Usage:
    python -m src.cli.inspect_labels                      # defaults to stage1
    python -m src.cli.inspect_labels --stage stage2_mapped
    python -m src.cli.inspect_labels --root data/interim/stage1_standardized
    python -m src.cli.inspect_labels --csv labels_report.csv
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from src.data.cleaning._common import (
    iter_images,
    parse_class_dirname,
    parse_source,
)


SHORT_TOKEN_LEN = 3   # plant/disease tokens shorter than this are flagged
LONG_TOKEN_LEN = 35   # tokens longer than this are flagged
LOW_COUNT = 20        # classes with fewer images than this are flagged


def _scan(root: Path) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    plants: Counter[str] = Counter()
    diseases: Counter[str] = Counter()
    plant_diseases: dict[str, set[str]] = defaultdict(set)
    sources_per_class: dict[str, Counter[str]] = defaultdict(Counter)

    for cdir in sorted(d for d in root.iterdir() if d.is_dir()):
        plant, disease = parse_class_dirname(cdir.name)
        files = list(iter_images(cdir))
        n = len(files)
        for f in files:
            src, _ = parse_source(f.name)
            sources_per_class[cdir.name][src] += 1
        plants[plant] += n
        diseases[disease] += n
        plant_diseases[plant].add(disease)
        rows.append({
            "class": cdir.name,
            "plant": plant,
            "disease": disease,
            "n_images": n,
            "n_sources": len(sources_per_class[cdir.name]),
            "sources": ",".join(f"{s}={c}" for s, c in sorted(sources_per_class[cdir.name].items())),
        })

    summary = {
        "n_classes": len(rows),
        "n_plants": len(plants),
        "n_diseases": len(diseases),
        "plants": plants,
        "diseases": diseases,
        "plant_diseases": plant_diseases,
        "sources_per_class": sources_per_class,
    }
    return rows, summary


def _print_table(title: str, rows: list[tuple]) -> None:
    print(f"\n=== {title} ({len(rows)}) ===")
    if not rows:
        print("  (none)")
        return
    widths = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  " + "  ".join(str(v).ljust(w) for v, w in zip(r, widths)))


def _flag_issues(rows: list[dict], summary: dict) -> None:
    plants = summary["plants"]
    diseases = summary["diseases"]
    plant_diseases = summary["plant_diseases"]

    short_plants = [(p, c) for p, c in plants.items() if len(p) < SHORT_TOKEN_LEN]
    long_plants = [(p, c) for p, c in plants.items() if len(p) > LONG_TOKEN_LEN]
    short_diseases = [(d, c) for d, c in diseases.items() if len(d) < SHORT_TOKEN_LEN]
    long_diseases = [(d, c) for d, c in diseases.items() if len(d) > LONG_TOKEN_LEN]
    low_count_classes = [(r["class"], r["n_images"]) for r in rows if r["n_images"] < LOW_COUNT]
    plants_with_one_disease = [
        (p, next(iter(ds))) for p, ds in plant_diseases.items() if len(ds) == 1
    ]
    isolated_singletons = [
        (r["class"], r["n_images"]) for r in rows
        if r["n_images"] == 1
    ]

    _print_table("Plants with token length < 3 (likely abbreviation/typo)", short_plants)
    _print_table(f"Plants with token length > {LONG_TOKEN_LEN} (likely unsplit name)", long_plants)
    _print_table("Diseases with token length < 3 (likely abbreviation/typo)", short_diseases)
    _print_table(f"Diseases with token length > {LONG_TOKEN_LEN} (likely unsplit name)", long_diseases)
    _print_table(f"Classes with < {LOW_COUNT} images (will be dropped at stage 4)", low_count_classes)
    _print_table("Plants with only one disease class (might be missing healthy/variants)", plants_with_one_disease)
    _print_table("Singleton classes (1 image — almost certainly a parsing error)", isolated_singletons)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=None,
                    help="Override path to scan. Defaults based on --stage.")
    ap.add_argument("--stage", choices=["stage1_standardized", "stage2_mapped",
                                         "stage3_deduped", "processed"],
                    default="stage1_standardized")
    ap.add_argument("--interim", type=Path, default=Path("data/interim"))
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--csv", type=Path, default=None,
                    help="Optional path to dump full per-class report as CSV.")
    args = ap.parse_args()

    if args.root is None:
        root = args.processed if args.stage == "processed" else args.interim / args.stage
    else:
        root = args.root

    if not root.exists():
        raise SystemExit(f"[error] {root} does not exist. Run the relevant cleaning stage first.")

    print(f"[scan] {root}")
    rows, summary = _scan(root)

    print(f"\nclasses : {summary['n_classes']}")
    print(f"plants  : {summary['n_plants']}")
    print(f"diseases: {summary['n_diseases']}")

    print("\n=== All plants (label, image_count, n_disease_classes) ===")
    for p in sorted(summary["plants"]):
        print(f"  {p:<30} {summary['plants'][p]:>7}   diseases={len(summary['plant_diseases'][p])}")

    print("\n=== All diseases (label, image_count) ===")
    for d in sorted(summary["diseases"]):
        print(f"  {d:<40} {summary['diseases'][d]:>7}")

    print("\n=== All classes (sorted by image count, asc) ===")
    for r in sorted(rows, key=lambda x: x["n_images"]):
        print(f"  {r['class']:<55} {r['n_images']:>7}   {r['sources']}")

    _flag_issues(rows, summary)

    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\n[csv] full report -> {args.csv}")


if __name__ == "__main__":
    main()
