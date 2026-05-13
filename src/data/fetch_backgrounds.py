"""Download a small Places365 subset to use as synthetic backgrounds.

Pulls the Places365-Standard validation set (val_256.tar, ~370 MB,
36,500 images at 256x256) from MIT, optionally filters to outdoor/nature
category indices, samples N images, and writes them as JPEGs into
`data/processed/backgrounds/`.

Run once, locally. Then zip the backgrounds folder + masks folder and
upload to Drive.

Usage (from repo root):
    python -m src.data.fetch_backgrounds --n 5000
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import tarfile
import urllib.request
from pathlib import Path

VAL_URL = "http://data.csail.mit.edu/places/places365/val_256.tar"
CAT_URL = "https://raw.githubusercontent.com/CSAILVision/places365/master/categories_places365.txt"
LBL_URL = "https://raw.githubusercontent.com/CSAILVision/places365/master/places365_val.txt"

OUTDOOR_KEYWORDS = (
    "forest", "garden", "field", "farm", "meadow", "lawn", "orchard",
    "pasture", "hayfield", "jungle", "savanna", "rainforest", "vineyard",
    "wheat_field", "rice_paddy", "tree", "creek", "pond", "marsh",
    "swamp", "yard", "park", "valley", "hill", "trail", "path",
    "village", "rural", "countryside", "cottage", "barn", "greenhouse",
)


def _download(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "leafscan"})
    with urllib.request.urlopen(req) as r, open(dst, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                pct = 100 * done / total
                sys.stdout.write(f"\r  {done >> 20}/{total >> 20} MB ({pct:.0f}%)")
                sys.stdout.flush()
        print()


def _outdoor_indices(cat_path: Path) -> set[int]:
    """Parse categories_places365.txt and return indices whose category
    name contains any of OUTDOOR_KEYWORDS."""
    keep: set[int] = set()
    for line in cat_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        name, _, ix = line.rpartition(" ")
        try:
            ix = int(ix)
        except ValueError:
            continue
        name_l = name.lower()
        if any(k in name_l for k in OUTDOOR_KEYWORDS):
            keep.add(ix)
    return keep


def _selected(lbl_path: Path, allowed: set[int] | None, n: int, seed: int) -> set[str]:
    rows: list[tuple[str, int]] = []
    for line in lbl_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            rows.append((parts[0], int(parts[1])))
        except ValueError:
            continue
    if allowed is not None:
        rows = [r for r in rows if r[1] in allowed]
    rng = random.Random(seed)
    rng.shuffle(rows)
    return {fn for fn, _ in rows[:n]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/processed/backgrounds")
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--cache_dir", default="data/processed/_places365_cache")
    parser.add_argument("--all_categories", action="store_true",
                        help="Don't filter to outdoor/nature categories")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cache = Path(args.cache_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cat_path = cache / "categories_places365.txt"
    lbl_path = cache / "places365_val.txt"
    tar_path = cache / "val_256.tar"

    _download(CAT_URL, cat_path)
    _download(LBL_URL, lbl_path)
    _download(VAL_URL, tar_path)

    allowed = None if args.all_categories else _outdoor_indices(cat_path)
    if allowed is not None:
        print(f"outdoor categories matched: {len(allowed)}")
    targets = _selected(lbl_path, allowed, args.n, args.seed)
    print(f"sampling {len(targets)} of 36,500 val images")

    written = 0
    with tarfile.open(tar_path, "r") as tf:
        for member in tf:
            if not member.isfile():
                continue
            base = os.path.basename(member.name)
            if base not in targets:
                continue
            data = tf.extractfile(member).read()
            (out / base).write_bytes(data)
            written += 1
            if written % 500 == 0:
                print(f"  wrote {written}/{len(targets)}")
    print(f"done. {written} backgrounds in {out}")


if __name__ == "__main__":
    main()
