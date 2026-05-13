"""Download a small Places365 subset to use as synthetic backgrounds.

Pulls the Places365-Standard validation set (val_256.tar, ~370 MB,
36,500 images at 256x256) from MIT, samples N random images, and writes
them as JPEGs into `data/processed/backgrounds/`.

Outdoor-only category filtering was removed because the labels file it
needed (hosted on GitHub) is unreliable. A random sample of Places365 still
gives plenty of background diversity for leaf-bg substitution — the noisier
scenes act as harder negatives.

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/processed/backgrounds")
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--cache_dir", default="data/processed/_places365_cache")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cache = Path(args.cache_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tar_path = cache / "val_256.tar"
    _download(VAL_URL, tar_path)

    print("indexing tar members...")
    with tarfile.open(tar_path, "r") as tf:
        members = [m for m in tf.getmembers() if m.isfile()]
        rng = random.Random(args.seed)
        rng.shuffle(members)
        targets = members[: args.n]
        print(f"sampling {len(targets)} of {len(members)} val images")

        written = 0
        for m in targets:
            data = tf.extractfile(m).read()
            base = os.path.basename(m.name)
            (out / base).write_bytes(data)
            written += 1
            if written % 500 == 0:
                print(f"  wrote {written}/{len(targets)}")
    print(f"done. {written} backgrounds in {out}")


if __name__ == "__main__":
    main()
