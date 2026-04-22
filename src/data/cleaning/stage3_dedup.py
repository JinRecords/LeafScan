"""Stage 3: cross-dataset perceptual-hash deduplication, per class."""
from __future__ import annotations

from pathlib import Path

import imagehash
import pandas as pd
from PIL import Image
from tqdm import tqdm

from ._common import (
    iter_images,
    log_artifact,
    parse_source,
    reset_dir,
    safe_copy,
)


class _DSU:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _phash(path: Path, hash_size: int) -> imagehash.ImageHash | None:
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            return imagehash.phash(im, hash_size=hash_size)
    except Exception as e:
        print(f"[stage3] WARN failed to hash {path}: {e}")
        return None


def _dedup_class(
    files: list[Path], hashes: list[imagehash.ImageHash], threshold: int,
    source_priority: list[str],
) -> tuple[list[Path], list[tuple[Path, Path]]]:
    """Returns (kept_files, [(removed, kept_representative), ...])."""
    n = len(files)
    dsu = _DSU(n)

    # O(n^2) within a class. With per-class sizes <= ~10k this is acceptable;
    # for larger classes consider a BK-tree or LSH.
    for i in range(n):
        for j in range(i + 1, n):
            if (hashes[i] - hashes[j]) <= threshold:
                dsu.union(i, j)

    priority = {s: i for i, s in enumerate(source_priority)}

    def rank(idx: int) -> tuple[int, str]:
        src, _ = parse_source(files[idx].name)
        return (priority.get(src, len(priority)), files[idx].name)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(dsu.find(i), []).append(i)

    kept: list[Path] = []
    removals: list[tuple[Path, Path]] = []
    for members in groups.values():
        members_sorted = sorted(members, key=rank)
        keeper = members_sorted[0]
        kept.append(files[keeper])
        for idx in members_sorted[1:]:
            removals.append((files[idx], files[keeper]))
    return kept, removals


def run(cfg, run=None) -> Path:
    in_root = Path(cfg.paths.interim) / "stage2_mapped"
    out_root = reset_dir(Path(cfg.paths.interim) / "stage3_deduped")
    report_path = Path(cfg.paths.interim) / "stage3_dedup_report.csv"

    threshold = int(cfg.dedup.hamming_threshold)
    hash_size = int(cfg.dedup.hash_size)
    source_priority = list(cfg.dedup.source_priority)

    per_class_stats: list[dict] = []
    removal_rows: list[dict] = []
    total_in = total_out = 0

    class_dirs = sorted([d for d in in_root.iterdir() if d.is_dir()])
    for cdir in tqdm(class_dirs, desc="[stage3] dedup"):
        files = sorted(iter_images(cdir))
        hashes_files: list[tuple[imagehash.ImageHash, Path]] = []
        for f in files:
            h = _phash(f, hash_size)
            if h is not None:
                hashes_files.append((h, f))

        if not hashes_files:
            continue
        hashes, files_ok = zip(*hashes_files)
        kept, removals = _dedup_class(list(files_ok), list(hashes), threshold, source_priority)

        for r, k in removals:
            removal_rows.append({
                "class": cdir.name,
                "removed_relpath": str(r.relative_to(in_root)),
                "removed_source": parse_source(r.name)[0],
                "kept_relpath": str(k.relative_to(in_root)),
                "kept_source": parse_source(k.name)[0],
            })

        per_class_stats.append({
            "class": cdir.name,
            "in": len(files_ok),
            "out": len(kept),
            "removed": len(files_ok) - len(kept),
        })

        for f in kept:
            safe_copy(f, out_root / cdir.name / f.name)

        total_in += len(files_ok)
        total_out += len(kept)

    pd.DataFrame(removal_rows).to_csv(report_path, index=False)
    stats_path = Path(cfg.paths.interim) / "stage3_per_class_stats.csv"
    pd.DataFrame(per_class_stats).to_csv(stats_path, index=False)

    print(f"[stage3] {total_in} -> {total_out} images ({total_in - total_out} duplicates removed)")
    print(f"[stage3] report -> {report_path}")

    log_artifact(run, "stage3_deduped", out_root)
    log_artifact(run, "stage3_report", report_path, artifact_type="report")

    if run is not None:
        try:
            import wandb
            run.log({"stage3/total_removed": total_in - total_out,
                     "stage3/total_remaining": total_out})
            run.log({"stage3/per_class": wandb.Table(dataframe=pd.DataFrame(per_class_stats))})
        except Exception as e:
            print(f"[stage3] wandb log failed: {e}")
    return out_root
