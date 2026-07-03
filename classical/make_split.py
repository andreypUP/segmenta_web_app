#!/usr/bin/env python3
"""Create a reference/test split for the x50 SEM dataset.

Random per-image split:
  - reference: images used to fine-tune / tune the pipeline parameters
  - test:      held out, never seen, never used as reference

Reproducible via --seed (the base order is sorted, then shuffled deterministically).

Usage:
    # x50 (default): the settled ratio is applied, 5/16 held out
    python software/classical/make_split.py

    # x2000 later: inherits the SAME ratio automatically (do NOT run yet)
    python software/classical/make_split.py --img-dir dataset/x2000
"""
import argparse
import csv
import os
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]  # software/classical/ -> repo root
DEFAULT_IMG_DIR = REPO / "dataset" / "x50"
DEFAULT_SPLITS_ROOT = REPO / "dataset" / "splits"

# Test fraction settled for x50 (5 of 16 images). Applied to EVERY magnification so
# x2000 (run later) inherits the SAME ratio rather than a hard-coded count.
TEST_FRAC = 5 / 16

# "SSZ 1.3 SEM x50 B.png" -> "SSZ 1.3" ; "SSZ 1 SEM X50(1).png" -> "SSZ 1"
SPECIMEN_RE = re.compile(r"SSZ\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


def specimen_of(name: str) -> str:
    m = SPECIMEN_RE.search(name)
    return f"SSZ {m.group(1)}" if m else "UNKNOWN"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--img-dir", type=Path, default=DEFAULT_IMG_DIR,
                    help="directory of source images; its folder name (e.g. 'x50') labels the split")
    ap.add_argument("--splits-root", type=Path, default=DEFAULT_SPLITS_ROOT,
                    help="root under which <name>/ split folders are written")
    ap.add_argument("--name", default=None,
                    help="split name / magnification label (default: the --img-dir folder name)")
    ap.add_argument("--test-frac", type=float, default=TEST_FRAC,
                    help="fraction held out for test (default mirrors the x50 ratio, 5/16)")
    ap.add_argument("--n-test", type=int, default=None,
                    help="absolute test count; overrides --test-frac when given")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--link", action="store_true",
                    help="symlink images into role folders instead of copying")
    ap.add_argument("--no-materialize", dest="materialize", action="store_false",
                    help="only write the manifest; do not create reference/ and test/ folders")
    args = ap.parse_args()

    split_name = args.name or args.img_dir.name   # e.g. dataset/x50 -> "x50"
    out_dir = args.splits_root / split_name       # dataset/splits/x50/
    manifest = out_dir / "split.csv"

    images = sorted(p.name for p in args.img_dir.glob("*.png"))
    n = len(images)
    if n == 0:
        raise SystemExit(f"No PNGs found in {args.img_dir}")
    n_test = args.n_test if args.n_test is not None else round(n * args.test_frac)
    if not 0 < n_test < n:
        raise SystemExit(f"computed n_test={n_test} out of range for {n} images")

    rng = random.Random(args.seed)
    shuffled = images[:]            # sorted base -> deterministic
    rng.shuffle(shuffled)
    test = set(shuffled[:n_test])

    rows = [(name, specimen_of(name), "test" if name in test else "reference")
            for name in images]     # written in stable sorted order

    n_ref = sum(r[2] == "reference" for r in rows)
    n_test = sum(r[2] == "test" for r in rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "specimen", "role"])
        w.writerows(rows)

    # ---- materialize physical folders (copy by default, or symlink) ----
    role_dirs = {}
    if args.materialize:
        for role in ("reference", "test"):
            d = out_dir / role
            if d.exists():
                shutil.rmtree(d)        # clean re-create so re-runs don't leave stale files
            d.mkdir(parents=True)
            role_dirs[role] = d
        for name, _spec, role in rows:
            src = args.img_dir / name
            dst = role_dirs[role] / name
            if args.link:
                dst.symlink_to(os.path.relpath(src, dst.parent))
            else:
                shutil.copy2(src, dst)

    # ---- summary ----
    print(f"[{split_name}] Total: {n} images   seed={args.seed}   test={n_test}/{n} ({n_test/n:.4f})")
    print(f"  reference (fine-tuning): {n_ref}")
    print(f"  test (held out):         {n_test}")
    print(f"  wrote: {manifest.relative_to(REPO)}\n")

    by_spec = defaultdict(lambda: {"reference": 0, "test": 0})
    for name, spec, role in rows:
        by_spec[spec][role] += 1
    print(f"{'specimen':<10}{'ref':>5}{'test':>6}")
    for spec in sorted(by_spec):
        c = by_spec[spec]
        print(f"{spec:<10}{c['reference']:>5}{c['test']:>6}")

    if args.materialize:
        how = "symlinked" if args.link else "copied"
        print(f"\n{how} images into folders:")
        print(f"  {role_dirs['reference'].relative_to(REPO)}/  ({n_ref} images)")
        print(f"  {role_dirs['test'].relative_to(REPO)}/  ({n_test} images)")

    print("\nTEST SET (held out):")
    for name, spec, role in rows:
        if role == "test":
            print(f"  {name}")


if __name__ == "__main__":
    main()
