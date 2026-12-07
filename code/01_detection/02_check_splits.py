"""Audit the folds: prove no patient leaks from train into validation.

This re-runs the exact same split code that train.py uses (same seed and
fold count) and then checks every fold for three things:

  1. patient ids: no AN<number> may appear in both train and val
  2. exact duplicate clouds: no identical point cloud on both sides
  3. patient id parsing: how many ids did not match AN<number> (those
     fall back to the file name, which makes grouping weaker)

It prints PASS/FAIL per fold. It does not train anything, so it takes
seconds.

Usage:
    python3 check_splits.py --data data/intra_points.npz --folds 5
"""

import argparse
import hashlib
import re

import numpy as np

from train import make_folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    d = np.load(args.data, allow_pickle=False)
    X = d["points"]
    y = d["labels"].astype(np.int64)
    pat = d["patients"].astype(str)

    bad = sorted({p for p in pat if not re.fullmatch(r"AN\d+", p)})
    print(f"{len(y)} vessels, {int(y.sum())} aneurysm, "
          f"{len(set(pat))} patient ids, {X.shape[2]} channels")
    print(f"patient ids that are not AN<number>: {len(bad)}")
    if bad:
        print("  examples:", bad[:8])
        print("  -> these are grouped by file name, so grouping is weaker "
              "for them")

    # identical-cloud check (catches the same file appearing twice)
    hashes = np.array([hashlib.md5(np.ascontiguousarray(x)).hexdigest()
                       for x in X])

    folds = make_folds(pat, y, args.folds, args.seed, by_group=True)
    all_ok = True
    for k, (tr, va) in enumerate(folds, 1):
        overlap = sorted(set(pat[tr]) & set(pat[va]))
        dup = set(hashes[tr]) & set(hashes[va])
        ok = not overlap and not dup
        all_ok &= ok
        print(f"\nfold {k}: train {len(tr)} ({int(y[tr].sum())} ane, "
              f"{len(set(pat[tr]))} patients) | "
              f"val {len(va)} ({int(y[va].sum())} ane, "
              f"{len(set(pat[va]))} patients)")
        print(f"  val prevalence: {y[va].mean():.3f}")
        print(f"  patient ids in both sides: {len(overlap)}"
              + (f" -> {overlap[:5]}" if overlap else "  [ok]"))
        print(f"  identical clouds in both sides: {len(dup)}"
              + ("  [ok]" if not dup else "  [FAIL]"))

    print("\n" + ("PASS: no patient and no duplicate cloud crosses a fold."
                  if all_ok else
                  "FAIL: see the lines above - the split leaks."))
    print("Note: this checks the split logic only. It says nothing about "
          "shortcut features; run check_shortcuts.py for that.")


if __name__ == "__main__":
    main()
