"""Score patches the model has NEVER seen, one fold at a time.

The 5-model average on the web page is not an unseen test: every patient
in IntrA was in the training set of four of the five models. The honest
unseen test is per fold - use only that fold's checkpoint on patches from
the patients that fold held out.

This script does exactly that:
  1. rebuilds the same patient-grouped 5-fold split train.py used
     (same seed, same code path)
  2. picks a few held-out aneurysm patches and healthy patches per fold,
     from different patients
  3. scores each patch with its OWN fold checkpoint only
  4. also records what the web page would say (average of the 5 models),
     clearly marked as optimistic for that file
  5. copies the picked .obj files into one folder and writes a table

Usage:
    python3 unseen_demo.py --npz data/intra_points.npz --root data/IntrA \
        --ckpt-dir model1-results-20261129-2342
"""

import argparse
import csv
import os
import shutil

import numpy as np
import torch

from predict import cloud_from_obj, load_model
from prepare_intra import SOURCES, patient_of
from train import make_folds, predict_probs


def walk_names(root):
    """The same folder walk prepare_intra.py uses, so index i matches."""
    names = []
    for rel, _label in SOURCES:
        folder = os.path.join(root, rel)
        if not os.path.isdir(folder):
            continue
        for dirpath, _dirs, files in os.walk(folder):
            for name in sorted(files):
                if name.lower().endswith(".obj"):
                    names.append(os.path.join(dirpath, name))
    return names


def pick(idx, labels, patients, k):
    """First k items from idx, one per patient, so the demo is varied."""
    seen, out = set(), []
    for i in sorted(idx, key=lambda j: (patients[j], j)):
        if patients[i] in seen:
            continue
        seen.add(patients[i])
        out.append(i)
        if len(out) >= k:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--root", required=True, help="the IntrA folder")
    ap.add_argument("--ckpt-dir", required=True, help="folder with model1fold*.pt")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7,
                    help="must match the training run (default 7)")
    ap.add_argument("--n-each", type=int, default=4,
                    help="patches per class per fold")
    ap.add_argument("--tta", type=int, default=8)
    ap.add_argument("--out-dir", default="unseen_patches")
    args = ap.parse_args()

    d = np.load(args.npz, allow_pickle=False)
    y = d["labels"].astype(np.int64)
    patients = d["patients"].astype(str)

    # ---- map sample index -> .obj file -------------------------------
    if "names" in d.files:
        names = [os.path.join(args.root, str(n)) if not os.path.isabs(str(n))
                 else str(n) for n in d["names"]]
        if not os.path.exists(names[0]):
            names = walk_names(args.root)
    else:
        names = walk_names(args.root)
    if len(names) != len(y):
        raise SystemExit(f"found {len(names)} .obj files but the npz has {len(y)} "
                         f"patches - check --root")
    derived = np.array([patient_of(n) for n in names])
    if not np.array_equal(derived, patients):
        bad = int((derived != patients).sum())
        raise SystemExit(f"file order does not match the npz ({bad} patient ids "
                         f"differ) - re-run prepare_intra.py on this folder")
    print(f"{len(y)} patches, {len(set(patients))} patients, "
          f"{int(y.sum())} aneurysm - file order matches the npz")

    # ---- same split as training --------------------------------------
    folds = make_folds(patients, y, args.folds, args.seed, by_group=True)

    # ---- load the five fold checkpoints once -------------------------
    ckpts = []
    for k in range(args.folds):
        want = f"fold{k + 1}"
        hits = sorted(
            os.path.join(args.ckpt_dir, f) for f in os.listdir(args.ckpt_dir)
            if f.endswith(".pt") and want in f and f"fold{k + 2}" not in f)
        if not hits:
            raise SystemExit(f"no checkpoint for fold {k + 1} in {args.ckpt_dir}")
        model, ck_args, in_ch = load_model(hits[0])
        ckpts.append({"path": hits[0], "model": model, "channels": in_ch,
                      "args": ck_args})
        print(f"  fold {k + 1}: {os.path.basename(hits[0])} "
              f"({ck_args.get('model')}, {in_ch} channels)")

    def score(model, in_ch, path):
        cloud = cloud_from_obj(path, with_normals=(in_ch == 6))
        probs = predict_probs(model, torch.tensor(cloud[None]),
                              np.zeros(1), "cpu", args.tta, args.seed)
        return float(probs[0])

    # ---- pick patches and score them ---------------------------------
    os.makedirs(args.out_dir, exist_ok=True)
    rows = []
    for k, (_tr, va) in enumerate(folds):
        ane = [i for i in va if y[i] == 1]
        hea = [i for i in va if y[i] == 0]
        print(f"\nfold {k + 1}: {len(va)} held-out patches "
              f"({len(ane)} aneurysm, {len(set(patients[va]))} patients)")
        chosen = ([("aneurysm", i) for i in pick(ane, y, patients, args.n_each)] +
                  [("healthy", i) for i in pick(hea, y, patients, args.n_each)])
        for label_name, i in chosen:
            tag = "ane" if y[i] == 1 else "hea"
            dst = os.path.join(args.out_dir,
                               f"f{k + 1}_{tag}_{os.path.basename(names[i])}")
            shutil.copy(names[i], dst)
            s_fold = score(ckpts[k]["model"], ckpts[k]["channels"], names[i])
            s_page = float(np.mean([
                score(c["model"], c["channels"], names[i]) for c in ckpts]))
            rows.append({
                "file": os.path.basename(dst),
                "source_file": os.path.basename(names[i]),
                "patient": patients[i],
                "fold": k + 1,
                "true_label": label_name,
                "score_own_fold_only": round(s_fold, 4),
                "score_page_avg5": round(s_page, 4),
            })
            print(f"  {os.path.basename(dst):<46} {label_name:<9} "
                  f"own-fold {s_fold:.3f}   page-avg {s_page:.3f}")

    # ---- summary ------------------------------------------------------
    hits = sum((r["score_own_fold_only"] >= 0.5) == (r["true_label"] == "aneurysm")
               for r in rows)
    ane_s = [r["score_own_fold_only"] for r in rows if r["true_label"] == "aneurysm"]
    hea_s = [r["score_own_fold_only"] for r in rows if r["true_label"] == "healthy"]
    print("\n=== summary: each patch scored ONLY by the model that never "
          "saw its patient ===")
    print(f"patches: {len(rows)} ({len(ane_s)} aneurysm, {len(hea_s)} healthy), "
          f"{args.folds} folds, TTA {args.tta}")
    print(f"hit rate at threshold 0.5: {hits}/{len(rows)} = "
          f"{100 * hits / len(rows):.0f}%")
    print(f"mean score: aneurysm {np.mean(ane_s):.3f}, "
          f"healthy {np.mean(hea_s):.3f}")
    page_hits = sum((r["score_page_avg5"] >= 0.5) == (r["true_label"] == "aneurysm")
                    for r in rows)
    print(f"same patches on the web page (average of 5 models): "
          f"{page_hits}/{len(rows)} = {100 * page_hits / len(rows):.0f}% "
          f"- optimistic, four of the five models saw those patients")

    csv_path = os.path.join(args.out_dir, "unseen_scores.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nfiles and table saved in {os.path.abspath(args.out_dir)}")
    print("upload any of those .obj files to the web page to see it live.")


if __name__ == "__main__":
    main()
