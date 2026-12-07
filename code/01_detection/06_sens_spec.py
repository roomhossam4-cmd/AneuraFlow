"""Exact sensitivity / specificity at threshold 0.5 over ALL patches, honest.

Every patch is scored ONLY by the fold checkpoint whose training never saw
that patch's patient (same patient-grouped split as train.py: same seed,
same make_folds call). So all 2025 numbers are out-of-fold.

Prints, per fold and pooled:
  TP / FN / TN / FP, sensitivity, specificity, precision, ROC-AUC
at threshold 0.5 (the honest, fixed one), and again at the Youden
threshold, which is TUNED ON THE SAME DATA it is scored on, so it is
optimistic and marked that way.

Reads the npz only (the points are already in it), so no IntrA folder is
needed. Writes sens_spec.json and sens_spec_scores.csv.

Usage:
    python3 sens_spec.py --npz data/intra_points.npz --ckpt-dir model1-results-XXXX
"""

import argparse
import csv
import json
import os

import numpy as np
import torch

from predict import load_model
from train import make_folds, predict_probs, roc_auc


def counts(p, y, thr):
    pred = p >= thr
    tp = int((pred & (y == 1)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    fp = int((pred & (y == 0)).sum())
    return tp, fn, tn, fp


def rates(tp, fn, tn, fp):
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    return sens, spec, prec


def youden_threshold(p, y):
    cands = np.unique(p)
    best_j, best_t = -2.0, 0.5
    npos, nneg = (y == 1).sum(), (y == 0).sum()
    for t in cands:
        tp, fn, tn, fp = counts(p, y, t)
        j = tp / max(npos, 1) + tn / max(nneg, 1) - 1
        if j > best_j:
            best_j, best_t = j, float(t)
    return best_t


def block(name, p, y, thr, note=""):
    tp, fn, tn, fp = counts(p, y, thr)
    sens, spec, prec = rates(tp, fn, tn, fp)
    row = {"name": name, "threshold": round(float(thr), 4), "TP": tp, "FN": fn,
           "TN": tn, "FP": fp, "sensitivity": sens, "specificity": spec,
           "precision": prec, "n": int(len(y)), "n_aneurysm": int((y == 1).sum())}
    print(f"  {name:<8} thr {thr:.3f}  TP {tp:4d} FN {fn:4d} TN {tn:4d} FP {fp:4d}"
          f" | sens {100*sens:5.1f}%  spec {100*spec:5.1f}%  prec {100*prec:5.1f}%"
          + note)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7,
                    help="must match the training run (default 7)")
    ap.add_argument("--tta", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out-dir", default="sens_spec_out")
    args = ap.parse_args()

    d = np.load(args.npz, allow_pickle=False)
    X = d["points"].astype(np.float32)
    y = d["labels"].astype(np.int64)
    pat = d["patients"].astype(str)
    names = d["names"].astype(str) if "names" in d.files else np.array(
        [str(i) for i in range(len(y))])
    print(f"{len(y)} patches, {int(y.sum())} aneurysm, {len(set(pat))} patients, "
          f"{X.shape[2]} channels in the npz")

    folds = make_folds(pat, y, args.folds, args.seed, by_group=True)
    scores = np.full(len(y), np.nan)
    fold_of = np.zeros(len(y), dtype=int)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    for k, (tr, va) in enumerate(folds):
        want = f"fold{k + 1}"
        hits = sorted(os.path.join(args.ckpt_dir, f)
                      for f in os.listdir(args.ckpt_dir)
                      if f.endswith(".pt") and want in f and f"fold{k + 2}" not in f)
        if not hits:
            raise SystemExit(f"no checkpoint for fold {k + 1} in {args.ckpt_dir}")
        model, ck_args, in_ch = load_model(hits[0], dev)
        if in_ch != X.shape[2]:
            X_use = X[:, :, :in_ch]
        else:
            X_use = X
        if set(pat[tr]) & set(pat[va]):
            raise SystemExit("split leaks - stop")
        print(f"fold {k + 1}: {os.path.basename(hits[0])} "
              f"({ck_args.get('model')}, {in_ch}ch) scoring {len(va)} held-out "
              f"patches from {len(set(pat[va]))} patients ...", flush=True)
        for s in range(0, len(va), args.batch):
            idx = va[s:s + args.batch]
            scores[idx] = predict_probs(model, X_use[idx], y[idx], dev,
                                        args.tta, args.seed)
        fold_of[va] = k + 1

    if np.isnan(scores).any():
        raise SystemExit("some patches were not scored - folds do not cover "
                         "the data; check --seed/--folds")

    out = {"tta": args.tta, "folds": [], "pooled": {}}
    mean_aucs = []
    print("\n=== threshold 0.5 (fixed, honest) ===")
    for k in range(1, args.folds + 1):
        m = fold_of == k
        row = block(f"fold {k}", scores[m], y[m], 0.5)
        row["roc_auc"] = roc_auc(scores[m], y[m])
        mean_aucs.append(row["roc_auc"])
        out["folds"].append({"fold": k, "at_0.5": row})
    pooled = block("POOLED", scores, y, 0.5)
    out["pooled"]["at_0.5"] = pooled

    print("\n=== ROC-AUC cross-check ===")
    for k, a in enumerate(mean_aucs, 1):
        print(f"  fold {k}: {a:.3f}")
    print(f"  mean over folds: {np.mean(mean_aucs):.3f} +/- {np.std(mean_aucs):.3f}"
          f"   (compare with the known 0.981 +/- 0.004)")
    pooled_auc = roc_auc(scores, y)
    print(f"  pooled over all {len(y)}: {pooled_auc:.3f} "
          f"(scores from 5 different models mixed, so it can differ a little)")
    out["roc_auc_mean_folds"] = float(np.mean(mean_aucs))
    out["roc_auc_std_folds"] = float(np.std(mean_aucs))
    out["roc_auc_pooled"] = pooled_auc

    print("\n=== Youden threshold - OPTIMISTIC: the threshold is picked on the "
          "same patches it is scored on ===")
    tag = "  [tuned on same data]"
    for k in range(1, args.folds + 1):
        m = fold_of == k
        t = youden_threshold(scores[m], y[m])
        row = block(f"fold {k}", scores[m], y[m], t, tag)
        out["folds"][k - 1]["at_youden_optimistic"] = row
    t = youden_threshold(scores, y)
    out["pooled"]["at_youden_optimistic"] = block("POOLED", scores, y, t, tag)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "sens_spec.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(args.out_dir, "sens_spec_scores.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "patient", "fold", "label", "score_own_fold"])
        for i in range(len(y)):
            w.writerow([names[i], pat[i], fold_of[i], int(y[i]), f"{scores[i]:.5f}"])
    print(f"\nsaved to {os.path.abspath(args.out_dir)}")
    print("Reminder: patch-level, IntrA only, research benchmark - not a "
          "diagnostic accuracy.")


if __name__ == "__main__":
    main()
