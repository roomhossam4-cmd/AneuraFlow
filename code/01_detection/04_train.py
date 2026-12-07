"""Train and evaluate the Model 1 detector on a points.npz file.

Splits:
  --split-mode patient (default, the honest one): all vessels from one
      patient id stay on one side. The headline number.
  --split-mode segment: random per-segment split like the IntrA paper's
      official fileSplit folds. THIS LEAKS: segments cut from the same
      patient's scan appear in train and validation, so scores are
      inflated. Provided only to compare with the paper's published
      table. Never quote it as the model's performance.

With --folds K>1 this becomes K-fold cross-validation (grouped by
patient, or per-segment in leaky mode): every item is in validation
exactly once; you get mean +/- std across folds.

Other options: --tta N averages validation predictions over N random
rotations (cheap, fair boost). --ensemble E trains E models with
different seeds per split and averages their probabilities (costs E x
time). --no-normals drops the normal channels if the npz has them.

Usage:
    python3 train.py --data data/intra_points.npz --epochs 100 --tta 8
    python3 train.py --data data/intra_points.npz --epochs 60 --folds 5 --tta 8
    python3 train.py --data data/intra_points.npz --split-mode segment --epochs 60 --folds 5
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn


def make_model(name, in_ch):
    if name == "pointnet":
        from pointnet import PointNetTiny
        return PointNetTiny(in_ch=in_ch)
    if name == "pointnet2":
        from pointnet2 import PointNet2Tiny
        return PointNet2Tiny(in_ch=in_ch)
    raise ValueError(f"unknown model {name}")


def random_rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def augment(pts, rng):
    """Random rotation (xyz and normals), slight scale (xyz), jitter."""
    q = random_rotation(rng)
    out = pts.copy()
    out[:, :3] = pts[:, :3] @ q
    if pts.shape[1] > 3:
        out[:, 3:6] = pts[:, 3:6] @ q
    out[:, :3] *= rng.uniform(0.9, 1.1)
    out[:, :3] += rng.normal(0, 0.01, (len(pts), 3))
    return out


def roc_auc(scores, labels):
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def pr_auc(scores, labels):
    order = np.argsort(-scores, kind="mergesort")
    lab = labels[order]
    tp = np.cumsum(lab == 1)
    fp = np.cumsum(lab == 0)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / max((labels == 1).sum(), 1)
    prec = np.concatenate([[1.0], prec])
    rec = np.concatenate([[0.0], rec])
    return float(np.trapezoid(prec, rec))


def metric_pack(probs, y):
    """All metrics from one probability vector."""
    acc05 = float(np.mean((probs >= 0.5).astype(int) == y))
    # Youden threshold: best (sensitivity + specificity) on THIS val set.
    # Mildly optimistic because it is tuned on the same fold - treat as
    # "best achievable operating point", not a guarantee.
    thr = np.quantile(probs, np.linspace(0.01, 0.99, 99))
    tpr = [(probs[y == 1] >= t).mean() if (y == 1).any() else np.nan for t in thr]
    tnr = [(probs[y == 0] < t).mean() if (y == 0).any() else np.nan for t in thr]
    j = np.array(tpr) + np.array(tnr) - 1
    k = int(np.nanargmax(j))
    acc_youden = float(np.mean((probs >= thr[k]).astype(int) == y))
    neg = probs[y == 0]
    t90 = np.quantile(neg, 0.9) if len(neg) else 1.0
    sens90 = float(np.mean(probs[y == 1] >= t90)) if (y == 1).any() else float("nan")
    return {
        "roc_auc": roc_auc(probs, y),
        "pr_auc": pr_auc(probs, y),
        "accuracy_at_0.5": acc05,
        "accuracy_at_youden": acc_youden,
        "sensitivity_at_spec90": sens90,
        "n_val": int(len(y)),
        "n_val_aneurysm": int((y == 1).sum()),
    }


def predict_probs(model, X, y, device, tta, seed):
    """Average sigmoid probs over tta random rotations (1 = no TTA)."""
    if not torch.is_tensor(X):
        X = torch.tensor(X)
    rng = np.random.default_rng(seed)
    model.eval()
    probs = np.zeros(len(y))
    for r in range(max(tta, 1)):
        if r == 0:
            Xr = X
        else:
            q = torch.tensor(random_rotation(rng), dtype=torch.float32)
            Xr = X.clone()
            Xr[:, :, :3] = X[:, :, :3] @ q
            if X.shape[2] > 3:
                Xr[:, :, 3:6] = X[:, :, 3:6] @ q
        with torch.no_grad():
            logits = model(Xr.to(device)).cpu().numpy()
        probs += 1 / (1 + np.exp(-logits))
    return probs / max(tta, 1)


def train_one(args, Xtr, ytr, Xva, yva, device, tag):
    in_ch = Xtr.shape[2]
    rng = np.random.default_rng(args.seed)
    Xva_t = torch.tensor(Xva)
    member_aucs, ens_sum = [], np.zeros(len(yva))
    t0 = time.time()
    for e in range(args.ensemble):
        torch.manual_seed(args.seed + e)
        model = make_model(args.model, in_ch).to(device)
        n_pos, n_neg = int(ytr.sum()), int((ytr == 0).sum())
        pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

        def lr_factor(epoch):  # linear warmup then cosine decay
            if epoch <= args.warmup:
                return epoch / max(args.warmup, 1)
            t = (epoch - args.warmup) / max(args.epochs - args.warmup, 1)
            return 0.5 * (1 + np.cos(np.pi * t))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
        ens_tag = f"{tag}" + (f"/m{e + 1}" if args.ensemble > 1 else "")
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = rng.permutation(len(ytr))
            total, used = 0.0, 0
            for s in range(0, len(order), args.batch):
                idx = order[s : s + args.batch]
                if len(idx) < 2:
                    continue  # BatchNorm needs at least 2 samples
                xb = np.stack([augment(Xtr[i], rng) for i in idx]).astype(np.float32)
                xb = torch.tensor(xb, device=device)
                yb = torch.tensor(ytr[idx], dtype=torch.float32, device=device)
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
                used += len(idx)
            sched.step()
            if epoch == 1 and e == 0:
                per = time.time() - t0
                print(f"{tag} epoch 1 took {per:.0f}s -> ~{per * args.epochs * args.ensemble / 60:.0f} min for this split")
            # Ensemble member evaluation: average probs across members so far.
            if epoch % args.print_every == 0 or epoch == args.epochs:
                probs = predict_probs(model, Xva_t, yva, device, args.tta, args.seed)
                m = metric_pack(probs, yva)
                print(f"{ens_tag} epoch {epoch:3d}  loss {total/max(used,1):.4f}  "
                      f"val ROC-AUC {m['roc_auc']:.3f}  PR-AUC {m['pr_auc']:.3f}  "
                      f"acc@0.5 {m['accuracy_at_0.5']:.3f}")
        # End of member: score it at its FINAL epoch. The validation set is
        # only ever read for the printed diagnostics - it never picks a
        # checkpoint, so there is no best-epoch selection.
        ckpt = os.path.join(
            args.out_dir,
            f"model1_{args.run_name}{ens_tag.replace(' ', '_').replace('/', '_')}.pt")
        torch.save({"model": model.state_dict(), "args": vars(args)}, ckpt)
        probs = predict_probs(model, Xva_t, yva, device, args.tta, args.seed)
        ens_sum += probs
        member_aucs.append(metric_pack(probs, yva)["roc_auc"])

    m = metric_pack(ens_sum / args.ensemble, yva)
    m["member_roc_aucs"] = [round(a, 4) for a in member_aucs]
    m["eval"] = ("final epoch, mean of " f"{args.ensemble} members"
                 if args.ensemble > 1 else "final epoch")
    return m


def grouped_split(items, groups, labels, val_fraction, seed, by_group):
    rng = np.random.default_rng(seed)
    keys = np.array(sorted(set(groups))) if by_group else np.arange(len(items))
    rng.shuffle(keys)
    val_keys, val_count = set(), 0
    target = val_fraction * len(items)
    if by_group:
        counts = {g: int(np.sum(groups == g)) for g in keys}
        pos_g = [g for g in keys if np.any(labels[groups == g] == 1)]
        for g in pos_g[: max(1, len(pos_g) // 5)]:
            val_keys.add(g)
            val_count += counts[g]
        for g in keys:
            if val_count >= target:
                break
            if g not in val_keys:
                val_keys.add(g)
                val_count += counts[g]
        is_val = np.array([g in val_keys for g in groups])
    else:
        val_keys = set(keys[: max(1, int(round(target)))])
        is_val = np.array([i in val_keys for i in range(len(items))])
    return np.where(~is_val)[0], np.where(is_val)[0]


def make_folds(groups, labels, n_folds, seed, by_group):
    rng = np.random.default_rng(seed)
    keys = np.array(sorted(set(groups))) if by_group else np.arange(len(labels))
    rng.shuffle(keys)
    folds = [[] for _ in range(n_folds)]
    for i, g in enumerate(keys):
        folds[i % n_folds].append(g)
    out = []
    for f in folds:
        s = set(f)
        if by_group:
            is_val = np.array([g in s for g in groups])
        else:
            is_val = np.array([i in s for i in range(len(labels))])
        out.append((np.where(~is_val)[0], np.where(is_val)[0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="pointnet",
                    choices=["pointnet", "pointnet2"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--folds", type=int, default=1)
    ap.add_argument("--split-mode", default="patient",
                    choices=["patient", "segment"],
                    help="patient = honest grouped split (default); "
                         "segment = paper-style random split, LEAKY, "
                         "for comparison with the paper's table only")
    ap.add_argument("--tta", type=int, default=1,
                    help="validation-time rotation averaging (e.g. 8)")
    ap.add_argument("--ensemble", type=int, default=1,
                    help="models per split, probabilities averaged")
    ap.add_argument("--no-normals", action="store_true",
                    help="drop normal channels, train on xyz only")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--print-every", type=int, default=10)
    ap.add_argument("--run-name", default="main",
                    help="names the metrics/checkpoint files, so audit runs "
                         "do not overwrite your main results")
    ap.add_argument("--out-dir", default=".",
                    help="where metrics and checkpoints are written")
    ap.add_argument("--shuffle-labels", action="store_true",
                    help="SANITY CHECK: shuffle labels at random; the score "
                         "must collapse to about 0.5")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    d = np.load(args.data, allow_pickle=False)
    X = d["points"].astype(np.float32)
    if args.no_normals and X.shape[2] > 3:
        X = X[:, :, :3]
    y = d["labels"].astype(np.int64)
    patients = d["patients"].astype(str)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.shuffle_labels:
        y = np.random.default_rng(args.seed).permutation(y)
        print("!" * 60)
        print("SANITY CHECK: the labels were shuffled at random.")
        print("Validation ROC-AUC should now land near 0.5. A clearly")
        print("higher number means something leaks (split, cache, or code).")
        print("!" * 60)

    leaky = args.split_mode == "segment"
    print(f"device: {device} | model: {args.model} | channels: {X.shape[2]} | "
          f"{len(y)} vessels ({y.sum()} aneurysm), {len(set(patients))} patients")
    if leaky:
        print("!" * 60)
        print("LEAKY SEGMENT-LEVEL SPLIT - comparison with the paper only.")
        print("Segments from the same patient appear in train AND validation,")
        print("so these scores are inflated. Do NOT quote them as performance.")
        print("!" * 60)

    by_group = not leaky
    if args.folds <= 1:
        tr, va = grouped_split(np.arange(len(y)), patients, y,
                               args.val_fraction, args.seed, by_group)
        splits = [("split", tr, va)]
    else:
        splits = [(f"fold{k + 1}", tr, va) for k, (tr, va) in enumerate(
            make_folds(patients, y, args.folds, args.seed, by_group))]

    results = []
    for tag, tr, va in splits:
        print(f"{tag}: train {len(tr)} ({y[tr].sum()} aneurysm"
              + (f", {len(set(patients[tr]))} patients" if by_group else "")
              + f") | val {len(va)} ({y[va].sum()} aneurysm"
              + (f", {len(set(patients[va]))} patients" if by_group else "")
              + ")")
        m = train_one(args, X[tr], y[tr], X[va], y[va], device, tag)
        m["split"] = tag
        results.append(m)
        print(f"{tag} done: ROC-AUC {m['roc_auc']:.3f} ({m['eval']})  "
              f"acc@youden {m['accuracy_at_youden']:.3f}")

    summary = {"splits": results,
               "split_mode": args.split_mode,
               "model": args.model,
               "tta": args.tta,
               "ensemble": args.ensemble,
               "channels": int(X.shape[2]),
               "labels_shuffled": bool(args.shuffle_labels),
               "metric_note": ("roc_auc etc. are measured at the FINAL "
                               "epoch, no best-epoch selection; "
                               "accuracy_at_youden and "
                               "sensitivity_at_spec90 tune their threshold "
                               "on the same val fold (mildly optimistic)")}
    if leaky:
        summary["warning"] = ("LEAKY segment-level split, comparison with "
                              "the IntrA paper only - do not quote as "
                              "model performance")
    if len(results) > 1:
        print("\n=== cross-validation summary (mean +/- std over folds) ===")
        for key in ["roc_auc", "pr_auc", "accuracy_at_0.5",
                    "accuracy_at_youden", "sensitivity_at_spec90"]:
            vals = [r[key] for r in results if r[key] == r[key]]
            summary[f"{key}_mean"] = float(np.mean(vals))
            summary[f"{key}_std"] = float(np.std(vals))
            print(f"{key}: {summary[f'{key}_mean']:.3f} "
                  f"+/- {summary[f'{key}_std']:.3f}")

    metrics_path = os.path.join(
        args.out_dir,
        "metrics.json" if args.run_name == "main"
        else f"metrics_{args.run_name}.json")
    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"metrics written to {metrics_path}")
    print("NOTE: research/education model. Scores on IntrA are a benchmark")
    print("on this dataset only, NOT clinical accuracy.")


if __name__ == "__main__":
    main()
