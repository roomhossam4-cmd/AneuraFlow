"""Shortcut audit: can trivial geometry alone tell the classes apart?

If a model gets a high score on IntrA, the first question is whether it
learned the aneurysm shape or just a coarse property of how the dataset
was cut (how long the segment is, how much of the bounding box it fills,
how radial the normals are, ...). This script measures that directly:

  * it computes ~20 trivial features per point cloud (no learning)
  * it reports the ROC-AUC of every single feature on its own
  * it fits a plain logistic regression on all of them, with the same
    patient-grouped 5-fold split, and reports the AUC
  * it repeats that with shuffled labels (control: should be ~0.5)
  * with --root it also reads the .obj meshes and reports vertex/face
    counts, surface area, size and boundary-edge fraction per source

Nothing here trains a neural network, so it runs in under a minute on
the npz alone.

Usage:
    python3 check_shortcuts.py --data data/intra_points.npz
    python3 check_shortcuts.py --data data/intra_points.npz --root data/IntrA
"""

import argparse
import os

import numpy as np

from train import make_folds, roc_auc


# ---------------------------------------------------------------- features
def cloud_features(cloud):
    """Trivial descriptors of one point cloud (xyz + optional normals)."""
    xyz = cloud[:, :3].astype(np.float64)
    r = np.linalg.norm(xyz, axis=1)
    r = r / max(r.max(), 1e-8)
    ext = np.sort(xyz.max(0) - xyz.min(0))[::-1]      # descending
    f = {
        "r_mean": r.mean(),
        "r_std": r.std(),
        "r_p10": np.quantile(r, 0.1),
        "r_p50": np.quantile(r, 0.5),
        "r_p90": np.quantile(r, 0.9),
        "r_hollow": float((r < 0.5).mean()),
        "ext_max": ext[0],
        "ext_mid": ext[1],
        "ext_min": ext[2],
        "elong": ext[0] / max(ext[1], 1e-6),
        "flat": ext[2] / max(ext[1], 1e-6),
        "fill": r.mean() / max(ext[0], 1e-6),
    }
    hist, _ = np.histogram(r, bins=8, range=(0.0, 1.0))
    for i, v in enumerate(hist / len(r)):
        f[f"rh{i}"] = float(v)
    if cloud.shape[1] >= 6:
        nrm = cloud[:, 3:6].astype(np.float64)
        rhat = xyz / np.maximum(r[:, None], 1e-8)
        dot = np.abs((nrm * rhat).sum(1))
        f["nradial_mean"] = dot.mean()
        f["nradial_std"] = dot.std()
        f["nabs_z"] = np.abs(nrm[:, 2]).mean()
        f["nlen_mean"] = np.linalg.norm(nrm, axis=1).mean()
    sub = xyz[np.linspace(0, len(xyz) - 1, min(256, len(xyz))).astype(int)]
    d2 = ((sub[:, None, :] - sub[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    f["nn_dist"] = float(np.sqrt(d2.min(1)).mean())
    return f


# ------------------------------------------------------- logistic regression
def fit_logreg(F, y, l2=1e-2, iters=30):
    """Newton's method; F must already be standardized."""
    n = len(y)
    Fb = np.hstack([F, np.ones((n, 1))])
    w = np.zeros(Fb.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(Fb @ w, -30, 30)))
        W = np.maximum(p * (1 - p), 1e-6)
        H = Fb.T @ (Fb * W[:, None]) + l2 * np.eye(len(w))
        g = Fb.T @ (p - y) + l2 * w
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-9:
            break
    return w


def logreg_cv(F, y, pat, folds_n, seed):
    folds = make_folds(pat, y, folds_n, seed, by_group=True)
    aucs = []
    for tr, va in folds:
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-9
        w = fit_logreg((F[tr] - mu) / sd, y[tr])
        pv = 1.0 / (1.0 + np.exp(-np.clip(
            np.hstack([(F[va] - mu) / sd, np.ones((len(va), 1))]) @ w,
            -30, 30)))
        aucs.append(roc_auc(pv, y[va]))
    return float(np.mean(aucs)), float(np.std(aucs)), aucs


# ----------------------------------------------------------- mesh features
def mesh_features(path):
    """Raw .obj statistics: resolution, size, area, open vs closed."""
    verts, edges, area = [], {}, 0.0
    with open(path, "r", errors="ignore") as fh:
        for line in fh:
            if line.startswith("v "):
                p = line.split()
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
                for k in range(1, len(idx) - 1):
                    tri = (idx[0], idx[k], idx[k + 1])
                    for a, b in ((tri[0], tri[1]), (tri[1], tri[2]),
                                 (tri[2], tri[0])):
                        key = (a, b) if a < b else (b, a)
                        edges[key] = edges.get(key, 0) + 1
                    v0, v1, v2 = (np.array(verts[i]) for i in tri)
                    area += 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0))
    V = np.array(verts)
    if len(V) == 0:
        return None
    ext = np.sort(V.max(0) - V.min(0))[::-1]
    n_edges = max(len(edges), 1)
    return {
        "n_verts": float(len(V)),
        "n_edges": float(len(edges)),
        "area": float(area),
        "size_max": float(ext[0]),
        "elong": float(ext[0] / max(ext[1], 1e-6)),
        "open_edges": float(sum(1 for c in edges.values() if c == 1) / n_edges),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--root", default=None,
                    help="optional IntrA folder; also reads the .obj meshes")
    ap.add_argument("--mesh-limit", type=int, default=400,
                    help="how many meshes to read when --root is given")
    args = ap.parse_args()

    d = np.load(args.data, allow_pickle=False)
    X = d["points"]
    y = d["labels"].astype(np.int64)
    pat = d["patients"].astype(str)
    src = (d["sources"].astype(str) if "sources" in d.files
           else np.array(["?"] * len(y)))
    print(f"{len(y)} clouds ({int(y.sum())} aneurysm), "
          f"{len(set(pat))} patients, {X.shape[2]} channels\n")

    rows = [cloud_features(c) for c in X]
    names = list(rows[0].keys())
    F = np.array([[r[k] for k in names] for r in rows], dtype=np.float64)

    # ---- single-feature AUC
    raw = [(names[i], roc_auc(F[:, i], y)) for i in range(len(names))]
    singles = sorted(((max(a, 1 - a), nm, a, a < 0.5) for nm, a in raw),
                     reverse=True)
    print("=== single trivial feature, separation on its own ===")
    for sep, nm, a, flipped in singles[:8]:
        tag = "  (flipped)" if flipped else ""
        print(f"  {nm:<14} {sep:.3f}{tag}")
    print("  1.0 = that one number alone separates the classes perfectly,")
    print("  0.5 = useless. (flipped) means the low values are the aneurysm.")
    print(f"  best single feature: {singles[0][1]} = {singles[0][0]:.3f}\n")

    # ---- logistic regression on all features, patient-grouped
    mean_auc, std_auc, fold_aucs = logreg_cv(F, y, pat, args.folds, args.seed)
    print("=== logistic regression on all trivial features "
          "(patient-grouped CV) ===")
    print(f"  AUC {mean_auc:.3f} +/- {std_auc:.3f}  "
          f"folds: {[round(a, 3) for a in fold_aucs]}")

    # ---- control: shuffled labels
    rng = np.random.default_rng(args.seed)
    sh_mean, sh_std, _ = logreg_cv(F, rng.permutation(y), pat,
                                   args.folds, args.seed)
    print(f"  control (labels shuffled): AUC {sh_mean:.3f} +/- {sh_std:.3f}")
    print("  anywhere in 0.40-0.60 is normal noise here; what matters is")
    print("  that it is nowhere near the real score.\n")

    # ---- per-source breakdown of the strongest features
    print("=== strongest features by source ===")
    print(f"  {'source':<22}{'n':>5}" +
          "".join(f"{nm:>14}" for _, nm, _, _ in singles[:3]))
    for s in sorted(set(src)):
        m = src == s
        line = f"  {s:<22}{int(m.sum()):>5}"
        for _, nm, _, _ in singles[:3]:
            i = names.index(nm)
            line += f"{F[m, i].mean():>14.3f}"
        print(line)

    # ---- optional raw mesh statistics
    if args.root:
        print("\n=== raw mesh statistics (from .obj files) ===")
        sources = [("generated/vessel", 0), ("generated/aneurysm", 1),
                   ("annotated/obj", 1)]
        mrows, mlab, msrc = [], [], []
        rng2 = np.random.default_rng(args.seed)
        for rel, lab in sources:
            folder = os.path.join(args.root, rel)
            if not os.path.isdir(folder):
                print(f"  skip missing {folder}")
                continue
            files = []
            for dp, _, fs in os.walk(folder):
                files += [os.path.join(dp, f) for f in sorted(fs)
                          if f.lower().endswith(".obj")]
            if len(files) > args.mesh_limit:
                files = list(rng2.choice(files, args.mesh_limit, replace=False))
            for p in files:
                mf = mesh_features(p)
                if mf:
                    mrows.append(mf)
                    mlab.append(lab)
                    msrc.append(rel)
        if mrows:
            mnames = list(mrows[0].keys())
            M = np.array([[r[k] for k in mnames] for r in mrows])
            mlab = np.array(mlab)
            msrc = np.array(msrc)
            print(f"  {len(mlab)} meshes read")
            print(f"  {'source':<22}{'n':>5}" +
                  "".join(f"{nm:>13}" for nm in mnames))
            for s in sorted(set(msrc)):
                m = msrc == s
                print(f"  {s:<22}{int(m.sum()):>5}" +
                      "".join(f"{M[m, i].mean():>13.1f}"
                              for i in range(len(mnames))))
            print("\n  single-mesh-feature separation (folder labels):")
            for i, nm in enumerate(mnames):
                a = roc_auc(M[:, i], mlab)
                tag = "  (flipped)" if a < 0.5 else ""
                print(f"    {nm:<12} {max(a, 1 - a):.3f}{tag}")

    print("\n=== how to read this ===")
    print("best single trivial feature is the one to look at first.")
    print("  >= 0.90 : the classes are almost separable by coarse geometry,")
    print("            so a high model score says more about how IntrA cut")
    print("            the segments than about aneurysm shape. Report it as")
    print("            a benchmark on this dataset, not as detection skill.")
    print("  0.70-0.90: some shortcut signal exists; compare it with the")
    print("            model score before making any claim.")
    print("  <= 0.70 : trivial geometry does not solve it; the model is")
    print("            using local shape, which is the intended signal.")
    print("The shuffled-label control must land near 0.5 - if it does not,")
    print("the feature code or the AUC code has a bug.")


if __name__ == "__main__":
    main()
