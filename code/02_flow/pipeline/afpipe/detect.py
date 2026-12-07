"""Stage 1: aneurysm detection on a vessel surface, patch by patch.

The detector is AneuraFlow Model 1 (PointNet++ tiny, written from scratch in
this project, trained on IntrA-shaped patches). This module does NOT retrain
anything: it cuts patches out of a real case, preprocesses them exactly the
way Model 1 was trained, and reports the patch scores.

What a score means: an uncalibrated patch score, "this patch looks like the
aneurysm patches in IntrA". It is not a probability and not a diagnosis.

If no detector checkpoint is configured or found, the stage still runs and
returns a documented geometric fallback (surface protrusion), clearly marked
in the output, so the rest of the pipeline can be exercised. The report says
which of the two produced the region.
"""
import glob
import os
import sys

import numpy as np

MODEL1_DIR = os.environ.get("ANEURAFLOW_MODEL1",
                            os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
                                os.path.abspath(__file__)))), "01_detection"))


def _fps(x, m, seed=0):
    """Farthest-point sampling of m centres from x."""
    n = len(x)
    idx = np.zeros(m, dtype=int)
    d = np.full(n, 1e18)
    cur = int(np.argmin(np.linalg.norm(x - x.mean(0), axis=1)))
    for i in range(m):
        idx[i] = cur
        d = np.minimum(d, ((x - x[cur]) ** 2).sum(1))
        cur = int(np.argmax(d))
    return idx


def _pca_normals(pts, k=16):
    from scipy.spatial import cKDTree
    k = min(k, len(pts) - 1)
    _, nn = cKDTree(pts).query(pts, k=k)
    nb = pts[nn]                                     # (N, k, 3)
    nb = nb - nb.mean(1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    w, v = np.linalg.eigh(cov)
    nrm = v[:, :, 0]
    return nrm / (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12)


def _load_detector(ckpt_dir):
    if not ckpt_dir or not os.path.isdir(ckpt_dir):
        return None
    cks = sorted(glob.glob(os.path.join(ckpt_dir, "*.pt")))
    if not cks:
        return None
    if MODEL1_DIR not in sys.path:
        sys.path.insert(0, MODEL1_DIR)
    import torch
    from predict import load_model
    models = []
    for p in cks:
        m, args, in_ch = load_model(p)
        models.append((os.path.basename(p), m, in_ch))
    return models


def _score_patch(models, pts, seed, tta):
    """Score one patch: 1024 points + PCA normals, normalised, TTA-averaged."""
    import torch
    if MODEL1_DIR not in sys.path:
        sys.path.insert(0, MODEL1_DIR)
    from prepare_intra import normalize
    from train import predict_probs
    rng = np.random.default_rng(seed)
    if len(pts) > 1024:
        pts = pts[rng.choice(len(pts), 1024, replace=False)]
    elif len(pts) < 1024:
        pts = pts[rng.choice(len(pts), 1024, replace=True)]
    nrm = _pca_normals(pts)
    p = normalize(pts)
    out = []
    for name, model, in_ch in models:
        cloud = np.concatenate([p, nrm], 1) if in_ch == 6 else p
        pr = predict_probs(model, torch.tensor(cloud[None].astype(np.float32)),
                           np.zeros(1), "cpu", tta, seed)
        out.append({"checkpoint": name, "score": float(pr[0])})
    sc = [o["score"] for o in out]
    return float(np.mean(sc)), float(np.std(sc)) if len(sc) > 1 else 0.0, out


def _geometric_fallback(surface, centres, radius):
    """Documented fallback when no detector weights exist.

    Score = local outward protrusion: for each centre, the mean distance of its
    neighbourhood from the plane fitted through the neighbourhood, divided by
    the neighbourhood radius. A bulge scores high, a straight tube scores low.
    This is a shape statistic, not a trained detector.
    """
    from scipy.spatial import cKDTree
    tree = cKDTree(surface)
    scores = []
    for c in centres:
        idx = tree.query_ball_point(c, radius)
        if len(idx) < 20:
            scores.append(0.0)
            continue
        p = surface[idx] - surface[idx].mean(0)
        w, v = np.linalg.eigh(p.T @ p / len(p))
        scores.append(float(np.sqrt(max(w[0], 0) / (np.sqrt(max(w[2], 0)) + 1e-12))))
    return np.asarray(scores)


def run(cfg, case):
    d = cfg["detect"]
    surface = case["wall"] if case["wall"] is not None else case["fluid"]
    radius = float(d.get("patch_radius_mm", 4.0))
    n_patches = int(d.get("n_patches", 24))
    seed = int(d.get("seed", 7))
    tta = int(d.get("tta", 8))

    centres_idx = _fps(surface, min(n_patches, len(surface)))
    centres = surface[centres_idx]
    from scipy.spatial import cKDTree
    tree = cKDTree(surface)

    models = _load_detector(d.get("ckpt_dir"))
    patches = []
    if models is not None:
        for i, c in enumerate(centres):
            idx = tree.query_ball_point(c, radius)
            if len(idx) < 64:
                idx = tree.query(c, k=min(256, len(surface)))[1]
            pts = surface[np.asarray(idx)]
            s, sd, per = _score_patch(models, pts, seed + i, tta)
            patches.append({"patch": i, "centre_mm": [round(float(x), 3) for x in c],
                            "n_points": int(len(pts)), "score": round(s, 4),
                            "score_sd": round(sd, 4), "per_model": per})
        mode = "model1_pointnet2"
    else:
        sc = _geometric_fallback(surface, centres, radius)
        for i, c in enumerate(centres):
            patches.append({"patch": i, "centre_mm": [round(float(x), 3) for x in c],
                            "n_points": int(len(tree.query_ball_point(c, radius))),
                            "score": round(float(sc[i]), 4), "score_sd": 0.0,
                            "per_model": []})
        mode = "geometric_fallback_protrusion"

    best = max(patches, key=lambda p: p["score"])
    region = dict(centre_mm=best["centre_mm"], radius_mm=radius,
                  patch_index=best["patch"])
    prov = []
    if models is not None:
        import torch as _t
        for p in sorted(glob.glob(os.path.join(d["ckpt_dir"], "*.pt"))):
            try:
                a = _t.load(p, map_location="cpu", weights_only=False).get("args", {}) or {}
            except Exception:
                a = {}
            prov.append({"checkpoint": os.path.basename(p),
                         "model": a.get("model"), "epochs": a.get("epochs"),
                         "trained_on": a.get("data"),
                         "note": "checkpoint provenance read from the file itself"})
    return dict(mode=mode, patches=patches, best=best, region=region,
                detector_checkpoints=prov,
                case_score=best["score"],
                n_patches=len(patches),
                detector_note=("AneuraFlow Model 1 (PointNet++ tiny, trained from "
                               "scratch on IntrA-shaped patches); uncalibrated patch score"
                               if models is not None else
                               "no Model 1 checkpoint found - geometric protrusion "
                               "fallback used, NOT a trained detector"))
