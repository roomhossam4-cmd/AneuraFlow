"""Generate synthetic vessel point clouds for a runnable demo.

Each sample is a curved tube. Aneurysm samples get a local bulge in the
radius (a simple stand-in for a saccular aneurysm). The geometry here is
deliberately simple: it proves the pipeline (data -> model -> metrics)
runs end-to-end. It is NOT medical data and a good score on it means
nothing clinically.

Usage:
    python3 synthdata.py --out data/synth
"""

import argparse
import os

import numpy as np


def make_vessel(rng, n_points, aneurysm):
    """Return (n_points, 3) point cloud of one synthetic vessel."""
    # Centerline: gentle curve in 3D.
    t = np.linspace(0, 1, 200)
    bend = rng.uniform(0.5, 2.0)
    phase = rng.uniform(0, 2 * np.pi)
    cx = t * 10.0
    cy = bend * np.sin(2 * np.pi * t + phase)
    cz = bend * np.cos(np.pi * t + phase) * 0.5

    # Radius: base tube, with optional smooth bulge at a random spot.
    r0 = rng.uniform(0.8, 1.2)
    radius = np.full_like(t, r0)
    if aneurysm:
        center = rng.uniform(0.3, 0.7)
        width = rng.uniform(0.05, 0.12)
        bulge = rng.uniform(1.2, 2.2) * r0
        radius = radius + bulge * np.exp(-((t - center) ** 2) / (2 * width**2))
    else:
        # Healthy vessels still vary a little so the task is not trivial.
        wobble = rng.uniform(0.05, 0.15) * r0
        radius = radius + wobble * np.sin(6 * np.pi * t + phase)

    # Surface points around the centerline.
    tt = rng.uniform(0, 1, n_points)
    theta = rng.uniform(0, 2 * np.pi, n_points)
    idx = (tt * (len(t) - 1)).astype(int)
    r = radius[idx] * np.sqrt(rng.uniform(0.85, 1.0, n_points))
    x = np.interp(tt, t, cx)
    y = np.interp(tt, t, cy) + r * np.cos(theta)
    z = np.interp(tt, t, cz) + r * np.sin(theta)
    pts = np.stack([x, y, z], axis=1)
    # Approximate outward normals: radial direction around the tube axis.
    nrm = np.stack([np.zeros(n_points), np.cos(theta), np.sin(theta)], axis=1)
    pts += rng.normal(0, 0.02, pts.shape)  # measurement-ish noise
    clouds = np.concatenate([pts, nrm], axis=1)
    return clouds.astype(np.float32)


def normalize(pts):
    """Center and scale xyz to a unit sphere; normals pass through."""
    xyz = pts[:, :3] - pts[:, :3].mean(axis=0, keepdims=True)
    scale = np.linalg.norm(xyz, axis=1).max()
    out = pts.copy()
    out[:, :3] = xyz / max(scale, 1e-8)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--n-healthy", type=int, default=300)
    ap.add_argument("--n-aneurysm", type=int, default=120)
    ap.add_argument("--points", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    clouds, labels, patients = [], [], []
    # Synthetic "patients": 1-3 vessels each, so the grouped split has
    # something real to separate (vessels from one patient share a seed
    # offset, like vessels from one scan would).
    made = {"healthy": 0, "aneurysm": 0}
    patient_id = 0
    totals = {"healthy": args.n_healthy, "aneurysm": args.n_aneurysm}
    while made["healthy"] < totals["healthy"] or made["aneurysm"] < totals["aneurysm"]:
        patient_id += 1
        for _ in range(rng.integers(1, 4)):
            if made["aneurysm"] < totals["aneurysm"] and (
                made["healthy"] >= totals["healthy"] or rng.random() < 0.35
            ):
                kind = "aneurysm"
            elif made["healthy"] < totals["healthy"]:
                kind = "healthy"
            else:
                break
            pts = make_vessel(rng, args.points, kind == "aneurysm")
            clouds.append(normalize(pts))
            labels.append(1 if kind == "aneurysm" else 0)
            patients.append(f"P{patient_id:04d}")
            made[kind] += 1

    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, "points.npz")
    np.savez_compressed(
        out,
        points=np.stack(clouds).astype(np.float32),
        labels=np.array(labels, dtype=np.int64),
        patients=np.array(patients),
    )
    print(f"saved {out}: {len(labels)} vessels "
          f"({sum(labels)} aneurysm), {patient_id} synthetic patients")


if __name__ == "__main__":
    main()
