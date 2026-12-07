"""Convert IntrA .obj vessel meshes into a points.npz for train.py.

Expected input: the IntrA folder itself (the one that contains
generated/ and annotated/), using the dataset's real layout:

    IntrA/generated/vessel/obj/    ArteryObjAN197-1.obj       (healthy)
    IntrA/generated/aneurysm/obj/  ArteryObjAN170-3_addon.obj (aneurysm)
    IntrA/annotated/obj/           AN193-1_full.obj           (aneurysm)

(.ad files = geodesic distance matrices, ignored here.)

Labels come from the folder: vessel = healthy, aneurysm and annotated =
aneurysm. Patient id = the AN<number> in the file name, so train.py can
keep one patient's segments on one side of the split only.

Output points have 6 channels by default: xyz + surface normal.
Normals carry the local shape signal an aneurysm dome produces; they are
estimated from the mesh faces and flipped to point away from the shape
centroid (a heuristic - tube-like segments are roughly radial, so this
fixes mixed face orientation in most cases). Use --no-normals for xyz
only (must match what you train with).

Usage:
    python3 prepare_intra.py --root data/IntrA --out data/intra_points.npz
"""

import argparse
import os
import re

import numpy as np

# (relative folder, label). Folders are searched recursively for .obj
# files, so the obj/ subfolder level is handled automatically.
SOURCES = [
    ("generated/vessel", 0),
    ("generated/aneurysm", 1),
    ("annotated/obj", 1),
]


def read_obj(path):
    """Minimal .obj reader: vertices and triangular faces."""
    verts, faces = [], []
    with open(path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                idx = []
                for tok in line.split()[1:]:
                    idx.append(int(tok.split("/")[0]) - 1)  # obj is 1-based
                if len(idx) >= 3:
                    for k in range(1, len(idx) - 1):  # fan-triangulate
                        faces.append([idx[0], idx[k], idx[k + 1]])
    return np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int64)


def vertex_normals(verts, faces):
    """Area-weighted vertex normals from face normals."""
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)  # magnitude = 2 * area
    nrm = np.zeros_like(verts)
    for c in range(3):
        np.add.at(nrm, faces[:, c], fn)
    norm = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = nrm / np.maximum(norm, 1e-12)
    # Flip to point away from the centroid (fixes mixed orientation on
    # roughly radial tube shapes).
    sign = np.sign((nrm * (verts - verts.mean(axis=0))).sum(axis=1))
    sign[sign == 0] = 1
    return nrm * sign[:, None]


def sample_surface(verts, faces, vnrm, n, rng):
    """Area-weighted uniform sampling; returns points and interpolated
    normals (barycentric)."""
    if len(faces) == 0:  # degenerate mesh: resample vertices
        idx = rng.integers(0, len(verts), n)
        return verts[idx], vnrm[idx]
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    probs = areas / max(areas.sum(), 1e-12)
    tri = rng.choice(len(faces), size=n, p=probs)
    u = rng.random(n)
    v = rng.random(n)
    su = np.sqrt(u)
    a = 1 - su
    b = su * (1 - v)
    c = su * v
    pts = a[:, None] * v0[tri] + b[:, None] * v1[tri] + c[:, None] * v2[tri]
    if vnrm is None:
        return pts, None
    n0, n1, n2 = vnrm[faces[:, 0]], vnrm[faces[:, 1]], vnrm[faces[:, 2]]
    nrm = a[:, None] * n0[tri] + b[:, None] * n1[tri] + c[:, None] * n2[tri]
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    return pts, nrm


def normalize(pts):
    pts = pts - pts.mean(axis=0, keepdims=True)
    scale = np.linalg.norm(pts, axis=1).max()
    return pts / max(scale, 1e-8)


def patient_of(filename):
    """Patient id = the AN<number> in the IntrA file name.
    ArteryObjAN197-1.obj -> AN197,  AN193-1_full.obj -> AN193."""
    base = os.path.splitext(os.path.basename(filename))[0]
    m = re.search(r"AN(\d+)", base)
    return f"AN{m.group(1)}" if m else base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/IntrA",
                    help="the IntrA folder containing generated/ and annotated/")
    ap.add_argument("--out", default="data/intra_points.npz")
    ap.add_argument("--points", type=int, default=1024)
    ap.add_argument("--no-normals", action="store_true",
                    help="store xyz only (3 channels) instead of xyz+normal (6)")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    clouds, labels, patients, sources, names = [], [], [], [], []
    for rel, label in SOURCES:
        folder = os.path.join(args.root, rel)
        if not os.path.isdir(folder):
            print(f"skip missing folder: {folder}")
            continue
        n_here = 0
        for dirpath, _, files in os.walk(folder):
            for name in sorted(files):
                if not name.lower().endswith(".obj"):
                    continue
                path = os.path.join(dirpath, name)
                verts, faces = read_obj(path)
                if len(verts) == 0:
                    print(f"skip empty mesh: {name}")
                    continue
                vnrm = None
                if not args.no_normals and len(faces) > 0:
                    vnrm = vertex_normals(verts, faces)
                pts, nrm = sample_surface(verts, faces, vnrm, args.points, rng)
                pts = normalize(pts)
                cloud = (np.concatenate([pts, nrm], axis=1)
                         if nrm is not None else pts)
                clouds.append(cloud.astype(np.float32))
                labels.append(label)
                patients.append(patient_of(name))
                sources.append(rel)
                names.append(name)
                n_here += 1
        print(f"{rel}: {n_here} meshes (label {label})")

    if not clouds:
        raise SystemExit(
            "no .obj files found. Expected folders like "
            "<root>/generated/vessel/obj/*.obj - check --root")

    np.savez_compressed(
        args.out,
        points=np.stack(clouds),
        labels=np.array(labels, dtype=np.int64),
        patients=np.array(patients),
        sources=np.array(sources),
        names=np.array(names),
    )
    labels = np.array(labels)
    ch = clouds[0].shape[1]
    print(f"saved {args.out}: {len(labels)} vessels "
          f"({int(labels.sum())} aneurysm), "
          f"{len(set(patients))} patients (AN ids), {ch} channels")
    print("expected roughly: 1694 healthy, 215+116 aneurysm, about 103 patients")
    print("if the patient count is much higher, the AN<number> parsing "
          "missed - check a few file names.")


if __name__ == "__main__":
    main()
