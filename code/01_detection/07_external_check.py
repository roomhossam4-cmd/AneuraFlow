"""External validation of the frozen Model 1 on the CMHA dataset.

Data: Song et al., Scientific Data 2024 (Anhui Medical University, CTA, MCA
aneurysms), Figshare doi 10.6084/m9.figshare.26965450, license CC BY 4.0.
IntrA was built from MRA at another center, so this data is independent.

NOTHING is trained or tuned here. The five checkpoints from the IntrA run
are used as they are, the threshold is fixed at 0.5, and the score of every
mesh is the mean of the five models (none of them ever saw this data).

The script downloads ONLY the 3D models (.stl, about 60 MB) out of the huge
Figshare archives, never the CT images (10 GB + 5 GB), using HTTP range
requests (see rar_remote.py).

Two tests, both reported separately:
  WHOLE: aneurysm+artery model (105, label 1) vs healthy artery model
         (44, label 0), each mesh as a whole. Easiest, but it is NOT the
         same task as IntrA patches: these are whole MCA pieces.
  PATCH: closer to IntrA. Sphere crops of the same mesh: positives around
         the aneurysm dome, negatives from healthy arteries and from the
         patient arteries FAR from the dome. Crop size follows the dome size.
Each test also prints a shortcut check (can trivial geometry alone separate
the classes?) so a good or bad score is not misread.

Usage:
    python3 external_check.py --ckpt-dir model1-results-XXXX
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import torch

import rar_remote
from check_shortcuts import cloud_features
from predict import load_model
from prepare_intra import normalize, sample_surface, vertex_normals
from train import predict_probs, roc_auc

HERE = os.path.dirname(os.path.abspath(__file__))
ENT = lambda *a, **k: print(*a, flush=True, **k)  # noqa: E731


# ---------------------------------------------------------------- download
def find_7z(work):
    """The 7-Zip that Colab has (16.02) cannot unpack this RAR5 method, so
    download the official static 7-Zip 23.01 (1.5 MB) once."""
    import tarfile
    import urllib.request
    os.makedirs(work, exist_ok=True)
    exe = os.path.join(work, "7zz")
    if os.path.exists(exe):
        return exe
    urls = ["https://www.7-zip.org/a/7z2301-linux-x64.tar.xz",
            "https://github.com/ip7z/7zip/releases/download/23.01/7z2301-linux-x64.tar.xz"]
    for u in urls:
        try:
            ENT("downloading 7-Zip 23.01 (one time) ...")
            tgz = os.path.join(work, "7z.tar.xz")
            urllib.request.urlretrieve(u, tgz)
            with tarfile.open(tgz) as t:
                t.extract("7zz", work)
            os.chmod(exe, 0o755)
            return exe
        except Exception as e:  # noqa: BLE001
            ENT(f"   failed ({e}), trying the next link")
    raise SystemExit("could not get 7-Zip 23 (needed to unpack the RAR5 files)")


def fetch_models(work):
    """Download only the .stl files. Returns (patients_dir, controls_dir)."""
    out = os.path.join(work, "cmha")
    done = os.path.join(out, "DONE")
    if os.path.exists(done):
        ENT("3D models already downloaded.")
        return out
    sz = find_7z(work)
    idx = json.load(open(os.path.join(HERE, "cmha_rar_index.json")))
    for key in ("patients", "controls"):
        info = idx[key]
        rf = rar_remote.RemoteFile(info["url"])
        head = rf.read(0, 8)
        total_ok = rf.read(info["size"] - 8, 8) != b""
        if head != rar_remote.SIG or not total_ok:
            raise SystemExit(f"{key}: archive is not what was expected")
        ents = info["entries"]
        # spot-check the saved offsets against the live file
        probe = rf.read(ents[0]["offset"], ents[0]["hdr"])
        short = ents[0]["name"].split("/")[-1].encode()
        if short not in probe:
            raise SystemExit(f"{key}: Figshare file changed, offsets no longer match")
        mb = sum(e["packed"] for e in ents) / 1e6
        ENT(f"{key}: downloading {len(ents)} .stl models ({mb:.0f} MB) ...")
        os.makedirs(work, exist_ok=True)
        mini = os.path.join(work, f"mini_{key}.rar")
        with open(mini, "wb") as f:
            f.write(rar_remote.SIG)
            f.write(rf.read(info["main"][0], info["main"][1]))
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(8) as ex:
                parts = ex.map(lambda e: rf.read(e["offset"], e["hdr"] + e["packed"]), ents)
                for i, blob in enumerate(parts):
                    f.write(blob)
                    if i % 50 == 49:
                        ENT(f"   {i + 1}/{len(ents)}")
            f.write(rf.read(info["end"][0], info["end"][1]))
        r = subprocess.run([sz, "x", "-y", f"-o{out}", mini],
                           capture_output=True, text=True)
        os.remove(mini)
        n = sum(1 for _r, _d, fs in os.walk(out) for x in fs if x.endswith(".stl"))
        ENT(f"   unpacked, .stl files so far: {n}")
        if r.returncode not in (0, 1) and n == 0:
            raise SystemExit("7-Zip failed:\n" + r.stdout[-600:] + r.stderr[-600:])
    open(done, "w").write("ok")
    return out


# ---------------------------------------------------------------- meshes
def read_stl(path):
    """Binary or ASCII STL -> (verts, faces) with shared vertices merged."""
    with open(path, "rb") as f:
        raw = f.read()
    tri = None
    if len(raw) >= 84:
        n = int.from_bytes(raw[80:84], "little")
        if 84 + 50 * n == len(raw):
            dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
            tri = np.frombuffer(raw, dtype=dt, count=n, offset=84)["v"].astype(np.float64)
    if tri is None:  # ASCII
        vs = [[float(t) for t in ln.split()[1:4]]
              for ln in raw.decode("ascii", "ignore").splitlines()
              if ln.strip().startswith("vertex")]
        tri = np.array(vs, dtype=np.float64).reshape(-1, 3, 3)
    flat = tri.reshape(-1, 3)
    verts, inv = np.unique(flat.round(5), axis=0, return_inverse=True)
    faces = inv.reshape(-1, 3).astype(np.int64)
    ok = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    return verts, faces[ok]


def open_edge_fraction(faces):
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _u, c = np.unique(e, axis=0, return_counts=True)
    return float((c == 1).mean())


def crop(verts, faces, center, radius):
    cen = verts[faces].mean(1)
    keep = np.linalg.norm(cen - center, axis=1) <= radius
    if keep.sum() < 150:
        return None
    f = faces[keep]
    used, inv = np.unique(f, return_inverse=True)
    return verts[used], inv.reshape(-1, 3)


def cloud_of(verts, faces, seed):
    """Exactly the training preprocessing (prepare_intra.py)."""
    vn = vertex_normals(verts, faces)
    pts, nrm = sample_surface(verts, faces, vn, 1024, np.random.default_rng(seed))
    pts = normalize(pts)
    return np.concatenate([pts, nrm], axis=1).astype(np.float32)


# ---------------------------------------------------------------- scoring
def wilson(k, n):
    if n == 0:
        return (float("nan"),) * 2
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def report(title, names, y, S, clouds, extra=None):
    """S: (models, n) probabilities. Prints counts, rates, AUC, shortcuts."""
    p = S.mean(0)
    pred = p >= 0.5
    tp = int((pred & (y == 1)).sum()); fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum()); fp = int((pred & (y == 0)).sum())
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    sl, sh = wilson(tp, tp + fn); pl, ph = wilson(tn, tn + fp)
    auc = roc_auc(p, y)
    ENT(f"\n=== {title} (frozen models, threshold 0.5, no tuning) ===")
    ENT(f"meshes: {len(y)} ({int(y.sum())} aneurysm, {int((y == 0).sum())} healthy)")
    ENT(f"TP {tp}  FN {fn}  TN {tn}  FP {fp}")
    ENT(f"sensitivity {100*sens:.1f}%  (95% CI {100*sl:.0f}-{100*sh:.0f}%)")
    ENT(f"specificity {100*spec:.1f}%  (95% CI {100*pl:.0f}-{100*ph:.0f}%)")
    ENT(f"precision   {100*prec:.1f}%")
    ENT(f"ROC-AUC     {auc:.3f}   (IntrA internal: 0.981 +/- 0.004)")
    per = [roc_auc(S[i], y) for i in range(len(S))]
    ENT("ROC-AUC of each single model: " + ", ".join(f"{a:.3f}" for a in per))
    ENT(f"mean score: aneurysm {p[y == 1].mean():.3f}, healthy {p[y == 0].mean():.3f}")
    # shortcut check: trivial geometry, no learning
    feats = [cloud_features(c) for c in clouds]
    rows = []
    for k in feats[0]:
        v = np.array([f[k] for f in feats])
        a = roc_auc(v, y)
        rows.append((abs(a - 0.5), k, a))
    rows.sort(reverse=True)
    ENT("shortcut check - trivial shape numbers alone, AUC (0.5 = no signal):")
    for _d, k, a in rows[:5]:
        ENT(f"   {k:<14} {a:.3f}")
    if rows[0][0] > 0.3:
        ENT("   -> a trivial number already separates the classes strongly. A high "
            "model score here does NOT prove it learned aneurysm shape.")
    res = {"title": title, "n": int(len(y)), "TP": tp, "FN": fn, "TN": tn, "FP": fp,
           "sensitivity": sens, "specificity": spec, "precision": prec,
           "roc_auc": auc, "per_model_auc": per,
           "top_shortcuts": [(k, a) for _d, k, a in rows[:5]]}
    if extra:
        res.update(extra)
    return res, p


def score_all(models, clouds, tta, dev, batch=64):
    X = np.stack(clouds)
    S = np.zeros((len(models), len(X)))
    for mi, (m, in_ch) in enumerate(models):
        for s in range(0, len(X), batch):
            S[mi, s:s + batch] = predict_probs(m, X[s:s + batch, :, :in_ch], np.zeros(len(X[s:s + batch])),
                                              dev, tta, 7)
        ENT(f"   model {mi + 1}/{len(models)} done")
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--work", default="/content/ahmu_work")
    ap.add_argument("--tta", type=int, default=8)
    ap.add_argument("--neg-per-control", type=int, default=2)
    ap.add_argument("--neg-per-patient", type=int, default=1)
    ap.add_argument("--no-patch", action="store_true", help="skip the patch test")
    ap.add_argument("--out-dir", default="external_out")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ENT(f"device: {dev}  | TTA {args.tta}")

    cks = sorted(f for f in os.listdir(args.ckpt_dir) if f.endswith(".pt"))
    if len(cks) < 5:
        raise SystemExit(f"expected the 5 fold checkpoints in {args.ckpt_dir}, found {len(cks)}")
    models = []
    for f in cks:
        m, a, ch = load_model(os.path.join(args.ckpt_dir, f), dev)
        models.append((m.to(dev), ch))
    ENT(f"{len(models)} frozen checkpoints: {', '.join(cks)}")

    root = fetch_models(args.work)
    pat, ctl = [], []
    for dp, _d, fs in os.walk(root):
        for f in sorted(fs):
            if not f.endswith(".stl"):
                continue
            p = os.path.join(dp, f)
            if f.startswith("3D_aneurysm_artery_"):
                pat.append(p)
            elif f.startswith("3D_aneurysm_"):
                pass
            elif "healthy" in f.lower():
                ctl.append(p)
    pat.sort(); ctl.sort()
    ENT(f"found {len(pat)} aneurysm-artery models and {len(ctl)} healthy-artery models")
    if not pat or not ctl:
        raise SystemExit("models missing after download")

    os.makedirs(args.out_dir, exist_ok=True)
    summary = {"tta": args.tta, "threshold": 0.5, "note": "frozen models, no tuning"}
    csv_rows = []

    # ---------------- WHOLE-mesh test ----------------
    names, y, clouds, info = [], [], [], []
    for lab, paths in ((1, pat), (0, ctl)):
        for i, p in enumerate(paths):
            v, f = read_stl(p)
            clouds.append(cloud_of(v, f, 7 + i))
            names.append(os.path.basename(p)); y.append(lab)
            info.append(open_edge_fraction(f))
    y = np.array(y)
    ENT(f"\nWHOLE test: scoring {len(y)} meshes with 5 models ...")
    S = score_all(models, clouds, args.tta, dev)
    res, p = report("WHOLE aneurysm-artery vs healthy artery", names, y, S, clouds,
                    {"open_edge_fraction_mean": {"aneurysm": float(np.mean(np.array(info)[y == 1])),
                                                 "healthy": float(np.mean(np.array(info)[y == 0]))}})
    ENT(f"open (unclosed) edge fraction: aneurysm {np.mean(np.array(info)[y == 1]):.4f}, "
        f"healthy {np.mean(np.array(info)[y == 0]):.4f}")
    summary["whole"] = res
    for n_, l_, s_ in zip(names, y, p):
        csv_rows.append(["whole", n_, int(l_), f"{s_:.5f}"])

    # ---------------- PATCH test ----------------
    if not args.no_patch:
        ENT("\nPATCH test: cropping spheres (positives at the dome, negatives elsewhere) ...")
        rng = np.random.default_rng(7)
        radii, pos, neg = [], [], []
        pos_meta, neg_meta = [], []
        for pth in pat:
            dome = pth.replace("3D_aneurysm_artery_", "3D_aneurysm_")
            if not os.path.exists(dome):
                continue
            v, f = read_stl(pth)
            dv, _df = read_stl(dome)
            gap = np.median(np.linalg.norm(
                dv[rng.choice(len(dv), min(300, len(dv)), replace=False)][:, None, :] -
                v[None, ::max(1, len(v) // 4000), :], axis=2).min(1))
            if gap > 0.5:  # dome not on this artery surface = different frame
                ENT(f"   skip {os.path.basename(pth)}: dome not aligned (gap {gap:.2f})")
                continue
            c = dv.mean(0)
            R = 1.5 * np.linalg.norm(dv - c, axis=1).max() + 1.0
            cr = crop(v, f, c, R)
            if cr is None:
                continue
            radii.append(R)
            pos.append(cloud_of(*cr, 7)); pos_meta.append(os.path.basename(pth))
            far = np.linalg.norm(v - c, axis=1) > 2.5 * R
            cand = np.where(far)[0]
            for k in range(args.neg_per_patient):
                if len(cand) == 0:
                    break
                cc = v[rng.choice(cand)]
                cr2 = crop(v, f, cc, R)
                if cr2 is not None:
                    neg.append(cloud_of(*cr2, 8 + k)); neg_meta.append(os.path.basename(pth) + "#far")
        radii = np.array(radii) if len(radii) else np.array([8.0])
        for i, pth in enumerate(ctl):
            v, f = read_stl(pth)
            for k in range(args.neg_per_control):
                cc = v[rng.integers(len(v))]
                cr = crop(v, f, cc, float(rng.choice(radii)))
                if cr is not None:
                    neg.append(cloud_of(*cr, 20 + k)); neg_meta.append(os.path.basename(pth) + f"#{k}")
        ENT(f"patches: {len(pos)} aneurysm, {len(neg)} healthy "
            f"(crop radius median {np.median(radii):.1f} mm in the file's units)")
        if pos and neg:
            yy = np.array([1] * len(pos) + [0] * len(neg))
            cl = pos + neg
            nm = pos_meta + neg_meta
            S2 = score_all(models, cl, args.tta, dev)
            res2, p2 = report("PATCH crops around the dome vs elsewhere", nm, yy, S2, cl)
            summary["patch"] = res2
            for n_, l_, s_ in zip(nm, yy, p2):
                csv_rows.append(["patch", n_, int(l_), f"{s_:.5f}"])

    with open(os.path.join(args.out_dir, "external_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.out_dir, "external_scores.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test", "mesh", "label", "score_mean5"])
        w.writerows(csv_rows)
    ENT(f"\nsaved to {os.path.abspath(args.out_dir)}")
    ENT("Reminder: mesh-level research check on one external dataset (CTA, one hospital). "
        "Not a diagnostic accuracy. Nothing was tuned on this data.")


if __name__ == "__main__":
    main()
