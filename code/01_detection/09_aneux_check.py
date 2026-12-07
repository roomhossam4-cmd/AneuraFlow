"""External validation of the frozen Model 1 on AneuX (Juchler et al. 2022,
Zenodo record 6678442; Geneva HUG + Aneurist + Aneurisk, 3D rotational
angiography, re-meshed and smoothed vessel trees). Cite: Juchler N. et al.,
Sci Data 2022 / Zenodo 10.5281/zenodo.6678442. Zenodo lists CC BY-NC 4.0
(GitHub README says CC BY 4.0): use as non-commercial research, with citation.

SAMPLING RULE (locked and written to sampling_rule.json BEFORE any scoring):
- Unit = one aneurysm per patient (random, seed 7), so patients are independent.
- Positive patch = sphere of radius R around the dome centre, cut from the
  PARENT VESSEL TREE (not from the dome file), so positives and negatives use
  the same mesh type, resolution, smoothing and cropping code.
- Negative patches = same R, same vessel tree, centres on the vessel surface
  farther than R + 1 mm from every dome vertex of every aneurysm on that tree.
  So negatives come from the same patients, device and pipeline.
- R is fixed from the IntrA segment size measured by the v13 probe
  (mean bbox diagonal 26.5 and 31.0 mm, R = half of the mean = 14.4 mm).
- Resolution: remeshed/area-005 (0.05 mm2 cells). Every cloud is then 1024
  points sampled uniformly by area and unit-sphere normalised, exactly as in
  training, so raw triangle count does not enter; crop size is matched to IntrA.
- Frozen 5 checkpoints, mean of 5, TTA 8, threshold 0.5, nothing tuned.
Known-dome crop discrimination only: not localization, not clinical."""

import argparse
import csv
import hashlib
import io
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy.spatial import cKDTree

import rzip
from check_shortcuts import cloud_features
from external_check import (ENT, cloud_of, crop, open_edge_fraction, report,
                            score_all)
from external_probe import read_vtp
from predict import load_model
from train import roc_auc

BASE = os.environ.get("ANEUX_BASE", "https://zenodo.org/records/6678442/files/")
MODELS = BASE + os.environ.get("ANEUX_MODELS", "models-v1.0.zip?download=1")
DATA = BASE + os.environ.get("ANEUX_DATA", "data-v1.0.zip?download=1")
RADIUS = 14.4
NEG_PER_PATIENT = 2
SEED = 7


def stem(n):
    b = os.path.basename(n)
    return b[:-4] if b.endswith(".vtp") else b


def usable(e):
    n = e["name"]
    return (n.endswith(".vtp") and "__MACOSX" not in n
            and not os.path.basename(n).startswith("._") and "area-005" in n
            and "remeshed" in n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--max-patients", type=int, default=150)
    ap.add_argument("--tta", type=int, default=8)
    ap.add_argument("--out-dir", default="external_out_aneux")
    ap.add_argument("--cache-dir", default="/content/aneux_cache")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true", help="build patches, no scoring")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rm, rd = rzip.Remote(MODELS), rzip.Remote(DATA)
    es = [e for e in rzip.list_entries(rm) if usable(e)]
    ves = {stem(e["name"]): e for e in es if "/vessels/" in e["name"]}
    ane = {stem(e["name"]): e for e in es if "/aneurysms/" in e["name"]}
    ENT(f"remeshed area-005: {len(ves)} vessel trees, {len(ane)} aneurysm files")
    ced = [e for e in rzip.list_entries(rd) if e["name"].endswith("clinical.csv")][0]
    rows = list(csv.DictReader(io.StringIO(rzip.read_entry(rd, ced).decode("utf-8", "replace"))))
    ENT(f"clinical.csv: {len(rows)} aneurysms")

    def find_dome(did):
        for k in (did + "_dome", did):
            if k in ane:
                return ane[k]
        c = [e for k, e in ane.items() if k.startswith(did) and "dome" in k]
        return c[0] if len(c) == 1 else None

    cases = []
    for r in rows:
        v = ves.get(r["vesselFileID"])
        d = find_dome(r["dataset"])
        if v is not None and d is not None:
            cases.append({"row": r, "vessel": v, "dome": d})
    ENT(f"matched dome -> parent vessel: {len(cases)} of {len(rows)}")
    if len(cases) < 20:
        raise SystemExit("Layout cannot give comparable negatives (too few dome/vessel matches). "
                         "Not substituting anything else. Send this output back.")

    by_vessel = {}
    for c in cases:
        by_vessel.setdefault(c["row"]["vesselFileID"], []).append(c)
    rng = np.random.default_rng(SEED)
    by_pat = {}
    for c in cases:
        by_pat.setdefault(c["row"]["patientID"], []).append(c)
    pats = sorted(by_pat)
    rng.shuffle(pats)
    chosen = []
    for p in pats[:args.max_patients]:
        lst = sorted(by_pat[p], key=lambda c: c["row"]["dataset"])
        chosen.append(lst[int(rng.integers(len(lst)))])
    rule = {"radius_mm": RADIUS, "neg_per_patient": NEG_PER_PATIENT, "seed": SEED,
            "resolution": "remeshed/area-005", "one_aneurysm_per_patient": True,
            "max_patients": args.max_patients, "tta": args.tta, "threshold": 0.5,
            "patients": [c["row"]["patientID"][:12] for c in chosen],
            "datasets": [c["row"]["dataset"] for c in chosen]}
    rule["sha256"] = hashlib.sha256(json.dumps(rule, sort_keys=True).encode()).hexdigest()
    with open(os.path.join(args.out_dir, "sampling_rule.json"), "w") as f:
        json.dump(rule, f, indent=1)
    ENT(f"SAMPLING RULE LOCKED (sha256 {rule['sha256'][:16]}): R={RADIUS} mm, "
        f"{len(chosen)} patients (one aneurysm each), {NEG_PER_PATIENT} negatives each, written before scoring")

    cache = {}

    os.makedirs(args.cache_dir, exist_ok=True)

    def get(e):
        if e["name"] not in cache:
            tmp = os.path.join(args.cache_dir, hashlib.md5(e["name"].encode()).hexdigest() + ".vtp")
            if not (os.path.exists(tmp) and os.path.getsize(tmp) == e["usize"]):
                data = rzip.read_entry(rm, e)
                open(tmp + ".part", "wb").write(data)
                os.replace(tmp + ".part", tmp)
            cache[e["name"]] = read_vtp(tmp)
        return cache[e["name"]]

    need = {}
    for c in chosen:
        need[c["vessel"]["name"]] = c["vessel"]
        for o in by_vessel[c["row"]["vesselFileID"]]:
            need[o["dome"]["name"]] = o["dome"]
    ENT(f"downloading {len(need)} small files by range requests ...")
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(get, need.values()))
    ENT(f"   done, {rm.calls} requests")

    pos, neg, meta = [], [], []
    skipped = {"frame": 0, "small": 0}
    for c in chosen:
        pid = c["row"]["patientID"][:12]
        v, f = get(c["vessel"])
        dv, _ = get(c["dome"])
        gap = np.quantile(cKDTree(v).query(dv[::max(1, len(dv) // 800)])[0], 0.05)
        if gap > 1.0:  # the dome base must touch the vessel (same frame)
            skipped["frame"] += 1
            continue
        ctr = dv.mean(0)
        cr = crop(v, f, ctr, RADIUS)
        if cr is None:
            skipped["small"] += 1
            continue
        alld = np.concatenate([get(o["dome"])[0] for o in by_vessel[c["row"]["vesselFileID"]]])
        dmin = cKDTree(alld).query(v)[0]
        cand = np.where(dmin > RADIUS + 1.0)[0]
        negs = []
        for k in rng.permutation(len(cand)):
            cr2 = crop(v, f, v[cand[k]], RADIUS)
            if cr2 is not None:
                negs.append(cr2)
            if len(negs) == NEG_PER_PATIENT:
                break
        if not negs:
            skipped["small"] += 1
            continue
        pos.append((cloud_of(*cr, 7), cr, pid, c["row"]))
        for k, n2 in enumerate(negs):
            neg.append((cloud_of(*n2, 8 + k), n2, pid, c["row"]))
    ENT(f"patches: {len(pos)} positives, {len(neg)} negatives from {len(pos)} patients; skipped {skipped}")
    if len(pos) < 20:
        raise SystemExit("too few comparable patches; not substituting. Send this output back.")
    cl = [p[0] for p in pos] + [n[0] for n in neg]
    y = np.array([1] * len(pos) + [0] * len(neg))
    pid = [p[2] for p in pos] + [n[2] for n in neg]
    src = [p[3]["source"] for p in pos] + [n[3]["source"] for n in neg]
    for nm, grp in (("positives", pos), ("negatives", neg)):
        a = [0.5 * np.linalg.norm(np.cross(g[1][0][g[1][1][:, 1]] - g[1][0][g[1][1][:, 0]],
                                           g[1][0][g[1][1][:, 2]] - g[1][0][g[1][1][:, 0]]), axis=1).sum() for g in grp]
        ENT(f"   {nm}: crop surface area median {np.median(a):.0f} mm2, faces median {np.median([len(g[1][1]) for g in grp]):.0f}")
    if args.dry_run:
        ENT("dry run: stopping before scoring")
        return

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cks = sorted(f for f in os.listdir(args.ckpt_dir) if f.endswith(".pt"))
    if len(cks) < 5:
        raise SystemExit(f"expected 5 checkpoints in {args.ckpt_dir}")
    models = []
    for f in cks:
        m, _a, ch = load_model(os.path.join(args.ckpt_dir, f), dev)
        models.append((m.to(dev), ch))
    ENT(f"device {dev} | {len(models)} frozen checkpoints | scoring {len(cl)} patches ...")
    S = score_all(models, cl, args.tta, dev)
    res, p = report("ANEUX known-dome crops vs same-vessel crops elsewhere", pid, y, S, cl)

    # extra shortcut baselines: crop area and face count
    def area(g):
        v, f = g[1]
        return 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum()
    allg = pos + neg
    ENT(f"shortcut: crop surface area alone AUC {roc_auc(np.array([area(g) for g in allg]), y):.3f}; "
        f"face count alone AUC {roc_auc(np.array([float(len(g[1][1])) for g in allg]), y):.3f}; "
        f"open-edge fraction alone AUC {roc_auc(np.array([open_edge_fraction(g[1][1]) for g in allg]), y):.3f}")

    # per patient (one aneurysm each, so patients are the independent unit)
    ppos = p[:len(pos)]
    pneg = p[len(pos):]
    npid = [n[2] for n in neg]
    per = {}
    for s_, q in zip(pneg, npid):
        per.setdefault(q, []).append(s_)
    wins = ties = n = 0
    for s_, q in zip(ppos, [x[2] for x in pos]):
        for t in per.get(q, []):
            n += 1
            wins += (s_ > t) + 0.5 * (s_ == t)
    paired = wins / max(n, 1)
    det = int((ppos >= 0.5).sum())
    cleanp = sum(1 for q, v in per.items() if max(v) < 0.5)
    ENT(f"\nPER PATIENT ({len(pos)} patients, one aneurysm each):")
    ENT(f"   dome crop detected at 0.5: {det}/{len(pos)} patients ({100*det/len(pos):.1f}%)")
    ENT(f"   all same-vessel negatives below 0.5: {cleanp}/{len(per)} patients")
    ENT(f"   paired AUC (dome crop vs the same patient's other crops): {paired:.3f}")
    srcs = sorted(set(src))
    for s_ in srcs:
        idx = [i for i in range(len(pos)) if pos[i][3]["source"] == s_]
        if idx:
            ENT(f"   source {s_}: dome crops detected {int((ppos[idx] >= 0.5).sum())}/{len(idx)}")
    res.update({"per_patient_detected": det, "patients": len(pos), "paired_auc": paired,
                "patients_all_negatives_clean": cleanp, "sampling_sha": rule["sha256"]})
    with open(os.path.join(args.out_dir, "aneux_summary.json"), "w") as f:
        json.dump(res, f, indent=2)
    with open(os.path.join(args.out_dir, "aneux_scores.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patient_prefix", "source", "label", "score_mean5"])
        for q, s_, l, sc in zip(pid, src, y, p):
            w.writerow([q, s_, int(l), f"{sc:.5f}"])
    ENT(f"\nsaved to {os.path.abspath(args.out_dir)}")
    ENT("Meaning: discrimination on selected known-dome crops of 3DRA vessel trees. "
        "Not localization, not diagnosis. Nothing was tuned on this data.")


if __name__ == "__main__":
    main()
