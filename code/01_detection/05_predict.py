"""Score one IntrA-style vessel patch with a trained Model 1 checkpoint.

This is the bridge between training and the Flask app: it takes one .obj
mesh (a single vessel segment cropped around a suspect region, the same
kind of file IntrA ships), turns it into a point cloud with EXACTLY the
preprocessing used in training, and returns the model's patch score.

It imports the real preprocessing (read_obj, vertex_normals,
sample_surface, normalize) and the real evaluation function
(predict_probs, including TTA) from the training code, so a score here is
computed the same way as the validation numbers.

What the number is NOT: it is an uncalibrated patch score. The model was
trained with a positive-class weight, so the raw sigmoid is pushed upward
and is not a probability. It says "this patch looks like the aneurysm
patches in IntrA", nothing about a person or a whole scan.

Usage:
    python3 predict.py --ckpt model1fold1.pt --obj data/IntrA/generated/aneurysm/obj/ArteryObjAN170-3_addon.obj
    python3 predict.py --ckpt-dir model1-results-20261130-0150 --obj patch.obj
    python3 predict.py --ckpt model1fold1.pt --obj patch.obj --tta 1 --json
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

from prepare_intra import normalize, read_obj, sample_surface, vertex_normals
from train import predict_probs

DISCLAIMER = (
    "Research benchmark score, NOT a diagnosis. Uncalibrated patch score "
    "from a model trained on IntrA patches (5-fold patient-grouped CV: "
    "ROC-AUC about 0.98, accuracy about 92% at threshold 0.5). It is not "
    "validated for a person, a full scan, or any clinical decision."
)


def load_model(ckpt_path, device="cpu"):
    """Rebuild the model exactly as it was trained, from the checkpoint."""
    try:
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:  # older torch without weights_only
        ck = torch.load(ckpt_path, map_location=device)
    args = ck.get("args", {}) or {}
    name = args.get("model", "pointnet2")
    in_ch = 3 if args.get("no_normals") else 6
    if name == "pointnet2":
        from pointnet2 import PointNet2Tiny
        model = PointNet2Tiny(in_ch=in_ch)
    elif name == "pointnet":
        from pointnet import PointNetTiny
        model = PointNetTiny(in_ch=in_ch)
    else:
        raise ValueError(f"checkpoint says model={name!r}, which this code "
                         f"does not know")
    model.load_state_dict(ck["model"])
    model.eval()
    return model, args, in_ch


def cloud_from_obj(path, n_points=1024, with_normals=True, seed=7):
    """Same preprocessing as prepare_intra.py, for one mesh."""
    verts, faces = read_obj(path)
    if len(verts) == 0:
        raise ValueError(f"no vertices found in {path} - is it really a .obj?")
    if with_normals and len(faces) == 0:
        raise ValueError(f"{path} has no faces, so surface normals cannot be "
                         f"computed; this checkpoint needs them")
    vnrm = vertex_normals(verts, faces) if (with_normals and len(faces)) else None
    pts, nrm = sample_surface(verts, faces, vnrm, n_points,
                              np.random.default_rng(seed))
    pts = normalize(pts)
    cloud = np.concatenate([pts, nrm], axis=1) if nrm is not None else pts
    return cloud.astype(np.float32)


def score_obj(ckpt_paths, obj_path, tta=8, seed=7, n_points=1024,
              device="cpu", display_name=None):
    """Mean patch score over one or more checkpoints (the 5 CV folds)."""
    per_model = []
    for ck in ckpt_paths:
        model, args, in_ch = load_model(ck, device)
        cloud = cloud_from_obj(obj_path, n_points,
                               with_normals=(in_ch == 6), seed=seed)
        probs = predict_probs(model, torch.tensor(cloud[None]),
                              np.zeros(1), device, tta, seed)
        per_model.append({
            "checkpoint": os.path.basename(ck),
            "model": args.get("model", "pointnet2"),
            "channels": in_ch,
            "epochs": args.get("epochs"),
            "split_mode": args.get("split_mode"),
            "score": float(probs[0]),
        })
    scores = [m["score"] for m in per_model]
    return {
        "obj": display_name or os.path.basename(obj_path),
        "score": float(np.mean(scores)),
        "score_std": float(np.std(scores)) if len(scores) > 1 else 0.0,
        "n_models": len(scores),
        "per_model": per_model,
        "tta": tta,
        "label": "aneurysm-pattern patch score (uncalibrated)",
        "disclaimer": DISCLAIMER,
    }


def find_checkpoints(ckpt=None, ckpt_dir=None):
    paths = list(ckpt or [])
    if ckpt_dir:
        paths += sorted(glob.glob(os.path.join(ckpt_dir, "*.pt")))
    paths = [p for p in paths if os.path.exists(p)]
    if not paths:
        raise FileNotFoundError(
            "no checkpoint found - pass --ckpt FILE or --ckpt-dir FOLDER "
            "(a folder with model1*.pt inside)")
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", default=None,
                    help="one checkpoint file (repeatable)")
    ap.add_argument("--ckpt-dir", default=None,
                    help="folder; every *.pt inside is used and averaged")
    ap.add_argument("--obj", required=True, help="the .obj patch to score")
    ap.add_argument("--tta", type=int, default=8,
                    help="rotation averaging, same as the reported run (1 = off)")
    ap.add_argument("--seed", type=int, default=7,
                    help="fixed so the same file always gets the same score")
    ap.add_argument("--json", action="store_true", help="print JSON only")
    args = ap.parse_args()

    try:
        paths = find_checkpoints(args.ckpt, args.ckpt_dir)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc))
    out = score_obj(paths, args.obj, tta=args.tta, seed=args.seed)
    if args.json:
        print(json.dumps(out, indent=2))
        return
    print(f"checkpoints: {len(paths)}")
    for m in out["per_model"]:
        print(f"  {m['checkpoint']:<28} {m['model']:<10} "
              f"{m['channels']}ch  epochs={m['epochs']}  score={m['score']:.3f}")
    print(f"\n{out['label']}: {out['score']:.3f}"
          + (f" (std over models {out['score_std']:.3f})"
             if out["n_models"] > 1 else ""))
    print(f"file: {out['obj']}  | TTA {out['tta']} rotations")
    print(f"\n{out['disclaimer']}")


if __name__ == "__main__":
    sys.exit(main())
