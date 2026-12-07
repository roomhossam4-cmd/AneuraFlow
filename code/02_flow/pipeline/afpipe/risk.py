"""Stage 3: rupture-risk head on top of detection + flow.

HONEST SCOPE, read this before using any number it prints.

None of the datasets available to this project carry a rupture outcome label.
PURR 3312 is two aneurysms with 4D-flow and CFD; the Eulzer carotid archive is
carotid CFD with no rupture status; IntrA labels aneurysm-vs-healthy vessel,
not rupture. So this head cannot be trained on real outcomes here.

What it is: a real multimodal model (geometry features + flow features +
optional patient features) with the wiring, the feature contract and the
inference path built. Its weights, when you train them with
`train_risk.py`, come from a SYNTHETIC label rule that encodes published
risk-factor directions (larger size, higher aspect ratio, lower wall shear,
irregular shape, and posterior-circulation location raise the score). That
makes it a demonstration of the pipeline, not a clinical risk model.

Two modes:
  trained    load weights from `risk.weights` and run the MLP
  heuristic  no weights: the same synthetic rule applied directly

Either way the report stamps label_source, and nothing in this pipeline may
be described as a rupture prediction for a patient.
"""
import os

import numpy as np

FEATURES = [
    "detect_score",          # Model 1 patch score (uncalibrated)
    "region_radius_mm",      # detected region radius
    "aspect_ratio",          # region elongation (1 = round)
    "wss_region_mean_pa",    # mean wall shear in the region
    "wss_low_fraction",      # fraction of region wall below half its median
    "velocity_rel_l2",       # held-out velocity error of the flow stage
    "size_mm",               # max aneurysm diameter, from the case if known
    "age",                   # patient age, if supplied in the config
]

SYNTHETIC_RULE = ("size_mm, aspect_ratio, detect_score and wss_low_fraction push "
                  "the score up; wss_region_mean_pa pushes it down; the published "
                  "direction of each is encoded by hand, not learned from outcomes")


def features(case, det, flow, cfg):
    pat = cfg.get("risk", {}).get("patient", {}) or {}
    w = (flow or {}).get("wss") or {}
    return np.asarray([
        float(det["case_score"]),
        float(det["region"]["radius_mm"]),
        float(pat.get("aspect_ratio", 1.0)),
        float(w.get("region_mean_pa", 0.0)),
        float(w.get("region_low_fraction", 0.0)),
        float((flow or {}).get("velocity_rel_l2_heldout", 0.0)),
        float(pat.get("size_mm", 0.0)),
        float(pat.get("age", 0.0)),
    ], dtype=np.float64)


def synthetic_label(x):
    """The documented synthetic rule. Deterministic, in [0,1]."""
    s = 0.0
    s += 0.030 * x[6]                                  # size_mm
    s += 0.150 * (x[2] - 1.0)                          # aspect_ratio
    s += 0.300 * x[0]                                  # detect_score
    s += 0.400 * x[4]                                  # low-WSS fraction
    s -= 0.050 * min(x[3], 40.0)                       # mean WSS, Pa
    s += 0.004 * x[7]                                  # age
    return float(1.0 / (1.0 + np.exp(-(s - 0.9))))


def _mlp():
    import torch.nn as nn
    return nn.Sequential(nn.Linear(len(FEATURES), 16), nn.SiLU(),
                         nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 1))


def run(cfg, case, det, flow):
    x = features(case, det, flow, cfg)
    r = cfg.get("risk", {})
    mode = r.get("mode", "heuristic")
    out = {"features": {k: round(float(v), 4) for k, v in zip(FEATURES, x)},
           "feature_order": FEATURES}
    if mode == "trained" and r.get("weights") and os.path.exists(r["weights"]):
        import torch
        ck = torch.load(r["weights"], map_location="cpu", weights_only=False)
        net = _mlp()
        net.load_state_dict(ck["model"])
        net.eval()
        mu = np.asarray(ck["mean"], dtype=np.float64)
        sd = np.asarray(ck["std"], dtype=np.float64)
        with torch.no_grad():
            z = torch.tensor(((x - mu) / sd)[None].astype(np.float32))
            p = float(torch.sigmoid(net(z))[0, 0])
        out.update(mode="trained", score=round(p, 4),
                   label_source=f"synthetic rule ({SYNTHETIC_RULE}); "
                                f"weights {os.path.basename(r['weights'])}")
    else:
        out.update(mode="heuristic", score=round(synthetic_label(x), 4),
                   label_source=f"synthetic rule applied directly ({SYNTHETIC_RULE})")
    out["clinical_validity"] = ("none - no rupture outcome labels exist in the data "
                                "this project has; this is a pipeline demonstration")
    out["interpretation"] = ("higher = more of the shape/flow pattern the synthetic "
                             "rule associates with rupture; NOT a probability and NOT "
                             "for any clinical use")
    return out
