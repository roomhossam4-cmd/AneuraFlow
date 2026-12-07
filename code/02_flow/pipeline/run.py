#!/usr/bin/env python3
"""AneuraFlow end-to-end inference: detection -> flow -> rupture-risk head.

One command, one config file:

    python3 run.py --config config.json

Writes, under <out_dir>/<case_id>/:
    report.json    every number the three stages produced, with provenance
    summary.txt    the same thing as readable text
    patches.csv    one row per detected patch (centre, points, score)

Nothing is trained on ground-truth wall shear and no rupture outcome label is
used anywhere; see README.md and afpipe/risk.py for exactly what is real.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from afpipe import data, detect, flow, risk   # noqa: E402

BANNER = ("AneuraFlow pipeline - research tool. Detection scores are uncalibrated "
          "patch scores, WSS is a near-wall estimate, and the risk head is trained "
          "on a synthetic rule, not on patient outcomes. Not a medical device.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="path to the JSON config")
    ap.add_argument("--stages", default="detect,flow,risk",
                    help="comma list, default all three")
    a = ap.parse_args()

    cfg = json.load(open(a.config))
    stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    t0 = time.time()

    print(BANNER)
    print(f"config   {a.config}")
    case = data.load_case(cfg)
    print(f"case     {case['meta']['case']}  ({case['meta']['source']})")
    print(f"         fluid {case['meta']['n_fluid']} pts, measured "
          f"{case['meta']['n_measured']}, wall "
          f"{case['meta'].get('n_wall', 0)} pts")

    det = flow_out = risk_out = None
    if "detect" in stages:
        det = detect.run(cfg, case)
        print(f"\n[1/3] detection  mode={det['mode']}  {det['n_patches']} patches")
        print(f"      best patch {det['best']['patch']}  score "
              f"{det['best']['score']:.4f}  centre {det['best']['centre_mm']}")
    if "flow" in stages:
        region = det["region"] if det else {"centre_mm": [0, 0, 0],
                                            "radius_mm": 4.0}
        flow_out = flow.run(cfg, case, region)
        print(f"\n[2/3] flow  held-out velocity error "
              f"{100 * flow_out['velocity_rel_l2_heldout']:.1f}%  "
              f"({flow_out['steps']} steps, {flow_out['seconds']}s)")
        if flow_out.get("wss"):
            w = flow_out["wss"]
            print(f"      WSS in region: mean {w['region_mean_pa']:.3f} Pa, "
                  f"min {w['region_min_pa']:.3f}, max {w['region_max_pa']:.3f}, "
                  f"low-WSS fraction {w['region_low_fraction']:.2f}")
            if "corr_with_truth_in_region" in w:
                print(f"      correlation with ground-truth WSS in region: "
                      f"{w['corr_with_truth_in_region']:.3f}")
    if "risk" in stages:
        risk_out = risk.run(cfg, case, det or {"case_score": 0.0,
                                               "region": {"radius_mm": 4.0}},
                            flow_out)
        print(f"\n[3/3] risk head  mode={risk_out['mode']}  "
              f"score {risk_out['score']:.4f}")
        print(f"      labels: {risk_out['label_source']}")

    out_dir = os.path.join(cfg.get("out_dir", "out"), case["meta"]["case"])
    os.makedirs(out_dir, exist_ok=True)
    if flow_out and "_arrays" in flow_out:
        arrays = flow_out.pop("_arrays")
        np.savez_compressed(os.path.join(out_dir, "fields.npz"), **arrays)
        from afpipe import viz
        viz.make_all(arrays, out_dir, case["meta"]["case"])
        print(f"wrote {out_dir}/fields.npz and figures")
    rep = {"pipeline_version": "1.0.0", "banner": BANNER,
           "config": cfg, "case": case["meta"],
           "detect": det, "flow": flow_out, "risk": risk_out,
           "seconds_total": round(time.time() - t0, 1)}
    with open(os.path.join(out_dir, "report.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    if det:
        with open(os.path.join(out_dir, "patches.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["patch", "x_mm", "y_mm", "z_mm", "n_points", "score",
                        "score_sd"])
            for p in det["patches"]:
                w.writerow([p["patch"], *p["centre_mm"], p["n_points"],
                            p["score"], p["score_sd"]])
    with open(os.path.join(out_dir, "summary.txt"), "w") as fh:
        fh.write(BANNER + "\n\n")
        fh.write(f"case: {case['meta']['case']}\n")
        fh.write(f"source: {case['meta']['source']}\n")
        if det:
            fh.write(f"\ndetection ({det['mode']}):\n")
            fh.write(f"  case score {det['case_score']:.4f} at patch "
                     f"{det['best']['patch']} centre {det['best']['centre_mm']}\n")
            fh.write(f"  {det['detector_note']}\n")
        if flow_out:
            fh.write(f"\nflow:\n  held-out velocity error "
                     f"{100 * flow_out['velocity_rel_l2_heldout']:.2f}%\n")
            if flow_out.get("wss"):
                fh.write(f"  WSS in region: {json.dumps(flow_out['wss'])}\n")
        if risk_out:
            fh.write(f"\nrisk head ({risk_out['mode']}): {risk_out['score']:.4f}\n")
            fh.write(f"  {risk_out['label_source']}\n")
            fh.write(f"  {risk_out['clinical_validity']}\n")
        fh.write(f"\ntotal {rep['seconds_total']}s\n")
    print(f"\nwrote {out_dir}/report.json, summary.txt, patches.csv")
    print(f"total {rep['seconds_total']}s")


if __name__ == "__main__":
    main()
