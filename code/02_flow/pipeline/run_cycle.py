#!/usr/bin/env python3
"""Cycle metrics (TAWSS, OSI, RRT) from a multi-phase lumen-lattice velocity file.

    python3 run_cycle.py --config config_cycle_piv.json

config: {"id": "ICA007_piv", "path": "...npz", "keys": {"xyz": "xyz", "V": "V", "t": "t", "mask": null},
         "mu_pa_s": 0.00345, "out_dir": "out"}
V is (T, N, 3) in m/s, xyz is (N, 3) in mm, t in seconds (omit t -> uniform steps of 1).
Writes out/<id>/cycle.npz (wall xyz, tawss, osi, rrt), cycle_report.json, fig_cycle_wall.png.
Refuses fewer than 8 phases. Values are NOT validated on real data; see README.
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from afpipe.cycle import cycle_metrics
from afpipe.lattice_wss import wss_series
from afpipe import viz


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    cfg = json.load(open(ap.parse_args().config))
    z = np.load(cfg["path"])
    k = cfg.get("keys", {})
    xyz = z[k.get("xyz", "xyz")].astype(float)
    V = z[k.get("V", "V")].astype(float)
    mk = k.get("mask")
    if mk:
        m = z[mk].astype(bool); xyz, V = xyz[m], V[:, m]
    tk = k.get("t", "t")
    t = z[tk].astype(float) if tk and tk in z.files else np.arange(V.shape[0], dtype=float)
    mu = float(cfg.get("mu_pa_s", 0.00345))
    tau, w = wss_series(xyz, V, mu)
    dt = float(np.median(np.diff(t)))
    fd = float(np.median(np.linalg.norm(V[1:] - V[:-1], axis=2).mean(1)))
    clos = float(np.linalg.norm(V[-1] - V[0], axis=1).mean())
    m = cycle_metrics(np.concatenate([tau, tau[:1]], 0), np.append(t, t[-1] + dt))
    out_dir = os.path.join(cfg.get("out_dir", "out"), cfg["id"]); os.makedirs(out_dir, exist_ok=True)
    wall = xyz[w["node"]]
    np.savez_compressed(os.path.join(out_dir, "cycle.npz"), wall_xyz_mm=wall, tawss_pa=m["tawss"], osi=m["osi"], rrt_per_pa=m["rrt"])
    rep = dict(id=cfg["id"], n_phases=int(V.shape[0]), dt_s=dt, lattice_h_mm=w["h"], n_wall_nodes=int(len(wall)),
               closure_ratio_first_vs_last_over_step=clos / fd, mu_pa_s_ASSUMED=mu,
               tawss_mean_pa=float(m["tawss"].mean()), osi_mean=float(m["osi"].mean()), osi_frac_above_0p1=float((m["osi"] > 0.1).mean()),
               rrt_median_per_pa=float(np.median(m["rrt"])),
               validity="UNVALIDATED on real data: one-lattice-step gradient, staircase wall, noise-biased OSI. No reference exists.")
    json.dump(rep, open(os.path.join(out_dir, "cycle_report.json"), "w"), indent=1)
    if len(wall) >= 300:
        viz.make_cycle(wall, m["tawss"], m["osi"], m["rrt"], out_dir, cfg["id"])
    print(json.dumps(rep, indent=1)); print("wrote", out_dir)


if __name__ == "__main__":
    main()
