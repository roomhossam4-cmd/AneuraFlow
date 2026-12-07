"""Case loading for the AneuraFlow pipeline.

Three sources are supported. Each returns the same dict so the rest of the
pipeline never has to know where the data came from:

    fluid : (N,3) float64  points inside the vessel lumen (mm)
    vel   : (M,3) float64  measured velocity at a SUBSET of fluid points (m/s)
    vidx  : (M,)  int      index of each measured point into `fluid`
    wall  : (K,3) float64 or None   wall-surface points (mm)
    wss   : (K,)  float64 or None   ground-truth wall shear stress (Pa), if known
    meta  : dict           free-form provenance written into the report

Sources
-------
carotid_npz  Eulzer carotid CFD cases (Zenodo 10.5281/zenodo.10695923, CC BY 4.0).
             Keys are either "<case>__xt/vs/xw/ws" (the bundled file) or plain
             "xt/vs/xw/ws" (the per-case files).
purr_mri_npz PURR 3312 4D-flow MRI (CC0). Keys xyz, V (T,N,3), mask.
             No wall points and no WSS truth: wall is None.
generic_npz  Anything you have prepped yourself: fluid, vel, vidx (optional),
             wall (optional), wss (optional).
"""
import numpy as np


def _get(d, case, key):
    for k in (f"{case}__{key}", key):
        if k in d:
            return np.asarray(d[k], dtype=np.float64)
    return None


def load_case(cfg):
    c = cfg["case"]
    src, path, case = c["source"], c["path"], c["id"]
    z = np.load(path, allow_pickle=True)
    if src == "carotid_npz":
        fluid = _get(z, case, "xt")
        vel_all = _get(z, case, "vs")
        wall = _get(z, case, "xw")
        wss = _get(z, case, "ws")
        if fluid is None:
            raise KeyError(f"{path} has no xt/{case}__xt for case {case!r}")
        vidx = np.arange(len(fluid))
        vel = vel_all
        # The Eulzer archive stores positions in METRES (bounding box ~0.06).
        # Everything downstream works in mm, so convert once, here.
        diag = float(np.linalg.norm(fluid.max(0) - fluid.min(0)))
        unit_scale = 1000.0 if diag < 1.0 else 1.0
        fluid = fluid * unit_scale
        if wall is not None:
            wall = wall * unit_scale
        meta = {"source": "Eulzer carotid CFD (Zenodo 10695923, CC BY 4.0)",
                "has_wall": wall is not None, "has_wss_truth": wss is not None,
                "position_units_in": "m" if unit_scale != 1.0 else "mm",
                "positions_used": "mm", "velocity_units": "m/s",
                "wss_units": "Pa"}
    elif src == "purr_mri_npz":
        xyz = z["xyz"].astype(np.float64)
        V = z["V"].astype(np.float64)          # (T, N, 3)
        mask = z["mask"].astype(bool)
        fluid = xyz[mask]
        phase = c.get("phase", "peak")
        if phase == "peak":
            sp = np.linalg.norm(V[:, mask], axis=2).mean(1)
            t = int(sp.argmax())
        else:
            t = int(phase)
        vel = V[t][mask]
        vidx = np.arange(len(fluid))
        wall, wss = None, None
        meta = {"source": "PURR 3312 4D-flow MRI (CC0)", "phase_used": t,
                "n_phases": int(V.shape[0]), "has_wall": False, "has_wss_truth": False}
    elif src == "generic_npz":
        fluid = z["fluid"].astype(np.float64)
        vel = z["vel"].astype(np.float64)
        vidx = z["vidx"].astype(int) if "vidx" in z else np.arange(len(fluid))
        wall = z["wall"].astype(np.float64) if "wall" in z else None
        wss = z["wss"].astype(np.float64) if "wss" in z else None
        meta = {"source": "user-supplied generic npz",
                "has_wall": wall is not None, "has_wss_truth": wss is not None}
    else:
        raise ValueError(f"unknown case.source {src!r}")
    meta["case"] = case
    meta["n_fluid"] = int(len(fluid))
    meta["n_measured"] = int(len(vel))
    if wall is not None:
        meta["n_wall"] = int(len(wall))
    return dict(fluid=fluid, vel=vel, vidx=vidx, wall=wall, wss=wss, meta=meta)
