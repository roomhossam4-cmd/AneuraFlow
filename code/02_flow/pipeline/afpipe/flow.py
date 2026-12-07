"""Stage 2: flow reconstruction and wall shear stress from sparse measurements.

The model is the Fourier-feature network that won on the carotid line in this
project: coordinates are lifted through a fixed random Fourier basis (so the
network can represent fine spatial detail) and a small MLP maps that to
velocity. It is trained on the MEASURED velocity samples only and then
evaluated on samples it never saw.

Wall shear stress is estimated the same way the carotid runs did it:
nearest fluid node, WSS = mu * |v| / d, with mu = 0.00345 Pa.s (blood) and d
the distance from the wall node to that fluid node. This is a near-wall
gradient estimate, not a CFD solve, and it is only as good as the spacing of
the measurement grid.

Nothing here is trained on the ground-truth WSS: `wss` is used only to report
a correlation after the fact.
"""
import time

from .stress import viscous_von_mises

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

MU = 0.00345          # Pa.s, dynamic viscosity of blood (used for WSS only)


class FourierMLP(nn.Module):
    def __init__(self, nfreq, width, layers, out=3):
        super().__init__()
        self.register_buffer("B", torch.zeros(3, nfreq))
        d = 2 * nfreq
        mods, prev = [], d
        for _ in range(layers):
            mods += [nn.Linear(prev, width), nn.SiLU()]
            prev = width
        mods += [nn.Linear(prev, out)]
        self.net = nn.Sequential(*mods)

    def features(self, x):
        z = 2.0 * np.pi * (x @ self.B.numpy())
        return np.concatenate([np.sin(z), np.cos(z)], 1)

    def forward(self, x):
        z = 2.0 * np.pi * (x @ self.B)
        return self.net(torch.cat([torch.sin(z), torch.cos(z)], 1))


def _norm_stats(x):
    return x.mean(0), np.abs(x - x.mean(0)).max()


def run(cfg, case, region):
    f = cfg["flow"]
    seed = int(f.get("seed", 0))
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    t0 = time.time()

    fluid = case["fluid"]
    vel = case["vel"]
    vidx = case["vidx"]
    c, S = _norm_stats(fluid)
    Xn = (fluid - c) / S
    US = float(np.abs(vel).max())

    n = len(vidx)
    order = rng.permutation(n)
    n_te = max(32, int(round(f.get("test_frac", 0.25) * n)))
    te_i, tr_i = order[:n_te], order[n_te:]

    net = FourierMLP(int(f.get("nfreq", 24)), int(f.get("width", 128)),
                     int(f.get("layers", 4)))
    g = torch.Generator().manual_seed(seed)
    net.B.copy_(torch.randn(3, int(f.get("nfreq", 24)), generator=g)
                * float(f.get("sigma", 4.0)))

    Xtr = torch.tensor(Xn[vidx[tr_i]], dtype=torch.float32)
    Ytr = torch.tensor(vel[tr_i] / US, dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=float(f.get("lr", 1e-3)))
    steps = int(f.get("steps", 800))
    bs = min(int(f.get("batch", 2048)), len(Xtr))
    hist = []
    for s in range(steps):
        sel = torch.randint(0, len(Xtr), (bs,), generator=g)
        loss = ((net(Xtr[sel]) - Ytr[sel]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if s % 10 == 0 or s == steps - 1:
            hist.append((s, float(loss.item())))

    with torch.no_grad():
        pred_te = net(torch.tensor(Xn[vidx[te_i]], dtype=torch.float32)).numpy() * US
    rel = float(np.linalg.norm(pred_te - vel[te_i]) / (np.linalg.norm(vel[te_i]) + 1e-12))

    out = {"velocity_rel_l2_heldout": round(rel, 4),
           "n_measured": int(n), "n_train": int(len(tr_i)), "n_test": int(len(te_i)),
           "steps": steps, "nfreq": int(f.get("nfreq", 24)),
           "width": int(f.get("width", 128)), "layers": int(f.get("layers", 4)),
           "mu_pa_s": MU, "seed": seed,
           "wss_method": "mu * |v| / delta at a probe point delta mm along the inward normal"}

    if case["wall"] is not None:
        with torch.no_grad():
            v_fluid = net(torch.tensor(Xn, dtype=torch.float32)).numpy() * US
        wall = case["wall"]
        d1, j1 = cKDTree(fluid).query(wall)
        u = fluid[j1] - wall
        nrm = np.linalg.norm(u, axis=1, keepdims=True)
        # coincident wall/fluid nodes have no usable normal: point them at the
        # fluid centroid instead of dividing by zero
        bad = (nrm[:, 0] < 1e-9)
        if bad.any():
            u[bad] = fluid.mean(0) - wall[bad]
            nrm = np.linalg.norm(u, axis=1, keepdims=True)
        u = u / (nrm + 1e-12)
        delta = float(f.get("wss_delta_mm", 0.2))
        probe = wall + delta * u
        with torch.no_grad():
            v_probe = net(torch.tensor((probe - c) / S,
                                       dtype=torch.float32)).numpy() * US
        # mu * du/dn with the normal distance taken in metres
        wss_est = MU * np.linalg.norm(v_probe, axis=1) / (delta / 1000.0)
        centre = np.asarray(region["centre_mm"], dtype=float)
        rad = float(region["radius_mm"])
        inreg = np.linalg.norm(wall - centre, axis=1) <= rad
        if inreg.sum() < 10:
            inreg = np.ones(len(wall), bool)
        out["wss"] = {
            "n_wall": int(len(wall)),
            "n_wall_in_region": int(inreg.sum()),
            "region_mean_pa": round(float(wss_est[inreg].mean()), 4),
            "region_min_pa": round(float(wss_est[inreg].min()), 4),
            "region_max_pa": round(float(wss_est[inreg].max()), 4),
            "region_low_fraction": round(float((wss_est[inreg] <
                                       0.5 * np.median(wss_est[inreg])).mean()), 4),
            "global_mean_pa": round(float(wss_est.mean()), 4),
        }
        if case["wss"] is not None and len(case["wss"]) == len(wss_est):
            r = float(np.corrcoef(wss_est[inreg], case["wss"][inreg])[0, 1])
            out["wss"]["corr_with_truth_in_region"] = round(r, 4)
            out["wss"]["truth_note"] = ("ground-truth WSS is used only for this "
                                        "correlation, never for training")
    else:
        out["wss"] = None
        out["wss_note"] = ("no wall points in this case, so WSS is not estimated; "
                           "the flow field is still reconstructed")
    out["wss_delta_mm"] = float(f.get("wss_delta_mm", 0.2))
    # ---- per-node arrays for export/plots (NOT json; run.py writes them to fields.npz)
    with torch.no_grad():
        v_all = net(torch.tensor(Xn, dtype=torch.float32)).numpy() * US
    # velocity gradient by autograd, total derivative (this net takes xyz only), SI units
    G = np.empty((len(Xn), 3, 3))
    for a in range(0, len(Xn), 8192):
        x = torch.tensor(Xn[a:a + 8192], dtype=torch.float32, requires_grad=True)
        u = net(x)
        for i in range(3):
            gi = torch.autograd.grad(u[:, i].sum(), x, retain_graph=(i < 2))[0].numpy()
            G[a:a + 8192, i, :] = gi * US / (S * 1e-3)       # S is in mm -> 1/s
    arrays = {"fluid_xyz_mm": fluid, "velocity_ms": v_all, "speed_ms": np.linalg.norm(v_all, axis=1),
              "viscous_von_mises_pa": viscous_von_mises(G, MU),
              "loss_history": np.array(hist)}
    if case["wall"] is not None:
        arrays.update({"wall_xyz_mm": case["wall"], "wss_pa": wss_est})
    out["von_mises_note"] = ("fluid VISCOUS von Mises from the reconstructed velocity gradient, constant mu; "
                             "not wall structural stress; unvalidated on real data (see docs/VON_MISES_NOTE.md)")
    out["_arrays"] = arrays
    out["seconds"] = round(time.time() - t0, 1)
    return out
