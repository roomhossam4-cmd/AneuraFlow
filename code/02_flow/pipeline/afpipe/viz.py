"""Plots from fields.npz arrays: 3D velocity, WSS, von Mises (experimental), training-loss convergence.
OSI needs a multi-phase case and is plotted by make_cycle(); single-snapshot cases have no OSI.
Honest labels are part of each title."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _sub(n, k=20000, seed=0):
    return np.arange(n) if n <= k else np.random.default_rng(seed).choice(n, k, replace=False)


def _scatter3d(ax, xyz, val, title, cmap, label, vmax=None):
    sc = ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=val, s=1.2, cmap=cmap, vmin=0,
                    vmax=vmax if vmax is not None else np.percentile(val, 99), rasterized=True)
    ax.set_title(title, fontsize=8); ax.set_axis_off(); ax.view_init(elev=22, azim=40)
    plt.colorbar(sc, ax=ax, shrink=0.6, pad=0.02, label=label)


def make_all(a, out_dir, case):
    i = _sub(len(a["fluid_xyz_mm"]))
    fig = plt.figure(figsize=(7, 5.6))
    _scatter3d(fig.add_subplot(111, projection="3d"), a["fluid_xyz_mm"][i], a["speed_ms"][i],
               f"{case}: reconstructed velocity magnitude (3D, subsample of lumen nodes)", "viridis", "m/s")
    fig.savefig(os.path.join(out_dir, "fig_velocity3d.png"), dpi=150, bbox_inches="tight"); plt.close(fig)
    if "wss_pa" in a:
        j = _sub(len(a["wall_xyz_mm"]))
        fig = plt.figure(figsize=(7, 5.6))
        _scatter3d(fig.add_subplot(111, projection="3d"), a["wall_xyz_mm"][j], a["wss_pa"][j],
                   f"{case}: wall shear stress, near-wall estimate (not a CFD solve)", "plasma", "Pa")
        fig.savefig(os.path.join(out_dir, "fig_wss.png"), dpi=150, bbox_inches="tight"); plt.close(fig)
    fig = plt.figure(figsize=(7, 5.6))
    _scatter3d(fig.add_subplot(111, projection="3d"), a["fluid_xyz_mm"][i], a["viscous_von_mises_pa"][i],
               f"{case}: fluid VISCOUS von Mises (experimental, unvalidated; not wall stress)", "magma", "Pa")
    fig.savefig(os.path.join(out_dir, "fig_von_mises_viscous.png"), dpi=150, bbox_inches="tight"); plt.close(fig)
    h = a["loss_history"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.semilogy(h[:, 0], h[:, 1])
    ax.set_xlabel("training step"); ax.set_ylabel("data loss (normalised velocity MSE)")
    ax.set_title(f"{case}: training-loss convergence (data term only; this model has no physics term)", fontsize=8)
    fig.savefig(os.path.join(out_dir, "fig_loss.png"), dpi=150, bbox_inches="tight"); plt.close(fig)


def make_cycle(wall_xyz, tawss, osi, rrt, out_dir, case):
    j = _sub(len(wall_xyz))
    fig = plt.figure(figsize=(12, 4))
    for k, (v, n, c, lab) in enumerate(((tawss, "TAWSS", "viridis", "Pa"), (osi, "OSI", "plasma", "-"),
                                        (np.minimum(rrt, np.percentile(rrt, 95)), "RRT (clipped p95)", "cividis", "1/Pa"))):
        _scatter3d(fig.add_subplot(1, 3, k + 1, projection="3d"), wall_xyz[j], v[j], f"{case}: {n}", c, lab)
    fig.suptitle("UNVALIDATED on real data: one-lattice-step wall shear, staircase wall, OSI biased up by noise", fontsize=8, y=0.98)
    fig.savefig(os.path.join(out_dir, "fig_cycle_wall.png"), dpi=150, bbox_inches="tight"); plt.close(fig)
