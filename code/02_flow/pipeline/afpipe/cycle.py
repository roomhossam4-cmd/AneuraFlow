"""Cycle metrics from a wall-shear-VECTOR time series: TAWSS, OSI, RRT.

Definitions (He & Ku 1996; Himburg 2004):
    TAWSS = (1/T) * integral |tau(t)| dt
    OSI   = 0.5 * (1 - |integral tau dt| / integral |tau| dt)        in [0, 0.5]
    RRT   = 1 / ((1 - 2*OSI) * TAWSS) = 1 / |(1/T) integral tau dt|   [1/Pa]

Needs the full shear VECTOR at each time, not its magnitude, and samples that
cover one whole cardiac cycle. A magnitude-only series gives OSI = 0 by
construction, so it is refused. Two time points is not a cycle: refused.
Uniform or non-uniform time axes are handled with the trapezoid rule.
Units: tau in Pa, t in seconds (OSI is time-scale free).
"""
import numpy as np

EPS = 1e-12


def _check(tau, t):
    tau = np.asarray(tau, float)
    if tau.ndim != 3 or tau.shape[2] != 3:
        raise ValueError("tau must have shape (T, N, 3): a shear VECTOR per time per node; "
                         "a magnitude-only series cannot give OSI")
    if tau.shape[0] < 8:
        raise ValueError(f"{tau.shape[0]} time points is not a cardiac cycle (need >= 8)")
    t = np.asarray(t, float)
    if t.shape != (tau.shape[0],) or np.any(np.diff(t) <= 0):
        raise ValueError("t must be strictly increasing with one entry per time point")
    return tau, t


def _trapz(y, t):
    return (np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(y, t, axis=0)


def cycle_metrics(tau, t):
    """Return dict of per-node arrays: tawss, osi, rrt, mean_vec_mag."""
    tau, t = _check(tau, t)
    T = t[-1] - t[0]
    mag = np.linalg.norm(tau, axis=2)
    int_mag = _trapz(mag, t)
    int_vec = np.linalg.norm(_trapz(tau, t), axis=1)
    tawss = int_mag / T
    osi = 0.5 * (1.0 - int_vec / np.maximum(int_mag, EPS))
    osi = np.where(int_mag < EPS, 0.0, osi)
    mean_vec = int_vec / T
    rrt = 1.0 / np.maximum(mean_vec, EPS)      # = 1/((1-2 OSI) TAWSS), finite at OSI -> 0.5
    return dict(tawss=tawss, osi=np.clip(osi, 0, 0.5), rrt=rrt, mean_vec_mag=mean_vec)
