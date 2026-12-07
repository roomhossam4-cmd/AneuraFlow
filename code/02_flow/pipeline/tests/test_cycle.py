import os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from afpipe.cycle import cycle_metrics

t = np.linspace(0, 0.8, 200, endpoint=False)

def series(f):
    return np.stack([f, 0 * f, 0 * f], 1)[:, None, :]

def test_unidirectional_osi_zero_and_rrt_identity():
    tau = series(2.0 + np.sin(2 * np.pi * t / 0.8))
    m = cycle_metrics(tau, t)
    assert m["osi"][0] == pytest.approx(0, abs=1e-9)
    assert m["rrt"][0] == pytest.approx(1 / m["tawss"][0], rel=1e-6)

def test_pure_reversing_osi_half():
    m = cycle_metrics(series(np.sin(2 * np.pi * t / 0.8)), t)
    assert m["osi"][0] == pytest.approx(0.5, abs=1e-3)
    assert m["tawss"][0] == pytest.approx(2 / np.pi, rel=1e-2)

def test_rrt_identity_general():
    f = 1.0 + 0.7 * np.sin(2 * np.pi * t / 0.8)
    m = cycle_metrics(series(f), t)
    assert m["rrt"][0] == pytest.approx(1 / ((1 - 2 * m["osi"][0]) * m["tawss"][0]) , rel=1e-4)

def test_osi_in_range_random():
    tau = np.random.default_rng(0).normal(size=(50, 100, 3))
    m = cycle_metrics(tau, np.linspace(0, 1, 50))
    assert (m["osi"] >= 0).all() and (m["osi"] <= 0.5).all()

def test_time_scale_free_osi_and_tawss_units():
    tau = np.random.default_rng(1).normal(size=(40, 20, 3))
    a = cycle_metrics(tau, np.linspace(0, 1, 40)); b = cycle_metrics(tau, np.linspace(0, 5, 40))
    assert np.allclose(a["osi"], b["osi"]) and np.allclose(a["tawss"], b["tawss"])

def test_rotation_invariant():
    tau = np.random.default_rng(2).normal(size=(40, 20, 3))
    th = 0.7; R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    a = cycle_metrics(tau, np.linspace(0, 1, 40)); b = cycle_metrics(tau @ R.T, np.linspace(0, 1, 40))
    assert np.allclose(a["osi"], b["osi"]) and np.allclose(a["tawss"], b["tawss"])

def test_zero_wss_no_nan():
    m = cycle_metrics(np.zeros((20, 5, 3)), np.linspace(0, 1, 20))
    assert np.isfinite(m["osi"]).all() and np.isfinite(m["rrt"]).all() and (m["osi"] == 0).all()

def test_two_time_points_refused():
    with pytest.raises(ValueError):
        cycle_metrics(np.ones((2, 5, 3)), np.array([0.0, 1.0]))

def test_magnitude_only_refused():
    with pytest.raises(ValueError):
        cycle_metrics(np.ones((20, 5)), np.linspace(0, 1, 20))

def test_nonmonotonic_time_refused():
    with pytest.raises(ValueError):
        cycle_metrics(np.ones((10, 5, 3)), np.r_[np.linspace(0, 1, 9), 0.5])

def test_lattice_wss_couette_and_units():
    from afpipe.lattice_wss import wss_series
    h = 0.4
    g = np.arange(0, 6) * h
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    xyz = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    shear = 100.0                     # 1/s : u_x = shear * y(m)
    V = np.zeros((1, len(xyz), 3)); V[0, :, 0] = shear * xyz[:, 1] * 1e-3
    mu = 0.00345
    tau, w = wss_series(xyz, V, mu)
    # nodes on y faces carry the exact shear; mm->m conversion must give mu*shear
    ymin = np.isclose(xyz[w["node"], 1], 0) & (w["normal_out"][:, 1] < 0)
    assert ymin.sum() > 0
    assert np.allclose(np.linalg.norm(tau[0, ymin], axis=1), mu * shear, rtol=1e-6)
    # no zero-distance blow-up, all finite
    assert np.isfinite(tau).all()

def test_lattice_corners_dropped():
    from afpipe.lattice_wss import wall_nodes
    g = np.arange(0, 4) * 0.4
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    xyz = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    w = wall_nodes(xyz)
    assert len(w["node"]) == 6 * 4   # 6 faces x (4x4 minus edges/corners: 2x2 interior)
