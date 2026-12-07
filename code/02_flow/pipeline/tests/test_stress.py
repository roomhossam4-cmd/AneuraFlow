import os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from afpipe.stress import cauchy, von_mises, viscous_von_mises, exact_von_mises, grad_from_lattice

def test_simple_shear_closed_form():
    g = np.zeros((3, 3)); g[0, 1] = 100.0          # u_x = 100 y
    mu = 0.004
    assert viscous_von_mises(g, mu) == pytest.approx(np.sqrt(3) * mu * 100.0, rel=1e-12)  # sqrt(3)*tau

def test_pressure_does_not_change_von_mises():
    g = np.random.default_rng(0).normal(size=(5, 3, 3)); g -= np.trace(g, axis1=1, axis2=2)[:, None, None] / 3 * np.eye(3)
    p = np.random.default_rng(1).normal(size=5) * 1e5
    assert np.allclose(exact_von_mises(g, 0.0035, p), viscous_von_mises(g, 0.0035), rtol=1e-6)

def test_pure_hydrostatic_is_zero():
    s = -5e4 * np.eye(3)
    assert von_mises(s) == pytest.approx(0, abs=1e-8)

def test_uniaxial_equals_stress():
    s = np.diag([7.0, 0, 0]); assert von_mises(s) == pytest.approx(7.0)

def test_symmetry_and_units():
    g = np.random.default_rng(2).normal(size=(3, 3)); s = cauchy(g, 0.0035)
    assert np.allclose(s, s.T)
    assert np.allclose(cauchy(g, 0.0035), 0.0035 * (g + g.T))     # Pa = Pa.s * 1/s

def test_frame_invariance():
    rng = np.random.default_rng(3); g = rng.normal(size=(3, 3))
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    assert viscous_von_mises(Q @ g @ Q.T, 0.0035) == pytest.approx(viscous_von_mises(g, 0.0035), rel=1e-10)

def test_zero_and_nonnegative_no_nan():
    assert viscous_von_mises(np.zeros((4, 3, 3)), 0.0035).tolist() == [0, 0, 0, 0]

def test_lattice_gradient_units_mm_to_m():
    n = 8; h = 0.4
    y = np.arange(n) * h * 1e-3
    V = np.zeros((n, n, n, 3)); V[..., 0] = 100.0 * y[None, :, None]
    g = grad_from_lattice(V, h)
    assert np.allclose(g[..., 0, 1], 100.0)
    assert viscous_von_mises(g, 0.004).max() == pytest.approx(np.sqrt(3) * 0.004 * 100, rel=1e-9)

def test_masked_lattice_gradient_linear_field_and_nan_edges():
    from afpipe.stress import lattice_gradient_masked
    h = 0.4; g1 = np.arange(6) * h
    X, Y, Z = np.meshgrid(g1, g1, g1, indexing="ij")
    xyz = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    V = np.zeros((len(xyz), 3)); V[:, 0] = 100.0 * xyz[:, 1] * 1e-3
    for s in (1, 2):
        g = lattice_gradient_masked(xyz, V, stride=s)
        ok = ~np.isnan(g).any((1, 2))
        assert ok.sum() > 0 and ok.sum() < len(xyz)          # edges are NaN, never extrapolated
        assert np.allclose(g[ok, 0, 1], 100.0)
