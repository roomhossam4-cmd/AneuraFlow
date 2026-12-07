"""Stress tensor and von Mises invariant for an incompressible Newtonian fluid.

ONE definition used by both arms (so they are comparable), units Pa:
    sigma_ij = -p*delta_ij + 2*mu*S_ij,   S_ij = 0.5*(du_i/dx_j + du_j/dx_i)
    deviatoric (viscous) part  tau_ij = 2*mu*S_ij        (trace-free if div u = 0)
    von Mises  sigma_vm = sqrt( 1.5 * s_ij s_ij ),  s = sigma - tr(sigma)/3 * I
Pressure drops out of s for a spherical part, so sigma_vm(full) == sigma_vm(viscous)
up to the tiny trace of 2*mu*S (the compressibility residual). The EXACT arm
therefore uses stored p, gradients and viscosity; the REAL-DATA arm uses velocity
gradients only. Both are FLUID VISCOUS stress. Neither is wall structural stress:
no wall thickness or material properties exist in this project.
Inputs: grad[..., i, j] = du_i/dx_j in 1/s, mu in Pa.s (scalar or per node), p optional (Pa).
"""
import numpy as np


def cauchy(grad, mu, p=None):
    grad = np.asarray(grad, float)
    S = 0.5 * (grad + np.swapaxes(grad, -1, -2))
    mu = np.asarray(mu, float)
    mu = mu[..., None, None] if mu.ndim else mu
    sig = 2.0 * mu * S
    if p is not None:
        sig = sig - np.asarray(p, float)[..., None, None] * np.eye(3)
    return sig


def von_mises(sigma):
    sigma = np.asarray(sigma, float)
    tr = np.trace(sigma, axis1=-2, axis2=-1)
    s = sigma - (tr / 3.0)[..., None, None] * np.eye(3)
    return np.sqrt(1.5 * np.einsum("...ij,...ij->...", s, s))


def viscous_von_mises(grad, mu):
    """Real-data arm: from velocity gradients alone. Fluid viscous stress."""
    return von_mises(cauchy(grad, mu, None))


def exact_von_mises(grad, mu, p):
    """Exact arm: full Cauchy stress with the stored pressure."""
    return von_mises(cauchy(grad, mu, p))


def grad_from_lattice(V, h_mm):
    """Central-difference du_i/dx_j (1/s) on a REGULAR full grid V (nx,ny,nz,3) m/s. Needs a full grid; edges one-sided."""
    h = h_mm * 1e-3
    g = np.empty(V.shape[:3] + (3, 3))
    for j in range(3):
        d = np.gradient(V, h, axis=j)
        g[..., :, j] = d
    return g


def lattice_gradient_masked(xyz, V, stride=1, h=None):
    """du_i/dx_j (1/s) on a lumen-only lattice. Central difference with `stride` lattice steps,
    only where BOTH neighbours exist; else NaN (never extrapolated). V (N,3) m/s, xyz mm."""
    xyz = np.asarray(xyz, float)
    if h is None:
        u = np.unique(np.round(xyz[:, 0], 5)); h = float(np.median(np.diff(u)))
    ijk = np.rint((xyz - xyz.min(0)) / h).astype(np.int64) + stride
    dims = ijk.max(0) + stride + 1
    key = lambda a: (a[:, 0] * dims[1] + a[:, 1]) * dims[2] + a[:, 2]
    lut = -np.ones(int(np.prod(dims)), np.int64)
    lut[key(ijk)] = np.arange(len(xyz))
    g = np.full((len(xyz), 3, 3), np.nan)
    for j in range(3):
        o = np.zeros(3, np.int64); o[j] = stride
        p, m = lut[key(ijk + o)], lut[key(ijk - o)]
        ok = (p >= 0) & (m >= 0)
        g[ok, :, j] = (V[p[ok]] - V[m[ok]]) / (2 * stride * h * 1e-3)
    return g
