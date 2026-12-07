"""Wall shear VECTOR time series from a lattice of lumen-only velocity (PIV/MRI grids).

No wall surface is stored in these files, so one is derived: a lumen node is a
wall-adjacent node when some of its 6 lattice neighbours are missing. Only
nodes whose missing neighbours lie on ONE signed axis direction are used
(clean staircase normal); corner nodes are dropped.
tau = mu * (dv/dn)_tangential, with dv/dn = (v(inward neighbour) - v(node))/h.
No no-slip value is assumed and no wall distance is invented: the gradient is the
finite difference between the wall-adjacent node and the next node inward, so it
is a gradient AT LATTICE RESOLUTION (h), staircase geometry, not a CFD wall value.
Units: xyz in mm, v in m/s, mu in Pa.s -> tau in Pa.
"""
import numpy as np

OFFS = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])


def wall_nodes(xyz, h=None):
    xyz = np.asarray(xyz, float)
    if h is None:
        u = np.unique(np.round(xyz[:, 0], 5)); h = float(np.median(np.diff(u)))
    ijk = np.rint((xyz - xyz.min(0)) / h).astype(np.int64)
    dims = ijk.max(0) + 3
    key = lambda a: (a[..., 0] * dims[1] + a[..., 1]) * dims[2] + a[..., 2]
    lut = -np.ones(int(np.prod(dims)), np.int64)
    ijk1 = ijk + 1
    lut[key(ijk1)] = np.arange(len(xyz))
    nb = np.stack([lut[key(ijk1 + o)] for o in OFFS], 1)        # (N,6), -1 = missing
    missing = nb < 0
    nmiss = missing.sum(1)
    sel = np.where((nmiss == 1) & (missing.any(1)))[0]
    d = missing[sel].argmax(1)                                   # direction index of the missing neighbour
    inward = OFFS[d ^ 1]                                         # opposite direction, toward the lumen
    inward_idx = nb[sel, d ^ 1]
    ok = inward_idx >= 0
    return dict(node=sel[ok], inward_node=inward_idx[ok], normal_out=OFFS[d[ok]].astype(float), h=h)


def wss_series(xyz, V, mu, h=None):
    """V (T,N,3) m/s. Returns tau (T,K,3) Pa, wall dict. h in mm."""
    w = wall_nodes(xyz, h)
    n_out = w["normal_out"]
    dv = (V[:, w["inward_node"], :] - V[:, w["node"], :]) / (w["h"] * 1e-3)   # 1/s, along inward direction
    # dv/dn_out = -(dv/d inward); tangential part of the traction mu*dv/dn
    dvdn = -dv
    tn = (dvdn * n_out[None]).sum(2, keepdims=True)
    tau = mu * (dvdn - tn * n_out[None])
    return tau.astype(np.float64), w
