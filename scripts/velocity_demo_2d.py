#!/usr/bin/env python3
"""Planar tests of the particle velocity used by MPAS-PartMC.

The model (ext/MPAS-Model/src/core_atmosphere/dynamics/mpas_atm_partmc.F,
lagr_rt_setup, rt_mass_flux, lagr_vel, lagr_move) builds the horizontal mass
flux inside each Voronoi cell from the cell's own edge mass fluxes:

  * the cell is split into triangles (centre, vertex a_i, vertex b_i = a_{i+1}),
    numbered counter-clockwise;
  * the divergence D = sum_i F_i / sum_i A_i is uniform over the cell;
  * the spoke fluxes g_i (through the spoke centre -> a_i, from T_{i-1} into
    T_i) follow from g_{i+1} = g_i + D A_i - F_i, with g_1 = 0;
  * the free constant (a circulation about the centre) is removed by
    sum_i g_i / l_i = 0, l_i = |a_i|;
  * in T_i the mass flux is the lowest-order Raviart-Thomas (RT0) field
    m(r) = (F_i r + g_{i+1}(r - a_i) - g_i(r - b_i)) / (2 A_i);
  * the particle velocity is m / rho_c, with rho_c the cell's density;
  * particles move with a midpoint step through the step-averaged field.

This script repeats that construction on a doubly periodic planar centroidal
Voronoi mesh of the unit square, with edge fluxes computed exactly from
analytic flows, and compares it with the alternative the model used first:
cell-centre winds reconstructed from the edge normal velocities (here with
the Perot formula; MPAS uses radial basis functions) and interpolated
linearly in the triangle of cell centres that holds the point.

It writes figures/vel_reconstruction.png, vel_trajectories.png,
vel_convergence.png and vel_transport_maps.png, and prints the errors.

Usage: python3 scripts/velocity_demo_2d.py [--quick]
"""
import argparse
import time
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay, cKDTree
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection, LineCollection  # noqa: E402

FIGDIR = Path(__file__).resolve().parent.parent / "figures"
C_RT = "#1f5fbf"     # RT0 (model)
C_IN = "#d95f02"     # interpolated cell-centre winds
C_EX = "0.15"        # exact
CHUNK = 100000       # points per vectorized evaluation (memory control)


# ----------------------------------------------------------------------------
# small helpers

def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def wrapd(d):
    """Periodic difference in the unit square."""
    return d - np.round(d)


def wrapx(x):
    y = np.mod(x, 1.0)
    y[y >= 1.0] = 0.0
    return y


SHIFTS = np.array([(0, 0)] + [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)
                              if (i, j) != (0, 0)], float)


def circumcentres(T):
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    bx, by = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
    cx, cy = c[:, 0] - a[:, 0], c[:, 1] - a[:, 1]
    d = 2.0 * (bx * cy - by * cx)
    ux = (cy * (bx**2 + by**2) - by * (cx**2 + cy**2)) / d
    uy = (bx * (cx**2 + cy**2) - cx * (bx**2 + by**2)) / d
    return np.stack([a[:, 0] + ux, a[:, 1] + uy], 1)


# ----------------------------------------------------------------------------
# mesh

class Mesh:
    """Periodic planar Voronoi mesh, stored per cell like the model's rt_* arrays.

    For cell c and local edge k (counter-clockwise):
      a[c,k], b[c,k]   ends of edge k relative to the generator (b[c,k] = a[c,k+1])
      area[c,k]        area of triangle (0, a, b)
      nb[c,k]          neighbour across edge k
      toff[c,k], tidx[c,k]  the Delaunay triangle (three generators, offsets
                       relative to the generator of c) dual to vertex a[c,k]
    """

    def __init__(self, gens):
        N = len(gens)
        self.N = N
        self.gens = gens
        P = (SHIFTS[:, None, :] + gens[None]).reshape(-1, 2)
        S = Delaunay(P).simplices
        S = S[(S < N).any(1)]
        cc = circumcentres(P[S])
        sid = np.repeat(np.arange(len(S)), 3)
        v = S.ravel()
        m = v < N
        cell, sid = v[m], sid[m]
        d = cc[sid] - P[cell]
        ang = np.arctan2(d[:, 1], d[:, 0])
        o = np.lexsort((ang, cell))
        cell, sid = cell[o], sid[o]
        n = np.bincount(cell, minlength=N)
        maxn = n.max()
        start = np.r_[0, np.cumsum(n)[:-1]]
        k = np.arange(len(cell)) - start[cell]
        SI = np.full((N, maxn), -1)
        SI[cell, k] = sid
        valid = SI >= 0
        kk = np.arange(maxn)[None, :]
        nxt = np.where(kk + 1 < n[:, None], kk + 1, 0)
        rows = np.arange(N)[:, None]
        SIc = np.where(valid, SI, SI[:, :1])
        a = cc[SIc] - gens[:, None, :]
        b = a[rows, nxt]
        s1 = S[SIc]
        s2 = S[SIc[rows, nxt]]
        common = (s1[..., :, None] == s2[..., None, :]).any(-1) & (s1 != rows[..., None])
        assert np.all(common.sum(-1)[valid] == 1), "bad mesh topology"
        jp = np.where(common, s1, -1).max(-1)
        a[~valid] = 0.0
        b[~valid] = 0.0
        self.n, self.maxn, self.valid, self.nxt = n, maxn, valid, nxt
        self.a, self.b = a, b
        self.area = np.where(valid, 0.5 * cross(a, b), 0.0)
        self.cell_area = self.area.sum(1)
        self.emid = 0.5 * (a + b)
        self.elen = np.where(valid, np.hypot(*(b - a).transpose(2, 0, 1)), 0.0)
        self.spoke = np.where(valid, np.hypot(a[..., 0], a[..., 1]), 1.0)
        self.nb = np.where(valid, jp % N, 0)
        self.nboff = P[jp] - gens[:, None, :]
        self.toff = P[s1] - gens[:, None, None, :]
        self.tidx = s1 % N
        tri_c = (a + b) / 3.0
        self.centroid_offset = (self.area[..., None] * tri_c).sum(1) / self.cell_area[:, None]
        self.tree = cKDTree(gens, boxsize=1.0)
        dist = np.hypot(self.nboff[..., 0], self.nboff[..., 1])
        self.h = dist[valid].mean()          # mean distance between neighbouring centres

    def locate(self, X):
        _, c = self.tree.query(wrapx(X))
        return c, wrapd(X - self.gens[c])

    def polygons(self, cells=None, shift=0.0):
        """Cell polygons in absolute coordinates (moved by -shift in x), with periodic
        copies near the edges."""
        cells = range(self.N) if cells is None else cells
        polys, owner = [], []
        g = wrapx(self.gens - np.array([shift, 0.0]))
        for c in cells:
            p = g[c] + self.a[c, :self.n[c]]
            for s in SHIFTS:
                q = p + s
                if q[:, 0].max() > -0.05 and q[:, 0].min() < 1.05 and \
                   q[:, 1].max() > -0.05 and q[:, 1].min() < 1.05:
                    polys.append(q)
                    owner.append(c)
        return polys, np.array(owner)

    def stats(self):
        hist = np.bincount(self.n)
        ahat = self.a / self.spoke[..., None]
        ahat[~self.valid] = 0
        irr = np.hypot(*ahat.sum(1).T) / self.n
        emin = (self.elen[self.valid] / self.h).min()
        return hist, irr.mean(), emin


DEFECTS = np.array([[0.31, 0.47], [0.77, 0.21], [0.12, 0.83]])
_MESHES = {}


def build_mesh(nx, kind="smooth", lloyd=None, seed=7):
    """Centroidal Voronoi meshes of the periodic unit square.

    kind="jitter": hexagonal generators with random jitter of +-0.3 spacing and
    three Lloyd iterations; cells stay irregular at the grid scale at every
    resolution (|sum of unit spoke vectors|/n about 0.07), with 5-7 pairs.
    kind="smooth": hexagonal generators under a smooth periodic distortion
    (spacing varies by about +-25%), three extra generators at fixed points to
    make a fixed number of pentagon-heptagon defects, and Lloyd iterations.
    Cell irregularity then falls in proportion to h, as on the MPAS meshes."""
    key = (nx, kind, lloyd, seed)
    if key in _MESHES:
        return _MESHES[key]
    rng = np.random.default_rng(seed * 1000 + nx)
    ny = 2 * max(1, int(round(nx / np.sqrt(3.0))))
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy")
    x = (i + 0.5 * (j % 2) + 0.25) / nx
    y = (j + 0.5) / ny
    g = np.stack([x.ravel(), y.ravel()], 1)
    if kind == "jitter":
        g = wrapx(g + 0.6 * (rng.random(g.shape) - 0.5) / nx)
        nl = 3 if lloyd is None else lloyd
    else:
        dl = 0.25 / (2 * np.pi)
        x, y = g[:, 0], g[:, 1]
        g = np.stack([x + dl * np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y),
                      y + dl * np.sin(2 * np.pi * y) * np.cos(2 * np.pi * (x - 0.2))], 1)
        g = wrapx(np.concatenate([g, DEFECTS]))
        nl = 5 if lloyd is None else lloyd
    for _ in range(nl):
        g = wrapx(g + Mesh(g).centroid_offset)
    m = Mesh(g)
    _MESHES[key] = m
    return m


# ----------------------------------------------------------------------------
# analytic flows.  Mass flux m = (psi_y, -psi_x) (+ grad phi); the outward flux
# through a counter-clockwise edge a->b of a nondivergent field is psi(b) - psi(a).

class Deform:
    """Planar analogue of Nair and Lauritzen (2010) case 4: translation by one
    domain length in T plus a deformation that reverses at T/2."""
    steady = False

    def __init__(self, kappa=2.5, T=1.0):
        self.k, self.T, self.U = kappa, T, 1.0 / T
        self.umax = self.U + kappa

    def psi(self, x, y, t):
        xp = x - self.U * t
        return self.U * y + self.k / np.pi * np.sin(np.pi * xp)**2 * np.sin(np.pi * y)**2 \
            * np.cos(np.pi * t / self.T)

    def m(self, x, y, t):
        xp = x - self.U * t
        g = np.cos(np.pi * t / self.T)
        u = self.U + self.k * np.sin(np.pi * xp)**2 * np.sin(2 * np.pi * y) * g
        v = -self.k * np.sin(2 * np.pi * xp) * np.sin(np.pi * y)**2 * g
        return np.stack([u, v], -1)

    def rho(self, x, y):
        return np.ones_like(x)


class Cellular:
    """Steady cellular flow (closed streamlines in four vortices)."""
    steady = True

    def psi(self, x, y, t):
        return np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y) / (2 * np.pi)

    def m(self, x, y, t):
        return np.stack([np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y),
                         -np.cos(2 * np.pi * x) * np.sin(2 * np.pi * y)], -1)

    def rho(self, x, y):
        return np.ones_like(x)

    umax = 1.0


class Divergent:
    """Steady nondivergent mass flux through a non-uniform density, so that the
    velocity m/rho is divergent and the stationary particle density is rho."""
    steady = True
    U, A = 0.6, 0.4

    def psi(self, x, y, t):
        return self.U * y + self.A * np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y) / (2 * np.pi)

    def m(self, x, y, t):
        return np.stack([self.U + self.A * np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y),
                         -self.A * np.cos(2 * np.pi * x) * np.sin(2 * np.pi * y)], -1)

    def rho(self, x, y):
        return 1.0 + 0.6 * np.cos(2 * np.pi * x) * np.cos(2 * np.pi * (y - 0.25))

    umax = 2.5


class WithSource:
    """Deformational field at t=0 plus a potential part, so D != 0 (figure only)."""
    steady = True
    eps = 0.6

    def __init__(self):
        self.base = Deform()

    def m(self, x, y, t):
        e = self.eps
        mb = self.base.m(x, y, 0.0)
        gp = np.stack([-e * np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y),
                       e * np.cos(2 * np.pi * x) * np.cos(2 * np.pi * y)], -1)
        return mb + gp

    def rho(self, x, y):
        return np.ones_like(x)


GL_X, GL_W = np.polynomial.legendre.leggauss(8)


def edge_fluxes(mesh, flow, t):
    """Exact outward flux through each edge of each cell (F[c,k])."""
    A = mesh.gens[:, None, :] + mesh.a
    B = mesh.gens[:, None, :] + mesh.b
    if hasattr(flow, "psi"):
        F = flow.psi(B[..., 0], B[..., 1], t) - flow.psi(A[..., 0], A[..., 1], t)
    else:   # Gauss-Legendre on each edge
        d = B - A
        nrm = np.stack([d[..., 1], -d[..., 0]], -1)
        F = 0.0
        for xq, wq in zip(GL_X, GL_W):
            Q = A + 0.5 * (xq + 1.0) * d
            F = F + 0.5 * wq * (flow.m(Q[..., 0], Q[..., 1], t) * nrm).sum(-1)
    return np.where(mesh.valid, F, 0.0)


def cell_mean_rho(mesh, flow):
    """Cell mean of rho (edge-midpoint rule on each triangle, exact for quadratics)."""
    tot = 0.0
    for p in (0.5 * mesh.a, 0.5 * mesh.b, 0.5 * (mesh.a + mesh.b)):
        X = mesh.gens[:, None, :] + p
        tot = tot + flow.rho(X[..., 0], X[..., 1]) * mesh.area / 3.0
    return tot.sum(1) / mesh.cell_area


# ----------------------------------------------------------------------------
# RT0 reconstruction, as in rt_mass_flux

def rt_spokes(mesh, F, constraint="model"):
    D = F.sum(1) / mesh.cell_area
    inc = D[:, None] * mesh.area - F
    g = np.zeros_like(F)
    g[:, 1:] = np.cumsum(inc, 1)[:, :-1]
    g = np.where(mesh.valid, g, 0.0)
    w = np.where(mesh.valid, 1.0 / mesh.spoke, 0.0)
    if constraint == "model":          # sum_i g_i / l_i = 0
        g = g - ((g * w).sum(1) / w.sum(1))[:, None]
    elif constraint == "vort":         # zero discrete vorticity (Thuburn and Cotter 2015); not used by the model
        # sum_i m_i(centroid) . (b_i - a_i) = 0: no component along the rotated gradient of the
        # hat function of the cell center, so exact for uniform fields
        gp = g[np.arange(mesh.N)[:, None], mesh.nxt]
        cen, t = (mesh.a + mesh.b) / 3, mesh.b - mesh.a
        A2 = np.where(mesh.valid, 2 * mesh.area, 1.0)
        k0, k1, k2 = ((v * t).sum(-1) / A2 for v in (cen, cen - mesh.a, cen - mesh.b))
        num = np.where(mesh.valid, F * k0 + gp * k1 - g * k2, 0.0).sum(1)
        g = np.where(mesh.valid, g - (num / np.where(mesh.valid, k1 - k2, 0.0).sum(1))[:, None], 0.0)
    elif constraint != "none":
        raise ValueError(constraint)
    return D, g


def rt_eval(mesh, F, g, X):
    """RT0 mass flux at points X; also returns the cell of each point."""
    out = np.empty_like(X)
    cells = np.empty(len(X), int)
    for s in range(0, len(X), CHUNK):
        x = X[s:s + CHUNK]
        c, r = mesh.locate(x)
        a, b = mesh.a[c], mesh.b[c]
        w1 = a[..., 0] * r[:, None, 1] - a[..., 1] * r[:, None, 0]
        w2 = r[:, None, 0] * b[..., 1] - r[:, None, 1] * b[..., 0]
        sc = np.where(mesh.valid[c], np.minimum(w1, w2), -np.inf)
        it = sc.argmax(1)
        i = np.arange(len(x))
        ip = mesh.nxt[c, it]
        Fi, gi, gp, Ai = F[c, it], g[c, it], g[c, ip], mesh.area[c, it]
        ai, bi = a[i, it], b[i, it]
        out[s:s + CHUNK] = (Fi[:, None] * r + gp[:, None] * (r - ai) - gi[:, None] * (r - bi)) \
            / (2.0 * Ai[:, None])
        cells[s:s + CHUNK] = c
    return out, cells


# ----------------------------------------------------------------------------
# the alternative: cell-centre winds, interpolated

def perot_centre(mesh, F, rho_c):
    """Cell-centre velocity from the edge normal velocities u_n = F/(d rho_e)."""
    rho_e = 0.5 * (rho_c[:, None] + rho_c[mesh.nb])
    q = np.where(mesh.valid, F / rho_e, 0.0)
    return (mesh.emid * q[..., None]).sum(1) / mesh.cell_area[:, None]


def interp_eval(mesh, uc, X, nearest=False):
    """Linear interpolation of cell-centre winds in the triangle of centres that
    holds the point, chosen as in lagr_vel (largest smallest weight, clipped)."""
    out = np.empty_like(X)
    for s in range(0, len(X), CHUNK):
        x = X[s:s + CHUNK]
        c, r = mesh.locate(x)
        if nearest:
            out[s:s + CHUNK] = uc[c]
            continue
        p = mesh.toff[c]                  # (M, n, 3, 2)
        rr = r[:, None, :]
        det = cross(p[..., 1, :] - p[..., 0, :], p[..., 2, :] - p[..., 0, :])
        w0 = cross(p[..., 1, :] - rr, p[..., 2, :] - rr) / det
        w1 = cross(p[..., 2, :] - rr, p[..., 0, :] - rr) / det
        w2 = 1.0 - w0 - w1
        W = np.stack([w0, w1, w2], -1)
        sc = np.where(mesh.valid[c], W.min(-1), -np.inf)
        k = sc.argmax(1)
        i = np.arange(len(x))
        w = np.maximum(W[i, k], 0.0)
        w /= w.sum(1, keepdims=True)
        idx = mesh.tidx[c, k]             # (M, 3)
        out[s:s + CHUNK] = (w[..., None] * uc[idx]).sum(1)
    return out


# ----------------------------------------------------------------------------
# particle velocity and time stepping (lagr_move: midpoint step, field frozen
# at the middle of the step)

class Velocity:
    def __init__(self, mesh, flow, scheme, constraint="model"):
        self.mesh, self.flow, self.scheme, self.constraint = mesh, flow, scheme, constraint
        self.rho_c = cell_mean_rho(mesh, flow)
        self.t = None

    def set_time(self, t):
        if self.t is not None and self.flow.steady:
            return
        self.t = t
        F = edge_fluxes(self.mesh, self.flow, t)
        self.F = F
        if self.scheme == "rt":
            self.D, self.g = rt_spokes(self.mesh, F, self.constraint)
        else:
            self.uc = perot_centre(self.mesh, F, self.rho_c)

    def __call__(self, X):
        if self.scheme == "rt":
            m, c = rt_eval(self.mesh, self.F, self.g, X)
            return m / self.rho_c[c, None]
        return interp_eval(self.mesh, self.uc, X)


def exact_velocity(flow, X, t):
    m = flow.m(X[:, 0], X[:, 1], t)
    return m / flow.rho(X[:, 0], X[:, 1])[:, None]


def advect(vel, X, t0, t1, dt, callback=None, ncall=0):
    nst = max(1, int(np.ceil(abs(t1 - t0) / dt - 1e-9)))
    dt = (t1 - t0) / nst
    X = X.copy()
    calls = set(np.round(np.linspace(0, nst, ncall + 1)).astype(int)) if ncall else set()
    for s in range(nst):
        vel.set_time(t0 + (s + 0.5) * dt)
        Xm = X + 0.5 * dt * vel(X)
        X = X + dt * vel(Xm)
        if callback and (s + 1) in calls:
            callback(t0 + (s + 1) * dt, X)
    return X


def advect_exact(flow, X, t0, t1, dt):
    nst = max(1, int(np.ceil(abs(t1 - t0) / dt - 1e-9)))
    dt = (t1 - t0) / nst
    X = X.copy()
    t = t0
    for _ in range(nst):
        k1 = exact_velocity(flow, X, t)
        k2 = exact_velocity(flow, X + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = exact_velocity(flow, X + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = exact_velocity(flow, X + dt * k3, t + dt)
        X = X + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += dt
    return X


def path(vel_or_flow, X, t0, t1, dt, exact=False, nout=200):
    """Trajectory points for plotting (unwrapped)."""
    pts = [X.copy()]
    tt = np.linspace(t0, t1, nout + 1)
    for a, b in zip(tt[:-1], tt[1:]):
        if exact:
            X = advect_exact(vel_or_flow, X, a, b, dt)
        else:
            X = advect(vel_or_flow, X, a, b, dt)
        pts.append(X.copy())
    return np.array(pts)


# ----------------------------------------------------------------------------
# sampling particles

def sample_in_cells(mesh, counts, rng):
    cell = np.repeat(np.arange(mesh.N), counts)
    M = len(cell)
    cum = np.cumsum(mesh.area[cell], 1)
    u = rng.random(M) * mesh.cell_area[cell]
    k = (cum < u[:, None]).sum(1)
    k = np.minimum(k, mesh.n[cell] - 1)
    r1, r2 = rng.random(M), rng.random(M)
    flip = r1 + r2 > 1
    r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
    return mesh.gens[cell] + r1[:, None] * mesh.a[cell, k] + r2[:, None] * mesh.b[cell, k]


def counts_in_cells(mesh, X):
    c, _ = mesh.locate(X)
    return np.bincount(c, minlength=mesh.N)


# ----------------------------------------------------------------------------
# tests

def velocity_error(mesh, flow, t, X):
    F = edge_fluxes(mesh, flow, t)
    ex = flow.m(X[:, 0], X[:, 1], t)
    scale = np.sqrt((ex**2).sum(1).mean())
    res = {}
    for con in ("model", "none", "vort"):
        _, g = rt_spokes(mesh, F, con)
        m, _ = rt_eval(mesh, F, g, X)
        e = np.hypot(*(m - ex).T)
        res["rt_" + con] = (np.sqrt((e**2).mean()) / scale, e.max() / scale)
    uc = perot_centre(mesh, F, np.ones(mesh.N))
    m = interp_eval(mesh, uc, X)
    e = np.hypot(*(m - ex).T)
    res["interp"] = (np.sqrt((e**2).mean()) / scale, e.max() / scale)
    return res


def order(h, e):
    h, e = np.asarray(h), np.asarray(e)
    return np.log(e[1:] / e[:-1]) / np.log(h[1:] / h[:-1])


def chi_stat(n, E):
    """rms of (n - E)/sqrt(E), and the systematic relative deviation it implies."""
    chi2 = ((n - E)**2 / E).mean()
    sysd = np.sqrt(max(chi2 - 1.0, 0.0) / E.mean())
    return np.sqrt(chi2), sysd


# ----------------------------------------------------------------------------
# plotting helpers

def draw_mesh(ax, mesh, lw=0.4, color="0.6", cells=None):
    polys, _ = mesh.polygons(cells)
    ax.add_collection(PolyCollection(polys, facecolor="none", edgecolor=color, lw=lw))


def draw_field(ax, mesh, values, cmap, vmin, vmax, shift=0.0):
    polys, own = mesh.polygons(shift=shift)
    pc = PolyCollection(polys, array=values[own], cmap=cmap, edgecolor="face", lw=0.2)
    pc.set_clim(vmin, vmax)
    ax.add_collection(pc)
    return pc


def unwrap_path(P):
    """Break a periodic trajectory where it wraps, for plotting."""
    Q = wrapx(P.copy())
    jump = np.abs(np.diff(Q, axis=0)).max(1) > 0.5
    Q = Q.astype(float)
    out = []
    start = 0
    for i in np.nonzero(jump)[0]:
        out.append(Q[start:i + 1])
        start = i + 1
    out.append(Q[start:])
    return out


def plot_path(ax, P, **kw):
    lab = kw.pop("label", None)
    for j, seg in enumerate(unwrap_path(P)):
        ax.plot(seg[:, 0], seg[:, 1], label=lab if j == 0 else None, **kw)


# ----------------------------------------------------------------------------
# figure (a)

def fig_reconstruction(log):
    mesh = build_mesh(8, "jitter")
    flow = WithSource()
    F = edge_fluxes(mesh, flow, 0.0)
    D, g = rt_spokes(mesh, F, "model")
    uc = perot_centre(mesh, F, np.ones(mesh.N))
    c0 = mesh.locate(np.array([[0.42, 0.57]]))[0][0]
    x0 = mesh.gens[c0]
    R = 1.35 * mesh.h
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 10))
    ax1, ax2, ax3, ax4 = axs.ravel()

    # quiver points
    s = np.linspace(-R, R, 17)
    gx, gy = np.meshgrid(s, s)
    Q = x0 + np.stack([gx.ravel(), gy.ravel()], 1)
    mex = flow.m(Q[:, 0], Q[:, 1], 0.0)
    mrt, _ = rt_eval(mesh, F, g, Q)
    min_ = interp_eval(mesh, uc, Q)
    near = np.array([c0] + list(mesh.nb[c0, :mesh.n[c0]]))
    scale = 40.0
    for ax, mm, col, lab in ((ax1, mrt, C_RT, "RT0 (model)"),
                             (ax2, min_, C_IN, "interpolated center winds")):
        polys, _ = mesh.polygons(near)
        ax.add_collection(PolyCollection(polys, facecolor="none", edgecolor="k", lw=1.2))
        # spokes
        segs = []
        for c in near:
            for k in range(mesh.n[c]):
                for sh in SHIFTS:
                    p0 = mesh.gens[c] + sh
                    if np.abs(wrapd(p0 - x0)).max() < 3 * R and np.abs(p0 - x0).max() < 3 * R:
                        segs.append([p0, p0 + mesh.a[c, k]])
        ax.add_collection(LineCollection(segs, colors="0.55", lw=0.7, linestyles="--"))
        ax.quiver(Q[:, 0], Q[:, 1], mex[:, 0], mex[:, 1], color="0.6", scale=scale, width=0.004,
                  label="exact")
        ax.quiver(Q[:, 0], Q[:, 1], mm[:, 0], mm[:, 1], color=col, scale=scale, width=0.003,
                  label=lab)
        ax.set_xlim(x0[0] - R, x0[0] + R)
        ax.set_ylim(x0[1] - R, x0[1] + R)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    # flux labels on the centre cell (units 1e-3)
    for k in range(mesh.n[c0]):
        a, b = mesh.a[c0, k], mesh.b[c0, k]
        mid = x0 + 0.5 * (a + b)
        out = 0.5 * (a + b) / np.hypot(*(0.5 * (a + b)))
        ax1.text(*(mid + 0.07 * mesh.h * out), "%+.1f" % (1e3 * F[c0, k]), ha="center",
                 va="center", fontsize=9, color="k",
                 bbox=dict(boxstyle="round,pad=0.15", fc="w", ec="none", alpha=0.85))
        sp = x0 + 0.5 * a
        ax1.text(*sp, "%+.1f" % (1e3 * g[c0, k]), ha="center", va="center", fontsize=8.5,
                 color="0.25", style="italic",
                 bbox=dict(boxstyle="round,pad=0.12", fc="#eeeeee", ec="none", alpha=0.85))
    ax1.plot(*x0, "ko", ms=4)
    ax1.set_title("(a) RT0 field from the edge fluxes", fontsize=11)
    ax2.set_title("(b) linear interpolation of cell-center winds", fontsize=11)
    log.append("fig a: cell %d with %d edges, D=%.4f (domain units), sum F=%.5f"
               % (c0, mesh.n[c0], D[c0], F[c0].sum()))

    # (c) normal component along one edge of c0
    k = int(np.argmax(np.abs(F[c0, :mesh.n[c0]])))
    a, b = x0 + mesh.a[c0, k], x0 + mesh.b[c0, k]
    d = b - a
    L = np.hypot(*d)
    nrm = np.array([d[1], -d[0]]) / L
    ss = np.linspace(0.002, 0.998, 300)
    E = a + ss[:, None] * d
    eps = 1e-7
    Xin, Xout = E - eps * nrm, E + eps * nrm
    mn = lambda m: m @ nrm  # noqa: E731
    ex = mn(flow.m(E[:, 0], E[:, 1], 0.0))
    rti = mn(rt_eval(mesh, F, g, Xin)[0])
    rto = mn(rt_eval(mesh, F, g, Xout)[0])
    ini = mn(interp_eval(mesh, uc, Xin))
    nei = mn(interp_eval(mesh, uc, Xin, nearest=True))
    neo = mn(interp_eval(mesh, uc, Xout, nearest=True))
    ax3.plot(ss, ex, color=C_EX, lw=2, label="exact (mean %.3f)" % ex.mean())
    ax3.plot(ss, rti, color=C_RT, lw=2.5, label="RT0, inside cell (%.3f)" % rti.mean())
    ax3.plot(ss, rto, color="#7fb0ff", lw=1.2, ls="--",
             label="RT0, neighbor cell (%.3f)" % rto.mean())
    ax3.plot(ss, ini, color=C_IN, lw=1.8, label="interpolated (%.3f)" % ini.mean())
    ax3.plot(ss, nei, color="#7a5c99", lw=1.2, ls="-.",
             label="cell-center wind, inside (%.3f)" % nei.mean())
    ax3.plot(ss, neo, color="#b39ddb", lw=1.2, ls=":",
             label="cell-center wind, neighbor (%.3f)" % neo.mean())
    ax3.axhline(F[c0, k] / L, color="k", lw=0.6, ls=":")
    ax3.set_xlabel("position along the edge (fraction of its length)")
    ax3.set_ylabel("normal component of the mass flux")
    ax3.set_title("(c) normal component across the edge with the largest flux", fontsize=11)
    lo, hi = ax3.get_ylim()
    ax3.set_ylim(lo - 0.45 * (hi - lo), hi)
    ax3.legend(fontsize=8.5, loc="lower left", ncol=1)
    ax3.text(0.98, 0.97, "host flux / edge length = %.3f" % (F[c0, k] / L),
             transform=ax3.transAxes, fontsize=8.5, ha="right", va="top")

    # (d) divergence of the interpolated field (nondivergent flow, 16 mesh)
    m16 = build_mesh(14)
    fl = Deform()
    F16 = edge_fluxes(m16, fl, 0.0)
    uc16 = perot_centre(m16, F16, np.ones(m16.N))
    tris, divs = [], []
    for c in range(m16.N):
        for kk in range(m16.n[c]):
            p = m16.toff[c, kk]
            if not (m16.tidx[c, kk] >= c).all():   # each triangle once (owner = smallest index)
                continue
            u = uc16[m16.tidx[c, kk]]
            Mt = np.array([p[1] - p[0], p[2] - p[0]])
            gu = np.linalg.solve(Mt, u[1:, 0] - u[0, 0])
            gv = np.linalg.solve(Mt, u[1:, 1] - u[0, 1])
            for sh in SHIFTS:
                q = m16.gens[c] + p + sh
                if q[:, 0].max() > 0 and q[:, 0].min() < 1 and q[:, 1].max() > 0 and q[:, 1].min() < 1:
                    tris.append(q)
                    divs.append(gu[0] + gv[1])
    divs = np.array(divs) * fl.T
    vm = np.abs(divs).max()
    pc = PolyCollection(tris, array=divs, cmap="RdBu_r", edgecolor="face", lw=0.1)
    pc.set_clim(-vm, vm)
    ax4.add_collection(pc)
    draw_mesh(ax4, m16, lw=0.3, color="0.3")
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1)
    ax4.set_aspect("equal")
    cb = fig.colorbar(pc, ax=ax4, shrink=0.8)
    cb.set_label(r"divergence $\times\,T$")
    ax4.set_title("(d) divergence of the interpolated wind\n(nondivergent flow; RT0 gives zero)",
                  fontsize=11)
    log.append("fig a(d): max |div| of interpolated field x T on 14 mesh = %.3f; rms %.3f"
               % (vm, np.sqrt((divs**2).mean())))
    fig.tight_layout()
    fig.savefig(FIGDIR / "vel_reconstruction.png", dpi=150)
    plt.close(fig)
    return mesh, c0, F, g


# ----------------------------------------------------------------------------
# figure (b)

def fig_trajectories(log):
    mesh = build_mesh(10)
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.6))
    # steady cellular flow
    fl = Cellular()
    X0 = np.array([[0.25, 0.10], [0.25, 0.18], [0.30, 0.25], [0.62, 0.70],
                   [0.75, 0.55], [0.85, 0.75], [0.12, 0.62]])
    dt = 0.5 * mesh.h / fl.umax
    T = 1.6
    for ax, flw, X, TT in ((axs[0], fl, X0, T), (axs[1], Deform(), None, 1.0)):
        if X is None:
            X = np.array([[0.30, 0.50], [0.38, 0.40], [0.62, 0.62], [0.70, 0.45],
                          [0.20, 0.25], [0.50, 0.80]])
        draw_mesh(ax, mesh, lw=0.5, color="0.75")
        dtm = 0.5 * mesh.h / flw.umax
        pe = path(flw, X, 0, TT, dtm / 8, exact=True, nout=200)
        prt = path(Velocity(mesh, flw, "rt"), X, 0, TT, dtm, nout=200)
        pin = path(Velocity(mesh, flw, "interp"), X, 0, TT, dtm, nout=200)
        for j in range(len(X)):
            plot_path(ax, pe[:, j], color=C_EX, lw=2.2, label="exact" if j == 0 else None)
            plot_path(ax, prt[:, j], color=C_RT, lw=1.3, label="RT0 (model)" if j == 0 else None)
            plot_path(ax, pin[:, j], color=C_IN, lw=1.1, ls="--",
                      label="interpolated" if j == 0 else None)
        ax.plot(*wrapx(X.copy()).T, "ko", ms=4)
        ax.plot(*wrapx(prt[-1].copy()).T, "s", color=C_RT, ms=4, mfc="none")
        ax.plot(*wrapx(pin[-1].copy()).T, "^", color=C_IN, ms=4, mfc="none")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        e_rt = np.hypot(*wrapd(prt[-1] - pe[-1]).T).mean() / mesh.h
        e_in = np.hypot(*wrapd(pin[-1] - pe[-1]).T).mean() / mesh.h
        log.append("fig b %s: mean end error / h: RT0 %.3f, interp %.3f"
                   % (type(flw).__name__, e_rt, e_in))
    axs[0].set_title("(a) steady cellular flow, t = 0 to 1.6", fontsize=11)
    axs[1].set_title("(b) reversing deformational flow, t = 0 to T", fontsize=11)
    axs[0].legend(loc="upper left", fontsize=9, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(FIGDIR / "vel_trajectories.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# convergence tests and figure (c)

def drift_rate(mesh, flow, scheme, t=0.0, nq=6):
    """Initial rate of change of the particle number in each cell, relative to
    its content, when the particles have the stationary density rho_c (piecewise
    constant).  Computed by quadrature of the upwind number flux on each edge, so
    it carries no sampling noise.  Units 1/T."""
    vel = Velocity(mesh, flow, scheme)
    vel.set_time(t)
    p, a = mesh.nboff, mesh.a
    d = mesh.b - a
    L = np.where(mesh.valid, mesh.elen, 1.0)
    nrm = np.stack([d[..., 1], -d[..., 0]], -1) / L[..., None]
    den = cross(d, p)
    sstar = np.where(mesh.valid & (np.abs(den) > 0), -cross(a, p) / np.where(den == 0, 1, den), 0.5)
    sstar = np.clip(sstar, 0.0, 1.0)
    xq, wq = np.polynomial.legendre.leggauss(nq)
    cc, kk = np.nonzero(mesh.valid)
    S, W = [], []
    for lo, hi in ((np.zeros_like(sstar), sstar), (sstar, np.ones_like(sstar))):
        for x, w in zip(xq, wq):
            S.append((lo + (hi - lo) * 0.5 * (x + 1.0))[cc, kk])
            W.append((0.5 * w * (hi - lo) * L)[cc, kk])
    S, W = np.stack(S, 1), np.stack(W, 1)            # (nedge, 2 nq)
    base = mesh.gens[cc] + a[cc, kk]
    E = base[:, None, :] + S[..., None] * d[cc, kk][:, None, :]
    n = nrm[cc, kk][:, None, :]
    eps = 1e-7 * mesh.h
    uin = vel((E - eps * n).reshape(-1, 2)).reshape(E.shape)
    uout = vel((E + eps * n).reshape(-1, 2)).reshape(E.shape)
    rc, rn = vel.rho_c[cc][:, None], vel.rho_c[mesh.nb[cc, kk]][:, None]
    fl = rc * np.maximum((uin * n).sum(-1), 0.0) - rn * np.maximum(-(uout * n).sum(-1), 0.0)
    net = np.bincount(cc, (fl * W).sum(1), mesh.N)
    rate = -net / (vel.rho_c * mesh.cell_area)
    return np.sqrt((rate**2).mean()), np.abs(rate).max()


def convergence(log, quick):
    rng = np.random.default_rng(3)
    nxs = [7, 14, 28, 56] if quick else [7, 14, 28, 56, 112]
    Xv = rng.random((40000 if quick else 200000, 2))
    Xt = rng.random((500 if quick else 2000, 2))
    fl = Deform()
    res = {}
    for kind in ("smooth", "jitter"):
        r = res[kind] = {"h": [], "vel": [], "traj": [], "traj_small": [], "mesh": [],
                         "drift": []}
        for nx in nxs:
            t0 = time.time()
            mesh = build_mesh(nx, kind)
            hist, irr, emin = mesh.stats()
            r["h"].append(mesh.h)
            r["mesh"].append((nx, mesh.N, hist, irr, emin))
            r["vel"].append(velocity_error(mesh, fl, 0.0, Xv))
            tr = {}
            for C, key in ((0.5, "traj"), (0.125, "traj_small")):
                dt = C * mesh.h / fl.umax
                for sch in ("rt", "interp"):
                    Xe = advect(Velocity(mesh, fl, sch), Xt, 0.0, fl.T, dt)
                    e = np.hypot(*wrapd(Xe - Xt).T)
                    tr.setdefault(key, {})[sch] = (np.sqrt((e**2).mean()), e.max())
            r["traj"].append(tr["traj"])
            r["traj_small"].append(tr["traj_small"])
            dr = {}
            if kind == "smooth":
                for name, f in (("A", fl), ("B", Divergent())):
                    for sch in ("rt", "interp"):
                        dr[(name, sch)] = drift_rate(mesh, f, sch)
            r["drift"].append(dr)
            ah = mesh.a / mesh.spoke[..., None]
            ah[~mesh.valid] = 0
            log.append("%s nx=%d N=%d h=%.4f  edges/cell %s  irregularity |sum a^|/n mean %.4f "
                       "max %.3f  min edge/h=%.3f  (%.1f s)"
                       % (kind, nx, mesh.N, mesh.h, {i: int(v) for i, v in enumerate(hist) if v},
                          irr, (np.hypot(*ah.sum(1).T) / mesh.n).max(), emin, time.time() - t0))
    Xe = advect_exact(fl, Xt[:200], 0.0, fl.T, 1e-3)
    log.append("exact RK4 return error (max) = %.2e" % np.hypot(*wrapd(Xe - Xt[:200]).T).max())
    return res


def uniformity(log, quick):
    """Particles start with number proportional to cell mass and are advected;
    chi = rms (n_c - E_c)/sqrt(E_c) is about 1 for sampling noise alone."""
    rng = np.random.default_rng(11)
    out = {"series": {}, "end": {}}
    runs = [(14, 400 if not quick else 100, 3.0)]
    runs += [(nx, 100, 1.0) for nx in (7, 28)]
    for nx, ppc, tend in runs:
        mesh = build_mesh(nx)
        for name, fl in (("A", Deform()), ("B", Divergent())):
            rho_c = cell_mean_rho(mesh, fl)
            mass = rho_c * mesh.cell_area
            Ntot = ppc * mesh.N
            p = mass / mass.sum()
            E = Ntot * p
            counts = rng.multinomial(Ntot, p)
            X0 = sample_in_cells(mesh, counts, rng)
            dt = 0.5 * mesh.h / fl.umax
            for sch in ("rt", "interp"):
                ser = [(0.0,) + chi_stat(counts, E)]

                def cb(t, X):
                    ser.append((t,) + chi_stat(counts_in_cells(mesh, X), E))
                t0 = time.time()
                advect(Velocity(mesh, fl, sch), X0, 0.0, tend, dt, callback=cb,
                       ncall=int(round(10 * tend)))
                ser = np.array(ser)
                if tend > 1:
                    out["series"][(name, sch)] = ser
                out["end"][(nx, ppc, name, sch)] = (ser[0, 1], ser[-1, 1], ser[:, 1].max())
                log.append("uniformity %s nx=%d ppc=%d %s: chi0=%.3f chi(t=%.0f)=%.3f max chi=%.3f "
                           "(%d particles, %.1f s)"
                           % (name, nx, ppc, sch, ser[0, 1], tend, ser[-1, 1], ser[:, 1].max(),
                              Ntot, time.time() - t0))
    out["series_nx"] = runs[0][0]
    out["series_ppc"] = runs[0][1]
    return out


def fig_convergence(res, uni, log):
    rs, rj = res["smooth"], res["jitter"]
    h = np.array(rs["h"])
    hj = np.array(rj["h"])
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 9.2))
    ax = axs[0, 0]
    for r, hh, key, col, lab, mk, ls in (
            (rs, h, "rt_model", C_RT, "RT0 (model)", "o", "-"),
            (rs, h, "interp", C_IN, "interpolated", "s", "-"),
            (rs, h, "rt_none", "0.5", "RT0, no circulation constraint", "x", "-"),
            (rj, hj, "rt_model", C_RT, "RT0 (model), jittered meshes", "o", "--"),
            (rj, hj, "rt_vort", "#2a9d8f", "RT0, zero discrete vorticity,\njittered meshes", "d",
             "--")):
        ax.loglog(hh, [v[key][0] for v in r["vel"]], ls + mk, color=col, label=lab,
                  mfc="none" if ls == "--" else None)
    e0 = rs["vel"][0]["rt_model"][0]
    ax.loglog(h, 0.5 * e0 * h / h[0], "k-", lw=0.6)
    ax.text(h[-2], 0.5 * e0 * h[-2] / h[0] * 0.55, r"$\propto h$", fontsize=9)
    e0 = rs["vel"][0]["interp"][0]
    ax.loglog(h, 0.5 * e0 * (h / h[0])**2, "k-", lw=0.6)
    ax.text(h[-2], 0.5 * e0 * (h[-2] / h[0])**2 * 0.45, r"$\propto h^2$", fontsize=9)
    ax.set_xlabel("mesh spacing $h$")
    ax.set_ylabel("rms velocity error / rms speed")
    ax.set_title("(a) velocity error, deformational flow at t = 0", fontsize=11)
    ax.legend(fontsize=7.5, loc="lower right")
    ax = axs[0, 1]
    for r, hh, ls, suf in ((rs, h, "-", ""), (rj, hj, "--", ", jittered meshes")):
        for sch, col, lab, mk in (("rt", C_RT, "RT0 (model)", "o"),
                                  ("interp", C_IN, "interpolated", "s")):
            ax.loglog(hh, [v[sch][0] for v in r["traj"]], ls + mk, color=col, label=lab + suf,
                      mfc="none" if ls == "--" else None)
            if ls == "-":
                ax.loglog(hh, [v[sch][0] for v in r["traj_small"]], "+", color="k", ms=9,
                          label="Courant number / 4" if sch == "rt" else None)
    e0 = rs["traj"][0]["rt"][0]
    ax.loglog(h, 0.5 * e0 * h / h[0], "k-", lw=0.6)
    ax.text(h[-2], 0.5 * e0 * h[-2] / h[0] * 0.55, r"$\propto h$", fontsize=9)
    e0 = rs["traj"][0]["interp"][0]
    ax.loglog(h, 0.5 * e0 * (h / h[0])**2, "k-", lw=0.6)
    ax.text(h[-2], 0.5 * e0 * (h[-2] / h[0])**2 * 0.45, r"$\propto h^2$", fontsize=9)
    ax.set_xlabel("mesh spacing $h$")
    ax.set_ylabel("rms position error after one period")
    ax.set_title("(b) return error, reversing deformational flow", fontsize=11)
    ax.legend(fontsize=7.5, loc="lower right")
    ax = axs[1, 0]
    for name, ls in (("A", "-"), ("B", "--")):
        for sch, col in (("rt", C_RT), ("interp", C_IN)):
            s = uni["series"][(name, sch)]
            ax.plot(s[:, 0], s[:, 1], ls, color=col, marker="o", ms=2.5,
                    label="%s, %s" % ("RT0" if sch == "rt" else "interpolated",
                                      "uniform density" if name == "A" else "non-uniform density"))
    ax.axhline(1.0, color="k", lw=0.6)
    ax.set_xlabel("time / T")
    ax.set_ylabel(r"$\chi$ = rms of $(n_c - E_c)/\sqrt{E_c}$")
    ax.set_title("(c) particle counts per cell (%d-column mesh, %d per cell)"
                 % (uni["series_nx"], uni["series_ppc"]), fontsize=11)
    ax.legend(fontsize=8)
    ax = axs[1, 1]
    floor = 1e-4
    for name, ls in (("A", "-"), ("B", "--")):
        for sch, col, mk in (("rt", C_RT, "o"), ("interp", C_IN, "s")):
            v = np.array([d[(name, sch)][0] for d in rs["drift"]])
            ax.loglog(h, np.maximum(v, floor), ls + mk, color=col,
                      label="%s, %s" % ("RT0" if sch == "rt" else "interpolated",
                                        "uniform density" if name == "A" else "non-uniform density"))
    ax.set_xlabel("mesh spacing $h$")
    ax.set_ylabel("rms relative drift rate of cell contents (1/T)")
    ax.set_title("(d) drift of a stationary population", fontsize=11)
    ax.text(0.03, 0.06, "RT0: zero to round-off ($<10^{-12}$), drawn at $10^{-4}$",
            transform=ax.transAxes, fontsize=8.5)
    ax.legend(fontsize=8, loc="center right")
    for ax in (axs[0, 0], axs[0, 1], axs[1, 1]):
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks([0.02, 0.05, 0.1])
        ax.set_xticklabels(["0.02", "0.05", "0.1"])
    fig.tight_layout()
    fig.savefig(FIGDIR / "vel_convergence.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# figure (d): cosine bells under the reversing flow

def bells(x, y):
    q = np.full_like(x, 0.1)
    r0 = 0.15
    for xc in (1.0 / 3.0, 2.0 / 3.0):
        r = np.hypot(wrapd(x - xc), wrapd(y - 0.5))
        q = q + np.where(r < r0, 0.45 * (1 + np.cos(np.pi * r / r0)), 0.0)
    return q


def fig_transport(log, quick):
    rng = np.random.default_rng(5)
    nx = 32 if quick else 48
    mesh = build_mesh(nx)
    fl = Deform()
    # sample from q0 by rejection
    Ntot = (60000 if quick else 400000)
    Xs = []
    while sum(len(x) for x in Xs) < Ntot:
        X = rng.random((Ntot, 2))
        keep = rng.random(Ntot) < bells(X[:, 0], X[:, 1]) / 1.0
        Xs.append(X[keep])
    X0 = np.concatenate(Xs)[:Ntot]
    # exact q on a fine grid (backward trajectories); cell means from the same points
    ng = 240 if quick else 480
    s = (np.arange(ng) + 0.5) / ng
    gx, gy = np.meshgrid(s, s)
    G = np.stack([gx.ravel(), gy.ravel()], 1)
    gc, _ = mesh.locate(G)
    qint = bells(G[:, 0], G[:, 1]).mean()        # domain mean of q0
    times = [0.0, 0.5, 1.0]
    snaps = {}
    dt = 0.5 * mesh.h / fl.umax
    for sch in ("rt", "interp"):
        X = X0.copy()
        snaps[sch] = [X.copy()]
        for a, b in zip(times[:-1], times[1:]):
            X = advect(Velocity(mesh, fl, sch), X, a, b, dt)
            snaps[sch].append(X.copy())
    fig, axs = plt.subplots(2, 3, figsize=(12, 7.4))
    vmax = 1.0
    for j, t in enumerate(times):
        if t > 0:
            G0 = advect_exact(fl, G, t, 0.0, 2e-3)
        else:
            G0 = G
        qg = bells(G0[:, 0], G0[:, 1])
        qcell = np.bincount(gc, qg, mesh.N) / np.bincount(gc, minlength=mesh.N)
        ax = axs[0, j]
        img = np.roll(qg.reshape(ng, ng), -int(round(fl.U * t * ng)) % ng, axis=1)
        im = ax.imshow(img, origin="lower", extent=(0, 1, 0, 1), cmap="viridis",
                       vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_title("exact, t = %s" % ("0" if t == 0 else ("T/2" if t == 0.5 else "T")),
                     fontsize=11)
        for sch in ("rt", "interp"):
            n = counts_in_cells(mesh, snaps[sch][j])
            dens = n / mesh.cell_area / Ntot * qint
            E = qcell * mesh.cell_area * Ntot / qint
            err = np.sqrt(((dens - qcell)**2 * mesh.cell_area).sum()) / \
                np.sqrt((qcell**2 * mesh.cell_area).sum())
            noise = np.sqrt((E * (qint / (mesh.cell_area * Ntot))**2 * mesh.cell_area).sum()) / \
                np.sqrt((qcell**2 * mesh.cell_area).sum())
            chi = np.sqrt(((n - E)**2 / E).mean())
            log.append("transport %s t=%.2f: rel l2 error of cell densities %.4f (Poisson "
                       "expectation %.4f), chi %.3f" % (sch, t, err, noise, chi))
            if sch == "rt":
                ax = axs[1, j]
                draw_field(ax, mesh, dens, "viridis", 0, vmax, shift=fl.U * t)
                ax.set_title("RT0 particles per cell area, t = %s" %
                             ("0" if t == 0 else ("T/2" if t == 0.5 else "T")), fontsize=11)
    for ax in axs.ravel():
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
    fig.subplots_adjust(left=0.04, right=0.9, top=0.95, bottom=0.09, wspace=0.15, hspace=0.22)
    cax = fig.add_axes([0.92, 0.27, 0.015, 0.5])
    fig.colorbar(im, cax=cax, label="mixing ratio $q$")
    fig.text(0.5, 0.03, "frame moving with the mean flow: $x - Ut$", ha="center", fontsize=10)
    fig.savefig(FIGDIR / "vel_transport_maps.png", dpi=150)
    plt.close(fig)
    log.append("transport: nx=%d, %d cells, %d particles (mean %.0f per cell)"
               % (nx, mesh.N, Ntot, Ntot / mesh.N))


# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="abcd")
    args = ap.parse_args()
    FIGDIR.mkdir(parents=True, exist_ok=True)
    log = []
    t0 = time.time()
    if "a" in args.only:
        fig_reconstruction(log)
        print("\n".join(log)); log.clear()
    if "b" in args.only:
        fig_trajectories(log)
        print("\n".join(log)); log.clear()
    if "c" in args.only:
        res = convergence(log, args.quick)
        print("\n".join(log)); log.clear()
        uni = uniformity(log, args.quick)
        print("\n".join(log)); log.clear()
        fig_convergence(res, uni, log)
        for kind in ("smooth", "jitter"):
            r = res[kind]
            h = r["h"]
            print("\n%s meshes: velocity error (rms, max) / rms speed, deformational flow at t=0"
                  % kind)
            for i, m in enumerate(r["mesh"]):
                v = r["vel"][i]
                print("nx=%4d N=%6d h=%.5f  RT0 %.2e %.2e  interp %.2e %.2e  none %.2e  vort %.2e %.2e"
                      % (m[0], m[1], h[i], *v["rt_model"], *v["interp"], v["rt_none"][0],
                         *v["rt_vort"]))
            for key in ("rt_model", "interp", "rt_none", "rt_vort"):
                print("  order rms %-9s" % key,
                      np.round(order(h, [v[key][0] for v in r["vel"]]), 2),
                      " max", np.round(order(h, [v[key][1] for v in r["vel"]]), 2))
            print("%s meshes: return error after T (rms, max), Courant 0.5 [rms at 0.125]" % kind)
            for i in range(len(h)):
                tr, ts = r["traj"][i], r["traj_small"][i]
                print("h=%.5f RT0 %.2e %.2e [%.2e]  interp %.2e %.2e [%.2e]" % (
                    h[i], *tr["rt"], ts["rt"][0], *tr["interp"], ts["interp"][0]))
            for sch in ("rt", "interp"):
                print("  order rms %s" % sch,
                      np.round(order(h, [v[sch][0] for v in r["traj"]]), 2),
                      " max", np.round(order(h, [v[sch][1] for v in r["traj"]]), 2))
            if kind == "smooth":
                print("drift rate (rms, max) in 1/T")
                for i in range(len(h)):
                    print("h=%.5f " % h[i] + "  ".join(
                        "%s-%s %.2e %.2e" % (k[0], k[1], *v) for k, v in r["drift"][i].items()))
                for k in r["drift"][0]:
                    print("  order rms %s" % (k,),
                          np.round(order(h, [d[k][0] for d in r["drift"]]), 2))
    if "d" in args.only:
        fig_transport(log, args.quick)
        print("\n".join(log)); log.clear()
    print("total %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
