#!/usr/bin/env python3
"""Tests of the particle velocity on the MPAS meshes of the sphere with an analytic flow.

The flow is the reversing deformational flow with zonal transport of Nair and Lauritzen (2010, case 4) with a
period of 12 days. Every particle returns to its start after one period. The edge fluxes are exact differences
of the stream function. Schemes: "rt" is lagr_rt_setup / rt_mass_flux / lagr_move of mpas_atm_partmc.F, and
"interp" is the control, cell-center winds from the edge fluxes (Perot) interpolated linearly in the triangle of
cell centers. The stream function gives the mass flux, so a population proportional to the air density stays so.

  srun python sphere_test.py path MESH.nc DT_SECONDS OUT.npz        return error and velocity error
  srun python sphere_test.py uniform MESH.nc DT_SECONDS OUT.npz     counts per cell over one period
  srun python sphere_test.py disks MESH.nc DT_SECONDS OUT.npz       particles that start in two disks
"""
import sys
import time

import numpy as np
from netCDF4 import Dataset
from numba import njit, prange

T = 12 * 86400.0          # period (s)
R = 6371229.0             # radius (m); lengths below are on the unit sphere
K, W = 10.0 / T, 2 * np.pi / T
EPS_RHO = 0.3


def psi(x, t):
    """Stream function on the unit sphere (1/s); x are unit vectors."""
    lon = np.arctan2(x[..., 1], x[..., 0]) - W * t
    s = x[..., 2]
    return K * np.sin(lon)**2 * (1 - s * s) * np.cos(np.pi * t / T) - W * s


def wind(x, t):
    lam = np.arctan2(x[..., 1], x[..., 0])
    lon, s = lam - W * t, x[..., 2]
    c = np.sqrt(1 - s * s)
    g = np.cos(np.pi * t / T)
    u = K * np.sin(lon)**2 * 2 * s * c * g + W * c
    v = K * np.sin(2 * lon) * c * g
    return np.stack([-np.sin(lam) * u - s * np.cos(lam) * v, np.cos(lam) * u - s * np.sin(lam) * v, c * v], -1)


def rho(x, uniform):
    """Air density: 1, or a zonal wave 3 with an amplitude of 30%."""
    if uniform:
        return np.ones(x.shape[:-1])
    lam = np.arctan2(x[..., 1], x[..., 0])
    return 1 + EPS_RHO * np.cos(3 * lam) * (1 - x[..., 2]**2)**1.5


class Mesh:
    def __init__(self, path):
        d = Dataset(path)
        get = lambda *n: np.stack([np.asarray(d[k][:], float) for k in n], -1)
        c, v = get("xCell", "yCell", "zCell"), get("xVertex", "yVertex", "zVertex")
        c /= np.linalg.norm(c, axis=1)[:, None]
        v /= np.linalg.norm(v, axis=1)[:, None]
        self.n = np.asarray(d["nEdgesOnCell"][:], np.int64)
        self.N = N = len(c)
        voc = np.asarray(d["verticesOnCell"][:], np.int64) - 1
        cov = np.asarray(d["cellsOnVertex"][:], np.int64) - 1
        M = self.n.max()
        self.c, voc = c, voc[:, :M]
        ok = np.arange(M)[None] < self.n[:, None]
        self.ok = ok
        voc = np.where(ok, voc, voc[:, :1])
        e1 = v[voc[:, 0]] - c
        e1 -= (e1 * c).sum(1)[:, None] * c
        e1 /= np.linalg.norm(e1, axis=1)[:, None]
        e2 = np.cross(c, e1)
        d0 = v[voc] - c[:, None]
        ang = np.arctan2((d0 * e2[:, None]).sum(-1), (d0 * e1[:, None]).sum(-1))
        order = np.argsort(np.where(ok, ang, 99.0), 1)
        voc = np.take_along_axis(voc, order, 1)
        rows = np.arange(N)
        nxt = np.where(np.arange(M)[None] + 1 < self.n[:, None], np.arange(M)[None] + 1, 0)
        vb = voc[rows[:, None], nxt]
        proj = lambda p: (p - c[:, None]) - ((p - c[:, None]) * c[:, None]).sum(-1)[..., None] * c[:, None]
        self.pa, self.pb = v[voc], v[vb]
        self.a, self.b = proj(self.pa), proj(self.pb)
        self.area = np.where(ok, 0.5 * (np.cross(self.a, self.b) * c[:, None]).sum(-1), 0.0)
        assert (self.area[ok] > 0).all()
        self.cell_area = np.asarray(d["areaCell"][:], float)
        self.cell_area *= 4 * np.pi / self.cell_area.sum()
        # neighbor across edge i: the cell that shares both vertices
        cj, ck = cov[voc], cov[vb]
        com = (cj[..., :, None] == ck[..., None, :]).any(-1) & (cj != rows[:, None, None])
        assert (com.sum(-1)[ok] == 1).all()
        self.nb = np.where(ok, np.where(com, cj, -1).max(-1), 0)
        self.tri = cov[voc]                      # cells around vertex a_i
        dist = np.arccos(np.clip((c[self.nb] * c[:, None]).sum(-1), -1, 1))
        self.h = dist[ok].mean() * R             # mean distance between neighboring centers (m)
        self.spoke = np.where(ok, np.linalg.norm(self.a, axis=-1), 1.0)
        irr = np.linalg.norm(np.where(ok[..., None], self.a / self.spoke[..., None], 0).sum(1), axis=-1) / self.n
        self.irr = (irr * self.cell_area).sum() / self.cell_area.sum(), np.percentile(irr, 99), irr.max()

    def flux(self, t):
        return np.where(self.ok, psi(self.pa, t) - psi(self.pb, t), 0.0)

    def spokes(self, F):
        D = F.sum(1) / self.area.sum(1)
        g = np.zeros_like(F)
        g[:, 1:] = np.cumsum(D[:, None] * self.area - F, 1)[:, :-1]
        g = np.where(self.ok, g, 0.0)
        w = np.where(self.ok, 1 / self.spoke, 0.0)
        return g - ((g * w).sum(1) / w.sum(1))[:, None]

    def perot(self, F):
        """Mass flux vector at the cell center: sum of (edge midpoint - center) times outward flux, over the area."""
        return (0.5 * (self.a + self.b) * F[..., None]).sum(1) / self.area.sum(1)[:, None]


@njit(inline="always")
def tp(a, b, c):
    return (a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2])
            + a[2] * (b[0] * c[1] - b[1] * c[0]))


@njit
def find(p, k, n, nb, c):
    while True:
        best, kb = p[0] * c[k, 0] + p[1] * c[k, 1] + p[2] * c[k, 2], k
        for i in range(n[k]):
            j = nb[k, i]
            d = p[0] * c[j, 0] + p[1] * c[j, 1] + p[2] * c[j, 2]
            if d > best:
                best, kb = d, j
        if kb == k:
            return k
        k = kb


@njit
def vel_rt(p, k, n, nb, c, a, b, area, F, g, rc, out):
    k = find(p, k, n, nb, c)
    r = (p[0] - c[k, 0], p[1] - c[k, 1], p[2] - c[k, 2])
    it, best = 0, -1e30
    for i in range(n[k]):
        m = min(tp(c[k], a[k, i], r), tp(c[k], r, b[k, i]))
        if m > best:
            best, it = m, i
    ip = it + 1 if it + 1 < n[k] else 0
    f = 1 / (2 * area[k, it] * rc[k])
    s = 0.0
    for q in range(3):
        out[q] = f * (F[k, it] * r[q] + g[k, ip] * (r[q] - a[k, it, q]) - g[k, it] * (r[q] - b[k, it, q]))
        s += out[q] * p[q]
    for q in range(3):
        out[q] -= s * p[q]


@njit
def vel_in(p, k, n, nb, c, tri, uc, out):
    k = find(p, k, n, nb, c)
    best = -1e30
    bw = (1.0, 0.0, 0.0)
    bt = (k, k, k)
    for i in range(n[k]):
        t0, t1, t2 = tri[k, i, 0], tri[k, i, 1], tri[k, i, 2]
        det = tp(c[t0], c[t1], c[t2])
        w = (tp(p, c[t1], c[t2]) / det, tp(c[t0], p, c[t2]) / det, tp(c[t0], c[t1], p) / det)
        m = min(w[0], w[1], w[2])
        if m > best:
            best, bw, bt = m, w, (t0, t1, t2)
    w0, w1, w2 = max(bw[0], 0.0), max(bw[1], 0.0), max(bw[2], 0.0)
    sw = w0 + w1 + w2
    s = 0.0
    for q in range(3):
        out[q] = (w0 * uc[bt[0], q] + w1 * uc[bt[1], q] + w2 * uc[bt[2], q]) / sw
        s += out[q] * p[q]
    for q in range(3):
        out[q] -= s * p[q]


@njit(parallel=True)
def step(X, cell, dt, rt, n, nb, c, a, b, area, tri, F, g, rc, uc):
    """One midpoint step with the field of this step."""
    nblk = 1024
    for ib in prange(nblk):
        v, xm = np.zeros(3), np.zeros(3)
        for i in range(ib * len(X) // nblk, (ib + 1) * len(X) // nblk):
            x, k = X[i], cell[i]
            for stage in range(2):
                y = x if stage == 0 else xm
                if rt:
                    vel_rt(y, k, n, nb, c, a, b, area, F, g, rc, v)
                else:
                    vel_in(y, k, n, nb, c, tri, uc, v)
                f = dt * (0.5 if stage == 0 else 1.0)
                s = 0.0
                for q in range(3):
                    xm[q] = x[q] + f * v[q]
                    s += xm[q]**2
                s = s**-0.5
                for q in range(3):
                    xm[q] *= s
            x[:] = xm
            cell[i] = find(xm, k, n, nb, c)


@njit(parallel=True)
def sample(count, start, n, nb, c, a, area, b, X, cell, seed):
    """Uniform points in the cells (in the plane of each cell, then returned to the sphere)."""
    for kk in prange(len(count)):
        k = np.int64(kk)                      # a loop index of prange is unsigned
        np.random.seed(seed + k)
        tot = area[k].sum()
        for j in range(start[k], start[k] + count[k]):
            r, i = np.random.random() * tot, 0
            while i < n[k] - 1 and r > area[k, i]:
                r -= area[k, i]
                i += 1
            s, t = np.random.random(), np.random.random()
            if s + t > 1:
                s, t = 1 - s, 1 - t
            p = c[k] + s * a[k, i] + t * b[k, i]
            X[j] = p / np.sqrt((p**2).sum())
            cell[j] = find(X[j], k, n, nb, c)


@njit(parallel=True)
def fields_all(t, n, pa, pb, a, b, area, spoke, rc, F, g, uc):
    """Edge fluxes, fluxes through the interior sides and cell-center winds; same as flux, spokes and perot of Mesh."""
    gt = np.cos(np.pi * t / T)

    def ps(x):
        lon = np.arctan2(x[1], x[0]) - W * t
        return K * np.sin(lon)**2 * (1 - x[2] * x[2]) * gt - W * x[2]
    for k in prange(len(n)):
        A = D = 0.0
        for q in range(3):
            uc[k, q] = 0.0
        for i in range(n[k]):
            F[k, i] = ps(pa[k, i]) - ps(pb[k, i])
            D += F[k, i]
            A += area[k, i]
            for q in range(3):
                uc[k, q] += 0.5 * (a[k, i, q] + b[k, i, q]) * F[k, i]
        g[k, 0] = 0.0
        for i in range(n[k] - 1):
            g[k, i + 1] = g[k, i] + D / A * area[k, i] - F[k, i]
        s1 = s2 = 0.0
        for i in range(n[k]):
            s1 += g[k, i] / spoke[k, i]
            s2 += 1 / spoke[k, i]
        for i in range(n[k]):
            g[k, i] -= s1 / s2
        for q in range(3):
            uc[k, q] /= A * rc[k]


def fields(m, t, rc):
    F, g, uc = np.zeros(m.area.shape), np.zeros(m.area.shape), np.zeros((m.N, 3))
    fields_all(t, m.n, m.pa, m.pb, m.a, m.b, m.area, m.spoke, rc, F, g, uc)
    return F, g, uc


def advect(m, X, cell, dt, rt, rc, cb=None, every=1):
    ns = int(round(T / dt))
    dt = T / ns
    for i in range(ns):
        F, g, uc = fields(m, (i + 0.5) * dt, rc)
        step(X, cell, dt, rt, m.n, m.nb, m.c, m.a, m.b, m.area, m.tri, F, g, rc, uc)
        if cb and (i + 1) % every == 0:
            cb((i + 1) * dt)


@njit(parallel=True)
def field_all(X, cell, rt, n, nb, c, a, b, area, tri, F, g, rc, uc):
    V = np.zeros_like(X)
    for i in prange(len(X)):
        if rt:
            vel_rt(X[i], cell[i], n, nb, c, a, b, area, F, g, rc, V[i])
        else:
            vel_in(X[i], cell[i], n, nb, c, tri, uc, V[i])
    return V


def main():
    mode, mesh, dt, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
    m = Mesh(mesh)
    rng = np.random.default_rng(1)
    res = dict(h_km=m.h / 1e3, N=m.N, dt=dt, irr=m.irr)
    print("%s: %d cells, h = %.1f km, irregularity mean %.4f 99%% %.4f max %.4f" % (mesh, m.N, m.h / 1e3, *m.irr), flush=True)
    one = np.ones(m.N)
    F, g, uc = fields(m, 0.3 * T, one)          # the compiled field setup against the plain one
    F0 = m.flux(0.3 * T)
    err = max(abs(F - F0)[m.ok].max(), abs(g - m.spokes(F0))[m.ok].max()) / abs(F0).max(), abs(uc - m.perot(F0)).max() / abs(uc).max()
    print("compiled and plain field setup differ by %.1e and %.1e" % err)
    assert max(err) < 1e-10
    if mode == "path":
        X0 = rng.normal(size=(20000, 3))
        X0 /= np.linalg.norm(X0, axis=1)[:, None]
        c0 = np.argmax(X0[:, None, :] @ m.c[None, ::50].transpose(0, 2, 1), -1)[:, 0] * 50
        for i in range(len(X0)):
            c0[i] = find(X0[i], c0[i], m.n, m.nb, m.c)
        F, g, uc = fields(m, 0.0, one)
        ex = wind(X0, 0.0)
        for rt, name in ((True, "rt"), (False, "interp")):
            V = field_all(X0, c0, rt, m.n, m.nb, m.c, m.a, m.b, m.area, m.tri, F, g, one, uc)
            res["vel_" + name] = np.sqrt(((V - ex)**2).sum(1).mean() / (ex**2).sum(1).mean())
            for f in (1, 4):
                X, cell = X0.copy(), c0.copy()
                advect(m, X, cell, dt / f, rt, one)
                e = np.linalg.norm(X - X0, axis=1) * R / 1e3
                res["ret_%s_%d" % (name, f)] = np.sqrt((e**2).mean())
                res["pct_%s_%d" % (name, f)] = np.percentile(e, [50, 90, 99, 100])
                print(name, "dt/%d" % f, "velocity error %.4f  return error %.2f km = %.3f h; 50/90/99/100%% (km):"
                      % (res["vel_" + name], res["ret_%s_%d" % (name, f)], res["ret_%s_%d" % (name, f)] / m.h * 1e3),
                      np.round(res["pct_%s_%d" % (name, f)], 1), flush=True)
    elif mode == "disks":
        # disks with a radius of half the radius of the Earth, centered on the equator, as the cosine bells of the paper
        def points(lam0, r, az):
            e0, e1, e2 = np.array([np.cos(lam0), np.sin(lam0), 0]), np.array([-np.sin(lam0), np.cos(lam0), 0]), np.eye(3)[2]
            return (np.cos(r)[:, None] * e0 + np.sin(r)[:, None] * (np.cos(az)[:, None] * e1 + np.sin(az)[:, None] * e2))
        for k, lam0 in enumerate((5 * np.pi / 6, 7 * np.pi / 6)):
            n = 3000
            X0 = points(lam0, np.arccos(1 - rng.random(n) * (1 - np.cos(0.5))), 2 * np.pi * rng.random(n))
            az = np.linspace(0, 2 * np.pi, 6001)
            B = points(lam0, np.full(len(az), 0.5), az)              # the edge of the disk, moved with the exact wind
            res["start_%d" % k], res["edge0_%d" % k] = X0, B
            ns = 5760
            d = T / ns
            for i in range(ns // 2):
                f = lambda y, s: wind(y / np.linalg.norm(y, axis=1)[:, None], s)
                t = i * d
                k1 = f(B, t)
                k2 = f(B + 0.5 * d * k1, t + 0.5 * d)
                k3 = f(B + 0.5 * d * k2, t + 0.5 * d)
                k4 = f(B + d * k3, t + d)
                B = B + d / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                B /= np.linalg.norm(B, axis=1)[:, None]
            res["edge1_%d" % k] = B
            for rt, name in ((True, "rt"), (False, "interp")):
                X = X0.copy()
                cell = np.array([find(x, int(np.argmax(m.c @ x)), m.n, m.nb, m.c) for x in X])
                half = []
                advect(m, X, cell, dt, rt, one, lambda t: half.append(X.copy()) if abs(t - T / 2) < 1 else None)
                res["half_%s_%d" % (name, k)], res["end_%s_%d" % (name, k)] = half[0], X
                e = np.linalg.norm(X - X0, axis=1) * R / 1e3
                print("disk", k, name, "return error rms %.1f km, max %.1f km" % (np.sqrt((e**2).mean()), e.max()), flush=True)
    else:
        ppc = 400
        for un in (True, False):
            # cell mean density from the three edge midpoints of every triangle
            q = sum(rho((lambda p: p / np.linalg.norm(p, axis=-1)[..., None])(m.c[:, None] + s), un)
                    for s in (0.5 * m.a, 0.5 * m.b, 0.5 * (m.a + m.b))) / 3
            rc = (q * m.area).sum(1) / m.area.sum(1)
            mass = rc * m.cell_area
            E = ppc * m.N * mass / mass.sum()
            cnt = rng.multinomial(ppc * m.N, mass / mass.sum())
            start = np.r_[0, np.cumsum(cnt)[:-1]]
            X0, c0 = np.zeros((cnt.sum(), 3)), np.zeros(cnt.sum(), np.int64)
            sample(cnt, start, m.n, m.nb, m.c, m.a, m.area, m.b, X0, c0, 1)
            for rt, name in ((True, "rt"), (False, "interp")):
                X, cell = X0.copy(), c0.copy()
                ser = []

                def cb(t):
                    nc = np.bincount(cell, minlength=m.N)
                    ser.append((t / 86400, np.sqrt(((nc - E)**2 / E).mean()), (nc / E).min(), (nc / E).max()))
                cb(0.0)
                t0 = time.time()
                advect(m, X, cell, dt, rt, rc, cb, max(1, int(round(21600 / dt))))
                key = "%s_%s" % ("uniform" if un else "varying", name)
                res[key] = np.array(ser)
                res["end_" + key] = np.bincount(cell, minlength=m.N) / E
                print(key, "X at start, 3, 6, 9, 12 days:", np.round(np.interp([0, 3, 6, 9, 12], *res[key][:, :2].T), 3),
                      " max %.3f  (%.0f s)" % (res[key][:, 1].max(), time.time() - t0), flush=True)
    np.savez(out, **res)


if __name__ == "__main__":
    main()
