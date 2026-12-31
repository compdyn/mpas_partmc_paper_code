#!/usr/bin/env python3
"""How much does it matter that a particle snapshot has the source and the time of emission of only one parent?

  python y2_parents.py OUT.npz MESH RUN_DIR:STEP [RUN_DIR:STEP ...]      (env NPROC)

The particle restart files (pmc_restart) hold the source and the time of emission of all emitted particles from which a
particle was formed (up to 20). This script matches them by the particle identifier with the snapshot (pmc_out) of the
same step and computes the same sums twice: j = 0 with the first component, as in the snapshots, and j = 1 with equal
shares for all components of a kind that fits the species (5 to 11 for BC and for particles with a carbon host, 4 for
sea-salt hosts, 12 for dust hosts). Layers: 0 = lowest 10 layers, 1 = column.
  bc[layer, j, receptor, kind, origin, age]    BC mass on particles with a carbon host
  ccn[layer, j, receptor, kind, origin, age]   number of CCN at 0.3 %
  host[layer, j, 2, size, age]                 Na mass (sea-salt hosts) and dust mass (dust hosts)
  act[j, origin, age15, 3]                     lowest 10 layers, carbon hosts: BC mass, not active at 0.1 %, at 0.3 %
  salt[j, receptor, 2, age15, 2]               the same layers, sea-salt hosts below and above 1 um: Na and Cl (mol)
  dust[j, receptor, 2, age15, 4]               dust hosts: dry mass, mass and number with > 1 % soluble mass, number
  miss[2, 3]                                   carbon, sea-salt, dust hosts: particles without a component that fits; all
"""
import os
import sys
from multiprocessing import Pool

import netCDF4
import numpy as np
from numba import njit

out, mesh, dirs = sys.argv[1], sys.argv[2], [x.split(":") for x in sys.argv[3:]]
SPEC = "SO4,NO3,Cl,NH4,MSA,ARO1,ARO2,ALK1,OLE1,API1,API2,LIM1,LIM2,CO3,Na,Ca,OIN,OC,BC".split(",")
S = SPEC.index
DENS = np.array([1800, 1800, 2200, 1800, 1800] + [1400] * 8 + [2600, 2200, 2600, 2600, 1000, 1800.0])
KAPPA = np.array([0.65, 0.65, 1.28, 0.65, 0.53, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.53, 1.28, 0.53, 0.1, 0.1, 0.0])
AGE = np.array([0, 0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 17, 20, 25, 30, 35, 40, 50, 60, 1e9])
SZ = np.array([0.1, 0.3, 1.0, 2.5, 10.0]) * 1e-6
REC = [("global", -90, 90, -180, 180), ("Arctic", 66, 90, -180, 180), ("Europe", 36, 62, -10, 40), ("East Asia", 20, 45, 100, 125),
       ("North Atlantic", 30, 55, -50, -15), ("Amazon", -15, 3, -72, -50), ("Southern Ocean", -65, -45, -180, 180),
       ("tropical Pacific", -15, 15, -170, -110), ("North Pacific", 30, 55, 160, 220), ("tropical Atlantic", 5, 25, -60, -20),
       ("South Asia", 8, 32, 68, 92), ("Sahara", 15, 32, -15, 30)]
A15 = np.array([0, 0.125, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 7, 10, 14, 21, 28, 1e9])
KK, OO, NA, NR = 13, 11, len(AGE) - 1, len(REC)
with netCDF4.Dataset(mesh) as nc:
    CLA, CLO = np.degrees(np.array(nc["latCell"][:])), (np.degrees(np.array(nc["lonCell"][:])) + 180) % 360 - 180


@njit
def i4(b, p):
    return np.int64(np.int32(np.uint32(b[p]) | np.uint32(b[p + 1]) << 8 | np.uint32(b[p + 2]) << 16 | np.uint32(b[p + 3]) << 24))


@njit
def b4(b, p):
    return np.int64(np.int32(np.uint32(b[p + 3]) | np.uint32(b[p + 2]) << 8 | np.uint32(b[p + 1]) << 16 | np.uint32(b[p]) << 24))


@njit
def i8(b, p):
    v = np.uint64(0)
    for k in range(8):
        v |= np.uint64(b[p + k]) << np.uint64(8 * k)
    return np.int64(v)


@njit
def walk(b, p0, npos, ncell, ids, start, src, tim):
    """Walk over all cells; returns the end position, the particles and the components (tim: byte positions of the times)."""
    p, ip, ic = p0, 0, 0
    for _ in range(ncell):
        n, nb = b4(b, p), b4(b, p + 4)                       # written by MPAS, big-endian; the packed particles are not
        p += 8
        q = p + 4
        if i4(b, p) != n:
            return -1, ip, ic
        for _ in range(n):
            for k in range(6):                               # vol, water-hysteresis free part: arrays
                if k == 1:
                    q += 8                                   # weight group and class
                has = i4(b, q)
                q += 4
                if has:
                    m = i4(b, q)
                    q += 4 + m * (16 if k > 3 else 8)
            q += 8 + 4                                       # core_vol, water_hyst_leg
            ids[ip] = i8(b, q)
            nc = i4(b, q + 8)
            q += 12
            start[ip] = ic
            for _ in range(nc):
                src[ic] = i4(b, q)
                tim[ic] = q + 4
                ic += 1
                q += 12
            q += 16 + 4 + 24 + 4
            ip += 1
        p += nb + 8 * npos * n
    start[ip] = ic
    return p, ip, ic


def parents(f, n):
    b = np.fromfile(f, np.uint8)
    h = [int(x) for x in b[:28].view(">i4")]
    ncell, nlev, npos, nseed = h[2], h[3], h[4], h[6]
    p = 28 + 4 * ncell + 4 * nseed
    ids, start = np.zeros(n, np.int64), np.zeros(n + 1, np.int64)
    src, tim = np.zeros(20 * n, np.int64), np.zeros(20 * n, np.int64)
    for p in range(p, p + 20000, 4):                         # the first cell: n, bytes, n, true, 20 species
        if 0 < b4(b, p) < 400 and i4(b, p + 8) == b4(b, p) and i4(b, p + 12) != 0 and i4(b, p + 16) == 20:
            break
    else:
        raise SystemExit("start of the particles not found in " + f)
    e, ip, ic = walk(b, p, npos, ncell * nlev, ids, start, src, tim)
    if e != len(b) - 8 or ip != n:
        raise SystemExit("%s: read %d of %d bytes, %d of %d particles" % (f, e, len(b), ip, n))
    t = np.stack([b[tim[:ic] + k] for k in range(8)], 1).copy().view(np.float64)[:, 0]
    return ids, start, src[:ic], t


def work(a):
    (d, step), r = a
    step = int(step)
    o = dict(bc=np.zeros((2, 2, NR, KK, OO, NA)), ccn=np.zeros((2, 2, NR, KK, OO, NA)), host=np.zeros((2, 2, 2, 6, NA)), miss=np.zeros((2, 3)),
             act=np.zeros((2, OO, 15, 3)), salt=np.zeros((2, NR, 2, 15, 2)), dust=np.zeros((2, NR, 2, 15, 4)))
    with netCDF4.Dataset("%s/pmc_out/particles_s%08d_r%05d.nc" % (d, step, r)) as f:
        n, t0 = f.n_particles, f.time_since_2000_s
        cid, lev, npart, vol, T, m, w, s1, c1, pid = (np.array(f[v][:]) for v in (
            "cell_id", "level", "n_part", "volume", "temperature", "part_mass", "part_num_conc", "part_source", "part_create_time", "part_id"))
    ids, start, src, tim = parents("%s/pmc_restart/particles_s%08d_r%05d.bin" % (d, step, r), n)
    i = np.argsort(ids)
    i = i[np.searchsorted(ids, pid, sorter=i)]
    assert (ids[i] == pid).all() and (src[start[i]] == s1).all()
    b = np.repeat(np.arange(len(npart)), npart)
    m, W, c = m[:, :19].astype(float), w * vol[b], cid[b] - 1
    v = m / DENS
    vd = np.maximum(v.sum(1), 1e-300)
    dd = (6 * vd / np.pi) ** (1 / 3)
    sc = np.sqrt(4 * (4 * 0.073 * 0.018 / (8.314 * T[b] * 1000.0)) ** 3 / (27 * np.maximum((v * KAPPA).sum(1) / vd, 1e-12) * dd ** 3))
    dst, na = m[:, [S("OIN"), S("CO3"), S("Ca")]].sum(1), m[:, S("Na")]
    host = np.column_stack([m[:, S("BC")] + m[:, S("OC")], na * 58.44 / 22.99, dst]).argmax(1)
    # one row per component: the first only, then all that fit with equal shares
    nco = np.diff(start)[i]
    P = np.repeat(np.arange(n), nco)
    k = np.arange(len(P)) - np.repeat(np.cumsum(nco) - nco, nco) + start[i][P]
    kd = src[k] % 16
    fit = np.where(host[P] == 1, kd == 4, np.where(host[P] == 2, kd == 12, (kd >= 5) & (kd <= 11)))
    nf = np.bincount(P, fit, n)
    for h in range(3):
        o["miss"][0, h] += W[(host == h) & (nf == 0)].sum()
        o["miss"][1, h] += W[host == h].sum()
    size = np.digitize(dd, SZ)
    f1 = np.where(host == 1, s1 % 16 == 4, np.where(host == 2, s1 % 16 == 12, (s1 % 16 >= 5) & (s1 % 16 <= 11)))
    for j, (p, s, t, sh) in enumerate(((np.arange(n)[f1], s1[f1], c1[f1], np.ones(f1.sum())), (P[fit], src[k][fit], tim[k][fit], 1 / nf[P[fit]]))):
        a = np.digitize(np.maximum((t0 - t) / 86400, 0), AGE) - 1
        ix = ((s % 16) * OO + (s // 16) % 16) * NA + a
        a15, low, big, dry = np.digitize(np.maximum((t0 - t) / 86400, 0), A15) - 1, lev[b[p]] <= 10, (dd[p] >= 1e-6).astype(int), m.sum(1)[p]
        y, x = low & (host[p] == 0), sh * W[p] * m[p, S("BC")]
        for q, g in enumerate((np.ones(len(p), bool), sc[p] >= 0.001, sc[p] >= 0.003)):
            o["act"][j, ..., q] += np.bincount((((s // 16) % 16) * 15 + a15)[y & g], x[y & g], OO * 15).reshape(OO, 15)
        sol = m[:, [S("SO4"), S("NO3"), S("NH4"), S("Cl")]].sum(1)[p] > 0.01 * dry
        for q, (_, y0, y1, x0, x1) in enumerate(REC):
            lo = CLO[c[p]] % 360 if x1 > 180 else CLO[c[p]]
            z = low & (CLA[c[p]] >= y0) & (CLA[c[p]] <= y1) & (lo >= x0) & (lo <= x1)
            for h, key, cols in ((1, "salt", (na[p] / 0.023, m[p, S("Cl")] / 0.0355)), (2, "dust", (dry, dry * sol, sol, np.ones(len(p))))):
                y = z & (host[p] == h)
                for e, g in enumerate(cols):
                    o[key][j, q, ..., e] += np.bincount((big * 15 + a15)[y], (sh * W[p] * g)[y], 30).reshape(2, 15)
        for L in (0, 1):
            low = (lev[b[p]] <= 10) | (L == 1)
            for q, (_, y0, y1, x0, x1) in enumerate(REC):
                lo = CLO[c[p]] % 360 if x1 > 180 else CLO[c[p]]
                z = low & (CLA[c[p]] >= y0) & (CLA[c[p]] <= y1) & (lo >= x0) & (lo <= x1)
                y = z & (host[p] == 0)
                o["bc"][L, j, q] += np.bincount(ix[y], (sh * W[p] * m[p, S("BC")])[y], KK * OO * NA).reshape(KK, OO, NA)
                y = z & (sc[p] < 0.003)
                o["ccn"][L, j, q] += np.bincount(ix[y], (sh * W[p])[y], KK * OO * NA).reshape(KK, OO, NA)
            for h, x in ((1, na), (2, dst)):
                y = low & (host[p] == h)
                o["host"][L, j, h - 1] += np.bincount((size[p] * NA + a)[y], (sh * W[p] * x[p])[y], 6 * NA).reshape(6, NA)
    return o


if __name__ == "__main__":
    jobs = [(d, r) for d in dirs for r in range(int(os.environ.get("NRANK", 512)))]
    tot = None
    with Pool(int(os.environ.get("NPROC", 4))) as pool:
        for o in pool.imap_unordered(work, jobs):
            tot = o if tot is None else {k: tot[k] + o[k] for k in o}
    np.savez_compressed(out, age=AGE, a15=A15, sz=SZ, receptors=np.array([r[0] for r in REC]), **tot)
    print("particles without a fitting component (%), carbon, sea salt, dust:", 100 * tot["miss"][0] / tot["miss"][1])
