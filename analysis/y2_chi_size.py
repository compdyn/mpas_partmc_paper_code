#!/usr/bin/env python3
"""Mixing state index chi_a (BC, dust, sea salt, POM, SOA, SIA) by particle size, from the snapshots of 2022.

  python y2_chi_size.py OUT.npz MESH DIR...

All particles of a column in the lowest 10 layers are pooled in each snapshot. Output, for each of RANGES:
chi[range, weight, cell]   mean over the snapshots; weight 0: by mass (Riemer and West), 1: each particle counts by number
half[range, weight, cell]  the same from a random half of the computational particles, to show the sampling bias
npart[range, cell]         mean number of computational particles; neff[range, cell] effective number for mass
mass[range, group, cell]   mean mass (kg)
"""
import glob
import os
import sys
from multiprocessing import Pool

import netCDF4
import numpy as np

out_file, mesh_file = sys.argv[1:3]
dirs = sys.argv[3:]
SPEC = "SO4,NO3,Cl,NH4,MSA,ARO1,ARO2,ALK1,OLE1,API1,API2,LIM1,LIM2,CO3,Na,Ca,OIN,OC,BC".split(",")
GROUPS = [["BC"], ["OIN", "CO3", "Ca"], ["Na", "Cl"], ["OC"], SPEC[5:13], ["SO4", "NO3", "NH4", "MSA"]]
G = np.zeros((19, 6))
for g, names in enumerate(GROUPS):
    G[[SPEC.index(x) for x in names], g] = 1
DENS = np.array([1800, 1800, 2200, 1800, 1800, 1400, 1400, 1400, 1400, 1400, 1400, 1400, 1400, 2600, 2200, 2600, 2600, 1000, 1800.0])
EDGES = [1e-7, 3e-7, 1e-6]
RANGES = ["below 0.1", "0.1 to 0.3", "0.3 to 1", "above 1", "below 0.3", "below 1", "all"]
SUM = [[0], [1], [2], [3], [0, 1], [0, 1, 2], [0, 1, 2, 3]]
with netCDF4.Dataset(mesh_file) as nc:
    NC = nc.dimensions["nCells"].size


def last(d):
    fs = glob.glob(d + "/particles_s*_r*.nc")
    step = max(os.path.basename(f).split("_")[1] for f in fs)
    return sorted(f for f in fs if "_%s_" % step in f)


def index(p, h, tot):
    """(D_alpha - 1) / (D_gamma - 1) from sums of the shares p[..., 6], the entropies h and the weights."""
    with np.errstate(all="ignore"):
        q = p / tot[..., None]
        dg = np.exp(-np.where(q > 0, q * np.log(np.maximum(q, 1e-300)), 0).sum(-1))
        return np.where((tot > 0) & (dg > 1.001), (np.exp(h / tot) - 1) / (dg - 1), np.nan)


def work(job):
    rng = np.random.default_rng(job[0])
    parts = []
    for f in job[1]:
        with netCDF4.Dataset(f) as d:
            if d.n_particles == 0:
                continue
            cid, lev, npart, vol = (np.array(d[v][:]) for v in ("cell_id", "level", "n_part", "volume"))
            m, w = np.array(d["part_mass"][:]), np.array(d["part_num_conc"][:])
        b = np.repeat(np.arange(len(npart)), npart)
        s = lev[b] <= 10
        b, m = b[s], m[s][:, :19].astype(float)
        parts.append((cid[b] - 1, m, w[s] * vol[b]))
    c, m, W = (np.concatenate([p[i] for p in parts]) for i in range(3))
    dd = (6 * (m / DENS).sum(1) / np.pi) ** (1 / 3)
    M = m.sum(1)
    ok = M > 0
    c, m, W, dd, M = c[ok], m[ok], W[ok], dd[ok], M[ok]
    p = m @ G / M[:, None]
    H = -np.where(p > 0, p * np.log(np.maximum(p, 1e-300)), 0).sum(1)
    cells, k = np.unique(c, return_inverse=True)
    n = len(cells)
    k = k * 4 + np.digitize(dd, EDGES)

    def sums(sel):
        o = np.zeros((2, n, 4, 8))
        for a, u in enumerate((W * M, W)):
            q = np.column_stack([p * u[:, None], H * u, u])[sel]
            for j in range(8):
                o[a, ..., j] = np.bincount(k[sel], q[:, j], n * 4).reshape(n, 4)
        return o
    full, half = sums(slice(None)), sums(rng.random(len(c)) < 0.5)
    num = np.bincount(k, minlength=n * 4).reshape(n, 4)
    sq = np.bincount(k, (W * M) ** 2, n * 4).reshape(n, 4)
    res = np.zeros((len(RANGES), 12, n), np.float32)
    for r, bins in enumerate(SUM):
        for z, o in ((0, full), (2, half)):
            t = o[:, :, bins].sum(2)
            res[r, z:z + 2] = index(t[..., :6], t[..., 6], t[..., 7])
        t = full[0][:, bins].sum(1)
        res[r, 4] = num[:, bins].sum(1)
        with np.errstate(all="ignore"):
            res[r, 5] = np.nan_to_num(t[:, 7] ** 2 / sq[:, bins].sum(1))
        res[r, 6:12] = t[:, :6].T
    return cells, res


tot, cnt = np.zeros((len(RANGES), 12, NC)), np.zeros((len(RANGES), 12, NC))
jobs = []
for d in dirs:
    fs = last(d)
    jobs += [(len(jobs) + i, fs[i * 8:i * 8 + 8]) for i in range((len(fs) + 7) // 8)]
print(len(jobs), "chunks", flush=True)
with Pool(int(os.environ.get("NPROC", 64))) as pool:
    for cells, r in pool.imap_unordered(work, jobs):
        good = np.isfinite(r)
        tot[:, :, cells] += np.where(good, r, 0)
        cnt[:, :, cells] += good
print("each cell in %d to %d snapshots" % (cnt[6, 4].min(), cnt[6, 4].max()))
with np.errstate(all="ignore"):
    a = np.where(cnt > 0, tot / cnt, np.nan).astype(np.float32)
np.savez_compressed(out_file, ranges=np.array(RANGES), chi=a[:, :2], half=a[:, 2:4], npart=a[:, 4], neff=a[:, 5], mass=a[:, 6:],
                    nsnap=cnt[:, 0].astype(np.int16))
print("wrote", out_file)
