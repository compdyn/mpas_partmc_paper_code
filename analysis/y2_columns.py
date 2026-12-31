#!/usr/bin/env python3
"""Column fields of one particle snapshot, with the BC split by its region and kind of source (for the gallery).

  python y2_columns.py OUT.npz MESH FILES_DIR        (env NPROC)

col[cell, name]: column sums per m2 with the definitions of the movie output of the model (masses in kg m-2,
mage_bc in kg m-2 day, mh_a in kg m-2). bc_origin[cell, region], bc_kind[cell, kind]: BC burden (kg m-2) by the
source label: region of emission = label // 16 % 16, kind = label % 16.
"""
import glob
import os
import sys
from multiprocessing import Pool

import netCDF4
import numpy as np

SPEC = "SO4,NO3,Cl,NH4,MSA,ARO1,ARO2,ALK1,OLE1,API1,API2,LIM1,LIM2,CO3,Na,Ca,OIN,OC,BC".split(",")
DENS = np.array([1800, 1800, 2200, 1800, 1800, 1400, 1400, 1400, 1400, 1400, 1400, 1400, 1400, 2600, 2200, 2600, 2600, 1000, 1800.0])
GROUP = {"BC": 0, "OIN": 1, "CO3": 1, "Ca": 1, "Na": 2, "Cl": 2, "OC": 3, "SO4": 5, "NO3": 5, "NH4": 5, "MSA": 5}
G = np.zeros((19, 6))
for i, s in enumerate(SPEC):
    G[i, GROUP.get(s, 4)] = 1
GN = ["bc", "dust", "seasalt", "pom", "soa", "sia"]
NAMES = ["m_" + g for g in GN] + ["mage_bc", "m_na", "m_cl", "num"] + ["msub_" + g for g in GN] + ["mh_a"]


def work(f):
    with netCDF4.Dataset(f) as d:
        if d.n_particles == 0:
            return None
        cid, npart, vol, m, w, src, ct = (np.array(d[v][:]) for v in
                                          ("cell_id", "n_part", "volume", "part_mass", "part_num_conc", "part_source", "part_create_time"))
        t = float(d.time_since_2000_s)
    m = m[:, :19].astype(float)
    b = np.repeat(np.arange(len(npart)), npart)
    W, c = w * vol[b], cid[b] - 1
    g = m @ G
    mt = g.sum(1)
    p = g / np.maximum(mt, 1e-300)[:, None]
    h = -np.where(p > 0, p * np.log(np.maximum(p, 1e-300)), 0).sum(1)
    sub = (6 * (m / DENS).sum(1) / np.pi) ** (1 / 3) < 1e-6
    q = np.column_stack([g, g[:, 0] * (t - ct) / 86400.0, m[:, 14], m[:, 2], np.ones(len(c)), g * sub[:, None], mt * h * sub]) * W[:, None]
    cells, k = np.unique(c, return_inverse=True)
    n = len(cells)
    col = np.column_stack([np.bincount(k, x, n) for x in q.T])
    reg = np.bincount(k * 11 + (src // 16) % 16, q[:, 0], n * 11).reshape(n, 11)
    kind = np.bincount(k * 13 + src % 16, q[:, 0], n * 13).reshape(n, 13)
    return t, cells, col, reg, kind


if __name__ == "__main__":
    out_file, mesh, d = sys.argv[1:4]
    with netCDF4.Dataset(mesh) as nc:
        lat, lon, area = (np.array(nc[v][:], float) for v in ("latCell", "lonCell", "areaCell"))
    area *= 4 * np.pi * 6371229.0**2 / area.sum()
    fs = sorted(glob.glob(d + "/particles_s*_r*.nc"))
    last = max(os.path.basename(f)[11:19] for f in fs)
    fs = [f for f in fs if os.path.basename(f)[11:19] == last]
    N = len(lat)
    col, reg, kind = np.zeros((N, len(NAMES))), np.zeros((N, 11)), np.zeros((N, 13))
    time = None
    with Pool(int(os.environ.get("NPROC", 64))) as pool:
        for r in pool.imap_unordered(work, fs, chunksize=4):
            if r is None:
                continue
            time = r[0]
            for a, x in zip((col, reg, kind), r[2:]):
                a[r[1]] += x / area[r[1], None]
    print(d, "time", time, "files", len(fs), "burdens (Tg):", dict(zip(GN, np.round((col[:, :6] * area[:, None]).sum(0) / 1e9, 4))),
          "origin/total", reg.sum() / col[:, 0].sum(), "empty columns", int((col[:, 9] == 0).sum()), flush=True)
    np.savez_compressed(out_file, names=np.array(NAMES), col=col.astype(np.float32), bc_origin=reg.astype(np.float32),
                        bc_kind=kind.astype(np.float32), lat=lat, lon=lon, time=time)
