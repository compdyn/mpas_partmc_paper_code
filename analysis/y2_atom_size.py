#!/usr/bin/env python3
"""Size distributions and CCN of the year run in the boxes of the ATom flights, from the particle snapshots.

  python y2_atom_size.py RUNS_DIR PREFIX MESH_FILE ATOM_SIZE.npz OUT.npz        (NPROC from the environment)

ATOM_SIZE.npz (obs_atom_size.py) lists the boxes: calendar month, 5 x 5 degrees, 1 km of altitude above sea level.
For every box: the mean over the mesh cells in it, the model layers in the altitude range and the three snapshots
of the same month of 2022, at 273.15 K and 1013.25 hPa.
  hist[box, bin]  number (m-3) by dry diameter;  ccn[box, ss]  number (m-3);  n[box]  cells x layers x snapshots
"""
import glob
import os
import sys
from multiprocessing import Pool

import netCDF4
import numpy as np

runs_dir, prefix, mesh_file, atom_file, out_file = sys.argv[1:6]
DENS = np.array([1800, 1800, 2200, 1800, 1800, 1400, 1400, 1400, 1400, 1400, 1400, 1400, 1400,
                 2600, 2200, 2600, 2600, 1000, 1800])
KAPPA = np.array([0.65, 0.65, 1.28, 0.65, 0.53, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1,
                  0.53, 1.28, 0.53, 0.1, 0.1, 0.0])
D_EDGES = np.logspace(-8.3, -4.3, 49)
SS = np.array([0.05, 0.1, 0.2, 0.5, 1.0]) / 100
A = 4 * 0.072 * 0.018 / (8.314 * 298.15 * 1000.0)

with netCDF4.Dataset(mesh_file) as nc:
    lat, lon = np.degrees(np.array(nc["latCell"][:])), np.degrees(np.array(nc["lonCell"][:]))
lon = (lon + 180) % 360 - 180
BOX = np.floor((lat + 90) / 5).astype(int).clip(0, 35) * 72 + np.floor((lon + 180) / 5).astype(int).clip(0, 71)
a = np.load(atom_file)
ab = np.floor((a["lat"] + 90) / 5).astype(int) * 72 + np.floor((a["lon"] + 180) / 5).astype(int)
KEY = {}
for i, (m, b, k) in enumerate(zip(a["month"].astype(int), ab, a["km"].astype(int))):
    KEY.setdefault((m, b, k), []).append(i)


def one(arg):
    f, month = arg
    with netCDF4.Dataset(f) as d:
        cid, hgt = np.array(d["cell_id"][:]) - 1, np.array(d["height"][:])
        km = np.maximum(np.floor(hgt / 1000), 0).astype(int)
        sel = [q for q in range(cid.size) if (month, BOX[cid[q]], km[q]) in KEY]
        if not sel:
            return month, {}
        off = np.concatenate([[0], np.cumsum(np.array(d["n_part"][:]))])
        temp = np.array(d["temperature"][:])
        m = np.array(d["part_mass"][:off[-1]], dtype=float)
        w = np.array(d["part_num_conc"][:off[-1]], dtype=float)
    out = {}
    for q in sel:
        s = slice(off[q], off[q + 1])
        v = m[s, :19] / DENS
        vd = v.sum(1)
        dd = (6.0 / np.pi * vd) ** (1.0 / 3.0)
        kap = (v * KAPPA).sum(1) / np.maximum(vd, 1e-300)
        sc = np.sqrt(4.0 * A ** 3 / (27.0 * np.maximum(kap, 1e-12) * np.maximum(dd, 1e-10) ** 3))
        stp = (temp[q] / 273.15) / (1 - 2.25577e-5 * hgt[q]) ** 5.25588
        r = np.concatenate([np.histogram(dd, D_EDGES, weights=w[s])[0], [(w[s] * (sc <= x)).sum() for x in SS]]) * stp
        o = out.setdefault((month, BOX[cid[q]], km[q]), [0, 0.0])
        o[0] += 1
        o[1] = o[1] + r
    return month, out


if __name__ == "__main__":
    nb = len(D_EDGES) - 1
    tot, n = np.zeros((a["month"].size, nb + SS.size)), np.zeros(a["month"].size, int)
    want = {k[0] for k in KEY}
    jobs = []
    for s in range(36):
        if s // 3 + 1 in want:
            jobs += [(f, s // 3 + 1) for f in sorted(glob.glob("%s/%s_%02d/pmc_out/particles_s*_r*.nc" % (runs_dir, prefix, s + 10)))]
    print("files", len(jobs), "boxes", a["month"].size, "months", sorted(want), flush=True)
    with Pool(int(os.environ.get("NPROC", "64"))) as p:
        for j, (_, o) in enumerate(p.imap_unordered(one, jobs, 4)):
            for k, (c, r) in o.items():
                for i in KEY[k]:
                    n[i] += c
                    tot[i] += r
            if j % 1000 == 0:
                print(j, flush=True)
    print("boxes without model data", (n == 0).sum())
    tot /= np.maximum(n, 1)[:, None]
    np.savez_compressed(out_file, hist=tot[:, :nb], ccn=tot[:, nb:], n=n, d_edges=D_EDGES, ss=SS * 100)
