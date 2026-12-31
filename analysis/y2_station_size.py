#!/usr/bin/env python3
"""Number size distributions of the year run at measurement stations, from the particle snapshots.

  python y2_station_size.py RUNS_DIR PREFIX MESH_FILE OUT.npz        (NPROC from the environment)

For every station: the mesh cell nearest to it and the neighbors of that cell (up to 7 cells), the lowest
NLEV layers and the 36 snapshots of 2022 (ends of segments 10 to 45).
  hist[segment, station, cell, level, bin]    number concentration (m-3, at ambient conditions) by dry diameter
  temp, height, npart[segment, station, cell, level]
  ter[station, cell], cells[station, cell]    terrain height (m) and cell index (-1 = none)
"""
import glob
import os
import sys
from multiprocessing import Pool

import netCDF4
import numpy as np

runs_dir, prefix, mesh_file, out_file = sys.argv[1:5]
NLEV = 10
DENS = np.array([1800, 1800, 2200, 1800, 1800, 1400, 1400, 1400, 1400, 1400, 1400, 1400, 1400,
                 2600, 2200, 2600, 2600, 1000, 1800])
D_EDGES = np.logspace(-8.3, -4.3, 49)
# EBAS code, latitude, longitude
ST = [("AU0002G", -40.683, 144.690), ("BE0007R", 50.629, 6.001), ("CZ0003R", 49.573, 15.080),
      ("DE0002R", 52.802, 10.759), ("DE0007R", 53.167, 13.033), ("DE0044R", 51.530, 12.934),
      ("ES0100R", 37.104, -6.734), ("ES1778R", 41.767, 2.350), ("FI0023R", 67.755, 29.610),
      ("FI0050R", 61.850, 24.283), ("FR0022R", 48.562, 5.506),
      ("HU0002R", 46.967, 19.583), ("IT0004R", 45.800, 8.633), ("KR0100R", 36.538, 126.330),
      ("NL0011R", 51.970, 4.926), ("NO0002R", 58.389, 8.252), ("NO0042G", 78.907, 11.889),
      ("NO0059G", -72.012, 2.535), ("SE0023R", 60.086, 17.479)]

with netCDF4.Dataset(mesh_file) as nc:
    lat, lon = np.array(nc["latCell"][:]), np.array(nc["lonCell"][:])
    coc, nec = np.array(nc["cellsOnCell"][:]) - 1, np.array(nc["nEdgesOnCell"][:])
    ter_all = np.array(nc["zgrid"][:, 0])
CELLS = -np.ones((len(ST), 7), int)
for i, (_, la, lo) in enumerate(ST):
    la, lo = np.radians(la), np.radians(lo)
    c = int(np.argmax(np.sin(lat) * np.sin(la) + np.cos(lat) * np.cos(la) * np.cos(lon - lo)))
    nb = coc[c, :nec[c]]
    CELLS[i, :1 + nb.size] = [c, *nb]
WANT = np.unique(CELLS[CELLS >= 0])


def one(f):
    with netCDF4.Dataset(f) as d:
        cid, lev = np.array(d["cell_id"][:]) - 1, np.array(d["level"][:])
        sel = np.nonzero(np.isin(cid, WANT) & (lev <= NLEV))[0]
        if sel.size == 0:
            return []
        npart = np.array(d["n_part"][:])
        off = np.concatenate([[0], np.cumsum(npart)])
        temp, hgt = np.array(d["temperature"][:]), np.array(d["height"][:])
        m = np.array(d["part_mass"][:off[-1]], dtype=float)
        w = np.array(d["part_num_conc"][:off[-1]], dtype=float)
    out = []
    for k in sel:
        s = slice(off[k], off[k + 1])
        dd = (6.0 / np.pi * (m[s, :19] / DENS).sum(1)) ** (1.0 / 3.0)
        out.append((cid[k], lev[k] - 1, temp[k], hgt[k], npart[k], np.histogram(dd, D_EDGES, weights=w[s])[0]))
    return out


if __name__ == "__main__":
    ns, nb = len(ST), len(D_EDGES) - 1
    hist = np.zeros((36, ns, 7, NLEV, nb), np.float32)
    temp, height, count = (np.full((36, ns, 7, NLEV), np.nan, np.float32) for _ in range(3))
    where = {}
    for i in range(ns):
        for j in range(7):
            where.setdefault(CELLS[i, j], []).append((i, j))
    with Pool(int(os.environ.get("NPROC", "64"))) as p:
        for s in range(36):
            fs = sorted(glob.glob("%s/%s_%02d/pmc_out/particles_s*_r*.nc" % (runs_dir, prefix, s + 10)))
            n = 0
            for o in p.imap_unordered(one, fs, 4):
                for c, k, t, z, npt, h in o:
                    n += 1
                    for i, j in where[c]:
                        hist[s, i, j, k], temp[s, i, j, k], height[s, i, j, k], count[s, i, j, k] = h, t, z, npt
            print("segment", s + 10, "files", len(fs), "cells", n, "of", WANT.size * NLEV, flush=True)
    np.savez_compressed(out_file, hist=hist, temp=temp, height=height, npart=count, cells=CELLS, d_edges=D_EDGES,
                        ter=np.where(CELLS >= 0, ter_all[CELLS], np.nan), stations=np.array([x[0] for x in ST]))
