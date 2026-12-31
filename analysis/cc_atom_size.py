#!/usr/bin/env python3
"""CAM-chem size distributions and CCN of 2022 in the boxes of the ATom flights.

  python cc_atom_size.py CAMCHEM_DIR ATOM_SIZE.npz OUT.npz          (needs netCDF4 and h5py)

CAMCHEM_DIR holds monthly 3-D files VAR.2021-09_2022-12.nc. Variables without a file are read from the public
server by HTTP range requests, only for the months of the flights (class Remote in camchem_surface_fetch.py).
For every box (calendar month, 5 x 5 degrees, 1 km): the mean over the grid cells and layers in it, at 273.15 K and 1013.25 hPa.
  hist[box, 200]  dN/dlogD (cm-3) at the diameters d (um);  ccn[box]  CCN at 0.1 % (cm-3);  n[box]
"""
import os
import re
import sys

import h5py
import netCDF4
import numpy as np

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "camchem_surface_fetch.py")).read()
exec(src.split("out_file = sys.argv")[0])                    # Remote, B, VARS
cdir, atom_file, out_file = sys.argv[1:4]
SIG = {"a1": 1.6, "a2": 1.6, "a3": 1.2, "a4": 1.6}
RHO = {"so4": 1770.0, "bc": 1700.0, "pom": 1000.0, "soa": 1000.0, "ncl": 1900.0, "dst": 2600.0}
a = np.load(atom_file)
months = sorted({int(m) for m in a["month"]})


def field(v):
    """[month, level, lat, lon] for the months of the flights."""
    f = os.path.join(cdir, v + ".2021-09_2022-12.nc")
    if os.path.exists(f):
        with netCDF4.Dataset(f) as d:
            t = netCDF4.num2date(d["time"][:], d["time"].units, d["time"].calendar)
            k = [i for i, x in enumerate(t) if (x.year, x.month, x.day) >= (2022, 1, 15) and (x.year, x.month, x.day) <= (2023, 1, 10)]
            assert len(k) == 12, (v, len(k))
            return np.stack([np.array(d[v][k[m - 1]], np.float32) for m in months])
    c = os.path.join(cdir, "part_%s.npy" % v)
    if not os.path.exists(c):
        with h5py.File(Remote(B % v), "r") as d:
            assert d[v].shape[0] == 264
            x = np.stack([d[v][251 + m] for m in months]).astype(np.float32)
        np.save(c, x)
        print("fetched", v, x.shape, "%.3g" % x.mean(), flush=True)
    return np.load(c)


with h5py.File(Remote(B % "CCN3"), "r") as d:
    hyam, hybm, lat, lon = (np.array(d[q][:], float) for q in ("hyam", "hybm", "lat", "lon"))
T, PS = field("T"), field("PS")
p = hyam[None, :, None, None] * 1e5 + hybm[None, :, None, None] * PS[:, None]
z = np.zeros_like(p)                                               # height above the surface; the flights are over oceans
z[:, -1] = 287 * T[:, -1] / 9.81 * np.log(PS / p[:, -1])
for k in range(p.shape[1] - 2, -1, -1):
    z[:, k] = z[:, k + 1] + 287 * 0.5 * (T[:, k] + T[:, k + 1]) / 9.81 * np.log(p[:, k + 1] / p[:, k])
g = np.logspace(-2.3, 0.3, 200)
names = [v for v in VARS if v not in ("CCN3", "T", "PS") and not v.startswith("num")]
num = {q: field("num_" + q) for q in SIG}
vol = {}
for q in SIG:
    vol[q] = sum(field(v) / RHO[next(r for r in RHO if v.startswith(r))] for v in names if v.endswith("_" + q))
dg = {q: 1e6 * (6 / np.pi * vol[q] / np.maximum(num[q], 1e-3) * np.exp(-4.5 * np.log(s) ** 2)) ** (1 / 3) for q, s in SIG.items()}
ccn3 = field("CCN3") * 1.2929 / (p / 287.05 / T)
lon = (lon + 180) % 360 - 180
hist, ccn, n = np.zeros((a["month"].size, g.size)), np.zeros(a["month"].size), np.zeros(a["month"].size, int)
for i in range(n.size):
    m = months.index(int(a["month"][i]))
    J, L = np.nonzero(abs(lat - a["lat"][i]) <= 2.5)[0], np.nonzero(abs(lon - a["lon"][i]) <= 2.5)[0]
    ix = np.ix_([m], range(p.shape[1]), J, L)
    q = (z[ix] >= 1000 * a["km"][i]) & (z[ix] < 1000 * (a["km"][i] + 1))
    n[i] = q.sum()
    if n[i] == 0:
        continue
    ccn[i] = ccn3[ix][q].mean()
    for w, s in SIG.items():
        N, D = num[w][ix][q] * 1.2929 / 1e6, np.maximum(dg[w][ix][q], 1e-4)
        hist[i] += (N[:, None] / (np.sqrt(2 * np.pi) * np.log10(s)) * np.exp(-0.5 * (np.log(g[None] / D[:, None]) / np.log(s)) ** 2)).mean(0)
print("boxes", n.size, "without data", (n == 0).sum())
np.savez_compressed(out_file, d=g, hist=hist.astype(np.float32), ccn=ccn.astype(np.float32), n=n)
