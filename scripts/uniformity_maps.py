#!/usr/bin/env python3
"""Error of the particle number in the lowest layer and in all layers of the two uniformity runs.

  python uniformity_maps.py INT.npz FM1.npz OUT.npz     (inputs from uniformity_reduce.py)

The maps are means over each column and its 60 nearest columns (about 500 km around it), because the
number in a single grid cell of 20 particles is noisy. The land mask of the mesh was added to OUT.npz
afterwards, for the coastlines.
"""
import sys

import numpy as np
from scipy.spatial import cKDTree

R = {"int": np.load(sys.argv[1]), "fm1": np.load(sys.argv[2])}
lat, lon, z = (R["int"][k] for k in ("lat", "lon", "z"))
x = np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))
dist, nb = cKDTree(x).query(x, k=61)
print("radius of the averages (km): %.0f" % (6371 * dist[:, -1].mean()))
out = dict(lat=lat, lon=lon, z=z.mean(1), dz01=(z[1] - z[0]).mean())
for n, r in R.items():
    num, ref = r["num"].astype("f8"), r["ref"].astype("f8")
    out["map_" + n] = (100 * (num[0][nb].sum(1) / ref[0][nb].sum(1) - 1)).astype("f4")
    out["prof_" + n] = 100 * (num.sum(1) / ref.sum(1) - 1)
    for lo, hi in ((-500, 30), (30, 300), (300, 1000), (1000, 9000)):
        m = (z[0] > lo) & (z[0] <= hi)
        print(n, "lowest layer, height of its middle above sea level %d to %d m: %+.1f%% (%.1f%% of the columns)" % (
            lo, hi, 100 * (num[0][m].sum() / ref[0][m].sum() - 1), 100 * m.mean()))
np.savez_compressed(sys.argv[3], **out)
