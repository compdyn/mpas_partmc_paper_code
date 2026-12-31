#!/usr/bin/env python3
"""One hourly frame of the column output that the movies are made from.

  python movie_frame_extract.py MOVIE_DIR INDEX OUT.npz

MOVIE_DIR holds movie_r*_t*.nc of one segment (PMC_MOVIE_INTERVAL output, one file per task).
Writes col (cell, variable), names, lat, lon (radians) and the time (seconds since 2000-01-01).
"""
import glob
import sys

import netCDF4
import numpy as np

src, idx, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
files = sorted(glob.glob(src + "/movie_r*_t*.nc"))
col = lat = lon = None
seen = 0
for f in files:
    with netCDF4.Dataset(f) as d:
        d.set_auto_mask(False)
        names = d.getncattr("variables").split(",")
        ids = d["cell_id"][:] - 1
        if col is None:
            n = 40962
            col = np.zeros((n, len(names)), np.float32); lat = np.zeros(n); lon = np.zeros(n)
            time = float(d["time"][idx]); units = d.getncattr("units")
        assert float(d["time"][idx]) == time
        col[ids] = d["col"][idx]
        lat[ids] = d["lat"][:]; lon[ids] = d["lon"][:]
        seen += len(ids)
assert seen == len(lat) and np.isfinite(col).all()
np.savez_compressed(out, col=col, names=names, lat=lat, lon=lon, time=time, units=units)
from datetime import datetime, timedelta
print(len(files), "files;", datetime(2000, 1, 1) + timedelta(seconds=time), "UTC;", ", ".join(names))
