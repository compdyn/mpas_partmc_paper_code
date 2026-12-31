#!/usr/bin/env python3
"""Monthly means of 2022 of the CCN and the particle number in the lowest model layer, on the mesh.

  python y2_ccn_monthly.py MEANS_DIR OUT.npz        (needs netCDF4)

The same average as y2_sfc_monthly.py. Units m-3 at ambient conditions. temp is not in the files.
"""
import sys

import netCDF4
import numpy as np

means_dir, out = sys.argv[1:3]
KEEP = ["num", "ccn_0p1", "ccn_0p3", "ccn_1p0"]
sfc, wsum = np.zeros((12, len(KEEP), 40962)), np.zeros(12)
for n in range(10, 46):
    with netCDF4.Dataset("%s/y2_%02d_mean.nc" % (means_dir, n)) as nc:
        names, w, m = nc.variables_list.split(","), float(nc.samples), (n - 10) // 3
        sfc[m] += w * np.array(nc["sfc"][:], float)[[names.index(k) for k in KEEP]]
        wsum[m] += w
        lat, lon = (np.degrees(np.array(nc[k][:], float)) for k in ("lat", "lon"))
        area = np.array(nc["area"][:]) if "area" in nc.variables else np.ones(lat.size)
sfc /= wsum[:, None, None]
np.savez_compressed(out, names=np.array(KEEP), sfc=sfc.astype(np.float32), lat=lat.astype(np.float32),
                    lon=np.where(lon > 180, lon - 360, lon).astype(np.float32), area=area.astype(np.float32))
print("area-weighted annual means (cm-3):", dict(zip(KEEP, np.round((sfc.mean(0) * area).sum(1) / area.sum() / 1e6, 1))))
