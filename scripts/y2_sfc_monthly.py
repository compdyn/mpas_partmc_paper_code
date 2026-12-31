#!/usr/bin/env python3
"""Monthly means of 2022 of the lowest model layer on the mesh, for the comparison with surface stations.

  python y2_sfc_monthly.py MEANS_DIR OUT.npz        (needs netCDF4)

MEANS_DIR holds y2_NN_mean.nc (see y2_reduce.py). Segments 10..45 are the 36 thirds of the months
of 2022; each month is the mean of its three segments, weighted by their number of samples.
"""
import sys

import netCDF4
import numpy as np

means_dir, out = sys.argv[1:3]
KEEP = ["m_bc", "m_pom", "m_soa", "m_so4", "m_no3", "m_nh4", "m_seasalt", "m_dust",
        "msub_bc", "msub_pom", "msub_soa", "msub_so4", "msub_no3", "msub_nh4", "msub_seasalt", "msub_dust"]
sfc = np.zeros((12, len(KEEP), 40962))
wsum = np.zeros(12)
for n in range(10, 46):
    with netCDF4.Dataset("%s/y2_%02d_mean.nc" % (means_dir, n)) as nc:
        names = nc.variables_list.split(",")
        w = float(nc.samples)
        m = (n - 10) // 3
        sfc[m] += w * np.array(nc["sfc"][:], float)[[names.index(k) for k in KEEP]]
        wsum[m] += w
        if n == 10:
            lat = np.degrees(np.array(nc["lat"][:], float))
            lon = np.degrees(np.array(nc["lon"][:], float))
            lon = np.where(lon > 180, lon - 360, lon)
sfc /= wsum[:, None, None]
np.savez_compressed(out, names=np.array(KEEP), sfc=sfc.astype(np.float32), lat=lat.astype(np.float32),
                    lon=lon.astype(np.float32), samples=wsum)
print("samples per month", wsum)
for k in ("m_so4", "m_bc"):
    print(k, "mean of the cells by month (ug m-3):", np.round(sfc[:, KEEP.index(k)].mean(1) * 1e9, 3))
