"""Add monthly-mean H2O2 to the EAC4 monthly O3 file for make_ox.py.

usage: merge_eac4_h2o2.py eac4_ox_monthly.nc 'eac4_h2o2_{mm}.nc' out.nc
The H2O2 files are 3-hourly EAC4 analyses (a few days per month, any times) on the same
pressure levels and grid; their time mean stands in for the monthly mean.
"""
import os
import sys
import shutil
import numpy as np
import netCDF4

src, pattern, out = sys.argv[1:4]
shutil.copy(src, out)
with netCDF4.Dataset(out, "a") as nc:
    tname = "valid_time" if "valid_time" in nc.variables else "time"
    times = netCDF4.num2date(nc[tname][:], nc[tname].units)
    o3 = nc["go3"]
    h = nc.createVariable("h2o2", "f4", o3.dimensions, zlib=True)
    h.units = "kg kg**-1"
    h.long_name = "hydrogen peroxide, mean of EAC4 3-hourly analyses"
    for it, t in enumerate(times):
        mo = t.month
        if not os.path.exists(pattern.format(mm="%02d" % mo)):
            have = [m for m in range(1, 13) if os.path.exists(pattern.format(mm="%02d" % m))]
            mo = min(have, key=lambda h: min(abs(h - t.month), 12 - abs(h - t.month)))
            print("WARNING %s: no H2O2 file, using month %02d" % (t.strftime("%Y-%m"), mo))
        with netCDF4.Dataset(pattern.format(mm="%02d" % mo)) as d:
            v = d["h2o2"] if "h2o2" in d.variables else d["hydrogen_peroxide"]
            m = np.array(v[:], dtype=np.float64).mean(axis=0)
            assert m.shape == o3.shape[1:], (m.shape, o3.shape)
            # same level order as the O3 file
            ls, ld = np.array(nc["pressure_level"][:]), np.array(d["pressure_level"][:])
            m = m[[int(np.where(ld == p)[0][0]) for p in ls]]
            h[it] = m
            print(t.strftime("%Y-%m"), "H2O2 level 1000 hPa mean %.3g kg/kg, %d times" % (m[list(ls).index(1000)].mean(), v.shape[0]))
