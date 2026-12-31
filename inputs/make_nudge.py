"""Wind-nudging files for MPAS (make_nudge.sh).

  python make_nudge.py extract INIT.nc U.nc   u of an init_atmosphere file, single precision
  python make_nudge.py pair DIR               DIR/nudge.T.nc from DIR/u.T.nc and DIR/u.(T+6h).nc

nudge.T.nc has nudge_u_a(Time, nEdges, nVertLevels) = u at T and nudge_u_b = u at T + 6 h,
xtime = T. The last time, which has no successor, gets no nudge file. The u files are kept
(half the space of the nudge files); remove them by hand once the nudge files are checked.
"""
import glob
import os
import sys
from datetime import datetime, timedelta

import numpy as np
from netCDF4 import Dataset


def extract(init, out):
    with Dataset(init) as f:
        u = f.variables["u"][0, :, :].astype(np.float32)
    with Dataset(out, "w") as g:
        g.createDimension("nEdges", u.shape[0])
        g.createDimension("nVertLevels", u.shape[1])
        v = g.createVariable("u", "f4", ("nEdges", "nVertLevels"))
        v[:] = u


def pair(d):
    files = sorted(glob.glob(os.path.join(d, "u.*.nc")))
    times = [datetime.strptime(os.path.basename(f)[2:15], "%Y-%m-%d_%H") for f in files]
    have = dict(zip(times, files))
    n = 0
    for t in times:
        t1 = t + timedelta(hours=6)
        out = os.path.join(d, "nudge.%s.nc" % t.strftime("%Y-%m-%d_%H"))
        if t1 not in have or os.path.exists(out):
            continue
        with Dataset(have[t]) as a, Dataset(have[t1]) as b:
            ua = a.variables["u"][:]
            ub = b.variables["u"][:]
        with Dataset(out + ".tmp", "w", format="NETCDF3_64BIT_OFFSET") as g:
            g.createDimension("Time", None)
            g.createDimension("nEdges", ua.shape[0])
            g.createDimension("nVertLevels", ua.shape[1])
            g.createDimension("StrLen", 64)
            x = g.createVariable("xtime", "S1", ("Time", "StrLen"))
            s = t.strftime("%Y-%m-%d_%H:%M:%S").ljust(64)
            x[0, :] = np.array(list(s), dtype="S1")
            for name, val in (("nudge_u_a", ua), ("nudge_u_b", ub)):
                v = g.createVariable(name, "f4", ("Time", "nEdges", "nVertLevels"))
                v[0, :, :] = val
        os.rename(out + ".tmp", out)
        n += 1
    print("%d nudge files written" % n)
    # rms change over 6 h, a check that the pairs are distinct and sane
    nf = sorted(glob.glob(os.path.join(d, "nudge.*.nc")))
    if nf:
        with Dataset(nf[0]) as g:
            a = g.variables["nudge_u_a"][0]
            b = g.variables["nudge_u_b"][0]
        print("first file %s: rms u %.2f m/s, rms 6-h change %.2f m/s" %
              (os.path.basename(nf[0]), np.sqrt((a ** 2).mean()), np.sqrt(((b - a) ** 2).mean())))


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        extract(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "pair":
        pair(sys.argv[2])
