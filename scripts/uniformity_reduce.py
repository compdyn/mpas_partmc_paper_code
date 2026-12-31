#!/usr/bin/env python3
"""Reduce the particle files at the end of a uniformity run to the fields of every grid cell.

  python uniformity_reduce.py RUN_DIR STEP OUT.npz

num and ref are the particle number and the reference number of each grid cell (layer, column),
i.e. concentration times cell volume, so that sums over cells give errors of any region.
"""
import glob
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from netCDF4 import Dataset


def read(f):
    with Dataset(f) as d:
        d.set_auto_mask(False)
        v = {k: d[k][:] for k in d.variables if d[k].dimensions == d["num_conc"].dimensions}
    return v


if __name__ == "__main__":
    run, step, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    files = sorted(glob.glob("%s/pmc_out/particles_s%08d_r*.nc" % (run, step)))
    with ProcessPoolExecutor(16) as ex:
        parts = list(ex.map(read, files))
    v = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    print(len(files), "files;", {k: (x.dtype.str, float(x.min()), float(x.max())) for k, x in v.items()})
    i, k = v["cell_id"] - 1, v["level"] - 1
    shape = (k.max() + 1, i.max() + 1)
    res = {}
    for key, x in dict(num=v["num_conc"] * v["volume"], ref=v["num_conc_ref"] * v["volume"],
                       z=v["height"], n=v["n_part"]).items():
        a = np.full(shape, np.nan)
        a[k, i] = x
        assert np.isfinite(a).all()
        res[key] = a.astype("f4")
    for key in "lat", "lon":
        a = np.zeros(shape[1])
        a[i] = v[key]
        res[key] = a.astype("f4")
    e = 100 * (res["num"].sum(1, dtype="f8") / res["ref"].sum(1, dtype="f8") - 1)
    print("error of the layers (%):", np.round(e, 2))
    np.savez_compressed(out, **res)
