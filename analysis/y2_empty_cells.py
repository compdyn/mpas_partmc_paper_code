"""Grid cells without computational particles in the snapshots of the year run (y2).

  python y2_empty_cells.py RUNS_DIR PREFIX SEG [SEG ...]      (NPROC from the environment)

The population control cannot refill an empty grid cell, since there is no particle to split.
Prints, for every snapshot (end of a segment), the number of grid cells, the number of cells by
particle count (0, 1-9, 10-40, more than 40), and the level, height, latitude, longitude and
Eulerian reference number of every empty cell.
"""
import glob, os, sys
from multiprocessing import Pool
import netCDF4
import numpy as np


def one(f):
    with netCDF4.Dataset(f) as d:
        n = np.array(d["n_part"][:])
        v = [np.array(d[k][:]).astype(float) for k in ("cell_id", "level", "height", "lat", "lon")]
    e = np.nonzero(n == 0)[0]
    h = [n.size, (n == 0).sum(), ((n > 0) & (n < 10)).sum(), ((n >= 10) & (n <= 40)).sum(), (n > 40).sum()]
    return np.array(h), [tuple(x[i] for x in v) for i in e]


if __name__ == "__main__":
    root, prefix = sys.argv[1:3]
    tot = np.zeros(5, int)
    with Pool(int(os.environ.get("NPROC", "64"))) as p:
        for s in sys.argv[3:]:
            fs = sorted(glob.glob("%s/%s_%s/pmc_out/particles_s*_r*.nc" % (root, prefix, s)))
            o = p.map(one, fs, 4)
            h = sum(a for a, _ in o)
            tot += h
            print(s, "files", len(fs), "cells", h[0], "with 0, 1-9, 10-40, >40 particles:", *h[1:], flush=True)
            for c, k, z, la, lo in sorted(sum((b for _, b in o), [])):
                print("   empty: cell %d level %d height %.0f m lat %.1f lon %.1f" % (c, k, z, np.degrees(la), np.degrees(lo)))
    print("all snapshots: cells", tot[0], "with 0, 1-9, 10-40, >40 particles:", *tot[1:])
