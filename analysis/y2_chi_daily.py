#!/usr/bin/env python3
"""Mean over 2022 of the mixing state indices computed from each daily mean of the lowest layer.

  python y2_chi_daily.py RUNS_DIR PREFIX N_CELL OUT.npz      (NPROC from the environment)

The annual maps of the paper compute chi once from the sums over the year. Zheng et al. (2021) average
chi over the output times instead. This script computes chi_a, chi_o and chi_h from every daily mean
(RUNS_DIR/PREFIX_NN/pmc_diag, segments 10..45) and averages them over the days.

Writes chi[3, cell] (mean of the daily values), chi_n[3, cell] (days used), chi_o_masked[cell] and its
count (days on which BC is at least 1% of the submicron dry mass, the mask of Zheng et al.), and
bcfrac[cell] (mean BC mass fraction of the submicron aerosol).
"""
import glob
import os
import sys
from multiprocessing import Pool

import netCDF4
import numpy as np

runs_dir, prefix, n_cell, out_file = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
NPROC = int(os.environ.get("NPROC", "32"))
GR = ["bc", "dust", "seasalt", "pom", "soa", "sia"]


def chi_of(mh, M, groups):
    with np.errstate(divide="ignore", invalid="ignore"):
        da = np.exp(mh / M)
        dg = np.exp(-sum(np.where(q > 0, q / M * np.log(np.maximum(q / M, 1e-300)), 0.0) for q in groups))
        return (da - 1) / (dg - 1)


def one(task):
    seg, step = task
    out = np.full((n_cell, 5), np.nan)
    for f in glob.glob("%s/%s_%02d/pmc_diag/diag_s%08d_r*.nc" % (runs_dir, prefix, seg, step)):
        with netCDF4.Dataset(f) as nc:
            ids = np.array(nc["cell_id"][:]) - 1
            names = nc.getncattr("variables").split(",")
            x = np.array(nc["mean"][:, 0, :], float)           # lowest level
        g = [x[:, names.index("msub_" + k)] for k in GR]
        M = sum(g)
        out[ids, 0] = chi_of(x[:, names.index("mh_a")], M, g)
        out[ids, 1] = chi_of(x[:, names.index("mh_o")], M, [g[0], M - g[0]])
        out[ids, 2] = chi_of(x[:, names.index("mh_h")], M, [g[0] + g[1] + g[3], g[2] + g[4] + g[5]])
        out[ids, 3] = g[0] / M
        out[ids, 4] = M
    return out


tasks = []
for seg in range(10, 46):
    d = "%s/%s_%02d/pmc_diag" % (runs_dir, prefix, seg)
    tasks += [(seg, int(os.path.basename(f)[6:14])) for f in sorted(glob.glob(d + "/diag_s*_r00000.nc"))]
s = np.zeros((3, n_cell)); n = np.zeros((3, n_cell)); so = np.zeros(n_cell); no = np.zeros(n_cell)
bf = np.zeros(n_cell); nb = np.zeros(n_cell)
with Pool(NPROC) as pool:
    for i, o in enumerate(pool.imap_unordered(one, tasks, chunksize=2)):
        for k in range(3):
            ok = np.isfinite(o[:, k])
            s[k, ok] += o[ok, k]; n[k, ok] += 1
        ok = np.isfinite(o[:, 1]) & (o[:, 3] >= 0.01)
        so[ok] += o[ok, 1]; no[ok] += 1
        ok = np.isfinite(o[:, 3])
        bf[ok] += o[ok, 3]; nb[ok] += 1
        if i % 30 == 0:
            print("day", i, "of", len(tasks), flush=True)
chi = s / np.maximum(n, 1)
np.savez_compressed(out_file, chi=chi.astype(np.float32), chi_n=n.astype(np.int16),
                    chi_o_masked=(so / np.maximum(no, 1)).astype(np.float32), chi_o_masked_n=no.astype(np.int16),
                    bcfrac=(bf / np.maximum(nb, 1)).astype(np.float32))
print("days", len(tasks), "unweighted cell means of the daily chi_a, chi_o, chi_h:", chi.mean(axis=1))
