"""Means over a year of dre output, one snapshot per segment (analysis/dre_year.sbatch).

Usage: dre_year_summary.py DIR [PREFIX] [FIRST] [LAST]

Each snapshot is the last step of a segment and stands for that segment, so it is weighted by the
segment's length in days (from its 'step' in the .sum file, 120 steps a day). Prints one line per
snapshot and the weighted mean over the snapshots FIRST..LAST (default 10..45 = the year 2022 of y2).
Columns of the dre output: id, lat, area, then for resolved, uniform, uniform2, uniform3: AOD550, AAOD550,
fine AOD, DRE TOA, DRE surface, DRE TOA scattering only; then the aerosol-free net fluxes.
"""
import glob
import os
import re
import sys
import numpy as np

d0 = sys.argv[1]
pre = sys.argv[2] if len(sys.argv) > 2 else "y2"
first = int(sys.argv[3]) if len(sys.argv) > 3 else 10
last = int(sys.argv[4]) if len(sys.argv) > 4 else 45
names = ("resolved", "uniform", "uniform2", "uniform3")
rows = []
for f in sorted(glob.glob(os.path.join(d0, pre + "_??.txt"))):
    n = int(f[-6:-4])
    d = np.loadtxt(f, ndmin=2)
    if d.size == 0 or (~np.isfinite(d)).any():
        print("%s: empty or nonfinite, skipped" % f)
        continue
    w = d[:, 2] / d[:, 2].sum()
    m = np.array([(d[:, 3 + 6*i:9 + 6*i] * w[:, None]).sum(0) for i in range(4)])  # (4, 6)
    s = open(f[:-4] + ".sum").read() if os.path.exists(f[:-4] + ".sum") else ""
    days = 10.0
    log = os.path.join(os.environ.get("HOME", ""), "mpaspartmc_dre_year.log")
    if os.path.exists(log):
        g = re.search(r"== %s_%02d step 0*(\d+)" % (pre, n), open(log).read())
        if g:
            days = int(g.group(1)) / 120.0
    rows.append((n, days, len(d), m))
print("%-6s %5s %6s %7s %8s %7s %8s %8s %8s %8s %8s" % (
    "seg", "days", "cols", "AOD", "AAOD", "SSA", "TOA res", "dTOA u", "dTOA u3", "dAAOD u3", "dAOD u3"))
for n, days, nc, m in rows:
    print("%s_%02d %5.1f %6d %7.4f %8.5f %7.4f %8.3f %+8.3f %+8.3f %+7.1f%% %+7.1f%%" % (
        pre, n, days, nc, m[0, 0], m[0, 1], 1 - m[0, 1]/m[0, 0], m[0, 3], m[1, 3] - m[0, 3], m[3, 3] - m[0, 3],
        100*(m[3, 1]/m[0, 1] - 1), 100*(m[3, 0]/m[0, 0] - 1)))
sel = [r for r in rows if first <= r[0] <= last]
if not sel:
    sys.exit("no snapshots in %d..%d" % (first, last))
wt = np.array([r[1] for r in sel])
M = (np.array([r[3] for r in sel]) * wt[:, None, None]).sum(0) / wt.sum()
print("\nmean of %s_%02d..%s_%02d (%d snapshots, %.0f days, weighted by segment length)" % (
    pre, first, pre, last, len(sel), wt.sum()))
print("%-10s %8s %8s %8s %8s %9s %9s %9s" % ("mixing", "AOD550", "AAOD550", "fineAOD", "SSA550", "DRE TOA", "DRE sfc", "scat only"))
for i, nm in enumerate(names):
    v = M[i]
    print("%-10s %8.4f %8.5f %8.4f %8.4f %9.3f %9.3f %9.3f" % (nm, v[0], v[1], v[2], 1 - v[1]/v[0], v[3], v[4], v[5]))
for i, nm in ((1, "uniform"), (2, "uniform2"), (3, "uniform3")):
    print("%s less resolved: AOD %+.1f%%, AAOD %+.1f%%, DRE TOA %+.3f W/m2, sfc %+.3f, absorption part of the TOA DRE %+.3f" % (
        nm, 100*(M[i, 0]/M[0, 0] - 1), 100*(M[i, 1]/M[0, 1] - 1), M[i, 3] - M[0, 3], M[i, 4] - M[0, 4],
        (M[i, 3] - M[i, 5]) - (M[0, 3] - M[0, 5])))
dd = np.array([r[3][3, 3] - r[3][0, 3] for r in sel])
print("uniform3 less resolved, TOA, over the snapshots: min %+.3f, max %+.3f, std %.3f W/m2" % (dd.min(), dd.max(), dd.std()))
