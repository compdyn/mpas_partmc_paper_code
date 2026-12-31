"""Area-weighted means of dre output. Usage: dre_summary.py OUT.txt"""
import sys
import numpy as np
d = np.loadtxt(sys.argv[1], ndmin=2)
if d.size == 0:
    sys.exit("no complete columns (a snapshot of some of the boxes): box totals only")
w = d[:, 2] / d[:, 2].sum()
lat = d[:, 1]
print("columns %d, area %.4e m2" % (len(d), d[:, 2].sum()))
print("%-10s %8s %8s %8s %8s %9s %9s %9s" % ("mixing", "AOD550", "AAOD550", "fineAOD", "SSA550", "DRE TOA", "DRE sfc", "scat only"))
m = {}
for i, n in enumerate(("resolved", "uniform", "uniform2", "uniform3")):
    v = (d[:, 3 + 6*i:9 + 6*i] * w[:, None]).sum(0)
    m[n] = v
    print("%-10s %8.4f %8.5f %8.4f %8.4f %9.3f %9.3f %9.3f" % (n, v[0], v[1], v[2], 1 - v[1]/v[0], v[3], v[4], v[5]))
for n in ("uniform", "uniform2", "uniform3"):
    print("%s less resolved: AAOD %+.1f%%, DRE TOA %+.3f W/m2, sfc %+.3f, absorption part of the TOA DRE %+.3f" % (
        n, 100*(m[n][1]/m["resolved"][1] - 1), m[n][3] - m["resolved"][3], m[n][4] - m["resolved"][4],
        (m[n][3] - m[n][5]) - (m["resolved"][3] - m["resolved"][5])))
c = (d[:, -2:] * w[:, None]).sum(0)
print("without aerosol: net TOA %.1f, net surface %.1f, absorbed by the air %.1f W/m2" % (c[0], c[1], c[0] - c[1]))
print("nonfinite values:", (~np.isfinite(d)).sum())
