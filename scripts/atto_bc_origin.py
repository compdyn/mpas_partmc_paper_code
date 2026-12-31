#!/usr/bin/env python3
"""African share of the BC at the ATTO tower in the Amazon (2.1 S, 59.0 W), mean of the seven nearest columns.

  python atto_bc_origin.py MEANS_DIR     reduce the merged time-mean files y2_NN_mean.nc (on Perlmutter)
  python atto_bc_origin.py               print the shares from ../data/y2_atto_bc_origin.csv

The regions r0 to r10 are those of fig_history.py; r8 is Africa. The segments 10 to 45 are the 36 periods of 2022.
"""
import csv
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "data" / "y2_atto_bc_origin.csv"
if len(sys.argv) > 1:
    import netCDF4
    rows = []
    for n in range(10, 46):
        with netCDF4.Dataset("%s/y2_%02d_mean.nc" % (sys.argv[1], n)) as nc:
            v = nc.variables_list.split(",")
            la, lo = np.degrees(nc["lat"][:]), (np.degrees(nc["lon"][:]) + 180) % 360 - 180
            i = np.argsort((la + 2.145) ** 2 + (lo + 59.0) ** 2)[:7]
            for lay in ("sfc", "bl"):
                x = nc[lay][:]
                rows.append([n, lay, float(nc.samples)] + [float(x[v.index("mbc_r%d" % k)][i].mean()) for k in range(11)])
    with open(OUT, "w", newline="") as f:
        csv.writer(f).writerows([["segment", "layer", "samples"] + ["r%d" % k for k in range(11)]] + rows)
r = [x for x in csv.reader(open(OUT)) if x[0].isdigit()]
for lay in ("sfc", "bl"):
    a = np.array([[float(q) for q in x[3:]] for x in r if x[1] == lay])
    for name, s in (("February to May", slice(3, 15)), ("August to November", slice(21, 33)), ("year", slice(0, 36))):
        print("%-4s %-18s BC from Africa %.0f%%" % (lay, name, 100 * a[s, 8].sum() / a[s].sum()))
