#!/usr/bin/env python3
"""Change of the CCN concentration below 1 km when the composition of the particles is averaged.

  python ccn_averaging.py Y2_MIX.npz     (from analysis/y2_mix.py; writes the sums to ../data/y2_ccn_averaging.csv)
"""
import csv
import sys

import numpy as np
from plotlib import DATA

z = np.load(sys.argv[1])
m, v = z["map"].astype(float).sum(0), z["vol"].astype(float)          # sums over the 36 snapshots
names = ["resolved", "grid cell", "below and above 1 um", "below 0.1, 0.1-1, above 1 um"]
rows = [["supersaturation"] + names]
for s, t in ((0, "0.1%"), (1, "0.3%")):
    c = m[:, s].sum(0) / v.sum() * 1e-6
    rows.append([t] + ["%.2f" % x for x in c])
    print(t, "resolved %.0f per cm3;" % c[0], ", ".join("%s %+.1f%%" % (n, 100 * (x / c[0] - 1)) for n, x in zip(names[1:], c[1:])))
with open(DATA / "y2_ccn_averaging.csv", "w", newline="") as f:
    csv.writer(f).writerows(rows)
