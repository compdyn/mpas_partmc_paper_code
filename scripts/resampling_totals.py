#!/usr/bin/env python3
"""Sulfate that halving and coagulation added over the 457 simulated days.

  python resampling_totals.py   (reads ../data/y2_resampling.txt, from the logs of the 45 segments)

Lines: segment, T step sum (halving) | S step std if unbiased | C step sum std (coagulation), in mol.
The sums start again in every segment.
"""
import json

from plotlib import DATA

tot, var = {"halving": 0.0, "coagulation": 0.0}, {"halving": 0.0, "coagulation": 0.0}
last = {}
for line in open(DATA / "y2_resampling.txt"):
    seg, kind, step, *v = line.split()
    last[seg, kind] = int(step), [float(x) for x in v]
days = 0
for (seg, kind), (step, v) in last.items():
    if kind == "T":
        days += step / 120
        tot["halving"] += v[0]
    elif kind == "S":
        var["halving"] += v[0] ** 2
    else:
        tot["coagulation"] += v[0]
        var["coagulation"] += v[1] ** 2
y = json.load(open(DATA / "y2_budget.json"))["annual"]
burden = y["burden_Tg"]["SO4"] * 1e12 / 96.06
print("%.0f days = %.0f sulfate lifetimes; mean burden of 2022 %.3e mol" % (days, days / y["lifetime_d"]["SO4"], burden))
for k in tot:
    print("%-12s %+.3e mol, %+.2f%% of the burden, %+.2f standard deviations" % (k, tot[k], 100 * tot[k] / burden, tot[k] / var[k] ** 0.5))
