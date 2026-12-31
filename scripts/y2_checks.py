#!/usr/bin/env python3
"""Checks that the year simulation logs about itself, summed over 2022.

  python y2_checks.py LOG_DIR

For each pair (expected, realized by the particles) the sums over the segments of 2022
(y2_10 to y2_45) and their ratio. Also the events that MOSAIC reports and the sulfur added
by the population control and by coagulation compared with their standard deviations.
"""
import re
import sys

import numpy as np

NUM = r"[-+]?\d+\.\d*(?:[Ee][-+]?\d+)?"
log_dir = sys.argv[1]
keys = {"emission number (carbonaceous)": ("carbonaceous number", 0, 1),
        "emission mass (carbonaceous)": ("carbonaceous number", 2, 3),
        "emission number (sea salt)": ("carbonaceous number", 4, 5),
        "dry deposition number": ("dry deposition step", 0, 1),
        "convective removal number": ("convective removal step", 2, 1)}
tot = {k: np.zeros(2) for k in keys}
ev = np.zeros(7)
thin, thin_var, coag, coag_var, s_start = 0.0, 0.0, 0.0, 0.0, []
worst = []
for n in range(10, 46):
    last = {}
    for line in open("%s/y2_%02d.txt" % (log_dir, n), errors="replace"):
        for k, (pat, i, j) in keys.items():
            if pat in line:
                v = [float(x) for x in re.findall(NUM, line.split(":", 1)[1])]
                last[k] = (v[i], v[j])
        if "MOSAIC events" in line:
            last["ev"] = [float(x) for x in re.findall(NUM, line.split("events:")[1])]
        if "sulfate added by the thinning" in line:
            v = [float(x) for x in re.findall(NUM, line.split(":", 1)[1])]
            last["thin"] = v[0]
            last["stot"] = v[0] / v[1] if v[1] else np.nan
        if "standard deviation of the thinning" in line:
            last["thin_sd"] = float(re.findall(NUM, line.split(":", 1)[1])[0])
        if "coagulation step" in line and "particle sulfur added" in line:
            v = [float(x) for x in re.findall(NUM, line.split(":", 1)[1])]
            last["coag"], last["coag_sd"] = v[0], v[1]
    for k in keys:
        tot[k] += last[k]
    ev += last["ev"]
    thin += last["thin"]; thin_var += last["thin_sd"] ** 2
    coag += last["coag"]; coag_var += last["coag_sd"] ** 2
    s_start.append(last["stot"])
    worst.append(max(abs(last[k][1] / last[k][0] - 1) for k in keys))
for k in keys:
    print("%-34s expected %.6e realized %.6e ratio %.5f" % (k, tot[k][0], tot[k][1], tot[k][1] / tot[k][0]))
print("largest deviation of any ratio in a segment: %.4f" % max(worst))
print("MOSAIC events in 2022: step cap %d, zero water %d, negatives zeroed %d, negative dry volume %d, "
      "mass balance %d, gas solver failed %d, gas step failed %d" % tuple(ev))
print("cell-steps of chemistry in 2022: %.3e" % (2252910 * 120 * 365))
S = np.nanmean(s_start)
print("sulfur in the atmosphere (mean of segment starts) %.3e mol" % S)
print("thinning sulfate: sum %.3e mol, sd %.3e mol, sum/sd %.2f, sum/S %.2e" % (thin, thin_var ** 0.5, thin / thin_var ** 0.5, thin / S))
print("coagulation sulfate: sum %.3e mol, sd %.3e mol, sum/sd %.2f, sum/S %.2e" % (coag, coag_var ** 0.5, coag / coag_var ** 0.5, coag / S))
