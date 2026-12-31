#!/usr/bin/env python3
"""Uniformity tests of the particle transport in the model: read the diagnostics of the runs.

  python uniformity.py     (reads ../data/uniformity/NAME.txt, the 'PartMC particles|level' lines
                            of the model log of each test run, and prints the errors)

Each run starts with a uniform number of particles per unit air mass and has only transport
(and, in one run, boundary-layer mixing and convection). 'L2 rel err' is the relative L2
difference between the particle number per grid cell and an Eulerian reference tracer of MPAS
that starts uniform; 'Poisson level' is the value expected from sampling alone. 'level k total
rel diff' is the relative difference of the particle number summed over layer k.
"""
import re
import sys

import numpy as np
from plotlib import DATA

NUM = r"[-+]?\d+\.\d*(?:E[-+]?\d+)?"
RUNS = [("pu_fm1", "Flux-matched, 1 step", "-"), ("pu_fm2", "Flux-matched, 2 substeps", "-"),
        ("pu_fm4", "Flux-matched, 4 substeps", "-"), ("pu_int", "Interpolated winds", "-"),
        ("pu_mix", "Flux-matched, with mixing and convection", "-")]


def read(name):
    f = DATA / "uniformity" / (name + ".txt")
    if not f.exists():
        return None
    l2, lev, worst = {}, {}, {}
    for line in open(f):
        m = re.match(r"PartMC (\w+) step (\d+): (.*)", line)
        if not m:
            continue
        kind, step, rest = m[1], int(m[2]), m[3]
        v = [float(x) for x in re.findall(NUM, rest)]
        if kind == "particles" and rest.startswith("L2 rel err"):
            l2[step] = v[:3]
        elif kind == "particles" and rest.startswith("worst level"):
            worst[step] = (v[0], int(re.search(r"at level (\d+)", rest)[1]), v[-1])
        elif kind == "level":
            k = int(re.search(r"level (\d+)", rest)[1])
            lev.setdefault(step, {})[k] = v[0]
    return l2, lev, worst


for name, label, ls in RUNS:
    l2, lev, worst = read(name)
    steps = np.array(sorted(l2))
    e = np.array([l2[s] for s in steps])
    days = steps * 720 / 86400
    ls_ = np.array(sorted(lev))
    d1 = np.r_[0, ls_ * 720 / 86400]
    k1 = np.r_[0, [100 * lev[s][1] for s in ls_]]
    last = ls_[-1]
    prof = 100 * np.array([lev[last][k] for k in sorted(lev[last])])
    sd = worst[last][2]
    print("%-7s last step %d (%.2f d): L2 %.4f Poisson %.4f ratio %.4f, total rel diff %.1e" % (
        name, steps[-1], days[-1], e[-1, 0], e[-1, 1], e[-1, 0] / e[-1, 1], e[-1, 2]))
    print("        mean ratio L2/Poisson over the run %.4f, max %.4f; first day above 1: %s" % (
        (e[:, 0] / e[:, 1]).mean(), (e[:, 0] / e[:, 1]).max(),
        ("%.2f" % days[np.argmax(e[:, 0] / e[:, 1] > 1)]) if (e[:, 0] / e[:, 1] > 1).any() else "never"))
    print("        layer 1 (%%) at days %s: %s" % (" ".join("%.1f" % d for d in d1[1:]), " ".join("%+.2f" % x for x in k1[1:])))
    print("        layer 2 (%%): %s" % " ".join("%+.2f" % (100 * lev[s][2]) for s in ls_))
    print("        layer 3 (%%): %s" % " ".join("%+.2f" % (100 * lev[s][3]) for s in ls_))
    print("        at step %d: sampling std of a layer total %.2e; layers beyond 3 std: %s; rms of layers 4-55 %.2e; worst %+.2e at level %d" % (
        last, sd, [k + 1 for k in np.where(np.abs(prof) > 300 * sd)[0]], np.sqrt((prof[3:] ** 2).mean()) / 100, worst[last][0], worst[last][1]))
