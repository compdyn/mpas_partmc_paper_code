#!/usr/bin/env python3
"""Does mineral dust set the sign of the error of the internal-mixture assumption for CCN?

  python ccn_error_dust.py ../data/large/y2_annual.npz

Annual means below 1 km. Error = CCN with the mean kappa of the grid cell / CCN with the kappa of
each particle - 1. Compared with the mass fractions of the species groups in the dry aerosol.
"""
import sys

import numpy as np
from scipy.stats import spearmanr

d = np.load(sys.argv[1])
names = [str(x) for x in d["names"]]
f = {n: d["bl"][i].astype(float) for i, n in enumerate(names)}
w = d["area"] / d["area"].sum()
groups = ["bc", "dust", "seasalt", "pom", "soa", "sia"]
dry = sum(f["m_" + g] for g in groups)
frac = {g: f["m_" + g] / dry for g in groups}


def wcorr(x, y):
    mx, my = (w * x).sum(), (w * y).sum()
    return (w * (x - mx) * (y - my)).sum() / np.sqrt((w * (x - mx) ** 2).sum() * (w * (y - my) ** 2).sum())


for s in ("0p1", "0p3"):
    e = 100 * (f["ccni_" + s] / f["ccnk_" + s] - 1)
    neg = e < 0
    print("supersaturation %s: error negative on %.0f%% of the area; area-weighted mean %.1f%%, where negative %.1f%%, where positive %.1f%%"
          % (s, 100 * w[neg].sum(), (w * e).sum(), (w * e)[neg].sum() / w[neg].sum(), (w * e)[~neg].sum() / w[~neg].sum()))
    for g in groups:
        print("  %-8s mass fraction: Pearson r %.2f, Spearman %.2f; mean fraction where error < 0: %.2f, where > 0: %.2f"
              % (g, wcorr(frac[g], e), spearmanr(frac[g], e)[0], (w * frac[g])[neg].sum() / w[neg].sum(),
                 (w * frac[g])[~neg].sum() / w[~neg].sum()))
    edges = [0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0001]
    print("  by dust mass fraction:   " + "  ".join("%.2f-%.2f" % (a, b) for a, b in zip(edges[:-1], edges[1:])))
    row, ar, ng = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (frac["dust"] >= a) & (frac["dust"] < b)
        row.append("%9.1f" % ((w * e)[m].sum() / w[m].sum())); ar.append("%9.0f" % (100 * w[m].sum()))
        ng.append("%9.0f" % (100 * w[m & neg].sum() / w[m].sum()))
    print("  mean error (%):          " + "  ".join(row)); print("  share of the area (%):   " + "  ".join(ar))
    print("  share with error < 0 (%):" + "  ".join(ng))
    # the same for land only and ocean only
    for nm, msk in (("land", d["land"] > 0.5), ("ocean", d["land"] <= 0.5)):
        print("  %s: Spearman of the error with dust fraction %.2f, with sea-salt fraction %.2f, with (dust + sea salt) %.2f"
              % (nm, spearmanr(frac["dust"][msk], e[msk])[0], spearmanr(frac["seasalt"][msk], e[msk])[0],
                 spearmanr((frac["dust"] + frac["seasalt"])[msk], e[msk])[0]))
    # where the error is negative: which species group is the largest?
    big = np.argmax(np.stack([frac[g] for g in groups]), 0)
    print("  where the error is negative, the largest group is: " +
          ", ".join("%s %.0f%%" % (g, 100 * w[neg & (big == k)].sum() / w[neg].sum()) for k, g in enumerate(groups)))
    print("  where dust is the largest group, the error is negative on %.0f%% of the area; where sea salt is, on %.0f%%"
          % (100 * w[neg & (big == 1)].sum() / w[big == 1].sum(), 100 * w[neg & (big == 2)].sum() / w[big == 2].sum()))
