#!/usr/bin/env python3
"""Effect of keeping the source and the time of emission of only one parent, from ../data/y2_parents.npz (analysis/y2_parents.py)."""
import numpy as np
from plotlib import DATA

z = np.load(DATA / "y2_parents.npz")
ed = z["age"].astype(float)
ed[-1] = 120
mid, R = (ed[1:] + ed[:-1]) / 2, [str(r) for r in z["receptors"]]
K = "- backgr - - salt transport energy fuel buildings shipping agric fires dust".split()
O = "other NAm Eur Rus EAs SAs SEAs MECA Afr CSAm Arc".split()
P = lambda x: " ".join("%5.1f" % v for v in 100 * x / x.sum())
print("age bins (d)", z["age"][:-1])
for L, l in enumerate(("lowest 10 layers", "column")):
    print("\n====", l)
    for v in ("bc", "ccn"):
        for i, r in enumerate(R):
            for j, t in enumerate(("one parent ", "all parents")):
                x = z[v][L, j, i].astype(float)
                a = x.sum((0, 1))
                print("%-3s %-16s %s mean age %5.1f d | <1 d %4.1f%% >7 d(8) %4.1f%% >30 d %4.1f%% | %s | %s" % (v, r, t, (a * mid).sum() / a.sum(), 100 * a[:2].sum() / a.sum(),
                      100 * a[8:].sum() / a.sum(), 100 * a[15:].sum() / a.sum(), " ".join("%s %.0f" % (K[k][:6], q) for k, q in enumerate(100 * x.sum((1, 2)) / x.sum()) if q > 0.5),
                      " ".join("%s %.0f" % (O[k], q) for k, q in enumerate(100 * x.sum((0, 2)) / x.sum()) if q > 0.5)))
print("\nBC column, share by age (%)")
for j in (0, 1):
    print(P(z["bc"][1, j, 0].sum((0, 1))))
def left(a, d):
    w = np.diff(ed)
    y = a / w / (a[:2].sum() / 1.0)
    return " ".join("%.1f d %.2f%%" % (t, 100 * np.exp(np.interp(t, mid, np.log(np.maximum(y, 1e-9))))) for t in d)
print("\nleft relative to the first day")
for k in (5, 9, 11, 6, 8):
    for j in (0, 1):
        print("BC %-10s %d" % (K[k], j), left(z["bc"][1, j, 0, k].sum(0), (3.5, 7, 15, 32)))
for h, n in enumerate(("salt", "dust")):
    for s, t in ((2, "0.3-1"), (3, "1-2.5"), (4, "2.5-10")):
        for j in (0, 1):
            x = z["host"][1, j, h, s].astype(float)
            print(n, t, j, left(x, (3.5, 7, 15, 32)), " mass", "%.3g" % x.sum(), "mean age %.1f" % ((x * mid).sum() / x.sum()))
