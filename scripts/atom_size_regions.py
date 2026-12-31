#!/usr/bin/env python3
"""Average the ATom size distributions and CCN, and the two models sampled in the same boxes, over ten ocean regions.

  python3 atom_size_regions.py ATOM_SIZE.npz Y2_ATOM_SIZE.npz CC_ATOM_SIZE.npz OUT.npz

Inputs from obs_atom_size.py, ../../analysis/y2_atom_size.py and ../../analysis/cc_atom_size.py.
Regions: Pacific and Atlantic x latitude bands 90-60S, 60-20S, 20S-20N, 20-60N, 60-90N, in four altitude ranges.
Prints the statistics that the text uses. OUT[..|obs, ours, cam] have the shape [altitude, basin, band, diameter].
"""
import sys

import numpy as np

a, m, c = (np.load(f) for f in sys.argv[1:4])
ALT = [(0, 2), (2, 4), (4, 8), (8, 12)]
e = m["d_edges"] * 1e6
band = np.digitize(a["lat"], [-60, -20, 20, 60])
ok = (m["n"] > 0) & (c["n"] > 0)
okc = ok & np.isfinite(a["ccn"]).all(1)
d = {"d_obs": a["diameter"], "d_mod": np.sqrt(e[1:] * e[:-1]), "d_cam": c["d"], "altitude_km": np.array(ALT)}
src = {"obs": a["dndlogd"], "mod": m["hist"] / 1e6 / np.diff(np.log10(e)), "cam": c["hist"]}
ccn = {"obs": a["ccn"][:, 1], "mod": m["ccn"][:, 1] / 1e6, "cam": c["ccn"]}


def regions(x, sel):
    return np.array([[[np.nanmean(x[sel & (a["km"] >= lo) & (a["km"] < hi) & (a["basin"] == b) & (band == k)], 0)
                       for k in range(5)] for b in (0, 1)] for lo, hi in ALT])


def number(x, y, lo, hi):
    t = np.linspace(np.log10(lo), np.log10(hi), 400)
    return np.apply_along_axis(lambda r: np.trapezoid(np.interp(t, np.log10(x), r), t), -1, y)


for k in src:
    d[k] = regions(src[k], ok).astype(np.float32)
    d["ccn_" + k] = regions(ccn[k], okc).astype(np.float32)
Q = {"10-30 nm": (0.01, 0.03), ">50 nm": (0.05, 1.0), ">100 nm": (0.1, 1.0)}
T = {q: [number(d["d_" + k], d[k], *r) for k in src] for q, r in Q.items()}
T["CCN 0.1%"] = [d["ccn_" + k] for k in src]
d["n100"] = np.stack(T[">100 nm"], -1)
print("boxes", ok.sum(), "of", ok.size)
for i, (lo, hi) in enumerate(ALT):
    for q, t in T.items():
        o, y, w = (x[i].ravel() for x in t)
        for n, z in (("ours", y), ("CAM-chem", w)):
            print("%2d-%2d km %-9s %-9s NMB %5.0f%%  within 2: %2d of 10  R %5.2f" % (
                lo, hi, q, n, 100 * (z.sum() / o.sum() - 1), ((z / o > 0.5) & (z / o < 2)).sum(), np.corrcoef(o, z)[0, 1]),
                z.round().astype(int), "measured", o.round().astype(int))
for j, x in enumerate(m["ss"]):
    o, y = regions(a["ccn"][:, j], okc), regions(m["ccn"][:, j] / 1e6, okc)
    print("CCN at %.2f %%, ours, NMB by altitude" % x, (100 * (y.sum((1, 2)) / o.sum((1, 2)) - 1)).round())
np.savez_compressed(sys.argv[4], **d)
