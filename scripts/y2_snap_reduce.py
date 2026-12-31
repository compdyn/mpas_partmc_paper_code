#!/usr/bin/env python3
"""Reduce the snapshot statistics of the year run to the part that the figures use.

  python y2_snap_reduce.py Y2_SNAP.npz ../data/y2_snap_summary.npz

Y2_SNAP.npz is the output of analysis/y2_snap.py (one snapshot at the end of each of the 45
segments). The summary holds the mean over the 36 snapshots of 2022 (segments 10 to 45) of the
distributions, and for every snapshot the sums that give the spin-up and the ages.
"""
import sys

import numpy as np

d = np.load(sys.argv[1], allow_pickle=True)
y = slice(9, 45)
out = {k: d[k] for k in ("segs", "time", "d_edges", "k_edges", "f_edges", "a_edges", "c_edges", "layers", "regions",
                         "groups", "q_names", "ess")}
for k in ("nk", "mk", "bcw", "src", "age", "coat", "ncomp", "bcreg"):
    out[k] = d[k][y].mean(axis=0).astype(np.float32)
for k in ("agesum", "bg"):
    out[k + "_seg"] = d[k].astype(np.float32)                 # every snapshot
out["age_seg"] = d["age"][:, 0].astype(np.float32)           # global, every snapshot
np.savez_compressed(sys.argv[2], **out)
