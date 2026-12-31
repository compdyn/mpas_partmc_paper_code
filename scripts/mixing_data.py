#!/usr/bin/env python3
"""Small data file for the figure of the mixing state (fig_mixing.py).

  python mixing_data.py Y2_SNAP.npz Y2_CHI_SIZE.npz
     (from analysis/y2_snap.py and analysis/y2_chi_size.py; writes ../data/y2_mixing.npz)

coat[row, ratio]   BC mass by the ratio of particle to core diameter, three lowest layers, cores of 130 to 280 nm,
                   summed over the snapshots of 2022 in the months of each row
chi[range, weight, cell]  mixing state index chi_a (%) below about 1 km by particle size, mean over the snapshots;
                   weight 0 by mass, 1 by number; half: the same from half of the computational particles
"""
import datetime
import sys

import numpy as np
from plotlib import DATA

d, z = np.load(sys.argv[1], allow_pickle=True), np.load(sys.argv[2])
reg = [str(x) for x in d["regions"]]
month = np.array([(datetime.datetime(2000, 1, 1) + datetime.timedelta(seconds=float(x) - 3600)).month for x in d["time"]])
in2022 = np.arange(len(month)) >= 9
de = d["d_edges"]
core = (de[:-1] >= 1.3e-7) & (de[1:] <= 2.9e-7)
ALL = range(1, 13)
ROWS = [("Arctic, spring", "Arctic", (3, 4, 5)), ("East Asia, winter", "East Asia", (12, 1, 2)),
        ("East Asia, summer", "East Asia", (6, 7, 8)), ("Europe", "Europe", ALL),
        ("Central Africa", "central Africa", ALL), ("Amazon", "Amazon", ALL)]
coat = [d["coat"][in2022 & np.isin(month, list(m)), reg.index(r), 0][:, core].sum((0, 1)) for _, r, m in ROWS]
pct = lambda x: np.where(np.isfinite(x), np.round(100 * x), 255).astype(np.uint8)
np.savez_compressed(DATA / "y2_mixing.npz", rows=np.array([r[0] for r in ROWS]), coat=np.array(coat), c_edges=d["c_edges"],
                    ranges=z["ranges"], chi=pct(z["chi"]), half=pct(z["half"]), npart=np.median(z["npart"], axis=1))
