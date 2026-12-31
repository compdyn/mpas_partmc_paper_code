#!/usr/bin/env python3
"""Small extract of y2_sizecut.py for the comparison with measurements.

  python y2_sizecut_extract.py SIZECUT.npz CELLS.npz OUT.npz

SIZECUT.npz  the 36 snapshots of y2_sizecut.py, combined: sfc[season, cell, species, cut], seasons DJF, MAM, JJA,
             SON; bc[month, level, lat, lon, sel]
CELLS.npz    nb[site, 7], the cell of each measurement site and its six neighbors, 0-based, from
             scripts/size_shares.py --cells
OUT.npz      S[season, site, species, cut]   mean mass concentration over the seven cells
             C[season, level pair, 10 deg lat, 20 deg lon, sel]   BC mass, all and with cores of 90 to 550 nm
"""
import sys

import numpy as np

nb = np.load(sys.argv[2])["nb"].astype(int)
z = np.load(sys.argv[1])
S = z["sfc"][:, nb].mean(2)
B = z["bc"].astype(float)
season = np.array([((k + 1) % 12) // 3 for k in range(12)])
C = np.stack([B[season == s].sum(0) for s in range(4)])
C = C[:, :40].reshape(4, 20, 2, 18, 2, 18, 4, 2).sum((2, 4, 6))
np.savez_compressed(sys.argv[3], S=S.astype(np.float32), C=C.astype(np.float32))
