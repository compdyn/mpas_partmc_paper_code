#!/usr/bin/env python3
"""Global monthly aerosol burdens of MERRA-2 (Tg), October 2021 to December 2022.

  python merra2_burden.py DIR     (writes ../data/merra2_burden.csv)

DIR holds m2_YYYYMM.nc4: the column masses BCCMASS, OCCMASS, SO4CMASS, DUCMASS and SSCMASS (kg m-2) of
the monthly means M2TMNXAER 5.12.4 (NASA GES DISC), at every latitude and every fourth longitude, from
https://opendap.earthdata.nasa.gov. OCCMASS is organic carbon.
"""
import csv
import sys
from pathlib import Path

import h5py
import numpy as np

A = 4 * np.pi * 6371229.0 ** 2
V = {"BC": "BCCMASS", "OC": "OCCMASS", "SO4": "SO4CMASS", "DUST": "DUCMASS", "SS": "SSCMASS"}
out = Path(__file__).resolve().parent.parent / "data" / "merra2_burden.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["month"] + list(V))
    for p in sorted(Path(sys.argv[1]).glob("m2_*.nc4")):
        with h5py.File(p) as h:
            c = np.cos(np.radians(h["lat"][:]))
            ym = p.stem[3:]
            w.writerow([ym[:4] + "-" + ym[4:]]
                       + ["%.5g" % ((np.squeeze(h[v][:]).mean(axis=1) * c).sum() / c.sum() * A / 1e9) for v in V.values()])
print("wrote", out)
