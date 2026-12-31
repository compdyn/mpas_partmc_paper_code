#!/usr/bin/env python3
"""Monthly means of surface sulfate at Arctic stations (analysis/get_arctic_obs.sh), for the
comparison with MPAS-PartMC and CAM-chem.

  python arctic_obs_monthly.py DIR [--csv OUT.csv]

Zeppelin (78.91N 11.89E, 474 m): EBAS daily filter sulphate_corrected (non-sea-salt), ug SO4 m-3
  (variable v_sulphate_corrected_ug_per_m3; qc flags other than valid are dropped by EBAS as NaN).
Villum, Station Nord (81.60N 16.67W, 24 m): EBAS filter 3-pack total SO4 less 0.252 Na, ug m-3,
  samples of about a week, assigned to the month of their start.
Utqiagvik (71.32N 156.61W): PMEL submicron IC total SO4 (Dp < 1.1 um) less sea-salt sulfate
  (0.252 Na, the seawater ratio), ug m-3; filter periods of 1-7 days, each assigned to the month
  of its start; samples with SO4 or Na missing are skipped.
"""
import argparse
import csv
import os
from collections import defaultdict
from datetime import datetime, timezone

import netCDF4
import numpy as np

MONTHS = ["%04d-%02d" % (y, m) for y in (2021, 2022) for m in range(1, 13) if (y, m) >= (2021, 9)]


def zeppelin(path):
    out = defaultdict(list)
    with netCDF4.Dataset(path) as d:
        t = netCDF4.num2date(d["time"][:], d["time"].units)
        v = d["v_sulphate_corrected_ug_per_m3"]
        x = np.ma.filled(v[:].astype(float), np.nan)
        if x.ndim > 1:
            x = x.reshape(x.shape[0], -1)[:, 0]
    for a, y in zip(t, x):
        if np.isfinite(y):
            out["%04d-%02d" % (a.year, a.month)].append(y)
    return out


def villum(path):
    """EBAS filter 3-pack (samples of about a week): total SO4 less 0.252 Na."""
    out = defaultdict(list)
    with netCDF4.Dataset(path) as d:
        t = netCDF4.num2date(d["time"][:], d["time"].units)
        so4 = np.ma.filled(d["v_sulphate_total_ug_per_m3"][:].astype(float), np.nan)
        na = np.ma.filled(d["v_sodium"][:].astype(float), np.nan)
    for a, y, n in zip(t, so4, na):
        if np.isfinite(y) and np.isfinite(n):
            out["%04d-%02d" % (a.year, a.month)].append(y - 0.252 * n)
    return out


def barrow(path):
    """PMEL NCCSV file: metadata rows up to *END_METADATA*, then the header and the data."""
    out = defaultdict(list)
    with open(path) as f:
        for line in f:
            if line.startswith("*END_METADATA*"):
                break
        r = csv.reader(f)
        h = next(r)
        i, j, k = h.index("time"), h.index("IC_total_SO4_sub1_conc"), h.index("IC_Na_sub1_conc")
        for row in r:
            if not row or row[0].startswith("*END_DATA*"):
                break
            try:
                y, na = float(row[j]), float(row[k])
            except ValueError:
                continue
            if y < -900 or na < -900:
                continue
            a = datetime.fromisoformat(row[i].replace("Z", "+00:00")).astimezone(timezone.utc)
            out["%04d-%02d" % (a.year, a.month)].append(y - 0.252 * na)  # non-sea-salt SO4
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--csv")
    a = ap.parse_args()
    st = {"Zeppelin nss-SO4": zeppelin(os.path.join(a.dir, "zeppelin_so4_2014_2022.nc")),
          "Villum nss-SO4": villum(os.path.join(a.dir, "villum_inorg_2017_2023.nc")),
          "Utqiagvik sub-1um nss-SO4": barrow(os.path.join(a.dir, "brw_submicron_1997_2024.csv"))}
    print("month    " + "  ".join("%24s" % s for s in st) + "   (ug SO4 m-3, mean and number of samples)")
    rows = []
    for m in MONTHS:
        vals = []
        for s in st:
            x = st[s].get(m, [])
            vals.append((np.mean(x) if x else np.nan, len(x)))
        print("%s  " % m + "  ".join("%18.3f (%3d)" % v for v in vals))
        rows.append([m] + ["%.4f" % v[0] for v in vals] + [str(v[1]) for v in vals])
    if a.csv:
        with open(a.csv, "w") as f:
            f.write("month," + ",".join(st) + "," + ",".join("n " + s for s in st) + "\n")
            for r in rows:
                f.write(",".join(r) + "\n")


if __name__ == "__main__":
    main()
