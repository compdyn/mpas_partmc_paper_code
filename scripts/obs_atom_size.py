#!/usr/bin/env python3
"""Reduce the ATom 1-4 dry size distributions and CCN to boxes in which the model can be sampled.

  python3 obs_atom_size.py ATom_60s_aerosol_data.nc OUT.npz          (needs netCDF4)

Data: ATom Comprehensive Aerosol Properties, Version 2 (Brock et al.), doi:10.3334/ORNLDAAC/2111, 60-s means at
273.15 K and 1013.25 hPa. The CCN are calculated by its authors from the measured dry size distribution and composition.
Records over the Pacific and the Atlantic are averaged for every flight in boxes of 5 x 5 degrees and 1 km altitude.
Records below 3 km within 200 km of the take-off or landing of a flight are left out, as the airports are not
remote. Basins by flight as in obs_atom_bc.py.
"""
import datetime
import sys

import netCDF4
import numpy as np
from obs_atom_bc import FLIGHT_BASIN, great_circle_km

d = netCDF4.Dataset(sys.argv[1])
g = lambda v: np.ma.filled(np.ma.masked_invalid(d[v][:].astype(float)), np.nan)
t, lat, lon, alt = (g(v) for v in ("DateTime_UTC", "latitude", "longitude", "gps_altitude"))
dia, dn = g("Diameter"), g("dndlogd")
ccn = np.column_stack([g("CCN_" + s) for s in ("005", "010", "020", "050", "100")])
ccn[ccn < 0], dn[dn < -1] = np.nan, np.nan
i0 = np.r_[0, np.nonzero(np.diff(t) > 4 * 3600)[0] + 1, t.size]
print("flights", i0.size - 1, "diameters %.4f to %.2f um" % (dia[0], dia[-1]))
t1904 = datetime.datetime(1904, 1, 1)
days = [t1904 + datetime.timedelta(seconds=t[i]) for i in i0[:-1]]
rows, count = [], {}
for f, (a, b) in enumerate(zip(i0[:-1], i0[1:])):
    dep = {2016: 1, 2017: 2 if days[f].month < 6 else 3, 2018: 4}[days[f].year]
    count[dep] = count.get(dep, 0) + 1
    basin = FLIGHT_BASIN[dep].get(count[dep], 2)
    print(days[f].date(), "ATom-%d flight %d basin %d records %d" % (dep, count[dep], basin, b - a),
          "%.0f,%.0f to %.0f,%.0f" % (lat[a], lon[a], lat[b - 1], lon[b - 1]))
    if basin == 2:
        continue
    s = np.arange(a, b)
    near = np.minimum(great_circle_km(lat[s], lon[s], lat[a], lon[a]), great_circle_km(lat[s], lon[s], lat[b - 1], lon[b - 1]))
    s = s[np.isfinite(dn[s]).mean(1) > 0.9]
    s = s[~((near[s - a] < 200) & (alt[s] < 3000)) & (alt[s] < 12000)]
    key = np.column_stack((np.floor(lat[s] / 5), np.floor(lon[s] / 5), np.floor(np.maximum(alt[s], 0) / 1000)))
    for k in np.unique(key, axis=0):
        q = s[(key == k).all(1)]
        rows.append((dep, days[f].month, basin, *(k[:2] * 5 + 2.5), k[2], q.size, np.nanmean(dn[q], 0), np.nanmean(ccn[q], 0)))
out = {n: np.array([r[i] for r in rows]) for i, n in enumerate(("dep", "month", "basin", "lat", "lon", "km", "n", "dndlogd", "ccn"))}
print("boxes", len(rows), "records", out["n"].sum(), "boxes below 1 km", (out["km"] == 0).sum(), "without CCN", np.isnan(out["ccn"]).any(1).sum())
np.savez_compressed(sys.argv[2], diameter=dia, ss=np.array([0.05, 0.1, 0.2, 0.5, 1.0]), **{k: v.astype(np.float32) for k, v in out.items()})
