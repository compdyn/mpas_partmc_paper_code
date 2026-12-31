#!/usr/bin/env python3
"""Annual and monthly means of the year simulation from the merged time-mean files.

  python y2_reduce.py MEANS_DIR OUT_ANNUAL.npz OUT_MONTHLY.npz

MEANS_DIR holds y2_NN_mean.nc for NN = 01..45 (one per segment of about 10 days, from
October 2021): for each mesh column the time mean of each field in the lowest layer ("sfc"),
below 1 km ("bl") and integrated over the column ("col"), and the deposition fluxes ("dep").

OUT_ANNUAL: means over 2022 (segments 10 to 45, weighted by their number of samples).
OUT_MONTHLY: for each of the 15 months, area-weighted means over regions of sfc, bl and col,
and the values of the lowest layer at the stations.
"""
import sys

import netCDF4
import numpy as np

means_dir, out_annual, out_monthly = sys.argv[1:4]
REGIONS = [("global", -90, 90, -180, 180, 0), ("land", -90, 90, -180, 180, 1),
           ("ocean", -90, 90, -180, 180, 2), ("Arctic", 66, 90, -180, 180, 0),
           ("40-66N", 40, 66, -180, 180, 0), ("0-40N", 0, 40, -180, 180, 0),
           ("0-40S", -40, 0, -180, 180, 0), ("40-90S", -90, -40, -180, 180, 0),
           ("East Asia", 20, 45, 100, 125, 1), ("South Asia", 8, 32, 68, 92, 1),
           ("Europe", 36, 60, -10, 30, 1), ("eastern North America", 28, 50, -95, -70, 1),
           ("central Africa", -15, 10, 10, 35, 1), ("Amazon", -20, 0, -70, -45, 1),
           ("Sahara", 15, 30, -10, 30, 1), ("North Atlantic", 30, 55, -50, -15, 2),
           ("Southern Ocean", -65, -45, -180, 180, 2), ("tropical Pacific", -15, 15, -170, -110, 2)]
STATIONS = [("Zeppelin", 78.907, 11.889), ("Utqiagvik", 71.323, -156.611), ("Villum", 81.600, -16.670),
            ("Alert", 82.499, -62.342)]

seg = []
for n in range(1, 46):
    with netCDF4.Dataset("%s/y2_%02d_mean.nc" % (means_dir, n)) as nc:
        if n == 1:
            names = nc.variables_list.split(",")
            dnames = nc.dep_variables_list.split(",")
            lat = np.degrees(np.array(nc["lat"][:], float))
            lon = np.degrees(np.array(nc["lon"][:], float))
            lon = np.where(lon > 180, lon - 360, lon)
            land = np.array(nc["landmask"][:]) > 0.5
            area = np.array(nc["area"][:], float)
        seg.append(dict(w=float(nc.samples), sfc=np.array(nc["sfc"][:], float), bl=np.array(nc["bl"][:], float),
                        col=np.array(nc["col"][:], float), dep=np.array(nc["dep"][:], float)))
area *= 4 * np.pi * 6371229.0 ** 2 / area.sum()


def mean(sel, key):
    w = np.array([s["w"] for s in sel])
    return sum(wi * s[key] for wi, s in zip(w, sel)) / w.sum()


year = seg[9:45]
np.savez_compressed(out_annual, names=np.array(names), dep_names=np.array(dnames), lat=lat.astype(np.float32),
                    lon=lon.astype(np.float32), land=land, area=area,
                    **{k: mean(year, k).astype(np.float32) for k in ("sfc", "bl", "col", "dep")})

mask = np.zeros((len(REGIONS), lat.size))
for i, (_, a0, a1, o0, o1, sf) in enumerate(REGIONS):
    m = (lat >= a0) & (lat <= a1) & (lon >= o0) & (lon <= o1)
    if sf == 1:
        m &= land
    if sf == 2:
        m &= ~land
    mask[i] = m * area
mask /= mask.sum(axis=1, keepdims=True)
x = np.radians(lat)
y = np.radians(lon)
p = np.column_stack((np.cos(x) * np.cos(y), np.cos(x) * np.sin(y), np.sin(x)))
ist = []
for _, a, o in STATIONS:
    a, o = np.radians(a), np.radians(o)
    ist.append(int(np.argmax(p @ np.array([np.cos(a) * np.cos(o), np.cos(a) * np.sin(o), np.sin(a)]))))
out = {k: np.zeros((15, len(REGIONS), len(names))) for k in ("sfc", "bl", "col")}
out["dep"] = np.zeros((15, len(REGIONS), len(dnames)))
st = np.zeros((15, len(STATIONS), len(names)))
st_seg = np.zeros((45, len(STATIONS), len(names)))
for mi in range(15):
    sel = seg[3 * mi:3 * mi + 3]
    for k in out:
        out[k][mi] = mask @ mean(sel, k).T
    st[mi] = mean(sel, "sfc")[:, ist].T
for n in range(45):
    st_seg[n] = seg[n]["sfc"][:, ist].T
np.savez_compressed(out_monthly, names=np.array(names), dep_names=np.array(dnames),
                    regions=np.array([r[0] for r in REGIONS]), stations=np.array([s[0] for s in STATIONS]),
                    station_cell=np.array(ist), station_lat=lat[ist], station_lon=lon[ist],
                    station_sfc=st, station_sfc_seg=st_seg, area_total=area.sum(), **out)
i = names.index
g = out["col"][:, 0, :] * area.sum() / 1e9
print("monthly global burden from the fields (Tg): SO4", np.round(g[:, i("m_so4")], 2))
print("BC", np.round(g[:, i("m_bc")], 3))
