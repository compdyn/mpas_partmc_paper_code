#!/usr/bin/env python3
"""Offline seasonal cycle of the model's dust emission from MERRA-2 10 m winds.

  python dust_offline.py INIT.nc EMIS.nc U10_DIR MERRA2_DIR [SCALE] [UT]

The model emits C S u^2 (u - ut) kg m^-2 s^-1 (C = SCALE * 1e-9, ut = 6.5 m/s, S = dust_src)
from the 10 m wind of the 120 km cell. Here u comes from MERRA-2 2-hourly U10M/V10M (every
third day) in three ways:
  grid    the wind vector averaged over the MERRA-2 points inside the cell (as the model sees it),
  point   each MERRA-2 point (0.5 x 0.625 deg) separately, then averaged (finer winds),
  weib k  the expected flux over a Weibull distribution of shape k whose mean is the grid
          speed (sub-grid winds; Cakmur et al. 2004, Grini et al. 2005, Ridley et al. 2013).
Snow cover is ignored. Printed: monthly global emission (Tg/yr) for each, and MERRA-2's own
dust emission (DUEM001-005) and column burden (DUCMASS) for the same months.
"""
import glob
import math
import os
import sys

import netCDF4
import numpy as np

init, emis, udir, mdir = sys.argv[1:5]
scale = float(sys.argv[5]) if len(sys.argv) > 5 else 0.07
ut = float(sys.argv[6]) if len(sys.argv) > 6 else 6.5
C = scale * 1e-9
YEAR = 365.25 * 86400.0

with netCDF4.Dataset(init) as n:
    lat = np.degrees(n["latCell"][:])
    lon = np.degrees(n["lonCell"][:]) % 360.0
    area = n["areaCell"][:]
    if area.max() < 1.0:  # unit sphere
        area = area * 6371229.0**2
with netCDF4.Dataset(emis) as n:
    src = n["dust_src"][:]
cells = np.where(src > 0)[0]
wt_all = src * area
print(f"{cells.size} source cells, source-weighted area {np.sum(wt_all[cells]) / 1e12:.2f} 1e6 km2")
for lo, hi in ((-90, -40), (-40, 0), (0, 30), (30, 45), (45, 60), (60, 90)):
    m = (lat[cells] >= lo) & (lat[cells] < hi)
    print(f"  lat {lo:4d} to {hi:3d}: {m.sum():6d} cells, {np.sum(wt_all[cells][m]) / np.sum(wt_all[cells]) * 100:5.1f}% of source")

files = sorted(glob.glob(os.path.join(udir, "u10_*.nc")))
with netCDF4.Dataset(files[0]) as n:
    mlat = n["lat"][:]
    mlon = n["lon"][:] % 360.0
nlon = mlon.size
cells = cells[(lat[cells] > mlat[0] + 0.5) & (lat[cells] < mlat[-1] - 0.5)]
print(f"{cells.size} source cells inside {mlat[0]:.0f} to {mlat[-1]:.0f} used")
# MERRA-2 points within the cell's equivalent radius (at least the nearest one)
R = 6371.0
flat, cnt = [], []
for c in cells:
    r_eq = math.sqrt(area[c] / math.pi) / 1000.0
    i = np.where(np.abs(mlat - lat[c]) <= r_eq / 111.0 + 0.26)[0]
    dlon = (mlon - lon[c] + 180.0) % 360.0 - 180.0
    j = np.where(np.abs(dlon) <= r_eq / (111.0 * max(0.1, math.cos(math.radians(lat[c])))) + 0.32)[0]
    I, J = np.meshgrid(i, j, indexing="ij")
    p1, p2 = np.radians(lat[c]), np.radians(mlat[I])
    d = R * np.arccos(np.clip(np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2)
                              * np.cos(np.radians(dlon[J])), -1, 1))
    sel = d <= r_eq
    if not sel.any():
        sel = d == d.min()
    f_ = (I[sel] * nlon + J[sel]).ravel()
    flat.append(f_)
    cnt.append(f_.size)
flat = np.concatenate(flat)
cnt = np.array(cnt)
start = np.concatenate(([0], np.cumsum(cnt)[:-1]))
w_c = C * src[cells] * area[cells]  # kg s^-1 per (m/s)^3


def flux(u):
    return np.where(u > ut, u * u * (u - ut), 0.0)


KS = (2.0, 3.0, 4.0)
ugrid = np.linspace(0.0, 40.0, 4001)


def weib_table(k):
    # expected flux for a Weibull of shape k and mean U, tabulated in U
    U = np.linspace(0.05, 25.0, 500)
    out = []
    for m in U:
        lam = m / math.gamma(1.0 + 1.0 / k)
        x = ugrid / lam
        pdf = (k / lam) * x**(k - 1) * np.exp(-x**k)
        out.append(np.trapezoid(flux(ugrid) * pdf, ugrid))
    return U, np.array(out)


wt = {k: weib_table(k) for k in KS}
acc = {}
for f in files:
    month = os.path.basename(f)[4:10]
    with netCDF4.Dataset(f) as n:
        u = n["U10M"][:]
        v = n["V10M"][:]
    for t in range(u.shape[0]):
        uu = np.asarray(u[t]).ravel()[flat]
        vv = np.asarray(v[t]).ravel()[flat]
        ug = np.hypot(np.add.reduceat(uu, start) / cnt, np.add.reduceat(vv, start) / cnt)
        fp = np.add.reduceat(flux(np.hypot(uu, vv)), start) / cnt
        row = [np.sum(w_c * flux(ug)), np.sum(w_c * fp)]
        for k in KS:
            U, T = wt[k]
            row.append(np.sum(w_c * np.interp(ug, U, T)))
        a = acc.setdefault(month, [np.zeros(2 + len(KS)), 0])
        a[0] += np.array(row)
        a[1] += 1

ref = {}
for month in acc:
    fa = os.path.join(mdir, f"MERRA2_400.tavgM_2d_aer_Nx.{month}.nc4")
    fd = os.path.join(mdir, f"MERRA2_400.tavgM_2d_adg_Nx.{month}.nc4")
    if not (os.path.exists(fa) and os.path.exists(fd)):
        continue
    with netCDF4.Dataset(fd) as n:
        la = n["lat"][:]
        wa = np.cos(np.radians(la))[:, None] * np.ones(n["lon"].size)[None, :]
        wa = wa / wa.sum() * 4 * math.pi * 6371229.0**2
        em = sum(n[f"DUEM00{i}"][0] for i in range(1, 6))
        e = float(np.sum(em * wa)) * YEAR / 1e9
    with netCDF4.Dataset(fa) as n:
        b = float(np.sum(n["DUCMASS"][0] * wa)) / 1e9
    ref[month] = (e, b)

hdr = "month   n  grid  point " + " ".join(f"weib{k:.0f}" for k in KS) + "   M2emis  M2burden(Tg)"
print(f"dust emission (Tg/yr) with scale {scale}, threshold {ut} m/s")
print(hdr)
tot = None
for month in sorted(acc):
    s, n = acc[month]
    m = s / n * YEAR / 1e9
    e, b = ref.get(month, (float("nan"), float("nan")))
    print(f"{month} {n:3d} " + " ".join(f"{x:6.0f}" for x in m) + f"  {e:6.0f}  {b:6.1f}")
    if month.startswith("2022"):
        tot = m if tot is None else tot + m
if tot is not None:
    n22 = sum(1 for mo in acc if mo.startswith("2022"))
    print("2022 mean " + " ".join(f"{x:6.0f}" for x in tot / n22))
