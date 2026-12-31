#!/usr/bin/env python3
"""Prescribed oxidants for MPAS-PartMC (PMC_OX_FILE): CAMS EAC4 monthly O3 and H2O2 on the
model levels.

  python make_ox.py EAC4.nc MESH.init.nc OUT.nc

EAC4.nc: monthly means on pressure levels of ozone and geopotential (and hydrogen peroxide,
if present; the EAC4 monthly product has none)
(obs/cams/get_eac4_year.py). Each model column takes the nearest EAC4 column; the mixing ratio
is interpolated linearly in height to the model's layer mid-heights and held constant beyond
the highest and lowest EAC4 levels. Output: o3 (and h2o2) (dry mixing ratio, ppb) of dimensions
(month = 12, nVertLevels, nCells); months not in the input take the nearest month that is.
"""
import sys

import netCDF4
import numpy as np

src, mesh, out = sys.argv[1:4]
M_AIR = 28.97
MW = {"o3": 48.00, "h2o2": 34.01}


def pick(nc, names):
    for n in names:
        if n in nc.variables:
            return n
    raise KeyError(names)


with netCDF4.Dataset(src) as nc:
    tname = pick(nc, ["valid_time", "time"])
    times = netCDF4.num2date(nc[tname][:], nc[tname].units)
    months = [t.month for t in times]
    lat = np.array(nc[pick(nc, ["latitude", "lat"])][:])
    lon = np.array(nc[pick(nc, ["longitude", "lon"])][:]) % 360.0
    fields = {"o3": np.array(nc[pick(nc, ["go3", "o3", "ozone"])][:], dtype=np.float64)}
    for n in ["h2o2", "hydrogen_peroxide"]:     # not in the EAC4 monthly product
        if n in nc.variables:
            fields["h2o2"] = np.array(nc[n][:], dtype=np.float64)
    zgeo = np.array(nc[pick(nc, ["z", "geopotential"])][:], dtype=np.float64) / 9.80665
with netCDF4.Dataset(mesh) as nc:
    latc = np.degrees(np.array(nc["latCell"][:]))
    lonc = np.degrees(np.array(nc["lonCell"][:])) % 360.0
    zgrid = np.array(nc["zgrid"][:])          # (nCells, nVertLevelsP1)
zmid = 0.5 * (zgrid[:, 1:] + zgrid[:, :-1])
n_cell, n_lev = zmid.shape

# nearest EAC4 column (regular grid)
ilat = np.abs(lat[None, :] - latc[:, None]).argmin(axis=1)
dl = np.abs(((lon[None, :] - lonc[:, None]) + 180.0) % 360.0 - 180.0)
ilon = dl.argmin(axis=1)

res = {v: np.zeros((12, n_lev, n_cell), dtype=np.float32) for v in fields}
for it, mo in enumerate(months):
    zc = zgeo[it][:, ilat, ilon].T           # (n_cell, n_plev), height of each pressure level
    for v, f in fields.items():
        fc = f[it][:, ilat, ilon].T * (M_AIR / MW[v]) * 1.0e9
        order = np.argsort(zc, axis=1)
        zs = np.take_along_axis(zc, order, axis=1)
        fs = np.take_along_axis(fc, order, axis=1)
        val = np.empty((n_cell, n_lev))
        for i in range(n_cell):
            val[i] = np.interp(zmid[i], zs[i], fs[i])
        res[v][mo - 1] = val.T
have = sorted(set(months))
for m in range(1, 13):
    if m not in have:
        near = min(have, key=lambda h: min(abs(h - m), 12 - abs(h - m)))
        for v in res:
            res[v][m - 1] = res[v][near - 1]

with netCDF4.Dataset(out, "w") as nc:
    nc.createDimension("month", 12)
    nc.createDimension("nVertLevels", n_lev)
    nc.createDimension("nCells", n_cell)
    for v in res:
        x = nc.createVariable(v, "f4", ("month", "nVertLevels", "nCells"))
        x.units = "ppb (dry mixing ratio)"
        x[:] = res[v]
    nc.source = "CAMS EAC4 monthly means, months %s of %s; inputs/make_ox.py" % (have, src)
for v in res:
    m = res[v][have[-1] - 1]
    print(v, "month", have[-1], "level 1 mean %.3f, level 20 mean %.3f, max %.1f ppb" % (m[0].mean(), m[19].mean(), m.max()))
print("wrote", out)
