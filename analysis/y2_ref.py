#!/usr/bin/env python3
"""Reference fields for 2022 on the MPAS mesh, for the paper's comparisons.

  python y2_ref.py ROOT MESH_FILE OUT.npz

MERRA-2 monthly means (tavgM_2d_aer_Nx, tavgM_2d_adg_Nx; ROOT/obs/merra2) and the CAM-chem
specified-dynamics run (monthly means, ROOT/camchem) are averaged over 2022 and mapped to the
mesh: each mesh column gets the area-weighted mean of the grid boxes whose centre is nearest
to it (columns with no box centre get the nearest box). Also the global budget of MERRA-2 for
2022 (emission, dry and wet removal in Tg/yr, burden in Tg) by species.
"""
import calendar
import sys

import netCDF4
import numpy as np
from scipy.spatial import cKDTree

root, mesh_file, out_file = sys.argv[1:4]
R = 6371229.0
with netCDF4.Dataset(mesh_file) as nc:
    lat = np.array(nc["latCell"][:])
    lon = np.array(nc["lonCell"][:])


def xyz(la, lo):
    return np.column_stack((np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)))


tree = cKDTree(xyz(lat, lon))
_cache = {}


def to_mesh(glat, glon, field):
    key = (glat.size, glon.size)
    if key not in _cache:
        la, lo = np.meshgrid(np.radians(glat), np.radians(glon), indexing="ij")
        w = np.cos(la).ravel()
        _, idx = tree.query(xyz(la.ravel(), lo.ravel()))
        n = np.bincount(idx, weights=w, minlength=lat.size)
        _, j = cKDTree(xyz(la.ravel(), lo.ravel())).query(xyz(lat, lon))
        _cache[key] = (w, idx, n, j)
    w, idx, n, j = _cache[key]
    s = np.bincount(idx, weights=w * field.ravel(), minlength=lat.size)
    return np.where(n > 0, s / np.maximum(n, 1e-30), field.ravel()[j])


def gmean(glat, field):
    w = np.cos(np.radians(glat))[:, None] * np.ones(field.shape)
    return float((w * field).sum() / w.sum())


days = np.array([calendar.monthrange(2022, m)[1] for m in range(1, 13)], float)
wm = days / days.sum()
out = {}

# MERRA-2
AER = ["BCSMASS", "OCSMASS", "SO4SMASS", "DUSMASS", "SSSMASS", "DUSMASS25", "SSSMASS25", "BCCMASS", "OCCMASS",
       "SO4CMASS", "DUCMASS", "SSCMASS", "SO2CMASS", "TOTEXTTAU", "BCEXTTAU", "OCEXTTAU", "SUEXTTAU", "DUEXTTAU",
       "SSEXTTAU"]
acc = {}
monthly_aod = []
for m in range(1, 13):
    with netCDF4.Dataset("%s/obs/merra2/MERRA2_400.tavgM_2d_aer_Nx.2022%02d.nc4" % (root, m)) as nc:
        glat, glon = np.array(nc["lat"][:]), np.array(nc["lon"][:])
        for v in AER:
            f = np.array(nc[v][0], float)
            acc[v] = acc.get(v, 0.0) + wm[m - 1] * f
            if v == "TOTEXTTAU":
                monthly_aod.append(to_mesh(glat, glon, f))
for v in AER:
    out["merra2_" + v] = to_mesh(glat, glon, acc[v]).astype(np.float32)
    out["merra2_gmean_" + v] = gmean(glat, acc[v])
out["merra2_aod_monthly"] = np.array(monthly_aod, np.float32)
A = 4 * np.pi * R ** 2
bud = {}
SP = {"BC": ("BC", 2, ["BCEM001", "BCEM002"]), "OC": ("OC", 2, ["OCEM001", "OCEM002"]),
      "DU": ("DU", 5, ["DUEM%03d" % i for i in range(1, 6)]), "SS": ("SS", 5, ["SSEM%03d" % i for i in range(1, 6)]),
      "SO4": ("SU", 4, ["SUEM003"])}
for m in range(1, 13):
    with netCDF4.Dataset("%s/obs/merra2/MERRA2_400.tavgM_2d_adg_Nx.2022%02d.nc4" % (root, m)) as nc:
        glat = np.array(nc["lat"][:])
        for name, (p, nb, em) in SP.items():
            bins = [3] if name == "SO4" else range(1, nb + 1)
            e = sum(gmean(glat, np.array(nc[v][0], float)) for v in em)
            d = sum(gmean(glat, np.array(nc["%sDP%03d" % (p, b)][0], float)) for b in bins)
            if name in ("DU", "SS"):
                d += sum(gmean(glat, np.array(nc["%sSD%03d" % (p, b)][0], float)) for b in bins)
            w = sum(gmean(glat, np.array(nc["%sWT%03d" % (p, b)][0], float))
                    + gmean(glat, np.array(nc["%sSV%03d" % (p, b)][0], float)) for b in bins)
            x = bud.setdefault(name, np.zeros(5))
            x[:3] += wm[m - 1] * np.array([e, d, w]) * A * 86400 * 365 / 1e9
        x = bud["SO4"]
        x[3] += wm[m - 1] * gmean(glat, np.array(nc["SUPSO4AQ"][0], float)) * A * 86400 * 365 / 1e9
        x[4] += wm[m - 1] * gmean(glat, np.array(nc["SUPSO4G"][0], float)) * A * 86400 * 365 / 1e9
for k, col in (("BC", "BCCMASS"), ("OC", "OCCMASS"), ("DU", "DUCMASS"), ("SS", "SSCMASS"), ("SO4", "SO4CMASS")):
    b = out["merra2_gmean_" + col] * A / 1e9
    print("MERRA-2 %-4s burden %8.4f Tg, emission %9.2f, dry %9.2f, wet %9.2f Tg/yr, lifetime %6.2f d%s" % (
        k, b, bud[k][0], bud[k][1], bud[k][2], 365 * b / (bud[k][1] + bud[k][2]),
        ", SO4 from aqueous %.2f, gas %.2f Tg/yr" % (bud[k][3], bud[k][4]) if k == "SO4" else ""))
    out["merra2_budget_" + k] = np.append(bud[k], b)
print("MERRA-2 global mean AOD 550 nm %.4f" % out["merra2_gmean_TOTEXTTAU"])

# CAM-chem (months 2021-09 to 2022-12: 2022 is records 4 to 15)
CAM = ["BURDENBCdn", "BURDENDUSTdn", "BURDENPOMdn", "BURDENSEASALTdn", "BURDENSO4dn", "BURDENSOAdn", "AODVIS"]
for v in CAM:
    with netCDF4.Dataset("%s/camchem/%s.2021-09_2022-12.nc" % (root, v)) as nc:
        glat, glon = np.array(nc["lat"][:]), np.array(nc["lon"][:])
        f = np.array(nc[v][4:16], float)
        if v == "AODVIS":
            f = np.where(np.abs(f) > 1e30, np.nan, f)
            a = np.nansum(f * wm[:, None, None], axis=0) / np.maximum(
                np.sum(np.isfinite(f) * wm[:, None, None], axis=0), 1e-30)
        else:
            a = (f * wm[:, None, None]).sum(axis=0)
        if v == "BURDENSO4dn":
            a = a * 96.06 / 115.11        # carried as ammonium bisulfate
        out["camchem_" + v] = to_mesh(glat, glon, a).astype(np.float32)
        out["camchem_gmean_" + v] = gmean(glat, np.nan_to_num(a))
        print("CAM-chem %-16s global mean %.5g%s" % (v, out["camchem_gmean_" + v],
              "" if v == "AODVIS" else " kg m-2, burden %.4f Tg" % (out["camchem_gmean_" + v] * A / 1e9)))
np.savez_compressed(out_file, **out)
print("wrote", out_file)
