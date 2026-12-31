#!/usr/bin/env python3
"""Monthly means of the aerosol fields and of the deposition fluxes on the model mesh, for the data archive.

  python archive_monthly.py RUNS_DIR PREFIX MESH_FILE MONTH OUT.nc     MONTH 0..14 = October 2021 to December 2022

Mean of the daily means in RUNS_DIR/PREFIX_NN/pmc_diag of the three segments of the month. The fields are
rounded to 13 bits of the mantissa (relative error below 0.01 %).
"""
import os
import sys
from multiprocessing import Pool

import netCDF4
import numpy as np

from archive_snapshot import rounded

runs, prefix, mesh, month, out = sys.argv[1:6]
month = int(month)
G = {"bc": "black carbon", "dust": "mineral dust", "seasalt": "sea salt", "pom": "primary organic matter", "soa": "secondary organic aerosol",
     "sia": "secondary inorganic aerosol (sulfate, nitrate, ammonium, methanesulfonate)", "so4": "sulfate", "no3": "nitrate", "nh4": "ammonium", "water": "aerosol water", "msa": "methanesulfonate"}
R = ["other and ocean", "North America", "Europe", "Russia and northern Asia", "East Asia", "South Asia", "Southeast Asia and Oceania",
     "Middle East and central Asia", "Africa", "Central and South America", "the Arctic"]


def meaning(v):
    ss = {"0p1": "0.1 %", "0p3": "0.3 %", "1p0": "1.0 %"}
    h, _, t = v.partition("_")
    if v == "num": return "m-3", "number of particles"
    if v == "num_sub": return "m-3", "number of particles with a dry diameter below 1 um"
    if h == "ccn": return "m-3", "number of particles that activate at a supersaturation of " + ss[t]
    if h == "ccnk": return "m-3", "as ccn_%s, with an approximate formula and the hygroscopicity of each particle" % t
    if h == "ccni": return "m-3", "as ccnk_%s, with the mean hygroscopicity of the grid cell for all particles" % t
    if h == "m": return "kg m-3", "mass of " + G[t]
    if h == "msub": return "kg m-3", "mass of %s in particles with a dry diameter below 1 um" % G[t]
    if h == "mh":
        return "kg m-3", "submicron dry mass times the mixing entropy of each particle, for " + {
            "a": "six species groups", "o": "black carbon and all other species", "h": "non-hygroscopic and hygroscopic species"}[t]
    if h == "mbc" and t[0] == "r": return "kg m-3", "mass of black carbon emitted in region %s (%s)" % (t[1:], R[int(t[1:])])
    if h == "mbc": return "kg m-3", "mass of black carbon in particles that activate at a supersaturation of " + ss[t[3:]]
    if v == "mage_bc": return "kg m-3 day", "mass of black carbon times the time since emission"
    if h == "mage": return "kg m-3 day", "mass of black carbon in particles that activate at a supersaturation of %s, times the time since emission" % ss[t[6:]]
    gas = {"so2": "SO2", "hno3": "HNO3", "nh3": "NH3"}
    if h in ("gdry", "gwet"): return "mol m-2 s-1", "%s deposition of %s gas" % (h[1:], gas[t])
    return "kg m-2 s-1", {"dry": "dry deposition", "wet": "wet deposition by grid-scale precipitation", "cwet": "wet deposition by convection"}[h] + " of " + G[t]


def day(files):
    """Daily mean fields of all columns from the 512 files of a day."""
    total = None
    seen = np.zeros(40962, int)
    for f in files:
        with netCDF4.Dataset(f) as nc:
            nc.set_auto_mask(False)
            c = nc["cell_id"][:] - 1
            if total is None:
                names, dnames = nc.getncattr("variables").split(","), nc["dep"].getncattr("variables").split(",")
                total, dep = np.zeros((40962, 55, len(names)), np.float32), np.zeros((40962, len(dnames)), np.float32)
                height = np.zeros((40962, 55), np.float32)
            assert nc.samples == 24 and nc.steps_averaged == 120
            total[c], dep[c], height[c] = nc["mean"][:], nc["dep"][:], nc["height"][:]
            seen[c] += 1
    assert (seen == 1).all()
    return names, dnames, total, dep, height


lists = []
for seg in range(3 * month + 1, 3 * month + 4):
    d0 = "%s/%s_%02d/pmc_diag" % (runs, prefix, seg)
    byday = {}
    for f in sorted(os.listdir(d0)):
        if f.startswith("diag_s"):
            byday.setdefault(f[6:14], []).append(d0 + "/" + f)
    lists += [byday[s] for s in sorted(byday)]
assert all(len(x) == 512 for x in lists)
days = len(lists)
total = dep = 0.0
with Pool(int(os.environ.get("NPROC", 6))) as pool:
    for names, dnames, t, q, height in pool.imap(day, lists):
        total = total + t.astype(np.float64)
        dep = dep + q.astype(np.float64)
y, m = 2021 + (9 + month) // 12, (9 + month) % 12 + 1
assert days == (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)[m - 1], days
with netCDF4.Dataset(mesh) as nc:
    lat, lon, area, zg = (np.squeeze(np.array(nc[k][:])) for k in ("latCell", "lonCell", "areaCell", "zgrid"))
    land = np.squeeze(np.array(nc["landmask"][:]))
with netCDF4.Dataset(out, "w", format="NETCDF4") as d:
    d.createDimension("cell", 40962), d.createDimension("level", 55)
    d.title = "MPAS-PartMC simulation of 2022: monthly means of %d-%02d" % (y, m)
    d.comment = "The aerosol fields are means of hourly samples. The deposition fluxes are means over all time steps."
    if month < 3:
        d.note = "This month belongs to the spin-up."

    def var(name, dims, x, units, text):
        v = d.createVariable(name, x.dtype, dims, zlib=True, complevel=5, shuffle=True)
        v.units, v.long_name = units, text
        v[:] = x

    var("lat", ("cell",), np.degrees(lat).astype(np.float32), "degrees_north", "latitude of the column center")
    var("lon", ("cell",), np.degrees(lon).astype(np.float32), "degrees_east", "longitude of the column center")
    var("area", ("cell",), area.astype(np.float32), "m2", "area of the column")
    var("land", ("cell",), (land > 0.5).astype(np.int8), "1", "1 for land, 0 for ocean")
    var("height", ("cell", "level"), height, "m", "height of the center of the grid cell above sea level")
    var("thickness", ("cell", "level"), np.diff(zg, axis=1).astype(np.float32), "m", "thickness of the grid cell")
    for i, v in enumerate(names):
        u, t = meaning(v)
        var(v, ("cell", "level"), rounded(total[:, :, i] / days, 13), u, t)
    for i, v in enumerate(dnames):
        u, t = meaning(v)
        var("dep_" + v, ("cell",), rounded(dep[:, i] / days, 13), u, t)
vol = area[:, None] * np.diff(zg, axis=1)
print(out, days, "days", " ".join("%s %.4f" % (v, 1e-9 * (total[:, :, i] / days * vol).sum()) for i, v in enumerate(names) if v.startswith("m_")), "Tg")
