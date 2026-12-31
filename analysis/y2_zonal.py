#!/usr/bin/env python3
"""Monthly zonal means and deposition maps of the year run, for the paper's figures.

  python y2_zonal.py RUNS_DIR PREFIX MESH_FILE OUT.npz        (NPROC from the environment)

Reads RUNS_DIR/PREFIX_NN/pmc_diag/diag_s<step>_r<task>.nc for NN = 01..45 (daily means of the
3-D aerosol fields and of the deposition fluxes, one file per task). Segment NN covers the
days 1-10, 11-20 or 21-end of a month, starting in October 2021, and a file with segment step
s holds the mean over the day that ends at step s (120 steps per day).

Writes, for each of the 15 months:
  zon[month, variable, level, lat]   mean concentration over the cells of each 2-degree
                                     latitude band on each model level, weighted by cell volume
  zvol[level, lat], zhgt[level, lat] volume of the band on the level and its mean height
  dep[month, dep_variable, cell]     deposition fluxes on the mesh
  band[month, variable, layer, region]  volume-weighted means in regions (REGIONS) and layer
                                     groups (LAYERS)
"""
import glob
import os
import sys
from multiprocessing import Pool

import netCDF4
import numpy as np

runs_dir, prefix, mesh_file, out_file = sys.argv[1:5]
NPROC = int(os.environ.get("NPROC", "32"))
NLAT = 90
LAYERS = [(1, 3), (4, 15), (16, 30), (31, 55)]
# name, lat0, lat1, lon0, lon1, surface (0 any, 1 land, 2 ocean)
REGIONS = [("global", -90, 90, -180, 180, 0), ("land", -90, 90, -180, 180, 1),
           ("ocean", -90, 90, -180, 180, 2), ("Arctic", 66, 90, -180, 180, 0),
           ("40-66N", 40, 66, -180, 180, 0), ("0-40N", 0, 40, -180, 180, 0),
           ("0-40S", -40, 0, -180, 180, 0), ("40-90S", -90, -40, -180, 180, 0),
           ("East Asia", 20, 45, 100, 125, 1), ("South Asia", 8, 32, 68, 92, 1),
           ("Europe", 36, 60, -10, 30, 1), ("eastern North America", 28, 50, -95, -70, 1),
           ("central Africa", -15, 10, 10, 35, 1), ("Amazon", -20, 0, -70, -45, 1),
           ("Sahara", 15, 30, -10, 30, 1), ("North Atlantic", 30, 55, -50, -15, 2),
           ("Southern Ocean", -65, -45, -180, 180, 2), ("tropical Pacific", -15, 15, -170, -110, 2)]

with netCDF4.Dataset(mesh_file) as nc:
    lat = np.degrees(np.array(nc["latCell"][:]))
    lon = np.degrees(np.array(nc["lonCell"][:]))
    lon = np.where(lon > 180, lon - 360, lon)
    area = np.array(nc["areaCell"][:])
    zgrid = np.array(nc["zgrid"][:])
    land = np.squeeze(np.array(nc["landmask"][:])) > 0.5
n_cell = lat.size
dz = np.diff(zgrid, axis=1)
nlev = dz.shape[1]
vol = area[:, None] * dz
zmid = 0.5 * (zgrid[:, 1:] + zgrid[:, :-1])
ilat = np.clip(((lat + 90.0) / 180.0 * NLAT).astype(int), 0, NLAT - 1)
regmask = np.zeros((len(REGIONS), n_cell), bool)
for i, (_, a0, a1, o0, o1, sf) in enumerate(REGIONS):
    m = (lat >= a0) & (lat < a1 + 1e-9) & (lon >= o0) & (lon <= o1)
    if sf == 1:
        m &= land
    if sf == 2:
        m &= ~land
    regmask[i] = m


def month_of(seg):
    return (seg - 1) // 3


def one(task):
    seg, step = task
    d = "%s/%s_%02d/pmc_diag" % (runs_dir, prefix, seg)
    files = glob.glob("%s/diag_s%08d_r*.nc" % (d, step))
    full = None
    dep = None
    for f in files:
        with netCDF4.Dataset(f) as nc:
            ids = np.array(nc["cell_id"][:]) - 1
            mean = np.array(nc["mean"][:])          # cell, level, variable
            dp = np.array(nc["dep"][:])             # cell, dep_variable
            if full is None:
                names = nc.getncattr("variables").split(",")
                dnames = nc["dep"].getncattr("variables").split(",")
                full = np.zeros((n_cell, nlev, len(names)), np.float32)
                dep = np.zeros((n_cell, len(dnames)), np.float32)
            full[ids] = mean
            dep[ids] = dp
    if full is None:
        return None
    nv = full.shape[2]
    zon = np.zeros((nv, nlev, NLAT))
    fv = full * vol[:, :, None]
    for v in range(nv):
        for k in range(nlev):
            zon[v, k] = np.bincount(ilat, weights=fv[:, k, v], minlength=NLAT)
    band = np.zeros((nv, len(LAYERS), len(REGIONS)))
    for j, (k0, k1) in enumerate(LAYERS):
        s = fv[:, k0 - 1:k1, :].sum(axis=1)       # cell, variable
        band[:, j, :] = (regmask.astype(float) @ s).T
    return seg, step, names, dnames, zon, band, dep


zon = band = dep = None
ndays = np.zeros(15)
names = dnames = None
part_dir = out_file + ".parts"
os.makedirs(part_dir, exist_ok=True)
missing = 0
with Pool(NPROC) as pool:
    for seg in range(1, 46):
        pf = "%s/seg_%02d.npz" % (part_dir, seg)
        if not os.path.exists(pf):          # finished segments are kept, so a second job resumes
            d = "%s/%s_%02d/pmc_diag" % (runs_dir, prefix, seg)
            steps = sorted({int(os.path.basename(f)[6:14]) for f in glob.glob(d + "/diag_s*_r00000.nc")})
            z = b = dp = None
            n = 0
            for r in pool.imap_unordered(one, [(seg, s) for s in steps], chunksize=1):
                if r is None:
                    continue
                if z is None:
                    names, dnames, z, b, dp = r[2], r[3], r[4].copy(), r[5].copy(), r[6].T.copy()
                else:
                    z += r[4]
                    b += r[5]
                    dp += r[6].T
                n += 1
            if n == 0:
                print("segment", seg, "no files", flush=True)
                missing += 1
                continue
            np.savez(pf + ".tmp.npz", z=z, b=b, dp=dp, n=n, names=np.array(names), dnames=np.array(dnames))
            os.replace(pf + ".tmp.npz", pf)
            print("segment", seg, "days", n, flush=True)
        q = np.load(pf)
        if zon is None:
            zon = np.zeros((15,) + q["z"].shape)
            band = np.zeros((15,) + q["b"].shape)
            dep = np.zeros((15,) + q["dp"].shape)
            names, dnames = [str(x) for x in q["names"]], [str(x) for x in q["dnames"]]
        m = month_of(seg)
        zon[m] += q["z"]
        band[m] += q["b"]
        dep[m] += q["dp"]
        ndays[m] += int(q["n"])
if missing:
    sys.exit("segments without files: %d" % missing)
print("days per month", ndays)

zvol = np.zeros((nlev, NLAT))
zhgt = np.zeros((nlev, NLAT))
for k in range(nlev):
    zvol[k] = np.bincount(ilat, weights=vol[:, k], minlength=NLAT)
    zhgt[k] = np.bincount(ilat, weights=vol[:, k] * zmid[:, k], minlength=NLAT) / np.maximum(zvol[k], 1e-30)
bvol = np.zeros((len(LAYERS), len(REGIONS)))
for j, (k0, k1) in enumerate(LAYERS):
    bvol[j] = regmask.astype(float) @ vol[:, k0 - 1:k1].sum(axis=1)
nd = np.maximum(ndays, 1)
zon = zon / nd[:, None, None, None] / np.maximum(zvol, 1e-30)
band = band / nd[:, None, None, None] / bvol
dep = dep / nd[:, None, None]
np.savez_compressed(out_file, zon=zon.astype(np.float32), band=band, dep=dep.astype(np.float32),
                    zvol=zvol, zhgt=zhgt, bvol=bvol, ndays=ndays, names=np.array(names),
                    dep_names=np.array(dnames), regions=np.array([r[0] for r in REGIONS]),
                    layers=np.array(LAYERS), lat_edges=np.linspace(-90, 90, NLAT + 1))
print("wrote", out_file)
