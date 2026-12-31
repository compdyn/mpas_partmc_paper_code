#!/usr/bin/env python3
"""Fields of the year run for the comparison with observations (AERONET, aircraft profiles).

  python y2_eval_extract.py RUNS_DIR PREFIX MESH_FILE DRE_DIR OUT.npz      (NPROC from the environment)

Writes
  aod[segment, cell, 3]       AOD, absorption AOD and fine AOD at 550 nm of the snapshot at the end of
                              each segment 10..45 (the year 2022), from the dre output DRE_DIR/PREFIX_NN.txt
  aod_date[segment]           date of the snapshot (the segment's last restart file)
  prof[month, variable, level, lat, lon]   monthly means of 2022 on a 5-degree grid, weighted by cell
                              volume, of the daily means in RUNS_DIR/PREFIX_NN/pmc_diag (kg m-3, or
                              kg m-3 times seconds for mage_bc)
  rho[month, level, lat, lon] dry air density (kg m-3), mean of the restart files of the month's segments
  zmid[level, lat, lon], vol[level, lat, lon]   mean height above sea level (m) and volume (m3)
"""
import glob
import os
import sys
from multiprocessing import Pool

import netCDF4
import numpy as np

runs_dir, prefix, mesh_file, dre_dir, out_file = sys.argv[1:6]
NPROC = int(os.environ.get("NPROC", "32"))
VARS = ["m_bc", "mage_bc", "m_so4", "m_pom", "m_dust"]
NLAT, NLON = 36, 72

with netCDF4.Dataset(mesh_file) as nc:
    lat = np.degrees(np.array(nc["latCell"][:]))
    lon = np.degrees(np.array(nc["lonCell"][:]))
    lon = np.where(lon > 180, lon - 360, lon)
    area = np.array(nc["areaCell"][:])
    zgrid = np.array(nc["zgrid"][:])
n_cell = lat.size
dz = np.diff(zgrid, axis=1)
nlev = dz.shape[1]
vol = area[:, None] * dz
zmid = 0.5 * (zgrid[:, 1:] + zgrid[:, :-1])
ibox = (np.clip(((lat + 90) / 5).astype(int), 0, NLAT - 1) * NLON
        + np.clip(((lon + 180) / 5).astype(int), 0, NLON - 1))


def to_grid(x):
    """Sum of x[cell, level] over the cells of each 5-degree box: [level, lat, lon]."""
    g = np.zeros((nlev, NLAT * NLON))
    for k in range(nlev):
        g[k] = np.bincount(ibox, weights=x[:, k], minlength=NLAT * NLON)
    return g.reshape(nlev, NLAT, NLON)


gvol = to_grid(vol)


def one(task):
    seg, step = task
    files = glob.glob("%s/%s_%02d/pmc_diag/diag_s%08d_r*.nc" % (runs_dir, prefix, seg, step))
    full = np.zeros((n_cell, nlev, len(VARS)), np.float32)
    seen = 0
    for f in files:
        with netCDF4.Dataset(f) as nc:
            ids = np.array(nc["cell_id"][:]) - 1
            names = nc.getncattr("variables").split(",")
            mean = np.array(nc["mean"][:])
            full[ids] = mean[:, :, [names.index(v) for v in VARS]]
            seen += ids.size
    if seen != n_cell:
        return seg, step, None
    return seg, step, np.array([to_grid(full[:, :, v] * vol) for v in range(len(VARS))])


def rho_of(seg):
    f = sorted(f for f in glob.glob("%s/%s_%02d/restart.*.nc" % (runs_dir, prefix, seg)) if not os.path.islink(f)
               or os.path.exists(f))[-1]
    with netCDF4.Dataset(f) as nc:
        if "rho" in nc.variables:
            r = np.array(nc["rho"][0])
        else:
            r = np.array(nc["rho_zz"][0]) * np.array(nc["zz"][:])
    return os.path.basename(f)[8:18], to_grid(r * vol)


prof = np.zeros((12, len(VARS), nlev, NLAT, NLON))
rho = np.zeros((12, nlev, NLAT, NLON))
ndays = np.zeros(12)
nrho = np.zeros(12)
dates = []
with Pool(NPROC) as pool:
    for seg in range(10, 46):
        m = (seg - 10) // 3
        d = "%s/%s_%02d/pmc_diag" % (runs_dir, prefix, seg)
        steps = sorted({int(os.path.basename(f)[6:14]) for f in glob.glob(d + "/diag_s*_r00000.nc")})
        n = 0
        for _, step, g in pool.imap_unordered(one, [(seg, s) for s in steps], chunksize=1):
            if g is None:
                print("segment", seg, "step", step, "incomplete, skipped", flush=True)
                continue
            prof[m] += g
            n += 1
        ndays[m] += n
        date, g = rho_of(seg)
        dates.append(date)
        rho[m] += g
        nrho[m] += 1
        print("segment", seg, "days", n, "restart", date, flush=True)
safe = np.maximum(gvol, 1.0)
prof /= ndays[:, None, None, None, None] * safe
rho /= nrho[:, None, None, None] * safe

aod = np.zeros((36, n_cell, 3), np.float32)
for i, seg in enumerate(range(10, 46)):
    d = np.loadtxt("%s/%s_%02d.txt" % (dre_dir, prefix, seg))
    aod[i, d[:, 0].astype(int) - 1] = d[:, 3:6]
    print("aod segment", seg, "area mean %.4f" % ((d[:, 3] * d[:, 2]).sum() / d[:, 2].sum()), flush=True)

np.savez_compressed(out_file, aod=aod, aod_date=np.array(dates), prof=prof.astype(np.float32), rho=rho.astype(np.float32),
                    zmid=(to_grid(zmid * vol) / safe).astype(np.float32), vol=gvol.astype(np.float32),
                    vars=np.array(VARS), ndays=ndays, lat=lat.astype(np.float32), lon=lon.astype(np.float32))
print("days per month", ndays)
k = 0
print("global mean BC by month in the lowest level (ng m-3):",
      np.round((prof[:, 0, k] * gvol[k]).sum((1, 2)) / gvol[k].sum() * 1e12, 2))
print("global mean air density, lowest level and level 40:", (rho[:, 0] * gvol[0]).sum() / gvol[0].sum() / 12,
      (rho[:, 39] * gvol[39]).sum() / gvol[39].sum() / 12)
