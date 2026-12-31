#!/usr/bin/env python
"""Merge the per-task time-mean aerosol files of a run into one small file for maps.

  python pmc_merge_diag.py RUN_DIR[,RUN_DIR2,...] MESH_FILE OUT_FILE [FIRST_STEP [LAST_STEP]]

Reads RUN_DIR/pmc_diag/diag_s<step>_r<task>.nc (written with PMC_DIAG_INTERVAL), averages the
files with FIRST_STEP <= step <= LAST_STEP weighted by their number of samples, and writes for
every cell of the mesh: the fields of the lowest layer ("sfc") and their mean over the layers
whose centre is below 1 km above the ground ("bl", weighted by layer thickness), the column
integral ("col", per m^2: the field times the layer thickness, summed), plus latitude,
longitude and the land mask from MESH_FILE. Also "col5", the column above 5 km above sea level,
and, if the files have it (v32 on), "dep": the deposition fluxes of the diagnostic files
(particles by species group: dry, grid-scale and convective wet; SO2, HNO3, NH3: dry and wet),
averaged over the merged periods weighted by their number of steps.
"""
import glob
import re
import sys

import netCDF4
import numpy as np

run_dir, mesh_file, out_file = sys.argv[1:4]
first = int(sys.argv[4]) if len(sys.argv) > 4 else 0
last = int(sys.argv[5]) if len(sys.argv) > 5 else 10**9

with netCDF4.Dataset(mesh_file) as nc:
    lat = np.array(nc.variables["latCell"][:])
    lon = np.array(nc.variables["lonCell"][:])
    land = np.squeeze(np.array(nc.variables["landmask"][:])) if "landmask" in nc.variables else np.zeros(lat.size)
    zgrid = np.array(nc.variables["zgrid"][:])          # (nCells, nVertLevelsP1)
    area = np.array(nc.variables["areaCell"][:])
n_cell = lat.size
dz = np.diff(zgrid, axis=1)                             # (nCells, nlev)
zmid_agl = 0.5 * (zgrid[:, 1:] + zgrid[:, :-1]) - zgrid[:, :1]
w_bl = np.where(zmid_agl < 1000.0, dz, 0.0)
w_bl /= w_bl.sum(axis=1, keepdims=True)
# layers whose centre is more than 5 km above sea level, for the column above 5 km (col5)
w_hi = np.where(0.5 * (zgrid[:, 1:] + zgrid[:, :-1]) > 5000.0, dz, 0.0)

names = None
sfc = bl = None
dep = dep_names = None
dep_t = 0
n_tot = 0
steps = []
# RUN_DIR may be several run directories separated by commas (segments of a restart chain)
for one_dir in run_dir.split(","):
  files = sorted(glob.glob(one_dir + "/pmc_diag/diag_s*_r*.nc"))
  dir_steps = sorted({int(re.search(r"diag_s(\d+)_r", f).group(1)) for f in files})
  dir_steps = [s for s in dir_steps if first <= s <= last]
  steps += ["%s:%d" % (one_dir.rstrip("/").split("/")[-1], s) for s in dir_steps]
  for step in dir_steps:
    for f in glob.glob(one_dir + "/pmc_diag/diag_s%08d_r*.nc" % step):
      with netCDF4.Dataset(f) as nc:
        if names is None:
            names = nc.getncattr("variables").split(",")
            sfc = np.zeros((len(names), n_cell))
            bl = np.zeros((len(names), n_cell))
            col = np.zeros((len(names), n_cell))
            col5 = np.zeros((len(names), n_cell))
        n = int(nc.samples)
        ids = np.array(nc.variables["cell_id"][:]) - 1
        mean = np.array(nc.variables["mean"][:])    # (cell, level, variable)
        sfc[:, ids] += n * mean[:, 0, :].T
        bl[:, ids] += n * np.einsum("clv,cl->vc", mean, w_bl[ids])
        col[:, ids] += n * np.einsum("clv,cl->vc", mean, dz[ids])
        col5[:, ids] += n * np.einsum("clv,cl->vc", mean, w_hi[ids])
        if "dep" in nc.variables:
            if dep is None:
                dep_names = nc.variables["dep"].getncattr("variables").split(",")
                dep = np.zeros((len(dep_names), n_cell))
            k = int(nc.variables["dep"].getncattr("steps"))
            dep[:, ids] += k * np.array(nc.variables["dep"][:]).T
    n_tot += n
    if dep is not None:
        dep_t += k
sfc /= n_tot
bl /= n_tot
col /= n_tot
col5 /= n_tot
if dep is not None:
    dep /= dep_t

with netCDF4.Dataset(out_file, "w") as nc:
    nc.createDimension("nCells", n_cell)
    nc.createDimension("variable", len(names))
    nc.variables_list = ",".join(names)
    nc.steps = ",".join(str(s) for s in steps)
    nc.samples = n_tot
    for name, vals in (("lat", lat), ("lon", lon), ("landmask", land), ("area", area)):
        nc.createVariable(name, "f4", ("nCells",))[:] = vals
    nc.createVariable("sfc", "f4", ("variable", "nCells"), zlib=True)[:] = sfc
    nc.createVariable("bl", "f4", ("variable", "nCells"), zlib=True)[:] = bl
    nc.createVariable("col", "f4", ("variable", "nCells"), zlib=True)[:] = col
    nc.createVariable("col5", "f4", ("variable", "nCells"), zlib=True)[:] = col5
    if dep is not None:
        nc.createDimension("dep_variable", len(dep_names))
        nc.dep_variables_list = ",".join(dep_names)
        v = nc.createVariable("dep", "f4", ("dep_variable", "nCells"), zlib=True)
        v.units = "particles kg m-2 s-1, gases mol m-2 s-1"
        v[:] = dep
print("merged steps", steps, "samples", n_tot, "->", out_file)
