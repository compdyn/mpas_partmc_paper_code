#!/usr/bin/env python
"""Emission and surface input file for MPAS-PartMC (Feb-Mar 2022), on the cells of an MPAS mesh.

  python make_emis2.py RAW_DIR EDGAR_TOTALS_DIR STATIC_FILE OUT_FILE

RAW_DIR is filled by inputs/get_emis2_inputs.sh; EDGAR_TOTALS_DIR holds the EDGAR v8.1 TOTALS
files used by make_emis.py; STATIC_FILE is the MPAS static file (latCell, lonCell, areaCell,
landmask). Gridded fluxes are put on the mesh as in make_emis.py: every source grid box is given to
the mesh cell whose centre is nearest to the box centre, which keeps the global totals.

Output (dimension nCells, mesh order, double):
  bc, oc, gas_*        exactly what make_emis.py writes (EDGAR TOTALS, annual 2022), which this
                       script runs first, so older runs can use this file unchanged
  bc_<g>, oc_<g>       EDGAR v8.1 2022 BC and OC by source group (kg m-2 s-1; oc is organic matter
                       = 1.4 x organic carbon), groups in GROUPS below; aviation (TNR_Aviation_CDS,
                       CRS, LTO) is in the TOTALS but in no group
  bc_bb_MM, oc_bb_MM   QFED v2.6r1 biomass burning, monthly mean of the daily files, MM in
                       EMIS_MONTHS (default 02 03)
                       (kg m-2 s-1; oc = 1.4 x QFED organic carbon)
  gas_bb_<X>_MM        QFED SO2, CO, NH3, NO (mol m-2 s-1)
  dms_MM               DMS-Rev3 seawater DMS climatology (Hulswar et al. 2022), nmol/L, 0 on land
  dust_src             dust source fraction = f(barren) + 0.25 f(open shrublands), clipped to
                       [0, 1], 0 where f(snow and ice) > 0.5; f from MODIS 30" land use
  isop_ef, mterp_ef    isoprene and monoterpene emission factors at standard conditions (30 C,
                       PAR 1000 umol m-2 s-1), mol m-2 s-1, from the land-use fractions and EF_TABLE
"""
import glob
import os
import subprocess
import sys

import netCDF4
import numpy as np
from scipy.spatial import cKDTree

raw, edgar_tot_dir, mesh_file, out_file = sys.argv[1:5]
R = 6371229.0
YEAR_S = 3.15576e7
# months of 2022 for the monthly fields (environment EMIS_MONTHS, default "02 03" as in the
# first runs; "01 02 ... 12" for a whole year)
MONTH_DAYS = {mm: [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][int(mm) - 1]
              for mm in os.environ.get("EMIS_MONTHS", "02 03").split()}

# Source groups of EDGAR v8.1 sectors
GROUPS = {
    "tro": ["TRO", "TNR_Other"],
    "ind": ["ENE", "IND", "REF_TRF", "CHE", "IRO", "NFE", "NMM", "FOO_PAP"],
    "flr": ["PRO_FFF"],
    "rco": ["RCO"],
    "shp": ["TNR_Ship"],
    "awb": ["AWB", "SWD_INC"],
}
AVIATION = ["TNR_Aviation_CDS", "TNR_Aviation_CRS", "TNR_Aviation_LTO"]

# Biogenic emission factors at standard conditions, mg m-2 h-1 (isoprene, monoterpenes), for the
# 21 MODIFIED_IGBP_MODIS_NOAH categories. MEGAN2.1-like magnitudes (Guenther et al. 2012, PFT
# emission factors weighted by typical PFT composition of each class), rounded.
EF_TABLE = {  # category: (name, isoprene, monoterpenes)
    1: ("Evergreen Needleleaf Forest", 1.0, 2.0),
    2: ("Evergreen Broadleaf Forest", 10.0, 1.0),
    3: ("Deciduous Needleleaf Forest", 0.5, 1.5),
    4: ("Deciduous Broadleaf Forest", 7.0, 0.6),
    5: ("Mixed Forests", 4.0, 1.5),
    6: ("Closed Shrublands", 4.0, 0.6),
    7: ("Open Shrublands", 1.5, 0.3),
    8: ("Woody Savannas", 4.0, 0.7),
    9: ("Savannas", 2.0, 0.4),
    10: ("Grasslands", 0.3, 0.1),
    11: ("Permanent Wetlands", 1.0, 0.2),
    12: ("Croplands", 0.1, 0.1),
    13: ("Urban and Built-Up", 0.0, 0.0),
    14: ("Cropland/Natural Vegetation Mosaic", 1.5, 0.3),
    15: ("Snow and Ice", 0.0, 0.0),
    16: ("Barren or Sparsely Vegetated", 0.0, 0.0),
    17: ("Water", 0.0, 0.0),
    18: ("Wooded Tundra", 1.0, 0.5),
    19: ("Mixed Tundra", 0.3, 0.1),
    20: ("Barren Tundra", 0.0, 0.0),
    21: ("Lakes", 0.0, 0.0),
}
# The table is scaled by one factor per species so that the global annual total is the target
# when the standard-condition flux is multiplied by a global annual-mean activity factor
# ACTIVITY (temperature, light, leaf area and canopy together; MEGAN-like models give ~0.2-0.3).
ACTIVITY = 0.25
TARGET_TG = {"isop": 500.0, "mterp": 150.0}
MW = {"isop": 68.12e-3, "mterp": 136.23e-3, "SO2": 64.066e-3, "CO": 28.010e-3,
      "NH3": 17.031e-3, "NO": 30.006e-3}

# ---------------------------------------------------------------- 1. make_emis.py (TOTALS)
here = os.path.dirname(os.path.abspath(__file__))
subprocess.run([sys.executable, os.path.join(here, "make_emis.py"), edgar_tot_dir, mesh_file,
                out_file, "2022"], check=True)

with netCDF4.Dataset(mesh_file) as nc:
    lat_c = np.array(nc.variables["latCell"][:])
    lon_c = np.array(nc.variables["lonCell"][:])
    area_c = np.array(nc.variables["areaCell"][:])
    landmask = np.array(nc.variables["landmask"][:])
    r_mesh = getattr(nc, "sphere_radius", R)
area_c = area_c * (R / r_mesh) ** 2 if r_mesh != R else area_c
n_cells = lat_c.size


def xyz(lat, lon):
    return np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))


tree = cKDTree(xyz(lat_c, lon_c))
_cache = {}


def boxes(lat_deg, lon_deg):
    """Nearest cell and area (m2) of every box of a regular lat-lon grid of box centres."""
    key = (lat_deg.size, lon_deg.size, float(lat_deg[0]), float(lon_deg[0]))
    if key not in _cache:
        la, lo = np.meshgrid(np.radians(lat_deg), np.radians(lon_deg), indexing="ij")
        _, cell = tree.query(xyz(la.ravel(), lo.ravel()))
        dlat = np.radians(abs(lat_deg[1] - lat_deg[0]))
        dlon = np.radians(abs(lon_deg[1] - lon_deg[0]))
        _cache[key] = (cell, (R**2 * np.cos(la) * dlat * dlon).ravel())
    return _cache[key]


def to_mesh(lat_deg, lon_deg, flux):
    """Flux per unit area on the grid -> flux per unit area on the mesh (totals kept)."""
    cell, area = boxes(lat_deg, lon_deg)
    rate = np.bincount(cell, weights=flux.ravel() * area, minlength=n_cells)
    return rate / area_c, (flux.ravel() * area).sum()


def total(flux_mesh):  # per second
    return (flux_mesh * area_c).sum()


out = {}
attrs = {}

# ---------------------------------------------------------------- 2. EDGAR sectors
print("EDGAR v8.1 2022 by source group, Tg/yr (grid total; mesh total)")
for poll in ("BC", "OC"):
    fac = 1.0 if poll == "BC" else 1.4
    grid_sum = 0.0
    for g, secs in list(GROUPS.items()) + [("aviation", AVIATION)]:
        acc = np.zeros(n_cells)
        gtot = 0.0
        for sec in secs:
            fn = "%s/edgar/v8.1_FT2022_AP_%s_2022_%s_flx.nc" % (raw, poll, sec)
            if not os.path.exists(fn):  # EDGAR has no OC for CHE, FOO_PAP, IRO, NFE, NMM
                print("  (no %s file for %s: zero)" % (poll, sec))
                continue
            with netCDF4.Dataset(fn) as nc:
                lat = np.array(nc.variables["lat"][:])
                lon = np.array(nc.variables["lon"][:])
                flux = np.nan_to_num(np.ma.filled(nc.variables["fluxes"][:], 0.0).astype(float))
            m, t = to_mesh(lat, lon, flux)
            acc += m
            gtot += t
        grid_sum += gtot
        print("  %s %-8s %8.4f %8.4f" % (poll, g, gtot * YEAR_S / 1e9, total(acc) * YEAR_S / 1e9))
        if g != "aviation":
            out["%s_%s" % (poll.lower(), g)] = (fac * acc, "kg m-2 s-1",
                "EDGAR v8.1 2022 %s, sectors %s%s" % (poll, "+".join(secs),
                 ", as organic matter (1.4 x OC)" if poll == "OC" else ""))
    fn = "%s/v8.1_FT2022_AP_%s_2022_TOTALS_flx.nc" % (edgar_tot_dir, poll)
    with netCDF4.Dataset(fn) as nc:
        lat = np.array(nc.variables["lat"][:])
        lon = np.array(nc.variables["lon"][:])
        flux = np.nan_to_num(np.ma.filled(nc.variables["fluxes"][:], 0.0).astype(float))
    _, ttot = to_mesh(lat, lon, flux)
    print("  %s groups+aviation %.4f Tg/yr, TOTALS %.4f Tg/yr, difference %.2e Tg/yr (%.3f%%)" % (
        poll, grid_sum * YEAR_S / 1e9, ttot * YEAR_S / 1e9, (grid_sum - ttot) * YEAR_S / 1e9,
        100 * (grid_sum - ttot) / ttot))
    attrs["check_%s_groups_plus_aviation_minus_totals_Tg_per_year" % poll] = (grid_sum - ttot) * YEAR_S / 1e9

# ---------------------------------------------------------------- 3. QFED biomass burning
print("QFED v2.6r1 biomass burning, Tg/month (as BC, OM, SO2, CO, NH3, NO)")
for mm, nd in MONTH_DAYS.items():
    for sp in ("bc", "oc", "so2", "co", "nh3", "no"):
        files = sorted(glob.glob("%s/qfed/qfed2.emis_%s.061.2022%s??.nc4" % (raw, sp, mm)))
        if len(files) != nd:
            sys.exit("QFED %s %s: %d files, expected %d" % (sp, mm, len(files), nd))
        acc = None
        for fn in files:
            with netCDF4.Dataset(fn) as nc:
                f = np.nan_to_num(np.ma.filled(nc.variables["biomass"][:], 0.0).astype(float))
                f = f.reshape(f.shape[-2:])
                if acc is None:
                    lat = np.array(nc.variables["lat"][:])
                    lon = np.array(nc.variables["lon"][:])
                    units = nc.variables["biomass"].units
                    lname = getattr(nc.variables["biomass"], "long_name", "")
                    acc = np.zeros_like(f)
            acc += f
        m, _ = to_mesh(lat, lon, acc / nd)
        if sp == "no" and mm == min(MONTH_DAYS):
            print("  QFED emis_no biomass: units '%s', long_name '%s'" % (units, lname))
        if sp in ("bc", "oc"):
            fac = 1.0 if sp == "bc" else 1.4
            name = "%s_bb_%s" % (sp, mm)
            out[name] = (fac * m, "kg m-2 s-1", "QFED v2.6r1 biomass burning %s, mean of daily "
                         "files of 2022-%s%s" % (sp.upper(), mm,
                          ", as organic matter (1.4 x OC)" if sp == "oc" else ""))
            tg = total(fac * m) * nd * 86400 / 1e9
        else:
            X = {"so2": "SO2", "co": "CO", "nh3": "NH3", "no": "NO"}[sp]
            name = "gas_bb_%s_%s" % (X, mm)
            out[name] = (m / MW[X], "mol m-2 s-1", "QFED v2.6r1 biomass burning %s (kg %s per "
                         "kg in QFED), mean of daily files of 2022-%s" % (X, X, mm))
            tg = total(m) * nd * 86400 / 1e9
        print("  %-16s %9.4f Tg/month" % (name, tg))

# ---------------------------------------------------------------- 4. land-use fractions
def read_geog(dirname):
    """Category fractions (n_cells, ncat) from a WPS_GEOG categorical 30" dataset."""
    idx = {}
    for line in open(os.path.join(dirname, "index")):
        if "=" in line:
            k, v = line.split("=", 1)
            idx[k.strip()] = v.strip().strip('"')
    ncat = int(idx["category_max"])
    tx, ty = int(idx["tile_x"]), int(idx["tile_y"])
    bdr = int(idx.get("tile_bdr", 0))
    dx, dy = float(idx["dx"]), float(idx["dy"])
    lat0, lon0 = float(idx["known_lat"]), float(idx["known_lon"])
    assert int(idx.get("wordsize", 1)) == 1 and idx.get("row_order", "bottom_top") == "bottom_top"
    blk = int(round(0.1 / dx))  # pixels per 0.1-degree box
    assert abs(blk * dx - 0.1) < 1e-6 and tx % blk == 0 and ty % blk == 0
    assert abs(lat0 - dy / 2 + 90) < 1e-4 and abs(lon0 - dx / 2 + 180) < 1e-4
    blat = -89.95 + 0.1 * np.arange(1800)
    blon = -179.95 + 0.1 * np.arange(3600)
    cell, area = boxes(blat, blon)
    cell = cell.reshape(1800, 3600)
    area = area.reshape(1800, 3600)
    acc = np.zeros((n_cells, ncat))
    files = sorted(f for f in os.listdir(dirname) if f[0].isdigit())
    for fn in files:
        xs, ys = fn.split(".")
        x1 = int(xs.split("-")[0]) - 1
        y1 = int(ys.split("-")[0]) - 1
        d = np.fromfile(os.path.join(dirname, fn), dtype=np.uint8)
        d = d.reshape(ty + 2 * bdr, tx + 2 * bdr)[bdr:bdr + ty, bdr:bdr + tx]
        nby, nbx = ty // blk, tx // blk
        r0, c0 = y1 // blk, x1 // blk
        cl = cell[r0:r0 + nby, c0:c0 + nbx].ravel()
        ar = area[r0:r0 + nby, c0:c0 + nbx].ravel()
        for k in range(1, ncat + 1):
            cnt = (d == k).reshape(nby, blk, nbx, blk).sum(axis=(1, 3)).ravel()
            if cnt.any():
                acc[:, k - 1] += np.bincount(cl, weights=cnt * ar / blk**2, minlength=n_cells)
    s = acc.sum(axis=1, keepdims=True)
    print("  land use: %d tiles, %d cells without data" % (len(files), (s[:, 0] == 0).sum()))
    return acc / np.where(s > 0, s, 1.0), idx.get("mminlu", "")


lu_dir = glob.glob("%s/landuse/modis_landuse_20class_30s*" % raw)
lu_dir = [d for d in lu_dir if os.path.isdir(d)][0]
luf, mminlu = read_geog(lu_dir)
assert mminlu in ("", "MODIFIED_IGBP_MODIS_NOAH"), mminlu
f = lambda k: luf[:, k - 1]  # noqa: E731

# ---------------------------------------------------------------- 5. dust source
dust = np.clip(f(16) + 0.25 * f(7), 0.0, 1.0)
dust[f(15) > 0.5] = 0.0
out["dust_src"] = (dust, "1", "dust source fraction of the cell = f(16 barren) + 0.25 f(7 open "
                   "shrublands), clipped to [0,1], 0 where f(15 snow and ice) > 0.5; f from MODIS "
                   "20-category 30-arc-second land use (WPS_GEOG modis_landuse_20class_30s_with_lakes)")
print("dust_src: source area %.3e km2 (sum of fraction x area)" % (total(dust) / 1e6))

# ---------------------------------------------------------------- 6. biogenic emission factors
for i, sp in ((1, "isop"), (2, "mterp")):
    ef = np.zeros(n_cells)  # mg m-2 h-1
    for k, row in EF_TABLE.items():
        if k <= luf.shape[1]:
            ef += row[i] * f(k)
    raw_tg = total(ef) / 3.6e9 * ACTIVITY * YEAR_S / 1e9  # mg/h -> kg/s
    scale = TARGET_TG[sp] / raw_tg
    # mg m-2 h-1 / 3.6e3 s/h = mg m-2 s-1; / 1e6 = kg m-2 s-1; / MW (kg/mol) = mol m-2 s-1
    flux = scale * ef / 3.6e3 / 1e6 / MW[sp]
    name = sp + "_ef"
    out[name] = (flux, "mol m-2 s-1", "%s emission factor at standard conditions (30 C, PAR 1000 "
                 "umol m-2 s-1): land-use fractions x EF_TABLE of inputs/make_emis2.py (mg m-2 h-1) "
                 "x %.3f, the factor that gives %.0f Tg/yr with a global annual-mean activity "
                 "factor of %.2f" % (sp, scale, TARGET_TG[sp], ACTIVITY))
    attrs["%s_table_scale_factor" % sp] = scale
    print("%-9s table gives %.1f Tg/yr at activity %.2f; scaled by %.3f; standard-condition "
          "total %.1f Tg/yr, with activity %.1f Tg/yr" % (name, raw_tg, ACTIVITY, scale,
          total(flux) * MW[sp] * YEAR_S / 1e9, total(flux) * MW[sp] * YEAR_S / 1e9 * ACTIVITY))

# ---------------------------------------------------------------- 7. DMS
ocean = landmask == 0
# DMS_REV3.nc: DMS(month, lon, lat) in nmol/L, NaN off the ocean, 1-degree box centres; "DMS" is
# the climatology without the sea-ice mask (iDMS has it; the model handles sea ice itself)
with netCDF4.Dataset("%s/dms/DMS_REV3.nc" % raw) as nc:
    dvar = nc.variables["DMS"]
    assert dvar.dimensions == ("month", "lon", "lat"), dvar.dimensions
    dlat = np.array(nc.variables["lat"][:])
    dlon = np.array(nc.variables["lon"][:])
    darr = np.ma.filled(dvar[:].astype(float), np.nan).transpose(0, 2, 1)  # (month, lat, lon)
la, lo = np.meshgrid(np.radians(dlat), np.radians(dlon), indexing="ij")
bxyz = xyz(la.ravel(), lo.ravel())
_, bcell = tree.query(bxyz)
bw = np.cos(la).ravel()
_, near_box = cKDTree(bxyz).query(xyz(lat_c, lon_c))
for mm in MONTH_DAYS:
    v = darr[int(mm) - 1].ravel()
    ok = np.isfinite(v) & (v >= 0)
    s = np.bincount(bcell[ok], weights=(v * bw)[ok], minlength=n_cells)
    w = np.bincount(bcell[ok], weights=bw[ok], minlength=n_cells)
    dms = np.where(w > 0, s / np.where(w > 0, w, 1), np.nan)
    # cells with no box of their own: the box nearest to the cell centre
    dms = np.where(np.isnan(dms) & ok[near_box], v[near_box], dms)
    # remaining ocean cells: nearest ocean cell with a value
    good = ocean & np.isfinite(dms)
    fill = ocean & ~good
    if fill.any():
        _, j = cKDTree(xyz(lat_c[good], lon_c[good])).query(xyz(lat_c[fill], lon_c[fill]))
        dms[fill] = dms[good][j]
    dms[~ocean] = 0.0
    out["dms_" + mm] = (dms, "nmol L-1", "seawater DMS concentration, DMS-Rev3 climatology "
                        "(Hulswar et al. 2022, ESSD 14:2963), month %s; area-weighted mean of the "
                        "1-degree boxes nearest to the cell, gaps filled from the nearest ocean "
                        "cell, 0 on land (static landmask)" % mm)
    print("dms_%s: area-weighted ocean mean %.3f nmol/L, %d ocean cells filled, max %.1f" % (
        mm, (dms * area_c)[ocean].sum() / area_c[ocean].sum(), fill.sum(), dms.max()))

# ---------------------------------------------------------------- write
with netCDF4.Dataset(out_file, "a") as nc:
    for name, (vals, units, desc) in out.items():
        v = nc.createVariable(name, "f8", ("nCells",))
        v.units = units
        v.description = desc
        v[:] = vals
    nc.title = "MPAS-PartMC emissions and surface fields for Feb-Mar 2022 (inputs/make_emis2.py)"
    nc.source_edgar_groups = ("EDGAR v8.1 (FT2022) air pollutants, BC and OC by sector, 2022, "
                              "https://edgar.jrc.ec.europa.eu, CC BY 4.0")
    nc.source_groups = "; ".join("%s = %s" % (g, "+".join(s)) for g, s in GROUPS.items()) + \
        "; aviation (%s) is in bc/oc but in no group" % "+".join(AVIATION)
    nc.source_biomass_burning = ("QFED v2.6r1 (NASA GMAO), daily 0.1 degree, "
                                 "https://portal.nccs.nasa.gov/datashare/iesa/aerosol/emissions/QFED/"
                                 "; monthly means of the daily files; not scaled")
    nc.source_dms = ("DMS-Rev3, Hulswar et al. (2022) ESSD 14:2963, doi:10.17632/hyn62spny2 "
                     "(Mendeley Data, file DMS_REV3.nc)")
    nc.source_land_use = ("MODIS 20-category (MODIFIED_IGBP_MODIS_NOAH) 30-arc-second land use from "
                          "WPS_GEOG modis_landuse_20class_30s_with_lakes, area fractions per cell")
    nc.biogenic_assumption = ("isop_ef, mterp_ef scaled so that ef x %.2f (global annual-mean "
                              "activity) gives %.0f and %.0f Tg/yr" % (ACTIVITY, TARGET_TG["isop"],
                                                                     TARGET_TG["mterp"]))
    nc.units_note = ("bc*, oc*: kg m-2 s-1 (oc* as organic matter = 1.4 x OC); gas*: mol m-2 s-1; "
                     "dms*: nmol L-1; dust_src: fraction; *_ef: mol m-2 s-1")
    nc.method_mapping = ("each source grid box given to the nearest mesh cell centre (totals kept); "
                         "see inputs/make_emis2.py")
    for k, v in attrs.items():
        setattr(nc, k, v)
print("wrote", out_file)
