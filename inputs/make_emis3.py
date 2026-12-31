#!/usr/bin/env python
"""Emissions by month and source group, daily fires, soil NO and volcanic point sources for
MPAS-PartMC (the "emis3" form read by dynamics/mpas_atm_partmc.F when the file has the global
attribute anthro_monthly = 1).

  python make_emis3.py RAW_DIR STATIC_FILE BASE_FILE SO2_ADDITIONS.csv OUT_FILE

RAW_DIR is filled by inputs/get_emis3_inputs.sh (and get_emis2_inputs.sh); BASE_FILE is a
file of make_emis2.py (+ add_point_sources.py), which is copied: its fields stay, so the model's
other inputs (DMS, dust source, biogenic factors, monthly fires) are unchanged, and older
settings can use the new file. Mapping to the mesh as in make_emis.py: every source grid box
goes to the mesh cell with the nearest centre, which keeps global totals.

Added fields (float, records x nCells):
  bc_m_<g>, oc_m_<g>        (nMonths, nCells) kg m-2 s-1, oc as organic matter (1.4 x OC)
  gas_<X>_m_<g>             (nMonths, nCells) mol m-2 s-1
      groups g: EDGAR v8.1 monthly 2022 aggregated sectors
        ene POWER_INDUSTRY, inc IND_COMBUSTION, inp IND_PROCESSES, fex FUEL_EXPLOITATION,
        bld BUILDINGS, agr AGRICULTURE, wst WASTE, and TRANSPORT split, box by box, in the
        proportions of the annual 2022 sector grids into
        tro (TRO + TNR_Other), shp (TNR_Ship), avl/avc/avr (TNR_Aviation_LTO/CDS/CRS),
        and soi: soil NO (HEMCO offline BDSNP, Hudman et al. 2012), monthly means of 2022, less
        its fertiliser part, which EDGAR's AGRICULTURE already holds
      gases: SO2, NH3, CO; NOx as 90% NO and 10% NO2 by moles; NMVOC shared among CBM-Z species
      as in make_emis.py. The SO2 sources missing from EDGAR (SO2_ADDITIONS.csv, from the
      satellite catalogue, so2cat_vs_edgar.py) are added to ene in every month.
  bc_bb_d, oc_bb_d, gas_bb_<X>_d   (nDays, nCells) QFED v2.6r1 daily fires from 2021-10-01 to
      2022-12-31; global attribute bb_day0 = days from 2000-01-01 to the first day
  pt_lat, pt_lon (deg), pt_zbot, pt_ztop (m above sea level), pt_so2 (mol/s), pt_day0, pt_day1
      (days since 2000-01-01, active in [day0, day1)), dimension nPoint: volcanic SO2
      - passive degassing, MSAQSO2L4 v2 (Fioletov et al. 2023) source type Volcano, annual 2021
        and 2022 values less the same volcano's eruptions of that year in MSVOLSO2L4, emitted
        over the upper third of the edifice (Dentener et al. 2006 / AeroCom)
      - eruptions, MSVOLSO2L4 v4 (Carn 2022), each day's SO2 on that day, from the vent to the
        plume top with the upper third of the plume (Dentener et al. 2006)
Months outside 2022 use the 2022 fields (the model takes months modulo 12).
"""
import datetime as dt
import glob
import os
import shutil
import sys

import netCDF4
import numpy as np
from scipy.spatial import cKDTree

raw, mesh_file, base_file, add_csv, out_file = sys.argv[1:6]
R = 6371229.0
DAYS22 = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
MW = {"SO2": 64.066e-3, "NH3": 17.031e-3, "CO": 28.010e-3, "NO2": 46.0055e-3, "NO": 30.006e-3}
EPOCH = dt.date(2000, 1, 1)
BB_START, BB_END = dt.date(2021, 10, 1), dt.date(2022, 12, 31)
Z_MAX = 29000.0  # highest plume top used (m asl), below the model top
MONTHLY = {"ene": "POWER_INDUSTRY", "inc": "IND_COMBUSTION", "inp": "IND_PROCESSES",
           "fex": "FUEL_EXPLOITATION", "bld": "BUILDINGS", "agr": "AGRICULTURE", "wst": "WASTE"}
TRANSPORT_SPLIT = {"tro": ["TRO", "TNR_Other"], "shp": ["TNR_Ship"], "avl": ["TNR_Aviation_LTO"],
                   "avc": ["TNR_Aviation_CDS"], "avr": ["TNR_Aviation_CRS"]}
POLLS = ["BC", "OC", "SO2", "NOx", "NH3", "CO", "NMVOC"]
# CBM-Z split of NMVOC (make_emis.py): mol m-2 s-1 in PartMC's urban-plume scenario, g/mol
VOC = {"ALD2": (1.702e-9, 44.05), "HCHO": (4.061e-9, 30.03), "ETH": (1.849e-8, 28.05),
       "OLEI": (5.948e-9, 56.11), "OLET": (5.948e-9, 42.08), "TOL": (6.101e-9, 92.14),
       "XYL": (5.599e-9, 106.17), "AONE": (7.825e-10, 58.08), "PAR": (1.709e-7, 14.03),
       "CH3OH": (2.368e-10, 32.04), "ANOL": (5.304e-9, 46.07)}
VOC_MASS = sum(e * mw for e, mw in VOC.values())

with netCDF4.Dataset(mesh_file) as nc:
    lat_c = np.array(nc.variables["latCell"][:])
    lon_c = np.array(nc.variables["lonCell"][:])
    area_c = np.array(nc.variables["areaCell"][:])
    r_mesh = getattr(nc, "sphere_radius", R)
area_c = area_c * (R / r_mesh) ** 2 if r_mesh != R else area_c
n_cells = lat_c.size


def xyz(lat, lon):
    return np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))


tree = cKDTree(xyz(lat_c, lon_c))
_cache = {}


def boxes(lat_deg, lon_deg, area=None):
    key = (lat_deg.size, lon_deg.size, float(lat_deg[0]), float(lon_deg[0]))
    if key not in _cache:
        la, lo = np.meshgrid(np.radians(lat_deg), np.radians(lon_deg), indexing="ij")
        _, cell = tree.query(xyz(la.ravel(), lo.ravel()))
        if area is None:
            dlat = np.radians(abs(lat_deg[1] - lat_deg[0]))
            dlon = np.radians(abs(lon_deg[1] - lon_deg[0]))
            area = R**2 * np.cos(la) * dlat * dlon
        _cache[key] = (cell, np.asarray(area, float).ravel())
    return _cache[key]


def to_mesh(lat_deg, lon_deg, flux, area=None):
    """flux per area on a lat-lon grid -> flux per area on the mesh, totals kept"""
    cell, a = boxes(lat_deg, lon_deg, area)
    return np.bincount(cell, weights=flux.ravel() * a, minlength=n_cells) / area_c


def tg(flux_mesh, seconds):
    return (flux_mesh * area_c).sum() * seconds / 1e9


def read_flux(fn):
    with netCDF4.Dataset(fn) as nc:
        lat = np.array(nc.variables["lat"][:])
        lon = np.array(nc.variables["lon"][:])
        f = np.nan_to_num(np.ma.filled(nc.variables["fluxes"][:], 0.0).astype(np.float64))
    return lat, lon, f


shutil.copyfile(base_file, out_file)
nc = netCDF4.Dataset(out_file, "a")
nc.createDimension("nMonths", 12)
SEC_YEAR = np.array(DAYS22) * 86400.0  # seconds in each month


def put(name, vals, units, desc, dim="nMonths"):
    v = nc.createVariable(name, "f4", (dim, "nCells"))
    v.units = units
    v.description = desc
    v[:] = vals
    return v


def species_out(poll, flux):
    """(name, factor) pairs: mesh flux of EDGAR pollutant poll -> model fields"""
    if poll == "BC":
        return [("bc", 1.0)]
    if poll == "OC":
        return [("oc", 1.4)]
    if poll in ("SO2", "NH3", "CO"):
        return [("gas_" + poll, 1.0 / MW[poll])]
    if poll == "NOx":
        return [("gas_NO", 0.9 / MW["NO2"]), ("gas_NO2", 0.1 / MW["NO2"])]
    if poll == "NMVOC":
        return [("gas_" + s, (e * mw / VOC_MASS) / (mw * 1e-3)) for s, (e, mw) in VOC.items()]


def write_group(g, poll, m12, src):
    units = "kg m-2 s-1" if poll in ("BC", "OC") else "mol m-2 s-1"
    for base, fac in species_out(poll, m12):
        put("%s_m_%s" % (base, g), fac * m12, units,
            "%s, EDGAR v8.1 2022 %s by month%s" % (src, poll,
             ", as organic matter (1.4 x OC)" if poll == "OC" else ""))


# ------------------------------------------------------------- 1. EDGAR monthly sectors
print("EDGAR v8.1 2022 by month and group, Tg/yr")
report = {}
so2_ene = None
for poll in POLLS:
    for g, sec in MONTHLY.items():
        fn = "%s/edgar_m/v8.1_FT2022_AP_%s_2022_bkl_%s_flx.nc" % (raw, poll, sec)
        if not os.path.exists(fn):
            print("  no file for %s %s: zero" % (poll, sec))
            continue
        lat, lon, f = read_flux(fn)
        m12 = np.array([to_mesh(lat, lon, f[m]) for m in range(12)])
        if poll == "SO2" and g == "ene":
            so2_ene = m12
            continue  # written with the catalogue additions below
        write_group(g, poll, m12, "bkl_" + sec)
        report[(poll, g)] = sum(tg(m12[m], SEC_YEAR[m]) for m in range(12))
    # transport, split by the annual sector grids
    fn = "%s/edgar_m/v8.1_FT2022_AP_%s_2022_bkl_TRANSPORT_flx.nc" % (raw, poll)
    lat, lon, ftr = read_flux(fn)
    ann = {}
    for g, secs in TRANSPORT_SPLIT.items():
        a = np.zeros(ftr.shape[1:])
        for s in secs:
            fa = "%s/edgar/v8.1_FT2022_AP_%s_2022_%s_flx.nc" % (raw, poll, s)
            if os.path.exists(fa):
                a += read_flux(fa)[2].reshape(a.shape)
            else:
                print("  no annual %s %s: zero share" % (poll, s))
        ann[g] = a
    a_sum = sum(ann.values())
    tr_mean = (ftr * SEC_YEAR[:, None, None]).sum(0) / SEC_YEAR.sum()
    cell, area = boxes(lat, lon)
    print("  %s TRANSPORT: monthly files %.4f Tg/yr, annual sector grids %.4f Tg/yr" % (
        poll, (tr_mean.ravel() * area).sum() * SEC_YEAR.sum() / 1e9,
        (a_sum.ravel() * area).sum() * SEC_YEAR.sum() / 1e9))
    for g in TRANSPORT_SPLIT:
        share = np.where(a_sum > 0, ann[g] / np.where(a_sum > 0, a_sum, 1.0), 1.0 if g == "tro" else 0.0)
        m12 = np.array([to_mesh(lat, lon, ftr[m] * share) for m in range(12)])
        write_group(g, poll, m12, "bkl_TRANSPORT x share of %s in the annual grids" % "+".join(TRANSPORT_SPLIT[g]))
        report[(poll, g)] = sum(tg(m12[m], SEC_YEAR[m]) for m in range(12))
    del ftr

# SO2 additions (satellite catalogue sources missing from EDGAR) into ene
add_tg = 0.0
lat_d, lon_d = np.degrees(lat_c), np.degrees(lon_c) % 360.0
notes = []
for line in open(add_csv):
    if line.startswith("#") or not line.strip():
        continue
    f = line.rstrip("\n").split(",")
    la, lo, kt = float(f[2]), float(f[3]), float(f[4])
    dlon = (lon_d - lo + 180.0) % 360.0 - 180.0
    i = int(np.argmin(np.hypot(lat_d - la, dlon * np.cos(np.radians(la)))))
    so2_ene[:, i] += kt * 1e6 / (365.0 * 86400.0) / area_c[i]
    add_tg += kt / 1e3
    notes.append("%s %.0f kt" % (f[0], kt))
write_group("ene", "SO2", so2_ene, "bkl_POWER_INDUSTRY plus %.3f Tg/yr of sources missing from EDGAR "
            "(satellite catalogue, %s)" % (add_tg, os.path.basename(add_csv)))
report[("SO2", "ene")] = sum(tg(so2_ene[m], SEC_YEAR[m]) for m in range(12))
nc.so2_additions_in_ene = "; ".join(notes)
for poll in POLLS:
    print("  %-5s " % poll + " ".join("%s %.3f" % (g, report.get((poll, g), 0.0))
                                       for g in list(MONTHLY) + list(TRANSPORT_SPLIT)))
print("  SO2 additions in ene: %.3f Tg/yr (%d sources)" % (add_tg, len(notes)))

# ------------------------------------------------------------- 2. soil NO
files = sorted(glob.glob("%s/soilnox/soilnox_05.2022????.nc" % raw))
if len(files) != 365:
    sys.exit("soil NOx: %d daily files, expected 365" % len(files))
soil = np.zeros((12, n_cells))
fert_tot = soil_tot = 0.0
for m in range(12):
    acc = None
    fm = [f for f in files if os.path.basename(f)[15:17] == "%02d" % (m + 1)]
    for fn in fm:
        with netCDF4.Dataset(fn) as s:
            if acc is None:
                lat = np.array(s.variables["lat"][:])
                lon = np.array(s.variables["lon"][:])
                area = np.array(s.variables["AREA"][:])
                acc = np.zeros(area.shape)
                acc_f = np.zeros(area.shape)
            acc += np.nan_to_num(np.array(s.variables["SOIL_NOx"][:], dtype=float)).mean(0)
            acc_f += np.nan_to_num(np.array(s.variables["EmisNO_Fert"][:], dtype=float)).mean(0)
    acc /= len(fm)
    acc_f /= len(fm)
    soil_tot += (acc * area).sum() * SEC_YEAR[m]
    fert_tot += (acc_f * area).sum() * SEC_YEAR[m]
    soil[m] = to_mesh(lat, lon, np.maximum(acc - acc_f, 0.0), area)
put("gas_NO_m_soi", soil / MW["NO"], "mol m-2 s-1",
    "soil NO, HEMCO offline soil NOx (BDSNP, Hudman et al. 2012) v2021-12, monthly mean of the "
    "hourly 2022 fields, SOIL_NOx less EmisNO_Fert (fertiliser NOx is in EDGAR AGRICULTURE)")
print("soil NOx 2022: SOIL_NOx %.2f Tg/yr (as NO: %.2f Tg N), fertiliser part %.2f Tg/yr, used %.2f Tg NO/yr" % (
    soil_tot / 1e9, soil_tot / 1e9 * 14.007 / 30.006, fert_tot / 1e9,
    sum(tg(soil[m], SEC_YEAR[m]) for m in range(12))))

# ------------------------------------------------------------- 3. daily fires
n_days = (BB_END - BB_START).days + 1
nc.createDimension("nDays", n_days)
qv = {}
for sp in ("bc", "oc", "so2", "co", "nh3", "no"):
    if sp in ("bc", "oc"):
        qv[sp] = nc.createVariable("%s_bb_d" % sp, "f4", ("nDays", "nCells"))
        qv[sp].units = "kg m-2 s-1"
    else:
        X = sp.upper()
        qv[sp] = nc.createVariable("gas_bb_%s_d" % X, "f4", ("nDays", "nCells"))
        qv[sp].units = "mol m-2 s-1"
    qv[sp].description = "QFED v2.6r1 daily biomass burning %s%s, record 1 = %s" % (
        sp.upper(), ", as organic matter (1.4 x OC)" if sp == "oc" else "", BB_START.isoformat())
bb_tot = {sp: 0.0 for sp in qv}
Q22 = {sp: 0.0 for sp in qv}
for i in range(n_days):
    d = BB_START + dt.timedelta(days=i)
    for sp in qv:
        fn = "%s/qfed/qfed2.emis_%s.061.%s.nc4" % (raw, sp, d.strftime("%Y%m%d"))
        with netCDF4.Dataset(fn) as q:
            f = np.nan_to_num(np.ma.filled(q.variables["biomass"][:], 0.0).astype(float))
            f = f.reshape(f.shape[-2:])
            lat = np.array(q.variables["lat"][:])
            lon = np.array(q.variables["lon"][:])
        m = to_mesh(lat, lon, f)
        t = tg(m, 86400.0)
        bb_tot[sp] += t
        if d.year == 2022:
            Q22[sp] += t
        if sp == "oc":
            m = 1.4 * m
        elif sp != "bc":
            m = m / MW[sp.upper()]
        qv[sp][i, :] = m
nc.bb_day0 = np.int32((BB_START - EPOCH).days)
print("QFED daily fires %s to %s (%d days), Tg (2022 alone): %s" % (
    BB_START, BB_END, n_days, ", ".join("%s %.3f (%.3f)" % (sp, bb_tot[sp], Q22[sp]) for sp in qv)))

# ------------------------------------------------------------- 4. volcanoes
pts = []  # lat, lon, zbot, ztop, mol/s, day0, day1, label
erupt = []
for line in open(glob.glob("%s/volc/MSVOLSO2L4_*.txt" % raw)[0]):
    f = line.split()
    if len(f) < 12 or not f[4].isdigit():
        continue
    try:
        d = dt.date(int(f[4]), int(f[5]), int(f[6]))
    except ValueError:
        continue
    vlat, vlon, valt = float(f[1]), float(f[2]), 1000.0 * float(f[3])
    p_obs, p_est, kt = float(f[9]), float(f[10]), float(f[11])
    erupt.append((f[0], vlat, vlon, d, kt))
    if not (BB_START <= d <= BB_END) or kt <= 0:
        continue
    top = 1000.0 * (p_obs if p_obs > 0 else p_est)
    top = min(Z_MAX, max(top, valt + 500.0))
    zbot = valt + 2.0 / 3.0 * (top - valt)
    day = (d - EPOCH).days
    pts.append((vlat, vlon, zbot, top, kt * 1e6 / MW["SO2"] / 86400.0, day, day + 1, "eruption " + f[0]))
n_er = len(pts)
er_kt = sum(p[4] for p in pts) * MW["SO2"] * 86400.0 / 1e6
with netCDF4.Dataset(glob.glob("%s/volc/MSAQSO2L4_*.nc" % raw)[0]) as v:
    stype = [str(s).strip() for s in v.variables["SourceType"][:]]
    sname = [str(s).strip() for s in v.variables["SourceName"][:]]
    slat = np.array(v.variables["Latitude"][:], float)
    slon = np.array(v.variables["Longitude"][:], float)
    selev = np.ma.filled(v.variables["Elevation"][:], -999).astype(float)
    years = list(np.array(v.variables["Year"][:]).astype(int))
    em = np.ma.filled(v.groups["Catalogue"].variables["Emissions"][:], np.nan).astype(float)
degas = {}
for yr in (2021, 2022):
    iy = years.index(yr)
    y0, y1 = dt.date(yr, 1, 1), dt.date(yr + 1, 1, 1)
    sec = (y1 - y0).days * 86400.0
    tot = sub = 0.0
    nv = 0
    for i in range(len(stype)):
        if stype[i] != "Volcano" or not np.isfinite(em[i, iy]) or em[i, iy] <= 0:
            continue
        # this volcano's eruptions in MSVOLSO2L4 that year (within 50 km)
        e_kt = sum(e[4] for e in erupt if e[3].year == yr and
                   np.hypot(e[1] - slat[i], ((e[2] - slon[i] + 180) % 360 - 180) * np.cos(np.radians(slat[i]))) < 0.45)
        kt = max(0.0, em[i, iy] - e_kt)
        tot += em[i, iy]
        sub += em[i, iy] - kt
        if kt <= 0:
            continue
        elev = selev[i] if selev[i] > -500 else 1000.0
        zt = max(elev, 100.0)
        zb = max(0.0, 2.0 / 3.0 * elev)
        start = max(y0, BB_START)
        pts.append((slat[i], slon[i], zb, zt, kt * 1e6 / MW["SO2"] / sec, (start - EPOCH).days,
                    (y1 - EPOCH).days, "degassing " + sname[i]))
        nv += 1
    degas[yr] = (nv, tot, sub)
    print("MSAQSO2L4 %d: %d volcanoes, %.0f kt/yr, less %.0f kt of eruptions in MSVOLSO2L4" % (yr, nv, tot, sub))
print("MSVOLSO2L4 eruptions %s to %s: %d eruption days, %.0f kt SO2" % (BB_START, BB_END, n_er, er_kt))
nc.createDimension("nPoint", len(pts))
for j, (name, units) in enumerate((("pt_lat", "degrees_north"), ("pt_lon", "degrees_east"),
                                   ("pt_zbot", "m above sea level"), ("pt_ztop", "m above sea level"),
                                   ("pt_so2", "mol s-1"), ("pt_day0", "days since 2000-01-01"),
                                   ("pt_day1", "days since 2000-01-01"))):
    v = nc.createVariable(name, "f8", ("nPoint",))
    v.units = units
    v[:] = np.array([p[j] for p in pts])
nc.point_sources = ("volcanic SO2: eruptions (MSVOLSO2L4 v4, Carn 2022), each day's SO2 on its day "
                    "over the upper third of the plume (vent to top; observed top, else 10 km above "
                    "the vent for explosive and 5 km for effusive eruptions; tops capped at %.0f m); "
                    "passive degassing (MSAQSO2L4 v2 catalogue, source type Volcano, annual values "
                    "less MSVOLSO2L4 eruptions within 50 km in the same year) over the upper third of "
                    "the edifice" % Z_MAX)
nc.anthro_monthly = np.int32(1)
nc.title = "MPAS-PartMC emissions by month and group, daily fires, volcanoes (inputs/make_emis3.py)"
nc.close()
print("wrote", out_file, "with", len(pts), "point sources")
