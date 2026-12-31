#!/usr/bin/env python
"""Put EDGAR v8.1 annual emission fluxes on the cells of an MPAS mesh, for PMC_EMIS_FILE.

  python make_emis.py EDGAR_DIR MESH_FILE OUT_FILE [YEAR]

EDGAR_DIR holds v8.1_FT2022_AP_<POLL>_<YEAR>_TOTALS_flx.nc (0.1 degrees, kg m-2 s-1) for BC, OC,
SO2, NOx, NH3, CO and NMVOC, from https://edgar.jrc.ec.europa.eu (CC BY 4.0). MESH_FILE is any
MPAS file with latCell, lonCell and areaCell. Every 0.1-degree box is given to the mesh cell
whose centre is nearest to the box centre, so the global totals are kept exactly.

Output, for every cell in the mesh file's order (dimension nCells):
  bc, oc          kg m-2 s-1; oc is organic matter, 1.4 times EDGAR's organic carbon
  gas_SO2, gas_NH3, gas_CO   mol m-2 s-1
  gas_NO, gas_NO2            NOx (reported as NO2 mass) split 90% / 10% by moles
  gas_<VOC>                  NMVOC mass shared among the CBM-Z species in the proportions (by
                             mass) of PartMC's urban-plume scenario emissions, without isoprene
"""
import sys

import netCDF4
import numpy as np
from scipy.spatial import cKDTree

edgar_dir, mesh_file, out_file = sys.argv[1:4]
year = sys.argv[4] if len(sys.argv) > 4 else "2022"
R = 6371229.0

with netCDF4.Dataset(mesh_file) as nc:
    lat_c = np.array(nc.variables["latCell"][:])
    lon_c = np.array(nc.variables["lonCell"][:])
    area_c = np.array(nc.variables["areaCell"][:])
    r_mesh = getattr(nc, "sphere_radius", R)
area_c = area_c * (R / r_mesh) ** 2 if r_mesh != R else area_c


def xyz(lat, lon):
    return np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))


tree = cKDTree(xyz(lat_c, lon_c))
cell_of_box = None
out = {}
totals = {}
for poll in ("BC", "OC", "SO2", "NOx", "NH3", "CO", "NMVOC"):
    with netCDF4.Dataset("%s/v8.1_FT2022_AP_%s_%s_TOTALS_flx.nc" % (edgar_dir, poll, year)) as nc:
        lat = np.radians(np.array(nc.variables["lat"][:]))
        lon = np.radians(np.array(nc.variables["lon"][:]))
        flux = np.ma.filled(nc.variables["fluxes"][:], 0.0).astype(float)
    flux = np.nan_to_num(flux)
    if cell_of_box is None:
        la, lo = np.meshgrid(lat, lon, indexing="ij")
        _, cell_of_box = tree.query(xyz(la.ravel(), lo.ravel()))
        dlat = abs(lat[1] - lat[0])
        dlon = abs(lon[1] - lon[0])
        box_area = (R**2 * np.cos(la) * dlat * dlon).ravel()
    rate = np.bincount(cell_of_box, weights=flux.ravel() * box_area, minlength=lat_c.size)  # kg/s per cell
    out[poll] = rate / area_c
    totals[poll] = (flux.ravel() * box_area).sum() * 3.15576e7 / 1e9
    print("%-6s EDGAR total %9.3f Tg/yr, on the mesh %9.3f Tg/yr" % (poll, totals[poll],
          (out[poll] * area_c).sum() * 3.15576e7 / 1e9))

# CBM-Z species for anthropogenic NMVOC: molar emissions of PartMC's urban-plume scenario
# (first time column of scenarios/1_urban_plume/gas_emit.dat) and molecular weights (g/mol)
voc = {  # name: (mol m-2 s-1 in the scenario, molecular weight)
    "ALD2": (1.702e-9, 44.05), "HCHO": (4.061e-9, 30.03), "ETH": (1.849e-8, 28.05),
    "OLEI": (5.948e-9, 56.11), "OLET": (5.948e-9, 42.08), "TOL": (6.101e-9, 92.14),
    "XYL": (5.599e-9, 106.17), "AONE": (7.825e-10, 58.08), "PAR": (1.709e-7, 14.03),
    "CH3OH": (2.368e-10, 32.04), "ANOL": (5.304e-9, 46.07),
}
mass_total = sum(e * mw for e, mw in voc.values())

with netCDF4.Dataset(out_file, "w") as nc:
    nc.createDimension("nCells", lat_c.size)
    nc.source = "EDGAR v8.1 (FT2022) air pollutants, annual totals %s, https://edgar.jrc.ec.europa.eu, CC BY 4.0" % year
    nc.method = "each 0.1-degree box given to the nearest mesh cell centre; see inputs/make_emis.py"

    def put(name, vals, units):
        v = nc.createVariable(name, "f8", ("nCells",))
        v.units = units
        v[:] = vals

    put("bc", out["BC"], "kg m-2 s-1")
    put("oc", 1.4 * out["OC"], "kg m-2 s-1")
    put("gas_SO2", out["SO2"] / 64.066e-3, "mol m-2 s-1")
    put("gas_NH3", out["NH3"] / 17.031e-3, "mol m-2 s-1")
    put("gas_CO", out["CO"] / 28.010e-3, "mol m-2 s-1")
    put("gas_NO", 0.9 * out["NOx"] / 46.0055e-3, "mol m-2 s-1")
    put("gas_NO2", 0.1 * out["NOx"] / 46.0055e-3, "mol m-2 s-1")
    for name, (e, mw) in voc.items():
        put("gas_" + name, out["NMVOC"] * (e * mw / mass_total) / (mw * 1e-3), "mol m-2 s-1")
    for poll, t in totals.items():
        setattr(nc, "total_Tg_per_year_" + poll, t)
print("wrote", out_file)
