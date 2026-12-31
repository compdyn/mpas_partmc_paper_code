#!/usr/bin/env python3
"""Add large SO2 point sources that the EDGAR inventory misses to an MPAS-PartMC emission file.

  python add_point_sources.py EMIS_IN MESH_FILE EMIS_OUT [ADDITIONS.csv]

With ADDITIONS.csv (from so2cat_vs_edgar.py --write: name,country,lat,lon,add_kt,cluster) each
row's amount is added as given to the cell nearest that source (the amounts are already the
shortfalls against the inventory), and the built-in SOURCES below whose name appears in the
CSV are skipped.

EMIS_IN is a file from make_emis.py or make_emis2.py (gas_SO2 in mol m-2 s-1, mesh order);
MESH_FILE has latCell, lonCell and areaCell (e.g. the init file). For each source in SOURCES the
script sums the inventory's SO2 within RADIUS_DEG of the source and, if that is below the
reported emission, adds the difference to the cell nearest the source, so the region holds the
reported total. The output is a copy of EMIS_IN with gas_SO2 changed and a global attribute
listing what was added; nothing else changes.

Sources (Tg SO2 per year):
  Norilsk (Polar Division of Nornickel), 69.35N 88.20E: 1.75 in 2022. Nornickel reports 1.778 Tg
  SO2 for the group in 2022 (1.601 in 2021); the Kola smelters, the only other large ones, were
  shut in 2020-21 and Kola emissions are down about 90% from 2015, so nearly all of it is at
  Norilsk. EDGAR v8.1 2022 has 0.085 Tg within 2 degrees.
"""
import shutil
import sys

import netCDF4
import numpy as np

MW_SO2 = 64.066e-3  # kg/mol
YEAR = 365.25 * 86400.0
RADIUS_DEG = 2.0
SOURCES = [
    # name, lat, lon (deg E), Tg SO2/yr, reference
    ("Norilsk", 69.35, 88.20, 1.75, "Nornickel sustainability report 2022/2023: group SO2 1.778 Tg in 2022"),
]


def main():
    src, mesh_file, dst = sys.argv[1:4]
    extra = []
    if len(sys.argv) > 4:
        for line in open(sys.argv[4]):
            if line.startswith("#") or not line.strip():
                continue
            f = line.rstrip("\n").split(",")
            extra.append((f[0], float(f[2]), float(f[3]), float(f[4]) / 1e3, f[5]))
    mesh = netCDF4.Dataset(mesh_file)
    lat = np.degrees(np.asarray(mesh["latCell"][:], dtype=float))
    lon = np.degrees(np.asarray(mesh["lonCell"][:], dtype=float)) % 360.0
    area = np.asarray(mesh["areaCell"][:], dtype=float)
    mesh.close()
    shutil.copyfile(src, dst)
    nc = netCDF4.Dataset(dst, "r+")
    so2 = np.asarray(nc["gas_SO2"][:], dtype=float)
    if so2.shape != lat.shape:
        sys.exit("gas_SO2 has %s values, the mesh %s cells" % (so2.shape, lat.shape))
    tg = lambda f, m: (f[m] * area[m]).sum() * MW_SO2 * YEAR / 1e9
    total0 = tg(so2, np.ones_like(lat, bool))
    notes = []
    extra_names = {x[0] for x in extra}
    for name, la, lo, add, cluster in extra:
        dlon = (lon - lo + 180.0) % 360.0 - 180.0
        dist = np.hypot(lat - la, dlon * np.cos(np.radians(la)))
        i = int(np.argmin(dist))
        so2[i] += add * 1e9 / (MW_SO2 * YEAR) / area[i]
        notes.append("%s %.3f Tg -> cell %d" % (name, add, i))
    if extra:
        print("added %d catalogue sources, %.3f Tg SO2/yr (%s)" % (len(extra), sum(x[3] for x in extra), sys.argv[4]))
    for name, la, lo, target, ref in SOURCES:
        if name in extra_names:
            continue
        dlon = (lon - lo + 180.0) % 360.0 - 180.0
        dist = np.hypot(lat - la, dlon * np.cos(np.radians(la)))
        near = dist < RADIUS_DEG
        have = tg(so2, near)
        i = int(np.argmin(dist))
        add = max(0.0, target - have)
        so2[i] += add * 1e9 / (MW_SO2 * YEAR) / area[i]
        line = ("%s: inventory %.3f Tg SO2/yr within %.1f deg, reported %.3f, added %.3f to cell %d "
                "(%.2fN %.2fE, %.0f km from the source; %s)"
                % (name, have, RADIUS_DEG, target, add, i, lat[i], lon[i],
                   dist[i] * 111.2, ref))
        print(line)
        notes.append(line)
    nc["gas_SO2"][:] = so2
    nc.setncattr("point_sources_added", "; ".join(notes))
    nc.close()
    nc = netCDF4.Dataset(dst)
    so2_new = np.asarray(nc["gas_SO2"][:], dtype=float)
    nc.close()
    print("global SO2 %.3f -> %.3f Tg/yr; north of 66N %.3f -> %.3f"
          % (total0, tg(so2_new, np.ones_like(lat, bool)), tg(np.asarray(netCDF4.Dataset(src)["gas_SO2"][:], dtype=float), lat >= 66),
             tg(so2_new, lat >= 66)))


if __name__ == "__main__":
    main()
