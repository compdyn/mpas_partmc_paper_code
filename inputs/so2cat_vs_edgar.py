#!/usr/bin/env python3
"""Compare the satellite catalogue of large SO2 sources with the SO2 in an MPAS-PartMC emission file.

  python so2cat_vs_edgar.py CATALOGUE.nc EMIS_FILE MESH_FILE [--year 2022] [--radius 1.0] [--min-kt 50]

CATALOGUE.nc is MSAQSO2L4 V2 (Fioletov et al., 2023, doi:10.5067/MEASURES/SO2/DATA406; netCDF-4
with root variables Latitude, Longitude, SourceType, SourceName, SourceCountry, Year and the
group Catalogue/Emissions[SourceIndex, Year] in kt SO2/yr). EMIS_FILE has gas_SO2 (mol m-2 s-1)
in mesh order, MESH_FILE latCell, lonCell, areaCell.

For every non-volcanic source above --min-kt in --year (the mean of the years around it where
that year is missing), sums the inventory's SO2 within --radius degrees (great-circle) and
prints both, the ratio, and the catalogue's comment, largest shortfall first. Sources closer
together than the radius share the inventory sum, so the catalogue sum of the group is given as
well. Satellite estimates miss small and diffuse sources and have 20-50% errors for single
sources, so only large shortfalls (inventory < 30% of the catalogue) are worth acting on.
"""
import argparse

import netCDF4
import numpy as np

MW_SO2 = 64.066e-3
YEAR_S = 365.25 * 86400.0


def text(var):
    v = var[:]
    if v.dtype.kind in "SU" and v.ndim == 2:
        return ["".join(c.decode() if isinstance(c, bytes) else c for c in row).strip() for row in v]
    return [str(x).strip() for x in v]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("catalogue")
    ap.add_argument("emis")
    ap.add_argument("mesh")
    ap.add_argument("--year", type=int, default=2022)
    ap.add_argument("--radius", type=float, default=1.0)
    ap.add_argument("--min-kt", type=float, default=50.0)
    ap.add_argument("--ratio", type=float, default=0.3)
    ap.add_argument("--write", help="CSV of the additions for add_point_sources.py")
    a = ap.parse_args()

    c = netCDF4.Dataset(a.catalogue)
    years = np.asarray(c["Year"][:]).astype(int)
    em = np.ma.filled(np.ma.masked_invalid(np.ma.asarray(c["Catalogue"]["Emissions"][:], dtype=float)), np.nan)
    if em.shape[0] == len(years) and em.shape[1] != len(years):
        em = em.T  # to [source, year]
    clat = np.asarray(c["Latitude"][:], dtype=float)
    clon = np.asarray(c["Longitude"][:], dtype=float)
    ctype = text(c["SourceType"])
    cname = text(c["SourceName"])
    ccountry = text(c["SourceCountry"])
    ccomm = text(c["SourceComments"]) if "SourceComments" in c.variables else [""] * len(clat)
    units = getattr(c["Catalogue"]["Emissions"], "units", "kt/yr (assumed)")
    c.close()
    if a.year in years:
        e = em[:, list(years).index(a.year)]
    else:
        e = np.full(len(clat), np.nan)
    near = (years >= a.year - 1) & (years <= a.year + 1)
    fill = np.nanmean(em[:, near], axis=1) if near.any() else np.full(len(clat), np.nan)
    e = np.where(np.isfinite(e), e, fill)

    m = netCDF4.Dataset(a.mesh)
    lat = np.asarray(m["latCell"][:], dtype=float)  # radians, as lonCell
    lon = np.asarray(m["lonCell"][:], dtype=float)
    area = np.asarray(m["areaCell"][:], dtype=float)
    m.close()
    so2 = np.asarray(netCDF4.Dataset(a.emis)["gas_SO2"][:], dtype=float)
    kt_cell = so2 * area * MW_SO2 * YEAR_S / 1e6

    def gc_deg(la, lo):
        la, lo = np.radians(la), np.radians(lo)
        x = np.sin(lat) * np.sin(la) + np.cos(lat) * np.cos(la) * np.cos(lon - lo)
        return np.degrees(np.arccos(np.clip(x, -1, 1)))

    def gc_src(i):
        la, lo = np.radians(clat), np.radians(clon)
        x = np.sin(la) * np.sin(la[i]) + np.cos(la) * np.cos(la[i]) * np.cos(lo - lo[i])
        return np.degrees(np.arccos(np.clip(x, -1, 1)))

    print("catalogue %s: %d sources, years %d-%d, units %s; types %s"
          % (a.catalogue.split("/")[-1], len(clat), years.min(), years.max(), units, sorted(set(ctype))))
    rows = []
    for i in range(len(clat)):
        if not np.isfinite(e[i]) or e[i] < a.min_kt or "volc" in ctype[i].lower():
            continue
        inv = kt_cell[gc_deg(clat[i], clon[i]) < a.radius].sum()
        grp = gc_src(i) < a.radius
        cat_grp = np.nansum(np.where(np.isfinite(e) & ~np.array(["volc" in t.lower() for t in ctype]), e, 0)[grp])
        rows.append((cat_grp - inv, i, inv, cat_grp))
    rows.sort(reverse=True)
    print("%-26s %-14s %-12s %7s %7s %8s %8s %6s  %s"
          % ("source", "country", "type", "lat", "lon", "cat kt", "grp kt", "inv/c", "comment"))
    short = 0.0
    for gap, i, inv, cat_grp in rows:
        ratio = inv / cat_grp if cat_grp > 0 else np.nan
        print("%-26.26s %-14.14s %-12.12s %7.2f %7.2f %8.0f %8.0f %6.2f  %s"
              % (cname[i], ccountry[i], ctype[i], clat[i], clon[i], e[i], cat_grp, ratio, ccomm[i][:60]))
        if ratio < 0.3:
            short += gap
    print("sum of shortfalls where the inventory has < 30%% of the catalogue: %.0f kt SO2/yr "
          "(groups may be counted more than once)" % short)
    print("inventory total %.1f Tg SO2/yr" % (kt_cell.sum() / 1e3))

    # Clusters: non-volcanic sources linked by distances below the radius, so each source and
    # each inventory cell is counted once. A cluster with a member above --min-kt whose
    # inventory (cells within the radius of any member) holds less than --ratio of the
    # catalogue sum gets the difference, shared among its members in proportion to their
    # catalogue emission.
    ok = np.isfinite(e) & np.array(["volc" not in t.lower() for t in ctype])
    idx = np.flatnonzero(ok)
    parent = {i: i for i in idx}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in idx:
        d = gc_src(i)
        for j in idx[(d[idx] < a.radius) & (idx > i)]:
            parent[find(j)] = find(i)
    clusters = {}
    for i in idx:
        clusters.setdefault(find(i), []).append(i)
    adds = []
    print("\nclusters with a member above %.0f kt and inventory < %.2f of the catalogue:" % (a.min_kt, a.ratio))
    print("%-40s %7s %7s %8s %8s %6s" % ("cluster (largest member, country)", "lat", "lon", "cat kt", "inv kt", "inv/c"))
    tot_add = np.zeros(5)
    for mem in clusters.values():
        mem = np.array(mem)
        if e[mem].max() < a.min_kt:
            continue
        mask = np.zeros(lat.shape, bool)
        for i in mem:
            mask |= gc_deg(clat[i], clon[i]) < a.radius
        inv = kt_cell[mask].sum()
        cat = e[mem].sum()
        if inv >= a.ratio * cat:
            continue
        top = mem[np.argmax(e[mem])]
        label = "%s (%d), %s" % (cname[top], len(mem), ccountry[top])
        print("%-40.40s %7.2f %7.2f %8.0f %8.0f %6.2f" % (label, clat[top], clon[top], cat, inv, inv / cat))
        for i in mem:
            add = (cat - inv) * e[i] / cat
            adds.append((cname[i], ccountry[i], clat[i], clon[i], add, cname[top]))
            b = 0 if clat[i] < 0 else 1 if clat[i] < 40 else 2 if clat[i] < 66 else 3
            tot_add[b] += add
            tot_add[4] += add
    print("added (kt SO2/yr) SH %.0f, 0-40N %.0f, 40-66N %.0f, >66N %.0f, total %.0f" % tuple(tot_add))
    if a.write:
        with open(a.write, "w") as f:
            f.write("# name,country,lat,lon,add_kt_so2_per_yr,cluster  (so2cat_vs_edgar.py, year %d, radius %.1f deg, "
                    "min %.0f kt, ratio %.2f)\n" % (a.year, a.radius, a.min_kt, a.ratio))
            for r in adds:
                f.write("%s,%s,%.4f,%.4f,%.2f,%s\n" % (r[0].replace(",", " "), r[1].replace(",", " "), r[2], r[3],
                                                       r[4], r[5].replace(",", " ")))
        print("wrote %d sources to %s" % (len(adds), a.write))


if __name__ == "__main__":
    main()
