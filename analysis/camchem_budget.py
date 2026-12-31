#!/usr/bin/env python3
"""Monthly budgets of the CAM-chem specified-dynamics run (CESM2.2, MAM4-VBS; GDEX d313008),
for comparison with MPAS-PartMC.

  python camchem_budget.py DIR [--csv OUT.csv]

DIR holds <VAR>.2021-09_2022-12.nc from analysis/get_camchem.sh (monthly means, Sep 2021 to
Dec 2022). Prints, by month, burdens (Tg) globally and in the latitude bands of
pmc_sulfur_bands.py (SH, 0-40N, 40-66N, >66N), and the global sulfate and BC budgets
(Tg/yr): sources, wet and dry removal and lifetimes.

Units and conventions of MAM4 in CAM-chem:
  - "so4" is carried as ammonium bisulfate (molar mass 115.11 g/mol); burdens and fluxes of
    so4 are converted here to sulfate (SO4, 96.06) and to sulfur (32.06);
  - BURDEN*dn: column burden, kg m-2; *SFWET: wet deposition at the surface, kg m-2 s-1
    (negative = removal); *DDF: dry deposition (turbulent + gravitational), kg m-2 s-1;
    *_CLXF: vertically integrated external (elevated) forcing, molecules cm-2 s-1;
    SF*: surface emission, kg m-2 s-1; so4_c*AQSO4, so4_c*AQH2SO4: column sulfate made in
    cloud water (aqueous oxidation, and uptake of H2SO4 gas by droplets), kg m-2 s-1;
    so4_a*_sfgaex1: H2SO4 condensation, so4_a2_sfnnuc1: nucleation, kg m-2 s-1.
"""
import argparse
import glob
import os

import netCDF4
import numpy as np

MW_SO4_MAM = 115.11
MW_SO4 = 96.06
MW_S = 32.06
MW_BC = 12.011
NA = 6.02214076e23
R = 6.37122e6
SEC_YEAR = 3.15576e7
BANDS = [("SH", -90, 0), ("0-40N", 0, 40), ("40-66N", 40, 66), (">66N", 66, 90.01)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--csv")
    ap.add_argument("--bands", help="months (YYYY-MM, comma-separated) for which to print the sulfur and BC "
                    "fluxes and lifetimes by latitude band")
    a = ap.parse_args()
    files = {os.path.basename(f).split(".")[0]: f for f in glob.glob(os.path.join(a.dir, "*.2021-09_2022-12.nc"))}

    def get(v):
        if v not in files:
            return None
        with netCDF4.Dataset(files[v]) as d:
            x = np.ma.filled(d[v][:].astype(float), 0.0)
            return x if x.ndim == 3 else None

    with netCDF4.Dataset(files["BURDENSO4dn"]) as d:
        lat = d["lat"][:].astype(float)
        lon = d["lon"][:].astype(float)
        t = d["time"]
        dates = netCDF4.num2date(t[:], t.units, getattr(t, "calendar", "standard"))
    dlat = np.radians(np.abs(np.gradient(lat)))
    dlon = np.radians(abs(lon[1] - lon[0]))
    area = (R**2 * np.cos(np.radians(lat)) * dlat * dlon)[:, None] * np.ones(lon.size)[None, :]
    area *= 4 * np.pi * R**2 / area.sum()
    masks = [("global", np.ones_like(area, bool))] + [(b, (lat[:, None] >= lo) & (lat[:, None] < hi) & np.ones_like(area, bool))
                                                     for b, lo, hi in BANDS]

    def tot(x, m=None):  # (time, lat, lon) per m2 -> (time,) total
        w = area if m is None else area * m
        return (x * w).sum(axis=(1, 2))

    def ssum(names, kind="flux"):
        acc = None
        for v in names:
            x = get(v)
            if x is None:
                continue
            if kind == "clxf_so4":
                x = x * 1e4 / NA * MW_SO4_MAM * 1e-3
            elif kind == "clxf_bc":
                x = x * 1e4 / NA * MW_BC * 1e-3
            acc = x if acc is None else acc + x
        return acc

    rows = []
    burden_vars = [("SO4", "BURDENSO4dn", MW_SO4 / MW_SO4_MAM), ("BC", "BURDENBCdn", 1.0), ("POM", "BURDENPOMdn", 1.0),
                   ("SOA", "BURDENSOAdn", 1.0), ("SS", "BURDENSEASALTdn", 1.0), ("DUST", "BURDENDUSTdn", 1.0)]
    bur = {}
    for name, v, f in burden_vars:
        x = get(v)
        if x is not None:
            bur[name] = {b: tot(x, m) * f / 1e9 for b, m in masks}
    modes_a = ["so4_a1", "so4_a2", "so4_a3"]
    modes_c = ["so4_c1", "so4_c2", "so4_c3"]
    s_conv = MW_S / MW_SO4_MAM  # kg so4 (MAM) -> kg S
    fl = {}
    fl["S wet"] = ssum([m + "SFWET" for m in modes_a + modes_c])
    fl["S dry"] = ssum([m + "DDF" for m in modes_a + modes_c])
    fl["S aq"] = ssum([m + "AQSO4" for m in modes_c] + [m + "AQH2SO4" for m in modes_c])
    fl["S cond"] = ssum([m + "_sfgaex1" for m in modes_a])
    fl["S nuc"] = ssum(["so4_a2_sfnnuc1"])
    sp = ssum(["SFso4_a1", "SFso4_a2"])
    sx = ssum(["so4_a1_CLXF", "so4_a2_CLXF"], "clxf_so4")
    fl["S prim"] = None if sp is None and sx is None else (0 if sp is None else sp) + (0 if sx is None else sx)
    fl["BC wet"] = ssum(["bc_a1SFWET", "bc_a4SFWET", "bc_c1SFWET", "bc_c4SFWET"])
    fl["BC dry"] = ssum(["bc_a1DDF", "bc_a4DDF", "bc_c1DDF", "bc_c4DDF"])
    be = ssum(["SFbc_a4"])
    bx = ssum(["bc_a4_CLXF"], "clxf_bc")
    fl["BC emis"] = None if be is None and bx is None else (0 if be is None else be) + (0 if bx is None else bx)
    g = {k: (None if v is None else tot(v) * SEC_YEAR / 1e9) for k, v in fl.items()}
    for k in list(g):
        if g[k] is not None and k.startswith("S "):
            g[k] = g[k] * s_conv
    print("CAM-chem SD (MAM4) monthly means. Burdens Tg (SO4 as sulfate); fluxes Tg/yr (sulfate as S)")
    hdr = ["month"] + ["%s %s" % (n, b) for n in bur for b, _ in masks] + list(g)
    for i, dte in enumerate(dates):
        r = {"month": "%04d-%02d" % (dte.year, dte.month)}
        for n in bur:
            for b, _ in masks:
                r["%s %s" % (n, b)] = bur[n][b][i]
        for k in g:
            r[k] = np.nan if g[k] is None else g[k][i]
        rows.append(r)
    for r in rows:
        so4 = r.get("SO4 global", np.nan)
        sink_s = abs(r.get("S wet", np.nan)) + abs(r.get("S dry", np.nan))
        bcb = r.get("BC global", np.nan)
        sink_bc = abs(r.get("BC wet", np.nan)) + abs(r.get("BC dry", np.nan))
        tau_s = so4 * MW_S / MW_SO4 / sink_s * 365.25 if sink_s else np.nan
        tau_bc = bcb / sink_bc * 365.25 if sink_bc else np.nan
        print("%s  SO4 %.3f (SH %.3f, 0-40N %.3f, 40-66N %.3f, >66N %.4f)  BC %.3f (>66N %.4f)  "
              "S: aq %.1f cond %.1f nuc %.2f prim %.2f wet %.1f dry %.1f, tau %.1f d;  BC emis %.2f wet %.2f dry %.2f, tau %.1f d"
              % (r["month"], so4, r.get("SO4 SH", np.nan), r.get("SO4 0-40N", np.nan), r.get("SO4 40-66N", np.nan),
                 r.get("SO4 >66N", np.nan), bcb, r.get("BC >66N", np.nan), r.get("S aq", np.nan), r.get("S cond", np.nan),
                 r.get("S nuc", np.nan), r.get("S prim", np.nan), r.get("S wet", np.nan), r.get("S dry", np.nan), tau_s,
                 r.get("BC emis", np.nan), r.get("BC wet", np.nan), r.get("BC dry", np.nan), tau_bc))
    if a.bands:
        want = a.bands.split(",")
        print("By band: S fluxes Tg S/yr (aq, cond, wet, dry), SO4 burden Tg S, lifetime d; BC burden Tg, "
              "wet + dry Tg/yr, lifetime d. Transport between bands is not counted.")
        for i, dte in enumerate(dates):
            mo = "%04d-%02d" % (dte.year, dte.month)
            if mo not in want:
                continue
            for b, m in masks:
                v = {k: (np.nan if x is None else tot(x, m)[i] * SEC_YEAR / 1e9 * (s_conv if k.startswith("S ") else 1.0))
                     for k, x in fl.items()}
                so4s = bur["SO4"][b][i] * MW_S / MW_SO4
                sink = abs(v["S wet"]) + abs(v["S dry"])
                bcb = bur["BC"][b][i]
                sbc = abs(v["BC wet"]) + abs(v["BC dry"])
                print("%s %-7s S: aq %6.2f cond %6.2f wet %7.2f dry %6.2f burden %.3f tau %5.1f d | "
                      "BC: burden %.4f removal %.2f tau %5.1f d"
                      % (mo, b, v["S aq"], v["S cond"], v["S wet"], v["S dry"], so4s,
                         so4s / sink * 365.25 if sink else np.nan, bcb, sbc, bcb / sbc * 365.25 if sbc else np.nan))
    if a.csv:
        with open(a.csv, "w") as f:
            f.write(",".join(hdr) + "\n")
            for r in rows:
                f.write(",".join([r["month"]] + ["%.6g" % r.get(h, np.nan) for h in hdr[1:]]) + "\n")
        print("wrote", a.csv)


if __name__ == "__main__":
    main()
