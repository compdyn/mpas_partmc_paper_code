#!/usr/bin/env python3
"""Figure: annual-mean column burdens compared with MERRA-2 (the log also has the surface concentrations).

  python fig_maps.py ANNUAL.npz     (ANNUAL.npz from y2_reduce.py; reads ../data/y2_ref.npz)
"""
import sys

import numpy as np
from plotlib import BAND, score, DATA, DIV, FIG, PREV, SEQ, load_annual, log_ticks, plain, plt

d, names, mesh = load_annual(sys.argv[1])
ref = np.load(DATA / "y2_ref.npz")
col, sfc, area, land = d["col"], d["sfc"], d["area"], d["land"]
i = names.index
w = area / area.sum()
MIN = 1e-6                                             # floor for the logarithms


def stats(ours, m2):
    """Normalized mean bias (%), correlation of the logarithms, share of the area (%) within a factor of two."""
    x, y = np.log10(np.maximum(m2, MIN)), np.log10(np.maximum(ours, MIN))
    ok = (m2 > 0) & (ours > 0)
    return (100 * (w * (ours - m2)).sum() / (w * m2).sum(), np.corrcoef(x[ok], y[ok])[0, 1],
            100 * (w * (np.abs(y - x) < np.log10(2))).sum())


def report(name, what, ours, m2):
    mean = lambda f, k: (w * f)[k].sum() / w[k].sum()
    print("%-15s %-7s global mean ours %.4g MERRA-2 %.4g, bias %+.1f%%, r(log) %.3f, within factor 2: %.1f%% of area; "
          "land ours %.4g M2 %.4g, ocean ours %.4g M2 %.4g" % (
              (name, what, (w * ours).sum(), (w * m2).sum()) + stats(ours, m2)
              + (mean(ours, land), mean(m2, land), mean(ours, ~land), mean(m2, ~land))))


# species, our variables, MERRA-2 name, factor, color limits (mg m-2)
species = [("Sulfate", ["m_so4"], "SO4", 1, 0.3, 30), ("Black carbon", ["m_bc"], "BC", 1, 0.02, 3),
           ("Organic matter", ["m_pom", "m_soa"], "OC", 1.4, 0.3, 100), ("Dust", ["m_dust"], "DU", 1, 1, 1000),
           ("Sea salt", ["m_seasalt"], "SS", 1, 1, 100)]
for name, var, mk, fac, lo, hi in species:             # surface (ug m-3), for the text only
    report(name, "surface", sum(sfc[i(v)] for v in var) * 1e9, fac * ref["merra2_%sSMASS" % mk].astype(float) * 1e9)
fig = plt.figure(figsize=(5.5, 6.35))
RT = [0.1, 0.3, 1, 3, 10]
ROW, TOP, MW, MH = 0.184, 0.945, 0.30, 0.130          # row pitch, top, map width and height (figure fractions)


def bar(im, x0, y0, wd, **kw):
    cb = fig.colorbar(im, cax=fig.add_axes([x0, y0, wd, 0.007]), orientation="horizontal", **kw)
    cb.outline.set_linewidth(0.3)
    cb.ax.tick_params(labelsize=7, length=1.5)
    return cb


for r, (name, var, mk, fac, lo, hi) in enumerate(species):
    ours, m2 = sum(col[i(v)] for v in var) * 1e6, fac * ref["merra2_%sCMASS" % mk].astype(float) * 1e6
    y0 = TOP - r * ROW - MH
    ax = fig.add_axes([0.05, y0, MW, MH], projection="equal_earth")
    im = mesh.draw(ax, ours, vmin=lo, vmax=hi, log=True)
    ax.text(-0.03, 0.5, name, transform=ax.transAxes, rotation=90, va="center", ha="right", fontsize=7.5)
    cb = bar(im, 0.05 + 0.15 * MW, y0 - 0.013, 0.7 * MW)
    log_ticks(cb, lo, hi)
    if r == 0:
        ax.set_title("MPAS-PartMC", fontsize=7.5, pad=13)
    if r == 4:
        cb.set_label(r"Column burden (mg m$^{-2}$)", fontsize=7)
    ax = fig.add_axes([0.40, y0, MW, MH], projection="equal_earth")
    im = mesh.draw(ax, np.maximum(ours, 1e-9) / np.maximum(m2, 1e-9), cmap=DIV, vmin=0.1, vmax=10, log=True)
    if r == 0:
        ax.set_title("Ratio to MERRA-2", fontsize=7.5, pad=13)
    if r == 4:
        cb = bar(im, 0.40 + 0.15 * MW, y0 - 0.013, 0.7 * MW, extend="both")
        cb.set_ticks(RT)
        cb.set_ticklabels(["0.1", "0.3", "1", "3", "10"])
        cb.ax.minorticks_off()
        cb.set_label("MPAS-PartMC / MERRA-2", fontsize=7)
    ax = fig.add_axes([0.80, y0 + 0.002, 0.142, 0.142 * 5.5 / 6.35])
    x, y = np.log10(np.maximum(m2, MIN)), np.log10(np.maximum(ours, MIN))
    lim = [np.percentile(np.r_[x, y], 0.1) - 0.15, max(x.max(), y.max()) + 0.15]
    ax.fill_between(lim, [lim[0] - np.log10(2), lim[1] - np.log10(2)], [lim[0] + np.log10(2), lim[1] + np.log10(2)],
                    color=BAND, lw=0, zorder=0)
    ax.hist2d(x, y, bins=60, range=[lim] * 2, weights=w, cmap=SEQ, cmin=1e-7,
              norm=plt.matplotlib.colors.LogNorm(), rasterized=True)
    ax.plot(lim, lim, color="#444444", lw=0.45)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ticks = np.arange(np.ceil(lim[0]), np.floor(lim[1]) + 1)
    ticks = ticks[::2] if len(ticks) > 3 else ticks
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_xticklabels([plain(10.0 ** v) for v in ticks]); ax.set_yticklabels([plain(10.0 ** v) for v in ticks])
    nmb, rr, _ = stats(ours, m2)
    ax.annotate(", ".join(score(nmb, rr)), (0.5, 1), (0, 3), xycoords="axes fraction",
                textcoords="offset points", ha="center", fontsize=7, color="#666666")
    if r == 0:
        ax.set_title("All grid columns", fontsize=7.5, pad=14)
    if r == 4:
        ax.set_xlabel(r"MERRA-2 (mg m$^{-2}$)")
    ax.set_ylabel("MPAS-PartMC")
    ax.yaxis.set_label_coords(-0.43, 0.5)
    report(name, "column", ours, m2)
fig.savefig(FIG / "burden_merra2.pdf", dpi=400)
fig.savefig(PREV / "burden_merra2.png", dpi=230)

# global burdens for the table
A = area.sum()
for nm, key, mk, ck in [("SO4", "m_so4", "SO4CMASS", "BURDENSO4dn"), ("BC", "m_bc", "BCCMASS", "BURDENBCdn"),
                        ("POM", "m_pom", None, "BURDENPOMdn"), ("SOA", "m_soa", None, "BURDENSOAdn"),
                        ("OM", None, "OCCMASS", None), ("dust", "m_dust", "DUCMASS", "BURDENDUSTdn"),
                        ("sea salt", "m_seasalt", "SSCMASS", "BURDENSEASALTdn")]:
    o = (col[i(key)] * area).sum() / 1e9 if key else (col[i("m_pom")] + col[i("m_soa")]) @ area / 1e9
    m = float(ref["merra2_gmean_" + mk]) * A / 1e9 * (1.4 if nm == "OM" else 1) if mk else np.nan
    c = float(ref["camchem_gmean_" + ck]) * A / 1e9 if ck else np.nan
    print("burden %-8s ours %.3f MERRA-2 %.3f CAM-chem %.3f Tg" % (nm, o, m, c))
