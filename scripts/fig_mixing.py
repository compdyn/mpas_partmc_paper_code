#!/usr/bin/env python3
"""Figure of the mixing state index; prints the numbers on CCN and black carbon.

  python fig_mixing.py ANNUAL.npz     (ANNUAL.npz from y2_reduce.py; reads ../data/y2_monthly.npz, y2_chi_daily.npz and y2_mixing.npz)
"""
import sys

import numpy as np
from matplotlib.lines import Line2D
from plotlib import CHI, INK, INK2, MODEL, REGION, DATA, DIV, FIG, PREV, GRID, SEQ, colorbar, load_annual, log_ticks, panel_label, plt

d, names, mesh = load_annual(sys.argv[1])
i = names.index
area, land = d["area"], d["land"]
w = area / area.sum()
GR = ["bc", "dust", "seasalt", "pom", "soa", "sia"]


def chis(f):
    """chi_a, chi_o, chi_h from the accumulated sums of a field array [variable, ...]."""
    g = [f[i("msub_" + k)].astype(float) for k in GR]
    M = sum(g)

    def chi(mh, groups):
        Da = np.exp(f[i(mh)] / M)
        Dg = np.exp(-sum(np.where(q > 0, q / M * np.log(np.maximum(q / M, 1e-300)), 0.0) for q in groups))
        return (Da - 1) / (Dg - 1)
    return (chi("mh_a", g), chi("mh_o", [g[0], M - g[0]]),
            chi("mh_h", [g[0] + g[1] + g[3], g[2] + g[4] + g[5]]))


def stats(name, c):
    print("%-28s area mean %.3f land %.3f ocean %.3f  5%% %.3f median %.3f 95%% %.3f" % (
        name, (w * c).sum(), (w * c)[land].sum() / w[land].sum(), (w * c)[~land].sum() / w[~land].sum(),
        *np.percentile(c, [5, 50, 95])))


def hbar(fig, im, x0, y0, wd, label, **kw):
    cb = fig.colorbar(im, cax=fig.add_axes([x0, y0, wd, 0.022 * 2.23 / fig.get_figheight()]), orientation="horizontal", **kw)
    cb.outline.set_linewidth(0.3)
    cb.ax.tick_params(labelsize=7, length=1.5)
    cb.set_label(label, fontsize=7)
    return cb


def rowlabel(ax, s):
    ax.text(-0.02, 0.5, s, transform=ax.transAxes, rotation=90, va="center", ha="right", fontsize=7.5,
            multialignment="center")


# mixing state index chi_a in the lowest layer and the coating of BC. The map shows the
# mean over the days of 2022 of the index of each daily mean (data/y2_chi_daily.npz, from
# analysis/y2_chi_daily.py), which is the average of Zheng et al. (2021). The index of the population
# pooled over the year is lower; both are printed.
chi_daily = np.load(DATA / "y2_chi_daily.npz")
for k, c in enumerate(chi_daily["chi"].astype(float)):
    stats("chi sfc daily %s" % "aoh"[k], c)
for k, c in enumerate(chis(d["sfc"].astype(float))):           # not drawn
    stats("chi sfc pooled over the year %s" % "aoh"[k], c)
mask = chi_daily["chi_o_masked_n"] >= 30
print("chi_o on days with BC of at least 1%% of the submicron mass (cells with 30 such days, %.0f%% of the area): %.3f"
      % (100 * w[mask].sum(), (w * chi_daily["chi_o_masked"])[mask].sum() / w[mask].sum()))
print("BC share of the submicron dry mass, area mean: %.4f" % (w * chi_daily["bcfrac"]).sum())
z = np.load(DATA / "y2_mixing.npz")
for k, r in enumerate(z["ranges"]):                            # chi_a by particle size, below about 1 km
    q = [np.ma.masked_equal(z[v][k, j], 255).astype(float) for v, j in (("chi", 0), ("chi", 1), ("half", 0))]
    print("chi_a below 1 km, particles %-10s um: by mass %.0f%%, by number %.0f%%, by mass from half of the particles %.0f%%"
          % (r, *[np.ma.average(x, weights=w) for x in q]))

fig = plt.figure(figsize=(5.5, 2.17))
ax = fig.add_axes([0.005, 0.325, 0.50, 0.60], projection="equal_earth")
im = mesh.draw(ax, 100 * chi_daily["chi"][0].astype(float), cmap=CHI, vmin=0, vmax=100)
ax.set_title(r"(a) Mixing state index $\chi_\mathrm{a}$, below 1 µm", loc="left", fontsize=7.5, pad=4)
cb = fig.colorbar(im, cax=fig.add_axes([0.105, 0.235, 0.30, 0.028]), orientation="horizontal")
cb.outline.set_linewidth(0.3)
cb.ax.tick_params(labelsize=7, length=2)
fig.text(0.092, 0.249, "External\nmixture", ha="right", va="center", fontsize=7, color=INK2)
fig.text(0.418, 0.249, "Internal\nmixture (%)", ha="left", va="center", fontsize=7, color=INK2)

# coating of BC: simulated distribution of the ratio of particle to core diameter, and measured ranges
ax = fig.add_axes([0.690, 0.325, 0.300, 0.60])
OBSERVED = {0: (1.4, 1.6), 1: (1.4, 2.6), 2: (1.4, 1.4), 4: (2.3, 2.6), 5: (1.23, 1.27)}
ce = np.concatenate([z["c_edges"][:-1], [20.0]])
for k, (r, x) in enumerate(zip(z["rows"], z["coat"])):
    cum = np.concatenate([[0], np.cumsum(x) / x.sum()])
    q = [np.exp(np.interp(p, cum, np.log(ce))) for p in (0.1, 0.25, 0.5, 0.75, 0.9)]
    ax.plot([q[0], q[4]], [k - 0.17] * 2, color=MODEL, lw=1)
    ax.plot([q[1], q[3]], [k - 0.17] * 2, color=MODEL, lw=4.5, alpha=0.45, solid_capstyle="butt")
    ax.plot(q[2], k - 0.17, "o", color=MODEL, ms=3.2)
    if k in OBSERVED:
        o0, o1 = OBSERVED[k]
        o0, o1 = min(o0, (o0 + o1) / 2 - 0.035), max(o1, (o0 + o1) / 2 + 0.035)      # visible if it is one value
        ax.plot([o0, o1], [k + 0.24] * 2, color=INK, lw=2.4, solid_capstyle="butt")
    print("coating %-18s 10, 25, 50, 75, 90%% of the BC mass: %s" % (r, np.round(q, 2)))
ax.set_yticks(range(len(z["rows"])))
ax.set_yticklabels(z["rows"])
ax.set_ylim(5.6, -0.6)
ax.set_xlim(1, 4.5)
ax.set_xticks([1, 2, 3, 4])
ax.tick_params(axis="y", length=0)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Particle diameter / BC diameter")
ax.set_title("(b) Coating of the BC", loc="left", fontsize=7.5, pad=4)
ax.legend(handles=[Line2D([], [], color=MODEL, marker="o", ms=3.2, lw=0, label="Median"),
                   Line2D([], [], color=MODEL, lw=4.5, alpha=0.45, label="Middle 50%"),
                   Line2D([], [], color=MODEL, lw=1, label="Middle 80%"), Line2D([], [], color=INK, lw=2.4, label="Measured")],
          loc="upper center", bbox_to_anchor=(0.30, -0.27), ncol=2, columnspacing=1.0, labelspacing=0.25, handlelength=1.4,
          borderaxespad=0, frameon=False, fontsize=7)
fig.savefig(FIG / "mixing_state.pdf", dpi=400)
fig.savefig(PREV / "mixing_state.png", dpi=230)
plt.close(fig)

# CCN and the internal-mixture assumption (below 1 km): columns are the supersaturations
f = d["bl"].astype(float)
fig = plt.figure(figsize=(5.5, 3.72))
X0, MW, GAP = 0.065, 0.457, 0.012
for k, s in enumerate(("0p1", "0p3")):
    ccn, cci = f[i("ccnk_" + s)], f[i("ccni_" + s)]
    ax = fig.add_axes([X0 + k * (MW + GAP), 0.590, MW, 0.36], projection="equal_earth")
    im1 = mesh.draw(ax, ccn * 1e-6, vmin=3, vmax=3000, log=True)
    ax.set_title("Supersaturation %s%%" % s.replace("p", "."), fontsize=7.5, pad=5)
    if k == 0:
        rowlabel(ax, "CCN concentration")
    e = 100 * (cci / ccn - 1)
    ax = fig.add_axes([X0 + k * (MW + GAP), 0.105, MW, 0.375], projection="equal_earth")
    im2 = mesh.draw(ax, e, cmap=DIV, vmin=-40, vmax=40)
    if k == 0:
        rowlabel(ax, "Error of the\ninternal-mixture assumption")
    stats("CCN %s error (%%)" % s, e)
    print("  CCN %s global mean %.1f cm-3, internal mixture %.1f, ratio of means %.4f; share of area with error > 10%%: %.3f, > 20%%: %.3f"
          % (s, (w * ccn).sum() * 1e-6, (w * cci).sum() * 1e-6, (w * cci).sum() / (w * ccn).sum(),
             w[e > 10].sum(), w[e > 20].sum()))
cb = hbar(fig, im1, 0.33, 0.572, 0.38, r"CCN below 1 km (cm$^{-3}$)")
log_ticks(cb, 3, 3000)
hbar(fig, im2, 0.33, 0.082, 0.38, "Error of the CCN concentration (%)", extend="both")
plt.close(fig)

# black carbon on CCN-active particles: numbers for the text (no figure)
for s_ in ("0p1", "0p3"):
    fr = 100 * f[i("mbc_ccn" + s_)] / f[i("m_bc")]
    stats("BC share active %s (%%)" % s_, fr)
    print("  global, mass weighted: %.1f%%" % (100 * (w * f[i("mbc_ccn" + s_)]).sum() / (w * f[i("m_bc")]).sum()))

# origin of BC by receptor region and month
m = np.load(DATA / "y2_monthly.npz")
mn = [str(x) for x in m["names"]]
regs = [str(x) for x in m["regions"]]
ORIG = ["Other and ocean", "North America", "Europe", "Russia and northern Asia", "East Asia", "South Asia",
        "Southeast Asia and Oceania", "Middle East and central Asia", "Africa", "Central and South America", "Arctic"]
OCOL = [REGION[k] for k in ORIG]
fig, axs = plt.subplots(1, 3, figsize=(5.5, 2.23), sharey=True)
months = np.arange(3, 15)
for ax, (rec, lay, ttl) in zip(axs, (("Arctic", "sfc", "Arctic, lowest layer"), ("Arctic", "col", "Arctic, column"),
                                     ("global", "col", "Global, column"))):
    r = regs.index(rec)
    x = np.array([m[lay][months, r, mn.index("mbc_r%d" % k)] for k in range(11)])
    sh = 100 * x / x.sum(axis=0)
    bot = np.zeros(12)
    order = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0]
    for k in order:
        ax.bar(np.arange(12), sh[k], bottom=bot, color=OCOL[k], width=0.82, lw=0.3, edgecolor="white",
               label=ORIG[k])
        bot += sh[k]
    ax.set_xticks(range(12))
    ax.set_xticklabels(list("JFMAMJJASOND"))
    ax.set_title(ttl, loc="left", pad=2.2)
    ax.set_ylim(0, 100)
    ann = x.sum(axis=1) / x.sum()
    print("BC origin %-22s annual shares: %s" % (ttl, ", ".join("%s %.1f%%" % (ORIG[k], 100 * ann[k]) for k in range(11))))
    for mi in (0, 3, 6):
        print("   month %2d: %s" % (mi + 1, ", ".join("%s %.0f%%" % (ORIG[k].split()[0], sh[k, mi]) for k in range(11))))
axs[0].set_ylabel("Share of BC mass (%)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, handlelength=1.0, columnspacing=1.2)
fig.tight_layout(rect=(0, 0.225, 1, 1), w_pad=0.8)
