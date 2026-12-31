#!/usr/bin/env python3
"""Figure: the global sulfate burden by height, and monthly surface sulfate at two Arctic stations.

  python fig_sulfate.py     (reads ../data/y2_zonal_summary.npz, y2_monthly.npz and arctic_obs_monthly.csv)
"""
import csv

import numpy as np
from plotlib import MODEL, OBS, SPINUP, DATA, FIG, GRID, INK, INK2, PREV, plt

MON = list("ONDJFMAMJJASOND")
x = np.arange(15)
fig = plt.figure(figsize=(5.5, 2.15))
axs = [fig.add_axes([0.062, 0.11, 0.335, 0.80]), fig.add_axes([0.479, 0.11, 0.252, 0.80]), fig.add_axes([0.744, 0.11, 0.252, 0.80])]

# (a) burden by height
d = np.load(DATA / "y2_zonal_summary.npz")
names = [str(v) for v in d["names"]]
zon, zv, zh = d["zon"], d["zvol"], d["zhgt"] / 1e3
edges = [0, 5, 12, 20, 40]
labs = ["Below 5 km", "5 to 12 km", "12 to 20 km", "Above 20 km"]
cols = ["#cce3fd", "#84b9f3", "#338ced", "#0e3d7e"]


def by_height(name):
    f = zon[:, names.index(name)]
    return np.array([[(f[m] * zv)[(zh >= a) & (zh < c)].sum() / 1e9 for a, c in zip(edges[:-1], edges[1:])] for m in range(15)])


b = by_height("m_so4")
ax = axs[0]
bot = np.zeros(15)
for j in range(4):
    ax.bar(x, b[:, j], bottom=bot, color=cols[j], width=0.8, edgecolor="white", lw=0.35, label=labs[j])
    bot += b[:, j]
ax.set_ylim(0, 5.3)
ax.set_ylabel("Sulfate burden (Tg)", labelpad=3)
ax.set_title("(a) Global burden by height", loc="left", pad=3)
h, l = ax.get_legend_handles_labels()
q = [3, 2, 1, 0]
ax.legend([h[k] for k in q], [l[k] for k in q], frameon=False, fontsize=7, loc="upper right", ncol=2, handlelength=1.0,
          columnspacing=1.0, labelspacing=0.3, borderaxespad=0.1)
ax.annotate("Hunga Tonga\neruption", (3, bot[3] + 0.06), (3, 3.15), fontsize=7, color=INK, ha="center", va="bottom", linespacing=1.05,
            arrowprops=dict(arrowstyle="->", color=INK, lw=0.7, shrinkA=1, shrinkB=0))

print("burden (Tg) by height band %s" % labs)
for m in range(15):
    print("  %2d %s  %s  total %.3f" % (m, MON[m], " ".join("%.3f" % v for v in b[m]), b[m].sum()))
ann = (b[3:] * d["ndays"][3:, None]).sum(0) / d["ndays"][3:].sum()
inc = b[14] - b[2]
print("mean of 2022: %s total %.3f; shares %s" % (np.round(ann, 3), ann.sum(), np.round(ann / ann.sum(), 3)))
print("December 2022 less December 2021: %s; shares %s" % (np.round(inc, 3), np.round(inc / inc.sum(), 3)))
for nm in ("m_bc", "m_soa", "m_pom", "m_no3", "m_nh4"):
    bb = by_height(nm)
    an = (bb[3:] * d["ndays"][3:, None]).sum(0) / d["ndays"][3:].sum()
    print("%-6s mean of 2022 by height band: %s shares %s; Dec 2022 / Dec 2021: %.2f" % (
        nm, np.round(an, 4), np.round(an / an.sum(), 3), bb[14].sum() / bb[2].sum()))

# (b), (c) Arctic stations
m = np.load(DATA / "y2_monthly.npz")
names = [str(v) for v in m["names"]]
st = [str(v) for v in m["stations"]]
rows = [r for r in csv.reader(open(DATA / "arctic_obs_monthly.csv")) if r and not r[0].startswith("#")][1:]
obs = {r[0]: [float(v) for v in r[1:4]] for r in rows}
months = ["%04d-%02d" % (2021 + (k + 9) // 12, (k + 9) % 12 + 1) for k in range(15)]
for ax, (station, col, var, ttl) in zip(axs[1:], (("Zeppelin", 0, "m_so4", "(b) Zeppelin, 79°N"),
                                                  ("Utqiagvik", 2, "msub_so4", "(c) Utqiaġvik, 71°N"))):
    mod = m["station_sfc"][:, st.index(station), names.index(var)] * 1e9
    ob = np.array([obs.get(k, [np.nan] * 3)[col] for k in months])
    ax.plot(x, ob, label="Observed", **OBS)
    ax.plot(x, mod, color=MODEL, lw=1.5, label="MPAS-PartMC")
    ax.set_yscale("log")
    ax.set_ylim(0.01, 3)
    ax.set_yticks([0.01, 0.1, 1])
    ax.set_yticklabels(["0.01", "0.1", "1"] if station == "Zeppelin" else [])
    ax.grid(axis="y", color=GRID, lw=0.35)
    ax.set_title(ttl, loc="left", pad=3)
    for k in np.where(np.isfinite(ob))[0]:
        print("   %-9s %s observed %.3f model %.3f ratio obs/model %.1f" % (station, months[k], ob[k], mod[k], ob[k] / mod[k]))
    for lab, sel in (("Jan-Apr", slice(3, 7)), ("Jul-Oct", slice(9, 13))):
        print("   %-9s %s 2022 mean: observed %.3f model %.3f ratio %.2f" % (station, lab, ob[sel].mean(), mod[sel].mean(), ob[sel].mean() / mod[sel].mean()))
axs[1].set_ylabel(r"Surface sulfate ($\mu$g m$^{-3}$)", labelpad=2)
axs[2].legend(loc="upper right", handlelength=1.8, labelspacing=0.3, borderaxespad=0.1)
for ax in axs:
    ax.axvspan(-0.5, 2.5, color=SPINUP, lw=0, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(MON)
    ax.set_xlim(-0.5, 14.5)
    ax.set_axisbelow(True)
axs[0].text(1.0, 2.3, "Spin-up", fontsize=7, color=INK2, ha="center", va="bottom")
fig.savefig(FIG / "sulfate.pdf")
fig.savefig(PREV / "sulfate.png", dpi=270)
