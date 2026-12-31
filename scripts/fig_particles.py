#!/usr/bin/env python3
"""Per-particle distributions from the snapshots of 2022: size and hygroscopicity, BC coating, sources (numbers only).

  python fig_particles.py        (reads ../data/y2_snap_summary.npz)
"""
import numpy as np
from matplotlib.colors import LogNorm
from plotlib import FIRES, MODEL, REGION, SECTORS, SPECIES, DATA, FIG, PREV, SEQ, log_ticks, plt

d = np.load(DATA / "y2_snap_summary.npz", allow_pickle=True)
reg = [str(x) for x in d["regions"]]
de, ke, ce = d["d_edges"], d["k_edges"], d["c_edges"]
dlog = np.diff(np.log10(de))

fig = plt.figure(figsize=(5.5, 4.68))
gs = fig.add_gridspec(1, 3, wspace=0.25, left=0.08, right=0.875, top=0.96, bottom=0.665)
gs2 = fig.add_gridspec(1, 2, wspace=0.55, left=0.08, right=0.98, top=0.54, bottom=0.245)

# (a-c) number by dry diameter and kappa, lowest three layers
for k, r in enumerate(("East Asia", "Amazon", "Southern Ocean")):
    ax = fig.add_subplot(gs[0, k])
    x = d["nk"][reg.index(r), 0]
    x = x / x.sum() / dlog[:, None] / np.diff(ke)[None, :]
    im = ax.pcolormesh(de * 1e6, ke, np.maximum(x.T, 1e-4), norm=LogNorm(3e-3, 30), cmap=SEQ, rasterized=True)
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.1, 1, 10])
    ax.set_xticklabels(["0.01", "0.1", "1", "10"])
    ax.set_xlim(0.01, 10)
    ax.set_xlabel(r"Dry diameter ($\mu$m)")
    if k == 0:
        ax.set_ylabel(r"Hygroscopicity $\kappa$")
    ax.set_title("(%s) %s" % ("abc"[k], r), loc="left", pad=2.2)
    nd = d["nk"][reg.index(r), 0].sum(1)
    kd = d["nk"][reg.index(r), 0].sum(0)
    kc = np.cumsum(kd) / kd.sum()
    print("%-15s number share with kappa < 0.1: %.2f, < 0.2: %.2f, > 0.5: %.2f, > 1.0: %.2f; share below 100 nm %.2f" % (
        r, kc[1], kc[3], 1 - kc[9], 1 - kc[19], nd[de[1:] <= 1.0001e-7].sum() / nd.sum()))
cax = fig.add_axes([0.888, 0.665, 0.012, 0.295])
cb = fig.colorbar(im, cax=cax)
cb.set_label(r"Number share per unit $\log_{10}D$ and $\kappa$", fontsize=7)
log_ticks(cb, 3e-3, 30)
cb.outline.set_linewidth(0.3)

# (d) BC mass by the ratio of particle to core diameter
ax = fig.add_subplot(gs2[0, 0])
for r, j, lab, col in (("East Asia", 0, "East Asia, near surface", REGION["East Asia"]), ("Europe", 0, "Europe, near surface", REGION["Europe"]),
                                 ("central Africa", 0, "Central Africa, near surface", REGION["Africa"]),
                                 ("Arctic", 0, "Arctic, near surface", REGION["Arctic"]), ("global", 2, "Global, 2.5 to 9 km", MODEL)):
    x = d["coat"][reg.index(r), j].sum(0)
    cum = np.concatenate([[0], np.cumsum(x) / x.sum()])
    edges = np.concatenate([ce[:-1], [20.0]])
    ax.plot(edges, 100 * cum, color=col, lw=1.1, marker="o", ms=1.9, label=lab)
    med = np.interp(0.5, cum, np.log(edges))
    print("%-28s BC mass with ratio < 1.5: %.0f%%, < 2: %.0f%%, > 4: %.0f%%; median ratio %.1f" % (
        lab, 100 * cum[5], 100 * cum[7], 100 * (1 - cum[10]), np.exp(med)))
ax.set_xscale("log")
ax.set_xlim(1, 12)
ax.set_xticks([1, 1.5, 2, 3, 4, 6, 10])
ax.set_xticklabels(["1", "1.5", "2", "3", "4", "6", "10"])
ax.minorticks_off()
ax.set_ylim(0, 100)
ax.set_xlabel("Particle diameter / BC core diameter")
ax.set_ylabel("BC mass below the ratio (%)")
ax.set_title("(d) Coating of BC", loc="left", pad=2.2)
ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.29), handlelength=1.4,
          borderaxespad=0, labelspacing=0.35)

# (e) CCN at 0.3 % by source of the particle
ax = fig.add_subplot(gs2[0, 1])
KIND = [(6, "Energy and industry"), (5, "Transport"), (8, "Buildings"), (7, "Fuel production"), (9, "Shipping"),
        (10, "Agriculture and waste"), (11, "Fires"), (4, "Sea salt")]
KCOL = SECTORS + [FIRES, SPECIES["seasalt"]]
rows = ["global", "land", "ocean", "East Asia", "South Asia", "Europe", "eastern North America", "central Africa",
        "Amazon", "Southern Ocean"]
rlab = ["Global", "Land", "Ocean", "East Asia", "South Asia", "Europe", "E. North America", "Central Africa", "Amazon",
        "Southern Ocean"]
for i, r in enumerate(rows):
    x = d["src"][reg.index(r), 0, :, 2]
    sh = 100 * x / x.sum()
    left = 0.0
    for (kk, lab), col in zip(KIND, KCOL):
        ax.barh(i, sh[kk], left=left, color=col, height=0.72, edgecolor="white", lw=0.35, label=lab if i == 0 else None)
        left += sh[kk]
    ax.barh(i, 100 - left, left=left, color="#b8b8b8", height=0.72, edgecolor="white", lw=0.35,
            label="Dust and background" if i == 0 else None)
    print("%-22s CCN 0.3%% by source: %s" % (r, ", ".join("%s %.0f" % (lab, sh[kk]) for kk, lab in KIND)))
ax.set_yticks(range(len(rows)))
ax.set_yticklabels(rlab)
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("Share of CCN at 0.3% (%)")
ax.set_title("(e) Source of the CCN", loc="left", pad=2.2)
ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.32, -0.29), columnspacing=1.0,
          handlelength=1.0, borderaxespad=0, labelspacing=0.35)
ax.grid(False)
