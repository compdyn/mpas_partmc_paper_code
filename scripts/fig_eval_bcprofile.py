#!/usr/bin/env python3
"""Figure and statistics: vertical profiles of black carbon against the ATom aircraft measurements.

  python fig_eval_bcprofile.py EVAL.npz
    EVAL.npz  y2_eval.npz from analysis/y2_eval_extract.py (monthly means of 2022 on a 5-degree grid)
  reads ../data/atom_bc_profiles.npz (obs_atom_bc.py): ATom 1-4, 2016 to 2018, refractory BC from the SP2
        ../data/y2_size_shares.npz (size_shares.py): share of the simulated BC in cores of 90 to 550 nm

The flights and the simulation are from different years. For every measured profile the model is
sampled in the same calendar month, in the 5-degree box that contains the aircraft in each 1-km
altitude bin, as a monthly mean. Model and measurements are then averaged in the same way: equal
weight for every profile, by ocean basin and latitude band, without the profiles of takeoff and landing.

The SP2 detects BC cores of 90 to 550 nm (volume equivalent, 1.8 g cm-3). The archived values were scaled up
by one factor per flight for the mass outside this range. The factor is taken out again, and the simulated BC
is restricted to the same cores. The totals (scaled measurement, all simulated BC) are compared in the log only.
"""
import sys

import numpy as np
from plotlib import MODEL, OBS, SPREAD, DATA, FIG, GRID, INK, INK2, PREV, plt
from size_shares import bc_share

ev = np.load(sys.argv[1])
a = np.load(DATA / "atom_bc_profiles.npz")
names = [str(x) for x in ev["vars"]]
bc = ev["prof"][:, names.index("m_bc")].astype(float)            # month, level, lat, lon (kg m-3)
mix = bc / np.maximum(ev["rho"].astype(float), 1e-6) * 1e12      # ng per kg of dry air
zmid = ev["zmid"].astype(float) / 1000.0                         # km
edges = a["z_edges_km"]
nb = edges.size - 1

share = np.repeat(np.repeat(np.repeat(bc_share(), 2, 1), 2, 2), 4, 3)     # month, level (lowest 40), 5-degree box
share = np.concatenate([share, np.repeat(share[:, -1:], mix.shape[1] - share.shape[1], 1)], 1)
scale = {int(d): float(s) for d, s in zip(a["flight_date"], a["flight_scale_factor_l2"])}
scale = np.array([scale[int(d)] for d in a["prof_date"]])
obs_all = a["prof_bc"]
obs = obs_all / scale[:, None]
keep = ~a["prof_takeoff_landing"]
mod = np.full(obs.shape, np.nan)
mod_all = mod.copy()
for p in range(obs.shape[0]):
    m = int(a["prof_month"][p]) - 1
    for b in range(nb):
        la, lo = a["prof_lat"][p, b], a["prof_lon"][p, b]
        if not (np.isfinite(obs[p, b]) and np.isfinite(la) and np.isfinite(lo)):
            continue
        i = min(int((la + 90) / 5), 35)
        j = min(int(((lo + 180) % 360) / 5), 71)
        z = zmid[:, i, j]
        s = (z >= edges[b]) & (z < edges[b + 1])
        if s.any():
            mod_all[p, b] = mix[m, s, i, j].mean()
            mod[p, b] = (mix[m, s, i, j] * share[m, s, i, j]).mean()

bands = [str(x) for x in a["band_names"]]
BAND_LABEL = ["60–90°N", "20–60°N", "20°S–20°N", "60–20°S", "90–60°S"]
basins = ["Pacific", "Atlantic"]
zc = a["z_mid_km"]


def avg(x, sel):
    with np.errstate(invalid="ignore"):
        n = np.isfinite(x[sel]).sum(0)
        return np.where(n >= 3, np.nanmean(x[sel], axis=0), np.nan), n


print("scale factor of the archive: mean %.3f, range %.2f to %.2f" % (scale[keep].mean(), scale[keep].min(), scale[keep].max()))
print("ratio of the mean model profile to the mean measured profile (same profiles and bins): cores of 90-550 nm (all BC)")
print("%-9s %-10s %5s  %s" % ("basin", "band", "prof", "  ".join("%8d-%-2d km  " % (k, k + 4) for k in (0, 4, 8))))
fig, axs = plt.subplots(2, 5, figsize=(5.5, 3.45), sharex=True, sharey=True)
allr = {0: [], 4: [], 8: []}
allt = {0: [], 4: [], 8: []}
shr = {0: [], 4: [], 8: []}
for r, basin in enumerate(basins):
    for c in range(5):
        sel = keep & (a["prof_basin"] == r) & (a["prof_band"] == c)
        both = np.where(np.isfinite(obs) & np.isfinite(mod), 1.0, np.nan)
        o, n = avg(obs * both, sel)
        m, _ = avg(mod * both, sel)
        oa, _ = avg(obs_all * both, sel)
        ma, _ = avg(mod_all * both, sel)
        with np.errstate(invalid="ignore"):
            q10 = np.where(n >= 3, np.nanpercentile(np.where(sel[:, None], obs * both, np.nan), 10, axis=0), np.nan)
            q90 = np.where(n >= 3, np.nanpercentile(np.where(sel[:, None], obs * both, np.nan), 90, axis=0), np.nan)
        ax = axs[r, c]
        ax.fill_betweenx(zc, np.maximum(q10, 1e-3), np.maximum(q90, 1e-3), color=SPREAD, lw=0)
        ax.plot(o, zc, label="ATom, mean", **OBS)
        ax.plot(m, zc, color=MODEL, lw=1.5, label="MPAS-PartMC, cores of 90–550 nm")
        ax.set_xscale("log"); ax.set_xlim(0.02, 1000); ax.set_ylim(0, 14.8)
        ax.set_xticks([0.1, 1, 10, 100]); ax.set_xticklabels(["0.1", "1", "10", "100"]); ax.minorticks_off()
        ax.set_yticks([0, 4, 8, 12])
        ax.grid(True, axis="x", color=GRID, lw=0.35); ax.set_axisbelow(True)
        if r == 0:
            ax.set_title(BAND_LABEL[c], fontsize=7.5, pad=3.7)
        if c == 0:
            ax.set_ylabel("%s\nAltitude (km)" % basin)
        ax.text(0.04, 0.99, "%d profiles" % sel.sum(), transform=ax.transAxes, ha="left", va="top", fontsize=7, color=INK2)
        row = []
        for k in (0, 4, 8):
            s = slice(k, k + 4)
            ok = np.isfinite(o[s]) & np.isfinite(m[s])
            ratio = m[s][ok].mean() / o[s][ok].mean() if ok.any() else np.nan
            rt = ma[s][ok].mean() / oa[s][ok].mean() if ok.any() else np.nan
            row.append("%6.1f (%6.1f)" % (ratio, rt))
            if np.isfinite(ratio):
                allr[k].append(ratio)
                allt[k].append(rt)
                shr[k].append(m[s][ok].mean() / ma[s][ok].mean())
        print("%-9s %-10s %5d  %s" % (basin, bands[c], sel.sum(), "  ".join(row)))
for k in allr:
    v = np.array(allr[k])
    t, q = np.array(allt[k]), np.array(shr[k])
    print("%d-%d km: median ratio over the ten regions %.1f, range %.1f to %.1f (all BC: %.1f, %.1f to %.1f); simulated share in 90-550 nm: median %.2f, %.2f to %.2f"
          % (k, k + 4, np.median(v), v.min(), v.max(), np.median(t), t.min(), t.max(), np.median(q), q.min(), q.max()))
axs[0, 0].plot([], [], color=SPREAD, lw=3.7, label="ATom, 10th to 90th percentile")
h, l = axs[0, 0].get_legend_handles_labels()
q = [l.index(x) for x in ("ATom, mean", "ATom, 10th to 90th percentile", "MPAS-PartMC, cores of 90–550 nm")]
h, l = [h[k] for k in q], [l[k] for k in q]
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.005), handlelength=2.0, columnspacing=1.6, labelspacing=0.3)
fig.text(0.5, 0.078, "Refractory BC mass mixing ratio (ng kg$^{-1}$)", ha="center", fontsize=7.5, color=INK2)
fig.subplots_adjust(left=0.085, right=0.99, top=0.94, bottom=0.165, wspace=0.08, hspace=0.10)
fig.savefig(FIG / "eval_bcprofile.pdf")
fig.savefig(PREV / "eval_bcprofile.png", dpi=230)

# whole-atmosphere context
vol = ev["vol"].astype(float)
tot = (bc.mean(0) * vol).sum()
zz = ev["zmid"].astype(float)
print("share of the BC mass above 5 km: %.1f%%" % (100 * (bc.mean(0) * vol)[zz > 5000].sum() / tot))
print("BC burden from the gridded monthly means: %.3f Tg" % (tot * 1e-9))
