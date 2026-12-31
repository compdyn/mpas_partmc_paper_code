#!/usr/bin/env python3
"""Figure and statistics: AOD at 550 nm against AERONET.

  python fig_eval_aod.py EVAL.npz ANNUAL.npz
    EVAL.npz    y2_eval.npz from analysis/y2_eval_extract.py (AOD of the 36 snapshots of 2022)
    ANNUAL.npz  y2_annual.npz (mesh)
  reads ../data/aeronet_2022.npz (obs_aeronet.py)

The model has AOD only for the particle snapshots, at 00 UTC of the 1st, 11th and 21st of each month
(the last of 2022 at 00 UTC of 1 January 2023). Each snapshot is matched with the AERONET daily means of
the day before and the day after that time, at the mesh cell that contains the site. Sites above 1000 m
are left out, as in Gliss et al. (2021). A site is used if at least 8 snapshots have a match.
"""
import datetime
import sys

import numpy as np
from eval_stats import stats, stats_text
from plotlib import MODEL, one_to_one, score, DATA, DIV, FIG, GRID, INK2, PREV, load_annual, plt

ev = np.load(sys.argv[1])
_, _, mesh = load_annual(sys.argv[2])
a = np.load(DATA / "aeronet_2022.npz")
dates = [str(x) for x in ev["aod_date"]]
doy = np.array([(datetime.date.fromisoformat(d) - datetime.date(2022, 1, 1)).days for d in dates])   # day that starts at the snapshot
MINSNAP = 8
keep = np.where(np.asarray(a["elev_m"], float) <= 1000)[0]
cells = np.array([mesh.nearest(a["lat"][i], a["lon"][i]) for i in keep])


def obs_at_snapshots(daily):
    """Mean of the daily values of the day before and the day after each snapshot: [site, snapshot]."""
    out = np.full((keep.size, doy.size), np.nan)
    for j, d in enumerate(doy):
        days = [x for x in (d - 1, d) if 0 <= x < 365]
        with np.errstate(invalid="ignore"):
            out[:, j] = np.nanmean(daily[keep][:, days], axis=1) if days else np.nan
    return out


def site_means(model_snap, obs_snap):
    ok = np.isfinite(obs_snap)
    n = ok.sum(1)
    use = n >= MINSNAP
    m = np.where(ok, model_snap, 0).sum(1) / np.maximum(n, 1)
    o = np.where(ok, obs_snap, 0).sum(1) / np.maximum(n, 1)
    return np.where(use, m, np.nan), np.where(use, o, np.nan), use


import warnings
warnings.simplefilter("ignore", RuntimeWarning)
mod = ev["aod"][:, cells, :].transpose(1, 0, 2).astype(float)        # site, snapshot, (total, absorption, fine)
sets = {}
sets["total"] = site_means(mod[:, :, 0], obs_at_snapshots(a["aod550"]))
# AERONET fine and coarse mode AOD are at 500 nm. The model splits at a dry diameter of 1 um and at 550 nm.
sets["fine"] = site_means(mod[:, :, 2], obs_at_snapshots(a["fine500"]))
sets["coarse"] = site_means(mod[:, :, 0] - mod[:, :, 2], obs_at_snapshots(a["coarse500"]))
for k, (m, o, use) in sets.items():
    s = stats(m, o)
    print("%-7s sites %d  model mean %.3f  AERONET mean %.3f  NMB %+.1f%%  R %.2f  within factor 2: %.0f%%"
          % (k, s["n"], np.nanmean(m), np.nanmean(o), s["nmb"], s["r"], s["fac2"]))
# all matched pairs (site, snapshot), for the correlation in space and time
o_all = obs_at_snapshots(a["aod550"])
s = stats(mod[:, :, 0].ravel(), o_all.ravel())
print("all matched site-snapshot pairs: N %d NMB %+.1f%% R %.2f within factor 2: %.0f%%" % (s["n"], s["nmb"], s["r"], s["fac2"]))
m, o, use = sets["total"]
lat, lon = a["lat"][keep], a["lon"][keep]
for name, sel in (("North America", (lat > 15) & (lon < -50)), ("Europe", (lat > 35) & (lon > -15) & (lon < 45)),
                  ("North Africa and Middle East", (lat > 0) & (lat <= 35) & (lon > -20) & (lon < 60)),
                  ("South and East Asia", (lat > 0) & (lon >= 60)), ("Southern Hemisphere", lat <= 0)):
    s = stats(m[sel], o[sel])
    print("  %-28s sites %3d  model %.3f  AERONET %.3f  NMB %+.0f%%  R %.2f" % (name, s["n"], np.nanmean(m[sel]), np.nanmean(o[sel]), s["nmb"], s["r"]))

fig = plt.figure(figsize=(5.5, 1.78))
H = 5.5 / 1.78
ax = fig.add_axes([0.003, 0.235, 0.365, 0.59], projection="equal_earth")
ax.contourf(np.radians(mesh.glon), np.radians(mesh.glat), mesh.gland, levels=[0.5, 1.5], colors=["#ececec"])
ax.contour(np.radians(mesh.glon), np.radians(mesh.glat), mesh.gland, levels=[0.5], colors="#9a9a9a", linewidths=0.2)
ok = np.isfinite(m) & np.isfinite(o)
order = np.argsort(np.abs(np.log(m[ok] / o[ok])))[::-1]        # sites close to 1 are drawn last, on top
sc = ax.scatter(np.radians(lon[ok][order]), np.radians(lat[ok][order]), c=np.log2(m[ok] / o[ok])[order], cmap=DIV, vmin=-2, vmax=2,
                s=5, lw=0.15, edgecolor="#444444")
ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values():
    sp.set_linewidth(0.3)
fig.text(0.008, 0.87, "(a) AOD of the model divided by AERONET", fontsize=7.5, va="center")
cb = fig.colorbar(sc, cax=fig.add_axes([0.065, 0.17, 0.24, 0.03]), orientation="horizontal", ticks=[-2, -1, 0, 1, 2])
cb.ax.set_xticklabels(["1/4", "1/2", "1", "2", "4"]); cb.outline.set_linewidth(0.3); cb.ax.tick_params(labelsize=7, length=1.5)
cb.set_label("MPAS-PartMC / AERONET", fontsize=7)

W = 0.158
for k, (key, ttl) in enumerate((("total", "(b) AOD"), ("fine", "(c) Fine mode"), ("coarse", "(d) Coarse mode"))):
    m, o, use = sets[key]
    x0 = 0.462 + k * (W + 0.022)
    ax = fig.add_axes([x0, 0.26, W, W * H])
    lo, hi = 0.002, 3
    one_to_one(ax, lo, hi)
    ax.scatter(o, m, s=2.2, color=MODEL, alpha=0.5, lw=0, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xticks([0.01, 0.1, 1]); ax.set_yticks([0.01, 0.1, 1])
    ax.set_xticklabels(["0.01", "0.1", "1"]); ax.set_yticklabels(["0.01", "0.1", "1"] if k == 0 else [])
    ax.minorticks_off()
    ax.set_xlabel("AERONET")
    if k == 0:
        ax.set_ylabel("MPAS-PartMC")
    fig.text(x0, 0.87, ttl, fontsize=7.5, va="center")
    st = stats(m, o)
    ax.text(0.97, 0.03, "\n".join(score(st["nmb"], st["r"])), transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7, color=INK2, linespacing=1.3)
fig.savefig(FIG / "eval_aod.pdf", dpi=400)
fig.savefig(PREV / "eval_aod.png", dpi=230)
