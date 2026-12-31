#!/usr/bin/env python3
"""Figure and statistics: surface concentrations against the filter networks in 2022.

  python fig_eval_surface.py SFC_MONTHLY.npz ANNUAL.npz
    SFC_MONTHLY.npz  y2_sfc_monthly.npz from y2_sfc_monthly.py (monthly means of the lowest layer)
    ANNUAL.npz       y2_annual.npz (mesh)
  reads ../data/surface_obs_2022.npz (obs_surface.py) and ../data/y2_size_shares.npz (size_shares.py)

Networks: IMPROVE (United States, rural, PM2.5), CASTNET (United States, rural, no size cut), EMEP through
EBAS (Europe, regional sites), EANET (East Asia, rural and remote sites only). The urban network CSN is not
used, because a 120 km grid cell does not represent an urban site. The model value is the monthly mean of
the grid cell that contains the site, times the share of the mass that passes the inlet of the site: particles
with an aerodynamic diameter (with their water) below 2.5 or 10 um, or everything where the filter has no size
cut. The shares are seasonal means of the particle snapshots. The totals are printed for comparison. Organic carbon of the model is its
organic matter (primary and secondary) divided by OM_OC. Statistics use the monthly pairs.
"""
import sys
import warnings

import numpy as np
from eval_stats import stats
from plotlib import REGION, one_to_one, score, DATA, FIG, INK2, PREV, load_annual, plt
from size_shares import CUTS, site_share

warnings.simplefilter("ignore", RuntimeWarning)
OM_OC = 1.8      # organic matter per organic carbon at rural sites, as in the IMPROVE reconstruction
m = np.load(sys.argv[1])
_, _, mesh = load_annual(sys.argv[2])
o = np.load(DATA / "surface_obs_2022.npz", allow_pickle=True)
mn = [str(x) for x in m["names"]]
sfc = m["sfc"].astype(float) * 1e9          # ug m-3
net = np.array([str(x) for x in o["network"]])
rural = np.asarray(o["rural"])
species = [str(x) for x in o["species"]] if "species" in o.files else ["SO4", "NO3", "NH4", "EC", "OC", "Na", "Cl", "soil", "nssSO4"]
use = np.isin(net, ["IMPROVE", "CASTNET", "EBAS"]) | ((net == "EANET") & (rural == 1))
cells = np.array([mesh.nearest(la, lo) for la, lo in zip(o["lat"], o["lon"])])
conc = o["conc"].astype(float)
if not np.isfinite(conc[net == "EANET"]).any():
    print("No EANET data in surface_obs_2022.npz (see data/README.md): the panels and statistics are without EANET.")


def model(key):
    if key == "OC":
        return (sfc[:, mn.index("m_pom")] + sfc[:, mn.index("m_soa")]) / OM_OC
    return sfc[:, mn.index(key)]


PARTS = {"SO4": ["SO4"], "NO3": ["NO3"], "NH4": ["NH4"], "EC": ["BC"], "OC": ["POM", "SOA"]}


def shares(sp, k):
    """Share[site, month] of the simulated mass that passes the inlet."""
    f = np.ones((len(net), 12))
    for i in np.where(use)[0]:
        c = str(o["size_cut"][i, k])
        assert c in CUTS or not np.isfinite(conc[i, :, k]).any(), c
        if c in CUTS and c != "total":
            f[i] = site_share(i, PARTS[sp], c)
    return f


PANELS = [("SO4", "m_so4", "(a) Sulfate"), ("NO3", "m_no3", "(b) Nitrate"), ("NH4", "m_nh4", "(c) Ammonium"),
          ("EC", "m_bc", "(d) Black carbon"), ("OC", "OC", "(e) Organic carbon")]
# colors of the regions; the two networks of North America differ in marker and tone
NETS = [("IMPROVE", "IMPROVE (United States)", REGION["North America"], "o"), ("CASTNET", "CASTNET (United States)", "#8f7fe0", "^"),
        ("EBAS", "EMEP (Europe)", REGION["Europe"], "o"), ("EANET", "EANET (East Asia)", REGION["East Asia"], "o")]
print("statistics from monthly pairs (site, month); N sites with at least 6 months")
fig, axs = plt.subplots(1, 5, figsize=(5.5, 1.82))
for ax, (sp, key, ttl) in zip(axs, PANELS):
    k = species.index(sp)
    total = model(key)[:, cells].T                      # site, month
    mod = total * shares(sp, k)
    obs = np.where(use[:, None], conc[:, :, k], np.nan)
    obs = np.where(obs > 0, obs, np.nan)
    s = stats(mod.ravel(), obs.ravel())
    nmon = np.isfinite(obs).sum(1)
    site = nmon >= 6
    om = np.where(site, np.nanmean(obs, 1), np.nan)
    mm = np.where(site, np.nanmean(np.where(np.isfinite(obs), mod, np.nan), 1), np.nan)
    print("%-4s all      sites %3d pairs %4d  model %.2f obs %.2f ug m-3  NMB %+4.0f%%  R %.2f  within factor 2: %2.0f%%"
          % (sp, site.sum(), s["n"], np.nanmean(mm), np.nanmean(om), s["nmb"], s["r"], s["fac2"]))
    for nk, nl, col, mk in NETS:
        sel = net == nk
        sn = stats(mod[sel].ravel(), obs[sel].ravel())
        st = stats(total[sel].ravel(), obs[sel].ravel())
        if sn["n"] >= 3:
            print("     %-8s sites %3d pairs %4d  model %.2f obs %.2f  NMB %+4.0f%%  R %.2f  (total mass: NMB %+4.0f%%  R %.2f)"
                  % (nl.split()[0], (site & sel).sum(), sn["n"], np.nanmean(mm[sel]), np.nanmean(om[sel]), sn["nmb"], sn["r"], st["nmb"], st["r"]))
            q = mm[sel] / om[sel]
            print("              mean over the sites of model/obs %.2f, median %.2f" % (np.nanmean(q), np.nanmedian(q)))
            ax.scatter(om[sel], mm[sel], s=2.8 if mk == "o" else 4, color=col, marker=mk, alpha=0.7, lw=0, label=nl, zorder=3)
    st = stats(total.ravel(), obs.ravel())
    print("     total mass: NMB %+4.0f%%  R %.2f" % (st["nmb"], st["r"]))
    if sp in ("NO3", "OC"):
        for nk in ("IMPROVE", "CASTNET", "EBAS"):
            q = np.where((net == nk)[:, None], obs, np.nan)
            if np.isfinite(q).any():
                print("     %-8s monthly obs  " % nk, " ".join("%.2f" % x for x in np.nanmean(q, 0)))
                print("     %-8s monthly model" % nk, " ".join("%.2f" % x for x in np.nanmean(np.where(np.isfinite(q), mod, np.nan), 0)))
    # seasonal cycle of the means over the pairs
    with np.errstate(invalid="ignore"):
        print("     monthly means obs  ", " ".join("%.2f" % x for x in np.nanmean(obs, 0)))
        print("     monthly means model", " ".join("%.2f" % x for x in np.nanmean(np.where(np.isfinite(obs), mod, np.nan), 0)))
    lo, hi = 0.003, 30
    one_to_one(ax, lo, hi)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    tk = [0.01, 0.1, 1, 10]
    ax.set_xticks(tk); ax.set_yticks(tk); ax.set_xticklabels(["0.01", "0.1", "1", "10"]); ax.set_yticklabels(["0.01", "0.1", "1", "10"] if ax is axs[0] else [])
    ax.minorticks_off(); ax.set_aspect("equal")
    ax.set_title(ttl, fontsize=7.5, pad=3.7, loc="left")
    ax.text(0.97, 0.03, "\n".join(score(s["nmb"], s["r"])), transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
            color=INK2, linespacing=1.3)
axs[0].set_ylabel("MPAS-PartMC\n($\\mu$g m$^{-3}$)")
fig.text(0.5, 0.145, "Measured ($\\mu$g m$^{-3}$)", ha="center", fontsize=7.5, color=INK2)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01), markerscale=2.2, handletextpad=0.2, columnspacing=1.8)
fig.subplots_adjust(left=0.112, right=0.995, top=0.88, bottom=0.27, wspace=0.12)
fig.savefig(FIG / "eval_surface.pdf")
fig.savefig(PREV / "eval_surface.png", dpi=230)
