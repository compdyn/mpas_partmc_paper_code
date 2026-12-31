#!/usr/bin/env python3
"""Figure: number size distributions and CCN against station measurements and CAM-chem.

  python3 fig_eval_size.py STATIONS.npz Y2_CCN_MONTHLY.npz CAMCHEM_SFC.npz Y2_ANNUAL.npz ATOM.npz

STATIONS.npz is ../data/size_stations.npz (size_stations.py), ATOM.npz is ../data/atom_size_regions.npz (atom_size_regions.py). Prints the statistics that the text uses.
"""
import sys

import numpy as np
from plotlib import CAMCHEM, DIV, FIG, INK, MODEL, PREV, load_annual, one_to_one, plt

from matplotlib.lines import Line2D
from scipy.spatial import cKDTree

s, ccn, cam = (np.load(f, allow_pickle=True) for f in sys.argv[1:4])
_, _, mesh = load_annual(sys.argv[4])
GRAY = CAMCHEM["color"]
PANELS = [("FI0050R", "Hyytiälä, Finland"), ("DE0044R", "Melpitz, Germany"), ("KR0100R", "Anmyeon-do, Korea"),
          ("NO0042G", "Zeppelin, Svalbard"), ((0, 0, 1), "South Pacific, 0\u20132 km"), ((2, 0, 2), "Tropical Pacific, 4\u20138 km")]
at = np.load(sys.argv[5])
W, HH = 5.5, 5.15
fig = plt.figure(figsize=(W, HH))
L, B, w, h = 0.085, 0.752, 0.252, 0.178
for k, (c, t) in enumerate(PANELS):
    ax = fig.add_axes([L + (k % 3) * 0.324, B - (k // 3) * 0.262, w, h])
    fly = isinstance(c, tuple)
    if fly:
        x, dmod, dcam = at["d_obs"], at["d_mod"], at["d_cam"]
        o, y, cam_y = at["obs"][c], at["mod"][c], at["cam"][c]
    else:
        x, o, dmod, y = s[c + "|x_obs"], s[c + "|obs"], s["d_mod"], s[c + "|mod"]
        dcam, cam_y = s["d_cam"], s[c + "|cam"]
    ax.plot(x * 1e3, o, color=INK, lw=1.1)
    m, w0 = dmod >= 0.0095, x >= 0.0095
    ax.plot(dmod[m] * 1e3, y[m], color=MODEL, lw=1.2)
    ax.plot(dcam * 1e3, cam_y, color=GRAY, lw=1.0)
    ax.set_xscale("log")
    ax.set_xlim(10, 1000)
    ax.set_xticks([10, 100, 1000], ["10", "100", "1000"])
    ax.get_xticklabels()[-1].set_ha("right")
    top = np.nanmax(np.concatenate([o[w0], y[m], cam_y[dcam >= 0.0095]]))
    ax.set_ylim(0, top * 1.12)
    ax.locator_params(axis="y", nbins=4)
    ax.set_title("(%s) %s" % ("abcdef"[k], t), loc="left", pad=3)
    if k % 3 == 0:
        ax.set_ylabel("d$N$/dlog$D$ (cm$^{-3}$)")
        ax.yaxis.set_label_coords(-0.24, 0.5)
    if k >= 3:
        ax.set_xlabel("Dry diameter (nm)")
fig.legend(handles=[Line2D([], [], color=INK, lw=1.1, label="Measured"), Line2D([], [], color=MODEL, lw=1.2, label="MPAS-PartMC"),
                    Line2D([], [], color=GRAY, lw=1.0, label="CAM-chem")], loc="upper center", ncol=3,
           bbox_to_anchor=(0.5, 1.005), handlelength=1.6, columnspacing=1.8)

# number of particles in two size ranges, at all stations and in the regions of the ATom flights below 2 km
st = sorted({q.split("|")[0] for q in s.files if q.endswith("|n")})
R = np.array([s[c + "|n"] for c in st])
def number(x, y, lo, hi):
    t = np.linspace(np.log10(lo), np.log10(hi), 400)
    return np.trapezoid(np.interp(t, np.log10(x), np.nan_to_num(y)), t)


small = lambda x, y, lo=0.01: number(x, y, lo, 0.1)                # from the smallest measured size, if it is above 10 nm
R0 = np.array([[small(x, y, max(0.01, s[c + "|x_obs"][0])) for x, y in ((s[c + "|x_obs"], s[c + "|obs"]), (s["d_mod"], s[c + "|mod"]),
                                                                       (s["d_cam"], s[c + "|cam"]))] for c in st])
F0 = np.array([[small(at["d_" + q], at[q][0, b, k]) for q in ("obs", "mod", "cam")] for b in (0, 1) for k in range(5)])
for n, P in (("stations", R0), ("ATom regions below 2 km", F0)):
    q = P[:, 1:] / P[:, :1]
    print("10-100 nm, %s: measured %.0f to %.0f" % (n, P[:, 0].min(), P[:, 0].max()))
    for z, m in enumerate(("ours", "CAM-chem"), 1):
        print("  %-9s NMB %4.0f%%, within a factor of two %d of %d, range %.0f to %.0f" % (
            m, 100 * (P[:, z].sum() / P[:, 0].sum() - 1), ((q[:, z - 1] > 0.5) & (q[:, z - 1] < 2)).sum(), len(P), P[:, z].min(), P[:, z].max()))
for k, (P, F, t) in enumerate(((R0, F0, "10\u2013100 nm"), (R[:, 1], at["n100"][0].reshape(10, 3), "above 100 nm"))):
    ax = fig.add_axes([L + k * 0.324, 0.078, w, w * W / HH])
    one_to_one(ax, 2, 10000)
    for z, col, a in ((2, GRAY, 2.8), (1, MODEL, 3.2)):
        ax.plot(P[:, 0], P[:, z], ls="", marker="o", ms=a, color=col, mec="white", mew=0.35)
    for z, col, a in ((2, GRAY, 2.7), (1, MODEL, 3.0)):
        ax.plot(F[:, 0], F[:, z], ls="", marker="D", ms=a, mfc="white", mec=col, mew=0.8)
    ax.set(xscale="log", yscale="log", xlim=(2, 10000), ylim=(2, 10000), xlabel="Measured (cm$^{-3}$)")
    ax.set_title("(%s) Number %s" % ("gh"[k], t), loc="left", pad=3)
    if k == 0:
        ax.set_ylabel("Simulated (cm$^{-3}$)")
mk = lambda **a: Line2D([], [], ls="", **a)
fig.legend(handles=[mk(marker="o", ms=3.2, color=INK, mec="white", mew=0.35, label="Stations"),
                    mk(marker="D", ms=3.0, mfc="white", mec=INK, mew=0.8, label="ATom flights"),
                    mk(marker="s", ms=3.8, color=MODEL, label="MPAS-PartMC"), mk(marker="s", ms=3.8, color=GRAY, label="CAM-chem")],
           loc="center", ncol=4, bbox_to_anchor=(L + 0.162 + w / 2, 0.392), handlelength=0.9, handletextpad=0.4, columnspacing=1.6)

# map of the ratio of CCN at 0.1 %
nm = list(ccn["names"])
days = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]) / 365
mine = np.tensordot(days, ccn["sfc"][:, nm.index("ccn_0p1")], 1) / 1e6
cc = np.tensordot(days, cam["CCN3"], 1)
glat, glon = np.radians(cam["lat"]), np.radians(cam["lon"])
xyz = lambda a, b: np.column_stack((np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)))
A, O = np.meshgrid(glat, glon, indexing="ij")
_, j = cKDTree(xyz(A.ravel(), O.ravel())).query(xyz(np.radians(ccn["lat"]), np.radians(ccn["lon"])))
on = cc.ravel()[j]
area = ccn["area"]
g = lambda f, q: (f[q] * area[q]).sum() / area[q].sum()
la, lo = ccn["lat"], ccn["lon"]
land = mesh.land > 0.5
al = np.ones(la.size, bool)
print("CCN at 0.1 % in the lowest layer, annual mean (cm-3): model, CAM-chem, ratio")
for n, q in (("globe", al), ("land", land), ("ocean", ~land), ("Arctic >66N", la > 66), ("40-66N", (la > 40) & (la <= 66)),
             ("0-40N", (la > 0) & (la <= 40)), ("0-40S", (la <= 0) & (la > -40)), ("40-66S", (la <= -40) & (la > -66)),
             ("Antarctic", la < -66), ("Europe", land & (la > 36) & (la < 60) & (lo > -10) & (lo < 30)),
             ("East Asia", land & (la > 20) & (la < 45) & (lo > 100) & (lo < 125)),
             ("South Asia", land & (la > 8) & (la < 32) & (lo > 68) & (lo < 92)),
             ("eastern North America", land & (la > 28) & (la < 50) & (lo > -95) & (lo < -70)),
             ("central Africa", land & (la > -15) & (la < 10) & (lo > 10) & (lo < 35)),
             ("Amazon", land & (la > -20) & (la < 0) & (lo > -70) & (lo < -45)),
             ("Southern Ocean 45-65S", ~land & (la < -45) & (la > -65)),
             ("tropical Pacific", ~land & (abs(la) < 15) & ((lo < -110) & (lo > -170)))):
    print("  %-24s %7.1f %7.1f %6.2f" % (n, g(mine, q), g(on, q), g(mine, q) / g(on, q)))
r = np.corrcoef(np.log(mine), np.log(on))[0, 1]
f2 = area[(mine / on > 0.5) & (mine / on < 2)].sum() / area.sum()
print("  correlation of the logarithms %.2f, area within a factor of two %.0f%%" % (r, 100 * f2))
ax = fig.add_axes([0.695, 0.150, 0.295, 0.17], projection="equal_earth")
im = mesh.draw(ax, mine / on, cmap=DIV, vmin=0.2, vmax=5, log=True)
fig.text(L + 0.648, 0.3553, "(i) Ratio of CCN at 0.1%", fontsize=7.5)
cb = fig.colorbar(im, cax=fig.add_axes([0.735, 0.118, 0.215, 0.013]), orientation="horizontal", extend="both", ticks=[0.2, 0.5, 1, 2, 5])
cb.ax.set_xticklabels(["0.2", "0.5", "1", "2", "5"])
cb.ax.minorticks_off()
cb.set_label("MPAS-PartMC / CAM-chem", labelpad=2)
cb.outline.set_linewidth(0.4)
fig.savefig(FIG / "eval_size.pdf")
fig.savefig(PREV / "eval_size.png", dpi=220)
