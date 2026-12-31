#!/usr/bin/env python3
"""The flux-matched velocity in one cell, and the accuracy of the particle paths on the MPAS meshes.

  python fig_velocity.py     (reads ../data/sphere_test/*.npz from sphere_test.py; writes ../figures/vel_reconstruction.pdf)

Panel (a) shows one cell of the planar Voronoi mesh of velocity_demo_2d.py, with its steady test flow. Panels (b) and (c)
show the reversing deformational flow on the sphere.
"""
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import velocity_demo_2d as vd
from plotlib import CONTROL, DATA, FIG, GRID, INK, INK2, MODEL, PREV, plt

C_FM = MODEL
mesh = vd.build_mesh(7)
flow = vd.Divergent()
F = vd.edge_fluxes(mesh, flow, 0.0)
D, g = vd.rt_spokes(mesh, F, "model")
c0 = mesh.locate(np.array([[0.47, 0.40]]))[0][0]
x0, n0 = mesh.gens[c0], mesh.n[c0]
cell = np.array([x0 + mesh.a[c0, k] for k in range(n0)])
SHADE = "#e4effc"

DS = DATA / "sphere_test"
disks = np.load(DS / "disks_120.npz")
res = [np.load(DS / ("path_%d.npz" % r)) for r in (480, 240, 120, 60)]


def lonlat(x):
    """Longitude (from the date line, the center of the map) and latitude in radians."""
    lon = np.arctan2(x[:, 1], x[:, 0]) + np.pi
    return (lon + np.pi) % (2 * np.pi) - np.pi, np.arcsin(x[:, 2])


H = 1.95
fig = plt.figure(figsize=(5.5, H))
ax1 = fig.add_axes([0.0, 0.17, 0.285, 0.72])
for xt, lab in ((0.008, "(a) Velocity in one cell"), (0.300, "(b) Particles after 6 days, 120 km mesh"), (0.745, "(c) Error of the paths")):
    fig.text(xt, 0.93, lab, fontsize=7.5)

# ---- (a) one cell: the mass fluxes through its edges and the velocity built from them
polys, _ = mesh.polygons(list(mesh.nb[c0, :n0]))
ax1.add_collection(PolyCollection(polys, facecolor="none", edgecolor="#b5b5b5", lw=0.5))
ax1.add_patch(plt.Polygon(cell, closed=True, facecolor=SHADE, edgecolor=INK, lw=1, zorder=2))
ax1.add_collection(LineCollection([[x0, v] for v in cell], colors="#8a8a8a", lw=0.5, linestyles=(0, (3, 2)), zorder=3))


def vec_arrow(ax, mid, v, color, lw, zorder, hs=None):
    """Arrow centered on mid with a swept-back head of fixed size; v is its length and direction."""
    L = np.hypot(*v)
    t = v / L
    nn = np.array([-t[1], t[0]])
    Lh = min(0.11 * mesh.h if hs is None else hs, 0.6 * L)
    Wh = 0.42 * Lh
    tip = mid + 0.5 * v
    ax.plot(*zip(mid - 0.5 * v, tip - 0.4 * Lh * t), color=color, lw=lw, solid_capstyle="butt", zorder=zorder)
    ax.add_patch(plt.Polygon([tip, tip - Lh * t + Wh * nn, tip - 0.55 * Lh * t, tip - Lh * t - Wh * nn], closed=True,
                             facecolor=color, edgecolor="none", zorder=zorder))


# Arrows inside the cell and on its edges have one scale: length per unit mass flux density.
s = np.linspace(-mesh.h, mesh.h, 9)
gx, gy = np.meshgrid(s, s)
Q = x0 + np.stack([gx.ravel(), gy.ravel()], 1) + np.array([0.02, 0.035]) * mesh.h
Q = Q[mesh.locate(x0 + (Q - x0) / 0.80)[0] == c0]          # keep the arrows clear of the edges
m, _ = vd.rt_eval(mesh, F, g, Q)
SC = 0.30 * mesh.h / np.hypot(m[:, 0], m[:, 1]).max()
for q, mm in zip(Q, m):
    vec_arrow(ax1, q, SC * mm, C_FM, 0.9, 4)
for k in range(n0):
    a, b = mesh.a[c0, k], mesh.b[c0, k]
    mid = x0 + 0.5 * (a + b)
    d = b - a
    nrm = np.array([d[1], -d[0]]) / np.hypot(*d)
    L = SC * F[c0, k] / np.hypot(*d)                        # normal mass flux density on this edge
    vec_arrow(ax1, mid, L * nrm, INK, 1.2, 6)
    ax1.text(*(mid + (0.5 * abs(L) + 0.12 * mesh.h) * nrm), ("%+.0f" % (1e3 * F[c0, k])).replace("-", "\u2212"), ha="center", va="center",
             fontsize=7, color=INK, zorder=7, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))
    print("edge %d: flux %.1f e-3, length %.3f, flux density %.3f" % (k, 1e3 * F[c0, k], np.hypot(*d), F[c0, k] / np.hypot(*d)))
ax1.plot(*x0, "o", color=INK, ms=2.2, zorder=6)
key = fig.add_axes([0, 0, 1, 1], facecolor="none")          # in inches, for the key of the arrows
key.set_xlim(0, 5.5)
key.set_ylim(0, H)
key.axis("off")
for yk, col, lw, lab in ((0.105, INK, 1.2, "Mass flux through an edge"), (0.035, C_FM, 0.9, "Flux-matched velocity")):
    vec_arrow(key, np.array([0.156, H * yk]), np.array([0.193, 0.0]), col, lw, 5, hs=0.063)
    fig.text(0.052, yk, lab, fontsize=7, va="center")
ax1.set_xlim(x0[0] - 1.02 * mesh.h, x0[0] + 1.02 * mesh.h)
ax1.set_ylim(x0[1] - 1.0 * mesh.h, x0[1] + 1.0 * mesh.h)
ax1.set_aspect("equal")
ax1.axis("off")
print("cell %d: %d edges, fluxes (1e-3) %s, sum %.1e" % (c0, n0, np.round(1e3 * F[c0, :n0], 1), F[c0, :n0].sum()))

# ---- (b) and (c) the test on the sphere
ax = fig.add_axes([0.298, 0.17, 0.425, 0.72], projection="equal_earth")
lat = np.linspace(-np.pi / 2, np.pi / 2, 91)
for lo in np.radians([-120, -60, 0, 60, 120]):
    ax.plot(np.full(91, lo), lat, color=GRID, lw=0.35, zorder=0)
for la in np.radians([-60, -30, 0, 30, 60]):
    ax.plot(np.linspace(-np.pi, np.pi, 181), np.full(181, la), color=GRID, lw=0.35, zorder=0)
for k in (0, 1):
    ax.fill(*lonlat(disks["edge0_%d" % k][::60]), facecolor="#ececec", edgecolor="#8a8a8a", lw=0.5, zorder=1)
    ax.plot(*lonlat(disks["half_rt_%d" % k][::2]), ls="none", marker=".", ms=1.1, mew=0, color=MODEL, zorder=3)
    x, y = lonlat(disks["edge1_%d" % k][::12])
    x = np.where(np.abs(np.diff(x, prepend=x[0])) > np.pi, np.nan, x)          # no line across the map edge
    ax.plot(x, y, color=INK, lw=0.6, zorder=4)[0].get_path()._interpolation_steps = 1
ax.set_xticks([])
ax.set_yticks([])
ax.grid(False)
fig.legend(handles=[Patch(facecolor="#ececec", edgecolor="#8a8a8a", lw=0.5, label="Start"),
                    Line2D([], [], color=MODEL, ls="none", marker=".", ms=3, mew=0, label="Particles"),
                    Line2D([], [], color=INK, lw=0.6, label="Exact outline")], loc="lower center", ncol=3, fontsize=7,
           bbox_to_anchor=(0.51, -0.03), handlelength=1.6, columnspacing=1.4)

ax = fig.add_axes([0.815, 0.215, 0.178, 0.655])
h = np.array([r["h_km"] for r in res])
for name, col, lab in (("rt", MODEL, "Flux-matched\n(our scheme)"), ("interp", CONTROL, "Interpolated winds\n(control)")):
    e = np.array([r["ret_%s_1" % name] for r in res])
    ax.plot(h, e, color=col, lw=1.3, marker="o", ms=2.8)
    print(name, "h", np.round(h, 1), "RMS error (km)", np.round(e, 2), "in cell spacings", np.round(e / h, 3), "order",
          np.round(np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:]), 2))
    print("   with a time step four times smaller", np.round([r["ret_%s_4" % name] for r in res], 2),
          "velocity error (%)", np.round([100 * r["vel_%s" % name] for r in res], 2))
    print("   120 km, 50/90/99/100%% of the particles (km): %s" % np.round(res[2]["pct_%s_1" % name], 1))
AL = dict(ha="center", va="bottom", rotation_mode="anchor")      # labels along the lines
ax.plot(h, h, color=INK2, lw=0.6, ls=(0, (4, 2)))
ax.text(215, 247, "Cell spacing", fontsize=7, color=INK2, rotation=22.4, **AL)
ax.text(150, 45, "Flux-matched (ours)", fontsize=7, color=INK, rotation=31.4, **AL)
ax.text(205, 6.6, "Interpolated (control)", fontsize=7, color=INK, rotation=39.4, ha="center", va="top", rotation_mode="anchor")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(52, 560)
ax.set_ylim(0.5, 900)
ax.set_xticks([60, 120, 240, 480])
ax.set_xticklabels(["60", "120", "240", "480"])
ax.set_yticks([1, 10, 100])
ax.set_yticklabels(["1", "10", "100"])
ax.xaxis.set_minor_locator(plt.NullLocator())
ax.yaxis.set_minor_locator(plt.NullLocator())
ax.set_xlabel("Cell spacing (km)", labelpad=1)
ax.set_ylabel("Error after 12 days (km)", labelpad=1)
ax.grid(color=GRID, lw=0.35)
ax.set_axisbelow(True)
fig.savefig(FIG / "vel_reconstruction.pdf")
fig.savefig(PREV / "vel_reconstruction.png", dpi=270)
