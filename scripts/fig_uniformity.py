#!/usr/bin/env python3
"""Particle number after five days in the global model for a population that starts uniform.

  python fig_uniformity.py   (reads ../data/uniformity/maps_day5.npz from uniformity_maps.py;
                              writes ../figures/uniformity.pdf)

The time series and the variants with substeps are printed by uniformity.py.
"""
import numpy as np

from plotlib import CONTROL, DATA, DIV, FIG, GRID, INK, INK2, MODEL, PREV, Mesh, plt

d = np.load(DATA / "uniformity" / "maps_day5.npz")
mesh = Mesh(np.degrees(d["lat"]), (np.degrees(d["lon"]) + 180) % 360 - 180, d["land"])
fig = plt.figure(figsize=(5.5, 1.62))
W, L = 0.355, 60
for k, (n, title) in enumerate((("int", "Interpolated winds (control)"), ("fm1", "Flux-matched (our scheme)"))):
    ax = fig.add_axes([0.004 + k * (W + 0.012), 0.235, W, 0.62], projection="equal_earth")
    im = mesh.draw(ax, d["map_" + n], cmap=DIV, vmin=-L, vmax=L)
    fig.text(0.012 + k * (W + 0.012), 0.905, "(%s) %s" % ("ab"[k], title), fontsize=7.5)
    print(n, "map, 1/10/50/90/99/100% of the columns", np.round(np.percentile(d["map_" + n], [1, 10, 50, 90, 99, 100]), 1))
cax = fig.add_axes([0.215, 0.185, 0.30, 0.032])
cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both")
cb.set_ticks([-60, -30, 0, 30, 60])
cb.set_ticklabels(["\u221260", "\u221230", "0", "+30", "+60"])
cb.outline.set_linewidth(0.3)
cb.ax.tick_params(length=1.5, pad=1.5)
cb.set_label("Error of the particle number in the lowest layer (%)", labelpad=1)
ax = fig.add_axes([0.80, 0.235, 0.19, 0.62])
z = (d["z"] - d["z"][0] + d["dz01"] / 2) / 1000
ax.axvline(0, color="#8a8a8a", lw=0.45)
for n, c in (("int", CONTROL), ("fm1", MODEL)):
    ax.plot(d["prof_" + n], z, color=c, lw=1.3, marker="o", ms=1.8)
    print(n, "layers (%)", np.round(d["prof_" + n][:12], 2), "at heights (km)", np.round(z[:12], 2))
ax.set_ylim(0, 3)
ax.set_xlim(-3, 20)
ax.set_xticks([0, 10, 20])
ax.set_yticks([0, 1, 2, 3])
ax.set_xlabel("Error (%)", labelpad=1)
ax.set_ylabel("Height (km)", labelpad=2)
fig.text(0.752, 0.905, "(c) Global mean", fontsize=7.5)
ax.text(5.2, 0.52, "Interpolated\n(control)", fontsize=7, color=INK, va="center")
ax.text(1.3, 1.9, "Flux-matched\n(ours)", fontsize=7, color=INK, va="center")
ax.grid(color=GRID, lw=0.35)
ax.set_axisbelow(True)
fig.savefig(FIG / "uniformity.pdf")
fig.savefig(PREV / "uniformity.png", dpi=270)
