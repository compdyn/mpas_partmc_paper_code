#!/usr/bin/env python3
"""Figure: global burdens from the clean start to the end of 2022, with the monthly means of CAM-chem
and MERRA-2 and the range and median of the AeroCom models.

  python fig_burden_series.py     (reads ../data/y2_budget.json, camchem_budget.csv, merra2_burden.csv)
"""
import csv
import json
from datetime import datetime, timedelta

import numpy as np
from matplotlib.lines import Line2D
from plotlib import CAMCHEM as CAM, MERRA as MER, MODEL, SPINUP, SPREAD, DATA, FIG, PREV, GRID, INK, INK2, panel_label, plt

b = json.load(open(DATA / "y2_budget.json"))
t = np.array(b["series"]["t"])
B = np.array(b["series"]["burden"]) / 1e9
dates = [datetime(2021, 10, 1) + timedelta(days=float(x)) for x in t]
cam = {}
for row in csv.DictReader(open(DATA / "camchem_budget.csv")):
    y, m = map(int, row["month"].split("-"))
    cam[(y, m)] = row
cm = sorted(k for k in cam if k >= (2021, 10))
cdate = [datetime(y, m, 15) for y, m in cm]
mer = {tuple(map(int, r["month"].split("-"))): r for r in csv.DictReader(open(DATA / "merra2_burden.csv"))}
# name, species of the simulation, columns of CAM-chem and of MERRA-2 with factor, AeroCom (min, median, max; Tg)
# from Gliss et al. (2021), and Bian et al. (2017) for nitrate and ammonium
panels = [("Sulfate", [2], ["SO4 global"], ("SO4", 1.0), (0.7, 1.8, 3.0)),
          ("Black carbon", [0], ["BC global"], ("BC", 1.0), (0.07, 0.13, 0.26)),
          ("Organic matter", [1, 5], ["POM global", "SOA global"], ("OC", 1.4), (0.8, 1.9, 3.0)),
          ("Dust", [7], ["DUST global"], ("DUST", 1.0), (5.7, 16.6, 22.3)),
          ("Sea salt", [6], ["SS global"], ("SS", 1.0), (2.5, 8.7, 26.4)),
          ("Nitrate", [3], None, None, (0.14, 0.60, 1.88)),
          ("Ammonium", [4], None, None, (0.17, 0.30, 0.75))]
# the simulation is the only colored line; the references are gray
AER = dict(color=SPREAD, lw=2.6)
fig, axs = plt.subplots(2, 4, figsize=(5.5, 2.6), sharex=True)
xa = datetime(2023, 2, 10)
for k, (ax, (name, i, ckey, mkey, ac)) in enumerate(zip(axs.ravel(), panels)):
    ax.axvspan(datetime(2021, 10, 1), datetime(2022, 1, 1), color=SPINUP, lw=0)
    # the references are drawn over the simulation, so that they stay visible where they agree with it
    ax.plot(dates, B[:, i].sum(axis=1), color=MODEL, lw=1.5, zorder=2)
    if ckey:
        ax.plot(cdate, [sum(float(cam[c][q]) for q in ckey) for c in cm], zorder=3, **CAM)
    if mkey:
        ax.plot(cdate, [mkey[1] * float(mer[c][mkey[0]]) for c in cm], zorder=4, **MER)
    ax.plot([xa, xa], [ac[0], ac[2]], solid_capstyle="butt", **AER)
    ax.plot(xa, ac[1], "_", color=INK, ms=4.5, mew=0.9)
    ax.set_ylim(0, 4.8 if k == 0 else None)
    ax.set_title(name, loc="left", pad=2.2)
    ax.grid(axis="y", color=GRID, lw=0.35)
    ax.set_xlim(datetime(2021, 9, 12), datetime(2023, 3, 1))
    ax.set_xticks([datetime(2021, 10, 1), datetime(2022, 1, 1), datetime(2022, 4, 1), datetime(2022, 7, 1),
                   datetime(2022, 10, 1), datetime(2023, 1, 1)])
    ax.set_xticklabels(["Oct", "Jan\n2022", "", "Jul", "", "Jan"])
    ax.tick_params(labelbottom=k >= 3)
    if k % 4 == 0:
        ax.set_ylabel("Burden (Tg)")
    if k == 0:
        ax.text(datetime(2021, 11, 16), 4.65, "Spin-up", color=INK2, fontsize=7, ha="center", va="top", rotation=90)
leg = axs[1, 3]
leg.axis("off")
h = [Line2D([], [], color=MODEL, lw=1.5), Line2D([], [], **CAM), Line2D([], [], **MER),
     (Line2D([], [], **AER), Line2D([], [], color=INK, marker="|", ms=4.5, mew=0.9, lw=0))]
leg.legend(h, ["MPAS-PartMC", "CAM-chem", "MERRA-2", "AeroCom range\nand median"], loc="center left", bbox_to_anchor=(-0.12, 0.5),
           labelspacing=0.9)
fig.tight_layout(w_pad=0.8, h_pad=0.8)
fig.savefig(FIG / "burden_series.pdf")
fig.savefig(PREV / "burden_series.png", dpi=270)
