#!/usr/bin/env python3
"""Figures of Section 5 from the source label, the time of emission and the composition of the particles.

  python fig_history.py ANNUAL.npz     (ANNUAL.npz from y2_reduce.py, for the mesh; ../data/y2_history.npz and
                                        ../data/y2_places_jul.npz from history_data.py)

Writes pies.pdf, ccn_origin.pdf, footprints.pdf, carriers.pdf and aging.pdf, and prints the numbers of the text.
"""
import sys

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Wedge
from plotlib import DASH, DATA, FIG, FIRES, INK, INK2, PREV, REGION, SECTORS, SEQ, SPECIES, load_annual, log_ticks, plt

an, _, mesh = load_annual(sys.argv[1])
A = an["area"] / an["area"].sum()
z = np.load(DATA / "y2_history.npz")
REC = [str(x) for x in z["receptors"]]
ORIG = ["Other and ocean", "North America", "Europe", "Russia and northern Asia", "East Asia", "South Asia",
        "Southeast Asia and Oceania", "Middle East and central Asia", "Africa", "Central and South America", "Arctic"]
KIND = {6: "Energy and industry", 5: "Transport", 8: "Buildings", 7: "Fuel production", 9: "Shipping",
        10: "Agriculture and waste", 11: "Fires", 4: "Sea salt", 12: "Dust", 0: "Unknown"}
KCOL = dict(zip(KIND, SECTORS + [FIRES, SPECIES["seasalt"], SPECIES["dust"], "#FFFFFF"]))


def save(fig, name):
    fig.savefig(FIG / (name + ".pdf"), dpi=400)
    fig.savefig(PREV / (name + ".png"), dpi=230)
    plt.close(fig)


# ---- the computational particles of four columns, as pie charts
p = np.load(DATA / "y2_places_jul.npz")
SP = [str(x) for x in p["spec"]]
DENS = np.array([1800, 1800, 2200, 1800, 1800] + [1400] * 8 + [2600, 2200, 2600, 2600, 1000, 1800.0])
GROUPS = [("bc", ["BC"], "Black carbon"), ("organic", ["OC"] + SP[5:13], "Organic matter"),
          ("sulfate", ["SO4", "NO3", "NH4", "MSA"], "Sulfate, nitrate, ammonium"),
          ("dust", ["OIN", "CO3", "Ca"], "Dust"), ("seasalt", ["Na", "Cl"], "Sea salt")]
XL, WIDTH, HEIGHT = (-2.02, 1.38), 2.42, 2.22
YS = (XL[1] - XL[0]) / WIDTH * HEIGHT / 1.06          # height axis in the units of the diameter axis, for round circles
fig = plt.figure(figsize=(5.5, 5.72))
for i, (n, t) in enumerate([("Central_Europe", "Central Europe"), ("Central_Africa", "Central Africa"),
                            ("Southern_Ocean", "Southern Ocean"), ("Tropical_Atlantic", "Tropical Atlantic")]):
    ax = fig.add_axes([(0.42 + 2.62 * (i % 2)) / 5.5, (5.72 - 0.2 - HEIGHT - 2.58 * (i // 2)) / 5.72, WIDTH / 5.5, HEIGHT / 5.72])
    a = p[n].astype(float)
    m = a[:, 6:25]
    x = np.log10((6 * (m / DENS).sum(1) / np.pi) ** (1 / 3) * 1e6)
    y = a[:, 2] / 1000
    f = np.column_stack([m[:, [SP.index(s) for s in g[1]]].sum(1) for g in GROUPS])
    f /= f.sum(1, keepdims=True)
    show = np.where(y < 1)[0]
    for j in show[np.argsort(-x[show])]:                # small particles on top
        r, th = 0.030 + 0.026 * (x[j] + 2), 90
        for (k, _, _), q in zip(GROUPS, f[j]):
            if q > 0.004:
                ax.add_patch(Wedge((x[j], y[j] * YS), r, th, th + 360 * q, fc=SPECIES[k], lw=0, clip_on=False))
                th += 360 * q
        ax.add_patch(Circle((x[j], y[j] * YS), r, fill=False, ec="white", lw=0.25, clip_on=False))
    ax.set_xlim(*XL)
    ax.set_ylim(-0.03 * YS, 1.03 * YS)
    ax.set_title("(%s) %s" % ("abcd"[i], t), loc="left", pad=3)
    ax.set_xticks([-2, -1, 0, 1], ["0.01", "0.1", "1", "10"])
    ax.set_yticks([0, YS / 2, YS], ["0", "0.5", "1"] if i % 2 == 0 else [])
    if i > 1:
        ax.set_xlabel("Dry diameter (µm)")
    if i % 2 == 0:
        ax.set_ylabel("Height (km)")
    print("pies %-18s %d particles below 1 km" % (t, len(show)))
fig.legend(handles=[Patch(fc=SPECIES[g[0]], label=g[2]) for g in GROUPS], loc="lower center", ncol=5, columnspacing=1.0,
           handlelength=1, borderaxespad=0.1)
save(fig, "pies")

# ---- where the CCN come from: source, region of emission and time since emission
app = z["app"].astype(float)
AGES = ["Less than 6 h", "6 h to 1 d", "1 to 3 d", "3 to 7 d", "7 to 14 d", "14 to 30 d", "More than 30 d"]
ROWS = ["East Asia", "South Asia", "Europe", "eastern North America", "central Africa", "Amazon", "North Atlantic", "North Pacific",
        "tropical Pacific", "Southern Ocean", "Arctic", "Antarctica"]
fig, axs = plt.subplots(1, 3, figsize=(5.5, 4.0), sharey=True)
fig.subplots_adjust(left=0.168, right=0.985, top=0.95, bottom=0.40, wspace=0.13)
for i, r in enumerate(ROWS + ["global"]):
    x = app[REC.index(r)][..., 1].copy()
    print("CCN 0.3%% %-22s background %.2f%%" % (r, 100 * x[1].sum() / x.sum()), end=" ")
    x[1] = 0
    x *= 100 / x.sum()
    k, o, a = x.sum((1, 2)), x.sum((0, 2)), x.sum((0, 1))
    print("| " + ", ".join("%s %.0f" % (KIND[c][:9], k[c]) for c in KIND), "| " + ", ".join("%s %.0f" % ((ORIG + ["unknown"])[c][:9], o[c]) for c in range(12)),
          "| age " + " ".join("%.0f" % v for v in a))
    if r == "global":
        continue
    for ax, items in ((axs[0], [(k[c], KCOL[c]) for c in KIND]), (axs[1], [(o[ORIG.index(q)], REGION[q]) for q in REGION]),
                      (axs[2], [(v, SEQ(c)) for v, c in zip(a, np.linspace(0.12, 1, 7))])):
        left = 0
        for v, c in items:
            ax.barh(i, v, left=left, color=c, height=0.78, ec="white", lw=0.3)
            left += v
axs[0].set_yticks(range(12), [r[0].upper() + r[1:] if r[0] != "e" else "E. North America" for r in ROWS])
axs[0].invert_yaxis()
axs[0].set_ylim(11.55, -0.55)
KEYS = ([(KCOL[c], KIND[c]) for c in KIND if c not in (0, 12)], [(REGION[q], q) for q in REGION], [(SEQ(c), t) for c, t in zip(np.linspace(0.12, 1, 7), AGES)])
for ax, t, keys, x0 in zip(axs, ("(a) Source (%)", "(b) Region of emission (%)", "(c) Time since emission (%)"), KEYS, (0.0, -0.04, 0.12)):
    ax.set_title(t, loc="left", pad=3)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100], ["0", "50", "100"])
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Patch(fc=c, label=l) for c, l in keys], loc="upper left", bbox_to_anchor=(x0, -0.085), handlelength=1,
              labelspacing=0.22, borderaxespad=0, handletextpad=0.5)
save(fig, "ccn_origin")

# ---- the columns where the CCN over a region were emitted
fig = plt.figure(figsize=(5.5, 4.72))
for i, (r, f) in enumerate(zip([str(x) for x in z["foot_names"]], z["foot_ccn"].astype(float))):
    ax = fig.add_axes([0.005 + 0.5 * (i % 2), 0.712 - 0.293 * (i // 2), 0.49, 0.2505], projection="equal_earth")
    im = mesh.draw(ax, f / f.sum() / A, vmin=0.03, vmax=100, log=True)
    ax.set_title("(%s) CCN over %s" % ("abcdef"[i], {"North Atlantic": "the North Atlantic", "Arctic": "the Arctic", "Amazon": "the Amazon",
                 "Southern Ocean": "the Southern Ocean", "tropical Pacific": "the tropical Pacific"}.get(r, r)), loc="left", pad=3)
cb = fig.colorbar(im, cax=fig.add_axes([0.25, 0.082, 0.5, 0.013]), orientation="horizontal", extend="both")
log_ticks(cb, 0.03, 100)
cb.outline.set_linewidth(0.3)
cb.set_label("Emission of these CCN per area, relative to the global mean")
save(fig, "footprints")

# ---- which particles carry the sulfate and the nitrate: color of the largest carrier, paler if its share is small
car = z["carrier"].astype(float)
CLASS = [("Anthropogenic", [5, 6, 7, 8, 9, 10], SECTORS[1]), ("Fires", [11], FIRES), ("Sea salt", [4], SPECIES["seasalt"]),
         ("Dust", [12], SPECIES["dust"])]          # dust is nowhere the largest and is left out of the key
fig = plt.figure(figsize=(5.5, 1.72))
for i, t in enumerate(("Sulfate", "Nitrate")):
    x = np.stack([car[:, k, i].sum(1) for _, k, _ in CLASS], 1)
    sh = x / np.maximum(car[..., i].sum(1), 1e-300)[:, None]
    top, s = sh.argmax(1), sh.max(1)
    al = 0.25 + 0.75 * np.clip((s - 0.3) / 0.5, 0, 1)
    rgb = np.array([to_rgb(c) for _, _, c in CLASS])[top] * al[:, None] + 1 - al[:, None]
    ax = fig.add_axes([0.005 + 0.5 * i, 0.155, 0.49, 0.742], projection="equal_earth")
    mesh.draw(ax, np.zeros(len(top)), vmin=0, vmax=1)
    ax.collections[0].remove()
    ax.pcolormesh(mesh.lon_e, mesh.lat_e, np.stack([mesh.grid(rgb[:, c]) for c in range(3)], -1), rasterized=True, shading="flat", zorder=0)
    ax.set_title("(%s) %s" % ("ab"[i], t), loc="left", pad=3)
    print("carrier %s: area shares of the largest carrier" % t, {c[0]: round(float(100 * A[top == j].sum())) for j, c in enumerate(CLASS)},
          "largest share, area quartiles", np.round(np.percentile(s, [5, 25, 50, 75, 95]), 2))
    for r in ("global", "land", "ocean", "North Atlantic", "North Pacific", "tropical Pacific", "Southern Ocean"):
        q = app[REC.index(r)][..., 3 + i].sum((1, 2))
        print("   %-17s" % r, {c[0][:8]: round(100 * q[c[1]].sum() / q.sum()) for c in CLASS}, "of which shipping", round(100 * q[9] / q.sum()))
fig.legend(handles=[Patch(fc=c, label={"Anthropogenic": "Particles from anthropogenic sources", "Fires": "Particles from fires", "Sea salt": "Sea-salt particles"}[n]) for n, _, c in CLASS[:3]], loc="lower center", ncol=3, columnspacing=1.3, handlelength=1, borderaxespad=0.1)
save(fig, "carriers")

# ---- survival and change with age
fig = plt.figure(figsize=(5.5, 4.85))
# (a, b) from the records of all parents of the particles, three snapshots of December 2022 (analysis/y2_parents.py). Sources
# that vary much from day to day (fires, dust) would need more snapshots.
par = np.load(DATA / "y2_parents.npz")
ed = par["age"].astype(float)[:-1]
ed = np.concatenate([[0], ed[2:]])                      # whole days, because all snapshots are at the same time of the day
w, mid = np.diff(ed), (ed[1:] + ed[:-1]) / 2


def life(ax, y, c, label):
    y = np.concatenate([[y[0] + y[1]], y[2:-1]])
    y = 100 * y / w / (y[0] / w[0])
    ax.plot(mid, y, color=c)
    print("left %-28s" % label, " ".join("%.1f d: %.1f%%" % (d, np.exp(np.interp(d, mid, np.log(y)))) for d in (3.5, 7, 15.5, 32.5)))


ax = fig.add_axes([0.085, 0.615, 0.40, 0.34])
L = [(5, "Transport", SECTORS[1]), (9, "Shipping", SECTORS[4]), (6, "Energy and industry", SECTORS[0]), (8, "Buildings", SECTORS[2])]
for k, n, c in L:
    life(ax, par["bc"][1, 1, 0, k].astype(float).sum(0), c, "BC " + n)
ax.legend(handles=[Line2D([], [], color=c, label=n) for _, n, c in L], loc="lower left", handlelength=1.3, labelspacing=0.2, borderaxespad=0.2)
ax.set_title("(a) BC still in the air, by source (%)", loc="left", pad=3)
bx = fig.add_axes([0.585, 0.615, 0.40, 0.34])
L = [(2, "0.3 to 1 µm", SEQ(0.35)), (3, "1 to 2.5 µm", SEQ(0.62)), (4, "2.5 to 10 µm", SEQ(0.95))]
for i, n, c in L:
    life(bx, par["host"][1, 1, 0, i].astype(float), c, "sea salt " + n)
bx.legend(handles=[Line2D([], [], color=c, label=n) for _, n, c in L], loc="upper right", handlelength=1.3, labelspacing=0.2, borderaxespad=0.1)
bx.set_title("(b) Sea salt still in the air, by size (%)", loc="left", pad=3)
for q in (ax, bx):
    q.set_yscale("log")
    q.set_ylim(0.1, 130)
    q.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    q.set_xlim(0, 45)
    q.set_xticks([0, 10, 20, 30, 40])
    q.set_xlabel("Time since emission (days)", labelpad=1.5)

a = z["a15"].astype(float).copy()
a[-1] = 60
mid = (a[1:] + a[:-1]) / 2
W = 0.252
X = (0.062, 0.398, 0.733)
axs = [fig.add_axes([x, 0.24, W, 0.245]) for x in X]
b = z["bcage"].astype(float).sum(1)
for r in (2, 1, 3, 9, 8, 4, 5):
    y = 100 * b[r, :, 1] / b[r, :, 0]
    axs[0].plot(mid, y, color=REGION[ORIG[r]], label={3: "Russia and N. Asia", 9: "C. and S. America"}.get(r, ORIG[r]))
    print("BC inactive at 0.1%%, emitted in %-28s first %.0f%%, half of that after %.1f d; at 4.5 d %.0f%%"
          % (ORIG[r], y[0], np.interp(-y[0] / 2, -y, mid), np.interp(4.5, mid, y)))
y = 100 * b.sum(0)[:, 1] / b.sum(0)[:, 0]
print("BC inactive at 0.1%%, all: %s; half of the first after %.1f d" % (np.round(y).astype(int), np.interp(-y[0] / 2, -y, mid)))
sa, du = z["salt"].astype(float), z["dust"].astype(float)
OC = {"North Pacific": REGION["East Asia"], "North Atlantic": REGION["North America"], "tropical Atlantic": REGION["Africa"],
      "tropical Pacific": REGION["South Asia"], "Southern Ocean": REGION["Middle East and central Asia"]}
for r, c in OC.items():
    for i, ls in ((0, "-"), (1, DASH)):
        q = sa[REC.index(r), i]
        ok = q[:, 0] > 1e-3 * q[:, 0].max()
        y = 100 * (1 - q[:, 1] / np.maximum(q[:, 0], 1e-300))
        axs[1].plot(mid[ok], y[ok], color=c, ls=ls, label=r[0].upper() + r[1:] if i == 0 else None)
        print("chloride lost %-18s %s: all ages %.0f%%, at 4.5 d %.0f%%, at 12 d %.0f%%"
              % (r, ("< 1 um", "> 1 um")[i], 100 * (1 - q[:, 1].sum() / q[:, 0].sum()), np.interp(4.5, mid, y), np.interp(12, mid, y)))
q = du[REC.index("tropical Atlantic")].sum((0, 1))
print("dust > 1%% soluble, tropical Atlantic, all sizes and ages: %.0f%% of the number" % (100 * q[3] / q[5]))
q = z["dist"].astype(float)[:, :, 1].sum(0)
print("CCN 0.3% by distance (km) from the column of emission:", z["db"][:-1], np.round(100 * q / q.sum(), 1))
for r in ("Antarctica", "ocean"):
    print("chloride lost", r, np.round(100 * (1 - sa[REC.index(r)].sum(1)[:, 1] / sa[REC.index(r)].sum(1)[:, 0]), 1))
DC = {"East Asia": REGION["East Asia"], "South Asia": REGION["South Asia"], "Europe": REGION["Europe"], "global": INK,
      "tropical Atlantic": REGION["Africa"], "Sahara": SPECIES["dust"]}
for r, c in DC.items():
    q = du[REC.index(r)].sum(0)
    ok = q[:, 5] > 1e-3 * q[:, 5].max()
    y = 100 * q[:, 3] / np.maximum(q[:, 5], 1e-300)
    axs[2].plot(mid[ok], y[ok], color=c, label=r[0].upper() + r[1:])
    ym = 100 * q[:, 1] / np.maximum(q[:, 0], 1e-300)
    print("dust > 1%% soluble %-18s number at 0.75, 2.5, 4.5, 8.5 d: %s; mass %s" % (r, [round(float(np.interp(t, mid, y))) for t in (0.75, 2.5, 4.5, 8.5)],
          [round(float(np.interp(t, mid, ym))) for t in (0.75, 2.5, 4.5, 8.5)]))
for q, t in zip(axs, ("(c) BC not active at 0.1% (%)", "(d) Chloride lost (%)", "(e) Coated dust particles (%)")):
    q.set_title(t, loc="left", pad=3, x=-0.09)
    q.set_xscale("log")
    q.set_xlim(0.055, 50)
    q.set_xticks([0.1, 1, 10], ["0.1", "1", "10"])
    q.set_ylim(0, {"(c)": 79, "(d)": 79, "(e)": 102}[t[:3]])
    q.set_xlabel("Time since emission (days)", labelpad=1.5)
    h = q.get_legend_handles_labels()[0]
    if t[:3] == "(d)":
        h += [Line2D([], [], color=INK2, label="Below 1 µm"), Line2D([], [], color=INK2, ls=DASH, label="Above 1 µm")]
    q.legend(handles=h, loc="upper left", bbox_to_anchor=(0.0, -0.235), handlelength=1.6, labelspacing=0.2, borderaxespad=0)
save(fig, "aging")
c = z["coag"].astype(float)
print("coagulated at least once: all %.0f%%, by age" % (100 * (1 - c[:, 0].sum() / c.sum())), np.round(100 * (1 - c[:, 0] / c.sum(1))).astype(int))
sa, du = z["saltall"].astype(float).sum(0), z["dustall"].astype(float)
for r in ("ocean", "South China Sea", "Neumayer"):
    q = sa[REC.index(r)]
    print("chloride lost, all particles, %-16s below and above 1 um: %s %%" % (r, np.round(100 * (1 - q[:, 1] / q[:, 0]), 1)))
q = z["saltall"].astype(float)[[0, 1, 2, 30, 31, 32, 33, 34, 35], REC.index("South China Sea")].sum(0)  # snapshots of November to January
print("chloride lost, all particles, South China Sea, November to January, below and above 1 um: %s %%" % np.round(100 * (1 - q[:, 1] / q[:, 0]), 1))
for r in ("global", "tropical Atlantic"):
    q = du[REC.index(r)]
    print("dust > 1%% soluble, all particles, %-18s below and above 1 um: number %s, mass %s %%" % (r, np.round(100 * q[:, 3] / q[:, 5]), np.round(100 * q[:, 1] / q[:, 0])))
