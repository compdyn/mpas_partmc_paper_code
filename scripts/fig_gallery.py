#!/usr/bin/env python3
"""Gallery of one moment of the simulation: four properties computed from the particles of each column.

  python fig_gallery.py        (reads ../data/y2_columns_jul.npz from history_data.py and the land mask of
                                large/y2_annual.npz; writes ../figures/gallery.pdf)

The color of a map shows the property, and the logarithm of the burden that it refers to sets how far the color fades to
a pale tint, so that plumes stand out and the values of nearly clean air do not. All ranges are percentiles over the
columns of this snapshot; the columns have nearly equal areas.
"""
from datetime import datetime, timedelta

import numpy as np
from matplotlib.colors import LogNorm, Normalize, to_rgb
from matplotlib.cm import ScalarMappable
from scipy.spatial import cKDTree

from plotlib import CHI, REGION, SPECIES as SPC, DATA, FIG, INK2, PREV, hues, plain, plt

d = np.load(DATA / "y2_columns_jul.npz")
V = {str(n): d["col"][:, i].astype(float) for i, n in enumerate(d["names"])}
origin, lat, lon = d["bc_origin"].astype(float), d["lat"], d["lon"]
when = datetime(2000, 1, 1) + timedelta(seconds=float(d["time"]))
ann = np.load(DATA / "large/y2_annual.npz")
assert np.allclose(np.radians(ann["lat"]), lat, atol=1e-4)
land_c = ann["land"].astype(float)

W, H = 1440, 720
cells = np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))
tree = cKDTree(cells)
lo = (np.arange(W) + 0.5) / W * 2 * np.pi - np.pi
la = (np.arange(H) + 0.5) / H * np.pi - np.pi / 2
LO, LA = np.meshgrid(lo, la)
pix = np.column_stack((np.cos(LA).ravel() * np.cos(LO).ravel(), np.cos(LA).ravel() * np.sin(LO).ravel(),
                       np.sin(LA).ravel()))
DIST, IDX = tree.query(pix, k=7, workers=-1)
SPACING = np.sqrt(4 * np.pi / len(lat))
NBR = tree.query(cells, k=7)[1]


def img(field, sigma=0.6):
    w = np.exp(-(DIST / (sigma * SPACING)) ** 2)
    w /= w.sum(1, keepdims=True)
    return (field[IDX] * w).sum(1).reshape(H, W)


def ramp(x, lo, hi):
    return np.clip((x - lo) / (hi - lo), 0, 1)


def fade(rgb, al):
    """Colors on white; the palest tint that is drawn is 15% of the color."""
    al = 0.15 + 0.85 * al[..., None] ** 0.8
    return rgb * al + 1 - al


LAND = img(land_c)


def span(b, p0, p1):
    """Percentiles p0 and p1 of log10 of a burden."""
    return np.percentile(np.log10(np.maximum(b, 1e-30)), [p0, p1])


SUB = sum(V["msub_" + n] for n in ("bc", "dust", "seasalt", "pom", "soa", "sia"))
OP_BC, OP_SUB = span(V["m_bc"], 3, 97), span(SUB, 3, 97)

SPECIES = [("Black carbon", "m_bc", SPC["bc"], 0.6, 1),
           ("Dust", "m_dust", SPC["dust"], 2.0, 7),
           ("Sea salt", "m_seasalt", SPC["seasalt"], 0.8, 7),
           ("Sulfate, nitrate, ammonium", "msub_sia", SPC["sulfate"], 0.6, 1)]


def species():
    """Colors mixed in linear light by a high power of the opacities, so that the largest species sets the hue."""
    al = []
    for n, (name, v, c, sg, md) in enumerate(SPECIES):
        b = V[v]
        if md > 1:
            b = np.median(b[NBR[:, :md]], axis=1)
        al.append(ramp(np.log10(np.maximum(img(b, sg), 1e-30)), *span(V[v], 50, 99)) ** 1.5)
    al = np.stack(al, -1)
    w = al**6 / np.maximum((al**6).sum(-1, keepdims=True), 1e-30)
    mix = (w @ np.array([to_rgb(s[2]) for s in SPECIES]) ** 2.2) ** (1 / 2.2)
    op = 1 - np.prod(1 - al, -1)[..., None]
    return mix * op + 1 - op


def ratio(num, den, vr, cmap, log, arange, opac=None, gamma=1.0, one_minus=False):
    n, dn = img(num), img(den)
    val = n / np.maximum(dn, 1e-30)
    if one_minus:
        val = 1 - val
    x = ramp(np.log10(np.maximum(val, 1e-30)), np.log10(vr[0]), np.log10(vr[1])) if log else ramp(val, *vr)
    al = ramp(np.log10(np.maximum(dn if opac is None else img(opac), 1e-30)), *arange) ** gamma
    return fade(cmap(x)[..., :3], al)


def chi():
    ms = np.stack([img(V[n]) for n in ["msub_bc", "msub_dust", "msub_seasalt", "msub_pom", "msub_soa", "msub_sia"]])
    mh = img(V["mh_a"]); mt = np.maximum(ms.sum(0), 1e-30); p = ms / mt
    hg = -np.where(p > 0, p * np.log(np.maximum(p, 1e-300)), 0).sum(0)
    da, dg = np.exp(mh / mt), np.exp(hg)
    val = np.where(dg > 1.0001, (da - 1) / np.maximum(dg - 1, 1e-9), np.nan)
    al = ramp(np.log10(mt), *OP_SUB) ** 1.2
    al = np.where(np.isfinite(val), al, 0)
    return fade(CM["chi"](np.nan_to_num(ramp(val, 0, 1)))[..., :3], al)


ORIG = ["Other and ocean", "North America", "Europe", "Russia and northern Asia", "East Asia", "South Asia",
        "Southeast Asia and Oceania", "Middle East and central Asia", "Africa", "Central and South America", "Arctic"]


def region():
    """Region colors mixed in linear light, weighted by the cube of the BC burden from each region."""
    f = np.stack([img(origin[:, k]) for k in range(11)], -1)
    w = f**3 / np.maximum((f**3).sum(-1, keepdims=True), 1e-300)
    mix = (w @ np.array([to_rgb(REGION[n]) for n in ORIG]) ** 2.2) ** (1 / 2.2)
    return fade(mix, ramp(np.log10(np.maximum(f.sum(-1), 1e-30)), *OP_BC))


CM = {"age": hues((0.74, 0.17, 65), (0.66, 0.21, 35), (0.55, 0.22, 0), (0.45, 0.20, -45), (0.38, 0.17, -85)),
      "chi": CHI}
AGE = (1, 100)
PANELS = [("Column burden of four species", species(), None, None),
          ("Where the black carbon was emitted", region(), None, None),
          ("Mean age of the black carbon (days)", ratio(V["mage_bc"], V["m_bc"], AGE, CM["age"], True, OP_BC),
           CM["age"], LogNorm(*AGE)),
          (r"Mixing state index $\chi_\mathrm{a}$ of the submicron aerosol (%)", chi(), CM["chi"], Normalize(0, 100))]
SHORT = [("North America", 1), ("Europe", 2), ("Russia, N. Asia", 3), ("Middle East, C. Asia", 7), ("East Asia", 4), ("South Asia", 5),
         ("SE Asia, Oceania", 6), ("Africa", 8), ("C. and S. America", 9)]

HT = 4.08
fig = plt.figure(figsize=(5.5, HT))
MW, MH, X, Y = 0.48, 0.48 * 5.5 * 0.4867 / HT, (0.01, 0.51), (0.592, 0.092)
lon_e, lat_e = np.linspace(-np.pi, np.pi, W + 1), np.linspace(-np.pi / 2, np.pi / 2, H + 1)


def key(items, x0, y0, dx, dy):
    """Color key in rows of len(dx) + 1 items."""
    for j, (name, c) in enumerate(items):
        row, k = divmod(j, len(dx) + 1)
        x, y = x0 + sum(dx[:k]), y0 - row * dy
        fig.patches.append(plt.Rectangle((x, y - 0.009), 0.012, 0.018, color=c, lw=0, transform=fig.transFigure))
        fig.text(x + 0.017, y, name, fontsize=7, va="center", color=INK2)


for k, (title, im, cm, norm) in enumerate(PANELS):
    r, c = divmod(k, 2)
    ax = fig.add_axes([X[c], Y[r], MW, MH], projection="equal_earth")
    ax.pcolormesh(lon_e, lat_e, np.clip(im, 0, 1), rasterized=True, shading="flat")
    cs = ax.contour(lo, la, LAND, levels=[0.5], colors="#444444", linewidths=0.25)
    cs.set_rasterized(True)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.3)
    ax.set_title("(%s) %s" % ("abcd"[k], title), loc="left", pad=4)
    if k == 0:
        key([(s[0], s[2]) for s in SPECIES], X[c] + 0.03, Y[r] - 0.022, [0.20], 0.034)
    elif k == 1:
        key([(n, REGION[ORIG[j]]) for n, j in SHORT], X[c], Y[r] - 0.022, [0.185, 0.135], 0.032)
    else:
        cb = fig.colorbar(ScalarMappable(norm, cm), cax=fig.add_axes([X[c] + 0.06, Y[r] - 0.034, MW - 0.12, 0.018]), orientation="horizontal")
        cb.outline.set_linewidth(0.3)
        cb.ax.tick_params(labelsize=7, length=1.5)
        if isinstance(norm, LogNorm):
            t = [v for e in range(-1, 3) for v in (10.0**e, 3 * 10.0**e) if norm.vmin * 0.999 <= v <= norm.vmax * 1.001]
            cb.set_ticks(t)
            cb.set_ticklabels([plain(v) for v in t])
            cb.ax.minorticks_off()
fig.text(0.5, 0.985, "%s UTC. Paler colors: less aerosol in the column." % when.strftime("%-d %B %Y, %H:%M"), ha="center", va="center",
         fontsize=7, color=INK2)
fig.savefig(FIG / "gallery.pdf", dpi=300)
fig.savefig(PREV / "gallery.png", dpi=230)
print("moment", when, "UTC")
age = V["mage_bc"] / V["m_bc"]
print("BC age (days), percentiles 1, 5, 50, 95, 99 of the columns:", np.round(np.percentile(age, [1, 5, 50, 95, 99]), 1),
      "weighted by BC:", [round(float(np.sort(age)[np.searchsorted(np.cumsum(V["m_bc"][np.argsort(age)]) / V["m_bc"].sum(), q)]), 1)
                          for q in (0.01, 0.05, 0.5, 0.95, 0.99)])
for name, v in [(s[0], s[1]) for s in SPECIES]:
    print("range of %s (log10): %.2f to %.2f" % (name, *span(V[v], 50, 99)))
print("opacity ranges (log10): BC %.2f to %.2f, submicron %.2f to %.2f" % (*OP_BC, *OP_SUB))


def box(name, a0, a1, o0, o1):
    """Column means over a box, for the text: age and origin of the BC, mixing state index, submicron composition."""
    x, y = np.degrees(lat), (np.degrees(lon) + 180) % 360 - 180
    s = (x >= a0) & (x < a1) & (y >= o0) & (y < o1)
    m = np.stack([V["msub_" + g][s] for g in ("bc", "dust", "seasalt", "pom", "soa", "sia")])
    p = m / m.sum(0)
    h = -np.where(p > 0, p * np.log(np.maximum(p, 1e-300)), 0).sum(0)
    ch = (np.exp(V["mh_a"][s] / m.sum(0)) - 1) / (np.exp(h) - 1)
    o = 100 * origin[s].sum(0) / origin[s].sum()
    print("%-36s BC age %.1f d, chi_a %.0f%%, BC from Africa %.0f%%, Central and South America %.0f%%; submicron dry mass (%%): %s"
          % (name, V["mage_bc"][s].sum() / V["m_bc"][s].sum(), 100 * (ch * m.sum(0)).sum() / m.sum(), o[8], o[9],
             ", ".join("%s %.0f" % (g, v) for g, v in zip(("BC", "dust", "sea salt", "POM", "SOA", "inorganic"), 100 * m.sum(1) / m.sum()))))


box("central Africa", -12, 0, 15, 28)
box("tropical Atlantic", -5, 8, -25, -15)
box("off northeastern South America", 0, 10, -50, -40)
