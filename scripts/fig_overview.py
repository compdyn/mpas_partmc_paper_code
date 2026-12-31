#!/usr/bin/env python3
"""Overview of the model (schematic): mesh and particles on the globe, and one grid cell enlarged.

  python fig_overview.py     (reads ../data/y2_wind700_jul.npz, ../data/land_mask.png and the cell
                              positions of large/y2_annual.npz; writes ../figures/overview.pdf)

The wind is the 700 hPa wind of the simulation on 5 July 2022, 12 UTC (diag file of segment y2_28),
held fixed in time. The mesh drawn is a coarse icosahedral Voronoi mesh (1,002 cells; the simulation
has 40,962). The coastlines are Natural Earth 1:10m land (data/land_mask.png, a 2880 x 1440 mask).
The particles are drawn for illustration: random positions, tails along the fixed wind. Panel (b)
applies the flux-matched reconstruction of the paper to the highlighted cell, with the edge fluxes of
that wind, and the tails in (b) are paths in the reconstructed field.
"""
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import ConnectionPatch, Polygon, Wedge
from PIL import Image
from scipy.spatial import SphericalVoronoi, cKDTree

from plotlib import MODEL, SPECIES, DATA, FIG, INK, INK2, PREV, plt

rng = np.random.default_rng(5)
C_VEL = MODEL
OCEAN, LANDC, EDGE = "#eaf1f8", "#ece7da", "#9eabb9"
# particle types: color, name
TYPES = [(SPECIES["bc"], "black carbon"), (SPECIES["dust"], "dust"), (SPECIES["seasalt"], "sea salt"),
         (SPECIES["sulfate"], "sulfate"), (SPECIES["organic"], "organic")]


# ---------------------------------------------------------------- mesh
def icosahedral(n):
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7),
         (9, 8, 1)]
    pts = []
    for a, b, c in f:
        for i in range(n + 1):
            for j in range(n + 1 - i):
                pts.append((i * v[a] + j * v[b] + (n - i - j) * v[c]) / n)
    p = np.array(pts)
    p /= np.linalg.norm(p, axis=1)[:, None]
    _, idx = np.unique(np.round(p, 6), axis=0, return_index=True)
    return p[np.sort(idx)]


P = icosahedral(10)
sv = SphericalVoronoi(P)
sv.sort_vertices_of_regions()
ann = np.load(DATA / "large/y2_annual.npz")
la, lo = np.radians(ann["lat"]), np.radians(ann["lon"])
fine = np.column_stack((np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)))
MASK = np.asarray(Image.open(DATA / "land_mask.png"), float) / 255          # row 0 at the north pole, lon from -180
wnd = np.load(DATA / "y2_wind700_jul.npz")
ftree = cKDTree(fine)


def is_land(x):
    lon, lat = np.arctan2(x[..., 1], x[..., 0]), np.arcsin(np.clip(x[..., 2], -1, 1))
    i = np.clip(((np.pi / 2 - lat) / np.pi * MASK.shape[0]).astype(int), 0, MASK.shape[0] - 1)
    j = np.clip(((lon + np.pi) / (2 * np.pi) * MASK.shape[1]).astype(int), 0, MASK.shape[1] - 1)
    return MASK[i, j]


def wind3(x):
    """Wind (m/s) as a 3-D vector tangent to the unit sphere, by inverse-distance weights of 4 cells."""
    d, idx = ftree.query(x, k=4)
    w = 1 / np.maximum(d, 1e-9) ** 2
    w /= w.sum(-1, keepdims=True)
    u, v = (wnd["u"][idx] * w).sum(-1), (wnd["v"][idx] * w).sum(-1)
    east = np.cross([0, 0, 1.0], x); east /= np.maximum(np.linalg.norm(east, axis=-1, keepdims=True), 1e-9)
    north = np.cross(x, east)
    return u[..., None] * east + v[..., None] * north


def move(x, dt):
    """Midpoint step along the wind; dt in units of (earth radius) / (m/s)."""
    xm = x + 0.5 * dt * wind3(x); xm /= np.linalg.norm(xm, axis=-1, keepdims=True)
    xn = x + dt * wind3(xm)
    return xn / np.linalg.norm(xn, axis=-1, keepdims=True)

# view: rotation that brings (lat0, lon0) to the front (+z toward the reader, x right, y up)
lat0, lon0 = np.radians(48.0), np.radians(-92.0)
ez = np.array([np.cos(lat0) * np.cos(lon0), np.cos(lat0) * np.sin(lon0), np.sin(lat0)])
ex = np.array([-np.sin(lon0), np.cos(lon0), 0.0])
ey = np.cross(ez, ex)
ROT = np.stack([ex, ey, ez])


def view(x):
    return x @ ROT.T


# ---------------------------------------------------------------- figure
fig = plt.figure(figsize=(5.5, 2.79))
axg = fig.add_axes([0.005, 0.03, 0.455, 0.90]); axg.set_aspect("equal"); axg.axis("off")
axg.set_xlim(-1.03, 1.03); axg.set_ylim(-1.03, 1.03)

# true coastlines as an image of the visible hemisphere
NP = 1100
gx, gy = np.meshgrid(np.linspace(-1, 1, NP), np.linspace(1, -1, NP))
r2 = gx ** 2 + gy ** 2
gz = np.sqrt(np.clip(1 - r2, 0, 1))
lm = is_land(np.stack([gx, gy, gz], -1) @ ROT)
img = np.ones((NP, NP, 4))
img[..., :3] = np.array(to_rgb(OCEAN)) + lm[..., None] * (np.array(to_rgb(LANDC)) - np.array(to_rgb(OCEAN)))
img[..., 3] = r2 <= 1
axg.imshow(img, extent=[-1, 1, -1, 1], zorder=0, interpolation="bilinear")
cs = axg.contour(gx[0], gy[:, 0], np.where(r2 < 0.995, lm, np.nan), levels=[0.5], colors="#a79f8c", linewidths=0.3, zorder=1)
cs.set_rasterized(True)

polys, vis = [], []
for k, reg in enumerate(sv.regions):
    q = view(sv.vertices[reg])
    if view(P[k])[2] > 0.06:
        polys.append(q[:, :2]); vis.append(k)
axg.add_collection(PolyCollection(polys, facecolors="none", edgecolors=EDGE, linewidths=0.25, zorder=2))
axg.add_patch(plt.Circle((0, 0), 1.0, fc="none", ec="#7c8896", lw=0.5, zorder=6))

# particles with tails: paths over the preceding TAIL hours in the fixed wind
N, NT, TAIL = 520, 30, 40.0
DT = TAIL * 3600 / NT / 6.371e6
x = rng.normal(size=(4 * N, 3)); x /= np.linalg.norm(x, axis=1)[:, None]
x = x[view(x)[:, 2] > 0.1][:N]
on_land = is_land(x) > 0.5
typ = np.where(on_land, rng.choice([0, 1, 3, 4], len(x), p=[0.3, 0.15, 0.25, 0.3]),
               rng.choice([2, 3, 0], len(x), p=[0.6, 0.3, 0.1]))
track = [x]
for _ in range(NT):
    track.append(move(track[-1], -DT))
track = view(np.array(track))                       # (NT+1, N, 3), index 0 is the head
segs, lws, rgba = [], [], []
for i in range(track.shape[1]):
    c = to_rgb(TYPES[typ[i]][0])
    for s in range(NT):
        if track[s, i, 2] > 0.03 and track[s + 1, i, 2] > 0.03:
            f = 1 - s / NT
            segs.append(track[[s, s + 1], i, :2]); lws.append(0.2 + 0.7 * f); rgba.append(c + (0.85 * f ** 1.3,))
axg.add_collection(LineCollection(segs, linewidths=lws, colors=rgba, capstyle="butt", zorder=3))
axg.scatter(track[0, :, 0], track[0, :, 1], s=3, c=[TYPES[t][0] for t in typ], zorder=4, linewidths=0)
fig.text(0.02, 0.945, "(a) Particles move with the air over the MPAS mesh", fontsize=7.5, va="baseline")


# ---------------------------------------------------------------- (b) one cell
def cell_geometry(k):
    c3 = P[k]
    e1 = ex - (ex @ c3) * c3; e1 /= np.linalg.norm(e1)                # to the right in the view of the globe
    e2 = np.cross(c3, e1)
    V3 = sv.vertices[sv.regions[k]]
    vert = np.column_stack(((V3 - c3) @ e1, (V3 - c3) @ e2))
    if vert[0, 0] * vert[1, 1] - vert[0, 1] * vert[1, 0] < 0:
        vert, V3 = vert[::-1], V3[::-1]
    a, b = vert, np.roll(vert, -1, 0)
    V3b = np.roll(V3, -1, 0)
    F = np.zeros(len(vert))
    for wq, sq in ((1 / 6, 0.0), (4 / 6, 0.5), (1 / 6, 1.0)):          # Simpson's rule along each edge
        xq = (1 - sq) * V3 + sq * V3b; xq /= np.linalg.norm(xq, axis=1)[:, None]
        m3 = wind3(xq)
        m2 = np.column_stack((m3 @ e1, m3 @ e2))
        d = b - a
        F += wq * (m2[:, 0] * d[:, 1] - m2[:, 1] * d[:, 0])            # outward for counterclockwise vertices
    return vert, a, b, F


def reconstruct(k):
    vert, a, b, F = cell_geometry(k)
    n = len(vert)
    area = 0.5 * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    D = F.sum() / area.sum()
    g = np.zeros(n); g[1:] = np.cumsum(D * area - F)[:-1]
    w = 1 / np.hypot(*a.T)
    g -= (g * w).sum() / w.sum()
    return vert, a, b, F, g, area, n


def unevenness(k):
    """Largest departure of the reconstructed velocity in the six triangles from its mean, relative
    to the mean; infinite unless the flow goes from left to right at a fair speed."""
    vert, a, b, F, g, area, n = reconstruct(k)
    cen = (a + b) / 3                                   # centroids of the six triangles
    m = np.array([(F[i] * cen[i] + g[(i + 1) % n] * (cen[i] - a[i]) - g[i] * (cen[i] - b[i])) / (2 * area[i])
                  for i in range(n)])
    mean = m.mean(0)
    if np.hypot(*mean) < 8.0 or abs(np.arctan2(mean[1], mean[0])) > np.radians(12):
        return np.inf
    return np.hypot(*(m - mean).T).max() / np.hypot(*mean)


cand = [k for k in vis if len(sv.regions[k]) == 6 and np.hypot(*view(P[k])[:2]) < 0.5]
turn = [unevenness(k) for k in cand]
k0 = cand[int(np.argmin(turn))]
q0 = view(sv.vertices[sv.regions[k0]])[:, :2]
axg.add_patch(Polygon(q0, closed=True, fc="none", ec=INK, lw=1, zorder=7, joinstyle="round"))
vert, a, b, F, g, area, n = reconstruct(k0)
h = np.hypot(*a.T).mean()


def inside(r, shrink=1.0):
    d = b - a
    return np.all(d[:, 0] * (r[1] / shrink - a[:, 1]) - d[:, 1] * (r[0] / shrink - a[:, 0]) >= -1e-12)


def field(r):
    w1 = a[:, 0] * r[1] - a[:, 1] * r[0]
    w2 = r[0] * b[:, 1] - r[1] * b[:, 0]
    k = np.argmax(np.minimum(w1, w2)); kp = (k + 1) % n
    return (F[k] * r + g[kp] * (r - a[k]) - g[k] * (r - b[k])) / (2 * area[k])


def trace(r0, sgn, ds=0.004):
    out = [np.array(r0, float)]
    for _ in range(3000):
        r = out[-1]; m1 = field(r); m2 = field(r + 0.5 * sgn * ds * h * m1 / np.hypot(*m1))
        r = r + sgn * ds * h * m2 / np.hypot(*m2)
        if not inside(r):
            break
        out.append(r)
    return np.array(out)


def vec_arrow(ax, mid, v, color, lw, zorder, hs):
    L = np.hypot(*v); t = v / L; nn = np.array([-t[1], t[0]])
    Lh = min(hs, 0.6 * L); Wh = 0.42 * Lh; tip = mid + 0.5 * v
    ax.plot(*zip(mid - 0.5 * v, tip - 0.4 * Lh * t), color=color, lw=lw, solid_capstyle="butt", zorder=zorder)
    ax.add_patch(Polygon([tip, tip - Lh * t + Wh * nn, tip - 0.55 * Lh * t, tip - Lh * t - Wh * nn], closed=True,
                         fc=color, ec="none", zorder=zorder))


BW, BH = 0.335, 0.86
axb = fig.add_axes([0.455, 0.06, BW, BH]); axb.set_aspect("equal"); axb.axis("off")
axb.set_xlim(-1.32 * h, 1.32 * h); axb.set_ylim(-1.32 * h * BH * 2.79 / (BW * 5.5), 1.32 * h * BH * 2.79 / (BW * 5.5))
axb.add_patch(Polygon(vert, closed=True, fc="#f6f8fb", ec=INK, lw=1, joinstyle="round", zorder=1))
s = np.linspace(-h, h, 9)
Q = np.array([[xx, yy] for xx in s for yy in s if inside(np.array([xx, yy]), 0.90)])
M = np.array([field(q) for q in Q])
SC = 0.24 * h / np.hypot(*M.T).max()
for q, m in zip(Q, M):
    vec_arrow(axb, q, SC * m, C_VEL, 0.8, 2, 0.085 * h)
for k in range(n):
    mid = 0.5 * (a[k] + b[k]); d = b[k] - a[k]; nrm = np.array([d[1], -d[0]]) / np.hypot(*d)
    vec_arrow(axb, mid, 1.5 * SC * F[k] / np.hypot(*d) * nrm, INK, 1.2, 6, 0.11 * h)

SPEC = [SPECIES[k] for k in ("bc", "sulfate", "organic", "dust", "seasalt", "water")]       # BC, sulfate, organic, dust, sea salt, water
NAMES = ["Black carbon", "Sulfate", "Organic", "Dust", "Sea salt", "Water"]


def pie(ax, xy, r, fr):
    t0 = 90.0
    for c, f in zip(SPEC, fr):
        if f > 0:
            ax.add_patch(Wedge(xy, r, t0, t0 + 360 * f, fc=c, ec="white", lw=0.2, zorder=8)); t0 += 360 * f
    ax.add_patch(plt.Circle(xy, r, fc="none", ec="#555555", lw=0.3, zorder=9))


comp = [(0.55, 0.15, 0.3, 0, 0, 0), (0.1, 0.5, 0.2, 0, 0, 0.2), (0, 0.35, 0.15, 0, 0, 0.5), (0, 0.1, 0, 0.8, 0, 0.1),
        (0, 0.1, 0, 0, 0.5, 0.4), (0.3, 0.3, 0.3, 0, 0, 0.1), (0, 0.6, 0.3, 0, 0, 0.1), (0.8, 0, 0.2, 0, 0, 0),
        (0, 0.2, 0.6, 0, 0, 0.2), (0.15, 0.45, 0.2, 0, 0, 0.2)]
pos = np.array([[-0.48, 0.38], [0.08, 0.55], [0.52, 0.28], [-0.12, -0.05], [0.5, -0.3], [-0.55, -0.22], [0.12, -0.58],
                [-0.25, -0.5], [0.22, 0.12], [-0.25, 0.68]]) * h
rad = np.array([0.075, 0.10, 0.07, 0.15, 0.13, 0.085, 0.08, 0.055, 0.07, 0.065]) * h
for xy, r, fr in zip(pos, rad, comp):
    tail = trace(xy, -1)
    c = to_rgb(SPEC[int(np.argmax(fr[:5]))])
    m = len(tail) - 1
    if m > 1:
        axb.add_collection(LineCollection([tail[[j, j + 1]] for j in range(m)],
                                          linewidths=[0.4 + 1.6 * (1 - j / m) for j in range(m)],
                                          colors=[c + (0.15 + 0.75 * (1 - j / m),) for j in range(m)], capstyle="butt", zorder=4))
    pie(axb, xy, r, fr)
xb = fig.transFigure.inverted().transform(axb.transData.transform((vert[:, 0].min(), 0.0)))[0]
fig.text(xb, 0.945, "(b) One grid cell", fontsize=7.5, va="baseline")

tx = fig.add_axes([0.775, 0.03, 0.225, 0.90]); tx.axis("off"); tx.set_xlim(0, 1); tx.set_ylim(0, 1)


def head(y, s):
    tx.text(0.0, y, s, fontsize=7.5, weight="bold", va="center")


def body(y, s, x=0.0):
    tx.text(x, y, s, fontsize=7, va="top", linespacing=1.25)


INCH = BW * 5.5 / (2.64 * h)                       # inches per data unit of panel (b)


def key_arrow(y, color, lw, hs, length):
    """An arrow as in panel (b), at the same size, at height y of the text column."""
    wd, ht = 0.33, 0.18                             # inches
    ka = fig.add_axes([0.775, 0.03 + 0.90 * y - ht / 2 / 2.79, wd / 5.5, ht / 2.79]); ka.axis("off")
    ka.set_xlim(0, wd); ka.set_ylim(-ht / 2, ht / 2)
    vec_arrow(ka, np.array([0.5 * length * INCH, 0.0]), np.array([length * INCH, 0.0]), color, lw, 3, hs * INCH)
    return ka


head(0.965, "MPAS")
key_arrow(0.885, INK, 1.2, 0.11 * h, 0.30 * h)
tx.text(0.22, 0.885, "Mass fluxes through\nthe cell edges", fontsize=7, va="center", linespacing=1.25)
head(0.775, "Particle transport")
key_arrow(0.705, C_VEL, 0.8, 0.085 * h, 0.30 * h)
tx.text(0.22, 0.705, "Flux-matched velocity", fontsize=7, va="center")
tx.plot([0.0, 0.13], [0.615, 0.615], color=SPECIES["sulfate"], lw=1.2, alpha=0.6, solid_capstyle="butt")
tx.plot(0.14, 0.615, "o", ms=4.1, mfc=SPECIES["sulfate"], mec="#555555", mew=0.3)
tx.text(0.22, 0.615, "Path of a particle\nin this velocity", fontsize=7, va="center", linespacing=1.25)
head(0.510, "PartMC")
body(0.470, "Stochastic emission,\ncoagulation and removal")
head(0.325, "MOSAIC")
body(0.285, "Gas chemistry and\ngas-particle partitioning")
for i, (c, nm) in enumerate(zip(SPEC, NAMES)):
    xk, yk = 0.0 + 0.60 * (i % 2), 0.115 - 0.048 * (i // 2)
    tx.add_patch(plt.Rectangle((xk, yk - 0.012), 0.055, 0.024, fc=c, ec="#555555", lw=0.2))
    tx.text(xk + 0.08, yk, nm, fontsize=7, va="center", color=INK2)

# connectors from the cell on the globe to the enlarged cell
top, bot = vert[np.argmax(vert[:, 1])], vert[np.argmin(vert[:, 1])]
for pt, qg in ((top, q0[np.argmax(q0[:, 1])]), (bot, q0[np.argmin(q0[:, 1])])):
    fig.add_artist(ConnectionPatch(xyA=qg, coordsA=axg.transData, xyB=pt, coordsB=axb.transData, color=INK, lw=0.35,
                                   alpha=0.6, zorder=10))
fig.savefig(FIG / "overview.pdf", dpi=400)
fig.savefig(PREV / "overview.png", dpi=270)
lon_c, lat_c = np.degrees(np.arctan2(P[k0][1], P[k0][0])), np.degrees(np.arcsin(P[k0][2]))
print("mesh cells", len(P), "visible", len(vis), "particles", len(x))
print("cell %d at %.1f N, %.1f E; reconstructed velocity departs from its mean by at most %.0f%%; divergence/|flux| %.2f" %
      (k0, lat_c, lon_c, 100 * min(turn), F.sum() / abs(F).sum()))
print("edge fluxes (relative)", np.round(F / abs(F).max(), 2))
