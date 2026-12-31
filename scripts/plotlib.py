"""Shared plotting helpers for the figures of the paper (matplotlib only).

Maps: fields on the MPAS mesh are put on a regular 1-degree grid by nearest column and drawn
in the Equal Earth projection (Savric et al., 2019), which keeps areas. Coastlines are the 0.5 contour of the land mask of
the mesh, so no map data are needed.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, LogNorm, Normalize
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath
from matplotlib.projections import register_projection
from matplotlib.projections.geo import GeoAxes, MollweideAxes
from matplotlib.spines import Spine
from matplotlib.transforms import Transform
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
FIG = HERE.parent / "figures"
PREV = FIG / "preview"          # PNG copies for looking at, not used by the paper
PREV.mkdir(parents=True, exist_ok=True)

# One scheme for all figures. A color, line style or marker always has the same meaning:
#   blue        MPAS-PartMC and its flux-matched velocity; a line without markers for time series and profiles
#   orange      the interpolated winds, the control for the flux-matched velocity
#   black/gray  references: measurements (black, filled circles), MERRA-2 (open squares), CAM-chem (gray circles)
#   gray area   spread of the references, factor of two, sampling noise; paler: spin-up
#   dashed      a variant of what the solid line of the same color shows
#   maps        SEQ for amounts, DIV for ratios and errors (blue below, orange above)
# Species, regions and sources of particles have their own fixed colors, which avoid the blue and the orange.
MODEL, CONTROL = "#257de0", "#f47230"
MODEL_LIGHT, MODEL_DARK = "#84b9f3", "#0e3d7e"          # variants of the model's own scheme
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
OBS = dict(color=INK, marker="o", ms=2.2, lw=0.9)
CAMCHEM = dict(color="#8c8c8c", marker="o", ms=2.6, lw=0.8, mec="white", mew=0.35)
MERRA = dict(color="#444444", marker="s", ms=2.4, lw=0.6, mfc="white", mec="#444444", mew=0.55)
SPREAD, BAND, SPINUP = "#c9c9c9", "#e6e6e6", "#f1f1f1"
DASH = (0, (4, 2))
SPECIES = {"bc": "#3b3b3b", "sulfate": "#3f9e4d", "organic": "#a25fc0", "dust": "#dd9a1f", "seasalt": "#22afc6",
           "water": "#c9ecf3"}
# regions: the "muted" colors of Paul Tol, which are safe for color-blind readers
REGION = {"North America": "#332288", "Europe": "#44aa99", "Russia and northern Asia": "#88ccee", "East Asia": "#cc6677",
          "South Asia": "#ddcc77", "Southeast Asia and Oceania": "#999933", "Middle East and central Asia": "#882255",
          "Africa": "#117733", "Central and South America": "#aa4499", "Arctic": "#6c7f93", "Other and ocean": "#d4d4d4"}
# sources: browns for the anthropogenic sectors, red for fires, natural particles in the colors of their species
SECTORS = ["#54331f", "#7d5237", "#a47552", "#c49a78", "#dcbda1", "#eedfcf"]
FIRES = "#d9352b"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f3f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e", "#061d40"])
DIV = LinearSegmentedColormap.from_list("div", ["#0e3d7e", "#338ced", "#9dc8f7", "#efefef", "#f9b08c", "#f47230", "#a33a0a"])


def hues(*points):
    """Color map through points of lightness, chroma and hue (degrees) in the OKLCH color space."""
    p, x = np.array(points, float), np.linspace(0, 1, 256)
    L, C, h = (np.interp(x, np.linspace(0, 1, len(p)), p[:, k]) for k in range(3))
    a, b = C * np.cos(np.radians(h)), C * np.sin(np.radians(h))
    l, m, s = ((L + u * a + v * b) ** 3 for u, v in ((0.3963377774, 0.2158037573), (-0.1055613458, -0.0638541728),
                                                     (-0.0894841775, -1.2914855480)))
    c = np.stack([4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
                  -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
                  -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s], -1).clip(0, 1)
    return ListedColormap(np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055))


# mixing state index, 0 to 100%
CHI = hues((0.45, 0.18, 265), (0.60, 0.12, 210), (0.70, 0.17, 145), (0.75, 0.16, 85), (0.62, 0.21, 40), (0.48, 0.19, 25))

# The figures are drawn at the size at which they are printed: 5.5 inches wide, the text width. The
# paper includes them without scaling, so all sizes here are true sizes. Arial at 7.5 points has the
# x-height of the 9-point captions. Use 7.5 points for titles and axis labels and 7 for all other text.
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": "#8a8a8a",
                     "axes.linewidth": 0.45, "axes.labelpad": 3, "lines.markeredgewidth": 0.75,
                     "xtick.major.size": 2.6, "xtick.major.width": 0.6, "xtick.major.pad": 2.6, "xtick.minor.size": 1.5, "xtick.minor.width": 0.45, "ytick.major.size": 2.6, "ytick.major.width": 0.6, "ytick.major.pad": 2.6, "ytick.minor.size": 1.5, "ytick.minor.width": 0.45,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.labelcolor": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 1.1, "legend.frameon": False, "savefig.dpi": 400,
                     "figure.dpi": 150, "font.family": ["Arial", "DejaVu Sans"],
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                     "mathtext.bf": "Arial:bold", "pdf.fonttype": 42})


def one_to_one(ax, lo, hi):
    """One-to-one line and the band of a factor of two, on logarithmic axes."""
    ax.fill_between([lo, hi], [lo / 2, hi / 2], [2 * lo, 2 * hi], color=BAND, lw=0, zorder=0)
    ax.plot([lo, hi], [lo, hi], color="#444444", lw=0.45, zorder=1)


def score(nmb, r):
    """The two statistics, written in the same way in all figures."""
    return ("NMB %+.0f%%" % nmb).replace("-", "\u2212"), "R %.2f" % r


def equal_earth(lon, lat):
    """Equal Earth projection of longitude and latitude in radians (Savric et al., 2019)."""
    a1, a2, a3, a4 = 1.340264, -0.081106, 0.000893, 0.003796
    t = np.arcsin(np.sqrt(3) / 2 * np.sin(lat))
    x = 2 * np.sqrt(3) * lon * np.cos(t) / (3 * (9 * a4 * t**8 + 7 * a3 * t**6 + 3 * a2 * t**2 + a1))
    return x, a4 * t**9 + a3 * t**7 + a2 * t**3 + a1 * t


class EqualEarthAxes(MollweideAxes):
    """A matplotlib axes in the Equal Earth projection, used like the built-in "mollweide"."""
    name = "equal_earth"
    XM, YM = equal_earth(np.pi, 0.0)[0], equal_earth(0.0, np.pi / 2)[1]

    class EqualEarthTransform(Transform):
        input_dims = output_dims = 2

        def __init__(self, resolution):
            super().__init__()
            self._resolution = resolution

        def transform_non_affine(self, values):
            return np.column_stack(equal_earth(*np.asarray(values, float).T))

        def transform_path_non_affine(self, path):
            path = path.interpolated(self._resolution)
            return MPath(self.transform(path.vertices), path.codes)

        def inverted(self):
            return EqualEarthAxes.InvertedEqualEarthTransform(self._resolution)

    class InvertedEqualEarthTransform(Transform):
        input_dims = output_dims = 2

        def __init__(self, resolution):
            super().__init__()
            self._resolution = resolution

        def transform_non_affine(self, values):
            x, y = np.asarray(values, float).T
            la = np.linspace(-np.pi / 2, np.pi / 2, 3601)
            lat = np.interp(y, equal_earth(0.0, la)[1], la)
            return np.column_stack((x / equal_earth(1.0, lat)[0], lat))

        def inverted(self):
            return EqualEarthAxes.EqualEarthTransform(self._resolution)

    def __init__(self, *args, **kwargs):
        self._longitude_cap = np.pi / 2.0
        GeoAxes.__init__(self, *args, **kwargs)
        self.set_aspect(self.YM / self.XM, adjustable="box", anchor="C")
        self.clear()

    def _get_core_transform(self, resolution):
        return self.EqualEarthTransform(resolution)

    @classmethod
    def _outline(cls):
        la = np.linspace(-np.pi / 2, np.pi / 2, 181)
        x, y = equal_earth(np.pi, la)
        v = np.column_stack((np.r_[x, -x[::-1]] / cls.XM, np.r_[y, y[::-1]] / cls.YM)) / 2 + 0.5
        return MPath(np.vstack((v, v[:1])), closed=True)

    def _gen_axes_patch(self):
        return PathPatch(self._outline())

    def _gen_axes_spines(self):
        s = Spine(self, "circle", self._outline())
        s.set_transform(self.transAxes)
        return {"geo": s}


register_projection(EqualEarthAxes)


class Mesh:
    def __init__(self, lat, lon, land):
        self.lat, self.lon, self.land = np.asarray(lat, float), np.asarray(lon, float), np.asarray(land)
        la, lo = np.radians(self.lat), np.radians(self.lon)
        self.tree = cKDTree(np.column_stack((np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la))))
        self.glat = np.arange(-89.5, 90, 1.0)
        self.glon = np.arange(-179.5, 180, 1.0)
        LA, LO = np.meshgrid(np.radians(self.glat), np.radians(self.glon), indexing="ij")
        _, self.idx = self.tree.query(np.column_stack((np.cos(LA).ravel() * np.cos(LO).ravel(),
                                                       np.cos(LA).ravel() * np.sin(LO).ravel(),
                                                       np.sin(LA).ravel())))
        self.shape = LA.shape
        self.lon_e = np.radians(np.arange(-180, 181, 1.0))
        self.lat_e = np.radians(np.arange(-90, 91, 1.0))
        self.gland = self.grid(self.land.astype(float))

    def grid(self, field):
        return np.asarray(field)[self.idx].reshape(self.shape)

    def nearest(self, lat, lon):
        la, lo = np.radians(lat), np.radians(lon)
        return int(self.tree.query([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])[1])

    def draw(self, ax, field, cmap=SEQ, vmin=None, vmax=None, log=False, title=None):
        """Draw a field on an Equal Earth axes; returns the mappable."""
        norm = LogNorm(vmin, vmax) if log else Normalize(vmin, vmax)
        g = self.grid(field)
        if log:
            g = np.maximum(g, vmin)
        im = ax.pcolormesh(self.lon_e, self.lat_e, g, cmap=cmap, norm=norm, rasterized=True, shading="flat")
        cs = ax.contour(np.radians(self.glon), np.radians(self.glat), self.gland, levels=[0.5], colors="#333333",
                        linewidths=0.2)
        cs.set_rasterized(True)      # as vectors the projected coastline takes 2 MB per panel
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.3)
        if title:
            ax.set_title(title, pad=2.2)
        return im


def load_annual(path):
    d = np.load(path)
    names = [str(x) for x in d["names"]]
    mesh = Mesh(d["lat"], d["lon"], d["land"])
    return d, names, mesh


def panel_label(ax, s, pad=5.0):
    """Label above the left end of a panel, pad points above it (the flat top of the map reaches under the text)."""
    ax.annotate(s, (0, 1), (0, pad), xycoords="axes fraction", textcoords="offset points", fontsize=7.5, va="baseline", ha="left")


def plain(v):
    """A tick value as a plain number: 0.03, 0.1, 1, 30, 1000."""
    return ("%g" % v) if v < 10000 else ("%d" % v)


def log_ticks(cb, lo, hi):
    """Ticks of a logarithmic colorbar at 1 and 3 times the powers of ten, written as plain numbers."""
    t = [m * 10.0 ** e for e in range(-6, 7) for m in (1, 3)]
    t = [v for v in t if lo * 0.999 <= v <= hi * 1.001]
    if len(t) > 6:
        t = [v for v in t if abs(np.log10(v) - round(np.log10(v))) < 1e-6]
    cb.set_ticks(t)
    cb.set_ticklabels([plain(v) for v in t])
    cb.ax.minorticks_off()


def colorbar(fig, im, ax, label, **kw):
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.06, fraction=0.05, aspect=28, **kw)
    if label:
        cb.set_label(label, fontsize=7)
    cb.outline.set_linewidth(0.3)
    cb.ax.tick_params(labelsize=7, length=1.5)
    if isinstance(im.norm, LogNorm):
        log_ticks(cb, im.norm.vmin, im.norm.vmax)
    return cb
