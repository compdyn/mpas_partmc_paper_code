#!/usr/bin/env python3
"""Size distributions and CCN at the measurement stations: model, CAM-chem and measurements of 2022.

  python3 size_stations.py Y2_STATION_SIZE.npz Y2_CCN_MONTHLY.npz CAMCHEM_SFC.npz ../data/station_size_2022.npz OUT.npz

Model: mean over the station's mesh cell and its neighbors, in the layer at the height of the station above sea
level, or the lowest layer if the terrain of the mesh is higher. All means are over the months in which the
station has data, each month with the same weight (at least MIN_N valid samples). All number concentrations are
converted to 273.15 K and 1013.25 hPa, as in the measurements. CAM-chem: the four lognormal modes of MAM4 with their
geometric standard deviations (CESM2), and the median diameter from the volume and the number of the mode.
"""
import sys

import numpy as np

MIN_N = 60
SIG = {"a1": 1.6, "a2": 1.6, "a3": 1.2, "a4": 1.6}
RHO = {"so4": 1770.0, "bc": 1700.0, "pom": 1000.0, "soa": 1000.0, "ncl": 1900.0, "dst": 2600.0}
mod, ccn, cam, obs = (np.load(f, allow_pickle=True) for f in sys.argv[1:5])
edges = mod["d_edges"]
dl = np.diff(np.log10(edges))
dm = np.sqrt(edges[1:] * edges[:-1]) * 1e6               # um
smonth = np.repeat(np.arange(12), 3)
out = {}


def above(x, d, d0, top=1.0):
    """Number between the diameters d0 and top (um) of a distribution d = dN/dlogD at the diameters x."""
    g = np.logspace(np.log10(d0), np.log10(min(top, 0.8)), 200)
    y = np.interp(np.log10(g), np.log10(x), d)
    return np.trapezoid(y, np.log10(g))


def stp(T, z):
    """Factor from ambient to standard conditions, with the pressure of the standard atmosphere at height z (m)."""
    return (T / 273.15) / (1 - 2.25577e-5 * z) ** 5.25588


codes = sorted({k.split("|")[0] for k in obs.files})
print("%-8s %-20s mon lev  z   | N50: obs  model cam | N100: obs model cam | noise of model N100" % ("", ""))
for c in [str(s) for s in mod["stations"]]:
    ks = [k for k in codes if k.startswith(c) and not k.endswith("ccn")]
    if not ks:
        continue
    if c == "NO0042G":
        ks = ks[:1]                                           # two instruments: the one that covers the year
    x = obs[ks[0] + "|x"]
    m = np.full((12, x.size), np.nan)
    for k in ks:
        ok = obs[k + "|n"] >= MIN_N
        assert obs[k + "|x"].size == x.size
        m[ok] = obs[k + "|mean"][ok]
    mon = np.nonzero(np.isfinite(m).mean(1) > 0.8)[0]
    alt = float(str(obs[ks[0] + "|alt"]).split()[0])
    i = list(mod["stations"]).index(c)
    cells = mod["cells"][i] >= 0
    z = np.nanmean(mod["height"][:, i, 0], 0)                    # heights of the layers at the station's cell
    ter = mod["ter"][i, 0]
    zs = z + (ter if z[0] < ter else 0.0)                         # above sea level
    lev = int(np.argmin(np.abs(zs - alt))) if alt > ter else 0
    f = stp(mod["temp"][:, i, cells, lev], zs[lev])
    h = mod["hist"][:, i, cells, lev] * f[..., None] / dl / 1e6   # segment, cell, bin: cm-3
    sel = np.isin(smonth, mon)
    y = h[sel].mean((0, 1))
    n100 = np.array([(q * dl)[dm > 0.1].sum() for q in h[sel].mean(1)])
    # CAM-chem
    j = int(np.argmin(np.abs(cam["lat"] - float(obs[ks[0] + "|lat"]))))
    l = int(np.argmin(np.abs((cam["lon"] - float(obs[ks[0] + "|lon"]) + 180) % 360 - 180)))
    g = np.logspace(-2, 0.3, 200)
    yc = np.zeros(g.size)
    for a, s in SIG.items():
        if any(v not in cam.files for v in ("bc_a1", "pom_a4", "ncl_a1", "soa2_a1", "soa3_a1")):
            yc += np.nan
            break
        num = cam["num_" + a][mon, j, l] * 1.2929 / 1e6              # cm-3 at standard conditions
        vol = sum(cam[v][mon, j, l] / RHO[next(q for q in RHO if v.startswith(q))]
                  for v in cam.files if v.endswith("_" + a) and not v.startswith("num"))
        dg = 1e6 * (6 / np.pi * vol / np.maximum(cam["num_" + a][mon, j, l], 1e-30)
                    * np.exp(-4.5 * np.log(s) ** 2)) ** (1 / 3)
        yc += (num[:, None] / (np.sqrt(2 * np.pi) * np.log10(s))
               * np.exp(-0.5 * (np.log(g[None] / dg[:, None]) / np.log(s)) ** 2)).mean(0)
    yo = np.nanmean(m[mon], 0)
    r = [[above(*q, d0) for q in ((x, yo), (dm, y), (g, yc))] for d0 in (0.05, 0.1)]
    print("%-8s %-20s %2d  %d %5.0f | %5.0f %5.0f %5.0f | %5.0f %5.0f %5.0f | %.0f%%" % (
        c, str(obs[ks[0] + "|name"])[:20], mon.size, lev, alt, *r[0], *r[1], 100 * n100.std() / n100.mean() / n100.size ** 0.5))
    out.update({c + "|name": obs[ks[0] + "|name"], c + "|lat": obs[ks[0] + "|lat"], c + "|x_obs": x, c + "|obs": yo,
                c + "|mod": y, c + "|cam": yc, c + "|n": np.array(r), c + "|months": mon + 1, c + "|lev": lev,
                c + "|obs_months": m, c + "|mod_months": np.array([h[smonth == q].mean((0, 1)) for q in range(12)])})
out.update(d_mod=dm, d_cam=np.logspace(-2, 0.3, 200))
st = sorted({k.split("|")[0] for k in out if "|" in k})
R = np.array([out[s + "|n"] for s in st])
for q, nm in enumerate(("N50", "N100")):
    for w, who in ((1, "model"), (2, "CAM-chem")):
        o, p = R[:, q, 0], R[:, q, w]
        print("%s %-8s NMB %+.0f%%  R %.2f  within a factor of two %d of %d" % (
            nm, who, 100 * (p - o).sum() / o.sum(), np.corrcoef(o, p)[0, 1], ((p / o > 0.5) & (p / o < 2)).sum(), o.size))


def moment(x, y, q):
    """Number (q = 0) or volume (q = 3) between 0.05 and 0.6 um of a distribution y = dN/dlogD at the diameters x."""
    g = np.logspace(np.log10(0.05), np.log10(0.6), 400)
    return np.trapezoid(np.interp(np.log10(g), np.log10(x), y) * g ** q, np.log10(g))


for q, nm in ((0, "number"), (3, "volume")):
    M = np.array([[moment(out[s + "|x_obs"], out[s + "|obs"], q), moment(out["d_mod"], out[s + "|mod"], q),
                   moment(out["d_cam"], out[s + "|cam"], q)] for s in st])
    print("%s 50-600 nm: NMB model %+.0f%%, CAM-chem %+.0f%%" % (nm, *(100 * (M[:, w].sum() / M[:, 0].sum() - 1) for w in (1, 2))))

# CCN at the three stations
la, lo = np.radians(ccn["lat"]), np.radians(ccn["lon"])
nm = list(ccn["names"])
for c in ("AU0002G", "FI0050R", "NO0042G"):
    k = c + "_ccn"
    a, b = np.radians(float(obs[k + "|lat"])), np.radians(float(obs[k + "|lon"]))
    near = np.argsort(-(np.sin(la) * np.sin(a) + np.cos(la) * np.cos(a) * np.cos(lo - b)))[:7]
    mon = np.nonzero(obs[k + "|n"] >= MIN_N)[0]
    y = np.array([ccn["sfc"][mon][:, nm.index(v)][:, near].mean() for v in ("ccn_0p1", "ccn_0p3", "ccn_1p0")]) / 1e6
    y *= stp(T=float({"AU0002G": 286.0, "FI0050R": 284.0, "NO0042G": 262.0}[c]), z=0.0)
    yo = np.nanmean(obs[k + "|mean"][mon], 0)
    print(c, "CCN months", mon + 1, "SS", obs[k + "|x"], "obs", yo.round(0), "| model 0.1, 0.3, 1.0:", y.round(0))
    out.update({k + "|x": obs[k + "|x"], k + "|obs": yo, k + "|mod": y, k + "|months": mon + 1})
np.savez_compressed(sys.argv[5], **out)
