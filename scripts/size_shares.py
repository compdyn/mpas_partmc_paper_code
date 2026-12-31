#!/usr/bin/env python3
"""Share of the simulated aerosol mass that size-selective instruments sample.

  python size_shares.py --cells SFC_MONTHLY.npz CELLS.npz    cells of the measurement sites, input of
                                                             analysis/y2_sizecut_extract.py on Perlmutter
The output of that script is ../data/y2_size_shares.npz. It holds seasonal means over the 36 particle
snapshots of 2022. The monthly means of the simulation hold the total mass, and the shares are applied to
them. The sites are those of surface_obs_2022.npz, in the same order.
"""
import sys

import numpy as np
from plotlib import DATA

SPECIES = ["BC", "POM", "SOA", "SO4", "NO3", "NH4"]
CUTS = {"total": 0, "PM10": 1, "PM2.5": 2, "PM1": 3, "geometric 1 um": 4}
SEASON = np.array([((k + 1) % 12) // 3 for k in range(12)])     # of each calendar month: DJF, MAM, JJA, SON


def load():
    return np.load(DATA / "y2_size_shares.npz")


def site_share(site, species, cut):
    """Share[month] of the mass of the species (summed) below the cut, in the seven cells around a site."""
    s = load()["S"][:, site].astype(float)
    k = [SPECIES.index(x) for x in species]
    return (s[:, k, CUTS[cut]].sum(1) / s[:, k, 0].sum(1))[SEASON]


def bc_share():
    """Share[month, level pair, 10-degree latitude, 20-degree longitude] of the BC mass in cores of 90 to 550 nm."""
    c = load()["C"].astype(float)
    return (c[..., 1] / np.maximum(c[..., 0], 1e-300))[SEASON]


if __name__ == "__main__":
    from scipy.spatial import cKDTree
    m = np.load(sys.argv[2])
    o = np.load(DATA / "surface_obs_2022.npz", allow_pickle=True)

    def xyz(la, lo):
        la, lo = np.radians(la), np.radians(lo)
        return np.column_stack((np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)))
    _, nb = cKDTree(xyz(m["lat"], m["lon"])).query(xyz(o["lat"], o["lon"]), k=7)
    np.savez_compressed(sys.argv[3], nb=nb.astype(np.uint16))
