#!/usr/bin/env python3
"""Particle snapshots of the year run: CCN with the composition averaged in different ways, aging of
BC with time since emission, and all particles near selected places.

  python y2_mix.py ccn OUT.npz MESH LEVELS FILES_DIR [FILES_DIR ...]      (env NPROC, KEEP, EVERY)
  python y2_mix.py places OUT.npz MESH LEVELS FILES_DIR

ccn: for the last step in each pmc_out directory, over the lowest LEVELS layers:
  map[cell, s, t]     CCN (number of real particles) at supersaturation s (0.1, 0.3 %) with treatment t:
                      0 own kappa of each particle; 1 volume-mean kappa of the grid cell; 2 the same separately
                      below and above 1 um dry diameter; 3 separately below 0.1, 0.1-1 and above 1 um
  vol[cell]           air volume of those layers
  aging[region, kind, age, q]   BC mass; BC mass in particles that do not activate at 0.1 and 0.3 %; dry mass of
                      the other species on the BC particles; number; sulfate and secondary organic mass
  KEEP=n takes a random subset of n particles from each grid cell; EVERY=m reads every m-th file.
places: all particles of the grid cells within 200 km of PLACES.
"""
import glob
import os
import sys
from multiprocessing import Pool

import netCDF4
import numpy as np

mode, out_file, mesh_file, LEV = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
dirs = sys.argv[5:]
NPROC, KEEP, EVERY = (int(os.environ.get(k, v)) for k, v in (("NPROC", 64), ("KEEP", 0), ("EVERY", 1)))
SPEC = "SO4,NO3,Cl,NH4,MSA,ARO1,ARO2,ALK1,OLE1,API1,API2,LIM1,LIM2,CO3,Na,Ca,OIN,OC,BC,H2O".split(",")
DENS = np.array([1800, 1800, 2200, 1800, 1800, 1400, 1400, 1400, 1400, 1400, 1400, 1400, 1400,
                 2600, 2200, 2600, 2600, 1000, 1800, 1000.0])
KAPPA = np.array([0.65, 0.65, 1.28, 0.65, 0.53, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1,
                  0.53, 1.28, 0.53, 0.1, 0.1, 0.0, 0.0])
A_EDGES = np.array([0, 0.125, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 7, 10, 14, 21, 28, 1e9])
SS = (0.001, 0.003)
REGIONS = [("global", -90, 90, -180, 180, 0), ("East Asia", 20, 45, 100, 125, 1), ("South Asia", 8, 32, 68, 92, 1),
           ("Europe", 36, 60, -10, 30, 1), ("eastern North America", 28, 50, -95, -70, 1),
           ("central Africa", -15, 10, 10, 35, 1), ("Amazon", -20, 0, -70, -45, 1), ("Arctic", 66, 90, -180, 180, 0)]
PLACES = {"North China Plain": (36, 116), "Ganges Plain": (26, 82), "Central Europe": (50, 10), "Eastern US": (38, -80),
          "Central Africa": (-8, 22), "Amazon": (-10, -58), "Sahara": (22, 5), "Tropical Atlantic": (15, -35),
          "Southern Ocean": (-55, 60), "North Pacific": (40, -170), "Alaska": (65, -150), "Arctic Ocean": (85, 0),
          "South Atlantic": (-12, -5), "Tropical Pacific": (0, -140)}
NK, NA = 16, len(A_EDGES) - 1
with netCDF4.Dataset(mesh_file) as nc:
    land = np.squeeze(np.array(nc["landmask"][:])) > 0.5
NC = len(land)


def read(f):
    with netCDF4.Dataset(f) as d:
        n = d.n_particles
        if n == 0:
            return None
        r = dict(t=d.time_since_2000_s, cid=np.array(d["cell_id"][:]) - 1, lev=np.array(d["level"][:]), npart=np.array(d["n_part"][:]),
                 lat=np.degrees(np.array(d["lat"][:])), lon=np.degrees(np.array(d["lon"][:])), vol=np.array(d["volume"][:]).astype(float),
                 T=np.array(d["temperature"][:]).astype(float), m=np.array(d["part_mass"][:n]).astype(float),
                 w=np.array(d["part_num_conc"][:n]).astype(float), src=np.array(d["part_source"][:n]), ct=np.array(d["part_create_time"][:n]))
    r["lon"] = np.where(r["lon"] > 180, r["lon"] - 360, r["lon"])
    r["box"] = np.repeat(np.arange(len(r["npart"])), r["npart"])
    if KEEP:
        rng = np.random.default_rng(abs(hash(os.path.basename(f))) % 2**32)
        o = np.lexsort((rng.random(n), r["box"]))
        start = np.concatenate([[0], np.cumsum(r["npart"])[:-1]])
        rank = np.arange(n) - np.repeat(start, r["npart"])
        k = o[rank < KEEP]
        scale = np.maximum(r["npart"] / KEEP, 1.0)
        for v in ("m", "w", "src", "ct", "box"):
            r[v] = r[v][k]
        r["w"] = r["w"] * scale[r["box"]]
    return r


def one(f):
    cmap, cvol = np.zeros((NC, 2, 4)), np.zeros(NC)
    aging = np.zeros((len(REGIONS), NK, NA, 6))
    r = read(f)
    if r is None:
        return None
    bl = r["lev"] <= LEV
    np.add.at(cvol, r["cid"][bl], r["vol"][bl])
    s = bl[r["box"]]
    b, m, w = r["box"][s], r["m"][s], r["w"][s]
    W = w * r["vol"][b]
    v = m[:, :19] / DENS[:19]
    vd = np.maximum(v.sum(1), 1e-300)
    vk = (v * KAPPA[:19]).sum(1)
    dd = (6 * vd / np.pi) ** (1 / 3)
    A3 = 4 * (4 * 0.073 * 0.018 / (8.314 * r["T"][b] * 1000.0)) ** 3 / 27
    nb = len(r["npart"])

    def mean_kappa(edges):
        g = b * (len(edges) + 1) + np.digitize(dd, edges)
        n = nb * (len(edges) + 1)
        return (np.bincount(g, w * vk, n) / np.maximum(np.bincount(g, w * vd, n), 1e-300))[g]

    kk = [vk / vd, mean_kappa([]), mean_kappa([1e-6]), mean_kappa([1e-7, 1e-6])]
    c = r["cid"][b]
    for i, ka in enumerate(kk):
        sc = np.sqrt(A3 / (np.maximum(ka, 1e-12) * dd ** 3))
        if i == 0:
            sc0 = sc
        for j, ss in enumerate(SS):
            cmap[:, j, i] += np.bincount(c, W * (sc < ss), NC)
    kind = r["src"][s] % 16
    ia = np.digitize((r["t"] - r["ct"][s]) / 86400.0, A_EDGES) - 1
    la, lo, pl = r["lat"][b], r["lon"][b], land[c]
    bc = m[:, 18]
    has = (bc > 0) & (kind != 1) & (ia >= 0)
    q = np.column_stack([bc, bc * (sc0 >= SS[0]), bc * (sc0 >= SS[1]), m[:, :18].sum(1), np.ones(len(bc)), m[:, 0] + m[:, 5:13].sum(1)]) * W[:, None]
    for i, (_, a0, a1, o0, o1, sf) in enumerate(REGIONS):
        z = has & (la >= a0) & (la <= a1) & (lo >= o0) & (lo <= o1) & (pl if sf else True)
        for k in range(6):
            aging[i, :, :, k] = np.bincount(kind[z] * NA + ia[z], q[z, k], NK * NA).reshape(NK, NA)
    return cmap, cvol, aging, r["t"]


def near(f):
    r = read(f)
    if r is None:
        return {}
    out = {}
    for n, (a, o) in PLACES.items():
        x = np.sin(np.radians(r["lat"])) * np.sin(np.radians(a)) + np.cos(np.radians(r["lat"])) * np.cos(np.radians(a)) * np.cos(np.radians(r["lon"] - o))
        dist = 6371 * np.arccos(np.clip(x, -1, 1))
        s = (dist < 200)[r["box"]]
        if s.any():
            b = r["box"][s]
            out[n] = np.column_stack([r["cid"][b], r["lev"][b], dist[b], r["w"][s] * r["vol"][b], r["src"][s],
                                      (r["t"] - r["ct"][s]) / 86400.0, r["T"][b], r["m"][s]])
    return out


def last(d):
    fs = sorted(glob.glob(d + "/particles_s*_r*.nc"))
    st = max(os.path.basename(f)[11:19] for f in fs)
    return [f for f in fs if os.path.basename(f)[11:19] == st][::EVERY]


if mode == "places":
    acc = {n: [] for n in PLACES}
    with Pool(NPROC) as pool:
        for o in pool.imap_unordered(near, last(dirs[0]), chunksize=4):
            for n, v in o.items():
                acc[n].append(v)
    np.savez_compressed(out_file, spec=np.array(SPEC), **{n.replace(" ", "_"): np.concatenate(v) for n, v in acc.items() if v})
else:
    M, V, G, T = [], [], [], []
    with Pool(NPROC) as pool:
        for d in dirs:
            cm, cv, ag, t = np.zeros((NC, 2, 4)), np.zeros(NC), 0, 0
            for o in pool.imap_unordered(one, last(d), chunksize=4):
                if o is not None:
                    cm += o[0]; cv += o[1]; ag = ag + o[2]; t = o[3]
            tot = cm.sum(0)
            print(d, "KEEP", KEEP, "error of CCN (%):", " | ".join("s=%.1f%% cell %+.1f split1um %+.1f modes3 %+.1f"
                  % ((100 * SS[j],) + tuple(100 * (tot[j, 1:] / tot[j, 0] - 1))) for j in (0, 1)), flush=True)
            M.append(cm.astype(np.float32)); V.append(cv); G.append(ag); T.append(t)
    np.savez_compressed(out_file, map=np.array(M), vol=np.array(V), aging=np.array(G), time=np.array(T), a_edges=A_EDGES,
                        regions=np.array([x[0] for x in REGIONS]))
print("wrote", out_file)
