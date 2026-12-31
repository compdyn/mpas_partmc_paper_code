#!/usr/bin/env python3
"""History of the particles in the snapshots of the year run: source, column and time of emission.

  python y2_history.py all OUT.npz MESH FILES_DIR [FILES_DIR ...]        (env NPROC)
  python y2_history.py places OUT.npz MESH FILES_DIR

all: sums over the last step in each pmc_out directory, weighted by the number of real particles. "Low" is the
lowest 10 layers (about 1 km). Kinds, regions of origin: source label % 16, // 16 % 16; // 256 is the column of emission.

The label and the time of emission of a coagulated particle are those of its first component, which is usually the
smaller parent, so a coarse sea-salt particle that has collected a small particle has the label of the latter. The kind
used here therefore comes from the composition first. The host is the largest of sea salt (from Na), dust (OIN, CO3, Ca)
and carbon (BC, OC). A sea-salt or dust host gives the kind 4 or 12. A carbon host gives the kind of the label if that
is a carbonaceous source, and otherwise 0 (unknown). Where the label does not fit the host, the region (index 11) and
the age (index 7) are unknown as well, and the particle is left out of foot, cella and dist.
  app[receptor, kind, origin, age, q]  low: number, CCN at 0.3 %, BC, sulfate, nitrate
  foot[receptor, cell, q]              low: number and CCN at 0.3 % by column of emission
  cellk[cell, kind, q]                 low: CCN at 0.3 %, sulfate, nitrate
  cella[cell, j]                       low: CCN at 0.3 %, the same times age (days), times distance (km)
  dist[kind, d, q]                     low: number, CCN, BC, dry mass by distance from the column of emission
  surv[kind, age, size, q]             whole column, label that fits the host: number, BC, Na, dust, dry mass
  salt[receptor, size, age, 2]         low: Na and Cl (mol) on sea-salt particles that have never coagulated, below and
                                       above 1 um dry diameter
  saltall[snapshot, receptor, size, 2] low: Na and Cl (mol) on all particles
  dust[receptor, size, age, q]         low: dust particles that have never coagulated: dry mass, mass and number with
                                       > 1 % and > 5 % soluble, number
  dustall[receptor, size, q]           the same for all dust hosts
  lab[layer, events, host, kind of the label, q]   low (0) and column (1), by coagulation events (0, 1, 2+): number,
                                       CCN, BC, Na, dust, sulfate, nitrate
  bcage[origin, kind, age, 3]          low: BC, and BC not active at 0.1 and 0.3 %
  coag[age, 4]                         low: number by coagulation events (0, 1, 2, 3+)
places: all particles of the grid cell nearest to each of PLACES, with their own height in layers.
"""
import glob
import os
import sys
from multiprocessing import Pool

import netCDF4
import numpy as np

mode, out_file, mesh_file = sys.argv[1:4]
dirs = sys.argv[4:]
NPROC = int(os.environ.get("NPROC", 64))
SPEC = "SO4,NO3,Cl,NH4,MSA,ARO1,ARO2,ALK1,OLE1,API1,API2,LIM1,LIM2,CO3,Na,Ca,OIN,OC,BC,H2O".split(",")
S = SPEC.index
DENS = np.array([1800, 1800, 2200, 1800, 1800, 1400, 1400, 1400, 1400, 1400, 1400, 1400, 1400,
                 2600, 2200, 2600, 2600, 1000, 1800.0])
KAPPA = np.array([0.65, 0.65, 1.28, 0.65, 0.53, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1,
                  0.53, 1.28, 0.53, 0.1, 0.1, 0.0])
A7 = np.array([0, 0.25, 1, 3, 7, 14, 30, 1e9])
A15 = np.array([0, 0.125, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 7, 10, 14, 21, 28, 1e9])
AF = np.concatenate([np.arange(0, 5, 0.5), np.arange(5, 20, 1), np.arange(20, 60, 2.5), np.arange(60, 121, 10), [1e9]])
DB = np.array([0, 120, 250, 500, 1000, 2000, 3000, 5000, 7500, 10000, 15000, 1e9])
SZ = np.array([1e-7, 3e-7, 1e-6, 2.5e-6, 1e-5])
RECEPTORS = [("global", -90, 90, -180, 180, 0), ("land", -90, 90, -180, 180, 1), ("ocean", -90, 90, -180, 180, 2),
             ("Arctic", 66, 90, -180, 180, 0), ("East Asia", 20, 45, 100, 125, 1), ("South Asia", 8, 32, 68, 92, 1),
             ("Europe", 36, 60, -10, 30, 1), ("eastern North America", 28, 50, -95, -70, 1),
             ("central Africa", -15, 10, 10, 35, 1), ("Amazon", -20, 0, -70, -45, 1), ("Sahara", 15, 30, -10, 30, 1),
             ("North Atlantic", 30, 55, -50, -15, 2), ("North Pacific", 30, 55, 160, -140 + 360, 2),
             ("tropical Atlantic", 5, 25, -60, -20, 2), ("tropical Pacific", -15, 15, -170, -110, 2),
             ("Southern Ocean", -65, -45, -180, 180, 2), ("Antarctica", -90, -70, -180, 180, 0),
             ("Neumayer", -72, -68, -15, 0, 0), ("South China Sea", 14, 23, 110, 121, 2)]
PLACES = {"North China Plain": (36, 116), "Ganges Plain": (26, 82), "Central Europe": (50, 10), "Eastern US": (38, -80),
          "Central Africa": (-8, 22), "Amazon": (-10, -58), "Sahara": (22, 5), "Tropical Atlantic": (15, -35),
          "Southern Ocean": (-55, 60), "North Pacific": (40, -170), "Alaska": (65, -150), "Arctic Ocean": (85, 0)}
NR, KK, OO = len(RECEPTORS), 13, 12
with netCDF4.Dataset(mesh_file) as nc:
    LAND = np.squeeze(np.array(nc["landmask"][:])) > 0.5
    CLA, CLO = np.array(nc["latCell"][:]), np.array(nc["lonCell"][:])
NC = len(LAND)


def empty():
    return dict(app=np.zeros((NR, KK, OO, 8, 5)), foot=np.zeros((NR, NC, 2)), cellk=np.zeros((NC, KK, 3)),
                cella=np.zeros((NC, 3)), dist=np.zeros((KK, len(DB) - 1, 4)), surv=np.zeros((KK, len(AF) - 1, 6, 5)),
                salt=np.zeros((NR, 2, 15, 2)), dust=np.zeros((NR, 2, 15, 6)), saltall=np.zeros((36, NR, 2, 2)), dustall=np.zeros((NR, 2, 6)), lab=np.zeros((2, 3, 3, KK, 7)), bcage=np.zeros((OO, KK, 15, 3)), coag=np.zeros((15, 4)))


def add(a, idx, q):
    """a[idx, c] += q[:, c] for a flat index idx."""
    f = a.reshape(-1, a.shape[-1])
    for c in range(a.shape[-1]):
        f[:, c] += np.bincount(idx, q[:, c], f.shape[0])


def read(d, *names):
    return [np.array(d[v][:]) for v in names]


def work(job):
    seg, files = job
    o = empty()
    for f in files:
        with netCDF4.Dataset(f) as d:
            n = d.n_particles
            if n == 0:
                continue
            t = d.time_since_2000_s
            cid, lev, npart, vol, T = read(d, "cell_id", "level", "n_part", "volume", "temperature")
            m, w, src, ct, nco = read(d, "part_mass", "part_num_conc", "part_source", "part_create_time", "part_n_comp")
        m = m[:, :19].astype(float)
        b = np.repeat(np.arange(len(npart)), npart)
        W = w * vol[b]
        c = cid[b] - 1
        kind, oreg, col = src % 16, (src // 16) % 16, src // 256 - 1
        age = np.maximum((t - ct) / 86400.0, 0)
        v = m / DENS
        vd = np.maximum(v.sum(1), 1e-300)
        dd = (6 * vd / np.pi) ** (1 / 3)
        dry = m.sum(1)
        sc = np.sqrt(4 * (4 * 0.073 * 0.018 / (8.314 * T[b] * 1000.0)) ** 3 / (27 * np.maximum((v * KAPPA).sum(1) / vd, 1e-12) * dd ** 3))
        ccn = sc < 0.003
        one, bc = np.ones(n), m[:, S("BC")]
        dst = m[:, [S("OIN"), S("CO3"), S("Ca")]].sum(1)
        coagulated = np.clip(nco - 1, 0, 2)
        core = np.column_stack([bc + m[:, S("OC")], m[:, S("Na")] * 58.44 / 22.99, dst])
        host = core.argmax(1)                                 # 0 carbon, 1 sea salt, 2 dust
        lk = kind
        q = np.column_stack([one, ccn, bc, m[:, S("Na")], dst, m[:, 0], m[:, 1]]) * W[:, None]
        hl = (coagulated * 3 + host) * KK + lk
        add(o["lab"][1], hl, q)
        fit = np.where(host == 1, lk == 4, np.where(host == 2, lk == 12, (lk >= 5) & (lk <= 11))) | (lk == 1)
        kind = np.where(lk == 1, 1, np.where(host == 1, 4, np.where(host == 2, 12, np.where(fit, lk, 0))))
        oreg = np.where(fit, oreg, 11)
        new = fit & (lk != 1)
        ij = (kind * (len(AF) - 1) + np.digitize(age, AF) - 1) * 6 + np.digitize(dd, SZ)
        add(o["surv"], ij[new], (np.column_stack([one, bc, m[:, S("Na")], dst, dry]) * W[:, None])[new])
        # the lowest 10 layers
        s = lev[b] <= 10
        add(o["lab"][0], hl[s], q[s])
        c, kind, oreg, col, age, dd, W, ccn, bc, dry, dst, m, sc, new, nco, fit, host, lk = (x[s] for x in (c, kind, oreg, col, age, dd, W, ccn, bc, dry, dst, m, sc, new, nco, fit, host, lk))
        i7, i15 = np.where(fit, np.digitize(age, A7) - 1, 7), np.digitize(age, A15) - 1
        q = np.column_stack([np.ones(len(c)), ccn, bc, m[:, 0], m[:, 1]]) * W[:, None]
        add(o["cellk"], c * KK + kind, q[:, [1, 3, 4]])
        e = new & (col >= 0)
        cc = np.where(e, col, 0)
        h = np.sin((CLA[c] - CLA[cc]) / 2) ** 2 + np.cos(CLA[c]) * np.cos(CLA[cc]) * np.sin((CLO[c] - CLO[cc]) / 2) ** 2
        km = 2 * 6371.2 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
        add(o["cella"], c[e], np.column_stack([q[:, 1], q[:, 1] * age, q[:, 1] * km])[e])
        add(o["dist"], (kind * (len(DB) - 1) + np.digitize(km, DB) - 1)[e], np.column_stack([q[:, 0], q[:, 1], q[:, 2], dry * W])[e])
        act = np.column_stack([bc, bc * (sc >= 0.001), bc * (sc >= 0.003)]) * W[:, None]
        z = (lk != 1) & (bc > 0) & (host == 0) & fit
        add(o["bcage"], ((oreg * KK + kind) * 15 + i15)[z], act[z])
        add(o["coag"].reshape(60, 1), i15 * 4 + np.clip(nco - 1, 0, 3), W[:, None])
        sol = (m[:, [S("SO4"), S("NO3"), S("NH4"), S("Cl")]].sum(1)) / np.maximum(dry, 1e-300)
        sq = np.column_stack([m[:, S("Na")] / 0.023, m[:, S("Cl")] / 0.0355]) * W[:, None]
        dq = np.column_stack([dry, dry * (sol > 0.01), dry * (sol > 0.05), sol > 0.01, sol > 0.05, np.ones(len(c))]) * W[:, None]
        big = (dd >= 1e-6).astype(int)
        la, lo = np.degrees(CLA[c]), (np.degrees(CLO[c]) + 180) % 360 - 180
        for i, (_, a0, a1, o0, o1, sf) in enumerate(RECEPTORS):
            r = (la >= a0) & (la <= a1) & ((lo >= o0) & (lo <= o1) | (lo + 360 <= o1))
            if sf:
                r &= LAND[c] == (sf == 1)
            if not r.any():
                continue
            add(o["app"][i], ((kind * OO + oreg) * 8 + i7)[r], q[r])
            x = r & e
            add(o["foot"][i], col[x], q[x][:, :2])
            add(o["saltall"][seg, i], big[r], sq[r])
            x = r & (kind == 4) & (nco == 1)
            add(o["salt"][i], (big * 15 + i15)[x], sq[x])
            x = r & (kind == 12)
            add(o["dustall"][i], big[x], dq[x])
            x &= nco == 1
            add(o["dust"][i], (big * 15 + i15)[x], dq[x])
    return {k: x.astype(np.float32) for k, x in o.items()}


def near(f):
    with netCDF4.Dataset(f) as d:
        if d.n_particles == 0:
            return {}
        cid, lev, npart, vol, hgt = read(d, "cell_id", "level", "n_part", "volume", "height")
        out = {}
        for n, cell in CELLS.items():
            if not (cid == cell + 1).any():
                continue
            b = np.repeat(np.arange(len(npart)), npart)
            s = cid[b] == cell + 1
            w, src, ct, ze, m = (np.array(d[v][:])[s] for v in ("part_num_conc", "part_source", "part_create_time", "part_zeta", "part_mass"))
            b = b[s]
            out[n] = np.column_stack([lev[b], hgt[b], ze, w * vol[b], src, (d.time_since_2000_s - ct) / 86400.0, m])
    return out


def last(d):
    fs = sorted(glob.glob(d + "/particles_s*_r*.nc"))
    st = max(os.path.basename(f)[11:19] for f in fs)
    return [f for f in fs if os.path.basename(f)[11:19] == st]


def cell_of(a, o):
    a, o = np.radians(a), np.radians(o)
    return int(np.argmax(np.sin(CLA) * np.sin(a) + np.cos(CLA) * np.cos(a) * np.cos(CLO - o)))


CELLS = {n: cell_of(*p) for n, p in PLACES.items()}
if mode == "places":
    acc = {n: [] for n in PLACES}
    with Pool(NPROC) as pool:
        for o in pool.imap_unordered(near, last(dirs[0]), chunksize=4):
            for n, v in o.items():
                acc[n].append(v)
    np.savez_compressed(out_file, spec=np.array(SPEC), **{n.replace(" ", "_"): np.concatenate(v) for n, v in acc.items() if v})
else:
    tot = empty()
    jobs = []
    for seg, d in enumerate(dirs):
        fs = last(d)
        jobs += [(seg, fs[i:i + 8]) for i in range(0, len(fs), 8)]
    with Pool(NPROC) as pool:
        for k, o in enumerate(pool.imap_unordered(work, jobs)):
            for v in tot:
                tot[v] += o[v]
            if k % 500 == 0:
                print("chunk", k, "of", len(jobs), flush=True)
    a = tot["app"][0]
    print("low number %.4e  ccn %.4e; app total equals cell total: %.6f" % (a[..., 0].sum(), a[..., 1].sum(), a[..., 1].sum() / tot["cellk"][..., 0].sum()))
    np.savez_compressed(out_file, receptors=np.array([x[0] for x in RECEPTORS]), a7=A7, a15=A15, af=AF, db=DB, sz=SZ,
                        **{k: x.astype(np.float32) for k, x in tot.items()})
print("wrote", out_file)
