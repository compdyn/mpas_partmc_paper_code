#!/usr/bin/env python3
"""Statistics of the particle snapshots of the year run, for the paper's figures.

  python y2_snap.py RUNS_DIR PREFIX MESH_FILE OUT.npz        (NPROC from the environment)

Reads the snapshot at the end of every segment, RUNS_DIR/PREFIX_NN/pmc_out/particles_s*_r*.nc
(all grid cells, all computational particles), and sums over the grid cells of each region
and layer group. All sums are weighted by the number of real particles that a computational
particle represents in its grid cell (number concentration times cell volume).

Per snapshot, region and layer group:
  nk[d, kappa]      number by dry diameter and hygroscopicity kappa
  mk[d, kappa]      dry mass by dry diameter and kappa
  bcw[frac]         BC mass by the BC mass fraction of the particle
  bcd[d, frac]      BC mass by dry diameter and BC mass fraction
  src[kind, q]      by source kind of the particle: number, CCN at 0.1, 0.3 and 1.0 %, dry mass,
                    and the mass of each species group (GROUPS)
  age[bin, q]       number, BC, sulfate and dry mass by time since emission of the particle,
                    for particles whose label is not the initial background
  agesum[q, j]      for the same particles and quantities: sum of the quantity, sum of quantity
                    times age (days); for BC also divided into particles that activate at 0.3 %
                    and those that do not (q = 4, 5)
  bg[q]             number, BC, sulfate and dry mass on particles labelled initial background
  bcreg[region_of_origin, k]  BC mass by region of origin, and BC mass times age
  coat[d, k]        for particles with BC: BC mass by BC-core diameter and by the ratio of
                    particle dry diameter to core diameter
  ncomp[c]          number by the number of coagulation events (0, 1, 2, 3+)
and per snapshot and layer group, over the grid cells with at least 2 particles:
  ess[layer, stat]  median over cells of the particle count and the effective sample sizes of
                    number and of dry mass
"""
import glob
import os
import sys
from multiprocessing import Pool

import netCDF4
import numpy as np

runs_dir, prefix, mesh_file, out_file = sys.argv[1:5]
NPROC = int(os.environ.get("NPROC", "64"))

SPEC = "SO4,NO3,Cl,NH4,MSA,ARO1,ARO2,ALK1,OLE1,API1,API2,LIM1,LIM2,CO3,Na,Ca,OIN,OC,BC,H2O".split(",")
DENS = np.array([1800, 1800, 2200, 1800, 1800, 1400, 1400, 1400, 1400, 1400, 1400, 1400, 1400,
                 2600, 2200, 2600, 2600, 1000, 1800, 1000.0])
KAPPA = np.array([0.65, 0.65, 1.28, 0.65, 0.53, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1,
                  0.53, 1.28, 0.53, 0.1, 0.1, 0.0, 0.0])
GROUPS = {"BC": ["BC"], "POM": ["OC"], "SOA": ["ARO1", "ARO2", "ALK1", "OLE1", "API1", "API2", "LIM1", "LIM2"],
          "SO4": ["SO4"], "NO3": ["NO3"], "NH4": ["NH4"], "MSA": ["MSA"], "seasalt": ["Na", "Cl"],
          "dust": ["OIN", "CO3", "Ca"]}
GI = [[SPEC.index(s) for s in v] for v in GROUPS.values()]
DRY = np.arange(19)
D_EDGES = np.logspace(-8.3, -4.3, 49)          # 5 nm to 50 um, 12 bins per decade
K_EDGES = np.linspace(0.0, 1.3, 27)
F_EDGES = np.linspace(0.0, 1.0, 21)
A_EDGES = np.array([0, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 14, 21, 28, 42, 60, 90, 120, 180, 270, 365, 460, 1e9])
C_EDGES = np.array([1.0, 1.05, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 6.0, 10.0, 1e9])
LAYERS = [(1, 3), (4, 15), (16, 30), (31, 55)]
REGIONS = [("global", -90, 90, -180, 180, 0), ("land", -90, 90, -180, 180, 1),
           ("ocean", -90, 90, -180, 180, 2), ("Arctic", 66, 90, -180, 180, 0),
           ("40-66N", 40, 66, -180, 180, 0), ("0-40N", 0, 40, -180, 180, 0),
           ("0-40S", -40, 0, -180, 180, 0), ("40-90S", -90, -40, -180, 180, 0),
           ("East Asia", 20, 45, 100, 125, 1), ("South Asia", 8, 32, 68, 92, 1),
           ("Europe", 36, 60, -10, 30, 1), ("eastern North America", 28, 50, -95, -70, 1),
           ("central Africa", -15, 10, 10, 35, 1), ("Amazon", -20, 0, -70, -45, 1),
           ("Sahara", 15, 30, -10, 30, 1), ("North Atlantic", 30, 55, -50, -15, 2),
           ("Southern Ocean", -65, -45, -180, 180, 2), ("tropical Pacific", -15, 15, -170, -110, 2)]
NR, NL, NKIND = len(REGIONS), len(LAYERS), 16
NQ = 5 + len(GROUPS)

with netCDF4.Dataset(mesh_file) as nc:
    land = np.squeeze(np.array(nc["landmask"][:])) > 0.5


def empty():
    nd, nk, nf = len(D_EDGES) - 1, len(K_EDGES) - 1, len(F_EDGES) - 1
    return dict(nk=np.zeros((NR, NL, nd, nk)), mk=np.zeros((NR, NL, nd, nk)),
                bcw=np.zeros((NR, NL, nf)), bcd=np.zeros((NR, NL, nd, nf)),
                src=np.zeros((NR, NL, NKIND, NQ)), age=np.zeros((NR, NL, len(A_EDGES) - 1, 4)),
                ncomp=np.zeros((NR, NL, 4)), agesum=np.zeros((NR, NL, 6, 2)), bg=np.zeros((NR, NL, 4)),
                bcreg=np.zeros((NR, NL, 16, 2)), coat=np.zeros((NR, NL, len(D_EDGES) - 1, len(C_EDGES) - 1)))


def one(f):
    out = empty()
    with netCDF4.Dataset(f) as d:
        n = d.n_particles
        if n == 0:
            return out, np.zeros((0, 4)), 0.0
        t = d.time_since_2000_s
        cid = np.array(d["cell_id"][:]) - 1
        lev = np.array(d["level"][:])
        npart = np.array(d["n_part"][:])
        clat = np.degrees(np.array(d["lat"][:]))
        clon = np.degrees(np.array(d["lon"][:]))
        cvol = np.array(d["volume"][:])
        temp = np.array(d["temperature"][:]).astype(float)
        m = np.array(d["part_mass"][:n]).astype(float)
        w = np.array(d["part_num_conc"][:n])
        src = np.array(d["part_source"][:n])
        ct = np.array(d["part_create_time"][:n])
        ncmp = np.array(d["part_n_comp"][:n])
    clon = np.where(clon > 180, clon - 360, clon)
    cell = np.repeat(np.arange(len(npart)), npart)
    W = w * cvol[cell]                               # real particles represented
    v = m[:, DRY] / DENS[DRY]
    vd = v.sum(1)
    md = m[:, DRY].sum(1)
    dd = (6.0 * vd / np.pi) ** (1.0 / 3.0)
    kap = (v * KAPPA[DRY]).sum(1) / np.maximum(vd, 1e-300)
    T = temp[cell]
    A = 4.0 * 0.073 * 0.018 / (8.314 * T * 1000.0)
    sc = np.sqrt(4.0 * A ** 3 / (27.0 * np.maximum(kap, 1e-12) * dd ** 3))   # critical supersaturation (fraction)
    fbc = m[:, 18] / np.maximum(md, 1e-300)
    kind = np.clip(src % 16, 0, NKIND - 1)
    age = (t - ct) / 86400.0
    gm = np.stack([m[:, g].sum(1) for g in GI], axis=1)
    q = np.column_stack([np.ones(n), sc < 0.001, sc < 0.003, sc < 0.01, md, gm]) * W[:, None]
    idd = np.clip(np.digitize(dd, D_EDGES) - 1, 0, len(D_EDGES) - 2)
    ik = np.clip(np.digitize(kap, K_EDGES) - 1, 0, len(K_EDGES) - 2)
    iff = np.clip(np.digitize(fbc, F_EDGES) - 1, 0, len(F_EDGES) - 2)
    ia = np.clip(np.digitize(age, A_EDGES) - 1, 0, len(A_EDGES) - 2)
    ic = np.clip(ncmp - 1, 0, 3)
    plev = lev[cell]
    pland = land[cid][cell]
    plat, plon = clat[cell], clon[cell]
    hasbc = m[:, 18] > 0
    isbg = kind == 1
    oreg = np.clip((src // 16) % 16, 0, 15)
    dcore = (6.0 * v[:, 18] / np.pi) ** (1.0 / 3.0)
    idc = np.clip(np.digitize(dcore, D_EDGES) - 1, 0, len(D_EDGES) - 2)
    icr = np.clip(np.digitize(dd / np.maximum(dcore, 1e-30), C_EDGES) - 1, 0, len(C_EDGES) - 2)
    act3 = sc < 0.003
    nd, nk, nf = len(D_EDGES) - 1, len(K_EDGES) - 1, len(F_EDGES) - 1
    for j, (k0, k1) in enumerate(LAYERS):
        inl = (plev >= k0) & (plev <= k1)
        for i, (_, a0, a1, o0, o1, sf) in enumerate(REGIONS):
            s = inl & (plat >= a0) & (plat <= a1) & (plon >= o0) & (plon <= o1)
            if sf == 1:
                s &= pland
            if sf == 2:
                s &= ~pland
            if not s.any():
                continue
            out["nk"][i, j] = np.bincount(idd[s] * nk + ik[s], weights=W[s], minlength=nd * nk).reshape(nd, nk)
            out["mk"][i, j] = np.bincount(idd[s] * nk + ik[s], weights=(W * md)[s], minlength=nd * nk).reshape(nd, nk)
            sb = s & hasbc
            wb = (W * m[:, 18])[sb]
            out["bcw"][i, j] = np.bincount(iff[sb], weights=wb, minlength=nf)
            out["bcd"][i, j] = np.bincount(idd[sb] * nf + iff[sb], weights=wb, minlength=nd * nf).reshape(nd, nf)
            for c in range(NQ):
                out["src"][i, j, :, c] = np.bincount(kind[s], weights=q[s, c], minlength=NKIND)
            sn = s & ~isbg
            for c, col in enumerate((0, 5, 8, 4)):     # number, BC, SO4, dry mass
                out["age"][i, j, :, c] = np.bincount(ia[sn], weights=q[sn, col], minlength=len(A_EDGES) - 1)
                out["agesum"][i, j, c] = [q[sn, col].sum(), (q[sn, col] * age[sn]).sum()]
                out["bg"][i, j, c] = q[s & isbg, col].sum()
            for c, sel in ((4, sn & act3), (5, sn & ~act3)):
                out["agesum"][i, j, c] = [q[sel, 5].sum(), (q[sel, 5] * age[sel]).sum()]
            snb = sn & hasbc
            out["bcreg"][i, j, :, 0] = np.bincount(oreg[snb], weights=q[snb, 5], minlength=16)
            out["bcreg"][i, j, :, 1] = np.bincount(oreg[snb], weights=q[snb, 5] * age[snb], minlength=16)
            nc_ = len(C_EDGES) - 1
            out["coat"][i, j] = np.bincount(idc[sb] * nc_ + icr[sb], weights=wb, minlength=nd * nc_).reshape(nd, nc_)
            out["ncomp"][i, j] = np.bincount(ic[s], weights=W[s], minlength=4)
    # effective sample sizes per grid cell
    start = np.concatenate([[0], np.cumsum(npart)[:-1]])
    ok = npart >= 2
    s1 = np.add.reduceat(w, start)
    s2 = np.add.reduceat(w * w, start)
    x = w * md
    m1 = np.add.reduceat(x, start)
    m2 = np.add.reduceat(x * x, start)
    with np.errstate(divide="ignore", invalid="ignore"):
        ess = np.column_stack([lev, npart, s1 ** 2 / s2, m1 ** 2 / m2])[ok]
    return out, ess, t


res = {}
part_dir = out_file + ".parts"
os.makedirs(part_dir, exist_ok=True)
for seg in range(1, 46):
    pf = "%s/seg_%02d.npz" % (part_dir, seg)
    if os.path.exists(pf):                  # finished segments are kept, so a second job resumes
        q = np.load(pf)
        res[seg] = {k: q[k] for k in q.files}
        continue
    files = sorted(glob.glob("%s/%s_%02d/pmc_out/particles_s*_r*.nc" % (runs_dir, prefix, seg)))
    if not files:
        print("segment", seg, "no files", flush=True)
        continue
    steps = sorted({os.path.basename(f)[11:19] for f in files})
    files = [f for f in files if os.path.basename(f)[11:19] == steps[-1]]
    tot = empty()
    esses = []
    with Pool(NPROC) as pool:
        for out, ess, t in pool.imap_unordered(one, files, chunksize=4):
            for k in tot:
                tot[k] += out[k]
            esses.append(ess)
            if t:
                tt = t
    e = np.concatenate(esses)
    es = np.zeros((NL, 4))
    for j, (k0, k1) in enumerate(LAYERS):
        s = (e[:, 0] >= k0) & (e[:, 0] <= k1)
        es[j] = [np.median(e[s, 1]), np.nanmedian(e[s, 2]), np.nanmedian(e[s, 3]), s.sum()]
    tot["ess"] = es
    tot["time"] = tt
    res[seg] = tot
    np.savez(pf + ".tmp.npz", **tot)
    os.replace(pf + ".tmp.npz", pf)
    print("segment", seg, "files", len(files), "time", tt, "ess", es[0], flush=True)

segs = sorted(res)
save = {k: np.array([res[s][k] for s in segs]) for k in res[segs[0]]}
np.savez_compressed(out_file, segs=np.array(segs), d_edges=D_EDGES, k_edges=K_EDGES, f_edges=F_EDGES,
                    a_edges=A_EDGES, c_edges=C_EDGES, layers=np.array(LAYERS), regions=np.array([r[0] for r in REGIONS]),
                    groups=np.array(list(GROUPS)), q_names=np.array(["num", "ccn0p1", "ccn0p3", "ccn1p0", "dry"] + list(GROUPS)),
                    **{k: v.astype(np.float32) if v.ndim > 2 else v for k, v in save.items() if k != "segs"})
print("wrote", out_file)
