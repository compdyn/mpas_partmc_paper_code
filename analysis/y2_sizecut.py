#!/usr/bin/env python3
"""What size-selective instruments would sample of the simulated aerosol, from the 36 particle snapshots of 2022.

  python y2_sizecut.py RUNS_DIR OUT_DIR        (NPROC from the environment)

One file per snapshot, OUT_DIR/cut_NN.npz:
  sfc[cell, species, cut]    mass concentration (kg m-3) in the lowest layer; cuts: total; aerodynamic
                             diameter below 10 and 2.5 um with the particle water of the snapshot; aerodynamic
                             diameter below 1 um of the dry particle; geometric dry diameter below 1 um
  bc[level, lat, lon, sel]   BC mass (kg) on a 5-degree grid: all, and with a BC core of 90 to 550 nm (volume
                             equivalent, 1800 kg m-3), the range of the SP2 on ATom; vol is the air volume (m3)
"""
import glob
import os
import sys
from multiprocessing import Pool

import netCDF4
import numpy as np

runs, outdir = sys.argv[1:3]
SPEC = "SO4,NO3,Cl,NH4,MSA,ARO1,ARO2,ALK1,OLE1,API1,API2,LIM1,LIM2,CO3,Na,Ca,OIN,OC,BC,H2O".split(",")
DENS = np.array([1800, 1800, 2200, 1800, 1800, 1400, 1400, 1400, 1400, 1400, 1400, 1400, 1400,
                 2600, 2200, 2600, 2600, 1000, 1800, 1000.0])
GI = [[18], [17], list(range(5, 13)), [0], [1], [3]]       # BC, POM, SOA, SO4, NO3, NH4
NC, NK = 40962, 55


def diam(v):
    return (6.0 * v / np.pi) ** (1.0 / 3.0)


def one(f):
    with netCDF4.Dataset(f) as d:
        n = d.n_particles
        cid = np.array(d["cell_id"][:]) - 1
        lev = np.array(d["level"][:])
        npart = np.array(d["n_part"][:])
        la = np.degrees(np.array(d["lat"][:]))
        lo = np.degrees(np.array(d["lon"][:]))
        cvol = np.array(d["volume"][:]).astype(float)
        m = np.array(d["part_mass"][:n]).astype(float)
        w = np.array(d["part_num_conc"][:n]).astype(float)
    i = np.clip(((la + 90) / 5).astype(int), 0, 35)
    j = np.clip((((lo + 180) % 360) / 5).astype(int), 0, 71)
    box = ((lev - 1) * 36 + i) * 72 + j
    nb = NK * 36 * 72
    vol = np.bincount(box, weights=cvol, minlength=nb)
    cell = np.repeat(np.arange(len(npart)), npart)
    core = diam(m[:, 18] / DENS[18])
    x = m[:, 18] * w * cvol[cell]
    s = (core >= 90e-9) & (core <= 550e-9)
    bc = np.stack([np.bincount(box[cell], weights=x, minlength=nb),
                   np.bincount(box[cell[s]], weights=x[s], minlength=nb)], axis=1)
    p = lev[cell] == 1
    m, w, c = m[p], w[p], cid[cell[p]]
    v = m / DENS
    dry = v[:, :19].sum(1)
    wet = v.sum(1)
    ddry = diam(dry)
    adry = ddry * np.sqrt(m[:, :19].sum(1) / np.maximum(dry, 1e-300) / 1000.0)
    awet = diam(wet) * np.sqrt(m.sum(1) / np.maximum(wet, 1e-300) / 1000.0)
    sel = [np.ones(len(c), bool), awet < 10e-6, awet < 2.5e-6, adry < 1e-6, ddry < 1e-6]
    u = np.unique(c)
    k = np.searchsorted(u, c)
    sfc = np.zeros((len(u), 6, 5))
    for a, g in enumerate(GI):
        y = m[:, g].sum(1) * w
        for b, q in enumerate(sel):
            sfc[:, a, b] = np.bincount(k, weights=y * q, minlength=len(u))
    return u, sfc, bc, vol


os.makedirs(outdir, exist_ok=True)
for seg in range(10, 46):
    out = "%s/cut_%02d.npz" % (outdir, seg)
    if os.path.exists(out):
        continue
    files = sorted(glob.glob("%s/y2_%02d/pmc_out/particles_s*_r*.nc" % (runs, seg)))
    last = max(os.path.basename(f)[11:19] for f in files)
    files = [f for f in files if os.path.basename(f)[11:19] == last]
    sfc, bc, vol = np.zeros((NC, 6, 5)), 0.0, 0.0
    with Pool(int(os.environ.get("NPROC", "64"))) as pool:
        for u, a, b, v in pool.imap_unordered(one, files, chunksize=2):
            sfc[u] += a
            bc = bc + b
            vol = vol + v
    np.savez_compressed(out + ".tmp.npz", sfc=sfc.astype(np.float32), bc=bc.reshape(NK, 36, 72, 2).astype(np.float32),
                        vol=vol.reshape(NK, 36, 72).astype(np.float32))
    os.replace(out + ".tmp.npz", out)
    t = sfc.sum(0)
    print(seg, len(files), "share below the cuts (BC POM SOA SO4 NO3 NH4):", np.round(t[:, 1:] / t[:, :1], 2).tolist(),
          "BC in 90-550: %.3f" % (bc[:, 1].sum() / bc[:, 0].sum()), flush=True)
