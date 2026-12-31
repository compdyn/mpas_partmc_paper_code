#!/usr/bin/env python3
"""Particle-level statistics of MPAS-PartMC particle output (atm_partmc_output, format 3).

  python pmc_partstats.py STEP RUN_DIR [RUN_DIR ...]      (NPROC from env)

For each run, reads RUN_DIR/pmc_out/particles_s<STEP>_r*.nc and computes per grid box
(cell, level) with at least 2 particles:
  n            computational particles
  ESS_n        (sum w)^2 / sum w^2: effective particles of the number distribution
  ESS_m        the same with w * dry mass: effective particles of the mass distribution
  ESS_bc, ESS_dust, ESS_ss, ESS_so4   the same with w * mass of that species group
               (boxes where the group has a mass fraction above 1e-3 only)
  levels       spread of weight levels (max - min of log2 w)
  top1_m       share of the box's dry mass in its single heaviest particle (w m)
  coag         share of number in particles with more than one component
  fresh_age    mass-weighted median age of the first component (days)
  distinct     share of particles with distinct masses (clones from splitting are not)
Reports, per run, the median and 10th percentile over boxes in three layers (levels 1-10,
11-25, 26-55), and the number of files, bytes per particle and the output time from the run
log. ESS_m / n near 1 means the mass is spread over all particles; ESS_m much below ESS_n
means a few particles carry the mass, the case number-mass weighting is meant to fix.
"""
import glob
import os
import re
import sys
from multiprocessing import Pool

import netCDF4
import numpy as np

step, runs = int(sys.argv[1]), sys.argv[2:]
NPROC = int(os.environ.get("NPROC", "64"))
GRP = {"bc": ["BC"], "dust": ["OIN", "CO3", "Ca"], "ss": ["Na", "Cl"], "so4": ["SO4"]}
LAYERS = [(1, 10), (11, 25), (26, 55)]


def ess(x):
    s2 = (x ** 2).sum()
    return x.sum() ** 2 / s2 if s2 > 0 else np.nan


def one(f):
    with netCDF4.Dataset(f) as d:
        names = d.species.split(",")
        t = d.time_since_2000_s
        if d.dimensions["particle"].size == 0:
            return np.zeros((0, 13))
        lev = d["level"][:]
        npart = d["n_part"][:]
        start = d["part_start"][:]
        m = d["part_mass"][:].astype(float)  # (part, spec)
        w = d["part_num_conc"][:].astype(float)
        nc = d["part_n_comp"][:]
        ct = d["part_create_time"][:]
    dry = [i for i, s in enumerate(names) if s != "H2O"]
    md = m[:, dry].sum(1)
    gi = {g: [names.index(s) for s in sp if s in names] for g, sp in GRP.items()}
    out = []
    for c in range(len(npart)):
        n = int(npart[c])
        if n < 2:
            continue
        sl = slice(int(start[c]), int(start[c]) + n)
        ww, mm = w[sl], md[sl]
        row = [lev[c], n, ess(ww), ess(ww * mm)]
        M = (ww * mm).sum()
        for g in GRP:
            mg = m[sl][:, gi[g]].sum(1) if gi[g] else np.zeros(n)
            row.append(ess(ww * mg) if M > 0 and (ww * mg).sum() > 1e-3 * M else np.nan)
        lw = np.log2(ww)
        row += [lw.max() - lw.min(), (ww * mm).max() / M if M > 0 else np.nan,
                ww[nc[sl] > 1].sum() / ww.sum()]
        age = (t - ct[sl]) / 86400.0
        o = np.argsort(age)
        cw = np.cumsum((ww * mm)[o])
        row.append(age[o][np.searchsorted(cw, 0.5 * cw[-1])] if M > 0 else np.nan)
        # distinct particles: clones from splitting share their masses exactly
        row.append(len(np.unique(m[sl][:, dry], axis=0)) / n)
        out.append(row)
    return np.array(out).reshape(-1, 13)


COLS = ["n", "ESS_n", "ESS_m", "ESS_bc", "ESS_dust", "ESS_ss", "ESS_so4", "levels", "top1_m", "coag", "age_m",
        "distinct"]
for run in runs:
    files = sorted(glob.glob(os.path.join(run, "pmc_out", f"particles_s{step:08d}_r*.nc")))
    if not files:
        print(f"{run}: no files for step {step}")
        continue
    with Pool(NPROC) as p:
        a = np.vstack(p.map(one, files, chunksize=4))
    size = sum(os.path.getsize(f) for f in files)
    n_tot = a[:, 1].sum()
    wall = ""
    logs = glob.glob(os.path.join(run, "log.atmosphere.0*.out"))
    if logs:
        lines = [l for l in open(sorted(logs)[0]) if f"PartMC output step {step}:" in l]
        if lines:
            wall = lines[-1].strip().split("took")[-1].strip()
    print(f"\n== {os.path.basename(run.rstrip('/'))} step {step}: {len(files)} files, {size / 1e9:.2f} GB, "
          f"{n_tot:.3g} particles in {len(a)} boxes, {size / max(n_tot, 1):.0f} B per particle, write {wall}")
    print(f"{'layer':8s}" + "".join(f"{c:>15s}" for c in COLS) + "   (median [p10])")
    for lo, hi in LAYERS:
        s = (a[:, 0] >= lo) & (a[:, 0] <= hi)
        row = f"{lo:>3d}-{hi:<4d}"
        for j in range(1, 13):
            v = a[s, j]
            v = v[np.isfinite(v)]
            row += f"{np.median(v):9.3g}[{np.percentile(v, 10):5.2g}]" if len(v) else f"{'-':>15s}"
        print(row)
    np.save(os.path.join(run, f"partstats_s{step:08d}.npy"), a)
