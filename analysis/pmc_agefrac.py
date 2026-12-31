#!/usr/bin/env python3
"""Age structure of the aerosol in MPAS-PartMC particle output, for spin-up estimates.

  python pmc_agefrac.py STEP RUN_DIR START       (START: clean-start date, e.g. 2021-10-01; NPROC)

Reads RUN_DIR/pmc_out/particles_s<STEP>_r*.nc. A particle's age is the output time less
the create time of its first component. Particles created at the clean start (age within
0.5 d of the run age) are the initial background. For each region, layer and quantity,
prints the share carried by particles older than T days. In a run that has gone long
enough, that share is what a window started T days earlier from a clean start would lack
(the first-order spin-up deficit); the initial share bounds what is older than the run.

Also writes RUN_DIR/agefrac_<STEP>.npz with the share older than every 0.5 d age, for plots.

Quantities: number, number of particles above 100 nm dry diameter (CCN-sized, at 1700
kg m^-3), dry mass and the mass of BC, OM, SO4, NO3, NH4, sea salt and dust. Shares are
of concentration summed over the boxes of the region and layer (the 120 km mesh has nearly
equal cell areas, so this is area-weighted within a layer).
"""
import glob
import os
import sys
from datetime import datetime
from multiprocessing import Pool

import netCDF4
import numpy as np

step, run, start = int(sys.argv[1]), sys.argv[2], sys.argv[3]
NPROC = int(os.environ.get("NPROC", "32"))
T0 = (datetime.strptime(start, "%Y-%m-%d") - datetime(2000, 1, 1)).total_seconds()
TS = [2, 4, 7, 10, 14, 21, 28, 42, 60]
REG = [("arctic >66N", 66, 91), ("40-66N", 40, 66), ("0-40N", 0, 40), ("0-40S", -40, 0),
       ("<40S", -91, -40)]
LAY = [("lev 1-3", 1, 3), ("lev 4-15", 4, 15), ("lev 16-30", 16, 30)]
GRP = {"BC": ["BC"], "OM": ["OC", "API1", "API2", "LIM1", "LIM2", "ARO1", "ARO2", "ALK1",
       "OLE1"], "SO4": ["SO4"], "NO3": ["NO3"], "NH4": ["NH4"], "seasalt": ["Na", "Cl"],
       "dust": ["OIN", "CO3", "Ca"]}
QN = ["num", "num>100nm", "dry"] + list(GRP)
EDGES = np.append(np.arange(0.0, 120.01, 0.5), 1e9)   # age bins in days (0.5 d)
M100 = np.pi / 6 * (100e-9) ** 3 * 1700.0


def one(f):
    """Per (region, layer, quantity, age bin) concentration sums, plus the initial share."""
    acc = np.zeros((len(REG), len(LAY), len(QN), len(EDGES) - 1 + 1))
    with netCDF4.Dataset(f) as d:
        names = d.species.split(",")
        t = d.time_since_2000_s
        if d.dimensions["particle"].size == 0:
            return acc, t
        lat = np.degrees(d["lat"][:]) if abs(d["lat"][:]).max() < 3.2 else d["lat"][:]
        lev = d["level"][:]
        npart = d["n_part"][:]
        m = d["part_mass"][:].astype(float)
        w = d["part_num_conc"][:].astype(float)
        ct = d["part_create_time"][:].astype(float)
    cl = np.repeat(lat, npart)
    lv = np.repeat(lev, npart)
    age = (t - ct) / 86400.0
    run_age = (t - T0) / 86400.0
    init = age > run_age - 0.5
    dry = [i for i, s in enumerate(names) if s != "H2O"]
    md = m[:, dry].sum(1)
    q = [w, w * (md > M100), w * md]
    for g, sp in GRP.items():
        idx = [names.index(s) for s in sp if s in names]
        q.append(w * m[:, idx].sum(1) if idx else 0 * w)
    b = np.clip(np.searchsorted(EDGES, age, side="right") - 1, 0, len(EDGES) - 2)
    for ir, (_, lo, hi) in enumerate(REG):
        for il, (_, l0, l1) in enumerate(LAY):
            sel = (cl >= lo) & (cl < hi) & (lv >= l0) & (lv <= l1)
            if not sel.any():
                continue
            for iq, x in enumerate(q):
                acc[ir, il, iq, :-1] += np.bincount(b[sel], weights=x[sel], minlength=len(EDGES) - 1)
                acc[ir, il, iq, -1] += x[sel & init].sum()
    return acc, t


files = sorted(glob.glob(f"{run}/pmc_out/particles_s{step:08d}_r*.nc"))
with Pool(NPROC) as p:
    res = p.map(one, files)
acc = sum(r[0] for r in res)
t = res[0][1]
# curves for plotting: share older than each bin edge, per region, layer, quantity
a = acc[..., :-1]
tot = a.sum(-1, keepdims=True)
older = np.flip(np.cumsum(np.flip(a, -1), -1), -1) / np.where(tot > 0, tot, 1)
np.savez(f"{run}/agefrac_{step}.npz", age=EDGES[:-1], older=older, init=acc[..., -1] / np.where(tot[..., 0] > 0, tot[..., 0], 1),
         regions=[r[0] for r in REG], layers=[l[0] for l in LAY], quantities=QN, run_age=(t - T0) / 86400)
print(f"{run} step {step}: {len(files)} files, run age {(t - T0) / 86400:.1f} d at output")
print("share carried by particles older than T days; 'init' = on initial background particles")
hdr = "".join(f"{'>' + str(T) + 'd':>7}" for T in TS) + f"{'init':>7}"
for ir, (rn, _, _) in enumerate(REG):
    for il, (ln, _, _) in enumerate(LAY):
        print(f"== {rn}, {ln}")
        print(f"{'':12}{hdr}")
        for iq, qn in enumerate(QN):
            a = acc[ir, il, iq]
            tot = a[:-1].sum()
            if tot <= 0:
                continue
            older = [a[np.searchsorted(EDGES, T):-1].sum() / tot for T in TS]
            print(f"{qn:12}" + "".join(f"{x:7.3f}" for x in older) + f"{a[-1] / tot:7.3f}")
