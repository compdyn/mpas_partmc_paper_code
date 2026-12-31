#!/usr/bin/env python3
"""Reduced data for the figures of Section 5, from the output of the analysis jobs on Perlmutter.

  python history_data.py Y2_ANA_DIR

Reads y2_parents.npz (analysis/y2_parents.py), y2_history.npz and y2_hplaces.npz (analysis/y2_history.py) and y2_col_28.npz (analysis/y2_columns.py);
writes ../data/y2_parents.npz, ../data/y2_history.npz, ../data/y2_places_jul.npz and ../data/y2_columns_jul.npz.
"""
import shutil
import sys

import numpy as np
from plotlib import DATA

src = sys.argv[1]
FOOT = ["Europe", "North Atlantic", "Arctic", "Amazon", "Southern Ocean", "tropical Pacific"]
PLACES = ["Central_Europe", "Central_Africa", "Southern_Ocean", "Tropical_Atlantic"]
z = np.load(src + "/y2_history.npz")
rec = [str(x) for x in z["receptors"]]
np.savez_compressed(DATA / "y2_history.npz", foot_names=np.array(FOOT), foot_ccn=z["foot"][[rec.index(r) for r in FOOT], :, 1],
                    carrier=z["cellk"][..., 1:], **{k: z[k] for k in ("receptors", "a7", "a15", "af", "sz", "db", "app", "dist", "surv",
                                                                    "salt", "dust", "saltall", "dustall", "lab", "bcage", "coag")})
z = np.load(src + "/y2_hplaces.npz")
np.savez_compressed(DATA / "y2_places_jul.npz", spec=z["spec"], **{k: z[k].astype(np.float32) for k in PLACES})
z = np.load(src + "/y2_col_28.npz")
use = ["m_bc", "m_dust", "m_seasalt", "mage_bc", "msub_bc", "msub_dust", "msub_seasalt", "msub_pom", "msub_soa", "msub_sia", "mh_a"]
names = [str(x) for x in z["names"]]
np.savez_compressed(DATA / "y2_columns_jul.npz", names=np.array(use), col=z["col"][:, [names.index(n) for n in use]],
                    bc_origin=z["bc_origin"], lat=z["lat"], lon=z["lon"], time=z["time"])
shutil.copy(src + "/y2_parents.npz", DATA / "y2_parents.npz")
