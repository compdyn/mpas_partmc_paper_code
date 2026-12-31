#!/usr/bin/env python3
"""Reduce the zonal means of the year run to the part that the figures use.

  python y2_zonal_reduce.py Y2_ZONAL.npz ../data/y2_zonal_summary.npz

Y2_ZONAL.npz is the output of analysis/y2_zonal.py. The summary keeps the monthly zonal means
(kg m-3) of the mass of sulfate, BC, primary and secondary organic matter, nitrate and ammonium
and of the particle number, with the volume and the mean height of each latitude band and level.
"""
import sys

import numpy as np

d = np.load(sys.argv[1], allow_pickle=True)
names = [str(x) for x in d["names"]]
keep = ["m_so4", "m_bc", "m_pom", "m_soa", "m_no3", "m_nh4", "num"]
np.savez_compressed(sys.argv[2], names=np.array(keep), zon=d["zon"][:, [names.index(k) for k in keep]],
                    zvol=d["zvol"], zhgt=d["zhgt"], lat_edges=d["lat_edges"], ndays=d["ndays"])
