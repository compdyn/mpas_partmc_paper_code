#!/usr/bin/env python3
"""Global burdens and deposition in the monthly means of the data archive, against the budget written by the model.

  python archive_check.py ARCHIVE_DIR y2_budget.json       (data/y2_budget.json)

The budget comes from the model's log files, so it is independent of the files the archive was made from.
"""
import glob
import json
import sys

import netCDF4
import numpy as np

BURDEN = {"BC": "m_bc", "POM": "m_pom", "SO4": "m_so4", "NO3": "m_no3", "NH4": "m_nh4", "SOA": "m_soa", "seasalt": "m_seasalt", "dust": "m_dust"}
b = json.load(open(sys.argv[2]))
worst = {"burden": 0, "dry": 0, "convective": 0}
for f, m in zip(sorted(glob.glob(sys.argv[1] + "/monthly_means_*.nc")), b["monthly"], strict=True):
    assert f.endswith("%d-%02d.nc" % (m["year"], m["month"]))
    with netCDF4.Dataset(f) as d:
        area = d["area"][:].astype(float)
        vol = area[:, None] * d["thickness"][:]
        for g, v in BURDEN.items():
            i = b["groups"].index(g)
            s = 86400e-9 * m["days"]
            r = {"burden": 1e-9 * (d[v][:] * vol).sum() / m["burden_Tg"][i],
                 "dry": s * (d["dep_dry_" + v[2:]][:] * area).sum() / m["dry_Tg"][i],
                 "convective": s * (d["dep_cwet_" + v[2:]][:] * area).sum() / m["wet_conv_Tg"][i]}
            for k in r:
                worst[k] = max(worst[k], abs(r[k] - 1))
            print(f[-10:-3], "%-8s" % g, " ".join("%s %.4f" % x for x in r.items()))
print("largest relative differences:", worst)
