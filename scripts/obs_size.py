#!/usr/bin/env python3
"""Reduce the EBAS size distributions and CCN of 2022 (obs_size_fetch_ebas.py) to monthly means.

  python3 obs_size.py RAW_DIR ../data/station_size_2022.npz

A sample counts if at least 90 % of the bins between the smallest and the largest bin of the file with data are
valid (invalid values are missing in the EBAS files). Per station: mean dN/dlogD (cm-3) by month on the bins of
the file, the number above 50 and 100 nm by month, and the share of the samples of each month that are valid.
The concentrations are at 273.15 K and 1013.25 hPa if EBAS says so (stp).
"""
import os
import re
import sys

import numpy as np

raw, out_file = sys.argv[1:3]
M = np.cumsum([44560, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])   # month starts, days since 1900


def arrays(path):
    out, name = {}, None
    for ln in open(path).read().split("-" * 45, 1)[1].splitlines():
        m = re.match(r"^([A-Za-z_][\w.]*)(\[|$|, )", ln)
        if m and not ln.startswith("["):
            name = m[1]
            out[name] = []
            continue
        if name and ln.strip():
            ln = re.sub(r"^(\[\d+\])+,\s*", "", ln)
            out[name].append(np.array([float(x) for x in ln.split(",")]))
    return {k: np.array(v[0]) if len(v) == 1 else np.array(v) for k, v in out.items() if v and
            len({x.size for x in v}) == 1}


def attr(das, key):
    m = re.search(r'String %s "([^"]*)"' % key, das)
    return m[1] if m else ""


res = {}
for f in sorted(os.listdir(raw)):
    if not f.endswith(".txt"):
        continue
    a, das = arrays(os.path.join(raw, f)), open(os.path.join(raw, f[:-3] + "das")).read()
    dim = "SS" if "SS" in a else "D"
    v = next(k for k in a if k.count(".") == 1 and k.split(".")[0] == k.split(".")[1])
    t = a[v.split(".")[0] + ".time"]
    x = np.atleast_1d(a[dim])
    c = np.atleast_2d(a[v])
    if c.shape != (x.size, t.size):
        c = c.reshape(x.size, t.size)
    mon = np.clip(np.digitize(t, M) - 1, 0, 11)
    key = f[:7] + ("_ccn" if dim == "SS" else "_%d" % sum(k.startswith(f[:7]) for k in res))
    ok_bin = np.isfinite(c).any(1)
    x, c = x[ok_bin], c[ok_bin]
    if dim == "D":
        x = x * (1e-3 if x.max() > 5 else 1.0)                    # to micrometers
        s = np.argsort(x)
        x, c = x[s], c[s]
        good = np.isfinite(c).mean(0) >= 0.9
        c = np.where(good, c, np.nan)
    per_month = 121.0 if ".1h." in f and t.size < 4000 else 243.0
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore")
        mean = np.array([np.nanmean(c[:, mon == m], axis=1) if (mon == m).any() else np.full(x.size, np.nan)
                         for m in range(12)])
    n = np.array([np.isfinite(c[:, mon == m]).any(0).sum() if (mon == m).any() else 0 for m in range(12)])
    r = dict(name=attr(das, "ebas_station_name"), lat=attr(das, "ebas_station_latitude"),
             lon=attr(das, "ebas_station_longitude"), alt=attr(das, "ebas_station_altitude"),
             stp=attr(das, "ebas_volume_std_temperature") + " " + attr(das, "ebas_volume_std_pressure"),
             unit=attr(das, "ebas_unit"), n=n)
    res[key] = (r, x, mean)
    if dim == "D":
        lg = np.log10(x)
        w = np.gradient(lg)
        tot = lambda d0: np.nansum(np.where(x > d0, mean * w, 0), 1).round(0)
        print("%-10s %-22s %7s %8s %6s D %.1f-%.0f nm (%d) %s n %s\n     N50 %s\n     N100 %s" % (
            key, r["name"], r["lat"], r["lon"], r["alt"], 1e3 * x[0], 1e3 * x[-1], x.size, r["stp"], n, tot(0.05),
            tot(0.1)))
    else:
        print("%-10s %-22s %7s %8s %6s SS %s %s n %s" % (key, r["name"], r["lat"], r["lon"], r["alt"], x, r["stp"], n))
        print(np.round(np.nanmean(mean, 0), 1))
np.savez_compressed(out_file, **{"%s|%s" % (k, q): np.array(y) for k, (r, x, m) in res.items()
                                 for q, y in list(r.items()) + [("x", x), ("mean", m)]})
