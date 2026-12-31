"""Reduce AERONET Version 3 Level 2.0 daily data for 2022 to one npz file.

Usage:
    python3 obs_aeronet.py RAW_DIR OUT_NPZ

RAW_DIR holds the files downloaded month by month from the AERONET web
service (https://aeronet.gsfc.nasa.gov/cgi-bin/print_web_data_v3, all sites,
AVG=20 daily averages, if_no_html=1):
    AOD20_2022_MM.txt   Level 2.0 AOD (AOD20=1)
    SDA20_2022_MM.txt   Level 2.0 SDA retrieval (SDA20=1)
    aeronet_locations_v3.txt   site list (only used as a cross-check)

The output follows the AeroCom evaluation of Gliss et al. (2021, ACP):
daily values, and monthly means only where the month has at least 7 valid
days. AOD at 550 nm is interpolated with the Angstrom relation between the
two nearest valid wavelengths: 500 and 675 nm, else 440 and 675 nm, else 440
and 870 nm (aod550_method = 1, 2, 3; 0 where none is available).

Daily arrays are [site, day of year 0..364]; monthly arrays are [site, 12]
with suffix _mon, and ndays_<name> counts the valid days in each month.
Missing values (-999 in the AERONET files) are NaN. The summary is printed.
"""

import os
import sys
import datetime

import numpy as np

YEAR = 2022
NDAY = 365
MIN_DAYS = 7

# output name -> column name in the AERONET files
AOD_COLUMNS = {
    "aod440": "AOD_440nm",
    "aod500": "AOD_500nm",
    "aod675": "AOD_675nm",
    "aod870": "AOD_870nm",
    "ae440_870": "440-870_Angstrom_Exponent",
}
SDA_COLUMNS = {
    "total500": "Total_AOD_500nm[tau_a]",
    "fine500": "Fine_Mode_AOD_500nm[tau_f]",
    "coarse500": "Coarse_Mode_AOD_500nm[tau_c]",
}
# wavelength pairs for interpolation to 550 nm, in order of preference
PAIRS_550 = [(500, 675), (440, 675), (440, 870)]


def read_aeronet(path):
    """Return (header list, list of row lists) of one web service file."""
    header, rows = None, []
    with open(path, errors="replace") as f:
        for line in f:
            line = line.strip().rstrip(",")
            if not line or line.startswith("<"):
                continue
            if line.startswith("AERONET_Site,"):
                header = line.split(",")
            elif header is not None:
                rows.append(line.split(","))
    return header, rows


def to_float(s):
    v = float(s)
    return np.nan if v <= -999.0 else v


def collect(raw_dir, prefix, columns, sites, values):
    """Read the 12 monthly files of one product into values[name][(site, doy)]."""
    nrow = 0
    for month in range(1, 13):
        path = os.path.join(raw_dir, "%s_%d_%02d.txt" % (prefix, YEAR, month))
        header, rows = read_aeronet(path)
        idx = {name: header.index(col) for name, col in columns.items()}
        i_date = [i for i, h in enumerate(header) if h.startswith("Date")][0]
        i_lat = header.index("Site_Latitude(Degrees)")
        i_lon = header.index("Site_Longitude(Degrees)")
        i_elev = header.index("Site_Elevation(m)")
        for r in rows:
            if len(r) < len(header) - 1:
                continue  # truncated line
            dd, mm, yyyy = (int(x) for x in r[i_date].split(":"))
            if yyyy != YEAR:
                continue  # the service pads each request by a day
            doy = (datetime.date(yyyy, mm, dd) - datetime.date(YEAR, 1, 1)).days
            site = r[0]
            if site not in sites:
                sites[site] = (float(r[i_lat]), float(r[i_lon]), float(r[i_elev]))
            for name, i in idx.items():
                v = to_float(r[i])
                if np.isfinite(v):
                    # several instruments on one day: average them
                    values[name].setdefault((site, doy), []).append(v)
            nrow += 1
    return nrow


def angstrom_550(t1, w1, t2, w2):
    """AOD at 550 nm from AOD t1, t2 at wavelengths w1, w2 (nm)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        alpha = -np.log(t1 / t2) / np.log(w1 / w2)
        return t1 * (550.0 / w1) ** (-alpha)


def monthly(daily):
    """Monthly means [site, 12] needing MIN_DAYS valid days, and the counts."""
    starts = [(datetime.date(YEAR, m, 1) - datetime.date(YEAR, 1, 1)).days
              for m in range(1, 13)] + [NDAY]
    nsite = daily.shape[0]
    mean = np.full((nsite, 12), np.nan, dtype=np.float32)
    count = np.zeros((nsite, 12), dtype=np.int16)
    for m in range(12):
        block = daily[:, starts[m]:starts[m + 1]]
        count[:, m] = np.isfinite(block).sum(axis=1)
        ok = count[:, m] >= MIN_DAYS
        with np.errstate(invalid="ignore"):
            mean[ok, m] = np.nanmean(block[ok], axis=1)
    return mean, count


def pct(x, q):
    return np.percentile(x, q) if x.size else np.nan


def main(raw_dir, out_path):
    sites = {}
    values = {name: {} for name in list(AOD_COLUMNS) + list(SDA_COLUMNS)}
    n_aod = collect(raw_dir, "AOD20", AOD_COLUMNS, sites, values)
    n_sda = collect(raw_dir, "SDA20", SDA_COLUMNS, sites, values)

    names = sorted(sites)
    isite = {s: i for i, s in enumerate(names)}
    nsite = len(names)
    lat = np.array([sites[s][0] for s in names])
    lon = np.array([sites[s][1] for s in names])
    elev = np.array([sites[s][2] for s in names])

    daily = {}
    for name, d in values.items():
        a = np.full((nsite, NDAY), np.nan, dtype=np.float32)
        for (site, doy), v in d.items():
            a[isite[site], doy] = np.mean(v)
        daily[name] = a

    aod550 = np.full((nsite, NDAY), np.nan, dtype=np.float32)
    method = np.zeros((nsite, NDAY), dtype=np.int8)
    for k, (w1, w2) in enumerate(PAIRS_550, start=1):
        t1, t2 = daily["aod%d" % w1], daily["aod%d" % w2]
        est = angstrom_550(t1, w1, t2, w2)
        use = np.isnan(aod550) & np.isfinite(est) & (t1 > 0) & (t2 > 0)
        aod550[use] = est[use]
        method[use] = k
    daily["aod550"] = aod550

    out = {"site": np.array(names), "lat": lat, "lon": lon, "elev_m": elev,
           "year": YEAR, "min_days_per_month": MIN_DAYS,
           "aod550_method": method,
           "aod550_method_pairs": np.array(["none", "500-675", "440-675", "440-870"])}
    for name, a in daily.items():
        mean, count = monthly(a)
        out[name] = a
        out[name + "_mon"] = mean
        out["ndays_" + name] = count
    np.savez_compressed(out_path, **out)

    # summary
    print("AERONET V3 Level 2.0 daily, %d, reduced by obs_aeronet.py" % YEAR)
    print("raw dir: %s" % raw_dir)
    print("rows read: AOD %d, SDA %d (days inside %d)" % (n_aod, n_sda, YEAR))
    has_aod = np.isfinite(daily["aod550"]).any(axis=1)
    has_sda = np.isfinite(daily["fine500"]).any(axis=1)
    print("sites with any Level 2.0 data: %d (AOD550 %d, SDA %d)"
          % (nsite, has_aod.sum(), has_sda.sum()))
    loc_path = os.path.join(raw_dir, "aeronet_locations_v3.txt")
    if os.path.exists(loc_path):
        with open(loc_path) as f:
            loc = {line.split(",")[0] for line in f.readlines()[2:]}
        print("sites in aeronet_locations_v3.txt: %d; data sites missing there: %d"
              % (len(loc), len(set(names) - loc)))
    print("sites above 1000 m: %d (with AOD550 %d)"
          % ((elev > 1000).sum(), ((elev > 1000) & has_aod).sum()))
    nd = np.isfinite(daily["aod550"]).sum()
    print("site-days with AOD550: %d; method 500-675 %d, 440-675 %d, 440-870 %d"
          % (nd, (method == 1).sum(), (method == 2).sum(), (method == 3).sum()))
    for name in ["aod550", "ae440_870", "aod500", "fine500", "coarse500"]:
        m = out[name + "_mon"]
        print("site-months (>= %d days) %-10s %5d at %d sites"
              % (MIN_DAYS, name, np.isfinite(m).sum(), np.isfinite(m).any(axis=1).sum()))
    sm = np.isfinite(out["aod550_mon"]).sum(axis=0)
    print("site-months of AOD550 by month: " + " ".join("%d" % n for n in sm))

    for label, sel in [("all sites", np.ones(nsite, bool)),
                       ("sites <= 1000 m", elev <= 1000)]:
        x = out["aod550_mon"][sel]
        x = x[np.isfinite(x)]
        print("monthly AOD550, %s: n %d, mean %.3f, median %.3f, "
              "p5 %.3f, p25 %.3f, p75 %.3f, p95 %.3f, max %.3f"
              % (label, x.size, x.mean(), np.median(x), pct(x, 5), pct(x, 25),
                 pct(x, 75), pct(x, 95), x.max()))

    # SDA consistency: fine + coarse against SDA total, and SDA total against
    # the AOD product at 500 nm on the same days
    f, c, t = daily["fine500"], daily["coarse500"], daily["total500"]
    ok = np.isfinite(f) & np.isfinite(c) & np.isfinite(t)
    rel = (f[ok] + c[ok] - t[ok]) / t[ok]
    print("SDA fine+coarse vs total at 500 nm: %d days, median |rel diff| %.2e, "
          "max %.2e" % (ok.sum(), np.median(np.abs(rel)), np.abs(rel).max()))
    a5 = daily["aod500"]
    ok = np.isfinite(a5) & np.isfinite(t) & (a5 > 0)
    rel = (t[ok] - a5[ok]) / a5[ok]
    print("SDA total vs AOD product at 500 nm: %d days, median rel diff %.3f, "
          "p5 %.3f, p95 %.3f" % (ok.sum(), np.median(rel), pct(rel, 5), pct(rel, 95)))

    print("\nsanity sites: monthly AOD550 (Jan..Dec), annual mean of months, "
          "and coarse fraction coarse500/(fine500+coarse500) from monthly means")
    for s in ["Mauna_Loa", "GSFC", "Banizoumbou", "Dakar_Belair", "Dakar",
              "Beijing", "Beijing-CAMS", "Beijing_RADI", "Beijing_PKU",
              "Kanpur", "Lille",
              "Cabo_Verde", "Capo_Verde", "Solar_Village", "Lauder"]:
        if s not in isite:
            continue
        i = isite[s]
        m = out["aod550_mon"][i]
        fm, cm = out["fine500_mon"][i], out["coarse500_mon"][i]
        cf = np.nanmean(cm) / (np.nanmean(fm) + np.nanmean(cm)) if np.isfinite(cm).any() else np.nan
        print("%-14s elev %5.0f m  %s  mean %.3f  coarse frac %.2f"
              % (s, elev[i], " ".join("%.2f" % v if np.isfinite(v) else "  - " for v in m),
                 np.nanmean(m) if np.isfinite(m).any() else np.nan, cf))
    print("\noutput: %s (%.2f MB)" % (out_path, os.path.getsize(out_path) / 1e6))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
