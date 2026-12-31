"""Reduce ATom 1-4 SP2 refractory black carbon (rBC) to vertical-profile statistics.

Usage:
    python obs_atom_bc.py RAW_DIR OUT_NPZ

Needs netCDF4 (e.g. ~/git/mpas_partmc_movie/.venv/bin/python). RAW_DIR holds
    MER10_DC8_ATom-N_V2.nc  (N = 1..4) the 10-s merge, ORNL DAAC
                            doi:10.3334/ORNLDAAC/1925 (ATom merge, Version 2)
    sp2_ict/SP2-BC_DC8_YYYYMMDD_R#.ict  (optional) the 1-Hz SP2 L2 files,
                            doi:10.3334/ORNLDAAC/1672; only their headers are
                            read here, for the flight-specific scale factors.
The summary is printed (save it to data/logs/obs_atom_bc.txt).

Method (Schwarz et al. 2013, GRL; Katich et al. 2018, JGR):
  * One profile = one ascent or descent as numbered by the ATom team in the
    merge variable prof.no (> 0; 0 = high level leg, -1 = low level leg).
    Level legs are therefore not used.
  * rBC is /SP2-BC/BC_mass_90_550_nm in ng per standard m3 (1013 hPa, 273 K
    per the file metadata). It is converted to a mass mixing ratio in ng per
    kg of dry air by dividing by rho_std = 101300 Pa / (287.05 J/kg/K * 273 K)
    = 1.2927 kg m-3. The archived values already include the flight-specific
    upward scaling (1.00-1.20) for rBC mass outside the 90-550 nm detected
    range (single lognormal fit, 1.8 g cm-3), so no scaling is applied here.
  * In-cloud data were already removed by the SP2 PIs (revision notes: cloud
    cuts made with the CAPS cloud indicator), together with filter and
    unstable-flow periods; those samples are missing (fill) in the merge.
    No lower detection limit value is given (LLOD_VALUE = N/A) and no sample
    is flagged below it, so all values, including zeros, are kept as measured.
  * Per profile, 10-s values are averaged in 1-km GPS-altitude bins from 0 to
    13 km (altitudes below 0 go to the first bin; above 13 km are not used).
    Bin-mean pressure and temperature use all 10-s samples of the profile in
    the bin, with or without valid rBC.
  * Profiles are given equal weight in the aggregated statistics (mean,
    median, 25th and 75th percentile over profile bin means).
  * Nothing is removed beyond the PI cloud cuts. Flags are stored instead:
    takeoff/landing profiles (lowest point below 2 km within 100 km of the
    flight's first or last position), the fraction of stratospheric samples
    per bin (O3/CO > 1.25 mol/mol, Wang Q. et al. 2014), the number of
    in-cloud samples (CAPS cloud indicator 2-4) and the bin-mean CO, which
    can be used to screen biomass-burning plumes.
  * Aggregates are given for two selections: sel 0 = "remote", without the
    takeoff/landing profiles (as in Katich et al. 2018), sel 1 = all profiles.

Basin is assigned by flight leg (table FLIGHT_BASIN below): Pacific for the
flights Palmdale-Anchorage-Kona-Pago Pago (Fiji)-Christchurch-Punta Arenas and
Anchorage-Palmdale; Atlantic for Punta Arenas-Ascension-Azores-Greenland
(including the Punta Arenas Antarctic flights, which stay at 71-20 W); other
for the North American and Arctic crossings (Greenland-Minneapolis-Palmdale,
Thule-Anchorage, Kangerlussuaq-Bangor, Bangor-Anchorage).
"""

import datetime
import glob
import os
import re
import sys

import numpy as np
import netCDF4

NBIN = 13                      # 1-km bins, 0-13 km
RHO_STD = 101300.0 / (287.05 * 273.0)   # kg m-3 at the SP2 standard conditions
BASINS = ["Pacific", "Atlantic", "other"]
BANDS = ["60-90N", "20-60N", "20S-20N", "60-20S", "90-60S"]
DEPLOYMENTS = [1, 2, 3, 4]
FILL = -99999.0

# basin of each research flight: FLIGHT_BASIN[deployment][RF] = basin index
P, A, O = 0, 1, 2
FLIGHT_BASIN = {
    1: {1: P, 2: P, 3: P, 4: P, 5: P, 6: P, 7: A, 8: A, 9: A, 10: O, 11: O},
    2: {1: P, 2: P, 3: P, 4: P, 5: P, 6: P, 7: A, 8: A, 9: A, 10: O, 11: P},
    3: {1: P, 2: P, 3: P, 4: P, 5: P, 6: P, 7: A, 8: A, 9: A, 10: A, 11: A,
        12: O, 13: P},
    4: {1: P, 2: P, 3: P, 4: P, 5: P, 6: P, 7: A, 8: A, 9: A, 10: A, 11: O,
        12: O, 13: P},
}


def band_index(lat):
    if lat >= 60:
        return 0
    if lat >= 20:
        return 1
    if lat >= -20:
        return 2
    if lat >= -60:
        return 3
    return 4


def read_var(group, name):
    """Return a float array with fill values as NaN."""
    v = group[name][:]
    a = np.ma.filled(v.astype(float), np.nan)
    a[a <= FILL] = np.nan
    return a


def mean_lon(lon):
    """Circular mean of longitudes in degrees east (-180..180)."""
    r = np.deg2rad(lon[np.isfinite(lon)])
    return float(np.rad2deg(np.arctan2(np.sin(r).mean(), np.cos(r).mean())))


def great_circle_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dl = np.deg2rad(lon2 - lon1)
    c = np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl)
    return 6371.0 * np.arccos(np.clip(c, -1.0, 1.0))


def read_scale_factors(ict_dir):
    """Flight date -> (scale factor, revision) from the SP2 ICARTT headers."""
    out = {}
    for path in sorted(glob.glob(os.path.join(ict_dir, "SP2-BC_DC8_*.ict"))):
        m = re.search(r"SP2-BC_DC8_(\d{8})_(R\d+)\.ict", path)
        with open(path, errors="replace") as fh:
            head = fh.read(6000)
        f = re.search(r"factor, here ([0-9.]+)", head)
        out[int(m.group(1))] = (float(f.group(1)) if f else np.nan, m.group(2))
    return out


def read_deployment(path, dep):
    """Read one MER10 file; return a dict of 10-s arrays."""
    d = netCDF4.Dataset(path)
    units = d["time"].units
    t0 = datetime.datetime.strptime(units.split("since ")[1][:19],
                                    "%Y-%m-%d %H:%M:%S")
    epoch = (t0 - datetime.datetime(1970, 1, 1)).total_seconds()
    sp2 = d["SP2-BC"]
    x = {
        "time": d["time"][:].astype(float) + epoch,
        "date": np.asarray(d["Flight_Date"][:]).astype(int),
        "rf": np.asarray(d["RF"][:]).astype(int),
        "prof": np.asarray(d["prof.no"][:]).astype(int),
        "lat": read_var(d["MMS"], "G_LAT"),
        "lon": read_var(d["MMS"], "G_LONG"),
        "alt": read_var(d["MMS"], "G_ALT"),
        "p": read_var(d["MMS"], "P"),
        "T": read_var(d["MMS"], "T"),
        "bc_std": read_var(sp2, "BC_mass_90_550_nm"),
        "cloud": read_var(d["Cloudindicator"], "cloudindicator_CAPS"),
        "o3": read_var(d["NOyO3-O3"], "O3_CL"),
        "co": read_var(d["NOAA-Picarro"], "CO_NOAA"),
    }
    meta = {
        "units": sp2["BC_mass_90_550_nm"].units,
        "data_info": sp2.data_info,
        "llod_value": sp2.llod_value,
        "special_comment": sp2.special_comment,
        "revisions": re.findall(r"SP2-BC_DC8_\d+_R\d+", d.ancillary_file_source),
    }
    d.close()
    x["dep"] = np.full(x["time"].size, dep)
    return x, meta


def make_profiles(x):
    """Bin every numbered profile of one deployment; return a list of dicts."""
    out = []
    for date in np.unique(x["date"]):
        fl = np.where(x["date"] == date)[0]
        ok = np.isfinite(x["lat"][fl]) & np.isfinite(x["lon"][fl])
        first, last = fl[ok][0], fl[ok][-1]
        for pn in np.unique(x["prof"][fl]):
            if pn <= 0:
                continue
            i = fl[x["prof"][fl] == pn]
            out.append(bin_profile(x, i, date, pn, first, last))
    return out


def bin_profile(x, i, date, pn, first, last):
    alt = x["alt"][i]
    k = np.floor(alt / 1000.0)
    k[alt < 0] = 0
    bc = x["bc_std"][i] / RHO_STD
    strat = (x["o3"][i] / x["co"][i]) > 1.25
    has_ratio = np.isfinite(x["o3"][i]) & np.isfinite(x["co"][i])
    pr = {name: np.full(NBIN, np.nan) for name in
          ["bc", "p", "T", "co", "strat_frac", "lat", "lon", "time"]}
    for name in ["n_bc", "n_all", "n_cloud"]:
        pr[name] = np.zeros(NBIN, int)
    for b in range(NBIN):
        m = k == b
        if not m.any():
            continue
        good = m & np.isfinite(bc)
        pr["n_all"][b] = m.sum()
        pr["n_bc"][b] = good.sum()
        pr["n_cloud"][b] = (m & (x["cloud"][i] >= 2)).sum()
        if good.any():
            pr["bc"][b] = bc[good].mean()
        pr["p"][b] = np.nanmean(x["p"][i][m]) if np.isfinite(x["p"][i][m]).any() else np.nan
        pr["T"][b] = np.nanmean(x["T"][i][m]) if np.isfinite(x["T"][i][m]).any() else np.nan
        if np.isfinite(x["co"][i][m]).any():
            pr["co"][b] = np.nanmean(x["co"][i][m]) * 1e9
        if (m & has_ratio).any():
            pr["strat_frac"][b] = strat[m & has_ratio].mean()
        pr["lat"][b] = np.nanmean(x["lat"][i][m])
        pr["lon"][b] = mean_lon(x["lon"][i][m])
        pr["time"][b] = x["time"][i][m].mean()
    dep = int(x["dep"][i[0]])
    rf = int(x["rf"][i[0]])
    lat_mean = float(np.nanmean(x["lat"][i]))
    jlow = i[np.nanargmin(alt)]
    d_air = min(great_circle_km(x["lat"][jlow], x["lon"][jlow], x["lat"][j], x["lon"][j])
                for j in (first, last))
    pr.update(
        deployment=dep, date=int(date), month=int(date) // 100 % 100, rf=rf,
        prof_no=int(pn), lat_mean=lat_mean, lon_mean=mean_lon(x["lon"][i]),
        time_mid=float(x["time"][i].mean()),
        zmin=float(np.nanmin(alt)), zmax=float(np.nanmax(alt)),
        direction=int(np.sign(alt[np.isfinite(alt)][-1] - alt[np.isfinite(alt)][0])),
        basin=FLIGHT_BASIN[dep][rf], band=band_index(lat_mean),
        takeoff_landing=bool(np.nanmin(alt) < 2000.0 and d_air < 100.0),
        dist_airport_km=float(d_air),
    )
    return pr


def aggregate(prof):
    """Statistics over profiles [sel, deployment(1-4, all), basin, band, bin]."""
    shape = (2, 5, 3, len(BANDS), NBIN)
    st = {name: np.full(shape, np.nan) for name in ["mean", "median", "p25", "p75", "p", "T"]}
    st["nprof"] = np.zeros(shape, int)
    for s in range(2):
        for di in range(5):
            for bi in range(3):            # Pacific, Atlantic, all basins
                for ni in range(len(BANDS)):
                    m = prof["band"] == ni
                    if s == 0:
                        m &= ~prof["takeoff_landing"]
                    if di < 4:
                        m &= prof["deployment"] == DEPLOYMENTS[di]
                    if bi < 2:
                        m &= prof["basin"] == bi
                    for b in range(NBIN):
                        v = prof["bc"][m, b]
                        v = v[np.isfinite(v)]
                        st["nprof"][s, di, bi, ni, b] = v.size
                        if v.size == 0:
                            continue
                        st["mean"][s, di, bi, ni, b] = v.mean()
                        st["median"][s, di, bi, ni, b] = np.median(v)
                        st["p25"][s, di, bi, ni, b] = np.percentile(v, 25)
                        st["p75"][s, di, bi, ni, b] = np.percentile(v, 75)
                        pv = prof["p"][m, b]
                        tv = prof["T"][m, b]
                        okb = np.isfinite(prof["bc"][m, b])
                        st["p"][s, di, bi, ni, b] = np.nanmean(pv[okb])
                        st["T"][s, di, bi, ni, b] = np.nanmean(tv[okb])
    return st


def main(raw_dir, out_npz):
    rows, metas = [], {}
    for dep in DEPLOYMENTS:
        path = os.path.join(raw_dir, "MER10_DC8_ATom-%d_V2.nc" % dep)
        x, meta = read_deployment(path, dep)
        metas[dep] = meta
        rows += make_profiles(x)
    factors = read_scale_factors(os.path.join(raw_dir, "sp2_ict"))

    keys1 = ["deployment", "date", "month", "rf", "prof_no", "lat_mean", "lon_mean",
             "time_mid", "zmin", "zmax", "direction", "basin", "band",
             "takeoff_landing", "dist_airport_km"]
    keys2 = ["bc", "n_bc", "n_all", "n_cloud", "p", "T", "co", "strat_frac",
             "lat", "lon", "time"]
    prof = {k: np.array([r[k] for r in rows]) for k in keys1}
    prof.update({k: np.array([r[k] for r in rows]) for k in keys2})
    st = aggregate(prof)

    out = {"prof_" + k: v for k, v in prof.items()}
    out.update({"stat_" + k: v for k, v in st.items()})
    dates = sorted(set(prof["date"].tolist()))
    out.update(
        z_edges_km=np.arange(NBIN + 1, dtype=float),
        z_mid_km=np.arange(NBIN) + 0.5,
        basin_names=np.array(BASINS),
        stat_basin_names=np.array(["Pacific", "Atlantic", "all"]),
        band_names=np.array(BANDS),
        stat_deployment_names=np.array(["ATom-1", "ATom-2", "ATom-3", "ATom-4", "all"]),
        stat_sel_names=np.array(["remote (no takeoff/landing profiles)", "all profiles"]),
        flight_date=np.array(dates),
        flight_scale_factor_l2=np.array([factors.get(dd, (np.nan, ""))[0] for dd in dates]),
        flight_l2_revision=np.array([factors.get(dd, (np.nan, ""))[1] for dd in dates]),
        rho_std=RHO_STD,
        README=np.array(README),
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    np.savez_compressed(out_npz, **out)
    summary(prof, st, metas, factors, out_npz)


README = """ATom 1-4 SP2 rBC vertical profiles (obs_atom_bc.py).
Units: rBC mass mixing ratio in ng per kg of dry air = archived ng std m-3
(1013 hPa, 273 K) / rho_std (1.2927 kg m-3). Values include the archived
flight-specific scaling for rBC outside the detected 90-550 nm range.
prof_*: one entry per ATom-numbered ascent/descent. prof_bc etc. are
[profile, 1-km bin 0-13 km]. basin 0 Pacific, 1 Atlantic, 2 other; band 0..4 =
60-90N, 20-60N, 20S-20N, 60-20S, 90-60S (by profile mean latitude).
prof_n_bc = valid 10-s rBC samples per bin, prof_n_all = all 10-s samples,
prof_n_cloud = samples with CAPS cloud indicator 2-4 (SP2 PIs removed in-cloud
rBC), prof_strat_frac = fraction with O3/CO > 1.25, prof_co in ppb,
prof_p in hPa, prof_T in K, prof_time and prof_time_mid in s since 1970 UTC.
stat_*: [sel, deployment(ATom-1..4, all), basin(Pacific, Atlantic, all),
band, bin]; sel 0 excludes takeoff/landing profiles, sel 1 uses all.
Equal weight per profile; stat_p/stat_T are means over the same profiles."""


def summary(prof, st, metas, factors, out_npz):
    print("ATom SP2 rBC profiles -> %s (%.2f MB)" % (out_npz, os.path.getsize(out_npz) / 1e6))
    print()
    for dep in DEPLOYMENTS:
        m = metas[dep]
        print("ATom-%d: units '%s'; %s" % (dep, m["units"], m["data_info"].strip()))
        print("   LLOD value: %s; SP2 revisions in merge: %s" % (m["llod_value"], " ".join(r.split("_")[-1] for r in m["revisions"])))
    print("rho_std = %.4f kg m-3 (1013 hPa, 273 K, dry air); ng kg-1 = ng std m-3 / rho_std" % RHO_STD)
    f = np.array([v[0] for v in factors.values()])
    if f.size:
        print("flight scale factors from %d L2 ICARTT headers: %.2f-%.2f (mean %.3f)"
              % (f.size, np.nanmin(f), np.nanmax(f), np.nanmean(f)))
    print()
    n = prof["deployment"].size
    print("profiles: %d total; takeoff/landing flagged: %d; spanning < 3 km: %d"
          % (n, prof["takeoff_landing"].sum(), ((prof["zmax"] - prof["zmin"]) < 3000).sum()))
    nb = prof["n_bc"].sum()
    print("10-s samples in profile bins: %d, with valid rBC %d (%.1f%%), in-cloud (CAPS 2-4) %d"
          % (prof["n_all"].sum(), nb, 100.0 * nb / prof["n_all"].sum(), prof["n_cloud"].sum()))
    vals = prof["bc"][np.isfinite(prof["bc"])]
    print("profile-bin means: %d, of which exactly zero %d" % (vals.size, (vals == 0).sum()))
    print()
    print("number of profiles (all; in parentheses without takeoff/landing)")
    print("%-8s %-9s" % ("", "basin") + "".join("%14s" % b for b in BANDS) + "%10s" % "total")
    for dep in DEPLOYMENTS + [0]:
        for bi, bname in enumerate(BASINS):
            m = prof["basin"] == bi
            if dep:
                m &= prof["deployment"] == dep
            row = "%-8s %-9s" % ("ATom-%d" % dep if dep else "all", bname)
            for ni in range(len(BANDS)):
                mm = m & (prof["band"] == ni)
                row += "%14s" % ("%d (%d)" % (mm.sum(), (mm & ~prof["takeoff_landing"]).sum()))
            row += "%10d" % m.sum()
            print(row)
    print()
    print("median rBC over profiles (ng kg-1), all deployments, sel 0 (no takeoff/landing),")
    print("with the number of profiles in brackets")
    for bi, bname in enumerate(["Pacific", "Atlantic", "all basins"]):
        print(bname)
        print("%-10s" % "z (km)" + "".join("%16s" % b for b in BANDS))
        for b in [0, 4, 8, 11]:
            row = "%-10s" % ("%d-%d" % (b, b + 1))
            for ni in range(len(BANDS)):
                v = st["median"][0, 4, bi, ni, b]
                row += "%16s" % ("%.3g [%d]" % (v, st["nprof"][0, 4, bi, ni, b]) if np.isfinite(v) else "-")
            print(row)
    print()
    print("Basin check by longitude (profile mean lon):")
    lon = prof["lon_mean"]
    atl_lon = (lon > -75) & (lon < 25)
    print("   Pacific profiles with -75 < lon < 25: %d; Atlantic profiles outside: %d"
          % ((atl_lon & (prof["basin"] == 0)).sum(), (~atl_lon & (prof["basin"] == 1)).sum()))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
