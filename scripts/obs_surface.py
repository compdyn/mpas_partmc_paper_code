"""Monthly 2022 surface aerosol composition at network sites, for model evaluation.

Usage:
    python3 -I obs_surface.py RAW_DIR OUT_NPZ > LOG

RAW_DIR holds the downloaded files, with one directory per network:

    aqs/      EPA AQS pre-generated files (no login),
              https://aqs.epa.gov/aqsweb/airdata/download_files.html
              daily_SPEC_2022.zip, aqs_sites.zip, aqs_monitors.zip,
              each unzipped into x_<name>/. Holds IMPROVE and CSN.
    castnet/  CASTNET filter pack, https://gaftp.epa.gov/castnet/CASTNET_Outgoing/data/
              drychem.zip and site.zip, unzipped into x_drychem/ and x_site/.
    ebas/     EMEP and other EBAS filter data for 2022, fetched by OPeNDAP from
              https://thredds.nilu.no/thredds/dodsC/ebas/ with
              obs_surface_fetch_ebas.py (subset/ and catalog.xml), plus
              ebas_flags.csv (EBAS flag validity table, from pyaerocom).
    eanet/    EANET "Dry Monthly 2022" workbook (dry_monthly_2022.xlsx, free
              download without registration) and the EANET Data Report 2022
              converted with pdftotext -layout (x_data_report_2022/*.txt), whose
              Table 2.2 gives site coordinates and classification.

Output OUT_NPZ (compressed) holds, for nsite sites and the species in `species`:

    network, site_id, site_name     [nsite] str
    lat, lon, elev_m                [nsite] float
    rural                           [nsite] int8: 1 rural/remote/background,
                                    0 urban or suburban, -1 not stated
    setting                         [nsite] str: the raw setting/land-use text
    conc                            [nsite, 12, nspec] float32, ug/m3 of the species
                                    itself (SO4 as SO4, NO3 as NO3, NH4 as NH4,
                                    EC, OC as carbon), monthly mean; NaN unless
                                    the month passes the 75% rule below
    nsamp                           [nsite, 12, nspec] int16: valid samples that
                                    overlap the month (-1 where only monthly
                                    means were available, EANET)
    coverage                        [nsite, 12, nspec] float32: fraction of the
                                    scheduled sampling of the month that is valid
    size_cut                        [nsite, nspec] str: PM2.5, PM10, total
                                    (no size-selective inlet) or '' if absent
    basis                           [nsite, nspec] str: volume basis of the
                                    concentrations ('local' = ambient T and p)
    source                          [nsite, nspec] str: parameter code/method,
                                    EBAS file or sheet used
    species, months, notes

Monthly rule (all networks): a month is kept if the valid sampling covers at
least 75% of the sampling scheduled in that month.
    AQS (IMPROVE, CSN): 24-h samples on a fixed calendar (1-in-3 or 1-in-6
        days, found per monitor from the sample dates). coverage = valid
        samples / scheduled sampling days in the month.
    CASTNET: weekly integrated samples. coverage = valid sample time inside the
        month / length of the month; the mean is weighted by overlap time.
    EBAS: samples of any length on a nominal schedule (the resolution code of
        the file, e.g. 1d, 6d, 1w). coverage = (valid sample time inside the
        month / sample length) / scheduled samples in the month; the mean is
        weighted by overlap time.
    EANET: only monthly means are published, with the percentage of the month
        covered by valid samples; the month is kept if that is >= 75%.

Values below detection limits are kept as reported (IMPROVE and CSN report
small negative values; they are kept so that monthly means are unbiased).
"""

import calendar
import csv
import datetime as dt
import os
import re
import sys
from collections import defaultdict

import numpy as np

SPECIES = ["SO4", "NO3", "NH4", "EC", "OC", "Na", "Cl", "soil", "nssSO4"]
ISP = {s: i for i, s in enumerate(SPECIES)}
YEAR = 2022
MONTH_START = [dt.datetime(YEAR, m, 1) for m in range(1, 13)] + [dt.datetime(YEAR + 1, 1, 1)]
MIN_COVERAGE = 0.75


class Site:
    def __init__(self, network, site_id, name, lat, lon, elev, rural, setting):
        self.network, self.site_id, self.name = network, site_id, name
        self.lat, self.lon, self.elev = lat, lon, elev
        self.rural, self.setting = rural, setting
        nm, ns = 12, len(SPECIES)
        self.conc = np.full((nm, ns), np.nan)
        self.nsamp = np.zeros((nm, ns), dtype=np.int16)
        self.cov = np.zeros((nm, ns))
        self.size_cut = [""] * ns
        self.basis = [""] * ns
        self.source = [""] * ns

    def has_data(self):
        return np.isfinite(self.conc).any()


def put(site, sp, conc, nsamp, cov, size_cut, basis, source):
    """Store monthly arrays for one species, applying the 75% rule."""
    k = ISP[sp]
    conc = np.where(np.asarray(cov) >= MIN_COVERAGE, conc, np.nan)
    site.conc[:, k] = conc
    site.nsamp[:, k] = nsamp
    site.cov[:, k] = cov
    site.size_cut[k], site.basis[k], site.source[k] = size_cut, basis, source


def interval_months(t0, t1):
    """Overlap (days) of the interval [t0, t1) with each month of YEAR."""
    out = np.zeros(12)
    for m in range(12):
        a, b = max(t0, MONTH_START[m]), min(t1, MONTH_START[m + 1])
        if b > a:
            out[m] = (b - a).total_seconds() / 86400.0
    return out


def month_days():
    return np.array([calendar.monthrange(YEAR, m)[1] for m in range(1, 13)], float)


# ---------------------------------------------------------------- AQS ------
# (parameter code, network) -> (species, accepted method codes, size cut)
AQS_PARAMS = {
    "88403": ("SO4", {"IMPROVE": {"807"}, "CSN": {"812"}}),
    "88306": ("NO3", {"IMPROVE": {"807"}, "CSN": {"812"}}),
    "88301": ("NH4", {"CSN": {"812"}}),
    "88321": ("EC", {"IMPROVE": {"805"}, "CSN": {"838"}}),
    "88320": ("OC", {"IMPROVE": {"805"}, "CSN": {"838"}}),
    "88184": ("Na", {"IMPROVE": {"800"}}),
    "88302": ("Na", {"CSN": {"812"}}),
    "88203": ("Cl", {"IMPROVE": {"807"}, "CSN": {"812"}}),
    "88348": ("soil", {"IMPROVE": {"805"}, "CSN": {"818"}}),
}


def aqs_schedule(doys):
    """Sampling interval and offset (day of year modulo interval) of a monitor."""
    d = np.diff(np.unique(doys))
    if len(d) == 0:
        return 3, int(doys[0]) % 3
    vals, cnt = np.unique(d, return_counts=True)
    step = int(vals[np.argmax(cnt)])
    step = step if step in (1, 2, 3, 6) else 3
    off = np.bincount(np.asarray(doys) % step).argmax()
    return step, int(off)


def scheduled_per_month(step, off):
    n = np.zeros(12)
    for doy in range(1, 366):
        if (doy - off) % step == 0:
            n[(dt.date(YEAR, 1, 1) + dt.timedelta(doy - 1)).month - 1] += 1
    return n


def read_aqs(raw):
    d = os.path.join(raw, "aqs")
    meta = {}
    with open(os.path.join(d, "x_aqs_sites", "aqs_sites.csv"), newline="") as f:
        for r in csv.DictReader(f):
            key = (r["State Code"], r["County Code"], r["Site Number"])
            meta[key] = r
    # samples[(site, network, species)][poc] = {date: value}
    samples = defaultdict(lambda: defaultdict(dict))
    info = {}
    n_neg = defaultdict(int)
    n_all = defaultdict(int)
    with open(os.path.join(d, "x_daily_SPEC_2022", "daily_SPEC_2022.csv"), newline="") as f:
        for r in csv.DictReader(f):
            p = r["Parameter Code"]
            if p not in AQS_PARAMS or r["Sample Duration"] != "24 HOUR":
                continue
            sp, nets = AQS_PARAMS[p]
            net = [n for n, meths in nets.items() if r["Method Code"] in meths]
            if not net:
                continue
            if "LC" not in r["Units of Measure"]:
                raise ValueError("unexpected AQS unit " + r["Units of Measure"])
            if r["Event Type"] == "Excluded":
                continue
            site = (r["State Code"], r["County Code"], r["Site Num"])
            key = (site, net[0], sp)
            date = dt.date.fromisoformat(r["Date Local"])
            if date.year != YEAR:
                continue
            v = float(r["Arithmetic Mean"])
            store = samples[key][r["POC"]]
            if date not in store:
                store[date] = v
                n_all[(net[0], sp)] += 1
                n_neg[(net[0], sp)] += v < 0
            info[site] = (float(r["Latitude"]), float(r["Longitude"]), r["Local Site Name"])
            info[key] = "AQS %s method %s" % (p, r["Method Code"])
    for k in sorted(n_all):
        print("AQS %-8s %-5s samples %6d, negative %5d (%.1f%%)"
              % (k[0], k[1], n_all[k], n_neg[k], 100.0 * n_neg[k] / n_all[k]))
    sites = {}
    for (site, net, sp), pocs in samples.items():
        poc = max(pocs, key=lambda q: len(pocs[q]))   # monitor with most samples
        data = pocs[poc]
        doys = np.array([x.timetuple().tm_yday for x in data])
        step, off = aqs_schedule(doys)
        sched = scheduled_per_month(step, off)
        vals = defaultdict(list)
        for date, v in data.items():
            vals[date.month - 1].append(v)
        conc = np.array([np.mean(vals[m]) if vals[m] else np.nan for m in range(12)])
        nsamp = np.array([len(vals[m]) for m in range(12)])
        cov = np.minimum(nsamp / sched, 1.0)
        sid = "%s-%s-%s" % site
        if (sid, net) not in sites:
            lat, lon, name = info[site]
            m = meta.get(site, {})
            setting = m.get("Location Setting", "")
            land = m.get("Land Use", "")
            rural = 1 if setting == "RURAL" else (0 if setting else -1)
            elev = float(m["Elevation"]) if m.get("Elevation") else np.nan
            sites[(sid, net)] = Site(net, sid, name, lat, lon, elev, rural,
                                     "setting=%s; land use=%s" % (setting, land))
        s = sites[(sid, net)]
        put(s, sp, conc, nsamp, cov, "PM2.5", "local",
            info[(site, net, sp)] + " POC %s 1-in-%d" % (poc, step))
    return list(sites.values())


# ------------------------------------------------------------ CASTNET ------
def read_castnet(raw):
    d = os.path.join(raw, "castnet")
    meta = {}
    with open(os.path.join(d, "x_site", "site.csv"), newline="") as f:
        for r in csv.DictReader(f):
            meta[r["SITE_ID"]] = r
    cols = {"SO4": "TSO4", "NO3": "TNO3", "NH4": "TNH4", "Na": "NA", "Cl": "CL"}
    invalid = set("IMN")
    acc = defaultdict(lambda: [np.zeros(12), np.zeros(12), np.zeros(12)])
    n_noconv = 0
    lo, hi = dt.datetime(YEAR - 1, 12, 1), dt.datetime(YEAR + 1, 2, 1)
    with open(os.path.join(d, "x_drychem", "drychem.csv"), newline="") as f:
        for r in csv.DictReader(f):
            if r["TYPE"] not in ("C", "A", "B"):     # skip colocated non-standard height
                continue
            if r["QA_CODE"] == "1X":
                continue
            t0 = dt.datetime.fromisoformat(r["DATEON"])
            t1 = dt.datetime.fromisoformat(r["DATEOFF"])
            if t1 < lo or t0 > hi:
                continue
            ov = interval_months(t0, t1)
            if ov.sum() == 0:
                continue
            cf = r["STD2LOCAL_CF"]
            if r["TEMP_SOURCE"] == "na" or not cf:
                n_noconv += 1
                continue                                # cannot put on local basis
            cf = float(cf)
            for sp, c in cols.items():
                if r[c] == "" or r[c + "_F"] in invalid:
                    continue
                v = float(r[c]) * cf
                a = acc[(r["SITE_ID"], sp)]
                a[0] += v * ov
                a[1] += ov
                a[2] += ov > 0
    print("CASTNET samples skipped without a standard-to-local factor:", n_noconv)
    sites = {}
    mdays = month_days()
    for (sid, sp), (sv, sw, sn) in acc.items():
        if sid not in sites:
            m = meta[sid]
            land = m["LAND_USE"]
            rural = 0 if land.lower().startswith("urban") else 1
            sites[sid] = Site("CASTNET", sid, m["SITE_NAME"], float(m["LATITUDE"]),
                              float(m["LONGITUDE"]), float(m["ELEVATION"]), rural,
                              "land use=%s; terrain=%s" % (land, m["TERRAIN"]))
        with np.errstate(invalid="ignore", divide="ignore"):
            conc = sv / sw
        put(sites[sid], sp, conc, sn, np.minimum(sw / mdays, 1.0), "total",
            "local", "CASTNET drychem %s (Teflon) x STD2LOCAL_CF" % cols[sp])
    return list(sites.values())


# --------------------------------------------------------------- EBAS ------
EBAS_COMP = {"sulphate_total": "SO4", "sulphate_corrected": "nssSO4",
             "nitrate": "NO3", "ammonium": "NH4", "elemental_carbon": "EC",
             "organic_carbon": "OC", "sodium": "Na", "chloride": "Cl"}
EBAS_UNIT = {"ug/m3": 1.0, "ug C/m3": 1.0}
EBAS_SIZE = {"pm25": "PM2.5", "pm10": "PM10", "aerosol": "total", "pm1": "PM1",
             "air+aerosol": "total"}
T1900 = dt.datetime(1900, 1, 1)


def ebas_sections(text):
    """Split an OPeNDAP ASCII response into {name: section text}."""
    body = text.split("-" * 45, 1)[1]
    secs, name = {}, None
    for line in body.splitlines():
        m = re.match(r"^([A-Za-z_]\w*)\[[\d\]\[]+$", line)
        if m:
            name = m.group(1)
            secs[name] = []
        elif name is not None:
            secs[name].append(line)
    return {k: "\n".join(v) for k, v in secs.items()}


def numbers(sec):
    out = []
    for line in sec.splitlines():
        line = re.sub(r"^\[\d+\],\s*", "", line)
        for tok in line.split(","):
            tok = tok.strip()
            if tok:
                out.append(float(tok))
    return np.array(out)


def ebas_meta(sec):
    blocks = re.findall(r"\{(.*?)\n\}", sec, re.S)
    return [dict(re.findall(r'"(ebas_\w+)": "([^"]*)"', b)) for b in blocks]


def dur_days(code):
    m = re.match(r"(\d+)(mo|y|w|d|h|mn)$", code)
    return int(m.group(1)) * {"y": 365.25, "mo": 30.44, "w": 7.0, "d": 1.0,
                              "h": 1 / 24, "mn": 1 / 1440}[m.group(2)]


def read_ebas(raw):
    d = os.path.join(raw, "ebas")
    validity = {}
    with open(os.path.join(d, "ebas_flags.csv")) as f:
        for line in f:
            parts = line.strip().split(",")
            validity[int(parts[0])] = parts[-1].strip("'")
    bad_flags = {k for k, v in validity.items() if v in ("I", "M", "H")}
    sub = os.path.join(d, "subset")
    cands = defaultdict(list)    # (station, species, size) -> list of results
    mdays = month_days()
    for fn in sorted(os.listdir(sub)):
        if not fn.endswith(".data.txt"):
            continue
        fname = fn[:-len(".data.txt")]
        text = open(os.path.join(sub, fn)).read()
        if not text:
            continue
        secs = ebas_sections(text)
        tb = numbers(secs["time_bnds"])
        t0 = [T1900 + dt.timedelta(days=x) for x in tb[0::2]]
        t1 = [T1900 + dt.timedelta(days=x) for x in tb[1::2]]
        sched_step = dur_days(fname.split(".")[7])
        for var in [k for k in secs if k + "_qc" in secs]:
            meta = ebas_meta(secs[var + "_ebasmetadata"])
            md = meta[0]
            comp = md.get("ebas_component", "")
            if comp not in EBAS_COMP or md.get("ebas_statistics", "arithmetic mean") != "arithmetic mean":
                continue
            units = {m.get("ebas_unit") for m in meta}
            mats = {m.get("ebas_matrix") for m in meta}
            if len(units) > 1 or len(mats) > 1:
                print("EBAS skip (unit/matrix changes in 2022):", fname, var, units, mats)
                continue
            unit, matrix = md.get("ebas_unit"), md.get("ebas_matrix")
            if unit not in EBAS_UNIT or matrix not in EBAS_SIZE:
                print("EBAS skip (unit %s, matrix %s):" % (unit, matrix), fname, var)
                continue
            named = re.search(r"_(pm25|pm10)(_|$)", var)
            if named and named.group(1) != matrix:
                print("EBAS skip (variable name and matrix %s disagree):" % matrix, fname, var)
                continue
            vals = numbers(secs[var])
            flags = numbers(secs[var + "_qc"]).reshape(-1, len(vals)).astype(int)
            good = np.isfinite(vals)
            for j in range(len(vals)):
                fl = set(flags[:, j]) - {0}
                if 100 not in fl and fl & bad_flags:
                    good[j] = False
            sv, sw, sn, scov = np.zeros(12), np.zeros(12), np.zeros(12), np.zeros(12)
            for j in np.nonzero(good)[0]:
                ov = interval_months(t0[j], t1[j])
                length = (t1[j] - t0[j]).total_seconds() / 86400.0
                sv += vals[j] * EBAS_UNIT[unit] * ov
                sw += ov
                sn += ov > 0
                scov += ov / max(length, 1e-6)
            with np.errstate(invalid="ignore", divide="ignore"):
                conc = sv / sw
            cov = np.minimum(scov / (mdays / sched_step), 1.0)
            temp = md.get("ebas_volume_std_temperature", "")
            pres = md.get("ebas_volume_std_pressure", "")
            if temp == "ambient":
                basis = "local"
            elif temp:
                basis = "standard T=%s p=%s" % (temp, pres)
            else:
                basis = "not stated"
            st = md.get("ebas_station_code", fname.split(".")[0])
            sp = EBAS_COMP[comp]
            cands[(st, sp, EBAS_SIZE[matrix])].append(
                (int((cov >= MIN_COVERAGE).sum()), conc, sn, cov, basis, fname, md))
    sites = {}
    for (st, sp, size), lst in sorted(cands.items()):
        nvalid, conc, sn, cov, basis, fname, md = max(lst, key=lambda x: x[0])
        if nvalid == 0:
            continue
        key = (st, size)
        if key not in sites:
            setting = md.get("ebas_station_setting", "")
            rural = (1 if setting.lower() in ("rural", "remote", "mountain") or
                     (not setting and st[-1] in "RG") else (0 if setting else -1))
            alt = md.get("ebas_station_altitude", "nan").split()[0]
            sites[key] = Site("EBAS", st + "/" + size, md.get("ebas_station_name", ""),
                              float(md["ebas_station_latitude"]),
                              float(md["ebas_station_longitude"]), float(alt), rural,
                              "setting=%s; land use=%s; framework=%s" % (
                                  setting, md.get("ebas_station_land_use", ""),
                                  md.get("ebas_framework_acronym", "")))
        put(sites[key], sp, conc, sn, cov, size, basis, fname)
    return list(sites.values())


# -------------------------------------------------------------- EANET ------
def xlsx_sheets(path):
    import xml.etree.ElementTree as ET
    import zipfile
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
          "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
    z = zipfile.ZipFile(path)
    strings = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns):
            strings.append("".join(t.text or "" for t in si.iter("{%s}t" % ns["m"])))
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = {r.get("Id"): r.get("Target")
            for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    out = {}
    for sh in wb.find("m:sheets", ns):
        target = rels[sh.get("{%s}id" % ns["r"])].replace("/xl/", "").lstrip("/")
        root = ET.fromstring(z.read("xl/" + target))
        rows = defaultdict(dict)
        for c in root.iter("{%s}c" % ns["m"]):
            m = re.match(r"([A-Z]+)(\d+)", c.get("r"))
            col = 0
            for ch in m.group(1):
                col = col * 26 + ord(ch) - 64
            v = c.find("m:v", ns)
            if v is not None:
                rows[int(m.group(2))][col - 1] = strings[int(v.text)] if c.get("t") == "s" else v.text
        out[sh.get("name")] = [rows[k] for k in sorted(rows)]
    return out


def norm(s):
    return re.sub(r"[^a-z]", "", (s or "").lower())


def dms(text):
    m = re.match(r"(\d+)°(\d+)'([\d.]+)\"\s*([NSEW])", text)
    v = int(m.group(1)) + int(m.group(2)) / 60 + float(m.group(3)) / 3600
    return -v if m.group(4) in "SW" else v


def read_eanet(raw):
    d = os.path.join(raw, "eanet")
    txt = open(os.path.join(d, "x_data_report_2022", "data_report_2022.txt")).read()
    i0 = txt.index("Table 2.2")
    table = txt[i0:txt.index("Table 2.3", i0)]
    info = {}
    pat = re.compile(r"^(.*?)\s([A-Z]{3}\d{3})\s+(Urban|Rural|Remote)\s+"
                     r"(\d+°\d+'[\d.]+\"\s*[NS])\s+(\d+°\d+'[\d.]+\"\s*[EW])\s+([\d,]+)")
    for line in table.splitlines():
        m = pat.match(line.strip())
        if not m:
            continue
        name = m.group(1).split(" - ")[-1].strip()
        name = re.sub(r"^(Cambodia|China|Indonesia|Japan|Lao PDR|Malaysia|Mongolia|Myanmar|"
                      r"Philippines|Republic|of Korea|Russia|Thailand|Vietnam)\s+", "", name)
        name = name.lstrip("- ").strip()
        info[norm(name)] = (m.group(2), name, m.group(3), dms(m.group(4)),
                            dms(m.group(5)), float(m.group(6).replace(",", "")))
    alias = {"khanchanaburi": "khanchanaburi", "chejukosan": "chejukosan"}
    sheets = xlsx_sheets(os.path.join(d, "dry_monthly_2022.xlsx"))
    sheet_sp = {"SO42-": "SO4", "NO3-": "NO3", "NH4+": "NH4", "Na+": "Na", "Cl-": "Cl"}
    sites, unmatched = {}, set()
    for sh, sp in sheet_sp.items():
        rows = sheets[sh]
        if "Unit : μg/m3" not in [v for r in rows[:3] for v in r.values()]:
            raise ValueError("EANET unit not ug/m3 in sheet " + sh)
        seen = set()
        for i, r in enumerate(rows):
            if r.get(2) != "Mean" or not r.get(1):
                continue
            key = alias.get(norm(r[1]), norm(r[1]))
            if key in seen:
                continue        # a repeated site name: keep the first block only
            seen.add(key)
            if key not in info:
                unmatched.add(r[1].strip())
                continue
            pct = rows[i + 1]
            assert pct.get(2) == "%"

            def num(x):
                try:
                    return float(x)
                except (TypeError, ValueError):
                    return np.nan
            conc = np.array([num(r.get(3 + m)) for m in range(12)])
            cov = np.nan_to_num(np.array([num(pct.get(3 + m)) for m in range(12)]) / 100.0)
            code, name, cls, lat, lon, alt = info[key]
            if code not in sites:
                sites[code] = Site("EANET", code, name, lat, lon, alt,
                                   0 if cls == "Urban" else 1, "classification=" + cls)
            put(sites[code], sp, conc, np.full(12, -1), cov, "total", "not stated",
                "EANET Dry Monthly 2022 sheet %s (filter pack)" % sh)
    if unmatched:
        print("EANET sites without coordinates (left out):", ", ".join(sorted(unmatched)))
    return list(sites.values())


# --------------------------------------------------------------- main ------
def summary(sites):
    print()
    print("%-8s %-6s %6s %8s %9s %9s %9s" % ("network", "spec", "sites", "site-mo",
                                             "median", "p5", "p95"))
    for net in sorted({s.network for s in sites}):
        for sp in SPECIES:
            k = ISP[sp]
            vals = np.concatenate([s.conc[:, k] for s in sites if s.network == net])
            vals = vals[np.isfinite(vals)]
            nsite = sum(np.isfinite(s.conc[:, k]).any() for s in sites if s.network == net)
            if nsite == 0:
                continue
            p5, med, p95 = np.percentile(vals, [5, 50, 95])
            print("%-8s %-6s %6d %8d %9.3f %9.3f %9.3f" % (net, sp, nsite, len(vals),
                                                           med, p5, p95))


NOTES = """Units: ug/m3 of the species (SO4 as SO4, NO3 as NO3, NH4 as NH4); EC and OC
as ug C/m3 (no OM/OC factor applied). Basis: AQS (IMPROVE, CSN) at local conditions as
reported; CASTNET converted from standard (25 C, 1 atm) to local with STD2LOCAL_CF; EBAS
as reported (see basis); EANET basis not stated. Size: IMPROVE and CSN PM2.5; CASTNET and
EANET filter packs total (no size-selective inlet); EBAS per site and species (size_cut).
EC/OC: IMPROVE and CSN IMPROVE_A TOR (AQS 88321/88320); EBAS mostly EUSAAR-2 thermal-optical.
SO4 is total sulfate; nssSO4 is EBAS sea-salt-corrected sulfate where reported.
Na: IMPROVE elemental Na by XRF (poor sensitivity), CSN Na+ by IC. Cl: chloride ion.
soil: IMPROVE/CSN fine soil (2.2Al+2.49Si+1.63Ca+2.42Fe+1.94Ti).
Monthly mean NaN unless valid sampling covers >= 75% of the scheduled sampling of the month."""


def main(raw, out):
    sites = []
    for reader in (read_aqs, read_castnet, read_ebas, read_eanet):
        got = [s for s in reader(raw) if s.has_data()]
        print("%s: %d sites with at least one valid month" % (reader.__name__, len(got)))
        sites += got
    summary(sites)
    n = len(sites)

    def arr(f, dtype):
        return np.array([f(s) for s in sites], dtype=dtype)
    np.savez_compressed(
        out,
        species=np.array(SPECIES), months=np.arange(1, 13),
        network=arr(lambda s: s.network, str), site_id=arr(lambda s: s.site_id, str),
        site_name=arr(lambda s: s.name, str), lat=arr(lambda s: s.lat, float),
        lon=arr(lambda s: s.lon, float), elev_m=arr(lambda s: s.elev, float),
        rural=arr(lambda s: s.rural, np.int8), setting=arr(lambda s: s.setting, str),
        conc=arr(lambda s: s.conc, np.float32), nsamp=arr(lambda s: s.nsamp, np.int16),
        coverage=arr(lambda s: s.cov, np.float32),
        size_cut=arr(lambda s: s.size_cut, str), basis=arr(lambda s: s.basis, str),
        source=arr(lambda s: s.source, str), notes=np.array(NOTES))
    print("\nwrote %s: %d sites, conc shape %s" % (out, n, (n, 12, len(SPECIES))))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
