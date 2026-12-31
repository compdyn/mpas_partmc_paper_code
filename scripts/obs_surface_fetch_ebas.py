"""Fetch 2022 EMEP/EBAS aerosol filter data (SO4, NO3, NH4, EC, OC, Na, Cl) by OPeNDAP.

Usage:
    python3 -I obs_surface_fetch_ebas.py RAW_EBAS_DIR

RAW_EBAS_DIR must already hold:
    catalog.xml   the EBAS THREDDS listing,
                  https://thredds.nilu.no/thredds/catalog/ebas/catalog.xml
    dds/          one <file>.dds per candidate dataset (OPeNDAP .dds)

For each candidate dataset that contains one of the wanted variables, this
writes RAW_EBAS_DIR/subset/<file>.time.txt (time and metadata-interval bounds)
and RAW_EBAS_DIR/subset/<file>.data.txt (the 2022 slice of the data, the QC
flags and the per-interval EBAS metadata), both as OPeNDAP ASCII responses.
No login is needed; EBAS data are CC BY 4.0.

Requests use curl with a time limit and a pause between requests; the script
stops after 3 consecutive failed requests.
"""

import os
import re
import subprocess
import sys
import time

BASE = "https://thredds.nilu.no/thredds/dodsC/ebas/"
UA = "Mozilla/5.0 (generic)"
WANTED = re.compile(r"^(sulphate_total|sulphate_corrected|nitrate|ammonium|"
                    r"elemental_carbon|organic_carbon|sodium|chloride)"
                    r"(_pm25|_pm10)?(_ug_per_m3|_amean)?$")
# days since 1900-01-01 for 2021-12-01 and 2023-01-31 (window with margin)
T_LO, T_HI = 44529.0, 44955.0


def curl(url, path):
    for attempt in range(3):
        r = subprocess.run(["curl", "-sf", "-A", UA, "--max-time", "300",
                            "-o", path, url])
        if r.returncode == 0 and os.path.getsize(path) > 0:
            return True
        time.sleep(20 * (attempt + 1))
    if os.path.exists(path):
        os.remove(path)
    return False


def parse_ascii(text):
    """Return {name: list of numbers} from an OPeNDAP ASCII response."""
    body = text.split("-" * 45, 1)[1]
    out, name = {}, None
    for line in body.splitlines():
        m = re.match(r"^([A-Za-z_][\w.]*)\[", line)
        if m:
            name = m.group(1)
            out[name] = []
            continue
        if name is None or not line.strip():
            continue
        line = re.sub(r"^\[\d+\],\s*", "", line)
        for tok in line.split(","):
            tok = tok.strip()
            try:
                out[name].append(float(tok))
            except ValueError:
                pass
    return out


def dur_days(s):
    m = re.match(r"(\d+)(mo|y|w|d|h|mn)$", s)
    return int(m.group(1)) * {"y": 365.25, "mo": 30.44, "w": 7, "d": 1,
                              "h": 1 / 24, "mn": 1 / 1440}[m.group(2)]


def main(raw):
    sub = os.path.join(raw, "subset")
    os.makedirs(sub, exist_ok=True)
    fails = 0
    for dds_name in sorted(os.listdir(os.path.join(raw, "dds"))):
        fname = dds_name[:-4]
        parts = fname.split(".")
        if dur_days(parts[6]) < 60:   # short campaigns cannot fill a month
            continue
        dds = open(os.path.join(raw, "dds", dds_name)).read()
        vars_ = [v for v in re.findall(r"Float64 (\w+)\[time", dds)
                 if WANTED.match(v)]
        if not vars_:
            continue
        nflag = {v: int(re.search(v + r"_qc\[\w+ = (\d+)\]", dds).group(1))
                 for v in vars_}
        ftime = os.path.join(sub, fname + ".time.txt")
        fdata = os.path.join(sub, fname + ".data.txt")
        if os.path.exists(fdata):
            continue
        if not os.path.exists(ftime):
            ok = curl(BASE + fname + ".ascii?time_bnds,metadata_time_bnds",
                      ftime)
            time.sleep(1)
            if not ok:
                fails += 1
                print("FAIL time", fname, flush=True)
                if fails >= 3:
                    sys.exit("3 consecutive failures; stopping")
                continue
        t = parse_ascii(open(ftime).read())
        tb = t["time_bnds"]
        start, end = tb[0::2], tb[1::2]
        idx = [i for i in range(len(start)) if end[i] > T_LO and start[i] < T_HI]
        if not idx:
            print("no 2022 data", fname, flush=True)
            open(fdata, "w").write("")
            continue
        mb = t["metadata_time_bnds"]
        midx = [k for k in range(len(mb) // 2)
                if mb[2 * k + 1] > T_LO and mb[2 * k] < T_HI]
        i0, i1 = idx[0], idx[-1]
        k0, k1 = midx[0], midx[-1]
        req = []
        for v in vars_:
            req.append("%s[%d:1:%d]" % (v, i0, i1))
            req.append("%s_qc[0:1:%d][%d:1:%d]" % (v, nflag[v] - 1, i0, i1))
            req.append("%s_ebasmetadata[%d:1:%d]" % (v, k0, k1))
        url = (BASE + fname + ".ascii?" + ",".join(req)
               + ",time_bnds[%d:1:%d][0:1:1]" % (i0, i1))
        url = url.replace("[", "%5B").replace("]", "%5D")
        ok = curl(url, fdata)
        time.sleep(1)
        if ok:
            fails = 0
            print("ok", fname, len(idx), flush=True)
        else:
            fails += 1
            print("FAIL data", fname, flush=True)
            if fails >= 3:
                sys.exit("3 consecutive failures; stopping")


if __name__ == "__main__":
    main(sys.argv[1])
