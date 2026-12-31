#!/usr/bin/env python3
"""Fetch the 2022 number size distributions and CCN of background stations from EBAS by OPeNDAP.

  python3 obs_size_fetch_ebas.py RAW_DIR

For every file of FILES this writes RAW_DIR/<file>.das (metadata) and RAW_DIR/<file>.txt: the sizes (or
supersaturations), the times and every third value in time of 2022, with the quality flags, as OPeNDAP ASCII.
Files that exist are kept. No login is needed; EBAS data are CC BY 4.0. Four files at a time.

Selection: all hourly SMPS/DMPS level-2 files in the EBAS catalog of 30 Dec 2026 that cover 2022, without
urban and kerbside stations, stations above 1000 m (except Antarctica), and files measured behind a
thermodenuder (v-smps); and the three CCN files that cover 2022.
"""
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

BASE = "https://thredds.nilu.no/thredds/dodsC/ebas/"
FILES = """
AU0002G.20120101000000.20241219101516.CCNC...12y.1h.AU01L_DMT_CCN-100.AU01L_DMT_CCN.lev2.nc
FI0050R.20130101020000.20260306074012.CCNC...13y.4h.FI03L_DMT_CCN-100_HYY.FI03L_CCNC.lev2.nc
NO0042G.20200101000000.20260415064635.CCNC...5y.1h.KR03L_DMT_CCN-100-KOPRI.KR03L_CCNC.lev2.nc
BE0007R.20220101000000.20260522152933.smps...2y.1h.BE03L_IFT_LDMA_BE02.DE08L_IFT_CL.lev2.nc
CZ0003R.20210101000000.20230717124230.smps...17mo.1h.CZ03L_SMPS_KOS.CZ03L_inversion-and-correction-TROPOS_1.lev2.nc
CZ0003R.20220701150000.20260325084633.smps...3y.1h.CZ03L_NAOK_Ground_MPSS_Tropos_3.CZ03L_inversion-and-correction-TROPOS.lev2.nc
DE0002R.20140101000000.20240812082402.smps...10y.1h.DE08L_TROPS_SMPS_UBA_WALDHOF.DE08L_TROPOS_CL_SMPS.lev2.nc
DE0007R.20140101000000.20240415124307.smps...10y.1h.DE08L_TROPOS_SMPS_UBA_NEUGLOBSOW.DE08L_TROPOS_CL_SMPS.lev2.nc
DE0044R.20140101000000.20240523172234.tsmps...10y.1h.DE08L_TROPOS_TSMPS_MELPITZ04.DE08L_TROPOS_CL_TSMPS.lev2.nc
ES0100R.20180108120000.20251113172058.smps...7y.1h.ES06L_ARN_SMPS_TSI3936.ES06L_SMPS_lev_2_0.lev2.nc
ES1778R.20210101000000.20260730123917.smps...5y.1h.ES05L_TROPOS_SMPS_MSY.ES05L_TROPOS_SMPS.lev2.nc
FI0023R.20150415000000.20260203085200.dmps...11y.1h.FI03L_UHEL_DMPS_VAR_01.FI03L__TRY_TDMPS.lev2.nc
FI0050R.20130101000000.20260204141850.dmps...13y.1h.FI03L_UHEL_DMPS_HYY_01.FI03L__TRY_TDMPS.lev2.nc
FR0022R.20210101000000.20240523181350.smps...3y.1h.FR11L_smps_TSI_3936.FR11L_TSI_3936_OPE_libszdist.lev2.nc
HU0002R.20130101000000.20260302092249.dmps...10y.1h.FI03L_UHEL_DMPS_PUS_01.FI03L_DMPS_PUS_01.lev2.nc
IT0004R.20210101000000.20230601132108.dmps...21mo.1h.IT04L_Ispra-A.IT04L_DMPS_Ispra-A_1.lev2.nc
KR0100R.20200101000000.20251125100952.smps...5y.1h.KR04L_Grimm_5416_AMY01.KR04L_Grimm.lev2.nc
NL0011R.20220101000000.20251010110756.smps.particle_number_size_distribution.pm10.3y.1h.NL05L_TROPOS_Cabauw_TNO.NL05L_MPSS_TNO.lev2.nc
NO0002R.20140101000000.20240527072340.dmps...10y.1h.NO01L_NILU_DMPSmodel2_BIR.NO01L_dmps_DMPS_BIR12__lev0-proc-v0-2-0.lev2.nc
NO0042G.20110101000000.20260915091959.dmps...15y.1h.SE02L_TINTIN.SE02L_SOP_TINTIN_Rev_2026.lev2.nc
NO0042G.20190101000000.20260420085131.dmps...7y.1h.NO01L_NILU_DMPSmodel2_ZEP..lev2.nc
NO0059G.20180101000000.20261102141710.dmps...8y.1h.NO01L_NILU_DMPSmodel2_TRL.NO01L_dmps_DMPS_TRL02.lev2.nc
SE0023R.20180101000000.20261013075032.dmps...8y.1h.SE03L_MILOU.SE03L_SOP_Rev_2026.lev2.nc
""".split()
T0, T1 = 44560.0, 44925.0          # 2022 in days since 1900-01-01


def get(url):
    url = url.replace("[", "%5B").replace("]", "%5D")
    for _ in range(3):
        r = subprocess.run(["curl", "-sf", "--compressed", "-A", "Mozilla/5.0 (generic)", "--max-time", "240", url],
                           capture_output=True, text=True)
        if r.returncode == 0 and r.stdout:
            return r.stdout
    return None


def numbers(text):
    return [float(x) for ln in text.split("-" * 45, 1)[1].splitlines()[1:] if "[" not in ln
            for x in ln.split(",") if x.strip()]


def one(f, raw):
    out = os.path.join(raw, f + ".txt")
    if os.path.exists(out):
        return f, "kept"
    das, dds, tim = get(BASE + f + ".das"), get(BASE + f + ".dds"), get(BASE + f + ".ascii?time")
    if None in (das, dds, tim):
        return f, "FAIL metadata"
    t = numbers(tim)
    i = [k for k, x in enumerate(t) if T0 <= x < T1]
    if not i:
        return f, "no 2022 data"
    v, dim = re.search(r"Float64 ((?:particle_number_size_distribution|cloud_condensation_nuclei\w*?)(?:_pm10)?"
                       r"(?:_amean)?)\[(\w+) = \d+\]\[time", dds).groups()
    n = int(re.search(r"Float64 %s\[%s = (\d+)\]" % (dim, dim), dds)[1])
    q = int(re.search(v + r"_qc\[\w+ = \d+\]\[\w+ = (\d+)\]", dds)[1])
    s = "[%d:%d:%d]" % (i[0], 1 if ".4h." in f else 3, i[-1])
    d = get(BASE + f + ".ascii?%s,%s[0:1:%d]%s,%s_qc[0:1:%d][0:1:%d]%s" % (dim, v, n - 1, s, v, n - 1, q - 1, s))
    if d is None:
        return f, "FAIL data"
    open(os.path.join(raw, f + ".das"), "w").write(das)
    open(out, "w").write(d)
    return f, "ok %s %s=%d times=%d" % (v, dim, n, len(i))


if __name__ == "__main__":
    os.makedirs(sys.argv[1], exist_ok=True)
    with ThreadPoolExecutor(4) as p:
        for r in p.map(lambda f: one(f, sys.argv[1]), FILES):
            print(*r, flush=True)
