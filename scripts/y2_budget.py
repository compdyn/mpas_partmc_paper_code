#!/usr/bin/env python3
"""Global budgets of the year simulation from the model logs.

  python y2_budget.py LOG_DIR OUT.json

LOG_DIR holds y2_NN.txt for NN = 01..45, the PartMC lines of the log of each segment
(segment NN covers days 1-10, 11-20 or 21-end of a month, from October 2021). The sums in a
log restart at zero with each segment. Writes burdens every 0.1 day, sums per month and the
annual budget of 2022 (segments 10 to 45).
"""
import calendar
import json
import re
import sys

import numpy as np

GROUPS = ["BC", "POM", "SO4", "NO3", "NH4", "SOA", "seasalt", "dust", "MSA"]
KINDS = ["transport", "industry", "flaring", "residential", "shipping", "agriculture and waste",
         "fires", "dust", "sea salt"]
NUM = r"[-+]?\d+\.\d*(?:[Ee][-+]?\d+)?"
DT = 720.0
log_dir, out_file = sys.argv[1:3]


def seg_info(n):
    mi = (n - 1) // 3
    y, m = 2021 + (9 + mi) // 12, (9 + mi) % 12 + 1
    part = (n - 1) % 3
    days = [10, 10, calendar.monthrange(y, m)[1] - 20][part]
    return y, m, part, days


def nums(line):
    return [float(v) for v in re.findall(NUM, line.split(":", 1)[1])]


t0 = 0.0          # days since 1 Oct 2021 at the start of the segment
series = {"t": [], "burden": [], "sulfur_gas": [], "sulfur_part": []}
segs = []
for n in range(1, 46):
    y, m, part, days = seg_info(n)
    last = {}
    sband = {}
    for line in open("%s/y2_%02d.txt" % (log_dir, n), errors="replace"):
        mm = re.search(r"PartMC ([a-z ]+?) step (\d+)(?: +band (\d))?(, continued)?[^:]*: ?(.*)", line)
        if not mm:
            continue
        what, step, band, cont, rest = mm.group(1), int(mm.group(2)), mm.group(3), mm.group(4), mm.group(5)
        v = [float(x) for x in re.findall(NUM, rest)]
        vi = [float(x) for x in re.findall(r"= (\d+)", rest)]
        if what == "budget":
            key = rest.split("(")[0].strip()
            if key == "burden":
                series["t"].append(t0 + step * DT / 86400.0)
                series["burden"].append(v[-9:])
            else:
                last[key] = v[-9:]
        elif what == "emission" and rest.startswith("particle mass"):
            last["emis"] = v[-9:]
        elif what == "emission" and rest.startswith("carbonaceous"):
            last["carb"] = v
        elif what == "chemistry" and rest.startswith("in-cloud sulfate"):
            last["aq"] = v[-2:]
        elif what == "chemistry" and rest.startswith("mean cloud pH"):
            last["ph"] = v[-2:]
        elif what == "chemistry" and rest.startswith("O3 and H2O2 added"):
            last["relax"] = v[-2:]
        elif what == "chemistry" and rest.startswith("cells ="):
            series["sulfur_gas"].append(v[1])
            series["sulfur_part"].append(v[2])
            last["water"] = v[4]
        elif what == "sulfur budget":
            sband[(int(band), bool(cont))] = v
        elif what == "gas surface" and rest.startswith("emitted since"):
            last["nat"] = v[-3:]
        elif what == "gas surface" and rest.startswith("SO2 from point"):
            last["point"] = v[-1]
        elif what == "gas surface" and rest.startswith("mean SO2 dry"):
            last["vd_so2"] = v[-3:]
        elif what == "lightning":
            last["lnox"] = v[:2]
        elif what == "lagrangian":
            last["popctl"] = vi[-2:]
            last.setdefault("popctl0", vi[-2:])
        elif what == "coagulation" and rest.startswith("events"):
            last["coag"] = vi[0]
            last.setdefault("coag0", vi[0])
        elif what == "particles" and rest.startswith("n_part"):
            last["npart"] = [float(x) for x in rest.split("=")[1].split()]
        elif what == "dry deposition":
            last["drydep_n"] = v
    # sulfur budget summed over the four latitude bands (mol S)
    names_a = ["gas0", "gas1", "part0", "part1", "emitted", "gas_dry", "gas_wet", "gas_ox", "cond",
               "incloud_grid", "incloud_conv"]
    names_b = ["part_dry", "part_wet_grid", "part_wet_conv", "thinning", "transport_gas", "transport_part"]
    S = {k: [0.0] * 4 for k in names_a + names_b}
    for b in range(1, 5):
        for k, x in zip(names_a, sband[(b, False)][-11:]):
            S[k][b - 1] = x
        for k, x in zip(names_b, sband[(b, True)][-6:]):
            S[k][b - 1] = x
    segs.append(dict(seg=n, year=y, month=m, part=part, days=days, sulfur=S, **last))
    t0 += days

MS = 0.03206
out = {"groups": GROUPS, "kinds": KINDS, "series": series, "segments": segs}


def total(sel, key, idx=None):
    a = np.array([s[key] for s in sel], float)
    return a.sum(axis=0) if idx is None else a[:, idx].sum()


year = [s for s in segs if s["year"] == 2022]
ndays = sum(s["days"] for s in year)
t = np.array(series["t"])
B = np.array(series["burden"])
iny = (t > 92.0) & (t <= 92.0 + ndays)
bmean = B[iny].mean(axis=0) / 1e9
dry = total(year, "dry deposition since start") / 1e9
wet = total(year, "grid-scale wet removal since start") / 1e9
cwet = total(year, "convective wet removal since start") / 1e9
ann = {"days": ndays, "burden_Tg": dict(zip(GROUPS, bmean)),
       "dry_Tg": dict(zip(GROUPS, dry)), "wet_grid_Tg": dict(zip(GROUPS, wet)),
       "wet_conv_Tg": dict(zip(GROUPS, cwet)),
       "lifetime_d": dict(zip(GROUPS, bmean / (dry + wet + cwet) * ndays)),
       "wet_share": dict(zip(GROUPS, (wet + cwet) / (dry + wet + cwet))),
       "emis_Tg": dict(zip(KINDS, total(year, "emis") / 1e9))}
Ssum = {k: float(np.sum([s["sulfur"][k] for s in year])) for k in year[0]["sulfur"] if k[-1] not in "01"}
ann["sulfur_TgS"] = {k: v * MS / 1e9 for k, v in Ssum.items()}
ann["sulfur_band_TgS"] = {k: (np.sum([s["sulfur"][k] for s in year], axis=0) * MS / 1e9).tolist()
                          for k in Ssum}
aq = total(year, "aq")
ann["incloud_h2o2_TgS"], ann["incloud_o3_TgS"] = (aq * MS / 1e9).tolist()
nat = total(year, "nat")
ann["dms_TgS"] = nat[0] * MS / 1e9
ann["isoprene_TgC"] = nat[1] * 5 * 0.012011 / 1e9
ann["monoterpene_TgC"] = nat[2] * 10 * 0.012011 / 1e9
ann["volcano_TgS"] = total(year, "point") * MS / 1e9
ann["lightning_TgN"] = total(year, "lnox", 1) * 0.014007 / 1e9
ann["flashes_per_s"] = total(year, "lnox", 0) / (ndays * 86400.0)
ann["relax_o3_Tg"] = total(year, "relax", 0) * 0.048 / 1e9
ann["relax_h2o2_Tg"] = total(year, "relax", 1) * 0.034 / 1e9
ann["halved"] = year[-1]["popctl"][0] - year[0]["popctl0"][0]
ann["doubled"] = year[-1]["popctl"][1] - year[0]["popctl0"][1]
ann["coag_events"] = year[-1]["coag"] - year[0]["coag0"]
ann["sulfur_gas_TgS_mean"] = float(np.mean(np.array(series["sulfur_gas"])[iny[:len(series["sulfur_gas"])]]) * MS / 1e9) \
    if len(series["sulfur_gas"]) == len(t) else None
out["annual"] = ann

# monthly sums and mean burdens, October 2021 to December 2022
monthly = []
tt = 0.0
for mi in range(15):
    sel = segs[3 * mi:3 * mi + 3]
    d = sum(s["days"] for s in sel)
    im = (t > tt) & (t <= tt + d)
    monthly.append(dict(year=sel[0]["year"], month=sel[0]["month"], days=d,
                        burden_Tg=(B[im].mean(axis=0) / 1e9).tolist(),
                        dry_Tg=(total(sel, "dry deposition since start") / 1e9).tolist(),
                        wet_grid_Tg=(total(sel, "grid-scale wet removal since start") / 1e9).tolist(),
                        wet_conv_Tg=(total(sel, "convective wet removal since start") / 1e9).tolist(),
                        emis_Tg=(total(sel, "emis") / 1e9).tolist(),
                        sulfur_TgS={k: float(np.sum([s["sulfur"][k] for s in sel])) * MS / 1e9 for k in Ssum},
                        incloud_TgS=(total(sel, "aq") * MS / 1e9).tolist(),
                        ph=[float(np.mean([s["ph"][i] for s in sel])) for i in range(2)]))
    tt += d
out["monthly"] = monthly
json.dump(out, open(out_file, "w"), indent=0)

print("year 2022: %d days" % ndays)
print("%-8s %9s %9s %9s %9s %8s %6s" % ("group", "burden Tg", "dry Tg/yr", "wet Tg/yr", "conv", "life d", "wet %"))
for i, g in enumerate(GROUPS):
    print("%-8s %9.4f %9.2f %9.2f %9.2f %8.2f %6.1f" % (g, bmean[i], dry[i], wet[i], cwet[i],
          ann["lifetime_d"][g], 100 * ann["wet_share"][g]))
for k, v in ann["emis_Tg"].items():
    print("emitted %-22s %10.3f Tg" % (k, v))
for k, v in ann["sulfur_TgS"].items():
    print("sulfur %-16s %9.3f Tg S" % (k, v))
for k in ["incloud_h2o2_TgS", "incloud_o3_TgS", "dms_TgS", "volcano_TgS", "isoprene_TgC", "monoterpene_TgC",
          "lightning_TgN", "flashes_per_s", "relax_o3_Tg", "relax_h2o2_Tg", "halved", "doubled", "coag_events"]:
    print("%-18s %.5g" % (k, ann[k]))
print("monthly SO4 burden Tg:", " ".join("%.2f" % m["burden_Tg"][2] for m in monthly))
print("monthly BC burden Tg:", " ".join("%.3f" % m["burden_Tg"][0] for m in monthly))
print("monthly dust burden Tg:", " ".join("%.1f" % m["burden_Tg"][7] for m in monthly))
print("monthly sea salt burden Tg:", " ".join("%.1f" % m["burden_Tg"][6] for m in monthly))
print("monthly SOA burden Tg:", " ".join("%.2f" % m["burden_Tg"][5] for m in monthly))
print("monthly POM burden Tg:", " ".join("%.2f" % m["burden_Tg"][1] for m in monthly))
print("monthly NO3 burden Tg:", " ".join("%.2f" % m["burden_Tg"][3] for m in monthly))
print("monthly NH4 burden Tg:", " ".join("%.2f" % m["burden_Tg"][4] for m in monthly))
