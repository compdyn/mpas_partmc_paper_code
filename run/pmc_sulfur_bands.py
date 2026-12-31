#!/usr/bin/env python3
"""Sulfur budget by latitude band from the PartMC lines of an MPAS log.

  python pmc_sulfur_bands.py LOG [--from-day D] [--to-day D] [--dt 720]

Reads the "PartMC sulfur budget step N band B" lines (cumulative mol S since the start of
the run, bands SH, 0-40N, 40-66N, >66N) and prints the terms over the window between the
logged steps nearest --from-day and --to-day (default: the whole run), in 1e9 mol S, with
derived ratios: sulfate made / SO2 emitted, the fraction of the emission deposited as gas,
and the particle sulfur lifetime (mean burden / removal). The in-cloud convective term is
cut off the first log line by MPAS's line limit, so it is recovered from the gas transport
residual (transport = d burden - local terms).
"""
import argparse
import re

import numpy as np

NUM = r"[-+]?\d+\.\d*(?:[Ee][-+]?\d+)?"
_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
BANDS = ["SH", "0-40N", "40-66N", ">66N"]


def parse(path):
    """Return {step: {band: dict of terms}}."""
    out = {}
    for line in open(path, errors="replace"):
        m = re.search(r"PartMC sulfur budget step (\d+) band (\d)( \(mol| , continued|, continued)", line)
        if not m:
            continue
        step, band = int(m.group(1)), int(m.group(2)) - 1
        d = out.setdefault(step, {}).setdefault(band, {})
        body = line[m.end():]
        v = [float(x) for x in re.findall(NUM, body)]
        if "continued" in m.group(3):
            for k, x in zip(["pdry", "pwet", "pwetc", "thin", "tr_g", "tr_p"], v):
                d[k] = x
        else:
            for k, x in zip(["g0", "g", "p0", "p", "emit", "gdry", "gwet", "gox", "cond", "aq", "aqc"], v):
                d[k] = x
    for step in out:
        for d in out[step].values():
            if "aqc" not in d and "tr_g" in d:
                # tr_g = (g - g0) - emit + gdry + gwet + cond + aq + aqc
                d["aqc"] = d["tr_g"] - (d["g"] - d["g0"]) + d["emit"] - d["gdry"] - d["gwet"] - d["cond"] - d["aq"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--from-day", type=float, default=0.0)
    ap.add_argument("--to-day", type=float, default=1e9)
    ap.add_argument("--dt", type=float, default=720.0)
    a = ap.parse_args()
    data = parse(a.log)
    steps = sorted(s for s in data if len(data[s]) == 4 and all("tr_p" in d for d in data[s].values()))
    day = {s: s * a.dt / 86400.0 for s in steps}
    s1 = min(steps, key=lambda s: abs(day[s] - a.from_day)) if a.from_day > 0 else None
    s2 = min(steps, key=lambda s: abs(day[s] - min(a.to_day, day[steps[-1]])))
    t0 = day[s1] if s1 else 0.0
    t1 = day[s2]
    win = [s for s in steps if (s1 is None or s >= s1) and s <= s2]

    def term(b, k):
        x = data[s2][b][k]
        return x - (data[s1][b][k] if s1 else 0.0)

    keys = ["emit", "gdry", "gwet", "gox", "cond", "aq", "aqc", "pdry", "pwet", "pwetc", "thin", "tr_g", "tr_p"]
    names = {"emit": "S gas emitted", "gdry": "gas dry deposition", "gwet": "gas wet deposition",
             "gox": "SO2 gas-phase oxidation", "cond": "condensation (to particles)",
             "aq": "in-cloud sulfate, grid", "aqc": "in-cloud sulfate, convective",
             "pdry": "particle dry deposition", "pwet": "particle wet removal, grid",
             "pwetc": "particle wet removal, convective", "thin": "thinning",
             "tr_g": "gas transport (+ in)", "tr_p": "particle transport (+ in)"}
    print("window: days %.2f-%.2f (steps %s-%d); terms in 1e9 mol S" % (t0, t1, s1 or 0, s2))
    hdr = "%-34s" % "" + "".join("%10s" % b for b in BANDS) + "%10s" % "globe"
    print(hdr)
    tab = {k: np.array([term(b, k) for b in range(4)]) for k in keys}
    for k in keys:
        print("%-34s" % names[k] + "".join("%10.4g" % (x / 1e9) for x in tab[k]) + "%10.4g" % (tab[k].sum() / 1e9))

    def burden(b, k, s):
        return data[s][b][k]

    for k, lab in [("g", "gas S burden"), ("p", "particle S burden")]:
        st = np.array([burden(b, k, s1) if s1 else data[steps[0]][b][k + "0"] for b in range(4)])
        en = np.array([burden(b, k, s2) for b in range(4)])
        print("%-34s" % (lab + " start") + "".join("%10.4g" % (x / 1e9) for x in st) + "%10.4g" % (st.sum() / 1e9))
        print("%-34s" % (lab + " end") + "".join("%10.4g" % (x / 1e9) for x in en) + "%10.4g" % (en.sum() / 1e9))
    # mean particle burden over the window (trapezoid over the logged steps)
    pts = ([0] if s1 is None else []) + win
    tt = np.array([p * a.dt / 86400.0 for p in pts])
    pb = np.array([[(data[steps[0]][b]["p0"] if p == 0 else data[p][b]["p"]) for b in range(4)] for p in pts])
    gbm = np.array([[(data[steps[0]][b]["g0"] if p == 0 else data[p][b]["g"]) for b in range(4)] for p in pts])
    dur = tt[-1] - tt[0]
    pmean = _trapz(pb, tt, axis=0) / dur
    gmean = _trapz(gbm, tt, axis=0) / dur
    made = tab["cond"] + tab["aq"] + tab["aqc"]
    prem = tab["pdry"] + tab["pwet"] + tab["pwetc"]
    grem = tab["gdry"] + tab["gwet"] + tab["cond"] + tab["aq"] + tab["aqc"]

    def row(lab, x, fmt="%10.3g", tot=None):
        print("%-34s" % lab + "".join(fmt % v for v in x) + (fmt % tot if tot is not None else ""))

    print("derived:")
    row("sulfate made / S emitted", made / tab["emit"], "%10.2f", made.sum() / tab["emit"].sum())
    row("gas deposited / S emitted", (tab["gdry"] + tab["gwet"]) / tab["emit"], "%10.2f",
        (tab["gdry"] + tab["gwet"]).sum() / tab["emit"].sum())
    row("gas import / S emitted", tab["tr_g"] / tab["emit"], "%10.2f")
    row("particle import / sulfate made", tab["tr_p"] / made, "%10.2f")
    row("gas S lifetime (d)", gmean / (grem / dur), "%10.2f", gmean.sum() / (grem.sum() / dur))
    row("particle S lifetime (d)", pmean / (prem / dur), "%10.2f", pmean.sum() / (prem.sum() / dur))
    row("  wet share of particle removal", (tab["pwet"] + tab["pwetc"]) / prem, "%10.2f")
    row("particle S burden change (%)", 100 * (pb[-1] - pb[0]) / pb[0], "%10.1f")


if __name__ == "__main__":
    main()
