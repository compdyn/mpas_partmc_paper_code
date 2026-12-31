#!/usr/bin/env python3
"""Short check of one MPAS-PartMC run segment from its log, for long unattended chains.

  python pmc_segment_report.py LOG [--nodes 4] [--dt 720] [--strict] [--so4-max 3.0]

Reads log.atmosphere.0000.out of one segment and prints one screen: what ran (dates, steps,
cost), the monthly input fields, the global sulfur check within the segment, the sulfur
budget by latitude band, aerosol burdens, particle counts and coagulation, and a list of
warnings in three classes. FATAL (stops the chain) is only a segment whose log did not finish
or that has NaN in the PartMC lines. ALERT (items marked F below; printed,
the chain goes on) marks MPAS errors, missing PartMC lines, missing input
fields, a sulfur check that moved, transport that does not close, a zenith mismatch, or the
SO4 burden above --so4-max; WARN marks
something to look at (burden changes, band ratios, nudging, lightning, step time, stochastic
terms beyond 4 standard deviations), which is expected during the spin-up.
Exit status: 3 if there is a FATAL item (ALERT items do not change it), else 1 if there are WARN items and --strict is given,
else 0; 2 if the log is unreadable. post_segment.sh stops the chain on 2 or 3.

Thresholds (F: ALERT, or FATAL for an unfinished log or NaN; the rest WARN):
  F the log did not finish ("Logging complete" missing) or MPAS counted errors;
  F fewer than 95% of the steps have PartMC lines, or NaN in a budget or check line;
  F a monthly field fell back to another month ("no X for month M ... used"), or the
    date crossed the middle of a month without a "now months" line (monthly fields are
    interpolated between mid-months), or a day had no daily fire emissions;
  - nudging: rms difference from the analyses above 3 m/s at the end of the segment; lightning NO outside 2-8 Tg N/yr;
  F MOSAIC's cos(zenith) differs from a direct calculation by more than 0.03
    (0.015 is normal: MOSAIC uses the time at the start of the step);
  F the global sulfur check less the thinning and the coagulation's particle sulfur moves by
    more than 5e-4 within the segment (it stayed within 1.3e-4 over 95 days of a
    test; the coagulation alone wanders by about 1e-3 per ten days, as a random walk);
  - the thinning or the coagulation sulfur exceeds 4 standard deviations (4, not 3: about 35
    segments are checked, and both are logged with their own standard deviation);
  - a band's particle sulfur burden changes by more than 50% in the segment, or sulfate
    made / S emitted is outside 0.3-1.3 in a northern band;
  - an aerosol burden changes by more than 30% (more than 50% for dust and sea salt);
  - a box without particles at the end, or in any of the last 5 reports (never fatal: boxes
    empty now and then);
  F band transport terms that do not cancel (2e-3);
    a transport reconstruction error above 1e-10; the SO4 burden above --so4-max;
  - particles placed at random by coagulation;
  - the mean step time (after the first 3) more than 30% above --ref-step, if given;
  - MOSAIC v2 events: any ASTEM step cap, negative dry volume or failed gas step, or more than
    100 mass balance messages (negatives set to zero are printed only: about 200 per 12 h).
"""
import argparse
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pmc_sulfur_bands import BANDS, parse as parse_bands  # noqa: E402

NUM = r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[Ee][-+]?\d+)?|NaN"


def nums(s):
    return [float(x) for x in re.findall(NUM, s)]


def month_pair(date):
    """First month of the mid-month interpolation pair at date 'YYYY-MM-DD_hh:mm:ss' (month_interp)."""
    y, m, d = int(date[:4]), int(date[5:7]), int(date[8:10])
    h = int(date[11:13]) if len(date) > 12 else 0
    ml = [31, 29 if y % 4 == 0 else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return m if (d - 1) * 24 + h >= 12 * ml[m - 1] else (m - 2) % 12 + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--nodes", type=int, default=4)
    ap.add_argument("--dt", type=float, default=720.0)
    ap.add_argument("--ref-step", type=float, help="expected seconds per step (warn if 30%% slower)")
    ap.add_argument("--strict", action="store_true", help="exit 1 on advisory warnings too")
    ap.add_argument("--so4-max", type=float, help="fatal if the SO4 burden at the end exceeds this (Tg)")
    a = ap.parse_args()
    try:
        lines = open(a.log, errors="replace").read().splitlines()
    except OSError as e:
        print("cannot read %s: %s" % (a.log, e))
        return 2
    warn = []   # advisory: printed, stops a chain only with --strict
    fatal = []  # integrity or gate failures: exit 3, always stops a chain

    # --- what ran
    dates = [l.split()[-1] for l in lines if l.strip().startswith("Begin timestep")]
    times = [nums(l)[0] for l in lines if "Timing for integration step" in l]
    finished = any("Logging complete" in l for l in lines)
    nerr = 0
    for l in lines:
        m = re.search(r"(Critical error|Error) messages =\s+(\d+)", l)
        if m:
            nerr += int(m.group(2))
    steps = len(times)
    print("== %s" % a.log)
    if dates:
        print("dates %s to %s, %d steps (%.2f days)%s"
              % (dates[0], dates[-1], steps, steps * a.dt / 86400, "" if finished else ", NOT FINISHED"))
    if not finished:
        fatal.append("log not finished (no 'Logging complete'): still running or crashed")
    if nerr:
        fatal.append("MPAS counted %d error messages" % nerr)
    for l in lines:
        if "Build target" in l or "PartMC: target" in l:
            print(l.strip())
    if times:
        body = times[3:] or times
        mean = sum(body) / len(body)
        print("step time: first %.1f s, mean after 3 steps %.2f s, max %.1f s; wall %.2f h, %.2f node-hours on %d nodes"
              % (times[0], mean, max(body), sum(times) / 3600, sum(times) / 3600 * a.nodes, a.nodes))
        if a.ref_step and mean > 1.3 * a.ref_step:
            warn.append("mean step time %.2f s is %.0f%% above the reference %.2f s"
                        % (mean, 100 * (mean / a.ref_step - 1), a.ref_step))

    # --- monthly inputs
    fallback = sorted({l.strip() for l in lines if re.search(r"PartMC: no \S+ for month \d+ in the emissions file", l)})
    months_now = [l.strip() for l in lines if "monthly fire and DMS fields now months" in l]
    relax = [l.strip()[:110] for l in lines if "relaxed toward month" in l]
    for l in months_now + relax:
        print(l)
    if fallback:
        fm = sorted({re.search(r"for month (\d+)", l).group(1) for l in fallback})
        fatal.append("%d monthly fields fell back to another month (months %s), e.g. '%s'"
                    % (len(fallback), ",".join(fm), fallback[0].replace("PartMC: ", "")))
    # monthly fields are interpolated between mid-months (month_interp): they are re-read when
    # the date crosses the middle of a month, not its start
    group_now = [l.strip() for l in lines if "emissions by group now months" in l]
    for l in group_now:
        print(l[:100])
    if dates:
        pairs = sorted({month_pair(d) for d in dates})
        if len(pairs) > 1:
            print("crosses mid-month: interpolation pairs %s" % " -> ".join("%d/%d" % (m, m % 12 + 1) for m in pairs))
            if not (months_now or group_now):
                fatal.append("run crosses the middle of a month but no 'now months' line (fields not re-read)")
    for l in lines:
        if "PartMC emissions from" in l and "by month and group" in l:
            print(l.strip()[:160])
    nofire = sorted({l.strip() for l in lines if "no daily fire emissions for day" in l})
    if nofire:
        fatal.append("%d days without daily fire emissions, e.g. '%s'" % (len(nofire), nofire[0][:110]))

    # --- nudging, lightning, below-cloud removal, point sources (last report of each)
    nd = [l for l in lines if re.search(r"Nudging step \d+: time weight", l)]
    if nd:
        rms = [nums(l.split("since the last report")[1])[0] for l in nd[1:]] or [0.0]
        print("nudging: %d reports, rms(analysis - model) last %.2f m/s, max %.2f m/s" % (len(nd), rms[-1], max(rms)))
        # the first reports after a start from a free-running state are large; judge the last
        if rms[-1] > 3.0:
            warn.append("nudging: rms difference from the analyses is %.2f m/s at the end (> 3)" % rms[-1])
    ln = [l for l in lines if "PartMC lightning step" in l]
    if ln:
        v = nums(ln[-1].split("since the start of this run")[1])
        print("lightning: %.3g flashes/s, %.2f Tg N/yr (mean over the segment)" % (v[2], v[3]))
        if not 2.0 <= v[3] <= 8.0:
            warn.append("lightning NO %.2f Tg N/yr is outside 2-8 (Schumann and Huntrieser 2007)" % v[3])
    bc = [l for l in lines if "below cloud so far:" in l]
    if bc:
        v = nums(bc[-1].split("so far:")[1])
        print("below-cloud removal: %.3g particles, %.3g mol S; in-cloud removal skipped for ice: %.3g" % (v[0], v[1], v[2]))
    ps = [l for l in lines if "SO2 from point sources since the start" in l]
    if ps:
        print("point sources (volcanoes): %.3g mol SO2 so far" % nums(ps[-1].split("this run")[1])[0])

    # --- zenith check
    zen = [nums(l)[-1] for l in lines if "largest cos(zenith) diff" in l]
    if zen:
        print("MOSAIC cos(zenith) check: largest diff %.4f over %d checks" % (max(zen), len(zen)))
        if max(zen) > 0.03:
            fatal.append("MOSAIC cos(zenith) differs from a direct calculation by %.3f" % max(zen))

    # --- MOSAIC v2 events (counted instead of stopping the run; totals since the start of the segment)
    ev = [l for l in lines if "PartMC: MOSAIC events:" in l]
    if ev:
        v = nums(ev[-1].split("events:")[1])
        names = ["ASTEM step cap", "zero water", "negatives zeroed", "negative dry volume",
                 "mass balance", "DLSODES failed", "gas step failed"]
        print("MOSAIC events: " + ", ".join("%s %d" % (n, x) for n, x in zip(names, v)))
        if len(v) == 7:
            for i in (0, 3, 6):
                if v[i] > 0:
                    warn.append("MOSAIC %s: %d" % (names[i], v[i]))
            if v[4] > 100:
                warn.append("MOSAIC mass balance messages: %d" % v[4])

    # --- PartMC steps present, NaN
    pm_steps = sorted({int(m.group(1)) for l in lines for m in [re.search(r"PartMC chemistry step (\d+):", l)] if m})
    if steps and pm_steps:
        # lines at step 1 and then every N steps: take the spacing from the 2nd and 3rd lines
        every = (pm_steps[2] - pm_steps[1] if len(pm_steps) > 2 else
                 pm_steps[1] - pm_steps[0] if len(pm_steps) > 1 else 1)
        expect = steps // every + 1
        if len(pm_steps) < 0.95 * expect:
            fatal.append("PartMC chemistry lines for %d logged steps, expected about %d" % (len(pm_steps), expect))
    nan_kinds = sorted({re.search(r"PartMC (\w+(?: \w+)?) step", l).group(1) for l in lines
                        if "NaN" in l and re.search(r"PartMC (budget|sulfur budget|check|chemistry|particles) step", l)})
    if nan_kinds:
        fatal.append("NaN in PartMC %s lines" % ", ".join(nan_kinds))

    # --- global sulfur check within the segment
    chk = [(int(re.search(r"step (\d+)", l).group(1)), nums(l.split("sulfur (mol)")[1]))
           for l in lines if "PartMC chemistry step" in l and "total less net surface input" in l]
    thin = [nums(l.split("since the start of this run =")[1]) for l in lines
            if "PartMC chemistry step" in l and "sulfate added by the thinning" in l]
    sd = [nums(l.split("if unbiased =")[1]) for l in lines
          if "PartMC chemistry step" in l and "standard deviation of the thinning sulfate" in l]
    if chk:
        (s0, v0), (s1, v1) = chk[0], chk[-1]
        print("sulfur (mol): gas %.4g -> %.4g, particles %.4g -> %.4g; check (since chain start) %.3e -> %.3e"
              % (v0[0], v1[0], v0[1], v1[1], v0[2], v1[2]))
        if thin:
            series = [t[2] - thin[0][2] for t in thin]
            rel_less = series[-1]
            print("  within this segment: check %+.2e, thinning sulfate %+.2e of the total, check less thinning %+.2e"
                  " (range %+.2e to %+.2e)"
                  % (v1[2] - v0[2], thin[-1][1] - thin[0][1], rel_less, min(series), max(series)))
            coag = [(int(re.search(r"step (\d+)", l).group(1)), nums(l.split("since the start of this run")[1]))
                    for l in lines if "PartMC coagulation step" in l and "particle sulfur added since" in l]
            total0 = thin[-1][0] / thin[-1][1] if thin[-1][1] else 0.0
            c_rel = coag[-1][1][0] / total0 if (coag and total0) else 0.0
            print("  coagulation particle sulfur %+.2e of the total (%.1f standard deviations); check less thinning "
                  "and coagulation %+.2e" % (c_rel, abs(coag[-1][1][0]) / coag[-1][1][1] if coag and coag[-1][1][1] > 0
                                             else 0.0, rel_less - c_rel))
            if abs(rel_less - c_rel) > 5e-4:
                fatal.append("sulfur check less thinning and coagulation moved %.2e within the segment"
                            % (rel_less - c_rel))
            if coag and coag[-1][1][1] > 0 and abs(coag[-1][1][0]) > 4 * coag[-1][1][1]:
                warn.append("coagulation sulfur %.3g mol is %.1f standard deviations"
                            % (coag[-1][1][0], abs(coag[-1][1][0]) / coag[-1][1][1]))
            if sd and sd[-1][0] > 0 and abs(thin[-1][0]) > 4 * sd[-1][0]:
                warn.append("thinning sulfate %.3g mol is %.1f standard deviations"
                            % (thin[-1][0], abs(thin[-1][0]) / sd[-1][0]))
        if len(v1) > 4:
            print("  slowest task in the last chemistry call: %.2f s" % v1[4])

    # --- sulfur by band
    try:
        bands = parse_bands(a.log)
    except Exception as e:  # report but do not stop
        bands = {}
        warn.append("band budget not parsed: %s" % e)
    full = sorted(s for s in bands if len(bands[s]) == 4 and all("tr_p" in d for d in bands[s].values()))
    if full:
        d = bands[full[-1]]
        days = full[-1] * a.dt / 86400
        print("sulfur by band over %.2f days (1e9 mol S):  %s" % (days, "  ".join("%8s" % b for b in BANDS)))
        row = lambda lab, f, fmt="%8.3g": print("  %-36s" % lab + "  ".join(fmt % f(d[b]) for b in range(4)))
        row("S emitted", lambda x: x["emit"] / 1e9)
        row("sulfate made / S emitted",
            lambda x: (x["cond"] + x["aq"] + x["aqc"]) / x["emit"] if x["emit"] else float("nan"), "%8.2f")
        row("gas deposited / S emitted",
            lambda x: (x["gdry"] + x["gwet"]) / x["emit"] if x["emit"] else float("nan"), "%8.2f")
        row("particle S burden start", lambda x: x["p0"] / 1e9)
        row("particle S burden end", lambda x: x["p"] / 1e9)
        row("particle S lifetime (d, end burden)",
            lambda x: x["p"] / ((x["pdry"] + x["pwet"] + x["pwetc"]) / days)
            if (x["pdry"] + x["pwet"] + x["pwetc"]) > 0 else float("nan"), "%8.1f")
        for b in range(4):
            x = d[b]
            ch = (x["p"] - x["p0"]) / x["p0"] if x["p0"] else 0.0
            if abs(ch) > 0.5:
                warn.append("particle S burden in band %s changed by %+.0f%% in the segment" % (BANDS[b], 100 * ch))
            r = (x["cond"] + x["aq"] + x["aqc"]) / x["emit"] if x["emit"] else float("nan")
            if b >= 2 and not (0.3 <= r <= 1.3):
                warn.append("sulfate made / S emitted = %.2f in band %s" % (r, BANDS[b]))
        resid = sum(d[b]["tr_g"] + d[b]["tr_p"] for b in range(4))
        tot = sum(d[b]["g"] + d[b]["p"] for b in range(4))
        print("  sum of band transport (should be ~0): %.2e of the burden" % (resid / tot if tot else float("nan")))
        if tot and abs(resid / tot) > 2e-3:
            fatal.append("band transport terms do not cancel: %.2e of the burden" % (resid / tot))

    # --- aerosol burdens
    bl = [l for l in lines if re.search(r"PartMC budget step \d+: burden \(kg\)", l)]
    if bl:
        def burdens(l):
            body = l.split("burden (kg)")[1]
            return {k.strip(): float(v) for k, v in re.findall(r"([A-Za-z0-9 ]+?) (" + NUM + r")(?= |$)", body)}
        b0, b1 = burdens(bl[0]), burdens(bl[-1])
        parts = []
        for k in b1:
            if k in b0 and b0[k] > 0:
                ch = b1[k] / b0[k] - 1
                parts.append("%s %.3g (%+.0f%%)" % (k, b1[k] / 1e9, 100 * ch))
                lim = 0.5 if k in ("dust", "sea salt") else 0.3
                if abs(ch) > lim and k != "MSA":
                    warn.append("%s burden changed by %+.0f%% in the segment" % (k, 100 * ch))
        so4 = [b1[k] / 1e9 for k in b1 if k in ("SO4", "sulfate")]
        if a.so4_max and so4 and so4[0] > a.so4_max:
            fatal.append("SO4 burden %.2f Tg is above the bound %.2f Tg (gate G3)" % (so4[0], a.so4_max))
        print("burdens at the end (Tg, change in segment): " + ", ".join(parts))

    # --- particles and coagulation
    np_l = [l for l in lines if "n_part per cell mean/min/max" in l]
    if np_l:
        v = nums(np_l[-1].split("=")[-1])
        print("particles per cell at the end: mean %g, min %g, max %g" % tuple(v[:3]))
        # a box empties now and then for one report. Warn only.
        mins = [nums(l.split("=")[-1])[1] for l in np_l[-5:]]
        n0 = sum(m == 0 for m in mins)
        if n0 > 0:
            warn.append("a box without particles in %d of the last %d reports%s"
                        % (n0, len(mins), " (also at the end)" if v[1] == 0 else ""))
    worst = [l for l in lines if "worst level total rel diff" in l]
    if worst:
        print(worst[-1].strip().replace("PartMC particles ", ""))
    co = [l for l in lines if re.search(r"coagulation step \d+: events so far", l)]
    if co:
        v = nums(co[-1].split("=", 1)[1])
        print("coagulation: %d events, %d particles placed at random in the last logged step" % (v[0], v[1]))
        rnd = [nums(l.split("this step =")[1])[0] for l in co]
        if any(r > 0 for r in rnd):
            warn.append("coagulation placed particles at random (%d logged steps)" % sum(r > 0 for r in rnd))
    ck = [l for l in lines if re.search(r"PartMC check step \d+: recon rel err", l)]
    if ck:
        v = nums(ck[-1].split(":", 1)[1])
        print("transport check: recon rel err %.1e, total rel change %.1e" % (v[0], v[-1]))
        if v[0] > 1e-10:
            fatal.append("transport reconstruction error %.1e" % v[0])

    # --- verdict
    # Only a segment that did not finish or produced NaN stops the chain. Every other former
    # FATAL item is an ALERT: printed first, and the chain goes on.
    alert = [w for w in fatal if not (w.startswith("log not finished") or w.startswith("NaN"))]
    fatal = [w for w in fatal if w not in alert]
    if fatal:
        print("FATAL (%d):" % len(fatal))
        for w in fatal:
            print("  - " + w)
    if alert:
        print("ALERT (%d, does not stop the chain):" % len(alert))
        for w in alert:
            print("  - " + w)
    if warn:
        print("WARN (%d):" % len(warn))
        for w in warn:
            print("  - " + w)
    if not (fatal or alert or warn):
        print("OK: no warnings")
    if fatal:
        return 3
    return 1 if (warn and a.strict) else 0


if __name__ == "__main__":
    sys.exit(main())
