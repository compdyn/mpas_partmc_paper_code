#!/bin/bash
# The production year run of the paper: clean start on 2021-10-01 with settings_production.txt, to
# 2023-01-01, in 45 segments that end on the 1st, 11th and 21st of each month (8 to 11 days).
#
#   PREFIX=y2 NODES=4 bash submit_year.sh                 # all segments
#   PREFIX=y2 FIRST=7 LAST=12 bash submit_year.sh         # resubmit segments 7-12 (7 restarts from 6)
#   DRY=1 ... bash submit_year.sh                         # print the plan only
#
# ROOT is the run directory (see setup_root.sh) and ARCHIVE the directory for the output. Give the account of the
# batch system with SBATCH_ACCOUNT. Each segment i runs in runs/<PREFIX>_<ii> and writes restart files at its end.
# It depends on segment i-1. After each segment, a small job (post_segment.sh) checks the log, merges the daily
# diagnostics into runs/<PREFIX>_<ii>_mean.nc and copies the output to ARCHIVE. Particle restart files older than
# KEEP segments are deleted by run_120km.sbatch. Prints the job ids.
set -euo pipefail
R=${ROOT:?set ROOT}
export ROOT ARCHIVE=${ARCHIVE:?set ARCHIVE}
cd "$R"
PREFIX=${PREFIX:?set PREFIX}
NODES=${NODES:-4}
DT=720
FIRST=${FIRST:-1}
LAST=${LAST:-45}
KEEP=${KEEP:-3}
STRICT_FROM=${STRICT_FROM:-10}
# particle output (all boxes) at the end of every segment
s="ALL,$(grep -v '^#' settings_production.txt | grep . | grep -v '^PMC_OUT_INTERVAL=' | sed "s|\$ROOT|$R|g" | paste -sd,)"

# segment boundaries: 1, 11, 21 of each month from 2021-10-01 to 2023-01-01
bounds=()
d=2021-10-01
while [[ "$d" < 2023-01-02 ]]; do
    bounds+=("$d")
    day=${d:8:2}
    case $day in
        01) d=${d:0:8}11 ;;
        11) d=${d:0:8}21 ;;
        21) d=$(date -u -d "${d:0:8}01 + 1 month" +%Y-%m-%d) ;;
    esac
done
n_seg=$(( ${#bounds[@]} - 1 ))
[ "$LAST" -gt "$n_seg" ] && LAST=$n_seg

prev=""        # segment i-1
prev_post=""   # post job of segment i-1
prev_post2=""  # post job of segment i-2
prev_steps=0
for i in $(seq 1 "$LAST"); do
    t0=${bounds[$((i - 1))]}
    t1=${bounds[$i]}
    days=$(( ($(date -u -d "$t1" +%s) - $(date -u -d "$t0" +%s)) / 86400 ))
    steps=$(( days * 86400 / DT ))
    name=$(printf "%s_%02d" "$PREFIX" "$i")
    if [ "$i" -lt "$FIRST" ]; then prev_steps=$steps; continue; fi
    pname=$(printf "%s_%02d" "$PREFIX" $((i - 1)))
    exp="$s,PMC_OUT_INTERVAL=$steps,NAME=$name,DURATION=${days}_00:00:00,RESTART_INTERVAL=${days}_00:00:00,PMC_RESTART_INTERVAL=$steps"
    dep=""
    if [ "$i" -gt 1 ]; then
        exp="$exp,RESTART_FROM=$pname,RESTART_TIME=${t0}_00:00:00,PMC_RESTART_READ=$prev_steps,RESTART_COPY=1"
        [ "$i" -gt "$KEEP" ] && exp="$exp,PRUNE_RUN=$(printf "%s_%02d" "$PREFIX" $((i - KEEP)))"
        [ -n "$prev" ] && dep="--dependency=afterok:$prev${prev_post2:+,afterany:$prev_post2}"
    fi
    # wall time: y2 needs about 20 min per day on 4 nodes; allow 30 min per day
    mins=$(( days * 30 ))
    strict=0
    [ "$i" -ge "$STRICT_FROM" ] && strict=1
    month=0
    [ "${t1:8:2}" = 01 ] && month=1
    if [ -n "${DRY:-}" ]; then
        echo "$name $t0 -> $t1 ($days d, $steps steps, read $prev_steps) wall ${mins} min strict $strict archive $month"
        prev=dry; prev_steps=$steps
        continue
    fi
    J=$(sbatch --parsable $dep -q regular -N "$NODES" -t "$mins" -J "$name" \
        --export="$exp" run_120km.sbatch)
    P=$(sbatch --parsable --dependency=afterok:$J -q shared -c 8 -t 01:30:00 -J "post_$name" \
        -o "$HOME/post_$name.log" \
        --export="ALL,RUN=$name,STRICT=$strict,ARCHIVE_COPY=$month,STEPS=$steps" post_segment.sh)
    echo "$J $name $t0 -> $t1 ($days d)   post $P"
    prev=$J
    prev_post2=$prev_post
    prev_post=$P
    prev_steps=$steps
done
