#!/bin/bash
# Wind-nudging files for MPAS (dynamics/mpas_atm_nudging.F) from the GFS 1-degree analyses
# (00, 06, 12, 18 UTC; the source of the initial files of make_case.sh).
#
#   START=2022-05-01 END=2022-05-03 TAG=may22 sbatch make_nudge.sbatch
#
# For each analysis time t from START 00Z to END 00Z: download gfs.t??z.pgrb2.1p00.f000 (about
# 40 MB), convert with WPS ungrib and run init_atmosphere_model (config_init_case = 7, case_oct21's
# namelist and static file, so the vertical grid is the model's), and keep only u (single
# precision) in $ROOT/nudge_$TAG/u.<time>.nc. Then nudge.<T>.nc holds u at T (nudge_u_a) and at
# T + 6 h (nudge_u_b), the form the "nudging" stream reads (run_120km.sbatch, NUDGE=nudge_$TAG).
# NP time steps run at once (default 32). Everything but the nudge files is deleted as it goes.
set -euo pipefail
ROOT=${ROOT:?set ROOT}
START=${START:?set START=YYYY-MM-DD}
END=${END:?set END=YYYY-MM-DD}
TAG=${TAG:?set TAG}
NP=${NP:-32}
MESH=x1.40962
out=$ROOT/nudge_$TAG
mkdir -p "$out"
work=$ROOT/real/nudge_$TAG
mkdir -p "$work"

one() {
    # one analysis time "YYYY-MM-DD HH"
    local d=$1 hh=$2
    local ymd=${d//-/} t="${d}_${hh}:00:00"
    local u=$out/u.${d}_${hh}.nc
    [ -s "$u" ] && return 0
    local w=$work/$ymd$hh
    rm -rf "$w"; mkdir -p "$w"; cd "$w"
    local f=gfs.$ymd.t${hh}z.pgrb2.1p00.f000
    curl -sSf --retry 4 -o "$f" "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.$ymd/$hh/atmos/gfs.t${hh}z.pgrb2.1p00.f000"
    ln -sf "$f" GRIBFILE.AAA
    ln -sf "$ROOT/real/WPS/ungrib/Variable_Tables/Vtable.GFS" Vtable
    cat > namelist.wps <<EOF
&share
 wrf_core = 'ARW',
 max_dom = 1,
 start_date = '$t',
 end_date   = '$t',
 interval_seconds = 21600
/
&ungrib
 out_format = 'WPS',
 prefix = 'FILE',
/
EOF
    "$ROOT/real/WPS/ungrib.exe" > ungrib.out 2>&1
    cp "$ROOT/case_oct21/namelist.init_atmosphere" "$ROOT/case_oct21/streams.init_atmosphere" .
    ln -s "$ROOT/case_oct21/$MESH.static.nc" .
    sed -i "s/config_start_time = .*/config_start_time = '$t'/; s/config_stop_time = .*/config_stop_time = '$t'/; \
            s/config_init_case = .*/config_init_case = 7/" namelist.init_atmosphere
    "$ROOT/init_atmosphere_model" > init.out 2>&1
    timeout 300 python "$ROOT/make_nudge.py" extract "$MESH.init.nc" "$u.tmp"
    mv "$u.tmp" "$u"
    cd "$work"
    rm -rf "$w"
}
export -f one
export ROOT out work MESH

# all times, START 00Z to END 00Z every 6 h
times=()
d=$START
while [ "$(date -d "$d" +%s)" -le "$(date -d "$END" +%s)" ]; do
    for hh in 00 06 12 18; do
        [ "$d" == "$END" ] && [ "$hh" != 00 ] && continue
        times+=("$d $hh")
    done
    d=$(date -d "$d + 1 day" +%F)
done
echo "${#times[@]} analysis times"
printf '%s\n' "${times[@]}" | xargs -P "$NP" -L 1 bash -c 'one $0 $1 || echo "FAILED $0 $1"'
n_u=$(ls "$out"/u.*.nc | wc -l)
echo "$n_u u files"
timeout 1800 python "$ROOT/make_nudge.py" pair "$out"
ls "$out"/nudge.*.nc | wc -l
du -sh "$out"
