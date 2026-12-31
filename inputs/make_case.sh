#!/bin/bash
# Make a real-data case $ROOT/case_<TAG> for another start date, like case_real (README step 4).
#
#   DATE=2022-02-01 TAG=feb22 bash make_case.sh > make_case_feb22.out 2>&1
#
# Downloads the GFS 1-degree analysis for DATE 00Z (about 40 MB), converts it with WPS ungrib in
# real/gfs_<TAG>, copies case_real's namelists, tables and partition file, sets the start time and
# runs init_atmosphere_model (serial, seconds).
set -euo pipefail
ROOT=${ROOT:?set ROOT}
DATE=${DATE:?set DATE=YYYY-MM-DD}
TAG=${TAG:?set TAG}
ymd=${DATE//-/}
t0="${DATE}_00:00:00"

g=$ROOT/real/gfs_$TAG
mkdir -p "$g"
cd "$g"
f=gfs.$ymd.t00z.pgrb2.1p00.f000
if [ ! -s "$f" ]; then
    curl -sSf -o "$f" "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.$ymd/00/atmos/gfs.t00z.pgrb2.1p00.f000"
fi
ln -sf "$f" GRIBFILE.AAA
ln -sf ../WPS/ungrib/Variable_Tables/Vtable.GFS Vtable
cat > namelist.wps <<EOF
&share
 wrf_core = 'ARW',
 max_dom = 1,
 start_date = '$t0',
 end_date   = '$t0',
 interval_seconds = 21600
/
&ungrib
 out_format = 'WPS',
 prefix = 'FILE',
/
EOF
../WPS/ungrib.exe > ungrib.out 2>&1
ls -l "FILE:${DATE}_00"

c=$ROOT/case_$TAG
mkdir -p "$c"
cd "$c"
for x in "$ROOT"/case_real/*; do
    b=$(basename "$x")
    case "$b" in
        x1.40962.init.nc|FILE:*|init.out|log.*) ;;
        *) cp -P "$x" . ;;
    esac
done
ln -sf "$g/FILE:${DATE}_00" .
sed -i "s/config_start_time = .*/config_start_time = '$t0'/" namelist.init_atmosphere namelist.atmosphere
"$ROOT"/init_atmosphere_model > init.out 2>&1
tail -3 log.init_atmosphere.0000.out
ls -l x1.40962.init.nc
