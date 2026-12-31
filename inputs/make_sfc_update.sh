#!/bin/bash
# Daily SST and sea-ice update file for MPAS (config_sst_update) from the GFS 1-degree analyses
# (00Z, the same source as the initial files of make_case.sh).
#
#   START=2022-05-01 END=2022-05-05 TAG=may22 bash make_sfc_update.sh > make_sfc_may22.out 2>&1
#
# For each day fetches only the surface temperature, sea ice and land-sea mask records of
# gfs.YYYYMMDD/00/atmos/gfs.t00z.pgrb2.1p00.f000 (byte ranges from the .idx file, about 0.5 MB
# a day), converts them with WPS ungrib (Vtable.GFS: SKINTEMP, SEAICE, LANDSEA; prefix SST) in
# $ROOT/real/sfc_$TAG, and runs init_atmosphere_model with config_init_case = 8 on case_oct21's
# static file. Result: $ROOT/sfc/x1.40962.sfc_update_$TAG.nc (sst and xice, one record a day).
# MPAS uses SKINTEMP as SST over water and sets xice = 1 where SST < 271 K (mpas_init_atm_surface.F).
# run_120km.sbatch takes it with SFC_UPDATE=x1.40962.sfc_update_$TAG.nc.
set -euo pipefail
ROOT=${ROOT:?set ROOT}
START=${START:?set START=YYYY-MM-DD}
END=${END:?set END=YYYY-MM-DD}
TAG=${TAG:?set TAG}
MESH=x1.40962

g=$ROOT/real/sfc_$TAG
mkdir -p "$g" "$ROOT/sfc"
cd "$g"
rm -f GRIBFILE.* SST:*
d=$START
n=0
suffixes=()
for a in {A..Z}; do for b in {A..Z}; do for c in {A..Z}; do suffixes+=("$a$b$c"); done; done; done
while [ "$(date -d "$d" +%s)" -le "$(date -d "$END" +%s)" ]; do
    ymd=${d//-/}
    f=gfs_sfc.$ymd.grb2
    if [ ! -s "$f" ]; then
        url=https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.$ymd/00/atmos/gfs.t00z.pgrb2.1p00.f000
        curl -sSf --retry 3 -o idx.tmp "$url.idx"
        # records: N:offset:date:VAR:LEVEL:...; the range of record N ends before record N+1
        awk -F: '{off[NR]=$2; key[NR]=$4":"$5} END {for (i=1;i<=NR;i++) if (key[i]=="TMP:surface" || key[i]=="ICEC:surface" || key[i]=="LAND:surface" || key[i]=="LANDN:surface") print off[i]"-"(i<NR ? off[i+1]-1 : "")}' idx.tmp > ranges.tmp
        [ "$(wc -l < ranges.tmp)" -ge 3 ] || { echo "missing records for $d"; cat ranges.tmp; exit 1; }
        : > "$f.part"
        while read -r r; do curl -sSf --retry 3 -r "$r" "$url" >> "$f.part"; done < ranges.tmp
        mv "$f.part" "$f"
    fi
    ln -sf "$f" "GRIBFILE.${suffixes[$n]}"
    n=$((n + 1))
    d=$(date -d "$d + 1 day" +%F)
done
echo "$n days of GFS surface records, $(du -ch gfs_sfc.*.grb2 | tail -1 | cut -f1)"
ln -sf ../WPS/ungrib/Variable_Tables/Vtable.GFS Vtable
cat > namelist.wps <<EOF
&share
 wrf_core = 'ARW',
 max_dom = 1,
 start_date = '${START}_00:00:00',
 end_date   = '${END}_00:00:00',
 interval_seconds = 86400
/
&ungrib
 out_format = 'WPS',
 prefix = 'SST',
/
EOF
../WPS/ungrib.exe > ungrib.out 2>&1
tail -2 ungrib.out
ls SST:* | wc -l

# init_atmosphere, case 8 (surface update), in a scratch directory next to the SST files
w=$g/init
rm -rf "$w"
mkdir -p "$w"
cd "$w"
cp "$ROOT/case_oct21/namelist.init_atmosphere" "$ROOT/case_oct21/streams.init_atmosphere" .
ln -s "$ROOT/case_oct21/$MESH.static.nc" .
ln -s "$g"/SST:* .
sed -i "s/config_init_case = .*/config_init_case = 8/; \
        s/config_start_time = .*/config_start_time = '${START}_00:00:00'/; \
        s/config_stop_time = .*/config_stop_time = '${END}_00:00:00'/; \
        s/config_sfc_prefix = .*/config_sfc_prefix = 'SST'/; \
        s/config_fg_interval = .*/config_fg_interval = 86400/" namelist.init_atmosphere
"$ROOT"/init_atmosphere_model > init.out 2>&1
tail -3 log.init_atmosphere.0000.out
out=$ROOT/sfc/$MESH.sfc_update_$TAG.nc
mv "$MESH.sfc_update.nc" "$out"
ls -l "$out"
