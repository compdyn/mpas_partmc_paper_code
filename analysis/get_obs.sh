#!/bin/bash
#SBATCH -q xfer -t 02:00:00 -J obs -o %x.log
# Observations for the year-long simulation, October 2021 to December 2022, into $ROOT/obs:
#   AERONET version 3 level 2.0 daily-mean AOD of all sites (web service, no login), by month,
#   and the site list with coordinates.
set -u
OUT=${OUT:-${ROOT}/obs}
mkdir -p $OUT/aeronet
cd $OUT/aeronet
rm -f test.txt
curl -sSf --max-time 120 -o aeronet_locations_v3.txt https://aeronet.gsfc.nasa.gov/aeronet_locations_v3.txt
for ym in 2021-10 2021-11 2021-12 2022-01 2022-02 2022-03 2022-04 2022-05 2022-06 2022-07 2022-08 2022-09 2022-10 2022-11 2022-12; do
    y=${ym%-*}; m=$((10#${ym#*-})); nd=$(date -d "$ym-01 +1 month -1 day" +%d)
    f=aod20_daily_$ym.csv
    [ -s $f ] && continue
    curl -sSf --max-time 900 -o $f.part "https://aeronet.gsfc.nasa.gov/cgi-bin/print_web_data_v3?year=$y&month=$m&day=1&year2=$y&month2=$m&day2=$nd&AOD20=1&AVG=20&if_no_html=1" \
        && mv $f.part $f || echo "FAILED $ym"
done
ls -l
echo ALL DONE
