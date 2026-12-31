#!/bin/bash
# MERRA-2 for the offline dust-emission test: monthly aer/adg Oct 2021 - Dec 2022, and
# 2-hourly U10M/V10M (40S-60N) every third day over the same period (OPeNDAP subset).
cd ${ROOT}/obs/merra2
mkdir -p u10
H="Authorization: Bearer $(cat $HOME/.earthdata_token)"
B=https://goldsmr4.gesdisc.eosdis.nasa.gov
get() {  # out url
  [ -s "$1" ] && return 0
  for v in 400 401; do
    u=${2//@V@/$v}
    timeout 900 curl -sSf -L -H "$H" -o "$1.part" "$u" 2>/dev/null && mv "$1.part" "$1" && return 0
  done
  rm -f "$1.part"; echo "FAIL $1"
}
for ym in 202110 202111 202112 202201 202202 202203 202204 202205 202206 202207 202208 202209 202210 202211 202212; do
  y=${ym:0:4}
  get MERRA2_400.tavgM_2d_aer_Nx.$ym.nc4 "$B/data/MERRA2_MONTHLY/M2TMNXAER.5.12.4/$y/MERRA2_@V@.tavgM_2d_aer_Nx.$ym.nc4"
  get MERRA2_400.tavgM_2d_adg_Nx.$ym.nc4 "$B/data/MERRA2_MONTHLY/M2TMNXADG.5.12.4/$y/MERRA2_@V@.tavgM_2d_adg_Nx.$ym.nc4"
done
echo MONTHLY_DONE
d=2021-10-01
while [[ "$d" < 2023-01-01 ]]; do
  ymd=${d//-/}; y=${ymd:0:4}; m=${ymd:4:2}
  CE="/U10M[0:2:23][100:300][0:575];/V10M[0:2:23][100:300][0:575];/lat[100:300];/lon[0:575];/time[0:2:23]"
  CE=$(echo "$CE" | sed -e "s/\[/%5B/g; s/\]/%5D/g; s/;/%3B/g; s:/:%2F:g")
  get u10/u10_$ymd.nc "https://opendap.earthdata.nasa.gov/collections/C1276812863-GES_DISC/granules/M2T1NXSLV.5.12.4:MERRA2_@V@.tavg1_2d_slv_Nx.$ymd.nc4.dap.nc4?dap4.ce=$CE"
  d=$(date -d "$d + 3 day" +%F)
done
ls u10 | wc -l
echo ALL_DONE
