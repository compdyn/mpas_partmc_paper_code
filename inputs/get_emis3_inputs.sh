#!/bin/bash
#SBATCH -q xfer -t 06:00:00 -J get3 -o %x.log
# Download the inputs of inputs/make_emis3.py into $ROOT/emis2/raw (Perlmutter, xfer queue):
#   EDGAR v8.1 monthly 2022 fluxes of the 8 aggregated sectors (members of the large monthly
#     archives, fetched with edgar_monthly.py), BC OC SO2 NOx NH3 CO NMVOC        -> raw/edgar_m
#   EDGAR v8.1 annual 2022 transport sectors (TRO, TNR_Other, TNR_Ship, TNR_Aviation_LTO/CDS/CRS)
#     for SO2 NOx NH3 CO NMVOC (BC and OC are already in raw/edgar)                -> raw/edgar
#   QFED v2.6r1 daily biomass burning, 2021-10-01 to 2021-12-31 (2022 is there)  -> raw/qfed
#   HEMCO offline soil NOx (BDSNP, Hudman et al. 2012), hourly, every day of 2022 -> raw/soilnox
# The volcanic SO2 files (MSAQSO2L4, MSVOLSO2L4; Earthdata login) are copied in by hand -> raw/volc
# Existing files are kept, so the script can be rerun after a failure.
set -u
ROOT=${ROOT:?set ROOT}
RAW=$ROOT/emis2/raw
mkdir -p $RAW/edgar_m $RAW/edgar $RAW/qfed $RAW/soilnox
module load python >/dev/null 2>&1

get() {  # url file
    [ -s "$2" ] && return 0
    for try in 1 2 3; do
        curl -sfL --retry 2 --connect-timeout 30 --speed-limit 1000 --speed-time 60 --max-time 900 -o "$2.part" "$1" && mv "$2.part" "$2" && return 0
        sleep 20
    done
    rm -f "$2.part"; echo "FAILED $1"; return 1
}
export -f get

E=https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/EDGAR/datasets/v81_FT2022_AP_new
for poll in BC OC SO2 NOx NH3 CO NMVOC; do
    for sec in POWER_INDUSTRY IND_COMBUSTION IND_PROCESSES FUEL_EXPLOITATION BUILDINGS TRANSPORT AGRICULTURE WASTE; do
        f=$RAW/edgar_m/v8.1_FT2022_AP_${poll}_2022_bkl_${sec}_flx.nc
        [ -s $f ] && continue
        timeout 3000 python $ROOT/emis2/edgar_monthly.py get $E/monthly/$poll/bkl_$sec/bkl_${sec}_flx_nc.zip \
            _${poll}_2022_ $RAW/edgar_m > /dev/null || echo "FAILED monthly $poll $sec (EDGAR may have no such sector)"
    done
done
echo "EDGAR monthly done: $(ls $RAW/edgar_m/*.nc | wc -l) files"

for poll in SO2 NOx NH3 CO NMVOC; do
    for sec in TRO TNR_Other TNR_Ship TNR_Aviation_LTO TNR_Aviation_CDS TNR_Aviation_CRS; do
        f=v8.1_FT2022_AP_${poll}_2022_${sec}_flx_nc.zip
        [ -s $RAW/edgar/${f%_nc.zip}.nc ] && continue
        get $E/$poll/$sec/flx_nc/$f $RAW/edgar/$f && (cd $RAW/edgar && unzip -qo $f '*.nc')
    done
done
echo "EDGAR annual transport done"

Q=https://portal.nccs.nasa.gov/datashare/iesa/aerosol/emissions/QFED/v2.6r1/0.1/QFED/Y2021
for m in 10 11 12; do
    nd=$(date -d "2021-$m-01 +1 month -1 day" +%d)
    for d in $(seq -w 1 $nd); do
        for s in bc oc so2 co nh3 no; do
            echo "$Q/M$m/qfed2.emis_$s.061.2021$m$d.nc4 $RAW/qfed/qfed2.emis_$s.061.2021$m$d.nc4"
        done
    done
done | xargs -P 8 -L 1 bash -c 'get $0 $1'
echo "QFED done: $(ls $RAW/qfed/*.nc4 | wc -l) files"

S=http://geoschemdata.wustl.edu/ExtData/HEMCO/OFFLINE_SOILNOX/v2021-12/0.5x0.625/2022
d=2022-01-01
while [ "$d" != 2023-01-01 ]; do
    ymd=${d//-/}
    echo "$S/${ymd:4:2}/soilnox_05.$ymd.nc $RAW/soilnox/soilnox_05.$ymd.nc"
    d=$(date -d "$d + 1 day" +%F)
done | xargs -P 8 -L 1 bash -c 'get $0 $1'
echo "soil NOx done: $(ls $RAW/soilnox/*.nc | wc -l) files"
echo ALL DONE
