#!/bin/bash
# Download the inputs of inputs/make_emis2.py into $ROOT/emis2/raw (run on Perlmutter):
#   EDGAR v8.1 (FT2022) BC and OC sector fluxes for 2022 (CC BY 4.0)
#   QFED v2.6r1 daily 0.1-degree biomass burning, 2022 (NASA GMAO, public; MONTHS to choose)
#   MODIS 20-category land use, 30 arc-second, from the WRF/MPAS WPS_GEOG data (for land-use fractions)
#   DMS-Rev3 seawater DMS climatology (Hulswar et al. 2022, ESSD 14:2963; Mendeley Data 10.17632/hyn62spny2)
# Existing files are kept, so the script can be rerun after a failure.
set -u
RAW=${RAW:-$ROOT/emis2/raw}
mkdir -p $RAW/edgar $RAW/qfed $RAW/dms $RAW/landuse

get() {  # url file
    [ -s "$2" ] && return 0
    for try in 1 2 3; do
        curl -sfL --retry 2 --connect-timeout 30 --speed-limit 1000 --speed-time 60 --max-time 600 -o "$2.part" "$1" && mv "$2.part" "$2" && return 0
        sleep 20
    done
    rm -f "$2.part"; echo "FAILED $1"; return 1
}

E=https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/EDGAR/datasets/v81_FT2022_AP_new
for poll in BC OC; do
    # sectors with emissions of this pollutant are the subdirectories (OC has fewer than BC)
    for sec in $(curl -s --max-time 60 $E/$poll/ | grep -o 'href="[A-Z][A-Za-z_]*/"' | cut -d'"' -f2 | tr -d /); do
        [ $sec = TOTALS ] && continue
        f=v8.1_FT2022_AP_${poll}_2022_${sec}_flx_nc.zip
        if ! curl -s --max-time 60 $E/$poll/$sec/flx_nc/ | grep -q $f; then
            echo "no 2022 file for $poll $sec"; continue
        fi
        get $E/$poll/$sec/flx_nc/$f $RAW/edgar/$f && (cd $RAW/edgar && unzip -qo $f '*.nc')
    done
done
echo "EDGAR done: $(ls $RAW/edgar/*.nc | wc -l) nc files"

Q=https://portal.nccs.nasa.gov/datashare/iesa/aerosol/emissions/QFED/v2.6r1/0.1/QFED/Y2022
# MONTHS: months of 2022 to get (default all twelve; the first runs used 02 03)
for m in ${MONTHS:-01 02 03 04 05 06 07 08 09 10 11 12}; do
    nd=$(date -d "2022-$m-01 +1 month -1 day" +%d)
    for d in $(seq -w 1 $nd); do
        for s in bc oc so2 co nh3 no; do
            f=qfed2.emis_$s.061.2022$m$d.nc4
            get $Q/M$m/$f $RAW/qfed/$f
        done
    done
done
echo "QFED done: $(ls $RAW/qfed/*.nc4 | wc -l) files"

get https://data.mendeley.com/public-files/datasets/hyn62spny2/files/44f719cc-682a-48a1-abec-df11f504ccc6/file_downloaded \
    $RAW/dms/DMS_REV3.nc
echo "DMS done: $(ls -l $RAW/dms)"
f=modis_landuse_20class_30s_with_lakes.tar.bz2
if get https://www2.mmm.ucar.edu/wrf/src/wps_files/$f $RAW/landuse/$f; then
    [ -d $RAW/landuse/modis_landuse_20class_30s_with_lakes ] || (cd $RAW/landuse && tar xjf $f)
fi
echo "land use done: $(ls $RAW/landuse/*/ | wc -l) files"
echo ALL DONE
