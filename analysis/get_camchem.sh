#!/bin/bash
#SBATCH -q xfer -t 04:00:00 -J camchem -o %x.log
# Monthly means of the CESM2.2 CAM-chem specified-dynamics run (MAM4-VBS, nudged to MERRA-2,
# QFED fires, CAMS v5.1 anthropogenic; NCAR GDEX d313008, doi:10.5065/XS0R-QE86, CC BY 4.0)
# for September 2021 to December 2022, subset in time through the THREDDS NetCDF subset service
# (no login), into $ROOT/camchem. For the comparison with the year-long simulation: burdens,
# AOD, sources and sinks of sulfate and BC, aerosol mass and number by mode, CCN, SO2 and DMS.
set -u
OUT=${OUT:-${ROOT}/camchem}
mkdir -p $OUT
B=https://tds.gdex.ucar.edu/thredds/ncss/grid/files/d313008/tseries
P=FCnudged_f09.mam.mar27.2000_2021.001.cam.h0
V="BURDENSO4dn BURDENBCdn BURDENPOMdn BURDENSOAdn BURDENSEASALTdn BURDENDUSTdn AODVIS CCN3 PS Z3 T
so4_a1 so4_a2 so4_a3 bc_a1 bc_a4 pom_a1 pom_a4 ncl_a1 ncl_a2 ncl_a3 dst_a1 dst_a2 dst_a3
soa1_a1 soa2_a1 soa3_a1 soa4_a1 soa5_a1 soa1_a2 soa2_a2 soa3_a2 soa4_a2 soa5_a2
num_a1 num_a2 num_a3 num_a4 SO2 DMS H2SO4
SFSO2 SFso4_a1 SFso4_a2 SFbc_a4 bc_a4_CLXF pom_a4_CLXF so4_a1_CLXF so4_a2_CLXF num_a1_CLXF num_a2_CLXF
DF_SO2 WD_SO2 DF_H2SO4 WD_H2SO4
so4_a1DDF so4_a2DDF so4_a3DDF so4_c1DDF so4_c2DDF so4_c3DDF so4_a1SFWET so4_a2SFWET so4_a3SFWET so4_c1SFWET so4_c2SFWET so4_c3SFWET
bc_a1DDF bc_a4DDF bc_c1DDF bc_c4DDF bc_a1SFWET bc_a4SFWET bc_c1SFWET bc_c4SFWET
so4_c1AQSO4 so4_c2AQSO4 so4_c3AQSO4 so4_c1AQH2SO4 so4_c2AQH2SO4 so4_c3AQH2SO4 TMso4_a1 TMso4_a2 TMso4_a3
so4_a1_sfgaex1 so4_a2_sfgaex1 so4_a3_sfgaex1 so4_a2_sfnnuc1 num_a2_sfnnuc1"
for v in $V; do
    f=$OUT/$v.2021-09_2022-12.nc
    [ -s $f ] && continue
    for try in 1 2 3; do
        curl -sSf --max-time 1800 -o $f.part "$B/$P.$v.200101-202212.nc?var=$v&time_start=2021-09-15T00:00:00Z&time_end=2023-01-02T00:00:00Z&accept=netcdf3" \
            && mv $f.part $f && break
        sleep 30
    done
    [ -s $f ] || echo "FAILED $v"
done
ls $OUT/*.nc | wc -l
du -sh $OUT
echo ALL DONE
