#!/bin/bash
#SBATCH -C cpu -q regular -N 1 -t 00:45:00 -J oxbuild -o %x.log
# Full-year oxidant file from the EAC4 downloads (get_eac4_year.sbatch): monthly O3 of 2022 with
# the mean of the H2O2 analyses of each month (a missing month takes the nearest, with a warning)
# -> ox/ox_eac4h_2022_12mo_x1.40962.nc for PMC_OX_FILE (settings_production.txt).
set -eu
R=${ROOT:?set ROOT}
module load python >/dev/null 2>&1
cd $R/obs/cams
timeout 1500 python $R/merge_eac4_h2o2.py eac4_ox_2022_01_12.nc 'eac4_h2o2_{mm}.nc' eac4_oxh_2022_01_12.nc
timeout 1500 python $R/make_ox.py eac4_oxh_2022_01_12.nc $R/case_oct21/x1.40962.init.nc $R/ox/ox_eac4h_2022_12mo_x1.40962.nc
echo BUILD DONE
