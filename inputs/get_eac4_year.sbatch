#!/bin/bash
#SBATCH -q xfer -t 08:00:00 -J eac4 -o %x.log
# EAC4 oxidants for all of 2022 into $ROOT/obs/cams (get_eac4_year.py); then build the oxidant
# file on the mesh: ox/ox_eac4h_2022_12mo_x1.40962.nc (make_ox.py after merge_eac4_h2o2.py).
set -u
ROOT=${ROOT:?set ROOT}
cd $ROOT/obs/cams
module load python >/dev/null 2>&1
timeout 7000 python $ROOT/get_eac4_year.py ox || echo "FAILED ox"
for m in 01 06 07 08 09 10 11 12; do
    timeout 5000 python $ROOT/get_eac4_year.py h2o2 $m || echo "FAILED h2o2 $m"
done
ls -la eac4_ox_2022_01_12.nc eac4_h2o2_*.nc
echo DOWNLOADS DONE
