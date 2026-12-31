#!/bin/bash
#SBATCH -C cpu -q debug -N 1 -t 00:30:00 -J emis12 -o %x.log
# All twelve months of fires and DMS for inputs/make_emis2.py; writes a new file next to the old one.
R=${ROOT:?set ROOT}
module load python
cd $R/emis2
EMIS_MONTHS="01 02 03 04 05 06 07 08 09 10 11 12" timeout 1700 python make_emis2.py raw $R/emis/edgar \
    $R/case_oct21/x1.40962.static.nc emis2_2022_12mo_x1.40962.nc
echo exit $?
