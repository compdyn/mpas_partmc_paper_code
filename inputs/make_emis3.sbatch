#!/bin/bash
#SBATCH -C cpu -q regular -N 1 -t 01:00:00 -J emis3 -o %x.log
# inputs/make_emis3.py on the inputs of get_emis3_inputs.sh: emis3_2022_x1.40962.nc, a copy of
# the twelve-month emis2 file with emissions by month and group, daily fires (Oct 2021 - Dec 2022),
# soil NO and volcanic point sources.
R=${ROOT:?set ROOT}
module load python
cd $R/emis2
timeout 3500 python make_emis3.py raw $R/case_oct21/x1.40962.static.nc emis2_2022_12mo_x1.40962.nc \
    so2_additions_2022.csv emis3_2022_x1.40962.nc
echo exit $?
