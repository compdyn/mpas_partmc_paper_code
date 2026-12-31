#!/bin/bash
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -t 00:40:00
#SBATCH -J y2chi
# Mean of the daily mixing state indices: sbatch -o $HOME/y2chi.log y2_chi.sbatch
export ROOT=${ROOT:?set ROOT}
cd $ROOT
module load python > /dev/null 2>&1
NPROC=48 python y2_chi_daily.py runs y2 40962 runs/y2_ana/y2_chi_daily.npz
echo "== end $(date)"
