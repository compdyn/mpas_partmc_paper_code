#!/bin/bash
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -t 01:00:00
#SBATCH -J y2eval
# Fields for the comparison with observations: sbatch -o $HOME/y2eval.log y2_eval.sbatch
export ROOT=${ROOT:?set ROOT}
cd $ROOT
module load python > /dev/null 2>&1
mkdir -p runs/y2_ana
NPROC=48 python y2_eval_extract.py runs y2 $ROOT/case_oct21/x1.40962.init.nc dre/year runs/y2_ana/y2_eval.npz
echo "== end $(date)"
