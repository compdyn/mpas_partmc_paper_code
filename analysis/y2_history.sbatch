#!/bin/bash
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH -J y2hist
# Source, column and time of emission of the particles in the 36 snapshots of 2022 (y2_history.py).
export ROOT=${ROOT:?set ROOT}
module load python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NPROC=96
cd $ROOT
M=$ROOT/case_oct21/x1.40962.init.nc; O=runs/y2_ana
python y2_history.py all $O/y2_history.npz $M $(for i in $(seq 10 45); do echo runs/y2_$i/pmc_out; done)
date
