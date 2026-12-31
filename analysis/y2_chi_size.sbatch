#!/bin/bash
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:20:00
#SBATCH -J y2chi
# Mixing state index by particle size from the 36 snapshots of 2022 (y2_chi_size.py).
export ROOT=${ROOT:?set ROOT}
module load python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NPROC=96
cd $ROOT
python y2_chi_size.py runs/y2_ana/y2_chi_size.npz $ROOT/case_oct21/x1.40962.init.nc $(for i in $(seq 10 45); do echo runs/y2_$i/pmc_out; done)
date
