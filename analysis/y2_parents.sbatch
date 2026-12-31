#!/bin/bash
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:20:00
#SBATCH -J y2par
# Source and time of emission of all parents of the particles, three snapshots of December 2022 (y2_parents.py).
export ROOT=${ROOT:?set ROOT}
module load python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NPROC=64 NRANK=512
cd $ROOT
python y2_parents.py runs/y2_ana/y2_parents.npz case_oct21/x1.40962.init.nc runs/y2_43:1200 runs/y2_44:1200 runs/y2_45:1320
date
