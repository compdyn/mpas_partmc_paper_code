#!/bin/bash
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:15:00
#SBATCH -J y2empty
#SBATCH -o %x.log
# Grid cells without computational particles in the 45 snapshots (y2_empty_cells.py).
export ROOT=${ROOT:?set ROOT}
module load python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NPROC=96
cd $ROOT
python y2_empty_cells.py runs y2 $(seq -w 1 45)
date
