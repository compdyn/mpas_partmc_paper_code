#!/bin/bash
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:20:00
#SBATCH -J y2col
# Column fields of four particle snapshots, for the gallery (y2_columns.py).
export ROOT=${ROOT:?set ROOT}
module load python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NPROC=96
cd $ROOT
for i in 19 27 28 29; do
  python y2_columns.py runs/y2_ana/y2_col_$i.npz $ROOT/case_oct21/x1.40962.init.nc runs/y2_$i/pmc_out
done
date
