#!/bin/bash
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:15:00
#SBATCH -J y2stsize
#SBATCH -o %x.log
# Size distributions at measurement stations from the 36 snapshots of 2022 (y2_station_size.py).
export ROOT=${ROOT:?set ROOT}
module load python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NPROC=96
cd $ROOT
python y2_station_size.py runs y2 case_oct21/x1.40962.init.nc y2_station_size.npz
date
