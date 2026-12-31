#!/bin/bash
#SBATCH -J spheretest
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH -o %x.log
cd ${WORK:?set WORK}
module load python
export NUMBA_NUM_THREADS=128 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
M=$ROOT
run() { timeout 1500 srun -n1 -c256 --cpu-bind=none python sphere_test.py "$@"; }
run path x1.2562.grid.nc 2880 path_480.npz
run path x1.10242.grid.nc 1440 path_240.npz
run path $M/mesh/x1.40962.grid.nc 720 path_120.npz
run path $M/real60/x1.163842.static.nc 360 path_60.npz
run disks $M/mesh/x1.40962.grid.nc 720 disks_120.npz
run uniform $M/mesh/x1.40962.grid.nc 720 uniform_120.npz
echo DONE
