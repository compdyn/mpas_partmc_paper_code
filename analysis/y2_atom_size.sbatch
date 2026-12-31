#!/bin/bash
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH -J y2atomsz
#SBATCH -o %x.log
# Size distributions and CCN along the ATom flights from the snapshots of 2022 (y2_atom_size.py).
export ROOT=${ROOT:?set ROOT}
module load python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NPROC=96
cd $ROOT
python y2_atom_size.py runs y2 case_oct21/x1.40962.init.nc atom_size.npz y2_atom_size.npz
date
