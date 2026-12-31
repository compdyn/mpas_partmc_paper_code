#!/bin/bash
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -t 01:00:00
#SBATCH -J nudge
# Wind-nudging files (make_nudge.sh) on one node, NP analysis times at once:
#   sbatch --export=ALL,START=2022-05-01,END=2022-05-04,TAG=may22 make_nudge.sbatch
set -euo pipefail
module load python > /dev/null 2>&1
module load cray-hdf5-parallel cray-netcdf-hdf5parallel cray-parallel-netcdf
cd $ROOT
bash make_nudge.sh
