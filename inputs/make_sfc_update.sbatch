#!/bin/bash
#SBATCH -C cpu -q regular -N 1 -t 02:00:00 -J sfc -o %x.log
# Daily SST and sea-ice update file (make_sfc_update.sh) in a job, for long periods:
#   sbatch --export=ALL,START=2021-10-01,END=2023-01-01,TAG=y22 make_sfc_update.sbatch
set -euo pipefail
module load cray-hdf5-parallel cray-netcdf-hdf5parallel cray-parallel-netcdf
cd $ROOT
bash make_sfc_update.sh
