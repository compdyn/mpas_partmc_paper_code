#!/bin/bash
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -t 00:40:00
#SBATCH -J dre
# Direct radiative effect of one snapshot (analysis/dre).
# sbatch dre_snapshot.sbatch RUN STEP HOST_RESTART DAY_OF_YEAR OUT
export ROOT=${ROOT:?set ROOT}
module load cray-hdf5 cray-netcdf
export PHYS=$ROOT/MPAS-Model/src/core_atmosphere/physics OMP_NUM_THREADS=128 OMP_PROC_BIND=spread OMP_STACKSIZE=64m
cd $ROOT
R=runs/$1
time dre/run_dre.sh dre/build $3 1 $4 $R/aero_data.dat $5 $R/pmc_out/particles_s$(printf %08d $2)_r*.nc
