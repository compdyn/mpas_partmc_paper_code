#!/bin/bash
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -t 01:00:00
# Analysis of the year run for the paper: sbatch -J y2zon --export=ALL,WHAT=zonal y2_ana.sbatch
#                                         sbatch -J y2snap --export=ALL,WHAT=snap y2_ana.sbatch
export ROOT=${ROOT:?set ROOT}
cd $ROOT
module load python > /dev/null 2>&1
mkdir -p runs/y2_ana
MESH=$ROOT/case_oct21/x1.40962.init.nc
if [ "$WHAT" = zonal ]; then
  NPROC=48 python y2_zonal.py runs y2 $MESH runs/y2_ana/y2_zonal.npz
else
  NPROC=96 python y2_snap.py runs y2 $MESH runs/y2_ana/y2_snap.npz
fi
