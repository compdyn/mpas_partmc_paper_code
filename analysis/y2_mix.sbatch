#!/bin/bash
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH -J y2mix
# Preview data for Section 5: y2_mix.py on the 36 snapshots of 2022 and on the 1000-per-cell tests.
export ROOT=${ROOT:?set ROOT}
module load python
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NPROC=96
cd $ROOT
eval $(grep -h '^ *MESH=' y2_ana.sbatch)
O=runs/y2_ana; S="python y2_mix.py"
$S places $O/y2_places.npz $MESH 55 runs/y2_28/pmc_out
$S ccn $O/y2_mix.npz $MESH 10 $(for i in $(seq 10 45); do echo runs/y2_$i/pmc_out; done)
for r in rt1000c gt1000w; do for k in 0 200 50 20; do
   EVERY=4 KEEP=$k $S ccn $O/mixtest_${r}_$k.npz $MESH 10 runs/$r/pmc_out
done; done
date
