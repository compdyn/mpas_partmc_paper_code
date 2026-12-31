#!/bin/bash
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -t 00:40:00
#SBATCH -J dresub
# Effect of the number of particles on the mixing effect: random subsets of the particles of each
# box of a snapshot. The files are small, so many processes run side by side, each with
# one thread and its share of every 4th file; their box totals are added.
# BUILD: directory of the dre program (default dre/build)
# sbatch dre_subsets.sbatch HOST_FILE RUN:STEP [RUN:STEP ...]
export ROOT=${ROOT:?set ROOT}
module load cray-hdf5 cray-netcdf
export PHYS=$ROOT/MPAS-Model/src/core_atmosphere/physics OMP_NUM_THREADS=1 OMP_STACKSIZE=64m
cd $ROOT
host=$1; shift
NP=128
for rs in "$@"; do
   run=${rs%%:*}; step=$(printf %08d ${rs##*:}); R=runs/$run
   for n in 100000 500 200 100 50 20 10; do
      t=$(mktemp -d)
      ls $R/pmc_out/particles_s${step}_r*.nc | awk -v d=$t -v np=$NP 'NR%4==1 {print > (d "/f" (int(NR/4)%np))}'
      for f in $t/f*; do
         DRE_SUBSAMPLE=$n ${BUILD:-dre/build}/dre $host 1 60 $R/aero_data.dat $PHYS/physics_wrf/files \
            $f.txt $(cat $f) > $f.out 2> $f.err &
      done
      wait
      cat $t/*.out | awk -v r=$run -v n=$n '
         /box totals/ {m++; for(i=1;i<=4;i++) e[i]+=$(NF-4+i)}
         /^  absorption/ {for(i=1;i<=4;i++) a[i]+=$(1+i)}
         END {printf "%s keep %d parts %d ext %.4e unif %+.2f%% unif2 %+.2f%% unif3 %+.2f%% abs %.4e unif %+.2f%% unif2 %+.2f%% unif3 %+.2f%%\n", r, n, m,
            e[1], 100*(e[2]/e[1]-1), 100*(e[3]/e[1]-1), 100*(e[4]/e[1]-1), a[1], 100*(a[2]/a[1]-1), 100*(a[3]/a[1]-1), 100*(a[4]/a[1]-1)}'
      rm -r $t
   done
done
date
