#!/bin/bash
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -t 02:30:00
#SBATCH -J dre_year
# Direct radiative effect (analysis/dre) of the last snapshot of every segment of a chain,
# one after another on one node (about 2.4 min each). The host file is the segment's own restart
# file, 12 minutes after the snapshot; the day of year is that of the snapshot.
# BUILD: directory of the dre program (default dre/build)
#   sbatch -o $HOME/dre_year.log dre_year.sbatch [PREFIX] [OUTDIR] [FIRST] [LAST]
export ROOT=${ROOT:?set ROOT}
P=${1:-y2}; OUT=${2:-$ROOT/dre/year}; FIRST=${3:-1}; LAST=${4:-45}
module load cray-hdf5 cray-netcdf python
export PHYS=$ROOT/MPAS-Model/src/core_atmosphere/physics OMP_NUM_THREADS=128 OMP_PROC_BIND=spread OMP_STACKSIZE=64m
cd $ROOT
mkdir -p $OUT
for n in $(seq -f %02g $FIRST $LAST); do
    R=runs/${P}_$n
    step=$(ls $R/pmc_out | sed -n 's/particles_s\([0-9]*\)_r.*/\1/p' | sort -u | tail -1)
    host=$(find $R -maxdepth 1 -type f -name 'restart.*.nc' | sort | tail -1)
    d=$(basename $host | sed 's/restart\.\([0-9-]*\)_.*/\1/')
    doy=$(date -u -d "$d - 1 day" +%j | sed 's/^0*//')
    echo "== ${P}_$n step $step host $(basename $host) day $doy  $(date)"
    if [ -s $OUT/${P}_$n.txt ] && [ -s $OUT/${P}_$n.sum ]; then echo "done before, skipped"; continue; fi
    dre/run_dre.sh ${BUILD:-dre/build} $host 1 $doy $R/aero_data.dat $OUT/${P}_$n.txt $R/pmc_out/particles_s${step}_r*.nc \
        > $OUT/${P}_$n.sum 2>&1 || echo "FAILED ${P}_$n"
    tail -9 $OUT/${P}_$n.sum
done
echo "== end $(date)"
