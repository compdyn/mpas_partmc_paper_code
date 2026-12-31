#!/bin/bash
# Build dre and mie_test. Usage: build.sh [BUILD_DIR]. FC, NF_FLAGS and PHYS (the physics directory of MPAS) can be set.
set -e
here=$(cd "$(dirname "$0")" && pwd)
phys=${PHYS:-$here/../../model/MPAS-Model/src/core_atmosphere/physics}
out=${1:-$here/build}; mkdir -p "$out"; cd "$out"
FC=${FC:-gfortran}
[ -n "$NF_FLAGS" ] || NF_FLAGS=$(echo $(nf-config --fflags) $(nf-config --flibs) $(nc-config --libs))
# real-8 defaults, as in the double-precision build of MPAS
R8="-fdefault-real-8 -fdefault-double-8"
# the RRTMG tables are big-endian
OPT="-O3 -fconvert=big-endian -fopenmp -ffree-form -ffree-line-length-none -fallow-argument-mismatch"
# copy the sources: compiling them in place would pick up the .mod files of the MPAS build
cp "$here"/*.F90 "$phys"/mpas_atmphys_rrtmg_swinit.F "$phys"/physics_wrf/module_ra_rrtmg_{vinterp,lw,sw}.F .
$FC $OPT -c mpas_stubs.F90
for f in module_ra_rrtmg_vinterp module_ra_rrtmg_lw module_ra_rrtmg_sw mpas_atmphys_rrtmg_swinit; do
   $FC $OPT $R8 -c $f.F
done
$FC $OPT -c mie_coated.F90
$FC $OPT -frecursive dre.F90 mie_coated.o module_ra_rrtmg_*.o mpas_atmphys_rrtmg_swinit.o mpas_stubs.o $NF_FLAGS -o dre
$FC $OPT mie_test.F90 mie_coated.o -o mie_test
