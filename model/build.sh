#!/bin/bash
# Build MOSAIC, PartMC and MPAS-Atmosphere with PartMC.
#
#   bash model/build.sh WORK_DIR
#
# Copies the sources to WORK_DIR and leaves atmosphere_model and init_atmosphere_model there. The paper's simulation
# was built with GNU Fortran on a Cray system, for which the defaults below are set (first load the modules
# cray-hdf5-parallel, cray-netcdf-hdf5parallel, cray-parallel-netcdf and cmake). Elsewhere, set:
#   FC, CC           the MPI compiler wrappers (default ftn, cc)
#   NETCDF_DIR, PNETCDF_DIR   the netCDF (C and Fortran) and PnetCDF installations
#   MPAS_TARGET      the target of the MPAS Makefile (default gnu-nersc; "gfortran" for mpif90 and mpicc)
#   NETCDF_LIB_SUFFIX  so (default), dylib or a
# MPAS downloads two sets of physics schemes (NCAR/MMM-physics and NOAA-GSL/UGWP, at the tags in
# MPAS-Model/src/core_atmosphere/Externals.cfg) and the tables of the physics (MPAS-Dev/MPAS-Data) from GitHub.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${1:?give the work directory}
mkdir -p "$work"; work=$(cd "$work" && pwd)
FC=${FC:-ftn}; CC=${CC:-cc}; x=${NETCDF_LIB_SUFFIX:-so}
for d in MOSAIC PartMC MPAS-Model; do [ -d "$work/$d" ] || cp -R "$here/$d" "$work/"; done

cd "$work/MOSAIC/MOSAIC_v2"
make -f Makefile.lib FC="$FC" > "$work/build_mosaic.log" 2>&1
export MOSAIC_HOME=$PWD

mkdir -p "$work/partmc-build"; cd "$work/partmc-build"
cmake -S ../PartMC -B . -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_Fortran_COMPILER="$FC" -DCMAKE_C_COMPILER="$CC" \
    -DCMAKE_BUILD_TYPE=Release -DENABLE_MPI=ON -DENABLE_MOSAIC=ON \
    -DNETCDF_INCLUDE_DIR="$NETCDF_DIR/include" \
    -DNETCDF_C_LIB="$NETCDF_DIR/lib/libnetcdf.$x" \
    -DNETCDF_FORTRAN_LIB="$NETCDF_DIR/lib/libnetcdff.$x" > "$work/build_partmc.log" 2>&1
make partmclib >> "$work/build_partmc.log" 2>&1     # not in parallel: the modules depend on each other

cd "$work/MPAS-Model/src/core_atmosphere/physics"
../tools/manage_externals/checkout_externals --externals ../Externals.cfg > "$work/build_mpas.log" 2>&1
(cd physics_mmm && git checkout -q -- cu_ntiedtke.F90 && git apply ../partmc_mmm_physics.patch)
cd "$work/MPAS-Model"
export NETCDF=$NETCDF_DIR PNETCDF=$PNETCDF_DIR PARTMC=$work/partmc-build MOSAIC=$MOSAIC_HOME MOSAIC_V2=1
t=${MPAS_TARGET:-gnu-nersc}
make -j 8 "$t" CORE=init_atmosphere PRECISION=double >> "$work/build_mpas.log" 2>&1
cp init_atmosphere_model "$work/"
make clean CORE=init_atmosphere >> "$work/build_mpas.log" 2>&1
make -j 8 "$t" CORE=atmosphere PRECISION=double >> "$work/build_mpas.log" 2>&1
cp atmosphere_model "$work/"
ls -l "$work"/*atmosphere_model
