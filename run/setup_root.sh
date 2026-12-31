#!/bin/bash
# Fill the run directory that the scripts in run/, inputs/ and analysis/ use.
#
#   ROOT=/path/to/run_dir bash run/setup_root.sh BUILD_DIR
#
# BUILD_DIR is the work directory of model/build.sh. Afterwards add the input files (README.md).
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
b=$(cd "${1:?give the build directory}" && pwd)
ROOT=${ROOT:?set ROOT}
mkdir -p "$ROOT"/{runs,case120,case_oct21,mesh2,emis2,ox,sfc,dre}
cp "$b"/{atmosphere_model,init_atmosphere_model} "$ROOT/"
[ -e "$ROOT/MPAS-Model" ] || ln -s "$b/MPAS-Model" "$ROOT/MPAS-Model"
cp "$here"/run/*.{sh,sbatch,py,txt} "$here"/inputs/*.{sh,sbatch,py} "$here"/analysis/*.{sh,sbatch,py} "$ROOT/"
cp "$here"/inputs/* "$ROOT/emis2/"
cp "$here"/analysis/dre/* "$ROOT/dre/"
cp "$here"/run/case/*.dat "$ROOT/case120/"
cp "$here"/run/case/{namelist,streams,stream_list}.* "$ROOT/case_oct21/"
cp "$here"/run/case/x1.40962.graph.info.part.512 "$ROOT/mesh2/"
for f in "$b"/MPAS-Model/src/core_atmosphere/physics/physics_wrf/files/*; do ln -sf "$f" "$ROOT/case_oct21/"; done
for f in "$b"/MPAS-Model/*.DBL; do [ -e "$f" ] && ln -sf "$f" "$ROOT/case_oct21/"; done
echo "$ROOT is ready for the input files"
