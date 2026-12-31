#!/bin/bash
# Run dre and its summary. Usage: run_dre.sh BUILD_DIR HOST.nc TIMEIDX DAY_OF_YEAR AERO_DATA OUT.txt PARTICLE_FILE...
set -e
here=$(cd "$(dirname "$0")" && pwd)
b=$1; host=$2; ti=$3; doy=$4; aero=$5; out=$6; shift 6
export OMP_STACKSIZE=${OMP_STACKSIZE:-64m}
ulimit -s 65520 2>/dev/null || true
"$b/dre" "$host" "$ti" "$doy" "$aero" "${PHYS:-$here/../../model/MPAS-Model/src/core_atmosphere/physics}/physics_wrf/files" "$out" "$@"
python3 -W ignore "$here/dre_summary.py" "$out" || true
