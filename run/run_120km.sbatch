#!/bin/bash
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --ntasks-per-node=128
#SBATCH -t 00:30:00
#SBATCH -J 120km
# 120 km baroclinic wave with particles, one node.
#
#   sbatch --export=ALL,NAME=lg,DURATION=10_00:00:00,PMC_TRANSPORT=lagrangian,PMC_LAGR_CONTROL=1 run_120km.sbatch
#
# Makes $ROOT/runs/$NAME from $ROOT/$CASE (case120: baroclinic wave, the default;
# case_oct21: from the GFS analysis, with physics) and runs there.
# Any PMC_* variable in the environment is passed to the model.
set -euo pipefail

module load cray-hdf5-parallel cray-netcdf-hdf5parallel cray-parallel-netcdf

ROOT=${ROOT:?set ROOT}
NAME=${NAME:?set NAME}
DURATION=${DURATION:-1_00:00:00}

run=$ROOT/runs/$NAME
rm -rf "$run"
mkdir -p "$run"
cd "$run"
mkdir -p box
CASE=${CASE:-case120}
cp "$ROOT/$CASE"/{namelist.atmosphere,streams.atmosphere,stream_list.atmosphere.*} .
cp "$ROOT"/case120/{aero_data.dat,gas_data.dat,gas_init.dat} .
for f in gas_emit.dat gas_emit_const.dat gas_drydep.dat gas_wet.dat gas_init_clean.dat; do [ -e "$ROOT/case120/$f" ] && cp "$ROOT/case120/$f" .; done
# MESH: mesh name (x1.40962 = 120 km, the default; x1.163842 = 60 km, case60)
MESH=${MESH:-x1.40962}
for f in "$ROOT/$CASE"/$MESH.init.nc "$ROOT/$CASE"/*.TBL "$ROOT/$CASE"/*DATA*; do
    [ -e "$f" ] && ln -s "$f" .
done
# MESHDIR: directory with the partition files
ln -s "$ROOT/${MESHDIR:-mesh}/$MESH.graph.info.part.$SLURM_NTASKS" .
# emission inventory on the mesh (inputs/make_emis.py), for PMC_EMIS_FILE=emis.nc
[ -e "$ROOT/emis/emis_edgar2022_x1.40962.nc" ] && ln -s "$ROOT/emis/emis_edgar2022_x1.40962.nc" emis.nc
# emissions by source (inputs/make_emis2.py), for PMC_EMIS_FILE=emis2.nc PMC_EMIS_SECTORS=1.
# EMIS2_FILE (in $ROOT/emis2) picks another version: emis2_2022_12mo_x1.40962.nc has fire SO2 etc.
# for all 12 months; the *_pts.nc files add Norilsk (inputs/add_point_sources.py)
E2="$ROOT/emis2/${EMIS2_FILE:-emis2_2022_x1.40962.nc}"
[ -e "$E2" ] && ln -s "$E2" emis2.nc
# SFC_UPDATE: daily SST and sea-ice file in $ROOT/sfc (make_sfc_update.sh); without it the SST
# and sea ice stay at the initial file's values
if [ -n "${SFC_UPDATE:-}" ]; then
    ln -s "$ROOT/sfc/$SFC_UPDATE" "$MESH.sfc_update.nc"
    sed -i '/name="surface"/,/>/ s/input_interval="[^"]*"/input_interval="86400"/' streams.atmosphere
    sed -i "s/config_sst_update = .*/config_sst_update = true/" namelist.atmosphere
fi
# NUDGE: directory in $ROOT with wind-nudging files (make_nudge.sh); adds the "nudging" input
# stream and sets MPAS_NUDGE=1 (relaxation time MPAS_NUDGE_TAU etc., dynamics/mpas_atm_nudging.F)
if [ -n "${NUDGE:-}" ]; then
    python3 - "$ROOT/$NUDGE" <<'PYEOF'
import sys
s = open("streams.atmosphere").read()
st = ('<stream name="nudging" type="input" filename_template="%s/nudge.$Y-$M-$D_$h.nc" '
      'filename_interval="input_interval" input_interval="6:00:00" precision="single" '
      '>\n  <var name="nudge_u_a"/>\n  <var name="nudge_u_b"/>\n</stream>\n' % sys.argv[1])
open("streams.atmosphere", "w").write(s.replace("</streams>", st + "</streams>"))
PYEOF
    export MPAS_NUDGE=1
fi
sed -i "s/config_run_duration = .*/config_run_duration = '$DURATION'/" namelist.atmosphere
# NML="name=value;name=value" replaces existing namelist settings
IFS=';' read -ra nml <<< "${NML:-}"
for kv in "${nml[@]}"; do
    sed -i "s/^\( *${kv%%=*} *=\).*/\1 ${kv#*=}/" namelist.atmosphere
done

# Restart. RESTART_INTERVAL=hh:mm:ss makes the model write restart files (give the particles the
# same interval in steps with PMC_RESTART_INTERVAL). RESTART_FROM=name with
# RESTART_TIME=YYYY-MM-DD_hh:mm:ss continues run "name" from that time (set PMC_RESTART_READ to
# the step number of that time in run "name").
if [ -n "${RESTART_INTERVAL:-}" ]; then
    sed -i '/name="restart"/,/\/>/ s/output_interval="[^"]*"/output_interval="'"$RESTART_INTERVAL"'"/' streams.atmosphere
fi
if [ -n "${RESTART_FROM:-}" ]; then
    ln -s "$ROOT/runs/$RESTART_FROM"/restart.*.nc .
    # The particle files are moved here, not linked: the model writes its own restart files
    # under the same names into pmc_restart, and a link would put them in the old run.
    # RESTART_COPY=1 copies them instead, for tests that branch off a run that must stay intact.
    # Only the set of the step that is read (PMC_RESTART_READ) is taken; a set is 24 GB at 20
    # particles per cell, and older sets stay in the old run.
    mkdir -p pmc_restart
    pset="$ROOT/runs/$RESTART_FROM/pmc_restart/particles_s$(printf %08d "${PMC_RESTART_READ:-0}")_"
    if ls "$pset"*.bin > /dev/null 2>&1; then
        if [ -n "${RESTART_COPY:-}" ]; then
            cp "$pset"*.bin pmc_restart/
        else
            mv "$pset"*.bin pmc_restart/
        fi
    fi
    sed -i "s/config_do_restart = .*/config_do_restart = true/; s/config_start_time = .*/config_start_time = '$RESTART_TIME'/" namelist.atmosphere
fi

export PMC_N_PART=${PMC_N_PART:-0}
export PMC_OUT_INTERVAL=${PMC_OUT_INTERVAL:-0}
env | grep '^PMC_' | sort > settings.txt

start=$SECONDS
srun -n "$SLURM_NTASKS" --cpu-bind=cores "$ROOT/${EXE:-atmosphere_model}" > atm.out 2>&1
echo "wall seconds: $((SECONDS - start))" | tee -a settings.txt

# the log of rank 0 is log.atmosphere.0000.out, or .00000.out with 10,000 ranks or more
grep -h "PartMC" log.atmosphere.0*.out 2>/dev/null | tail -12 || true
# PRUNE_RUN=name (set by submit_year.sh): after a successful segment, delete the particle
# restart sets of that older run, so that a chain keeps the last few sets and no more
if [ -n "${PRUNE_RUN:-}" ] && [ -d "$ROOT/runs/$PRUNE_RUN/pmc_restart" ]; then
    rm -f "$ROOT/runs/$PRUNE_RUN"/pmc_restart/particles_s*_r*.bin
    echo "pruned particle restart sets of $PRUNE_RUN" | tee -a settings.txt
fi
sstat -j "$SLURM_JOB_ID.0" --format=MaxRSS,AveRSS -P 2>/dev/null || true
