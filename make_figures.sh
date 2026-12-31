#!/bin/bash
# Draw all figures of the paper from data/ into figures/ (about a minute). The printed statistics go to figures/logs/.
set -u
cd "$(dirname "$0")/scripts"
L=../data/large; mkdir -p ../figures/logs; export PYTHONDONTWRITEBYTECODE=1
fail=0
draw() { python3 "$1.py" "${@:2}" > "../figures/logs/$1.txt" || { echo "FAILED $1"; return 1; }; }
pids=()
draw fig_overview & pids+=($!)                          # Figure 1
draw fig_velocity & pids+=($!)
draw fig_uniformity & pids+=($!)
draw fig_burden_series & pids+=($!)
draw fig_maps $L/y2_annual.npz & pids+=($!)             # column burdens and MERRA-2
draw fig_eval_surface $L/y2_sfc_monthly.npz $L/y2_annual.npz & pids+=($!)
draw fig_eval_size ../data/size_stations.npz $L/y2_ccn_monthly.npz $L/camchem_sfc_2022.npz $L/y2_annual.npz ../data/atom_size_regions.npz & pids+=($!)
draw fig_eval_aod $L/y2_eval.npz $L/y2_annual.npz & pids+=($!)
for p in "${pids[@]}"; do wait "$p" || fail=1; done; pids=()
draw fig_eval_bcprofile $L/y2_eval.npz & pids+=($!)
draw fig_sulfate & pids+=($!)
draw fig_gallery & pids+=($!)
draw fig_particles & pids+=($!)                         # particle populations (pies)
draw fig_mixing $L/y2_annual.npz & pids+=($!)           # mixing state index
draw fig_history $L/y2_annual.npz & pids+=($!)          # origin of the CCN, footprints, carriers of BC, aging
for p in "${pids[@]}"; do wait "$p" || fail=1; done
ls ../figures/*.pdf | wc -l
exit $fail
