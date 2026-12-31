#!/bin/bash
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -t 02:00:00
#SBATCH -J archive
#SBATCH -o %x.log
# Fill the data archive of the paper: one particle snapshot per month of 2022 (10th, 23:48 UTC), fifteen monthly means
# (October 2021 to December 2022), the input files and the checksums. Finished files are kept, so a second job resumes.
#   sbatch --export=ALL,ROOT=...,YEAR_DIR=...,OUT=... archive.sbatch      (YEAR_DIR holds y2_01 to y2_45)
module load python > /dev/null 2>&1
S=${SCRIPTS:-$SLURM_SUBMIT_DIR}
export OMP_NUM_THREADS=1 PYTHONPATH=$S PYTHONUNBUFFERED=1
cd "${ROOT:?set ROOT}" && mkdir -p "${OUT:?set OUT}" || exit 1
: "${YEAR_DIR:?set YEAR_DIR}"
rm -f "$OUT"/*.part
for m in $(seq 0 14); do
    f=$OUT/monthly_means_$(date -u -d "2021-10-01 + $m month" +%Y-%m).nc
    [ -e "$f" ] || { python "$S/archive_monthly.py" "$YEAR_DIR" y2 case_oct21/x1.40962.init.nc $m "$f.part" && mv "$f.part" "$f"; } &
done
for i in $(seq 1 12); do
    f=$OUT/particles_$(printf 2022-%02d-10 $i).nc; s=$YEAR_DIR/y2_$((7 + 3 * i))/pmc_out
    [ -e "$f" ] || { python "$S/archive_snapshot.py" "$s" "$f.part" && python "$S/archive_snapshot.py" --check "$s" "$f.part" && mv "$f.part" "$f"; } &
done
for f in case_oct21/x1.40962.static.nc case_oct21/x1.40962.init.nc sfc/x1.40962.sfc_update_y22.nc \
         emis2/emis3_2022_x1.40962.nc ox/ox_eac4h_2022_12mo_x1.40962.nc; do
    o=$OUT/input_$(basename $f); [ -e "$o" ] || { cp $f "$o.part" && cmp $f "$o.part" && mv "$o.part" "$o"; } &
done
wait
cd "$OUT" && ls *.nc | xargs -P 32 -n 1 sha256sum | sort -k 2 > SHA256SUMS
ls -l; du -sb .; echo "files: $(ls *.nc | wc -l) of 32"
