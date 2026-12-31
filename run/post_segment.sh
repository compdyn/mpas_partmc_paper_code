#!/bin/bash
#SBATCH -C cpu
# After one segment of the year run (submit_year.sh): check the log, merge the diagnostics, copy the output to ARCHIVE.
#   RUN           the segment's run name (runs/$RUN)
#   STRICT        1: after the spin-up; the report also applies the bound SO4 <= SO4_MAX Tg (default 3.0)
#   ARCHIVE_COPY  1: the segment ends on the 1st of a month; also copy its restart files
#   STEPS         the segment's step count (name of its particle restart set)
# Exit 1 only if the log is unfinished or has a NaN, or if the scratch disk is at 90% of a quota.
set -u
R=${ROOT:?set ROOT}
ARCHIVE=${ARCHIVE:?set ARCHIVE}
cd $R
module load python > /dev/null 2>&1
export NPROC=8
d=runs/$RUN
a=$ARCHIVE/$RUN
date
echo "== report $RUN"
gate=""
[ "${STRICT:-0}" = 1 ] && gate="--so4-max ${SO4_MAX:-3.0}"
timeout 600 python pmc_segment_report.py $d/log.atmosphere.0000.out --nodes 4 $gate
rep=$?
echo "== merge $RUN"
timeout 1500 python pmc_merge_diag.py $d $d/x1.40962.init.nc runs/${RUN}_mean.nc
mrg=$?

# every segment: logs, settings, MPAS diagnostics, PartMC daily diagnostics, movie frames,
# particle output and the merged mean go to ARCHIVE
echo "== archive $RUN"
cp=0
mkdir -p $a
rsync -a $d/log.atmosphere.0000.out $d/atm.out $d/settings.txt $d/namelist.atmosphere $d/streams.atmosphere \
    $d/diag.*.nc $a/ || cp=1
[ -e runs/${RUN}_mean.nc ] && { rsync -a runs/${RUN}_mean.nc $a/ || cp=1; }
for sub in pmc_diag pmc_movie box pmc_out; do
    [ -d $d/$sub ] || continue
    rsync -a $d/$sub $a/ || cp=1
    n_src=$(find $d/$sub -type f | wc -l)
    n_dst=$(find $a/$sub -type f | wc -l)
    echo "$sub: scratch $n_src files, archive $n_dst"
    [ "$n_src" = "$n_dst" ] || cp=1
done
n_src=$(ls $d/diag.*.nc 2>/dev/null | wc -l)
n_dst=$(ls $a/diag.*.nc 2>/dev/null | wc -l)
echo "MPAS diag: scratch $n_src files, archive $n_dst"
[ "$n_src" = "$n_dst" ] || cp=1

if [ "${ARCHIVE_COPY:-0}" = 1 ]; then
    echo "== restart copy $RUN"
    mkdir -p $a/pmc_restart
    set=$(printf "particles_s%08d_" "$STEPS")
    rsync -a $d/restart.*.nc $a/ && rsync -a $d/pmc_restart/${set}*.bin $a/pmc_restart/ || cp=1
    n_src=$(ls $d/pmc_restart/${set}*.bin | wc -l)
    n_dst=$(ls $a/pmc_restart/${set}*.bin | wc -l)
    echo "particle restart files: scratch $n_src, archive $n_dst"
    [ "$n_src" = "$n_dst" ] || cp=1
fi

# scratch space and inodes (myquota: FILESYSTEM SPACE_USED SPACE_QUOTA SPACE_PCT INODE_USED INODE_QUOTA INODE_PCT)
q=0
line=$(timeout 60 myquota 2>/dev/null | awk '$1 == "pscratch"')
echo "quota: $line"
if [ -n "$line" ]; then
    sp=$(echo "$line" | awk '{print int($4)}')
    ip=$(echo "$line" | awk '{print int($7)}')
else
    # myquota prints nothing inside batch jobs; lfs quota -q: fs kbytes quota limit grace files quota limit grace
    line=$(timeout 60 lfs quota -q -u "$USER" /pscratch 2>/dev/null | awk '$1 == "/pscratch"')
    echo "quota (lfs): $line"
    sp=$(echo "$line" | awk '$3 > 0 {print int(100 * $2 / $3)}')
    ip=$(echo "$line" | awk '$7 > 0 {print int(100 * $6 / $7)}')
fi
if [ -z "$sp" ] || [ -z "$ip" ]; then
    echo "WARNING: scratch quota unknown"
else
    echo "scratch space ${sp}%, inodes ${ip}%"
    [ "$sp" -ge 80 ] || [ "$ip" -ge 80 ] && q=1
    [ "$sp" -ge 90 ] || [ "$ip" -ge 90 ] && q=2
fi
date
echo "report $rep merge $mrg archive $cp quota $q"
[ "$mrg" = 0 ] || echo "ALERT: merge failed"
[ "$cp" = 0 ] || echo "ALERT: archive incomplete"
[ "$q" = 1 ] && echo "ALERT: scratch above 80% (chain stops at 90%)"
[ "$rep" = 2 ] || [ "$rep" = 3 ] && exit 1
[ "$q" = 2 ] && exit 1
exit 0
