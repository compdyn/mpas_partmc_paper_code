#!/bin/bash
# Arctic surface aerosol observations for 2022 (small files; login node is fine) -> $ROOT/obs/arctic
#   Zeppelin mountain, Ny-Alesund (NO0042G, 474 m): EBAS daily filter-3pack sulphate_corrected
#     (sea-salt corrected), 2014-2022, CC BY 4.0, doi:10.48597/YU5W-WQ2Z (Aas, NILU)
#   Villum Research Station, Station Nord (DK0010G, 81.6N): EBAS filter-3pack inorganics 2017-2023
#     (sulphate_total, sodium), CC BY 4.0, doi:10.48597/CFVP-UPDG (Skov, Nojgaard, Poulsen)
#   Utqiagvik (Barrow, BRW): NOAA PMEL submicron (Dp < 1.1 um) filter ion chemistry 1997-2024,
#     ERDDAP station_barrow_submicron_chemistry (IC_total_SO4_sub1_conc, MSA, NH4, NO3)
set -u
OUT=${OUT:-${ROOT}/obs/arctic}
mkdir -p $OUT
cd $OUT
g() { [ -s "$2" ] || curl -sSfL --max-time 600 -o "$2.part" "$1" && { [ -s "$2" ] || mv "$2.part" "$2"; }; ls -la "$2"; }
g https://thredds.nilu.no/thredds/fileServer/ebas_doi/YU/5W/WQ/YU5W-WQ2Z.nc zeppelin_so4_2014_2022.nc
g https://data.pmel.noaa.gov/pmel/erddap/files/station_barrow_submicron_chemistry/1_BRW_submicron_1997-2024.v1.csv brw_submicron_1997_2024.csv
g https://thredds.nilu.no/thredds/fileServer/ebas_doi/CF/VP/UP/CFVP-UPDG.nc villum_inorg_2017_2023.nc
