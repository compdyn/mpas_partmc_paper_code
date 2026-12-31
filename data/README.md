# Reduced data

These files hold the data behind every figure and table of the paper. Each file is written by the script named below.
`logs/` holds what the scripts printed, including the statistics that the text quotes.

| File | Written by |
|---|---|
| `y2_budget.json` | `scripts/y2_budget.py`, from the model logs |
| `y2_monthly.npz`, `large/y2_annual.npz` | `scripts/y2_reduce.py`, from the merged daily means |
| `large/y2_sfc_monthly.npz`, `large/y2_ccn_monthly.npz` | `scripts/y2_sfc_monthly.py`, `scripts/y2_ccn_monthly.py` |
| `large/y2_eval.npz` | `analysis/y2_eval_extract.py` |
| `y2_zonal_summary.npz`, `y2_snap_summary.npz` | `scripts/y2_zonal_reduce.py`, `scripts/y2_snap_reduce.py`, from `analysis/y2_zonal.py` and `y2_snap.py` |
| `y2_mixing.npz`, `y2_chi_daily.npz` | `scripts/mixing_data.py`, `analysis/y2_chi_daily.py` |
| `y2_history.npz`, `y2_parents.npz` | `scripts/history_data.py`, from `analysis/y2_history.py` and `y2_parents.py` |
| `y2_places_jul.npz`, `y2_columns_jul.npz`, `y2_frame_jul.npz`, `y2_wind700_jul.npz` | `analysis/y2_mix.py`, `analysis/y2_columns.py`, `scripts/movie_frame_extract.py` |
| `y2_size_shares.npz` | `scripts/size_shares.py` |
| `y2_ccn_averaging.csv`, `y2_atto_bc_origin.csv`, `y2_resampling.txt` | `scripts/ccn_averaging.py`, `atto_bc_origin.py`, `resampling_totals.py` |
| `y2_cost.csv` | node-hours of the 45 segments |
| `y2_ref.npz`, `merra2_burden.csv`, `camchem_budget.csv`, `large/camchem_sfc_2022.npz` | MERRA-2 and CAM-chem: `analysis/y2_ref.py`, `scripts/merra2_burden.py`, `analysis/camchem_budget.py`, `scripts/camchem_surface_fetch.py` |
| `sphere_test/`, `uniformity/` | tests of the transport: `scripts/sphere_test.py`; `scripts/uniformity_reduce.py`, `uniformity_maps.py` |
| `surface_obs_2022.npz` | `scripts/obs_surface.py`: monthly means at the surface networks |
| `aeronet_2022.npz` | `scripts/obs_aeronet.py`: daily AOD at the AERONET sites |
| `size_stations.npz`, `station_size_2022.npz` | `scripts/size_stations.py`, `obs_size.py`: particle size distributions and CCN at stations |
| `atom_bc_profiles.npz`, `atom_size_regions.npz`, `large/*atom_size.npz` | `scripts/obs_atom_bc.py`, `obs_atom_size.py`, `atom_size_regions.py`: ATom flights |
| `arctic_obs_monthly.csv` | `analysis/arctic_obs_monthly.py`: sulfate at Zeppelin and Utqiagvik |

## Measurements

The measurements belong to their providers. Cite and acknowledge them as the providers ask; the paper lists the
references. The sources are the EPA Air Quality System (IMPROVE and CSN), CASTNET, EBAS (EMEP, ACTRIS and GAW stations),
AERONET, the ATom data at the ORNL DAAC, and the NOAA Pacific Marine Environmental Laboratory.

**EANET.** The terms of the Acid Deposition Monitoring Network in East Asia do not allow passing its data on. We
therefore set its values to missing in `surface_obs_2022.npz`, and the figure of the surface concentrations is drawn
here without that network. To include it, download the "Dry Monthly 2022" workbook and the Data Report 2022
from <https://monitoring.eanet.asia/document/public/index> and run `scripts/obs_surface.py`.
