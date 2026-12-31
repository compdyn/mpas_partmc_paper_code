# Code for the MPAS-PartMC paper

This repository holds the model, the scripts and the reduced data of the paper

> Matthew West and Nicole Riemer, "MPAS-PartMC: A Global Particle-Resolved Aerosol Model With Flux-Matched Lagrangian Transport", submitted to the *Journal of Advances in Modeling Earth Systems*.

MPAS-PartMC couples the particle-resolved aerosol model PartMC and the chemistry of MOSAIC to the global atmosphere
model MPAS-Atmosphere. The paper describes the model and a simulation of October 2021 to December 2022 on a 120 km mesh
with 20 computational particles per grid cell. In the scripts this simulation is called `y2`.

| Directory | Contents |
|---|---|
| `model/` | Sources of MPAS-Atmosphere, PartMC and MOSAIC, and `build.sh` |
| `inputs/` | Scripts that download and prepare the emissions, oxidants, winds for the nudging, and sea surface |
| `run/` | Settings and scripts of the simulation |
| `analysis/` | Scripts that reduce the model output on the supercomputer, and the radiation code (`analysis/dre`) |
| `archive/` | Scripts that made the data archive from the model output, and its README |
| `scripts/` | Scripts that make the reduced data, the statistics and the figures |
| `data/` | Reduced data behind every figure and table |
| `figures/` | Figures of the paper |

The output of the simulation (monthly means, deposition fluxes and one snapshot of all particles for each month of 2022)
and its main input files are in a separate data archive, <https://doi.org/10.5281/zenodo.25822077>. This repository is
archived as <https://doi.org/10.5281/zenodo.25822082>.

## Draw the figures

    pip install -r requirements.txt
    bash make_figures.sh

This needs only the files in `data/`. One network of surface measurements, EANET, does not allow passing its data on,
so the figure of the surface concentrations is drawn without it ([data/README.md](data/README.md)).

## Run the simulation

The scripts are written for Slurm and for the CPU nodes of Perlmutter at NERSC, and need changes on other systems.
Set `SBATCH_ACCOUNT` to your account.

1. Build the model: `bash model/build.sh BUILD_DIR`.
2. Set `ROOT` to a run directory and fill it: `bash run/setup_root.sh BUILD_DIR`.
3. Add the input files to `ROOT`. Take them from the data archive (without the prefix `input_`), or make them with the scripts in `inputs/`:

   | File | Made by |
   |---|---|
   | `case_oct21/x1.40962.static.nc` | from the [MPAS mesh page](https://mpas-dev.github.io/atmosphere/atmosphere_meshes.html) |
   | `case_oct21/x1.40962.init.nc` | `make_case.sh` (GFS analysis of 1 October 2021; needs `ungrib` of WPS in `ROOT/real/WPS`) |
   | `sfc/x1.40962.sfc_update_y22.nc` | `make_sfc_update.sbatch` |
   | `nudge_y22/` (139 GB) | `make_nudge.sbatch` |
   | `emis2/emis3_2022_x1.40962.nc` | `get_emis2_inputs.sh`, `make_emis2_12.sbatch`, `get_emis3_inputs.sh`, `make_emis3.sbatch` |
   | `ox/ox_eac4h_2022_12mo_x1.40962.nc` | `get_eac4_year.sbatch`, `make_ox_year.sbatch` |

4. In `ROOT`, set `ARCHIVE` to a directory for the output and submit the 45 segments: `PREFIX=y2 bash submit_year.sh`.
   `DRY=1` prints the plan only.

The settings are in [run/settings_production.txt](run/settings_production.txt), and the namelists in `run/case/`.
The tests of the transport over 5 days are runs of the baroclinic wave of MPAS (`CASE=case120`) with
`PMC_SETTLE=0`, `PMC_THIN_ALL=2`, `PMC_LAGR_CONTROL=1` and `PMC_LAGR_FLUXVEL=2` (flux-matched velocity) or `0`
(interpolated winds).

## Reduce the output

Run the jobs `analysis/*.sbatch` in `ROOT`. Their results go to `ROOT/runs/y2_ana`. The scripts in `scripts/` then
make the files in `data/`; the head of each script gives its arguments, and [data/README.md](data/README.md) says which
script writes which file. The direct radiative effect is computed with `analysis/dre` (`build.sh`, then
`analysis/dre_year.sbatch`).

## License

BSD 3-Clause for the scripts ([LICENSE](LICENSE)). The three models keep their own licenses
([model/README.md](model/README.md)), and the measurements keep the terms of their providers.
