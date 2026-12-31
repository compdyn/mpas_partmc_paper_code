# Output and input files of the MPAS-PartMC simulation of 2022

Data of the paper "MPAS-PartMC: A Global Particle-Resolved Aerosol Model With Flux-Matched Lagrangian Transport"
by Matthew West and Nicole Riemer. The simulation starts on 1 October 2021 with a spin-up of three months and covers the
year 2022, on a global mesh with 40,962 columns (120 km) and 55 levels, with about 20 computational particles in each
grid cell. The paper describes the model and the simulation. The code, the scripts and the reduced data behind the figures
are in a separate record, <https://doi.org/10.5281/zenodo.25822082>. The DOI of this record is
<https://doi.org/10.5281/zenodo.25822077>.

All files are NetCDF-4 or NetCDF-3 files. Each variable of the output files has its units and a description.
`SHA256SUMS` holds the checksums.

## Particle snapshots: `particles_2022-MM-10.nc` (12 files)

All computational particles of the global atmosphere (about 50 million) on the 10th of each month at 23:48 UTC.

- `cell` counts the 40,962 columns and `level` the 55 levels, from the ground up.
- The particles of a grid cell are contiguous. Those of column `c` and level `k` (both from 0) are the indices
  `particle_start[c,k]` to `particle_start[c,k] + particle_count[c,k] - 1`.
- `mass_*` is the mass of each species in one real particle. A computational particle represents `number` identical real
  particles, so its contribution to the concentration is `number / volume` (m-3), with the `volume` of its grid cell.
- `mass_ARO1` to `mass_LIM2` are the eight secondary organic species of MOSAIC. Species that are zero in all particles are
  left out.
- `emission_time`, `source_kind`, `source_region` and `source_cell` say when and where the particle was emitted. For a
  coagulated particle they are those of its first component, and `n_components` is the number of emitted particles in it.

The masses are rounded to a relative precision of 0.05 % (masses below 1e-38 kg, which are zero in practice, less precisely), and the numbers and positions are in single precision.

Example: number concentration of particles and mass of black carbon in the lowest grid cell of a column.

```python
import netCDF4, numpy as np
d = netCDF4.Dataset("particles_2022-07-10.nc")
lat, lon = d["lat"][:], d["lon"][:]
c = np.argmin((lat - 40.1)**2 + ((lon - 271.8) * np.cos(np.radians(40.1)))**2)
a = d["particle_start"][c, 0]; b = a + d["particle_count"][c, 0]
w = d["number"][a:b] / d["volume"][c, 0]                       # m-3
print(w.sum() * 1e-6, "cm-3", (w * d["mass_BC"][a:b]).sum() * 1e9, "ug m-3")
```

## Monthly means: `monthly_means_YYYY-MM.nc` (15 files)

Means of each month from October 2021 to December 2022, computed from hourly samples of all particles. The first three
months are the spin-up.

- Concentrations by column and level: numbers, CCN, masses by species, masses in submicron particles, black carbon by
  region of emission, and sums for the mixing state indices and the age of black carbon (mass times age; divide by the mass).
- `dep_*`: deposition fluxes by column, as means over all time steps.

The fields are rounded to a relative precision of 0.01 %.

## Input files: `input_*.nc` (5 files)

| File | Content | Sources |
|---|---|---|
| `input_x1.40962.static.nc` | mesh, terrain and land use | MPAS mesh page of NCAR |
| `input_x1.40962.init.nc` | initial state of 1 October 2021 | GFS analysis of NCEP |
| `input_x1.40962.sfc_update_y22.nc` | daily sea surface temperature and sea ice | GFS analyses of NCEP |
| `input_emis3_2022_x1.40962.nc` | emissions of particles and gases | see the paper (EDGAR v8.1, QFED, and others) |
| `input_ox_eac4h_2022_12mo_x1.40962.nc` | monthly oxidant fields | CAMS reanalysis (EAC4) |

The run scripts expect them without the prefix `input_`. The winds for the nudging (139 GB) are left out. The code record
has the script that makes them from the public GFS analyses.
The oxidant file contains modified Copernicus Atmosphere Monitoring Service information. Neither the European Commission
nor ECMWF is responsible for any use of it.

## License

Creative Commons Attribution 4.0 International (CC BY 4.0). Please cite the paper when you use the data.
