# Model sources

These are the exact versions that made the simulation of the paper.

| Directory | Contents | Version | License |
|---|---|---|---|
| `MPAS-Model` | MPAS-Atmosphere 8.4.2 with the particle model in `src/core_atmosphere/chemistry` and its hooks | <https://github.com/compdyn/MPAS-Model>, branch `partmc`, commit `c925dda84` | BSD, see `MPAS-Model/LICENSE` |
| `PartMC` | Particle-resolved aerosol model | based on <https://github.com/compdyn/partmc>, commit `ffc6362f` of our branch `mpas-mosaic-v2` | GPL 2, see `PartMC/COPYING` |
| `MOSAIC` | Gas and aerosol chemistry | based on <https://github.com/open-atmos/MOSAIC>, commit `5d053fe` of our branch `mpas-partmc` | BSD, see the PDF files in `MOSAIC` |

An executable that links the three falls under the GPL, because PartMC does.

`build.sh` builds the model. During the build, MPAS downloads the NCAR and NOAA physics schemes and its data
tables from GitHub, at fixed versions. `MPAS-Model/src/core_atmosphere/physics/partmc_mmm_physics.patch` changes one
of the NCAR files: the convection scheme passes on its mass fluxes.
