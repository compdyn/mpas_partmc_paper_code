#!/usr/bin/env python3
"""One particle snapshot of the year run as a single compressed file, for the data archive.

  python archive_snapshot.py FILES_DIR OUT.nc            (pmc_out directory of one segment, 512 files)
  python archive_snapshot.py --check FILES_DIR OUT.nc    compare OUT.nc with the original files

The particles are sorted by mesh cell and level. Dry masses and water are rounded to 10 bits of the mantissa (relative
error below 0.05 %), positions and weights are in single precision, and the particle identifier is left out.
"""
import glob
import sys

import netCDF4
import numpy as np

NCELL, NLEV = 40962, 55
CELL = {"height": "height of the center of the grid cell above sea level", "volume": "volume of the grid cell",
        "temperature": "temperature", "pressure": "pressure", "qv": "water vapor mixing ratio", "dry_air_density": "density of dry air"}
NAMES = {"SO4": "sulfate", "NO3": "nitrate", "Cl": "chloride", "NH4": "ammonium", "MSA": "methanesulfonate",
         "CO3": "carbonate", "Na": "sodium", "Ca": "calcium", "OIN": "other inorganic matter (dust)",
         "OC": "primary organic matter", "BC": "black carbon", "H2O": "water"}
KINDS = ("0 other or none; 4 sea salt; 5 road and off-road transport; 6 industry and energy; 7 fuel exploitation and flaring; "
         "8 residential; 9 shipping; 10 agriculture and waste burning; 11 fires; 12 mineral dust")
REGIONS = ("0 other and ocean; 1 North America; 2 Europe; 3 Russia and northern Asia; 4 East Asia; 5 South Asia; 6 Southeast Asia "
           "and Oceania; 7 Middle East and central Asia; 8 Africa; 9 Central and South America; 10 Arctic (north of 66 N)")


def rounded(x, bits=10):
    """Round single-precision numbers to the given number of explicit bits of the mantissa."""
    i = np.ascontiguousarray(x, np.float32).view(np.uint32)
    d = 23 - bits
    return ((i + np.uint32(1 << (d - 1))) & np.uint32(0xFFFFFFFF << d & 0xFFFFFFFF)).view(np.float32)


def read(files_dir):
    files = sorted(glob.glob(files_dir + "/particles_s*_r*.nc"))
    assert len({f.split("_r")[-2][-9:] for f in files}) == 1 and len(files) == 512, "expected the 512 files of one step"
    cell, part, info = {}, {}, {}
    for f in files:
        with netCDF4.Dataset(f) as d:
            d.set_auto_mask(False)
            for k in ["cell_id", "level", "n_part", "lat", "lon", "num_conc"] + list(CELL):
                cell.setdefault(k, []).append(d[k][:])
            for k in ["part_mass", "part_num_conc", "part_lat", "part_lon", "part_zeta", "part_source", "part_create_time", "part_n_comp"]:
                part.setdefault(k, []).append(d[k][:])
            assert np.array_equal(d["part_start"][:], np.cumsum(d["n_part"][:]) - d["n_part"][:])
            info = dict(species=d.species.split(","), seconds=float(d.time_since_2000_s))
    cell = {k: np.concatenate(v) for k, v in cell.items()}
    part = {k: np.concatenate(v) for k, v in part.items()}
    box = (cell["cell_id"].astype(np.int64) - 1) * NLEV + cell["level"] - 1        # column by column, bottom to top
    order = np.argsort(box)
    assert np.array_equal(box[order], np.arange(NCELL * NLEV)), "grid cells missing"
    pbox = np.repeat(box, cell["n_part"])
    porder = np.argsort(pbox, kind="stable")
    part["number"] = part.pop("part_num_conc") * np.repeat(cell["volume"], cell["n_part"])
    return {k: v[order] for k, v in cell.items()}, part, porder, info


def write(files_dir, out):
    cell, part, p, info = read(files_dir)
    n = p.size
    with netCDF4.Dataset(out, "w", format="NETCDF4") as d:
        for k, v in (("cell", NCELL), ("level", NLEV), ("particle", n)):
            d.createDimension(k, v)
        date = str(netCDF4.num2date(info["seconds"], "seconds since 2000-01-01"))
        d.title = "MPAS-PartMC simulation of 2022: all computational particles at " + date + " UTC"
        d.time = date
        d.time_seconds_since_2000 = info["seconds"]
        d.particle_order = ("The particles of a grid cell are contiguous. Those of column c and level k (both from 0) are "
                            "particle_start[c, k] to particle_start[c, k] + particle_count[c, k] - 1.")

        def var(name, dims, x, units, text, **a):
            chunk = [min(1 << 20, n)] if dims == ("particle",) else None
            v = d.createVariable(name, x.dtype, dims, zlib=True, complevel=5, shuffle=True, chunksizes=chunk)
            v.units, v.long_name = units, text
            for k, t in a.items():
                v.setncattr(k, t)
            v[:] = x

        g2 = lambda x: x.reshape(NCELL, NLEV)
        var("lat", ("cell",), np.degrees(g2(cell["lat"])[:, 0]).astype(np.float32), "degrees_north", "latitude of the column center")
        var("lon", ("cell",), np.degrees(g2(cell["lon"])[:, 0]).astype(np.float32), "degrees_east", "longitude of the column center")
        units = dict(height="m", volume="m3", temperature="K", pressure="Pa", qv="kg kg-1", dry_air_density="kg m-3")
        for k, t in CELL.items():
            var(k, ("cell", "level"), g2(cell[k]).astype(np.float32), units[k], t)
        cnt = g2(cell["n_part"]).astype(np.int32)
        var("particle_count", ("cell", "level"), cnt, "1", "number of computational particles in the grid cell")
        var("particle_start", ("cell", "level"), (np.cumsum(cnt.ravel()) - cnt.ravel()).reshape(cnt.shape).astype(np.int32), "1", "index (from 0) of the first particle of the grid cell")
        var("number", ("particle",), part["number"][p].astype(np.float32), "1", "number of real particles that the computational particle represents",
            comment="divide by the volume of the grid cell to get a number concentration")
        for i, s in enumerate(info["species"]):
            m = part["part_mass"][:, i][p]
            if m.any():
                var("mass_" + s, ("particle",), rounded(m), "kg", "mass of %s in one real particle" % NAMES.get(s, "secondary organic species " + s))
        var("lat_particle", ("particle",), np.degrees(part["part_lat"][p]).astype(np.float32), "degrees_north", "latitude of the particle")
        var("lon_particle", ("particle",), np.degrees(part["part_lon"][p]).astype(np.float32), "degrees_east", "longitude of the particle")
        var("zeta_particle", ("particle",), part["part_zeta"][p].astype(np.float32), "m", "terrain-following height coordinate of the particle")
        ct = part["part_create_time"][p]
        assert np.array_equal(ct, np.round(ct))
        var("emission_time", ("particle",), ct.astype(np.int32), "s", "time of emission, in seconds since 2000-01-01 00:00 UTC")
        src = part["part_source"][p]
        one = "of a coagulated particle, that of its first component"
        var("source_kind", ("particle",), (src % 16).astype(np.int8), "1", "kind of source", codes=KINDS, comment=one)
        var("source_region", ("particle",), (src // 16 % 16).astype(np.int8), "1", "region of emission", codes=REGIONS, comment=one)
        var("source_cell", ("particle",), (src // 256).astype(np.int32), "1", "mesh column of emission, from 1 (0: none)", comment=one)
        var("n_components", ("particle",), part["part_n_comp"][p].astype(np.int16), "1", "number of emitted particles that formed the particle (1 plus the number of coagulation events)")
    print(out, date, n, "particles")


def check(files_dir, out):
    cell, part, p, info = read(files_dir)
    with netCDF4.Dataset(out) as d:
        d.set_auto_mask(False)
        cnt, w = d["particle_count"][:], d["number"][:].astype(float)
        assert np.array_equal(cnt.ravel(), cell["n_part"]) and cnt.sum() == p.size == w.size
        err = {"number": np.abs(w / part["number"][p] - 1).max()}
        box = np.repeat(np.arange(NCELL * NLEV), cnt.ravel())
        nc = np.bincount(box, w, NCELL * NLEV) / d["volume"][:].astype(float).ravel()
        ok = cell["num_conc"] > 0
        err["num_conc of the cells"] = np.abs(nc[ok] / cell["num_conc"][ok] - 1).max()
        for i, s in enumerate(info["species"]):
            a = part["part_mass"][:, i][p].astype(float)
            if "mass_" + s not in d.variables:
                assert not a.any()
                continue
            b = d["mass_" + s][:].astype(float)
            nz = a >= 2.0 ** -126                    # smaller numbers have fewer bits in single precision
            err["mass_" + s] = np.abs(b[nz] / a[nz] - 1).max() if nz.any() else 0.0
            assert np.abs(b[~nz] - a[~nz]).max(initial=0) <= 2.0 ** -137 and not b[a == 0].any()
            err["total " + s] = abs((w * b).sum() / (part["number"][p] * a).sum() - 1)
        for k in ("lat", "lon"):
            err[k + "_particle (deg)"] = np.abs(d[k + "_particle"][:] - np.degrees(part["part_" + k][p])).max()
        err["zeta (m)"] = np.abs(d["zeta_particle"][:] - part["part_zeta"][p]).max()
        assert np.array_equal(d["emission_time"][:], part["part_create_time"][p])
        src = d["source_kind"][:].astype(np.int64) + 16 * d["source_region"][:].astype(np.int64) + 256 * d["source_cell"][:].astype(np.int64)
        assert np.array_equal(src, part["part_source"][p]) and np.array_equal(d["n_components"][:], part["part_n_comp"][p])
    bad = {k: v for k, v in err.items() if v > (6e-4 if k.startswith("mass") else 5e-3 if "zeta" in k else 1e-4 if "total" in k else 2e-5)}
    print("CHECK", out, "OK" if not bad else "BAD %s" % bad, " largest errors: " + ", ".join("%s %.1e" % (k, v) for k, v in err.items()))
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        check(*sys.argv[2:4])
    else:
        write(*sys.argv[1:3])
