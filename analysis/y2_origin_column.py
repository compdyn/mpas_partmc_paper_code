"""Check the source label of the particles in one snapshot: column of emission valid, region
label equal to the region of that column, and young particles close to that column."""
import glob, sys, netCDF4, numpy as np
from multiprocessing import Pool
def one(f):
    with netCDF4.Dataset(f) as d:
        c = [np.array(d[v][:]) for v in ("cell_id", "lat", "lon")]
        p = [np.array(d[v][:]) for v in ("part_source", "part_create_time", "part_lat", "part_lon", "part_n_comp")]
        return c, p, d.time_since_2000_s
def region(lat, lon):
    lon = (lon + 180) % 360 - 180
    r = [lat >= 66, (lat >= 15) & (lon >= -170) & (lon < -50), (lat >= 35) & (lon >= -25) & (lon < 45),
         (lat >= 45) & (lon >= 45), (lat >= 20) & (lat < 45) & (lon >= 95) & (lon < 150),
         (lat >= 5) & (lat < 35) & (lon >= 60) & (lon < 95), (lat < 20) & (lat >= -50) & (lon >= 95),
         (lat >= 12) & (lat < 45) & (lon >= 35) & (lon < 95), (lat >= -35) & (lat < 37) & (lon >= -20) & (lon < 52),
         (lat < 15) & (lat >= -60) & (lon >= -120) & (lon < -30)]
    return np.select(r, [10, 1, 2, 3, 4, 5, 6, 7, 8, 9], 0)
if __name__ == "__main__":
    fs = sorted(glob.glob(sys.argv[1] + "/pmc_out/particles_s*_r*.nc"))
    with Pool(8) as p: o = p.map(one, fs, 4)
    t = o[0][2]
    cid, clat, clon = (np.concatenate([x[0][i] for x in o]) for i in range(3))
    s, tc, la, lo, nc = (np.concatenate([x[1][i] for x in o]) for i in range(5))
    if np.abs(clat).max() > 1.6: clat, clon = np.radians(clat), np.radians(clon)
    if np.abs(la).max() > 1.6: la, lo = np.radians(la), np.radians(lo)
    LA, LO = np.full(40963, np.nan), np.full(40963, np.nan); LA[cid], LO[cid] = clat, clon
    kind, reg, cell = s % 16, s // 16 % 16, s // 256
    print("snapshot", sys.argv[1].split("/")[-1], "files", len(fs), "particles", s.size, "columns", np.isfinite(LA[1:]).sum())
    e = cell > 0
    print("with a column: %d (%.2f%%); kinds without a column" % (e.sum(), 100 * e.mean()), np.unique(kind[~e]), "kinds with", np.unique(kind[e]))
    kind, reg, cell, tc, la, lo, nc = (x[e] for x in (kind, reg, cell, tc, la, lo, nc))
    print("column ID min max", cell.min(), cell.max(), "distinct columns", np.unique(cell).size)
    print("region label differs from the region of the column:", (reg != region(np.degrees(LA[cell]), np.degrees(LO[cell]))).sum())
    a, b = LA[cell], LO[cell]
    h = np.sin((la - a) / 2) ** 2 + np.cos(la) * np.cos(a) * np.sin((lo - b) / 2) ** 2
    dist = 2 * 6371.2 * np.arcsin(np.sqrt(np.clip(h, 0, 1))); age = (t - tc) / 3600
    for lo_, hi in ((0, .3), (.3, 1), (1, 6), (6, 24), (24, 120), (120, 1e9)):
        m = (age >= lo_) & (age < hi) & (nc == 1)
        if m.any(): print("age %g-%g h: n %d, distance from the column center (km) median %.0f, 99%% %.0f, max %.0f" % (lo_, hi, m.sum(), *np.percentile(dist[m], [50, 99, 100])))
