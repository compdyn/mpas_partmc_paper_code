"""Range of the particle weight levels g in the snapshots (W = W0 2^g real particles)."""
import glob, sys, netCDF4, numpy as np
from multiprocessing import Pool
W0 = 0.112162332782709e19
def one(f):
    h = np.zeros(80); r = 0.0
    with netCDF4.Dataset(f) as d:
        n = d.n_particles
        if n == 0: return h, r
        npart = np.array(d["n_part"][:]); vol = np.array(d["volume"][:]).astype(float)
        w = np.array(d["part_num_conc"][:n]).astype(float)
    x = np.log2(w * np.repeat(vol, npart) / W0); g = np.rint(x)
    return np.bincount((g + 50).astype(int), minlength=80).astype(float), np.abs(x - g).max()
if __name__ == "__main__":
    for d in sys.argv[1:]:
        fs = sorted(glob.glob(d + "/pmc_out/particles_s*_r*.nc"))
        with Pool(64) as p: o = p.map(one, fs, 8)
        h = sum(a for a, _ in o); nz = np.nonzero(h)[0]
        c = np.cumsum(h) / h.sum()
        print(d.split("/")[-1], "files", len(fs), "n %.3e" % h.sum(), "g min", nz[0]-50, "max", nz[-1]-50,
              "g at 0.1/50/99.9%", *(int(np.searchsorted(c, q)) - 50 for q in (.001, .5, .999)),
              "counts at ends", h[nz[0]], h[nz[-1]], "max dev from integer %.1e" % max(b for _, b in o), flush=True)
