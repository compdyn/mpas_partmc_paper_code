#!/usr/bin/env python3
"""Fetch the lowest model layer of the CAM-chem run for 2022 (monthly means), without login.

  python3 camchem_surface_fetch.py OUT.npz          (needs h5py)

CESM2.2 CAM-chem with specified dynamics (MAM4), NCAR GDEX d313008, doi:10.5065/XS0R-QE86, CC BY 4.0.
Variables: CCN at a supersaturation of 0.1 % (CCN3, cm-3), the number of the four modes (kg-1), the species
that make up their volume (kg kg-1), temperature, and surface pressure. Reads only the needed parts of the
files, by HTTP range requests, one at a time; variables already in OUT.npz are kept.
"""
import io
import os
import subprocess
import sys
import time

import h5py
import numpy as np

B = "https://data.gdex.ucar.edu/d313008/tseries/FCnudged_f09.mam.mar27.2000_2021.001.cam.h0.%s.200101-202212.nc"
VARS = ("CCN3 num_a1 num_a2 num_a3 num_a4 so4_a1 so4_a2 so4_a3 bc_a1 bc_a4 pom_a1 pom_a4 ncl_a1 ncl_a2 ncl_a3 "
        "dst_a1 dst_a2 dst_a3 soa1_a1 soa2_a1 soa3_a1 soa4_a1 soa5_a1 soa1_a2 soa2_a2 soa3_a2 soa4_a2 soa5_a2 "
        "T PS").split()
BLOCK = 1 << 18


class Remote(io.RawIOBase):
    """A read-only file on a web server, read in blocks."""

    def __init__(self, url):
        self.url, self.pos, self.blocks = url, 0, {}
        h = subprocess.run(["curl", "-sfIL", "-m", "30", url], capture_output=True, text=True, check=True).stdout
        self.size = int([x for x in h.lower().splitlines() if x.startswith("content-length")][-1].split(":")[1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off + (0, self.pos, self.size)[whence]
        return self.pos

    def fetch(self, a, b):
        for i in range(5):
            r = subprocess.run(["curl", "-sf", "-m", "60", "-r", "%d-%d" % (a, b - 1), self.url], capture_output=True)
            if r.returncode == 0 and len(r.stdout) == b - a:
                return r.stdout
            time.sleep(3 * (i + 1))
        raise OSError("failed: " + self.url)

    def readinto(self, buf):
        n = max(0, min(len(buf), self.size - self.pos))
        if n == 0:
            return 0
        i, j = self.pos // BLOCK, (self.pos + n - 1) // BLOCK
        need = [k for k in range(i, j + 1) if k not in self.blocks]
        if need:
            a, b = need[0], need[-1] + 1
            d = self.fetch(a * BLOCK, min(b * BLOCK, self.size))
            for k in range(a, b):
                self.blocks[k] = d[(k - a) * BLOCK:(k - a + 1) * BLOCK]
        d = b"".join(self.blocks[k] for k in range(i, j + 1))
        o = self.pos - i * BLOCK
        buf[:n] = d[o:o + n]
        self.pos += n
        return n


out_file = sys.argv[1]
out = dict(np.load(out_file)) if os.path.exists(out_file) else {}
for v in VARS:
    if v in out:
        continue
    with h5py.File(Remote(B % v), "r") as f:
        d = f[v]
        assert d.shape[0] == 264 and (v == "PS" or d.shape[1] == 32), d.shape
        out[v] = (d[252:264] if v == "PS" else d[252:264, 31]).astype(np.float32)
        out["lat"], out["lon"] = f["lat"][:], f["lon"][:]
    np.savez_compressed(out_file, **out)
    print(v, "mean %.4g" % out[v].mean(), flush=True)
