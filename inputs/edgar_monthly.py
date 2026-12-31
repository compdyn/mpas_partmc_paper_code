#!/usr/bin/env python3
"""Fetch single members of the large EDGAR monthly zip archives with HTTP range requests.

  python edgar_monthly.py list URL
  python edgar_monthly.py get URL SUBSTRING OUTDIR     members whose name contains SUBSTRING

The EDGAR v8.1 monthly sector archives hold every year 2000-2022 (several GB); only the
central directory and the members asked for are downloaded.
"""
import io
import os
import sys
import urllib.request
import zipfile


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
            if r.headers.get("Accept-Ranges", "") != "bytes":
                print("warning: server does not advertise byte ranges", file=sys.stderr)
        self.pos = 0
        self.fetched = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        else:
            self.pos = self.size + off
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(self.url, headers={"Range": "bytes=%d-%d" % (self.pos, self.pos + n - 1)})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                break
            except OSError:
                if attempt == 3:
                    raise
        b[:len(data)] = data
        self.pos += len(data)
        self.fetched += len(data)
        return len(data)


def open_zip(url):
    raw = HttpRangeFile(url)
    return zipfile.ZipFile(io.BufferedReader(raw, buffer_size=8 << 20)), raw


if __name__ == "__main__":
    cmd, url = sys.argv[1:3]
    z, raw = open_zip(url)
    if cmd == "list":
        for i in z.infolist():
            print(i.filename, i.file_size, i.compress_size)
    else:
        sub, out = sys.argv[3:5]
        os.makedirs(out, exist_ok=True)
        for i in z.infolist():
            if sub in i.filename:
                dest = os.path.join(out, os.path.basename(i.filename))
                if not os.path.exists(dest):
                    with z.open(i) as src, open(dest + ".part", "wb") as dst:
                        while True:
                            buf = src.read(16 << 20)
                            if not buf:
                                break
                            dst.write(buf)
                    os.rename(dest + ".part", dest)
                print(dest)
    print("downloaded %.1f MB of %.1f MB" % (raw.fetched / 1e6, raw.size / 1e6), file=sys.stderr)
