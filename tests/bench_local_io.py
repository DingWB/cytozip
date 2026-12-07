#!/usr/bin/env python
"""Compare local I/O back-ends for ``cytozip.cz.Reader``.

Back-ends
---------
* ``mmap-random`` / ``mmap-normal`` -- ``Reader(path, io="mmap")``
  (``mmap.mmap`` + ``madvise``), the historical local back-end.
* ``default`` -- ``Reader(path, mmap_advise="random")`` as called by
  ``CzWindowLoader``: the Reader's built-in ``io="pread"`` back-end.
* ``read``  -- ``Reader(None, fileobj=open(path, 'rb'))``: buffered ``read()``
  (the syscall releases the GIL).
* ``pread`` -- ``Reader(None, fileobj=PreadFile(path))``: positional
  ``os.pread`` on a raw fd, no buffering, no shared file position (safe for
  one Reader per thread on the same fd), GIL released during the syscall.

Workloads
---------
A. **sparse / many files** (dataloader, cz_to_anndata, region queries): per
   cell open -> header -> CZIX -> one chunk tail -> 2 blocks in the middle of
   the chunk -> close. Cold (never-touched files) and hot (same files again),
   1 thread and ``--threads`` threads.
B. **whole chunk** (``fetch_chunk_bytes`` of one chromosome per cell): the
   sequential bulk path (catcz / merge / pseudobulk).
C. **pure overhead** on a local disk copy of one cell (hot page cache):
   workload A repeated on the same file, single thread.

Usage::

    python tests/bench_local_io.py --cells /path/to/cz_dir --n-cells 200 \
        --threads 16 --chrom chr7 --local-copy-dir /tmp
"""
import argparse
import glob
import os
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from cytozip.cz import Reader, _VO_OFFSET_BITS


class PreadFile:
    """Minimal file object over ``os.pread`` (read/seek/tell/close)."""

    __slots__ = ("fd", "pos", "size", "name")

    def __init__(self, path):
        self.name = path
        self.fd = os.open(path, os.O_RDONLY)
        self.size = os.fstat(self.fd).st_size
        self.pos = 0

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        if n <= 0:
            return b""
        b = os.pread(self.fd, n, self.pos)
        self.pos += len(b)
        return b

    def seek(self, off, whence=0):
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        else:
            self.pos = self.size + off
        return self.pos

    def tell(self):
        return self.pos

    def close(self):
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


def open_reader(path, backend):
    if backend == "mmap-random":
        return Reader(path, io="mmap", mmap_advise="random"), None
    if backend == "mmap-normal":
        return Reader(path, io="mmap", mmap_advise="normal"), None
    if backend == "default":
        return Reader(path, mmap_advise="random"), None   # Reader's built-in default (pread)
    if backend == "read":
        fh = open(path, "rb", buffering=64 * 1024)
        return Reader(None, fileobj=fh), fh
    if backend == "pread":
        fh = PreadFile(path)
        return Reader(None, fileobj=fh), fh
    raise ValueError(backend)


def sparse_one(path, backend, chrom):
    r, fh = open_reader(path, backend)
    try:
        dim = (chrom,)
        r._load_chunk(r.chunk_key2offset[dim], jump=False)
        vos = r._chunk_block_1st_record_virtual_offsets
        b = len(vos) // 2
        r._load_block(start_offset=vos[b] >> _VO_OFFSET_BITS, cache=False)
        n = len(r._buffer)
        r._load_block(start_offset=vos[b + 1] >> _VO_OFFSET_BITS, cache=False)
        n += len(r._buffer)
        return n
    finally:
        r.close()
        if fh is not None:
            fh.close()


def chunk_one(path, backend, chrom):
    r, fh = open_reader(path, backend)
    try:
        return len(r.fetch_chunk_bytes((chrom,)))
    finally:
        r.close()
        if fh is not None:
            fh.close()


def run(fn, paths, backend, chrom, threads):
    t0 = time.perf_counter()
    if threads > 1:
        with ThreadPoolExecutor(threads) as ex:
            tot = sum(ex.map(lambda p: fn(p, backend, chrom), paths))
    else:
        tot = sum(fn(p, backend, chrom) for p in paths)
    return time.perf_counter() - t0, tot


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", required=True, help="directory of per-cell .cz")
    ap.add_argument("--n-cells", type=int, default=200,
                    help="cold cells per (backend, setting) -- disjoint sets")
    ap.add_argument("--n-chunk-cells", type=int, default=30,
                    help="cells for the whole-chunk workload")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--chrom", default="chr7")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--backends", default="mmap-random,mmap-normal,read,pread,default")
    ap.add_argument("--local-copy-dir", default=None,
                    help="copy one cell here (e.g. /tmp, local disk) for workload C")
    ap.add_argument("--local-reps", type=int, default=300)
    args = ap.parse_args()

    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    files = sorted(glob.glob(os.path.join(os.path.expanduser(args.cells), "*.cz")))
    if not files:
        sys.exit("no .cz files in %s" % args.cells)
    random.Random(args.seed).shuffle(files)
    print("%d cells in %s; %d backends; chrom %s" % (len(files), args.cells,
                                                      len(backends), args.chrom))
    it = iter(files)

    def take(n):
        out = [next(it) for _ in range(n)]
        return out

    fmt = "%-12s %-18s %6s %9s %10s %10s"
    print("\n== A. sparse / many files (open + header + CZIX + chunk tail + 2 blocks)")
    print(fmt % ("backend", "state", "thr", "time(s)", "cells/s", "ms/cell"))
    for threads in (1, args.threads):
        for b in backends:
            paths = take(args.n_cells)
            for state in ("cold", "hot"):
                dt, _ = run(sparse_one, paths, b, args.chrom, threads)
                print(fmt % (b, state, threads, "%.2f" % dt,
                             "%.1f" % (len(paths) / dt), "%.2f" % (1000 * dt / len(paths))))

    print("\n== B. whole chunk: fetch_chunk_bytes(%s) per cell" % args.chrom)
    print(fmt % ("backend", "state", "thr", "time(s)", "cells/s", "MB/s(raw)"))
    for threads in (1, args.threads):
        for b in backends:
            paths = take(args.n_chunk_cells)
            for state in ("cold", "hot"):
                dt, tot = run(chunk_one, paths, b, args.chrom, threads)
                print(fmt % (b, state, threads, "%.2f" % dt,
                             "%.1f" % (len(paths) / dt), "%.0f" % (tot / dt / 1e6)))

    if args.local_copy_dir:
        src = take(1)[0]
        dst = os.path.join(args.local_copy_dir, "bench_local_io_%d.cz" % os.getpid())
        shutil.copyfile(src, dst)
        try:
            print("\n== C. pure overhead on local copy (%s, hot), workload A x %d"
                  % (args.local_copy_dir, args.local_reps))
            print(fmt % ("backend", "state", "thr", "time(s)", "opens/s", "ms/open"))
            for b in backends:
                sparse_one(dst, b, args.chrom)   # warm
                for threads in (1, args.threads):
                    dt, _ = run(sparse_one, [dst] * args.local_reps, b, args.chrom, threads)
                    print(fmt % (b, "hot", threads, "%.2f" % dt,
                                 "%.0f" % (args.local_reps / dt),
                                 "%.3f" % (1000 * dt / args.local_reps)))
        finally:
            os.unlink(dst)


if __name__ == "__main__":
    main()
