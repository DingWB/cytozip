#!/usr/bin/env python
"""Benchmark remote (HTTP Range) gene-level mC queries over many single-cell .cz.

Given a directory of per-cell ``.cz`` files (``mc, cov`` rows aligned to one
shared reference ``.cz``) served over HTTP, plus the reference and its
``CGN`` / ``CHN`` context index, fetch -- for every cell -- the methylation
level of a few genes (gene body +/- ``--flank`` bp) and return a
``cells x genes`` matrix.  Wall time and network traffic (requests, bytes
down / up) are recorded per phase so the cost of remote access can be judged.

Only the bytes actually needed are fetched:

* cell / reference / index files are opened with ONE suffix-range request
  (file size + CZIX chunk index in a single round trip) and a small header
  read;
* per chromosome chunk, the 10-byte chunk head is synthesised from the CZIX
  entry, the chunk tail (block offsets) is fetched with one exact range
  request, and the blocks covering the gene are fetched with one more;
* reference positions are located by bisecting the per-block
  ``first_coords`` array (no decompression), context-index IDs by a block-level
  binary search (delta blocks are self-contained), so the 1.4 GB reference
  and the 40-60 MB index files cost a few hundred KB per gene.

Example::

    python tests/bench_remote_genes.py \\
        --cell-dir https://neomorph.salk.edu/ftp/test_cz/ \\
        --cells   ~/test_cytozip/remote_bench/test_cz_cells.txt --n-cells 200 \\
        --reference https://neomorph.salk.edu/ftp/UCI4723.hg38.allc.cz \\
        --index-cgn https://neomorph.salk.edu/ftp/UCI4723.hg38.allc.cz.CGN.index \\
        --index-chn https://neomorph.salk.edu/ftp/UCI4723.hg38.allc.cz.CHN.index \\
        --genes FOXP2,DRD1,DRD2 --context CGN,CHN --flank 2000 \\
        --threads 16 --out ~/test_cytozip/remote_bench/run1

Outputs ``<out>.frac.tsv`` (mc/cov per cell x gene_context), ``<out>.mc.tsv``,
``<out>.cov.tsv``, ``<out>.nsites.tsv`` (covered sites), ``<out>.cells.tsv``
(per-cell timing / requests) and ``<out>.summary.json``.

``--reference`` / ``--index-*`` / cell entries may also be local paths, in
which case the same code path runs against local files (useful to compare
remote vs local, or to validate the remote result).
"""
import argparse
import bisect
import json
import os
import random
import re
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests

from cytozip.cz import (Reader, RemoteFile, _BLOCK_MAX_LEN, _VO_OFFSET_BITS,
                        _chunk_magic, _make_np_dtype)

# hg38 / GENCODE gene-body coordinates (1-based, inclusive). Override /
# extend with --gtf or --regions.
GENES_HG38 = {
    "FOXP2": ("chr7", 114086327, 114693772),
    "DRD1": ("chr5", 175440036, 175444182),
    "DRD2": ("chr11", 113409615, 113475398),
}

CTX_LABEL = {"CGN": "mCG", "CHN": "mCH", "ALL": "mC"}


def _is_url(p):
    return isinstance(p, str) and p.startswith(("http://", "https://"))


def _fmt_bytes(n):
    n = float(n)
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024 or u == "GB":
            return "%.1f %s" % (n, u)
        n /= 1024.0


# ---------------------------------------------------------------------------
# Traffic accounting
# ---------------------------------------------------------------------------
class Traffic:
    """Thread-safe request / byte counters for one category of files."""

    def __init__(self, name):
        self.name = name
        self.lock = threading.Lock()
        self.requests = 0
        self.bytes_down = 0      # response body + (approx.) response headers
        self.bytes_body = 0      # response body only (payload)
        self.bytes_up = 0        # approx. request line + headers
        self.time_in_http = 0.0  # summed over requests (overlaps across threads)
        self.max_latency = 0.0

    def add(self, down, body, up, dt):
        with self.lock:
            self.requests += 1
            self.bytes_down += down
            self.bytes_body += body
            self.bytes_up += up
            self.time_in_http += dt
            if dt > self.max_latency:
                self.max_latency = dt

    def snapshot(self):
        with self.lock:
            return {
                "requests": self.requests,
                "bytes_down": self.bytes_down,
                "bytes_body": self.bytes_body,
                "bytes_up": self.bytes_up,
                "http_time_sum_s": round(self.time_in_http, 3),
                "mean_latency_ms": round(1000.0 * self.time_in_http / self.requests, 1)
                if self.requests else None,
                "max_latency_ms": round(1000.0 * self.max_latency, 1),
            }


class CountingSession(requests.Session):
    """``requests.Session`` that tallies every request into a :class:`Traffic`
    (shared, thread-safe) and into per-instance counters (one instance per
    worker thread, so per-cell deltas can be read without locking)."""

    def __init__(self, traffic):
        super().__init__()
        self._traffic = traffic
        self.n = 0
        self.down = 0
        # identity: no transfer encoding, so len(content) == bytes on the wire
        self.headers.update({"Accept-Encoding": "identity", "Accept": "*/*",
                             "User-Agent": "cytozip-bench/1.0"})

    def request(self, method, url, **kw):
        t0 = time.perf_counter()
        resp = super().request(method, url, **kw)
        dt = time.perf_counter() - t0
        body = 0 if method.upper() == "HEAD" else len(resp.content)
        hdr_down = sum(len(k) + len(v) + 4 for k, v in resp.headers.items()) + 20
        req = resp.request
        hdr_up = (len(method) + len(url) + 12
                  + sum(len(k) + len(v) + 4 for k, v in req.headers.items()))
        for h in resp.history:   # redirects
            hdr_down += sum(len(k) + len(v) + 4 for k, v in h.headers.items()) + 20
            hdr_up += len(h.url) + 60
        self._traffic.add(body + hdr_down, body, hdr_up, dt)
        self.n += 1
        self.down += body + hdr_down
        return resp


# ---------------------------------------------------------------------------
# Exact-range remote file
# ---------------------------------------------------------------------------
class SegmentedRemoteFile(RemoteFile):
    """:class:`RemoteFile` variant with a multi-segment cache, suffix-range
    initialisation and explicit ``prefetch`` / ``inject``.

    * ``__init__`` issues ONE ``Range: bytes=-tail_bytes`` request: the
      ``Content-Range`` header gives the total size and the body already
      holds the CZIX chunk index + EOF marker, so ``Reader`` opens with a
      single extra (header) request instead of HEAD + header + tail.
    * ``read()`` serves from any cached segment; a miss fetches
      ``max(size, read_ahead)`` bytes from the current position.
    * ``prefetch(start, end)`` fetches exactly ``[start, end)`` once.
    * ``inject(start, data)`` seeds bytes known from metadata (chunk head).
    """

    def __init__(self, url, session, read_ahead=8 * 1024, tail_bytes=64 * 1024,
                 max_segments=512):
        self.url = url
        self._pos = 0
        self._cache_size = int(read_ahead)
        self._cache_start = -1
        self._cache = b""
        self._closed = False
        self._session = session
        self._range_headers_template = {}
        self._segs = []
        self._max_segments = max_segments
        resp = self._get_range("bytes=-%d" % int(tail_bytes))
        cr = resp.headers.get("Content-Range", "")
        if "/" not in cr:
            raise RuntimeError("no Content-Range in suffix-range reply for %s" % url)
        self._size = int(cr.rsplit("/", 1)[1])
        data = resp.content
        self._add_seg(self._size - len(data), data)

    def _get_range(self, rng):
        resp = self._session.get(self.url, headers={"Range": rng},
                                 allow_redirects=True)
        resp.raise_for_status()
        if resp.status_code != 206:
            raise RuntimeError("server ignored Range (%s) for %s"
                               % (resp.status_code, self.url))
        return resp

    def _add_seg(self, start, data):
        self._segs.append((start, data))
        if len(self._segs) > self._max_segments:
            del self._segs[0]

    def _find(self, pos, size):
        for s, d in self._segs:
            if s <= pos and pos + size <= s + len(d):
                o = pos - s
                return d[o:o + size]
        return None

    def inject(self, start, data):
        if self._find(start, len(data)) is None:
            self._add_seg(start, bytes(data))

    def prefetch(self, start, end):
        end = min(int(end), self._size)
        start = max(0, int(start))
        if end <= start or self._find(start, end - start) is not None:
            return 0
        resp = self._get_range("bytes=%d-%d" % (start, end - 1))
        self._add_seg(start, resp.content)
        return len(resp.content)

    def prefetch_multi(self, ranges):
        """Fetch several ``[start, end)`` spans with ONE multi-range request
        (``Range: bytes=a-b,c-d`` -- Apache requires no spaces) and cache the
        ``multipart/byteranges`` parts. Returns bytes fetched."""
        spans = []
        for s, e in ranges:
            s, e = max(0, int(s)), min(int(e), self._size)
            if e > s and self._find(s, e - s) is None:
                spans.append((s, e))
        if not spans:
            return 0
        spans.sort()
        merged = [list(spans[0])]
        for s, e in spans[1:]:
            if s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        if len(merged) == 1:
            return self.prefetch(*merged[0])
        rng = "bytes=" + ",".join("%d-%d" % (s, e - 1) for s, e in merged)
        resp = self._get_range(rng)
        total = 0
        for start, data in _parse_byteranges(resp):
            self._add_seg(start, data)
            total += len(data)
        return total

    def read(self, size=-1):
        self._check_open()
        if size < 0:
            size = self._size - self._pos
        size = min(size, self._size - self._pos)
        if size <= 0:
            return b""
        hit = self._find(self._pos, size)
        if hit is None and self._pos == 0 and self._segs and self._segs[-1][0] == 0:
            # Reader.read_header slurps 8 KB from offset 0; serve the injected
            # header template as a short read (the parse stops at header_size).
            hit = self._segs[-1][1]
        if hit is None:
            start = self._pos
            end = min(start + max(size, self._cache_size), self._size)
            resp = self._get_range("bytes=%d-%d" % (start, end - 1))
            data = resp.content
            self._add_seg(start, data)
            hit = data[:size]
        self._pos += len(hit)
        return hit

    def close(self):
        self._closed = True
        self._segs = []


_CR_RE = re.compile(rb"bytes (\d+)-(\d+)/(\d+|\*)", re.I)


def _parse_byteranges(resp):
    """Yield ``(start, data)`` for a 206 reply: either a single part
    (``Content-Range`` header) or ``multipart/byteranges``."""
    ct = resp.headers.get("Content-Type", "")
    body = resp.content
    if not ct.lower().startswith("multipart/byteranges"):
        m = _CR_RE.search(resp.headers.get("Content-Range", "").encode())
        if not m:
            raise RuntimeError("206 reply without Content-Range")
        yield int(m.group(1)), body
        return
    m = re.search(r'boundary="?([^";]+)"?', ct)
    if not m:
        raise RuntimeError("multipart/byteranges without boundary")
    delim = b"--" + m.group(1).encode()
    pos = 0
    while True:
        i = body.find(delim, pos)
        if i < 0:
            break
        i += len(delim)
        if body[i:i + 2] == b"--":
            break
        j = body.find(b"\r\n\r\n", i)
        if j < 0:
            raise RuntimeError("truncated multipart part headers")
        hm = _CR_RE.search(body[i:j])
        if not hm:
            raise RuntimeError("multipart part without Content-Range")
        a, b = int(hm.group(1)), int(hm.group(2))
        d0 = j + 4
        d1 = d0 + (b - a + 1)
        yield a, body[d0:d1]
        pos = d1


# ---------------------------------------------------------------------------
# cz helpers working on Reader internals (exact block access)
# ---------------------------------------------------------------------------
class CzHandle:
    """A ``Reader`` plus (for remote files) its :class:`SegmentedRemoteFile`.

    ``header_template`` (bytes of another file's header with the same layout)
    is injected before opening so no request is spent on the header: only
    ``total_size`` (bytes 8..16) differs between files and is patched from the
    size learned by the suffix-range request (``total_size = file size - 28``,
    the EOF marker)."""

    def __init__(self, path, session=None, read_ahead=8 * 1024, tail_bytes=64 * 1024,
                 header_template=None, local_io="pread"):
        self.path = path
        self._fh = None
        if _is_url(path):
            self.rf = SegmentedRemoteFile(path, session, read_ahead=read_ahead,
                                          tail_bytes=tail_bytes)
            if header_template is not None:
                hdr = bytearray(header_template)
                hdr[8:16] = struct.pack("<Q", self.rf.size - 28)
                self.rf.inject(0, bytes(hdr))
            self.r = Reader(None, fileobj=self.rf)
        elif local_io == "mmap":
            self.rf = None
            self.r = Reader(os.path.expanduser(path), io="mmap", mmap_advise="random")
        elif local_io == "read":
            # Plain buffered reads (the read() syscall releases the GIL).
            self.rf = None
            self._fh = open(os.path.expanduser(path), "rb", buffering=64 * 1024)
            self.r = Reader(None, fileobj=self._fh)
        else:
            # Reader's default local back-end (io="pread").
            self.rf = None
            self.r = Reader(os.path.expanduser(path), mmap_advise="random")
        r = self.r
        self.dt = _make_np_dtype(r.header["formats"], r.header["columns"])
        self.unit = self.dt.itemsize
        self.delta = bool(getattr(r, "_delta_cols", ()))
        self.rpb = _BLOCK_MAX_LEN // self.unit     # records / block (delta files)
        idx = getattr(r, "_raw_chunk_index", None)
        self.czix = idx if idx is not None else r.read_chunk_index()

    def close(self):
        self.r.close()
        if self._fh is not None:
            self._fh.close()

    def header_bytes(self):
        """Raw header bytes (remote files only; None if not cached)."""
        if self.rf is None:
            return None
        return self.rf._find(0, self.r.header["header_size"])

    # -- chunk metadata --------------------------------------------------
    def tail_len(self, dim):
        """Byte length of chunk ``dim``'s tail (data_len, nblocks, block
        offsets, optional first_coords, chunk-key strings)."""
        nblocks = self.czix[dim]["nblocks"]
        n = 16 + nblocks * 8
        if self.r.sort_col is not None:
            n += nblocks * self.r._sort_col_size
        return n + sum(1 + len(d.encode()) for d in dim)

    def load_chunk(self, dim):
        """``_load_chunk(jump=False)`` with the chunk head synthesised from the
        CZIX entry and the tail prefetched in one exact range request."""
        r = self.r
        info = self.czix[dim]
        start, size = info["start"], info["size"]
        if self.rf is not None:
            self.rf.inject(start, _chunk_magic + struct.pack("<Q", size))
            self.rf.prefetch(start + size, start + size + self.tail_len(dim))
        if not r._load_chunk(start, jump=False):
            raise RuntimeError("cannot load chunk %r of %s" % (dim, self.path))
        return info

    def n_rows(self):
        return self.r._chunk_data_len // self.unit

    # -- block geometry --------------------------------------------------
    def blocks_for_rows(self, abs0, abs1):
        """Block range ``(blk0, blk1)`` (inclusive) covering rows ``[abs0, abs1)``
        of the loaded chunk."""
        if self.delta:
            return abs0 // self.rpb, (abs1 - 1) // self.rpb
        return (abs0 * self.unit) // _BLOCK_MAX_LEN, (abs1 * self.unit - 1) // _BLOCK_MAX_LEN

    def block_span(self, blk0, blk1):
        """Compressed byte span ``[start, end)`` holding blocks ``blk0..blk1``."""
        r = self.r
        vos = r._chunk_block_1st_record_virtual_offsets
        start = vos[blk0] >> _VO_OFFSET_BITS
        if blk1 + 1 < len(vos):
            end = vos[blk1 + 1] >> _VO_OFFSET_BITS
        else:
            end = r._chunk_start_offset + r._chunk_size
        return start, end

    def prefetch_blocks(self, blk0, blk1):
        if self.rf is None:
            return 0
        return self.rf.prefetch(*self.block_span(blk0, blk1))

    def rows_from_blocks(self, blk0, blk1):
        """Decode blocks ``blk0..blk1`` -> ``(first_row, structured array)``."""
        r = self.r
        vos = r._chunk_block_1st_record_virtual_offsets
        parts = []
        for b in range(blk0, blk1 + 1):
            r._load_block(start_offset=vos[b] >> _VO_OFFSET_BITS, cache=False)
            parts.append(r._buffer)
        buf = parts[0] if len(parts) == 1 else b"".join(parts)
        if self.delta:
            arr = np.frombuffer(buf, dtype=self.dt, count=len(buf) // self.unit)
            return blk0 * self.rpb, arr
        base = blk0 * _BLOCK_MAX_LEN
        lead = (-base) % self.unit            # bytes of a record spilt from blk0-1
        arr = np.frombuffer(buf, dtype=self.dt, offset=lead,
                            count=(len(buf) - lead) // self.unit)
        return (base + lead) // self.unit, arr

    def rows(self, abs0, abs1):
        """Structured array of rows ``[abs0, abs1)`` of the loaded chunk,
        decompressing only the covering blocks (one range request remotely)."""
        blk0, blk1 = self.blocks_for_rows(abs0, abs1)
        self.prefetch_blocks(blk0, blk1)
        first, arr = self.rows_from_blocks(blk0, blk1)
        return arr[abs0 - first:abs1 - first]

    def first_record_value(self, b):
        """First record's first column of block ``b`` (one block decode)."""
        vos = self.r._chunk_block_1st_record_virtual_offsets
        return self.r._seek_and_read_1record(vos[b])[0]


def resolve_region_rows(ref, chrom, start, end):
    """Reference rows for ``[start, end]`` (1-based inclusive positions) ->
    ``(abs0, abs1, pos)`` with ``[abs0, abs1)`` 0-based half-open rows."""
    dim = (chrom,)
    if dim not in ref.czix:
        raise KeyError("chromosome %r not in reference" % chrom)
    ref.load_chunk(dim)
    r = ref.r
    fc = r._chunk_block_first_coords
    if fc:
        b0 = max(bisect.bisect_right(fc, start) - 1, 0)
        b1 = max(bisect.bisect_right(fc, end) - 1, 0)
    else:   # no sort_col index: block-level binary search on first records
        n = len(r._chunk_block_1st_record_virtual_offsets)
        b0 = _bisect_blocks(ref, 0, n, start)
        b1 = _bisect_blocks(ref, b0, n, end)
    ref.prefetch_blocks(b0, b1)
    first, arr = ref.rows_from_blocks(b0, b1)
    pos_name = r.header["columns"][r.sort_col if r.sort_col is not None else 0]
    pos = arr[pos_name]
    lo = int(np.searchsorted(pos, start, side="left"))
    hi = int(np.searchsorted(pos, end, side="right"))
    return first + lo, first + hi, pos[lo:hi].astype(np.int64)


def _bisect_blocks(h, lo, hi, value, guess=None):
    """Last block in ``[lo, hi)`` whose first record is ``<= value`` (``lo`` if
    none). Each probe decodes one block, so with ``guess`` (an interpolated
    block number) a galloping search narrows the range in a few probes before
    the final bisection."""
    if hi - lo <= 1:
        return lo
    first = h.first_record_value
    # invariant: block ``lo`` is accepted (or is the floor), ``hi`` is rejected
    if guess is not None:
        g = min(max(int(guess), lo), hi - 1)
        step = 1
        if first(g) <= value:
            lo = g
            while lo + step < hi:
                if first(lo + step) <= value:
                    lo += step
                    step *= 2
                else:
                    hi = lo + step
                    break
        else:
            hi = g
            while hi - step > lo:
                if first(hi - step) <= value:
                    lo = hi - step
                    break
                hi -= step
                step *= 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if first(mid) <= value:
            lo = mid
        else:
            hi = mid
    return lo


def resolve_index_rows(ix, chrom, abs0, abs1, n_ref_rows):
    """0-based reference rows of the context index inside ``[abs0, abs1)``.
    Index files store sorted 1-based IDs (delta, record-aligned blocks);
    ``n_ref_rows`` is the reference chromosome's row count."""
    dim = (chrom,)
    if dim not in ix.czix:
        return np.empty(0, np.int64)
    ix.load_chunk(dim)
    n = len(ix.r._chunk_block_1st_record_virtual_offsets)
    if n == 0:
        return np.empty(0, np.int64)
    # IDs are ~uniform along the chromosome: interpolate the expected rank of
    # a row among the n_ids index entries to guess its block.
    n_ids = ix.n_rows()
    per_block = ix.rpb if ix.delta else max(1, n_ids // n)

    def _guess(row):
        return (row * n_ids // max(n_ref_rows, 1)) // per_block

    b0 = _bisect_blocks(ix, 0, n, abs0 + 1, guess=_guess(abs0))
    b1 = _bisect_blocks(ix, b0, n, abs1, guess=_guess(abs1))
    ix.prefetch_blocks(b0, b1)
    first, arr = ix.rows_from_blocks(b0, b1)
    ids = arr[ix.dt.names[0]].astype(np.int64)
    lo = int(np.searchsorted(ids, abs0 + 1, side="left"))
    hi = int(np.searchsorted(ids, abs1, side="right"))
    return ids[lo:hi] - 1


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def load_gene_regions(args):
    """-> list of (name, chrom, start, end) gene bodies (1-based inclusive)."""
    if args.regions:
        out = []
        with open(os.path.expanduser(args.regions)) as fh:
            for line in fh:
                if not line.strip() or line.startswith("#"):
                    continue
                f = line.split()
                name = f[3] if len(f) > 3 else "%s:%s-%s" % (f[0], f[1], f[2])
                out.append((name, f[0], int(f[1]), int(f[2])))
        return out
    wanted = [g.strip() for g in args.genes.split(",") if g.strip()]
    table = dict(GENES_HG38)
    if args.gtf:
        pat = re.compile(r'gene_name "([^"]+)"')
        opener = __import__("gzip").open if args.gtf.endswith(".gz") else open
        with opener(os.path.expanduser(args.gtf), "rt") as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                f = line.rstrip("\n").split("\t")
                if len(f) < 9 or f[2] != "gene":
                    continue
                m = pat.search(f[8])
                if m and m.group(1) in wanted:
                    table[m.group(1)] = (f[0], int(f[3]), int(f[4]))
    missing = [g for g in wanted if g not in table]
    if missing:
        sys.exit("unknown gene(s) %s: pass --gtf or --regions" % missing)
    return [(g,) + table[g] for g in wanted]


def load_cells(args, out_prefix):
    """-> list of (cell_id, path_or_url)."""
    base = args.cell_dir.rstrip("/") + "/" if args.cell_dir else ""
    names = None
    if args.cells:
        p = os.path.expanduser(args.cells)
        if os.path.isdir(p):
            names = sorted(f for f in os.listdir(p) if f.endswith(".cz"))
            base = p.rstrip("/") + "/"
        else:
            with open(p) as fh:
                names = [l.strip().split()[0] for l in fh
                         if l.strip() and not l.startswith("#")]
    else:
        cache = args.listing_cache or (out_prefix + ".cell_listing.txt")
        if os.path.exists(cache):
            with open(cache) as fh:
                names = [l.strip() for l in fh if l.strip()]
            print("[cells] %d entries from cached listing %s" % (len(names), cache))
        elif _is_url(base):
            print("[cells] fetching directory listing %s (can be slow for "
                  "large directories)..." % base)
            t0 = time.perf_counter()
            resp = requests.get(base, timeout=1800)
            resp.raise_for_status()
            names = re.findall(r'href="([^"?/]+\.cz)"', resp.text)
            print("[cells] listing: %d files, %.1f s, %s" % (
                len(names), time.perf_counter() - t0, _fmt_bytes(len(resp.content))))
            with open(cache, "w") as fh:
                fh.write("\n".join(names) + "\n")
        else:
            names = sorted(f for f in os.listdir(os.path.expanduser(base))
                           if f.endswith(".cz"))
    if args.sample and args.n_cells and args.n_cells < len(names):
        random.Random(args.seed).shuffle(names)
    if args.n_cells:
        names = names[:args.n_cells]
    cells = []
    for n in names:
        path = n if (_is_url(n) or os.path.isabs(os.path.expanduser(n))) else base + n
        cid = os.path.basename(n)
        cells.append((cid[:-3] if cid.endswith(".cz") else cid, path))
    return cells


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell-dir", default="https://neomorph.salk.edu/ftp/test_cz/",
                    help="HTTP directory (or local dir) holding per-cell .cz")
    ap.add_argument("--cells", default=None,
                    help="text file of cell file names / URLs (one per line), or a "
                         "local directory; default: list --cell-dir")
    ap.add_argument("--listing-cache", default=None,
                    help="where to cache the fetched directory listing")
    ap.add_argument("--n-cells", type=int, default=100,
                    help="use only the first N cells (0 = all)")
    ap.add_argument("--sample", action="store_true",
                    help="pick --n-cells cells at random instead of the first N")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reference",
                    default="https://neomorph.salk.edu/ftp/UCI4723.hg38.allc.cz")
    ap.add_argument("--index-cgn",
                    default="https://neomorph.salk.edu/ftp/UCI4723.hg38.allc.cz.CGN.index")
    ap.add_argument("--index-chn",
                    default="https://neomorph.salk.edu/ftp/UCI4723.hg38.allc.cz.CHN.index")
    ap.add_argument("--genes", default="FOXP2,DRD1,DRD2")
    ap.add_argument("--gtf", default=None, help="GTF to look up --genes coordinates")
    ap.add_argument("--regions", default=None,
                    help="BED-like file: chrom start end [name] (1-based inclusive)")
    ap.add_argument("--flank", type=int, default=2000)
    ap.add_argument("--context", default="CGN",
                    help="CGN, CHN, ALL (no index) or a comma list, e.g. CGN,CHN")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--read-ahead", type=int, default=8 * 1024,
                    help="read-ahead bytes for cache-miss reads on cell files")
    ap.add_argument("--ref-read-ahead", type=int, default=64 * 1024,
                    help="read-ahead bytes for reference / index files")
    ap.add_argument("--tail-bytes", type=int, default=64 * 1024,
                    help="suffix-range size used to open a file (must cover CZIX)")
    ap.add_argument("--no-share-header", action="store_true",
                    help="read every cell's header (default: read it once and "
                         "reuse it, saving one request + one cold disk read per cell)")
    ap.add_argument("--local-io", choices=["pread", "read", "mmap"], default="pread",
                    help="how LOCAL cell files are read: the Reader default "
                         "(os.pread, GIL released during I/O), buffered read(), "
                         "or the legacy mmap back-end (Reader(io='mmap'))")
    ap.add_argument("--merge", choices=["off", "multi", "full"], default="multi",
                    help="how per-cell reads are batched. off: one request per "
                         "read (header, CZIX, chunk tail + blocks per chromosome; "
                         "~8 requests / 50 KB per cell). multi: CZIX, then all "
                         "chunk tails in ONE multi-range request, then all block "
                         "spans in ONE multi-range request (3 requests / 50 KB). "
                         "full: like multi but tail + blocks of a chromosome are "
                         "read as one sequential span starting at an estimated "
                         "block offset (2 requests, but ~0.5-1 MB per cell)")
    ap.add_argument("--margin", type=float, default=0.08,
                    help="full mode: safety margin for the estimated block offset, "
                         "as a fraction of the chunk's compressed size")
    ap.add_argument("--margin-bytes", type=int, default=16 * 1024,
                    help="full mode: minimum safety margin in bytes")
    ap.add_argument("--verify", type=int, default=0,
                    help="re-compute the first N cells from whole-chunk downloads "
                         "and assert equality (slow: ~1 MB per cell x chrom)")
    ap.add_argument("--out", required=True, help="output prefix")
    args = ap.parse_args()

    out_prefix = os.path.expanduser(args.out)
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    contexts = [c.strip().upper() for c in args.context.split(",") if c.strip()]
    for c in contexts:
        if c not in ("CGN", "CHN", "ALL"):
            sys.exit("unknown context %r" % c)
    index_paths = {"CGN": args.index_cgn, "CHN": args.index_chn, "ALL": None}

    traffic = {k: Traffic(k) for k in ("reference", "index", "cells", "verify")}
    summary = {"args": vars(args), "phases": {}}
    T0 = time.perf_counter()

    # ---- cells -----------------------------------------------------------
    t0 = time.perf_counter()
    cells = load_cells(args, out_prefix)
    summary["phases"]["list_cells_s"] = round(time.perf_counter() - t0, 3)
    print("[cells] %d cells" % len(cells))

    # ---- gene regions -> reference rows / index rows ---------------------
    genes = load_gene_regions(args)
    t0 = time.perf_counter()
    ref = CzHandle(args.reference, CountingSession(traffic["reference"]),
                   read_ahead=args.ref_read_ahead, tail_bytes=args.tail_bytes)
    regions = []     # dicts with gene, chrom, abs0, abs1, n_ref_rows, pos
    for name, chrom, gs, ge in genes:
        s, e = max(1, gs - args.flank), ge + args.flank
        abs0, abs1, pos = resolve_region_rows(ref, chrom, s, e)
        regions.append({"gene": name, "chrom": chrom, "start": s, "end": e,
                        "abs0": abs0, "abs1": abs1, "n_ref_rows": ref.n_rows(),
                        "pos": pos})
        print("[ref] %-6s %s:%d-%d -> rows [%d, %d) = %d cytosines" % (
            name, chrom, s, e, abs0, abs1, abs1 - abs0))
    ref.close()
    summary["phases"]["reference_s"] = round(time.perf_counter() - t0, 3)
    summary["traffic_reference"] = traffic["reference"].snapshot()
    print("[ref] %.2f s, %d requests, %s down" % (
        summary["phases"]["reference_s"], traffic["reference"].requests,
        _fmt_bytes(traffic["reference"].bytes_down)))

    t0 = time.perf_counter()
    # tasks: one per (region, context) -> local row selection within [abs0, abs1)
    tasks = []
    ix_handles = {}
    for ctx in contexts:
        if ctx != "ALL" and ctx not in ix_handles:
            ix_handles[ctx] = CzHandle(index_paths[ctx],
                                       CountingSession(traffic["index"]),
                                       read_ahead=args.ref_read_ahead,
                                       tail_bytes=args.tail_bytes)
        for reg in regions:
            if ctx == "ALL":
                sel_local = None
                n_sites = reg["abs1"] - reg["abs0"]
            else:
                rows = resolve_index_rows(ix_handles[ctx], reg["chrom"],
                                          reg["abs0"], reg["abs1"],
                                          reg["n_ref_rows"])
                sel_local = rows - reg["abs0"]
                n_sites = int(rows.size)
            col = "%s_%s" % (reg["gene"], CTX_LABEL[ctx])
            tasks.append({"col": col, "ctx": ctx, "n_sites": n_sites,
                          "sel_local": sel_local, **reg})
            print("[index] %-12s %d %s sites in region" % (col, n_sites, ctx))
    for h in ix_handles.values():
        h.close()
    summary["phases"]["index_s"] = round(time.perf_counter() - t0, 3)
    summary["traffic_index"] = traffic["index"].snapshot()
    print("[index] %.2f s, %d requests, %s down" % (
        summary["phases"]["index_s"], traffic["index"].requests,
        _fmt_bytes(traffic["index"].bytes_down)))
    # group tasks by chromosome so each cell chunk is loaded once
    by_chrom = {}
    for t in tasks:
        by_chrom.setdefault(t["chrom"], []).append(t)
    cols = [t["col"] for t in tasks]
    col_idx = {c: i for i, c in enumerate(cols)}

    # ---- per-cell workers ------------------------------------------------
    tls = threading.local()
    shared = {"header": None, "misses": 0, "est_err": []}
    shared_lock = threading.Lock()
    chrom_rows = {chrom: (min(t["abs0"] for t in ts), max(t["abs1"] for t in ts))
                  for chrom, ts in by_chrom.items()}

    def _session():
        s = getattr(tls, "session", None)
        if s is None:
            s = tls.session = CountingSession(traffic["cells"])
        return s

    def process_cell(cell):
        cid, path = cell
        sess = _session() if _is_url(path) else None
        n_before = sess.n if sess else 0
        d_before = sess.down if sess else 0
        t_start = time.perf_counter()
        tmpl = None if args.no_share_header else shared["header"]
        h = CzHandle(path, sess, read_ahead=args.read_ahead, tail_bytes=args.tail_bytes,
                     header_template=tmpl, local_io=args.local_io)
        if tmpl is None and h.rf is not None and not args.no_share_header:
            hb = h.header_bytes()
            if hb is not None:
                with shared_lock:
                    if shared["header"] is None:
                        shared["header"] = hb
        t_open = time.perf_counter() - t_start
        r = h.r
        names = r.header["columns"]
        mc_name, cov_name = names[0], names[-1]
        mc = np.zeros(len(cols), np.int64)
        cov = np.zeros(len(cols), np.int64)
        nsites = np.zeros(len(cols), np.int64)
        todo = [(chrom, ts) for chrom, ts in by_chrom.items() if (chrom,) in h.czix]
        remote = h.rf is not None
        mode = args.merge if remote else "off"
        if mode == "full":
            # One multi-range request: for every chromosome read from the
            # estimated compressed offset of the first needed block (linear
            # in blk0/nblocks, minus a margin) through the chunk tail.
            spans = []
            for chrom, ts in todo:
                dim = (chrom,)
                info = h.czix[dim]
                start, size, nblocks = info["start"], info["size"], info["nblocks"]
                abs0, abs1 = chrom_rows[chrom]
                blk0, _ = h.blocks_for_rows(abs0, abs1)
                margin = max(args.margin_bytes, int(size * args.margin))
                est = start + (size * blk0) // max(nblocks, 1) - margin
                spans.append((max(start, est), start + size + h.tail_len(dim)))
            h.rf.prefetch_multi(spans)
        elif mode == "multi":
            # all chunk tails in one request ...
            spans = []
            for chrom, ts in todo:
                dim = (chrom,)
                info = h.czix[dim]
                t0_ = info["start"] + info["size"]
                spans.append((t0_, t0_ + h.tail_len(dim)))
            h.rf.prefetch_multi(spans)
            # ... then all block spans in one request
            spans = []
            for chrom, ts in todo:
                h.load_chunk((chrom,))
                blk0, blk1 = h.blocks_for_rows(*chrom_rows[chrom])
                spans.append(h.block_span(blk0, blk1))
            h.rf.prefetch_multi(spans)
        n_mid = sess.n if sess else 0
        for chrom, ts in todo:
            dim = (chrom,)
            h.load_chunk(dim)
            if h.n_rows() != ts[0]["n_ref_rows"]:
                raise ValueError("%s: %s has %d rows, reference %d (not aligned)"
                                 % (cid, chrom, h.n_rows(), ts[0]["n_ref_rows"]))
            abs0, abs1 = chrom_rows[chrom]
            if mode == "full":
                # how far off was the linear estimate? (for tuning --margin)
                info = h.czix[dim]
                blk0, _ = h.blocks_for_rows(abs0, abs1)
                vos = h.r._chunk_block_1st_record_virtual_offsets
                actual = (vos[blk0] >> _VO_OFFSET_BITS) - info["start"]
                est = (info["size"] * blk0) // max(info["nblocks"], 1)
                with shared_lock:
                    shared["est_err"].append((actual - est) / float(info["size"]))
            # one block-range read per chromosome, shared by all regions on it
            arr = h.rows(abs0, abs1)
            for t in ts:
                sub = arr[t["abs0"] - abs0:t["abs1"] - abs0]
                if t["sel_local"] is not None:
                    sub = sub[t["sel_local"]]
                j = col_idx[t["col"]]
                c = sub[cov_name]
                mc[j] = int(sub[mc_name].sum())
                cov[j] = int(c.sum())
                nsites[j] = int(np.count_nonzero(c))
        if sess and mode != "off" and sess.n > n_mid:
            with shared_lock:      # prefetch did not cover -> extra request(s)
                shared["misses"] += sess.n - n_mid
        h.close()
        dt = time.perf_counter() - t_start
        return {"cell": cid, "mc": mc, "cov": cov, "nsites": nsites,
                "time_s": dt, "open_s": t_open,
                "requests": (sess.n - n_before) if sess else 0,
                "bytes_down": (sess.down - d_before) if sess else 0}

    # open the first cell alone so its header can be shared by the others
    if not args.no_share_header and cells and _is_url(cells[0][1]):
        first = CzHandle(cells[0][1], CountingSession(traffic["cells"]),
                         read_ahead=args.read_ahead, tail_bytes=args.tail_bytes)
        shared["header"] = first.header_bytes()
        first.close()

    print("[cells] querying %d cells x %d columns with %d threads ..." % (
        len(cells), len(cols), args.threads))
    t0 = time.perf_counter()
    results, errors = {}, {}
    done = 0
    report_every = max(1, min(500, len(cells) // 10 or 1))
    with ThreadPoolExecutor(max_workers=max(1, args.threads)) as ex:
        futs = {ex.submit(process_cell, c): c for c in cells}
        for fut in as_completed(futs):
            cid = futs[fut][0]
            try:
                results[cid] = fut.result()
            except Exception as e:   # keep going; report at the end
                errors[cid] = "%s: %s" % (type(e).__name__, e)
            done += 1
            if done % report_every == 0 or done == len(cells):
                el = time.perf_counter() - t0
                tr = traffic["cells"]
                print("  %6d/%d cells  %.1f s  (%.2f cells/s)  %d req  %s down" % (
                    done, len(cells), el, done / el, tr.requests,
                    _fmt_bytes(tr.bytes_down)))
    cells_s = time.perf_counter() - t0
    summary["phases"]["cells_s"] = round(cells_s, 3)
    summary["traffic_cells"] = traffic["cells"].snapshot()

    # ---- write matrices --------------------------------------------------
    order = [c for c, _ in cells]
    n = len(order)
    MC = np.full((n, len(cols)), -1, np.int64)
    COV = np.full((n, len(cols)), -1, np.int64)
    NS = np.full((n, len(cols)), -1, np.int64)
    percell = []
    for i, cid in enumerate(order):
        res = results.get(cid)
        if res is None:
            percell.append((cid, "NA", "NA", "NA", "NA", errors.get(cid, "")))
            continue
        MC[i], COV[i], NS[i] = res["mc"], res["cov"], res["nsites"]
        percell.append((cid, "%.3f" % res["time_s"], "%.3f" % res["open_s"],
                        res["requests"], res["bytes_down"], ""))
    with np.errstate(divide="ignore", invalid="ignore"):
        FRAC = np.where(COV > 0, MC / np.maximum(COV, 1), np.nan)
    FRAC[MC < 0] = np.nan

    def _write(name, M, fmt):
        p = "%s.%s.tsv" % (out_prefix, name)
        with open(p, "w") as fh:
            fh.write("cell\t" + "\t".join(cols) + "\n")
            for i, cid in enumerate(order):
                fh.write(cid + "\t" + "\t".join(fmt(v) for v in M[i]) + "\n")
        return p

    paths = [
        _write("frac", FRAC, lambda v: "NA" if np.isnan(v) else "%.4f" % v),
        _write("mc", MC, lambda v: "NA" if v < 0 else str(int(v))),
        _write("cov", COV, lambda v: "NA" if v < 0 else str(int(v))),
        _write("nsites", NS, lambda v: "NA" if v < 0 else str(int(v))),
    ]
    p = out_prefix + ".cells.tsv"
    with open(p, "w") as fh:
        fh.write("cell\ttime_s\topen_s\trequests\tbytes_down\terror\n")
        for row in percell:
            fh.write("\t".join(str(x) for x in row) + "\n")
    paths.append(p)

    # ---- optional verification against whole-chunk downloads -------------
    if args.verify:
        t0 = time.perf_counter()
        bad = 0
        vs = CountingSession(traffic["verify"])
        for cid, path in cells[:args.verify]:
            if cid not in results:
                continue
            h = CzHandle(path, vs, read_ahead=2 * 1024 * 1024, tail_bytes=args.tail_bytes)
            names = h.r.header["columns"]
            for t in tasks:
                dim = (t["chrom"],)
                raw = h.r.fetch_chunk_bytes(dim)
                arr = np.frombuffer(raw, dtype=h.dt)[t["abs0"]:t["abs1"]]
                if t["sel_local"] is not None:
                    arr = arr[t["sel_local"]]
                j = col_idx[t["col"]]
                exp = (int(arr[names[0]].sum()), int(arr[names[-1]].sum()))
                got = (int(results[cid]["mc"][j]), int(results[cid]["cov"][j]))
                if exp != got:
                    bad += 1
                    print("[verify] MISMATCH %s %s: got %s expected %s" % (
                        cid, t["col"], got, exp))
            h.close()
        summary["phases"]["verify_s"] = round(time.perf_counter() - t0, 3)
        summary["verify"] = {"cells": min(args.verify, len(cells)), "mismatches": bad}
        summary["traffic_verify"] = traffic["verify"].snapshot()
        print("[verify] %d cells, %d mismatches (%s downloaded)" % (
            min(args.verify, len(cells)), bad, _fmt_bytes(traffic["verify"].bytes_down)))

    # ---- summary ---------------------------------------------------------
    total_s = time.perf_counter() - T0
    main_traffic = [traffic[k] for k in ("reference", "index", "cells")]
    tot_req = sum(t.requests for t in main_traffic)
    tot_down = sum(t.bytes_down for t in main_traffic)
    tot_up = sum(t.bytes_up for t in main_traffic)
    ok = len(results)
    times = np.array([r["time_s"] for r in results.values()]) if ok else np.zeros(0)
    summary.update({
        "n_cells": n, "n_ok": ok, "n_failed": len(errors),
        "columns": cols,
        "regions": [{k: v for k, v in t.items() if k not in ("sel_local", "pos")}
                    for t in tasks],
        "total_wall_s": round(total_s, 3),
        "total_requests": tot_req,
        "total_bytes_down": tot_down,
        "total_bytes_up": tot_up,
        "per_cell": {
            "wall_s_per_cell_effective": round(cells_s / max(ok, 1), 4),
            "cells_per_s": round(ok / cells_s, 3) if cells_s else None,
            "mean_time_s": round(float(times.mean()), 3) if ok else None,
            "median_time_s": round(float(np.median(times)), 3) if ok else None,
            "p95_time_s": round(float(np.percentile(times, 95)), 3) if ok else None,
            "requests": round(traffic["cells"].requests / max(ok, 1), 2),
            "bytes_down": round(traffic["cells"].bytes_down / max(ok, 1)),
        },
        "errors": errors,
        "outputs": paths,
    })
    if args.merge != "off":
        summary["merge"] = {"mode": args.merge,
                            "prefetch_misses_extra_requests": shared["misses"]}
        if shared["est_err"]:
            ee = np.array(shared["est_err"])
            summary["merge"].update({
                "block_offset_estimate_error_frac": {
                    "min": round(float(ee.min()), 4), "max": round(float(ee.max()), 4),
                    "p1": round(float(np.percentile(ee, 1)), 4),
                    "p99": round(float(np.percentile(ee, 99)), 4)},
                "margin_frac": args.margin, "margin_bytes": args.margin_bytes})
    with open(out_prefix + ".summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=str)

    print("\n==== remote gene query benchmark ====")
    print("cells: %d (ok %d, failed %d)   columns: %s" % (n, ok, len(errors), ", ".join(cols)))
    print("threads: %d   flank: %d bp" % (args.threads, args.flank))
    print("%-10s %8s %10s %12s %12s %10s" % ("phase", "time(s)", "requests", "down", "up", "ms/req"))
    for k, ph in (("reference", "reference_s"), ("index", "index_s"), ("cells", "cells_s")):
        t = traffic[k]
        print("%-10s %8.2f %10d %12s %12s %10s" % (
            k, summary["phases"][ph], t.requests, _fmt_bytes(t.bytes_down),
            _fmt_bytes(t.bytes_up), t.snapshot()["mean_latency_ms"]))
    print("%-10s %8.2f %10d %12s %12s" % ("TOTAL", total_s, tot_req,
                                          _fmt_bytes(tot_down), _fmt_bytes(tot_up)))
    if ok:
        pc = summary["per_cell"]
        print("per cell : %.3f s wall (%.2f cells/s with %d threads); "
              "%.3f s median / %.3f s p95 per-cell latency; %.1f requests; %s down"
              % (pc["wall_s_per_cell_effective"], pc["cells_per_s"], args.threads,
                 pc["median_time_s"], pc["p95_time_s"], pc["requests"],
                 _fmt_bytes(pc["bytes_down"])))
    if "merge" in summary:
        m = summary["merge"]
        msg = "merge    : mode=%s; %d extra request(s) from prefetch misses" % (
            m["mode"], m["prefetch_misses_extra_requests"])
        if "block_offset_estimate_error_frac" in m:
            e = m["block_offset_estimate_error_frac"]
            msg += "; block-offset estimate error %.3f..%.3f of chunk size (margin %.3f / %d B)" % (
                e["min"], e["max"], m["margin_frac"], m["margin_bytes"])
        print(msg)
    print("outputs  : %s.{frac,mc,cov,nsites,cells}.tsv, %s.summary.json" % (out_prefix, out_prefix))
    if errors:
        print("errors (%d):" % len(errors))
        for cid, msg in list(errors.items())[:10]:
            print("  %s: %s" % (cid, msg))


if __name__ == "__main__":
    main()
