"""Cohort index (``.czi``): a sidecar that caches the metadata of one
``catcz``'d ``.cz`` or of a whole directory of per-cell ``.cz`` files.

Why
---
Opening a ``.cz`` costs 2 reads (header + CZIX) and every chunk costs one
more (its tail: block offsets). For a cohort of 12k cells queried at a gene
that is 12k x (open + 1 tail read) of *tiny* scattered reads -- on a parallel
file system or over HTTP that dominates (see ``dev.md`` "Read-count
discipline"). The ``.czi`` keeps all of it in one place:

* the header bytes and the CZIX entries of every source file, so a
  :class:`~cytozip.cz.Reader` is constructed with **zero I/O** (the data file
  is opened lazily on the first block read);
* every chunk's block table (block virtual offsets + optional
  ``first_coords``), stored **chromosome-major** and contiguous, so the block
  tables of *all cells* for one chromosome are a single sequential read.

The ``.cz`` files themselves are never modified; a missing or stale ``.czi``
(source size / mtime changed) is simply ignored or rebuilt.

Layout (little-endian)::

    "CZI\\x02" | json_len (uint32) | arrays_pos, headers_pos, blocks_pos (3 x uint64) |
    json (utf-8) | pad to 8 |
    arrays region  : src int32[N], start/size/data_len/nblocks int64[N],
                     blk_off int64[N+1] (cumulative nblocks), first_start
                     int64[N], first_fc int64[N], dim codes int32[N] per dim
    headers region : concatenated header bytes of the sources
    blocks region  : one *compressed* block-table region per first-dim value
                     (chromosome): zlib streams of
                       vos deltas   uint32[nblocks]  (block start offset minus
                                                      the previous block's, 0
                                                      for a chunk's first block)
                       within       uint32[nblocks]  (low 20 bits of the vos)
                       fc deltas    int64[nblocks]   (first_coords, same scheme;
                                                      only with a sort column)
                     ``regions`` in the json gives each stream's offset/length.

Rows of the chunk table are sorted by (first chunk dim in order of first
appearance, then source order, then original order), so
``dim0_ranges[value] = (row0, row1)`` is a contiguous slice and a
chromosome's block tables are one contiguous (compressed) read. The raw
tables are ~8 B per block (112 M blocks = 0.9 GB for a 12k-cell cohort);
delta coding + deflate brings them to ~2 B per block, and a chromosome is
reconstructed with one vectorised ``cumsum``.
"""
import glob
import io
import json
import os
import struct
import sys
import tempfile
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from loguru import logger

from .cz import (Reader, RemoteFile, _struct_B, _VO_OFFSET_BITS,
                 _VO_OFFSET_MASK, pd)

_MAGIC = b"CZI\x02"
_VERSION = 2
CZI_SUFFIX = ".czi"
_ZLIB_LEVEL = 5
DIR_CZI_NAME = "cohort.czi"

# Process-wide cache of loaded indexes (shared by every Reader / loader that
# opens the same cohort), keyed by (czi path, czi size, czi mtime_ns).
_LOADED = {}
_LOADED_LOCK = threading.Lock()


def czi_path_for(path):
    """Default ``.czi`` location: ``X.cz.czi`` for a file, ``dir/cohort.czi``
    for a directory."""
    path = os.path.abspath(os.path.expanduser(path))
    if os.path.isdir(path):
        return os.path.join(path, DIR_CZI_NAME)
    return path + CZI_SUFFIX


def auto_czi_enabled():
    """``CYTOZIP_AUTO_CZI=0`` disables automatic creation of ``.czi`` files
    (auto-*loading* of an existing index stays on)."""
    return os.environ.get("CYTOZIP_AUTO_CZI", "1") not in ("0", "false", "False", "no")


def _stat(path):
    st = os.stat(path)
    return {"path": path, "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}


class _EntryCollector:
    """Accumulates chunk entries while block tables are spooled to per-dim0
    temp files (so a 300k-chunk cohort never holds ~1 GB of tables in RAM).
    Used by :meth:`CohortIndex.build_from_entries` and ``Writer.catcz``."""

    def __init__(self, tmp_dir=None):
        self.tmp_dir = tempfile.mkdtemp(prefix="czi_", dir=tmp_dir)
        self._files = {}          # dim0 value -> open temp file
        self._dim0_order = []     # first-appearance order of dim0 values
        self.entries = []         # (src, dims, start, size, data_len, nblocks, bt_len)
        self._lock = threading.Lock()

    def add(self, src, dims, start, size, data_len, nblocks, vos_bytes, fc_bytes=b""):
        dims = tuple(dims)
        with self._lock:
            fh = self._files.get(dims[0])
            if fh is None:
                fh = self._files[dims[0]] = open(
                    os.path.join(self.tmp_dir, "%d.bt" % len(self._dim0_order)), "wb")
                self._dim0_order.append(dims[0])
            fh.write(vos_bytes)
            if fc_bytes:
                fh.write(fc_bytes)
            self.entries.append((int(src), dims, int(start), int(size), int(data_len),
                                 int(nblocks), len(vos_bytes) + len(fc_bytes)))

    def iter_block_tables(self):
        """Yield ``(dim0, path_of_tempfile)`` in dim0 first-appearance order."""
        for i, d0 in enumerate(self._dim0_order):
            yield d0, os.path.join(self.tmp_dir, "%d.bt" % i)

    def close(self):
        for fh in self._files.values():
            fh.close()
        self._files = {}

    def cleanup(self):
        self.close()
        for i in range(len(self._dim0_order)):
            try:
                os.unlink(os.path.join(self.tmp_dir, "%d.bt" % i))
            except OSError:
                pass
        try:
            os.rmdir(self.tmp_dir)
        except OSError:
            pass


class CohortIndex:
    """In-memory view of a ``.czi`` (see module docstring)."""

    def __init__(self):
        self.path = None
        self.kind = None            # "file" (one catcz'd .cz) or "files" (per-cell dir)
        self.sources = []           # [{"path", "size", "mtime_ns"}]
        self.headers = []           # header bytes per source
        self.chunk_dims = []
        self.sort_col_fmt = None
        self.sort_col_size = 0
        self.n_chunks = 0
        self.src = None             # int32[N]
        self.start = self.size = self.data_len = self.nblocks = None   # int64[N]
        self.blk_off = None         # int64[N+1]: cumulative nblocks (block index space)
        self.first_start = None     # int64[N]: file offset of each chunk's first block
        self.first_fc = None        # int64[N]: first_coords of each chunk's first block (0 if none)
        self.regions = {}           # dim0 value -> {"vos":[pos,len], "within":[pos,len], "fc":[pos,len]|None}
        self.dim_codes = []         # per chunk dim: int32[N]
        self.dim_values = []        # per chunk dim: list[str]
        self.dim0_ranges = {}       # value -> (row0, row1)
        self._blocks_pos = 0
        self._fd = -1
        self._fd_lock = threading.Lock()
        self._src_rows = None       # lazily: per source, sorted row indices

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------
    @classmethod
    def build_from_entries(cls, out_path, kind, sources, headers, chunk_dims,
                           sort_col_fmt, collector):
        """Assemble and write a ``.czi`` from an :class:`_EntryCollector`.
        ``sort_col_fmt`` is the struct format char of the sort column
        (``None`` when the files have no ``first_coords``)."""
        collector.close()
        entries = collector.entries
        n = len(entries)
        dim0_first = {d0: i for i, (d0, _) in enumerate(collector.iter_block_tables())}
        # chrom-major order; stable within a dim0 (= append order = temp-file order)
        order = sorted(range(n), key=lambda i: dim0_first[entries[i][1][0]])
        idx = cls()
        idx.kind = kind
        idx.sources = [dict(s) for s in sources]
        idx.headers = list(headers)
        idx.chunk_dims = list(chunk_dims)
        idx.sort_col_fmt = sort_col_fmt or None
        idx.sort_col_size = struct.calcsize("<" + sort_col_fmt) if sort_col_fmt else 0
        idx.n_chunks = n
        src = np.empty(n, np.int32)
        start = np.empty(n, np.int64)
        size = np.empty(n, np.int64)
        dlen = np.empty(n, np.int64)
        nbl = np.empty(n, np.int64)
        nd = len(chunk_dims)
        codes = [np.empty(n, np.int32) for _ in range(nd)]
        values = [[] for _ in range(nd)]
        lut = [{} for _ in range(nd)]
        for r, i in enumerate(order):
            s, dims, st, sz, dl, nb, bl = entries[i]
            src[r], start[r], size[r], dlen[r], nbl[r] = s, st, sz, dl, nb
            for d in range(nd):
                v = dims[d]
                c = lut[d].get(v)
                if c is None:
                    c = lut[d][v] = len(values[d])
                    values[d].append(v)
                codes[d][r] = c
        idx.src, idx.start, idx.size, idx.data_len, idx.nblocks = src, start, size, dlen, nbl
        idx.blk_off = np.concatenate(([0], np.cumsum(nbl)))
        idx.dim_codes, idx.dim_values = codes, values
        idx._compute_dim0_ranges()
        idx._write(out_path, collector)
        return idx

    @classmethod
    def build(cls, source, out_path=None, threads=16, progress=True):
        """Build the index for ``source``: a ``catcz``'d ``.cz`` file (kind
        ``"file"``), a directory of per-cell ``.cz`` (kind ``"files"``) or a
        list of ``.cz`` paths. Reads every chunk tail once (threaded)."""
        from .cz import Reader
        if isinstance(source, (list, tuple)):
            paths = [os.path.abspath(os.path.expanduser(p)) for p in source]
            kind = "files"
            if out_path is None:
                raise ValueError("out_path is required for a list of files")
        else:
            source = os.path.abspath(os.path.expanduser(source))
            if os.path.isdir(source):
                paths = sorted(glob.glob(os.path.join(source, "*.cz")))
                kind = "files"
            else:
                paths = [source]
                kind = "file"
            if out_path is None:
                out_path = czi_path_for(source)
        if not paths:
            raise ValueError("no .cz files to index in %r" % (source,))
        out_path = os.path.abspath(os.path.expanduser(out_path))
        collector = _EntryCollector(tmp_dir=os.path.dirname(out_path) or None)
        headers = [None] * len(paths)
        meta = {}
        lock = threading.Lock()
        done = [0]
        try:
            if kind == "file":
                cls._collect_catcz(paths[0], collector, headers, meta, threads, progress)
            else:
                def _one(i):
                    p = paths[i]
                    r = Reader(p, mmap_advise="random", czi=False)
                    try:
                        if headers[i] is None:
                            headers[i] = r.header_bytes()
                        with lock:
                            meta.setdefault("chunk_dims", list(r.header["chunk_dims"]))
                            meta.setdefault("sort_col_fmt", r._sort_col_fmt)
                        for dims, info in r._raw_chunk_index.items():
                            vos, fc = r.chunk_block_table(dims)
                            collector.add(i, dims, info["start"], info["size"],
                                          info["data_len"], info["nblocks"], vos, fc)
                    finally:
                        r.close()
                    with lock:
                        done[0] += 1
                        if progress and done[0] % 1000 == 0:
                            logger.info("czi: {}/{} files indexed", done[0], len(paths))
                if threads and threads > 1 and len(paths) > 1:
                    with ThreadPoolExecutor(max_workers=int(threads)) as ex:
                        list(ex.map(_one, range(len(paths))))
                else:
                    for i in range(len(paths)):
                        _one(i)
            sources = [_stat(p) for p in paths]
            return cls.build_from_entries(out_path, kind, sources, headers,
                                          meta["chunk_dims"], meta["sort_col_fmt"],
                                          collector)
        finally:
            collector.cleanup()

    @staticmethod
    def _collect_catcz(path, collector, headers, meta, threads, progress):
        from .cz import Reader
        r0 = Reader(path, mmap_advise="random", czi=False)
        try:
            headers[0] = r0.header_bytes()
            meta["chunk_dims"] = list(r0.header["chunk_dims"])
            meta["sort_col_fmt"] = r0._sort_col_fmt
            raw = r0._raw_chunk_index
            dims_all = list(raw.keys())
            n = len(dims_all)
            nthreads = max(1, min(int(threads or 1), n))
            readers = [r0] + [Reader(path, mmap_advise="random", czi=False,
                                     chunk_index=r0.chunk_key2offset)
                              for _ in range(nthreads - 1)]
            for r in readers[1:]:
                r.share_metadata_from(r0)
            done = [0]
            lock = threading.Lock()

            def _batch(t):
                r = readers[t]
                for i in range(t, n, nthreads):
                    dims = dims_all[i]
                    info = raw[dims]
                    vos, fc = r.chunk_block_table(dims)
                    collector.add(0, dims, info["start"], info["size"],
                                  info["data_len"], info["nblocks"], vos, fc)
                    with lock:
                        done[0] += 1
                        if progress and done[0] % 20000 == 0:
                            logger.info("czi: {}/{} chunks indexed", done[0], n)
            if nthreads > 1:
                with ThreadPoolExecutor(max_workers=nthreads) as ex:
                    list(ex.map(_batch, range(nthreads)))
            else:
                _batch(0)
            for r in readers[1:]:
                r.close()
        finally:
            r0.close()

    def _compute_dim0_ranges(self):
        c0 = self.dim_codes[0]
        self.dim0_ranges = {}
        if c0.shape[0] == 0:
            return
        cuts = np.flatnonzero(c0[1:] != c0[:-1]) + 1
        bounds = np.concatenate(([0], cuts, [c0.shape[0]]))
        for k in range(bounds.size - 1):
            r0, r1 = int(bounds[k]), int(bounds[k + 1])
            self.dim0_ranges[self.dim_values[0][int(c0[r0])]] = (r0, r1)

    def _encode_region(self, d0, tmp_path):
        """Delta-code + deflate one chromosome's block tables. Returns
        ``(streams, first_start, first_fc)`` with ``streams`` a list of
        ``(name, compressed_bytes)`` in storage order."""
        r0, r1 = self.dim0_ranges[d0]
        nb = self.nblocks[r0:r1]
        k = self.sort_col_size
        with open(tmp_path, "rb") as f:
            raw = f.read()
        total = int(nb.sum())
        # the temp file holds, per chunk in row order: vos[nb] (+ fc[nb])
        starts = np.empty(total, np.int64)
        within = np.empty(total, np.uint32)
        fc_all = np.empty(total, np.int64) if k else None
        pos = 0
        o = 0
        for n_ in nb.tolist():
            v = np.frombuffer(raw, dtype="<u8", count=n_, offset=pos)
            pos += n_ * 8
            starts[o:o + n_] = (v >> np.uint64(_VO_OFFSET_BITS)).astype(np.int64)
            within[o:o + n_] = (v & np.uint64(_VO_OFFSET_MASK)).astype(np.uint32)
            if k:
                fc_all[o:o + n_] = np.frombuffer(raw, dtype="<" + self.sort_col_fmt,
                                                 count=n_, offset=pos).astype(np.int64)
                pos += n_ * k
            o += n_
        del raw
        bounds = np.concatenate(([0], np.cumsum(nb)))     # chunk starts in block space
        first_start = starts[bounds[:-1]] if total else np.empty(0, np.int64)
        dvos = np.diff(starts, prepend=0)
        dvos[bounds[:-1]] = 0
        if np.any(dvos < 0) or np.any(dvos >= (1 << 32)):
            raise ValueError("block offsets not increasing inside a chunk")
        streams = [("vos", zlib.compress(dvos.astype("<u4").tobytes(), _ZLIB_LEVEL)),
                   ("within", zlib.compress(within.astype("<u4").tobytes(), _ZLIB_LEVEL))]
        first_fc = np.zeros(r1 - r0, np.int64)
        if k:
            first_fc = fc_all[bounds[:-1]] if total else np.empty(0, np.int64)
            dfc = np.diff(fc_all, prepend=0)
            dfc[bounds[:-1]] = 0
            streams.append(("fc", zlib.compress(dfc.astype("<i8").tobytes(), _ZLIB_LEVEL)))
        return streams, first_start, first_fc

    def _write(self, out_path, collector):
        n = self.n_chunks
        self.first_start = np.zeros(n, np.int64)
        self.first_fc = np.zeros(n, np.int64)
        # encode chromosomes in parallel (zlib releases the GIL), write in order
        items = list(collector.iter_block_tables())
        with ThreadPoolExecutor(max_workers=min(8, max(1, len(items)))) as ex:
            encoded = list(ex.map(lambda it: self._encode_region(*it), items))
        blocks = []
        self.regions = {}
        bpos = 0
        for (d0, _p), (streams, fs, ff) in zip(items, encoded):
            r0, r1 = self.dim0_ranges[d0]
            self.first_start[r0:r1] = fs
            self.first_fc[r0:r1] = ff
            reg = {}
            for name, data in streams:
                reg[name] = [bpos, len(data)]
                blocks.append(data)
                bpos += len(data)
            self.regions[d0] = reg
        arrays = [("src", self.src), ("start", self.start), ("size", self.size),
                  ("data_len", self.data_len), ("nblocks", self.nblocks),
                  ("blk_off", self.blk_off), ("first_start", self.first_start),
                  ("first_fc", self.first_fc)]
        for d, c in enumerate(self.dim_codes):
            arrays.append(("dim%d" % d, c))
        hdr_blob = b"".join(self.headers)
        hdr_off = np.concatenate(([0], np.cumsum([len(h) for h in self.headers]))).tolist()
        meta = {
            "version": _VERSION, "kind": self.kind, "sources": self.sources,
            "chunk_dims": self.chunk_dims, "sort_col_fmt": self.sort_col_fmt,
            "n_chunks": self.n_chunks, "dim_values": self.dim_values,
            "header_offsets": hdr_off,
            "arrays": [[name, str(a.dtype), int(a.shape[0])] for name, a in arrays],
            "regions": [[d0, self.regions[d0]] for d0, _p in items],
        }
        js = json.dumps(meta).encode()
        pre = len(_MAGIC) + 4 + 24 + len(js)
        pad = (-pre) % 8
        arrays_pos = pre + pad
        headers_pos = arrays_pos + sum(a.nbytes for _, a in arrays)
        blocks_pos = headers_pos + len(hdr_blob)
        tmp = out_path + ".tmp.%d" % os.getpid()
        with open(tmp, "wb") as f:
            f.write(_MAGIC)
            f.write(struct.pack("<I3Q", len(js), arrays_pos, headers_pos, blocks_pos))
            f.write(js)
            f.write(b"\0" * pad)
            for _, a in arrays:
                f.write(np.ascontiguousarray(a).tobytes())
            f.write(hdr_blob)
            for data in blocks:
                f.write(data)
        os.replace(tmp, out_path)
        self.path = out_path
        self._blocks_pos = blocks_pos

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------
    @classmethod
    def load(cls, path, check_sources=True):
        """Load (cached per process). Returns None when the file is not a
        ``.czi`` or, with ``check_sources``, when any source changed."""
        path = os.path.abspath(os.path.expanduser(path))
        try:
            st = os.stat(path)
        except OSError:
            return None
        key = (path, st.st_size, st.st_mtime_ns)
        with _LOADED_LOCK:
            idx = _LOADED.get(key)
        if idx is None:
            idx = cls._read(path)
            if idx is None:
                return None
            with _LOADED_LOCK:
                _LOADED[key] = idx
        if check_sources and not idx.is_fresh():
            return None
        return idx

    @classmethod
    def _read(cls, path):
        with open(path, "rb") as f:
            if f.read(4) != _MAGIC:
                return None
            jl, arrays_pos, headers_pos, blocks_pos = struct.unpack("<I3Q", f.read(28))
            meta = json.loads(f.read(jl).decode())
            if meta.get("version") != _VERSION:
                return None
            idx = cls()
            idx.path = path
            idx.kind = meta["kind"]
            idx.sources = meta["sources"]
            idx.chunk_dims = meta["chunk_dims"]
            idx.sort_col_fmt = meta.get("sort_col_fmt") or None
            idx.sort_col_size = struct.calcsize("<" + idx.sort_col_fmt) if idx.sort_col_fmt else 0
            idx.n_chunks = int(meta["n_chunks"])
            idx.dim_values = meta["dim_values"]
            f.seek(arrays_pos)
            got = {}
            for name, dt, n in meta["arrays"]:
                a = np.frombuffer(f.read(n * np.dtype(dt).itemsize), dtype=dt, count=n)
                got[name] = a
            idx.src, idx.start, idx.size = got["src"], got["start"], got["size"]
            idx.data_len, idx.nblocks, idx.blk_off = got["data_len"], got["nblocks"], got["blk_off"]
            idx.first_start, idx.first_fc = got["first_start"], got["first_fc"]
            idx.dim_codes = [got["dim%d" % d] for d in range(len(idx.chunk_dims))]
            idx.regions = {d0: reg for d0, reg in meta["regions"]}
            f.seek(headers_pos)
            ho = meta["header_offsets"]
            blob = f.read(ho[-1])
            idx.headers = [blob[ho[i]:ho[i + 1]] for i in range(len(ho) - 1)]
            idx._blocks_pos = int(blocks_pos)
        idx._compute_dim0_ranges()
        return idx

    def is_fresh(self):
        """True when every source still has the recorded size and mtime."""
        for s in self.sources:
            try:
                st = os.stat(s["path"])
            except OSError:
                return False
            if st.st_size != s["size"] or st.st_mtime_ns != s["mtime_ns"]:
                return False
        return True

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def source_index(self, path):
        """Index of ``path`` among the sources, or None."""
        lut = getattr(self, "_src_lut", None)
        if lut is None:
            lut = self._src_lut = {s["path"]: i for i, s in enumerate(self.sources)}
        return lut.get(os.path.abspath(os.path.expanduser(path)))

    def dims_of(self, row):
        return tuple(self.dim_values[d][int(self.dim_codes[d][row])]
                     for d in range(len(self.chunk_dims)))

    def rows_of_source(self, src):
        if self._src_rows is None:
            order = np.argsort(self.src, kind="stable")
            bounds = np.searchsorted(self.src[order], np.arange(len(self.sources) + 1))
            self._src_rows = [order[bounds[i]:bounds[i + 1]] for i in range(len(self.sources))]
        return self._src_rows[int(src)]

    def raw_index_for_source(self, src):
        """``{dims: {start, size, data_len, nblocks}}`` in file order (the
        CZIX of that source) -- what ``Reader._raw_chunk_index`` holds."""
        rows = self.rows_of_source(src)
        rows = rows[np.argsort(self.start[rows], kind="stable")]
        out = {}
        for r in rows.tolist():
            out[self.dims_of(r)] = {"start": int(self.start[r]), "size": int(self.size[r]),
                                    "data_len": int(self.data_len[r]),
                                    "nblocks": int(self.nblocks[r])}
        return out

    def specs(self):
        """``[(path, suffix)]`` cell specs as ``cytozip.dataloader`` expects:
        per-cell sources give ``(path, ())``; a multi-dim source gives one
        spec per unique non-first-dim key suffix (in first-appearance order)."""
        out = []
        nd = len(self.chunk_dims)
        for s, meta in enumerate(self.sources):
            if nd <= 1:
                out.append((meta["path"], ()))
                continue
            rows = self.rows_of_source(s)
            rows = rows[np.argsort(self.start[rows], kind="stable")]
            seen = set()
            for r in rows.tolist():
                suf = self.dims_of(r)[1:]
                if suf not in seen:
                    seen.add(suf)
                    out.append((meta["path"], suf))
        return out

    def _pread(self, n, off):
        if self._fd < 0:
            with self._fd_lock:
                if self._fd < 0:
                    self._fd = os.open(self.path, os.O_RDONLY)
        return os.pread(self._fd, n, off)

    def tail_len(self, row):
        nb = int(self.nblocks[row])
        dims = self.dims_of(row)
        return 16 + nb * 8 + nb * self.sort_col_size + sum(1 + len(d.encode()) for d in dims)

    def tails_for_dim0(self, value, src=None):
        """Chunk-tail dicts (as cached by ``Reader._load_chunk``) for every
        chunk whose first dim equals ``value`` -- ONE read of the chromosome's
        compressed block-table region, inflated and rebuilt with a vectorised
        cumsum. Returns ``{(src, dims): tail_dict}``; ``src`` restricts to
        one source."""
        rng = self.dim0_ranges.get(value)
        reg = self.regions.get(value)
        if rng is None or reg is None:
            return {}
        r0, r1 = rng
        nb = self.nblocks[r0:r1]
        total = int(self.blk_off[r1] - self.blk_off[r0])
        # the streams of one chromosome are adjacent: read them in one go
        lo = min(v[0] for v in reg.values())
        hi = max(v[0] + v[1] for v in reg.values())
        blob = self._pread(hi - lo, self._blocks_pos + lo) if hi > lo else b""

        def stream(name, dt):
            p, n = reg[name]
            return np.frombuffer(zlib.decompress(blob[p - lo:p - lo + n]), dtype=dt, count=total)
        bounds = np.concatenate(([0], np.cumsum(nb)))
        dvos = stream("vos", "<u4").astype(np.int64)
        cum = np.cumsum(dvos)
        base = self.first_start[r0:r1] - cum[bounds[:-1]]
        starts = cum + np.repeat(base, nb)
        within = stream("within", "<u4").astype(np.int64)
        vos_all = ((starts << _VO_OFFSET_BITS) | within).astype(np.uint64)
        fc_all = None
        if self.sort_col_size and "fc" in reg:
            dfc = stream("fc", "<i8")
            cumf = np.cumsum(dfc)
            fc_all = (cumf + np.repeat(self.first_fc[r0:r1] - cumf[bounds[:-1]], nb)
                      ).astype("<" + self.sort_col_fmt)
        out = {}
        for i_, r in enumerate(range(r0, r1)):
            s_ = int(self.src[r])
            if src is not None and s_ != src:
                continue
            o0, o1 = int(bounds[i_]), int(bounds[i_ + 1])
            dims = self.dims_of(r)
            start = int(self.start[r])
            out[(s_, dims)] = {
                "chunk_size": int(self.size[r]), "data_len": int(self.data_len[r]),
                "nblocks": o1 - o0, "dims": dims,
                "end_offset": start + int(self.size[r]) + self.tail_len(r),
                "block_vos": vos_all[o0:o1],
                "first_coords": fc_all[o0:o1] if fc_all is not None else [],
                "start": start,
            }
        return out

    def close(self):
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1


_DIR_CACHE = {}        # directory -> CohortIndex or None (no cohort.czi)
_DIR_CACHE_LOCK = threading.Lock()


def load_for(path):
    """Return the fresh :class:`CohortIndex` covering ``path`` (a ``.cz`` or
    a directory), or None. For a per-cell ``.cz`` inside an indexed
    directory the directory's ``cohort.czi`` is used; whether a directory
    has one is remembered per process so opening thousands of cells costs
    one ``stat`` per directory, not per file."""
    path = os.path.abspath(os.path.expanduser(path))
    if os.path.isdir(path):
        return _dir_index(path)
    cand = path + CZI_SUFFIX
    if os.path.exists(cand):
        idx = CohortIndex.load(cand)
        if idx is not None:
            return idx
    idx = _dir_index(os.path.dirname(path))
    if idx is not None and idx.source_index(path) is not None:
        return idx
    return None


def _dir_index(directory):
    with _DIR_CACHE_LOCK:
        if directory in _DIR_CACHE:
            return _DIR_CACHE[directory]
    cand = os.path.join(directory, DIR_CZI_NAME)
    idx = CohortIndex.load(cand) if os.path.exists(cand) else None
    with _DIR_CACHE_LOCK:
        _DIR_CACHE[directory] = idx
    return idx


def forget_dir(directory):
    """Drop the per-process memo for ``directory`` (after building its index)."""
    with _DIR_CACHE_LOCK:
        _DIR_CACHE.pop(os.path.abspath(os.path.expanduser(directory)), None)


def ensure_for_file(path, threads=16, build=True):
    """``.czi`` for one ``catcz``'d file: load if present and fresh, else
    build it (guarded by a lock file so concurrent openers build once)."""
    path = os.path.abspath(os.path.expanduser(path))
    cand = czi_path_for(path)
    idx = CohortIndex.load(cand) if os.path.exists(cand) else None
    if idx is not None or not build:
        return idx
    lock_path = cand + ".lock"
    try:
        import fcntl
        lf = open(lock_path, "a+")
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
    except Exception:
        lf = None
    try:
        if os.path.exists(cand):
            idx = CohortIndex.load(cand)
            if idx is not None:
                return idx
        logger.info("building cohort index {} (one-time; set CYTOZIP_AUTO_CZI=0 "
                    "to disable)", cand)
        return CohortIndex.build(path, cand, threads=threads)
    except OSError as e:          # read-only location etc.: silently skip
        logger.warning("could not build {}: {}", cand, e)
        return None
    finally:
        if lf is not None:
            try:
                import fcntl
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
                lf.close()
                os.unlink(lock_path)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Reader integration (called from thin Reader methods)
# ---------------------------------------------------------------------------
def resolve_for_reader(path, czi, czi_source=None):
    """-> ``(CohortIndex or None, source index)`` for ``path``."""
    if czi is False:
        return None, None
    if isinstance(czi, str):
        idx = CohortIndex.load(czi)
    elif czi is None:
        idx = load_for(path)
    else:
        idx = czi
    if idx is None:
        return None, None
    src = czi_source if czi_source is not None else idx.source_index(path)
    if src is None:
        return None, None
    return idx, int(src)

def init_reader_from_index(reader, idx, src):
    """Populate header / chunk table from a :class:`CohortIndex`."""
    reader._czi = idx
    reader._czi_src = src
    hdr = idx.headers[src]
    reader._parse_header(io.BytesIO(hdr))
    reader._header_raw = hdr
    raw = idx.raw_index_for_source(src)
    reader._raw_chunk_index_cached = raw
    reader.chunk_key2offset = {d: info['start'] for d, info in raw.items()}

def prefetch_chunk_tails(reader, dims_list):
    """Fill the chunk-tail cache for ``dims_list`` ahead of time.

    * With a cohort index: the block tables of every chunk sharing the
      first key (e.g. all cells of one chromosome) are ONE contiguous
      read of the ``.czi`` -- the per-chunk tail reads disappear.
    * Remote file without index: one multi-range request for the tails
      (falls back to per-chunk requests if the server lacks support).
    * Local file without index: no-op (each tail is one read on demand).
    Returns the number of tails cached."""
    dims_list = [tuple(d) if not isinstance(d, str) else (d,) for d in dims_list]
    idx = getattr(reader, '_czi', None)
    n = 0
    if idx is not None:
        done0 = set()
        for d in dims_list:
            if d[0] in done0:
                continue
            done0.add(d[0])
            for (_s, dims), tail in idx.tails_for_dim0(d[0], src=reader._czi_src).items():
                if tail['start'] in reader._chunk_tail_cache:
                    continue
                reader._cache_tail(tail['start'], tail)
                n += 1
        return n
    if reader._is_remote and isinstance(reader._handle, RemoteFile):
        spans = []
        for d in dims_list:
            start = reader.chunk_key2offset.get(d)
            if start is None or start in reader._chunk_tail_cache:
                continue
            e = reader._czix_entry_at(start)
            if e is None:
                continue
            dims, size, nblocks = e
            tail = 16 + nblocks * 8
            if reader.sort_col is not None:
                tail += nblocks * reader._sort_col_size
            tail += sum(1 + len(x.encode()) for x in dims)
            spans.append((start + size, start + size + tail))
        if spans:
            reader._handle.prefetch_multi(spans)
            n = len(spans)
    return n


# ---------------------------------------------------------------------------
# catcz: concatenate per-cell .cz into one cohort file (+ its .czi)
# ---------------------------------------------------------------------------
def create_new_dim(basename):
    """Derive a chunk-key value from a file basename by stripping a ``.cz`` suffix."""
    if basename.endswith('.cz'):
        return basename[:-3]
    return basename

def load_file_chunks(reader):
    """Load every chunk's raw bytes + tail metadata for a source
    file into a list, suitable for sequential consumption by
    :meth:`catcz`.

    Returns a list of tuples
    ``(start_offset, chunk_size, dims, data_len, end_offset, nblocks,
       b1str_virtual_offsets, first_coords, raw_chunk_bytes)`` where
    ``raw_chunk_bytes`` is the chunk's complete on-disk byte run
    (``chunk_size + 16`` bytes) and the rest mirror what
    :meth:`Reader.get_chunks` yields.

    Used by ``catcz`` so a thread pool can prefetch entire source
    files into memory while the main thread writes the previous file.
    """
    out = []
    for (start_offset, chunk_size, dims, data_len,
         end_offset, nblocks, b1str_virtual_offsets,
         first_coords) in reader.get_chunks():
        reader._handle.seek(start_offset)
        raw = reader._handle.read(chunk_size + 16)
        out.append((start_offset, chunk_size, dims, data_len,
                    end_offset, nblocks, b1str_virtual_offsets,
                    first_coords, bytes(raw)))
    return out

def catcz(writer, input=None, chunk_order=None, key_added='cell_id', czi=None):
    """
    Cat multiple .cz files into one .cz file (``writer`` is the destination
    :class:`cytozip.cz.Writer`; ``Writer.catcz`` delegates here).

    Chunks are copied as compressed bytes (no inflate / deflate). Inputs
    may themselves be ``catcz`` outputs: to concatenate several
    ``['chrom', 'cell_id']`` files into one, create the Writer with
    ``chunk_dims=['chrom', 'cell_id']`` and pass ``key_added=None`` so no
    extra dimension is appended (CLI: ``czip catcz -D chrom,cell_id
    --key_added ""``). Every chunk key of the output must be unique --
    a duplicate (e.g. the same ``cell_id`` in two inputs) raises.

    Parameters
    ----------
    input : str or list
        Either a str (including ``*``, as input for glob, should be inside the
        double quotation marks if using fire) or a list.
    chunk_order : None, list or path
        If chunk_order=None, input will be sorted using python sorted.
        If chunk_order is a list, tuple or array of basename.rstrip(.cz), sorted as chunk_order.
        If chunk_order is a file path (for example, chrom size path to chunk_order chroms
        or only use selected chroms) will be sorted as
        the 1st column of the input file path (without header, tab-separated).
        default is None
    key_added : None, str, callable, or (str, callable) tuple
        Whether (and how) to append the source filename as an extra
        ``chunk_key`` to every chunk in the merged ``.cz``. For example,
        merging multiple per-cell ``.cz`` files (each with
        ``chunk_dims=['chrom']``) into one whose ``chunk_dims`` becomes
        ``['chrom', 'cell_id']``.

        - ``None`` (default): no key is added; chunks are copied as-is.
        - ``str``: use this string as the new ``chunk_dim`` name.
          Per-file value is derived by stripping a trailing ``.cz``
          from the basename (the default :meth:`create_new_dim` rule).
        - callable: use this callable to derive per-file values from
          each source basename. The new ``chunk_dim`` name defaults
          to the callable's ``__name__`` if available, else
          ``'filename'``.
        - ``(str, callable)`` tuple: explicit name + value-deriver.

        If the destination ``Writer`` was already constructed with the
        extra dim listed in ``chunk_dims``, the dim won't be appended
        again; only per-chunk values get attached.
    czi : bool or None
        Write the cohort index ``<output>.czi`` (see
        :mod:`cytozip.cohort`) next to the merged file. ``None``
        (default): yes when the output has more than one chunk key
        dimension (a cohort file), no for single-dimension merges such
        as per-chromosome shards of one cell. The block tables are
        captured while the chunks are copied, so this costs no extra
        reads; the Reader then opens the merged file with zero I/O and
        fetches a chromosome's block tables for every cell in one read.
    """
    if isinstance(input, str) and '*' in input:
        input = glob.glob(input)
    if not isinstance(input, list):
        raise ValueError("input should be either a list of a string including *.")
    if chunk_order is None:
        input = sorted(input)
    else:
        # creating a dict, keys are file base name, value are full path
        path_map = {os.path.basename(inp)[:-3]: inp for inp in input}
        if writer.verbose > 0:
            logger.debug(path_map)
        if isinstance(chunk_order, str):
            # read each file from path containing file basename
            chunk_order = pd.read_csv(os.path.abspath(os.path.expanduser(chunk_order)),
                                    sep='\t', header=None, usecols=[0])[0].tolist()
        if isinstance(chunk_order, (list, tuple, np.ndarray)):  # chunk_order is a list
            # input=[str(i)+'.cz' for i in chunk_order]
            input = [path_map[str(i)] for i in chunk_order]
        else:
            raise ValueError("input of chunk_order is not corrected !")
    if writer.verbose > 0:
        logger.debug(input)
    # Resolve ``key_added`` into ``(title, new_dim_creator)`` or
    # ``(None, None)``. See the docstring above for the accepted shapes.
    title = None
    writer.new_dim_creator = None
    # Background prefetch state for catcz: maps file_path -> list of
    # (start_offset, chunk_size, dims, data_len, end_offset, nblocks,
    #  b1str_virtual_offsets, first_coords, raw_chunk_bytes).
    # Filled by a thread pool started just below; the main loop pops
    # each entry as it processes the corresponding file.
    writer._catcz_prefetched = {}
    # Every chunk key of the output must be unique: the CZIX index is a
    # ``dims -> offset`` map, so a repeated key (e.g. the same cell_id in
    # two catcz'd inputs being concatenated) would silently shadow the
    # earlier chunk.
    seen_keys = {tuple(e['dims']) for e in writer._chunk_index_entries}
    if key_added is not None:
        if isinstance(key_added, str):
            title = key_added
            writer.new_dim_creator = create_new_dim
        elif isinstance(key_added, tuple) and len(key_added) == 2 \
                and isinstance(key_added[0], str) and callable(key_added[1]):
            title, writer.new_dim_creator = key_added
        elif callable(key_added):
            title = getattr(key_added, "__name__", "filename")
            writer.new_dim_creator = key_added
        else:
            raise ValueError(
                "key_added must be None, a str, a callable, or a "
                "(str, callable) tuple."
            )

    # Spin up a background prefetch executor that loads each
    # file's chunks into _catcz_prefetched in advance.  The main
    # loop then consumes from this dict (or falls back to a sync
    # load if a file was not yet prefetched).
    _prefetch_workers_env = os.environ.get('CYTOZIP_CATCZ_PREFETCH', '4')
    try:
        prefetch_workers = max(0, int(_prefetch_workers_env))
    except ValueError:
        prefetch_workers = 4
    _prefetch_executor = None
    _prefetch_future_by_path = {}
    # Index of the next input file not yet submitted for prefetch. Used
    # to slide the prefetch window forward as the main loop consumes files.
    _prefetch_next_idx = 0
    if prefetch_workers > 0 and len(input) > 1:
        from concurrent.futures import ThreadPoolExecutor

        def _prefetch(path):
            _r = Reader(path, mmap_advise="sequential")
            try:
                return writer._catcz_load_file_chunks(_r)
            finally:
                _r.close()

        _prefetch_executor = ThreadPoolExecutor(max_workers=prefetch_workers)
        # Bounded sliding window: keep at most ``prefetch_workers + 1``
        # files' raw bytes in flight. Submitting every input up front
        # (e.g. 100k per-cell files) let completed futures pile up whole
        # files in RAM faster than the disk-bound writer consumed them,
        # blowing up peak memory. The window is refilled one file at a
        # time as each is consumed below.
        _prefetch_window = prefetch_workers + 1
        _prefetch_next_idx = min(_prefetch_window, len(input))
        for _p in input[:_prefetch_next_idx]:
            _prefetch_future_by_path[_p] = _prefetch_executor.submit(_prefetch, _p)


    out_path = getattr(writer, 'output', None)
    want_czi = czi if czi is not None else (
        key_added is not None or len(writer.chunk_dims) > 1)
    collector = None
    if want_czi and isinstance(out_path, str):
        try:
            collector = _EntryCollector(tmp_dir=os.path.dirname(
                os.path.abspath(out_path)) or None)
        except OSError as e:
            logger.warning(f"catcz: cannot spool cohort index ({e}); no .czi written")
    reader = None
    try:
        for file_path in input:
            reader = Reader(file_path, mmap_advise="sequential", czi=False)
            # Enforce matching sort_col between destination and source so the
            # per-block first_coords arrays can be copied verbatim.
            if reader.sort_col != writer.sort_col:
                reader.close()
                raise ValueError(
                    f"sort_col mismatch: writer={writer.sort_col}, "
                    f"{file_path}={reader.sort_col}. Cannot cat files with "
                    f"different sort_col settings.")
            # Enforce matching delta_cols so that delta-encoded block bytes
            # carry the same decode semantics in the merged output. We copy
            # chunks verbatim (no re-encode), so the encoding table must match.
            if tuple(reader._delta_cols) != tuple(writer._delta_cols):
                reader.close()
                raise ValueError(
                    f"delta_cols mismatch: writer={list(writer._delta_cols)}, "
                    f"{file_path}={list(reader._delta_cols)}. Cannot cat files "
                    f"with different DELTA encoding.")
            # Pre-load every chunk's raw bytes + tail metadata for this
            # file into a single in-memory list.  This lets a background
            # thread prefetch the *next* file's bytes while the main
            # thread writes the *current* file (~1.5-2× catcz speedup
            # on large fan-ins).  Disable via CYTOZIP_CATCZ_PREFETCH=0.
            fut = _prefetch_future_by_path.pop(file_path, None)
            if fut is not None:
                prefetched = fut.result()
                # Slide the window: submit the next unsubmitted file so at
                # most ``prefetch_workers + 1`` files are held in memory.
                if _prefetch_executor is not None and _prefetch_next_idx < len(input):
                    _next_path = input[_prefetch_next_idx]
                    _prefetch_future_by_path[_next_path] = _prefetch_executor.submit(
                        _prefetch, _next_path)
                    _prefetch_next_idx += 1
            else:
                prefetched = load_file_chunks(reader)
            # data_size = reader.header['total_size'] - reader.header['header_size']
            if not prefetched:
                logger.warning(f"catcz: {file_path} contains no chunks; skipped")
                reader.close()
                reader = None
                continue
            chunks_iter = iter(prefetched)
            (start_offset, chunk_size, dims, data_len,
             end_offset, nblocks, b1str_virtual_offsets,
             first_coords, raw_chunk_bytes) = next(chunks_iter)
            # check whether new dim has already been added to header
            if not writer.new_dim_creator is None:
                new_dim = [writer.new_dim_creator(os.path.basename(file_path))]
            else:
                new_dim = []
            if len(dims + tuple(new_dim)) > len(writer.chunk_dims):
                # new_dim title should be also added to header chunk_dims
                writer.chunk_dims = writer.chunk_dims + [title]
                writer._handle.seek(writer._n_chunk_keys_offset)
                # when a new dim is added, go back here and rewrite the n_chunk_dims (1byte)
                writer._handle.write(struct.pack("<B", len(writer.chunk_dims)))  # 1byte
                writer._handle.seek(writer._header_size)
                # write new dim to the end of header
                dname_len = len(title)
                writer._handle.write(struct.pack("<B", dname_len))  # length of each name, 1 byte
                writer._handle.write(struct.pack(f"<{dname_len}s", bytes(title, 'utf-8')))
                writer._header_size = writer._handle.tell()
            while True:  # process each file (chunk)
                merged_key = tuple(dims) + tuple(new_dim)
                if merged_key in seen_keys:
                    raise ValueError(
                        f"catcz: duplicate chunk key {merged_key} from "
                        f"{file_path}; chunk keys must be unique in the "
                        f"output (pass key_added= to add a distinguishing "
                        f"dimension, or rename the inputs).")
                seen_keys.add(merged_key)
                reader._handle.seek(start_offset)  # chunk start offset
                # write the enrire chunk
                new_chunk_start_offset = writer._handle.tell()
                delta_offset = new_chunk_start_offset - start_offset
                # writer._handle.write(reader._handle.read(end_offset - start_offset))
                writer._handle.write(raw_chunk_bytes)
                # modify the chunk_black_1st_record_virtual_offsets
                # Vectorized: shift all block physical offsets by delta_offset.
                # ``delta_offset`` may be negative; mask to its 64-bit two's
                # complement so ``np.uint64`` accepts it (numpy 2.x raises
                # OverflowError on negative Python ints, unlike numpy 1.x which
                # wrapped silently). The subsequent uint64 add wraps mod 2**64,
                # giving the same block_starts + delta result on both versions.
                delta_u64 = np.uint64(delta_offset & 0xFFFFFFFFFFFFFFFF)
                offsets = np.array(b1str_virtual_offsets, dtype=np.uint64)
                block_starts = offsets >> np.uint64(_VO_OFFSET_BITS)
                within_offsets = offsets & np.uint64(_VO_OFFSET_MASK)
                new_offsets = (((block_starts + delta_u64).astype(np.uint64) << np.uint64(_VO_OFFSET_BITS))
                               | within_offsets.astype(np.uint64))
                vos_bytes = new_offsets.tobytes()
                writer._handle.write(vos_bytes)
                # Copy first_coords array (if sort_col is enabled) between
                # virtual_offsets and chunk_key_values to preserve the regional
                # query index in the merged output.
                fc_bytes = b''
                if writer.sort_col is not None and first_coords:
                    fc_bytes = struct.pack(
                        f"<{len(first_coords)}{writer._sort_col_fmt}",
                        *first_coords)
                    writer._handle.write(fc_bytes)
                # rewrite the new dim onto the tail of chunk
                merged_dims = list(dims) + list(new_dim)
                for dim in merged_dims:
                    dim_bytes = dim.encode('utf-8')
                    writer._handle.write(_struct_B.pack(len(dim_bytes)))
                    writer._handle.write(dim_bytes)
                # Record chunk info so the CZIX chunk index can be written
                # at EOF, giving O(1) open/query for the merged output.
                writer._chunk_index_entries.append({
                    'dims': merged_dims,
                    'start': new_chunk_start_offset,
                    'size': chunk_size,
                    'data_len': data_len,
                    'nblocks': nblocks,
                })
                if collector is not None:
                    collector.add(0, merged_dims, new_chunk_start_offset,
                                  chunk_size, data_len, nblocks, vos_bytes, fc_bytes)
                # read next chunk
                try:
                    (start_offset, chunk_size, dims, data_len,
                     end_offset, nblocks, b1str_virtual_offsets,
                     first_coords, raw_chunk_bytes) = next(chunks_iter)
                except StopIteration:
                    break
            reader.close()
            reader = None
    finally:
        # Always release the current source reader and the prefetch pool,
        # also when validation / a write fails part-way.
        if reader is not None:
            try:
                reader.close()
            except Exception:
                pass
        if _prefetch_executor is not None:
            for fut in _prefetch_future_by_path.values():
                fut.cancel()
            _prefetch_executor.shutdown(wait=False, cancel_futures=True)
            _prefetch_executor = None
        if collector is not None and sys.exc_info()[0] is not None:
            collector.cleanup()      # merge failed: drop the spooled tables
    # Write the CZIX chunk index so the merged output is also openable
    # in O(1) (mirrors what Writer.close() does for normal writes).
    writer._write_chunk_index()
    writer._write_total_size_eof_close()
    if collector is not None:
        try:
            write_czi_for(out_path, collector)
        except Exception as e:      # the sidecar must never fail the merge
            logger.warning(f"catcz: cohort index not written: {e}")
        finally:
            collector.cleanup()

def write_czi_for(out_path, collector):
    """Assemble ``<out_path>.czi`` from the block tables spooled by catcz."""
    r = Reader(out_path, mmap_advise="random", czi=False)
    try:
        hdr = r.header_bytes()
        chunk_dims = list(r.header['chunk_dims'])
        fmt = r._sort_col_fmt
    finally:
        r.close()
    czi_path = czi_path_for(out_path)
    CohortIndex.build_from_entries(
        czi_path, "file", [_stat(os.path.abspath(out_path))], [hdr],
        chunk_dims, fmt, collector)
    logger.info(f"catcz: wrote cohort index {czi_path}")
