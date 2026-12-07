#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
dataloader.py — Fast window-by-window single-cell cytosine loader for deep
learning on single-cell DNA methylation ``.cz`` data.

The core use case: for one chromosome, stream every single cell's cytosine
methylation (``mc`` / ``cov``) in fixed-size genomic windows (bins), so a
training loop can consume ``(n_cells, n_sites_in_window)`` matrices window by
window without materialising the whole genome.

Inputs
------
* ``reference`` — reference ``.cz`` (built by ``czip build_ref`` /
  ``allc2cz`` reference): supplies the coordinate (``pos``) axis and the
  per-chromosome row count. Every per-cell file is row-aligned to this axis.
* ``cells`` — the single-cell data, given as ANY of:

  - a directory containing many per-cell ``*.cz`` files,
  - a single ``catcz``'d ``.cz`` (``chunk_dims=['chrom', 'cell_id', ...]``),
  - a list / comma-separated string of ``.cz`` paths,
  - a cell-table text file (one ``.cz`` path per line).

* ``index`` — optional context index ``.cz`` (e.g. ``*.CGN.cz`` /
  ``*.CHN.cz``) restricting the returned rows to CG / CH sites.
* ``chrom`` — one chromosome name (or a list of them).
* ``binsize`` — genomic window width in bp.

Public API
----------
* :class:`CzWindowLoader` — open the reference, index and cells **once** at
  construction, then call :meth:`CzWindowLoader.iter_windows` (or
  :meth:`CzWindowLoader.load_chrom`) for any chromosome without re-opening
  files. The recommended entry point for a training loop.

  :meth:`CzWindowLoader.iter_windows` runs in **low-memory streaming mode**:
  the chromosome is processed in row-segments (at most ``max_sites`` sites)
  and only the ``.cz`` blocks covering each window are decompressed, so the
  whole ``(n_cells, n_sites)`` chromosome matrix is never materialised. Use
  :meth:`CzWindowLoader.load_region` to load a single ``[start, end)`` window,
  or :meth:`CzWindowLoader.load_chrom` for the whole-chromosome matrix.
* :func:`load_chrom_matrix` — load the whole (optionally context-filtered)
  chromosome into ``(cell_ids, pos, mc, cov)`` once. ``mc`` / ``cov`` are
  ``(n_cells, n_sites)`` arrays. A one-shot wrapper around
  :class:`CzWindowLoader`.
* :func:`CzWindowDataset` — thin :class:`CzWindowLoader` wrapper usable directly
  as a PyTorch ``IterableDataset`` (torch is optional and only imported when
  ``to_torch=True``).

Alignment requirement
---------------------
Per-cell ``.cz`` files must be row-aligned to ``reference`` (one row per
reference cytosine, in reference order) — i.e. reference-less ``mc`` / ``cov``
files produced by ``allc2cz`` with a ``reference=``. A window then maps to a
fixed row-index range shared by every cell, so a positional window is O(window)
rather than requiring a per-cell coordinate search. Cells whose chunk is
missing or has a mismatched length contribute zeros (same policy as
:mod:`cytozip.dmr`).
"""
from __future__ import annotations

import bisect
import os
import glob
import threading
import collections

import numpy as np

from .cz import Reader, _make_np_dtype, _find_pos_col, _BLOCK_MAX_LEN
from . import cohort as _cohort




Window = collections.namedtuple("Window", ["chrom", "start", "end",
                                           "pos", "mc", "cov"])


# ---------------------------------------------------------------------------
# Input resolution
# ---------------------------------------------------------------------------
def _auto_max_open_readers(floor=256, reserve_frac=0.25, reserve_min=512):
    """Open-reader budget for this process.

    ``RLIMIT_NOFILE`` is a *per-process* limit (other programs on the host
    do not consume it), so the budget is derived from this process' soft
    limit minus

    * the file descriptors the process already holds (torch, sockets,
      multiprocessing pipes, logging, other readers, ...), counted from
      ``/proc/self/fd`` when available, and
    * a reserve of ``max(reserve_min, reserve_frac * soft)`` for descriptors
      the caller will open later (e.g. 25% / >= 512).

    The system-wide table (``/proc/sys/fs/file-nr``) is also consulted and
    the budget is capped to half of what is still free there. The result is
    at least ``floor``; ``0`` means "unlimited" (no eviction).
    """
    try:
        import resource
        soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except Exception:
        return 1000
    if soft == getattr(resource, 'RLIM_INFINITY', -1) or soft <= 0:
        return 0  # unlimited
    try:
        in_use = len(os.listdir('/proc/self/fd'))
    except Exception:
        in_use = 64
    reserve = max(int(reserve_min), int(soft * reserve_frac))
    budget = int(soft) - in_use - reserve
    try:  # system-wide: allocated, (unused), max
        with open('/proc/sys/fs/file-nr') as fh:
            alloc, _unused, sys_max = (int(x) for x in fh.read().split()[:3])
        budget = min(budget, (sys_max - alloc) // 2)
    except Exception:
        pass
    return max(int(floor), budget)


def _resolve_cell_paths(cells, ext=".cz"):
    """Resolve the ``cells`` argument into a list of ``.cz`` paths.

    Accepts a directory (globbed for ``*.cz``), a single ``.cz`` file (which
    may be a ``catcz``'d multi-cell file), a list/tuple of paths, a
    comma-separated string of paths, or a cell-table text file (one ``.cz``
    path per line; the first whitespace/comma column is used).
    """
    def _abspath(p):
        return os.path.abspath(os.path.expanduser(p))

    if isinstance(cells, (list, tuple)):
        return [_abspath(p) for p in cells]

    if not isinstance(cells, str):
        raise TypeError(f"Cannot interpret `cells` argument: {cells!r}")

    path = _abspath(cells)
    # Directory -> glob every .cz inside it.
    if os.path.isdir(path):
        found = sorted(glob.glob(os.path.join(path, f"*{ext}")))
        if not found:
            raise ValueError(f"No *{ext} files found in directory {path}")
        return found
    # A single .cz file (per-cell or catcz).
    if os.path.isfile(path) and path.endswith(ext):
        return [path]
    # A text cell-table (one .cz path per line).
    if os.path.isfile(path):
        out = []
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                token = line.replace("\t", ",").split(",")[0].strip()
                if not token:
                    continue
                cand = _abspath(token)
                if not os.path.isfile(cand):
                    raise ValueError(
                        f"cell-table entry {token!r} is not an existing file")
                out.append(cand)
        if not out:
            raise ValueError(f"cell table {path} is empty")
        return out
    # Fall back: comma-separated string of paths.
    return [_abspath(p) for p in cells.split(",") if p.strip()]


def _specs_from_reader(path, reader):
    """Cell specs ``[(path, suffix), ...]`` for one already-open Reader.

    A per-cell ``.cz`` (``chunk_dims=['chrom']``) yields one ``(path, ())``
    spec; a ``catcz``'d file (``chunk_dims=['chrom', 'cell_id', ...]``) yields
    one spec per unique non-chromosome key suffix.
    """
    if len(reader.header["chunk_dims"]) <= 1:
        return [(path, ())]
    out, seen = [], set()
    for k in reader.chunk_key2offset:
        suffix = k[1:]
        if suffix not in seen:
            seen.add(suffix)
            out.append((path, suffix))
    return out


def _expand_cell_specs(paths, threads=1):
    """Expand ``.cz`` paths into ``(path, suffix)`` per-cell specs.

    Each unique file is opened once (on a thread pool when ``threads > 1``)
    purely to read its structure, then closed. Mirrors
    :func:`cytozip.dmr._expand_cell_specs` so a single catted file behaves like
    the equivalent set of per-cell files.
    """
    unique = list(dict.fromkeys(paths))
    czi_specs = _specs_from_czi(unique)
    if czi_specs is not None:
        return [sp for p in paths for sp in czi_specs[p]]
    readers = {}
    if threads and int(threads) > 1 and len(unique) > 1:
        from concurrent.futures import ThreadPoolExecutor
        from functools import partial
        _open = partial(Reader, mmap_advise="random")
        with ThreadPoolExecutor(max_workers=int(threads)) as ex:
            for p, r in zip(unique, ex.map(_open, unique)):
                readers[p] = r
    else:
        for p in unique:
            readers[p] = Reader(p, mmap_advise="random")
    try:
        specs = []
        for p in paths:
            specs.extend(_specs_from_reader(p, readers[p]))
        return specs
    finally:
        for r in readers.values():
            r.close()


def _specs_from_czi(unique_paths, czi=None):
    """``{path: [(path, suffix), ...]}`` from a cohort index covering every
    path (zero file opens), or None when no single index covers them all."""
    if not unique_paths:
        return None
    if czi is None:
        czi = _cohort.load_for(unique_paths[0])
        if czi is None:
            return None
    srcs = {}
    for p in unique_paths:
        i = czi.source_index(p)
        if i is None:
            return None
        srcs[p] = i
    by_path = {p: [] for p in unique_paths}
    for path, suffix in czi.specs():
        if path in by_path:
            by_path[path].append((path, suffix))
    return by_path


def _spec_cell_id(path, suffix):
    """Human-readable cell id for a ``(path, suffix)`` spec."""
    if suffix:
        return ".".join(str(s) for s in suffix)
    return os.path.basename(path)[:-3] if path.endswith(".cz") \
        else os.path.basename(path)


def resolve_cell_ids(cells, threads=1):
    """Return the ordered list of cell ids for ``cells`` without reading data.

    Only resolves paths and reads each file's header, so it is cheap — the row
    order of the returned list matches the row order of the ``mc`` / ``cov``
    matrices produced by :func:`load_chrom_matrix` / :func:`iter_windows`.
    ``threads`` parallelises the (latency-bound) per-file header reads.
    """
    paths = _resolve_cell_paths(cells)
    specs = _expand_cell_specs(paths, threads=threads)
    return [_spec_cell_id(p, s) for (p, s) in specs]


# ---------------------------------------------------------------------------
# Per-reader dtype + column helpers
# ---------------------------------------------------------------------------
def _reader_np_dtype(reader):
    """Return (and memoize on the reader) the numpy structured dtype of its records."""
    dt = getattr(reader, "_dl_np_dtype", None)
    if dt is None:
        dt = _make_np_dtype(reader.header["formats"], reader.header["columns"])
        try:
            reader._dl_np_dtype = dt
        except Exception:
            pass
    return dt


def _resolve_col(header_cols, col, default_idx):
    """Resolve a column selector (None / int / name) to a column name."""
    if col is None:
        return header_cols[default_idx]
    if isinstance(col, int):
        return header_cols[col]
    if col not in header_cols:
        raise ValueError(f"column {col!r} not in {header_cols}")
    return col


# ---------------------------------------------------------------------------
# Public: whole-chromosome load
# ---------------------------------------------------------------------------
def load_chrom_matrix(reference, cells, chrom, index=None, mc_col=None,
                      cov_col=None, dtype=np.int32, threads=1):
    """Load one chromosome across all cells into dense matrices.

    One-shot wrapper around :class:`CzWindowLoader` (opens the reference / cells,
    loads the chromosome, then closes). For repeated access across chromosomes
    or epochs, build a :class:`CzWindowLoader` once instead.

    Parameters
    ----------
    reference, cells, index, mc_col, cov_col, dtype, threads
        See :class:`CzWindowLoader`.
    chrom : str
        Chromosome name (a single chunk key, e.g. ``'chr1'``).

    Returns
    -------
    (cell_ids, pos, mc, cov)
        ``cell_ids`` (list of str), ``pos`` (1-D int64 coordinates) and the
        ``(n_cells, n_sites)`` ``mc`` / ``cov`` matrices of the chosen ``dtype``.
    """
    if isinstance(chrom, (list, tuple)):
        raise ValueError("load_chrom_matrix handles one chromosome; pass a str")
    with CzWindowLoader(reference, cells, index=index, mc_col=mc_col,
                        cov_col=cov_col, dtype=dtype, threads=threads) as loader:
        pos, mc, cov = loader.load_chrom(chrom)
        return loader.cell_ids, pos, mc, cov


# ---------------------------------------------------------------------------
# Public: stateful loader (opens reference / index / cells once)
# ---------------------------------------------------------------------------
class CzWindowLoader:
    """Reusable loader that opens the reference, index and cells **once**.

    Construct it with the reference, the single-cell data and (optionally) a
    context index; the reference / index readers stay open for the loader's
    lifetime, per-cell files are opened lazily through a bounded LRU cache
    (see ``max_open_readers``), and the cell order is resolved from headers at
    construction. Then call :meth:`iter_windows` (or :meth:`load_chrom`)
    repeatedly for any chromosome without re-resolving cells — ideal for a
    deep-learning training loop that revisits chromosomes across epochs.

    Parameters
    ----------
    reference : str
        Reference ``.cz`` (``build_ref`` / ``allc2cz`` output) supplying the
        ``pos`` axis and the per-chromosome row count.
    cells : str or list
        The single-cell data, given as any of: a directory of per-cell
        ``*.cz`` files, a single ``catcz``'d ``.cz``, a list / comma-separated
        string of ``.cz`` paths, or a cell-table text file (one ``.cz`` path
        per line).
    index : str or None, default None
        Optional context index ``.cz`` (e.g. ``*.CGN.cz`` / ``*.CHN.cz``)
        restricting the returned rows to CG / CH sites.
    mc_col, cov_col : None, int or str, default None
        Methylated-count / coverage column selectors. ``None`` uses the first /
        last column of the per-cell header; an ``int`` is a 0-based column
        index; a ``str`` is a column name.
    dtype : numpy dtype, default ``np.int32``
        Output dtype of the ``mc`` / ``cov`` matrices. For raw single-cell
        ``mc`` / ``cov`` (values ≤ 255) pass ``np.uint8`` to cut memory 4× vs
        the default ``int32`` (and speed up allocation / gather).
    threads : int, default 1
        Number of threads used to (a) open the per-cell files at construction
        and (b) read per-cell chunks concurrently. The file I/O (reads / mmap
        faults) and the numpy post-processing release the GIL and overlap
        across threads; note the ``libdeflate`` block decompression itself runs
        under the GIL, so threads mainly help I/O-bound (cold-cache / network
        FS) reads rather than pure decompression throughput.
    max_open_readers : int or None, default 1000
        Upper bound on how many per-cell ``.cz`` files hold a live file
        descriptor at once. Past this limit the least-recently-used reader is
        *detached* — its fd / mmap is released (so the file stops counting
        against ``ulimit -n``) but its parsed header / chunk index stay in
        memory, so re-acquiring it only re-mmaps instead of re-parsing. This
        caps live fds (preventing ``OSError: Too many open files``) while
        keeping re-opens cheap. The reference / index files and any ``catcz``'d
        multi-cell file are not counted. ``None`` / ``0`` disables eviction.

    Example
    -------
    >>> loader = CzWindowLoader(
    ...     reference='~/Ref/hg38/hg38_with_chrL.allc.cz',
    ...     cells='~/Projects/test_cytozip/benchmark/cz/',
    ...     index='~/Ref/hg38/hg38_with_chrL.CGN.cz', threads=8)
    >>> loader.cell_ids                       # row order (no data read)
    ['cellA', 'cellB', ...]
    >>> for w in loader.iter_windows('chr1', binsize=100_000):
    ...     w.mc, w.cov                        # (n_cells, sites)
    >>> loader.close()
    """

    def __init__(self, reference, cells, index=None, mc_col=None, cov_col=None,
                 dtype=np.int32, threads=1, max_open_readers='auto',
                 segment_bytes=32 * 1024 * 1024, cohort_index="auto",
                 open_threads=None):
        """Open the reference / index / cells and resolve cell order (see the
        class docstring for the parameters).

        ``cohort_index`` selects the ``.czi`` cohort index
        (:mod:`cytozip.cohort`): ``"auto"`` (default) uses an **existing**
        ``<dir>/cohort.czi`` for a cell directory (build one with ``czip czi
        -I <dir>``; nothing is ever written into a data directory
        automatically) and lets the Reader handle ``<file>.czi`` for a
        ``catcz``'d file; ``"build"`` additionally builds ``<dir>/cohort.czi``
        when it is missing; a path / :class:`~cytozip.cohort.CohortIndex`
        uses that index; ``False`` ignores indexes. With an index, cells are
        enumerated and opened with zero I/O and the block tables of a
        chromosome are read for all cells in one go.

        ``open_threads`` sizes the thread pool used only to enumerate / open
        the cell files at construction (pure latency on network file
        systems); default ``max(threads, min(32, n_files))``.

        ``max_open_readers`` bounds how many per-cell ``.cz`` files hold a live
        file descriptor at once: past the limit the least-recently-used reader
        is *detached* (fd / mmap released, parsed metadata kept), so a huge
        per-cell cohort can't exhaust the process fd limit (``OSError: Too many
        open files``) yet re-opening stays cheap (just re-mmap, no re-parse).
        The reference / index files and any ``catcz``'d multi-cell file are not
        counted. Set to ``None`` / ``0`` to disable eviction (keep all open).
        The default ``'auto'`` derives the budget from this process' open-file
        soft limit (``RLIMIT_NOFILE`` is per process; other programs on the
        host do not consume it): the limit minus the descriptors the process
        already holds minus a reserve of 25% (>= 512) for files opened later,
        at least 256 (see :func:`_auto_max_open_readers`). With the common
        1024 limit that is ~500; with ``ulimit -n 20480`` every cell of a
        large cohort stays open. Keep it above ``n_cells`` whenever the limit
        allows -- when cells outnumber the budget, every read segment
        detaches / re-attaches the surplus readers, which roughly doubles
        streaming time.

        ``segment_bytes`` bounds the transient ``(n_cells, segment_sites)``
        mc + cov matrices built per read segment by :meth:`iter_windows`
        when ``max_sites`` is not given: the auto segment length is the
        largest whole number of ``.cz`` blocks whose selected sites fit the
        budget (at least one block). Per-cell Python/GIL overhead is paid
        once per (cell, segment), so larger segments stream faster, but a
        segment is read in full before its first window is yielded; the
        default 32 MB gives ~4 blocks for 300 cells (int32, CGN index).
        """
        self.dtype = dtype
        self.segment_bytes = int(segment_bytes) if segment_bytes else 0
        self.threads = int(threads)
        if isinstance(max_open_readers, str) and max_open_readers == 'auto':
            max_open_readers = _auto_max_open_readers()
        self._max_open = int(max_open_readers) if max_open_readers else 0
        # Per-cell readers live in a bounded LRU cache (``_readers``); an entry
        # is *pinned* while a read is using it and is never evicted then.
        # ``_lru_lock`` guards both the LRU order and the pin counts.
        self._readers = collections.OrderedDict()
        self._detached_readers = {}   # path -> fd-released Reader (metadata kept)
        self._pinned = collections.Counter()
        self._lru_lock = threading.Lock()
        # Per-path spare-Reader pools for threaded reads on a shared file: a
        # Reader carries transient decode state (block buffer + file position),
        # so cells that live in one file (a ``catcz``'d multi-cell ``.cz``)
        # can't be read concurrently through a single Reader. Threads borrow a
        # private Reader here and return it after each read.
        self._pool_lock = threading.Lock()
        # Lazily-created thread pool reused by every multi-cell read (instead
        # of spinning up a new ThreadPoolExecutor per window segment / chrom).
        self._executor = None
        self._executor_pid = None
        self._exec_lock = threading.Lock()
        self._reader_pools = {}
        self._pooled_readers = []
        self._shared_paths = set()
        # Reference and index stay open for the loader's lifetime (touched on
        # every window), so they bypass the LRU and its budget.
        self._ref = Reader(os.path.abspath(os.path.expanduser(reference)),
                           mmap_advise="random")
        self._ref.advise_sequential()
        self._ref_dt = _reader_np_dtype(self._ref)
        self._ref_pos_name = self._ref.header["columns"][_find_pos_col(self._ref)]
        self._ix = None
        if index is not None:
            self._ix = Reader(os.path.abspath(os.path.expanduser(index)),
                              mmap_advise="random")
        # Enumerate cells by opening each unique file through the LRU (so even
        # here we never hold more than ``max_open_readers`` open); a file is
        # pinned only while its structure is read, then released / evictable.
        paths = _resolve_cell_paths(cells)
        unique_paths = list(dict.fromkeys(paths))
        self._czi = None
        self._czi_disabled = cohort_index is False
        self._spec_src = {}
        self._tails_by_dim = collections.OrderedDict()
        self._pool_primary = {}
        self._resolve_cohort_index(cells, cohort_index, unique_paths, open_threads)

        def _enum(p):
            r, kind = self._acquire_reader(p)
            try:
                return _specs_from_reader(p, r)
            finally:
                self._release_reader(p, r, kind)

        path_specs = _specs_from_czi(unique_paths, self._czi) if self._czi is not None else None
        if path_specs is None:
            path_specs = {}
            n_open = open_threads or max(self.threads, min(32, len(unique_paths)))
            if n_open > 1 and len(unique_paths) > 1:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=int(n_open)) as ex:
                    for p, specs in zip(unique_paths, ex.map(_enum, unique_paths)):
                        path_specs[p] = specs
            else:
                for p in unique_paths:
                    path_specs[p] = _enum(p)
        # Derive (path, suffix) cell specs in the caller's path order.
        self._specs = []
        for p in paths:
            self._specs.extend(path_specs[p])
        if not self._specs:
            raise ValueError("no cells resolved from `cells` argument")
        self.cell_ids = [_spec_cell_id(p, s) for (p, s) in self._specs]
        # A path carrying more than one cell (a ``catcz``'d file) needs a
        # private Reader per concurrent read; per-cell paths keep the shared one.
        _counts = collections.Counter(p for (p, _s) in self._specs)
        self._shared_paths = {p for p, c in _counts.items() if c > 1}
        first = self._specs[0][0]
        r0, kind0 = self._acquire_reader(first)
        try:
            cols = r0.header["columns"]
        finally:
            self._release_reader(first, r0, kind0)
        self.mc_col = _resolve_col(cols, mc_col, 0)
        self.cov_col = _resolve_col(cols, cov_col, -1)
        self._sel_cache = {}   # chrom dim -> 0-based sel_ids (or None)
        self._ref_cache = {}   # chrom dim -> (pos, n_sites): reference axis reuse

    def _resolve_cohort_index(self, cells, cohort_index, unique_paths, open_threads):
        """Pick / build the cohort index for the cells (see ``__init__``)."""
        if cohort_index is False or cohort_index is None:
            return
        idx = None
        if isinstance(cohort_index, _cohort.CohortIndex):
            idx = cohort_index
        elif isinstance(cohort_index, str) and cohort_index != "auto":
            idx = _cohort.CohortIndex.load(cohort_index)
            if idx is None:
                raise ValueError(f"cohort index {cohort_index!r} missing or stale")
        else:
            idx = _cohort.load_for(unique_paths[0]) if unique_paths else None
            is_dir = isinstance(cells, str) and os.path.isdir(os.path.expanduser(cells))
            if (idx is None and is_dir and cohort_index == "build"
                    and _cohort.auto_czi_enabled()):
                d = os.path.abspath(os.path.expanduser(cells))
                if os.access(d, os.W_OK):
                    from loguru import logger
                    logger.info("building cohort index {} for {} cells (one-time)",
                                _cohort.czi_path_for(d), len(unique_paths))
                    try:
                        idx = _cohort.CohortIndex.build(
                            d, threads=open_threads or max(self.threads, 16))
                    except OSError as e:
                        logger.warning("cohort index not built: {}", e)
                        idx = None
                    _cohort.forget_dir(d)
        if idx is None:
            return
        srcs = {}
        for p in unique_paths:
            i = idx.source_index(p)
            if i is None:
                return                      # index does not cover these cells
            srcs[p] = i
        self._czi = idx
        self._spec_src = srcs

    def _inject_tail(self, r, path, key):
        """Seed ``r``'s chunk-tail cache for chunk ``key`` from the cohort
        index (no tail read). Tables for a whole first-key value (e.g. one
        chromosome, all cells) are fetched with one read and kept for the
        two most recent values."""
        idx = self._czi
        if idx is None:
            return
        dim0 = key[0]
        tails = self._tails_by_dim.get(dim0)
        if tails is None:
            with self._pool_lock:
                tails = self._tails_by_dim.get(dim0)
                if tails is None:
                    tails = idx.tails_for_dim0(dim0)
                    self._tails_by_dim[dim0] = tails
                    while len(self._tails_by_dim) > 2:
                        self._tails_by_dim.popitem(last=False)
        t = tails.get((self._spec_src.get(path, 0), tuple(key)))
        if t is not None and t['start'] not in r._chunk_tail_cache:
            r._cache_tail(t['start'], t)

    def __getstate__(self):
        raise TypeError(
            "CzWindowLoader holds open file handles, locks and a thread pool "
            "and cannot be pickled. With torch use "
            "DataLoader(dataset, num_workers=0) (the loader already reads "
            "cells in parallel threads and can prefetch), or construct the "
            "loader inside each worker process.")

    def _get_executor(self):
        """Return the loader's persistent worker pool (created on first use).

        Re-created after a ``fork`` (e.g. torch DataLoader workers): a child
        inherits the executor object but not its threads, so reusing it would
        hang.
        """
        ex = self._executor
        pid = os.getpid()
        if ex is not None and self._executor_pid == pid:
            return ex
        with self._exec_lock:
            if self._executor is None or self._executor_pid != pid:
                from concurrent.futures import ThreadPoolExecutor
                self._executor = ThreadPoolExecutor(
                    max_workers=self.threads, thread_name_prefix="cz-loader")
                self._executor_pid = pid
            return self._executor

    @property
    def chroms(self):
        """List of chromosome names in the reference (in on-disk order)."""
        return [k[0] for k in self._ref.chunk_key2offset]

    def _acquire_reader(self, path):
        """Borrow a Reader for ``path`` for exclusive use during one read.

        Per-cell paths come from a bounded LRU cache: at most
        ``max_open_readers`` files stay open, so a large per-cell cohort can't
        exhaust file descriptors. The borrowed reader is *pinned* so eviction
        can't close it mid-read. A ``catcz``'d file read by several threads
        instead gets a private reader from a per-path pool (its cells share one
        file and would otherwise clobber a single decode buffer). Returns
        ``(reader, kind)``; pass both to :meth:`_release_reader`.
        """
        if self.threads > 1 and path in self._shared_paths:
            with self._pool_lock:
                pool = self._reader_pools.get(path)
                if pool:
                    return pool.pop(), "pool"
                primary = self._pool_primary.get(path) or self._readers.get(path)
            if primary is not None:
                # same file: reuse its parsed CZIX / tail cache / cohort index
                r = Reader(path, mmap_advise="random", czi=False,
                           chunk_index=primary.chunk_key2offset)
                r.share_metadata_from(primary)
            else:
                r = self._open_reader(path)
            with self._pool_lock:
                self._pooled_readers.append(r)
                self._pool_primary.setdefault(path, r)
            return r, "pool"
        with self._lru_lock:
            r = self._readers.get(path)
            if r is not None:
                self._readers.move_to_end(path)
                self._pinned[path] += 1
                self._evict_locked()
                return r, "lru"
            detached = self._detached_readers.pop(path, None)
        # Outside the lock: reattach a previously-detached reader (cheap
        # re-mmap that reuses its parsed metadata) or open a fresh one. A
        # non-shared path is only acquired by one thread at a time, so there
        # is no duplicate-open race.
        if detached is not None:
            detached.reattach()
            r = detached
        else:
            r = self._open_reader(path)
        with self._lru_lock:
            self._readers[path] = r
            self._pinned[path] += 1
            self._evict_locked()
        return r, "lru"

    def _open_reader(self, path):
        """Open a cell file, through the cohort index when it covers it."""
        src = self._spec_src.get(path)
        if self._czi is not None and src is not None:
            return Reader(path, mmap_advise="random", czi=self._czi, czi_source=src)
        if self._czi_disabled:
            return Reader(path, mmap_advise="random", czi=False)
        r = Reader(path, mmap_advise="random")
        # a catcz'd file may have resolved its own <file>.czi: adopt it
        if self._czi is None and getattr(r, '_czi', None) is not None:
            self._czi = r._czi
            self._spec_src[path] = r._czi_src
        return r

    def _release_reader(self, path, r, kind):
        """Return a Reader borrowed from :meth:`_acquire_reader`."""
        if kind == "pool":
            with self._pool_lock:
                self._reader_pools.setdefault(path, []).append(r)
            return
        with self._lru_lock:
            n = self._pinned.get(path, 0) - 1
            if n > 0:
                self._pinned[path] = n
            else:
                self._pinned.pop(path, None)
            self._evict_locked()

    def _evict_locked(self):
        """Detach least-recently-used *unpinned* readers above the budget.

        Caller must hold ``self._lru_lock``. An evicted reader releases its
        fd / mmap (so the file stops counting against the fd limit) but keeps
        its parsed metadata, moving to ``_detached_readers``; re-acquiring it
        later only re-mmaps instead of re-parsing. Pinned (in-use) readers are
        never touched, so the open count may briefly exceed the budget when
        more than ``max_open_readers`` reads run concurrently.
        """
        if not self._max_open:
            return
        while len(self._readers) > self._max_open:
            victim = None
            for p in self._readers:            # oldest first
                if p not in self._pinned:
                    victim = p
                    break
            if victim is None:
                break                          # everything currently open is pinned
            vr = self._readers.pop(victim)
            if vr.detach():                    # free fd, keep parsed metadata
                self._detached_readers[victim] = vr
            else:                              # non-detachable -> full close
                try:
                    vr.close()
                except Exception:
                    pass

    def _sel_ids(self, dim):
        """0-based context-index row ids for a chrom, cached; None if no index."""
        if self._ix is None:
            return None
        hit = self._sel_cache.get(dim)
        if hit is not None:
            return hit
        sel = np.empty(0, dtype=np.int64)
        if dim in self._ix.chunk_key2offset:
            ids = self._ix.get_ids_from_index(dim)
            if ids.ndim == 1:
                sel = ids.astype(np.int64, copy=False) - 1
        self._sel_cache[dim] = sel
        return sel

    def _load_one_cell(self, spec, dim, n_sites, sel_ids):
        """Return one cell's ``(mc_row, cov_row)`` for chunk ``dim``, gathered to
        ``sel_ids`` (context filter) when given. A missing or length-mismatched
        chunk yields zero rows."""
        path, suffix = spec
        nsel = n_sites if sel_ids is None else sel_ids.shape[0]
        r, kind = self._acquire_reader(path)
        try:
            key = (dim[0],) + suffix if suffix else dim
            if key not in r.chunk_key2offset:
                return np.zeros(nsel, self.dtype), np.zeros(nsel, self.dtype)
            self._inject_tail(r, path, key)
            raw = r.fetch_chunk_bytes(key)
            if not raw:
                return np.zeros(nsel, self.dtype), np.zeros(nsel, self.dtype)
            arr = np.frombuffer(raw, dtype=_reader_np_dtype(r))
            if arr.shape[0] != n_sites:
                r.release_chunk(key)
                return np.zeros(nsel, self.dtype), np.zeros(nsel, self.dtype)
            mc_full = arr[self.mc_col]
            cov_full = arr[self.cov_col]
            if sel_ids is not None:
                mc_row = mc_full[sel_ids].astype(self.dtype, copy=False)
                cov_row = cov_full[sel_ids].astype(self.dtype, copy=False)
            else:
                mc_row = mc_full.astype(self.dtype, copy=False)
                cov_row = cov_full.astype(self.dtype, copy=False)
            r.release_chunk(key)
            return mc_row, cov_row
        finally:
            self._release_reader(path, r, kind)

    def _chrom_axis(self, dim):
        """Return ``(pos, n_sites, sel_ids)`` for a chrom, caching the (small)
        reference axis so repeated loads never re-decompress the reference chunk.
        """
        sel_ids = self._sel_ids(dim)
        hit = self._ref_cache.get(dim)
        if hit is not None:
            pos, n_sites = hit
            return pos, n_sites, sel_ids
        ref_arr = np.frombuffer(self._ref.fetch_chunk_bytes(dim),
                                dtype=self._ref_dt)
        n_sites = ref_arr.shape[0]
        pos_col = ref_arr[self._ref_pos_name]
        # Gather the context-filtered positions BEFORE the int64 cast so we
        # never materialise a full-chromosome int64 pos array (the reference
        # holds every C; the CG/CH subset is a small fraction).
        if sel_ids is not None:
            pos = pos_col[sel_ids].astype(np.int64, copy=False)
        else:
            pos = pos_col.astype(np.int64, copy=True)
        self._ref.release_chunk(dim)
        self._ref_cache[dim] = (pos, n_sites)
        return pos, n_sites, sel_ids

    def _region_axis(self, dim, start, end):
        """Reference axis for the window ``[start, end)`` only, decoding just
        the reference blocks that cover it (bisect on the per-block
        ``first_coords``) instead of the whole chromosome -- turns the
        ~1-2 s fixed cost per :meth:`load_region` on a human chromosome into
        a few ms. Returns ``(abs0, abs1, pos, sel_local, n_sites)`` with the
        same meaning as the whole-chromosome path, or ``None`` when the
        reference has no ``first_coords`` (caller falls back)."""
        r = self._ref
        if not r._load_chunk(r.chunk_key2offset[dim], jump=False):
            return None
        fc = r._chunk_block_first_coords
        if not fc:
            return None
        unit = self._ref_dt.itemsize
        n_sites = r._chunk_data_len // unit
        b0 = max(bisect.bisect_right(fc, start) - 1, 0)
        b1 = max(bisect.bisect_left(fc, end) - 1, b0)
        parts = r._load_blocks_span(b0, b1)
        buf = parts[0] if len(parts) == 1 else b"".join(parts)
        if getattr(r, "_delta_cols", ()):
            row_first = b0 * (_BLOCK_MAX_LEN // unit)      # record-aligned blocks
            arr = np.frombuffer(buf, dtype=self._ref_dt, count=len(buf) // unit)
        else:
            base = b0 * _BLOCK_MAX_LEN
            lead = (-base) % unit                           # record spilt from b0-1
            row_first = (base + lead) // unit
            arr = np.frombuffer(buf, dtype=self._ref_dt, offset=lead,
                                count=(len(buf) - lead) // unit)
        pos_col = arr[self._ref_pos_name]
        lo = int(np.searchsorted(pos_col, start, side="left"))
        hi = int(np.searchsorted(pos_col, end, side="left"))
        abs0, abs1 = row_first + lo, row_first + hi
        sel_ids = self._sel_ids(dim)
        if sel_ids is None:
            return abs0, abs1, pos_col[lo:hi].astype(np.int64), None, n_sites
        i0 = int(np.searchsorted(sel_ids, abs0, side="left"))
        i1 = int(np.searchsorted(sel_ids, abs1, side="left"))
        sel = sel_ids[i0:i1]
        if sel.size == 0:
            return abs0, abs0, np.empty(0, np.int64), np.empty(0, np.int64), n_sites
        pos = pos_col[sel - row_first].astype(np.int64)
        a0, a1 = int(sel[0]), int(sel[-1]) + 1
        return a0, a1, pos, (sel - a0).astype(np.int64, copy=False), n_sites

    def _read_one_cell_range(self, spec, dim, abs0, abs1, sel_local, width,
                             n_sites):
        """Return one cell's ``(mc_row, cov_row)`` for the reference row range
        ``[abs0, abs1)`` of chunk ``dim``, decompressing **only the blocks that
        cover that range** (not the whole chromosome). When ``sel_local`` is
        given the rows are further gathered to those in-range positions (context
        filter). A missing / length-mismatched chunk yields zero rows.
        """
        path, suffix = spec
        r, kind = self._acquire_reader(path)
        try:
            key = (dim[0],) + suffix if suffix else dim

            def zero():
                return (np.zeros(width, self.dtype), np.zeros(width, self.dtype))
            if key not in r.chunk_key2offset:
                return zero()
            np_dt = _reader_np_dtype(r)
            unit = np_dt.itemsize
            self._inject_tail(r, path, key)
            if not r._load_chunk(r.chunk_key2offset[key], jump=False):
                return zero()
            if r._chunk_data_len // unit != n_sites:
                return zero()  # not row-aligned to the reference -> zeros
            if getattr(r, "_delta_cols", ()):
                # Delta blocks are record-aligned (different geometry):
                # gather exactly the requested rows block-by-block instead
                # of decoding the whole chromosome.
                if sel_local is None:
                    rows = np.arange(abs0, abs1, dtype=np.int64)
                else:
                    rows = sel_local + abs0  # int64, see _abs_range_for
                arr = r._gather_loaded_rows(rows, np_dt)
                sel_local = None
            else:
                # Non-delta blocks hold exactly _BLOCK_MAX_LEN decompressed
                # bytes each (except the last), so record r starts at byte
                # r*unit and block b at byte b*_BLOCK_MAX_LEN. Slicing the
                # covering block range + one gather is cheaper than any
                # per-block bookkeeping for realistic (context-index)
                # densities, where every block holds selected rows.
                byte0 = abs0 * unit
                byte1 = abs1 * unit
                blk0 = byte0 // _BLOCK_MAX_LEN
                blk1 = (byte1 - 1) // _BLOCK_MAX_LEN
                # One read for the whole covering block range (instead of
                # 4 reads per block); decoded buffers are not LRU-cached: a
                # streaming sweep never revisits a block.
                parts = r._load_blocks_span(blk0, blk1)
                buf = parts[0] if len(parts) == 1 else b"".join(parts)
                local0 = byte0 - blk0 * _BLOCK_MAX_LEN
                local1 = byte1 - blk0 * _BLOCK_MAX_LEN
                arr = np.frombuffer(buf[local0:local1], dtype=np_dt)
            mc_full = arr[self.mc_col]
            cov_full = arr[self.cov_col]
            if sel_local is not None:
                return (mc_full[sel_local].astype(self.dtype, copy=False),
                        cov_full[sel_local].astype(self.dtype, copy=False))
            return (mc_full.astype(self.dtype, copy=False),
                    cov_full.astype(self.dtype, copy=False))
        finally:
            self._release_reader(path, r, kind)

    def _read_all_cells_range(self, dim, abs0, abs1, sel_local, width, n_sites):
        """Read reference row range ``[abs0, abs1)`` (gathered to ``sel_local``
        when given) across all cells into ``(n_cells, width)`` mc / cov."""
        n_cells = len(self._specs)
        mc = np.zeros((n_cells, width), dtype=self.dtype)
        cov = np.zeros((n_cells, width), dtype=self.dtype)

        def _fill(i):
            mc[i], cov[i] = self._read_one_cell_range(
                self._specs[i], dim, abs0, abs1, sel_local, width, n_sites)

        if self.threads > 1 and n_cells > 1:
            list(self._get_executor().map(_fill, range(n_cells)))
        else:
            for i in range(n_cells):
                _fill(i)
        return mc, cov

    def _abs_range_for(self, sel_ids, fs, fe):
        """Absolute reference row range ``[abs0, abs1)`` + in-range gather for a
        filtered-index slice ``[fs, fe)``. Returns ``(abs0, abs1, sel_local)``
        (``sel_local`` is ``None`` when no context filter is active)."""
        if sel_ids is None:
            return fs, fe, None
        abs0 = int(sel_ids[fs])
        abs1 = int(sel_ids[fe - 1]) + 1
        sel_local = (sel_ids[fs:fe] - abs0).astype(np.int64, copy=False)
        return abs0, abs1, sel_local

    def load_region(self, chrom, start, end):
        """Load a single genomic window ``[start, end)`` across all cells,
        reading **only the blocks covering that window** — never the whole
        chromosome.

        Returns ``(pos, mc, cov)`` where ``pos`` is 1-D (sites in the window,
        after any context filter) and ``mc`` / ``cov`` are ``(n_cells, n_sites)``
        in :attr:`cell_ids` row order. Peak memory is
        ``~2 * n_cells * n_sites_in_window * itemsize`` instead of the whole
        chromosome.
        """
        dim = (chrom,)
        if dim not in self._ref.chunk_key2offset:
            raise ValueError(f"chromosome {chrom!r} not in reference")
        n_cells = len(self._specs)
        if dim not in self._ref_cache:
            # Whole-chromosome axis not loaded yet: decode only the reference
            # blocks covering the window (a few ms instead of ~1-2 s).
            res = self._region_axis(dim, start, end)
            if res is not None:
                abs0, abs1, pos, sel_local, n_sites = res
                if abs1 <= abs0 or pos.size == 0:
                    return (pos, np.zeros((n_cells, 0), self.dtype),
                            np.zeros((n_cells, 0), self.dtype))
                mc, cov = self._read_all_cells_range(
                    dim, abs0, abs1, sel_local, pos.size, n_sites)
                return pos, mc, cov
        pos, n_sites, sel_ids = self._chrom_axis(dim)
        lo = int(np.searchsorted(pos, start, side="left"))
        hi = int(np.searchsorted(pos, end, side="left"))
        if hi <= lo:
            return (pos[lo:hi], np.zeros((n_cells, 0), self.dtype),
                    np.zeros((n_cells, 0), self.dtype))
        abs0, abs1, sel_local = self._abs_range_for(sel_ids, lo, hi)
        mc, cov = self._read_all_cells_range(
            dim, abs0, abs1, sel_local, hi - lo, n_sites)
        return pos[lo:hi], mc, cov

    def _iter_windows_streaming(self, chrom, binsize, min_sites, max_sites,
                                prefetch=False):
        """Low-memory window stream: process the chromosome in row-segments of
        about ``max_sites`` reference rows, reading only the blocks covering
        each segment (each block decompressed at most once).

        A single bin larger than the cap is *not* split — it becomes its own
        (over-cap) segment, so a window spanning several blocks is always read
        as one contiguous range. Segments are found lazily via ``searchsorted``
        (no per-bin Python loop) so an early ``break`` only reads a segment or
        two. With ``prefetch`` the next segment(s) are read on a background
        thread while the current segment's windows are consumed.
        """
        dim = (chrom,)
        if dim not in self._ref.chunk_key2offset:
            raise ValueError(f"chromosome {chrom!r} not in reference")
        pos, n_sites, sel_ids = self._chrom_axis(dim)
        if pos.shape[0] == 0:
            return
        bin_ids = pos // binsize
        boundaries = np.flatnonzero(np.diff(bin_ids)) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [bin_ids.shape[0]]))
        nbins = starts.shape[0]
        # Segment cap in reference rows; auto ≈ one .cz block (aligns reads to a
        # decompression unit) unless the caller overrides via ``max_sites``.
        if max_sites is None:
            r0, kind0 = self._acquire_reader(self._specs[0][0])
            try:
                unit = _reader_np_dtype(r0).itemsize
            finally:
                self._release_reader(self._specs[0][0], r0, kind0)
            rows_per_block = max(1, _BLOCK_MAX_LEN // unit)
            # Grow the segment to several blocks while the per-segment
            # (n_cells, sites) mc+cov matrices stay within ``segment_bytes``.
            density = pos.shape[0] / max(1, n_sites)  # selected / all rows
            per_block = (len(self._specs) * 2 * np.dtype(self.dtype).itemsize
                         * rows_per_block * density)
            k = int(self.segment_bytes // max(per_block, 1.0)) if self.segment_bytes else 1
            cap = rows_per_block * int(min(max(k, 1), 64))
        else:
            cap = int(max_sites) if int(max_sites) > 0 else pos.shape[0]
        # Absolute reference-row start/end of each bin (filtered indices map
        # back to absolute rows via sel_ids). Both are ascending -> segment
        # boundaries come from a single searchsorted, not an O(nbins) loop.
        if sel_ids is None:
            bin_start_abs = starts
            bin_end_abs = ends
        else:
            bin_start_abs = sel_ids[starts]
            bin_end_abs = sel_ids[ends - 1] + 1

        def _segments():
            si = 0
            while si < nbins:
                seg_start_abs = int(bin_start_abs[si])
                sj = int(np.searchsorted(bin_end_abs, seg_start_abs + cap,
                                         side="right"))
                if sj <= si:
                    sj = si + 1  # a single over-cap bin stands alone
                seg_fs = int(starts[si])
                seg_fe = int(ends[sj - 1])
                abs0 = seg_start_abs
                abs1 = int(bin_end_abs[sj - 1])
                sel_local = (None if sel_ids is None
                             else (sel_ids[seg_fs:seg_fe] - abs0).astype(
                                 np.int64, copy=False))
                yield (si, sj, seg_fs, seg_fe, abs0, abs1, sel_local)
                si = sj

        def _read(seg):
            _si, _sj, seg_fs, seg_fe, abs0, abs1, sel_local = seg
            return self._read_all_cells_range(
                dim, abs0, abs1, sel_local, seg_fe - seg_fs, n_sites)

        def _emit(seg, mc_seg, cov_seg):
            si, sj, seg_fs, _fe, _a0, _a1, _sl = seg
            for k in range(si, sj):
                fs = int(starts[k])
                fe = int(ends[k])
                if fe - fs < min_sites:
                    continue
                b = int(bin_ids[fs])
                lo = fs - seg_fs
                hi = fe - seg_fs
                yield Window(chrom=chrom, start=b * binsize,
                             end=b * binsize + binsize,
                             pos=pos[fs:fe], mc=mc_seg[:, lo:hi],
                             cov=cov_seg[:, lo:hi])

        # prefetch depth = number of already-read segments buffered ahead.
        depth = (1 if prefetch is True
                 else int(prefetch) if (prefetch and int(prefetch) > 0) else 0)
        if depth == 0:
            for seg in _segments():
                mc_seg, cov_seg = _read(seg)
                yield from _emit(seg, mc_seg, cov_seg)
            return

        # A single background worker reads segments in order into a bounded
        # queue, so reader state stays touched by one thread at a time (safe)
        # while the consumer overlaps window use with the next segment's read.
        import queue as _queue
        import threading
        from concurrent.futures import ThreadPoolExecutor
        q = _queue.Queue(maxsize=depth)
        stop = threading.Event()
        err = []
        _STOP = object()

        def _produce():
            try:
                for seg in _segments():
                    if stop.is_set():
                        return
                    try:
                        payload = (seg,) + _read(seg)
                    except BaseException as e:  # surface read errors downstream
                        err.append(e)
                        return
                    while not stop.is_set():
                        try:
                            q.put(payload, timeout=0.25)
                            break
                        except _queue.Full:
                            continue
            finally:
                try:
                    q.put(_STOP, timeout=0.25)
                except _queue.Full:
                    pass

        ex = ThreadPoolExecutor(max_workers=1)
        fut = ex.submit(_produce)
        try:
            while True:
                item = q.get()
                if item is _STOP:
                    break
                seg, mc_seg, cov_seg = item
                yield from _emit(seg, mc_seg, cov_seg)
            if err:
                raise err[0]
        finally:
            # Unblock a producer parked on a full queue, then wait for it:
            # the producer touches shared Readers, so it must be finished
            # before the loader is reused / closed. A ``put`` racing the
            # drain is bounded by ``stop`` + the put timeout.
            stop.set()
            while not fut.done():
                try:
                    while True:
                        q.get_nowait()
                except _queue.Empty:
                    pass
                try:
                    fut.result(timeout=0.05)
                except Exception:
                    pass
            ex.shutdown(wait=True)

    def load_chrom(self, chrom):
        """Load one chromosome across all cells → ``(pos, mc, cov)``.

        ``pos`` is 1-D (length ``n_sites`` after any context filter); ``mc`` /
        ``cov`` are ``(n_cells, n_sites)`` in :attr:`cell_ids` row order. This
        materialises the whole chromosome in RAM; for window-by-window training
        use :meth:`iter_windows` (streaming) or :meth:`load_region` instead.
        """
        dim = (chrom,)
        if dim not in self._ref.chunk_key2offset:
            raise ValueError(f"chromosome {chrom!r} not in reference")
        pos, n_sites, sel_ids = self._chrom_axis(dim)
        n_cells = len(self._specs)
        nsel = pos.shape[0]
        mc = np.zeros((n_cells, nsel), dtype=self.dtype)
        cov = np.zeros((n_cells, nsel), dtype=self.dtype)

        def _fill(i):
            mc[i], cov[i] = self._load_one_cell(
                self._specs[i], dim, n_sites, sel_ids)

        if self.threads > 1 and n_cells > 1:
            list(self._get_executor().map(_fill, range(n_cells)))
        else:
            for i in range(n_cells):
                _fill(i)
        return pos, mc, cov

    def iter_windows(self, chrom, binsize=50, min_sites=1, max_sites=None,
                     prefetch=False):
        """Yield :class:`Window` tuples for each non-empty ``binsize`` window.

        Windows are produced in **low-memory streaming mode**: the chromosome
        is processed in row-segments, reading only the ``.cz`` blocks covering
        each segment, so the whole-chromosome ``(n_cells, n_sites)`` matrix is
        never materialised and each block is decompressed at most once.

        Parameters
        ----------
        chrom : str or list
            One chromosome name, or a list/tuple of them streamed in turn.
        binsize : int
            Window width in bp; a site's bin id is ``pos // binsize``.
        min_sites : int, default 1
            Skip windows with fewer than this many sites.
        max_sites : int or None, default None
            Internal read-segment size, in reference rows — how many
            *consecutive bins* are grouped into one block-decompress (it is NOT
            the per-window site count; window size is set by ``binsize``).
            Larger segments read more bins per decompress (less overhead, more
            transient memory ``~n_cells * max_sites``). ``None`` (default)
            auto-sizes it (see below); pass an int only to tune
            memory / overhead. A single bin larger than this is read whole
            (never split). ``None`` (default) auto-sizes it to as many ``.cz``
            blocks as fit the loader's ``segment_bytes`` budget (>= 1 block).
        prefetch : bool or int, default False
            Read the next segment(s) on a background thread while the current
            segment's windows are consumed, overlapping decompression with the
            training step. ``True`` prefetches one segment ahead; an int ``N``
            buffers up to ``N`` already-read segments (memory ``~N * n_cells *
            max_sites``). A single background reader is used, so per-cell reader
            access stays serialized / thread-safe.

            When to enable it:

            * **Enable** (``prefetch=True``) in a real training loop where each
              step does meaningful compute (e.g. a GPU forward/backward per
              window batch): the next segment decompresses in the background
              while the model computes, hiding read latency behind compute.
              This is the main win with ``DataLoader(num_workers=0)``, where
              prefetch is the only overlap mechanism.
            * **Leave off** (default) for a pure data scan / preprocessing /
              benchmark with negligible per-window work — there is nothing to
              overlap, so it only adds queue/thread overhead and buffers extra
              segments in RAM.

            Keep the depth small: ``True`` (1 segment) is usually enough; raise
            to ``2`` only if profiling shows reads are not fully hidden and you
            have the RAM.

        Row order of ``mc`` / ``cov`` follows :attr:`cell_ids`.
        """
        binsize = int(binsize)
        if binsize <= 0:
            raise ValueError("binsize must be a positive integer")
        chroms = [chrom] if isinstance(chrom, str) else list(chrom)
        for c in chroms:
            yield from self._iter_windows_streaming(
                c, binsize, min_sites, max_sites, prefetch)

    def close(self):
        """Close every reader opened by this loader."""
        ex = getattr(self, "_executor", None)
        if ex is not None:
            if self._executor_pid == os.getpid():
                ex.shutdown(wait=True)
            self._executor = None
        readers = []
        if getattr(self, "_ref", None) is not None:
            readers.append(self._ref)
        if getattr(self, "_ix", None) is not None:
            readers.append(self._ix)
        with self._lru_lock:
            readers.extend(self._readers.values())
            readers.extend(self._detached_readers.values())
            self._readers.clear()
            self._detached_readers.clear()
            self._pinned.clear()
        with self._pool_lock:
            readers.extend(self._pooled_readers)
            self._pooled_readers.clear()
            self._reader_pools.clear()
        for r in readers:
            try:
                r.close()
            except Exception:
                pass
        self._ref_cache.clear()

    def __enter__(self):
        """Return self so the loader can be used as a context manager."""
        return self

    def __exit__(self, *exc):
        """Close the loader on context-manager exit."""
        self.close()


# ---------------------------------------------------------------------------
# Public: iterable dataset wrapper (optional torch)
# ---------------------------------------------------------------------------
class CzWindowDataset:
    """Iterable over :class:`Window` tuples, usable as a torch IterableDataset.

    A thin wrapper around :class:`CzWindowLoader` (which opens the reference /
    index / cells once at construction). Iterating re-streams the requested
    chromosome(s). Set ``to_torch=True`` to yield tensors instead of numpy
    arrays (``torch`` is imported lazily only then). :attr:`cell_ids` gives the
    row order on demand without iterating.

    Example
    -------
    >>> ds = CzWindowDataset(
    ...     reference='~/Ref/hg38/hg38_with_chrL.allc.cz',
    ...     cells='~/Projects/test_cytozip/benchmark/cz/',
    ...     chrom='chr1', binsize=100_000,
    ...     index='~/Ref/hg38/hg38_with_chrL.CGN.cz')
    >>> ds.cell_ids            # row order, no data read
    ['cellA', 'cellB', ...]
    >>> for w in ds:
    ...     # w.mc, w.cov: (n_cells, n_sites_in_window)
    ...     ...
    """

    def __init__(self, reference, cells, chrom, binsize, index=None,
                 mc_col=None, cov_col=None, dtype=np.int32,
                 threads=1, min_sites=1, to_torch=False, max_sites=None,
                 prefetch=False, **loader_kwargs):
        """Build the underlying :class:`CzWindowLoader` and store the windowing
        options (see :class:`CzWindowLoader` and
        :meth:`CzWindowLoader.iter_windows` for the parameters).

        Set ``prefetch=True`` for a real training loop (overlaps the next
        segment's decompression with the model step); leave it off for a plain
        data scan — see :meth:`CzWindowLoader.iter_windows` for the full
        guidance. Extra keyword arguments (``max_open_readers``,
        ``segment_bytes``) are forwarded to :class:`CzWindowLoader`.
        """
        self.loader = CzWindowLoader(
            reference, cells, index=index, mc_col=mc_col, cov_col=cov_col,
            dtype=dtype, threads=threads, **loader_kwargs)
        self.chrom = chrom
        self.binsize = binsize
        self.min_sites = min_sites
        self.to_torch = to_torch
        self.max_sites = max_sites
        self.prefetch = prefetch

    @property
    def cell_ids(self):
        """Ordered cell ids (row order of ``mc`` / ``cov``)."""
        return self.loader.cell_ids

    def close(self):
        """Close the underlying loader (releases readers and caches)."""
        self.loader.close()

    def __iter__(self):
        """Stream :class:`Window` tuples for the configured chromosome(s); yields
        torch tensors instead of numpy arrays when ``to_torch`` is set."""
        gen = self.loader.iter_windows(
            self.chrom, self.binsize, min_sites=self.min_sites,
            max_sites=self.max_sites, prefetch=self.prefetch)
        if not self.to_torch:
            yield from gen
            return
        import torch
        for win in gen:
            yield Window(
                chrom=win.chrom, start=win.start, end=win.end,
                pos=torch.from_numpy(np.ascontiguousarray(win.pos)),
                mc=torch.from_numpy(np.ascontiguousarray(win.mc)),
                cov=torch.from_numpy(np.ascontiguousarray(win.cov)))
