#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
dmr.py — Methylation peak calling and differentially-methylated-region (DMR)
analysis tools that read from the cytozip .cz format.

Functions:
  - :func:`call_dmr`: call differentially methylated regions between two
    groups of single-cell ``.cz`` files using a permutation root-mean-square
    (RMS) test (Methylpy / ALLCools style) at each cytosine site, then
    merging adjacent significant sites (DMS) into DMRs.
  - :func:`call_dmr_array`: call DMRs on **methylation array** ``.cz`` files
    (450K / EPIC / MSA) using a per-probe two-sample test (Welch t on
    M-values, or Mann-Whitney on \u03b2) followed by comb-p
    (Stouffer-Liptak ACF + \u0160id\u00e1k) spatial merging.
  - :func:`annot_dmr`: annotate a merged DMR table with hypo/hyper sample
    assignments and delta-beta values.

These pipelines are methylation-specific downstream analyses (MACS3 /
comb-p integration) and therefore live in their own module rather than in
the generic :mod:`cytozip.cz` format layer.

@author: DingWB
"""
import os
import shutil
import multiprocessing
from loguru import logger
from .cz import (Reader, _make_np_dtype, _unique_int_rows,
                 _parse_chrom_whitelist, _mc_cov_columns, np, pd)
from ._mem import (WORKER_BASE_BYTES, memory_budget, bounded_unordered,
                   fmt_bytes)


# =====================================================================
# DMR calling — permutation root-mean-square (RMS) test
#
# Re-implements ALLCools' ``call_dms``/``call_dmr`` (which itself follows
# Methylpy's chi-square style RMS test) on top of the cytozip ``.cz``
# format.  The hot kernel lives in the Cython extension
# :mod:`cytozip.dmr_accel` (built by ``setup.py``); it releases the GIL
# and parallelizes per-site work with OpenMP ``prange``.  The outer
# loop over chunks is therefore left single-threaded so OpenMP can
# fully use all cores.
#
# References
# ----------
# * Schultz et al. (2015), Methylpy.
# * He et al. (2020), ALLCools (`ALLCools/dmr/rms_test.py`,
#   `ALLCools/dmr/call_dms.py`, `ALLCools/dmr/call_dmr.py`).
# =====================================================================
from .dmr_accel import rms_run_sites as _rms_run_sites


# ----- per-worker reader cache --------------------------------------
# When call_dmr submits many chunks to the same worker process via
# ProcessPoolExecutor, opening / closing every Reader on each task
# is wasteful (it re-mmaps the file and re-parses the header).  Cache
# them at module level keyed by absolute path; the cache is local to
# each worker process so it stays consistent with copy-on-write fork
# or fresh spawn.
_READER_CACHE: dict = {}


def _get_cached_reader(path):
    p = os.path.abspath(os.path.expanduser(path))
    r = _READER_CACHE.get(p)
    if r is None:
        r = Reader(p)
        r.advise_sequential()
        _READER_CACHE[p] = r
    return r


def _reader_np_dtype(reader):
    """Return (and cache) the numpy structured dtype for ``reader``.

    The dtype is fully determined by the reader's header and never
    changes once the file is opened, so we attach it as an attribute
    on the Reader object and reuse it across chunks.
    """
    dt = getattr(reader, '_np_dtype_cached', None)
    if dt is None:
        dt = _make_np_dtype(reader.header['formats'],
                            reader.header['columns'])
        try:
            reader._np_dtype_cached = dt
        except Exception:
            pass
    return dt


def _close_cached_readers():
    """Close and clear every reader cached by :func:`_get_cached_reader`."""
    for r in _READER_CACHE.values():
        try:
            r.close()
        except Exception:
            pass
    _READER_CACHE.clear()


def _load_chunk_matrix(specs, dim, mc_col, cov_col, n_sites, sel_ids=None,
                       force_gather=False):
    """Load mc and cov as ``(n_cells, n_out)`` int32 arrays for one chunk.

    ``specs`` is a list of ``(path, suffix)`` cell specs (see
    :func:`_expand_cell_specs`): a per-cell ``.cz`` gives ``suffix=()`` so the
    lookup key is the reference ``dim`` itself, while a cell inside a
    ``catcz``'d file gives ``suffix=(cell_id,)`` so the key becomes
    ``dim + (cell_id,)``. Cells whose chunk is missing or has a different
    length contribute zeros.

    ``sel_ids`` (0-based rows, e.g. from a CG context index) restricts the
    columns to those rows; the gather is applied to the raw (narrow)
    records of each cell *before* the int32 up-cast, so neither the output
    nor any temporary scales with the full chromosome (``n_out =
    len(sel_ids)``). Very sparse selections are block-gathered straight
    from the compressed chunk. ``force_gather`` always takes the block
    gather path (used by the site-window iteration, where every window
    must inflate only its own blocks).
    """
    n = len(specs)
    if sel_ids is not None:
        sel_ids = np.asarray(sel_ids, dtype=np.int64)
        n_out = int(sel_ids.size)
        # <~1.5% of rows: decompressing only the needed blocks beats
        # inflating the whole chunk (same heuristic as cz_to_anndata_sites).
        use_gather = force_gather or n_out * 64 < n_sites
    else:
        n_out = n_sites
        use_gather = False
    mc = np.zeros((n, n_out), dtype=np.int32)
    cov = np.zeros((n, n_out), dtype=np.int32)
    if n_out == 0:
        return mc, cov
    for i, (path, suffix) in enumerate(specs):
        r = _get_cached_reader(path)
        key = dim + suffix
        if key not in r.chunk_key2offset:
            continue
        dt = _reader_np_dtype(r)
        if use_gather:
            # Mirror the inflate path: a cell whose chunk is not reference-
            # aligned contributes zeros instead of raising on OOB rows.
            if (not r._load_chunk(r.chunk_key2offset[key], jump=False)
                    or r._chunk_data_len // r._unit_size != n_sites):
                r.release_chunk(key)
                continue
            arr = r.gather_rows(key, sel_ids, dtype=dt)
            r.release_chunk(key)
            if arr.shape[0] != n_out:
                continue
        else:
            raw = r.fetch_chunk_bytes(key)
            r.release_chunk(key)
            if not raw:
                continue
            arr = np.frombuffer(raw, dtype=dt)
            if arr.shape[0] != n_sites:
                continue
            if sel_ids is not None:
                arr = arr[sel_ids]
            del raw
        mc[i] = arr[mc_col]
        cov[i] = arr[cov_col]
    return mc, cov


def _expand_cell_specs(paths):
    """Expand group ``.cz`` paths into ``(path, suffix)`` per-cell specs.

    A per-cell ``.cz`` (``chunk_dims=['chrom']``) yields a single spec
    ``(path, ())``. A ``catcz``'d multi-cell ``.cz``
    (``chunk_dims=['chrom', 'cell_id', ...]``) yields one spec per unique
    non-chromosome key suffix, so each contained cell becomes a separate
    sample. Chromosome is assumed to be axis 0 (the ``catcz`` convention),
    so the suffix is ``chunk_key[1:]``. This lets DMR callers accept either
    many per-cell files or one catted file (or a mix) interchangeably.
    """
    specs = []
    for p in paths:
        r = Reader(p, mmap_advise="random")
        try:
            if len(r.header['chunk_dims']) <= 1:
                specs.append((p, ()))
            else:
                seen = set()
                for k in r.chunk_key2offset:
                    suffix = k[1:]
                    if suffix not in seen:
                        seen.add(suffix)
                        specs.append((p, suffix))
        finally:
            r.close()
    return specs


def _resolve_mc_cov_cols(path, mc_col=None, cov_col=None):
    """``(mc_col, cov_col)`` names from a cell ``.cz`` header: ints are
    column indices, ``None`` defaults to the first / last column."""
    r = Reader(path, mmap_advise="random")
    try:
        return _mc_cov_columns(r.header['columns'], mc_col, cov_col)
    finally:
        r.close()


def _reference_chunk_keys(ref_path, chroms=None, require=True):
    """Chunk keys of the reference, optionally restricted to a chrom
    whitelist (see :func:`_parse_chrom_whitelist`)."""
    r = Reader(ref_path, mmap_advise="random")
    try:
        keys = list(r.chunk_key2offset)
    finally:
        r.close()
    if chroms is not None:
        wl = _parse_chrom_whitelist(chroms)
        keys = [k for k in keys if k[0] in wl]
    if require and not keys:
        raise ValueError("No matching chunks in reference.")
    return keys


def _two_group_inputs(group_a, group_b, reference, index, mc_col, cov_col,
                      chroms, no_index_hint):
    """Shared preamble of :func:`call_dmr` / :func:`call_dmr_ch`: resolve
    both groups' paths (and their per-cell specs), the reference / index
    paths, the mc / cov column names and the reference chunk keys. Warns
    with ``no_index_hint`` when no context index is given."""
    a_paths = _resolve_paths(group_a)
    b_paths = _resolve_paths(group_b)
    if not a_paths or not b_paths:
        raise ValueError("group_a and group_b must each contain >=1 .cz file")
    ref_path = os.path.abspath(os.path.expanduser(reference))
    index_path = (os.path.abspath(os.path.expanduser(index))
                  if index else None)
    if index_path is None:
        logger.warning(no_index_hint)
    mc_col, cov_col = _resolve_mc_cov_cols(a_paths[0], mc_col, cov_col)
    chunk_keys = _reference_chunk_keys(ref_path, chroms)
    # Expand any catcz'd multi-cell inputs into per-cell specs so a single
    # catted file behaves exactly like the equivalent set of per-cell files.
    return (ref_path, index_path, mc_col, cov_col, chunk_keys,
            _expand_cell_specs(a_paths), _expand_cell_specs(b_paths))


def _resolve_paths(arg):
    """Accept comma-separated string, list, or path to a text file (one per line)."""
    if isinstance(arg, (list, tuple)):
        items = list(arg)
    elif isinstance(arg, str) and os.path.isfile(arg) and not arg.endswith('.cz'):
        with open(arg) as fh:
            items = [ln.strip() for ln in fh if ln.strip()
                     and not ln.lstrip().startswith('#')]
    elif isinstance(arg, str):
        items = [s.strip() for s in arg.split(',') if s.strip()]
    else:
        raise TypeError(f"Cannot interpret group argument: {arg!r}")
    return [os.path.abspath(os.path.expanduser(p)) for p in items]


def _binary_search_vec(f, d, lo, hi):
    """Vectorised ``scipy.stats._binomtest._binary_search_for_binom_tst``.

    For every element finds ``i`` in ``[lo, hi]`` with ``f(i) <= d < f(i+1)``
    using exactly the same probe sequence as the scalar SciPy routine, so
    the result is identical element-by-element.
    """
    lo = lo.copy()
    hi = hi.copy()
    out = np.empty_like(lo)
    done = np.zeros(lo.shape, dtype=bool)
    act = lo < hi
    while act.any():
        idx = np.flatnonzero(act)
        l, h = lo[idx], hi[idx]
        mid = l + (h - l) // 2
        mv = f(mid, idx)
        dd = d[idx]
        eq = mv == d[idx]
        out[idx[eq]] = mid[eq]
        done[idx[eq]] = True
        lt = mv < dd
        gt = mv > dd
        lo[idx[lt]] = mid[lt] + 1
        hi[idx[gt]] = mid[gt] - 1
        act = (lo < hi) & ~done
    rest = np.flatnonzero(~done)
    if rest.size:
        ok = f(lo[rest], rest) <= d[rest]
        out[rest] = np.where(ok, lo[rest], lo[rest] - 1)
    return out


def _fisher_two_sided_vec(a, b, c, d):
    """Vectorised two-sided Fisher exact p-values for 2x2 tables
    ``[[a, b], [c, d]]``.

    Re-implements ``scipy.stats.fisher_exact(alternative='two-sided')``
    on arrays: identical algorithm, the same ``hypergeom`` pmf/cdf/sf
    kernels and the same tie tolerance, so p-values match SciPy exactly.
    Tables with a negative entry (which SciPy rejects) get p = 1.
    """
    from scipy.stats import hypergeom
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    c = np.asarray(c, dtype=np.int64)
    d = np.asarray(d, dtype=np.int64)
    p = np.ones(a.shape, dtype=np.float64)
    valid = ((a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
             & (a + b > 0) & (c + d > 0) & (a + c > 0) & (b + d > 0))
    vi = np.flatnonzero(valid)
    if vi.size == 0:
        return p
    a, b, c, d = a[vi], b[vi], c[vi], d[vi]
    n1 = a + b
    M = n1 + c + d
    n = a + c
    mode = (((n + 1) * (n1 + 1)) / (M + 2)).astype(np.int64)
    pexact = hypergeom.pmf(a, M, n1, n)
    pmode = hypergeom.pmf(mode, M, n1, n)
    eps = 1e-14
    gamma = 1 + eps
    res = np.ones(a.shape, dtype=np.float64)
    tie = np.abs(pexact - pmode) / np.maximum(pexact, pmode) <= eps
    target = pexact * gamma

    low = ~tie & (a < mode)
    li = np.flatnonzero(low)
    if li.size:
        plower = hypergeom.cdf(a[li], M[li], n1[li], n[li])
        far = hypergeom.pmf(n[li], M[li], n1[li], n[li]) > target[li]
        res[li[far]] = plower[far]
        si = np.flatnonzero(~far)
        if si.size:
            g = li[si]
            Mg, n1g, ng = M[g], n1[g], n[g]
            guess = _binary_search_vec(
                lambda x, k: -hypergeom.pmf(x, Mg[k], n1g[k], ng[k]),
                -target[g], mode[g], ng)
            res[g] = plower[si] + hypergeom.sf(guess, Mg, n1g, ng)

    up = ~tie & (a >= mode)
    ui = np.flatnonzero(up)
    if ui.size:
        pupper = hypergeom.sf(a[ui] - 1, M[ui], n1[ui], n[ui])
        far = hypergeom.pmf(0, M[ui], n1[ui], n[ui]) > target[ui]
        res[ui[far]] = pupper[far]
        si = np.flatnonzero(~far)
        if si.size:
            g = ui[si]
            Mg, n1g, ng = M[g], n1[g], n[g]
            guess = _binary_search_vec(
                lambda x, k: hypergeom.pmf(x, Mg[k], n1g[k], ng[k]),
                target[g], np.zeros_like(g), mode[g])
            res[g] = pupper[si] + hypergeom.cdf(guess, Mg, n1g, ng)

    p[vi] = np.minimum(res, 1.0)
    return p


def _fisher_1v1_sites(mc_all, cov_all, keep):
    """Per-site Fisher's exact (two-sided) for the n_a=n_b=1 case.

    Returns ``(p_arr, delta_arr)`` matching ``rms_run_sites``' API.
    Identical to calling ``scipy.stats.fisher_exact`` per site, but each
    distinct ``(mc_a, uc_a, mc_b, uc_b)`` table is tested only once, and
    all tests are evaluated in a single vectorised pass
    (:func:`_fisher_two_sided_vec`).
    """
    n = int(keep.size)
    p = np.ones(n, dtype=np.float64)
    da = np.zeros(n, dtype=np.float64)
    if n == 0:
        return p, da
    m_a = np.asarray(mc_all[0, keep], dtype=np.int64)
    c_a = np.asarray(cov_all[0, keep], dtype=np.int64)
    m_b = np.asarray(mc_all[1, keep], dtype=np.int64)
    c_b = np.asarray(cov_all[1, keep], dtype=np.int64)
    ok = np.flatnonzero((c_a > 0) & (c_b > 0))
    if ok.size == 0:
        return p, da
    tables = np.stack([m_a[ok], c_a[ok] - m_a[ok],
                       m_b[ok], c_b[ok] - m_b[ok]], axis=1)
    uniq, inv = _unique_int_rows(tables)
    pu = _fisher_two_sided_vec(uniq[:, 0], uniq[:, 1], uniq[:, 2], uniq[:, 3])
    p[ok] = pu[inv]
    da[ok] = (m_a[ok].astype(np.float64) / c_a[ok]
              - m_b[ok].astype(np.float64) / c_b[ok])
    return p, da


# ---------------------------------------------------------------------------
# Site-window iteration: a chunk's (n_cells, n_sites) matrices are never
# built whole when they would not fit the per-worker memory budget; the
# selected site axis is cut into windows of ``window`` sites and each window
# is block-gathered from the compressed chunks (every block inflated once).
# ---------------------------------------------------------------------------
_DMR_MIN_WINDOW = 10_000            # smallest site window the planner picks
# int32 mc/cov + float64 prefilter temporaries + int64 kernel matrices.
_DMR_BYTES_PER_CELL_SITE = 48


def _ref_max_chunk_rows(ref_path):
    """Rows of the largest chunk of ``ref_path`` (from its CZIX index)."""
    r = Reader(ref_path, mmap_advise="random")
    try:
        return max((info['data_len'] // r._unit_size
                    for info in r._raw_chunk_index.values()), default=1)
    finally:
        r.close()


def _dmr_plan(n_cells, n_chunks, ref_path, jobs, max_mem=None,
              window_sites=None, tag="call_dmr"):
    """Split ``jobs`` into ``(n_proc, n_thr, window)`` under the memory budget.

    Per worker: a fixed part (reference chunk decode + positions, ~24 B per
    site of the largest chunk) plus ``n_cells x window x 48 B`` for the
    count matrices and test temporaries. By default a chunk is loaded whole
    (``window = largest chunk``, the fast Cython inflate); only when that
    does not fit the per-worker share of the budget (``max_mem`` or 80% of
    free RAM / cgroup headroom, divided by ``n_proc``) is the site window
    shrunk (down to ``_DMR_MIN_WINDOW``), and only when even the minimum
    window does not fit is the worker count reduced. ``window_sites`` forces
    a (smaller) window.
    """
    total = max(1, int(jobs))
    n_proc = max(1, min(total, int(n_chunks)))
    max_sites = int(_ref_max_chunk_rows(ref_path))
    fixed = WORKER_BASE_BYTES + 24 * max_sites
    per_site = max(1, int(n_cells)) * _DMR_BYTES_PER_CELL_SITE
    window = max_sites
    if window_sites:
        window = max(1, min(int(window_sites), max_sites))
    budget = memory_budget(max_mem, 0.8)
    if budget is not None:
        min_w = min(_DMR_MIN_WINDOW, max_sites)
        need_min = fixed + per_site * min_w
        if need_min * n_proc > budget:
            fit = max(1, int(budget // need_min))
            logger.warning(
                f"[cytozip] {tag}: {n_proc} workers x "
                f"~{fmt_bytes(need_min)} (minimum site window of {min_w:,}) "
                f"exceed the memory budget {fmt_bytes(budget)}; using {fit} "
                f"worker(s). Pass max_mem= to override the budget.")
            n_proc = fit
            if need_min > budget:
                logger.warning(
                    f"[cytozip] {tag}: even one worker with the minimum site "
                    f"window needs ~{fmt_bytes(need_min)} > budget "
                    f"{fmt_bytes(budget)}; expect memory pressure (reduce "
                    f"the number of cells per group or raise max_mem).")
        avail = budget // n_proc - fixed
        if per_site * window > avail:
            shrunk = max(min_w, int(avail // per_site))
            if shrunk < window:
                logger.info(
                    f"[cytozip] {tag}: {n_cells} cells x {window:,} sites "
                    f"needs ~{fmt_bytes(per_site * window)} per worker; "
                    f"loading chunks in site windows of {shrunk:,} to fit "
                    f"the {fmt_bytes(budget // n_proc)} per-worker budget "
                    f"(jobs={n_proc}).")
                window = shrunk
    n_thr = max(1, total // n_proc)
    return n_proc, n_thr, window


def _load_dmr_axis(ref_path, index_path, dim):
    """Site axis of one reference chunk: ``(pos_selected, n_sites, sel_ids)``
    with ``sel_ids`` the 0-based rows kept by the context index (``None`` =
    all rows), or ``None`` when the chunk is absent / empty."""
    ref = _get_cached_reader(ref_path)
    if dim not in ref.chunk_key2offset:
        return None
    ref_raw = ref.fetch_chunk_bytes(dim)
    if not ref_raw:
        return None
    ref_dt = _reader_np_dtype(ref)
    ref_arr = np.frombuffer(ref_raw, dtype=ref_dt)
    pos = ref_arr['pos'].astype(np.int64)
    n_sites = ref_arr.shape[0]
    del ref_arr, ref_raw
    ref.release_chunk(dim)
    sel_ids = None
    if index_path is not None:
        ix = _get_cached_reader(index_path)
        if dim in ix.chunk_key2offset:
            sel_ids = ix.get_index_rows(dim, n_rows=n_sites)
            pos = pos[sel_ids]
    return pos, n_sites, sel_ids


def _window_cuts(n_sel, window, pos=None, bin_size=None):
    """Window boundaries ``[0, ..., n_sel]`` of ~``window`` sites; when
    ``bin_size`` is given the cuts are moved forward to the next bin
    boundary of ``pos`` so no bin is split across windows."""
    if window >= n_sel:
        return [0, n_sel]
    cuts = [0]
    if pos is not None and bin_size is not None:
        bin_idx = (pos - 1) // int(bin_size)
    c = window
    while c < n_sel:
        if pos is not None and bin_size is not None:
            # advance to the first site of the next bin
            b = bin_idx[c - 1]
            nxt = np.searchsorted(bin_idx, b, side='right')
            c = int(nxt)
            if c >= n_sel:
                break
        if c > cuts[-1]:
            cuts.append(c)
        c += window
    cuts.append(n_sel)
    return cuts


def _iter_dmr_windows(spec_groups, dim, mc_col, cov_col, n_sites, sel_ids,
                      window, pos=None, bin_size=None):
    """Yield ``(lo, hi, [(mc, cov), ...])`` over the selected site axis in
    windows of ~``window`` sites (one ``(n_cells, hi-lo)`` int32 matrix pair
    per spec group). A chunk that fits in one window is loaded whole."""
    n_sel = n_sites if sel_ids is None else int(sel_ids.size)
    cuts = _window_cuts(n_sel, int(window), pos, bin_size)
    if len(cuts) == 2:
        yield 0, n_sel, [_load_chunk_matrix(sp, dim, mc_col, cov_col, n_sites,
                                            sel_ids=sel_ids)
                         for sp in spec_groups]
        return
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        rows = (np.arange(lo, hi, dtype=np.int64) if sel_ids is None
                else sel_ids[lo:hi])
        yield lo, hi, [_load_chunk_matrix(sp, dim, mc_col, cov_col, n_sites,
                                          sel_ids=rows, force_gather=True)
                       for sp in spec_groups]


def _concat_results(parts, n_arrays, dtypes):
    """Concatenate per-window result tuples (lists of equal-length arrays)."""
    if not parts:
        return tuple(np.empty(0, dtype=dt) for dt in dtypes)
    return tuple(np.concatenate([pt[i] for pt in parts]) for i in range(n_arrays))


def _stack_and_test(mc_a, cov_a, mc_b, cov_b, keep, n_permute, min_pvalue,
                    max_row_count, max_total_count, n_threads,
                    use_fisher_1v1=False):
    """Stack the kept columns of both groups into one ``(n_a + n_b, n_keep)``
    int64 C-contiguous pair (single allocation, cast on assignment) and run
    the per-site test: the 1-vs-1 Fisher exact test when requested and both
    groups hold one sample, else the permutation RMS kernel."""
    n_a = mc_a.shape[0]
    n_total = n_a + mc_b.shape[0]
    mc_all = np.empty((n_total, keep.size), dtype=np.int64)
    cov_all = np.empty((n_total, keep.size), dtype=np.int64)
    mc_all[:n_a] = mc_a[:, keep]
    mc_all[n_a:] = mc_b[:, keep]
    cov_all[:n_a] = cov_a[:, keep]
    cov_all[n_a:] = cov_b[:, keep]
    kernel_idx = np.arange(keep.size, dtype=np.int64)
    if use_fisher_1v1 and n_a == 1 and mc_b.shape[0] == 1:
        return _fisher_1v1_sites(mc_all, cov_all, kernel_idx)
    return _rms_run_sites(
        mc_all, cov_all, kernel_idx,
        group_a_n=n_a,
        n_permute=int(n_permute), min_pvalue=float(min_pvalue),
        max_row_count=int(max_row_count),
        max_total_count=int(max_total_count),
        n_threads=int(n_threads),
    )


def _test_dmr_matrices(mc_a, cov_a, mc_b, cov_b, pos,
                       min_cov, min_samples_per_group,
                       n_permute, min_pvalue, max_row_count, max_total_count,
                       n_threads, delta_prefilter, prefilter_cutoff,
                       use_fisher_1v1):
    """Site filtering + permutation (or 1-vs-1 Fisher) test for one chunk.

    ``mc_a/cov_a`` are ``(n_a, n_sites)``, ``mc_b/cov_b`` ``(n_b, n_sites)``
    count matrices over the same site axis ``pos``. Returns
    ``(pos_tested, p, delta)``.
    """
    empty = (np.empty(0, dtype=np.int64), np.empty(0), np.empty(0))
    # filter sites: enough samples per group with min_cov
    pass_a = (cov_a >= min_cov).sum(axis=0) >= min_samples_per_group
    pass_b = (cov_b >= min_cov).sum(axis=0) >= min_samples_per_group
    keep = np.where(pass_a & pass_b)[0]
    if keep.size == 0:
        return empty

    # Optional delta pre-filter: skip sites whose unpermuted
    # |mean(frac_a) - mean(frac_b)| is already below the post-test
    # cutoff.  Computed on cells with cov>0 (matches the kernel's
    # `out_da` definition) so this is an exact, no-loss optimization
    # whenever ``prefilter_cutoff <= frac_delta_cutoff``.
    if delta_prefilter and float(prefilter_cutoff) > 0.0 and keep.size:
        with np.errstate(invalid='ignore', divide='ignore'):
            mc_ak = mc_a[:, keep].astype(np.float64)
            cov_ak = cov_a[:, keep].astype(np.float64)
            mc_bk = mc_b[:, keep].astype(np.float64)
            cov_bk = cov_b[:, keep].astype(np.float64)
            frac_a = np.where(cov_ak > 0, mc_ak / np.maximum(cov_ak, 1), np.nan)
            frac_b = np.where(cov_bk > 0, mc_bk / np.maximum(cov_bk, 1), np.nan)
            mean_a = np.nanmean(frac_a, axis=0)
            mean_b = np.nanmean(frac_b, axis=0)
            delta = np.abs(mean_a - mean_b)
        keep = keep[np.nan_to_num(delta, nan=0.0) >= float(prefilter_cutoff)]
        if keep.size == 0:
            return empty

    p_arr, da_arr = _stack_and_test(
        mc_a, cov_a, mc_b, cov_b, keep, n_permute, min_pvalue,
        max_row_count, max_total_count, n_threads, use_fisher_1v1)
    return pos[keep], p_arr, da_arr


def _process_chunk_for_dmr(args):
    """Process one reference chunk: returns DMS records (per-site).

    Uses a per-process reader cache so repeated submissions to the same
    worker reuse already-opened mmaps + headers instead of paying the
    open/close cost on every chunk.
    """
    (group_a_specs, group_b_specs, ref_path, index_path,
     dim, mc_col, cov_col,
     min_cov, min_samples_per_group,
     n_permute, min_pvalue, max_row_count, max_total_count,
     n_threads, delta_prefilter, prefilter_cutoff,
     use_fisher_1v1, window) = args
    empty = (np.empty(0, dtype=np.int64), np.empty(0), np.empty(0))
    axis = _load_dmr_axis(ref_path, index_path, dim)
    if axis is None:
        return (dim,) + empty
    pos, n_sites, sel_ids = axis
    parts = []
    for lo, hi, ((mc_a, cov_a), (mc_b, cov_b)) in _iter_dmr_windows(
            [group_a_specs, group_b_specs], dim, mc_col, cov_col, n_sites,
            sel_ids, window):
        res = _test_dmr_matrices(
            mc_a, cov_a, mc_b, cov_b, pos[lo:hi],
            min_cov, min_samples_per_group,
            n_permute, min_pvalue, max_row_count, max_total_count,
            n_threads, delta_prefilter, prefilter_cutoff, use_fisher_1v1)
        del mc_a, cov_a, mc_b, cov_b
        if res[0].size:
            parts.append(res)
    return (dim,) + _concat_results(parts, 3, (np.int64, np.float64, np.float64))


def _process_chunk_ovr(args):
    """One-vs-rest over all members of a class for ONE reference chunk.

    Loads the chunk once for every member (instead of once per
    comparison as the per-sample ``call_dmr`` loop did, i.e. ``N`` full
    scans for ``N`` members) and tests each member against the remaining
    rows of the same matrix. Returns ``(dim, [(pos, p, delta), ...])`` in
    member order; members whose output already exists (``skip_mask``) get
    an empty result.
    """
    (member_specs, skip_mask, ref_path, index_path, dim, mc_col, cov_col,
     min_cov, min_samples_per_group,
     n_permute, min_pvalue, max_row_count, max_total_count,
     n_threads, delta_prefilter, prefilter_cutoff, use_fisher_1v1,
     window) = args
    empty = (np.empty(0, dtype=np.int64), np.empty(0), np.empty(0))
    n = len(member_specs)
    axis = _load_dmr_axis(ref_path, index_path, dim)
    if axis is None:
        return dim, [empty] * n
    pos, n_sites, sel_ids = axis
    # Row ranges of each member inside the stacked matrix (a member may
    # itself be a multi-cell ``catcz`` file -> several rows).
    bounds = np.cumsum([0] + [len(sp) for sp in member_specs])
    parts = [[] for _ in range(n)]
    for w_lo, w_hi, ((mc, cov),) in _iter_dmr_windows(
            [sum(member_specs, [])], dim, mc_col, cov_col, n_sites, sel_ids,
            window):
        pos_w = pos[w_lo:w_hi]
        for i in range(n):
            if skip_mask[i]:
                continue
            lo, hi = bounds[i], bounds[i + 1]
            rest = np.r_[0:lo, hi:bounds[-1]]
            res = _test_dmr_matrices(
                mc[lo:hi], cov[lo:hi], mc[rest], cov[rest], pos_w,
                min_cov, min_samples_per_group,
                n_permute, min_pvalue, max_row_count, max_total_count,
                n_threads, delta_prefilter, prefilter_cutoff, use_fisher_1v1)
            if res[0].size:
                parts[i].append(res)
        del mc, cov
    out = [empty if skip_mask[i] else
           _concat_results(parts[i], 3, (np.int64, np.float64, np.float64))
           for i in range(n)]
    return dim, out


def _append_sig_cg(acc, chrom, pos, p_arr, da_arr, p_cut, d_cut):
    """Append the DMS (``p < p_cut`` and ``|delta| > d_cut``) of one chunk
    result to ``acc = (chroms, positions, pvalues, deltas)`` lists."""
    if pos.size == 0:
        return
    sig = (p_arr < p_cut) & (np.abs(da_arr) > d_cut)
    if not sig.any():
        return
    c_, ps_, pp_, dd_ = acc
    c_.append(np.full(int(sig.sum()), chrom, dtype=object))
    ps_.append(pos[sig])
    pp_.append(p_arr[sig])
    dd_.append(da_arr[sig])


def _finalize_cg_dmr(dms_chrom, dms_pos, dms_p, dms_delta, output,
                     dms_output, max_dist, min_dms, tag='call_dmr'):
    """Shared CG tail: DMS table -> (optional) dms_output, merged DMR TSV."""
    if dms_pos:
        dms_df = pd.DataFrame({
            'chrom': np.concatenate(dms_chrom),
            'pos': np.concatenate(dms_pos),
            'p': np.concatenate(dms_p),
            'delta': np.concatenate(dms_delta),
        })
    else:
        dms_df = pd.DataFrame(columns=['chrom', 'pos', 'p', 'delta'])

    if dms_output is not None:
        dms_df.sort_values(['chrom', 'pos']).to_csv(
            os.path.abspath(os.path.expanduser(dms_output)),
            sep='\t', index=False)
        logger.info(f"DMS table ({dms_df.shape[0]} sites) written to "
                    f"{dms_output}")

    dmr_df = _merge_dms_to_dmr(dms_df, max_dist=int(max_dist),
                               min_dms=int(min_dms))
    output = os.path.abspath(os.path.expanduser(output))
    dmr_df.to_csv(output, sep='\t', index=False)
    logger.info(f"{tag}: {dms_df.shape[0]} DMS -> "
                f"{dmr_df.shape[0]} DMRs written to {output}")
    return output


def _merge_dms_to_dmr(dms_df, max_dist, min_dms):
    """Group adjacent DMS within ``max_dist`` and same sign of delta.

    When ``dms_df`` carries ``rate_a`` / ``rate_b`` columns (CH bins), their
    per-DMR means are appended as extra columns so ``annot_dmr`` can derive
    ``log2fc`` instead of emitting NaN.
    """
    base_cols = ['chrom', 'start', 'end', 'n_dms', 'p_min',
                 'frac_delta_mean', 'state']
    has_rates = {'rate_a', 'rate_b'}.issubset(dms_df.columns)
    cols = base_cols + (['rate_a', 'rate_b'] if has_rates else [])
    if dms_df.shape[0] == 0:
        return pd.DataFrame(columns=cols)
    dms_df = dms_df.sort_values(['chrom', 'pos']).reset_index(drop=True)
    rows = []
    cur_chr = None
    cur_pos = []
    cur_p = []
    cur_d = []
    cur_ra = []
    cur_rb = []

    def _flush():
        if len(cur_pos) >= min_dms:
            n = len(cur_pos)
            mean_d = float(np.mean(cur_d))
            state = 1 if mean_d > 0 else (-1 if mean_d < 0 else 0)
            row = (cur_chr,
                   int(min(cur_pos)) - 1,           # 0-based BED start
                   int(max(cur_pos)),               # half-open end
                   n,
                   float(min(cur_p)),
                   mean_d,
                   state)
            if has_rates:
                row = row + (float(np.mean(cur_ra)), float(np.mean(cur_rb)))
            rows.append(row)

    ra_it = dms_df['rate_a'] if has_rates else np.zeros(dms_df.shape[0])
    rb_it = dms_df['rate_b'] if has_rates else np.zeros(dms_df.shape[0])
    sign = 0
    for chrom, pos, p, d, ra, rb in zip(dms_df['chrom'], dms_df['pos'],
                                        dms_df['p'], dms_df['delta'],
                                        ra_it, rb_it):
        s = 1 if d > 0 else (-1 if d < 0 else 0)
        if (cur_chr != chrom
                or (cur_pos and pos - cur_pos[-1] > max_dist)
                or (sign != 0 and s != 0 and s != sign)):
            _flush()
            cur_pos, cur_p, cur_d, cur_ra, cur_rb = [], [], [], [], []
            sign = 0
        cur_chr = chrom
        cur_pos.append(pos)
        cur_p.append(p)
        cur_d.append(d)
        cur_ra.append(ra)
        cur_rb.append(rb)
        if sign == 0:
            sign = s
    _flush()
    return pd.DataFrame(rows, columns=cols)


def call_dmr(group_a, group_b, reference, output,
             group_names=('A', 'B'),
             p_value_cutoff=0.001, frac_delta_cutoff=0.2,
             min_cov=1, min_samples_per_group=1,
             max_dist=250, min_dms=1,
             n_permute=3000, min_pvalue=0.01,
             max_row_count=50, max_total_count=3000,
             mc_col=None, cov_col=None,
             index=None, dms_output=None,
             chroms=None, jobs=1,
             delta_prefilter=True,
             use_fisher_1v1=True,
             max_mem=None, window_sites=None):
    """Call **CG** DMRs between two groups of methylation ``.cz`` files.

    This function is tuned for symmetric CpG methylation: site-level
    testing (no binning), absolute frac-delta cutoff (CG signal is
    bimodal and high-amplitude), short merge distance (~250 bp), and
    no global-rate normalization (CG global levels are similar across
    cell types).  For non-CG (mCH / mCA / mCT) use :func:`call_dmr_ch`
    instead, which adds bin-level pooling and global-rate
    normalization to handle CH's low fraction and large per-cell
    global differences.

    Pseudobulk vs single-cell input
    -------------------------------
    ``group_a`` / ``group_b`` accept **either** single-cell ``.cz`` files
    **or** pseudobulk ``.cz`` files (e.g., per-cluster summed mc/cov
    produced by ``merge_cz``).  **Pseudobulk is strongly recommended**
    for cell-type-vs-cell-type comparisons:

    * Single-cell coverage is sparse (CG cov is mostly 0/1), so the
      per-site permutation test has limited power.
    * Pseudobulk pools mc/cov within a group so per-site cov reaches
      tens-to-hundreds, giving stable p-values; this matches
      ALLCools' / Methylpy's "one ALLC = one sample" convention.
    * Runtime scales with the number of input ``.cz`` files, so going
      from N cells to K clusters is a large speed-up.

    The recommended workflow is to first build **multiple replicate
    pseudobulks per cluster** (split by donor / batch, or random
    splits if no biological replicates) using ``merge_cz``, then pass
    those replicate pseudobulks as ``group_a`` / ``group_b``.  Direct
    single-cell input is still supported and useful when no
    replicate structure exists (e.g., comparing sub-states inside one
    fine cluster), but expect lower power and longer runtime.

    Re-implements ALLCools' permutation root-mean-square (RMS) test
    (see :func:`_rms_pvalue`) on the cytozip ``.cz`` format and merges
    adjacent significant sites (DMS) into DMRs.

    Algorithm
    ---------
    1.  For every chunk in ``reference``, load each cell's ``mc``/``cov``
        column into an ``(n_cells, n_sites)`` int32 matrix.
    2.  Keep sites where both groups have at least
        ``min_samples_per_group`` cells with coverage ``>= min_cov``.
    3.  Build, per site, a contingency table with one row per usable cell
        and columns ``(mc, unmethylated)``, then compute the permutation
        RMS p-value (Cython + OpenMP, with early stopping at
        ``min_pvalue``).
    4.  Sites with ``p < p_value_cutoff`` and
        ``|mean(frac_A) - mean(frac_B)| > frac_delta_cutoff`` are DMS.
    5.  Adjacent DMS on the same chromosome with the same sign and gap
        ``<= max_dist`` are merged into a DMR; DMRs with at least
        ``min_dms`` constituent sites are kept.

    Parallelism
    -----------
    ``jobs`` is the **total** number of CPU cores to use.  It is split
    automatically into two layers:

    * ``processes = min(jobs, n_chunks)`` worker **processes**, each
      running one reference chunk via ``ProcessPoolExecutor``
      (``spawn``).
    * ``threads = ceil(jobs / processes)`` OpenMP threads inside each
      worker's per-site Cython ``prange``.

    So total CPU usage is ``processes * threads ≈ jobs``.  When
    ``jobs <= n_chunks`` the split is purely process-level (one chunk
    per process, no OpenMP); when there are fewer chunks than cores the
    spare cores are spent on per-site OpenMP inside each chunk.

    Parameters
    ----------
    group_a, group_b : list of str | str
        Group A / B paths.  Accepts a python list of paths,
        a comma-separated string, or a text file (one path per line).
    reference : str
        Reference ``.cz`` (genomic coordinates: pos / strand / context).
    output : str
        Output DMR TSV path (chrom, start, end, n_dms, p_min,
        frac_delta_mean, state).  ``start`` is 0-based, ``end``
        half-open (BED-style).
    group_names : tuple of str
        Labels (only used for the column header / log messages).
    p_value_cutoff : float
        Per-site p-value cutoff for calling a DMS.
    frac_delta_cutoff : float
        Minimum ``|mean_frac_A - mean_frac_B|`` to call a DMS.
    min_cov : int
        Minimum per-cell coverage at a site for that cell to contribute.
    min_samples_per_group : int
        Minimum cells per group passing ``min_cov`` at a site.
    max_dist : int
        Maximum gap (bp) between adjacent DMS to merge into the same DMR.
    min_dms : int
        Minimum number of DMS per DMR.
    n_permute : int
        Number of permutations for the RMS test.
    min_pvalue : float
        Permutation early-stopping threshold (matches ALLCools default).
    max_row_count, max_total_count : int
        Per-row / total cap on counts (downsampling) before the test;
        matches ALLCools defaults of 50 / 3000.
    mc_col, cov_col : int or str or None
        0-based column index or column name (from the .cz
        ``header['columns']``) of the methylation / coverage column.
        Defaults: first / last data column.
    index : str or None
        Optional context-index ``.cz`` (e.g. CGN-only) to restrict to.
    dms_output : str or None
        If given, also write the per-site DMS table to this TSV.
    chroms : list of str, str, or None
        Restrict to these chromosomes (matched against the chunk-key's
        leading dimension). Accepts a list of names, a comma-separated
        string (``'chr1,chr2'``), or a path to a chrom-size / ``.fai``
        file (or any text file whose first column is the chromosome).
    jobs : int
        Total CPU cores to use.  Automatically split into worker
        processes (across chunks) and OpenMP threads (per-site inside
        each chunk) so that ``processes * threads ≈ jobs``.
    delta_prefilter : bool, default True
        If True, before running the (expensive) permutation test, drop
        sites whose unpermuted ``|mean(frac_A) - mean(frac_B)|`` is
        already below ``frac_delta_cutoff``.  This is an exact, no-loss
        optimization (the dropped sites would never reach the post-test
        delta cutoff) and typically reduces runtime by 2-10x on
        single-cell input, where most sites have near-zero delta.
    use_fisher_1v1 : bool, default True
        If True, when both groups contain exactly one ``.cz`` file
        (the "1 vs 1" pseudobulk case where the permutation test has
        almost no distinct permutations), fall back to a per-site
        two-sided Fisher's exact test.  Set to False to force the
        permutation kernel even in this degenerate layout.
    max_mem : str or int, optional
        Memory budget (e.g. ``'200G'``; default 80% of free RAM / cgroup
        headroom). Each worker needs ``~24 B x sites`` of the largest
        reference chunk plus ``n_cells x sites x 48 B`` for the count
        matrices; when a whole chunk does not fit the per-worker share the
        chunk is loaded in site windows, and only if even a 10k-site window
        does not fit is the worker count reduced.
    window_sites : int, optional
        Force loading each chunk's ``(n_cells, n_sites)`` matrices in site
        windows of this size. By default chunks are loaded whole and the
        planner only switches to windows when the per-worker memory budget
        requires it. Only memory is affected: every window goes through
        the same filters and test (the 1-vs-1 Fisher path is bit-identical;
        the permutation kernel seeds each site from its index in the tested
        set, so its p-values are statistically equivalent rather than
        bit-identical across window sizes).

    Returns
    -------
    str
        Path to the output DMR TSV.

    Examples
    --------
    ::

        # Python API
        import cytozip as czip
        czip.call_dmr(
            group_a=['cell1.cz', 'cell2.cz'],
            group_b=['cell3.cz', 'cell4.cz'],
            reference='mm10.allc.cz',
            output='dmr.tsv',
            index='mm10.CGN.index',
        )

        # CLI
        # czip call_dmr -a a.txt -b b.txt -r mm10.allc.cz \\
        #               -s mm10.CGN.index -o dmr.tsv -j 8

    """
    ref_path, index_path, mc_col, cov_col, chunk_keys, a_specs, b_specs = \
        _two_group_inputs(
            group_a, group_b, reference, index, mc_col, cov_col, chroms,
            "call_dmr: no `index` provided -- DMR calling will pool ALL "
            "cytosines (CG + CHG + CHH) from the reference together "
            "without any context filtering. This is almost never what "
            "you want for CG DMR calling. Pass `index=<reference>.CGN.index` "
            "(built via `czip index context -p CGN`) to restrict to CpG sites.")

    # Split total `jobs` cores into (processes, threads) so that
    # processes * threads ~= jobs, capped by the memory budget; chunks
    # whose (n_cells, n_sites) matrices exceed the per-worker budget are
    # processed in site windows (see _dmr_plan / _iter_dmr_windows).
    n_chunks = len(chunk_keys)
    total = max(1, int(jobs))
    n_proc, n_thr, window = _dmr_plan(
        len(a_specs) + len(b_specs), n_chunks, ref_path, total,
        max_mem=max_mem, window_sites=window_sites, tag="call_dmr")

    logger.info(f"call_dmr: {len(a_specs)} cells in {group_names[0]} "
                f"vs {len(b_specs)} cells in {group_names[1]} "
                f"over {n_chunks} chunks "
                f"(jobs={total} = {n_proc} proc x {n_thr} threads, "
                f"site window={window:,})")

    tasks = [
        (a_specs, b_specs, ref_path, index_path, dim, mc_col, cov_col,
         int(min_cov), int(min_samples_per_group),
         int(n_permute), float(min_pvalue),
         int(max_row_count), int(max_total_count),
         int(n_thr),
         bool(delta_prefilter), float(frac_delta_cutoff),
         bool(use_fisher_1v1), int(window))
        for dim in chunk_keys
    ]

    acc = ([], [], [], [])  # chrom, pos, p, delta of the significant sites

    def _collect(result):
        dim, pos, p_arr, da_arr = result
        _append_sig_cg(acc, dim[0], pos, p_arr, da_arr,
                       p_value_cutoff, frac_delta_cutoff)

    n_done = 0
    if n_proc > 1 and len(tasks) > 1:
        # Multi-process across chunks; each worker runs its own OpenMP
        # ``prange`` with ``n_thr`` threads.  Use 'spawn' to avoid
        # inheriting parent fds / loggers and to play nice with OpenMP.
        with _spawn_pool(n_proc) as ex:
            for res in bounded_unordered(ex, _process_chunk_for_dmr,
                                         _largest_first(tasks, ref_path, 4),
                                         n_proc * 2):
                _collect(res)
                n_done += 1
                if n_done % 50 == 0:
                    logger.info(f"  processed {n_done}/{len(tasks)} chunks")
    else:
        # Single-process: let the Cython OpenMP kernel use all `n_thr`
        # cores per chunk without process-level over-subscription.
        try:
            for t in tasks:
                _collect(_process_chunk_for_dmr(t))
                n_done += 1
                if n_done % 50 == 0:
                    logger.info(f"  processed {n_done}/{len(tasks)} chunks")
        finally:
            # Drop cached readers from the parent process so call_dmr
            # doesn't leak open mmaps across calls.
            _close_cached_readers()

    return _finalize_cg_dmr(*acc, output, dms_output, max_dist, min_dms)


# ==========================================================================
# CH (mCH / mCA / mCT) DMR calling
#
# CH methylation differs from CG in ways that require an adapted pipeline:
#   * Per-site coverage is sparse and the methylation fraction is very
#     low (~0.5-5% in neurons, <1% elsewhere) -> single-site permutation
#     tests have almost no power.  We pool counts within fixed-size bins
#     (default 5 kb) before testing.
#   * Per-cell global mCH varies by 2-3x between cell types (e.g.
#     excitatory vs. inhibitory neurons).  Without normalization the
#     RMS test would flag almost every bin as differential simply
#     because of the global shift.  We optionally rescale each cell's
#     mc counts to a common global rate before testing, so the test
#     reflects bin-specific deviations.
#   * Significant signals are smoother and broader, so the merge
#     distance and the minimum number of significant bins per DMR are
#     larger by default.
#   * Strand- / sub-context-specific signals (mCA dominates in
#     mammalian neurons; mCT/mCC are weaker and structurally
#     different).  Pass an ``index`` .cz that restricts to one
#     sub-context (e.g., CAN-only) to analyze it in isolation.
# ==========================================================================
def _aggregate_bins(mc, cov, pos, bin_size):
    """Sum ``mc`` and ``cov`` per cell within fixed-size genomic bins.

    Parameters
    ----------
    mc, cov : (n_cells, n_sites) int arrays
    pos     : (n_sites,) int64 array of 1-based site positions
    bin_size: int, bin width in bp

    Returns
    -------
    bin_starts : (n_bins,) int64, 1-based start of each bin (= ``floor(pos/bin)*bin + 1``)
    mc_bin     : (n_cells, n_bins) int64
    cov_bin    : (n_cells, n_bins) int64
    """
    if pos.size == 0:
        empty = np.zeros((mc.shape[0], 0), dtype=np.int64)
        return np.empty(0, dtype=np.int64), empty, empty
    # 0-based bin index for each site, contiguous since pos is sorted
    bin_idx = (pos - 1) // int(bin_size)
    # boundaries in the sorted site array
    boundaries = np.flatnonzero(np.diff(bin_idx)) + 1
    starts = np.concatenate(([0], boundaries))
    mc64 = mc.astype(np.int64, copy=False)
    cov64 = cov.astype(np.int64, copy=False)
    mc_bin = np.add.reduceat(mc64, starts, axis=1)
    cov_bin = np.add.reduceat(cov64, starts, axis=1)
    bin_starts = bin_idx[starts] * int(bin_size) + 1
    return bin_starts.astype(np.int64), mc_bin, cov_bin


def _scan_global_ch(args):
    """Worker: accumulate per-cell mc/cov totals over one chunk."""
    specs, ref_path, index_path, dim, mc_col, cov_col = args[:6]
    window = int(args[6]) if len(args) > 6 and args[6] else None
    n = len(specs)
    mc_tot = np.zeros(n, dtype=np.int64)
    cov_tot = np.zeros(n, dtype=np.int64)
    axis = _load_dmr_axis(ref_path, index_path, dim)
    if axis is None:
        return mc_tot, cov_tot
    pos, n_sites, sel_ids = axis
    del pos
    for _, _, ((mc, cov),) in _iter_dmr_windows(
            [specs], dim, mc_col, cov_col, n_sites, sel_ids,
            window if window else n_sites):
        mc_tot += mc.sum(axis=1, dtype=np.int64)
        cov_tot += cov.sum(axis=1, dtype=np.int64)
        del mc, cov
    return mc_tot, cov_tot


def _largest_first(tasks, ref_path, dim_idx):
    """Return *tasks* ordered by reference chunk size, largest first.

    Longest-processing-time-first submission keeps big chromosomes (chr1,
    chr2, ...) from landing at the tail of a process pool while the other
    workers sit idle. Only used on the multi-process paths, whose results
    are order-independent (summed or sorted afterwards).
    """
    try:
        r = Reader(ref_path, mmap_advise="random")
        try:
            sizes = r.chunk_info['chunk_nrows'].to_dict()
        finally:
            r.close()
    except Exception:
        return list(tasks)
    return sorted(tasks, key=lambda t: -int(sizes.get(t[dim_idx], 0)))


def _spawn_pool(n_proc):
    """Spawn-context process pool (avoids inheriting fds / OpenMP state)."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as _mp
    return ProcessPoolExecutor(max_workers=n_proc,
                               mp_context=_mp.get_context('spawn'))


def _compute_global_ch_rates(specs, ref_path, index_path, chunk_keys,
                             mc_col, cov_col, n_proc, executor=None,
                             window=None):
    """Compute per-cell global mCH rate (mc_total / cov_total) over the
    selected chunks (and optional context index).

    ``specs`` are ``(path, suffix)`` cell specs (see
    :func:`_expand_cell_specs`).

    Returns
    -------
    rates : (n_cells,) float64
    mc_tot, cov_tot : (n_cells,) int64
    """
    n = len(specs)
    mc_tot = np.zeros(n, dtype=np.int64)
    cov_tot = np.zeros(n, dtype=np.int64)
    tasks = [(specs, ref_path, index_path, dim, mc_col, cov_col,
              int(window) if window else None)
             for dim in chunk_keys]
    if n_proc > 1 and len(tasks) > 1:
        ex = executor if executor is not None else _spawn_pool(n_proc)
        try:
            for mc_part, cov_part in bounded_unordered(
                    ex, _scan_global_ch, _largest_first(tasks, ref_path, 3),
                    n_proc * 2):
                mc_tot += mc_part
                cov_tot += cov_part
        finally:
            if executor is None:
                ex.shutdown(wait=True)
    else:
        try:
            for t in tasks:
                mc_part, cov_part = _scan_global_ch(t)
                mc_tot += mc_part
                cov_tot += cov_part
        finally:
            _close_cached_readers()
    rates = np.where(cov_tot > 0,
                     mc_tot.astype(np.float64) / np.maximum(cov_tot, 1),
                     0.0)
    return rates, mc_tot, cov_tot


def _process_chunk_for_dmr_ch(args):
    """Process one reference chunk for CH DMR: bin-aggregate, optional
    per-cell rescaling to a common global rate, then RMS test on the
    bin-level counts.

    Returns
    -------
    dim, bin_starts, p_arr, delta_arr, rate_a_arr, rate_b_arr
    """
    (group_a_specs, group_b_specs, ref_path, index_path,
     dim, mc_col, cov_col, bin_size,
     scale_a, scale_b,
     min_cov, min_samples_per_group,
     n_permute, min_pvalue, max_row_count, max_total_count,
     n_threads, delta_prefilter,
     prefilter_log2fc, prefilter_abs_delta, window) = args
    dtypes = (np.int64, np.float64, np.float64, np.float64, np.float64)
    axis = _load_dmr_axis(ref_path, index_path, dim)
    if axis is None or axis[0].size == 0:
        return (dim,) + tuple(np.empty(0, dtype=dt) for dt in dtypes)
    pos, n_sites, sel_ids = axis
    parts = []
    # Windows are cut on bin boundaries, so every bin is aggregated,
    # rescaled and filtered inside exactly one window (same bins / rates /
    # deltas as the whole-chunk path).
    for lo, hi, ((mc_a, cov_a), (mc_b, cov_b)) in _iter_dmr_windows(
            [group_a_specs, group_b_specs], dim, mc_col, cov_col, n_sites,
            sel_ids, window, pos=pos, bin_size=int(bin_size)):
        res = _test_ch_window(
            mc_a, cov_a, mc_b, cov_b, pos[lo:hi], int(bin_size),
            scale_a, scale_b, min_cov, min_samples_per_group,
            n_permute, min_pvalue, max_row_count, max_total_count,
            n_threads, delta_prefilter, prefilter_log2fc, prefilter_abs_delta)
        del mc_a, cov_a, mc_b, cov_b
        if res is not None:
            parts.append(res)
    return (dim,) + _concat_results(parts, 5, dtypes)


def _test_ch_window(mc_a, cov_a, mc_b, cov_b, pos, bin_size,
                    scale_a, scale_b, min_cov, min_samples_per_group,
                    n_permute, min_pvalue, max_row_count, max_total_count,
                    n_threads, delta_prefilter, prefilter_log2fc,
                    prefilter_abs_delta):
    """Bin-aggregate, rescale, filter and RMS-test one site window of a CH
    chunk; returns ``(bin_starts, p, delta, rate_a, rate_b)`` or ``None``."""
    empty = None
    # Aggregate to bins
    bin_starts, mc_a_bin, cov_a_bin = _aggregate_bins(mc_a, cov_a, pos, bin_size)
    _, mc_b_bin, cov_b_bin = _aggregate_bins(mc_b, cov_b, pos, bin_size)
    if bin_starts.size == 0:
        return empty

    # Optional per-cell rescaling to a common global rate
    if scale_a is not None:
        s = np.asarray(scale_a, dtype=np.float64)[:, None]
        mc_a_bin = np.minimum(np.rint(mc_a_bin * s).astype(np.int64), cov_a_bin)
    if scale_b is not None:
        s = np.asarray(scale_b, dtype=np.float64)[:, None]
        mc_b_bin = np.minimum(np.rint(mc_b_bin * s).astype(np.int64), cov_b_bin)

    # Per-bin mean rates (count-weighted across cells in each group)
    rate_a = (mc_a_bin.sum(axis=0).astype(np.float64)
              / np.maximum(cov_a_bin.sum(axis=0), 1))
    rate_b = (mc_b_bin.sum(axis=0).astype(np.float64)
              / np.maximum(cov_b_bin.sum(axis=0), 1))

    # Coverage filter: enough cells per group with bin cov >= min_cov
    pass_a = (cov_a_bin >= min_cov).sum(axis=0) >= min_samples_per_group
    pass_b = (cov_b_bin >= min_cov).sum(axis=0) >= min_samples_per_group
    keep = np.where(pass_a & pass_b)[0]
    if keep.size == 0:
        return empty

    # Optional delta pre-filter using bin-level rate_a / rate_b that
    # we already computed.  This drops bins that cannot satisfy the
    # post-test |log2fc| / |delta-rate| cutoffs without ever running
    # the permutation kernel.
    if delta_prefilter and keep.size:
        with np.errstate(invalid='ignore', divide='ignore'):
            ra = rate_a[keep]
            rb = rate_b[keep]
            abs_d = np.abs(ra - rb)
            log2fc = np.where((ra > 0) & (rb > 0),
                              np.log2(np.maximum(ra, 1e-12)
                                      / np.maximum(rb, 1e-12)),
                              0.0)
        mask = np.ones(keep.size, dtype=bool)
        if float(prefilter_abs_delta) > 0.0:
            mask &= (abs_d >= float(prefilter_abs_delta))
        if float(prefilter_log2fc) > 0.0:
            mask &= (np.abs(log2fc) >= float(prefilter_log2fc))
        keep = keep[mask]
        if keep.size == 0:
            return empty

    p_arr, da_arr = _stack_and_test(
        mc_a_bin, cov_a_bin, mc_b_bin, cov_b_bin, keep, n_permute,
        min_pvalue, max_row_count, max_total_count, n_threads)
    return (bin_starts[keep], p_arr, da_arr, rate_a[keep], rate_b[keep])


# ----------------------------------------------------------------------
# Global-rate normalization methods (used by ``call_dmr_ch``)
# ----------------------------------------------------------------------
#
# All in-pipeline methods reduce to a per-cell scalar ``s_i`` that
# rescales the cell's binned mc counts.  See ``_compute_normalization_scale``
# below for the formulas and references.  Methods that require a
# different test backend (DSS beta-binomial GLM, scMET hierarchical
# Bayes, BSmooth local kernel smoothing) are NOT implemented here -- they
# need a different data flow than the RMS-permutation kernel and are
# better consumed via their reference implementations on pre-aggregated
# pseudobulk counts.
NORMALIZE_METHODS = (
    'none', 'median', 'mean', 'trimmed_mean', 'gmean', 'posterior')


def _resolve_normalize_method(normalize):
    """Coerce the ``normalize`` argument to a canonical method name.

    Accepted values:
      * ``False`` / ``None`` / ``'none'``   -> ``'none'``
      * ``True``                            -> ``'median'`` (recommended default)
      * any string in :data:`NORMALIZE_METHODS`
    """
    if normalize is False or normalize is None:
        return 'none'
    if normalize is True:
        return 'median'
    s = str(normalize).lower()
    if s not in NORMALIZE_METHODS:
        raise ValueError(
            f"normalize={normalize!r} not recognized; "
            f"choose from {NORMALIZE_METHODS} or True/False.")
    return s


def _compute_normalization_scale(ga, gb,
                                 mc_a_tot, cov_a_tot,
                                 mc_b_tot, cov_b_tot,
                                 method):
    """Return per-cell scale factors ``(scale_a, scale_b, target)`` for the
    requested normalization method.

    All implemented methods ultimately produce a per-cell scalar
    ``s_i`` such that the binned mc counts are rescaled in-place by
    ``mc_bin_i <- min(round(mc_bin_i * s_i), cov_bin_i)`` inside the
    worker.  The methods differ only in:

    * how the shared **target rate** ``t`` is summarized across cells, and
    * (for ``'posterior'``) whether ``g_i`` is shrunk toward ``t`` before
      computing ``s_i``.

    Methods
    -------
    ``'median'`` (default; recommended)
        ``t = median({g_i : g_i > 0})``;  ``s_i = t / g_i``.
        Robust to outliers; matches the convention used in Lister et al.
        2013 (*Science*), Mo et al. 2015 (*Neuron*), Luo et al. 2017
        (*Science*) and the snmC-seq / ALLCools pipeline (Liu et al.
        2021, *Nature*).

    ``'mean'``
        ``t = mean({g_i : g_i > 0})``;  ``s_i = t / g_i``.
        Lower variance than the median when the per-cell rate
        distribution is roughly symmetric, but sensitive to outlier
        cells with extreme global mCH (rare neurons / contamination).

    ``'trimmed_mean'``
        ``t = mean of the central 80% of {g_i : g_i > 0}``
        (drops the lowest 10% and highest 10%, like the TMM
        normalization in edgeR; Robinson & Oshlack 2010, *Genome
        Biology*).  ``s_i = t / g_i``.  A compromise between
        ``'median'`` (very robust, slightly noisy) and ``'mean'``
        (precise but fragile).

    ``'gmean'``
        ``t = exp(mean(log g_i)) = (prod g_i)^{1/n}``;  ``s_i = t / g_i``.
        Geometric mean.  Matches DESeq2-style size-factor normalization
        (Anders & Huber 2010, *Genome Biology*) — works in log-rate
        space, so multiplicative scale errors cancel.  Often slightly
        preferred when global rates span more than ~1 order of magnitude.

    ``'posterior'`` (Bayesian shrinkage)
        Same target ``t = median({g_i})`` but with empirical-Bayes
        shrinkage of ``g_i`` toward ``t`` before computing ``s_i``::

            kappa = max( median(C_i) * 0.01, 1.0 )       # prior strength
            g_i' = (M_i + t * kappa) / (C_i + kappa)
            s_i  = t / g_i'

        where ``M_i = sum(mc_i)`` and ``C_i = sum(cov_i)`` are the
        per-cell totals.  Cells with low total coverage (small ``C_i``)
        are shrunk strongly toward ``t`` (so ``s_i -> 1``), avoiding
        wild scale factors driven by undersampled cells; high-coverage
        cells are barely shrunk.  Conceptually matches the
        posterior-mean prior used in scMET (Kapourani et al. 2021,
        *Genome Biology*) and ALLCools' ``add_mc_rate(...)`` shrinkage
        (Liu et al. 2021).

    ``'none'`` / ``False``
        No normalization: returns ``(None, None, NaN)``.  Use when both
        groups already share a global mCH rate (e.g., replicate
        pseudobulks of the same cluster).

    See Also
    --------
    External tools that require a different backend (not implemented
    here): **DSS** beta-binomial GLM (Park & Wu 2016, *Bioinformatics*),
    **methylKit** logistic-regression DMR (Akalin et al. 2012, *Genome
    Biology*), **BSmooth** local-kernel smoothing (Hansen et al. 2012,
    *Genome Biology*), **scMET** hierarchical Bayes (Kapourani et al.
    2021).  Run those on pre-aggregated pseudobulk counts.

    Returns
    -------
    scale_a, scale_b : ndarray of float64 or None
        Per-cell scale factors for groups A and B.  ``None`` if all
        per-cell rates are zero.
    target : float
        The shared target rate ``t``.  ``NaN`` if all rates are zero.
    """
    ga = np.asarray(ga, dtype=np.float64)
    gb = np.asarray(gb, dtype=np.float64)
    all_rates = np.concatenate([ga, gb])
    valid = all_rates[all_rates > 0]
    if valid.size == 0:
        return None, None, float('nan')

    if method == 'median':
        target = float(np.median(valid))
    elif method == 'mean':
        target = float(np.mean(valid))
    elif method == 'trimmed_mean':
        # 10% trimming on each tail (matches edgeR TMM default tail).
        if valid.size >= 5:
            from scipy.stats import trim_mean
            target = float(trim_mean(valid, proportiontocut=0.1))
        else:
            target = float(np.mean(valid))
    elif method == 'gmean':
        target = float(np.exp(np.mean(np.log(valid))))
    elif method == 'posterior':
        target = float(np.median(valid))
        # Empirical-Bayes shrinkage of per-cell g_i toward target,
        # weighted by per-cell total coverage.  Requires the per-cell
        # totals; fall back to plain median scaling if absent.
        if (mc_a_tot is None or cov_a_tot is None
                or mc_b_tot is None or cov_b_tot is None):
            ga_eff, gb_eff = ga, gb
        else:
            mc_a_tot = np.asarray(mc_a_tot, dtype=np.float64)
            cov_a_tot = np.asarray(cov_a_tot, dtype=np.float64)
            mc_b_tot = np.asarray(mc_b_tot, dtype=np.float64)
            cov_b_tot = np.asarray(cov_b_tot, dtype=np.float64)
            cov_all = np.concatenate([cov_a_tot, cov_b_tot])
            kappa = max(float(np.median(cov_all[cov_all > 0])) * 0.01, 1.0)
            ga_eff = (mc_a_tot + target * kappa) / (cov_a_tot + kappa)
            gb_eff = (mc_b_tot + target * kappa) / (cov_b_tot + kappa)
        ga_safe = np.where(ga_eff > 0, ga_eff, target)
        gb_safe = np.where(gb_eff > 0, gb_eff, target)
        scale_a = target / ga_safe
        scale_b = target / gb_safe
        return scale_a, scale_b, target
    else:
        raise ValueError(f"Unknown normalization method: {method!r}")

    # Multiplicative methods: avoid divide-by-zero / huge blow-up for
    # zero-coverage cells by falling back to scale=1.
    ga_safe = np.where(ga > 0, ga, target)
    gb_safe = np.where(gb > 0, gb, target)
    scale_a = target / ga_safe
    scale_b = target / gb_safe
    return scale_a, scale_b, target


def call_dmr_ch(group_a, group_b, reference, output,
                bin_size=500,
                context='CHN',
                group_names=('A', 'B'),
                p_value_cutoff=0.001,
                log2fc_cutoff=1.0,
                abs_delta_cutoff=0.005,
                normalize=True,
                global_a=None, global_b=None,
                min_cov=3, min_samples_per_group=2,
                max_dist=2000, min_dms=2,
                n_permute=10000, min_pvalue=0.001,
                max_row_count=200, max_total_count=10000,
                mc_col=None, cov_col=None,
                index=None, dms_output=None,
                chroms=None, jobs=1,
                delta_prefilter=True,
                max_mem=None, window_sites=None):
    """Call **non-CG (CH / CA / CT)** DMRs between two groups of
    single-cell methylation ``.cz`` files.

    CH methylation has very low fractions (~0.5-5%) and large global
    differences between cell types, so the CG-tuned :func:`call_dmr`
    is unsuitable.  This function adapts the same RMS-permutation
    kernel by:

    1.  **Bin aggregation** — pooling per-cell mc/cov counts into
        fixed-size genomic bins (default 5 kb) so that bin-level
        coverage is high enough for the permutation test.
    2.  **Global-rate normalization** (default ON) — pre-rescaling
        each cell's mc counts so all cells share a common reference
        global mCH rate.  This removes the dominant "cell type with
        higher global mCH" effect that would otherwise saturate the
        test.  Algorithm:

        a. **Per-cell global rate.**  For every cell ``i`` in either
           group, sum ``mc`` and ``cov`` across **all sites in all
           target chunks** of the requested ``context`` (full pre-pass
           via :func:`_compute_global_ch_rates`, or supplied directly
           through ``global_a`` / ``global_b``):

               g_i = sum(mc_i) / max(sum(cov_i), 1)

        b. **Common target rate.**  Concatenate ``g_i`` from both
           groups, drop zero-coverage cells, and take the **median**
           of the remaining rates as the shared target ``t``.  The
           median (not mean) is used so that a few outlier cells with
           extreme global mCH cannot drag the target.

        c. **Per-cell scale factor.**

               s_i = t / g_i        (g_i > 0)
               s_i = 1              (g_i == 0, fallback)

           Cells above the target are scaled **down** (s_i < 1),
           cells below are scaled **up** (s_i > 1), so that every
           cell's effective global mCH equals ``t``.

        d. **Apply at the bin level.**  After per-cell mc/cov are
           pooled into ``bin_size`` bins, mc counts are rescaled
           in-place:

               mc_bin_i  <-  min( round(mc_bin_i * s_i),  cov_bin_i )

           ``cov`` is left unchanged, and the ``min(..., cov)`` clamp
           guarantees ``mc <= cov`` is preserved (required by the
           Fisher / RMS kernels).  All downstream per-bin rates,
           p-values, log2FC and ``abs_delta`` are computed on these
           rescaled counts.

        Set ``normalize=False`` (or pass pre-computed ``global_a`` /
        ``global_b`` to skip the pre-pass) when groups are already
        matched in global mCH (e.g., replicates of the same cluster).
    3.  **log2-fold-change filter** — DMS ("differentially methylated
        bins") must satisfy ``p < p_value_cutoff`` AND
        ``|log2(rate_A / rate_B)| >= log2fc_cutoff`` AND
        ``|rate_A - rate_B| >= abs_delta_cutoff`` (rates are computed
        on the rescaled counts).
    4.  **Context restriction** — pass ``index=mm10.CAN.index`` to
        analyze only a sub-context (e.g., CA).  Strongly recommended
        because mCA carries the dominant neuronal CH signal whereas
        mCT/mCC have different biology.
    5.  **Wider merge distance** (``max_dist=2000``) and minimum DMS
        per DMR (``min_dms=2``) since CH signal is broader/smoother.

    Pseudobulk vs single-cell input
    -------------------------------
    ``group_a`` / ``group_b`` accept **either** single-cell ``.cz``
    files **or** pseudobulk ``.cz`` files.  For CH **pseudobulk input
    is even more strongly recommended than for CG**: per-cell, per-site
    CH coverage is essentially zero, so even after 5 kb binning the
    signal in single-cell input is dominated by sampling noise.  Pool
    cells of the same cluster (preferably into multiple replicate
    pseudobulks split by donor / batch) with ``merge_cz`` first, then
    pass those replicates as ``group_a`` / ``group_b``.  Single-cell
    input still works (the binning step here acts as an in-memory
    pseudobulk) and is appropriate when no replicate structure is
    available, but expect much lower power and slower runtime.

    Parameters
    ----------
    group_a, group_b : list of str | str
        Group A / B paths.  Same parsing as :func:`call_dmr`.
    reference, output : str
        Reference ``.cz`` and output DMR TSV path.
    group_names : tuple of str
        Labels for groups A and B used in log messages only.
    bin_size : int
        Bin width in bp for pooling per-cell counts (default 500).
    context : str
        Tag used in log messages only (e.g. ``'CHN'``, ``'CAN'``).
    p_value_cutoff : float
        Per-bin RMS p-value cutoff.
    log2fc_cutoff : float
        Minimum ``|log2(rate_a / rate_b)|`` after normalization.
    abs_delta_cutoff : float
        Minimum ``|rate_a - rate_b|`` after normalization.  Acts as
        a low-rate floor so tiny ratios with both rates ~0 are
        rejected.
    normalize : bool or str, default ``True``
        Method for per-cell global mCH rate normalization.  See
        :func:`_compute_normalization_scale` for full formulas and
        references.  Accepted values:

        - ``False`` / ``'none'`` -- No normalization.
        - ``True`` / ``'median'`` -- ``t = median(g_i)``; ``s_i = t/g_i``
          (default; robust, matches Lister 2013 / Mo 2015 / Luo 2017 /
          ALLCools convention).
        - ``'mean'`` -- ``t = mean(g_i)``; lower variance but sensitive to
          outlier cells.
        - ``'trimmed_mean'`` -- ``t`` = central 80% trimmed mean (TMM-style;
          Robinson & Oshlack 2010).
        - ``'gmean'`` -- ``t`` = geometric mean (DESeq2-style; Anders &
          Huber 2010).  Better when global rates span >1 order of
          magnitude.
        - ``'posterior'`` -- Empirical-Bayes shrinkage of ``g_i`` toward
          median target with strength ``kappa = 1% * median(cov_total)``
          (scMET / ALLCools-style; Kapourani et al. 2021).  Most robust
          when many cells have low total coverage.

        Default ``'median'`` is recommended; switch to ``'posterior'``
        if you have many cells with very low total CHN coverage, or to
        ``'gmean'`` if your global mCH rates span a wide range.
    global_a, global_b : array-like or None
        Pre-computed per-cell global mCH rates (one entry per cell in
        the corresponding group).  If provided, the global pre-pass
        is skipped.
    min_cov : int
        Minimum per-cell coverage in a bin for that cell to count
        toward ``min_samples_per_group``.
    max_dist : int
        Maximum gap (bp) between adjacent significant bins for merging.
    min_dms : int
        Minimum number of significant bins per DMR.
    n_permute, min_pvalue, max_row_count, max_total_count : numeric
        RMS-test knobs.  Defaults are stricter than CG's (10000
        permutations, 0.001 stop) because CH signals tend to have
        smaller effect sizes.
    mc_col, cov_col, index, dms_output, chroms, jobs : see :func:`call_dmr`.
    delta_prefilter : bool, default True
        If True, before running the (expensive) per-bin permutation
        test, drop bins whose unpermuted ``|rate_a - rate_b|`` is below
        ``abs_delta_cutoff`` (and, when ``log2fc_cutoff > 0``, whose
        unpermuted ``|log2(rate_a / rate_b)|`` is below
        ``log2fc_cutoff``).  Exact, no-loss optimization that mirrors
        the ``call_dmr`` ``delta_prefilter``.
    max_mem, window_sites
        Memory budget / site window as in :func:`call_dmr`; windows are
        cut on bin boundaries so binning is unaffected.

    Returns
    -------
    str
        Path to the output DMR TSV.

    Examples
    --------
    ::

        import cytozip as czip
        czip.call_dmr_ch(
            group_a='excitatory.txt', group_b='inhibitory.txt',
            reference='mm10.allc.cz',
            index='mm10.CAN.index',     # mCA only
            output='ch_dmr.tsv',
            bin_size=5000,
            jobs=16,
        )
    """
    ref_path, index_path, mc_col, cov_col, chunk_keys, a_specs, b_specs = \
        _two_group_inputs(
            group_a, group_b, reference, index, mc_col, cov_col, chroms,
            "call_dmr_ch: no `index` provided -- DMR calling will pool ALL "
            "cytosines (CG + CHG + CHH) from the reference together "
            "without any context filtering. For mCH analyses you almost "
            "always want a context-restricted index, e.g. "
            "`index=<reference>.CHN.index` for all non-CpG, or "
            "`index=<reference>.CAN.index` / `.CAC.index` etc. for "
            "sub-context analyses (built via `czip index context -p CHN|CAN|CAC|...`).")

    n_chunks = len(chunk_keys)
    total = max(1, int(jobs))
    n_proc, n_thr, window = _dmr_plan(
        len(a_specs) + len(b_specs), n_chunks, ref_path, total,
        max_mem=max_mem, window_sites=window_sites, tag="call_dmr_ch")

    logger.info(
        f"call_dmr_ch[{context}]: {len(a_specs)} cells in {group_names[0]} "
        f"vs {len(b_specs)} cells in {group_names[1]} "
        f"over {n_chunks} chunks, bin_size={bin_size} "
        f"(jobs={total} = {n_proc} proc x {n_thr} threads, "
        f"site window={window:,})")

    # ----- Optional global mCH rate pre-pass -------------------------
    # One spawn pool shared by the global-rate pre-passes and the main scan
    # (instead of up to three pools, each re-importing numpy/scipy/cytozip in
    # every worker); workers also keep their cached Readers across phases.
    pool = _spawn_pool(n_proc) if (n_proc > 1 and n_chunks > 1) else None
    try:
        method = _resolve_normalize_method(normalize)
        scale_a = scale_b = None
        mc_a_tot = cov_a_tot = mc_b_tot = cov_b_tot = None
        if method != 'none':
            if global_a is None:
                logger.info("call_dmr_ch: scanning group A for per-cell global rates")
                ga, mc_a_tot, cov_a_tot = _compute_global_ch_rates(
                    a_specs, ref_path, index_path, chunk_keys,
                    mc_col, cov_col, n_proc, executor=pool, window=window)
            else:
                ga = np.asarray(global_a, dtype=np.float64)
                if ga.shape[0] != len(a_specs):
                    raise ValueError("len(global_a) must match len(group_a)")
            if global_b is None:
                logger.info("call_dmr_ch: scanning group B for per-cell global rates")
                gb, mc_b_tot, cov_b_tot = _compute_global_ch_rates(
                    b_specs, ref_path, index_path, chunk_keys,
                    mc_col, cov_col, n_proc, executor=pool, window=window)
            else:
                gb = np.asarray(global_b, dtype=np.float64)
                if gb.shape[0] != len(b_specs):
                    raise ValueError("len(global_b) must match len(group_b)")

            scale_a, scale_b, target = _compute_normalization_scale(
                ga, gb, mc_a_tot, cov_a_tot, mc_b_tot, cov_b_tot, method)
            if scale_a is None:
                logger.warning("call_dmr_ch: all per-cell global rates are zero; "
                               "skipping normalization")
            else:
                logger.info(f"call_dmr_ch: normalized to global rate "
                            f"target={target:.4f}; A scale range "
                            f"[{scale_a.min():.2f},{scale_a.max():.2f}], "
                            f"B scale range "
                            f"[{scale_b.min():.2f},{scale_b.max():.2f}] "
                            f"(method='{method}')")

        tasks = [
            (a_specs, b_specs, ref_path, index_path, dim, mc_col, cov_col,
             int(bin_size),
             scale_a, scale_b,
             int(min_cov), int(min_samples_per_group),
             int(n_permute), float(min_pvalue),
             int(max_row_count), int(max_total_count),
             int(n_thr),
             bool(delta_prefilter),
             float(log2fc_cutoff), float(abs_delta_cutoff), int(window))
            for dim in chunk_keys
        ]

        dms_chrom = []
        dms_pos = []
        dms_p = []
        dms_delta = []
        dms_rate_a = []
        dms_rate_b = []

        def _collect(result):
            dim, pos, p_arr, da_arr, ra, rb = result
            if pos.size == 0:
                return
            chrom = dim[0]
            # Normalized rate filter: log2fc + abs delta + p-value
            with np.errstate(divide='ignore', invalid='ignore'):
                log2fc = np.where((ra > 0) & (rb > 0),
                                  np.log2(np.maximum(ra, 1e-12)
                                          / np.maximum(rb, 1e-12)),
                                  0.0)
            sig = ((p_arr < p_value_cutoff)
                   & (np.abs(log2fc) >= log2fc_cutoff)
                   & (np.abs(ra - rb) >= abs_delta_cutoff))
            if not sig.any():
                return
            dms_pos.append(pos[sig])
            dms_p.append(p_arr[sig])
            dms_delta.append((ra - rb)[sig])
            dms_rate_a.append(ra[sig])
            dms_rate_b.append(rb[sig])
            dms_chrom.append(np.full(int(sig.sum()), chrom, dtype=object))

        n_done = 0
        if pool is not None and len(tasks) > 1:
            for res in bounded_unordered(pool, _process_chunk_for_dmr_ch,
                                         _largest_first(tasks, ref_path, 4),
                                         n_proc * 2):
                _collect(res)
                n_done += 1
                if n_done % 50 == 0:
                    logger.info(f"  processed {n_done}/{len(tasks)} chunks")
        else:
            try:
                for t in tasks:
                    _collect(_process_chunk_for_dmr_ch(t))
                    n_done += 1
                    if n_done % 50 == 0:
                        logger.info(f"  processed {n_done}/{len(tasks)} chunks")
            finally:
                _close_cached_readers()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    if dms_pos:
        dms_df = pd.DataFrame({
            'chrom': np.concatenate(dms_chrom),
            'pos': np.concatenate(dms_pos),
            'p': np.concatenate(dms_p),
            'delta': np.concatenate(dms_delta),
            'rate_a': np.concatenate(dms_rate_a),
            'rate_b': np.concatenate(dms_rate_b),
        })
    else:
        dms_df = pd.DataFrame(columns=['chrom', 'pos', 'p', 'delta',
                                       'rate_a', 'rate_b'])

    if dms_output is not None:
        dms_df.sort_values(['chrom', 'pos']).to_csv(
            os.path.abspath(os.path.expanduser(dms_output)),
            sep='\t', index=False)
        logger.info(f"DMS bins ({dms_df.shape[0]}) written to {dms_output}")

    # Sites here are bin-start coordinates (gap between adjacent bins
    # is exactly ``bin_size``), so ``max_dist`` must be >= bin_size to
    # ever bridge two neighbouring significant bins.  If the caller
    # left the default 2000 with a larger bin_size (e.g. 5000), bump
    # to ``bin_size`` and warn so the merge step actually runs.
    eff_max_dist = int(max_dist)
    if eff_max_dist < int(bin_size):
        logger.warning(
            f"call_dmr_ch: max_dist={max_dist} < bin_size={bin_size}; "
            f"adjacent significant bins (gap == bin_size) would never "
            f"be merged. Bumping max_dist -> {int(bin_size)}.")
        eff_max_dist = int(bin_size)
    dmr_df = _merge_dms_to_dmr(
        dms_df[['chrom', 'pos', 'p', 'delta', 'rate_a', 'rate_b']],
        max_dist=eff_max_dist, min_dms=int(min_dms))
    # Bin-end is bin_start + bin_size - 1 (inclusive); _merge_dms_to_dmr
    # uses ``max(pos)`` as half-open end, which under-counts the last
    # bin's width by ``bin_size - 1`` -- adjust here so the BED end
    # spans the full last bin.
    if dmr_df.shape[0] > 0:
        dmr_df['end'] = dmr_df['end'] + int(bin_size) - 1
    output = os.path.abspath(os.path.expanduser(output))
    dmr_df.to_csv(output, sep='\t', index=False)
    logger.info(f"call_dmr_ch[{context}]: {dms_df.shape[0]} DMS bins -> "
                f"{dmr_df.shape[0]} DMRs written to {output}")
    return output


# ==========================================================================
# One-vs-rest DMR wrapper (optionally stratified by a sample-class table)
# ==========================================================================
def _list_pseudobulk_cz(indir, ext):
    indir = os.path.abspath(os.path.expanduser(indir))
    if not os.path.isdir(indir):
        raise NotADirectoryError(indir)
    files = sorted(f for f in os.listdir(indir) if f.endswith(ext))
    snames = [f[:-len(ext)] for f in files]
    paths = [os.path.join(indir, f) for f in files]
    return snames, paths


def _load_class_table(class_table, snames):
    """Resolve sname -> class.  Accepts a TSV path (no header, two
    columns ``sname<TAB>class``), a DataFrame with those two columns
    (any order), or a dict ``{sname: class}``.

    Returns
    -------
    dict mapping each input sname (that has an entry) to its class label.
    """
    if class_table is None:
        return None
    if isinstance(class_table, dict):
        mapping = dict(class_table)
    elif isinstance(class_table, pd.DataFrame):
        df = class_table.copy()
        df.columns = ['sname', 'cell_class'] + list(df.columns[2:])
        mapping = dict(zip(df['sname'].astype(str),
                           df['cell_class'].astype(str)))
    elif isinstance(class_table, str):
        path = os.path.abspath(os.path.expanduser(class_table))
        df = pd.read_csv(path, sep='\t', header=None,
                         names=['sname', 'cell_class'])
        mapping = dict(zip(df['sname'].astype(str),
                           df['cell_class'].astype(str)))
    else:
        raise TypeError(f"class_table must be None / str / DataFrame / dict, "
                        f"got {type(class_table)}")
    return {s: mapping[s] for s in snames if s in mapping}


def _one_vs_rest_cg_fused(members, reference, index, jobs, sub_outdir,
                          sub_dms_dir, overwrite, dmr_kwargs, cls_label,
                          n_done, n_total):
    """CG one-vs-rest for one class with a single pass over the reference.

    Equivalent to calling :func:`call_dmr` with ``group_a=[member]`` and
    ``group_b=<other members>`` for every member (same filters, same
    kernel, same outputs), but each chunk's count matrices are loaded once
    per chunk for all members. Returns ``{sname: output_tsv}``.
    """
    import inspect
    sig = inspect.signature(call_dmr)
    unknown = set(dmr_kwargs) - set(sig.parameters)
    if unknown:
        raise TypeError(f"call_dmr() got unexpected keyword argument(s): "
                        f"{sorted(unknown)}")
    kw = {k: v.default for k, v in sig.parameters.items()
          if v.default is not inspect.Parameter.empty}
    kw.update(dmr_kwargs)

    ref_path = os.path.abspath(os.path.expanduser(reference))
    index_path = (os.path.abspath(os.path.expanduser(index))
                  if index else None)
    if index_path is None:
        logger.warning(
            "call_dmr_one_vs_rest: no `index` provided -- pooling ALL "
            "cytosines; pass index=<reference>.CGN.index for CpG DMRs.")
    snames = [s_ for s_, _ in members]
    paths = [_resolve_paths(p_)[0] for _, p_ in members]
    outs = [os.path.join(sub_outdir, f"{s_}.dmr.tsv") for s_ in snames]
    skip = [(not overwrite) and os.path.exists(o) for o in outs]
    results = {}
    for s_, o, sk in zip(snames, outs, skip):
        if sk:
            logger.info(f"skip existing {o}")
            results[s_] = o
    if all(skip):
        return results

    mc_col, cov_col = _resolve_mc_cov_cols(paths[0], kw['mc_col'], kw['cov_col'])
    chunk_keys = _reference_chunk_keys(ref_path, kw['chroms'])
    total = max(1, int(jobs))
    member_specs = [_expand_cell_specs([p_]) for p_ in paths]
    n_proc, n_thr, window = _dmr_plan(
        sum(len(sp) for sp in member_specs), len(chunk_keys), ref_path, total,
        max_mem=kw.get('max_mem'), window_sites=kw.get('window_sites'),
        tag="call_dmr_one_vs_rest")
    logger.info(f"[{n_done + 1}-{n_done + len(members)}/{n_total}] "
                f"{cls_label or 'global'}: fused one-vs-rest over "
                f"{len(members)} members, {len(chunk_keys)} chunks "
                f"(jobs={total} = {n_proc} proc x {n_thr} threads, "
                f"site window={window:,})")

    tasks = [(member_specs, skip, ref_path, index_path, dim, mc_col, cov_col,
              int(kw['min_cov']), int(kw['min_samples_per_group']),
              int(kw['n_permute']), float(kw['min_pvalue']),
              int(kw['max_row_count']), int(kw['max_total_count']),
              int(n_thr), bool(kw['delta_prefilter']),
              float(kw['frac_delta_cutoff']), bool(kw['use_fisher_1v1']),
              int(window))
             for dim in chunk_keys]
    p_cut, d_cut = float(kw['p_value_cutoff']), float(kw['frac_delta_cutoff'])
    acc = [([], [], [], []) for _ in members]  # chrom, pos, p, delta

    def _collect(result):
        dim, per_member = result
        for i, (pos, p_arr, da_arr) in enumerate(per_member):
            _append_sig_cg(acc[i], dim[0], pos, p_arr, da_arr, p_cut, d_cut)

    done = 0
    if n_proc > 1 and len(tasks) > 1:
        with _spawn_pool(n_proc) as ex:
            for res in bounded_unordered(ex, _process_chunk_ovr,
                                         _largest_first(tasks, ref_path, 4),
                                         n_proc * 2):
                _collect(res)
                done += 1
                if done % 50 == 0:
                    logger.info(f"  processed {done}/{len(tasks)} chunks")
    else:
        try:
            for t in tasks:
                _collect(_process_chunk_ovr(t))
        finally:
            _close_cached_readers()

    for i, (s_, o) in enumerate(zip(snames, outs)):
        if skip[i]:
            continue
        dms_out = (os.path.join(sub_dms_dir, f"{s_}.dms.tsv")
                   if sub_dms_dir is not None else None)
        c_, ps_, pp_, dd_ = acc[i]
        results[s_] = _finalize_cg_dmr(c_, ps_, pp_, dd_, o, dms_out,
                                       kw['max_dist'], kw['min_dms'],
                                       tag=f"call_dmr[{s_} vs rest]")
    return results


def call_dmr_one_vs_rest(indir, reference, outdir,
                         ext='.cz',
                         method='cg',
                         class_table=None,
                         min_class_size=2,
                         samples=None,
                         overwrite=False,
                         jobs=1,
                         index=None,
                         dms_output_dir=None,
                         auto_merge=True,
                         merge_kwargs=None,
                         **dmr_kwargs):
    """Batch one-vs-rest DMR calling over a folder of pseudobulk ``.cz``.

    For each pseudobulk sample in ``indir`` (or each sample within a
    class group when ``class_table`` is given), runs DMR of that
    sample vs. **all other samples in the same group**.  The
    underlying caller is :func:`call_dmr` (``method='cg'``) or
    :func:`call_dmr_ch` (``method='ch'``); extra parameters are
    forwarded via ``**dmr_kwargs``.

    Parameters
    ----------
    indir : str
        Directory containing pseudobulk ``.cz`` files.
    reference : str
        Reference ``.cz`` (genomic coordinates).
    outdir : str
        Root output directory.  Layout:

        * Global one-vs-rest (``class_table=None``):
          ``outdir/<sname>.dmr.tsv``
        * Stratified (``class_table`` provided):
          ``outdir/<class>/<sname>.dmr.tsv``
    ext : str
        File suffix used to discover pseudobulks (default ``.cz``).
        ``sname = filename[:-len(ext)]``.
    method : {'cg', 'ch'}
        Which DMR caller to use.
    class_table : None | str | pandas.DataFrame | dict
        If given, restrict each one-vs-rest comparison to **within
        the same class**.  Accepts a 2-column TSV (no header:
        ``sname<TAB>class``), a DataFrame with the same columns, or
        a dict ``{sname: class}``.  Classes with fewer than
        ``min_class_size`` members are skipped.
    min_class_size : int
        Skip classes with fewer than this many samples (only used when
        ``class_table`` is given).
    samples : list of str or None
        Optional explicit subset / ordering of sample names to use.
        Snames not present in ``indir`` are dropped with a warning.
    overwrite : bool
        If False, skip comparisons whose output TSV already exists
        (resume-friendly).
    jobs : int
        Total CPU cores forwarded to each ``call_dmr`` /
        ``call_dmr_ch`` invocation.
    index : str or None
        Optional context-index ``.cz`` (e.g. CGN/CAN-only) forwarded
        to the underlying caller.
    dms_output_dir : str or None
        If given, also write per-sample DMS TSVs here, with the same
        ``<class>/<sname>.dms.tsv`` layout.
    auto_merge : bool, default True
        If True, after the last comparison call :func:`merge_dmr_results`
        on ``outdir`` to produce a long-format ``merged_dmr.tsv`` with
        derived metric columns.  Set to False to skip merging (e.g.
        when running a partial batch you'll merge later).
    merge_kwargs : dict or None
        Extra keyword arguments forwarded to :func:`merge_dmr_results`
        when ``auto_merge=True`` (e.g. ``add_fdr=True``,
        ``add_metrics=True``).  ``indir`` / ``output`` are managed by
        this wrapper.
    **dmr_kwargs : dict
        Forwarded to :func:`call_dmr` or :func:`call_dmr_ch` (e.g.
        ``frac_delta_cutoff``, ``log2fc_cutoff``, ``n_permute``,
        ``bin_size``, ``min_cov``, ...).  ``group_a``, ``group_b``,
        ``reference``, ``output``, ``index``, ``dms_output``,
        ``jobs``, ``chroms``, ``global_a``, ``global_b`` are managed
        by this wrapper and must not be supplied here.

    Notes
    -----
    For ``method='ch'`` and ``normalize=True`` (the
    :func:`call_dmr_ch` default), the per-cell global mCH rates are
    computed **once** at the wrapper level over the full sample set
    and reused across every one-vs-rest comparison via the
    ``global_a`` / ``global_b`` parameters.  Without this, each
    comparison would re-scan all input files for global rates.

    Returns
    -------
    dict
        ``{sname: output_tsv}`` for all comparisons that produced a
        result (including those skipped because the output already
        existed).

    Examples
    --------
    ::

        # Global CG one-vs-rest
        czip.call_dmr_one_vs_rest(
            indir='pseudobulk/Subclass/cz',
            reference='mm10.allc.cz',
            outdir='DMR/Subclass',
            ext='.CGN.cz',
            method='cg',
            index='mm10.CGN.index',
            jobs=16,
        )

        # CH one-vs-rest, stratified by CellClass
        czip.call_dmr_one_vs_rest(
            indir='pseudobulk/Subclass/cz',
            class_table='Subclass2CellClass.tsv',
            reference='mm10.allc.cz',
            outdir='DMR/Subclass-CH',
            ext='.CHN.cz', method='ch',
            index='mm10.CHN.index',
            bin_size=5000, jobs=32,
        )
    """
    if method not in ('cg', 'ch'):
        raise ValueError(f"method must be 'cg' or 'ch', got {method!r}")
    forbidden = {'group_a', 'group_b', 'reference', 'output',
                 'dms_output', 'jobs', 'index',
                 'global_a', 'global_b'}
    bad = forbidden & set(dmr_kwargs)
    if bad:
        raise ValueError(f"these dmr_kwargs are managed by the wrapper "
                         f"and must not be set: {sorted(bad)}")

    snames_all, paths_all = _list_pseudobulk_cz(indir, ext)
    if samples is not None:
        s2p = dict(zip(snames_all, paths_all))
        missing = [s for s in samples if s not in s2p]
        if missing:
            logger.warning(f"call_dmr_one_vs_rest: {len(missing)} requested "
                           f"samples not found in {indir}: "
                           f"{missing[:5]}{'...' if len(missing) > 5 else ''}")
        snames_all = [s for s in samples if s in s2p]
        paths_all = [s2p[s] for s in snames_all]
    if not snames_all:
        raise ValueError(f"No '{ext}' files found in {indir}")

    outdir = os.path.abspath(os.path.expanduser(outdir))
    os.makedirs(outdir, exist_ok=True)
    if dms_output_dir is not None:
        dms_output_dir = os.path.abspath(os.path.expanduser(dms_output_dir))
        os.makedirs(dms_output_dir, exist_ok=True)

    # ----- Group samples by class (or one global group) -------------
    if class_table is None:
        groups = {None: list(zip(snames_all, paths_all))}
    else:
        cls = _load_class_table(class_table, snames_all)
        groups = {}
        for s, p in zip(snames_all, paths_all):
            c = cls.get(s)
            if c is None:
                continue
            groups.setdefault(c, []).append((s, p))
        # filter undersized classes
        skipped = [c for c, lst in groups.items() if len(lst) < min_class_size]
        for c in skipped:
            logger.info(f"call_dmr_one_vs_rest: skip class {c!r} "
                        f"({len(groups[c])} < {min_class_size})")
            del groups[c]
        if not groups:
            raise ValueError(f"No class has >= {min_class_size} members")

    # ----- Optional CH global mCH rate pre-pass at wrapper level ----
    global_rates = None
    if method == 'ch' and dmr_kwargs.get('normalize', True):
        # Compute per-sample global mCH rate ONCE over all samples.
        # Each pseudobulk is a single 'cell' for our purposes.
        ref_path_abs = os.path.abspath(os.path.expanduser(reference))
        # Resolve mc/cov column from the first cz's header
        mc_col_resolved, cov_col_resolved = _resolve_mc_cov_cols(
            paths_all[0], dmr_kwargs.get('mc_col'), dmr_kwargs.get('cov_col'))
        chunk_keys = _reference_chunk_keys(ref_path_abs, dmr_kwargs.get('chroms'),
                                           require=False)
        idx_path_abs = (os.path.abspath(os.path.expanduser(index))
                        if index else None)
        n_proc = max(1, min(int(jobs), max(1, len(chunk_keys))))
        logger.info(f"call_dmr_one_vs_rest[CH]: pre-scanning global mCH "
                    f"rates for {len(paths_all)} pseudobulks")
        rates, _, _ = _compute_global_ch_rates(
            paths_all, ref_path_abs, idx_path_abs, chunk_keys,
            mc_col_resolved, cov_col_resolved, n_proc)
        global_rates = dict(zip(snames_all, rates.tolist()))
        logger.info(f"  global rate range "
                    f"[{rates.min():.4f}, {rates.max():.4f}], "
                    f"median={np.median(rates):.4f}")
        # Drop readers opened by the global-rate pre-scan so the
        # main per-comparison loop doesn't keep N mmaps alive at once.
        _close_cached_readers()

    # ----- Run one-vs-rest within each group ------------------------
    caller = call_dmr if method == 'cg' else call_dmr_ch
    results = {}
    n_total = sum(len(lst) for lst in groups.values())
    n_done = 0
    for cls_label, members in groups.items():
        if cls_label is None:
            sub_outdir = outdir
            sub_dms_dir = dms_output_dir
        else:
            sub_outdir = os.path.join(outdir, str(cls_label).replace(' ', '_'))
            os.makedirs(sub_outdir, exist_ok=True)
            sub_dms_dir = (os.path.join(dms_output_dir,
                                        str(cls_label).replace(' ', '_'))
                           if dms_output_dir else None)
            if sub_dms_dir:
                os.makedirs(sub_dms_dir, exist_ok=True)

        if method == 'cg' and len(members) >= 2:
            # Fused path: every reference chunk is read ONCE for the whole
            # class and each member is tested against the rest in-memory
            # (the per-sample ``call_dmr`` loop re-read all N files N times).
            res = _one_vs_rest_cg_fused(
                members, reference, index, jobs, sub_outdir, sub_dms_dir,
                overwrite, dmr_kwargs, cls_label, n_done, n_total)
            for sname, out_tsv in res.items():
                results[(cls_label, sname)] = out_tsv
            n_done += len(members)
            continue

        for sname, spath in members:
            n_done += 1
            out_tsv = os.path.join(sub_outdir, f"{sname}.dmr.tsv")
            if (not overwrite) and os.path.exists(out_tsv):
                logger.info(f"[{n_done}/{n_total}] skip existing {out_tsv}")
                results[(cls_label, sname)] = out_tsv
                continue
            rest_paths = [p for s, p in members if s != sname]
            if not rest_paths:
                logger.info(f"[{n_done}/{n_total}] {sname}: no other "
                            f"members in class {cls_label!r}, skipping")
                continue

            call_kwargs = dict(dmr_kwargs)
            call_kwargs.update(
                group_a=[spath],
                group_b=rest_paths,
                reference=reference,
                output=out_tsv,
                index=index,
                jobs=jobs,
                group_names=(sname, 'rest'),
            )
            if sub_dms_dir is not None:
                call_kwargs['dms_output'] = os.path.join(
                    sub_dms_dir, f"{sname}.dms.tsv")
            if method == 'ch' and global_rates is not None:
                call_kwargs['global_a'] = [global_rates[sname]]
                call_kwargs['global_b'] = [global_rates[s]
                                           for s, _ in members
                                           if s != sname]

            logger.info(f"[{n_done}/{n_total}] "
                        f"{cls_label or 'global'}: {sname} vs rest "
                        f"({len(rest_paths)} samples)")
            caller(**call_kwargs)
            results[(cls_label, sname)] = out_tsv

    # Auto-merge per-sample TSVs into a single long-format table with
    # derived metrics (delta_meth/delta_rate, direction, log2fc, ...).
    if auto_merge:
        mk = dict(merge_kwargs) if merge_kwargs else {}
        # Strip Nones so merge_dmr_results' own defaults apply.
        mk = {k: v for k, v in mk.items() if v is not None}
        out_fmt = mk.get('output_format', 'tsv') or 'tsv'
        ext_out = '.parquet' if out_fmt == 'parquet' else '.tsv'
        merged_path = os.path.join(outdir, f'merged_dmr{ext_out}')
        try:
            merge_dmr_results(outdir, method=method,
                              output=merged_path,
                              class_table=class_table,
                              **mk)
        except Exception as e:
            logger.warning(f"call_dmr_one_vs_rest: merge step failed: {e}")

    return results


def _bh_fdr(pvals):
    """Benjamini-Hochberg FDR (q-values).  NaNs propagate."""
    p = np.asarray(pvals, dtype=np.float64)
    n = p.size
    if n == 0:
        return p
    valid = ~np.isnan(p)
    q = np.full(n, np.nan, dtype=np.float64)
    if not valid.any():
        return q
    pv = p[valid]
    m = pv.size
    order = np.argsort(pv)
    ranks = np.arange(1, m + 1, dtype=np.float64)
    qv_sorted = pv[order] * m / ranks
    # enforce monotonicity from the largest p downwards
    qv_sorted = np.minimum.accumulate(qv_sorted[::-1])[::-1]
    qv_sorted = np.clip(qv_sorted, 0.0, 1.0)
    qv = np.empty(m, dtype=np.float64)
    qv[order] = qv_sorted
    q[valid] = qv
    return q


def merge_dmr_results(outdir, method='cg',
                      output=None,
                      class_table=None,
                      pattern='.dmr.tsv',
                      add_metrics=True,
                      add_fdr=True,
                      output_format=None):
    """Merge per-sample DMR TSVs produced by :func:`call_dmr_one_vs_rest`
    into a single long-format table, attaching the sample name (and
    class label, when stratified) plus per-DMR metrics.

    Output columns
    --------------
    Always: ``chrom, start, end, n_dms, p_min, frac_delta_mean, state,
    sname, class, length, region_id``.

    For ``method='cg'``:
        * ``delta_meth`` (= ``frac_delta_mean``, alias for clarity)
        * ``direction`` (``'hypo'`` if delta<0 else ``'hyper'``)

    For ``method='ch'``:
        * ``delta_rate`` (= ``frac_delta_mean``; rate_a - rate_b)
        * ``log2fc``  (sign-preserving log2 fold change inferred from
          ``state`` and absolute delta; precise per-bin values live in
          the ``--dms_output`` files when those were written)
        * ``direction`` (``'hypo'`` / ``'hyper'``)

    Parameters
    ----------
    outdir : str
        Directory containing per-sample DMR TSVs (the directory passed
        as ``outdir`` to :func:`call_dmr_one_vs_rest`).  Stratified
        layouts (one subdirectory per class) are auto-detected.
    method : {'cg', 'ch'}
        Determines which extra metrics columns are added.
    output : str or None
        If given, also write the merged TSV to this path.
    class_table : same as :func:`call_dmr_one_vs_rest`
        Optional override.  When omitted, the ``class`` column is
        filled from the directory layout if present.
    pattern : str
        File suffix of per-sample DMR files (default ``.dmr.tsv``).
    add_metrics : bool
        If False, only stitch the rows together without computing
        derived metric columns.
    add_fdr : bool, default True
        If True, compute Benjamini-Hochberg FDR ``q_min`` per
        ``sname`` (and per ``class`` when stratified) from ``p_min``.
    output_format : {'tsv', 'parquet'} or None
        Output file format when ``output`` is given.  ``None``
        auto-detects from the ``output`` extension (``.parquet`` /
        ``.pq`` -> parquet, anything else -> tsv).

    Returns
    -------
    pandas.DataFrame
        Long-format merged table.
    """
    outdir = os.path.abspath(os.path.expanduser(outdir))
    if not os.path.isdir(outdir):
        raise NotADirectoryError(outdir)

    rows = []
    # Walk one or two levels: <outdir>/<sname>.dmr.tsv (global) or
    # <outdir>/<class>/<sname>.dmr.tsv (stratified).
    for entry in sorted(os.listdir(outdir)):
        full = os.path.join(outdir, entry)
        if os.path.isdir(full):
            cls = entry
            for f in sorted(os.listdir(full)):
                if f.endswith(pattern):
                    rows.append((cls, f[:-len(pattern)],
                                 os.path.join(full, f)))
        elif entry.endswith(pattern):
            rows.append((None, entry[:-len(pattern)], full))

    if not rows:
        return pd.DataFrame()

    # Optional class override
    if class_table is not None:
        snames = [s for _, s, _ in rows]
        cls_map = _load_class_table(class_table, snames)
    else:
        cls_map = None

    parts = []
    for cls, sname, path in rows:
        try:
            df = pd.read_csv(path, sep='\t')
        except (pd.errors.EmptyDataError, FileNotFoundError):
            continue
        if df.shape[0] == 0:
            continue
        df['sname'] = sname
        df['class'] = (cls_map.get(sname) if cls_map is not None else cls)
        parts.append(df)

    if not parts:
        cols = ['chrom', 'start', 'end', 'n_dms', 'p_min',
                'frac_delta_mean', 'state', 'sname', 'class']
        merged = pd.DataFrame(columns=cols)
    else:
        merged = pd.concat(parts, ignore_index=True)
        merged['length'] = (merged['end'].astype(int)
                            - merged['start'].astype(int))
        merged['region_id'] = (merged['chrom'].astype(str) + ':'
                               + merged['start'].astype(str) + '-'
                               + merged['end'].astype(str))

        if add_metrics and 'frac_delta_mean' in merged:
            delta = merged['frac_delta_mean'].astype(float)
            merged['direction'] = np.where(delta < 0, 'hypo', 'hyper')
            if method == 'cg':
                merged['delta_meth'] = delta
            else:
                merged['delta_rate'] = delta
                # Approximate log2fc on the magnitude: ratio = 1 + |delta|
                # cannot be recovered without per-bin rates; use NaN unless
                # rate_a / rate_b are present (e.g. when merging dms_output).
                if {'rate_a', 'rate_b'}.issubset(merged.columns):
                    with np.errstate(divide='ignore', invalid='ignore'):
                        ra = merged['rate_a'].astype(float).clip(lower=1e-12)
                        rb = merged['rate_b'].astype(float).clip(lower=1e-12)
                        merged['log2fc'] = np.log2(ra / rb)
                else:
                    merged['log2fc'] = np.nan

        # Per-(sname, class) BH-FDR on p_min, written as ``q_min``.
        if add_fdr and 'p_min' in merged.columns and len(merged):
            q = np.full(len(merged), np.nan, dtype=np.float64)
            grp_keys = ['sname']
            if 'class' in merged.columns:
                grp_keys = ['class', 'sname']
            p_arr = merged['p_min'].to_numpy()
            # ``groupby.indices`` already returns positional int arrays,
            # avoiding the per-group ``np.asarray(list(...))`` round-trip.
            for idx in merged.groupby(grp_keys, dropna=False).indices.values():
                q[idx] = _bh_fdr(p_arr[idx])
            merged['q_min'] = q

    if output is not None:
        output = os.path.abspath(os.path.expanduser(output))
        fmt = output_format
        if fmt is None:
            fmt = 'parquet' if output.endswith(('.parquet', '.pq')) else 'tsv'
        if fmt == 'parquet':
            merged.to_parquet(output, index=False)
        else:
            merged.to_csv(output, sep='\t', index=False)
        logger.info(f"merge_dmr_results: {len(merged)} DMRs across "
                    f"{merged['sname'].nunique() if len(merged) else 0} "
                    f"samples written to {output}")
    return merged


def consensus_dmr(merged, slop=0, min_samples=1, by_direction=True,
                  output=None):
    """Collapse a long-format merged DMR table into consensus regions.

    Performs a single-pass interval merge per chromosome (optionally
    per ``direction``) on (chrom, start, end) intervals extended by
    ``slop`` bp on each side; reports per-region recurrence statistics
    across ``sname`` (and ``class`` when present).

    Parameters
    ----------
    merged : pandas.DataFrame
        Output of :func:`merge_dmr_results`.
    slop : int
        Extra bp to add on each side before merging adjacent or nearby
        DMRs (default 0; e.g. 200 to bridge small gaps).
    min_samples : int
        Drop consensus regions supported by fewer than this many
        distinct snames.
    by_direction : bool
        If True (default) and a ``direction`` column is present, merge
        hypo / hyper DMRs separately.
    output : str or None
        If given, write the consensus table to this TSV / parquet path.

    Returns
    -------
    pandas.DataFrame with columns
        ``chrom, start, end, n_samples, n_classes, snames, classes,
        direction, mean_delta, min_p_min``.
    """
    if merged is None or len(merged) == 0:
        return pd.DataFrame(columns=['chrom', 'start', 'end',
                                     'n_samples', 'n_classes',
                                     'snames', 'classes', 'direction',
                                     'mean_delta', 'min_p_min'])
    has_dir = by_direction and 'direction' in merged.columns
    delta_col = ('delta_meth' if 'delta_meth' in merged.columns
                 else ('delta_rate' if 'delta_rate' in merged.columns
                       else 'frac_delta_mean'))
    # Only the columns the merge needs (no full-table copy); the interval
    # clustering is vectorised per (chrom[, direction]) group and the
    # per-cluster statistics come from one groupby, so no per-cluster
    # DataFrame slices are ever materialised (the old ``rows`` list held one
    # sub-frame per consensus region).
    cols = ['chrom', 'start', 'end', 'sname']
    cols += [c for c in ('class', 'direction', delta_col, 'p_min')
             if c in merged.columns and c not in cols]
    df = merged[cols].copy()
    df['start'] = df['start'].astype(np.int64)
    df['end'] = df['end'].astype(np.int64)
    group_keys = ['chrom'] + (['direction'] if has_dir else [])
    df = df.sort_values(group_keys + ['start'], kind='stable').reset_index(drop=True)
    starts = (df['start'].to_numpy() - int(slop)).clip(min=0)
    ends = df['end'].to_numpy() + int(slop)
    # cluster id: a new cluster starts where the (slopped) start exceeds the
    # running max end of the previous intervals in the same group
    grp = df.groupby(group_keys, sort=False, observed=True).ngroup().to_numpy()
    run_end = np.maximum.accumulate(ends)
    # reset the running max at group boundaries
    new_grp = np.r_[True, grp[1:] != grp[:-1]]
    if new_grp.any():
        # recompute per group so the cummax does not leak across groups
        run_end = ends.copy()
        bounds = np.flatnonzero(new_grp).tolist() + [len(ends)]
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            run_end[lo:hi] = np.maximum.accumulate(ends[lo:hi])
    new_cluster = new_grp | np.r_[True, starts[1:] > run_end[:-1]]
    df['_cid'] = np.cumsum(new_cluster)

    g = df.groupby('_cid', sort=True)
    agg = {'chrom': ('chrom', 'first'), 'start': ('start', 'min'),
           'end': ('end', 'max'), 'n_samples': ('sname', 'nunique')}
    if has_dir:
        agg['direction'] = ('direction', 'first')
    if 'class' in df.columns:
        agg['n_classes'] = ('class', 'nunique')
    if delta_col in df.columns:
        agg['mean_delta'] = (delta_col, 'mean')
    if 'p_min' in df.columns:
        agg['min_p_min'] = ('p_min', 'min')
    cons = g.agg(**agg)
    cons['start'] = cons['start'].clip(lower=0).astype(int)
    cons['end'] = cons['end'].astype(int)
    if 'n_classes' not in cons.columns:
        cons['n_classes'] = 0
    if 'mean_delta' not in cons.columns:
        cons['mean_delta'] = float('nan')
    if 'min_p_min' not in cons.columns:
        cons['min_p_min'] = float('nan')
    if not has_dir:
        cons['direction'] = ''

    def _joined(col):
        return (df[[col, '_cid']].dropna().astype({col: str})
                .drop_duplicates().sort_values(col)
                .groupby('_cid')[col].agg(','.join))

    cons['snames'] = _joined('sname').reindex(cons.index).fillna('')
    cons['classes'] = (_joined('class').reindex(cons.index).fillna('')
                       if 'class' in df.columns else '')
    cons = cons.loc[cons['n_samples'] >= int(min_samples)]
    cons = cons[['chrom', 'start', 'end', 'n_samples', 'n_classes', 'snames',
                 'classes', 'direction', 'mean_delta', 'min_p_min']]
    cons = cons.reset_index(drop=True)
    for c in ('mean_delta', 'min_p_min'):
        cons[c] = cons[c].astype(float)
    if not has_dir:
        cons = cons.drop(columns=['direction'])
    cons = cons.sort_values(['chrom', 'start'], kind='stable').reset_index(drop=True)
    if output is not None:
        output = os.path.abspath(os.path.expanduser(output))
        if output.endswith(('.parquet', '.pq')):
            cons.to_parquet(output, index=False)
        else:
            cons.to_csv(output, sep='\t', index=False)
        logger.info(f"consensus_dmr: {len(cons)} consensus regions "
                    f"written to {output}")
    return cons


def _load_array_chunk(specs, dim, beta_col, n_probes):
    """Load a (n_samples, n_probes) float32 β matrix for one chunk.

    ``specs`` are ``(path, suffix)`` cell specs (see
    :func:`_expand_cell_specs`): a per-sample ``.cz`` gives ``suffix=()``;
    a sample inside a ``catcz``'d file gives ``suffix=(cell_id,)`` so the
    lookup key becomes ``dim + (cell_id,)``. Each sample must be aligned to
    the reference (same number of rows per chunk). Missing chunks / values
    become NaN.
    """
    M = np.full((len(specs), n_probes), np.nan, dtype=np.float32)
    for i, (p, suffix) in enumerate(specs):
        r = _get_cached_reader(p)
        key = dim + suffix
        if key not in r.chunk_key2offset:
            continue
        arr = r.chunk2numpy(key)
        if arr.shape[0] != n_probes:
            raise ValueError(
                f"{p}: chunk {key} has {arr.shape[0]} rows but reference "
                f"chunk has {n_probes}; per-sample .cz must be aligned to "
                f"the reference (build with allc2cz / a custom array writer "
                f"using the same reference)."
            )
        M[i, :] = arr[beta_col].astype(np.float32, copy=False)
        r.release_chunk(key)
    return M


def _welch_t_two_sample(A, B, eps=1e-6, on_m=True):
    """Per-column Welch's t-test on two (n_samples, n_probes) matrices.

    If ``on_m`` is True, \u03b2 values are first transformed to M-values
    (``log2(\u03b2/(1-\u03b2))``), which stabilises the variance near 0/1.
    Returns ``(p, n_a_used, n_b_used, delta_beta)``.
    """
    if on_m:
        Ac = np.clip(A, eps, 1.0 - eps)
        Bc = np.clip(B, eps, 1.0 - eps)
        Am = np.log2(Ac / (1.0 - Ac))
        Bm = np.log2(Bc / (1.0 - Bc))
    else:
        Am, Bm = A, B
    a_n = (~np.isnan(Am)).sum(axis=0).astype(np.float64)
    b_n = (~np.isnan(Bm)).sum(axis=0).astype(np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        a_mean = np.nanmean(Am, axis=0)
        b_mean = np.nanmean(Bm, axis=0)
        a_var = np.nanvar(Am, axis=0, ddof=1)
        b_var = np.nanvar(Bm, axis=0, ddof=1)
        se2 = a_var / a_n + b_var / b_n
        se = np.sqrt(se2)
        t = (a_mean - b_mean) / se
        num = se2 ** 2
        den = (a_var / a_n) ** 2 / np.maximum(a_n - 1, 1) \
            + (b_var / b_n) ** 2 / np.maximum(b_n - 1, 1)
        df = num / den
    from scipy.stats import t as t_dist
    p = 2.0 * t_dist.sf(np.abs(t), df)
    p = np.where(np.isfinite(p), p, 1.0)
    # delta on the original \u03b2 scale (more interpretable for users)
    delta = np.nanmean(A, axis=0) - np.nanmean(B, axis=0)
    return p, a_n, b_n, delta


def _mannwhitney_two_sample(A, B):
    """Per-column Mann-Whitney U on \u03b2 values; vectorised via scipy.

    Slower than ``_welch_t_two_sample`` but non-parametric. Returns
    ``(p, n_a_used, n_b_used, delta_beta)``.
    """
    from scipy.stats import mannwhitneyu
    n_probes = A.shape[1]
    p = np.ones(n_probes, dtype=np.float64)
    for j in range(n_probes):
        a = A[:, j]; a = a[~np.isnan(a)]
        b = B[:, j]; b = b[~np.isnan(b)]
        if a.size < 2 or b.size < 2:
            continue
        try:
            p[j] = mannwhitneyu(a, b, alternative='two-sided').pvalue
        except ValueError:
            p[j] = 1.0
    a_n = (~np.isnan(A)).sum(axis=0)
    b_n = (~np.isnan(B)).sum(axis=0)
    delta = np.nanmean(A, axis=0) - np.nanmean(B, axis=0)
    return p, a_n, b_n, delta


def call_dmr_array(group_a, group_b, reference, output,
                   beta_col='beta',
                   index=None,
                   test='t',
                   group_names=('A', 'B'),
                   sidak_p_cutoff=0.05,
                   delta_beta_cutoff=0.05,
                   min_samples_per_group=2,
                   max_dist=1000,
                   acf_dist=None,
                   keep_temp=False,
                   chroms=None,
                   probe_pvalues_output=None,
                   jobs=1):
    """Call DMRs on **methylation array** ``.cz`` files (450K / EPIC / MSA).

    Pipeline:

    1. For every probe in the reference, gather \u03b2 values from each
       per-sample ``.cz`` in ``group_a`` / ``group_b``.
    2. Per-probe two-sample test (default: Welch's t-test on M-values
       ``log2(\u03b2/(1-\u03b2))``; alternative: Mann-Whitney U on \u03b2)
       \u2192 a p-value and \u0394\u03b2 = mean(A) - mean(B).
    3. Stouffer-Liptak ACF + \u0160id\u00e1k spatial merge via comb-p
       (``cpv.pipeline``), one BED per chromosome.
    4. Filter regions by ``sidak_p_cutoff`` and ``|\u0394\u03b2|`` cutoff.

    This replaces the previous ``combp`` function (which consumed a
    pre-computed Fisher matrix). For BS-seq / single-cell BS-seq DMRs
    use :func:`call_dmr` (CG) or :func:`call_dmr_ch` (CH); the
    permutation RMS test is more appropriate when the data are mc/cov
    integer counts instead of continuous \u03b2-values.

    Parameters
    ----------
    group_a, group_b : str | list of str
        Per-sample array .cz paths (comma-separated string, list, or a
        text file with one path per line), as written by
        :func:`cytozip.array.array2cz`. Each .cz must be aligned to
        ``reference`` (same chunks, same ordering).
    reference : str
        Reference .cz holding probe coordinates (the
        ``array2cz(output_reference=...)`` file). Must contain a ``pos``
        column. Per-sample .cz files inherit this primary-id ordering.
    output : str
        Output DMR TSV path.
    beta_col : str
        Name of the \u03b2-value column in each per-sample .cz (default
        ``'beta'``). Values must be in [0, 1] (NaN allowed for
        unmeasured probes).
    index : str or None
        Optional context / probe-subset index .cz to restrict probes
        considered (e.g. an EPIC manifest filter, or only probes
        passing detection p threshold). Currently unused; kept for API
        symmetry with :func:`call_dmr`.
    test : {'t', 'mw'}
        Per-probe test. ``'t'`` (default) = Welch t-test on M-values;
        ``'mw'`` = Mann-Whitney U on \u03b2 (slower, non-parametric).
    group_names : (str, str)
        Labels stored in the log line; not in the output table.
    sidak_p_cutoff : float
        Region-level \u0160id\u00e1k-corrected p cutoff (default 0.05).
    delta_beta_cutoff : float
        Minimum ``|mean \u0394\u03b2|`` over the region (default 0.05,
        i.e. 5 %).
    min_samples_per_group : int
        Skip probes with fewer than this many non-NaN measurements per
        group (default 2). Welch / MW are degenerate below this.
    max_dist : int
        ``--dist`` for comb-p: maximum gap (bp) between adjacent
        significant probes within a region. Array probes are sparse, so
        this defaults to 1000 (vs. 250 for BS-seq).
    acf_dist : int or None
        Distance used for autocorrelation estimation. Defaults to
        ``round(max_dist / 3, -1)`` (matching the comb-p convention).
    keep_temp : bool
        Keep the per-chrom BED + cpv tmp directories under
        ``<output>.tmp/``.
    chroms : list of str, str, or None
        Restrict to these chromosomes (default: every chunk in
        ``reference``). Accepts a list of names, a comma-separated string
        (``'chr1,chr2'``), or a path to a chrom-size / ``.fai`` file (or
        any text file whose first column is the chromosome).
    probe_pvalues_output : str or None
        If given, also dump the per-probe ``(chrom, pos, p, delta_beta)``
        TSV here \u2014 useful for QQ plots, custom thresholds, or
        external DMR callers (DMRcate / bumphunter).
    jobs : int
        Parallel processes used for the per-chrom comb-p step.

    Returns
    -------
    str
        Path to the output DMR TSV with columns
        ``chrom, start, end, n_probes, sidak_p, mean_delta_beta, direction``.

    Examples
    --------
    ::

        # CLI
        czip call_dmr_array \\
            -a "ctrl_*.cz" -b "case_*.cz" \\
            -r epic_manifest.cz \\
            -O DMR_array.tsv \\
            --max_dist 1000 --jobs 16

        # Python
        import cytozip as czip
        czip.call_dmr_array(
            group_a=sorted(glob.glob('ctrl/*.cz')),
            group_b=sorted(glob.glob('case/*.cz')),
            reference='epic_manifest.cz',
            output='DMR_array.tsv',
            test='t', max_dist=1000, jobs=16,
        )
    """
    try:
        from cpv.pipeline import pipeline as cpv_pipeline
    except ImportError as e:
        raise ImportError(
            "cpv (combined-pvalues) is required for call_dmr_array. "
            "Install via: pip install "
            "git+https://github.com/DingWB/combined-pvalues"
        ) from e

    if test not in ('t', 'mw'):
        raise ValueError(f"test must be 't' or 'mw', got {test!r}")

    a_paths = _resolve_paths(group_a)
    b_paths = _resolve_paths(group_b)
    # Expand any catcz'd multi-cell inputs into per-sample specs so a single
    # catted file behaves like the equivalent set of per-sample files.
    a_specs = _expand_cell_specs(a_paths)
    b_specs = _expand_cell_specs(b_paths)
    if len(a_specs) < min_samples_per_group or len(b_specs) < min_samples_per_group:
        raise ValueError(
            f"Need at least {min_samples_per_group} sample(s) per group; "
            f"got A={len(a_specs)}, B={len(b_specs)}"
        )
    ref_path = os.path.abspath(os.path.expanduser(reference))
    output = os.path.abspath(os.path.expanduser(output))
    tmpdir = output + '.tmp'
    bed_dir = os.path.join(tmpdir, 'bed')
    cpv_dir = os.path.join(tmpdir, 'cpv')
    os.makedirs(bed_dir, exist_ok=True)
    os.makedirs(cpv_dir, exist_ok=True)

    # ---- 1. Discover chunk layout from the reference -----------------
    ref_reader = Reader(ref_path, mmap_advise="random")
    if 'pos' not in ref_reader.header['columns']:
        ref_reader.close()
        raise ValueError(
            f"reference {ref_path} must have a 'pos' column "
            f"(got {ref_reader.header['columns']})"
        )
    chunk_keys = list(ref_reader.chunk_key2offset)
    if chroms is not None:
        wanted = _parse_chrom_whitelist(chroms)
        chunk_keys = [k for k in chunk_keys if k[0] in wanted]
    if not chunk_keys:
        ref_reader.close()
        raise ValueError("No matching chunks found in reference for "
                         f"chroms={chroms}")
    logger.info(
        f"call_dmr_array[{test}]: A={len(a_specs)} samples, "
        f"B={len(b_specs)} samples ({group_names[0]} vs {group_names[1]}), "
        f"{len(chunk_keys)} chunks"
    )

    # ---- 2. Per-probe test, write BED4 (chrom, start, end, p) --------
    test_func = _welch_t_two_sample if test == 't' else _mannwhitney_two_sample
    pp_chrom, pp_pos, pp_p, pp_delta = [], [], [], []
    for dim in chunk_keys:
        chrom = dim[0]
        ref_arr = ref_reader.chunk2numpy(dim)
        if ref_arr.shape[0] == 0:
            continue
        n_probes = int(ref_arr.shape[0])
        pos = ref_arr['pos'].astype(np.int64)
        A = _load_array_chunk(a_specs, dim, beta_col, n_probes)
        B = _load_array_chunk(b_specs, dim, beta_col, n_probes)
        p, a_n, b_n, delta = test_func(A, B)
        keep = (a_n >= min_samples_per_group) & (b_n >= min_samples_per_group) \
             & np.isfinite(p) & np.isfinite(delta)
        if not keep.any():
            ref_reader.release_chunk(dim)
            continue
        pos_k = pos[keep]
        p_k = p[keep]
        d_k = delta[keep]
        # Write chrom-level BED4 for cpv (chrom\tstart\tend\tp)
        bed_path = os.path.join(bed_dir, f"{chrom}.bed")
        df = pd.DataFrame({
            'chrom': chrom,
            'start': pos_k - 1,  # 0-based half-open
            'end': pos_k,
            'p': p_k,
        })
        df.to_csv(bed_path, sep='\t', index=False, header=False)
        pp_chrom.append(np.full(pos_k.size, chrom, dtype=object))
        pp_pos.append(pos_k); pp_p.append(p_k); pp_delta.append(d_k)
        ref_reader.release_chunk(dim)
    ref_reader.close()
    _close_cached_readers()

    if not pp_chrom:
        logger.warning("call_dmr_array: no probes passed min-samples filter; "
                       "writing empty output.")
        pd.DataFrame(columns=['chrom', 'start', 'end', 'n_probes',
                              'sidak_p', 'mean_delta_beta',
                              'direction']).to_csv(output, sep='\t',
                                                   index=False)
        if not keep_temp:
            shutil.rmtree(tmpdir, ignore_errors=True)
        return output

    pp = pd.DataFrame({
        'chrom': np.concatenate(pp_chrom),
        'pos':   np.concatenate(pp_pos),
        'p':     np.concatenate(pp_p),
        'delta_beta': np.concatenate(pp_delta),
    })
    if probe_pvalues_output is not None:
        pp_out = os.path.abspath(os.path.expanduser(probe_pvalues_output))
        pp.to_csv(pp_out, sep='\t', index=False)
        logger.info(f"  per-probe table \u2192 {pp_out}")

    # ---- 3. Run comb-p per chrom -------------------------------------
    if acf_dist is None:
        acf_dist = max(10, int(round(max_dist / 3, -1)))
    chroms_done = sorted({d[0] for d in chunk_keys})
    pool = multiprocessing.Pool(max(1, int(jobs)))
    tasks = []
    for chrom in chroms_done:
        bed_file = os.path.join(bed_dir, f"{chrom}.bed")
        if not os.path.exists(bed_file):
            continue
        prefix = os.path.join(cpv_dir, chrom)
        out_bed = prefix + ".regions-p.bed.gz"
        if os.path.exists(out_bed):
            continue
        tasks.append(pool.apply_async(
            cpv_pipeline,
            (4, None, int(max_dist), int(acf_dist), prefix,
             0.05, 0.05, "refGene", [bed_file], True, 1, None, False,
             None, True)
        ))
    for t in tasks:
        t.get()
    pool.close(); pool.join()

    # ---- 4. Aggregate region table, attach \u0394\u03b2 / direction --
    region_rows = []
    for chrom in chroms_done:
        rp = os.path.join(cpv_dir, f"{chrom}.regions-p.bed.gz")
        if not os.path.exists(rp):
            continue
        try:
            df = pd.read_csv(rp, sep='\t')
        except (pd.errors.EmptyDataError, FileNotFoundError):
            continue
        if df.shape[0] == 0:
            continue
        # comb-p output columns (typical): chrom start end min_p n_probes z_p z_sidak_p
        df = df.loc[df['z_sidak_p'] <= float(sidak_p_cutoff)].copy()
        if df.shape[0] == 0:
            continue
        # Attach mean \u0394\u03b2 by averaging probe-level \u0394\u03b2 in [start,end]
        sub = pp.loc[pp['chrom'] == chrom, ['pos', 'delta_beta']]
        sub_pos = sub['pos'].to_numpy()
        sub_d = sub['delta_beta'].to_numpy()
        starts = df['start'].to_numpy()
        ends = df['end'].to_numpy()
        order = np.argsort(sub_pos)
        sp = sub_pos[order]; sd = sub_d[order]
        l = np.searchsorted(sp, starts + 1, side='left')
        r = np.searchsorted(sp, ends, side='right')
        means = np.array([sd[l[i]:r[i]].mean() if r[i] > l[i] else np.nan
                          for i in range(len(starts))], dtype=np.float64)
        df['mean_delta_beta'] = means
        df['direction'] = np.where(df['mean_delta_beta'] < 0, 'hypo', 'hyper')
        df['sidak_p'] = df['z_sidak_p']
        cols_keep = ['chrom', 'start', 'end', 'n_probes',
                     'sidak_p', 'mean_delta_beta', 'direction']
        # cpv may name n_probes differently; normalise:
        if 'n_probes' not in df.columns:
            for cand in ('n_sig', 'n_sig_probes', 'n'):
                if cand in df.columns:
                    df['n_probes'] = df[cand]; break
            else:
                df['n_probes'] = -1
        region_rows.append(df[cols_keep])

    if region_rows:
        regions = pd.concat(region_rows, ignore_index=True)
        if delta_beta_cutoff is not None and delta_beta_cutoff > 0:
            regions = regions.loc[
                regions['mean_delta_beta'].abs() >= float(delta_beta_cutoff)
            ]
    else:
        regions = pd.DataFrame(columns=['chrom', 'start', 'end',
                                        'n_probes', 'sidak_p',
                                        'mean_delta_beta', 'direction'])

    regions.to_csv(output, sep='\t', index=False)
    logger.info(
        f"call_dmr_array: {pp.shape[0]:,} probes \u2192 "
        f"{regions.shape[0]:,} DMRs (sidak_p\u2264{sidak_p_cutoff}, "
        f"|\u0394\u03b2|\u2265{delta_beta_cutoff}) written to {output}"
    )
    if not keep_temp:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return output


def annot_dmr(input="merged_dmr.txt", matrix="merged_dmr.cell_class.beta.txt",
              output='dmr.annotated.txt', delta_cutoff=None):
    """
    Annotate DMR result from cpv.

    Parameters
    ----------
    input : path
        Merged DMR file (e.g. produced by ``call_dmr`` / ``call_dmr_array``).
    matrix : path
        result of agg_beta using dmr and output of merge_cz (fraction) as input.
    output : path
        annotated dmr, containing hypomethylated sname, delta
    delta_cutoff : float, optional
        If given, only keep rows whose ``delta_beta`` (= max-min
        beta across cell classes) is at least this value.
    Returns
    -------

    """
    data = pd.read_csv(os.path.expanduser(matrix), sep='\t', index_col=[0, 1, 2])
    df_rows = data.index.to_frame()
    cols = data.columns.tolist()
    values_arr = data.values
    df_rows['Hypo'] = [cols[i] for i in np.argmin(values_arr, axis=1)]
    df_rows['Hyper'] = [cols[i] for i in np.argmax(values_arr, axis=1)]
    df_rows['Max'] = np.max(values_arr, axis=1)
    df_rows['Min'] = np.min(values_arr, axis=1)
    df_rows['delta_beta'] = df_rows.Max - df_rows.Min
    df_dmr = pd.read_csv(os.path.expanduser(input), sep='\t')
    cols = df_dmr.columns.tolist()
    n_cpg = df_dmr.iloc[:, :4].drop_duplicates().set_index(cols[:3])[cols[3]].to_dict()
    dmr_sample_dict = df_dmr.loc[:, cols[:3] + ['sname']].drop_duplicates().groupby(
        cols[:3]).sname.agg(lambda x: x.tolist())
    df_rows['n_dms'] = df_rows.index.to_series().map(n_cpg)
    df_rows['sname'] = df_rows.index.to_series().map(dmr_sample_dict)
    df_rows['sname'] = df_rows['sname'].apply(lambda x: ','.join(x))
    if not delta_cutoff is None:
        df_rows = df_rows.loc[df_rows.delta_beta >= delta_cutoff]
    df_rows.to_csv(os.path.expanduser(output),
                   sep='\t', index=False)


if __name__ == "__main__":
    from cytozip import main
    main()
