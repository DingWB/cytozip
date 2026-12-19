#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
peaks.py — ATAC-style peak calling from methylation .cz files via MACS3.

CpG hypomethylation marks open chromatin / regulatory elements, so the
per-site unmethylated count ``umc = cov - mc`` is used as an ATAC-like read
signal and fed to MACS3. Two routes are provided:

  - :func:`call_peaks`: expand each site into ``umc`` pseudo-reads and run
    ``macs3 callpeak`` (optionally with a coverage-based control track).
  - :func:`call_peaks_bdg`: build piecewise-constant pileup bedGraphs (memory
    ``O(n_sites)``) and drive MACS3's bedGraph back-end
    (``bdgopt`` -> ``bdgcmp`` -> ``bdgpeakcall``); the coverage pileup is used
    as the control lambda so peaks reflect local unmethylation enrichment.
  - :func:`to_bedgraph`: dump a per-site methylation signal as a bedGraph.

Both peak callers run on a single-track (pseudobulk) ``.cz``; merge same-type
single cells with ``merge_cz`` first. These are methylation-specific downstream
analyses (MACS3 integration) and therefore live outside the generic
:mod:`cytozip.cz` format layer.

@author: DingWB
"""
import os
from loguru import logger
from .cz import Reader, _make_np_dtype, _mc_cov_columns, np, pd
from ._mem import WORKER_BASE_BYTES, cap_workers


# Per-worker peak of the per-chromosome workers: data + reference records
# (~14 B/site), the int64 pos / int32 mc / cov / sig arrays (~20 B/site) and
# the pileup / score float64 temporaries (~5 x 8 B/site) of the largest chunk.
_PEAKS_BYTES_PER_SITE = 80


def _cap_chrom_workers(jobs, cz_path, max_mem, what):
    """Clamp ``jobs`` so ``jobs`` per-chromosome workers (each holding the
    largest chunk's arrays) fit the memory budget."""
    n = int(jobs or 1)
    if n <= 1:
        return n
    r = Reader(cz_path, mmap_advise="random")
    try:
        max_rows = max((info['data_len'] // r._unit_size
                        for info in r._raw_chunk_index.values()), default=1)
    finally:
        r.close()
    return cap_workers(n, WORKER_BASE_BYTES + _PEAKS_BYTES_PER_SITE * max_rows,
                       max_mem=max_mem, what=what)


# ==========================================================================
# Peak calling from methylation data
# ==========================================================================
def _write_pseudo_reads(fh, chrom, pos, sig, half):
    """Expand per-site counts into pseudo-read BED intervals and write them.

    Each site at ``pos`` with count ``sig`` emits ``sig`` intervals of length
    ``2*half`` centred on the site. Returns the number of reads written.
    """
    sig = np.asarray(sig)
    keep = sig > 0
    pos = np.asarray(pos)[keep]
    sig = sig[keep]
    if pos.size == 0:
        return 0
    # All ``sig`` copies of a site are the same line, so format each site
    # once and repeat the string (no np.repeat expansion / DataFrame /
    # to_csv). Written in bounded segments to cap peak memory. Output is
    # byte-identical to the previous DataFrame.to_csv route.
    starts = np.maximum(0, pos - half)
    ends = pos + half
    pre = f"{chrom}\t"
    seg = 200_000
    for i in range(0, pos.size, seg):
        fh.write(''.join([
            f"{pre}{s}\t{e}\n" * k for s, e, k in zip(
                starts[i:i + seg].tolist(), ends[i:i + seg].tolist(),
                sig[i:i + seg].tolist())]))
    return int(sig.sum())


def _load_chrom_sites(reader, ref_reader, index_reader, dim, mc_col, cov_col,
                      min_cov, dtype=np.int32):
    """``(pos, mc, cov)`` of chromosome chunk ``dim`` with ``cov >= min_cov``
    (``pos`` int64 from the reference, counts cast to ``dtype``), restricted
    to the context index when one is given. ``None`` when the chunk is
    absent / empty in the data or the reference."""
    if dim not in ref_reader.chunk_key2offset:
        return None
    raw = reader.fetch_chunk_bytes(dim)
    if not raw:
        return None
    data_arr = np.frombuffer(raw, dtype=_make_np_dtype(
        reader.header['formats'], reader.header['columns']))
    ref_raw = ref_reader.fetch_chunk_bytes(dim)
    if not ref_raw:
        return None
    ref_arr = np.frombuffer(ref_raw, dtype=_make_np_dtype(
        ref_reader.header['formats'], ref_reader.header['columns']))
    if index_reader is not None and dim in index_reader.chunk_key2offset:
        rows = index_reader.get_index_rows(dim, n_rows=data_arr.shape[0])
        data_arr = data_arr[rows]
        ref_arr = ref_arr[rows]
    pos = ref_arr['pos'].astype(np.int64)
    mc = data_arr[mc_col].astype(dtype)
    cov = data_arr[cov_col].astype(dtype)
    mask = cov >= min_cov
    return pos[mask], mc[mask], cov[mask]


def _concat_files(paths, dest):
    """Concatenate ``paths`` into ``dest`` in order, deleting each piece."""
    import shutil
    with open(dest, 'wb') as out:
        for p in paths:
            if p and os.path.exists(p):
                with open(p, 'rb') as fh:
                    shutil.copyfileobj(fh, out)
                os.remove(p)
    return dest


def _pseudo_reads_chrom_worker(dim, cz_path, ref_path, index_path,
                               mc_col, cov_col, min_cov, half, control,
                               output, name):
    """Worker: write one chromosome's pseudo-read BED piece(s).

    Opens its own readers (process-safe), materialises the treat (and optional
    control) pseudo-reads for ``dim`` into per-chromosome temp BEDs, and
    returns ``(chrom, bed_path, n_reads, ctrl_path, n_ctrl)`` with ``*_path``
    set to ``None`` when empty. Used by :func:`call_peaks` when ``jobs > 1``.
    """
    # Per-chrom worker reads one chrom's full data+ref chunk -> sequential;
    # the context index is a small ID lookup -> random.
    reader = Reader(cz_path, mmap_advise="sequential")
    ref_reader = Reader(ref_path, mmap_advise="sequential")
    index_reader = Reader(index_path, mmap_advise="random") if index_path else None
    try:
        chrom = dim[0]
        loaded = _load_chrom_sites(reader, ref_reader, index_reader, dim,
                                   mc_col, cov_col, min_cov)
        if loaded is None:
            return chrom, None, 0, None, 0
        pos, mc, cov = loaded
        sig = cov - mc  # unmethylated count = ATAC-like signal
        bed_path = os.path.join(output, f'{name}.{chrom}.pseudo.bed')
        with open(bed_path, 'w') as fh:
            n = _write_pseudo_reads(fh, chrom, pos, sig, half)
        if n == 0:
            os.remove(bed_path)
            bed_path = None
        ctrl_path = None
        nc = 0
        if control is not None:
            csig = cov.copy() if control == 'cov' else mc.copy()
            ctrl_path = os.path.join(output, f'{name}.{chrom}.control.bed')
            with open(ctrl_path, 'w') as cfh:
                nc = _write_pseudo_reads(cfh, chrom, pos, csig, half)
            if nc == 0:
                os.remove(ctrl_path)
                ctrl_path = None
        return chrom, bed_path, n, ctrl_path, nc
    finally:
        reader.close()
        ref_reader.close()
        if index_reader:
            index_reader.close()


def _gen_pseudo_reads(reader, ref_reader, index_reader, cz_path, ref_path,
                      index, mc_col, cov_col, min_cov,
                      half, control, bed_path, ctrl_bed_path, output, name,
                      jobs, max_mem=None):
    """Materialise pseudo-reads into ``bed_path`` (+ optional control BED).

    Serial (``jobs<=1``) walks chromosomes on the already-open readers;
    parallel (``jobs>1``) closes them and fans per-chromosome generation out to
    a process pool, then concatenates the per-chrom BED pieces. All readers are
    closed before returning. Returns ``(total_reads, total_ctrl)``.
    """
    dims = list(reader.chunk_key2offset)
    if jobs and jobs > 1:
        jobs = _cap_chrom_workers(jobs, cz_path, max_mem, "pseudo-read worker")
    if jobs and jobs > 1:
        idx_path = (os.path.abspath(os.path.expanduser(index))
                    if index else None)
        reader.close()
        ref_reader.close()
        if index_reader:
            index_reader.close()
        from concurrent.futures import ProcessPoolExecutor, as_completed
        wargs = dict(cz_path=cz_path, ref_path=ref_path, index_path=idx_path,
                     mc_col=mc_col, cov_col=cov_col, min_cov=min_cov,
                     half=half, control=control, output=output, name=name)
        results = {}
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            futs = {ex.submit(_pseudo_reads_chrom_worker, dim, **wargs): dim
                    for dim in dims}
            for fut in as_completed(futs):
                res = fut.result()
                results[res[0]] = res
        total_reads = total_ctrl = 0
        bed_pieces, ctrl_pieces = [], []
        for dim in dims:
            res = results.get(dim[0])
            if not res:
                continue
            _, bp, n, cp, nc = res
            total_reads += n
            total_ctrl += nc
            if bp:
                bed_pieces.append(bp)
            if cp:
                ctrl_pieces.append(cp)
        _concat_files(bed_pieces, bed_path)
        if ctrl_bed_path is not None:
            _concat_files(ctrl_pieces, ctrl_bed_path)
    else:
        total_reads = total_ctrl = 0
        ctrl_fh = open(ctrl_bed_path, 'w') if ctrl_bed_path else None
        try:
            with open(bed_path, 'w') as fh:
                for dim in dims:
                    chrom = dim[0]
                    loaded = _load_chrom_sites(reader, ref_reader, index_reader,
                                               dim, mc_col, cov_col, min_cov)
                    if loaded is None:
                        continue
                    pos, mc, cov = loaded
                    sig = cov - mc  # unmethylated count = ATAC-like signal
                    total_reads += _write_pseudo_reads(fh, chrom, pos, sig, half)
                    if ctrl_fh is not None:
                        csig = cov.copy() if control == 'cov' else mc.copy()
                        total_ctrl += _write_pseudo_reads(
                            ctrl_fh, chrom, pos, csig, half)
                    logger.debug(f"  {chrom}: {len(pos)} sites")
                    reader.release_chunk(dim)
                    ref_reader.release_chunk(dim)
        finally:
            if ctrl_fh is not None:
                ctrl_fh.close()
        reader.close()
        ref_reader.close()
        if index_reader:
            index_reader.close()
    logger.info(f"Total pseudo-reads: {total_reads}"
                + (f"; control reads: {total_ctrl}" if control else ""))
    return total_reads, total_ctrl


def call_peaks(input=None, reference=None, output=None, name='peaks',
               control=None, index=None, genome_size='mm',
               fragment_size=300, qvalue=0.05, broad=False,
               min_cov=1, keep_bed=False, macs3_args='',
               mc_col=None, cov_col=None, jobs=1, max_mem=None):
    """Call peaks from a methylation .cz file using MACS3 (pseudo-read route).

    Peak calling on a .cz always treats the **unmethylated count**
    ``umc = cov - mc`` at each cytosine as the ATAC-like read signal: CpG
    hypomethylation marks open chromatin / regulatory elements, so only
    unmethylation (not ``mc``) is a meaningful peak signal here.

    Mechanism (differs from :func:`call_peaks_bdg`): this function
    **materialises pseudo-reads**. For each site with ``umc = u`` it writes
    ``u`` BED intervals of length ``fragment_size`` centred on the site, then
    runs ``macs3 callpeak --nomodel`` on that BED exactly like an ATAC-seq
    experiment. MACS3's full model (local lambda, fragment pileup, q-value
    FDR) is therefore used unchanged. The cost is that the BED holds
    ``sum(umc)`` reads, so runtime and disk grow with sequencing depth and
    it can explode on deep pseudobulks — use :func:`call_peaks_bdg` there.

    Useful for identifying regions of low methylation (e.g. open chromatin
    in NOMe-seq, or regulatory elements in WGBS).

    Because ``cov - mc`` is confounded by sequencing depth and cytosine
    density, pass ``control='cov'`` to also emit a coverage-based control
    track (``macs3 -c``): peaks then reflect a genuine **local enrichment of
    unmethylation** (``umc/cov`` above the global rate) rather than merely
    deeply covered / CpG-dense regions. Strongly recommended.

    See Also
    --------
    call_peaks_bdg : memory-efficient equivalent that never materialises
        reads; builds pileup bedGraphs directly and scores them with MACS3's
        bedGraph back-end (``bdgcmp`` Poisson test + ``bdgpeakcall``). Prefer
        it for deep pseudobulks; results are comparable but not identical
        because the scoring model differs (see its docstring).

    Parameters
    ----------
    input : str
        Input .cz file with mc/cov columns.
    reference : str
        Reference .cz file with genomic coordinates (pos, strand, context).
    output : str or None
        Output directory for MACS3 results.  Defaults to
        ``<input_stem>_peaks/``.
    name : str
        Name prefix for MACS3 output files.
    control : str or None
        Control (input) track fed to ``macs3 -c`` to correct for the
        coverage / cytosine-density bias in the ``umc`` signal. ``'cov'`` uses
        total coverage (recommended), ``'mc'`` uses the methylated count,
        ``None`` (default) calls peaks against MACS3's genome background only
        (the original, less specific behaviour).
    index : str or None
        Path to index file for context filtering (e.g., CpG-only index
        from ``index_context``).
    genome_size : str or int
        Genome size for MACS3.  Use ``'hs'`` for human (~2.7e9),
        ``'mm'`` for mouse (~1.87e9), or an integer.
    fragment_size : int
        Length of each pseudo-read (default 300 bp).
    qvalue : float
        MACS3 q-value cutoff (default 0.05).
    broad : bool
        If True, call broad peaks (``--broad``).
    min_cov : int
        Minimum coverage to include a site (default 1).
    keep_bed : bool
        If True, keep the intermediate pseudo-reads BED file.
    macs3_args : str
        Additional arguments passed to ``macs3 callpeak``.
    mc_col : int or str or None
        0-based column index or column name (from the .cz
        ``header['columns']``) for the methylation count.
        Defaults to the first data column (index 0, typically ``'mc'``).
    cov_col : int or str or None
        0-based column index or column name (from the .cz
        ``header['columns']``) for the coverage count.
        Defaults to the last data column (index -1, typically ``'cov'``).
    jobs : int
        Worker processes for pseudo-read generation and ``sort`` (default 1).
        Generation is fanned out one chromosome per process and ``sort`` gets
        ``--parallel jobs``. The ``macs3 callpeak`` step itself is
        single-threaded and is not sped up by this.
    max_mem : str or int, optional
        Memory budget used to cap the worker count (each worker holds the
        largest chromosome's arrays, ~80 B/site; default budget 80% of free
        RAM / cgroup headroom).

    Returns
    -------
    str
        Path to the output directory containing MACS3 results.

    Examples
    --------
    ::

        # CpG-only peak calling
        czip call_peaks -I cell.cz -r mm10.allc.cz -s mm10.CGN.index \\
             -g mm -n cell_unmeth

        # Python API
        import cytozip as czip
        czip.call_peaks(input='cell.cz', reference='mm10.allc.cz',
                        index='mm10.CGN.index', genome_size='mm')

    """
    import subprocess

    jobs = int(jobs) if jobs else 1

    # ---- Step 1: Open the data .cz (mc/cov) and the reference .cz (pos/strand/context) ----
    cz_path = os.path.abspath(os.path.expanduser(input))
    ref_path = os.path.abspath(os.path.expanduser(reference))

    reader = Reader(cz_path)       # per-cell methylation data (mc, cov)
    ref_reader = Reader(ref_path)  # shared genomic coordinates (pos, strand, context)
    # Sequential whole-file walks ahead; tell the kernel to evict
    # already-read pages so the multi-GB ref doesn't pin our RSS.
    reader.advise_sequential()
    ref_reader.advise_sequential()

    # call_peaks produces a single aggregate peak set from one track. A
    # catcz'd multi-cell file is N tracks, not one; pooling sparse single
    # cells into a peak call is not meaningful. Ask the user to build a
    # pseudobulk track first (merge_cz sums cells into a single-dim .cz).
    if len(reader.header['chunk_dims']) > 1:
        reader.close()
        ref_reader.close()
        raise ValueError(
            "call_peaks expects a single-track .cz (chunk_dims=['chrom']); "
            f"got a catcz'd multi-cell file (chunk_dims="
            f"{reader.header['chunk_dims']}). Build a pseudobulk track first "
            "with `merge_cz`, then call peaks on that.")

    if output is None:
        output = os.path.splitext(cz_path)[0] + '_peaks'
    output = os.path.abspath(os.path.expanduser(output))
    os.makedirs(output, exist_ok=True)

    # Optional index for context filtering (e.g., CpG only)
    index_reader = None
    if index is not None:
        index_path = os.path.abspath(os.path.expanduser(index))
        index_reader = Reader(index_path, mmap_advise="random")

    # ---- Step 2: Generate pseudo-reads BED from methylation signal ----
    half = fragment_size // 2
    # Resolve mc/cov column names from user params or header defaults
    mc_col, cov_col = _mc_cov_columns(reader.header['columns'], mc_col, cov_col)

    bed_path = os.path.join(output, f'{name}.pseudo_reads.bed')

    if control is not None and control not in ('cov', 'mc'):
        raise ValueError(
            f"control must be 'cov', 'mc', or None; got {control!r}")
    ctrl_bed_path = (os.path.join(output, f'{name}.control_reads.bed')
                     if control is not None else None)

    sorted_bed = bed_path.replace('.bed', '.sorted.bed')
    sorted_ctrl = (ctrl_bed_path.replace('.bed', '.sorted.bed')
                   if ctrl_bed_path is not None else None)

    # Reuse existing sorted BED(s) instead of regenerating them.
    if os.path.exists(sorted_bed) and (sorted_ctrl is None
                                       or os.path.exists(sorted_ctrl)):
        logger.info(
            f"Sorted BED already exists: {sorted_bed}"
            + (f", {sorted_ctrl}" if sorted_ctrl else "")
            + "; skip pseudo-read generation and sorting.")
        reader.close()
        ref_reader.close()
        if index_reader:
            index_reader.close()
    else:
        _gen_pseudo_reads(
            reader, ref_reader, index_reader, cz_path, ref_path, index,
            mc_col, cov_col, min_cov, half, control,
            bed_path, ctrl_bed_path, output, name, jobs, max_mem=max_mem)

        # ---- Step 3: Sort BED (sort uses jobs threads) ----
        logger.info("Sorting BED file...")
        sort_cmd = ['sort', '-k1,1', '-k2,2n']
        if jobs and jobs > 1:
            sort_cmd += ['--parallel', str(jobs)]
        sort_cmd += [bed_path, '-o', sorted_bed]
        logger.info(f"Running: {' '.join(sort_cmd)}")
        subprocess.run(sort_cmd, check=True)
        if sorted_ctrl is not None:
            sort_ctrl_cmd = ['sort', '-k1,1', '-k2,2n']
            if jobs and jobs > 1:
                sort_ctrl_cmd += ['--parallel', str(jobs)]
            sort_ctrl_cmd += [ctrl_bed_path, '-o', sorted_ctrl]
            logger.info(f"Running: {' '.join(sort_ctrl_cmd)}")
            subprocess.run(sort_ctrl_cmd, check=True)

    cmd = [
        'macs3', 'callpeak',
        '-t', sorted_bed,
        '-f', 'BED',
        '--outdir', output,
        '-n', name,
        '-g', str(genome_size),
        '--nomodel',
        '--extsize', str(fragment_size),
        '-q', str(qvalue),
    ]
    if sorted_ctrl is not None:
        cmd.extend(['-c', sorted_ctrl])
    if broad:
        cmd.append('--broad')
    if macs3_args:
        cmd.extend(macs3_args.split())

    logger.info(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

    if os.path.exists(bed_path):
        os.remove(bed_path)
    if ctrl_bed_path is not None and os.path.exists(ctrl_bed_path):
        os.remove(ctrl_bed_path)
    if not keep_bed:
        if os.path.exists(sorted_bed):
            os.remove(sorted_bed)
        if sorted_ctrl is not None and os.path.exists(sorted_ctrl):
            os.remove(sorted_ctrl)
    else:
        logger.info(f"Pseudo-reads BED kept at: {sorted_bed}")
        if sorted_ctrl is not None:
            logger.info(f"Control pseudo-reads BED kept at: {sorted_ctrl}")

    logger.info(f"Peak results saved to: {output}")
    return output


def to_bedgraph(input=None, reference=None, output=None,
                signal='unmeth', index=None, min_cov=1,
                mc_col=None, cov_col=None):
    """Export methylation signal from a .cz file as a bedGraph.

    For each cytosine site, writes one bedGraph entry with the chosen
    signal value (unmethylated count or methylation count).
    The output can be loaded into a genome browser or used with
    ``macs3 bdgpeakcall`` for simple threshold-based peak calling.

    Parameters
    ----------
    input : str
        Input .cz file with mc/cov columns.
    reference : str
        Reference .cz file with genomic coordinates.
    output : str or None
        Output bedGraph path.  Defaults to ``<input_stem>.bedgraph``.
    signal : str
        ``'unmeth'`` writes (cov - mc); ``'meth'`` writes mc;
        ``'frac_unmeth'`` writes (cov - mc) / cov.
    index : str or None
        Path to index file for context filtering.
    min_cov : int
        Minimum coverage to include a site.
    mc_col : int or str or None
        0-based column index or column name (from the .cz
        ``header['columns']``) for the methylation count.
        Defaults to the first data column (index 0, typically ``'mc'``).
    cov_col : int or str or None
        0-based column index or column name (from the .cz
        ``header['columns']``) for the coverage count.
        Defaults to the last data column (index -1, typically ``'cov'``).

    Returns
    -------
    str
        Path to the output bedGraph file.
    """
    cz_path = os.path.abspath(os.path.expanduser(input))
    ref_path = os.path.abspath(os.path.expanduser(reference))

    reader = Reader(cz_path)
    ref_reader = Reader(ref_path)
    # Sequential whole-file walk; release pages as we go.
    reader.advise_sequential()
    ref_reader.advise_sequential()

    # to_bedgraph emits a single track (unique sorted positions). A catcz'd
    # multi-cell file holds many cells per chromosome, so pooling them would
    # produce duplicated positions. Build a pseudobulk track first.
    if len(reader.header['chunk_dims']) > 1:
        reader.close()
        ref_reader.close()
        raise ValueError(
            "to_bedgraph expects a single-track .cz (chunk_dims=['chrom']); "
            f"got a catcz'd multi-cell file (chunk_dims="
            f"{reader.header['chunk_dims']}). Build a pseudobulk track first "
            "with `merge_cz`, then export the bedGraph.")

    if output is None:
        output = os.path.splitext(cz_path)[0] + '.bedgraph'
    output = os.path.abspath(os.path.expanduser(output))

    index_reader = None
    if index is not None:
        index_path = os.path.abspath(os.path.expanduser(index))
        index_reader = Reader(index_path, mmap_advise="random")

    mc_col, cov_col = _mc_cov_columns(reader.header['columns'], mc_col, cov_col)

    with open(output, 'w') as fh:
        for dim in reader.chunk_key2offset:
            chrom = dim[0]
            loaded = _load_chrom_sites(reader, ref_reader, index_reader, dim,
                                       mc_col, cov_col, min_cov, dtype=np.float64)
            if loaded is None:
                continue
            pos, mc, cov = loaded

            if signal == 'unmeth':
                values = cov - mc
            elif signal == 'meth':
                values = mc
            elif signal == 'frac_unmeth':
                values = (cov - mc) / cov
            else:
                raise ValueError(f"Unknown signal type: {signal!r}")

            keep = values > 0
            pos = pos[keep]
            values = values[keep]

            if len(pos) == 0:
                continue

            df = pd.DataFrame({
                'chrom': chrom,
                'start': pos - 1,  # bedGraph is 0-based
                'end': pos,
                'value': values,
            })
            df.to_csv(fh, sep='\t', header=False, index=False)

            # Release this chunk's pages on both readers.
            reader.release_chunk(dim)
            ref_reader.release_chunk(dim)

    reader.close()
    ref_reader.close()
    if index_reader:
        index_reader.close()

    logger.info(f"bedGraph written to: {output}")
    return output


def _joint_pileup(pos, sig, csig, half):
    """Unified piecewise-constant pileup of treatment and control signals.

    Each site at ``pos`` spreads its ``sig`` (treatment) and ``csig`` (control)
    counts over ``[pos-half, pos+half)``; overlapping contributions are summed
    with difference arrays over a single shared breakpoint set, so treatment
    and control are returned already aligned on the *same* segmentation (memory
    ``O(n_sites)``). Returns ``(seg_start, seg_end, sig_val, cov_val)`` or
    ``None`` when empty.
    """
    pos = np.asarray(pos, dtype=np.int64)
    sig = np.asarray(sig, dtype=np.float64)
    csig = np.asarray(csig, dtype=np.float64)
    if pos.size == 0:
        return None
    starts = np.maximum(0, pos - half)
    ends = pos + half
    pts = np.concatenate([starts, ends])
    d_sig = np.concatenate([sig, -sig])
    d_cov = np.concatenate([csig, -csig])
    order = np.argsort(pts, kind='mergesort')
    pts = pts[order]
    d_sig = d_sig[order]
    d_cov = d_cov[order]
    uniq, inv = np.unique(pts, return_inverse=True)
    a_sig = np.zeros(uniq.size, dtype=np.float64)
    a_cov = np.zeros(uniq.size, dtype=np.float64)
    np.add.at(a_sig, inv, d_sig)
    np.add.at(a_cov, inv, d_cov)
    cum_sig = np.cumsum(a_sig)[:-1]
    cum_cov = np.cumsum(a_cov)[:-1]
    return uniq[:-1], uniq[1:], cum_sig, cum_cov


def _log10_poisson_sf(k, lam, max_terms=2000, rtol=1e-12):
    """``-log10 P(X >= k)`` for ``X ~ Poisson(lam)``, without float64 underflow.

    ``scipy.stats.poisson.logsf`` evaluates ``log(gammainc(k, lam))`` and
    returns ``-inf`` once the tail probability drops below ~1e-308 (i.e.
    ``-log10 p`` > ~308). On deep pseudobulks a large fraction of segments
    sits in that regime, so every such peak used to collapse onto one capped
    value and became unrankable. For those elements the tail is instead
    summed in log space, the way MACS3 does it::

        P(X >= k) = pmf(k) * (1 + lam/(k+1) + lam^2/((k+1)(k+2)) + ...)

    The series is only needed when ``k >> lam`` (that is the only way to
    underflow), where its ratios shrink quickly; any remainder after
    ``max_terms`` is closed with a geometric tail.
    """
    from scipy.special import gammaln
    from scipy.stats import poisson
    k = np.asarray(k, dtype=np.float64)
    lam = np.asarray(lam, dtype=np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        # P(X >= k) = P(X > k-1) = sf(k-1); k is integer-valued.
        out = -poisson.logsf(k - 1, lam) / np.log(10.0)
    bad = ~np.isfinite(out)
    if not bad.any():
        return out
    kk = k[bad]
    ll = np.maximum(lam[bad], 1e-300)
    logpmf = kk * np.log(ll) - ll - gammaln(kk + 1.0)
    term = np.ones_like(kk)
    total = np.ones_like(kk)
    j = 1.0
    for _ in range(max_terms):
        term = term * ll / (kk + j)
        total += term
        j += 1.0
        if term.max() < rtol:
            break
    r = ll / (kk + j)
    # Geometric closure of whatever is left (ratios keep decreasing, so this
    # slightly over-estimates the remainder, i.e. is conservative).
    total += term * r / np.maximum(1.0 - r, 1e-12)
    out[bad] = -(logpmf + np.log(total)) / np.log(10.0)
    return out


def _log10_binom_sf(k, n, p, max_terms=5000, rtol=1e-12):
    """``-log10 P(X >= k)`` for ``X ~ Binomial(n, p)``, underflow-safe.

    Same strategy as :func:`_log10_poisson_sf`: scipy's ``binom.logsf`` where
    it is finite, otherwise the upper tail is summed in log space starting
    from ``pmf(k)``::

        P(X >= k) = pmf(k) * (1 + r_1 + r_1 r_2 + ...),
        r_j = (n-k-j+1)/(k+j) * p/(1-p)

    which converges fast whenever ``k`` is well above ``n p`` (the only way
    the tail can underflow). ``n`` and ``k`` may be non-integer (coverage-
    capped pileups); the gamma-function pmf handles that.
    """
    from scipy.special import gammaln
    from scipy.stats import binom
    k = np.asarray(k, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    kk = np.minimum(k, n)
    with np.errstate(divide='ignore', invalid='ignore'):
        out = -binom.logsf(np.ceil(kk) - 1, np.round(n), p) / np.log(10.0)
    bad = ~np.isfinite(out) | (k > n)
    out[k > n] = 0.0          # impossible under the model: no evidence
    bad &= k <= n
    if not bad.any():
        return out
    kb, nb, pb = kk[bad], n[bad], p[bad]
    logpmf = (gammaln(nb + 1) - gammaln(kb + 1) - gammaln(nb - kb + 1)
              + kb * np.log(pb) + (nb - kb) * np.log1p(-pb))
    odds = pb / (1.0 - pb)
    term = np.ones_like(kb)
    total = np.ones_like(kb)
    j = 1.0
    for _ in range(max_terms):
        ratio = np.maximum(nb - kb - j + 1.0, 0.0) / (kb + j) * odds
        term = term * ratio
        total += term
        j += 1.0
        if term.max() < rtol:
            break
    out[bad] = -(logpmf + np.log(total)) / np.log(10.0)
    return out


def _peak_score(treat, cov, rate, method, delta=0.0):
    """Per-segment enrichment score of the ``treat`` (umc) pileup.

    ``cov`` is the aligned coverage pileup and ``rate`` the local background
    unmethylation rate, so the expected umc is ``cov * rate``. ``delta`` is a
    **minimum effect size**: the null hypothesis tested is
    ``f <= rate + delta`` (``f`` = umc / cov in the window) rather than
    ``f <= rate``. With ``delta = 0`` the score is a pure significance test
    and, on deep pseudobulks, grows without bound for tiny enrichments;
    with ``delta > 0`` it converges to an effect-size test as coverage grows.

    Methods: ``'binom'`` (default) — ``-log10 P(X >= umc)`` for
    ``X ~ Binomial(cov, rate + delta)``; ``'ppois'`` — the MACS3-style
    Poisson approximation ``X ~ Poisson(cov * (rate + delta))``; ``'FE'`` —
    the linear fold enrichment ``umc / (cov * rate)``. All are vectorised and
    underflow-safe (:func:`_log10_binom_sf`, :func:`_log10_poisson_sf`).
    """
    p0 = np.minimum(np.asarray(rate, dtype=np.float64) + delta, 1.0 - 1e-9)
    if method == 'binom':
        return _log10_binom_sf(treat, cov, p0)
    if method == 'ppois':
        return _log10_poisson_sf(treat, np.maximum(cov, 1.0) * p0)
    if method in ('FE', 'fe'):
        lam = np.maximum(cov, 1.0) * np.asarray(rate, dtype=np.float64)
        return treat / np.maximum(lam, 1e-9)
    raise ValueError(
        "native call_peaks_bdg supports method 'binom', 'ppois' or 'FE'; "
        f"got {method!r}")


def _peaks_from_scores(chrom, seg_s, seg_e, score, treat, cov, rate,
                       cutoff, min_len, max_gap, sites=None, min_sites=1,
                       max_site_frac=1.0):
    """Threshold scored segments into peaks (per chromosome).

    Segments with ``score >= cutoff`` are merged across coordinate gaps
    ``<= max_gap``; runs shorter than ``min_len`` are dropped. For each peak
    the summit is the max-score segment, from which fold enrichment and the
    summit offset are recorded.

    ``sites`` is an optional ``(pos, umc, cov)`` triple of the per-site
    counts (already coverage-capped). When given, each peak also reports
    ``n_sites`` (CpGs inside it), ``umc``/``cov`` (summed over those sites),
    ``frac`` (= umc/cov), ``bg_rate`` (local background rate at the summit),
    ``delta`` (= frac - bg_rate) and ``max_site_frac`` (largest share of the
    peak's umc contributed by a single site); peaks with fewer than
    ``min_sites`` sites or ``max_site_frac`` above the threshold are dropped
    (single-CpG "peaks" — typically C>T SNPs or mapping artefacts — are the
    dominant false-positive class). Returns a DataFrame or ``None``.
    """
    on = score >= cutoff
    if not on.any():
        return None
    s = seg_s[on]
    e = seg_e[on]
    sc = score[on]
    tv = treat[on]
    cv = cov[on]
    rv = rate[on]
    # New peak wherever the gap to the previous on-segment exceeds max_gap.
    new = np.empty(s.size, dtype=bool)
    new[0] = True
    if s.size > 1:
        new[1:] = (s[1:] - e[:-1]) > max_gap
    grp = np.cumsum(new) - 1
    df = pd.DataFrame({'grp': grp, 's': s, 'e': e, 'sc': sc,
                       'tv': tv, 'cv': cv, 'rv': rv, 'mid': (s + e) // 2})
    g = df.groupby('grp', sort=False)
    start = g['s'].min().to_numpy()
    end = g['e'].max().to_numpy()
    summit = df.loc[g['sc'].idxmax().to_numpy()]
    ssc = summit['sc'].to_numpy()
    smid = summit['mid'].to_numpy()
    stv = summit['tv'].to_numpy()
    scv = summit['cv'].to_numpy()
    srv = summit['rv'].to_numpy()
    keep = (end - start) >= min_len

    n_sites = np.zeros(start.size, dtype=np.int64)
    p_umc = np.zeros(start.size, dtype=np.float64)
    p_cov = np.zeros(start.size, dtype=np.float64)
    p_max = np.zeros(start.size, dtype=np.float64)
    if sites is not None:
        pos, umc_s, cov_s = sites
        lo = np.searchsorted(pos, start, side='left')
        hi = np.searchsorted(pos, end, side='left')
        n_sites = hi - lo
        cu = np.concatenate([[0.0], np.cumsum(umc_s, dtype=np.float64)])
        cc = np.concatenate([[0.0], np.cumsum(cov_s, dtype=np.float64)])
        p_umc = cu[hi] - cu[lo]
        p_cov = cc[hi] - cc[lo]
        # Largest single-site umc inside each peak (segment-wise reduceat).
        has = n_sites > 0
        if has.any():
            mx = np.array([umc_s[a:b].max() if b > a else 0.0
                           for a, b in zip(lo[has], hi[has])], dtype=np.float64)
            p_max[has] = mx / np.maximum(p_umc[has], 1e-9)
        keep &= n_sites >= min_sites
        keep &= p_max <= max_site_frac
    if not keep.any():
        return None
    frac = p_umc / np.maximum(p_cov, 1e-9)
    return pd.DataFrame({
        'chrom': chrom,
        'start': start[keep].astype(np.int64),
        'end': end[keep].astype(np.int64),
        'summit_score': ssc[keep],
        'fe': stv[keep] / np.maximum(scv[keep] * srv[keep], 1e-9),
        'offset': np.maximum(0, smid[keep] - start[keep]).astype(np.int64),
        'n_sites': n_sites[keep],
        'umc': p_umc[keep],
        'cov': p_cov[keep],
        'frac': frac[keep],
        'bg_rate': srv[keep],
        'delta': frac[keep] - srv[keep],
        'max_site_frac': p_max[keep],
    })


def _local_rate(seg_s, seg_e, tval, cval, r_global, llocal, binsize=1000,
                ring=0):
    """Per-segment local background unmeth rate (dynamic lambda).

    Methylation analogue of MACS3's dynamic local lambda. The umc (``tval``)
    and coverage (``cval``) pileups are integrated into ``binsize`` bins and,
    for every scale ``w`` in ``llocal`` (one int or a sequence of half-widths
    in bp), the local rate ``sum(umc)/sum(cov)`` is taken over the window
    ``[x-w, x+w]`` **excluding** the central ``[x-ring, x+ring]`` (a "donut"
    background, so a broad hypomethylated element — e.g. a CpG-island
    promoter — does not inflate its own background and suppress itself).
    The background is the **maximum** over all scales and the genome-wide
    rate ``r_global`` (MACS3's ``max(lambda_BG, lambda_1k, lambda_5k,
    lambda_10k)`` logic): a region must stand out against *every*
    neighbourhood scale, which rejects peaks that merely sit inside broadly
    hypomethylated domains. ``seg_*`` are the *contiguous* joint-pileup
    segments, so their boundaries form a strictly increasing breakpoint set
    usable by ``interp``.
    """
    scales = [int(x) for x in (llocal if isinstance(llocal, (list, tuple))
                                 else [llocal]) if x and int(x) > 0]
    L = int(seg_e[-1])
    if L <= 0 or not scales:
        return np.full(seg_s.shape, r_global, dtype=np.float64)
    n = L // binsize + 1
    # Cumulative bp-weighted integrals at segment breakpoints, then sampled at
    # bin edges (piecewise-linear within a segment) -> per-bin integrals.
    xb = np.empty(seg_s.size + 1, dtype=np.int64)
    xb[0] = seg_s[0]
    xb[1:] = seg_e
    seglen = (seg_e - seg_s).astype(np.float64)
    Fu = np.concatenate([[0.0], np.cumsum(tval * seglen)])
    Fc = np.concatenate([[0.0], np.cumsum(cval * seglen)])
    edges = np.arange(0, (n + 1) * binsize, binsize, dtype=np.int64)
    u_bin = np.diff(np.interp(edges, xb, Fu))
    c_bin = np.diff(np.interp(edges, xb, Fc))
    cu = np.concatenate([[0.0], np.cumsum(u_bin)])
    cc = np.concatenate([[0.0], np.cumsum(c_bin)])
    nb = u_bin.size
    ar = np.arange(nb)

    def window_sums(half_bins):
        lo = np.clip(ar - half_bins, 0, nb)
        hi = np.clip(ar + half_bins + 1, 0, nb)
        return cu[hi] - cu[lo], cc[hi] - cc[lo]

    rb = int(round(ring / binsize)) if ring and ring > 0 else -1
    u_ring, c_ring = window_sums(rb) if rb >= 0 else (0.0, 0.0)
    rate_bin = np.full(nb, r_global, dtype=np.float64)
    for w in scales:
        hb = max(1, int(round(w / binsize)))
        if rb >= hb:
            continue                      # ring swallows the whole window
        u_win, c_win = window_sums(hb)
        u_out = u_win - u_ring
        c_out = c_win - c_ring
        r_w = np.where(c_out > 0, u_out / np.maximum(c_out, 1e-9), r_global)
        rate_bin = np.maximum(rate_bin, r_w)
    bidx = np.clip(((seg_s + seg_e) // 2) // binsize, 0, nb - 1)
    return rate_bin[bidx]


def _blacklist_mask(df, bl_path):
    """Boolean per peak-row: overlaps any blacklist interval (per chrom)."""
    bl = pd.read_csv(bl_path, sep='\t', header=None, comment='#',
                     usecols=[0, 1, 2], names=['chrom', 'start', 'end'])
    df = df.reset_index(drop=True)
    mask = np.zeros(len(df), dtype=bool)
    bg = {c: (g['start'].to_numpy(), g['end'].to_numpy())
          for c, g in bl.groupby('chrom', sort=False)}
    for chrom, ga in df.groupby('chrom', sort=False):
        gb = bg.get(chrom)
        if gb is None:
            continue
        bs, be = gb
        o = np.argsort(bs, kind='mergesort')
        bs, be = bs[o], be[o]
        cend = np.maximum.accumulate(be)
        k = np.searchsorted(bs, ga['end'].to_numpy(), side='left')
        hit = k > 0
        idx = np.clip(k - 1, 0, len(bs) - 1)
        res = np.zeros(len(ga), dtype=bool)
        res[hit] = cend[idx[hit]] > ga['start'].to_numpy()[hit]
        mask[ga.index.to_numpy()] = res
    return mask


SCORE_HIST_RES = 10        # histogram bins per score unit (0.1 resolution)
SCORE_HIST_MAX = 20000     # scores above this are pooled in the last bin


def _apply_cov_cap(mc, cov, cov_cap):
    """Down-scale deep sites to ``cov_cap`` reads (umc fraction preserved)."""
    if not cov_cap or cov_cap <= 0:
        return mc, cov
    scale = np.minimum(1.0, cov_cap / np.maximum(cov, 1))
    mc_c = np.rint(mc * scale).astype(mc.dtype)
    cov_c = np.minimum(cov, cov_cap).astype(cov.dtype)
    return mc_c, cov_c


def _merge_adjacent_sites(pos, mc, cov):
    """Sum counts of sites at consecutive positions (``pos[i+1] == pos[i]+1``).

    For a CpG context index the two strands of one CpG are reported as two
    sites 1 bp apart; merging them makes ``n_sites``/``max_site_frac`` count
    *CpGs* rather than strand-sites (otherwise a single CpG trivially passes
    ``min_sites=2`` and ``max_site_frac=0.5``). Counts are assigned to the
    first position of each run.
    """
    if pos.size < 2:
        return pos, mc, cov
    new = np.empty(pos.size, dtype=bool)
    new[0] = True
    new[1:] = np.diff(pos) != 1
    grp = np.cumsum(new) - 1
    return (pos[new], np.bincount(grp, weights=mc).astype(mc.dtype),
            np.bincount(grp, weights=cov).astype(cov.dtype))


def _score_histogram(score, seglen):
    """bp-weighted histogram of segment scores at ``1/SCORE_HIST_RES`` steps."""
    b = np.minimum((np.maximum(score, 0.0) * SCORE_HIST_RES).astype(np.int64),
                   SCORE_HIST_MAX * SCORE_HIST_RES)
    return np.bincount(b, weights=seglen.astype(np.float64),
                       minlength=SCORE_HIST_MAX * SCORE_HIST_RES + 1)


def _score_to_qvalue_map(hist):
    """MACS3-style bp-weighted Benjamini-Hochberg: ``-log10 q`` per score bin.

    Every bp of pileup is a test; ``hist[i]`` is the number of bp whose
    ``-log10 p`` fell into bin ``i``. For a bin with score ``s``,
    ``q = p * N / rank`` where ``rank`` is the bp count with score ``>= s``;
    the result is made monotone (non-increasing in p) like BH.
    """
    total = hist.sum()
    if total <= 0:
        return np.zeros_like(hist)
    scores = np.arange(hist.size) / SCORE_HIST_RES
    rank = np.cumsum(hist[::-1])[::-1]           # bp with score >= bin
    with np.errstate(divide='ignore'):
        q = scores - np.log10(total) + np.log10(np.maximum(rank, 1.0))
    q = np.where(hist > 0, q, np.nan)
    # Enforce monotonicity from the top: q(s) = min over s' >= s.
    q_rev = np.fmin.accumulate(np.where(np.isnan(q[::-1]), np.inf, q[::-1]))
    q = q_rev[::-1]
    q = np.where(np.isinf(q), 0.0, q)
    return np.maximum(q, 0.0)


def _bdg_chrom_worker(dim, cz_path, ref_path, index_path, mc_col, cov_col,
                      min_cov, half, control, r, method, cutoff, min_len,
                      max_gap, keep_bdg, output, name, llocal=10000,
                      ring=1000, delta=0.1, cov_cap=None, min_sites=2,
                      max_site_frac=0.75, merge_strands=True, want_hist=True):
    """Worker: pileup, score and call peaks for one chromosome.

    Opens its own readers (process-safe), builds the joint umc/coverage pileup
    for ``dim``, scores each segment against the local-rate background with
    the minimum-effect test and thresholds it into peaks. Returns ``(chrom,
    frame_or_None, treat_bdg_or_None, score_bdg_or_None, score_hist)``; the
    bdg pieces are written only when ``keep_bdg``, the bp-weighted score
    histogram (for genome-wide q-values) only when ``want_hist``. Used by
    :func:`call_peaks_bdg`.
    """
    # Per-chrom worker reads one chrom's full data+ref chunk -> sequential;
    # the context index is a small ID lookup -> random.
    reader = Reader(cz_path, mmap_advise="sequential")
    ref_reader = Reader(ref_path, mmap_advise="sequential")
    index_reader = Reader(index_path, mmap_advise="random") if index_path else None
    hist = None
    try:
        chrom = dim[0]
        loaded = _load_chrom_sites(reader, ref_reader, index_reader, dim,
                                   mc_col, cov_col, min_cov, dtype=np.int64)
        if loaded is None:
            return chrom, None, None, None, hist
        pos, mc, cov = loaded
        if merge_strands:
            pos, mc, cov = _merge_adjacent_sites(pos, mc, cov)
        mc, cov = _apply_cov_cap(mc, cov, cov_cap)
        sig = cov - mc  # unmethylated count = ATAC-like signal
        csig = cov if control == 'cov' else mc
        jp = _joint_pileup(pos, sig, csig, half)
        if jp is None:
            return chrom, None, None, None, hist
        seg_s, seg_e, tval, cval = jp
        # Local (donut, multi-scale) background rate on the full contiguous
        # pileup, then subset to segments that can hold a peak.
        rate_full = _local_rate(seg_s, seg_e, tval, cval, r, llocal, ring=ring)
        keep = tval > 0  # peaks can only live where umc pileup > 0
        if not keep.any():
            return chrom, None, None, None, hist
        seg_s, seg_e = seg_s[keep], seg_e[keep]
        tval, cval = tval[keep], cval[keep]
        rate = rate_full[keep]
        score = _peak_score(tval, cval, rate, method, delta=delta)
        if want_hist:
            hist = _score_histogram(score, seg_e - seg_s)
        treat_path = score_path = None
        if keep_bdg:
            treat_path = os.path.join(output, f'{name}.{chrom}.treat.bdg')
            score_path = os.path.join(output, f'{name}.{chrom}.{method}.bdg')
            pd.DataFrame({'c': chrom, 's': seg_s, 'e': seg_e,
                          'v': tval.astype(np.int64)}).to_csv(
                treat_path, sep='\t', header=False, index=False)
            pd.DataFrame({'c': chrom, 's': seg_s, 'e': seg_e,
                          'v': np.round(score, 5)}).to_csv(
                score_path, sep='\t', header=False, index=False)
        frame = _peaks_from_scores(chrom, seg_s, seg_e, score, tval, cval, rate,
                                   cutoff, min_len, max_gap,
                                   sites=(pos, sig, cov), min_sites=min_sites,
                                   max_site_frac=max_site_frac)
        return chrom, frame, treat_path, score_path, hist
    finally:
        reader.close()
        ref_reader.close()
        if index_reader:
            index_reader.close()


def call_peaks_bdg(input=None, reference=None, output=None, name='peaks',
                   control='cov', index=None,
                   ext=300, method='binom', cutoff='auto', fdr=None, delta=0.1,
                   min_len=None, max_gap=None, min_cov=1, cov_cap=None,
                   min_sites=2, max_site_frac=0.75, merge_strands=True,
                   llocal=(2000, 10000, 50000), ring=1000,
                   blacklist=None, keep_bdg=False, mc_col=None, cov_col=None,
                   jobs=1, max_mem=None):
    """Call peaks from a methylation .cz (native vectorised binomial test).

    Like :func:`call_peaks`, the signal is always the **unmethylated count**
    ``umc = cov - mc`` (CpG hypomethylation = open chromatin); ``mc`` is never
    used as signal.

    Mechanism (differs from :func:`call_peaks`): instead of materialising
    ``sum(umc)`` pseudo-reads (which explodes on deep pseudobulks), each
    site's count is spread over ``ext`` bp and overlapping contributions
    summed with a difference array, giving a piecewise-constant pileup with
    memory ``O(n_sites)`` regardless of depth. The Poisson score and peak
    calling are then done **directly in numpy/scipy per chromosome** — no
    multi-GB bedGraphs are written and no ``macs3`` subprocess is spawned.
    (Earlier versions drove ``macs3 bdgopt``/``bdgcmp``/``bdgpeakcall``; on
    deep pseudobulks ``bdgcmp -m ppois`` scored ~10^8 segments one at a time
    and took hours. The vectorised ``poisson.logsf`` here is ``O(1)`` per
    segment and finishes in minutes.)

    Scoring model. The **treatment** track is the ``umc`` pileup. The
    **control (lambda)** track is the coverage pileup scaled by a background
    unmethylation rate. By default (``llocal > 0``) that rate is estimated
    **locally** in a +/-``llocal`` window (``sum(umc)/sum(cov)``), floored at
    the genome-wide rate ``r = sum(umc)/sum(cov)`` — the methylation analogue
    of MACS3's dynamic local lambda. This is important: CpG umc has a small
    dynamic range (open chromatin is rarely >2x the global unmeth rate), so a
    single *global* lambda over-calls badly on deep pseudobulks — a mere
    1.2-1.5x enrichment yields ``-log10 p`` in the hundreds, and vast
    stretches of broadly hypomethylated (e.g. intergenic) domains pass. The
    local lambda rejects those by comparing each region to its own
    neighbourhood. Set ``llocal=0`` to fall back to the old global-only
    lambda. For ``method='ppois'`` each segment is scored by
    ``-log10 P(X >= umc_pileup | Poisson(lambda))`` (upper tail);
    ``bdgpeakcall``-style thresholding then merges segments with
    ``score >= cutoff`` across gaps ``<= max_gap`` and drops runs shorter than
    ``min_len``. Peaks are thus regions of genuine **local unmethylation
    enrichment**, corrected for coverage / cytosine-density bias.

    .. note::
       **Why the extra filters.** Benchmarked against matched ATAC-seq on a
       deep snm3C pseudobulk (STR D2_MSN), the plain Poisson significance
       test with ``min_len = ext`` produced ~50% peaks without ATAC support.
       Two artefacts dominated: (i) single-CpG peaks (20% of calls, 13%
       ATAC support; typically C>T SNPs that look 100% unmethylated), and
       (ii) depth-inflated p-values (1.2x enrichments scoring ``-log10 p``
       in the hundreds, so a fixed ``cutoff`` means something different at
       every depth). Hence the defaults ``min_sites=2`` (CpGs, strands
       merged), ``max_site_frac=0.75``, the minimum-effect ``delta=0.1``
       binomial test,
       the donut multi-scale background, and the ``fdr`` option that derives
       the cutoff from genome-wide q-values instead of a magic number.
       On chr21 of that benchmark these defaults move precision from 0.47
       to 0.72 at recall 0.62 -> 0.49 (F1 0.54 -> 0.58). Pass ``blacklist``
       for ENCODE-blacklist filtering (7% of raw calls on hg38 fell into it
       vs 0.5% for ATAC).

    How this differs from :func:`call_peaks` in practice:

    - **Memory/scaling**: ``O(n_sites)`` here vs ``O(sum(umc))`` reads there;
      this route is the one to use for deep pseudobulks.
    - **Statistical model**: an explicit single-lambda Poisson test against a
      global-rate expectation (this function) vs MACS3's native ``callpeak``
      pipeline with its dynamic local lambda and q-value FDR
      (:func:`call_peaks`). The two give comparable but not bit-identical
      peak sets.
    - **Control is mandatory** here (the expected-signal lambda is the whole
      point), whereas :func:`call_peaks` can optionally run without one.

    Parameters
    ----------
    input, reference, output, name, index, min_cov, mc_col, cov_col :
        As in :func:`call_peaks` (``output`` defaults to
        ``<input_stem>_peaks/``).
    control : str
        Coverage-bias control track: ``'cov'`` (default) or ``'mc'``.
    ext : int
        Extension (bp) each site's count is spread over (default 300).
    method : str
        Score method: ``'binom'`` (default; ``-log10`` binomial upper-tail
        p-value of the umc pileup given the coverage pileup), ``'ppois'``
        (the older Poisson approximation) or ``'FE'`` (linear fold
        enrichment ``umc / (cov * rate)``).
    cutoff : float or ``'auto'``
        Score cutoff (``-log10 p`` for ``binom``/``ppois``, minimum fold
        enrichment for ``FE``). ``'auto'`` (default) derives it from the
        pseudobulk depth measured in pass 1: ``clip(mean_cov / 10, 2, 50)``
        where ``mean_cov`` is the mean coverage per CpG (strands merged). The
        ``-log10 p`` of a fixed effect size grows linearly with coverage, so
        a depth-proportional cutoff keeps the *effective* detection
        threshold constant: on 31 BG subclasses (4x-3000x) the F1-optimal
        cutoff vs ATAC was ~2 below ~40x, ~5 at 80x and 50 from ~500x on,
        whereas a fixed 50 halved recall on shallow pseudobulks. Ignored
        when ``fdr`` is given.
    fdr : float or None
        If set (e.g. ``0.01``), choose the score cutoff automatically from a
        genome-wide bp-weighted Benjamini-Hochberg q-value (MACS3-style)
        so that peaks satisfy ``q <= fdr``. Costs a second pass over the
        data (roughly 2x runtime). Either way the per-peak ``qValue``
        column (``-log10 q`` at the summit) is filled.
    delta : float
        Minimum effect size (default 0.1): the null tested is
        ``umc/cov <= bg_rate + delta`` instead of ``<= bg_rate``. On deep
        pseudobulks a plain significance test flags 1.1-1.2x enrichments
        with ``-log10 p`` in the hundreds; ``delta`` makes the score
        converge to an effect-size test as coverage grows. ``0`` restores
        the pure significance test.
    min_len : int or None
        Minimum peak length; ``None`` -> ``ext``. (Raising it to ``2*ext``
        removes single-CpG peaks but also the narrow 2-CpG footprints inside
        many real ATAC peaks; use ``min_sites`` for that instead.)
    max_gap : int or None
        Maximum gap to merge nearby peaks; ``None`` -> ``ext // 2``.
    cov_cap : int or None
        Per-site coverage cap: sites deeper than this are down-scaled to
        ``cov_cap`` reads (umc fraction preserved) before pileup, so one
        very deep CpG cannot dominate a window. ``None`` disables.
    min_sites : int
        Minimum number of cytosines (CpGs when ``merge_strands``) inside a
        peak (default 2). Single-CpG peaks are mostly C>T SNPs / mapping
        artefacts: in the D2_MSN benchmark they were 20% of all calls with
        13% ATAC support.
    max_site_frac : float
        Drop peaks in which a single site contributes more than this
        fraction of the peak's total umc (default 0.75).
    merge_strands : bool
        Sum the two strand-sites of each CpG (positions 1 bp apart) before
        pileup so that ``min_sites``/``max_site_frac`` count CpGs, not
        strands (default True).
    llocal : int or sequence of int
        Half-width(s) in bp of the local-background windows (default
        ``(2000, 10000, 50000)``). The background rate is the maximum over
        all scales and the genome-wide rate; ``0``/empty uses the genome-
        wide rate only.
    ring : int
        Half-width (bp) of the central region excluded from every local
        window (donut background; default 1000), so a broad hypomethylated
        element does not raise its own background. ``0`` disables.
    blacklist : str or None
        Optional BED(.gz) of blacklist regions (e.g. ENCODE); peaks
        overlapping any interval are dropped and the survivors renumbered.
    keep_bdg : bool
        Also write the treatment pileup and score bedGraphs (for genome-
        browser inspection); default False.
    jobs : int
        Worker processes for the per-chromosome pileup/score/peak-call pass
        (default 1). Chromosomes are independent and CPU-bound, so this scales
        near-linearly; each worker holds one chromosome's arrays in memory, so
        raise ``jobs`` only as far as RAM allows (the largest chromosomes are
        the heaviest). Pass 1 (global rate) stays serial and cheap.
    max_mem : str or int, optional
        Memory budget used to cap ``jobs`` (~80 B per site of the largest
        chromosome per worker; default 80% of free RAM / cgroup headroom).

    Returns
    -------
    str
        Path to the output ``<name>_peaks.narrowPeak`` file. A companion
        ``<name>_peaks.tsv`` carries the same peaks with the extra columns
        ``n_sites, umc, cov, frac, bg_rate, delta, max_site_frac``,
        ``<name>_score2q.tsv`` the score -> ``-log10 q`` mapping and
        ``<name>_params.json`` the parameters actually used (including the
        depth-derived cutoff, mean coverage and global rate).
    """
    if control not in ('cov', 'mc'):
        raise ValueError(f"control must be 'cov' or 'mc'; got {control!r}")

    jobs = int(jobs) if jobs else 1

    cz_path = os.path.abspath(os.path.expanduser(input))
    ref_path = os.path.abspath(os.path.expanduser(reference))
    reader = Reader(cz_path)
    ref_reader = Reader(ref_path)
    reader.advise_sequential()
    ref_reader.advise_sequential()

    if len(reader.header['chunk_dims']) > 1:
        reader.close()
        ref_reader.close()
        raise ValueError(
            "call_peaks_bdg expects a single-track .cz (chunk_dims=['chrom']); "
            f"got a catcz'd multi-cell file (chunk_dims="
            f"{reader.header['chunk_dims']}). Build a pseudobulk track first "
            "with `merge_cz`, then call peaks on that.")

    if output is None:
        output = os.path.splitext(cz_path)[0] + '_peaks'
    output = os.path.abspath(os.path.expanduser(output))
    os.makedirs(output, exist_ok=True)

    index_reader = None
    if index is not None:
        index_reader = Reader(os.path.abspath(os.path.expanduser(index)))

    mc_col, cov_col = _mc_cov_columns(reader.header['columns'], mc_col, cov_col)

    if int(ext) < 2:
        raise ValueError(f"ext must be >= 2 (got {ext}); ext=1 yields "
                         "zero-width pileup intervals")
    half = ext // 2
    if min_len is None:
        min_len = ext
    if max_gap is None:
        max_gap = ext // 2
    if isinstance(llocal, str):
        llocal = [int(x) for x in llocal.split(',') if x.strip()]
    llocal = tuple(llocal) if isinstance(llocal, (list, tuple)) else (int(llocal),)
    narrowpeak = os.path.join(output, f'{name}_peaks.narrowPeak')
    companion = os.path.join(output, f'{name}_peaks.tsv')
    auto_cutoff = isinstance(cutoff, str)
    if auto_cutoff and cutoff.lower() != 'auto':
        raise ValueError(f"cutoff must be a number or 'auto'; got {cutoff!r}")
    if not auto_cutoff:
        cutoff = float(cutoff)

    # ---- Pass 1: global unmethylation rate r = sum(umc) / sum(cov) ----
    # r scales the coverage pileup into the expected-signal (lambda) track.
    total_sig = 0.0
    total_cov = 0.0
    total_sites = 0
    for dim in reader.chunk_key2offset:
        loaded = _load_chrom_sites(reader, ref_reader, index_reader, dim,
                                   mc_col, cov_col, min_cov, dtype=np.int64)
        if loaded is None:
            continue
        pos, mc, cov = loaded
        if merge_strands:
            pos, mc, cov = _merge_adjacent_sites(pos, mc, cov)
        mc, cov = _apply_cov_cap(mc, cov, cov_cap)
        total_sites += int(cov.size)
        total_sig += float((cov - mc).sum())
        total_cov += float((cov if control == 'cov' else mc).sum())
        reader.release_chunk(dim)

    if total_sig <= 0 or total_cov <= 0:
        reader.close()
        ref_reader.close()
        if index_reader:
            index_reader.close()
        raise ValueError(
            "no signal after filtering; check context index / min_cov.")
    r = total_sig / total_cov
    mean_cov = total_cov / max(total_sites, 1)
    logger.info(f"global unmeth rate r = {r:.4g}; {total_sites} CpGs covered, "
                f"mean coverage {mean_cov:.1f}x")
    if auto_cutoff:
        cutoff = float(np.clip(mean_cov / 10.0, 2.0, 50.0))
        logger.info(f"cutoff='auto' -> {cutoff:.1f} (= clip(mean_cov/10, 2, 50))")

    # ---- Pass 2: per-chromosome pileup -> Poisson score -> peak calls ----
    # Each chromosome is independent (pileup + vectorised scipy.poisson.logsf),
    # so with jobs > 1 they run in a process pool; the parent readers are
    # closed first and every worker opens its own. The multi-GB bedGraphs and
    # the slow ``macs3 bdgcmp`` pass are gone either way.
    dims = [d for d in reader.chunk_key2offset
            if d in ref_reader.chunk_key2offset]
    idx_path = os.path.abspath(os.path.expanduser(index)) if index else None
    reader.close()
    ref_reader.close()
    if index_reader:
        index_reader.close()

    wargs = dict(cz_path=cz_path, ref_path=ref_path, index_path=idx_path,
                 mc_col=mc_col, cov_col=cov_col, min_cov=min_cov, half=half,
                 control=control, r=r, method=method, min_len=min_len,
                 max_gap=max_gap, output=output, name=name, llocal=llocal,
                 ring=ring, delta=delta, cov_cap=cov_cap, min_sites=min_sites,
                 max_site_frac=max_site_frac, merge_strands=merge_strands)

    if jobs and jobs > 1:
        jobs = _cap_chrom_workers(jobs, cz_path, max_mem, "peak-call worker")

    def run_pass(cutoff_, keep_bdg_, want_hist_):
        results = {}
        kw = dict(wargs, cutoff=cutoff_, keep_bdg=keep_bdg_, want_hist=want_hist_)
        if jobs and jobs > 1:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            with ProcessPoolExecutor(max_workers=jobs) as ex:
                futs = {ex.submit(_bdg_chrom_worker, dim, **kw): dim
                        for dim in dims}
                for fut in as_completed(futs):
                    res = fut.result()
                    results[res[0]] = res[1:]
        else:
            for dim in dims:
                res = _bdg_chrom_worker(dim, **kw)
                results[res[0]] = res[1:]
                logger.debug(f"  {dim[0]}: done")
        return results

    hist_total = None
    if fdr is not None:
        # Pass 2a: score histogram only -> genome-wide q-values -> cutoff.
        pre = run_pass(np.inf, False, True)
        hist_total = sum((v[3] for v in pre.values() if v[3] is not None),
                         np.zeros(SCORE_HIST_MAX * SCORE_HIST_RES + 1))
        qmap = _score_to_qvalue_map(hist_total)
        target = -np.log10(float(fdr))
        ok = np.flatnonzero(qmap >= target)
        if ok.size == 0:
            raise ValueError(f"no score reaches q <= {fdr}; relax --fdr")
        cutoff = float(ok[0]) / SCORE_HIST_RES
        logger.info(f"fdr={fdr}: score cutoff = {cutoff:.2f} (-log10 q >= {target:.2f})")
    results = run_pass(cutoff, keep_bdg, hist_total is None)
    if hist_total is None:
        hist_total = sum((v[3] for v in results.values() if v[3] is not None),
                         np.zeros(SCORE_HIST_MAX * SCORE_HIST_RES + 1))
    qmap = _score_to_qvalue_map(hist_total)

    peak_frames = []
    treat_pieces, score_pieces = [], []
    for dim in dims:
        frame, tp, sp, _h = results.get(dim[0], (None, None, None, None))
        if frame is not None and len(frame):
            peak_frames.append(frame)
        if tp:
            treat_pieces.append(tp)
        if sp:
            score_pieces.append(sp)

    if keep_bdg:
        _concat_files(treat_pieces,
                      os.path.join(output, f'{name}.treat.bdg'))
        _concat_files(score_pieces,
                      os.path.join(output, f'{name}.{method}.bdg'))

    # score -> q table (every 0.1 score unit that has pileup).
    nz = np.flatnonzero(hist_total > 0)
    pd.DataFrame({'score': nz / SCORE_HIST_RES, 'bp': hist_total[nz].astype(np.int64),
                  'neg_log10_q': np.round(qmap[nz], 4)}).to_csv(
        os.path.join(output, f'{name}_score2q.tsv'), sep='\t', index=False)

    # ---- Assemble the narrowPeak (BED6+4): clean header, real name/score ----
    cols = ['chrom', 'start', 'end', 'name', 'score', 'strand',
            'signalValue', 'pValue', 'qValue', 'peak']
    extra = ['n_sites', 'umc', 'cov', 'frac', 'bg_rate', 'delta', 'max_site_frac']
    if peak_frames:
        allpk = pd.concat(peak_frames, ignore_index=True)
        n = len(allpk)
        ssc = allpk['summit_score'].to_numpy()
        qbin = np.minimum((np.maximum(ssc, 0) * SCORE_HIST_RES).astype(np.int64),
                          SCORE_HIST_MAX * SCORE_HIST_RES)
        is_p = method in ('binom', 'ppois')
        out = pd.DataFrame({
            'chrom': allpk['chrom'].to_numpy(),
            'start': allpk['start'].to_numpy(),
            'end': allpk['end'].to_numpy(),
            'name': [f'{name}_peak_{i}' for i in range(1, n + 1)],
            # UCSC display score, 0-1000; the real value is in pValue below.
            'score': np.minimum((ssc * 10).astype(np.int64), 1000),
            'strand': '.',
            'signalValue': np.round(allpk['fe'].to_numpy(), 5),
            'pValue': np.round(ssc, 5) if is_p else -1,      # -log10 p
            'qValue': np.round(qmap[qbin], 5) if is_p else -1,  # -log10 q (bp-weighted BH)
            'peak': allpk['offset'].to_numpy(),
        })
        for c in extra:
            out[c] = allpk[c].to_numpy()
        for c in ['umc', 'cov']:
            out[c] = np.round(out[c], 1)
        for c in ['frac', 'bg_rate', 'delta', 'max_site_frac']:
            out[c] = np.round(out[c], 4)
    else:
        out = pd.DataFrame(columns=cols + extra)
    if blacklist and len(out):
        bl_path = os.path.abspath(os.path.expanduser(blacklist))
        m = _blacklist_mask(out, bl_path)
        logger.info(f"blacklist: dropping {int(m.sum())} / {len(out)} peaks")
        out = out[~m].reset_index(drop=True)
        out['name'] = [f'{name}_peak_{i}' for i in range(1, len(out) + 1)]
    import json
    with open(os.path.join(output, f'{name}_params.json'), 'w') as fh:
        json.dump({'input': cz_path, 'method': method, 'cutoff': float(cutoff),
                   'cutoff_auto': bool(auto_cutoff), 'fdr': fdr, 'delta': delta,
                   'ext': ext, 'min_len': min_len, 'max_gap': max_gap,
                   'min_cov': min_cov, 'cov_cap': cov_cap, 'min_sites': min_sites,
                   'max_site_frac': max_site_frac, 'merge_strands': merge_strands,
                   'llocal': list(llocal), 'ring': ring, 'blacklist': blacklist,
                   'global_unmeth_rate': r, 'n_cpg_covered': total_sites,
                   'mean_cov': mean_cov, 'n_peaks': int(len(out))}, fh, indent=1)
    # No track line: a bare narrowPeak loads cleanly everywhere.
    out.to_csv(narrowpeak, sep='\t', header=True, index=False, columns=cols)
    out.to_csv(companion, sep='\t', header=True, index=False, columns=cols + extra)
    logger.info(f"{len(out)} peaks written to: {narrowpeak} (+ {companion})")
    return narrowpeak

