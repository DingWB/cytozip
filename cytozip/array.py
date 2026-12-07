"""Methylation-array → .cz conversion.

This module provides :func:`array2cz` for converting a per-sample
methylation-array beta (and optionally detection p-value / intensity)
matrix into the cytozip ``.cz`` columnar format, :func:`read_manifest`
for loading a probe manifest, and :func:`dequantize_cz` for reading
quantized values back. The matching reader is
:func:`cytozip.features.cz_to_anndata` (samples × probes AnnData).

Input shape conventions
-----------------------
The function accepts a *long-format* DataFrame plus a probe *manifest*:

* ``df`` (long): one row per (sample, probe). Required columns:
  ``sample_id``, ``probe_id``, plus one or more value columns
  (e.g. ``beta``, ``detection_p``).
* ``manifest``: probe-level metadata, one row per probe (a DataFrame or
  a CSV / TSV path). Required columns: ``probe_id`` and ``chrom`` (used
  as the chunk key); ``pos`` is strongly recommended. Illumina manifests
  (``IlmnID`` / ``CHR`` / ``MAPINFO`` / ``Strand_FR``) must be renamed to
  these names first.

Output layout
-------------
``output_reference`` (recommended) writes the manifest as a per-array
**reference** ``.cz`` -- the array analogue of the ``mm10_with_chrL.allc.cz``
reference used by BS-seq pipelines:

* columns ``ref_cols``: by default ``pos`` first, then ``probe_id``, then
  every remaining manifest column (``strand``, ``context``, ...);
  ``chrom`` is the chunk key;
* probes sorted by ``sort_col`` (default ``pos``) within each chrom; that
  column is also the reference's positional block index
  (``Writer(sort_col=)``, O(log N) coordinate queries); ``pos`` is
  delta-encoded (``delta_cols``, default ``pos_col``) for compression;
* header ``message`` = the manifest file name (``manifest_name``).

For each sample a per-sample ``<sample_id><ext>`` is written under
``output_dir`` containing only the value columns, in exactly the
reference's row order, so :meth:`cytozip.cz.Reader.chunk2df` with
``reference=``, :func:`cytozip.merge.merge_cz` (typically with
``agg='mean'``), :meth:`cytozip.cz.Writer.catcz`,
:func:`cytozip.dmr.call_dmr_array` and
:func:`cytozip.features.cz_to_anndata` treat them like reference-aligned
BS-seq cells. Each per-sample header ``message`` is a JSON blob such as
``{"source":"array2cz","quant":{"beta":["B",0.0,1.0]},"reference":"/abs/EPIC.cz"}``
(``reference`` lets ``cz_to_anndata`` find the reference automatically).

Float quantization
------------------
Methylation-array beta is a float in ``[0, 1]``. Stored as raw float32
it compresses poorly. Set ``quantize_bits=8`` (or ``16``) to
*linearly* quantize each float value column to an integer with a stored
``min``/``max``; the round-trip error is bounded by ``(max-min)/2^bits``
(≈0.4% for 8 bits, ≈0.0015% for 16 bits over [0,1]). The scale
parameters are recorded under ``"quant"`` in the header ``message``
(see above). Probes missing from a sample are ``NaN`` in float32
columns, ``lo`` (= 0) in quantized columns and ``0`` in integer columns.

Use :func:`dequantize_cz` to read a quantized chunk back to floats;
:func:`cytozip.features.cz_to_anndata` dequantizes automatically.

Example
-------
::

    import cytozip as czip
    paths = czip.array2cz(df, "EPIC-8v2-0_A1.csv", output_dir="arr",
                          output_reference="arr/EPIC-8v2.cz", quantize_bits=8)
    ad = czip.cz_to_anndata("arr", output="beta.h5ad", return_adata=True)
    # ad.X: (n_samples, n_probes) float32 beta; ad.var: probe_id / chrom / pos / ...
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .cz import Reader, Writer


# Per-bit-width storage format and integer max for linear quantization.
_QUANT_FMT = {8: ('B', 0xFF), 16: ('H', 0xFFFF)}


def quantize_uniform(values, lo, hi, bits=8):
    """Linearly quantize a float array to uint8/uint16.

    Maps ``[lo, hi]`` → ``[0, 2**bits - 1]``, clipping out-of-range
    inputs. Returns a numpy array of the matching unsigned dtype.
    """
    if bits not in _QUANT_FMT:
        raise ValueError(f"bits must be 8 or 16, got {bits}")
    fmt, vmax = _QUANT_FMT[bits]
    if hi <= lo:
        raise ValueError(f"need hi > lo, got lo={lo} hi={hi}")
    values = np.asarray(values)
    np_dtype = '<u1' if bits == 8 else '<u2'
    out = np.empty(values.shape, dtype=np_dtype)
    # Slice-wise: the float64 clip / scale temporaries are bounded to one
    # slice instead of three full-length copies of the input.
    step = 1 << 20
    flat_in, flat_out = values.reshape(-1), out.reshape(-1)
    scale = vmax / (hi - lo)
    for s0 in range(0, flat_in.size, step):
        arr = np.asarray(flat_in[s0:s0 + step], dtype=np.float64)
        arr = np.clip(arr, lo, hi)
        arr -= lo
        arr *= scale
        np.rint(arr, out=arr)
        flat_out[s0:s0 + step] = arr
    return out


def dequantize_uniform(values, lo, hi, bits=8):
    """Reverse of :func:`quantize_uniform` — uint → float64 in [lo, hi]."""
    if bits not in _QUANT_FMT:
        raise ValueError(f"bits must be 8 or 16, got {bits}")
    _, vmax = _QUANT_FMT[bits]
    values = np.asarray(values)
    out = np.empty(values.shape, dtype=np.float64)
    step = 1 << 20
    flat_in, flat_out = values.reshape(-1), out.reshape(-1)
    scale = (hi - lo) / vmax
    for s0 in range(0, flat_in.size, step):
        np.multiply(flat_in[s0:s0 + step], scale, out=flat_out[s0:s0 + step],
                    casting='unsafe')
        flat_out[s0:s0 + step] += lo
    return out


def _parse_array_message(message):
    """Parse the JSON header ``message`` written by :func:`array2cz` into
    a dict (``{}`` for a non-JSON / legacy message)."""
    if not message:
        return {}
    try:
        meta = json.loads(message)
    except (ValueError, TypeError):
        return {}
    return meta if isinstance(meta, dict) else {}


def _parse_quant_message(message):
    """Extract ``{col: (storage_fmt, lo, hi)}`` from a Reader's header
    ``message`` field, or ``{}`` if no quant metadata is present.
    """
    quant = _parse_array_message(message).get('quant')
    if not isinstance(quant, dict):
        return {}
    out = {}
    for col, spec in quant.items():
        # spec is [storage_fmt, lo, hi]
        if isinstance(spec, (list, tuple)) and len(spec) == 3:
            out[col] = (str(spec[0]), float(spec[1]), float(spec[2]))
    return out


def dequantize_cz(cz_path, dim):
    """Read a quantized .cz chunk back as a pandas DataFrame of floats.

    Convenience helper: opens ``cz_path``, looks up the quant table in
    its header ``message``, and dequantizes any value columns whose
    integer-storage format was recorded there. Non-quantized columns
    are returned as-is.
    """
    # Reads a single chunk (one dim) -> random.
    reader = Reader(cz_path, mmap_advise="random")
    quant = _parse_quant_message(reader.header.get('message', ''))
    df = reader.chunk2df(dim, reformat=True)
    reader.close()
    for col, (_fmt, lo, hi) in quant.items():
        if col in df.columns:
            df[col] = dequantize_uniform(df[col].values, lo, hi,
                                         bits=8 if _fmt == 'B' else 16)
    return df


# ---------------------------------------------------------------------------


def _pick_storage_format(series):
    """Pick a struct format for a numeric pandas Series."""
    if pd.api.types.is_float_dtype(series):
        return 'f'
    if pd.api.types.is_integer_dtype(series):
        vmax = int(series.abs().max() if len(series) else 0)
        if vmax <= 0xFF:
            return 'B'
        if vmax <= 0xFFFF:
            return 'H'
        if vmax <= 0xFFFFFFFF:
            return 'I'
        return 'Q'
    raise TypeError(
        f"unsupported dtype {series.dtype} for value column {series.name!r}; "
        "only numeric (int/float) value columns are supported")


_PACK_ROWS = 1 << 18


def _iter_struct_records(df, fmts, rows=_PACK_ROWS):
    """Yield the rows of ``df`` packed as bytes matching ``''.join(fmts)``,
    ``rows`` rows at a time (numpy structured dtype; every field a simple
    numeric scalar), so neither the structured array nor its bytes copy is
    ever built for the whole frame."""
    from .cz import _NP_FMT_MAP
    cols = df.columns.tolist()
    np_dtype = np.dtype([(col, _NP_FMT_MAP[fmt[-1]])
                         for fmt, col in zip(fmts, cols)])
    n = len(df)
    for s0 in range(0, n, rows):
        arr = np.empty(min(rows, n - s0), dtype=np_dtype)
        for col in cols:
            arr[col] = df[col].values[s0:s0 + rows]
        yield arr.tobytes()


def read_manifest(path, probe_col='probe_id', **read_kwargs):
    """Read a probe manifest CSV / TSV (optionally gzipped) into a DataFrame.

    The separator is inferred from the extension (``.csv`` → comma,
    anything else → tab) unless ``sep=`` is given. Rows whose
    ``probe_col`` is missing (e.g. Illumina ``[Controls]`` trailer lines)
    are dropped.
    """
    path = os.path.abspath(os.path.expanduser(path))
    base = path[:-3] if path.endswith('.gz') else path
    read_kwargs.setdefault('sep', ',' if base.endswith('.csv') else '\t')
    man = pd.read_csv(path, **read_kwargs)
    if probe_col in man.columns:
        man = man.loc[man[probe_col].notna()].reset_index(drop=True)
    return man


def array2cz(
    df,
    manifest,
    output_dir,
    output_reference=None,
    sample_col='sample_id',
    probe_col='probe_id',
    chrom_col='chrom',
    value_cols=('beta',),
    quantize_bits=None,
    quantize_range=(0.0, 1.0),
    ext='.cz',
    sort_col=None,
    overwrite=False,
    manifest_name=None,
    pos_col='pos',
    ref_cols=None,
    delta_cols=None,
):
    """Convert a per-sample methylation-array matrix to .cz files.

    Parameters
    ----------
    df : pandas.DataFrame
        Long-format data with columns ``sample_col``, ``probe_col``,
        and every name in ``value_cols``.
    manifest : pandas.DataFrame or str
        Probe metadata with at least ``probe_col`` and ``chrom_col``, or
        the path of a CSV / TSV holding it (read with
        :func:`read_manifest`). ``probe_col`` and all other columns are
        written to the per-array reference .cz (when
        ``output_reference`` is given) and may include ``pos``,
        ``strand``, ``context``, etc.
    output_dir : str
        Directory in which per-sample ``<sample_id><ext>`` files are
        written. Created if it does not exist.
    output_reference : str, optional
        Path to a per-array reference ``.cz`` (probe → chrom + extra
        manifest columns). When set, the manifest columns (``ref_cols``;
        by default ``pos_col`` first, then ``probe_col``, then everything
        else except ``chrom_col``) are written here, row-aligned with
        every per-sample output, and the manifest file name is recorded
        in its header ``message``. Each per-sample .cz also records this
        path in its ``message`` so :func:`cytozip.features.cz_to_anndata`
        can find it.
    sample_col, probe_col, chrom_col : str
        Column names in ``df`` / ``manifest``.
    value_cols : tuple of str
        Numeric columns from ``df`` to store. Order is preserved in the
        per-sample .cz header.
    quantize_bits : int or None
        ``None`` (default): store float columns as float32 (raw).
        ``8`` or ``16``: linearly quantize float columns over
        ``quantize_range`` to uint8/uint16. Quant parameters are
        recorded in the .cz header ``message``.
    quantize_range : (float, float)
        ``(lo, hi)`` mapped to the integer range. Default ``(0, 1)``
        for beta. Ignored when ``quantize_bits=None``.
    ext : str
        Output extension (default ``'.cz'``).
    sort_col : str, None or False
        Manifest column probes are sorted by within each chrom (both
        per-sample and reference outputs use this order) **and** the
        reference's positional block index (``Writer(sort_col=...)``,
        enabling O(log N) coordinate queries on the reference).
        ``None`` (default): use ``pos_col`` when the manifest has it,
        else keep the manifest order. ``False``: keep the manifest order
        and write no positional index.
    overwrite : bool
        If True, existing per-sample files are overwritten.
    manifest_name : str, optional
        Name stored as the reference .cz header ``message`` (e.g.
        ``'EPIC-8v2-0_A1.csv'``). Defaults to the manifest file's
        basename when ``manifest`` is a path, else ``'array2cz_ref'``.
    pos_col : str, default ``'pos'``
        Manifest column holding the genomic position. Placed first in the
        reference .cz and used as the default ``sort_col`` /
        ``delta_cols``. Ignored when absent from the manifest.
    ref_cols : list of str, optional
        Explicit manifest columns (and order) for the reference .cz.
        Default: ``[pos_col, probe_col] + <remaining manifest columns>``
        (``chrom_col`` is the chunk key and never a column).
    delta_cols : str, list of str, None or False
        Reference columns stored with in-block delta encoding
        (``Writer(delta_cols=...)``). ``None`` (default): ``pos_col``
        when it is among the reference columns (positions are
        monotonic within a chrom once sorted → small deltas → much
        better compression); ``False`` / ``[]``: none.

    Returns
    -------
    list of str
        Paths of the per-sample .cz files written.
    """
    # ---- Validate inputs --------------------------------------------------
    if quantize_bits is not None and quantize_bits not in _QUANT_FMT:
        raise ValueError(f"quantize_bits must be 8 or 16, got {quantize_bits}")
    if isinstance(manifest, (str, os.PathLike)):
        manifest_path = os.fspath(manifest)
        if manifest_name is None:
            manifest_name = os.path.basename(manifest_path)
        manifest = read_manifest(manifest_path, probe_col=probe_col)
    for col in (sample_col, probe_col):
        if col not in df.columns:
            raise ValueError(f"df missing required column {col!r}")
    for col in value_cols:
        if col not in df.columns:
            raise ValueError(f"df missing value column {col!r}")
    for col in (probe_col, chrom_col):
        if col not in manifest.columns:
            raise ValueError(f"manifest missing required column {col!r}")
    if sort_col is None:
        sort_col = pos_col if pos_col in manifest.columns else False
    if sort_col is not False and sort_col not in manifest.columns:
        raise ValueError(f"manifest missing sort column {sort_col!r}")
    if ref_cols is None:
        ref_cols = [c for c in (pos_col, probe_col) if c in manifest.columns]
        ref_cols += [c for c in manifest.columns
                     if c not in ref_cols and c != chrom_col]
    else:
        ref_cols = list(ref_cols)
        missing = [c for c in ref_cols if c not in manifest.columns]
        if missing or chrom_col in ref_cols:
            raise ValueError(
                f"ref_cols must be manifest columns other than {chrom_col!r}; "
                f"missing={missing}")
    if delta_cols is None:
        delta_cols = [pos_col] if pos_col in ref_cols else []
    elif delta_cols is False:
        delta_cols = []
    elif isinstance(delta_cols, str):
        delta_cols = [delta_cols]
    else:
        delta_cols = list(delta_cols)
    bad = [c for c in delta_cols if c not in ref_cols]
    if bad:
        raise ValueError(f"delta_cols {bad} not among reference columns {ref_cols}")

    output_dir = os.path.abspath(os.path.expanduser(output_dir))
    os.makedirs(output_dir, exist_ok=True)

    # ---- Order probes (per-chrom) ----------------------------------------
    # All per-sample outputs and the optional reference share this order
    # so chunk-aligned operations (catcz, merge_cz, fetch_chunk_bytes) work.
    sort_keys = [chrom_col]
    if sort_col is not False:
        sort_keys.append(sort_col)
    manifest = manifest.sort_values(sort_keys, kind='stable').reset_index(drop=True)
    chrom_groups = list(manifest.groupby(chrom_col, sort=False))

    # Build a probe → row-position lookup so we can scatter df values
    # back into manifest order in one vectorised step per sample.
    manifest_probe_to_pos = pd.Series(
        np.arange(len(manifest)), index=manifest[probe_col].values)

    # ---- Choose per-column storage formats -------------------------------
    # If quantizing, force chosen integer fmt; otherwise infer from dtype.
    quant_meta = {}  # col -> (storage_fmt, lo, hi)
    formats = []
    for col in value_cols:
        if quantize_bits is not None and pd.api.types.is_float_dtype(df[col]):
            fmt, _ = _QUANT_FMT[quantize_bits]
            lo, hi = float(quantize_range[0]), float(quantize_range[1])
            quant_meta[col] = (fmt, lo, hi)
            formats.append(fmt)
        else:
            formats.append(_pick_storage_format(df[col]))

    # ---- Optional reference .cz (row-aligned probe metadata) -------------
    # pos first, then probe id and the remaining manifest columns (chrom
    # is the chunk key). The manifest file name goes into the header message.
    msg_obj = {'source': 'array2cz'}
    if quant_meta:
        msg_obj['quant'] = {c: list(v) for c, v in quant_meta.items()}
    if output_reference is not None:
        output_reference = os.path.abspath(os.path.expanduser(output_reference))
        _write_reference_cz(output_reference, manifest, chrom_col,
                            ref_cols, chrom_groups,
                            message=manifest_name or 'array2cz_ref',
                            sort_col=sort_col, delta_cols=delta_cols)
        msg_obj['reference'] = output_reference
    msg_str = json.dumps(msg_obj)

    # ---- One pass per sample → per-sample .cz ----------------------------
    out_paths = []
    for sample_id, sub in df.groupby(sample_col, sort=False):
        out_path = os.path.join(output_dir, f"{sample_id}{ext}")
        if os.path.exists(out_path) and not overwrite:
            out_paths.append(out_path)
            continue
        # Scatter sub into manifest order. Probes missing for this sample
        # become NaN (float) / 0 (int) — surfaced via ``fillna``.
        sub = sub.set_index(probe_col)
        if sub.index.has_duplicates:
            dups = sub.index[sub.index.duplicated()].unique()[:5].tolist()
            raise ValueError(
                f"sample {sample_id!r} has duplicated probe ids, e.g. {dups}")
        unknown = sub.index.difference(manifest[probe_col])
        if len(unknown):
            raise ValueError(
                f"sample {sample_id!r} references {len(unknown)} probe(s) not "
                f"in manifest, e.g. {unknown[:5].tolist()}")
        # reindex (not .loc) so probes absent from this sample become NaN
        # instead of raising KeyError.
        sub = sub.reindex(manifest[probe_col].values)[list(value_cols)]

        # Apply quantization where configured. Always produce the storage
        # numpy dtype so later struct packing matches ``formats`` exactly.
        out_df = pd.DataFrame(index=sub.index)
        for col, fmt in zip(value_cols, formats):
            vals = sub[col].values
            if col in quant_meta:
                _, lo, hi = quant_meta[col]
                out_df[col] = quantize_uniform(np.nan_to_num(vals, nan=lo),
                                               lo, hi, bits=quantize_bits)
            else:
                if fmt[-1] in 'BHILQbhilq':
                    # Missing probes of an integer column are stored as 0.
                    vals = np.nan_to_num(np.asarray(vals, dtype=np.float64),
                                         nan=0.0).astype(np.int64)
                out_df[col] = vals

        writer = Writer(out_path, formats=formats, columns=list(value_cols),
                        chunk_dims=[chrom_col], message=msg_str)
        for chrom, mf_chrom in chrom_groups:
            chrom_idx = manifest_probe_to_pos.loc[mf_chrom[probe_col].values].values
            chrom_df = out_df.iloc[chrom_idx]
            for data in _iter_struct_records(chrom_df, formats):
                if data:
                    writer.write_chunk(data, [chrom])
        writer.close()
        out_paths.append(out_path)
    return out_paths


def _write_reference_cz(output, manifest, chrom_col, extra_cols, chrom_groups,
                        message='array2cz_ref', sort_col=False, delta_cols=()):
    """Write the manifest as a row-aligned reference .cz.

    ``message`` (typically the manifest file name) is stored in the
    header ``message`` field. ``sort_col`` (a column name, or ``False``)
    and ``delta_cols`` (column names) are forwarded to
    :class:`cytozip.cz.Writer`; both must be integer-format columns and
    ``sort_col`` must be sorted within every chunk.
    """
    from .cz import _INTEGER_FMTS, _NP_FMT_MAP
    output = os.path.abspath(os.path.expanduser(output))
    # Pick a struct format per extra column. Strings → '<N>s' with the
    # column-wide max byte length so we can pack with numpy structured.
    formats = []
    for col in extra_cols:
        s = manifest[col]
        if pd.api.types.is_numeric_dtype(s):
            formats.append(_pick_storage_format(s))
        else:
            # Treat as bytes; max length sets fixed width.
            max_len = int(s.astype(str).str.encode('utf-8').map(len).max() or 1)
            formats.append(f"{max_len}s")
    fmt_of = dict(zip(extra_cols, formats))
    for col in [sort_col] * (sort_col is not False) + list(delta_cols):
        if col not in fmt_of or fmt_of[col][-1] not in _INTEGER_FMTS:
            raise ValueError(
                f"reference column {col!r} must be an integer column to be "
                f"used as sort_col / delta_cols (got format "
                f"{fmt_of.get(col)!r}; a float 'pos' usually means missing "
                f"positions in the manifest)")

    writer = Writer(output, formats=formats, columns=list(extra_cols),
                    chunk_dims=[chrom_col], message=str(message),
                    sort_col=sort_col if sort_col is not False else False,
                    delta_cols=list(delta_cols) or None)
    # Packed (unaligned) structured dtype == struct '<' + formats layout;
    # 'Ns' fields are NUL-padded fixed-width bytes, like struct.pack.
    np_dt = np.dtype([
        (col, f'S{int(fmt[:-1])}' if fmt.endswith('s') else _NP_FMT_MAP[fmt])
        for col, fmt in zip(extra_cols, formats)])
    for chrom, mf_chrom in chrom_groups:
        if len(mf_chrom) == 0:
            continue
        arr = np.empty(len(mf_chrom), dtype=np_dt)
        for col, fmt in zip(extra_cols, formats):
            if fmt.endswith('s'):
                n = int(fmt[:-1])
                arr[col] = [str(v).encode('utf-8')[:n]
                            for v in mf_chrom[col].tolist()]
            else:
                arr[col] = mf_chrom[col].to_numpy()
        writer.write_chunk(arr.tobytes(), [chrom])
    writer.close()
