#!/usr/bin/env python
"""
cz.py — Core module for the cytozip (ChunkZIP) binary format.

The .cz file format is a columnar, chunk-based binary format designed for
efficient storage and random access of large tabular data (e.g., DNA
methylation allc tables).  The format is inspired by BGZF (blocked gzip)
but uses a two-level hierarchy:

  File layout:
    [Header] [Chunk 0] [Chunk 1] ... [Chunk N] [ChunkIndex] [EOF marker]

  - Header:  magic, version, total_size, message, column formats/names,
             chunk_key names.
  - Chunk:   A sequence of independently compressed *blocks* that share
             the same chunk_key values (e.g., one chromosome).
             Each block is at most 256 KiB - 1 bytes of raw data, compressed
             with raw DEFLATE.
  - Chunk tail:  Appended after the last block of a chunk; stores
             total uncompressed length, number of blocks, per-block
             virtual offsets, and chunk_key values.
  - Chunk index:  Written at end-of-file before the EOF marker so that
             remote/HTTP readers can locate chunks in O(1) without
             scanning the whole file.
  - EOF marker: 28-byte sentinel (borrowed from BGZF EOF).

Virtual offsets
---------------
A virtual offset encodes both the physical file position of a block and
the byte offset within the decompressed block data, packed into a single
64-bit integer:  (block_start << 16) | within_block_offset.
This allows O(1) random access to any record.

"""
import glob
import io
import os, sys
import re
import struct
import zlib
import bisect
import collections
import mmap
from builtins import open as _open
import gzip
from loguru import logger


# ---------------------------------------------------------------------------
# Lazy imports for numpy and pandas — deferred until first access so that
# ``import cytozip`` and simple CLI commands stay fast (~1 s instead of ~10 s).
# ---------------------------------------------------------------------------
class _LazyModule:
	"""Proxy that defers ``import`` until the first attribute access,
	then replaces itself in *globals()* with the real module."""
	__slots__ = ('_name', '_alias')
	def __init__(self, name, alias):
		self._name = name
		self._alias = alias
	def __getattr__(self, attr):
		import importlib
		mod = importlib.import_module(self._name)
		globals()[self._alias] = mod
		return getattr(mod, attr)

np = _LazyModule('numpy', 'np')
pd = _LazyModule('pandas', 'pd')

# ---------------------------------------------------------------------------
# Binary format constants
# ---------------------------------------------------------------------------
_cz_magic = b'CZIP'              # 4-byte file magic identifying a .cz file
_block_magic = b"CB"              # 2-byte magic at the start of each block
_chunk_magic = b"CC"              # 2-byte magic at the start of each chunk
# Maximum uncompressed block size. 256 KiB chosen empirically
# (tests/bench_block_size.py): point queries (`pos2id`) are 4× faster vs
# 1 MiB while compression ratio is within 0.6% (DEFLATE's 32 KiB window
# saturates compression at 256 KiB), and multi-threaded inflate gets more
# blocks per chunk. The hard upper bound is set by the within-block offset
# width in virtual offsets (see _VO_OFFSET_BITS).
_BLOCK_MAX_LEN = (1 << 18) - 1    # 256 KiB - 1
# Virtual offset packing: high 44 bits = compressed-block file offset,
# low 20 bits = byte offset within the decompressed block.
_VO_OFFSET_BITS = 20
_VO_OFFSET_MASK = (1 << _VO_OFFSET_BITS) - 1  # 0xFFFFF
# Block on-disk layout: magic(2) + bsize(uint32) + deflate(bsize-10)
# + data_len(uint32). The 4-byte size fields permit blocks up to 4 GiB
# in principle (we cap at _BLOCK_MAX_LEN+a bit for safety).
_BLOCK_HEADER_TRAILER_BYTES = 10  # magic(2) + bsize(4) + data_len(4)
# 28-byte BGZF-style EOF marker written at the end of every .cz file.
_cz_eof = b"\x1f\x8b\x08\x04\x00\x00\x00\x00\x00\xff\x06\x00CZ\x02\x00\x1b\x00\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00"
_chunk_index_magic = b"CZIX"      # 4-byte magic for the chunk index section
# Open-time read sizes. Every read is a syscall (or an HTTP request), and on
# network / parallel file systems (GPFS, Lustre) each small read costs ~1 ms,
# so the header and the tail CZIX are slurped with one read each and parsed
# from memory; longer headers / huge indexes transparently fall back to more
# reads.
_HEADER_READ = 8 * 1024
_CZIX_TAIL_READ = 64 * 1024
# Largest block range fetched with a single read by _load_blocks_span
# (64 blocks = 16 MiB decompressed, a few MiB compressed).
_SPAN_MAX_BLOCKS = 64
# Bound of the per-Reader chunk-tail LRU (block-offset tables, ~4 KB each as
# numpy arrays): 64k entries covers a 12k-cell cohort x 5 chromosomes.
_TAIL_CACHE_MAX = 1 << 16


def _as_int_list(x):
	"""Python ``int`` list from a numpy array / list / None (chunk tails are
	cached as numpy arrays; the block-table consumers want plain ints)."""
	if x is None:
		return []
	if hasattr(x, 'tolist'):
		return x.tolist()
	return list(x)

# Integer struct format characters (used to validate sort_col choice).
_INTEGER_FMTS = set("bBhHiIlLqQ")
# Sentinel byte written to the header when no sort column is configured.
_NO_SORT_COL = 0xFF

# Per-column storage encoding codes (header-encoded).
# Default is RAW (record stored as-is). DELTA stores within-block differences
# so that strictly-monotonic integer columns (e.g. genomic positions) compress
# far better after DEFLATE. Decoding requires a single numpy ``cumsum`` per
# delta column per block.
_ENC_RAW = 0x00
_ENC_DELTA = 0x01

# Map struct format characters to little-endian numpy dtypes. Used for the
# in-place delta encode/decode transform via a structured-dtype view of the
# block buffer. String/byte formats are represented as opaque byte arrays
# ('V{n}') so the structured dtype still tiles the full record width.
_NP_FMT_MAP = {
	'B': '<u1', 'b': '<i1', 'H': '<u2', 'h': '<i2',
	'I': '<u4', 'i': '<i4', 'L': '<u4', 'l': '<i4',
	'Q': '<u8', 'q': '<i8', 'f': '<f4', 'd': '<f8',
}

def _build_record_dtype(formats):
	"""Build a numpy structured dtype that tiles one full record.

	Non-numeric fields (bytes, 's'/'c') become opaque ``V{n}`` blobs so the
	structured view still slices every record into its per-column fields
	and can be serialised back with ``arr.tobytes()`` unchanged.
	"""
	fields = []
	for i, fmt in enumerate(formats):
		if fmt[-1] in _NP_FMT_MAP:
			fields.append((f'f{i}', _NP_FMT_MAP[fmt[-1]]))
		else:
			fields.append((f'f{i}', f'V{struct.calcsize(fmt)}'))
	return np.dtype(fields)

# Pre-created Struct objects for frequently used format strings.
# Using Struct.unpack/pack avoids re-parsing the format string on every call.
_struct_B = struct.Struct("<B")   # unsigned byte
_struct_H = struct.Struct("<H")   # unsigned short
_struct_I = struct.Struct("<I")   # unsigned int (4 bytes; block sizes)
_struct_Q = struct.Struct("<Q")   # unsigned long long
_struct_f = struct.Struct("<f")   # float
_struct_4s = struct.Struct("<4s") # 4-byte string (magic)
_struct_2Q = struct.Struct("<2Q") # two unsigned long longs (chunk tail header)
_struct_4Q = struct.Struct("<4Q") # four unsigned long longs (chunk index entry)

# Dynamically import the package version produced by setuptools_scm.
try:
	from ._version import version as _version
except Exception:
	_version = "0.0.0"

# ---------------------------------------------------------------------------
# Lazy Cython accelerators
# ---------------------------------------------------------------------------
# Loading ``cytozip.cz_accel`` (a compiled Cython extension linked against
# libdeflate) costs ~65 ms at cold start.  Deferring it until a Reader or
# Writer actually needs a fast path lets lightweight subcommands such as
# ``czip header`` / ``czip summary`` start in ~60 ms instead of ~130 ms.
# All ``_c_*`` names are bound to ``None`` up front and swapped in by
# :func:`_ensure_cz_accel` on first use.  Every caller already checks
# ``if _c_xxx is not None`` before dispatching, so no additional guards
# are required.

_CZ_ACCEL_LOADED = False
_c_load_bcz_block = None
_c_compress_block = None
_c_compress_blocks_parallel = None
_c_parse_blocks_buffer = None
_c_unpack_records = None
_c_read = None
_c_readline = None
_c_pos2id = None
_c_read_1record = None
_c_seek_and_read_1record = None
_c_query_regions = None
_c_query_regions_flat = None
_c_write_chunk_tail = None
_c_pack_records = None
_c_pack_records_fast = None
_c_fetch_chunk = None
_c_get_records_by_ids = None
_c_block_first_values = None
_c_extract_c_positions = None
_c_write_c_records = None
_c_parse_czix = None
_c_delta_encode_block = None
_c_delta_decode_block = None
_c_parse_tab_lines_int = None
_c_parse_tocz_int_slab = None


def _parse_chrom_whitelist(chroms):
	"""Normalize a ``chroms`` argument into a set of chromosome names or None.

	Accepts:

	* ``None`` -> ``None`` (no restriction).
	* list / tuple / set of names -> a set of ``str``.
	* a path to a chrom-size / ``.fai`` file (or any text file whose first
	whitespace-separated column is the chromosome name) -> that column.
	* a comma-separated string ``'chr1,chr2'`` -> the listed names.
	* a single chromosome name -> ``{name}``.
	"""
	if chroms is None:
		return None
	if isinstance(chroms, (list, tuple, set)):
		return {str(c) for c in chroms}
	if isinstance(chroms, str):
		path = os.path.abspath(os.path.expanduser(chroms))
		if os.path.exists(path):
			names = set()
			# builtin open: the bare name is shadowed by cytozip.open() below
			with _open(path) as fh:
				for line in fh:
					line = line.strip()
					if line:
						names.add(line.split()[0])
			return names
		if "," in chroms:
			return {c for c in chroms.split(",") if c}
		return {chroms}
	raise TypeError(
		f"chroms must be None, a list/tuple/set, or a str; got {type(chroms)}")


def _mc_cov_columns(columns, mc_col=None, cov_col=None):
	"""Resolve the ``mc`` / ``cov`` column names of a ``.cz`` header: an int
	is a 0-based column index, ``None`` defaults to the first / last column."""
	def _pick(c, default):
		return default if c is None else (columns[c] if isinstance(c, int) else c)
	return _pick(mc_col, columns[0]), _pick(cov_col, columns[-1])


def _ensure_cz_accel():
	"""Import :mod:`cytozip.cz_accel` on first call and publish its
	functions as module globals.  Subsequent calls are a single boolean
	check (<100 ns).
	"""
	global _CZ_ACCEL_LOADED
	if _CZ_ACCEL_LOADED:
		return
	_CZ_ACCEL_LOADED = True
	try:
		from . import cz_accel as _a
	except Exception:
		logger.warning(
			"Cython accelerated functions not available, "
			"falling back to pure-Python implementations")
		return
	g = globals()
	g['_c_load_bcz_block'] = getattr(_a, 'load_bcz_block', None)
	g['_c_compress_block'] = getattr(_a, 'compress_block', None)
	g['_c_compress_blocks_parallel'] = getattr(_a, 'c_compress_blocks_parallel', None)
	g['_c_parse_blocks_buffer'] = getattr(_a, 'c_parse_blocks_buffer', None)
	g['_c_unpack_records'] = getattr(_a, 'unpack_records', None)
	# Rebind the public dispatcher so callers transparently use the
	# Cython implementation. Without this the module-level binding
	# (line ~340 below) stays pinned to the pure-Python fallback because
	# it was assigned at import time, before this lazy-load ran.
	if g['_c_load_bcz_block'] is not None:
		g['_load_bcz_block'] = g['_c_load_bcz_block']
	for _n in (
		'c_read', 'c_readline', 'c_pos2id', 'c_read_1record',
		'c_seek_and_read_1record', 'c_query_regions', 'c_query_regions_flat',
		'c_write_chunk_tail', 'c_pack_records', 'c_pack_records_fast',
		'c_fetch_chunk', 'c_get_records_by_ids', 'c_block_first_values',
		'c_extract_c_positions', 'c_write_c_records', 'c_parse_czix',
		'c_delta_encode_block', 'c_delta_decode_block', 'c_parse_tab_lines_int',
		'c_parse_tocz_int_slab',
	):
		g['_' + _n] = getattr(_a, _n, None)

def _pin_openmp_in_forked_child():
	"""``os.register_at_fork`` hook: cap the OpenMP threads of every cytozip
	Cython kernel to ``CYTOZIP_FORK_THREADS`` (default 1) in a forked child.

	libgomp is not fork-safe: a child forked from a process whose OpenMP
	thread pool is already live (any earlier multi-threaded inflate /
	deflate / DMR permutation test in the parent) deadlocks on its first
	multi-threaded parallel region. Pinning to one thread keeps the kernels
	on their serial paths, and also stops ``jobs`` workers from running
	``4 * jobs`` threads. Only modules already imported are touched.
	"""
	import sys
	try:
		n = max(1, int(os.environ.get("CYTOZIP_FORK_THREADS", "1")))
	except ValueError:
		n = 1
	acc = sys.modules.get("cytozip.cz_accel")
	if acc is not None:
		for name in ("set_inflate_threads", "set_deflate_threads"):
			f = getattr(acc, name, None)
			if f is not None:
				try:
					f(n)
				except Exception:
					pass
	dacc = sys.modules.get("cytozip.dmr_accel")
	if dacc is not None:
		f = getattr(dacc, "set_max_threads", None)
		if f is not None:
			try:
				f(n)
			except Exception:
				pass


if hasattr(os, "register_at_fork"):
	os.register_at_fork(after_in_child=_pin_openmp_in_forked_child)


def dtype_func(fmt_char):
	"""Return a type-casting function for a given struct format character.

	For float formats ('f', 'd') returns ``float``.
	For string formats ('s', 'c') returns a function converting str -> bytes.
	For integer formats returns a function that clamps values to the maximum
	representable value of the format (e.g. 255 for 'B', 65535 for 'H').
	"""
	if fmt_char in ['f', 'd']:
		return float

	def str2byte(x):
		return bytes(str(x), 'utf-8')

	if fmt_char in ['s', 'c']:
		return str2byte
	# Integer types: compute the maximum value this format can hold.
	size = struct.calcsize(fmt_char)
	max_val = 2 ** (size * 8) - 1  # e.g. 'B' -> 255, 'H' -> 65535, 'I' -> 2^32-1

	def int_func(i):
		i = int(i)
		if i <= max_val:
			return i
		else:
			return max_val  # clamp to max

	return int_func

# ==========================================================
def get_dtfuncs(formats, tobytes=True):
	"""Build a list of type-casting functions matching the given struct formats.

	Parameters
	----------
	formats : list of str
		Struct format strings (e.g. ['H', '3s', 'I']).
	tobytes : bool
		If True (default), string formats 's'/'c' produce bytes;
		if False they produce str.

	Returns
	-------
	list of callables, one per format.
	"""
	dtype_map = {f: dtype_func(f[-1]) for f in formats}
	if not tobytes:
		dtype_map['s'] = str
		dtype_map['c'] = str
	return [dtype_map[t] for t in formats]


# ==========================================================
def make_virtual_offset(block_start_offset, within_block_offset):
	"""Encode a (block_start, within_block) pair into a 64-bit virtual offset.

	Layout: high (64 - _VO_OFFSET_BITS) bits hold the physical file
	offset of the compressed block; low ``_VO_OFFSET_BITS`` bits hold the
	byte offset within the *decompressed* block data. Default 44+20
	(files up to 16 TiB, blocks up to 1 MiB worth of address space).
	"""
	if within_block_offset < 0 or within_block_offset > _VO_OFFSET_MASK:
		raise ValueError(
			"Require 0 <= within_block_offset <= 2**%i-1, got %i" % (
				_VO_OFFSET_BITS, within_block_offset)
		)
	if block_start_offset < 0 or block_start_offset >= (1 << (64 - _VO_OFFSET_BITS)):
		raise ValueError(
			"Require 0 <= block_start_offset < 2**%i, got %i" % (
				64 - _VO_OFFSET_BITS, block_start_offset)
		)
	return (block_start_offset << _VO_OFFSET_BITS) | within_block_offset


# ==========================================================
# ==========================================================
def SummaryBczBlocks(handle):
	"""Iterate over all blocks in the file, yielding per-block summary info.

	Yields
	------
	start_offset : int
		Physical file position of the block.
	block_length : int
		Total compressed block size (bytes on disk).
	data_start : int
		Cumulative decompressed data offset (byte position
		within the chunk's decompressed stream).
	data_len : int
		Decompressed data length for this block.
	"""
	if isinstance(handle, Reader):
		raise TypeError("Function BczBlocks expects a binary handle")
	data_start = 0
	while True:
		start_offset = handle.tell()
		try:
			block_length, data_len = _load_bcz_block(handle)
		except StopIteration:
			break
		yield start_offset, block_length, data_start, data_len
		data_start += data_len

# ==========================================================
def _py_load_bcz_block(handle, decompress=False):
	"""Pure-Python fallback for reading a single BCZ block from *handle*.

	Block layout on disk:
	  [magic 2B] [block_size uint32 4B] [deflate_data (block_size-10)B]
	  [data_len uint32 4B]

	Parameters
	----------
	decompress : bool
		If True, decompress the deflate payload and return the raw bytes;
		otherwise, just skip ahead and return the uncompressed length.

	Returns
	-------
	(block_size, data_or_data_len)

	Raises
	------
	StopIteration  when EOF or a non-block magic is encountered.
	"""
	magic = handle.read(2)
	if not magic or magic != _block_magic:  # next chunk or EOF
		raise StopIteration
	block_size = _struct_I.unpack(handle.read(4))[0]
	if decompress:
		deflate_size = block_size - _BLOCK_HEADER_TRAILER_BYTES
		d = zlib.decompressobj(-15)
		data = d.decompress(handle.read(deflate_size)) + d.flush()
		data_len = _struct_I.unpack(handle.read(4))[0]
		return block_size, data
	else:
		handle.seek(block_size - _BLOCK_HEADER_TRAILER_BYTES, 1)
		data_len = _struct_I.unpack(handle.read(4))[0]
		return block_size, data_len

# Use accelerated loader if available, otherwise use Python fallback.
_load_bcz_block = _c_load_bcz_block if _c_load_bcz_block is not None else _py_load_bcz_block

# ==========================================================
def open1(infile):
	"""Open a text file or gzip file for line-by-line reading.

	If *infile* is already a file-like object (has ``readline``), return
	it as-is.  Otherwise open the path, auto-detecting gzip by the
	``.gz`` extension.
	"""
	if hasattr(infile, 'readline'):
		return infile
	if infile.endswith('.gz'):
		f = gzip.open(infile, 'rb')
	else:
		# Use the builtin open (``_open``); the bare name ``open`` is
		# shadowed at module scope by cytozip's own ``open()`` (which
		# returns a Reader), so it must not be used to read text input.
		f = _open(infile, 'r')
	return f

# ==========================================================
# Integer struct format characters eligible for the vectorized ingestion
# fast path. Float / string columns route through the per-row fallback.
_INT_FMT_CHARS = frozenset("BbHhIiLlQq")


def _all_int_usecol_formats(formats):
	"""True if every usecol format is an integer type (fast-path eligible)."""
	return bool(formats) and all(f[-1] in _INT_FMT_CHARS for f in formats)


def _scale_mc_cov_arrays(arrays, mc_ci, cov_ci, cov_cap):
	"""Cap ``cov`` to ``cov_cap`` and scale ``mc`` by ``cap/cov`` to keep mc/cov.

	Operates on the parsed (unclipped) per-column integer arrays, returning the
	same list with the mc/cov entries replaced by scaled int64 arrays. Only the
	positions where cov exceeds the cap are touched, so it is ~free when nothing
	overflows. Preserves the methylation fraction under saturation instead of
	clipping mc/cov independently (see :func:`cytozip.allc.allc2cz`).
	"""
	cov = np.asarray(arrays[cov_ci])
	over = cov > cov_cap
	if over.any():
		mc = np.asarray(arrays[mc_ci]).astype(np.int64, copy=True)
		cov = cov.astype(np.int64, copy=True)
		ratio = cov_cap / cov[over].astype(np.float64)
		mc[over] = np.rint(mc[over] * ratio).astype(np.int64)
		cov[over] = cov_cap
		arrays[mc_ci] = mc
		arrays[cov_ci] = cov
	return arrays


def _scale_mc_cov_pair(mc, cov, cov_cap):
	"""Cap ``cov`` to ``cov_cap`` and scale ``mc`` by ``cap/cov`` in place.

	``mc`` / ``cov`` are integer numpy arrays sharing a length (e.g. summed
	pseudobulk counts). Only the ``cov > cov_cap`` subset is touched, so it is
	~free when nothing overflows. Preserves the methylation fraction under
	saturation instead of clipping mc/cov independently. Returns ``(mc, cov)``.
	"""
	over = cov > cov_cap
	if over.any():
		ratio = cov_cap / cov[over].astype(np.float64)
		mc[over] = np.rint(mc[over] * ratio).astype(mc.dtype)
		cov[over] = cov_cap
	return mc, cov


def _int_slab_parser(f, formats, sep, usecols, key_cols, batch_size,
					 read_size=8 * 1024 * 1024, scale_pair=None):
	"""Vectorized all-integer ingestion: read the input in large byte slabs,
	parse + group by ``key_cols`` in a single C scan, and yield
	``(packed_bytes, dims)`` segments.

	Replaces the per-line ``split`` + per-field type-cast + list append of
	the pure-Python parsers. Values are clipped to each column's struct dtype
	range (matching the old ``int_func`` clamp) via a single vectorized
	``np.clip`` per column, so the emitted bytes are identical to the per-row
	path for valid (non-negative, in-range) input.

	Consecutive segments that share the same ``dims`` across slab boundaries
	simply append to the same chunk (``write_chunk`` only flushes on a dims
	change), so no cross-slab carry state is needed.
	"""
	sep_byte = ord(sep)
	dts = [np.dtype(_NP_FMT_MAP[fmt[-1]]) for fmt in formats]
	bounds = [(np.iinfo(dt).min, np.iinfo(dt).max) for dt in dts]
	rec_dtype = np.dtype([(f'f{i}', dts[i]) for i in range(len(formats))])
	n_use = len(usecols)
	usecols = list(usecols)
	key_cols = list(key_cols)

	def _emit(slab_bytes):
		arrays, runs = _c_parse_tocz_int_slab(slab_bytes, usecols, key_cols,
											  sep_byte)
		# Fraction-preserving overflow: scale mc when cov is capped.
		if scale_pair is not None:
			arrays = _scale_mc_cov_arrays(
				list(arrays), scale_pair[0], scale_pair[1],
				bounds[scale_pair[1]][1])
		# One structured array per slab (each column clipped once over the
		# whole slab) and zero-copy byte views per key run; write_chunk
		# copies the view straight into its block buffer.
		n_rows = len(arrays[0]) if n_use else 0
		out = np.empty(n_rows, dtype=rec_dtype)
		for j in range(n_use):
			lo, hi = bounds[j]
			out[f'f{j}'] = np.clip(arrays[j][:n_rows], lo, hi)
		raw = out.view(np.uint8)
		isz = rec_dtype.itemsize
		for dims, s, e in runs:
			yield memoryview(raw[s * isz:e * isz]), list(dims)

	leftover = b""
	while True:
		chunk = f.read(read_size)
		if not chunk:
			break
		if isinstance(chunk, str):
			chunk = chunk.encode('utf-8')
		buf = leftover + chunk if leftover else chunk
		nl = buf.rfind(b"\n")
		if nl == -1:
			leftover = buf
			continue
		yield from _emit(buf[:nl + 1])
		leftover = buf[nl + 1:]
	if leftover:
		yield from _emit(leftover)


# ==========================================================
def _gz_input_parser(infile, formats, sep='\t', usecols=[1,4,5], key_cols=[0],
					 batch_size=5000, scale_pair=None):
	"""Parse a gzip-compressed text file into chunks.

	Similar to ``_text_input_parser`` but handles ``.gz`` byte decoding.
	When every usecol is an integer format the C ``_int_slab_parser`` fast
	path is used (yielding packed bytes); otherwise the per-row fallback
	yields ``(DataFrame, dims)``. Each yielded segment shares the same
	chunk_key values (e.g., same chromosome).
	"""
	f = open1(infile)
	_ensure_cz_accel()
	if (_c_parse_tocz_int_slab is not None and len(sep) == 1
			and _all_int_usecol_formats(formats)):
		try:
			yield from _int_slab_parser(f, formats, sep, usecols, key_cols,
										batch_size, scale_pair=scale_pair)
		finally:
			f.close()
		return
	data, i, prev_dims = [], 0, None
	dtfuncs = get_dtfuncs(formats)
	line = f.readline()
	while line:
		line = line.decode('utf-8')
		values = line.rstrip('\n').split(sep)
		dims = [values[i] for i in key_cols]
		if dims != prev_dims:  # a new dim (chrom), for example, chr1 -> chr2
			if len(data) > 0:  # write rest data of chr1
				yield pd.DataFrame(data, columns=usecols), prev_dims
				data, i = [], 0
			prev_dims = dims
		if i >= batch_size:  # dims are the same, but reach batch_size
			yield pd.DataFrame(data, columns=usecols), prev_dims
			data, i = [], 0
		data.append([func(v) for v, func in zip([values[i] for i in usecols],
												dtfuncs)])
		line = f.readline()
		i += 1
	f.close()
	if len(data) > 0:
		yield pd.DataFrame(data, columns=usecols), prev_dims

# ==========================================================
def _text_input_parser(infile,formats,sep='\t',usecols=[1,4,5],key_cols=[0],
					   batch_size=5000, scale_pair=None):
	"""
	Parse text input file (txt, csv, tsv and so on.) into chunks, every chunk has
	the same key_cols (for example, chromosomes).

	Parameters
	----------
	infile : path
		input file path or sys.stdin.buffer
	formats : list
		list of formats to pack into .cz file.
	sep :str
	usecols :list
		0-based column indices in the input file to pack into the .cz file.
	key_cols : list
		0-based column indices used as chunk_dims (chunk keys), default [0].
	batch_size :int

	Returns
	-------
	a generator, each element is a tuple, first element of tuple is a dataframe
	 (header names is usecols),second element is the dims,
	in each dataframe, the dim are the same.

	"""
	# cdef int i, N
	f = open1(infile)
	_ensure_cz_accel()
	if (_c_parse_tocz_int_slab is not None and len(sep) == 1
			and _all_int_usecol_formats(formats)):
		try:
			yield from _int_slab_parser(f, formats, sep, usecols, key_cols,
										batch_size, scale_pair=scale_pair)
		finally:
			f.close()
		return
	data, i, prev_dims = [], 0, None
	dtfuncs = get_dtfuncs(formats)
	line = f.readline()
	while line:
		values = line.rstrip('\n').split(sep)
		dims = [values[i] for i in key_cols]
		if dims != prev_dims:  # a new dim (chrom), for example, chr1 -> chr2
			if len(data) > 0:  # write rest data of chr1
				yield pd.DataFrame(data, columns=usecols), prev_dims
				data, i = [], 0
			prev_dims = dims
		if i >= batch_size:  # dims are the same, but reach batch_size
			yield pd.DataFrame(data, columns=usecols), prev_dims
			data, i = [], 0
		data.append([func(values[i]) for i, func in zip(usecols, dtfuncs)])
		line = f.readline()
		i += 1
	f.close()
	if len(data) > 0:
		yield pd.DataFrame(data, columns=usecols), prev_dims


# ==========================================================
def _input_parser(infile, formats, sep='\t', usecols=[1, 4, 5], key_cols=[0],
				  batch_size=5000, scale_pair=None):
	"""Dispatch to gz or text parser based on whether *infile* is gzip-compressed."""
	if hasattr(infile, 'readline'):
		yield from _text_input_parser(infile, formats, sep, usecols, key_cols,
									  batch_size, scale_pair=scale_pair)
	elif infile.endswith('.gz'):
		yield from _gz_input_parser(infile, formats, sep, usecols, key_cols,
									batch_size, scale_pair=scale_pair)
	else:
		yield from _text_input_parser(infile, formats, sep, usecols, key_cols,
									  batch_size, scale_pair=scale_pair)


# ==========================================================
class RemoteFile:
	"""File-like object backed by HTTP Range requests with read-ahead caching.

	Implements read(), seek(), tell(), close() so it can be used as a drop-in
	replacement for a local binary file handle in Reader.

	Parameters
	----------
	url : str
		HTTP or HTTPS URL to the file.
	cache_size : int
		Read-ahead cache size in bytes (default 2MB). Each HTTP request
		fetches at least this many bytes to reduce request count.
	session : requests.Session, optional
		A pre-configured ``requests.Session`` to use for all HTTP calls.
		If *None* (default), a new session is created automatically with
		browser-like headers.  For servers that require cookies or special
		auth (e.g. Figshare), construct a ``requests.Session``, set up the
		necessary headers/cookies, and pass it here.  Example for Figshare::

		    import requests
		    session = requests.Session()
		    session.headers.update({
		        "User-Agent": "Mozilla/5.0 ...",
		        "Referer": "https://figshare.com/",
		        "Accept": "*/*",
		    })
		    session.get("https://figshare.com")  # acquire cookies
		    rf = RemoteFile(url, session=session)
	"""

	def __init__(self, url, cache_size=2 * 1024 * 1024, session=None):
		import requests
		self.url = url
		self._pos = 0
		self._cache_size = cache_size
		self._cache_start = -1
		self._cache = b""
		# Extra cached spans filled by prefetch_multi() (multi-range
		# requests); consulted by read() before the read-ahead window.
		self._segments = []
		self._closed = False
		if session is not None:
			self._session = session
		else:
			self._session = requests.Session()
			self._session.headers.update({
				"User-Agent": (
					"Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
					"AppleWebKit/537.36 (KHTML, like Gecko) "
					"Chrome/120.0.0.0 Safari/537.36"
				),
				"Accept": "*/*",
				"Accept-Language": "en-US,en;q=0.9",
			})

		# Build a reusable headers template for Range requests so we don't
		# reconstruct the same set on every read(). This improves performance
		# when performing many small range fetches.
		self._range_headers_template = {}
		for h in ('User-Agent', 'Referer', 'Accept', 'Accept-Language', 'Authorization', 'X-Requested-With'):
			if h in self._session.headers:
				self._range_headers_template[h] = self._session.headers[h]
		if 'Accept-Language' not in self._range_headers_template:
			self._range_headers_template['Accept-Language'] = 'en-US,en;q=0.9'
		# HEAD request to get file size. Some servers (eg. behind WAF) may
		# return a 202/challenge or omit Content-Length for HEAD — in that
		# case fall back to a small Range GET to probe for Content-Range or
		# Content-Length.
		resp = self._session.head(url, allow_redirects=True)
		cl = resp.headers.get('Content-Length')
		if cl is None or resp.status_code == 202:
			# Try a minimal range request to obtain total size from
			# Content-Range: 'bytes 0-0/12345' or Content-Length headers.
			# Build probe headers without mutating user session headers. Ensure
			# Accept-Language is present for better chance to bypass simple
			# checks (some servers treat requests without it differently).
			probe_headers = self._range_headers_template.copy()
			probe_headers['Range'] = 'bytes=0-0'
			rg = self._session.get(url, headers=probe_headers, allow_redirects=True)
			# If server still responds with a challenge (202) raise a clear error
			if rg.status_code == 202:
				raise ValueError(
					"Server returned 202/Challenge for %s; try supplying a session "
					"with browser cookies or use a browser-based fetch." % url)
			cr = rg.headers.get('Content-Range')
			if cr and '/' in cr:
				try:
					self._size = int(cr.split('/')[-1])
				except Exception:
					pass
			else:
				cl2 = rg.headers.get('Content-Length')
				if cl2:
					self._size = int(cl2)
			# If still not found, raise
			if not hasattr(self, '_size'):
				raise ValueError(
					"Server did not return Content-Length or Content-Range for %s" % url)
		else:
			self._size = int(cl)

	def _check_open(self):
		if self._closed:
			raise ValueError("I/O operation on closed RemoteFile")

	def read(self, size=-1):
		"""Read *size* bytes at the current position via a cached HTTP Range request."""
		self._check_open()
		if size == 0:
			return b""
		if size < 0:
			size = self._size - self._pos
		if size <= 0:
			return b""
		# Check cache hit
		if self._cache_start >= 0:
			cache_end = self._cache_start + len(self._cache)
			if self._cache_start <= self._pos and self._pos + size <= cache_end:
				offset = self._pos - self._cache_start
				self._pos += size
				return self._cache[offset:offset + size]
		for s0, data in self._segments:
			if s0 <= self._pos and self._pos + size <= s0 + len(data):
				o = self._pos - s0
				self._pos += size
				return data[o:o + size]
		# Cache miss: fetch from remote with read-ahead
		fetch_size = max(size, self._cache_size)
		start = self._pos
		end = min(start + fetch_size - 1, self._size - 1)
		# Near end of file: extend backward to fill cache (so chunk index
		# + index_offset + EOF are fetched in a single request)
		if end - start + 1 < fetch_size:
			start = max(0, end - fetch_size + 1)
		# Build Range headers and copy helpful session headers so the
		# request resembles a normal browser request. Some servers (e.g.
		# Figshare/WAF) require specific headers to be present for Range
		# requests to succeed.
		# Reuse the cached headers template and only set the Range value.
		headers = self._range_headers_template.copy()
		headers['Range'] = 'bytes=%d-%d' % (start, end)
		resp = self._session.get(self.url, headers=headers, allow_redirects=True)
		resp.raise_for_status()
		self._cache = resp.content
		# If server does not support Range (returns 200 not 206),
		# it sent the full file from offset 0.
		cr = resp.headers.get('Content-Range', '')
		if cr.startswith('bytes '):
			self._cache_start = start
		else:
			self._cache_start = 0
		local_off = self._pos - self._cache_start
		data = self._cache[local_off:local_off + size]
		self._pos += len(data)
		return data

	def seek(self, offset, whence=0):
		"""Move the read position (``whence`` 0/1/2 like a file object) and return it."""
		self._check_open()
		if whence == 0:
			self._pos = offset
		elif whence == 1:
			self._pos += offset
		elif whence == 2:
			self._pos = self._size + offset
		return self._pos

	def tell(self):
		"""Return the current read position."""
		return self._pos

	def prefetch_multi(self, spans, max_segments=256):
		"""Fetch several ``[start, end)`` byte spans with ONE HTTP request
		(``Range: bytes=a-b,c-d`` -- no spaces: Apache rejects them) and
		cache the ``multipart/byteranges`` parts for later ``read()`` calls.

		Servers that do not support multiple ranges answer ``200`` with the
		whole file: that reply is detected from the status line (streamed,
		never downloaded) and the spans are then fetched one by one. Returns
		the number of bytes cached."""
		self._check_open()
		want = []
		for a, b in spans:
			a, b = max(0, int(a)), min(int(b), self._size)
			if b > a and not self._covered(a, b):
				want.append((a, b))
		if not want:
			return 0
		want.sort()
		merged = [list(want[0])]
		for a, b in want[1:]:
			if a <= merged[-1][1]:
				merged[-1][1] = max(merged[-1][1], b)
			else:
				merged.append([a, b])
		total = 0
		if len(merged) == 1:
			a, b = merged[0]
			data = self._fetch_one(a, b)
			self._add_segment(a, data, max_segments)
			return len(data)
		headers = self._range_headers_template.copy()
		headers['Range'] = 'bytes=' + ','.join('%d-%d' % (a, b - 1) for a, b in merged)
		resp = self._session.get(self.url, headers=headers, allow_redirects=True,
		                         stream=True)
		try:
			if resp.status_code == 206:
				ct = resp.headers.get('Content-Type', '')
				body = resp.content
				if ct.lower().startswith('multipart/byteranges'):
					parts = list(_parse_byteranges(body, ct))
				else:
					m = _CONTENT_RANGE_RE.search(resp.headers.get('Content-Range', ''))
					parts = [(int(m.group(1)), body)] if m else []
				for a, data in parts:
					self._add_segment(a, data, max_segments)
					total += len(data)
				return total
		finally:
			resp.close()
		# no multi-range support: one request per span
		for a, b in merged:
			data = self._fetch_one(a, b)
			self._add_segment(a, data, max_segments)
			total += len(data)
		return total

	def _fetch_one(self, a, b):
		headers = self._range_headers_template.copy()
		headers['Range'] = 'bytes=%d-%d' % (a, b - 1)
		resp = self._session.get(self.url, headers=headers, allow_redirects=True)
		resp.raise_for_status()
		data = resp.content
		if not resp.headers.get('Content-Range', '').startswith('bytes '):
			data = data[a:b]           # server ignored Range: sent whole file
		return data

	def _covered(self, a, b):
		if self._cache_start >= 0 and self._cache_start <= a and b <= self._cache_start + len(self._cache):
			return True
		return any(s0 <= a and b <= s0 + len(d) for s0, d in self._segments)

	def _add_segment(self, start, data, max_segments):
		self._segments.append((start, data))
		if len(self._segments) > max_segments:
			del self._segments[0]

	def close(self):
		"""Mark the remote file closed and drop the read-ahead cache."""
		self._closed = True
		self._cache = b""
		self._segments = []

	@property
	def size(self):
		return self._size


_CONTENT_RANGE_RE = re.compile(rb"bytes (\d+)-(\d+)/(\d+|\*)", re.I)


def _parse_byteranges(body, content_type):
	"""Yield ``(start, data)`` parts of a ``multipart/byteranges`` body."""
	m = re.search(r'boundary="?([^";]+)"?', content_type)
	if not m:
		raise ValueError("multipart/byteranges without boundary")
	delim = b"--" + m.group(1).encode()
	pos = 0
	while True:
		i = body.find(delim, pos)
		if i < 0:
			return
		i += len(delim)
		if body[i:i + 2] == b"--":
			return
		j = body.find(b"\r\n\r\n", i)
		if j < 0:
			raise ValueError("truncated multipart part headers")
		hm = _CONTENT_RANGE_RE.search(body[i:j])
		if not hm:
			raise ValueError("multipart part without Content-Range")
		a, b = int(hm.group(1)), int(hm.group(2))
		d0 = j + 4
		yield a, body[d0:d0 + (b - a + 1)]
		pos = d0 + (b - a + 1)


_FADVISE = {
	"willneed": getattr(os, "POSIX_FADV_WILLNEED", None),
	"sequential": getattr(os, "POSIX_FADV_SEQUENTIAL", None),
	"random": getattr(os, "POSIX_FADV_RANDOM", None),
	"normal": getattr(os, "POSIX_FADV_NORMAL", None),
	"dontneed": getattr(os, "POSIX_FADV_DONTNEED", None),
}


class _PreadFile:
	"""Local file handle over a raw fd + ``os.pread`` (the default local
	back-end of :class:`Reader`, ``io="pread"``).

	Implements ``read`` / ``seek`` / ``tell`` / ``close`` like a binary file
	so the Reader and the Cython kernels use it unchanged. Compared with the
	``mmap`` back-end:

	* every read is one positional syscall that **releases the GIL**, so
	  threads opening many files (dataloader, ``cz_to_anndata``, merges)
	  overlap their I/O instead of serialising on page faults;
	* no page-fault cost on network / parallel file systems (GPFS, Lustre),
	  where ``mmap`` faults are slow even for cached pages;
	* nothing is mapped, so RSS only holds the bytes actually read.

	``fadvise`` replaces ``madvise`` for the access-pattern hints.
	"""

	__slots__ = ("fd", "name", "pos", "size")

	def __init__(self, path):
		self.name = path
		self.fd = os.open(path, os.O_RDONLY)
		try:
			self.size = os.fstat(self.fd).st_size
		except OSError:
			os.close(self.fd)
			raise
		self.pos = 0

	def read(self, n=-1):
		if n < 0:
			n = self.size - self.pos
		if n <= 0:
			return b""
		b = os.pread(self.fd, n, self.pos)
		self.pos += len(b)
		return b

	def seek(self, offset, whence=0):
		if whence == 0:
			self.pos = offset
		elif whence == 1:
			self.pos += offset
		elif whence == 2:
			self.pos = self.size + offset
		else:
			raise ValueError("invalid whence %r" % (whence,))
		return self.pos

	def tell(self):
		return self.pos

	def fadvise(self, advice, start=0, length=0):
		"""Best-effort ``posix_fadvise`` (``advice`` is a key of ``_FADVISE``)."""
		adv = _FADVISE.get(advice)
		if adv is None or self.fd < 0 or not hasattr(os, "posix_fadvise"):
			return
		try:
			os.posix_fadvise(self.fd, start, length, adv)
		except OSError:
			pass

	def close(self):
		if self.fd >= 0:
			os.close(self.fd)
			self.fd = -1

	@property
	def closed(self):
		return self.fd < 0


def _read_exact(handle, offset, n):
	"""Read ``n`` bytes at ``offset`` with one call: ``os.pread`` for
	:class:`_PreadFile` (no seek, thread-safe on a shared fd), ``seek`` +
	``read`` for every other handle (mmap, remote, fsspec, file objects).
	The handle position afterwards is ``offset + len(data)``."""
	if isinstance(handle, _PreadFile):
		data = os.pread(handle.fd, n, offset)
		handle.pos = offset + len(data)
		return data
	handle.seek(offset)
	return handle.read(n)


class _SpanHandle:
	"""File-like view of one in-memory byte span ``[base, base+len)`` of a
	file, with absolute ``seek``/``tell``. Reads inside the span are memory
	slices; reads outside fall through to the underlying handle (so a kernel
	that walks past the prefetched blocks still works)."""

	__slots__ = ("base", "data", "pos", "_fallback")

	def __init__(self, base, data, fallback):
		self.base = base
		self.data = data
		self.pos = base
		self._fallback = fallback

	def seek(self, offset, whence=0):
		if whence == 0:
			self.pos = offset
		elif whence == 1:
			self.pos += offset
		else:
			raise ValueError("whence=2 unsupported on a span handle")
		return self.pos

	def tell(self):
		return self.pos

	def read(self, n=-1):
		o = self.pos - self.base
		if 0 <= o and (n < 0 or o + n <= len(self.data)):
			if n < 0:
				n = len(self.data) - o
			out = self.data[o:o + n]
			self.pos += len(out)
			return out
		out = _read_exact(self._fallback, self.pos, n if n >= 0 else 1 << 40)
		self.pos += len(out)
		return out


def _dims_prefix_cache():
	"""Return ``f(dims) -> 'd0\\td1\\t'`` memoised per chunk key (records
	of one region share the same ``dims`` tuple)."""
	cache = {}

	def prefix(dims):
		p = cache.get(dims)
		if p is None:
			p = cache[dims] = ''.join([str(d) + '\t' for d in dims])
		return p
	return prefix


_TO_BGZIP_BATCH = 1_000_000


def _has_float(np_dtype):
	"""True if a structured dtype has any floating-point field."""
	return any(np_dtype[n].kind == 'f' for n in np_dtype.names)


def _text_col_list(v):
	"""numpy column -> list of values whose ``%s`` text matches pandas'
	``to_csv`` output (bytes fields decoded as UTF-8)."""
	if v.dtype.kind == 'S':
		return [x.decode('utf-8') for x in v.tolist()]
	return v.tolist()


def _write_stdout_lines(lines, batch=8192):
	"""Write an iterable of text lines to ``sys.stdout`` in batches of
	*batch* lines (one ``write`` per batch instead of per line), then
	flush. Returns False if the downstream pipe was closed."""
	write = sys.stdout.write
	buf = []
	append = buf.append
	try:
		for line in lines:
			append(line)
			if len(buf) >= batch:
				write(''.join(buf))
				buf.clear()
		if buf:
			write(''.join(buf))
		sys.stdout.flush()
	except BrokenPipeError:
		return False
	return True


def _resolve_ref_path(reference):
	"""Normalize a .cz reference path: pass HTTP(S) URLs through unchanged,
	otherwise expand ~ and resolve to an absolute filesystem path."""
	if isinstance(reference, str) and reference.startswith(('http://', 'https://')):
		return reference
	return os.path.abspath(os.path.expanduser(reference))


# Minimum file size that could possibly hold a valid .cz:
# magic(4) + version(4) + total_size(8) + EOF(28).
_CZ_MIN_SIZE = 4 + 4 + 8 + len(_cz_eof)


def check_cz(path):
	"""Check whether a local .cz file was written completely.

	A .cz file is finalized by :meth:`Writer.close`, which (1) writes the
	real file size into the header ``total_size`` field and (2) appends the
	28-byte EOF marker.  Both are only present on a clean close, so a file
	is considered complete iff *all* of the following hold:

	  * the file exists and is at least ``_CZ_MIN_SIZE`` bytes,
	  * the first 4 bytes are the ``CZIP`` magic,
	  * the header ``total_size`` field is non-zero and, together with the
	    28-byte EOF marker, equals the actual on-disk file size (catches
	    truncation / mid-write crashes).  ``total_size`` stores the offset
	    of the EOF marker (data end), so ``total_size + 28 == file size``,
	  * the final 28 bytes match the ``_cz_eof`` sentinel,
	  * the file contains at least one chunk (an empty-but-finalized file
	    is reported as ``"no chunks ..."``).

	Parameters
	----------
	path : str
		Path to a local .cz file (``file://`` prefix and ``~`` are accepted).

	Returns
	-------
	(bool, str)
		``(True, "ok")`` if complete, otherwise ``(False, reason)`` where
		*reason* describes the first failed check.
	"""
	if isinstance(path, str) and path.startswith('file://'):
		path = path[len('file://'):]
	path = os.path.abspath(os.path.expanduser(path))
	if not os.path.isfile(path):
		return False, f"not a file: {path}"
	size = os.path.getsize(path)
	if size < _CZ_MIN_SIZE:
		return False, f"file too small ({size} bytes) to be a valid .cz"
	with _open(path, "rb") as f:
		if f.read(4) != _cz_magic:
			return False, "bad magic (not a .cz file)"
		f.seek(len(_cz_magic) + 4)  # skip magic + version
		total_size = _struct_Q.unpack(f.read(8))[0]
		if total_size == 0:
			return False, "total_size is 0 (file not finalized / write incomplete)"
		# total_size is the offset of the EOF marker (i.e. the end of data),
		# captured before the 28-byte EOF sentinel is appended, so the whole
		# file is total_size + len(_cz_eof) bytes.
		if total_size + len(_cz_eof) != size:
			return False, (f"total_size ({total_size}) + EOF ({len(_cz_eof)}) "
			               f"!= actual file size ({size}); file is truncated "
			               f"or corrupt")
		f.seek(-len(_cz_eof), os.SEEK_END)
		if f.read(len(_cz_eof)) != _cz_eof:
			return False, "missing EOF marker (file not finalized / truncated)"
		# A structurally complete file may still hold *no chunks* (e.g. a
		# Writer closed without any write_chunk, or an input with no
		# records). Such files are useless as inputs (``catcz`` used to
		# crash on them) so report them. The CZIX index offset sits 8 bytes
		# before the EOF marker; its payload is magic + n_chunks (uint64).
		n_chunks = None
		if size >= len(_cz_eof) + 8 + 12:
			f.seek(size - len(_cz_eof) - 8)
			index_offset = _struct_Q.unpack(f.read(8))[0]
			if 0 < index_offset <= size - len(_cz_eof) - 8 - 12:
				f.seek(index_offset)
				if f.read(4) == _chunk_index_magic:
					n_chunks = _struct_Q.unpack(f.read(8))[0]
	if n_chunks is None:
		# Legacy file without a CZIX index: fall back to a full open.
		try:
			r = Reader(path)
			try:
				n_chunks = len(r.chunk_key2offset)
			finally:
				r.close()
		except Exception as e:
			return False, f"unreadable: {e}"
	if n_chunks == 0:
		return False, "no chunks (structurally complete but empty)"
	return True, "ok"


# ==========================================================
class Reader:
	"""Reader for .cz (ChunkZIP) files.

	Supports both local and remote (HTTP) files.  On open, the header
	and chunk index are parsed so that any chunk can be accessed by its
	chunk_key key (e.g., chromosome name) in O(1) time.

	Key concepts:
	  - *Chunk*: a group of blocks sharing the same chunk_key values.
	  - *Block*: a single DEFLATE-compressed payload (max 256 KiB uncompressed).
	  - *Virtual offset*: a 64-bit value encoding both the block's file
	    position (upper 48 bits) and the byte offset within the
	    decompressed block (lower 16 bits).
	"""

	def __init__(self, input, mode="rb", fileobj=None, max_cache=100,
	             mmap_advise="normal", chunk_index=None, io="pread",
	             czi=None, czi_source=None):
		r"""Initialize a reader for a ``.cz`` (cytozip) file.

		Parameters
		----------
		input : str
			Path to a local ``.cz`` file, or an ``http(s)://`` / fsspec URL.
		mode : str, default ``"rb"``
			Read mode; only read modes (``"r"``/``"rb"``/...) are accepted.
		fileobj : file-like or None
			An already-open **binary** handle to read from instead of ``input``.
		max_cache : int, default 100
			Maximum number of cached decompressed blocks kept in memory.
		io : {"pread", "mmap"}, default "pread"
			Local-file back-end. ``"pread"`` reads through a raw file
			descriptor with positional ``os.pread`` calls (each releases the
			GIL; nothing is memory-mapped) and turns ``mmap_advise`` into the
			equivalent ``posix_fadvise`` hint. ``"mmap"`` memory-maps the
			whole file and uses ``madvise`` (the historical behaviour). On
			local disks the two are equally fast; on network / parallel file
			systems (GPFS, Lustre) ``"pread"`` is ~4x faster for threaded
			sparse access over many files because ``mmap`` page faults are
			slow there and happen while the GIL is held
			(``tests/bench_local_io.py``). Ignored for remote / fsspec /
			``fileobj`` inputs.
		czi : None, False, str or :class:`cytozip.cohort.CohortIndex`
			Cohort index (``.czi`` sidecar, see :mod:`cytozip.cohort`).
			``None`` (default): use ``<input>.czi`` or the directory's
			``cohort.czi`` when present and fresh; for a multi-dimension
			(``catcz``'d) file without one, build it once automatically
			(``CYTOZIP_AUTO_CZI=0`` disables building). With an index the
			Reader is constructed with **zero I/O** (header and chunk table
			come from the index; the data file is opened on the first block
			read) and :meth:`prefetch_chunk_tails` can load the block tables
			of a whole chromosome in one read. ``False`` ignores any index.
		czi_source : int, optional
			Index of ``input`` among the sources of a shared ``czi`` (saves
			the path lookup when a loader hands out one index to many cells).
		chunk_index : dict or None, default None
			Pre-resolved ``{chunk_dims_tuple: chunk_start_offset}`` to use as
			:attr:`chunk_key2offset` **instead of parsing the file's CZIX
			index**. Opening a ``catcz``'d multi-cell file normally parses
			every chunk entry into Python dicts (~430 B per chunk, i.e.
			~1 GB for 100k cells x 25 chroms), which is paid again by every
			worker process that opens the file. A parent that already holds
			the index can hand each worker just the chunks it will read
			(see :meth:`chunk_offsets`). Chunks absent from the dict are
			invisible to this reader (``KeyError`` / "not found"); the full
			index is still parsed lazily on first access to
			:attr:`chunk_info` / ``len(reader)``.
		mmap_advise : {"willneed", "sequential", "random", "normal", None}, default "normal"
			Access-pattern hint for local files: ``madvise`` on the memory map
			with ``io="mmap"``, the matching ``posix_fadvise`` on the file
			descriptor with ``io="pread"``. It only
			affects **how the kernel prefetches / retains file pages in the OS
			page cache** — never the data returned. Applies to local
			paths only; it is a silent no-op for remote / fsspec / ``fileobj``
			handles and on platforms without ``madvise`` (e.g. Windows). The
			pages it touches live in the **reclaimable** page cache (not private
			process RSS), so an over-eager hint inflates ``buff/cache`` and I/O
			but does not by itself trigger the OOM killer. Options:

			* ``"willneed"`` — ``MADV_WILLNEED``: eagerly prefetch
			  **every page of the file** into the page cache at open. Best when
			  the whole (or nearly whole) file will be read right away in one
			  pass — e.g. :meth:`to_bgzip`, :meth:`view`, :meth:`to_df`,
			  :meth:`Writer.catcz`. Wasteful when opening *many* files or when
			  only a few chunks are read, since it reads bytes that are never used.
			* ``"sequential"`` — ``MADV_SEQUENTIAL``: read ahead of the current
			  position and let the kernel drop already-read pages behind it.
			  Ideal for a single front-to-back scan of a large file while
			  keeping resident memory (RSS) low (see :meth:`advise_sequential`).
			* ``"random"`` — ``MADV_RANDOM``: disable read-ahead; fault pages in
			  one at a time only as they are accessed. Best for sparse / random
			  access — opening thousands of files that only read the header +
			  tail index, or window / point queries
			  (:class:`~cytozip.dataloader.CzWindowLoader`, :meth:`query_numpy`).
			  Avoids prefetching whole files at open.
			* ``"normal"`` (default) — ``MADV_NORMAL``: clear any prior advice and
			  use the kernel's default read-ahead. A balanced, general-purpose
			  choice — callers that know their access pattern override with
			  ``"sequential"`` (whole-file scans) or ``"random"`` (point/window
			  queries, opening many files).
			* ``None`` — issue no ``madvise`` call at all (leave the mapping at
			  the kernel default).
		"""
		if max_cache < 1:
			raise ValueError("Use max_cache with a minimum of 1")
		if input and fileobj:
			raise ValueError("Supply either filename or fileobj, not both")
		if io not in ("pread", "mmap"):
			raise ValueError("io must be 'pread' or 'mmap', got %r" % (io,))
		self._io = io
		self._pf = None
		# Want to reject output modes like w, a, x, +
		if mode.lower() not in ("r", "tr", "rt", "rb", "br"):
			raise ValueError(
				"Must use a read mode like 'r' (default), 'rt', or 'rb' for binary"
			)
		# If an open file was passed, make sure it was opened in binary mode.
		if fileobj:
			if fileobj.read(0) != b"":
				raise ValueError("fileobj not opened in binary mode")
			handle = fileobj
			self._mm = None
			self._fd = None
		else:
			if isinstance(input, str) and input.startswith(('http://', 'https://')):
				handle = RemoteFile(input)
				self._mm = None
				self._fd = None
			elif isinstance(input, str) and '://' in input and not input.startswith('file://'):
				# fsspec-backed scheme: s3://, gs://, az://, hf://,
				# sftp://, ftp://, etc. Each backend uses HTTP-style
				# range reads under the hood, so the cz tail-CZIX layout
				# is naturally efficient (3-5 small range requests to
				# init, then one range request per chunk).
				try:
					import fsspec  # type: ignore
				except ImportError as e:
					raise ImportError(
						f"Reading {input!r} requires fsspec. "
						f"Install with `pip install cytozip[cloud]` "
						f"or `pip install fsspec` plus the appropriate "
						f"backend (s3fs, gcsfs, ...)."
					) from e
				# block_size sets the read-ahead window; 4MB matches
				# typical chunk size for single-cell methylation cz.
				of = fsspec.open(input, mode='rb',
				                 block_size=4 * 1024 * 1024)
				handle = of.open()
				self._fsspec_handle = of  # keep wrapper alive
				self._mm = None
				self._fd = None
			else:
				# Strip optional file:// prefix for local paths.
				if isinstance(input, str) and input.startswith('file://'):
					input = input[len('file://'):]
				if input.startswith('~'):
					input = os.path.expanduser(input)
				if not input.startswith('/'):
					input = os.path.abspath(input)
				idx, src = self._resolve_czi(input, czi, czi_source)
				if idx is not None and chunk_index is None:
					# Zero-I/O open: header + chunk table from the cohort
					# index; the data file is opened lazily (reattach) on
					# the first block read.
					self._mm = None
					self._fd = None
					self._handle = None
					self._is_remote = False
					self.input = input
					self._init_state(max_cache, mmap_advise)
					self._preset_chunk_index = None
					self._init_from_czi(idx, src)
					self._detached = True
					return
				if io == "pread":
					handle = self._open_pread(input, mmap_advise)
				else:
					handle = self._open_mmap(input, mmap_advise)
		self._handle = handle
		self._is_remote = isinstance(handle, RemoteFile) or hasattr(self, '_fsspec_handle')
		self.input = input
		self._init_state(max_cache, mmap_advise)
		self._preset_chunk_index = chunk_index
		self.read_header()
		# A catcz'd cohort file without a .czi: build it once (guarded by a
		# lock file; concurrent openers wait and then just load it).
		if (czi is None and not fileobj and not self._is_remote
				and chunk_index is None and len(self.header['chunk_dims']) > 1):
			from . import cohort as _cohort
			if _cohort.auto_czi_enabled():
				idx = _cohort.ensure_for_file(self.input, build=True)
				if idx is not None:
					self._czi = idx
					self._czi_src = 0

	def _resolve_czi(self, path, czi, czi_source):
		from .cohort import resolve_for_reader
		return resolve_for_reader(path, czi, czi_source)

	def _init_from_czi(self, idx, src):
		from .cohort import init_reader_from_index
		init_reader_from_index(self, idx, src)

	def share_metadata_from(self, other):
		"""Share the parsed chunk table / tail cache / cohort index of
		``other`` (same file) so pooled per-thread readers of one big file
		don't each re-parse a 300k-entry CZIX or re-read chunk tails."""
		self.chunk_key2offset = other.chunk_key2offset
		self._raw_chunk_index_cached = other._raw_chunk_index_cached
		self._czix_by_start = other._czix_by_start
		self._chunk_tail_cache = other._chunk_tail_cache
		self._czi = getattr(other, '_czi', None)
		self._czi_src = getattr(other, '_czi_src', None)

	def chunk_block_table(self, dims):
		"""Raw block table of chunk ``dims`` -> ``(vos_bytes, first_coords_bytes)``
		as stored in the chunk tail (used to build a cohort index)."""
		if not self._load_chunk(self.chunk_key2offset[tuple(dims)], jump=False):
			raise ValueError("chunk %r not found" % (dims,))
		vos = struct.pack('<%dQ' % self._chunk_nblocks,
		                  *self._chunk_block_1st_record_virtual_offsets)
		fc = b''
		if self.sort_col is not None and self._chunk_nblocks:
			fc = struct.pack('<%d%s' % (self._chunk_nblocks, self._sort_col_fmt),
			                 *self._chunk_block_first_coords)
		return vos, fc

	def prefetch_chunk_tails(self, dims_list):
		"""Fill the chunk-tail cache for ``dims_list`` ahead of time (one
		read of the cohort index per chromosome, or one multi-range request
		for a remote file) -- see :func:`cytozip.cohort.prefetch_chunk_tails`."""
		from .cohort import prefetch_chunk_tails
		return prefetch_chunk_tails(self, dims_list)

	def _open_pread(self, path, advise):
		"""Open ``path`` as a :class:`_PreadFile` (raw fd + ``os.pread``) and
		apply ``advise`` as a ``posix_fadvise`` hint. The handle owns the fd
		(``_fd`` stays None so :meth:`close` does not double-close it)."""
		pf = _PreadFile(path)
		if advise:
			pf.fadvise(advise)
		self._pf = pf
		self._mm = None
		self._fd = None
		return pf

	def _open_mmap(self, path, advise):
		"""Memory-map ``path`` (``io="mmap"``) with an optional ``madvise``
		hint; falls back to a plain buffered handle for zero-byte files or
		platforms without mmap. mmap objects implement read/seek/tell so they
		are a drop-in for the file handle used by the Reader and the Cython
		paths."""
		fd = os.open(path, os.O_RDONLY)
		try:
			handle = mmap.mmap(fd, 0, prot=mmap.PROT_READ)
		except (ValueError, OSError):
			os.close(fd)
			self._mm = None
			self._fd = None
			return _open(path, "rb")
		# Best-effort madvise hint (ignored on platforms without madvise,
		# e.g. Windows). "willneed" prefetches the whole file for a single
		# sequential scan/rewrite; opening many files (dataloader) passes
		# "random" so open only touches the header + tail index.
		_adv = {
			"willneed": getattr(mmap, "MADV_WILLNEED", None),
			"random": getattr(mmap, "MADV_RANDOM", None),
			"normal": getattr(mmap, "MADV_NORMAL", None),
			"sequential": getattr(mmap, "MADV_SEQUENTIAL", None),
		}.get(advise) if advise else None
		if _adv is not None:
			try:
				handle.madvise(_adv)
			except (AttributeError, OSError):
				pass
		self._mm = handle
		self._fd = fd
		return handle

	def _init_state(self, max_cache=100, mmap_advise="normal"):
		"""Initialise the per-reader caches / bookkeeping.

		Shared by :meth:`__init__` and the alternative constructors
		(:meth:`from_url`) so every code path that bypasses ``__init__``
		still gets the block / chunk / index caches the read paths rely on.
		"""
		# Remember the madvise mode so detach()/reattach() can re-apply it.
		self._mmap_advise = mmap_advise
		self._detached = False
		# Local back-end bookkeeping (set in __init__; defaulted here for the
		# alternative constructors such as from_url).
		self._io = getattr(self, "_io", "pread")
		self._pf = getattr(self, "_pf", None)
		# No chunk loaded yet: block-table lookups (_block_end_offset) must
		# see an empty table until _load_chunk runs.
		self._chunk_start_offset = None
		self._chunk_size = 0
		self._chunk_block_1st_record_virtual_offsets = []
		self._chunk_block_first_coords = []
		self._czix_by_start = None
		self._czi = getattr(self, '_czi', None)
		self._czi_src = getattr(self, '_czi_src', None)
		self._header_raw = getattr(self, '_header_raw', None)
		self.max_cache = max_cache
		self._block_cache = collections.OrderedDict()
		self._block_start_offset = None
		self._block_raw_length = None
		# Cache chunk tail metadata keyed by chunk start_offset.
		# Avoids re-reading the tail on repeated _load_chunk calls
		# for the same chunk (especially beneficial for remote files).
		self._chunk_tail_cache = collections.OrderedDict()
		# Cache decoded whole-chunk numpy arrays keyed by chunk_key tuple.
		# Used by ``query_numpy`` to make warm region queries O(log N)
		# searchsorted on a cached buffer instead of repeatedly
		# decompressing the same blocks. Bounded to a small N (default 4)
		# to avoid runaway memory on cohort-scale workflows.
		self._chunk_array_cache = collections.OrderedDict()
		self._chunk_array_cache_size = 4
		# Companion cache: contiguous 1-D ndarray of the sort column for
		# each cached chunk. ``np.searchsorted`` runs ~100× faster on a
		# contiguous buffer than on a strided view of a structured dtype.
		self._chunk_sortcol_cache = collections.OrderedDict()
		# Cache resolved 1-D context-index IDs keyed by (index_token, dim).
		# Avoids re-opening / re-reading a context index .cz on every
		# chunk in batched/threaded queries (`query_numpy_multi`,
		# `cz_to_anndata`). The token is a stable id we can derive
		# without touching the index contents (path str, or id(Reader)).
		self._index_ids_cache = {}
		# Cache *gathered* per-chunk arrays keyed by (chunk_key, index_token).
		# Subsequent indexed region queries on the same chunk skip the
		# O(chunk_size) fancy-index gather of `arr` / `pos` and go straight
		# to `searchsorted` on the already-filtered, contiguous arrays.
		# This is the main optimisation for hot index-aware queries.
		self._indexed_chunk_cache = collections.OrderedDict()
		self._indexed_sortcol_cache = collections.OrderedDict()

	def read_header(self):
		"""Parse the .cz file header and populate ``self.header``.

		Header binary layout (all little-endian)::

		  magic        : 4 bytes ('CZIP')
		  version      : 4 bytes (float)
		  total_size   : 8 bytes (uint64) - file size written at close time
		  message_len  : 2 bytes (uint16)
		  message      : message_len bytes (utf-8 string)
		  ncols        : 1 byte (uint8)  - number of data columns
		  For each column:
		    fmt_len    : 1 byte -> format string (e.g. 'H', '3s')
		  For each column:
		    name_len   : 1 byte -> column name
		  ndims        : 1 byte - number of chunk_key names
		  For each dim:
		    dim_len    : 1 byte -> chunk_key name

		After parsing, ``self.header['header_size']`` points to the byte
		offset where the first chunk begins.
		"""
		handle = self._handle
		# Slurp the header with ONE read and parse it from memory (the
		# streaming parse below issues ~20 tiny reads). A header longer than
		# the buffer (very long message / many columns) is detected by the
		# truncated parse and re-read directly from the handle.
		handle.seek(0)
		buf = handle.read(_HEADER_READ)
		if buf:
			bio = io.BytesIO(buf)
			try:
				self._parse_header(bio)
			except (struct.error, UnicodeDecodeError):
				pass
			else:
				# A truncated buffer cannot parse to completion (every field
				# is read in sequence and a short read raises), so success
				# means the whole header was in ``buf``.
				handle.seek(bio.tell())
				self._header_raw = buf[:bio.tell()]
				self._finish_header()
				return
			self.header = {}
		handle.seek(0)
		self._parse_header(handle)
		handle.seek(0)
		self._header_raw = handle.read(self.header['header_size'])
		self._finish_header()

	def header_bytes(self):
		"""The raw on-disk header (``header_size`` bytes), as cached at open."""
		return self._header_raw

	def _parse_header(self, f):
		"""Streaming header parse from ``f`` (see :meth:`read_header`)."""
		self.header = {}
		magic_bytes = f.read(4)
		if len(magic_bytes) != 4:
			# Provide a helpful error if we received an unexpected response
			# (commonly an HTML challenge or error page served by the host)
			try:
				# attempt to show a short sample to aid diagnosis
				if hasattr(f, 'seek'):
					f.seek(0)
				sample = f.read(512)
			except Exception:
				sample = b''
			raise ValueError(
				f"Failed to read .cz header: expected 4 bytes but got {len(magic_bytes)}. "
				"The server may have returned an HTML/error page or a WAF challenge. "
				f"First bytes (up to 512): {sample!r}"
			)
		magic = struct.unpack("<4s", magic_bytes)[0]
		if magic != _cz_magic:
			raise ValueError("Not a right format?")
		self.header['magic'] = magic
		# Version is stored as 4-byte float32, which cannot represent values
		# like 0.3 exactly (readback -> 0.30000001192092896). Round to 2
		# decimals so header display matches the semantic version.
		self.header['version'] = round(struct.unpack("<f", f.read(4))[0], 2)
		total_size = struct.unpack("<Q", f.read(8))[0]
		if total_size == 0:
			raise ValueError("File not completed !")
		self.header['total_size'] = total_size
		n = struct.unpack("<H", f.read(2))[0]  # message_len
		self.header['message'] = struct.unpack(f"<{n}s", f.read(n))[0].decode()
		format_len = struct.unpack("<B", f.read(1))[0]
		formats = []
		for i in range(format_len):
			n = struct.unpack("<B", f.read(1))[0]
			fmt = struct.unpack(f"<{n}s", f.read(n))[0].decode()
			formats.append(fmt)
		self.header['formats'] = formats
		columns = []
		for i in range(format_len):
			n = struct.unpack("<B", f.read(1))[0]
			name = struct.unpack(f"<{n}s", f.read(n))[0].decode()
			columns.append(name)
		self.header['columns'] = columns
		assert len(formats) == len(columns)
		# 1-byte sort column index (0xFF = no sort column / no first_coords index).
		# Placed BEFORE the chunk_dims section so catcz can still append new
		# chunk_key names at the end of the header without shifting this byte.
		# When set, each chunk tail stores an extra array of per-block
		# first-record values for that column, enabling O(log N) in-memory
		# binary search on genomic coordinates (no per-probe inflate).
		sort_col_byte = struct.unpack("<B", f.read(1))[0]
		if sort_col_byte == _NO_SORT_COL:
			self.sort_col = None
			self._sort_col_fmt = None
			self._sort_col_size = 0
		else:
			if sort_col_byte >= len(formats):
				raise ValueError(
					f"Invalid sort_col index {sort_col_byte} in header "
					f"(only {len(formats)} columns exist)")
			if formats[sort_col_byte][-1] not in _INTEGER_FMTS:
				raise ValueError(
					f"sort_col={sort_col_byte} references non-integer "
					f"format {formats[sort_col_byte]!r}")
			self.sort_col = sort_col_byte
			self._sort_col_fmt = formats[sort_col_byte]
			self._sort_col_size = struct.calcsize(self._sort_col_fmt)
		self.header['sort_col'] = self.sort_col
		# Per-column storage-encoding table. Written after sort_col and before
		# the chunk_dims section. Layout:
		#   n_enc (1B) followed by n_enc pairs of (col_idx (1B), enc_code (1B)).
		# Columns not listed default to RAW. Currently the only non-default
		# code is DELTA (in-block difference coding for integer columns).
		n_enc = struct.unpack("<B", f.read(1))[0]
		delta_cols = []
		for _ in range(n_enc):
			idx, enc = struct.unpack("<BB", f.read(2))
			if idx >= len(formats):
				raise ValueError(
					f"encoding table references col {idx} but only "
					f"{len(formats)} columns exist")
			if enc == _ENC_DELTA:
				if formats[idx][-1] not in _INTEGER_FMTS:
					raise ValueError(
						f"column {idx} ({columns[idx]!r}) has non-integer "
						f"format {formats[idx]!r}; DELTA requires integer")
				delta_cols.append(idx)
			elif enc != _ENC_RAW:
				raise ValueError(f"unknown encoding code 0x{enc:02x} for col {idx}")
		self._delta_cols = tuple(delta_cols)
		self.header['delta_cols'] = list(self._delta_cols)
		# Defer numpy dtype construction: building a numpy.dtype forces
		# ``import numpy`` (~60 ms cold start).  With this lazy property,
		# ``import numpy`` only happens when the reader actually decodes a
		# DELTA-encoded block.  Plain non-delta reads never touch numpy.
		self._delta_np_dtype_cached = None
		if self._delta_cols:
			self._delta_col_names = tuple(f'f{i}' for i in self._delta_cols)
		else:
			self._delta_col_names = ()
		chunk_dims = []
		n_chunk_dims = struct.unpack("<B", f.read(1))[0]
		for i in range(n_chunk_dims):
			n = struct.unpack("<B", f.read(1))[0]
			dim = struct.unpack(f"<{n}s", f.read(n))[0].decode()
			chunk_dims.append(dim)
		self.header['chunk_dims'] = chunk_dims
		self.header['header_size'] = f.tell()  # end of header, begin of 1st chunk
		self.fmts = ''.join(formats)
		self._unit_size = struct.calcsize(self.fmts)
		self._struct_obj = struct.Struct(f"<{self.fmts}")
		# Pre-compute which columns need bytes→str decoding.
		# Avoids checking format strings on every record in _byte2real/_byte2str.
		self._str_col_mask = tuple(f[-1] in ('s', 'c') for f in formats)

	def _finish_header(self):
		"""Resolve the chunk table after the header: parse the CZIX from the
		file tail, or install a caller-supplied ``chunk_index=`` subset."""
		preset = getattr(self, '_preset_chunk_index', None)
		if preset is None:
			self._summary_from_chunk_index()
		else:
			# Caller-supplied subset of the CZIX index: skip parsing the
			# (possibly huge) full index; ``_raw_chunk_index`` is parsed
			# lazily if something (chunk_info, len) really needs it.
			self.chunk_key2offset = dict(preset)
			self._raw_chunk_index_cached = None

	@property
	def _raw_chunk_index(self):
		cached = getattr(self, '_raw_chunk_index_cached', None)
		if cached is None:
			cached = self.read_chunk_index()
			if cached is None:
				raise ValueError(
					f"No CZIX chunk index found in {self.input!r}: "
					"file is truncated or corrupted.")
			self._raw_chunk_index_cached = cached
			self._czix_dim2cs = None
		return cached

	@_raw_chunk_index.setter
	def _raw_chunk_index(self, value):
		self._raw_chunk_index_cached = value

	def chunk_offsets(self, dims):
		"""``{dims_tuple: chunk_start_offset}`` for the given chunk keys --
		the ``chunk_index=`` argument a worker :class:`Reader` needs to read
		exactly those chunks without parsing the whole CZIX index."""
		k2o = self.chunk_key2offset
		return {tuple(d): k2o[tuple(d)] for d in dims}

	@property
	def _delta_np_dtype(self):
		"""Numpy structured dtype used to decode DELTA-encoded columns.

		Built lazily on first access so non-delta readers (and the CLI
		help path) never trigger ``import numpy`` (~60 ms).
		"""
		cached = self._delta_np_dtype_cached
		if cached is None and self._delta_cols:
			cached = _build_record_dtype(self.header['formats'])
			self._delta_np_dtype_cached = cached
		return cached

	@_delta_np_dtype.setter
	def _delta_np_dtype(self, value):
		self._delta_np_dtype_cached = value

	@property
	def chunk_info(self):
		"""Lazily build the chunk_info DataFrame on first access."""
		try:
			return self._chunk_info
		except AttributeError:
			pass
		import pandas as _pd
		header = ['chunk_start_offset', 'chunk_size', 'chunk_dims',
				  'chunk_tail_offset', 'chunk_nblocks', 'chunk_nrows']
		rows = []
		for dims, info in self._raw_chunk_index.items():
			nrow = info['data_len'] // self._unit_size
			tail_header_size = (16 + info['nblocks'] * 8
								+ (info['nblocks'] * self._sort_col_size
								   if self.sort_col is not None else 0)
								+ sum(len(d.encode('utf-8')) + 1 for d in dims))
			tail_offset = info['start'] + info['size'] + tail_header_size
			rows.append([info['start'], info['size'], dims,
						 tail_offset, info['nblocks'], nrow])
		chunk_info = _pd.DataFrame(rows, columns=header)
		for i, chunk_key in enumerate(self.header['chunk_dims']):
			chunk_info.insert(i, chunk_key, chunk_info.chunk_dims.apply(
				lambda x: x[i]
			))
		chunk_info.set_index('chunk_dims', inplace=True)
		self._chunk_info = chunk_info
		return chunk_info

	@chunk_info.setter
	def chunk_info(self, value):
		self._chunk_info = value

	def print_header(self):
		"""Print every parsed header field."""
		for k in self.header:
			print(k, " : ", self.header[k])

	def _load_chunk(self, start_offset=None, jump=True):
		"""Load metadata for the chunk at *start_offset*.

		This reads the chunk magic ('MC'), its total compressed size, then
		jumps to the chunk *tail* to read:
		  - total uncompressed data length
		  - number of blocks
		  - per-block first-record virtual offsets (only if ``jump=False``)
		  - chunk_key values for this chunk

		Parameters
		----------
		start_offset : int or None
			Physical file offset of the chunk.  If None, continues from
			the end of the previously loaded chunk.
		jump : bool
			If True, skip reading per-block virtual offsets (faster for
			scanning/summary).  If False, also load the full block offset
			array needed for random access / querying.

		Returns
		-------
		bool – True if a chunk was successfully loaded, False on EOF or
		       when the magic doesn't match.
		"""
		_ensure_cz_accel()
		if getattr(self, "_detached", False):
			self.reattach()
		if start_offset is None:  # continue from end of previous chunk
			start_offset = self._chunk_end_offset
		if start_offset >= self.header['total_size']:
			return False
		# Check chunk tail cache first to avoid re-reading from disk/network.
		cached = self._chunk_tail_cache.get(start_offset)
		if cached is not None:
			self._chunk_start_offset = start_offset
			self._chunk_size = cached['chunk_size']
			self._chunk_data_len = cached['data_len']
			self._chunk_nblocks = cached['nblocks']
			self._chunk_dims = cached['dims']
			self._chunk_end_offset = cached['end_offset']
			if jump:
				self._chunk_block_1st_record_virtual_offsets = []
				self._chunk_block_first_coords = []
			else:
				self._chunk_block_1st_record_virtual_offsets = _as_int_list(cached['block_vos'])
				self._chunk_block_first_coords = _as_int_list(cached.get('first_coords'))
			return True
		if not jump and self._load_chunk_from_czix(start_offset):
			return True
		self._handle.seek(start_offset)
		self._chunk_start_offset = start_offset  # real offset on disk.
		magic = self._handle.read(2)
		if magic != _chunk_magic:
			return False
		self._chunk_size = _struct_Q.unpack(self._handle.read(8))[0]
		# load chunk tail, jump all blocks
		self._handle.seek(self._chunk_start_offset + self._chunk_size)
		self._chunk_data_len, self._chunk_nblocks = _struct_2Q.unpack(
			self._handle.read(16))
		self._chunk_block_1st_record_virtual_offsets = []
		self._chunk_block_first_coords = []
		if jump:  # no need to load _chunk_block_1st_record_virtual_offsets
			# Skip virtual offsets AND the optional first_coords array.
			skip = self._chunk_nblocks * 8
			if self.sort_col is not None:
				skip += self._chunk_nblocks * self._sort_col_size
			self._handle.seek(skip, 1)
		# _chunk_tail_offset = end position of this chunk = start position of next chunk.
		else:
			# Bulk-read all block virtual offsets in one read + one unpack.
			n = self._chunk_nblocks
			raw = self._handle.read(n * 8)
			self._chunk_block_1st_record_virtual_offsets = list(
				struct.unpack(f"<{n}Q", raw))
			# Optional per-block first-record coordinate array for fast bisect.
			if self.sort_col is not None and n > 0:
				fc_raw = self._handle.read(n * self._sort_col_size)
				self._chunk_block_first_coords = list(
					struct.unpack(f"<{n}{self._sort_col_fmt}", fc_raw))
		dims = []
		for t in self.header['chunk_dims']:
			n = _struct_B.unpack(self._handle.read(1))[0]
			dim = struct.unpack(f"<{n}s", self._handle.read(n))[0].decode()
			dims.append(dim)
		self._chunk_dims = tuple(dims)
		self._chunk_end_offset = self._handle.tell()
		# Populate cache if block_vos were read (jump=False).
		# jump=True callers (summary/scan) don't need caching.
		if not jump:
			self._cache_tail(start_offset, {
				'chunk_size': self._chunk_size,
				'data_len': self._chunk_data_len,
				'nblocks': self._chunk_nblocks,
				'dims': self._chunk_dims,
				'end_offset': self._chunk_end_offset,
				'block_vos': np.array(self._chunk_block_1st_record_virtual_offsets, dtype=np.uint64),
				'first_coords': np.array(self._chunk_block_first_coords),
			})
		return True

	def _cache_tail(self, start_offset, tail):
		"""Insert into the bounded chunk-tail LRU (``_TAIL_CACHE_MAX`` entries;
		block offsets are kept as numpy arrays, ~4 KB per 500-block chunk)."""
		cache = self._chunk_tail_cache
		cache[start_offset] = tail
		cache.move_to_end(start_offset)
		if len(cache) > _TAIL_CACHE_MAX:
			cache.popitem(last=False)

	def _load_chunk_from_czix(self, start_offset):
		"""Fast path of :meth:`_load_chunk` (``jump=False``): when the CZIX
		index knows this chunk's size and block count, the 10-byte chunk head
		is skipped and the whole tail (counts, block offsets, first_coords,
		chunk keys) is fetched with ONE read instead of ~5 -- i.e. 1 syscall
		or HTTP range request per chunk. The parsed chunk keys are checked
		against the index entry; any mismatch returns False so the caller
		falls back to the verifying slow path."""
		entry = self._czix_entry_at(start_offset)
		if entry is None:
			return False
		dims, size, nblocks = entry
		tail_len = 16 + nblocks * 8
		if self.sort_col is not None:
			tail_len += nblocks * self._sort_col_size
		tail_len += sum(1 + len(d.encode()) for d in dims)
		f = self._handle
		f.seek(start_offset + size)
		raw = f.read(tail_len)
		if len(raw) != tail_len:
			return False
		data_len, n = _struct_2Q.unpack_from(raw, 0)
		if n != nblocks:
			return False
		off = 16
		vos = list(struct.unpack_from(f"<{n}Q", raw, off))
		off += n * 8
		fc = []
		if self.sort_col is not None and n > 0:
			fc = list(struct.unpack_from(f"<{n}{self._sort_col_fmt}", raw, off))
			off += n * self._sort_col_size
		for d in dims:
			b = d.encode()
			if raw[off] != len(b) or raw[off + 1:off + 1 + len(b)] != b:
				return False
			off += 1 + len(b)
		self._chunk_start_offset = start_offset
		self._chunk_size = size
		self._chunk_data_len = data_len
		self._chunk_nblocks = n
		self._chunk_dims = tuple(dims)
		self._chunk_end_offset = start_offset + size + tail_len
		self._chunk_block_1st_record_virtual_offsets = vos
		self._chunk_block_first_coords = fc
		self._cache_tail(start_offset, {
			'chunk_size': size, 'data_len': data_len, 'nblocks': n,
			'dims': self._chunk_dims, 'end_offset': self._chunk_end_offset,
			'block_vos': np.frombuffer(raw, dtype='<u8', count=n, offset=16).copy(),
			'first_coords': np.array(fc),
		})
		return True

	def get_chunks(self):
		"""Yield per-chunk metadata (offsets, size, dims, block virtual offsets) for every chunk."""
		r = self._load_chunk(self.header['header_size'], jump=False)
		while r:
			yield [self._chunk_start_offset, self._chunk_size,
				   self._chunk_dims, self._chunk_data_len, self._chunk_end_offset,
				   self._chunk_nblocks, self._chunk_block_1st_record_virtual_offsets,
				   self._chunk_block_first_coords
				   ]
			r = self._load_chunk(jump=False)

	def summary_chunks(self, printout=True):
		"""Return (and optionally print) the per-chunk info DataFrame."""
		chunk_info = self.chunk_info  # triggers lazy build if needed
		if printout:
			try:
				sys.stdout.write('\t'.join(chunk_info.columns.tolist()) + '\n')
				for i, row in chunk_info.iterrows():
					sys.stdout.write('\t'.join([str(v) for v in row.tolist()]) + '\n')
				sys.stdout.flush()
			except BrokenPipeError:
				pass
			finally:
				self.close()
		# Return the DataFrame in both cases so callers can inspect it programmatically.
		return chunk_info

	def read_chunk_index(self):
		"""Read chunk index from end of file for O(1) chunk lookup.

		Returns dict mapping dim tuple -> {start, size, data_len, nblocks}.
		The entire CZIX region is read in a single I/O and parsed from an
		in-memory bytes buffer to minimise mmap/read syscalls.
		"""
		f = self._handle
		cur = f.tell()
		f.seek(0, 2)
		file_size = f.tell()
		if file_size < 36:
			f.seek(cur)
			return None
		# One tail read normally covers index_offset + the whole CZIX (a
		# per-cell file's index is ~1 KB); only a huge index (catcz'd cohort)
		# needs a second read. Each read is a syscall / HTTP request, so this
		# matters when thousands of files are opened.
		tail_len = min(file_size, _CZIX_TAIL_READ)
		f.seek(file_size - tail_len)
		tail = f.read(tail_len)
		if len(tail) != tail_len:
			f.seek(cur)
			return None
		index_offset = _struct_Q.unpack_from(tail, tail_len - 36)[0]
		if index_offset == 0 or index_offset >= file_size:
			f.seek(cur)
			return None
		tail_start = file_size - tail_len
		if index_offset >= tail_start:
			buf = tail[index_offset - tail_start:tail_len - 28]
			f.seek(cur)
			return self._parse_czix(buf)
		# Slurp the whole CZIX payload (magic + n_chunks + per-chunk entries)
		# in one read, then parse from the bytes buffer using unpack_from.
		# This avoids ~3 mmap.read() calls per chunk.
		f.seek(index_offset)
		buf = f.read(file_size - 28 - index_offset)
		f.seek(cur)
		return self._parse_czix(buf)

	def _parse_czix(self, buf):
		"""Parse an in-memory CZIX payload (magic + n_chunks + entries)."""
		n_chunk_dims = len(self.header['chunk_dims'])
		if _c_parse_czix is not None:
			res = _c_parse_czix(buf, n_chunk_dims)
			if res is None:
				return None
			idx, dim2cs = res
			# Stash the by-start dict so _summary_from_chunk_index can reuse it.
			self._czix_dim2cs = dim2cs
			return idx
		if len(buf) < 12 or buf[:4] != _chunk_index_magic:
			return None
		n_chunks = _struct_Q.unpack_from(buf, 4)[0]
		index = {}
		off = 12
		unpack_from_4Q = _struct_4Q.unpack_from
		for _ in range(n_chunks):
			dims = []
			for _d in range(n_chunk_dims):
				n = buf[off]
				off += 1
				dims.append(buf[off:off + n].decode())
				off += n
			start, size, data_len, nblocks = unpack_from_4Q(buf, off)
			off += 32
			index[tuple(dims)] = {
				'start': start, 'size': size, 'data_len': data_len,
				'nblocks': nblocks,
			}
		return index

	def _czix_entry_at(self, start_offset):
		"""``(dims, size, nblocks)`` of the chunk starting at ``start_offset``
		from the CZIX index, or None when no index is available (preset
		``chunk_index=`` readers never force the full parse). The lookup
		table is three sorted numpy arrays + the dims list (~30 B per chunk,
		so a 300k-chunk catcz'd cohort costs ~10 MB per Reader, not a dict)."""
		tab = getattr(self, '_czix_by_start', None)
		if tab is None:
			raw = getattr(self, '_raw_chunk_index_cached', None)
			if raw is None:
				return None
			dims_list = list(raw.keys())
			vals = np.array([(e['start'], e['size'], e['nblocks'])
			                 for e in raw.values()], dtype=np.int64).reshape(-1, 3)
			order = np.argsort(vals[:, 0], kind='stable')
			vals = vals[order]
			if not np.array_equal(order, np.arange(order.shape[0])):
				dims_list = [dims_list[i] for i in order]
			tab = self._czix_by_start = (np.ascontiguousarray(vals[:, 0]),
			                             vals[:, 1], vals[:, 2], dims_list)
		starts, sizes, nblocks, dims_list = tab
		i = int(np.searchsorted(starts, start_offset))
		if i >= starts.shape[0] or starts[i] != start_offset:
			return None
		return dims_list[i], int(sizes[i]), int(nblocks[i])
	
	def _summary_from_chunk_index(self, _cached=None):
		"""Build chunk_key2offset from the CZIX chunk index at the file tail.

		The Writer always appends a CZIX index at close time, so every
		well-formed .cz file can be opened with O(1) tail reads.

		Only the ``dims -> start`` mapping is built eagerly (what queries
		need). Tail offsets / nrow / nblocks used by :attr:`chunk_info`
		are derived lazily from the cached raw index to keep open fast.

		Parameters
		----------
		_cached : dict or None
			Pre-fetched result from :meth:`read_chunk_index` when the caller
			already read the index (avoids a second tail read).
		"""
		idx = _cached if _cached is not None else self.read_chunk_index()
		if idx is None:
			raise ValueError(
				f"No CZIX chunk index found in {self.input!r}: "
				"file is truncated or corrupted.")
		self._raw_chunk_index = idx
		cached_dim2cs = getattr(self, '_czix_dim2cs', None)
		if cached_dim2cs is not None:
			self.chunk_key2offset = cached_dim2cs
			self._czix_dim2cs = None
		else:
			self.chunk_key2offset = {dims: info['start'] for dims, info in idx.items()}

	def summary_blocks(self, printout=True):
		"""Return (and optionally print) a per-block summary across all chunks."""
		r = self._load_chunk(self.header['header_size'], jump=True)
		header = ['chunk_dims'] + ['block_start_offset', 'block_size',
								   'block_data_start', 'block_data_len']
		if printout:
			sys.stdout.write('\t'.join(header) + '\n')
		else:
			rows = []
		try:
			while r:
				self._handle.seek(self._chunk_start_offset + 10)
				chunk_info = [self._chunk_dims]
				if printout:
					sys.stdout.write(''.join(
						'\t'.join([str(v) for v in chunk_info + list(block)]) + '\n'
						for block in SummaryBczBlocks(self._handle)))
				else:
					for block in SummaryBczBlocks(self._handle):
						rows.append(chunk_info + list(block))
				r = self._load_chunk(jump=True)
			if printout:
				sys.stdout.flush()
		except BrokenPipeError:
			pass
		finally:
			if printout:
				self.close()
		if not printout:
			df = pd.DataFrame(rows, columns=header)
			return df

	def chunk2numpy(self, dims, reformat=False, index=None):
		"""Read an entire chunk as a numpy structured ndarray.

		This is the fastest single-cell read path: it skips the per-row
		Python tuple construction and the ``pd.DataFrame`` build that
		dominate :meth:`chunk2df`. Internally it calls
		:meth:`fetch_chunk_bytes` (which already runs DELTA decode and the
		Cython block fetcher) and views the raw bytes as a structured
		dtype with one field per column.

		Parameters
		----------
		dims : tuple
			Chunk key (e.g. ``('chr1',)``).
		reformat : bool, default False
			If True, decode bytes-typed columns ('s'/'c') into Python
			str (returned as a separate ``object`` ndarray, since numpy
			structured arrays can't hold variable-length str directly).
			Most analysis pipelines should leave this False and operate
			on the raw bytes columns.
		index : str, ``Reader``, dict or None, default None
			If given, restrict the returned rows to those whose 1-based
			primary IDs are listed in *index*. Typically a 1-D context
			index built by :func:`cytozip.index_context` (e.g. CG-only
			or CH-only sites). See :meth:`_resolve_index_ids` for accepted
			forms.

		Returns
		-------
		np.ndarray
			A structured ndarray of length ``len(chunk_bytes) //
			unit_size``. Field names are ``f0, f1, ...`` matching the
			header column order; access via
			``arr['f0']`` or use ``arr.view(np.recarray)`` for attribute
			access. The ``dtype.names`` and ``self.header['columns']``
			are positionally aligned.
		"""
		raw = self.fetch_chunk_bytes(dims)
		dtype = _build_record_dtype(self.header['formats'])
		# Resolve index BEFORE materializing the full chunk: when given,
		# we can gather directly from the zero-copy frombuffer view and
		# skip the O(chunk_size) full-chunk .copy() entirely (the gather
		# itself produces a small, owned copy).
		ids = (self._resolve_index_ids(index, dims)
		       if index is not None else None)
		if not raw:
			arr = np.empty(0, dtype=dtype)
		elif ids is not None:
			view = np.frombuffer(raw, dtype=dtype)
			if ids.size == 0:
				arr = np.empty(0, dtype=dtype)
			else:
				if ids.min() < 1 or ids.max() > view.size:
					raise ValueError(
						f"index ID out of range for chunk {dims}: "
						f"chunk has {view.size} rows, "
						f"min/max ID = {int(ids.min())}/{int(ids.max())}")
				arr = view[ids - 1]  # fancy-index → owned copy
		else:
			# np.frombuffer gives a zero-copy view; copy() so the caller owns
			# the memory (decompressed buffer can otherwise be freed).
			arr = np.frombuffer(raw, dtype=dtype).copy()
		if reformat:
			# For 's'/'c' columns the structured dtype field is V{n}
			# (opaque bytes). Decode them to Python str on the fly only
			# if asked.
			out = {}
			for i, (name, fmt) in enumerate(zip(self.header['columns'],
			                                    self.header['formats'])):
				if fmt[-1] in ('s', 'c'):
					# View the V{n} bytes as a fixed-length |S{n} array
					# then call .astype(str) — done in C.
					n = struct.calcsize(fmt)
					raw_col = arr[f'f{i}'].view(f'|S{n}')
					out[name] = np.char.decode(raw_col, 'utf-8')
				else:
					out[name] = arr[f'f{i}']
			return out
		return arr

	def _chunk2numpy_cached(self, dims):
		"""Internal: ``chunk2numpy(dims)`` with a small LRU cache.

		Used by :meth:`query_numpy` to make warm region queries — the
		same chunk hit repeatedly with different (start, end) windows —
		O(log N) numpy bisect on a cached array instead of repeatedly
		re-decompressing every block.

		Cache size is capped by ``self._chunk_array_cache_size`` (default 4).
		"""
		key = tuple(dims) if not isinstance(dims, tuple) else dims
		cache = self._chunk_array_cache
		hit = cache.get(key)
		if hit is not None:
			cache.move_to_end(key)
			return hit
		arr = self.chunk2numpy(key, reformat=False)
		cache[key] = arr
		if len(cache) > self._chunk_array_cache_size:
			cache.popitem(last=False)
		return arr

	def _cached_sort_column(self, dims, sort_col):
		"""Return a *contiguous* 1-D ndarray of the sort column for the
		given chunk. Cached alongside the structured array.

		Pulling the sort column out of a structured ndarray returns a
		strided view (stride = ``unit_size``). ``np.searchsorted`` on a
		strided array runs ~100× slower than on a contiguous buffer
		because it can't vectorize. We pay the contiguous-copy cost
		once per chunk and amortize over all subsequent region queries.
		"""
		key = tuple(dims) if not isinstance(dims, tuple) else dims
		ck = (key, int(sort_col))
		hit = self._chunk_sortcol_cache.get(ck)
		if hit is not None:
			self._chunk_sortcol_cache.move_to_end(ck)
			return hit
		arr = self._chunk2numpy_cached(key)
		col = np.ascontiguousarray(arr[f'f{sort_col}'])
		self._chunk_sortcol_cache[ck] = col
		if len(self._chunk_sortcol_cache) > self._chunk_array_cache_size:
			self._chunk_sortcol_cache.popitem(last=False)
		return col

	def query_numpy(self, chunk_key, start, end, reference=None,
	                sort_col=None, index=None):
		"""Vectorized region query — returns a structured ``np.ndarray``.

		~10× faster than :meth:`query` for warm in-process queries
		because it bypasses the per-record Python tuple loop and uses
		``np.searchsorted`` on a cached whole-chunk numpy array.

		Coordinate semantics
		--------------------
		``start`` / ``end`` are matched **inclusively** against the
		values stored in the sort column — i.e. ``[start, end]``,
		**not** the BED-style 0-based half-open ``[start, end)``.
		The coordinate base (0-based vs 1-based) is whatever was
		stored when the ``.cz`` file was built:

		* ``.cz`` produced by ``allc_to_cz`` / ``bam_to_cz`` /
		  the AllC reference builder uses **1-based** positions
		  (matching the ALLCools / tabix-on-allc.tsv.gz convention).
		* ``.cz`` produced from BED-like inputs preserves the source
		  coordinates as-is (typically 0-based), but bounds are still
		  applied *inclusively*.

		This differs from ``pytabix.query()``, which is 0-based
		half-open ``[start, end)`` regardless of the file's native base.

		Parameters
		----------
		chunk_key : str or tuple
			Chunk key, e.g. ``'chr1'`` or ``('chr1',)``.
		start, end : int
			Inclusive interval ``[start, end]`` on the sort column
			(see *Coordinate semantics* above).
		reference : str, ``Reader``, or None
			If given, treats this file as ref-aligned (e.g. ``mode='mc_cov'``)
			where positions live in ``reference``. Returns the same
			vectorized slice paired with the reference position column.
		sort_col : int or None
			0-based column index (into ``header['columns']``) to bisect on.
			Defaults to ``self.header['sort_col']``.
		index : str, ``Reader``, dict or None, default None
			Optional 1-D context index restricting rows to e.g. CG / CH
			sites. The intersection of the region ``[start, end]`` and
			the index is returned. See :meth:`chunk2numpy` for accepted
			forms.

		Returns
		-------
		np.ndarray
			Structured ndarray with one record per hit. When *reference*
			is supplied, returns ``(positions, records)`` where
			``positions`` is a 1-D int ndarray of coordinates pulled
			from the reference (same coordinate base as the reference
			``.cz`` — 1-based for ALLC-derived references).

		Notes
		-----
		:meth:`query_numpy` does **not** fully replace :meth:`query`.
		It is restricted to:

		* a single chunk_key per call (use :meth:`query_numpy_multi`
		  for many chunks);
		* point-bisection on a single numeric ``sort_col`` (no 2-column
		  ``[start_col, end_col]`` interval-overlap queries — for that,
		  use :meth:`query` with ``query_col=[s, e]``);
		* numeric columns only (no string columns).

		Its return value is a structured ndarray (or
		``(positions, records)`` tuple), without the chunk_key dims
		that :meth:`query` prepends to each record.
		"""
		# Single-interval case is just the batch case with N=1.
		# Delegate so all the searchsorted/ref-alignment logic lives in
		# one place (:meth:`query_numpy_chunk_batch`).
		return self.query_numpy_chunk_batch(
			chunk_key, [(start, end)], reference=reference, sort_col=sort_col,
			index=index,
		)[0]

	def query_numpy_chunk_batch(self, chunk_key, intervals, reference=None,
	                            sort_col=None, index=None):
		"""Vectorized many-region query within a single chunk.

		When you have hundreds/thousands of small intervals that all
		fall in the same chunk (e.g., all DMRs on chr1, or every gene
		body on a chromosome), this is much faster than calling
		:meth:`query_numpy` once per interval — the chunk is decoded
		and the sort column is loaded **exactly once**, then a single
		vectorized ``np.searchsorted`` resolves every interval.

		Parameters
		----------
		chunk_key : str or tuple
			Chunk key (e.g., ``'chr1'``).
		intervals : array-like, shape (N, 2) or list of (start, end)
			Inclusive ``[start, end]`` ranges (same coordinate semantics
			as :meth:`query_numpy` — bounds are inclusive on the value
			stored in the sort column; coordinate base follows the file,
			1-based for ALLC-derived ``.cz``).
		reference : str, ``Reader``, or None
			Same semantics as :meth:`query_numpy`.
		sort_col : int or None
			0-based column index (into ``header['columns']``) used for
			bisection.

		Returns
		-------
		list of np.ndarray
			One result array per input interval, in input order.  When
			*reference* is supplied, each entry is a ``(positions, records)``
			tuple, mirroring :meth:`query_numpy`.
		"""
		if isinstance(chunk_key, str):
			chunk_key = (chunk_key,)
		intervals = np.asarray(intervals, dtype=np.int64)
		if intervals.ndim == 1:
			intervals = intervals.reshape(-1, 2)
		if intervals.shape[1] != 2:
			raise ValueError("intervals must be shape (N, 2)")
		n = intervals.shape[0]

		# Resolve optional 1-D context index → 1-based row IDs (or None).
		# When given, we gather both the data array and the position array
		# down to only the index-selected rows BEFORE searchsorted, so the
		# region query is intersected with the context filter.
		ctx_ids = self._resolve_index_ids(index, chunk_key) if index is not None else None
		# Cache token for gathered-chunk reuse (None when no index).
		idx_tok = self._index_token(index) if index is not None else None

		if reference is None:
			sc = sort_col if sort_col is not None else self.header.get('sort_col')
			if sc is None or sc == _NO_SORT_COL:
				raise ValueError(
					"query_numpy_chunk_batch without reference requires sort_col index")
			if ctx_ids is None:
				arr = self._chunk2numpy_cached(chunk_key)
				if not len(arr):
					return [arr[0:0]] * n
				pos = self._cached_sort_column(chunk_key, sc)
			else:
				if ctx_ids.size == 0:
					empty_dtype = _build_record_dtype(self.header['formats'])
					return [np.empty(0, dtype=empty_dtype)] * n
				# Look up cached gather; fall back to compute + store.
				ck = (chunk_key, idx_tok, sc)
				cached = self._indexed_chunk_cache.get(ck)
				if cached is not None:
					self._indexed_chunk_cache.move_to_end(ck)
					arr, pos = cached
				else:
					base_arr = self._chunk2numpy_cached(chunk_key)
					if not len(base_arr):
						return [base_arr[0:0]] * n
					base_pos = self._cached_sort_column(chunk_key, sc)
					if ctx_ids.min() < 1 or ctx_ids.max() > len(base_arr):
						raise ValueError(
							f"index ID out of range for chunk {chunk_key}: "
							f"chunk has {len(base_arr)} rows, "
							f"min/max ID = {int(ctx_ids.min())}/{int(ctx_ids.max())}")
					gather = ctx_ids - 1
					arr = base_arr[gather]
					pos = np.ascontiguousarray(base_pos[gather])
					self._indexed_chunk_cache[ck] = (arr, pos)
					if len(self._indexed_chunk_cache) > self._chunk_array_cache_size:
						self._indexed_chunk_cache.popitem(last=False)
			# Cast intervals to position dtype for fast searchsorted.
			starts = intervals[:, 0].astype(pos.dtype, copy=False)
			ends = intervals[:, 1].astype(pos.dtype, copy=False)
			lo = pos.searchsorted(starts, side='left')
			hi = pos.searchsorted(ends, side='right')
			return [arr[lo[i]:hi[i]] for i in range(n)]

		# Ref-aligned mode. Point/region query -> random access on the ref.
		ref_reader = (Reader(reference, mmap_advise="random")
		              if isinstance(reference, str) else reference)
		try:
			ref_sc = sort_col if sort_col is not None else (
				ref_reader.header.get('sort_col'))
			if ref_sc is None or ref_sc == _NO_SORT_COL:
				raise ValueError(
					"query_numpy_chunk_batch with reference requires sort_col on reference")
			if ctx_ids is None:
				cell_arr = self._chunk2numpy_cached(chunk_key)
				if not len(cell_arr):
					empty = np.empty(0, dtype=np.uint64)
					return [(empty, cell_arr[0:0])] * n
				ref_pos = ref_reader._cached_sort_column(chunk_key, ref_sc)
				max_n = min(len(cell_arr), len(ref_pos))
			else:
				if ctx_ids.size == 0:
					cell_dtype = _build_record_dtype(self.header['formats'])
					empty_pos = np.empty(0, dtype=np.uint64)
					empty_arr = np.empty(0, dtype=cell_dtype)
					return [(empty_pos, empty_arr)] * n
				# Cache cell-side gathered array per (chunk_key, idx_tok),
				# and ref-side gathered positions per (chunk_key, ref_sc, idx_tok)
				# on the ref_reader itself.
				ck_cell = (chunk_key, idx_tok)
				cached_cell = self._indexed_chunk_cache.get(ck_cell)
				if cached_cell is not None:
					self._indexed_chunk_cache.move_to_end(ck_cell)
					cell_arr = cached_cell
				else:
					base_cell = self._chunk2numpy_cached(chunk_key)
					if not len(base_cell):
						empty = np.empty(0, dtype=np.uint64)
						return [(empty, base_cell[0:0])] * n
					if ctx_ids.min() < 1 or ctx_ids.max() > len(base_cell):
						# Some ctx IDs may exceed cell length when cell is
						# shorter than ref; clip silently to common range.
						usable = ctx_ids[(ctx_ids >= 1) & (ctx_ids <= len(base_cell))]
						gather = usable - 1
					else:
						gather = ctx_ids - 1
					cell_arr = base_cell[gather]
					self._indexed_chunk_cache[ck_cell] = cell_arr
					if len(self._indexed_chunk_cache) > self._chunk_array_cache_size:
						self._indexed_chunk_cache.popitem(last=False)
				ck_ref = (chunk_key, ref_sc, idx_tok)
				cached_ref = ref_reader._indexed_sortcol_cache.get(ck_ref)
				if cached_ref is not None:
					ref_reader._indexed_sortcol_cache.move_to_end(ck_ref)
					ref_pos = cached_ref
				else:
					base_ref_pos = ref_reader._cached_sort_column(chunk_key, ref_sc)
					ids_for_ref = ctx_ids
					if ids_for_ref.max() > len(base_ref_pos):
						ids_for_ref = ids_for_ref[(ids_for_ref >= 1)
						                          & (ids_for_ref <= len(base_ref_pos))]
					ref_pos = np.ascontiguousarray(base_ref_pos[ids_for_ref - 1])
					ref_reader._indexed_sortcol_cache[ck_ref] = ref_pos
					if len(ref_reader._indexed_sortcol_cache) > ref_reader._chunk_array_cache_size:
						ref_reader._indexed_sortcol_cache.popitem(last=False)
				max_n = min(len(cell_arr), len(ref_pos))
			starts = intervals[:, 0].astype(ref_pos.dtype, copy=False)
			ends = intervals[:, 1].astype(ref_pos.dtype, copy=False)
			lo = ref_pos.searchsorted(starts, side='left')
			hi = ref_pos.searchsorted(ends, side='right')
			lo = np.minimum(lo, max_n)
			hi = np.minimum(hi, max_n)
			return [(ref_pos[lo[i]:hi[i]], cell_arr[lo[i]:hi[i]])
			        for i in range(n)]
		finally:
			if isinstance(reference, str):
				ref_reader.close()

	def query_numpy_multi(self, regions, reference=None, sort_col=None,
	                      max_workers=None, index=None):
		"""Vectorized multi-region query with thread-pool parallelism.

		Runs many :meth:`query_numpy` calls concurrently using a thread
		pool with **per-thread Reader instances** (the underlying file
		handle isn't thread-safe).  Useful when scanning thousands of
		small intervals (e.g., gene bodies, DMRs) over cold chunks:
		decompression releases the GIL, so threads scale well.

		Parameters
		----------
		regions : iterable of (chunk_key, start, end)
			Each chunk_key is a str or tuple.
		reference : str, ``Reader``, or None
			Same semantics as :meth:`query_numpy`.  Each worker thread
			opens its own reference Reader as well.
		sort_col : int or None
			Forwarded to :meth:`query_numpy` (0-based column index).
		max_workers : int or None
			Thread count.  Defaults to ``min(8, len(regions))`` or the
			value of ``CYTOZIP_QUERY_THREADS`` if set.

		Returns
		-------
		list
			One result per input region, in the same order, with the same
			shape as :meth:`query_numpy` returns.
		"""
		import os as _os
		import threading
		from concurrent.futures import ThreadPoolExecutor

		regions = list(regions)
		if not regions:
			return []
		env_t = _os.environ.get("CYTOZIP_QUERY_THREADS")
		if max_workers is None:
			if env_t:
				max_workers = max(1, int(env_t))
			else:
				max_workers = min(8, len(regions))

		# Single-thread fast path: reuse self.
		if max_workers <= 1 or len(regions) == 1:
			ref_obj = (Reader(reference, mmap_advise="random")
			           if isinstance(reference, str) else reference)
			try:
				return [self.query_numpy(ck, s, e, reference=ref_obj,
				                         sort_col=sort_col, index=index)
				        for (ck, s, e) in regions]
			finally:
				if isinstance(reference, str):
					ref_obj.close()

		# Per-thread Reader (shared file handles aren't thread-safe).
		path = getattr(self, 'input', None)
		if not isinstance(path, str):
			# Can't reopen (fileobj-backed); fall back to serial.
			return self.query_numpy_multi(regions, reference=reference,
			                              sort_col=sort_col, max_workers=1,
			                              index=index)

		ref_path = None
		if reference is not None:
			if isinstance(reference, str):
				ref_path = reference
			else:
				ref_path = getattr(reference, 'input', None)
				if not isinstance(ref_path, str):
					ref_path = None
		# For thread pool: if `index` is a Reader, capture its path so each
		# worker thread can open its own (Reader is not thread-safe). dicts
		# and str paths are safe to share.
		index_path = None
		index_for_workers = index
		if isinstance(index, Reader):
			ip = getattr(index, 'input', None)
			if isinstance(ip, str):
				index_path = ip
				index_for_workers = None  # workers will open their own
		_local = threading.local()
		_openers = []  # track to close at end

		def _get_reader():
			r = getattr(_local, 'r', None)
			if r is None:
				# Point/region queries -> random access; skip whole-file prefetch.
				r = Reader(path, mmap_advise="random")
				_local.r = r
				_openers.append(r)
				if reference is not None:
					if ref_path is not None:
						rr = Reader(ref_path, mmap_advise="random")
						_openers.append(rr)
						_local.ref = rr
					else:
						_local.ref = reference  # not openable, share (risky)
				else:
					_local.ref = None
				if index_path is not None:
					ir = Reader(index_path, mmap_advise="random")
					_openers.append(ir)
					_local.index = ir
				else:
					_local.index = index_for_workers
			return r, _local.ref, _local.index

		def _one(args):
			ck, s, e = args
			r, ref, idx = _get_reader()
			return r.query_numpy(ck, s, e, reference=ref, sort_col=sort_col,
			                     index=idx)

		try:
			with ThreadPoolExecutor(max_workers=max_workers) as ex:
				return list(ex.map(_one, regions))
		finally:
			for r in _openers:
				try:
					r.close()
				except Exception:
					pass

	def chunk2df(self, dims, reformat=True, index=None, reference=None,
				 drop_zero_cov=True, cov_col='cov'):
		"""Read an entire chunk into a pandas DataFrame.

		Builds the structured ndarray once via the C/numpy fast path,
		then materializes a (mostly zero-copy) DataFrame on top of it.

		Parameters
		----------
		dims : tuple
			chunk_key key identifying the chunk (e.g., ``('chr1',)``).
		reformat : bool, default True
			Controls how byte-typed string columns (struct formats ``s`` /
			``c`` — e.g. ``strand``, ``context``) are represented in the
			returned DataFrame. Numeric columns are unaffected.

			* ``True`` (default): decode those columns from raw bytes into
			  NumPy Unicode strings (``np.char.decode(..., 'utf-8')``). The
			  DataFrame then shows readable values like ``'CGN'`` / ``'+'``
			  and supports printing, string comparison
			  (``df['context'] == 'CGN'``) and ``to_csv``. This is what you
			  want for analysis / inspection.
			* ``False``: keep those columns as opaque ``|V{n}`` byte views
			  (zero-copy, slightly faster / less memory). pandas cannot
			  print or compare them — you get raw ``b'...'`` blobs. Only
			  useful when feeding the DataFrame straight back into another
			  binary path where the decode would be wasted.

			Files with no string columns (e.g. numeric ``mc`` / ``cov``)
			are unaffected either way — the decode branch only touches
			``s`` / ``c`` columns.
		index : str, ``Reader``, dict or None, default None
			Optional 1-D context index (e.g. CG / CH) restricting the
			rows returned. See :meth:`chunk2numpy` for accepted forms.
		reference : str, ``Reader`` or None, default None
			Row-aligned reference ``.cz`` whose columns (e.g.
			``pos`` / ``strand`` / ``context``) are **prepended** to the
			returned DataFrame. Needed for ``mc_cov`` cells that store
			only ``mc`` / ``cov`` and no coordinates. When *self* is a
			1-D context index (columns ``['ID']``), the reference rows are
			gathered by those IDs instead of row-aligned.
		drop_zero_cov : bool, default True
			If True and the ``cov_col`` column is present, drop rows whose
			coverage is 0 (keeps only ``> 0``), reducing memory and
			size. No effect on files without that column
			(e.g. methylation-array beta files).
		cov_col : str, default ``'cov'``
			Name (from ``header['columns']``) of the coverage column used by
			``drop_zero_cov``. Set this when the file uses a custom coverage
			column name.
		"""
		if isinstance(dims, str):
			dims = tuple([dims])
		self_cols = self.header['columns']
		self_fmts = self.header['formats']

		# ---- Resolve reference reader (path or Reader) ------------------
		ref_reader = None
		close_ref = False
		id_join = False
		if reference is not None:
			if isinstance(reference, Reader):
				ref_reader = reference
			else:
				# Single-chunk read -> random access on the reference.
				ref_reader = Reader(_resolve_ref_path(reference),
				                    mmap_advise="random")
				close_ref = True
			# `self` is a 1-D context index -> gather ref rows by ID.
			if self_cols == ['ID'] and self_fmts == ['I']:
				id_join = True
		try:
			self_dtype = _build_record_dtype(self_fmts)
			raw = self.fetch_chunk_bytes(dims)
			arr = (np.frombuffer(raw, dtype=self_dtype) if raw
				   else np.empty(0, dtype=self_dtype))

			ref_cols = ref_fmts = None
			ref_arr = None
			if ref_reader is not None:
				ref_cols = ref_reader.header['columns']
				ref_fmts = ref_reader.header['formats']
				ref_raw = ref_reader.fetch_chunk_bytes(dims)
				ref_dtype = _build_record_dtype(ref_fmts)
				ref_arr = (np.frombuffer(ref_raw, dtype=ref_dtype) if ref_raw
						   else np.empty(0, dtype=ref_dtype))
				if id_join:
					ids = arr['f0'].astype(np.int64) - 1
					if ids.size and (ids.min() < 0 or ids.max() >= ref_arr.size):
						raise ValueError(
							f"index ID out of range for chunk {dims}: ref has "
							f"{ref_arr.size} rows")
					ref_arr = ref_arr[ids]
				elif len(ref_arr) != len(arr):
					raise ValueError(
						f"reference not row-aligned for chunk {dims}: cell has "
						f"{len(arr)} rows, ref has {len(ref_arr)}")

			selected = False
			# ---- Context-index filter (gather self + ref together) -----
			if index is not None and not id_join:
				ctx_ids = self._resolve_index_ids(index, dims)
				if ctx_ids is None:
					ctx_ids = np.empty(0, dtype=np.int64)
				n_rows = (len(arr) if ref_arr is None
						  else min(len(arr), len(ref_arr)))
				if ctx_ids.size and (ctx_ids.min() < 1 or ctx_ids.max() > n_rows):
					raise ValueError(
						f"index ID out of range for chunk {dims}: rows={n_rows}")
				gather = ctx_ids - 1
				arr = arr[gather]
				if ref_arr is not None:
					ref_arr = ref_arr[gather]
				selected = True

			# ---- Drop cov==0 rows --------------------------------------
			if drop_zero_cov and cov_col in self_cols:
				ci = self_cols.index(cov_col)
				mask = arr[f'f{ci}'] > 0
				if not mask.all():
					arr = arr[mask]
					if ref_arr is not None:
						ref_arr = ref_arr[mask]
					selected = True

			# frombuffer views are read-only; own the memory when no
			# fancy-index already produced an owned copy.
			if not selected:
				arr = arr.copy()
				if ref_arr is not None and ref_arr.base is not None:
					ref_arr = ref_arr.copy()

			# ---- Build DataFrame: ref columns first, then self ---------
			data = {}
			out_cols = []
			if ref_arr is not None:
				for i, (col, fmt) in enumerate(zip(ref_cols, ref_fmts)):
					field = ref_arr[f'f{i}']
					if reformat and fmt[-1] in ('s', 'c'):
						n = struct.calcsize(fmt)
						data[col] = np.char.decode(field.view(f'|S{n}'), 'utf-8')
					else:
						data[col] = field
					out_cols.append(col)
			for i, (col, fmt) in enumerate(zip(self_cols, self_fmts)):
				field = arr[f'f{i}']
				if reformat and fmt[-1] in ('s', 'c'):
					n = struct.calcsize(fmt)
					data[col] = np.char.decode(field.view(f'|S{n}'), 'utf-8')
				else:
					data[col] = field
				out_cols.append(col)
			return pd.DataFrame(data, columns=out_cols, copy=False)
		finally:
			if close_ref:
				ref_reader.close()

	def to_df(self, reference=None, index=None, where=None, chunk_order=None,
			  add_dims=True, reformat=True, drop_zero_cov=True, cov_col='cov'):
		"""Read the whole ``.cz`` file into a single pandas DataFrame.

		Concatenates every (or a filtered subset of) chunk. Memory-
		efficient: per-column arrays are accumulated across chunks and
		joined with a **single** ``np.concatenate`` per column at the end
		(no intermediate per-chunk DataFrames, no ``pd.concat`` copy).

		.. warning::
			Materialising a whole file is memory-heavy — a single human
			chromosome reference has ~1e8 rows. For large files restrict
			with ``where`` / ``chunk_order`` / ``index``, keep
			``drop_zero_cov=True``, or iterate per chunk with
			:meth:`chunk2df` instead.

		Parameters
		----------
		reference : str, ``Reader`` or None, default None
			Row-aligned reference ``.cz`` whose columns (e.g.
			``pos`` / ``strand`` / ``context``) are **prepended** to every
			row. A path is opened **once** here and reused across all
			chunks. Forwarded to :meth:`chunk2df` (see there for id-join /
			row-align semantics).
		index : str, ``Reader``, dict or None, default None
			Optional 1-D context index (e.g. CG / CH) restricting the rows
			returned. A str path is opened once and reused across chunks.
			Forwarded to :meth:`chunk2df`.
		where : dict, optional
			Filter chunks by chunk-key values, e.g. ``{'chrom': 'chr1'}``.
			Cannot be combined with ``chunk_order``.
		chunk_order : None, str, list or tuple
			Explicit chunk order / subset (same semantics as
			:meth:`to_bgzip`). ``None`` (default) uses all chunks in
			natural order; a comma-separated string (``"chr1,chr2"``) or a
			list of chunk-key tuples is also accepted.
		add_dims : bool, default True
			Prepend the chunk-key columns (e.g. ``chrom``). These identify
			which chunk each row came from and are **not** included by
			:meth:`chunk2df` alone.
		reformat : bool, default True
			Decode byte-typed string columns (``strand`` / ``context``)
			into readable strings. Forwarded to :meth:`chunk2df` (see
			there for the full explanation).
		drop_zero_cov : bool, default True
			If True and the ``cov_col`` column exists, drop rows whose
			coverage is 0 (keep only ``> 0``) to save memory / size. No
			effect on files without that column. Forwarded to
			:meth:`chunk2df`.
		cov_col : str, default ``'cov'``
			Name (from ``header['columns']``) of the coverage column used by
			``drop_zero_cov``. Set this when the file names its coverage column
			differently. Forwarded to :meth:`chunk2df`.
		"""
		# Whole-file scan: sequential readahead + drop-behind keeps RSS low.
		self.advise_sequential()
		if chunk_order is not None and where is not None:
			raise ValueError("Pass either `chunk_order` or `where`, not both.")
		if chunk_order is None:
			chunk_info = self.chunk_info.copy()
			if where is not None:
				for d, v in where.items():
					chunk_info = chunk_info.loc[chunk_info[d] == v]
			dims_list = chunk_info.index.tolist()
		elif isinstance(chunk_order, str):
			dims_list = [tuple([d]) for d in chunk_order.split(',')]
		elif isinstance(chunk_order, (list, tuple)):
			if chunk_order and isinstance(chunk_order[0], str):
				dims_list = [tuple([d]) for d in chunk_order]
			else:
				dims_list = list(chunk_order)
		else:
			raise ValueError("chunk_order format not recognized")

		# Open reference / index once (path -> Reader) and reuse across
		# chunks so we don't re-open + re-parse them per chunk.
		close_ref = False
		ref_reader = reference
		if reference is not None and not isinstance(reference, Reader):
			# Reference is scanned genome-wide alongside self -> sequential.
			ref_reader = Reader(_resolve_ref_path(reference),
			                    mmap_advise="sequential")
			close_ref = True
		close_index = False
		index_obj = index
		if index is not None and isinstance(index, str):
			index_obj = Reader(index, mmap_advise="random")
			close_index = True

		chunk_dims = self.header['chunk_dims']
		ref_cols = list(ref_reader.header['columns']) if ref_reader is not None else []
		data_cols = ref_cols + list(self.header['columns'])
		try:
			col_parts = {c: [] for c in data_cols}
			dim_parts = [[] for _ in chunk_dims] if add_dims else None
			for d in dims_list:
				if d not in self.chunk_key2offset:
					continue
				df = self.chunk2df(d, reformat=reformat, index=index_obj,
								   reference=ref_reader,
								   drop_zero_cov=drop_zero_cov, cov_col=cov_col)
				m = len(df)
				if m == 0:
					continue
				for c in data_cols:
					col_parts[c].append(df[c].to_numpy())
				if add_dims:
					for j in range(len(chunk_dims)):
						dim_parts[j].append(np.full(m, d[j]))
			# Assemble one DataFrame via a single concat per column.
			data = {}
			if add_dims:
				for j, name in enumerate(chunk_dims):
					data[name] = (np.concatenate(dim_parts[j]) if dim_parts[j]
								  else np.array([], dtype=object))
			for c in data_cols:
				data[c] = (np.concatenate(col_parts[c]) if col_parts[c]
						   else np.array([]))
			final_cols = (list(chunk_dims) if add_dims else []) + data_cols
			return pd.DataFrame(data, columns=final_cols, copy=False)
		finally:
			if close_ref:
				ref_reader.close()
			if close_index:
				index_obj.close()


	def _load_block(self, start_offset=None, cache=True):
		"""Load and decompress a single block into ``self._buffer``.

		If *start_offset* is None, the next sequential block is loaded.
		Otherwise, seek to the given physical file position first.
		After loading, ``self._buffer`` holds the decompressed data and
		``self._within_block_offset`` is reset to 0. ``cache=False`` skips
		the decoded-block LRU (for bulk sweeps that never revisit a block;
		the cache is still consulted for hits).
		"""
		if start_offset is None:
			# If the file is being read sequentially, then _handle.tell()
			# should be pointing at the start of the next block.
			# However, if seek has been used, we can't assume that.
			start_offset = self._block_start_offset + self._block_raw_length
		elif start_offset == self._block_start_offset:
			self._within_block_offset = 0
			return
		# Bounded LRU of decoded blocks (``max_cache`` entries, i.e. up to
		# ``max_cache * 256KB``): random-access patterns (id lookups, region
		# queries, window loaders hopping between neighbouring blocks)
		# re-touch the same blocks; serving them from memory skips the
		# seek + inflate + delta-decode. Decoded buffers are immutable
		# bytes, so sharing them is safe.
		lru = self._block_cache
		hit = lru.get(start_offset)
		if hit is not None:
			lru.move_to_end(start_offset)
			block_size, self._buffer = hit
			self._block_start_offset = start_offset
			self._block_raw_length = block_size
			self._within_block_offset = 0
			# Keep the handle positioned as after a real read so a following
			# sequential ``_load_block()`` continues at the next block.
			self._handle.seek(start_offset + block_size)
			return
		# Now load the block
		if self._handle is None and getattr(self, '_detached', False):
			self.reattach()
		self._block_start_offset = start_offset
		end = self._block_end_offset(start_offset)
		try:
			if end is not None:
				# Block boundaries known (chunk tail loaded): ONE read of the
				# exact compressed span, inflate from memory. The generic
				# path below costs 4 reads per block (magic, size, payload,
				# trailer) -- ~4 syscalls / HTTP requests.
				raw = _read_exact(self._handle, start_offset, end - start_offset)
				block_size, self._buffer = _load_bcz_block(io.BytesIO(raw), True)
				self._handle.seek(start_offset + block_size)
			else:
				self._handle.seek(start_offset)
				block_size, self._buffer = _load_bcz_block(self._handle, True)
		except StopIteration:  # EOF
			block_size = 0
			self._buffer = b""
		self._within_block_offset = 0
		self._block_raw_length = block_size
		self._delta_decode_buffer()
		if cache is not False and block_size:
			cache = self._block_cache
			cache[start_offset] = (block_size, self._buffer)
			if len(cache) > self.max_cache:
				cache.popitem(last=False)

	def _block_end_offset(self, start_offset):
		"""End (exclusive) file offset of the block starting at
		``start_offset`` in the currently loaded chunk, or None when the block
		table is not loaded / the offset is not one of its blocks."""
		vos = self._chunk_block_1st_record_virtual_offsets
		if not vos or self._chunk_start_offset is None:
			return None
		key = start_offset << _VO_OFFSET_BITS
		i = bisect.bisect_left(vos, key)
		if i >= len(vos) or (vos[i] >> _VO_OFFSET_BITS) != start_offset:
			return None
		if i + 1 < len(vos):
			return vos[i + 1] >> _VO_OFFSET_BITS
		return self._chunk_start_offset + self._chunk_size

	def _load_blocks_span(self, blk0, blk1):
		"""Inflate blocks ``blk0..blk1`` (inclusive indices into the loaded
		chunk's block table) with ONE read of their contiguous compressed
		span. Returns the list of decoded (delta-decoded) block buffers.
		Blocks already in the decoded-block LRU are served from it only when
		the whole range is cached; otherwise the span is read in full."""
		vos = self._chunk_block_1st_record_virtual_offsets
		if blk0 < 0 or blk1 >= len(vos) or blk1 < blk0:
			raise IndexError(f"block range {blk0}..{blk1} outside 0..{len(vos) - 1}")
		starts = [vos[b] >> _VO_OFFSET_BITS for b in range(blk0, blk1 + 1)]
		lru = self._block_cache
		hits = [lru.get(s) for s in starts]
		if all(h is not None for h in hits):
			return [h[1] for h in hits]
		if blk1 + 1 < len(vos):
			end = vos[blk1 + 1] >> _VO_OFFSET_BITS
		else:
			end = self._chunk_start_offset + self._chunk_size
		raw = _read_exact(self._handle, starts[0], end - starts[0])
		bio = io.BytesIO(raw)
		out = []
		for s in starts:
			bio.seek(s - starts[0])
			_bs, buf = _load_bcz_block(bio, True)
			out.append(self._delta_decode_block_bytes(buf))
		# Leave the reader's single-block state consistent with the last block.
		self._block_start_offset = starts[-1]
		self._block_raw_length = end - starts[-1]
		self._buffer = out[-1]
		self._within_block_offset = 0
		self._handle.seek(end)
		return out

	def _delta_decode_block_bytes(self, buf):
		"""Return one decompressed block with its delta columns decoded.

		Delta encoding is per block (each block starts with an absolute
		value, followed by differences), so this must be applied to every
		block **individually**, before blocks are concatenated. Uses the
		Cython kernel when available, otherwise a numpy ``cumsum``; both the
		block path (:meth:`_load_block`) and the whole-chunk fallbacks
		(:meth:`fetch_chunk_bytes`, :meth:`__fetch__`) go through here so a
		build without the accelerator decodes exactly the same way.
		"""
		if not self._delta_cols or len(buf) < self._unit_size:
			return buf
		if not isinstance(buf, bytes):
			buf = bytes(buf)
		if _c_delta_decode_block is not None:
			return _c_delta_decode_block(
				buf, self._delta_np_dtype, self._delta_col_names)
		n_rec = len(buf) // self._unit_size
		body_len = n_rec * self._unit_size
		arr = np.frombuffer(buf, dtype=self._delta_np_dtype, count=n_rec).copy()
		if n_rec > 1:
			for name in self._delta_col_names:
				arr[name] = np.cumsum(arr[name])
		if body_len == len(buf):
			return arr.tobytes()
		return arr.tobytes() + buf[body_len:]

	def _delta_decode_buffer(self):
		"""Undo per-column delta encoding of ``self._buffer`` in place."""
		# Delta files are always written record-aligned, so the buffer holds
		# an integral number of records starting at byte 0 and there is no
		# partial leading/trailing record to preserve.
		if self._delta_cols and len(self._buffer) >= self._unit_size:
			self._buffer = self._delta_decode_block_bytes(self._buffer)

	def _decode_record(self, values, stringify_numeric):
		"""Decode bytes fields to UTF-8 strings; optionally stringify numeric fields.

		Shared core of :meth:`_byte2str` (TSV/print path) and
		:meth:`_byte2real` (Python API path).
		"""
		mask = self._str_col_mask
		if stringify_numeric:
			return [str(v, 'utf-8') if mask[i] else str(v) for i, v in enumerate(values)]
		return [str(v, 'utf-8') if mask[i] else v for i, v in enumerate(values)]

	def _row_tsv_formatter(self):
		"""Return a callable mapping a record tuple to its tab-joined text
		(identical to ``'\\t'.join(self._byte2str(row))``). For all-numeric
		formats this is a precomputed ``'%s\\t%s...'`` template, several
		times faster than per-field ``str`` + list + join."""
		mask = self._str_col_mask
		if not any(mask):
			return '\t'.join(['%s'] * len(mask)).__mod__
		b2s = self._byte2str
		return lambda row: '\t'.join(b2s(row))

	def _byte2str(self, values):
		"""Record tuple → list of printable strings (all fields stringified)."""
		return self._decode_record(values, stringify_numeric=True)

	def _byte2real(self, values):
		"""Record tuple → list with bytes fields decoded; numerics kept native."""
		return self._decode_record(values, stringify_numeric=False)

	def view(self, show_dims=None, header=True, chunk_order=None,
			 where=None, reference=None, index=None):
		"""
		View .cz file.

		Parameters
		----------
		show_dims : int, str or list of int
			Index (or comma-separated indices) into ``header['chunk_dims']``;
			the corresponding chunk-key columns will be prepended to each
			output row (e.g. sampleID, chrom). Default is None.
		header : bool
			whether to print the header.
		chunk_order : None, list, tuple or file path
			Order in which to traverse chunks.
			If None (default): use the natural chunk order stored in the
			.cz file.
			If list/tuple: use this sequence of chunk-key tuples as the
			traversal order and print records.
			If a file path: use the first ``len(show_dims)`` columns of
			the file as the traversal order; no header is allowed and
			fields must be tab-separated.
		where : dict, optional
			Filter chunks by chunk-key values, e.g.
			``{'sampleID': 'cell1', 'chrom': 'chr1'}``. Cannot be combined
			with ``chunk_order``.
		reference : str, optional
			Path to a row-aligned reference .cz file whose columns will be
			prepended to each record.
		index : str, ``Reader``, dict or None, optional
			A 1-D context index (e.g. CG / CH; produced by
			:func:`cytozip.index_context`) restricting the rows printed
			to those whose 1-based primary IDs are listed in *index*.
			Independent of *reference*: pass both to view a row-aligned
			reference + cell joined on chrom and additionally restricted
			to the context positions. See :meth:`chunk2numpy` for accepted
			forms.

		Returns
		-------

		"""
		# Whole-file scan: sequential readahead + drop-behind keeps RSS low.
		self.advise_sequential()
		if isinstance(show_dims, int):
			show_dims = [show_dims]
		elif isinstance(show_dims, str):
			show_dims = [int(i) for i in show_dims.split(',')]

		if chunk_order is not None and where is not None:
			raise ValueError("Pass either `chunk_order` or `where`, not both.")

		if chunk_order is None:
			chunk_info = self.chunk_info.copy()
			if where is not None:
				for d, v in where.items():
					chunk_info = chunk_info.loc[chunk_info[d] == v]
			chunk_order = chunk_info.index.tolist()
		else:
			# equal to query chromosome if self.header['chunk_dims'][0]==chrom
			if isinstance(chunk_order, str):
				order_path = os.path.abspath(os.path.expanduser(chunk_order))
				if os.path.exists(order_path):
					chunk_order = pd.read_csv(order_path, sep='\t', header=None,
											usecols=show_dims)[show_dims].apply(lambda x: tuple(x.tolist()),
																			  axis=1).tolist()
				else:
					chunk_order = chunk_order.split(',')
			if isinstance(chunk_order, (list, tuple)) and isinstance(chunk_order[0], str):
				chunk_order = [tuple([o]) for o in chunk_order]
			if not isinstance(chunk_order, (list, tuple, np.ndarray)):
				raise ValueError("input of chunk_order is not corrected !")

		ref_reader = None
		id_join = False  # True if `self` is a context-index (single 'ID' column)
		if not reference is None:
			reference = _resolve_ref_path(reference)
			ref_reader = Reader(reference, mmap_advise="sequential")
			# Auto-detect a 1-D context index produced by `index_context`:
			# a single uint32 'ID' column. In that case `self` does NOT
			# row-align with `ref` -- it stores 1-based row pointers into
			# `ref`. Switch to gather-by-ID mode.
			if (self.header['columns'] == ['ID']
					and self.header['formats'] == ['I']):
				id_join = True
		if not show_dims is None:
			header_columns = [self.header['chunk_dims'][t] for t in show_dims]
			dim_header = "\t".join(header_columns) + '\t'
		else:
			dim_header = ''

		# ---- Build numpy structured dtypes for zero-copy decoding -------
		self_np_dtype = _make_np_dtype(self.header['formats'],
									   self.header['columns'])
		_self_cols = self.header['columns']
		_self_str_cols = [c for c, f in zip(_self_cols, self.header['formats'])
						  if f[-1] in ('s', 'c')]
		ref_np_dtype = None
		if ref_reader is not None:
			ref_np_dtype = _make_np_dtype(ref_reader.header['formats'],
										  ref_reader.header['columns'])
			_ref_cols = ref_reader.header['columns']
			_ref_str_cols = [c for c, f in zip(_ref_cols, ref_reader.header['formats'])
							 if f[-1] in ('s', 'c')]

		# Write to binary stdout to avoid per-row text encoding overhead.
		out = sys.stdout.buffer if hasattr(sys.stdout, 'buffer') else sys.stdout
		_write = out.write
		if header:
			if ref_reader is not None:
				columns = ref_reader.header['columns'] + self.header['columns']
			else:
				columns = self.header['columns']
			_write((dim_header + "\t".join(columns) + '\n').encode())

		try:
			VIEW_BATCH = 1_000_000  # rows per to_csv call
			for d in chunk_order:  # list of chunk-key tuples
				if d not in self.chunk_key2offset:
					continue
				if not show_dims is None:
					dim_prefix = "\t".join([d[t] for t in show_dims]) + '\t'
				else:
					dim_prefix = ''

				# Bulk-decompress the entire chunk and decode via numpy.
				raw = self.fetch_chunk_bytes(d)
				if not raw:
					continue
				arr = np.frombuffer(raw, dtype=self_np_dtype)

				ref_arr = None
				if ref_reader is not None:
					ref_raw = ref_reader.fetch_chunk_bytes(d)
					if not ref_raw:
						raise ValueError(
							f"reference {reference} not matched.")
					ref_arr = np.frombuffer(ref_raw, dtype=ref_np_dtype)
					if id_join:
						# `arr` holds 1-based row pointers into ref_arr;
						# gather to align with index rows.
						ids = arr['ID'].astype(np.int64) - 1
						if ids.size and (ids.min() < 0
						                 or ids.max() >= ref_arr.size):
							raise ValueError(
								f"index ID out of range for chunk {d}: "
								f"ref has {ref_arr.size} rows, "
								f"min/max ID = {int(ids.min()) + 1}/"
								f"{int(ids.max()) + 1}")
						ref_arr = ref_arr[ids]
					elif len(ref_arr) != len(arr):
						raise ValueError(
							f"reference {reference} not matched.")

				# Optional context-index filter: gather both `arr` and
				# `ref_arr` (row-aligned) to the index-selected positions.
				# Skipped when `id_join` is in effect (then `self` IS the
				# index; filtering it again would be redundant).
				if index is not None and not id_join:
					ctx_ids = self._resolve_index_ids(index, d)
					if ctx_ids is None or ctx_ids.size == 0:
						continue
					n_rows = len(arr) if ref_arr is None else min(
						len(arr), len(ref_arr))
					if ctx_ids.min() < 1 or ctx_ids.max() > n_rows:
						raise ValueError(
							f"index ID out of range for chunk {d}: "
							f"rows={n_rows}, "
							f"min/max ID = {int(ctx_ids.min())}/"
							f"{int(ctx_ids.max())}")
					gather = ctx_ids - 1
					arr = arr[gather]
					if ref_arr is not None:
						ref_arr = ref_arr[gather]

				# Process the chunk in batches to bound memory.
				n = len(arr)
				for s in range(0, n, VIEW_BATCH):
					e = min(s + VIEW_BATCH, n)
					arr_b = arr[s:e]
					cols = {}
					if ref_arr is not None:
						ref_b = ref_arr[s:e]
						for col in _ref_cols:
							cols[col] = ref_b[col]
					for col in _self_cols:
						cols[col] = arr_b[col]
					df = pd.DataFrame(cols, copy=False)
					for col in _self_str_cols:
						df[col] = df[col].str.decode('utf-8')
					if ref_arr is not None:
						for col in _ref_str_cols:
							if col in df.columns:
								df[col] = df[col].str.decode('utf-8')

					buf = df.to_csv(None, sep='\t', header=False, index=False)
					if dim_prefix:
						# Replace all but the trailing '\n' with '\n' + prefix
						buf = dim_prefix + buf.replace(
							'\n', '\n' + dim_prefix, buf.count('\n') - 1)
					try:
						_write(buf.encode())
					except (BrokenPipeError, OSError):
						return
		finally:
			try:
				out.flush()
			except Exception:
				pass
			self.close()
			if ref_reader is not None:
				ref_reader.close()

	def to_bgzip(self, output, reference=None, chunk_order=None,
			 where=None, tabix=True, cov_col=None, allc_format=False):
		"""Convert a .cz file to a bgzip-compressed TSV (``.tsv.gz``).

		The output is bgzip (BGZF) compressed and tabix-indexable. The
		exact column layout is data-driven, so this works for both
		BS-seq (allc.tsv.gz) and methylation-array (probe-level beta)
		.cz files. The output column order is::

		  chrom  [ref_columns...]  [data_columns...]  [mc_flag if allc_format]

		Common recipes:

		* ALLCools allc.tsv.gz (7-column format, trailing ``mc_flag=1``)::

		    reader.to_bgzip("x.allc.tsv.gz", reference=ref_cz,
		                    cov_col="cov", allc_format=True)

		* Methylation array beta TSV (no row filtering, no trailing col)::

		    reader.to_bgzip("x.beta.tsv.gz", reference=ref_cz)

		Performance
		-----------
		Instead of iterating record-by-record via :meth:`fetch`, this
		method uses a vectorised pipeline:

		1. :meth:`fetch_chunk_bytes` — bulk-decompress the entire chunk
		   into a single ``bytes`` object (Cython fast path if available).
		2. ``np.frombuffer`` — zero-copy cast to a structured numpy array.
		3. ``pd.DataFrame`` → ``df.to_csv`` — vectorised string conversion
		   and concatenation in C, avoiding per-row Python overhead.
		4. ``pysam.BGZFile`` — write directly to bgzip without an
		   intermediate plain-text file.

		Parameters
		----------
		output : str
			Output file path.  If it does not end with ``.gz``, the suffix
			is appended automatically.
		reference : str, optional
			Path to a reference .cz file.  Each reference chunk must
			contain the same number of records as the corresponding
			data chunk (row-aligned).
		chunk_order : None, str, list or tuple
			Order in which to traverse chunks (same semantics as
			:meth:`view`).  ``None`` (default) converts all chunks in
			natural order.  A comma-separated string (e.g. ``"chr1,chr2"``)
			or a list of chunk-key tuples is also accepted.
		where : dict, optional
			Filter chunks by chunk-key values, e.g.
			``{'chrom': 'chr1', 'sample': 'A'}``. Cannot be combined with
			``chunk_order``.
		tabix : bool
			If True (default), create a tabix index (``.tbi``) after
			writing via ``pysam.tabix_index``.
		cov_col : str, optional
			Name of a column from cz header['columns'] (such as cov). When given, rows where the column
			is zero are dropped before writing (allc convention). Default
			``None`` keeps all rows (suitable for array data, where 0 is
			a valid beta value).
		allc_format : bool, optional
			If True, append a 7th ``mc_flag`` column with constant value
			``1`` to produce the standard ALLCools ``allc.tsv.gz`` 7-column
			layout. Default ``False``.
		"""
		# Whole-file scan: sequential readahead + drop-behind keeps RSS low.
		self.advise_sequential()
		from ._hts import import_pysam
		pysam = import_pysam()
		output = os.path.abspath(os.path.expanduser(output))
		if not output.endswith('.gz'):
			output = output + '.gz'

		if chunk_order is not None and where is not None:
			raise ValueError("Pass either `chunk_order` or `where`, not both.")

		# ---- Resolve which chunk-key tuples (chunks) to convert ----------
		if chunk_order is None:
			chunk_info = self.chunk_info.copy()
			if where is not None:
				# Progressively filter: {'chrom':'chr1','sample':'A'}
				for d, v in where.items():
					chunk_info = chunk_info.loc[chunk_info[d] == v]
			dims = chunk_info.index.tolist()
		elif isinstance(chunk_order, str):
			# Comma-separated string: 'chr1,chr2' → [('chr1',), ('chr2',)]
			dims = [tuple([d]) for d in chunk_order.split(',')]
		elif isinstance(chunk_order, (list, tuple)):
			if isinstance(chunk_order[0], str):
				dims = [tuple([d]) for d in chunk_order]
			else:
				dims = list(chunk_order)
		else:
			raise ValueError("chunk_order format not recognized")

		ref_reader = None
		if reference is not None:
			reference = _resolve_ref_path(reference)
			ref_reader = Reader(reference, mmap_advise="sequential")

		# ---- Build numpy structured dtypes for zero-copy decoding ---------
		self_np_dtype = _make_np_dtype(self.header['formats'], self.header['columns'])
		ref_np_dtype = None
		if ref_reader is not None:
			ref_np_dtype = _make_np_dtype(ref_reader.header['formats'],
										  ref_reader.header['columns'])

		# ---- Write chunks to bgzip via pysam.BGZFile ----------------------
		# cov_col=None disables row filtering (suitable for array data).
		_self_cols = self.header['columns']
		if cov_col is not None and cov_col not in _self_cols:
			raise ValueError(
				f"cov_col={cov_col!r} not in header columns {_self_cols}")
		_self_str_cols = [col for col, fmt in zip(_self_cols, self.header['formats'])
						  if fmt[-1] in ('s', 'c')]
		if ref_reader is not None:
			_ref_cols = ref_reader.header['columns']
			_ref_str_cols = [col for col, fmt in zip(_ref_cols, ref_reader.header['formats'])
							 if fmt[-1] in ('s', 'c')]
		with pysam.BGZFile(output, 'wb') as fh:
			for d in dims:
				if d not in self.chunk_key2offset:
					continue
				chrom = d[0]

				# Bulk-decompress the entire chunk and decode via numpy
				raw = self.fetch_chunk_bytes(d)
				if not raw:
					continue
				arr = np.frombuffer(raw, dtype=self_np_dtype)

				# Optional row filter: drop rows where ``cov_col`` == 0
				# (allc convention; opt-in for general callers).
				if cov_col is not None:
					mask = arr[cov_col] > 0
					arr = arr[mask]
					if len(arr) == 0:
						continue
				else:
					mask = None

				ref_arr = None
				if ref_reader is not None:
					ref_raw = ref_reader.fetch_chunk_bytes(d)
					if ref_raw:
						ref_arr = np.frombuffer(ref_raw, dtype=ref_np_dtype)
						if mask is not None:
							ref_arr = ref_arr[mask]
						if len(ref_arr) != len(arr):
							raise ValueError(
								f"to_bgzip: chunk {d} has {len(arr)} rows but "
								f"the reference has {len(ref_arr)}.")
				# Serialise in bounded row batches (caps peak memory for
				# huge chunks). All-int/str columns use a precomputed '%s'
				# line template (~2x faster than DataFrame.to_csv, same
				# text); float columns go through pandas so float32 values
				# keep pandas' shortest-repr formatting.
				use_tpl = not (_has_float(self_np_dtype) or (
					ref_arr is not None and _has_float(ref_np_dtype)))
				for b0 in range(0, len(arr), _TO_BGZIP_BATCH):
					a = arr[b0:b0 + _TO_BGZIP_BATCH]
					ra = None if ref_arr is None else \
						ref_arr[b0:b0 + _TO_BGZIP_BATCH]
					if use_tpl:
						lists = []
						if ra is not None:
							lists += [_text_col_list(ra[c]) for c in _ref_cols]
						lists += [_text_col_list(a[c]) for c in _self_cols]
						tpl = (chrom.replace('%', '%%') + '\t'
							   + '\t'.join(['%s'] * len(lists))
							   + ('\t1' if allc_format else '') + '\n')
						buf = ''.join([tpl % r for r in zip(*lists)])
					else:
						cols = {'_chrom': chrom}
						if ra is not None:
							for col in _ref_cols:
								cols[col] = ra[col]
						for col in _self_cols:
							cols[col] = a[col]
						if allc_format:
							cols["mc_flag"] = 1
						df = pd.DataFrame(cols)
						for col in _self_str_cols:
							df[col] = df[col].str.decode('utf-8')
						if ra is not None:
							for col in _ref_str_cols:
								if col in df.columns:
									df[col] = df[col].str.decode('utf-8')
						buf = df.to_csv(None, sep='\t', header=False,
										index=False)
					fh.write(buf.encode())

		if ref_reader is not None:
			ref_reader.close()

		# Build tabix index (chrom=col0, start=end=col1, 1-based)
		if tabix:
			pysam.tabix_index(output, force=True, seq_col=0, start_col=1,
							  end_col=1, zerobased=False)

	def get_ids_from_index(self, dim):
		"""Return the **1-based** row IDs stored in a context/region index
		chunk ``dim``: 1-D ``(n,)`` for a context index, 2-D ``(n, 2)``
		``[ID_start, ID_end)`` for a region index. Use
		:meth:`get_index_rows` when you need 0-based row numbers for
		fancy-indexing a chunk array."""
		if _all_numeric_formats(self.header['formats']):
			raw = self.fetch_chunk_bytes(dim)
			dt = _make_np_dtype(self.header['formats'], self.header['columns'])
			arr = np.frombuffer(raw, dtype=dt) if raw else np.empty(0, dtype=dt)
			if len(dt.names) == 1:
				return arr[dt.names[0]].copy()
			return np.stack([arr[n] for n in dt.names[:2]], axis=1)
		if len(self.header['columns']) == 1:
			s, e = 0, 1  # only one columns, ID
			return np.array([record[0] for record in self.__fetch__(dim, s=s, e=e)])
		else:  # two columns: ID_start, ID_end
			s, e = 0, 2
			return np.array([record for record in self.__fetch__(dim, s=s, e=e)])

	def get_index_rows(self, dim, n_rows=None):
		"""0-based row numbers selected by a 1-D context index chunk ``dim``
		(``get_ids_from_index(dim) - 1``), as ``int64``.

		Index files store 1-based IDs (``np.flatnonzero(mask) + 1``); every
		consumer that fancy-indexes a chunk array must subtract 1. When
		``n_rows`` (the data chunk's row count) is given, IDs outside
		``[1, n_rows]`` are dropped so a cell with fewer rows than its
		reference does not raise.
		"""
		ids = self.get_ids_from_index(dim)
		if ids.ndim != 1:
			raise ValueError(
				f"chunk {dim} of {self.input} is a 2-D region index; "
				"a 1-D context index is required here")
		rows = ids.astype(np.int64, copy=False) - 1
		if n_rows is not None:
			rows = rows[(rows >= 0) & (rows < int(n_rows))]
		return rows

	@staticmethod
	def _index_token(index):
		"""Return a stable hashable token identifying a resolved index source.

		Used as part of cache keys for gathered per-chunk arrays. ``None``
		means "no index" and never appears in cache keys (callers skip
		caching). Dicts are identified by ``id()`` since they're mutable.
		"""
		if isinstance(index, str):
			return ('path', index)
		if isinstance(index, Reader):
			return ('reader', id(index))
		if isinstance(index, dict):
			return ('dict', id(index))
		raise TypeError(
			f"index must be None, str path, Reader, or dict; got {type(index)}")

	def _resolve_index_ids(self, index, dim):
		"""Resolve an ``index=`` argument to a 1-D ndarray of 1-based row IDs
		for the given ``dim`` (chunk_key tuple).

		Accepted forms:

		* ``None`` — return ``None`` (caller skips filtering).
		* path str — open as a context-index .cz, read IDs, close.
		* :class:`Reader` — already-opened context-index .cz; left open.
		* dict-like ``{dim_tuple: ids}`` or ``{chrom_str: ids}`` — pre-loaded.

		Only 1-D context indices (single ``ID`` column produced by
		:func:`cytozip.index_context`) are accepted here; 2-D region
		indices belong with :func:`aggregate`.

		Resolved IDs are cached on the Reader keyed by (index_token, dim)
		so repeated chunk queries that share the same index (e.g. a
		``query_numpy_multi`` over many regions, or
		:func:`cz_to_anndata` aggregating a whole genome) only pay the
		I/O once per chunk.

		Returns
		-------
		np.ndarray of np.int64 (1-based IDs), possibly empty, or ``None``.
		"""
		if index is None:
			return None
		if isinstance(dim, str):
			dim_t = (dim,)
		else:
			dim_t = tuple(dim)
		# Pre-loaded dict — cheap lookup, no caching needed.
		if isinstance(index, dict):
			ids = index.get(dim_t)
			if ids is None and len(dim_t) == 1:
				ids = index.get(dim_t[0])
			if ids is None:
				return np.empty(0, dtype=np.int64)
			return np.asarray(ids, dtype=np.int64)
		# Cache key: stable across calls for the same path / Reader instance.
		if isinstance(index, str):
			token = ('path', index)
		elif isinstance(index, Reader):
			token = ('reader', id(index))
		else:
			raise TypeError(
				f"index must be None, str path, Reader, or dict; got {type(index)}")
		ck = (token, dim_t)
		hit = self._index_ids_cache.get(ck)
		if hit is not None:
			return hit
		# Not cached — open / read.
		close_after = False
		if isinstance(index, str):
			# Small context index, read once and cached -> random.
			index_reader = Reader(index, mmap_advise="random")
			close_after = True
		else:
			index_reader = index
		try:
			if not (index_reader.header['columns'] == ['ID']
					and index_reader.header['formats'] == ['I']):
				raise ValueError(
					"index parameter requires a 1-D context index "
					"(columns=['ID'], formats=['I']); got "
					f"columns={index_reader.header['columns']}, "
					f"formats={index_reader.header['formats']}")
			if dim_t not in index_reader.chunk_key2offset:
				ids = np.empty(0, dtype=np.int64)
			else:
				ids = index_reader.get_ids_from_index(dim_t)
				if ids.ndim != 1:
					raise ValueError(
						"index parameter requires a 1-D context index; got 2-D")
				ids = ids.astype(np.int64, copy=False)
		finally:
			if close_after:
				index_reader.close()
		# Bound cache size to avoid unbounded growth on very large genomes.
		if len(self._index_ids_cache) > 4096:
			self._index_ids_cache.clear()
		self._index_ids_cache[ck] = ids
		return ids

	def _block_buffers(self, b_lo, b_hi, n_needed):
		"""Return ``get(b) -> decoded buffer`` for blocks of the loaded chunk.

		When the needed blocks are dense in ``b_lo..b_hi`` (at least half of
		the span is used, or the span is short) the whole span is fetched
		with one read (:meth:`_load_blocks_span`); otherwise blocks are
		loaded one by one (one read each). Either way far fewer syscalls /
		range requests than the historical 4-reads-per-block path.
		"""
		span = b_hi - b_lo + 1
		if span <= _SPAN_MAX_BLOCKS and (span <= 8 or 2 * n_needed >= span):
			bufs = self._load_blocks_span(b_lo, b_hi)
			return lambda b: bufs[b - b_lo]
		vos = self._chunk_block_1st_record_virtual_offsets

		def _one(b):
			self._load_block(start_offset=vos[b] >> _VO_OFFSET_BITS, cache=False)
			return self._buffer
		return _one

	def _gather_loaded_rows(self, rows, np_dt):
		"""Gather records ``rows`` (a **sorted** ``int64`` ndarray of 0-based
		row numbers of the chunk currently loaded by :meth:`_load_chunk`)
		inflating **only the blocks holding at least one requested row**.

		Delta chunks are record-aligned (``_BLOCK_MAX_LEN // unit`` records per
		block); non-delta chunks pack records contiguously, so a record may
		straddle two blocks (both are inflated and joined). Returns a
		structured ``np_dt`` array of ``len(rows)`` records.
		"""
		n = int(rows.shape[0])
		out = np.empty(n, dtype=np_dt)
		if n == 0:
			return out
		unit = np_dt.itemsize
		vos = self._chunk_block_1st_record_virtual_offsets
		delta = bool(self._delta_cols)
		if delta:
			# Record-aligned blocks: every requested row lives entirely in
			# block ``row // rpb``, so blocks are gathered independently (no
			# cross-block join / copy).
			rpb = _BLOCK_MAX_LEN // unit
			blk = rows // rpb
			if int(blk[-1]) >= len(vos):
				raise IndexError(
					f"row {int(rows[-1])} is beyond the chunk's {len(vos)} blocks")
			cuts = np.flatnonzero(blk[1:] != blk[:-1]) + 1 if n > 1 else np.empty(0, np.int64)
			bounds = np.concatenate(([0], cuts, [n]))
			get_buf = self._block_buffers(int(blk[0]), int(blk[-1]), bounds.size - 1)
			for k in range(bounds.size - 1):
				s0, s1 = int(bounds[k]), int(bounds[k + 1])
				b = int(blk[s0])
				buf = get_buf(b)
				seg = np.frombuffer(buf, dtype=np_dt, count=len(buf) // unit)
				local = rows[s0:s1] - b * rpb
				dst = out[s0:s1]
				for name in np_dt.names:
					dst[name] = seg[name][local]
			return out
		# Non-delta: records are packed contiguously across blocks, so a
		# record may straddle two blocks. Gather block by block without
		# joining buffers: the rows fully inside block ``b`` come from a
		# frombuffer view starting at the block's first whole record; the (at
		# most one) record straddling into block ``b+1`` is stitched from the
		# two blocks' edge bytes.
		B = _BLOCK_MAX_LEN
		byte0 = rows * unit
		blk_first = byte0 // B
		if int((byte0[-1] + unit - 1) // B) >= len(vos):
			raise IndexError(
				f"row {int(rows[-1])} is beyond the chunk's {len(vos)} blocks")
		cuts = (np.flatnonzero(blk_first[1:] != blk_first[:-1]) + 1
		        if n > 1 else np.empty(0, np.int64))
		bounds = np.concatenate(([0], cuts, [n]))
		names = np_dt.names
		b_last = min(int((byte0[-1] + unit - 1) // B), len(vos) - 1)
		get_buf = self._block_buffers(int(blk_first[0]), b_last, bounds.size - 1)
		for k in range(bounds.size - 1):
			s0, s1 = int(bounds[k]), int(bounds[k + 1])
			b = int(blk_first[s0])
			buf = get_buf(b)
			base = b * B
			lead = (-base) % unit                      # bytes of a record
			r_first = (base + lead) // unit            # spilt from block b-1
			rr = rows[s0:s1]
			# rows whose record ends inside this block
			n_in = int(np.searchsorted(rr, (base + len(buf)) // unit, side='left'))
			if n_in:
				seg = np.frombuffer(buf, dtype=np_dt, offset=lead,
				                    count=(len(buf) - lead) // unit)
				dst = out[s0:s0 + n_in]
				local = rr[:n_in] - r_first
				for name in names:
					dst[name] = seg[name][local]
			if n_in < rr.size:
				# the group's last row starts in block b and ends in b+1
				r = int(rr[n_in])
				head = buf[r * unit - base:]
				rec = head + get_buf(b + 1)[:unit - len(head)]
				out[s0 + n_in:s0 + n_in + 1] = np.frombuffer(rec, dtype=np_dt,
				                                             count=1)
		return out

	def gather_rows(self, dim, rows, dtype=None):
		"""Return the records at 0-based ``rows`` of chunk ``dim`` as a
		structured array (fields = ``header['columns']``), decompressing only
		the blocks that contain requested rows. Much cheaper than
		:meth:`chunk2numpy` + fancy-indexing for sparse selections (e.g. a
		CHN/CGN context index over a huge chromosome).
		"""
		if dtype is None:
			dtype = _make_np_dtype(self.header['formats'], self.header['columns'])
		rows = np.asarray(rows, dtype=np.int64)
		if not self._load_chunk(self.chunk_key2offset[dim], jump=False):
			return np.empty(0, dtype=dtype)
		if rows.size > 1 and np.any(rows[1:] < rows[:-1]):
			order = np.argsort(rows, kind='stable')
			out = np.empty(rows.size, dtype=dtype)
			out[order] = self._gather_loaded_rows(rows[order], dtype)
			return out
		return self._gather_loaded_rows(rows, dtype)

	def get_records_by_ids_bytes(self, dim, IDs):
		"""Packed bytes of the records with **1-based** ``IDs`` in chunk
		``dim`` (vectorised replacement for ``b''.join(_getRecordsByIds())``)."""
		IDs = np.asarray(IDs, dtype=np.int64)
		return self.gather_rows(dim, IDs - 1).tobytes()

	def _getRecordsByIds(self, dim=None, IDs=None):
		"""

		Parameters
		----------
		dim : tuple
		reference : path
		IDs : np.array

		Returns
		-------

		"""
		self._load_chunk(self.chunk_key2offset[dim], jump=False)
		# Fast path: delegate entirely to Cython if available.
		if _c_get_records_by_ids is not None:
			if self._delta_cols:
				records_per_block = _BLOCK_MAX_LEN // self._unit_size
				block_size = records_per_block * self._unit_size
			else:
				block_size = None
			for rec in _c_get_records_by_ids(
					self._handle, self._chunk_block_1st_record_virtual_offsets,
					self._unit_size, IDs,
					self._delta_np_dtype, self._delta_col_names or None,
					block_size):
				yield rec
			return
		# For each ID, compute the block index and within-block byte offset.
		# Delta files are written record-aligned: each block holds exactly
		# ``records_per_block`` complete records, so block_index = (ID-1) //
		# records_per_block. Non-delta files pack records contiguously across
		# block boundaries and use the byte-level formula below.
		if self._delta_cols:
			records_per_block = _BLOCK_MAX_LEN // self._unit_size
			block_index = (IDs - 1) // records_per_block
			within_block_offsets = ((IDs - 1) % records_per_block) * self._unit_size
		else:
			block_index = ((IDs - 1) * self._unit_size) // (_BLOCK_MAX_LEN)
			within_block_offsets = ((IDs - 1) * self._unit_size) % (_BLOCK_MAX_LEN)
		block_start_offsets = np.array([self._chunk_block_1st_record_virtual_offsets[
											idx] >> _VO_OFFSET_BITS for idx in block_index])
		prev_block_start_offset = None
		for block_start_offset, within_block_offset in zip(
			block_start_offsets, within_block_offsets):
			if block_start_offset != prev_block_start_offset:
				self._load_block(block_start_offset)
				prev_block_start_offset = block_start_offset
			self._within_block_offset = within_block_offset
			yield self.read(self._unit_size)


	def _id_to_block_pos(self, id_, delta, records_per_block=None):
		"""Map a 1-based primary ID to (block_index, within_block_byte_offset).

		Delta-encoded files are record-aligned (each block holds an integral
		number of complete records); non-delta files pack records contiguously
		across block boundaries. Shared by :meth:`_getRecordsByIds` and
		:meth:`_getRecordsByIdRegions`.
		"""
		if delta:
			block_index = (id_ - 1) // records_per_block
			within_block_offset = ((id_ - 1) % records_per_block) * self._unit_size
		else:
			block_index = ((id_ - 1) * self._unit_size) // _BLOCK_MAX_LEN
			within_block_offset = ((id_ - 1) * self._unit_size) % _BLOCK_MAX_LEN
		return block_index, within_block_offset

	def _getRecordsByIdRegions(self, dim=None, IDs=None):
		"""Yield raw record bytes for ranges of primary IDs.

		Each element of *IDs* is a (id_start, id_end) pair (inclusive,
		1-based).  For each range, yields a list of raw record bytes.
		Blocks are cached to avoid redundant decompression when
		consecutive ranges fall in the same block.
		"""
		self._load_chunk(self.chunk_key2offset[dim], jump=False)
		prev_id_end = float("inf")  # track previous range end to detect block reuse
		# Delta files are record-aligned; non-delta files pack records across blocks.
		delta = bool(self._delta_cols)
		if delta:
			records_per_block = _BLOCK_MAX_LEN // self._unit_size
		for id_start, id_end in IDs:
			if id_start < prev_id_end:
				# New range starts before previous end; must re-seek
				prev_block_start_offset = None
			# Compute which block this ID falls in
			block_index, within_block_offset = self._id_to_block_pos(
				id_start, delta,
				records_per_block if delta else None,
			)
			block_start_offset = self._chunk_block_1st_record_virtual_offsets[
									 block_index] >> _VO_OFFSET_BITS
			if block_start_offset != prev_block_start_offset:
				self._load_block(block_start_offset)
				prev_block_start_offset = block_start_offset
			# Set the within-block offset to the start of the target record
			self._within_block_offset = within_block_offset
			# Read all records in this range (inclusive)
			yield [self.read(self._unit_size) for i in range(id_start, id_end + 1)]
			prev_id_end = id_end


	def __fetch__(self, chunk_key, s=None, e=None):
		"""
		Generator yielding the records of a single chunk.

		Parameters
		----------
		chunk_key : tuple
			Chunk key tuple; its length must match
			``len(header['chunk_dims'])`` (e.g. ``('chr1',)`` for files
			keyed by chromosome only).

		Returns
		-------

		"""
		s = 0 if s is None else s  # 0-based
		e = len(self.header['columns']) if e is None else e  # 1-based
		self._load_chunk(self.chunk_key2offset[chunk_key], jump=False)
		# Fast path: if Cython chunk fetcher is available, read and decompress
		# the entire chunk at once without decompressing blocks individually.
		if _c_fetch_chunk is not None:
			chunk_bytes = _c_fetch_chunk(self._handle, self._chunk_start_offset + 10,
								self._chunk_block_1st_record_virtual_offsets,
								self.fmts, self._unit_size, self._chunk_size - 10,
								self._delta_np_dtype, self._delta_col_names or None)
			if chunk_bytes:
				if _c_unpack_records is not None:
					for result in _c_unpack_records(chunk_bytes, self.fmts):
						yield result[s:e]
				else:
					for result in self._struct_obj.iter_unpack(chunk_bytes):
						yield result[s:e]
			return
		# Fallback: bulk-read all compressed blocks in one I/O, then
		# decompress (and delta-decode, per block) in memory.
		_cached_data = self._inflate_chunk_blocks_py()
		if _cached_data:
			if _c_unpack_records is not None:
				for result in _c_unpack_records(_cached_data, self.fmts):
					yield result[s:e]
			else:
				for result in self._struct_obj.iter_unpack(_cached_data):
					yield result[s:e]

	def fetch_chunk_bytes(self, dim):
		"""Return all decompressed bytes for a given chunk as a single
		``bytes`` object.

		Unlike :meth:`fetch` (which yields one decoded record tuple at a
		time), this method returns the *raw* concatenated binary data of
		every block in the chunk.  The caller can then use
		``np.frombuffer(raw, dtype=structured_dtype)`` to decode all
		records at once — typically 10-50x faster than iterating in Python.

		Used by :func:`allc2cz` (vectorized reference alignment) and
		:meth:`to_bgzip` (bulk .cz → bgzip-compressed allc.tsv.gz conversion).

		Parameters
		----------
		dim : tuple
			Chunk chunk_key key, e.g. ``('chr1',)``.

		Returns
		-------
		bytes
			Concatenated decompressed block data.  Length is always a
			multiple of ``self._unit_size``.
		"""
		# _load_chunk with jump=False reads the block virtual-offset
		# table so that _c_fetch_chunk can locate every block.
		r = self._load_chunk(self.chunk_key2offset[dim], jump=False)
		if not r:
			return b""
		if _c_fetch_chunk is not None:
			# Fast path: Cython reads + decompresses all blocks in one
			# call, returning a single bytes object.
			raw = _c_fetch_chunk(
				self._handle, self._chunk_start_offset + 10,
				self._chunk_block_1st_record_virtual_offsets,
				self.fmts, self._unit_size, self._chunk_size - 10,
				self._delta_np_dtype, self._delta_col_names or None
			)
		else:
			# Fallback: bulk-read all compressed data in one I/O, then
			# decompress (and delta-decode) blocks from the in-memory buffer.
			raw = self._inflate_chunk_blocks_py()
		return raw

	def _inflate_chunk_blocks_py(self):
		"""Pure-Python whole-chunk inflate for the currently loaded chunk.

		Reads the chunk's compressed region in one I/O, inflates every block
		with ``zlib`` and applies the per-block delta decode
		(:meth:`_delta_decode_block_bytes`), returning the concatenated
		record bytes — the same output as the Cython ``c_fetch_chunk``.
		"""
		self._handle.seek(self._chunk_start_offset + 10)
		_all_compressed = self._handle.read(self._chunk_size - 10)
		parts = []
		_off = 0
		while _off + 6 <= len(_all_compressed):
			if _all_compressed[_off:_off + 2] != _block_magic:
				break
			_bsize = _struct_I.unpack_from(_all_compressed, _off + 2)[0]
			if _off + _bsize > len(_all_compressed):
				break
			blk = zlib.decompress(_all_compressed[_off + 6:_off + _bsize - 4], -15)
			parts.append(self._delta_decode_block_bytes(blk))
			_off += _bsize
		return b"".join(parts)


	@classmethod
	def from_url(cls, url, cache_size=2 * 1024 * 1024, session=None):
		"""Open a remote .cz file via HTTP Range requests.

		Uses chunk index for O(1) chunk lookup, requiring only 2-3 HTTP
		requests to initialise (header + chunk index).

		Parameters
		----------
		url : str
			HTTP/HTTPS URL to the .cz file.
		cache_size : int
			Read-ahead cache size per HTTP request (default 2MB).
		session : requests.Session, optional
			A pre-configured ``requests.Session`` to use for all HTTP calls.
			If *None* (default), a new session is created automatically with
			browser-like headers.  For servers that require cookies or special
			auth (e.g. Figshare), construct a ``requests.Session``, set up the
			necessary headers/cookies, and pass it here.  Example for Figshare::

			    import requests
			    session = requests.Session()
			    session.headers.update({
			        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
			                      "AppleWebKit/537.36 (KHTML, like Gecko) "
			                      "Chrome/120.0.0.0 Safari/537.36",
			        "Referer": "https://figshare.com/",
			        "Accept": "*/*",
			    })
			    session.get("https://figshare.com")  # acquire cookies
			    reader = Reader.from_url(url, session=session)

		Returns
		-------
		Reader
		"""
		remote = RemoteFile(url, cache_size=cache_size, session=session)
		reader = cls.__new__(cls)
		reader._handle = remote
		reader._is_remote = True
		reader._mm = None
		reader._fd = None
		reader.input = url
		reader._init_state(max_cache=100, mmap_advise=None)
		reader.read_header()
		return reader

	def fetch(self, dim):
		"""Yield every record of chunk ``dim`` as decoded tuples (bytes columns decoded)."""
		for record in self.__fetch__(dim):
			yield self._byte2real(record)  # all columns of each row


	def _fetchByStartID(self, dims, n=None):  # n is 1-based, n >=1
		"""Yield records of chunk ``dims`` starting at the 1-based primary id ``n``."""
		if isinstance(dims, str):
			dims = tuple([dims])
		self._load_chunk(self.chunk_key2offset[dims], jump=False)
		if not n is None:  # seek to the position of the n rows
			# Delta files are record-aligned (each block holds exactly
			# records_per_block complete records); non-delta files pack
			# records contiguously across block boundaries.
			delta = bool(self._delta_cols)
			records_per_block = (_BLOCK_MAX_LEN // self._unit_size
			                     if delta else None)
			block_index, within_block_offset = self._id_to_block_pos(
				n, delta, records_per_block)
			first_record_vos = self._chunk_block_1st_record_virtual_offsets[block_index]
			block_start_offset = (first_record_vos >> _VO_OFFSET_BITS)
			virtual_start_offset = (block_start_offset << _VO_OFFSET_BITS) | within_block_offset
			self.seek(virtual_start_offset)  # load_block is inside sek
		while True:
			yield self._struct_obj.unpack(self.read(self._unit_size))


	def _span_handle_for(self, start, end):
		"""Handle to pass to the Cython region kernel for ``[start, end]`` of
		the loaded chunk. With a ``first_coords`` index the covering blocks
		are known up front, so they are fetched with ONE read and served from
		memory (:class:`_SpanHandle`) instead of 4 reads per block from the
		file / server; otherwise the real handle is returned."""
		fc = self._chunk_block_first_coords
		vos = self._chunk_block_1st_record_virtual_offsets
		if not fc or not vos:
			if self._handle is None and getattr(self, '_detached', False):
				self.reattach()
			return self._handle
		b0 = max(bisect.bisect_right(fc, start) - 1, 0)
		b1 = max(bisect.bisect_right(fc, end) - 1, b0)
		# the kernel may step into the block after the last covering one
		b1 = min(b1 + 1, len(vos) - 1)
		if b1 - b0 + 1 > _SPAN_MAX_BLOCKS:
			if self._handle is None and getattr(self, '_detached', False):
				self.reattach()
			return self._handle
		s0 = vos[b0] >> _VO_OFFSET_BITS
		if b1 + 1 < len(vos):
			s1 = vos[b1 + 1] >> _VO_OFFSET_BITS
		else:
			s1 = self._chunk_start_offset + self._chunk_size
		if self._handle is None and getattr(self, '_detached', False):
			self.reattach()
		raw = _read_exact(self._handle, s0, s1 - s0)
		if len(raw) != s1 - s0:
			return self._handle
		return _SpanHandle(s0, raw, self._handle)

	def _query_regions(self, regions, s, e):
		"""Yield records inside each ``(dim, start, end)`` region, bisecting on columns ``s``/``e``."""
		prev_dim = None
		for dim, start, end in regions:
			if dim != prev_dim:
				start_block_index = 0
				prev_dim = dim
				self._load_chunk(self.chunk_key2offset[dim], jump=False)
			# Fast path: Cython handles each (start, end) individually.
			if _c_query_regions is not None:
				res = _c_query_regions(
					self._span_handle_for(start, end),
					self._chunk_block_1st_record_virtual_offsets,
					self.fmts, self._unit_size, [(start, end)], s, e, dim,
					self._chunk_block_first_coords or None,
					self._delta_np_dtype, self._delta_col_names or None)
				for item in res:
					yield item
				continue
			# Python fallback.
			vos = self._chunk_block_1st_record_virtual_offsets
			fc = self._chunk_block_first_coords
			if fc:
				# ---- Real in-memory binary search on genomic coordinates ----
				# No seek + inflate per probe: first_coords array is preloaded
				# from the chunk tail, so this is a pure O(log N) comparison.
				start_block_index = max(bisect.bisect_right(fc, start) - 1, 0)
			else:
				# ---- Legacy fallback: binary search that decompresses one
				# block per probe (used when the file has no sort_col index,
				# e.g. reference-less .cz written before sort_col was added).
				lo, hi = start_block_index, len(vos)
				while lo < hi:
					mid = (lo + hi) // 2
					val = self._seek_and_read_1record(vos[mid])[s]
					if val is None or val <= start:
						lo = mid + 1
					else:
						hi = mid
				start_block_index = max(lo - 1, 0)
			virtual_offset = vos[start_block_index]
			self.seek(virtual_offset)  # seek to the target block, self._buffer
			block_start_offset = self._block_start_offset
			record = self._struct_obj.unpack(self.read(self._unit_size))
			while record[s] < start:
				record = self._struct_obj.unpack(self.read(self._unit_size))
			if self._block_start_offset > block_start_offset:
				start_block_index += 1
			# Record-aligned blocks (delta files) use record-count arithmetic;
			# others use byte-position arithmetic that handles records spanning
			# block boundaries.
			if self._delta_col_names:
				records_per_block = _BLOCK_MAX_LEN // self._unit_size
				primary_id = (records_per_block * start_block_index
							  + self._within_block_offset // self._unit_size)
			else:
				primary_id = int((_BLOCK_MAX_LEN * start_block_index +
								  self._within_block_offset) / self._unit_size)
			yield "primary_id_&_dim:", primary_id, dim
			while record[e] <= end:
				yield dim, record
				record = self._struct_obj.unpack(self.read(self._unit_size))
		# start_block_index_tmp = start_block_index


	def query(self, chunk_key=None, start=None, end=None, regions=None,
			  query_col=[0], reference=None, printout=True):
		"""
		query .cz file by chunk_key, start and end, if regions provided, chunk_key, start and
		end should be None, regions should be a list, each element of regions
		is a list, for example, regions=[[('cell1','chr1'),1,10],
		[('cell10','chr22'),100,200]],and so on.

		Coordinate semantics
		--------------------
		``start`` / ``end`` are matched **inclusively** on the values
		stored in the column(s) given by ``query_col`` — i.e.
		``[start, end]``, **not** the BED-style 0-based half-open
		``[start, end)``. The coordinate base (0-based vs 1-based)
		is whatever was stored when the ``.cz`` file was built:

		* ALLC-derived ``.cz`` (``allc_to_cz`` / ``bam_to_cz`` /
		  reference C-position file) is **1-based**.
		* BED-derived ``.cz`` preserves the source coordinates as-is
		  (typically 0-based), but cytozip still applies the bounds
		  *inclusively*.

		This differs from ``pytabix.query()``, which always uses
		0-based half-open ``[start, end)``. To compare the two on
		an ALLC + ``.cz`` pair, pass ``start - 1`` to ``pytabix``.

		Parameters
		----------
		chunk_key : str
			chunk_key, such as chr1 (if chunk_dims 'chrom' is inlcuded in
			header['chunk_dims']), or sample1 (if something like 'sampleID' is
			included in header['chunk_dims'] and chunk contains such chunk_key)
		start : int
			start of the inclusive query interval; if None, the entire
			chunk_key would be returned.
		end : int
			end of the inclusive query interval (the record exactly at
			``end`` is included).
		regions : list or file path
			regions=[
			[chunk_key,start,end], [chunk_key,start,end]
			],
			chunk_key is a tuple, for example, chunk_key=('chr1');
			if regions is a file path (separated by tab and no header),
			the first len(header['chunk_dims']) columns would be
			used as chunk_key, and next two columns would be used as start and end.
		query_col : list
			0-based index of columns (into ``header['columns']``) to be
			queried, for example,
			if header['columns']=['pos','mv','cov'], then pos is what we want to
			query, so query_col should be [0], but if
			header['columns']=['start','end','peak'], then start and end are what
			we would like to query, query_col should be [0,1]
		reference : str, optional
			Path to a reference ``.cz`` file. Required for files that
			store only ID columns (e.g. ``mc_cov`` / index files): the
			matching record from ``reference`` is joined onto each row
			by 1-based ID so coordinates and contexts can be returned.
		printout : bool, default True
			If True, write each matching record (tab-separated) to
			stdout as it is fetched. Set to False to suppress printing
			and only collect matches via the returned generator.

		Returns
		-------

		"""
		if chunk_key is None and regions is None:
			raise ValueError("Please provide either chunk_key,start,end or regions")
		if (not chunk_key is None) and (not regions is None):
			raise ValueError("Please query by chunk_key,start,end or by regions, "
							 "not both !")
		if not chunk_key is None:
			assert not start is None, "To query the whole chromosome, please use view, instead of query"
			assert not end is None, "To query the whole chromosome, please use view, instead of query"
			if isinstance(chunk_key, str):
				chunk_key = tuple([chunk_key])
				regions = [[chunk_key, start, end]]
			elif isinstance(chunk_key, dict):
				chunk_info = self.chunk_info.copy()
				selected_dim = chunk_key.copy()
				for d, v in selected_dim.items():
					chunk_info = chunk_info.loc[chunk_info[d] == v]
				chunk_key = chunk_info.index.tolist()
				regions = [[dim, start, end] for dim in chunk_key]
			elif isinstance(chunk_key, tuple):
				regions = [[chunk_key, start, end]]
			else:
				raise ValueError("Unknown types of chunk_key")
		else:
			if isinstance(regions, str):
				region_path = os.path.abspath(os.path.expanduser(regions))
				if os.path.exists(region_path):
					n_chunk_dims = len(self.header['chunk_dims'])
					usecols = list(range(n_chunk_dims + 2))
					df = pd.read_csv(region_path, sep='\t', header=None,
									 usecols=usecols)
					# Column-wise tolist() + zip yields native Python
					# str/int (same as the old per-row DataFrame.apply)
					# at ~20x the speed for large region files.
					cols = [df[c].tolist() for c in df.columns]
					regions = [
						[tuple(r[:n_chunk_dims]), r[n_chunk_dims],
						 r[n_chunk_dims + 1]]
						for r in zip(*cols)
					]
				else:
					raise ValueError(f"path {region_path} not existed.")
			else:  # check format of regions
				if not isinstance(regions[0][0], tuple):
					raise ValueError("The first element of first region is not a tuple")

		if len(query_col) == 1:
			s = e = query_col[0]
		elif len(query_col) == 2:
			s, e = query_col
		else:
			raise ValueError("length of query_col can not be greater than 2.")

		if reference is None:  # query position in this .cz file.
			for i in set([s, e]):
				if self.header['formats'][i][-1] in ['s', 'c']:
					raise ValueError("The query_col of columns is not int or float",
									 "Can not perform querying without reference!",
									 f"columns: {self.header['columns']}",
									 f"formats: {self.header['formats']}")
			header = self.header['chunk_dims'] + self.header['columns']
			if printout:
				sys.stdout.write('\t'.join(header) + '\n')
				records = self._query_regions(regions, s, e)
				row_fmt = self._row_tsv_formatter()
				pre_of = _dims_prefix_cache()
				# Region markers ("primary_id_&_dim:", id, dim) are 3-tuples;
				# data records are (dims, row) 2-tuples.
				_write_stdout_lines(
					pre_of(rec[0]) + row_fmt(rec[1]) + '\n'
					for rec in records if len(rec) == 2)
			else:
				return self._query_iter(regions, s, e)
		else:
			reference = _resolve_ref_path(reference)
			ref_reader = Reader(reference, mmap_advise="random")
			header = (self.header['chunk_dims'] + ref_reader.header['columns']
					  + self.header['columns'])
			if printout:
				sys.stdout.write('\t'.join(header) + '\n')
				ref_fmt = ref_reader._row_tsv_formatter()
				row_fmt = self._row_tsv_formatter()
				pre_of = _dims_prefix_cache()
				try:
					_write_stdout_lines(
						pre_of(dims) + ref_fmt(ref_row) + '\t'
						+ row_fmt(row) + '\n'
						for dims, ref_row, row in self._query_ref_rows(
							regions, s, e, ref_reader))
				finally:
					ref_reader.close()
			else:
				return self._query_iter_ref(regions, s, e, ref_reader)
			ref_reader.close()

	def _query_iter(self, regions, s, e):
		"""Yield region-query records as plain tuples (no reference join)."""
		# Hot loop — avoid per-record Python overhead: two generator layers,
		# one listcomp, two list() conversions per record add ~1 µs/record
		# which dominates small-region queries.
		#
		# Strategy: for single-dim / single-region numeric queries (the common
		# case), call the Cython routine once and iterate its returned list
		# directly — no intermediate generator, no byte2real.
		mask = self._str_col_mask
		has_str = any(mask)
		if (_c_query_regions_flat is not None and not has_str
				and len(regions) == 1):
			dim, start, end = regions[0]
			# Load chunk if not already loaded for this dim.
			if dim in self.chunk_key2offset:
				self._load_chunk(self.chunk_key2offset[dim], jump=False)
			else:
				return
			# Cython returns a fully-flattened list[tuple] — iterate with
			# yield-from so callers doing list(r.query(...)) get C-speed.
			yield from _c_query_regions_flat(
				self._handle,
				self._chunk_block_1st_record_virtual_offsets,
				self.fmts, self._unit_size, start, end, s, e, dim,
				self._chunk_block_first_coords or None,
				self._delta_np_dtype, self._delta_col_names or None)
			return
		# General path (multi-dim, multi-region, or has string cols).
		records = self._query_regions(regions, s, e)
		try:
			next(records)  # discard leading ("primary_id_&_dim:", ...) marker
		except StopIteration:
			return
		if not has_str:
			for rec in records:
				if len(rec) == 2:
					dims, row = rec
					yield dims + row
		else:
			for rec in records:
				if len(rec) == 2:
					dims, row = rec
					yield list(dims) + [
						str(v, 'utf-8') if mask[i] else v
						for i, v in enumerate(row)
					]

	def _query_iter_ref(self, regions, s, e, ref_reader):
		"""Yield region-query records joined onto ``ref_reader`` rows by primary id."""
		ref_b2s = ref_reader._byte2str
		b2s = self._byte2str
		for dims, ref_row, row in self._query_ref_rows(regions, s, e,
		                                               ref_reader):
			yield list(dims) + ref_b2s(ref_row) + b2s(row)
		ref_reader.close()

	def _query_ref_rows(self, regions, s, e, ref_reader):
		"""Yield raw ``(dims, ref_row, row)`` tuples for a reference-joined
		region query (this file is row-aligned to *ref_reader*)."""
		records = None
		for ref_record in ref_reader._query_regions(regions, s, e):
			if len(ref_record) == 3:
				# ("primary_id_&_dim:", primary_id, dim): a new region starts;
				# re-position the row-aligned cursor. Only advance the cursor
				# for real data rows (advancing it on markers read one row
				# too many per region and overran the chunk end).
				flag, primary_id, dim = ref_record
				records = self._fetchByStartID(dim, n=primary_id)
				continue
			dims, ref_row = ref_record
			yield dims, ref_row, next(records)

	def _seek_and_read_1record(self, virtual_offset):
		"""Seek to ``virtual_offset`` and return the single record there as a tuple."""
		if (_c_seek_and_read_1record is not None
				and not self._chunk_block_1st_record_virtual_offsets):
			# No block table loaded: the Cython kernel streams the block
			# from the handle. With the table loaded, the Python path below
			# fetches the block with ONE read (and reuses the decoded-block
			# LRU on repeated probes, e.g. a binary search).
			return _c_seek_and_read_1record(self._handle, virtual_offset, self.fmts, self._unit_size,
				self._delta_np_dtype, self._delta_col_names or None)
		self.seek(virtual_offset)
		return self._struct_obj.unpack(self.read(self._unit_size))

	def tell(self):
		"""Return a 64-bit unsigned BGZF virtual offset."""
		if 0 < self._within_block_offset and self._within_block_offset == len(
			self._buffer):
			# Special case where we're right at the end of a (non empty) block.
			# For non-maximal blocks could give two possible virtual offsets,
			# but for a maximal block can't use _BLOCK_MAX_LEN as the within block
			# offset. Therefore for consistency, use the next block and a
			# within block offset of zero.
			return (self._block_start_offset + self._block_raw_length) << _VO_OFFSET_BITS
		else:
			return (self._block_start_offset << _VO_OFFSET_BITS) | self._within_block_offset

	def seek(self, virtual_offset):
		"""Seek to a 64-bit unsigned BGZF virtual offset."""
		# Do this inline to avoid a function call,
		start_offset = virtual_offset >> _VO_OFFSET_BITS
		within_block = virtual_offset & _VO_OFFSET_MASK
		if start_offset != self._block_start_offset:
			# Don't need to load the block if already there
			self._load_block(start_offset)
			if start_offset != self._block_start_offset:
				raise ValueError("start_offset not loaded correctly")
		if within_block > len(self._buffer):
			if not (within_block == 0 and len(self._buffer) == 0):
				raise ValueError(
					"Within offset %i but block size only %i"
					% (within_block, len(self._buffer))
				)
		self._within_block_offset = within_block
		return virtual_offset

	def read(self, size=1):
		"""Read up to *size* bytes of decompressed record data from the
		current position (crossing block boundaries as needed). A negative
		*size* reads to the end of the current chunk, like file objects."""
		if size is None or size < 0:
			out = []
			while self._block_raw_length:
				chunk = self.read(_BLOCK_MAX_LEN)
				if not chunk:
					break
				out.append(chunk)
			return b"".join(out)
		# accelerated path
		if _c_read is not None:
			data, self._block_raw_length, self._buffer, self._within_block_offset = _c_read(
				self._handle, self._block_raw_length, self._buffer,
				self._within_block_offset, size,
				self._delta_np_dtype, self._delta_col_names or None
			)
			return data
		# fallback
		result = b""
		while size and self._block_raw_length:
			if self._within_block_offset + size <= len(self._buffer):
				data = self._buffer[
					self._within_block_offset: self._within_block_offset + size
					]
				self._within_block_offset += size
				result += data
				break
			else:  # need to load the enxt block
				data = self._buffer[self._within_block_offset:]
				size -= len(data)
				self._load_block()
				result += data
		return result


	def advise_sequential(self):
		"""Hint the kernel that this file will be read sequentially.

		When the file is mmap-backed (the default for local paths), this
		issues ``madvise(MADV_SEQUENTIAL)`` so the kernel aggressively
		evicts pages already read.  Without this hint, walking a
		multi-GB ``.cz`` (e.g. the mm10 ref ~1.3 GB) keeps every touched
		page in the process resident set; on 64-bit Linux the entire
		file ends up counted against ``VmRSS``.

		Safe no-op for non-local handles (remote, fileobj, fallback). With
		``io="pread"`` the equivalent ``posix_fadvise(SEQUENTIAL)`` is used.
		"""
		pf = getattr(self, "_pf", None)
		if pf is not None:
			pf.fadvise("sequential")
			return
		mm = getattr(self, "_mm", None)
		if mm is None:
			return
		try:
			mm.madvise(mmap.MADV_SEQUENTIAL)
		except (AttributeError, OSError, ValueError):
			pass

	def release_chunk(self, dim):
		"""Release pages backing chunk *dim* via ``madvise(MADV_DONTNEED)``
		(``io="mmap"``) or ``posix_fadvise(DONTNEED)`` (``io="pread"``).

		Use after a sequential walk has consumed the chunk and the data
		is not needed in memory anymore.  This drops the clean
		file-backed pages for the chunk's byte range, returning that
		memory to the kernel.  Subsequent reads of the same range will
		simply re-fault from disk (read-only, so safe).

		Parameters
		----------
		dim : tuple
			Chunk key, as in :attr:`chunk_key2offset`.
		"""
		mm = getattr(self, "_mm", None)
		pf = getattr(self, "_pf", None)
		if mm is None and pf is None:
			return
		off = self.chunk_key2offset.get(dim)
		if off is None:
			return
		# Find this chunk's end == next chunk's start (in file order).
		# chunk_key2offset is dict insertion-ordered to match on-disk
		# layout, so iterate until we find dim, then take next.
		end = None
		next_one = False
		for k, v in self.chunk_key2offset.items():
			if next_one:
				end = v
				break
			if k == dim:
				next_one = True
		if end is None:
			end = len(mm) if mm is not None else pf.size
		try:
			page = mmap.PAGESIZE
			start = (off // page) * page
			length = end - start
			if length > 0:
				if pf is not None:
					pf.fadvise("dontneed", start, length)
				else:
					mm.madvise(mmap.MADV_DONTNEED, start, length)
		except (AttributeError, OSError, ValueError):
			pass

	def detach(self):
		"""Release the fd/mmap but keep parsed metadata (header/index) resident.

		Frees the OS file descriptor (and memory map) so the file no longer
		counts against the process fd limit, while keeping the in-memory
		header and ``chunk_key2offset`` so a later :meth:`reattach` resumes
		reads without re-parsing. Returns ``True`` if detached, ``False`` for
		handles that can't be (remote / fsspec / fileobj / non-mmap fallback).
		"""
		if getattr(self, "_is_remote", False):
			return False
		pf = getattr(self, "_pf", None)
		mm = getattr(self, "_mm", None)
		fd = getattr(self, "_fd", None)
		if pf is not None:
			pf.close()
			self._pf = None
		elif mm is not None and fd is not None:
			try:
				mm.close()
			except Exception:
				pass
			if isinstance(fd, int):
				try:
					os.close(fd)
				except Exception:
					pass
		else:
			return False
		self._mm = None
		self._fd = None
		self._handle = None
		# Transient block state indexes into the now-freed map; reset it so the
		# next read reloads instead of trusting a stale offset/buffer.
		self._buffer = None
		self._block_start_offset = None
		self._block_raw_length = None
		self._detached = True
		return True

	def reattach(self):
		"""Re-open the fd/mmap released by :meth:`detach`; metadata is reused.

		Much cheaper than a fresh open: the header and chunk index already
		live in memory, so only the file descriptor (and memory map plus the
		advise hint) are rebuilt. No-op when the reader is not detached.
		"""
		if not getattr(self, "_detached", False):
			return
		advise = getattr(self, "_mmap_advise", None)
		if getattr(self, "_io", "pread") == "pread":
			self._handle = self._open_pread(self.input, advise)
		else:
			self._handle = self._open_mmap(self.input, advise)
		self._detached = False

	def close(self):
		"""Close BGZF file."""
		if self._handle is not None:
			self._handle.close()
		# Close the underlying fd that was kept open to back the mmap.
		fd = getattr(self, '_fd', None)
		if fd is not None and fd is not self._handle:
			try:
				if isinstance(fd, int):
					os.close(fd)
				else:
					fd.close()
			except Exception:
				pass
			self._fd = None
		self._mm = None
		self._pf = None
		self._buffer = None
		self._block_start_offset = None
		cache = getattr(self, '_block_cache', None)
		if cache:
			cache.clear()

	# ------------------------------------------------------------------
	# Pickle / fork support: file handles, mmap objects and HTTP sessions
	# are NOT safe to share across processes (fork-shared handles cause
	# silent data corruption when one side seeks). Serialize only the
	# input path; the receiving process re-opens the file via __init__.
	# ------------------------------------------------------------------
	def __getstate__(self):
		# Persist only the minimal info needed to re-open. Everything else
		# (handle, mmap, struct.Struct, caches, header) is rebuilt by
		# __init__ in the receiving process.
		return {'input': self.input,
		        'max_cache': getattr(self, 'max_cache', 100),
		        'mmap_advise': getattr(self, '_mmap_advise', 'normal'),
		        'io': getattr(self, '_io', 'pread')}

	def __setstate__(self, state):
		input_path = state.get('input')
		if input_path is None:
			raise RuntimeError("cannot unpickle Reader without 'input' path")
		self.__init__(input_path, max_cache=state.get('max_cache', 100),
		              mmap_advise=state.get('mmap_advise', 'normal'),
		              io=state.get('io', 'pread'))


	# ------------------------------------------------------------------
	# Iteration dunders — pure-additive wrappers around fetch().
	# ------------------------------------------------------------------
	def __len__(self):
		"""Total number of records across all chunks (sum of chunk_nrows)."""
		# _raw_chunk_index is populated by _summary_from_chunk_index in
		# read_header, so this is O(n_chunks) and does not touch disk.
		return sum(info['data_len'] // self._unit_size
		           for info in self._raw_chunk_index.values())

	def __iter__(self):
		"""Iterate every record across every chunk (decoded tuples)."""
		for ck in self.chunk_key2offset:
			for record in self.fetch(ck):
				yield record

	def __enter__(self):
		"""Open a file operable with WITH statement."""
		return self

	def __exit__(self, type, value, traceback):
		"""Close a file with WITH statement."""
		self.close()


# ==========================================================
# ---------------------------------------------------------------------------
# Struct format -> numpy dtype mapping for fast vectorized packing.
# Used by allc2cz, merge_cz and aggregate when all columns are numeric.
# ---------------------------------------------------------------------------
# Same table as ``_NP_FMT_MAP`` (kept under its historical name for callers).
_STRUCT_TO_NP_DTYPE = _NP_FMT_MAP


def _fmt_to_np_dtype(fmt):
	"""Map a single struct format char to numpy dtype, or None if unsupported."""
	return _NP_FMT_MAP.get(fmt)


def _make_np_dtype(formats, columns):
	"""Build a numpy structured dtype from .cz struct format strings.

	Each ``(fmt, col)`` pair maps to a field; numeric formats use
	little-endian numpy dtypes via :data:`_STRUCT_TO_NP_DTYPE`,
	string/char formats fall back to ``Sn``.
	"""
	dt = []
	for fmt, col in zip(formats, columns):
		np_dt = _STRUCT_TO_NP_DTYPE.get(fmt[-1])
		if np_dt is None:  # string/char format, e.g. '3s' or 'c'
			n = int(fmt[:-1]) if len(fmt) > 1 else 1
			dt.append((col, f'S{n}'))
		else:
			dt.append((col, np_dt))
	return np.dtype(dt)


def _all_numeric_formats(formats):
	"""Check if all formats are numeric (can use numpy fast path)."""
	return all(_fmt_to_np_dtype(f[-1]) is not None for f in formats)


def _unique_int_rows(rows):
	"""``np.unique(rows, axis=0, return_inverse=True)`` for a 2-D array of
	non-negative integers, much faster (one 1-D sort on a packed int64 key
	instead of a structured-view sort). Falls back to ``axis=0`` when the
	packed key could overflow or values are negative.

	Returns ``(uniq_rows, inverse)`` with ``inverse`` 1-D; ``uniq_rows`` is
	in the same (lexicographic) order as ``np.unique(axis=0)``.
	"""
	rows = np.asarray(rows)
	if rows.ndim != 2 or rows.shape[0] == 0:
		u, inv = np.unique(rows, axis=0, return_inverse=True)
		return u, inv.reshape(-1)
	rows = rows.astype(np.int64, copy=False)
	if rows.min() >= 0:
		spans = [int(v) + 1 for v in rows.max(axis=0)]
		total = 1
		for s_ in spans:
			total *= s_
		if total < (1 << 62):
			key = rows[:, 0].copy()
			for j in range(1, rows.shape[1]):
				key *= spans[j]
				key += rows[:, j]
			_, first, inv = np.unique(key, return_index=True,
			                          return_inverse=True)
			return rows[first], inv.reshape(-1)
	u, inv = np.unique(rows, axis=0, return_inverse=True)
	return u, inv.reshape(-1)


def _pack_chunk_data(rows_buf, writer):
	"""Pack a list of row tuples into binary bytes using the fastest
	available method (Cython fast > Cython > pure Python struct.pack).
	"""
	if writer._pack_records is not None:
		return writer._pack_records(rows_buf, writer.fmts)
	else:
		return b''.join(struct.pack(f"<{writer.fmts}", *r) for r in rows_buf)


def _write_np_chunks(writer, arr, chrom, batch_size, unit_size):
	"""Write a structured numpy array to the writer in batch_size-row batches.

	Converts each batch to raw bytes via ``tobytes()`` and calls
	``writer.write_chunk()``.  This avoids per-row Python overhead
	when all columns are numeric.
	"""
	n = arr.shape[0]
	for start in range(0, n, batch_size):
		end = min(start + batch_size, n)
		chunk_bytes = arr[start:end].tobytes()
		writer.write_chunk(chunk_bytes, [chrom])


def _parse_tabix_lines(lines, cols, np_dtypes, sep='\t'):
	"""Parse tabix lines into numpy arrays using pd.read_csv for speed.

	Values that exceed the target dtype's range are clamped to its
	maximum (e.g. 318 -> 255 for uint8) instead of wrapping via modulo.

	Parameters
	----------
	lines : list of str
		Lines from pysam.TabixFile.fetch()
	cols : list of int
		Column indices to extract (0-based)
	np_dtypes : list of str
		Numpy dtypes for each extracted column
	sep : str
		Column separator

	Returns
	-------
	list of np.ndarray
		One array per column in `cols`
	"""
	# Cython fast path (N4): integer-only columns + single-byte separator.
	# This bypasses pandas.read_csv (~2-3× faster on long line lists).
	_ensure_cz_accel()
	if (_c_parse_tab_lines_int is not None and len(sep) == 1
			and all(np.dtype(d).kind in ('u', 'i') for d in np_dtypes)
			and list(cols) == sorted(cols)):
		arrs = _c_parse_tab_lines_int(list(lines), list(cols), ord(sep))
		result = []
		for a, target_dt in zip(arrs, np_dtypes):
			dt = np.dtype(target_dt)
			info = np.iinfo(dt)
			result.append(np.clip(a, info.min, info.max).astype(dt))
		return result
	import io
	# Parse with a wide dtype first to avoid silent overflow, then clip.
	_WIDE = {'<u1': '<i8', '<u2': '<i8', '<u4': '<i8',
			 '<i1': '<i8', '<i2': '<i8', '<i4': '<i8'}
	wide_dtypes = [_WIDE.get(d, d) for d in np_dtypes]
	raw = '\n'.join(lines)
	df = pd.read_csv(io.StringIO(raw), sep=sep, header=None,
					 usecols=cols, dtype={c: d for c, d in zip(cols, wide_dtypes)})
	result = []
	for c, target_dt in zip(cols, np_dtypes):
		arr = df[c].values
		dt = np.dtype(target_dt)
		if dt.kind in ('u', 'i'):
			info = np.iinfo(dt)
			arr = np.clip(arr, info.min, info.max).astype(dt)
		else:
			arr = arr.astype(dt)
		result.append(arr)
	return result


# ==========================================================
def _chrom_axis(reader):
	"""Return the position of the chromosome dimension in a reader's chunk keys.

	A per-cell ``.cz`` has ``chunk_dims=['chrom']`` (chrom at axis 0); a
	``catcz``'d multi-cell file has ``chunk_dims=['chrom', 'cell_id']``
	(chrom still at axis 0). We locate the axis by dimension NAME so both
	layouts — and any future reordering — resolve correctly. Falls back to
	axis 0 when no obviously chromosome-named dimension is present.
	"""
	dims = list(reader.header.get('chunk_dims', ['chrom']))
	for i, d in enumerate(dims):
		if str(d).lower() in ('chrom', 'chromosome', 'chr'):
			return i
	return 0


# Per-process Reader cache used by the chunk workers below so that a pool
# worker handling many chunks of the same file re-uses its already-opened
# mmap + parsed header instead of paying the open cost on every chunk.
_WORKER_READERS = {}


def _worker_reader(path):
	"""Return a per-process cached :class:`Reader` for ``path`` (opened on first use)."""
	r = _WORKER_READERS.get(path)
	if r is None:
		r = Reader(path)
		_WORKER_READERS[path] = r
	return r


def _close_worker_readers():
	"""Close and clear every reader cached by :func:`_worker_reader`."""
	for r in _WORKER_READERS.values():
		try:
			r.close()
		except Exception:
			pass
	_WORKER_READERS.clear()


def _extract_chunk_worker(args):
	"""Extract the index-selected records of a single chunk.

	Returns ``(dim, data_bytes)``. ``dim`` is the FULL input chunk key
	(so a catted file's ``cell_id`` axis is preserved in the output), while
	the index is looked up by chromosome only (its keys are 1-tuples).
	"""
	input_path, index_path, dim, chrom_axis = args
	reader = _worker_reader(input_path)
	index_reader = _worker_reader(index_path)
	idx_key = (dim[chrom_axis],)
	if idx_key not in index_reader.chunk_key2offset:
		return dim, None
	IDs = index_reader.get_ids_from_index(idx_key)
	if len(IDs.shape) != 1:
		raise ValueError("Only support 1D index now!")
	data = reader.get_records_by_ids_bytes(dim, IDs)
	return dim, data


def extract(input=None, output=None, index=None, batch_size=5000, jobs=1):
	"""Extract the index-selected rows of every chunk into a new ``.cz``.

	Supports both a single per-cell ``.cz`` (``chunk_dims=['chrom']``) and a
	``catcz``'d multi-cell ``.cz`` (``chunk_dims=['chrom', 'cell_id']``). The
	1-D coordinate ``index`` is keyed by chromosome only; for a catted input
	each ``(chrom, cell_id)`` chunk is filtered against the chromosome's
	index and written back under its full key, so the per-cell structure is
	preserved.

	Parameters
	----------
	input, output, index : path
		Input ``.cz``, output ``.cz``, and 1-D coordinate index ``.cz``.
	batch_size : int
		Kept for API compatibility (each chunk is now written in one call).
	jobs : int
		Number of parallel worker processes across chunks (default 1). A
		catted file has ``n_chroms * n_cells`` chunks, so ``jobs > 1`` gives
		a near-linear speed-up on multi-cell inputs.
	"""
	input_path = os.path.abspath(os.path.expanduser(input))
	index_path = os.path.abspath(os.path.expanduser(index))
	# Header-only here (just enumerates chunk keys); workers do the reads.
	reader = Reader(input_path, mmap_advise="random")
	chrom_axis = _chrom_axis(reader)
	writer = Writer(output, formats=reader.header['formats'],
					columns=reader.header['columns'],
					chunk_dims=reader.header['chunk_dims'],
					message=index)
	dims = list(reader.chunk_key2offset.keys())
	reader.close()
	tasks = [(input_path, index_path, dim, chrom_axis) for dim in dims]
	if jobs and int(jobs) > 1 and len(tasks) > 1:
		import multiprocessing
		with multiprocessing.Pool(int(jobs)) as pool:
			for dim, data in pool.imap_unordered(_extract_chunk_worker, tasks):
				if data:
					writer.write_chunk(data, dim)
	else:
		try:
			for t in tasks:
				dim, data = _extract_chunk_worker(t)
				logger.debug(dim)
				if data:
					writer.write_chunk(data, dim)
		finally:
			_close_worker_readers()
	writer.close()


# ==========================================================
def _find_pos_col(reader, pos_col=None):
	"""Resolve the coordinate column index of a .cz reader.

	Parameters
	----------
	reader : Reader
		An open :class:`Reader`.
	pos_col : None, int or str, optional
		Explicit column selector. ``None`` (default) auto-detects a column
		named ``'pos'`` (case-insensitive); an ``int`` is used as-is; a
		``str`` is looked up in the header column names.

	Returns
	-------
	int
		The 0-based index of the coordinate column.
	"""
	columns = list(reader.header['columns'])
	if pos_col is None:
		for i, c in enumerate(columns):
			if str(c).lower() == 'pos':
				return i
		raise ValueError(
			f"could not find a 'pos' column in {columns!r}; pass pos_col= "
			f"explicitly. (A reference-less .cz storing only mc/cov has no "
			f"coordinate column and cannot be position-aligned.)")
	if isinstance(pos_col, str):
		if pos_col not in columns:
			raise ValueError(f"pos_col {pos_col!r} not in columns {columns!r}")
		return columns.index(pos_col)
	return int(pos_col)


def align_cz(input1=None, input2=None, output=None, reference=None,
			 pos_col='pos', suffixes=('_1', '_2'), cov_col='cov',
			 drop_zero_cov=True, batch_size=5000):
	r"""Column-concatenate two reference-aligned ``.cz`` files.

	Both inputs must be reference-*less* files (e.g. per-cell ``mc/cov``
	produced by ``allc2cz`` with a ``reference=``): they store exactly one
	row per reference position, in reference order, so the two files are
	already row-aligned. This function attaches the coordinate (``pos``)
	column decoded from ``reference`` and writes the two files' data columns
	side-by-side. The three files must share the same reference axis
	(identical per-chromosome row counts).

	The write path is fully vectorized at the byte level: each chunk's raw
	packed records are reshaped to ``(n_rows, row_bytes)`` ``uint8`` matrices
	and horizontally stacked (``np.hstack``) — no per-column struct decode /
	re-encode — so throughput is close to memory bandwidth.

	Parameters
	----------
	input1, input2 : path
		The two reference-less ``.cz`` files to concatenate.
	output : path or None
		Output ``.cz`` path. If ``None`` (default), **no file is written**
		and a :class:`pandas.DataFrame` of the aligned rows (across all
		common chromosomes) is returned instead.
	reference : path
		Reference ``.cz`` (from ``build_ref``) supplying the ``pos`` axis.
		Required.
	pos_col : int or str, optional
		Which column of ``reference`` holds the coordinate. Default
		``'pos'``; pass a different name or a 0-based index if the reference
		names its coordinate column differently.
	suffixes : (str, str), optional
		Suffixes appended to *colliding* column names from ``input1`` and
		``input2`` respectively (default ``('_1', '_2')``). Non-colliding
		names are kept as-is.
	cov_col : str, optional
		Name of the coverage column used by ``drop_zero_cov`` (default
		``'cov'``).
	drop_zero_cov : bool, optional
		If True (default), drop every position whose ``cov_col`` is 0 in
		**both** inputs (i.e. keep a row only when at least one file has
		coverage). Requires ``cov_col`` to exist in both inputs; otherwise
		filtering is skipped with a warning.
	batch_size : int, optional
		Rows per output chunk/block batch when writing (default 5000).
		Ignored when ``output is None``.

	Returns
	-------
	None or pandas.DataFrame
		``None`` when ``output`` is a path (result written to disk); a
		:class:`pandas.DataFrame` (with a leading ``chrom`` / chunk-dim
		column, the reference ``pos``, and both files' data columns) when
		``output is None``.
	"""
	if reference is None:
		raise ValueError(
			"align_cz requires a reference .cz (reference=...); both inputs "
			"must be reference-less files aligned to that reference.")

	# Whole-file scan across every common chunk -> sequential.
	ref = Reader(os.path.abspath(os.path.expanduser(reference)),
	             mmap_advise="sequential")
	r1 = Reader(os.path.abspath(os.path.expanduser(input1)),
	            mmap_advise="sequential")
	r2 = Reader(os.path.abspath(os.path.expanduser(input2)),
	            mmap_advise="sequential")
	try:
		ref_fmts = list(ref.header['formats'])
		ref_cols = list(ref.header['columns'])
		ref_pos = _find_pos_col(ref, pos_col)
		ref_pos_name = ref_cols[ref_pos]
		ref_pos_fmt = ref_fmts[ref_pos]

		cols1 = list(r1.header['columns'])
		fmts1 = list(r1.header['formats'])
		cols2 = list(r2.header['columns'])
		fmts2 = list(r2.header['formats'])

		# ---- Resolve the coverage columns for zero-cov filtering ---------
		cov1_i = cols1.index(cov_col) if cov_col in cols1 else None
		cov2_i = cols2.index(cov_col) if cov_col in cols2 else None
		do_filter = drop_zero_cov and cov1_i is not None and cov2_i is not None
		if drop_zero_cov and not do_filter:
			logger.warning(
				f"drop_zero_cov requested but {cov_col!r} not found in both "
				f"inputs (input1={cov_col in cols1}, input2={cov_col in cols2}); "
				f"keeping all rows.")
		dt1 = _build_record_dtype(fmts1) if do_filter else None
		dt2 = _build_record_dtype(fmts2) if do_filter else None

		# ---- Byte geometry for the fast hstack path ----------------------
		sizes_ref = [struct.calcsize(f) for f in ref_fmts]
		ref_unit = sum(sizes_ref)
		pos_start = sum(sizes_ref[:ref_pos])
		pos_size = sizes_ref[ref_pos]
		unit1 = sum(struct.calcsize(f) for f in fmts1)
		unit2 = sum(struct.calcsize(f) for f in fmts2)

		# ---- Output columns/formats: pos + file1 + file2 -----------------
		names1 = set(cols1)
		names2 = set(cols2)
		collisions = names1.intersection(names2)
		pos_collides = ref_pos_name in names1 or ref_pos_name in names2
		out_columns = [f"{ref_pos_name}_ref" if pos_collides else ref_pos_name]
		out_formats = [ref_pos_fmt]
		for c, f in zip(cols1, fmts1):
			out_columns.append(f"{c}{suffixes[0]}" if c in collisions else c)
			out_formats.append(f)
		for c, f in zip(cols2, fmts2):
			out_columns.append(f"{c}{suffixes[1]}" if c in collisions else c)
			out_formats.append(f)

		# Chromosomes present in the reference AND both inputs.
		common_keys = [k for k in ref.chunk_key2offset.keys()
					   if k in r1.chunk_key2offset and k in r2.chunk_key2offset]
		chunk_dims = list(ref.header['chunk_dims'])

		# ================================================================
		# In-memory mode: collect and return a DataFrame.
		# ================================================================
		if output is None:
			return _align_cz_to_dataframe(
				ref, r1, r2, common_keys, chunk_dims,
				ref_fmts, fmts1, fmts2, ref_pos,
				out_columns, ref_unit, unit1, unit2,
				cov1_i if do_filter else None,
				cov2_i if do_filter else None)

		# ================================================================
		# File mode: fast byte-level hstack, no struct decode/re-encode.
		# ================================================================
		out_pos_name = out_columns[0]
		writer = Writer(output, formats=out_formats, columns=out_columns,
						chunk_dims=chunk_dims,
						message=f"align_cz({os.path.basename(str(input1))},"
								f"{os.path.basename(str(input2))};"
								f"ref={os.path.basename(str(reference))})",
						sort_col=out_pos_name, delta_cols=[out_pos_name])
		try:
			for dim in common_keys:
				raw_ref = ref.fetch_chunk_bytes(dim)
				if not raw_ref:
					continue
				raw1 = r1.fetch_chunk_bytes(dim)
				raw2 = r2.fetch_chunk_bytes(dim)
				n = len(raw_ref) // ref_unit
				n1 = len(raw1) // unit1 if unit1 else 0
				n2 = len(raw2) // unit2 if unit2 else 0
				if n1 != n or n2 != n:
					raise ValueError(
						f"row-count mismatch for chunk {dim}: reference has {n} "
						f"rows but input1 has {n1} and input2 has {n2}. Both "
						f"inputs must be reference-less files aligned to the "
						f"same reference.")
				if n == 0:
					continue
				# Reshape each file's packed records into (n, row_bytes) and
				# slice out just the reference pos column bytes. hstack does a
				# single C-level concat producing the combined packed rows.
				refb = np.frombuffer(raw_ref, np.uint8).reshape(n, ref_unit)
				pos_bytes = refb[:, pos_start:pos_start + pos_size]
				b1 = np.frombuffer(raw1, np.uint8).reshape(n, unit1)
				b2 = np.frombuffer(raw2, np.uint8).reshape(n, unit2)
				if do_filter:
					# Keep a row when either file has non-zero coverage.
					cov1 = np.frombuffer(raw1, dtype=dt1)[f'f{cov1_i}']
					cov2 = np.frombuffer(raw2, dtype=dt2)[f'f{cov2_i}']
					keep = (cov1 != 0) | (cov2 != 0)
					if not keep.any():
						continue
					out2d = np.hstack((pos_bytes[keep], b1[keep], b2[keep]))
				else:
					out2d = np.hstack((pos_bytes, b1, b2))
				m = out2d.shape[0]
				dim_vals = list(dim)
				for start in range(0, m, batch_size):
					writer.write_chunk(
						out2d[start:start + batch_size].tobytes(), dim_vals)
		finally:
			writer.close()
		return None
	finally:
		ref.close()
		r1.close()
		r2.close()


def _decode_chunk_columns(raw, formats):
	"""Decode packed chunk bytes into a list of per-column numpy arrays.

	Numeric columns are returned as zero-copy views cast to owned arrays;
	bytes columns ('s'/'c') are decoded to fixed-width ``str`` arrays.
	"""
	dtype = _build_record_dtype(formats)
	arr = np.frombuffer(raw, dtype=dtype)
	cols = []
	for i, f in enumerate(formats):
		if f[-1] in ('s', 'c'):
			n = struct.calcsize(f)
			cols.append(np.char.decode(
				arr[f'f{i}'].view(f'|S{n}'), 'utf-8', errors='ignore'))
		else:
			cols.append(np.asarray(arr[f'f{i}']))
	return arr.shape[0], cols


def _align_cz_to_dataframe(ref, r1, r2, common_keys, chunk_dims,
						   ref_fmts, fmts1, fmts2, ref_pos,
						   out_columns, ref_unit, unit1, unit2,
						   cov1_i=None, cov2_i=None):
	"""Build a pandas DataFrame of the aligned rows across all chunks.

	Helper for :func:`align_cz` when ``output is None``. Columns are the
	chunk-dim keys (e.g. ``chrom``), the reference ``pos``, and both inputs'
	data columns (using the already-disambiguated ``out_columns`` names).
	When ``cov1_i`` / ``cov2_i`` are given, rows with zero coverage in *both*
	inputs are dropped.
	"""
	# One accumulator list per output data column (pos + inputs) plus one
	# per chunk-dim key.
	n_data_cols = len(out_columns)
	col_parts = [[] for _ in range(n_data_cols)]
	dim_parts = [[] for _ in chunk_dims]
	do_filter = cov1_i is not None and cov2_i is not None
	for dim in common_keys:
		raw_ref = ref.fetch_chunk_bytes(dim)
		if not raw_ref:
			continue
		raw1 = r1.fetch_chunk_bytes(dim)
		raw2 = r2.fetch_chunk_bytes(dim)
		n = len(raw_ref) // ref_unit
		n1 = len(raw1) // unit1 if unit1 else 0
		n2 = len(raw2) // unit2 if unit2 else 0
		if n1 != n or n2 != n:
			raise ValueError(
				f"row-count mismatch for chunk {dim}: reference has {n} rows "
				f"but input1 has {n1} and input2 has {n2}. Both inputs must be "
				f"reference-less files aligned to the same reference.")
		if n == 0:
			continue
		# Decode only the reference pos column; decode all input columns.
		ref_dtype = _build_record_dtype(ref_fmts)
		pos_vals = np.asarray(
			np.frombuffer(raw_ref, dtype=ref_dtype)[f'f{ref_pos}'])
		_, c1 = _decode_chunk_columns(raw1, fmts1)
		_, c2 = _decode_chunk_columns(raw2, fmts2)
		if do_filter:
			# Keep a row when either file has non-zero coverage.
			keep = (np.asarray(c1[cov1_i]) != 0) | (np.asarray(c2[cov2_i]) != 0)
			if not keep.any():
				continue
			pos_vals = pos_vals[keep]
			c1 = [a[keep] for a in c1]
			c2 = [a[keep] for a in c2]
		m = pos_vals.shape[0]
		ci = 0
		col_parts[ci].append(pos_vals); ci += 1
		for a in c1:
			col_parts[ci].append(a); ci += 1
		for a in c2:
			col_parts[ci].append(a); ci += 1
		for j in range(len(chunk_dims)):
			dim_parts[j].append(np.full(m, dim[j]))

	data = {}
	for j, name in enumerate(chunk_dims):
		data[name] = (np.concatenate(dim_parts[j]) if dim_parts[j]
					  else np.array([], dtype=object))
	for i, name in enumerate(out_columns):
		data[name] = (np.concatenate(col_parts[i]) if col_parts[i]
					  else np.array([]))
	return pd.DataFrame(data)


# ==========================================================
def _aggregate_chunk_worker(args):
	"""Aggregate (sum) the index-region records of a single chunk.

	Returns ``(dim, data_bytes)`` where ``dim`` is the FULL input chunk key
	(preserving a catted file's ``cell_id`` axis) and the region index is
	looked up by chromosome only.
	"""
	(input_path, index_path, dim, chrom_axis, formats,
	 in_formats) = args
	reader = _worker_reader(input_path)
	index_reader = _worker_reader(index_path)
	idx_key = (dim[chrom_axis],)
	if idx_key not in index_reader.chunk_key2offset:
		return dim, None
	IDs = index_reader.get_ids_from_index(idx_key)
	assert len(IDs.shape) == 2
	records = reader._getRecordsByIdRegions(dim=dim, IDs=IDs)
	dtfuncs = get_dtfuncs(formats)
	fmts = ''.join(formats)
	st_writer = struct.Struct(f"<{fmts}")
	agg_dtype = np.dtype(
		[(f'f{i}', _fmt_to_np_dtype(f[-1])) for i, f in enumerate(in_formats)])
	n_fields = len(in_formats)
	data_parts = []
	for record in records:  # each record spans one region's rows
		if record:
			raw = b''.join(record)
			arr = np.frombuffer(raw, dtype=agg_dtype)
			sum_v = tuple(int(arr[f'f{i}'].sum()) for i in range(n_fields))
		else:
			sum_v = tuple(0 for _ in in_formats)
		data_parts.append(st_writer.pack(
			*[func(v) for v, func in zip(sum_v, dtfuncs)]))
	return dim, b''.join(data_parts)


def aggregate(input=None, output=None, index=None, intersect=None, exclude=None,
			  batch_size=5000, formats=['H', 'H'], jobs=1):
	"""
	Aggregate a given genomic region on a .cz file, for example::

		/usr/bin/time -f "%e\t%M\t%P" cytozip aggregate -I test.cz -O test_gene.cz \
		-s mm10_with_chrL.allc.genes_flank2k.index

	Supports both a single per-cell ``.cz`` (``chunk_dims=['chrom']``) and a
	``catcz``'d multi-cell ``.cz`` (``chunk_dims=['chrom', 'cell_id']``). The
	region ``index`` is keyed by chromosome only; for a catted input each
	``(chrom, cell_id)`` chunk is aggregated against the chromosome's region
	index and written back under its full key.

	Parameters
	----------
	input :
	output :
	index :
	intersect :
	exclude :
	batch_size :
	formats :
	jobs : int
		Number of parallel worker processes across chunks (default 1).
		A catted file has ``n_chroms * n_cells`` chunks, so ``jobs > 1``
		gives a near-linear speed-up on multi-cell inputs.

	Returns
	-------

	"""
	cz_path = os.path.abspath(os.path.expanduser(input))
	index_path = os.path.abspath(os.path.expanduser(index))
	# Header-only here (just enumerates chunk keys); workers do the reads.
	reader = Reader(cz_path, mmap_advise="random")
	chrom_axis = _chrom_axis(reader)
	in_formats = list(reader.header['formats'])
	writer = Writer(output, formats=formats,
					columns=reader.header['columns'],
					chunk_dims=reader.header['chunk_dims'],
					message=os.path.basename(index_path))
	dims = list(reader.chunk_key2offset.keys())
	reader.close()
	tasks = [(cz_path, index_path, dim, chrom_axis, list(formats), in_formats)
			 for dim in dims]
	if jobs and int(jobs) > 1 and len(tasks) > 1:
		import multiprocessing
		with multiprocessing.Pool(int(jobs)) as pool:
			for dim, data in pool.imap_unordered(_aggregate_chunk_worker, tasks):
				if data is not None:
					writer.write_chunk(data, dim)
	else:
		try:
			for t in tasks:
				dim, data = _aggregate_chunk_worker(t)
				logger.debug(dim)
				if data is not None:
					writer.write_chunk(data, dim)
		finally:
			_close_worker_readers()
	writer.close()


# ==========================================================
# Methylation-specific operations (merge_cz, merge_cell_type,
# call_peaks, to_bedgraph, call_dmr_array, annot_dmr, WriteC, AllC, allc2cz, extractCG)
# live in companion modules: allc.py, merge.py, dmr.py, peaks.py. This file is
# reserved for the generic .cz format layer.
# ==========================================================


class Writer:
	def __init__(self, output=None, mode="wb", formats=['B', 'B'],
				 columns=['mc', 'cov'], chunk_dims=['chrom'],
				 fileobj=None, message='', level=6, verbose=0,
				 sort_col=None, delta_cols=None, cov_overflow='scale'):
		"""
		cytozip .cz writer.

		Parameters
		----------
		output : path or None
			if None (default) bytes stream would be written to stdout.
		mode : str
			'wb', 'ab'
		formats : list
			format for each column, see https://docs.python.org/3/library/struct.html#format-characters for detail format.

			Note on unsigned-integer widths and saturation: fixed-width
			unsigned formats cap the values they can store —
			``'B'`` -> 255, ``'H'`` -> 65535, ``'I'`` -> 4294967295,
			``'Q'`` -> 2**64-1. Any value exceeding the format's maximum is
			truncated (saturated) to that maximum when packed. For
			single-cell methylation ``mc`` / ``cov`` the default ``'B'`` (one
			byte) is used to save space: values above 255 are almost always
			artifacts (e.g. reads piling up in a repeat region) rather than
			genuine signal, and downstream tools clip even further (ALLCools'
			DMR analysis caps coverage at 50), so truncating to 255 does not
			affect downstream analysis. Use a wider format (``'H'`` / ``'I'``
			/ ``'Q'``) only when you genuinely need to preserve counts above
			255 at the cost of larger files (such as pseudobulk level data).

		columns : list
			columns names, length should be the same as formats.
		chunk_dims : list
			chunk_dims to be included for each chunk, for example, if you would like
			to include sampleID and chromosomes as chunk_key title, then set
			Dimsnsion=['sampleID','chrom'], then give each chunk a dims,
			for example, dims for chunk1 is ['cell1','chr1'], dims for chunk2 is
			['cell1','chr2'], ['cell2','chr1'],....['celln','chr22']...
		fileobj : object
			an openned file object
		message : str
			a message to be included in the header, a genome assemble version
			is highly recommended to be set as message.
		level : int
			compress level (default is 6)
		verbose : int
			whether to print debug information
		sort_col : None, int, str or False
			Column to use as the "sort key" for per-chunk positional indexing.
			When set to an integer index or column name whose format is an
			integer type (e.g. ``Q`` for 64-bit ``pos``), the Writer records
			the first-record value of that column for every block in the
			chunk tail. Readers use the resulting array for true in-memory
			O(log N) binary search on genomic coordinates (no inflate probes),
			matching tabix-class performance.

			- ``None`` (default): auto-detect — pick the first column whose
			  format is an integer, or disable if none exists.
			- ``int``: use this 0-based column index (must be an integer format).
			- ``str``: use the column with this name (from ``columns``).
			- ``False`` or ``'none'``: explicitly disable the index. Use this
			  for files without genomic coordinates (e.g. a reference-less
			  allc storing only ``mc, cov``), where region queries require
			  a separate reference file anyway.
		delta_cols : None, int, str, or list, optional
			Columns stored with in-block difference coding. Encoding strictly-
			monotonic integer columns (typically ``pos`` in an allc file, or
			``ID`` / ``ID_start`` / ``ID_end`` in a coordinate index) as
			deltas lets DEFLATE compress the small residuals far more tightly
			than absolute integers. Each entry can be either a 0-based column
			index (int) or a column name (str, from ``columns``). The selected
			columns must use an
			integer struct format (``B/H/I/Q`` or signed counterparts).
			Decoding requires one ``np.cumsum`` per delta column per block at
			read time (~25-30 µs per 65 KB block) and is transparent to
			callers — :meth:`Reader.chunk2numpy` and ``view`` see the
			reconstructed absolute values.

			- ``None`` (default): no delta encoding.
			- ``int`` / ``str`` / list of those: use those columns.

			Files written with non-empty ``delta_cols`` carry the column
			indices in the header and are still concatenable with
			:meth:`Writer.catcz` provided every input file uses the same
			``delta_cols`` set.
		cov_overflow : {'scale', 'clip'}, optional
			How ``mc`` / ``cov`` values exceeding the format max (255 for
			``'B'``, 65535 for ``'H'``, ...) are handled on the :meth:`tocz`
			ingestion paths. ``'scale'`` (default) caps ``cov`` to the max and
			scales ``mc`` by the same ``cap/cov`` ratio so the methylation
			fraction ``mc/cov`` survives; ``'clip'`` truncates ``mc`` and
			``cov`` independently. Only takes effect when the output
			``columns`` contain both integer ``'mc'`` and ``'cov'``; otherwise
			plain clipping is used. (Pre-packed ``write_chunk`` bytes — e.g.
			from :func:`cytozip.allc.allc2cz` — are untouched, since that path
			applies its own scaling before packing.)
		"""
		if output and fileobj:
			raise ValueError("Supply either output or fileobj, not both")
		_ensure_cz_accel()
		if fileobj:  # write to an existed openned file object
			if fileobj.read(0) != b"":
				raise ValueError("fileobj not opened in binary mode")
			handle = fileobj
		else:
			if not output is None:  # write output to a file
				if "w" not in mode.lower() and "a" not in mode.lower():
					raise ValueError("Must use write or append mode")
				handle = _open(output, mode)
				self.output = output
			else:  # write to stdout buffer
				handle = sys.stdout.buffer
		self._handle = handle
		self._buffer = bytearray()
		self._chunk_start_offset = None
		self._chunk_dims = None
		if isinstance(formats, str) and ',' not in formats:
			self.formats = [formats]
		elif isinstance(formats, str):
			self.formats = formats.split(',')
		else:
			self.formats = list(formats)
		self.level = level
		if isinstance(columns, str):
			self.columns = columns.split(',')
		else:
			self.columns = list(columns)
		if len(self.formats) != len(self.columns):
			raise ValueError(
				f"formats and columns must have the same length, "
				f"got {len(self.formats)} formats and {len(self.columns)} columns"
			)
		# Fraction-preserving overflow for mc/cov: cap cov to its format max and
		# scale mc by the same ratio (see _scale_mc_cov_arrays). Applied on the
		# tocz ingestion paths; requires both 'mc' and 'cov' integer columns.
		if cov_overflow not in ('scale', 'clip'):
			raise ValueError(
				f"cov_overflow must be 'scale' or 'clip', got {cov_overflow!r}")
		self.cov_overflow = cov_overflow
		self._scale_pair = None
		if (cov_overflow == 'scale' and 'mc' in self.columns
				and 'cov' in self.columns):
			mc_i = self.columns.index('mc')
			cov_i = self.columns.index('cov')
			if (self.formats[mc_i][-1] in _INT_FMT_CHARS
					and self.formats[cov_i][-1] in _INT_FMT_CHARS):
				self._scale_pair = (mc_i, cov_i)
		if isinstance(chunk_dims, str):
			self.chunk_dims = chunk_dims.split(',')
		else:
			self.chunk_dims = list(chunk_dims)
		# ---- resolve sort_col -----------------------------------------------
		self.sort_col = self._resolve_sort_col(sort_col)
		if self.sort_col is None:
			self._sort_col_fmt = None
			self._sort_col_size = 0
		else:
			self._sort_col_fmt = self.formats[self.sort_col]
			self._sort_col_size = struct.calcsize(self._sort_col_fmt)
		# ---- resolve delta_cols ---------------------------------------------
		# Columns stored with in-block difference coding. Encodes strictly-
		# monotonic integer columns (typically ``pos``) as deltas so DEFLATE
		# can compress the small residuals far more tightly than absolute
		# 8-byte integers. Decoding requires one ``np.cumsum`` per delta
		# column per block at read time (~25-30 µs per 65 KB block).
		self._delta_cols = self._resolve_delta_cols(delta_cols)
		if self._delta_cols:
			# Record-aligned block size — each block holds an integral number
			# of records so in-block delta transform has clean boundaries.
			self._block_size = (_BLOCK_MAX_LEN // self._unit_size_of_formats()) * self._unit_size_of_formats()
			self._delta_np_dtype = _build_record_dtype(self.formats)
			self._delta_col_names = tuple(f'f{i}' for i in self._delta_cols)
		else:
			self._block_size = _BLOCK_MAX_LEN
			self._delta_np_dtype = None
			self._delta_col_names = ()
		# ---------------------------------------------------------------------
		self._magic_size = len(_cz_magic)
		self.verbose = verbose
		self.message = message
		self._chunk_index_entries = []  # for writing chunk index at close
		# Pre-select compress function to avoid per-block None check
		if _c_compress_block is not None:
			# Use Cython-accelerated compressor if available, otherwise fall back
			# to the pure-Python zlib.compressobj route.
			self._compress = _c_compress_block
		else:
			def _py_compress(block, level):
				c = zlib.compressobj(level, zlib.DEFLATED, -15, zlib.DEF_MEM_LEVEL, 0)
				return c.compress(block) + c.flush()
			self._compress = _py_compress
		# Pre-select records packer (fast > normal > pure-python)
		if _c_pack_records_fast is not None:
			self._pack_records = _c_pack_records_fast
		elif _c_pack_records is not None:
			self._pack_records = _c_pack_records
		else:
			self._pack_records = None
		if 'a' not in mode:
			self.write_header()

	def _resolve_sort_col(self, sort_col):
		"""Normalize the user-supplied sort_col argument to an int or None.

		Validates that the referenced column has an integer format; raises
		a clear error otherwise so bad configurations fail at Writer
		construction rather than silently producing a useless index.

		The default is ``None`` (no index) — this is intentional. A numeric
		first_coords index only makes sense when a column stores genomic
		coordinates, and auto-guessing from formats alone would build a
		nonsensical index for files that contain only ``mc, cov`` counts.
		Callers that know they are storing positions (e.g. ``allc2cz`` when
		coordinates are included) should pass ``sort_col='pos'`` or the
		column index explicitly.
		"""
		if sort_col is None or sort_col is False or sort_col == 'none':
			return None
		if isinstance(sort_col, str):
			if sort_col in self.columns:
				idx = self.columns.index(sort_col)
			elif sort_col.lstrip('-').isdigit():
				idx = int(sort_col)
			else:
				raise ValueError(
					f"sort_col={sort_col!r} not in columns {self.columns}")
		else:
			idx = int(sort_col)
		if idx < 0 or idx >= len(self.formats):
			raise ValueError(
				f"sort_col={idx} out of range for {len(self.formats)} columns")
		if self.formats[idx][-1] not in _INTEGER_FMTS:
			raise ValueError(
				f"sort_col={idx} references column {self.columns[idx]!r} "
				f"with non-integer format {self.formats[idx]!r}; "
				f"first_coords index requires an integer type.")
		return idx

	def _unit_size_of_formats(self):
		"""Return the packed byte-width of one complete record."""
		return struct.calcsize(''.join(self.formats))

	def _resolve_delta_cols(self, delta_cols):
		"""Normalize the delta_cols argument to a sorted tuple of int indices.

		Accepts ``None`` / empty, a list of column names, a list of int
		indices, or a mixed list. Validates that each referenced column has
		an integer format (DELTA only applies to integer columns).

		A string entry is first matched against the column names; if it is
		not a column name but a plain (optionally signed) integer literal
		(e.g. the ``'1'`` produced by the CLI's comma-separated parser), it
		is interpreted as a 0-based column index.
		"""
		if delta_cols is None:
			return ()
		if isinstance(delta_cols, (str, int)):
			delta_cols = [delta_cols]
		idxs = []
		for c in delta_cols:
			if isinstance(c, str):
				if c in self.columns:
					idx = self.columns.index(c)
				elif c.lstrip('-').isdigit():
					idx = int(c)
				else:
					raise ValueError(f"delta_cols entry {c!r} not in columns {self.columns}")
			else:
				idx = int(c)
			if idx < 0 or idx >= len(self.formats):
				raise ValueError(
					f"delta_cols idx {idx} out of range for {len(self.formats)} columns")
			if self.formats[idx][-1] not in _INTEGER_FMTS:
				raise ValueError(
					f"delta_cols entry {self.columns[idx]!r} has non-integer "
					f"format {self.formats[idx]!r}; DELTA requires integer")
			idxs.append(idx)
		return tuple(sorted(set(idxs)))

	def write_header(self):
		"""Write the .cz file header.

		See Reader.read_header() for the binary layout description.
		Notable details:

		- ``total_size`` is written as 0 here (placeholder) and
		  updated by ``_write_total_size_eof_close()`` at file close.
		- ``_n_chunk_keys_offset`` records where the chunk_key count byte is,
		  so ``catcz()`` can go back and increment it when merging
		  files that add a new chunk_key.
		- ``_header_size`` marks the end of the header = start of the
		  first chunk.
		"""
		f = self._handle
		f.write(struct.pack(f"<{self._magic_size}s", _cz_magic))  # 4 bytes
		# Convert version string (e.g. "0.5.2" or "0.3.0.dev5") to float
		# (0.52 / 0.30) for the binary header. Only purely-numeric dotted
		# components are kept; pre-release tags such as "dev5", "rc1" are
		# stripped so PEP 440 versions still encode cleanly.
		try:
			_ver_parts = [p for p in _version.split('.') if p.isdigit()]
			_ver_float = float(f"{_ver_parts[0]}.{''.join(_ver_parts[1:])}")
		except (ValueError, IndexError, AttributeError):
			_ver_float = 0.1
		f.write(struct.pack("<f", _ver_float))  # 4 bytes, float
		f.write(struct.pack("<Q", 0))  # 8 bytes, total size place holder, including magic.
		f.write(struct.pack("<H", len(self.message)))  # length of message 2bytes
		f.write(struct.pack(f"<{len(self.message)}s",
							bytes(self.message, 'utf-8')))
		f.write(struct.pack("<B", len(self.formats)))  # 1byte, ncols
		assert len(self.columns) == len(self.formats)
		for fmt in self.formats:
			fmt_len = len(fmt)
			f.write(struct.pack("<B", fmt_len))  # length of each format, 1 byte
			f.write(struct.pack(f"<{fmt_len}s", bytes(fmt, 'utf-8')))
		for name in self.columns:
			name_len = len(name)
			f.write(struct.pack("<B", name_len))  # length of each name, 1 byte
			f.write(struct.pack(f"<{name_len}s", bytes(name, 'utf-8')))
		# 1-byte sort_col index (0xFF = none). Stored BEFORE chunk_dims so
		# that catcz can still append new chunk_key names at `_header_size`
		# without disturbing this byte. See Reader.read_header for semantics.
		sort_col_byte = _NO_SORT_COL if self.sort_col is None else int(self.sort_col)
		f.write(struct.pack("<B", sort_col_byte))
		# Per-column storage-encoding table: 1-byte count followed by pairs
		# of (col_idx, enc_code). Columns not listed default to RAW. Readers
		# need this table to know which columns to cumsum after decompression.
		f.write(struct.pack("<B", len(self._delta_cols)))
		for idx in self._delta_cols:
			f.write(struct.pack("<BB", idx, _ENC_DELTA))
		self._n_chunk_keys_offset = f.tell()
		# when a new dim is added, go back here and rewrite the n_chunk_dims (1byte)
		f.write(struct.pack("<B", len(self.chunk_dims)))  # 1byte
		for dim in self.chunk_dims:
			dname_len = len(dim)
			f.write(struct.pack("<B", dname_len))  # length of each name, 1 byte
			f.write(struct.pack(f"<{dname_len}s", bytes(dim, 'utf-8')))
		# when multiple .cz are cat into one .cz and a new chunk_key is added,
		# such as sampleID, seek to this position (_header_size) and write another
		# two element: new_dname_len (B) and new_dim, then go to
		# _n_chunk_keys_offset,rewrite the n_chunk_dims (n_chunk_dims = n_chunk_dims + 1) and new chunk_key name
		self._header_size = f.tell()
		self.fmts = ''.join(list(self.formats))
		self._unit_size = struct.calcsize(self.fmts)
		# Pre-compiled struct used to extract first-record values for the
		# first_coords index during block flushes.
		if self.sort_col is not None:
			self._sort_col_struct = struct.Struct(f"<{self.fmts}")
		else:
			self._sort_col_struct = None

	def _delta_encode_block(self, block):
		"""Apply in-place delta encoding on designated integer columns.

		Blocks written for delta files are record-aligned (see
		``self._block_size``) so each block holds exactly n_rec complete
		records starting at byte 0 — no partial records to preserve.
		Returns the (possibly delta-encoded) block as bytes.
		"""
		if self._delta_cols and len(block) >= self._unit_size:
			# Cython fast path (inline diff for uint8/16/32/64 columns).
			if _c_delta_encode_block is not None:
				if isinstance(block, (bytes,)):
					blk_bytes = block
				else:
					blk_bytes = bytes(block)
				return _c_delta_encode_block(blk_bytes, self._delta_np_dtype,
				                             self._delta_col_names)
			# Pure-numpy fallback.
			n_rec = len(block) // self._unit_size
			body_len = n_rec * self._unit_size
			arr = np.frombuffer(block, dtype=self._delta_np_dtype,
			                    count=n_rec).copy()
			if n_rec > 1:
				for name in self._delta_col_names:
					arr[name][1:] = np.diff(arr[name])
			if body_len == len(block):
				return arr.tobytes()
			return arr.tobytes() + bytes(block[body_len:])
		# Ensure caller always receives bytes (callers may pass bytearray).
		if isinstance(block, (bytes, bytearray, memoryview)):
			return bytes(block)
		return block

	def _emit_compressed_block(self, block, compressed):
		"""Write a single (delta-encoded, compressed) block to disk and
		update bookkeeping (virtual offsets, first_coords, data_len).

		``block`` must be the *post*-delta-encoded bytes used to compute
		``compressed`` so first_coords match what readers will see.
		"""
		bsize = _struct_I.pack(len(compressed) + _BLOCK_HEADER_TRAILER_BYTES)
		data_len = len(block)
		uncompressed_length = _struct_I.pack(data_len)  # 4 bytes
		data = _block_magic + bsize + compressed + uncompressed_length
		block_start_offset = self._handle.tell()
		within_block_offset = (-self._chunk_data_len) % self._unit_size
		virtual_offset = (block_start_offset << _VO_OFFSET_BITS) | within_block_offset
		self._block_1st_record_virtual_offsets.append(virtual_offset)
		if self.sort_col is not None:
			if within_block_offset + self._unit_size <= len(block):
				rec = self._sort_col_struct.unpack_from(block, within_block_offset)
				self._block_first_coords.append(rec[self.sort_col])
			else:
				self._block_first_coords.append(0)
		self._handle.write(data)
		self._chunk_data_len += data_len

	def _write_block(self, block):
		"""Compress and write a single block of raw record data."""
		block = self._delta_encode_block(block)
		compressed = self._compress(block, self.level)
		self._emit_compressed_block(block, compressed)

	def _write_blocks_batch(self, blocks):
		"""Compress *blocks* in parallel (when available) and emit them
		sequentially. Falls back to per-block serial path if the batch
		Cython entry point is missing or only one block is pending.

		When ``CYTOZIP_WRITER_PIPELINE=1`` (default), the disk-emit step
		runs on a background thread so the next batch's encode+compress
		can overlap with the previous batch's writes (~30-40% gain on
		throughput-bound writers).  Set to ``0`` to disable.
		"""
		if not blocks:
			return
		# Single-block fast path; or no batch entry point available.
		if len(blocks) == 1 or _c_compress_blocks_parallel is None:
			# If the bg pipeline is in use, we MUST drain it first so
			# the synchronous _write_block emits happen after any
			# previously-queued batches.  Otherwise the on-disk block
			# order is corrupted.
			self._pipeline_barrier()
			for b in blocks:
				self._write_block(b)
			return
		# Pre-encode all blocks (serial; numpy releases GIL on big ops).
		encoded = [self._delta_encode_block(b) for b in blocks]
		compressed_list = _c_compress_blocks_parallel(encoded, self.level)
		# Pipeline: hand off (encoded, compressed) to bg emit thread so
		# next batch's encode+compress can overlap with this batch's
		# disk writes.  Bg thread serializes all writes, so disk-side
		# ordering is preserved.
		if self._pipeline_enabled():
			self._ensure_writer_pipeline()
			self._pipeline_q.put((encoded, compressed_list))
		else:
			for enc, comp in zip(encoded, compressed_list):
				self._emit_compressed_block(enc, comp)

	def _pipeline_enabled(self):
		"""Whether the bg-emit pipeline is enabled for this writer."""
		if getattr(self, '_pipeline_disabled', False):
			return False
		return os.environ.get('CYTOZIP_WRITER_PIPELINE', '1') != '0'

	def _ensure_writer_pipeline(self):
		"""Lazily start the bg emit thread."""
		if getattr(self, '_pipeline_thread', None) is not None:
			return
		import queue as _queue
		import threading as _threading
		self._pipeline_q = _queue.Queue(maxsize=4)
		self._pipeline_err = []

		def _worker():
			while True:
				item = self._pipeline_q.get()
				try:
					if item is None:
						return
					encoded_list, compressed_list = item
					try:
						for enc, comp in zip(encoded_list, compressed_list):
							self._emit_compressed_block(enc, comp)
					except Exception as e:  # pragma: no cover - defensive
						self._pipeline_err.append(e)
				finally:
					self._pipeline_q.task_done()

		t = _threading.Thread(target=_worker, daemon=True,
		                      name='cytozip-writer-pipeline')
		t.start()
		self._pipeline_thread = t

	def _pipeline_barrier(self):
		"""Synchronously wait for the bg thread to finish all queued
		emits.  Called at chunk boundaries (so chunk header writes from
		the main thread don't race with bg emits) and on close.
		"""
		t = getattr(self, '_pipeline_thread', None)
		if t is None:
			return
		self._pipeline_q.join()
		if self._pipeline_err:
			err = self._pipeline_err[0]
			self._pipeline_err.clear()
			raise err

	def _pipeline_shutdown(self):
		"""Drain barrier + tear down the bg thread."""
		t = getattr(self, '_pipeline_thread', None)
		if t is None:
			return
		self._pipeline_barrier()
		self._pipeline_q.put(None)
		t.join()
		self._pipeline_thread = None

	def _write_chunk_tail(self):
		"""Write the chunk tail after all blocks.

		Chunk tail layout:
		  chunk_data_len    : 8 bytes (Q) – total uncompressed data bytes
		  n_blocks          : 8 bytes (Q)
		  block_vos[]       : n_blocks * 8 bytes – virtual offset of each
		                      block's first record
		  first_coords[]    : n_blocks * sizeof(sort_col_fmt)  (only if
		                      the file was written with sort_col set)
		  dims[]            : for each chunk_key: 1-byte length + string
		"""
		# Build everything into a single buffer to minimize write() calls.
		n = len(self._block_1st_record_virtual_offsets)
		buf = bytearray(_struct_2Q.pack(self._chunk_data_len, n))
		if n > 0:
			buf += struct.pack(f"<{n}Q", *self._block_1st_record_virtual_offsets)
		# Optional first_coords index.
		if self.sort_col is not None and n > 0:
			buf += struct.pack(f"<{n}{self._sort_col_fmt}",
			                   *self._block_first_coords)
		# dims
		for dim in self._chunk_dims:  # type: ignore
			dim_bytes = dim.encode('utf-8')
			buf += _struct_B.pack(len(dim_bytes)) + dim_bytes
		self._handle.write(bytes(buf))

	def _chunk_finished(self):
		"""Finalize the current chunk.

		Seeks back to the chunk header to write the now-known total
		chunk size, then writes the chunk tail (data_len, block offsets,
		dims).  Also records this chunk's metadata for the chunk index
		that will be written at file close time.
		"""
		# Drain bg emit pipeline first so any pending block writes are
		# flushed to disk before we seek back to the chunk header.
		self._pipeline_barrier()
		# current position is the end of chunk.
		cur_offset = self._handle.tell()  # before chunk tail, not a virtual offset
		# go back and write the total chunk size (tail not included)
		self._handle.seek(self._chunk_start_offset + 2)  # 2 bytes for magic
		chunk_size = cur_offset - self._chunk_start_offset
		# chunk_size including the chunk_size itself, but not including chunk tail.
		self._handle.write(_struct_Q.pack(chunk_size)) # write to the place holder
		# go back the current position
		self._handle.seek(cur_offset)  # not a virtual offset
		self._write_chunk_tail()
		# Record chunk info for chunk index
		self._chunk_index_entries.append({
			'dims': list(self._chunk_dims), # type: ignore
			'start': self._chunk_start_offset,
			'size': chunk_size,
			'data_len': self._chunk_data_len,
			'nblocks': len(self._block_1st_record_virtual_offsets),
		})

	def write_chunk(self, data, dims):  # dims is a list.
		"""Write data into one chunk with the given chunk_key values.

		If *dims* differs from the previously written chunk's dims, the
		previous chunk is finalized (flushed) and a new chunk header is
		started.  Data is buffered internally and split into blocks of
		at most ``_BLOCK_MAX_LEN``.

		Parameters
		----------
		data : bytes, bytearray, memoryview, or numpy.ndarray
			Packed binary record data.  ``np.ndarray`` (any dtype) and
			``memoryview`` are accepted as zero-copy buffers — the raw
			bytes are appended directly to the internal block buffer
			without an intermediate ``bytes()`` allocation.
		dims : list or tuple
			chunk_key values for this chunk (e.g., ['chr1']).
		"""
		# Coerce ndarray / typed memoryview to a bytes-like buffer the
		# bytearray.extend C code can consume without per-element fallback.
		if isinstance(data, np.ndarray):
			data = data.tobytes() if not data.flags['C_CONTIGUOUS'] \
				else memoryview(data).cast('B')
		elif isinstance(data, memoryview) and data.format != 'B':
			data = data.cast('B')
		# assert len(dims)==len(self.chunk_dims)
		if self._chunk_dims != dims:
			# the first chunk or another new chunk
			if self._chunk_dims is not None:
				# this is another new chunk, current position is the end of chunk.
				self.flush()  # finish_chunk in flush
			# else: #the first chunk, no chunk was writen previously.
			self._chunk_dims = dims
			self._chunk_start_offset = self._handle.tell()
			self._handle.write(_chunk_magic)
			# chunk total size place holder: 0
			self._handle.write(struct.pack("<Q", 0))  # 8 bytes; including this chunk_size
			self._chunk_data_len = 0
			self._block_1st_record_virtual_offsets = []
			self._block_first_coords = []

		if len(self._buffer) + len(data) < self._block_size:
			self._buffer.extend(data)
		else:
			self._buffer.extend(data)
			pending = []
			# memoryview over the buffer avoids a fresh allocation per
			# slice — bytes() on the view materializes only the slice
			# range.
			mv = memoryview(self._buffer)
			block = self._block_size
			n_full = len(self._buffer) // block
			for i in range(n_full):
				pending.append(bytes(mv[i * block:(i + 1) * block]))
			mv.release()
			del self._buffer[:n_full * block]
			self._write_blocks_batch(pending)

	def _parse_input_no_ref(self, input_handle):
		"""Generator that parses input data (DataFrame or file) into
		(DataFrame_chunk, dimension_values) pairs.

		Handles both pandas DataFrames and file paths.  For DataFrames,
		groups by key_cols; for files, delegates to ``_input_parser()``.
		"""
		if isinstance(input_handle, pd.DataFrame):
			# usecols and key_cols should be in the columns of this dataframe.
			if self.batch_size is None:
				for dim, df1 in input_handle.groupby(self.key_cols)[self.usecols]:
					if isinstance(dim, tuple):
						dim = list(dim)
					elif not isinstance(dim, list):
						dim = [dim]
					yield df1, dim
			else:
				while input_handle.shape[0] > 0:
					df = input_handle.iloc[:self.batch_size]
					for dim, df1 in df.groupby(self.key_cols)[self.usecols]:
						if isinstance(dim, tuple):
							dim = list(dim)
						elif not isinstance(dim, list):
							dim = [dim]
						yield df1, dim
					input_handle = input_handle.iloc[self.batch_size:]
		else:
			yield from _input_parser(input_handle, self.formats, self.sep,
									 self.usecols, self.key_cols,
									 self.batch_size, scale_pair=self._scale_pair)

	def _apply_scale_df(self, df, np_fmt_map):
		"""Scale mc/cov of a DataFrame chunk to preserve mc/cov under cov cap.

		``df`` columns are in output (``self.columns``) order. Only touches rows
		where cov exceeds its format max, so it is a no-op for already-clipped
		or in-range chunks.
		"""
		mc_ci, cov_ci = self._scale_pair
		cov_cap = int(np.iinfo(np.dtype(np_fmt_map[self.formats[cov_ci]])).max)
		cov = df.iloc[:, cov_ci].to_numpy(dtype=np.int64, copy=True)
		over = cov > cov_cap
		if not over.any():
			return df
		mc = df.iloc[:, mc_ci].to_numpy(dtype=np.int64, copy=True)
		ratio = cov_cap / cov[over].astype(np.float64)
		mc[over] = np.rint(mc[over] * ratio).astype(np.int64)
		cov[over] = cov_cap
		df = df.copy()
		df.iloc[:, mc_ci] = mc
		df.iloc[:, cov_ci] = cov
		return df

	def tocz(self, input=None, usecols=[4, 5], key_cols=[0],
			 sep='\t', batch_size=5000, header=None, skiprows=0):
		"""
		Pack dataframe, stdin or a file path into .cz file with or without reference
		coordinates file. For example::

			cytozip Writer -O genes_flank2k.cz -F Q,Q,21s,c,20s,35s -C begin,end,EnsemblID,strand,gene_name,gene_type -D chrom tocz -I genes_flank2k.bed.gz -u 1,2,3,5,6,7

		Parameters
		----------
		input : input
			list, tuple, np.ndarray or dataframe, stdin (input is None, "stdin" or "-"),
			or a file path (need to specify sep,header and skiprows).
		usecols : list
			0-based indices of columns to pack into the .cz columns. When
			``input`` is a DataFrame, column names (str) are also accepted.
		key_cols : list
			0-based indices of columns to set as the Writer chunk_dims (e.g.
			the chrom column). When ``input`` is a DataFrame, column names
			(str) are also accepted.
		sep : str
			defauls is "\t", used as separator for the input file path.
		batch_size : int
			Chunk input dataframe of file path.
		header : bool
			whether the input file path contain header.
		skiprows : int
			number of rows to skip for input file path.
		pr: int or str
			If reference was given, use the `pr` column as coordinates, which
			would be used to match the `p` column in the input file or df.
			If input is a file path, then `pr` should be int, if input is a dataframe with
			custom columns names, then `pr` should be string matching the column
			name in dataframe.
		p: int or str
			Similar as `pr`, `p` is the column in input to match the coordinate in
			the reference file. When input is a file path or stdin, p should be int,
			but if input is a dataframe, p should be the name appear in the dataframe
			header columns.

		Returns
		-------

		"""
		self.sep = sep
		if not isinstance(input, pd.DataFrame):
			if isinstance(usecols, int):
				self.usecols = [int(usecols)]
			elif isinstance(usecols, str):
				self.usecols = [int(i) for i in usecols.split(',')]
			else:
				self.usecols = [int(i) for i in usecols]
			if isinstance(key_cols, int):
				self.key_cols = [int(key_cols)]
			elif isinstance(key_cols, str):
				self.key_cols = [int(i) for i in key_cols.split(',')]
			else:
				self.key_cols = [int(i) for i in key_cols]
		else:
			self.usecols = usecols
			self.key_cols = key_cols

		assert len(self.usecols) == len(self.formats)
		assert len(self.key_cols) == len(self.chunk_dims)
		self.batch_size = batch_size
		self.header = header
		self.skiprows = skiprows
		if input is None or (isinstance(input, str) and input == 'stdin'):
			data_generator = self._parse_input_no_ref(sys.stdin)
		elif isinstance(input, str):
			input_path = os.path.abspath(os.path.expanduser(input))
			if not os.path.exists(input_path):
				raise ValueError("Unknown format for input")
			if os.path.exists(input_path + '.tbi'):
				logger.info("Please use allc2cz command to convert input to .cz.")
				return
			else:
				data_generator = self._parse_input_no_ref(input_path)
		elif isinstance(input, (list, tuple, np.ndarray)):
			input = pd.DataFrame(input)
			data_generator = self._parse_input_no_ref(input)
		elif isinstance(input, pd.DataFrame):
			data_generator = self._parse_input_no_ref(input)
		else:
			raise ValueError("Unknow input type")

		# Pre-check whether all columns are numeric (no string/char).
		# If so, use a numpy structured array for zero-copy packing
		# which avoids df.values.tolist() and per-row struct.pack overhead.
		_NP_FMT_MAP = {'B': '<u1', 'b': '<i1', 'H': '<u2', 'h': '<i2',
					   'I': '<u4', 'i': '<i4', 'Q': '<u8', 'q': '<i8',
					   'f': '<f4', 'd': '<f8'}
		_all_numeric = all(f in _NP_FMT_MAP for f in self.formats)
		_np_dt = None
		if _all_numeric:
			try:
				_np_dt = np.dtype([(c, _NP_FMT_MAP[f])
								   for c, f in zip(self.columns, self.formats)])
			except Exception:
				_np_dt = None

		for df, dim in data_generator:
			# The all-integer ingestion fast path (``_int_slab_parser``)
			# yields already-packed record bytes (mc/cov already scaled);
			# write them directly.
			if isinstance(df, (bytes, bytearray, memoryview)):
				self.write_chunk(df, dim)
				continue
			# DataFrame chunks: apply fraction-preserving mc/cov scaling on the
			# raw values before packing (no-op once cov is already <= cap).
			if self._scale_pair is not None:
				df = self._apply_scale_df(df, _NP_FMT_MAP)
			if _np_dt is not None:
				# Numpy fast path: pack via structured array (no tolist)
				vals = df.values
				arr = np.empty(len(df), dtype=_np_dt)
				for j in range(len(self.columns)):
					arr[self.columns[j]] = vals[:, j]
				data = arr.tobytes()
			elif self._pack_records is not None:
				rows = df.values.tolist()
				data = self._pack_records(rows, self.fmts)
			else:
				st = struct.Struct(f"<{self.fmts}")
				data = b''.join(st.pack(*row) for row in df.values)
			self.write_chunk(data, dim)
		self.close()

	@staticmethod
	def create_new_dim(basename):
		"""Derive a chunk-key value from a file basename by stripping a ``.cz`` suffix."""
		from .cohort import create_new_dim
		return create_new_dim(basename)

	def _catcz_load_file_chunks(self, reader):
		from .cohort import load_file_chunks
		return load_file_chunks(reader)

	def catcz(self, input=None, chunk_order=None, key_added='cell_id', czi=None):
		"""Cat multiple .cz files into one .cz file -- see
		:func:`cytozip.cohort.catcz` (the implementation lives there, next to
		the cohort index it writes)."""
		from .cohort import catcz
		return catcz(self, input=input, chunk_order=chunk_order,
		             key_added=key_added, czi=czi)

	def flush(self):
		"""Flush data explicitally."""
		pending = []
		while len(self._buffer) >= _BLOCK_MAX_LEN:
			pending.append(bytes(self._buffer[:_BLOCK_MAX_LEN]))
			del self._buffer[:_BLOCK_MAX_LEN]
		pending.append(bytes(self._buffer))
		self._write_blocks_batch(pending)
		self._chunk_finished()
		self._buffer = bytearray()
		self._handle.flush()

	def _write_chunk_index(self):
		"""Write the chunk index at end-of-file for O(1) chunk lookup.

		The chunk index enables remote/HTTP readers to locate any chunk
		without scanning the entire file.

		Index layout:
		  magic          : 4 bytes ('CZIX')
		  n_chunks       : 8 bytes (Q)
		  For each chunk:
		    dim strings  : 1B length + string, repeated for each chunk_key
		    start        : 8B  – physical file offset of chunk start
		    size         : 8B  – compressed chunk size
		    data_len     : 8B  – total uncompressed data bytes
		    nblocks      : 8B  – number of blocks
		  index_offset   : 8B  – written after the index so readers can
		                   find the index by reading 8 bytes before EOF

		Block virtual offsets are NOT stored here; they are already in
		each chunk's tail and are read on demand via _load_chunk().
		"""
		f = self._handle
		index_offset = f.tell()
		f.write(_chunk_index_magic)  # 4 bytes: "CZIX"
		f.write(_struct_Q.pack(len(self._chunk_index_entries)))
		for entry in self._chunk_index_entries:
			# chunk_key values
			for dim_val in entry['dims']:
				dim_bytes = bytes(dim_val, 'utf-8')
				f.write(_struct_B.pack(len(dim_bytes)))
				f.write(dim_bytes)
			# chunk info: start, size, data_len, nblocks
			f.write(_struct_4Q.pack(entry['start'], entry['size'],
									entry['data_len'], entry['nblocks']))
		# Write index offset so readers can find the index from end of file
		f.write(_struct_Q.pack(index_offset))

	def _write_total_size_eof_close(self):
		"""Finalize the file: write total size into the header, append EOF marker.

		Seeks back to the header's total_size field (at offset magic_size + 4)
		and writes the current file size, then writes the 28-byte EOF sentinel.
		"""
		cur_offset = self._handle.tell() # total size
		self._handle.seek(self._magic_size + 4)  # magic and version
		self._handle.write(_struct_Q.pack(cur_offset))  # real offset: total size
		self._handle.seek(cur_offset)
		self._handle.write(_cz_eof)
		self._handle.flush()
		self._handle.close()

	def close(self):
		"""Flush remaining data, write chunk index and EOF marker, then close.

		Idempotent: a second call is a no-op so a Writer can be safely used
		inside a ``with`` block even when :meth:`tocz` already closed it.

		Order of operations:

		1. Flush any remaining buffered data as a final block.
		2. Finalize the current chunk (write chunk tail).
		3. Write the chunk index (for O(1) lookup by remote readers).
		4. Write total file size into the header + 28-byte EOF.
		5. Close the underlying file handle.
		"""
		if getattr(self, '_closed', False):
			return
		self._closed = True
		try:
			if self._buffer:
				self.flush()
			elif self._chunk_start_offset is not None:
				# Only finalize a chunk if one was actually started.
				# An empty input (no write_chunk calls) leaves
				# _chunk_start_offset = None and there is nothing to finalize.
				self._chunk_finished()
			# Tear down bg emit pipeline (final barrier already done in
			# _chunk_finished, but also call here to handle the no-chunk case).
			self._pipeline_shutdown()
			self._write_chunk_index()
			self._write_total_size_eof_close()
		except BaseException:
			# A failed finalisation (e.g. a compression error surfaced from
			# the bg pipeline) must not leak the fd / a live worker thread;
			# the partial file is left for the caller to inspect or remove.
			t = getattr(self, '_pipeline_thread', None)
			if t is not None:
				try:
					self._pipeline_q.put(None)
				except Exception:
					pass
				self._pipeline_thread = None
			try:
				self._handle.close()
			except Exception:
				pass
			raise

	def tell(self):
		"""Return a BGZF 64-bit virtual offset."""
		return make_virtual_offset(self._handle.tell(), len(self._buffer))

	def _seekable(self):
		"""Writers are not seekable; always return False."""
		return False

	def _isatty(self):
		"""Return True if connected to a TTY device."""
		return False

	def _fileno(self):
		"""Return integer file descriptor."""
		return self._handle.fileno()

	def __enter__(self):
		"""Open a file operable with WITH statement."""
		return self

	def __exit__(self, type, value, traceback):
		"""Close a file with WITH statement."""
		self.close()

# ==========================================================
def open(path, mode='r', **kwargs):
	"""Open a .cz file for reading or writing.

	A unified entry point analogous to :func:`gzip.open`::

	    with cytozip.open('foo.cz') as r:           # read
	        df = r.chunk2df(('chr1',))
	    with cytozip.open('out.cz', mode='w', ...) as w:  # write
	        w.write_chunk(...)

	Parameters
	----------
	path : str
		File path (local) or ``http(s)://`` / fsspec URL (read-only).
	mode : {'r', 'rb', 'w', 'wb', 'a', 'ab'}
		Read or write mode. Read modes return a :class:`Reader`;
		write modes return a :class:`Writer`.
	kwargs : forwarded to :class:`Reader` or :class:`Writer`.
	"""
	m = mode.lower().strip('t')
	if m in ('r', 'rb', ''):
		return Reader(path, **kwargs)
	if m in ('w', 'wb', 'a', 'ab'):
		return Writer(output=path, mode=('ab' if m.startswith('a') else 'wb'),
		              **kwargs)
	raise ValueError(f"Unsupported mode: {mode!r}")


# ==========================================================
if __name__=="__main__":
	from cytozip import main
	main()
