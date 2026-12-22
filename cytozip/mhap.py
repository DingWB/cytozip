"""
mhb: a compact binary container for mHap read-level methylation haplotypes.

A text ``.mhap.gz`` record is ``chrom start end vector count strand`` (1-based inclusive
positions of the first / last covered site, one ``0``/``1`` per consecutive site of the
reference, number of identical fragments, strand). ``.mhb`` stores the same records,
block by block, in a columnar layout:

- header: magic ``MHB\\x01``, uint32 length, JSON (version, context, reference,
  message, chromosome names, block size, compression);
- blocks (``block_records`` records each, never spanning two chromosomes, records in
  file order which must be sorted by start within a chromosome): deflate-compressed
  columns ``start`` (varint, delta to the previous record), ``span`` (= end - start,
  varint), ``count`` (varint), ``k`` (number of sites, varint), ``strand`` (bitmap, 1 =
  ``-``), ``bits`` (the vectors bit-packed MSB first, ceil(k / 8) bytes each);
- index: one row per block (chrom id, n records, first / last start, max end, total
  count, file offset, compressed / raw size) followed by a trailer (index offset,
  number of blocks, max span, magic ``MHBX``).

Compared with ``.mhap.gz`` a single-cell file is ~3x smaller and loads 10-20x faster
(no text parsing); the index gives the number of reads, per-chromosome slices and
region queries (``start`` is sorted and the fragment span is bounded, so a binary
search on ``start`` replaces tabix). Deflate is done with ``isal`` when installed.

Main entry points
-----------------
- :class:`MhapRecords`: in-memory columns (start, end, strand, count, k, bits).
- :class:`MhbWriter` / :class:`MhbReader`.
- :func:`read_mhap` / :func:`mhap_to_mhb` / :func:`mhb_to_mhap`: text <-> binary.
- :func:`merge_mhb`: pseudobulk merge of many files (count sums), parallel per region.
- :func:`downsample_mhb`: exact read-level downsampling.
- :func:`count_reads`: total reads from the index.
- :func:`mhb_to_cz`: per-site methylation calling (mc / cov) into a reference-aligned ``.cz``.
- :func:`binary_matrix` / :func:`tanghulu` / :func:`r2_matrix` / :func:`r2_heatmap`: read-level
  visualisation after mHapSuite (site positions from the reference ``.cz``).

The block index is part of the file (footer), no side-car index is needed.
"""
import glob
import gzip
import io
import json
import os
import struct
import sys
import time
import zlib

import numpy as np

try:
	from isal import isal_zlib as _fast_zlib
	from isal import igzip as _fast_gzip
except ImportError:  # pragma: no cover - isal is optional
	_fast_zlib = None
	_fast_gzip = None

MAGIC = b'MHB\x01'
INDEX_MAGIC = b'MHBX'
FORMAT_VERSION = 1
MHB_EXT = '.mhb'
MHAP_EXTS = ('.mhap.gz', '.mhap', MHB_EXT)
DEFAULT_BLOCK_RECORDS = 4096   # ~40 kB of text per block; small blocks keep merge windows cheap to read
_INDEX_DTYPE = np.dtype([('chrom', '<u2'), ('n', '<u4'), ('first_start', '<u4'), ('last_start', '<u4'),
						 ('max_end', '<u4'), ('total_count', '<u8'), ('offset', '<u8'), ('csize', '<u4'),
						 ('rsize', '<u4')])
_TRAILER = struct.Struct('<QIQ4s')  # index offset, n blocks, max_span, magic


# ---------------------------------------------------------------------------
# compression / varint helpers
# ---------------------------------------------------------------------------
def _compress(data, level):
	if _fast_zlib is not None:
		return _fast_zlib.compress(data, min(max(int(level), 0), 3))
	return zlib.compress(data, 6 if level is None else min(max(int(level), 1), 9))


def _decompress(data):
	if _fast_zlib is not None:
		return _fast_zlib.decompress(data)
	return zlib.decompress(data)


def _open_text(path):
	"""Decompressed bytes of a .mhap(.gz) file."""
	path = os.path.expanduser(str(path))
	if not path.endswith('.gz'):
		with open(path, 'rb') as f:
			return f.read()
	opener = _fast_gzip if _fast_gzip is not None else gzip
	with opener.open(path, 'rb') as f:
		return f.read()


def _varint_encode(values):
	"""LEB128 encoding of a non-negative integer array -> bytes (vectorized)."""
	v = np.ascontiguousarray(values, dtype=np.uint64)
	n = len(v)
	if n == 0:
		return b''
	nbytes = np.ones(n, dtype=np.int64)
	rest = v >> np.uint64(7)
	while True:
		more = rest > 0
		if not more.any():
			break
		nbytes[more] += 1
		rest = rest >> np.uint64(7)
	offsets = np.cumsum(nbytes) - nbytes
	out = np.empty(int(nbytes.sum()), dtype=np.uint8)
	for j in range(int(nbytes.max())):
		m = nbytes > j
		byte = ((v[m] >> np.uint64(7 * j)) & np.uint64(0x7F)).astype(np.uint8)
		byte[nbytes[m] > j + 1] |= 0x80
		out[offsets[m] + j] = byte
	return out.tobytes()


def _varint_decode(buf, n):
	"""Inverse of :func:`_varint_encode` for exactly ``n`` values -> uint64 array."""
	if n == 0:
		return np.zeros(0, dtype=np.uint64)
	b = np.frombuffer(buf, dtype=np.uint8)
	ends = np.flatnonzero((b & 0x80) == 0)
	if len(ends) != n:
		raise ValueError(f'corrupt varint stream: expected {n} values, found {len(ends)}')
	starts = np.empty(n, dtype=np.int64)
	starts[0] = 0
	starts[1:] = ends[:-1] + 1
	lens = ends - starts + 1
	v = np.zeros(n, dtype=np.uint64)
	for j in range(int(lens.max())):
		m = lens > j
		v[m] |= (b[starts[m] + j] & 0x7F).astype(np.uint64) << np.uint64(7 * j)
	return v


# ---------------------------------------------------------------------------
# records
# ---------------------------------------------------------------------------
class MhapRecords:
	"""Columns of mHap records of one chromosome (or one file, see :attr:`chrom`).

	start, end : int64, 1-based inclusive positions of the first / last site
	strand : uint8, 0 = ``+``, 1 = ``-``
	count : int64, number of identical fragments
	k : int64, number of sites of the vector
	bits : uint8 (n, nbytes), vectors bit-packed MSB first (``np.packbits``), zero padded
	chrom : int32 chromosome codes (index into ``chroms``) or None when all records share
		one chromosome
	"""
	__slots__ = ('start', 'end', 'strand', 'count', 'k', 'bits', 'chrom', 'chroms')

	def __init__(self, start, end, strand, count, k, bits, chrom=None, chroms=None):
		self.start = np.ascontiguousarray(start, dtype=np.int64)
		self.end = np.ascontiguousarray(end, dtype=np.int64)
		self.strand = np.ascontiguousarray(strand, dtype=np.uint8)
		self.count = np.ascontiguousarray(count, dtype=np.int64)
		self.k = np.ascontiguousarray(k, dtype=np.int64)
		bits = np.ascontiguousarray(bits, dtype=np.uint8)
		self.bits = bits.reshape(len(self.start), -1) if bits.size else np.zeros((len(self.start), 1), np.uint8)
		self.chrom = None if chrom is None else np.ascontiguousarray(chrom, dtype=np.int32)
		self.chroms = list(chroms) if chroms is not None else None

	def __len__(self):
		return len(self.start)

	@classmethod
	def empty(cls, nbytes=1, chroms=None):
		return cls(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.uint8), np.zeros(0, np.int64),
				   np.zeros(0, np.int64), np.zeros((0, nbytes), np.uint8),
				   None if chroms is None else np.zeros(0, np.int32), chroms)

	@property
	def nbytes(self):
		return self.bits.shape[1]

	@property
	def n_reads(self):
		return int(self.count.sum())

	def subset(self, mask):
		idx = np.flatnonzero(mask) if getattr(mask, 'dtype', None) == bool else np.asarray(mask)
		return MhapRecords(self.start[idx], self.end[idx], self.strand[idx], self.count[idx], self.k[idx],
						   self.bits[idx], None if self.chrom is None else self.chrom[idx], self.chroms)

	def with_bytes(self, nbytes):
		"""Same records with the bit matrix padded (or trimmed, when the extra bytes are zero) to nbytes."""
		if nbytes == self.nbytes:
			return self
		bits = np.zeros((len(self), nbytes), dtype=np.uint8)
		m = min(nbytes, self.nbytes)
		bits[:, :m] = self.bits[:, :m]
		return MhapRecords(self.start, self.end, self.strand, self.count, self.k, bits, self.chrom, self.chroms)

	@staticmethod
	def concat(parts, chroms=None):
		parts = [p for p in parts if len(p)]
		if not parts:
			return MhapRecords.empty(chroms=chroms)
		nb = max(p.nbytes for p in parts)
		parts = [p.with_bytes(nb) for p in parts]
		chrom = None
		if all(p.chrom is not None for p in parts):
			chrom = np.concatenate([p.chrom for p in parts])
		return MhapRecords(np.concatenate([p.start for p in parts]), np.concatenate([p.end for p in parts]),
						   np.concatenate([p.strand for p in parts]), np.concatenate([p.count for p in parts]),
						   np.concatenate([p.k for p in parts]), np.vstack([p.bits for p in parts]), chrom,
						   chroms if chroms is not None else parts[0].chroms)

	def unpacked(self):
		"""(n, max_k) boolean matrix of the vectors (True = methylated), padded with False."""
		max_k = int(self.k.max()) if len(self) else 0
		one = np.unpackbits(self.bits, axis=1, count=max(max_k, 1)).astype(bool)
		one[np.arange(one.shape[1])[None, :] >= self.k[:, None]] = False
		return one[:, :max_k]

	def vectors(self):
		"""The vectors as a list of '0101' strings."""
		if not len(self):
			return []
		one = np.unpackbits(self.bits, axis=1)
		chars = np.where(one, ord('1'), ord('0')).astype(np.uint8)
		flat = chars.ravel()
		w = one.shape[1]
		rows = np.repeat(np.arange(len(self)) * w, self.k)
		within = np.arange(int(self.k.sum())) - np.repeat(np.cumsum(self.k) - self.k, self.k)
		text = flat[rows + within].tobytes().decode('ascii')
		offsets = np.cumsum(self.k)
		return [text[a:b] for a, b in zip(np.concatenate([[0], offsets[:-1]]), offsets)]

	def n_methylated(self):
		"""Number of 1s per record (popcount of the packed vectors)."""
		return np.unpackbits(self.bits, axis=1).sum(1).astype(np.int64)

	def factorize(self):
		"""(codes, unique k, unique bits): identical vectors share a code (np.unique on the packed bytes)."""
		key = np.ascontiguousarray(np.hstack([self.k.astype('<u2').view(np.uint8).reshape(-1, 2), self.bits]))
		view = key.view(np.dtype((np.void, key.shape[1]))).ravel()
		uniq, first, codes = np.unique(view, return_index=True, return_inverse=True)
		return codes.ravel().astype(np.int64), self.k[first], self.bits[first]

	def to_lines(self, chrom_name=None):
		"""Text lines (without newline) in mhap format; chrom_name overrides the per-record chromosome."""
		if not len(self):
			return []
		if chrom_name is None:
			if self.chrom is None or self.chroms is None:
				raise ValueError('chrom_name is required when the records carry no chromosome column')
			names = np.asarray(self.chroms, dtype=object)[self.chrom]
		else:
			names = np.full(len(self), chrom_name, dtype=object)
		strands = np.where(self.strand == 1, '-', '+')
		vectors = self.vectors()
		return [f'{c}\t{s}\t{e}\t{v}\t{n}\t{st}' for c, s, e, v, n, st in
				zip(names, self.start.tolist(), self.end.tolist(), vectors, self.count.tolist(), strands)]


def records_from_vectors(start, end, strand, count, vectors, chrom=None, chroms=None):
	"""Build :class:`MhapRecords` from '0101' vector strings (list / object array) and plain columns.

	strand may be '+'/'-' strings or 0/1 integers.
	"""
	vectors = np.asarray(vectors, dtype=object)
	n = len(vectors)
	k = np.fromiter((len(v) for v in vectors), dtype=np.int64, count=n)
	strand = np.asarray(list(strand) if isinstance(strand, str) else strand)
	if strand.dtype.kind in 'USO':
		strand = (strand == '-').astype(np.uint8)
	if n == 0:
		return MhapRecords.empty(chroms=chroms)
	# factorize first: single-cell files have ~10x fewer unique vectors than records
	codes, uniq = _factorize_strings(vectors)
	uk = np.fromiter((len(v) for v in uniq), dtype=np.int64, count=len(uniq))
	nbytes = max(int(np.ceil(uk.max() / 8)), 1)
	flat = np.frombuffer(''.join(uniq.tolist()).encode('ascii'), dtype=np.uint8) == ord('1')
	rows = np.repeat(np.arange(len(uniq)), uk)
	cols = np.arange(int(uk.sum())) - np.repeat(np.cumsum(uk) - uk, uk)
	one = np.zeros((len(uniq), nbytes * 8), dtype=bool)
	one[rows, cols] = flat
	ubits = np.packbits(one, axis=1)
	return MhapRecords(start, end, strand, count, k, ubits[codes], chrom, chroms)


def _factorize_strings(values):
	try:
		import pandas as pd
		codes, uniq = pd.factorize(values)
		return codes.astype(np.int64, copy=False), np.asarray(uniq, dtype=object)
	except ImportError:  # pragma: no cover
		uniq, codes = np.unique(values.astype(str), return_inverse=True)
		return codes.astype(np.int64), uniq.astype(object)


# ---------------------------------------------------------------------------
# block encoding
# ---------------------------------------------------------------------------
def _encode_block(recs, level):
	"""Compressed payload + index fields of one block of records (one chromosome, start sorted)."""
	n = len(recs)
	delta = np.diff(recs.start, prepend=0)
	if n > 1 and delta[1:].min() < 0:
		raise ValueError('records of a block must be sorted by start')
	span = recs.end - recs.start
	if n and span.min() < 0:
		raise ValueError('end must be >= start')
	nb = np.ceil(recs.k / 8).astype(np.int64)
	if n and (nb > recs.nbytes).any():
		raise ValueError('k is larger than the packed vector')
	rows = np.repeat(np.arange(n), nb)
	cols = np.arange(int(nb.sum())) - np.repeat(np.cumsum(nb) - nb, nb)
	streams = [_varint_encode(delta), _varint_encode(span), _varint_encode(recs.count), _varint_encode(recs.k),
			   np.packbits(recs.strand.astype(bool)).tobytes(), recs.bits[rows, cols].tobytes()]
	raw = struct.pack('<I', n) + b''.join(struct.pack('<I', len(s)) + s for s in streams)
	payload = _compress(raw, level)
	return payload, len(raw)


def _decode_block(payload, n):
	raw = _decompress(payload)
	pos = 4
	if struct.unpack_from('<I', raw, 0)[0] != n:
		raise ValueError('block record count does not match the index')
	streams = []
	for _ in range(6):
		size = struct.unpack_from('<I', raw, pos)[0]
		pos += 4
		streams.append(raw[pos:pos + size])
		pos += size
	start = np.cumsum(_varint_decode(streams[0], n).astype(np.int64))
	end = start + _varint_decode(streams[1], n).astype(np.int64)
	count = _varint_decode(streams[2], n).astype(np.int64)
	k = _varint_decode(streams[3], n).astype(np.int64)
	strand = np.unpackbits(np.frombuffer(streams[4], dtype=np.uint8), count=n) if n else np.zeros(0, np.uint8)
	nb = np.ceil(k / 8).astype(np.int64)
	width = int(nb.max()) if n else 1
	bits = np.zeros((n, max(width, 1)), dtype=np.uint8)
	rows = np.repeat(np.arange(n), nb)
	cols = np.arange(int(nb.sum())) - np.repeat(np.cumsum(nb) - nb, nb)
	bits[rows, cols] = np.frombuffer(streams[5], dtype=np.uint8)
	return MhapRecords(start, end, strand, count, k, bits)


# ---------------------------------------------------------------------------
# writer
# ---------------------------------------------------------------------------
class MhbWriter:
	"""Write records chromosome by chromosome (sorted by start within a chromosome) into a .mhb file.

	Parameters
	----------
	output : path
	context : str
		'CG', 'CH' or any label of the site set (stored in the header).
	reference : str
		genome / reference used to define the sites (header, informational).
	message : str
		free text stored in the header.
	chroms : list, optional
		chromosome names in output order; otherwise chromosomes are numbered as they appear.
	block_records : int
		records per block (4096 by default: ~1000 blocks / 40 kB of index for a single-cell CH file; a
		merge task reads whole blocks, so small blocks keep its memory close to records_per_task).
	level : int
		deflate level (isal 0-3 when installed, zlib 1-9 otherwise).
	"""

	def __init__(self, output, context='', reference='', message='', chroms=None,
				 block_records=DEFAULT_BLOCK_RECORDS, level=3, extra=None):
		self.output = os.path.abspath(os.path.expanduser(str(output)))
		os.makedirs(os.path.dirname(self.output) or '.', exist_ok=True)
		self.tmp = self.output + '.tmp'
		self.block_records = int(block_records)
		self.level = level
		self.chroms = list(chroms) if chroms else []
		self._chrom_ids = {c: i for i, c in enumerate(self.chroms)}
		self._buffer = []
		self._buffer_n = 0
		self._cur_chrom = None
		self._last_start = -1
		self._done = set()
		self._index = []
		self._max_span = 0
		self.n_records = 0
		self.n_reads = 0
		self._fh = open(self.tmp, 'wb')
		self._header = {'version': FORMAT_VERSION, 'format': 'mhb', 'context': str(context or ''),
						'reference': str(reference or ''), 'message': str(message or ''),
						'block_records': self.block_records, 'compression': 'zlib',
						'columns': ['start', 'end', 'strand', 'count', 'k', 'bits'],
						'created': time.strftime('%Y-%m-%dT%H:%M:%S')}
		if extra:
			self._header.update(extra)
		self._fh.write(MAGIC + b'\0' * 4)  # header length placeholder; header written at close
		self._fh.write(b'\0' * 65536)  # reserved header space (rewritten at close)
		self._header_space = 65536

	def _chrom_id(self, chrom):
		if chrom not in self._chrom_ids:
			self._chrom_ids[chrom] = len(self.chroms)
			self.chroms.append(chrom)
		return self._chrom_ids[chrom]

	def write(self, chrom, recs):
		"""Append the records of chromosome `chrom` (several calls per chromosome are fine)."""
		if len(recs) == 0:
			return
		if chrom != self._cur_chrom:
			self.flush()
			if chrom in self._done:
				raise ValueError(f'records of {chrom} must be contiguous')
			if self._cur_chrom is not None:
				self._done.add(self._cur_chrom)
			self._cur_chrom = chrom
			self._last_start = -1
		if recs.start[0] < self._last_start or (len(recs) > 1 and np.diff(recs.start).min() < 0):
			raise ValueError(f'{chrom}: records must be sorted by start')
		self._last_start = int(recs.start[-1])
		bs = self.block_records
		pos = 0
		if self._buffer_n:  # complete the pending partial block first
			take = min(bs - self._buffer_n, len(recs))
			self._buffer.append(recs.subset(np.arange(take)))
			self._buffer_n += take
			pos = take
			if self._buffer_n >= bs:
				self.flush()
		# whole blocks straight from the input (linear, no re-concatenation of the remainder)
		while len(recs) - pos >= bs:
			self._write_block(recs.subset(np.arange(pos, pos + bs)))
			pos += bs
		if pos < len(recs):
			self._buffer.append(recs if pos == 0 else recs.subset(np.arange(pos, len(recs))))
			self._buffer_n += len(recs) - pos

	def write_raw_block(self, payload, row, chrom):
		"""Copy an already encoded block (from :meth:`MhbReader.raw_block`) under chromosome name `chrom`."""
		if chrom != self._cur_chrom:
			self.flush()
			if chrom in self._done:
				raise ValueError(f'records of {chrom} must be contiguous')
			if self._cur_chrom is not None:
				self._done.add(self._cur_chrom)
			self._cur_chrom = chrom
			self._last_start = -1
		if int(row['first_start']) < self._last_start:
			raise ValueError(f'{chrom}: blocks must be sorted by start')
		self._last_start = int(row['last_start'])
		row = row.copy()
		row['chrom'] = self._chrom_id(chrom)
		row['offset'] = self._fh.tell()
		self._fh.write(payload)
		self._index.append(row)
		self.n_records += int(row['n'])
		self.n_reads += int(row['total_count'])

	def _write_block(self, recs):
		payload, rsize = _encode_block(recs, self.level)
		row = np.zeros(1, dtype=_INDEX_DTYPE)[0]
		row['chrom'] = self._chrom_id(self._cur_chrom)
		row['n'] = len(recs)
		row['first_start'] = recs.start[0]
		row['last_start'] = recs.start[-1]
		row['max_end'] = recs.end.max()
		row['total_count'] = recs.count.sum()
		row['offset'] = self._fh.tell()
		row['csize'] = len(payload)
		row['rsize'] = rsize
		self._fh.write(payload)
		self._index.append(row)
		self._max_span = max(self._max_span, int((recs.end - recs.start).max()))
		self.n_records += len(recs)
		self.n_reads += int(recs.count.sum())

	def flush(self):
		if self._buffer_n:
			self._write_block(MhapRecords.concat(self._buffer))
		self._buffer, self._buffer_n = [], 0

	def close(self):
		if self._fh is None:
			return
		self.flush()
		index = np.array(self._index, dtype=_INDEX_DTYPE) if self._index else np.zeros(0, dtype=_INDEX_DTYPE)
		index_offset = self._fh.tell()
		self._fh.write(index.tobytes())
		self._fh.write(_TRAILER.pack(index_offset, len(index), self._max_span, INDEX_MAGIC))
		header = dict(self._header, chroms=self.chroms, n_records=self.n_records, n_reads=self.n_reads,
					  n_blocks=len(index), max_span=self._max_span)
		hbytes = json.dumps(header).encode('utf-8')
		if len(hbytes) > self._header_space:  # rewrite the file with a larger header (rare: >60 kB of names)
			self._fh.close()
			self._rewrite_with_header(hbytes, index)
		else:
			self._fh.seek(len(MAGIC))
			self._fh.write(struct.pack('<I', len(hbytes)) + hbytes)
			self._fh.close()
		self._fh = None
		os.replace(self.tmp, self.output)

	def _rewrite_with_header(self, hbytes, index):
		shift = len(hbytes) - self._header_space
		src = self.tmp + '.hdr'
		os.replace(self.tmp, src)
		with open(src, 'rb') as fin, open(self.tmp, 'wb') as fout:
			fout.write(MAGIC + struct.pack('<I', len(hbytes)) + hbytes)
			fin.seek(len(MAGIC) + 4 + self._header_space)
			data_end = int(index['offset'][-1] + index['csize'][-1]) if len(index) else fin.tell()
			while fin.tell() < data_end:
				fout.write(fin.read(min(1 << 24, data_end - fin.tell())))
			index = index.copy()
			index['offset'] += shift
			index_offset = fout.tell()
			fout.write(index.tobytes())
			fout.write(_TRAILER.pack(index_offset, len(index), self._max_span, INDEX_MAGIC))
		os.remove(src)

	def abort(self):
		"""Discard the partially written file."""
		if self._fh is not None:
			self._fh.close()
			self._fh = None
		if os.path.exists(self.tmp):
			os.remove(self.tmp)

	def __enter__(self):
		return self

	def __exit__(self, *exc):
		if exc[0] is None:
			self.close()
		else:
			self.abort()


# ---------------------------------------------------------------------------
# reader
# ---------------------------------------------------------------------------
class MhbReader:
	"""Random access to a .mhb file through its block index."""

	def __init__(self, path):
		self.path = os.path.abspath(os.path.expanduser(str(path)))
		self._fh = open(self.path, 'rb')
		magic = self._fh.read(len(MAGIC))
		if magic != MAGIC:
			raise ValueError(f'{path} is not a .mhb file')
		hlen = struct.unpack('<I', self._fh.read(4))[0]
		self.header = json.loads(self._fh.read(hlen).decode('utf-8'))
		self.chroms = list(self.header.get('chroms', []))
		self._fh.seek(-_TRAILER.size, os.SEEK_END)
		index_offset, n_blocks, self.max_span, imagic = _TRAILER.unpack(self._fh.read(_TRAILER.size))
		if imagic != INDEX_MAGIC:
			raise ValueError(f'{path}: truncated or corrupt (missing index)')
		self._fh.seek(index_offset)
		self.index = np.frombuffer(self._fh.read(n_blocks * _INDEX_DTYPE.itemsize), dtype=_INDEX_DTYPE)
		self._chrom_ids = {c: i for i, c in enumerate(self.chroms)}

	# -- metadata --------------------------------------------------------------------------
	@property
	def context(self):
		return self.header.get('context', '')

	@property
	def n_records(self):
		return int(self.index['n'].sum())

	@property
	def n_reads(self):
		return int(self.index['total_count'].sum())

	def chrom_counts(self):
		"""{chrom: (n records, n reads)} from the index."""
		out = {}
		for c, cid in self._chrom_ids.items():
			m = self.index['chrom'] == cid
			out[c] = (int(self.index['n'][m].sum()), int(self.index['total_count'][m].sum()))
		return out

	def blocks(self, chrom=None, start=None, end=None):
		"""Block indices (into :attr:`index`) of a chromosome, optionally restricted to records whose
		start lies in [start, end] (1-based inclusive); None = all."""
		if chrom is None:
			return np.arange(len(self.index))
		if chrom not in self._chrom_ids:
			return np.zeros(0, dtype=np.int64)
		sel = np.flatnonzero(self.index['chrom'] == self._chrom_ids[chrom])
		if start is not None:
			sel = sel[self.index['last_start'][sel] >= start]
		if end is not None:
			sel = sel[self.index['first_start'][sel] <= end]
		return sel

	# -- block access ----------------------------------------------------------------------
	def raw_block(self, i):
		row = self.index[i]
		self._fh.seek(int(row['offset']))
		return self._fh.read(int(row['csize']))

	def read_block(self, i):
		return _decode_block(self.raw_block(i), int(self.index[i]['n']))

	def read_blocks(self, idx):
		"""Decode several (consecutive or not) blocks into one MhapRecords."""
		idx = np.asarray(idx, dtype=np.int64)
		if len(idx) == 0:
			return MhapRecords.empty()
		parts = []
		# consecutive blocks are read with one read() call
		breaks = np.flatnonzero(np.diff(idx) != 1) + 1
		for run in np.split(idx, breaks):
			first, last = self.index[run[0]], self.index[run[-1]]
			self._fh.seek(int(first['offset']))
			buf = self._fh.read(int(last['offset'] + last['csize'] - first['offset']))
			base = int(first['offset'])
			for i in run:
				row = self.index[i]
				o = int(row['offset']) - base
				parts.append(_decode_block(buf[o:o + int(row['csize'])], int(row['n'])))
		return MhapRecords.concat(parts)

	def read(self, chrom=None):
		"""All records of one chromosome (chrom column = None) or of the file (with a chrom column)."""
		if chrom is not None:
			return self.read_blocks(self.blocks(chrom))
		parts = []
		for c in self.chroms:
			recs = self.read_blocks(self.blocks(c))
			recs.chrom = np.full(len(recs), self._chrom_ids[c], dtype=np.int32)
			parts.append(recs)
		return MhapRecords.concat(parts, chroms=self.chroms)

	def fetch(self, chrom, start, end):
		"""Records overlapping the 0-based half-open region [start, end), as ``tabix`` would return them
		for ``chrom:start-end``."""
		recs = self.read_blocks(self.blocks(chrom, start=start + 1 - self.max_span, end=end))
		if not len(recs):
			return recs
		return recs.subset((recs.start <= end) & (recs.end >= start + 1))

	def iter_chroms(self):
		for c in self.chroms:
			yield c, self.read(c)

	def close(self):
		if self._fh is not None:
			self._fh.close()
			self._fh = None

	def __enter__(self):
		return self

	def __exit__(self, *exc):
		self.close()

	def __repr__(self):
		return (f'MhbReader({self.path!r}, context={self.context!r}, chroms={len(self.chroms)}, '
				f'records={self.n_records}, reads={self.n_reads})')


def count_reads(path):
	"""Total number of reads (sum of the count column) of a .mhb (from the index) or .mhap(.gz) file."""
	path = os.path.expanduser(str(path))
	if path.endswith(MHB_EXT):
		with MhbReader(path) as r:
			return r.n_reads
	_, _, recs = read_mhap(path)
	return recs.n_reads


# ---------------------------------------------------------------------------
# text mhap I/O and conversion
# ---------------------------------------------------------------------------
_MHAP_COLUMNS = ['chrom', 'start', 'end', 'vector', 'count', 'strand']


def _records_from_table(tb):
	"""pyarrow table of the 6 mhap columns -> (chroms, chrom codes, MhapRecords); empty vectors dropped."""
	import pyarrow.compute as pcc
	vec = pcc.fill_null(tb.column('vector'), '')
	keep = pcc.greater(pcc.utf8_length(vec), 0)
	if not pcc.all(keep).as_py():
		tb = tb.filter(keep)
	if tb.num_rows == 0:
		return [], np.zeros(0, np.int32), MhapRecords.empty()
	chrom = tb.column('chrom').combine_chunks().dictionary_encode()
	chroms = chrom.dictionary.to_pylist()
	chrom_codes = chrom.indices.to_numpy().astype(np.int32, copy=False)
	vectors = tb.column('vector').to_numpy(zero_copy_only=False)
	strand = tb.column('strand').to_numpy(zero_copy_only=False)
	start, end, count = (tb.column(c).to_numpy() for c in ('start', 'end', 'count'))
	recs = records_from_vectors(start, end, strand, count, vectors, chrom=chrom_codes, chroms=chroms)
	return chroms, chrom_codes, recs


def _records_from_frame(df):
	df = df.loc[df.vector.notna() & (df.vector != '')]
	if len(df) == 0:
		return [], np.zeros(0, np.int32), MhapRecords.empty()
	chrom_codes, chroms = _factorize_strings(df.chrom.values)
	chrom_codes = chrom_codes.astype(np.int32)
	recs = records_from_vectors(df.start.values, df.end.values, df.strand.values, df['count'].values,
								df.vector.values, chrom=chrom_codes, chroms=list(chroms))
	return list(chroms), chrom_codes, recs


_TEXT_BLOCK_BYTES = 64 << 20   # text parsed per batch when streaming (~1M CH records, ~500 MB peak)


def iter_mhap_batches(path, block_bytes=_TEXT_BLOCK_BYTES):
	"""Stream a text .mhap(.gz) file in batches of ~block_bytes of text: yields (chroms, chrom codes,
	MhapRecords) per batch in file order, so the peak memory is independent of the file size.

	pyarrow.csv.open_csv over an isal / gzip stream when pyarrow is installed, pandas chunks otherwise.
	"""
	path = os.path.expanduser(str(path))
	opener = (_fast_gzip if _fast_gzip is not None else gzip).open if path.endswith('.gz') else open
	try:
		import pyarrow as pa
		import pyarrow.csv as pc
	except ImportError:
		pa = None
	if pa is not None:
		with opener(path, 'rb') as fh:
			try:
				reader = pc.open_csv(
					pa.PythonFile(fh, mode='r'),
					read_options=pc.ReadOptions(column_names=_MHAP_COLUMNS, use_threads=False,
												block_size=int(block_bytes)),
					parse_options=pc.ParseOptions(delimiter='\t'),
					convert_options=pc.ConvertOptions(
						column_types={'chrom': pa.string(), 'start': pa.int64(), 'end': pa.int64(),
									  'vector': pa.string(), 'count': pa.int64(), 'strand': pa.string()},
						strings_can_be_null=False))
			except pa.ArrowInvalid as e:
				if 'Empty CSV file' in str(e):
					return
				raise
			for batch in reader:
				if batch.num_rows:
					yield _records_from_table(pa.Table.from_batches([batch]))
		return
	import pandas as pd
	with opener(path, 'rb') as fh:
		for df in pd.read_csv(fh, sep='\t', header=None, usecols=range(6), names=_MHAP_COLUMNS,
							  dtype={'chrom': str, 'start': np.int64, 'end': np.int64, 'vector': str,
									 'count': np.int64, 'strand': str}, chunksize=max(block_bytes // 64, 1000)):
			if len(df):
				yield _records_from_frame(df)


def read_mhap(path):
	"""Load a whole text .mhap(.gz) file: (chroms, chrom codes, MhapRecords) in file order.

	Uses pyarrow.csv when available (3x faster than pandas), pandas otherwise. Empty vectors are dropped.
	Memory is ~35 bytes per record on top of the text; use :func:`iter_mhap_batches` for streaming.
	"""
	raw = _open_text(path)
	if not raw or raw.isspace():
		return [], np.zeros(0, np.int32), MhapRecords.empty()
	try:
		import pyarrow as pa
		import pyarrow.csv as pc
		tb = pc.read_csv(
			pa.py_buffer(raw),
			read_options=pc.ReadOptions(column_names=_MHAP_COLUMNS, use_threads=False),
			parse_options=pc.ParseOptions(delimiter='\t'),
			convert_options=pc.ConvertOptions(
				column_types={'chrom': pa.string(), 'start': pa.int64(), 'end': pa.int64(), 'vector': pa.string(),
							  'count': pa.int64(), 'strand': pa.string()}, strings_can_be_null=False))
		return _records_from_table(tb)
	except ImportError:
		import pandas as pd
		df = pd.read_csv(io.BytesIO(raw), sep='\t', header=None, usecols=range(6), names=_MHAP_COLUMNS,
						 dtype={'chrom': str, 'start': np.int64, 'end': np.int64, 'vector': str, 'count': np.int64,
								'strand': str})
		return _records_from_frame(df)


def _context_from_name(path):
	name = os.path.basename(path)
	for ctx in ('CG', 'CH'):
		if f'.{ctx}.' in name:
			return ctx
	return ''


def _default_output(path, strip_exts, new_ext, outdir=None):
	name = os.path.basename(path)
	for ext in strip_exts:
		if name.endswith(ext):
			name = name[:-len(ext)]
			break
	directory = os.path.expanduser(str(outdir)) if outdir else os.path.dirname(path)
	if outdir:
		os.makedirs(directory, exist_ok=True)
	return os.path.join(directory, name + new_ext)


def mhap_to_mhb(mhap_path, output=None, context=None, reference='', message='', chroms=None,
				block_records=DEFAULT_BLOCK_RECORDS, level=3, outdir=None):
	"""Convert a text .mhap(.gz) file to .mhb (record order is kept; it must be sorted by start within
	each chromosome, as tabix-indexed files are). output defaults to the input name with .mhb, beside
	the input or in `outdir`. Returns the output path."""
	mhap_path = os.path.expanduser(str(mhap_path))
	if output is None:
		output = _default_output(mhap_path, ('.mhap.gz', '.mhap'), MHB_EXT, outdir)
	if context is None:
		context = _context_from_name(mhap_path)
	# streamed batch by batch (~64 MB of text each) so that the peak memory does not grow with the cell
	with MhbWriter(output, context=context, reference=reference, message=message, chroms=chroms,
				   block_records=block_records, level=level, extra={'source': os.path.basename(mhap_path)}) as w:
		for batch_chroms, codes, recs in iter_mhap_batches(mhap_path):
			# chromosomes appear in file order and are contiguous in a sorted mhap file
			for ci in np.unique(codes) if len(codes) else []:
				w.write(batch_chroms[ci], recs.subset(codes == ci))
	return output


def _convert_one(task):
	"""Worker of :func:`convert_many`: (path, output, kw) -> (path, output, seconds, out bytes, max RSS bytes)."""
	import resource
	t0 = time.time()
	path, output, kw = task
	out = mhap_to_mhb(path, output, **kw)
	rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
	return path, out, time.time() - t0, os.path.getsize(out), rss


# peak RSS of one conversion: ~0.9 GB for the largest single-cell CH file (streamed in 64 MB text batches)
_CONVERT_WORKER_BYTES = 1 << 30


def convert_many(files, outdir=None, jobs=8, max_mem=None, overwrite=False, log=None, verbose=True, **kw):
	"""Convert many text .mhap(.gz) files to .mhb in parallel, resumably.

	- finished outputs are skipped unless overwrite (the writer builds ``<out>.tmp`` and renames it at the
	  end, so an interrupted run never leaves a truncated .mhb behind);
	- the number of workers is capped so that jobs x ~1 GB fits in `max_mem` (default 80 % of the
	  free / cgroup memory) and tasks are submitted through a sliding window;
	- one progress line per file goes to stderr (and, with `log`, to a TSV: file, output, seconds, output
	  bytes, worker max RSS); a worker killed by the kernel (OOM) aborts the run with the names of the
	  files that were in flight instead of hanging.
	"""
	from ._mem import cap_workers, make_pool, fmt_bytes
	from concurrent.futures.process import BrokenProcessPool
	from collections import deque
	files = [os.path.expanduser(str(f)) for f in files]
	tasks = []
	skipped = 0
	for f in files:
		out = _default_output(f, ('.mhap.gz', '.mhap'), MHB_EXT, outdir)
		if not overwrite and os.path.exists(out):
			skipped += 1
			continue
		tasks.append((f, out, kw))
	# largest files first: their memory peak is seen early and the tail of the run is short
	tasks.sort(key=lambda t: -os.path.getsize(t[0]))
	n_workers = cap_workers(max(1, min(int(jobs), max(len(tasks), 1))), _CONVERT_WORKER_BYTES, max_mem=max_mem,
							what='conversion')
	if verbose:
		print(f'[to_mhb] {len(tasks)} files to convert ({skipped} finished ones skipped), {n_workers} workers, '
			  f'~{fmt_bytes(_CONVERT_WORKER_BYTES)} per worker', file=sys.stderr, flush=True)
	log_fh = None
	if log:
		new = not os.path.exists(log)
		log_fh = open(log, 'a')
		if new:
			log_fh.write('file\toutput\tseconds\tout_bytes\tworker_max_rss\tfinished\n')

	def record(result, i):
		path, out, sec, size, rss = result
		if verbose:
			print(f'[to_mhb] {i}/{len(tasks)} {os.path.basename(out)} {sec:.1f}s {fmt_bytes(size)} '
				  f'(worker rss {fmt_bytes(rss)})', file=sys.stderr, flush=True)
		if log_fh:
			log_fh.write(f'{path}\t{out}\t{sec:.1f}\t{size}\t{rss}\t{time.strftime("%Y-%m-%d %H:%M:%S")}\n')
			log_fh.flush()
		print(out, flush=True)

	outputs = []
	t0 = time.time()
	try:
		if n_workers == 1:
			for i, task in enumerate(tasks, 1):
				result = _convert_one(task)
				record(result, i)
				outputs.append(result[1])
		else:
			pool = make_pool(n_workers)
			pending = deque()
			todo = iter(tasks)
			done = 0
			try:
				while True:
					while len(pending) < 2 * n_workers:
						task = next(todo, None)
						if task is None:
							break
						pending.append((task, pool.submit(_convert_one, task)))
					if not pending:
						break
					task, fut = pending.popleft()
					try:
						result = fut.result()
					except BrokenProcessPool:
						in_flight = [os.path.basename(t[0]) for t, _ in [(task, fut)] + list(pending)][:2 * n_workers]
						print(f'[to_mhb] a worker was killed (out of memory?) while converting one of: '
							  f'{", ".join(in_flight)}; finished files are kept, rerun to resume with fewer '
							  f'--jobs or a smaller --max_mem', file=sys.stderr, flush=True)
						if log_fh:
							log_fh.close()
						sys.stdout.flush()
						# the broken executor cannot always be shut down (feeder thread blocked on dead
						# workers), so leave without joining it
						os._exit(1)
					done += 1
					record(result, done)
					outputs.append(result[1])
			finally:
				pool.shutdown(wait=True, cancel_futures=True)
	finally:
		if log_fh:
			log_fh.close()
	if verbose:
		print(f'[to_mhb] done: {len(outputs)} files in {time.time() - t0:.0f} s', file=sys.stderr, flush=True)
	return outputs


def mhb_to_mhap(mhb_path, output=None, tabix=True, outdir=None):
	"""Convert a .mhb file back to bgzipped text .mhap.gz (+ .tbi when tabix=True). output defaults to
	the input name with .mhap.gz, beside the input or in `outdir`. Returns the output path."""
	import pysam
	mhb_path = os.path.expanduser(str(mhb_path))
	if output is None:
		output = _default_output(mhb_path, (MHB_EXT,), '.mhap.gz', outdir)
	output = os.path.expanduser(str(output))
	if not output.endswith('.gz'):
		output += '.gz'
	plain = output[:-3] + '.tmp'
	with MhbReader(mhb_path) as r, open(plain, 'w') as f:
		for chrom in r.chroms:
			for i in r.blocks(chrom):
				lines = r.read_block(i).to_lines(chrom)
				if lines:
					f.write('\n'.join(lines) + '\n')
	pysam.tabix_compress(plain, output, force=True)
	os.remove(plain)
	if tabix:
		pysam.tabix_index(output, seq_col=0, start_col=1, end_col=2, zerobased=False, force=True)
	return output


def open_mhap(path):
	"""(chroms, MhapRecords with chrom column) of a .mhb or text .mhap(.gz) file."""
	path = os.path.expanduser(str(path))
	if path.endswith(MHB_EXT):
		with MhbReader(path) as r:
			return list(r.chroms), r.read()
	chroms, codes, recs = read_mhap(path)
	return chroms, recs


def list_inputs(mhap_path, exts=MHAP_EXTS):
	"""Expand a glob / directory / comma separated list / list of paths into sorted mhap or mhb files."""
	if isinstance(mhap_path, (list, tuple)):
		out = []
		for p in mhap_path:
			out.extend(list_inputs(p, exts))
		return out
	path = os.path.expanduser(str(mhap_path))
	if ',' in path and not os.path.exists(path):
		return list_inputs(path.split(','), exts)
	if os.path.isdir(path):
		files = [f for f in os.listdir(path) if f.endswith(exts)]
		return sorted(os.path.join(path, f) for f in files)
	if path.endswith(('.list', '.txt')) and os.path.exists(path):
		with open(path) as f:
			return list_inputs([line.strip() for line in f if line.strip() and not line.startswith('#')], exts)
	if '*' in path or '?' in path:
		return sorted(glob.glob(path, recursive=True))
	return [path]


def cell_name(path):
	"""Basename without .CG/.CH and .mhap.gz / .mhb."""
	name = os.path.basename(path)
	for ext in ('.mhap.gz', '.mhap', MHB_EXT):
		if name.endswith(ext):
			name = name[:-len(ext)]
			break
	for ctx in ('.CG', '.CH'):
		if name.endswith(ctx):
			name = name[:-len(ctx)]
	return name


# ---------------------------------------------------------------------------
# grouping (pseudobulk merge)
# ---------------------------------------------------------------------------
_P1 = np.uint64(0x9E3779B97F4A7C15)
_P2 = np.uint64(0xC2B2AE3D27D4EB4F)
_P3 = np.uint64(0x165667B19E3779F9)


def _record_hash(recs):
	"""64-bit hash of (span, strand, k, bits) per record (start is kept as a separate sort key)."""
	n = len(recs)
	with np.errstate(over='ignore'):
		h = (recs.end - recs.start).astype(np.uint64) * _P1
		h ^= (recs.strand.astype(np.uint64) + np.uint64(1)) * _P2
		h ^= recs.k.astype(np.uint64) * _P3
		nb = recs.nbytes
		pad = (-nb) % 8
		bits = recs.bits if pad == 0 else np.hstack([recs.bits, np.zeros((n, pad), np.uint8)])
		words = np.ascontiguousarray(bits).view('<u8').reshape(n, -1)
		for j in range(words.shape[1]):
			h = (h ^ words[:, j]) * _P1
			h ^= h >> np.uint64(29)
	return h


def group_records(recs):
	"""Sum the counts of identical records (same start, end, strand, vector); result sorted by start
	(ties in a deterministic hash order)."""
	n = len(recs)
	if n <= 1:
		return recs
	h = _record_hash(recs)
	order = np.lexsort((h, recs.start))
	s, e, st, k = recs.start[order], recs.end[order], recs.strand[order], recs.k[order]
	b, hh = recs.bits[order], h[order]
	new = np.empty(n, dtype=bool)
	new[0] = True
	new[1:] = (s[1:] != s[:-1]) | (hh[1:] != hh[:-1]) | (e[1:] != e[:-1]) | (st[1:] != st[:-1]) | (k[1:] != k[:-1])
	new[1:] |= np.any(b[1:] != b[:-1], axis=1)
	first = np.flatnonzero(new)
	counts = np.add.reduceat(recs.count[order], first)
	return MhapRecords(s[first], e[first], st[first], counts, k[first], b[first])


def _plan_windows(block_rows, records_per_task):
	"""Split the start axis of one chromosome into windows holding ~records_per_task records.

	block_rows: array with fields first_start, n (all files). Returns [(w0, w1)] with w1 exclusive
	(last one open ended)."""
	order = np.argsort(block_rows['first_start'], kind='stable')
	starts = block_rows['first_start'][order].astype(np.int64)
	cum = np.cumsum(block_rows['n'][order].astype(np.int64))
	total = int(cum[-1]) if len(cum) else 0
	n_win = max(1, int(np.ceil(total / records_per_task)))
	cuts = [0]
	for t in range(1, n_win):
		j = int(np.searchsorted(cum, t * total / n_win))
		if j < len(starts) and int(starts[j]) > cuts[-1]:
			cuts.append(int(starts[j]))
	windows = [(cuts[i], cuts[i + 1] if i + 1 < len(cuts) else None) for i in range(len(cuts))]
	return windows


def _merge_task(args):
	chrom, w0, w1, sources, part_path, level, block_records = args
	parts = []
	for path, offsets, csizes, ns in sources:
		with open(path, 'rb') as fh:
			# consecutive blocks are read in one call; every block is filtered to the window right after
			# decoding so that the memory stays close to the records of the window
			j = 0
			while j < len(offsets):
				k = j
				while k + 1 < len(offsets) and offsets[k + 1] == offsets[k] + csizes[k]:
					k += 1
				fh.seek(int(offsets[j]))
				buf = fh.read(int(offsets[k] + csizes[k] - offsets[j]))
				base = int(offsets[j])
				for t in range(j, k + 1):
					o = int(offsets[t]) - base
					blk = _decode_block(buf[o:o + int(csizes[t])], int(ns[t]))
					keep = blk.start >= w0
					if w1 is not None:
						keep &= blk.start < w1
					if keep.all():
						parts.append(blk)
					elif keep.any():
						parts.append(blk.subset(keep))
				j = k + 1
	recs = group_records(MhapRecords.concat(parts))
	del parts
	rows = []
	with open(part_path, 'wb') as out:
		for a in range(0, len(recs), block_records):
			blk = recs.subset(np.arange(a, min(a + block_records, len(recs))))
			payload, rsize = _encode_block(blk, level)
			row = np.zeros(1, dtype=_INDEX_DTYPE)[0]
			row['n'] = len(blk)
			row['first_start'] = blk.start[0]
			row['last_start'] = blk.start[-1]
			row['max_end'] = blk.end.max()
			row['total_count'] = blk.count.sum()
			row['offset'] = out.tell()
			row['csize'] = len(payload)
			row['rsize'] = rsize
			out.write(payload)
			rows.append(row)
	return chrom, len(recs), np.array(rows, dtype=_INDEX_DTYPE) if rows else np.zeros(0, dtype=_INDEX_DTYPE)


_MERGE_BYTES_PER_RECORD = 200   # decoded columns + hash + sort permutation + grouped copy


def merge_mhb(inputs, output, cpu=8, records_per_task=10_000_000, max_mem=None, chroms=None, context=None,
			  message='', level=3, block_records=DEFAULT_BLOCK_RECORDS, tmp_dir=None, verbose=True):
	"""Merge many .mhb files into one pseudobulk .mhb: identical records (chrom, start, end, strand,
	vector) are summed over the count column.

	Work is split into (chromosome, start window) tasks of ~records_per_task records, read directly
	through the block indices of the inputs (no global sort, no text), so time is linear in the data.
	A task holds ~200 bytes x records_per_task (10M records -> ~2 GB) plus the blocks straddling its
	window; the number of parallel workers is capped so that this fits in `max_mem` (default: 80 % of
	the free / cgroup memory).

	Parameters
	----------
	inputs : glob / directory / list / list file (.list, .txt) of .mhb files.
	output : .mhb path.
	cpu : worker processes (upper bound, see max_mem).
	records_per_task : records per task; lower it to reduce the memory per worker.
	max_mem : memory budget for all workers ('100G', bytes or None = detected).
	chroms : output chromosome order (default: the order of the first input, then new ones as seen).
	context, message : header fields (default: context of the first input).
	"""
	from ._mem import cap_workers, make_pool, bounded_map, fmt_bytes
	from concurrent.futures.process import BrokenProcessPool
	files = list_inputs(inputs, exts=(MHB_EXT,))
	if not files:
		raise FileNotFoundError(f'no .mhb file matches {inputs}')
	output = os.path.abspath(os.path.expanduser(str(output)))
	t0 = time.time()
	indices, headers = [], []
	for f in files:
		with MhbReader(f) as r:
			indices.append((r.chroms, r.index))
			headers.append(r.header)
	if context is None:
		context = headers[0].get('context', '')
	if chroms is None:
		chroms = []
		seen = set()
		for cs, _ in indices:
			for c in cs:
				if c not in seen:
					seen.add(c)
					chroms.append(c)
	tmp_dir = tmp_dir or (output + '.tmpdir')
	os.makedirs(tmp_dir, exist_ok=True)
	tasks = []
	max_task_records = 0
	for chrom in chroms:
		per_file = []
		for f, (cs, index) in zip(files, indices):
			if chrom not in cs:
				continue
			rows = index[index['chrom'] == cs.index(chrom)]
			if len(rows):
				per_file.append((f, rows))
		if not per_file:
			continue
		all_rows = np.concatenate([rows for _, rows in per_file])
		for w0, w1 in _plan_windows(all_rows, records_per_task):
			sources = []
			n_read = 0
			for f, rows in per_file:
				m = rows['last_start'] >= w0
				if w1 is not None:
					m &= rows['first_start'] < w1
				if m.any():
					sources.append((f, rows['offset'][m].copy(), rows['csize'][m].copy(), rows['n'][m].copy()))
					n_read += int(rows['n'][m].sum())
			max_task_records = max(max_task_records, n_read)
			part = os.path.join(tmp_dir, f'part_{len(tasks):06d}.bin')
			tasks.append((chrom, w0, w1, sources, part, level, block_records))
	total = sum(int(idx['n'].sum()) for _, idx in indices)
	# a task decodes every block overlapping its window (max_task_records), then keeps ~records_per_task
	est_task_bytes = max(max_task_records, 1) * _MERGE_BYTES_PER_RECORD
	n_workers = cap_workers(min(int(cpu), max(len(tasks), 1)), est_task_bytes, max_mem=max_mem, what='merge task')
	if verbose:
		print(f'[merge_mhb] {len(files)} files, {total:,} records, {len(chroms)} chromosomes, {len(tasks)} tasks '
			  f'(~{fmt_bytes(est_task_bytes)} each), {n_workers} workers', flush=True)
	try:
		if n_workers > 1:
			with make_pool(n_workers) as pool:
				results = list(bounded_map(pool, _merge_task, tasks, 2 * n_workers))
		else:
			results = [_merge_task(t) for t in tasks]
	except BrokenProcessPool as e:
		raise RuntimeError('a merge worker died (killed by the kernel for memory?); lower records_per_task or '
						   'max_mem / cpu and rerun') from e
	extra = {'source': f'merge_mhb of {len(files)} files', 'n_inputs': len(files)}
	with MhbWriter(output, context=context, reference=headers[0].get('reference', ''), message=message,
				   chroms=chroms, block_records=block_records, level=level, extra=extra) as w:
		for (chrom, _, _, _, part, _, _), (_, _, rows) in zip(tasks, results):
			if len(rows):
				with open(part, 'rb') as fh:
					for row in rows:
						fh.seek(int(row['offset']))
						w.write_raw_block(fh.read(int(row['csize'])), row, chrom)
			if os.path.exists(part):
				os.remove(part)
	try:
		os.rmdir(tmp_dir)
	except OSError:
		pass
	if verbose:
		print(f'[merge_mhb] wrote {output}: {w.n_records:,} records, {w.n_reads:,} reads, '
			  f'{time.time() - t0:.0f} s', flush=True)
	return output


# ---------------------------------------------------------------------------
# downsampling
# ---------------------------------------------------------------------------
def downsample_mhb(path, n_reads, seed=0, output=None, level=3, verbose=True):
	"""Downsample a .mhb file to exactly n_reads reads (sum of counts), drawing reads without
	replacement (multivariate hypergeometric over the records: the same distribution as thinning the
	records one by one). Files with <= n_reads reads are copied unchanged. output=None overwrites
	`path`."""
	import shutil
	path = os.path.abspath(os.path.expanduser(str(path)))
	n_reads = int(n_reads)
	dest = path if output is None else os.path.abspath(os.path.expanduser(str(output)))
	rng = np.random.default_rng(seed)
	# the block-level draws can involve populations > 1e9 reads (pseudobulks), which only the legacy
	# RandomState hypergeometric supports; the within-block draws stay with the Generator
	legacy = np.random.RandomState(seed)
	with MhbReader(path) as r:
		total = r.n_reads
		if total <= n_reads:
			if verbose:
				print(f'{path}: total reads {total} <= target {n_reads}, skip downsampling.')
			if dest != path:
				shutil.copy(path, dest)
			return dest
		remaining_total, remaining_target = total, n_reads
		hdr = {k: v for k, v in r.header.items() if k not in ('chroms', 'n_records', 'n_reads', 'n_blocks',
																  'max_span', 'created')}
		hdr['downsampled_from'] = total
		hdr['downsample_seed'] = seed
		with MhbWriter(dest + '.downsample', context=r.context, reference=r.header.get('reference', ''),
					   message=r.header.get('message', ''), chroms=r.chroms, block_records=r.header.get(
					'block_records', DEFAULT_BLOCK_RECORDS), level=level, extra=hdr) as w:
			for chrom in r.chroms:
				for i in r.blocks(chrom):
					s = int(r.index[i]['total_count'])
					if remaining_target <= 0:
						take = 0
					elif remaining_target >= remaining_total:
						take = s
					else:
						take = int(legacy.hypergeometric(s, remaining_total - s, remaining_target))
					remaining_total -= s
					remaining_target -= take
					if take <= 0:
						continue
					recs = r.read_block(i)
					new = rng.multivariate_hypergeometric(recs.count, take) if take < s else recs.count
					keep = new > 0
					sub = recs.subset(keep)
					sub.count = np.asarray(new[keep], dtype=np.int64)
					w.write(chrom, sub)
	os.replace(dest + '.downsample', dest)
	if verbose:
		print(f'{path}: downsampled {total} -> {n_reads} reads (seed={seed}), wrote {dest}')
	return dest


def mhb_info(path):
	"""Header and per-chromosome counts of a .mhb file as a dict."""
	with MhbReader(path) as r:
		return {'path': r.path, 'header': r.header, 'n_records': r.n_records, 'n_reads': r.n_reads,
				'max_span': r.max_span, 'chroms': r.chrom_counts()}


def view_mhb(path, region=None, out=None):
	"""Print a .mhb file (or a region 'chr1:1000-2000', 1-based inclusive like tabix) as mhap text."""
	out = out or sys.stdout
	with MhbReader(path) as r:
		if region is None:
			for chrom in r.chroms:
				for i in r.blocks(chrom):
					lines = r.read_block(i).to_lines(chrom)
					if lines:
						out.write('\n'.join(lines) + '\n')
		else:
			chrom, span = region.split(':')
			start, end = span.replace(',', '').split('-')
			recs = r.fetch(chrom, int(start) - 1, int(end))
			lines = recs.to_lines(chrom)
			if lines:
				out.write('\n'.join(lines) + '\n')


# ---------------------------------------------------------------------------
# reference sites (czip build_ref .cz) and methylation calling: mhb -> cz
# ---------------------------------------------------------------------------
def parse_region(region):
	"""'chr1:1,000-2,000' -> ('chr1', 1000, 2000) (1-based inclusive, as tabix / samtools)."""
	chrom, span = str(region).split(':')
	start, end = span.replace(',', '').split('-')
	return chrom, int(start), int(end)


class ReferenceSites:
	"""The cytosine sites of a reference ``.cz`` (``czip build_ref``: columns pos, strand, context, one
	chunk per chromosome), grouped as the site lists used by mhap files:

	- ``('CG', '+')`` / ``('CG', '-')``: top-strand C of every CpG; the record positions of both strands
	  point to this C, the ``-`` strand reads are counted on the bottom-strand C (reference row + 1);
	- ``('CH', '+')``: top-strand C followed by A / C / T; ``('CH', '-')``: bottom-strand C followed by
	  A / C / T (recorded at its own position, the G of the top strand).
	"""

	def __init__(self, reference_cz):
		from .cz import Reader
		self.path = os.path.expanduser(str(reference_cz))
		self.reader = Reader(self.path)
		cols = self.reader.header['columns']
		if not {'pos', 'strand', 'context'} <= set(cols):
			raise ValueError(f'{reference_cz} must have pos, strand and context columns (czip build_ref)')
		self._cols = {c: f'f{i}' for i, c in enumerate(cols)}
		self.chroms = [dim[-1] for dim in self.reader.chunk_key2offset]
		self._cache = {}

	def table(self, chrom):
		"""pos (int64), plus (bool) and second base (uint8) of every cytosine of `chrom`."""
		if chrom in self._cache:
			return self._cache[chrom]
		arr = self.reader.chunk2numpy((chrom,))
		pos = arr[self._cols['pos']].astype(np.int64)
		plus = arr[self._cols['strand']].view('S1') == b'+'
		ctx = arr[self._cols['context']].view('S3')
		second = np.frombuffer(ctx.tobytes(), dtype=np.uint8).reshape(-1, 3)[:, 1].copy()
		tab = {'n': len(pos), 'pos': pos, 'plus': plus.ravel(), 'second': second}
		is_ch = (second == ord('A')) | (second == ord('C')) | (second == ord('T'))
		cg_top = np.flatnonzero(tab['plus'] & (second == ord('G')))
		# the bottom-strand C of a CpG is the next reference row (pos + 1, strand -)
		ok = (cg_top + 1 < len(pos))
		ok[ok] = (pos[cg_top[ok] + 1] == pos[cg_top[ok]] + 1) & ~tab['plus'][cg_top[ok] + 1]
		ch_top = np.flatnonzero(tab['plus'] & is_ch)
		ch_bot = np.flatnonzero(~tab['plus'] & is_ch)
		tab['sites'] = {('CG', '+'): (cg_top, pos[cg_top]), ('CG', '-'): (cg_top[ok] + 1, pos[cg_top[ok]]),
						('CH', '+'): (ch_top, pos[ch_top]), ('CH', '-'): (ch_bot, pos[ch_bot])}
		self._cache = {chrom: tab}  # one chromosome at a time
		return tab

	def sites(self, chrom, context, strand):
		"""(reference rows, mhap record positions) of the site list (context 'CG' / 'CH', strand '+' / '-')."""
		if context not in ('CG', 'CH'):
			raise ValueError(f"context must be 'CG' or 'CH', got {context!r}")
		return self.table(chrom)['sites'][(context, strand)]

	def region_positions(self, chrom, start, end, context, strand='+'):
		"""Positions (as recorded in mhap files) of the sites of `context` / `strand` in [start, end]
		(1-based inclusive), without loading the whole chromosome."""
		arr = self.reader.query_numpy((chrom,), start, end + 1)
		pos = arr[self._cols['pos']].astype(np.int64)
		plus = (arr[self._cols['strand']].view('S1') == b'+').ravel()
		second = np.frombuffer(arr[self._cols['context']].view('S3').tobytes(), dtype=np.uint8).reshape(-1, 3)[:, 1]
		if context == 'CG':
			return pos[plus & (second == ord('G')) & (pos <= end)]
		is_ch = (second == ord('A')) | (second == ord('C')) | (second == ord('T'))
		return pos[(plus if strand == '+' else ~plus) & is_ch & (pos <= end)]

	def close(self):
		self.reader.close()


def _site_indices(recs, site_pos):
	"""Index of the first site of every record in `site_pos`; invalid records (start / end not on the
	site list) get -1."""
	i0 = np.searchsorted(site_pos, recs.start)
	last = i0 + recs.k - 1
	ok = (i0 < len(site_pos)) & (last < len(site_pos))
	ok[ok] = (site_pos[i0[ok]] == recs.start[ok]) & (site_pos[last[ok]] == recs.end[ok])
	return np.where(ok, i0, -1), ok


def mhb_to_cz(output, reference_cz, cg_mhb=None, ch_mhb=None, count_fmt='B', chroms=None, message=None,
			  verbose=True):
	"""Call per-site methylation from .mhb haplotypes and write a ``.cz`` in ``mode='mc_cov'`` (the layout
	of ``czip bam_to_cz --mode mc_cov``: columns mc, cov aligned one-to-one with the rows of
	`reference_cz`, one chunk per chromosome).

	Every site of a record contributes ``count`` to cov and ``count * bit`` to mc. CpG reads of the
	``-`` strand are counted on the bottom-strand C (position + 1), CH reads on their own strand, so
	the result is strand-resolved like an ALLC / bam_to_cz file. Records whose start / end are not
	consecutive sites of the reference (other reference than the one used for mapping) are skipped and
	counted in the returned stats.

	Differences from ``bam_to_cz`` / ALLCools on the same BAM: ``bam_to_cz`` (like ``samtools mpileup``
	without ``-A``) drops "orphan" reads, i.e. paired reads without the proper-pair flag, which are
	frequent in m3C data (split / chimeric fragments), whereas ``bam2mhap`` keeps every alignment with
	MAPQ >= 10, so the coverage here is ~25-35 % higher on snm3C cells (verified against a per-site
	pileup of the BAM). mhap calls additionally skip bases with a broken trinucleotide context on the
	read (SNP / misalignment) and, for CpG, fragments with a sequenced site without a call; the mhap
	files hold only CpG and CH sites (CN / CNN cytosines stay 0 / 0).

	Parameters
	----------
	output : .cz path
	reference_cz : reference .cz built with ``czip build_ref`` from the mapping genome
	cg_mhb, ch_mhb : paths of the CG and / or CH .mhb of one cell (or pseudobulk)
	count_fmt : 'B' (uint8, values clipped to 255), 'H', 'I' or 'Q'
	chroms : list / comma separated str / chrom size file; default: every chromosome of the reference
	message : header message (default: the reference path, as bam_to_cz)

	Returns
	-------
	dict of counts (sites covered, records used / skipped per context)
	"""
	from .cz import Writer
	if cg_mhb is None and ch_mhb is None:
		raise ValueError('cg_mhb and / or ch_mhb is required')
	fmt_max = {'B': 0xFF, 'H': 0xFFFF, 'I': 0xFFFFFFFF, 'Q': 0xFFFFFFFFFFFFFFFF}
	if count_fmt not in fmt_max:
		raise ValueError(f"count_fmt must be one of {list(fmt_max)}, got {count_fmt!r}")
	np_fmt = {'B': np.uint8, 'H': np.uint16, 'I': np.uint32, 'Q': np.uint64}[count_fmt]
	ref = ReferenceSites(reference_cz)
	readers = {}
	for ctx, path in (('CG', cg_mhb), ('CH', ch_mhb)):
		if path is not None:
			readers[ctx] = MhbReader(path)
	keep = _parse_chrom_list(chroms)
	write_chroms = [c for c in ref.chroms if keep is None or c in keep]
	output = os.path.abspath(os.path.expanduser(str(output)))
	os.makedirs(os.path.dirname(output) or '.', exist_ok=True)
	writer = Writer(output, formats=[count_fmt, count_fmt], columns=['mc', 'cov'], chunk_dims=['chrom'],
					message=ref.path if message is None else str(message))
	out_dtype = np.dtype([('mc', np_fmt), ('cov', np_fmt)])
	stats = {'sites_covered': 0, 'mc': 0, 'cov': 0}
	t0 = time.time()
	try:
		for chrom in write_chroms:
			tab = ref.table(chrom)
			mc = np.zeros(tab['n'], dtype=np.int64)
			cov = np.zeros(tab['n'], dtype=np.int64)
			for ctx, rd in readers.items():
				recs = rd.read(chrom)
				for code, strand in ((0, '+'), (1, '-')):
					sub = recs.subset(recs.strand == code)
					if not len(sub):
						continue
					rows, site_pos = ref.sites(chrom, ctx, strand)
					i0, ok = _site_indices(sub, site_pos)
					stats[f'records_{ctx}{strand}'] = stats.get(f'records_{ctx}{strand}', 0) + int(ok.sum())
					stats[f'skipped_{ctx}{strand}'] = stats.get(f'skipped_{ctx}{strand}', 0) + int((~ok).sum())
					sub, i0 = sub.subset(ok), i0[ok]
					if not len(sub):
						continue
					k = sub.k
					within = np.arange(int(k.sum())) - np.repeat(np.cumsum(k) - k, k)
					site = rows[np.repeat(i0, k) + within]
					one = sub.unpacked()
					state = one[np.repeat(np.arange(len(sub)), k), within]
					w = np.repeat(sub.count, k).astype(np.float64)
					cov += np.bincount(site, weights=w, minlength=tab['n']).astype(np.int64)
					mc += np.bincount(site, weights=w * state, minlength=tab['n']).astype(np.int64)
			out = np.zeros(tab['n'], dtype=out_dtype)
			out['mc'] = np.minimum(mc, fmt_max[count_fmt])
			out['cov'] = np.minimum(cov, fmt_max[count_fmt])
			writer.write_chunk(out.tobytes(), [chrom])
			stats['sites_covered'] += int((cov > 0).sum())
			stats['mc'] += int(mc.sum())
			stats['cov'] += int(cov.sum())
			if verbose:
				print(f'[mhb_to_cz] {chrom}: {int((cov > 0).sum()):,} sites covered', flush=True)
		writer.close()
	finally:
		for rd in readers.values():
			rd.close()
		ref.close()
	if verbose:
		print(f'[mhb_to_cz] wrote {output}: {stats["sites_covered"]:,} covered sites, '
			  f'mc/cov = {stats["mc"]:,}/{stats["cov"]:,}, {time.time() - t0:.0f} s', flush=True)
	return stats


def _parse_chrom_list(chroms):
	if chroms is None:
		return None
	if isinstance(chroms, str):
		path = os.path.expanduser(chroms)
		if os.path.exists(path):
			with open(path) as f:
				return {line.split()[0] for line in f if line.strip() and not line.startswith('#')}
		return {c for c in chroms.replace(',', ' ').split() if c}
	return {str(c) for c in chroms}


# ---------------------------------------------------------------------------
# visualisation (after mHapSuite / mHapTk: tanghulu, R2)
# ---------------------------------------------------------------------------
def binary_matrix(mhb, region, reference_cz, strand=None, expand_counts=False, max_reads=None):
	"""Reads x sites matrix of a region: 1 methylated, 0 unmethylated, NaN not covered.

	Parameters
	----------
	mhb : path or MhbReader
	region : 'chr1:1000-2000' (1-based inclusive)
	reference_cz : reference .cz (czip build_ref) giving the site positions, or a ReferenceSites
	strand : '+', '-' or None (both; for CH files the two strands have different site sets)
	expand_counts : repeat a record `count` times (otherwise one row per record, see the `count` column
		of the returned ``attrs['records']``)
	max_reads : keep the first rows only

	Returns
	-------
	pandas.DataFrame indexed by 'start-end-count-strand', columns = site positions (sorted);
	``df.attrs['records']`` holds the MhapRecords.
	"""
	import pandas as pd
	chrom, start, end = parse_region(region)
	own = isinstance(mhb, (str, os.PathLike))
	rd = MhbReader(mhb) if own else mhb
	ref = ReferenceSites(reference_cz) if isinstance(reference_cz, (str, os.PathLike)) else reference_cz
	try:
		recs = rd.fetch(chrom, start - 1, end)
		context = rd.context or 'CG'
		if strand is not None:
			recs = recs.subset(recs.strand == (1 if strand == '-' else 0))
		if max_reads is not None:
			recs = recs.subset(np.arange(min(len(recs), int(max_reads))))
		if not len(recs):
			return pd.DataFrame()
		lo, hi = int(recs.start.min()), int(recs.end.max())
		cols = {}
		for code, st in ((0, '+'), (1, '-')):
			if (recs.strand == code).any():
				cols[code] = ref.region_positions(chrom, lo, hi, context, st)
		positions = np.unique(np.concatenate(list(cols.values())))
		rows = []
		mat = []
		one = recs.unpacked()
		for i in range(len(recs)):
			site_pos = cols[int(recs.strand[i])]
			j0 = int(np.searchsorted(site_pos, recs.start[i]))
			k = int(recs.k[i])
			row = np.full(len(positions), np.nan)
			if j0 + k <= len(site_pos) and site_pos[j0] == recs.start[i] and site_pos[j0 + k - 1] == recs.end[i]:
				idx = np.searchsorted(positions, site_pos[j0:j0 + k])
				row[idx] = one[i, :k]
			name = f'{recs.start[i]}-{recs.end[i]}-{recs.count[i]}-{"-" if recs.strand[i] else "+"}'
			reps = int(recs.count[i]) if expand_counts else 1
			for r in range(reps):
				rows.append(name if reps == 1 else f'{name}#{r + 1}')
				mat.append(row)
		df = pd.DataFrame(np.array(mat), index=rows, columns=positions)
		df.attrs['records'] = recs
		df.attrs['region'] = (chrom, start, end)
		return df
	finally:
		if own:
			rd.close()
		if isinstance(reference_cz, (str, os.PathLike)):
			ref.close()


def tanghulu(mhb, region, reference_cz, output=None, max_reads=100, merge=True, strand=None,
			 equal_spacing=False, ax=None, figsize=None, title=None, colors=('#D62728', 'white'), size=60):
	"""Read-level 'tanghulu' plot (mHapSuite / mHapTk): one row per read, a circle per site, filled when
	methylated. Reads are ordered by start; with merge=True identical records are shown once with their
	count on the right.

	Parameters
	----------
	mhb, region, reference_cz, strand : see :func:`binary_matrix`
	output : figure path (.pdf / .png) or None (return the axis only)
	max_reads : maximum rows drawn
	equal_spacing : place sites at equal distances instead of genomic coordinates
	colors : (methylated, unmethylated) fill colours
	"""
	import matplotlib.pyplot as plt
	df = binary_matrix(mhb, region, reference_cz, strand=strand, expand_counts=not merge, max_reads=max_reads)
	chrom, start, end = parse_region(region)
	if df.empty:
		raise ValueError(f'no read in {region}')
	df = df.loc[df.notna().any(axis=1)]
	counts = [int(i.split('-')[2]) for i in df.index] if merge else None
	n, m = df.shape
	x = np.arange(m) if equal_spacing else df.columns.to_numpy(dtype=float)
	if ax is None:
		fig, ax = plt.subplots(figsize=figsize or (max(6, min(m * 0.25, 20)), max(2, min(n * 0.22, 30))))
	else:
		fig = ax.figure
	for r, (name, row) in enumerate(df.iterrows()):
		y = n - 1 - r
		vals = row.to_numpy(dtype=float)
		cov = ~np.isnan(vals)
		if cov.any():
			xs = x[cov]
			ax.plot([xs.min(), xs.max()], [y, y], color='grey', lw=1, zorder=1)
			ax.scatter(xs, np.full(cov.sum(), y), s=size, c=[colors[0] if v == 1 else colors[1] for v in vals[cov]],
					   edgecolors='black', linewidths=0.8, zorder=2)
		if merge and counts[r] > 1:
			ax.text(x.max() + (x.max() - x.min() + 1) * 0.02, y, f'x{counts[r]}', va='center', fontsize=7)
	ax.set_yticks([])
	ax.set_ylim(-1, n)
	if equal_spacing:
		ax.set_xticks(x)
		ax.set_xticklabels([f'{int(p):,}' for p in df.columns], rotation=90, fontsize=6)
	else:
		ax.ticklabel_format(axis='x', style='plain', useOffset=False)
	ax.set_xlabel(f'{chrom} (1-based position)')
	ax.set_title(title or f'{region}  {n} {"records" if merge else "reads"} x {m} sites', fontsize=9)
	for s in ('top', 'right', 'left'):
		ax.spines[s].set_visible(False)
	if output:
		fig.savefig(os.path.expanduser(str(output)), bbox_inches='tight')
	return ax


def r2_matrix(mhb, region, reference_cz, strand=None, min_pairs=4):
	"""Pairwise co-methylation r^2 between the sites of a region (over reads covering both sites, weighted
	by the record counts): r^2 = (p_ij - p_i p_j)^2 / (p_i (1 - p_i) p_j (1 - p_j)).

	Returns
	-------
	(r2 DataFrame sites x sites, per-site mean methylation Series, per-site coverage Series,
	 number of read pairs DataFrame)
	"""
	import pandas as pd
	df = binary_matrix(mhb, region, reference_cz, strand=strand)
	if df.empty:
		raise ValueError(f'no read in {region}')
	recs = df.attrs['records']
	M = df.to_numpy(dtype=float)
	valid = ~np.isnan(M)
	X = np.where(valid, M, 0.0)
	W = valid * recs.count[:, None].astype(float)
	n = W.T @ valid                      # weighted pairs covering i and j
	s_i = (X * W).T @ valid              # methylated at i among pairs (i, j)
	s_ij = (X * W).T @ X                 # methylated at both
	with np.errstate(divide='ignore', invalid='ignore'):
		p_i = s_i / n
		p_j = p_i.T
		p_ij = s_ij / n
		d = p_ij - p_i * p_j
		r2 = d ** 2 / (p_i * (1 - p_i) * p_j * (1 - p_j))
	r2[n < min_pairs] = np.nan
	cov = W.sum(0)
	mm = (X * W).sum(0) / np.where(cov > 0, cov, np.nan)
	cols = df.columns
	return (pd.DataFrame(r2, index=cols, columns=cols), pd.Series(mm, index=cols, name='MM'),
			pd.Series(cov.astype(int), index=cols, name='cov'), pd.DataFrame(n.astype(int), index=cols, columns=cols))


def r2_heatmap(mhb, region, reference_cz, output=None, strand=None, min_pairs=4, cmap='Reds', figsize=None,
			   title=None, show_mm=True):
	"""Heatmap of the pairwise r^2 of a region (lower triangle) with the per-site mean methylation on top
	(mHapSuite / mHapTk ``R2`` plot)."""
	import matplotlib.pyplot as plt
	r2, mm, cov, _ = r2_matrix(mhb, region, reference_cz, strand=strand, min_pairs=min_pairs)
	m = len(r2)
	figsize = figsize or (max(4, min(m * 0.3, 16)), max(4, min(m * 0.3, 16)) + (1.2 if show_mm else 0))
	if show_mm:
		fig, (ax0, ax) = plt.subplots(2, 1, figsize=figsize, gridspec_kw={'height_ratios': [1, 6], 'hspace': 0.05},
									  sharex=True)
		ax0.bar(np.arange(m), mm.to_numpy(), color='#4C72B0', width=0.8)
		ax0.set_ylim(0, 1)
		ax0.set_ylabel('MM', fontsize=8)
		for s in ('top', 'right'):
			ax0.spines[s].set_visible(False)
	else:
		fig, ax = plt.subplots(figsize=figsize)
	mat = r2.to_numpy().copy()
	mat[np.triu_indices(m, 1)] = np.nan
	im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, interpolation='nearest')
	step = max(1, int(np.ceil(m / 60)))  # at most ~60 labels
	ticks = np.arange(0, m, step)
	ax.set_xticks(ticks)
	ax.set_xticklabels([f'{int(r2.columns[i]):,}' for i in ticks], rotation=90, fontsize=6)
	ax.set_yticks(ticks)
	ax.set_yticklabels([f'{int(r2.index[i]):,}' for i in ticks], fontsize=6)
	for s in ('top', 'right'):
		ax.spines[s].set_visible(False)
	cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
	cb.set_label('r$^2$', fontsize=8)
	(ax0 if show_mm else ax).set_title(title or f'{region}: {m} sites, {int(cov.max())} max reads', fontsize=9)
	if output:
		fig.savefig(os.path.expanduser(str(output)), bbox_inches='tight')
	return r2
