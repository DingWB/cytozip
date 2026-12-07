"""Local I/O back-ends of ``Reader``: ``io="pread"`` (default) vs ``io="mmap"``."""
import os
import pickle
import struct
import tempfile
import unittest

import numpy as np

from cytozip.cz import Reader, Writer, _PreadFile


def _write_cz(path, n_rows=300_000):
    """Two chunks of (pos, mc, cov) rows, large enough for several blocks."""
    w = Writer(output=path, formats=['Q', 'H', 'H'], columns=['pos', 'mc', 'cov'],
               chunk_dims=['chrom'])
    rng = np.random.default_rng(0)
    for chrom in ('chr1', 'chr2'):
        pos = np.cumsum(rng.integers(1, 20, n_rows)).astype('<u8')
        mc = rng.integers(0, 5, n_rows).astype('<u2')
        cov = (mc + rng.integers(0, 5, n_rows)).astype('<u2')
        arr = np.empty(n_rows, dtype=[('pos', '<u8'), ('mc', '<u2'), ('cov', '<u2')])
        arr['pos'], arr['mc'], arr['cov'] = pos, mc, cov
        w.write_chunk(arr.tobytes(), [chrom])
    w.close()


class TestReaderIO(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls.td.name, 'io.cz')
        _write_cz(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def test_default_is_pread_and_matches_mmap(self):
        a = Reader(self.path)
        b = Reader(self.path, io='mmap')
        try:
            self.assertIsInstance(a._handle, _PreadFile)
            self.assertIsNone(a._mm)
            self.assertIsNone(a._fd)          # the handle owns the fd
            self.assertIsNotNone(b._mm)
            self.assertEqual(a.header, b.header)
            self.assertEqual(a.chunk_key2offset, b.chunk_key2offset)
            for dim in (('chr1',), ('chr2',)):
                self.assertEqual(a.fetch_chunk_bytes(dim), b.fetch_chunk_bytes(dim))
            self.assertEqual(list(a.query(chunk_key='chr2', start=1000, end=3000,
                                          printout=False)),
                             list(b.query(chunk_key='chr2', start=1000, end=3000,
                                          printout=False)))
            # hints are accepted by both back-ends
            for r in (a, b):
                r.advise_sequential()
                r.release_chunk(('chr1',))
        finally:
            a.close()
            b.close()

    def test_bad_io_rejected(self):
        with self.assertRaises(ValueError):
            Reader(self.path, io='bogus')

    def test_detach_reattach_pread(self):
        r = Reader(self.path, mmap_advise='random')
        try:
            before = r.fetch_chunk_bytes(('chr2',))
            self.assertTrue(r.detach())
            self.assertIsNone(r._handle)
            self.assertTrue(r._handle is None and r._pf is None)
            # reads transparently reattach
            self.assertEqual(r.fetch_chunk_bytes(('chr2',)), before)
            self.assertIsInstance(r._handle, _PreadFile)
        finally:
            r.close()

    def test_pickle_preserves_backend(self):
        for io in ('pread', 'mmap'):
            r = Reader(self.path, io=io, mmap_advise='random')
            try:
                r2 = pickle.loads(pickle.dumps(r))
            finally:
                r.close()
            try:
                self.assertEqual(r2._io, io)
                self.assertEqual(r2._mmap_advise, 'random')
                self.assertEqual(len(r2.fetch_chunk_bytes(('chr1',))),
                                 300_000 * struct.calcsize('<QHH'))
            finally:
                r2.close()

    def test_read_counts_and_fast_path_equivalence(self):
        """open = 2 preads, chunk tail = 1, a block span = 1; the CZIX fast
        path must produce the same chunk state as the verifying slow path."""
        import cytozip.cz as cz
        calls = []
        real = os.pread

        def counting(fd, n, off):
            calls.append(n)
            return real(fd, n, off)
        cz.os.pread = counting
        try:
            r = Reader(self.path, mmap_advise='random')
            self.assertEqual(len(calls), 2)
            dim = ('chr2',)
            del calls[:]
            self.assertTrue(r._load_chunk(r.chunk_key2offset[dim], jump=False))
            self.assertEqual(len(calls), 1)
            fast = (r._chunk_size, r._chunk_data_len, r._chunk_nblocks, r._chunk_dims,
                    r._chunk_end_offset, list(r._chunk_block_1st_record_virtual_offsets),
                    list(r._chunk_block_first_coords))
            n_blocks = r._chunk_nblocks
            self.assertGreater(n_blocks, 2)
            del calls[:]
            bufs = r._load_blocks_span(0, n_blocks - 1)
            self.assertEqual(len(calls), 1)
            self.assertEqual(b''.join(bufs), r.fetch_chunk_bytes(dim))
            # slow path (no CZIX lookup table) -> identical chunk state
            r._chunk_tail_cache.clear()
            r._czix_by_start = (np.empty(0, np.int64),) * 3 + ([],)
            self.assertTrue(r._load_chunk(r.chunk_key2offset[dim], jump=False))
            slow = (r._chunk_size, r._chunk_data_len, r._chunk_nblocks, r._chunk_dims,
                    r._chunk_end_offset, list(r._chunk_block_1st_record_virtual_offsets),
                    list(r._chunk_block_first_coords))
            self.assertEqual(fast, slow)
            # single block through the table: 1 read, same bytes as the span
            r._block_cache.clear()
            del calls[:]
            vos = r._chunk_block_1st_record_virtual_offsets
            r._load_block(start_offset=vos[1] >> 20, cache=False)
            self.assertEqual(len(calls), 1)
            self.assertEqual(r._buffer, bufs[1])
            r.close()
        finally:
            cz.os.pread = real

    def test_close_releases_fd(self):
        r = Reader(self.path)
        fd = r._handle.fd
        r.close()
        with self.assertRaises(OSError):
            os.fstat(fd)


if __name__ == '__main__':
    unittest.main()
