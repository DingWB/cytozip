"""Cohort index (.czi): build, zero-I/O open, tail prefetch, loader parity."""
import glob
import os
import shutil
import tempfile
import unittest

import numpy as np

import cytozip.cz as cz
from cytozip import cohort
from cytozip.cz import Reader, Writer, _parse_byteranges
from cytozip.dataloader import CzWindowLoader, resolve_cell_ids

N_ROWS = 120_000
CHROMS = ("chr1", "chr2", "chr3")


def _write_reference(path, rng):
    w = Writer(output=path, formats=['Q', 'c', '3s'], columns=['pos', 'strand', 'context'],
               chunk_dims=['chrom'], sort_col=0, delta_cols=[0])
    for chrom in CHROMS:
        pos = np.cumsum(rng.integers(1, 6, N_ROWS)).astype('<u8')
        arr = np.empty(N_ROWS, dtype=[('pos', '<u8'), ('s', 'S1'), ('c', 'S3')])
        arr['pos'] = pos
        arr['s'] = b'+'
        arr['c'] = b'CGN'
        w.write_chunk(arr.tobytes(), [chrom])
    w.close()


def _write_cell(path, rng):
    w = Writer(output=path, formats=['B', 'B'], columns=['mc', 'cov'], chunk_dims=['chrom'])
    for chrom in CHROMS:
        cov = (rng.random(N_ROWS) < 0.05).astype('u1') * rng.integers(1, 4, N_ROWS).astype('u1')
        mc = np.minimum(cov, rng.integers(0, 4, N_ROWS).astype('u1'))
        arr = np.empty(N_ROWS, dtype=[('mc', 'u1'), ('cov', 'u1')])
        arr['mc'], arr['cov'] = mc, cov
        w.write_chunk(arr.tobytes(), [chrom])
    w.close()


class _Count:
    """Count os.pread calls issued through cytozip.cz."""

    def __enter__(self):
        self.n = 0
        self._real = os.pread

        def counting(fd, n, off):
            self.n += 1
            return self._real(fd, n, off)
        cz.os.pread = counting
        return self

    def __exit__(self, *exc):
        cz.os.pread = self._real


class TestCohortIndex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.mkdtemp(prefix="czi_test_")
        rng = np.random.default_rng(0)
        cls.ref = os.path.join(cls.td, "ref.allc.cz")
        _write_reference(cls.ref, rng)
        cls.cell_dir = os.path.join(cls.td, "cells")
        os.makedirs(cls.cell_dir)
        for i in range(6):
            _write_cell(os.path.join(cls.cell_dir, "cell%02d.cz" % i), rng)
        cls.cells = sorted(glob.glob(os.path.join(cls.cell_dir, "*.cz")))
        cls.catcz = os.path.join(cls.td, "all.cz")
        w = Writer(output=cls.catcz, formats=['B', 'B'], columns=['mc', 'cov'],
                   chunk_dims=['chrom', 'cell_id'])
        w.catcz(input=cls.cells, key_added='cell_id')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.td, ignore_errors=True)

    def test_catcz_writes_czi_and_reader_opens_with_zero_io(self):
        czi = cohort.czi_path_for(self.catcz)
        self.assertTrue(os.path.exists(czi))
        idx = cohort.CohortIndex.load(czi)
        self.assertEqual(idx.kind, "file")
        self.assertEqual(idx.n_chunks, 6 * len(CHROMS))
        self.assertEqual(sorted(idx.dim0_ranges), sorted(CHROMS))
        with _Count() as c:
            r = Reader(self.catcz)
            self.assertEqual(c.n, 0)
            self.assertIsNone(r._handle)              # lazy: no fd yet
            self.assertIs(r._czi, idx)
        plain = Reader(self.catcz, czi=False)
        self.assertEqual(r.header, plain.header)
        self.assertEqual(r.chunk_key2offset, plain.chunk_key2offset)
        key = ('chr2', 'cell03')
        with _Count() as c:
            r.prefetch_chunk_tails([('chr2',)])
            n_pref = c.n
            data = r.fetch_chunk_bytes(key)
        self.assertEqual(n_pref, 1)                   # one read of the .czi
        self.assertEqual(c.n - n_pref, 1)             # one read of the data blocks
        self.assertEqual(data, plain.fetch_chunk_bytes(key))
        # tails from the index == tails parsed from the file
        plain._load_chunk(plain.chunk_key2offset[key], jump=False)
        r._load_chunk(r.chunk_key2offset[key], jump=False)
        self.assertEqual(r._chunk_block_1st_record_virtual_offsets,
                         plain._chunk_block_1st_record_virtual_offsets)
        self.assertEqual(r._chunk_end_offset, plain._chunk_end_offset)
        r.close()
        plain.close()

    def test_single_dim_catcz_has_no_czi(self):
        out = os.path.join(self.td, "onecell_merged.cz")
        w = Writer(output=out, formats=['B', 'B'], columns=['mc', 'cov'], chunk_dims=['chrom'])
        w.catcz(input=[self.cells[0]], key_added=None)
        self.assertFalse(os.path.exists(cohort.czi_path_for(out)))

    def test_directory_index_and_stale_detection(self):
        idx = cohort.CohortIndex.build(self.cell_dir, threads=2)
        self.assertEqual(idx.kind, "files")
        self.assertEqual(len(idx.sources), 6)
        cohort.forget_dir(self.cell_dir)
        with _Count() as c:
            r = Reader(self.cells[2])
            self.assertEqual(c.n, 0)
            self.assertIsNotNone(r._czi)
            x = r.fetch_chunk_bytes(('chr3',))
            self.assertEqual(c.n, 2)                  # tail + blocks
        self.assertEqual(x, Reader(self.cells[2], czi=False).fetch_chunk_bytes(('chr3',)))
        r.close()
        # cell ids via the index need no file opens
        self.assertEqual(resolve_cell_ids(self.cell_dir),
                         [os.path.basename(p)[:-3] for p in self.cells])
        # touching a source invalidates the index (and the Reader falls back)
        st = os.stat(self.cells[0])
        os.utime(self.cells[0], ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 10))
        try:
            cohort.forget_dir(self.cell_dir)
            self.assertIsNone(cohort.CohortIndex.load(cohort.czi_path_for(self.cell_dir)))
            r = Reader(self.cells[1])
            self.assertIsNone(r._czi)
            r.close()
        finally:
            os.utime(self.cells[0], ns=(st.st_atime_ns, st.st_mtime_ns))
            cohort.forget_dir(self.cell_dir)

    def test_loader_parity_with_and_without_index(self):
        cohort.CohortIndex.build(self.cell_dir, threads=2)
        cohort.forget_dir(self.cell_dir)
        ref = Reader(self.ref)
        last = int(np.frombuffer(ref.fetch_chunk_bytes(('chr2',)),
                                 dtype=[('pos', '<u8'), ('s', 'S1'), ('c', 'S3')])['pos'][-1])
        ref.close()
        windows = [(1, 2000), (last // 2, last // 2 + 50_000), (last - 100, last + 10)]
        results = {}
        for label, cells, kw in (("dir+czi", self.cell_dir, {}),
                                 ("dir", self.cell_dir, {"cohort_index": False}),
                                 ("catcz+czi", self.catcz, {}),
                                 ("catcz", self.catcz, {"cohort_index": False})):
            L = CzWindowLoader(self.ref, cells, threads=2, **kw)
            self.assertEqual(L._czi is not None, "czi" in label, label)
            out = []
            for s, e in windows:
                pos, mc, cov = L.load_region('chr2', s, e)
                order = np.argsort(np.array(L.cell_ids))
                out.append((pos.tobytes(), mc[order].tobytes(), cov[order].tobytes()))
            L.close()
            results[label] = out
        for label in ("dir+czi", "catcz+czi", "catcz"):
            self.assertEqual(results[label], results["dir"], label)

    def test_multipart_byteranges_parser(self):
        body = (b"--XY\r\nContent-Type: application/octet-stream\r\n"
                b"Content-Range: bytes 10-13/100\r\n\r\nabcd\r\n"
                b"--XY\r\nContent-Range: bytes 50-51/100\r\n\r\nef\r\n--XY--\r\n")
        parts = list(_parse_byteranges(body, 'multipart/byteranges; boundary=XY'))
        self.assertEqual(parts, [(10, b"abcd"), (50, b"ef")])


if __name__ == '__main__':
    unittest.main()
