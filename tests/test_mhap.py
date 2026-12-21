import gzip
import os

import numpy as np
import pytest

from cytozip import mhap as H


def _random_records(rng, n, chroms=("chr1", "chr2"), max_k=40, pos_range=500_000):
	chrom_codes = np.sort(rng.integers(0, len(chroms), n)).astype(np.int32)
	start = np.zeros(n, np.int64)
	for c in range(len(chroms)):
		m = chrom_codes == c
		start[m] = np.sort(rng.integers(1, pos_range, m.sum()))
	k = rng.integers(1, max_k + 1, n)
	end = start + rng.integers(0, 400, n) + k
	strand = rng.integers(0, 2, n).astype(np.uint8)
	count = rng.integers(1, 5, n)
	vectors = ["".join(rng.choice(["0", "1"], kk)) for kk in k]
	return chrom_codes, list(chroms), start, end, strand, count, vectors


def _write_text(path, chrom_codes, chroms, start, end, strand, count, vectors):
	with gzip.open(path, "wt") as f:
		for c, s, e, st, n, v in zip(chrom_codes, start, end, strand, count, vectors):
			f.write(f"{chroms[c]}\t{s}\t{e}\t{v}\t{n}\t{'-' if st else '+'}\n")
	return path


@pytest.fixture
def text_file(tmp_path):
	rng = np.random.default_rng(0)
	data = _random_records(rng, 20000)
	return _write_text(str(tmp_path / "cell.CH.mhap.gz"), *data), data


def test_varint_roundtrip():
	rng = np.random.default_rng(1)
	for arr in (np.array([0, 1, 127, 128, 16383, 16384, 2 ** 32, 2 ** 40 + 5], np.uint64),
				rng.integers(0, 1 << 20, 100000).astype(np.uint64), np.zeros(0, np.uint64)):
		assert (H._varint_decode(H._varint_encode(arr), len(arr)) == arr).all()


def test_text_mhb_text_roundtrip_is_identical(text_file, tmp_path):
	path, _ = text_file
	mhb = H.mhap_to_mhb(path, block_records=1000)
	assert mhb == path[: -len(".mhap.gz")] + ".mhb"
	back = H.mhb_to_mhap(mhb, str(tmp_path / "back.mhap.gz"), tabix=False)
	assert gzip.open(path).read() == gzip.open(back).read()
	with H.MhbReader(mhb) as r:
		assert r.context == "CH" and r.chroms == ["chr1", "chr2"]
		assert r.n_records == 20000 and 20 <= len(r.index) <= 21 and r.n_reads == H.count_reads(path)
		assert r.header["block_records"] == 1000


def test_records_vectors_and_factorize(text_file):
	path, (chrom_codes, chroms, start, end, strand, count, vectors) = text_file
	fc, codes, recs = H.read_mhap(path)
	assert fc == chroms and (codes == chrom_codes).all()
	assert recs.vectors() == vectors
	assert (recs.n_methylated() == np.array([v.count("1") for v in vectors])).all()
	c, uk, ubits = recs.factorize()
	rebuilt = H.MhapRecords(recs.start, recs.end, recs.strand, recs.count, uk[c], ubits[c])
	assert rebuilt.vectors() == vectors
	assert len(uk) == len(set(vectors))


def test_fetch_matches_brute_force(text_file):
	path, (chrom_codes, chroms, start, end, strand, count, vectors) = text_file
	mhb = H.mhap_to_mhb(path, block_records=500)
	rng = np.random.default_rng(2)
	with H.MhbReader(mhb) as r:
		for _ in range(50):
			c = int(rng.integers(0, 2))
			qs = int(rng.integers(0, 500_000))
			qe = qs + int(rng.integers(1, 5000))
			# tabix semantics: 0-based half-open query, 1-based inclusive records
			m = (chrom_codes == c) & (start <= qe) & (end >= qs + 1)
			got = r.fetch(chroms[c], qs, qe)
			assert len(got) == m.sum()
			assert (got.start == start[m]).all() and got.vectors() == [v for v, keep in zip(vectors, m) if keep]
		assert len(r.fetch("chrX", 0, 10)) == 0


def test_group_records_sums_identical_records():
	rng = np.random.default_rng(3)
	starts = rng.integers(1, 50, 5000)
	vecs = rng.choice(["01", "10", "1111", "0"], 5000)
	ends = starts + np.array([len(v) for v in vecs]) * 2
	strand = rng.integers(0, 2, 5000)
	count = rng.integers(1, 4, 5000)
	recs = H.records_from_vectors(starts, ends, strand, count, vecs)
	g = H.group_records(recs)
	from collections import Counter
	expected = Counter()
	for s, e, st, n, v in zip(starts, ends, strand, count, vecs):
		expected[(s, e, st, v)] += n
	got = Counter()
	for s, e, st, n, v in zip(g.start, g.end, g.strand, g.count, g.vectors()):
		got[(int(s), int(e), int(st), v)] += int(n)
	assert got == expected
	assert (np.diff(g.start) >= 0).all()


def test_merge_mhb_equals_text_groupby(tmp_path):
	rng = np.random.default_rng(4)
	files = []
	from collections import Counter
	expected = Counter()
	for i in range(6):
		data = _random_records(rng, 3000, max_k=6, pos_range=2000)   # dense -> many identical records
		text = _write_text(str(tmp_path / f"c{i}.CG.mhap.gz"), *data)
		files.append(H.mhap_to_mhb(text, block_records=700))
		chrom_codes, chroms, start, end, strand, count, vectors = data
		for c, s, e, st, n, v in zip(chrom_codes, start, end, strand, count, vectors):
			expected[(chroms[c], int(s), int(e), int(st), v)] += int(n)
	out = H.merge_mhb(files, str(tmp_path / "merged.mhb"), cpu=2, records_per_task=2500, verbose=False)
	got = Counter()
	with H.MhbReader(out) as r:
		assert r.context == "CG"
		for chrom, recs in r.iter_chroms():
			assert (np.diff(recs.start) >= 0).all()
			for s, e, st, n, v in zip(recs.start, recs.end, recs.strand, recs.count, recs.vectors()):
				got[(chrom, int(s), int(e), int(st), v)] += int(n)
		assert r.n_reads == sum(expected.values())
	assert got == expected
	assert not os.path.exists(str(tmp_path / "merged.mhb.tmpdir"))


def test_downsample_mhb_is_exact(tmp_path, text_file):
	path, _ = text_file
	mhb = H.mhap_to_mhb(path, block_records=1000)
	out = H.downsample_mhb(mhb, 10000, seed=1, output=str(tmp_path / "ds.mhb"), verbose=False)
	with H.MhbReader(mhb) as a, H.MhbReader(out) as b:
		assert b.n_reads == 10000 and a.n_reads > 10000
		ra, rb = a.read(), b.read()
		# every kept record exists in the original with a count <= the original count
		orig = {(int(c), int(s), int(e), int(st), v): int(n) for c, s, e, st, n, v in
				zip(ra.chrom, ra.start, ra.end, ra.strand, ra.count, ra.vectors())}
		for c, s, e, st, n, v in zip(rb.chrom, rb.start, rb.end, rb.strand, rb.count, rb.vectors()):
			assert 0 < int(n) <= orig[(int(c), int(s), int(e), int(st), v)]
		assert b.header["downsampled_from"] == a.n_reads
	# unchanged when the target is not smaller
	same = H.downsample_mhb(mhb, 10 ** 9, output=str(tmp_path / "same.mhb"), verbose=False)
	with H.MhbReader(same) as r:
		assert r.n_reads == H.count_reads(mhb)


def test_writer_rejects_unsorted_and_split_chromosomes(tmp_path):
	recs = H.records_from_vectors([10, 5], [20, 15], "++", [1, 1], ["01", "1"])
	with pytest.raises(ValueError):
		with H.MhbWriter(str(tmp_path / "bad.mhb")) as w:
			w.write("chr1", recs)
	assert not os.path.exists(str(tmp_path / "bad.mhb"))
	ok = H.records_from_vectors([5, 10], [15, 20], "+-", [1, 2], ["01", "1"])
	with pytest.raises(ValueError):
		with H.MhbWriter(str(tmp_path / "bad2.mhb")) as w:
			w.write("chr1", ok)
			w.write("chr2", ok)
			w.write("chr1", ok)


def test_empty_file_and_large_header(tmp_path):
	empty = str(tmp_path / "empty.CG.mhap.gz")
	gzip.open(empty, "wt").close()
	mhb = H.mhap_to_mhb(empty)
	with H.MhbReader(mhb) as r:
		assert r.n_records == 0 and r.chroms == [] and len(r.fetch("chr1", 0, 10)) == 0
	assert gzip.open(H.mhb_to_mhap(mhb, str(tmp_path / "e.mhap.gz"), tabix=False)).read() == b""
	# > 64 kB of chromosome names forces the header rewrite at close
	many = str(tmp_path / "many.CH.mhap.gz")
	with gzip.open(many, "wt") as f:
		for i in range(6000):
			f.write(f"scaffold_{i:05d}\t10\t20\t0101\t1\t+\nscaffold_{i:05d}\t15\t30\t111\t2\t-\n")
	mhb = H.mhap_to_mhb(many)
	with H.MhbReader(mhb) as r:
		assert len(r.chroms) == 6000 and r.n_records == 12000 and len(r.fetch("scaffold_05999", 0, 100)) == 2
	assert gzip.open(many).read() == gzip.open(H.mhb_to_mhap(mhb, str(tmp_path / "m.mhap.gz"), tabix=False)).read()
