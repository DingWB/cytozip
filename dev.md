# cytozip (.cz) Binary File Format Specification

## File Layout Overview
```
┌──────────────────────────────────────────────┐
│ FILE HEADER (variable size, ~60 bytes)       │
│  Magic(4B) Version(4B) TotalSize(8B)         │
│  Message + Formats + Columns                 │
│  + SortCol(1B) + Dimensions                  │
├──────────────────────────────────────────────┤
│ CHUNK #1 (e.g. chr1)                         │
│  ┌ Chunk Header: "CC"(2B) + ChunkSize(8B)   │
│  ├ BLOCK #1: "CB"(2B) + BSize(2B)           │
│  │   + compressed_data + RawLen(2B)          │
│  ├ BLOCK #2 ...                              │
│  └ CHUNK TAIL:                               │
│     DataLen(8B) + NBlocks(8B)                │
│     + VirtualOffsets(N×8B)                   │
│     + FirstCoords(N × sort_col fmt, opt.)    │
│     + DimValues                              │
├──────────────────────────────────────────────┤
│ CHUNK #2 (e.g. chr2) ...                     │
├──────────────────────────────────────────────┤
│ CHUNK INDEX (for O(1) chunk lookup)          │
│  "CZIX"(4B) + NChunks(8B)                   │
│  For each chunk:                             │
│    DimValues + Start + Size + DataLen        │
│    + NBlocks                                 │
├──────────────────────────────────────────────┤
│ ChunkIndexOffset (8B)                        │
│ EOF marker (28B, BGZF compatible)            │
└──────────────────────────────────────────────┘
```

## Format & size
https://docs.python.org/3/library/struct.html#format-characters

All multi-byte fields in .cz use **little-endian** byte order (prefix `<` in Python struct format strings).
Byte order determines how multi-byte values are stored in memory:
- **Little-endian (`<`)**: least-significant byte first. E.g. the 32-bit integer `0x01020304` is stored as bytes `04 03 02 01`.
- **Big-endian (`>`)**: most-significant byte first. The same integer is stored as `01 02 03 04`.

Little-endian is the native byte order on x86/x86-64 and ARM (the vast majority of modern CPUs),
so using `<` avoids byte-swapping overhead on these architectures.

| Format | C Type             | Python type       | Standard size | Max value / range               |
| ------ | ------------------ | ----------------- | ------------- | ------------------------------- |
| `x`    | pad byte           | no value          |               | —                               |
| `c`    | char               | bytes of length 1 | 1             | 1 char                          |
| `b`    | signed char        | integer           | 1             | -128 to 127                     |
| `B`    | unsigned char      | integer           | 1             | 0 to 255                        |
| `?`    | _Bool              | bool              | 1             | True / False                    |
| `h`    | short              | integer           | 2             | -32,768 to 32,767               |
| `H`    | unsigned short     | integer           | 2             | 0 to 65,535                     |
| `i`    | int                | integer           | 4             | -2,147,483,648 to 2,147,483,647 |
| `I`    | unsigned int       | integer           | 4             | 0 to 4,294,967,295              |
| `l`    | long               | integer           | 4             | -2,147,483,648 to 2,147,483,647 |
| `L`    | unsigned long      | integer           | 4             | 0 to 4,294,967,295              |
| `q`    | long long          | integer           | 8             | ±9.2×10^18                      |
| `Q`    | unsigned long long | integer           | 8             | 0 to 1.8×10^19                  |
| `e`    | _Float16           | float             | 2             | ±65,504                         |
| `f`    | float              | float             | 4             | ±3.4×10^38                      |
| `d`    | double             | float             | 8             | ±1.8×10^308                     |
| `s`    | char[]             | bytes             |               | N bytes (use `Ns`, e.g. `3s`)   |
| `p`    | char[]             | bytes             |               | up to 255 chars                 |

## Header Structure
| Offset | Field | Type | Size | Description |
|--------|-------|------|------|-------------|
| 0 | magic | 4s | 4B | `CZIP` |
| 4 | version | `<f` | 4B | 0.1 |
| 8 | total_size | `<Q` | 8B | File size excluding chunk_index + EOF |
| 16 | msg_len | `<H` | 2B | Message string length |
| 18 | message | s | var | UTF-8 message (e.g. genome assembly) |
| var | n_cols | `<B` | 1B | Number of columns |
| var | formats[] | B+s | var | Per column: len(1B) + format string |
| var | columns[] | B+s | var | Per column: len(1B) + column name |
| var | sort_col | `<B` | 1B | Index of sort column, or `0xFF` (255) if none |
| var | n_chunk_dims | `<B` | 1B | Number of chunk_dims |
| var | dims[] | B+s | var | Per dim: len(1B) + dim name |

`sort_col` identifies a single integer column whose values are monotonically
non-decreasing within every chunk (e.g. `pos` for allc). When enabled, each
chunk tail stores the first record's `sort_col` value for every block,
enabling true O(log N) bisect on numeric coordinates without decompressing
probe blocks. `0xFF` disables the feature; readers then fall back to
decompressing the first record of candidate blocks during `query`.

## Chunk Header

| Field | Type | Size | Description |
|-------|------|------|-------------|
| magic | 2s | 2B | `CC` |
| chunk_size | `<Q` | 8B | Byte size from chunk start to chunk tail (excludes tail) |

## Block Structure (10B overhead per block)

| Field | Type | Size | Description |
|-------|------|------|-------------|
| magic | 2s | 2B | `CB` |
| block_size | `<I` | 4B | compressed_data + 10 |
| compressed_data | bytes | var | Raw DEFLATE (-15 wbits) |
| raw_len | `<I` | 4B | Uncompressed data length |

Maximum uncompressed block size is 256 KiB − 1 (chosen empirically; DEFLATE's
32 KiB sliding window saturates compression at 256 KiB while keeping per-block
point queries ~4× faster than 1 MiB blocks).

## Chunk Tail Structure

| Field | Type | Size | Description |
|-------|------|------|-------------|
| data_len | `<Q` | 8B | Total uncompressed bytes |
| n_blocks | `<Q` | 8B | Number of blocks |
| virtual_offsets[] | `<Q`×N | 8B×N | `(block_disk_offset << 20) \| within_block_offset` (44+20 split) |
| first_coords[] | fmt×N | k×N | First record's `sort_col` value per block (only if `sort_col != 0xFF`; `k` = size of `sort_col`'s format) |
| chunk_key_values[] | B+s | var | Dimension value strings |

## Chunk Index (end of file, for remote/partial reading)
```
"CZIX" (4B magic)
n_chunks (Q, 8B)
For each chunk:
  [dim_len(B) + dim_value(s)] × n_chunk_dims
  chunk_start_offset (Q, 8B)
  chunk_size (Q, 8B)
  chunk_data_len (Q, 8B)
  chunk_nblocks (Q, 8B)
```

Block virtual offsets are stored only in each chunk's tail (not duplicated here)
and are read on demand via `_load_chunk()`.

**Remote reading workflow (3 HTTP Range requests):**
1. `bytes=0-200` → parse header
2. `bytes=(size-36)-(size-1)` → read `chunk_index_offset(8B) + EOF(28B)`
3. `bytes=idx_offset-(size-37)` → read chunk index → O(1) jump to any chunk/block

---

## Compression

Blocks are compressed with raw DEFLATE (`-15` wbits, no zlib/gzip wrapper).
The native reader/writer links against **[libdeflate](https://github.com/ebiggers/libdeflate)**
(via Cython in `cz_accel.pyx`), which is 2–3× faster than zlib for both
compress and decompress while producing fully compatible output. Pure-Python
fallbacks and the browser reader use standard DEFLATE decoders (`zlib.decompress(-15)`
and `DecompressionStream('deflate-raw')` respectively), so files remain
interoperable.

Build requirements:
- `libdeflate.so` and `libdeflate.h` available (e.g. `conda install -c conda-forge libdeflate`)
- `setup.py` links with `-ldeflate` from `$CONDA_PREFIX`

## htslib log level (pysam / `_bam_pileup`)

htslib warns `[W::hts_idx_load3] The index file is older than the data file: …`
whenever a `.tbi` / `.bai` has an older mtime than its data file (typical after
`cp` / `rsync`). cytozip silences this by setting the htslib log level to
*errors only* in every place that opens such files: all `import pysam` calls go
through `cytozip._hts.import_pysam()` (which calls `pysam.set_verbosity`), and
the in-process `_bam_pileup` backend calls `hts_set_log_level()` before
`sam_index_load()`. Override with the environment variable
`CYTOZIP_HTS_LOG_LEVEL` (htslib scale: 0 off, 1 error [default], 3 warning,
4 info, 5 debug), e.g. `CYTOZIP_HTS_LOG_LEVEL=3 czip bam_to_cz …` to see the
warnings again. Alternatively `touch` the index files or re-index.

## Installation
```shell
python setup.py build_ext --inplace 
# or
pip install -e .
# install from local disk
pip uninstall -y cytozip && pip install ~/Projects/Github/cytozip
# rebuild .pyx
python setup.py build_ext --inplace
python -c "import cytozip.cz_accel; print(cytozip.cz_accel.__file__)"
python -c "from cytozip.cz import Reader"
```

### Platforms & the native build

`setup.py` builds three Cython extensions — `cz_accel` (libdeflate inflate/deflate,
OpenMP), `dmr_accel` (OpenMP permutation test) and the optional `_bam_pileup`
(htslib). It is platform-aware:

| | Linux | macOS | Windows |
|---|---|---|---|
| compiler | gcc (forced unless `CC` set) | whatever `CC`/`sysconfig` says: conda-forge clang or Apple clang | not supported |
| OpenMP | `-fopenmp` | probed at build time: `-fopenmp` (conda clang + `llvm-openmp`) → `-Xpreprocessor -fopenmp -lomp` (Homebrew `libomp`) → **none** | – |
| search prefixes for libdeflate / htslib / omp.h | `$PREFIX`, `$CONDA_PREFIX`, `/usr/local` | `$PREFIX`, `$CONDA_PREFIX`, `brew --prefix {,libdeflate,htslib,libomp}`, `/opt/homebrew`, `/opt/local`, `/usr/local` | – |
| rpath | `-Wl,-rpath,<prefix>/lib` for every prefix that exists (so conda/Homebrew dylibs resolve without `(DY)LD_LIBRARY_PATH`) | same | – |

- **No OpenMP is not fatal.** The `.pyx` files get `omp_get_max_threads` /
  `omp_get_thread_num` from `cytozip/_omp_shim.h`, which includes the real
  `<omp.h>` when `_OPENMP` is defined and otherwise supplies serial stand-ins;
  Cython lowers `prange` to a plain loop. The module then runs single-threaded
  (block inflate, parallel deflate, DMR permutations) but produces identical
  results. `CYTOZIP_OPENMP=0` forces this; `CYTOZIP_OPENMP=1` skips the probe
  and uses the conventional flag.
- **Pure-Python fallbacks must stay bit-identical** to the Cython ones: every
  read path (`fetch_chunk_bytes`, `__fetch__`, `_load_block`) delta-decodes
  through `Reader._delta_decode_block_bytes`, block by block. A regression test
  (`tests/test_pure_python_fallback.py`) disables all `_c_*` accelerators and
  compares against the accelerated output; run it after touching either side.
- `_bam_pileup` is only built when `htslib/sam.h` is found in a search prefix
  (or `CYTOZIP_FORCE_HTSLIB=1`). Build inside the activated conda env that has
  htslib (`CONDA_PREFIX` must point at it), otherwise `bam_to_cz` silently
  falls back to the `samtools mpileup` subprocess backend.
- Windows: `Reader` uses `os.pread` / `posix_fadvise` (or `mmap` / `madvise`
  with `io="mmap"`), `merge` uses `os.fork`, `model._RowReader` uses
  `os.pread`, and `pysam` / `htslib` / `samtools` have no Windows builds —
  use WSL2.
- CI (`.github/workflows/test.yml`) builds and runs the unit tests on
  ubuntu, macos-15-intel (x86_64) and macos-latest (arm64) with the conda-forge
  toolchain, plus a stock-Apple-clang + Homebrew job for the serial build.

## Reference file
```shell
time czip build_ref -g ~/Ref/mm10/mm10_ucsc_with_chrL.fa -O ~/Ref/mm10/annotations/mm10_with_chrL.allc.cz -j 20
# 0m44.284s

# create a coordinate index for all CG (including forward and reverse strand)
time czip index context -I ~/Ref/mm10/annotations/mm10_with_chrL.allc.cz -p CGN -O ~/Ref/mm10/annotations/mm10_with_chrL.allc.cz.CGN.idx.cz
# 8m24.544s

# create a coordinate index for all CG (forward strand only)
time czip index context -I ~/Ref/mm10/annotations/mm10_with_chrL.allc.cz -p +CGN -O ~/Ref/mm10/annotations/mm10_with_chrL.allc.cz.CGN.forward.idx.cz
# about 5 minutes

# use the forward CG index to extract forward strand CG coordinates from reference
time czip extract -i ~/Ref/mm10/annotations/mm10_with_chrL.allc.cz -s ~/Ref/mm10/annotations/mm10_with_chrL.allc.cz.CGN.forward.idx.cz -o ~/Ref/mm10/annotations/mm10_with_chrL.allCG.forward.cz
# about 1m23.855s

# Index files are themselves .cz files — inspect with `czip view -I *.idx.cz --show-keys 0`
```

## Python API quick start

```python
import cytozip as cz, pandas as pd

# Write — infer struct formats from DataFrame dtypes, partition by 'chrom'
df = pd.DataFrame({'chrom': 'chr1', 'pos': [...], 'mc': [...], 'cov': [...]})
cz.Writer.from_dataframe(df, 'out.cz',
                         partition_by='chrom',
                         sort_col='pos',           # column name, not index
                         delta_cols=['pos'])

# Read — unified open() + Pythonic helpers
with cz.open('out.cz') as r:
    print(len(r))                          # total record count
    print(r.head(5))                       # first 5 records
    print(list(r.regions()))               # (chunk_key, min_pos, max_pos) per chunk
    df_chr1 = r.to_pandas(chunk_key=('chr1',))
    df_regs = r.to_pandas(regions=[(('chr1',), 1000, 2000),
                                    (('chr2',), 5000, 6000)])
    with r.region(('chr1',), 1000, 2000) as records:
        for rec in records:
            ...
    with r.region(('chr1',), 1000, 2000, as_numpy=True) as arr:
        ...                                # structured ndarray, vectorized
    for rec in r:                          # iterate every record
        ...
```

## Deep-learning dataloader (`cytozip/dataloader.py`)

For training deep-learning models on single-cell methylation, the most common
access pattern is: **for one chromosome, stream every single cell's cytosine
`mc` / `cov` in fixed-size genomic windows (bins)**, fast. The
`cytozip.dataloader` module does exactly this, yielding
`(n_cells, n_sites_in_window)` matrices window by window without materialising
the whole genome.

### Inputs

* `reference` — reference `.cz` (from `build_ref` / `allc2cz`): supplies the
  coordinate (`pos`) axis and the per-chromosome row count.
* `cells` — the single-cell data, given as **any** of:
  * a directory of per-cell `*.cz` files,
  * a single `catcz`'d `.cz` (`chunk_dims=['chrom', 'cell_id', ...]`),
  * a list / comma-separated string of `.cz` paths,
  * a cell-table text file (one `.cz` path per line).
* `index` — optional context index `.cz` (e.g. `*.CGN.cz` / `*.CHN.cz`) to
  restrict rows to CG / CH sites.
* `chrom` — one chromosome name (or a list of them).
* `binsize` — window width in bp.

> **Alignment requirement.** Per-cell `.cz` files must be row-aligned to
> `reference` (reference-less `mc` / `cov` produced by `allc2cz`, `bam_to_cz` or other cytozip functions with a
> `reference=`), so a window maps to the same row-index range across all cells.
> Cells whose chunk is missing / length-mismatched contribute zeros.

### Public API

* `CzWindowLoader(reference, cells, index=None, ...)` — **recommended**. Opens the
  reference, index and every cell **once** at construction and resolves the cell
  order from headers. Then call `.iter_windows(chrom, binsize, ...)` (or
  `.load_chrom(chrom)` → `(pos, mc, cov)`) for any chromosome without re-opening
  files. `.chroms` lists every chromosome in the reference; `.cell_ids` gives the
  row order; `.close()` (or a `with` block) releases the readers.
* `load_chrom_matrix(reference, cells, chrom, index=None, ...)` →
  `(cell_ids, pos, mc, cov)`. One-shot wrapper around `CzWindowLoader` for a whole
  (optionally context-filtered) chromosome; `mc` / `cov` are `(n_cells, n_sites)`.
* `resolve_cell_ids(cells)` — the cell row order (cheap; reads only headers), the
  same list as `CzWindowLoader.cell_ids`.
* `CzWindowDataset(...)` — a thin `CzWindowLoader` wrapper usable directly as a
  PyTorch `IterableDataset` (set `to_torch=True` to yield tensors; `torch` is
  imported lazily only then). Its `.cell_ids` property gives the row order.

### Example — `CzWindowLoader` (recommended)

```python
from cytozip.dataloader import CzWindowLoader

# Opens reference + index + all cells once.
loader = CzWindowLoader(
    reference="~/Ref/hg38/hg38_with_chrL.allc.cz",
    cells="~/Projects/test_cytozip/benchmark/cz/",   # dir / catcz / list / table
    index="~/Ref/hg38/hg38_with_chrL.CGN.cz",        # CG-only (optional)
    threads=8)                                        # threads to decode cells

cell_ids = loader.cell_ids                            # row order of mc / cov
print(loader.chroms)                                  # all chromosomes in the reference

for chrom in loader.chroms:
    for w in loader.iter_windows(chrom, binsize=100_000):
        # w.mc, w.cov: (n_cells, n_sites_in_window) int arrays; rows follow cell_ids
        # w.pos:       (n_sites_in_window,) genomic coordinates
        frac = w.mc / np.clip(w.cov, 1, None)         # per-cell methylation fraction
        ...  # feed frac (or mc & cov) into the model

loader.close()   # or: with CzWindowLoader(...) as loader: ...
```

### Example — PyTorch `IterableDataset`

```python
import torch
from torch.utils.data import DataLoader
from cytozip.dataloader import CzWindowDataset

ds = CzWindowDataset(
    reference="~/Ref/hg38/hg38_with_chrL.allc.cz",
    cells="~/Projects/test_cytozip/benchmark/cz/",
    chrom=["chr1", "chr2", "chr3"], binsize=100_000,
    index="~/Ref/hg38/hg38_with_chrL.CGN.cz",
    threads=8,
    to_torch=True)        # yield torch tensors instead of numpy

# batch_size=None: the dataset already yields one (n_cells, sites) window per step.
loader = DataLoader(ds, batch_size=None, num_workers=0)
for w in loader:
    mc, cov = w.mc, w.cov            # torch tensors, shape (n_cells, sites)
    frac = mc / cov.clamp(min=1)
    logits = model(frac)             # e.g. treat cells as a batch, sites as features
    ...
print("cell order:", ds.cell_ids)    # lazy property — available without iterating
```

### Performance notes

* **`iter_windows` streams by default** — the **low-memory** path. Instead of
  decompressing the whole chromosome into an `(n_cells, n_sites)` matrix up
  front, it walks the chromosome in row-segments and decompresses **only the
  `.cz` blocks covering each segment**, so each block is decompressed at most
  once and the whole-chromosome matrix is never materialised. `max_sites`
  controls the internal read-segment size (how many *consecutive bins* are
  grouped per block-decompress — NOT the per-window site count, which follows
  `binsize`); it defaults to `None`, which auto-sizes the segment to as many
  `.cz` blocks as fit the loader's `segment_bytes` budget (default 32 MB of
  transient `(n_cells, sites)` mc+cov; ≥ 1 block), so you normally never set
  it. The per-(cell, segment) Python overhead dominates streaming, so larger
  segments are faster (`segment_bytes=`) at the cost of first-window latency
  and transient memory. `load_region(chrom, start, end)` loads a single
  window the same way. `load_chrom(chrom)` still returns the whole chromosome
  matrix when you explicitly want it — for a **sparse single-cytosine matrix**
  of many cells use `cz_to_anndata_sites` instead (see below).
* **`threads`** parallelises per-cell chunk decoding with threads (decompression
  releases the GIL, so it scales well). Increase it when you have many cells.
* **`max_open_readers`** (default `'auto'`) bounds how many per-cell files stay
  open; the budget is derived from the process' `RLIMIT_NOFILE` minus the fds
  already in use minus a 25 % / ≥ 512 reserve. When cells outnumber the budget
  the surplus readers are detached / re-attached on every segment, which
  roughly doubles streaming time — raise `ulimit -n` for large cohorts.
* The loader holds file handles, locks and a thread pool and is **not
  picklable**: use `DataLoader(dataset, num_workers=0)` (it already reads cells
  in parallel threads and can `prefetch`), or build the loader inside each
  worker process.
* Call `loader.close()` (or use a `with CzWindowLoader(...) as loader:` block)
  to release the open file handles when done.
* **Local I/O back-end.** `Reader(path)` reads local files through a raw fd
  with `os.pread` (`io="pread"`, the default; mmap was the back-end up to 0.4.6); `mmap_advise`
  becomes the matching `posix_fadvise` hint and `advise_sequential()` /
  `release_chunk()` use `fadvise` too. `Reader(path, io="mmap")` restores the
  memory-mapped back-end. Rationale (`tests/bench_local_io.py`, Anvil GPFS,
  12k per-cell `.cz`, open + header + CZIX + chunk tail + 2 blocks per cell,
  16 threads): **13-25 cells/s with mmap** (hot or cold -- GPFS mmap faults
  are slow and happen inside GIL-holding copies, so threads serialise) versus
  **50-140 cells/s with `pread`** (the syscall releases the GIL).
  Whole-chunk sequential reads (`fetch_chunk_bytes`) and local-XFS open
  overhead are equal across back-ends (mmap `random` is even the worst
  sequential reader: no read-ahead). `CzWindowLoader`, `cz_to_anndata`,
  merges etc. pick the default up automatically.
* **`catcz` vs per-cell files for window queries (GPFS).**
  `tests/bench_catcz_query.py` (UCI5224, 12,279 cells, 194 GB; `catcz` of
  all cells took 118 s at 1.76 GB/s): opening the one catcz'd file is ~20x
  faster than opening 12k files (1.3 s vs 23-32 s), but `load_region` on it
  is **~2x slower** (55 s vs 25 s per gene, CGN, 16 threads), net 0.6x. The
  cause is the file system, not the format: with an identical read pattern
  (2 `pread` per cell) 16 threads get ~200 cells/s from the single 194 GB
  file versus ~610 cells/s from the per-cell files (single-threaded they
  are equal) -- GPFS throttles concurrent random reads on one inode. On
  such file systems keep per-cell files (or several catcz shards) for
  threaded sparse queries; use catcz when fd limits or sequential whole-
  cohort scans dominate. Results of both layouts are bit-identical.

See `tests/test_dataloader.py` for a runnable correctness + timing check
(prints the cell count and per-bin time; auto-skips if the example data is
absent).

## Remote Reading
Read .cz files from a remote HTTP/HTTPS server using HTTP Range requests.
Requires the file to have a chunk index.
Initialization takes 2-3 HTTP requests (header + chunk index); each chunk fetch takes ~1 request per 2MB of compressed data.

### Python API
```python
from cytozip.cz import Reader

# Auto-detect URL
r = Reader("https://server.com/data/mm10_ref.allc.cz")

# Or explicit factory with custom cache size (default 2MB)
r = Reader.from_url("https://server.com/data/mm10_ref.allc.cz", cache_size=4*1024*1024)

# Print header
r.print_header()

# List chunks (chromosomes)
print(r.chunk_info)

# Fetch all records for one chromosome
for record in r.fetch(("chr1",)):
    print(record)

# Fetch raw bytes (for numpy processing)
import numpy as np
raw = r.fetch_chunk_bytes(("chr1",))
dt = np.dtype([("pos", "<u8"), ("mc", "<u2"), ("cov", "<u2")])
arr = np.frombuffer(raw, dtype=dt)

# Query by region
results = list(r.query(chunk_key="chr9", start=3000294, end=3000472, printout=False))

# Read chunk index directly
idx = r.read_chunk_index()
print(idx[("chr1",)])  # {'start': ..., 'size': ..., 'data_len': ..., 'nblocks': ..., 'block_vos': [...]}

r.close()
```

### How it works
`RemoteFile` wraps HTTP Range requests into a file-like object (`read`/`seek`/`tell`/`close`) with a 2MB read-ahead cache. This is transparent to Reader — all methods (fetch, query, view, subset, etc.) work identically on local and remote files.

An optional `session` parameter (`requests.Session`) can be passed to `RemoteFile` or `Reader.from_url()` for servers that require cookies or special authentication (e.g. Figshare behind WAF).

```
Init (2-3 HTTP requests):
  1. HEAD → get file size
     (fallback: Range GET bytes=0-0 probe if HEAD returns 202/WAF challenge
      or omits Content-Length — parses Content-Range header instead)
  2. GET Range bytes=0-2MB → parse header (cached, also covers first chunks)
  3. GET Range bytes=(size-2MB)-(size-1) → read chunk_index_offset + chunk index + EOF

Per-chunk fetch (1+ requests):
  GET Range bytes=chunk_start-(chunk_start+2MB) → decompress blocks → yield records
```

### Read-count discipline (local and remote)
Every `read()` is a syscall (or, for remote files, a Range request); on
network / parallel file systems (GPFS, Lustre) and over HTTP each one costs
~1 ms-100 ms, so the Reader keeps the count minimal and parses from memory:

| operation | reads | how |
|---|---|---|
| open | 2 | header slurped with one 8 KB read (`_HEADER_READ`); CZIX with one 64 KB tail read (`_CZIX_TAIL_READ`), a second read only for huge indexes |
| `_load_chunk(jump=False)` | 1 | `_load_chunk_from_czix`: size / nblocks come from the CZIX entry, so the 10-byte chunk head is skipped and the whole tail (counts, block offsets, `first_coords`, keys) is one read; the parsed keys are verified against the index, mismatch falls back to the verifying slow path |
| one block | 1 | `_load_block` reads the exact compressed span (`_block_end_offset` from the block table) and inflates from memory; 4 reads only when no table is loaded |
| consecutive blocks | 1 | `_load_blocks_span(blk0, blk1)`: used by `gather_rows` / `_gather_loaded_rows` (`_block_buffers` picks span-vs-single by density) and the dataloader's `_read_one_cell_range` |
| `load_region` reference axis | 1 + 1 | `CzWindowLoader._region_axis` bisects the per-block `first_coords` and decodes only the covering reference blocks instead of the whole chromosome (3 genes on 20 cells: 2.8 s → 0.33 s cold / 0.06 s hot) |

So a gene window across a cohort costs **2 reads per cell at open + 2 per
cell per chromosome** (was ~2 + 5 + 4/block).

### Cohort index (`.czi`)
A sidecar (`cytozip/cohort.py`, which also hosts `catcz` and the Reader's
cohort hooks) that caches, for one `catcz`'d file or a whole directory of
per-cell `.cz`, every source's **header bytes + CZIX entries** and every
chunk's **block table** (block offsets + `first_coords`). The tables are 98%
of the index (112 M blocks x 8 B = 0.9 GB raw for 12k cells), so they are
stored *per chromosome*, **delta-coded** (offset minus previous block's, 0 at
each chunk start; the chunk's first offset lives in an array) and
**deflated**: ~2 B/block, 12k cells -> **250 MB**; a chromosome is one read +
inflate + vectorised `cumsum`. The `.cz` files are never modified; a stale
index (source size / mtime changed) is ignored. (Why not a `.cz` itself: cz
records are fixed-size and one format per file, and the 64 KB header message
cannot hold 12k variable-length headers -- the `.czi` borrows cz's per-chrom
chunking, delta coding and deflate instead.)

* `czip catcz` writes `<out>.cz.czi` automatically when the output has more
  than one chunk-key dimension (the tables are captured while copying, so it
  is free: 12k cells / 194 GB -> 84 s total, 250 MB index); `--no-czi` /
  `catcz(czi=False)` opt out. Single-dimension merges (per-chrom shards of
  one cell) get none.
* `czip czi -I <catcz.cz | dir | a,b.cz> [-O out] [-j 32]` builds one
  explicitly (12,279 per-cell files -> `dir/cohort.czi` in 70 s; indexing an
  existing 194 GB catcz file reads 319k tails: 3.5 min).
* `Reader(path)` uses `<path>.czi`, or the directory's `cohort.czi` when it
  lists the file: the Reader is constructed with **zero I/O** and opens the
  data fd lazily on the first block read. A `catcz`'d file without an index
  gets one built on first open (lock-file guarded; `CYTOZIP_AUTO_CZI=0`
  disables building, `czi=False` ignores indexes).
* `Reader.prefetch_chunk_tails(dims)` / `CzWindowLoader` (automatic): the
  block tables of **all cells for one chromosome are one read** of the
  `.czi` (12k x 4 KB = 48 MB) instead of 12k tail reads. For a cell
  *directory* `CzWindowLoader(cohort_index="auto")` only uses an existing
  `dir/cohort.czi` -- build it with `czip czi -I <dir>` or pass
  `cohort_index="build"`; cytozip never writes into a data directory on its
  own (the only automatic sidecar is `<file>.cz.czi` next to a `catcz`
  output). Cell enumeration then needs no file opens (`open_threads=` sizes
  the open pool when there is no index).
* Pooled per-thread readers of one big file share the parsed CZIX, tail
  cache and index (`Reader.share_metadata_from`); the tail cache is a
  bounded LRU of numpy arrays (`_TAIL_CACHE_MAX`).

12k cells, FOXP2/DRD1/DRD2 CGN, 16 threads, Anvil GPFS (`tests/bench_catcz_query.py`):

| layout | before | pread + read-count work | + `.czi` |
|---|---|---|---|
| per-cell directory | 100 s (open 23 s) | 78 s (open 21 s) | **55 s cold / 48 s hot (open 6 s / 0.3 s)** |
| one catcz file | 181 s | 243 s (GPFS noise) | **100 s** |

What remains is one cold data-block read per cell per gene (~6 ms on GPFS,
~650/s with any thread count) -- the floor of a cell-major layout; results
of all variants are bit-identical.

### Other read-path details
* Region queries (`Reader.query` with a `first_coords` index, i.e. the
  Cython kernel) prefetch the covering block span with one read and serve
  the kernel from memory (`_SpanHandle`); over HTTP a region query is 2
  requests (tail + span).
* `RemoteFile.prefetch_multi(spans)` issues ONE multi-range request
  (`Range: bytes=a-b,c-d`, no spaces) and parses `multipart/byteranges`;
  a server answering `200` (no multi-range support) is detected from the
  status before any body is read and the spans are fetched one by one.
  `prefetch_chunk_tails` uses it for remote files without an index: the
  tails of 3 chromosomes are 1 request.
* Reading one huge file from many threads is ~3x slower than reading many
  files on GPFS (per-inode throttling, see the catcz note): keep per-cell
  files or several catcz shards for threaded sparse queries. On Anvil GPFS the 12k-cell
FOXP2/DRD1/DRD2 CGN query dropped from 100 s to 78 s (gene reads 75 → 54 s;
the remaining 21 s is 12k `open()` calls); over HTTP a per-cell open + chunk
+ 3-block read is 3 + 1 + 1 requests (was ~3 + 5 + 12). The optimisation is
neutral on cold GPFS data for a *single huge file* (cost there is per touched
region, see the catcz note above).

### Remote gene-level benchmark (many cells, few regions)
`tests/bench_remote_genes.py` measures time **and traffic** (requests, bytes
down/up, per phase) for a *cells x genes* mC query over a cohort of
reference-aligned per-cell `.cz` (shared reference + `CGN`/`CHN` index),
remote (HTTP) or local. It avoids the 2MB read-ahead: a file is opened with
one suffix-range request (size + CZIX), the header is read once and shared
across cells, the chunk head is synthesised from the CZIX entry, and the
chunk tails / covering blocks of all target chromosomes are fetched with
multi-range requests (`--merge multi`, 3 requests / ~40 KB per cell; Apache
needs `bytes=a-b,c-d` **without spaces**). Reference positions come from the
per-block `first_coords` bisect and index IDs from an interpolated block
search (reference + index ~1.3 MB once). `--verify N` re-computes N cells
from whole-chunk downloads and asserts equality.

Measured (3 genes +/- 2 kb, mCG + mCH, 500 random cells):

* `neomorph.salk.edu`, 12k cells x 19 MB: **~7-9 cells/s whatever the
  request batching** (8 req / 50 KB, 3 req / 40 KB or 2 req / 780 KB per
  cell all land there) -- the server is bound by **cold random reads
  (~70/s, ~250 ms each)**, not by request count, bytes or client
  concurrency (16/32/64 threads identical; hot bytes scale to 500 req/s).
  Even one request per cell tops out at ~20 cells/s cold vs ~400 hot. For
  "one gene across all cells" the fix is server-side: warm/faster storage
  or a region-major (pivoted, cells x sites per window) layout so a query
  touches a few contiguous ranges instead of one file per cell.
* Anvil, local GPFS, same layout: **~80-140 cells/s** with the Reader's
  `pread` back-end (`--local-io pread`, default) or buffered `read()`, but
  only **~10-35 cells/s with mmap** (`--local-io mmap`), hot or cold -- mmap
  page faults happen inside GIL-holding copies, so threads serialise and the
  per-file mmap set-up dominates sparse access on a parallel FS.

```bash
python tests/bench_remote_genes.py \
    --cell-dir https://neomorph.salk.edu/ftp/test_cz/ --cells cells.txt --n-cells 500 --sample \
    --reference https://neomorph.salk.edu/ftp/UCI4723.hg38.allc.cz \
    --index-cgn https://neomorph.salk.edu/ftp/UCI4723.hg38.allc.cz.CGN.index \
    --index-chn https://neomorph.salk.edu/ftp/UCI4723.hg38.allc.cz.CHN.index \
    --genes FOXP2,DRD1,DRD2 --context CGN,CHN --flank 2000 --threads 16 --out out/run
# local: --cells /path/to/cz_dir --reference ref.allc.cz --index-cgn ref.CGN.index ...
# -> out/run.{frac,mc,cov,nsites,cells}.tsv + out/run.summary.json
```

### Figshare example
Figshare uses CloudFront WAF which requires browser-like headers and cookies:
```python
import requests
from cytozip.cz import Reader

session = requests.Session()
session.headers.update({
    "User-Agent": "Mozilla/5.0 ...",
    "Referer": "https://figshare.com/",
    "Accept": "*/*",
})
session.get("https://figshare.com")  # acquire cookies
reader = Reader.from_url("https://figshare.com/ndownloader/files/XXXXX", session=session)
```

### JavaScript API
Read remote .cz files from the browser using `cz_reader.mjs` (ES module).
Uses `fetch()` + HTTP Range requests + `DecompressionStream` (no server-side dependencies).

#### Browser usage
```html
<script type="module">
import { CzReader } from './cytozip/cz_reader.mjs';

const reader = await CzReader.fromUrl(
  'https://figshare.com/ndownloader/files/63531984',
  { fetchOptions: { credentials: 'include' } }
);

// Inspect header
console.log(reader.header);
// { magic: 'CZIP', formats: ['Q','B','B'], columns: ['pos','mc','cov'],
//   sortCol: 0, chunk_dims: ['chrom'], ... }

// List all chunks (chromosomes)
console.log(reader.chunkKeys);
// ['chr1', 'chr2', ..., 'chrY']

// Summary
console.table(reader.summaryChunks());

// Fetch all records for one chromosome
const records = await reader.fetch('chr9');
console.log(`chr9: ${records.length} records`);
console.log(records[0]); // [pos, mc, cov]

// Query a genomic region (binary search, O(log N) block decompressions)
const hits = await reader.query('chr9', 60610139, 60610151);
console.log(`Query returned ${hits.length} records:`);
hits.forEach(r => console.log(r));

// Raw bytes for typed-array processing (fastest)
const raw = await reader.fetchChunkBytes('chr9');
const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
// Parse with DataView or create a structured typed array

reader.close();
</script>
```

#### Node.js usage (v18+)
```javascript
import { CzReader } from './cytozip/cz_reader.mjs';

const reader = await CzReader.fromUrl(
  'https://figshare.com/ndownloader/files/63531984'
);
console.log(reader.header);
const results = await reader.query('chr9', 60610139, 60610151);
results.forEach(r => console.log(r));
reader.close();
```

#### CORS note
When reading from Figshare or other third-party servers directly in the browser,
you may hit CORS restrictions. Solutions:
1. Host the .cz file on a CORS-enabled server/CDN (e.g. S3 with proper headers).
2. Use a lightweight proxy (e.g. `cors-anywhere` or a Cloudflare Worker).
3. For local development, use a local HTTP server serving the .cz file.

## Enabling CORS on the neomorph server

The neomorph server (`https://neomorph.salk.edu/ftp/bican/`) hosts `.cz` files
served by **Apache2 on CentOS/RHEL**. To let the browser reader (`cz_reader.mjs`
/ `cz_viewer.html`) fetch these files directly, the server must send CORS
headers **and** support HTTP Range requests. Both are enabled through
`mod_headers`.

### 1. Enable the required Apache module
```shell
# CentOS/RHEL: mod_headers ships with httpd; just make sure it's loaded.
# Add (or confirm) this line in /etc/httpd/conf/httpd.conf:
LoadModule headers_module modules/mod_headers.so

# Verify it is active:
httpd -M 2>/dev/null | grep headers
# expected: headers_module (shared)
```

### 2. Add the CORS + Range headers
Edit `/etc/httpd/conf/httpd.conf` (or drop a file in
`/etc/httpd/conf.d/cors.conf`). Scope the rules to the directory that serves
the `.cz` files so other paths are unaffected:
```apache
<Directory "/var/www/html/ftp/bican">
    # Allow any origin to read the files (use a specific origin to lock down)
    Header set Access-Control-Allow-Origin "*"
    Header set Access-Control-Allow-Methods "GET, HEAD, OPTIONS"
    Header set Access-Control-Allow-Headers "Range, Content-Type"

    # CRITICAL for cz remote reading: the browser must see these response
    # headers to perform Range requests and O(1) chunk lookups.
    Header set Access-Control-Expose-Headers "Content-Range, Accept-Ranges, Content-Length"
    Header set Accept-Ranges "bytes"

    # Answer CORS pre-flight (OPTIONS) requests with 204 instead of hitting a file
    RewriteEngine On
    RewriteCond %{REQUEST_METHOD} OPTIONS
    RewriteRule ^(.*)$ $1 [R=204,L]
</Directory>
```

> Notes
> - `Access-Control-Expose-Headers` is the header most often forgotten. Without
>   `Content-Range` / `Accept-Ranges` / `Content-Length` exposed, the browser
>   `fetch()` cannot read Range metadata and the reader fails even though the
>   bytes are returned.
> - Use `Header set` (not `Header add`) to avoid duplicate values on redirects.
> - Serve over **HTTPS** — the viewer page is HTTPS and mixed-content requests
>   to `http://` are blocked by browsers.

### 3. Reload Apache
```shell
# Validate the config first, then reload (graceful, no dropped connections)
apachectl configtest        # -> "Syntax OK"
systemctl reload httpd
# or: apachectl -k graceful
```

### 4. Verify from the client
```shell
# (a) Range request must return 206 Partial Content + Content-Range
curl -I -H "Range: bytes=0-999" \
  https://neomorph.salk.edu/ftp/bican/hg38_with_chrL.allc.cz
# expected: HTTP/1.1 206 Partial Content
#           Accept-Ranges: bytes
#           Content-Range: bytes 0-999/<total>

# (b) CORS pre-flight must echo the Access-Control-* headers
curl -I -X OPTIONS \
  -H "Origin: https://dingwb.github.io" \
  -H "Access-Control-Request-Method: GET" \
  https://neomorph.salk.edu/ftp/bican/hg38_with_chrL.allc.cz
# expected: Access-Control-Allow-Origin: *
#           Access-Control-Expose-Headers: Content-Range, Accept-Ranges, Content-Length
```

Once both checks pass, `czip query -I https://neomorph.salk.edu/...`, the
Python `Reader.from_url()`, and the browser `cz_viewer.html` can all read the
files directly without a proxy.

## docs
```shell
pip install sphinx sphinx-autobuild sphinx-rtd-theme sphinx-copybutton pandoc nbsphinx sphinx_pdj_theme sphinx_sizzle_theme recommonmark readthedocs-sphinx-search
conda install conda-forge::pandoc

mkdir -p docs && cd docs
sphinx-quickstart
# Separate source and build directories (y/n) [n]: y
# Project name: adataviz

# vim source/conf.py
# add *.rst

# cd docs
# vim index.html: <meta http-equiv="refresh" content="0; url=./build/html/index.html" />
# make sure the env that has sphinx 7.x + recommonmark + pandoc is active (NOT base conda);
# without it `make html` aborts with "PandocMissing" on the first notebook
conda activate /home/x-wding2/Software/conda/m3c
# setting - pages: deploy from branch -> Github Actions
# (pages.yml uploads the whole docs/ dir, so the built docs/build/html must be committed + pushed)
#
# To add a tutorial: drop a .ipynb or .md into notebooks/ (markdown is rendered by
# recommonmark; the dir is symlinked into source/ below) and list it in
# docs/source/index.rst under the right toctree, e.g. `notebooks/array2cz_User_Guide`.
cd docs
rm -rf build
ln -sfn ~/Projects/Github/cytozip/notebooks source/notebooks
sphinx-apidoc -e -o source -f ../../cytozip ../../cytozip/setup.py
CC=gcc CXX=g++ make html
rm -rf source/notebooks
cd ..
ls
ls docs
git add docs && git commit -m "update docs" && git push

# after modifying ONLY cz_viewer.html (no full rebuild needed)
cp docs/source/_static/cz_viewer.html docs/build/html/_static/

vim .nojekyll #create empty file
```

## Run test & notebooks
```shell
cd /home/x-wding2/Projects/Github/cytozip
# self-contained regression tests (synthetic data, ~10 s)
pytest tests/test_perf_regression.py tests/test_catcz.py tests/test_merge_cz.py -q
# save / compare outputs + timings of the exercised APIs across code versions
python tests/test_perf_regression.py capture /tmp/golden_a   # before a change
python tests/test_perf_regression.py compare /tmp/golden_a /tmp/golden_b
# after editing a .pyx (use plain gcc, not mpicc, so the .so does not link libmpi)
CC=gcc CXX=g++ python setup.py build_ext --inplace
```

Behavioural notes (performance / bug-fix rounds):

* Context-index IDs are **1-based**; use ``Reader.get_index_rows(dim)`` to
  get 0-based rows for fancy-indexing (``peaks`` previously indexed with the
  raw IDs and was off by one row).
* ``rms_run_sites`` derives the RNG state per site from ``seed``: results are
  reproducible for a fixed seed regardless of ``n_threads``; permutation
  p-values are capped at 1.0 (ALLCools' ``(k+1)/n`` convention otherwise).
* ``call_dmr_one_vs_rest(method='cg')`` reads every chunk once per class
  (fused one-vs-rest) — same outputs as the per-sample ``call_dmr`` loop.
* ``pivot_*`` outputs keep the workers' ``%.3g`` text (``0``, ``nan``) and
  are bgzip/tabix'ed via pysam (no ``bgzip``/``tabix`` binaries needed).
* ``_solve_fractions`` ``r2`` is the weighted R^2 around the weighted mean.
* ``array2cz``: probes missing from a sample become NaN (float) / 0 (int).
  The reference ``.cz`` stores ``pos`` first (sorted within chrom, Writer
  ``sort_col`` index + delta-encoded by default; ``sort_col`` /
  ``delta_cols`` / ``ref_cols`` / ``pos_col`` override), then ``probe_id``
  and the other manifest columns, with the manifest file name as header
  ``message``; each
  per-sample header ``message`` is JSON (``source`` / ``quant`` /
  ``reference``). ``cz_to_anndata_array`` (CLI ``czip cz_to_anndata_array``)
  builds the dense float32 ``(n_samples, n_probes)`` beta matrix
  (dequantized, ``var`` = reference columns, extra value columns as
  layers); ``cz_to_anndata`` detects array inputs (no ``mc``/``cov``
  columns) and routes to it with defaults (``features`` must be ``None``).
* ``Reader(max_cache=N)`` is a bounded LRU of decoded blocks used by the
  Python random-access paths (``_load_block``); bulk sweeps pass
  ``cache=False``. ``Reader.gather_rows(dim, rows)`` gathers sparse rows
  decompressing only the blocks that hold them.
* ``cz_to_anndata_sites(cells, reference, index=CGN, chroms=[...], score='frac'|'posterior_frac')``
  builds the single-cytosine ``(n_cells, n_sites)`` matrix as sparse CSR
  layers (covered sites only); ~9 s for 300 cells x chr19 CGN with jobs=8,
  vs ~160 s / 5 GB for the dense ``CzWindowLoader.load_chrom`` route.
* ``check_cz`` also rejects structurally complete files with **no chunks**
  (``"no chunks ..."``); ``catcz`` skips such inputs with a warning.
* ``CzWindowLoader``: ``max_open_readers='auto'`` (per-process ``RLIMIT_NOFILE``
  minus fds already open minus a 25%/>=512 reserve; raise ``ulimit -n`` so all cells stay open -- evicting/re-attaching
  readers every segment roughly doubles streaming time) and
  ``segment_bytes`` (default 32 MB) sizing the read segment to several
  blocks; the per-(cell, segment) Python overhead dominates streaming, so
  bigger segments / fewer cells per loader / ``dtype=np.uint8`` all help.

```shell
pip uninstall -y cytozip && python3 -m pip install .
rm -rf cytozip_example_data/output/cz
czip build_ref -g ~/Ref/mm10/mm10_ucsc_with_chrL.fa -O cytozip_example_data/output/mm10_with_chrL.allc.cz -j 20
python tests/benchmark_bam_to_cz.py  -j 1
python tests/benchmark_query.py
# nbexe notebooks/2.dnam.ipynb
# upload to figshare
figshare upload -i cz/ --title cytozip_example_data -d "cytzip example datasets" --target_folder cz -W 4 --overwrite
```

## Cytozip Genome Browser

The browser (`docs/source/_static/cz_viewer.html`) pulls two kinds of data from the
**WashU Epigenome Browser** infrastructure:

- **Reference DNA sequence** as UCSC `.2bit` files hosted at
  `https://vizhub.wustl.edu/public/<genome>/<genome>.2bit` (read in-browser with
  the JBrowse [`@gmod/twobit`](https://www.npmjs.com/package/@gmod/twobit) reader).
- **Gene annotations** (refGene / GENCODE) via the WashU REST API
  `https://lambda.epigenomegateway.org/v3/<genome>/genes/<track>/queryRegion`.

### How to cite

If you use these genome-sequence and gene-annotation resources, please cite the
**WashU Epigenome Browser** (cite the most recent update paper; the original 2011
paper is optional as the founding reference):

- Seng C, Liu S, Zhang W, Zhuo X, Li D, Wang T. **WashU Epigenome Browser update 2025.**
  *Nucleic Acids Research.* 2025 Jul 7;53(W1):W554–W561. doi:[10.1093/nar/gkaf387](https://doi.org/10.1093/nar/gkaf387). PMID: 40322916.
- Li D, Purushotham D, Harrison JK, Hsu S, Zhuo X, Fan C, Liu S, Xu V, Chen S, Xu J,
  Ouyang S, Wu AS, Wang T. **WashU Epigenome Browser update 2022.**
  *Nucleic Acids Research.* 2022 Jul 5;50(W1):W774–W781. doi:[10.1093/nar/gkac238](https://doi.org/10.1093/nar/gkac238). PMID: 35412637.
- Li D, Hsu S, Purushotham D, Sears RL, Wang T. **WashU Epigenome Browser update 2019.**
  *Nucleic Acids Research.* 2019 Jul 2;47(W1):W158–W165. doi:[10.1093/nar/gkz348](https://doi.org/10.1093/nar/gkz348). PMID: 31165883.
- Zhou X, Maricque B, Xie M, Zhang D, Sundaram V, Edwards CA, Wang T.
  **The Human Epigenome Browser at Washington University.**
  *Nature Methods.* 2011 Nov 22;8(12):989–990. doi:[10.1038/nmeth.1772](https://doi.org/10.1038/nmeth.1772). PMID: 22127213.

### Underlying data sources (cite if relevant to your analysis)

- **Gene models** — RefSeq (`refGene`) and/or GENCODE, depending on the annotation
  set you display:
  - RefSeq: O'Leary NA, *et al.* **Reference sequence (RefSeq) database at NCBI.**
    *Nucleic Acids Research.* 2016;44(D1):D733–D745. doi:[10.1093/nar/gkv1189](https://doi.org/10.1093/nar/gkv1189).
  - GENCODE: Frankish A, *et al.* **GENCODE: reference annotation for the human and
    mouse genomes in 2023.** *Nucleic Acids Research.* 2023;51(D1):D942–D949. doi:[10.1093/nar/gkac1071](https://doi.org/10.1093/nar/gkac1071).
- **Genome assemblies** — GRCh38/hg38, GRCh37/hg19 (human) and GRCm39/mm39,
  GRCm38/mm10 (mouse) from the Genome Reference Consortium (distributed via UCSC as
  `.2bit`).

## upload to conda
```shell
# 1. Fork https://github.com/bioconda/bioconda-recipes
git clone https://github.com/DingWB/bioconda-recipes.git
cd bioconda-recipes
git checkout -b add-cytozip # create a new branch


# 2. add recipe
mkdir -p recipes/cytozip
cp /home/x-wding2/Projects/Github/cytozip/conda-recipe/meta.yaml recipes/cytozip/

# Calculate real sha256（release the first version to PyPI）：
curl -sL https://pypi.io/packages/source/c/cytozip/cytozip-0.4.3.tar.gz | sha256sum
# fill in sha256 to recipes/cytozip/meta.yaml

# test before PR
# mamba create -n bioconda-build -c conda-forge -c bioconda conda-build boa conda-verify
# conda mambabuild -c conda-forge -c bioconda recipes/cytozip
mamba create -n bioconda-build -c conda-forge -c bioconda bioconda-utils conda-build conda-forge-pinning anaconda-client
conda activate bioconda-build
bioconda-utils lint --packages cytozip
bioconda-utils build --packages cytozip
# If you see .conda / .tar.bz2 in output folder, then recipe is good, then:
git add recipes/cytozip/meta.yaml
git commit -m "Add cytozip 0.3.5"
git push origin add-cytozip
# PR to bioconda/bioconda-recipes:master, and finally:
conda install -c bioconda cytozip
# @BiocondaBot Please add label, review and merge
```

### Upload to your own conda channel （no need any more after adding the workflow）
```shell
conda create -y -p ~/Software/conda/czbuild -c conda-forge \
    conda-build conda-forge-pinning anaconda-client
# update meta.yaml (version & sha256sum)
curl -sL https://pypi.io/packages/source/c/cytozip/cytozip-0.4.6.tar.gz | sha256sum

conda activate ~/Software/conda/czbuild
rm -rf conda-build
for PY in 3.10 3.11 3.12 3.13; do
  ~/Software/conda/czbuild/bin/conda build conda-recipe --python $PY -c conda-forge -c bioconda --output-folder conda-build
done
# anaconda login # or use token: export ANACONDA_API_TOKEN=
anaconda upload conda-build/*/cytozip-*.conda -u wubinding
env m3c
conda remove cytozip
conda install -c wubinding -c bioconda cytozip
# conda config --set solver libmamba
conda install -c wubinding -c bioconda cytozip
conda install --override-channels 
  -c wubinding -c conda-forge -c bioconda "cytozip=0.4.3"
```

Automated: `.github/workflows/conda.yml` runs on every GitHub release
(linux-64 / osx-64 / osx-arm64 x py3.10-3.13) and uploads to the `wubinding`
channel. It patches `conda-recipe/meta.yaml` on the fly (`path:` source +
`SETUPTOOLS_SCM_PRETEND_VERSION`), so the bioconda recipe itself stays
PyPI-based. One-time setup: anaconda.org -> Settings -> Access -> create an API
token with `api:write`, then add it as the repo secret `ANACONDA_API_TOKEN` (Settings → Secrets and variables → Actions → new ANACONDA_API_TOKEN).
`workflow_dispatch` builds only unless the `upload` input is checked.

## Cell-type prediction (`cytozip/model.py`)

`model.py` provides a **site-likelihood (naive-Bayes) cell-type classifier**
for shallow snm3C-seq. Given a query cell's per-cytosine `mc`/`cov` `.cz` and a
set of cell-type **pseudobulk** `.cz` (deep reference), it predicts the most
likely cell type.

### Method in one paragraph

For every reference cytosine `c` and cell type `t`, the pseudobulk methylation
frequency is a Beta-shrinkage estimate
`theta[c,t] = (mc + alpha0) / (cov + alpha0 + beta0)` (kept continuous, never
binarized). A query cell with `mc`/`cov` at each site scores each type by the
aggregated per-site Bernoulli log-likelihood
`sum_c ( mc*log(theta) + (cov-mc)*log(1-theta) )`. CpG and CpH are modelled as
two independent **channels** (own frequencies + shrinkage prior), summed in
log-space with weights `lambda_cg`/`lambda_ch`, plus a class log-prior; a
softmax over types gives calibrated probabilities. The CpG/CpH split comes from
the `context` column of a `build_ref` reference `.cz`.

Only **discriminative** sites are kept: the per-site score is the across-type
range `theta.max - theta.min`; sites with score `== 0` (all types share the
same theta) are dropped because they add an identical constant to every type
and cancel in the softmax — dropping them is lossless. Use `top_cg`/`top_ch`
(keep top-N / top-fraction), `min_range_cg`/`min_range_ch` (keep score >
threshold) or `top_per_class` (balanced one-vs-rest markers per type) to prune
harder and shrink the model — but see "Site selection vs shallow cells" below:
a ~10 k-site MiSeq cell only overlaps a tiny fraction of a heavily pruned
model, so for shallow queries keep (nearly) all sites.

### How scoring is implemented (why it is fast on huge models)

Scoring is **sparse-first** — its cost scales with the *query's* covered sites
(10^4–10^7), not with the model's (up to 10^9):

1. A query chunk is decompressed once (`fetch_chunk_bytes`, zero-copy
   structured view, no whole-chunk copy). Its `cov > 0` rows are found by one
   vectorised scan of the raw bytes as `uint64` words (`_nonzero_rows`).
2. Those rows are intersected with the channel's **row-sorted `*_sites`** by
   `np.searchsorted` (`_chunk_hits`; dense fallback for bulk-like queries).
   `fit` writes `sites` sorted within every chunk's `[lo, hi)` range — this
   is an invariant scoring relies on.
3. Per channel the hits become compact **terms** `(gidx, m, 1-m)`
   (`_prepare_terms`; `max_query_*` downsampling and `cov_cap` are applied
   here), then the matching `log_theta`/`log1m_theta` rows are applied.

Step 3 has two I/O modes, because a `log_theta` row is a random 4 KB read and
network / spinning storage serves only a few thousand of those per second
(Lustre measured: ~3.9 k rows/s random vs ~4–5 GB/s sequential):

- **random** (`_score`): gather each cell's rows; fine for small / cached
  models.
- **stream** (`_stream_scores`): read the tables **sequentially once** in
  `2^20`-row blocks (`_RowReader`: large `os.pread` + prefetch) and apply every
  cell's terms in the block as a sparse `(cells × rows) @ (rows × types)`
  product. One scan serves the whole batch (~1–2 min for a 312 GB model), so
  2000 cells cost minutes instead of hours.

`stream=None` (default) picks per batch/cell: stream when the random page reads
would exceed `table pages / 256` (`_should_stream`). Batches are read in
windows and scored in groups bounded by `_TERMS_BUDGET` (4 GB of terms) so
memory stays flat. Sums are accumulated in float64 (float32 drifts by ~1e-3
over 10^6 terms). `.cz` block inflation releases the GIL, so `n_jobs` threads
scale the read phase across cores.

### Global-level adjustment — `level_adjust=True`

Shallow queries (e.g. MiSeq) often have a *global* mC-level / conversion /
platform shift relative to the deep pseudobulks (SALK045 MiSeq cells: global
mCH ~18 % below what the reference predicts). Plain naive Bayes then pulls
every cell toward whichever type has the closest global level (e.g. an
intermediate "Hybrid" type) rather than the matching site pattern. With
`level_adjust=True`, each cell gets — per channel and per candidate type — one
scalar logit offset `delta_t`, `P(meth | c, t) = sigmoid(logit(theta[c,t]) +
delta_t)`, estimated by maximum likelihood (4 Newton steps on ≤ 20 k evenly
spaced covered sites, `_level_adjusted_ll`), and the log-likelihood at that
offset is scored on all covered sites. No labels are needed. On 1003 labelled
SALK045 MiSeq cells: accuracy 0.61 → 0.79, macro-F1 0.69 → 0.72, D1-MSN recall
0.36 → 0.73. Works in both I/O modes; memory is `4 * n_types` bytes per
covered site while a cell is scored.

### Site selection vs shallow cells (measured)

Simulated cells thinned from the Subclass pseudobulks, scored with three
models fit on the same 32 pseudobulks:

| model | tables | 300 k-site cells | 30 k | 10 k | 10 M (deep) |
|---|---|---|---|---|---|
| all sites (1.2 G) | 312 GB | 1.00 | 1.00 | 1.00 | 1.00 |
| `top_cg=0.2, top_ch=0.05` (69 M) | 17 GB | 1.00 | 1.00 | 1.00 | 1.00 |
| `top_per_class=2000` (256 k) | 65 MB | 0.77 | 0.19 | 0.09 | 1.00 |

Aggressive pruning is fine for deep cells and fatal for shallow ones (a 300 k-
site cell overlaps only ~60 of 256 k markers). On the **real** SALK045 MiSeq
cells the all-sites model + `level_adjust` gave 0.79, the `top_*` model 0.73.

### Two entry points

- **`CellTypeClassifier`** — the class: `fit()` → `save()` / `load()` →
  `predict()` / `predict_batch()` / `predict_multicell()` /
  `predict_proba()` / `log_posterior()` / `site_importance()`.
- **`predict_cell_type(...)`** — a one-shot wrapper that fits (or reuses a
  saved model), predicts, and (with `outdir=`) writes everything to disk.

### Quick start

```python
from cytozip.model import CellTypeClassifier, predict_cell_type

# --- A) one-shot: fit + predict + write outputs ---
labels, proba = predict_cell_type(
    query="cells_dir_or_table_or.cz",     # see "query forms" below
    pseudobulks="pseudobulk_dir/",        # or {cell_type: path} dict
    reference="ref.cz",                   # build_ref .cz (pos/strand/context)
    level_adjust=True,                    # recommended for MiSeq / cross-platform queries
    n_jobs=-1,                            # stream=None: table scan picked automatically
    outdir="~/out")                       # writes model + predictions here

# --- B) explicit: fit once, save, reuse ---
clf = CellTypeClassifier(lambda_cg=1.0, lambda_ch=1.0)
clf.fit(pseudobulks="pseudobulk_dir/", reference="ref.cz",
        top_cg=None, top_ch=None,                  # keep all sites for shallow queries
        outdir="~/out/model")                      # memmap store straight to disk
clf.save("~/out/model")

clf = CellTypeClassifier.load("~/out/model")   # 0.5 s, arrays are mmap-ed
res = clf.predict("one_cell.cz", level_adjust=True)   # -> dict(label, confidence, proba, log_posterior)
labels, proba = clf.predict_batch(["a.cz", "b.cz"], n_jobs=-1, level_adjust=True)
```

CLI equivalent: `czip predict_cell_type -q cells/ -s pseudobulk_dir/ -e ref.cz
-o ~/out --level_adjust true -j -1` (`--stream`, `--cov_cap`, `--prefix`,
`--max_query_cg/ch`, `--top_per_class` are also exposed).

**`query` forms** (auto-detected): a single `.cz` (→ one prediction `dict`); a
**concatenated multi-cell** `.cz` (a `catcz` output; → `(labels, proba)`); a
**directory** of `.cz`; a 2-column `[cell_id, cz_path]` **table** (file or
DataFrame); a `{cell_id: path}` dict or list of paths; or a preloaded
`(mc, cov)` array pair. Local paths and **remote URLs** (`http(s)://`,
`s3://`, `gs://`, `hf://`, ...) both work.

### What `outdir/` contains

| Path | What it is |
|------|-----------|
| `<outdir>/model/` | the saved model store (see below). If it already exists and is complete, `predict_cell_type` **skips fitting** and just loads it — so `pseudobulks`/`reference` need not be re-supplied. |
| `<outdir>/predictions.csv` | one row per cell, index `cell_id`, columns `label`, `confidence` (the top softmax probability; `label='unassigned'` if below `abstain_threshold`). |
| `<outdir>/predict_proba.csv` | cell × cell_type matrix of softmax posterior probabilities (rows sum to 1), index `cell_id`. |

> The model store is written **directly** under `<outdir>/model` (real disk).
> Without `outdir` it falls back to `$TMPDIR`/`/tmp`, which on HPC is often
> RAM-backed (tmpfs) and can crash a large model with a **"Bus error"
> (SIGBUS)** — pass `outdir=` on scratch/large disk if you hit that.

### `model/` directory — file formats

A saved model is a small **self-contained directory** of uncompressed NumPy
arrays plus one JSON. Arrays are stored uncompressed on purpose so `load()` can
**memory-map** them (`mmap_mode='r'`) and score chunk-by-chunk without ever
holding the full `(n_sites × n_types)` table in RAM.

```
model/
├── meta.json            # all scalars + axis + per-channel layout
├── cg_log_theta.npy     # float32 (n_cg,  n_types)  = log(theta)   CpG channel
├── cg_log1m_theta.npy   # float32 (n_cg,  n_types)  = log(1-theta) CpG channel
├── cg_sites.npy         # int32   (n_cg,)           reference-row index per site (sorted within each chunk)
├── ch_log_theta.npy     # float32 (n_ch,  n_types)  = log(theta)   CpH channel
├── ch_log1m_theta.npy   # float32 (n_ch,  n_types)  = log(1-theta) CpH channel
└── ch_sites.npy         # int32   (n_ch,)           reference-row index per site
```

Only the channels that have sites are written (a CG-only model has no `ch_*`).

**`meta.json` fields**

| Field | Meaning |
|-------|---------|
| `format` / `version` | `"cytozip.CellTypeClassifier"` / schema version (`3`). |
| `alpha0_cg`,`beta0_cg`,`alpha0_ch`,`beta0_ch` | the Beta shrinkage prior actually used per channel. |
| `lambda_cg`,`lambda_ch` | CpG/CpH log-space channel weights. |
| `mc_col`,`cov_col`,`context_col` | column names expected in the `.cz` inputs. |
| `cell_types` | ordered list of class names → this is the **column order** of the `*_log_theta.npy` matrices and of `predict_proba`. |
| `cell_counts` | per-type reference cell counts (or `null`) for the abundance prior. |
| `chunk_keys` | ordered list of chunk keys, e.g. `[["chr1"], ["chr2"], ...]` — the reference axis order. |
| `chunk_lens` | per-chunk reference row count (aligned to `chunk_keys`); `sum == n_full`. |
| `n_full` | total number of reference cytosines (the full all-C axis length). |
| `cg`,`ch` | per-channel layout (or `null`): `alpha0`,`beta0`,`n_sites`, and `chunks = {chunk_id: [lo, hi]}` where `chunk_id` is the **index into `chunk_keys`** and `[lo, hi)` is the row range of that chunk inside the channel's concatenated arrays. |

**How to read the arrays directly**

```python
import json, numpy as np, os
d = os.path.expanduser("~/out/model")
meta = json.load(open(f"{d}/meta.json"))
types = meta["cell_types"]                    # column order

lt = np.load(f"{d}/cg_log_theta.npy", mmap_mode="r")   # (n_cg, n_types) float32
si = np.load(f"{d}/cg_sites.npy")                       # (n_cg,) int32

theta = np.exp(lt[:])                          # methylation frequency per site×type
# site i belongs to chromosome/chunk via meta['cg']['chunks']:
#   for chunk_id, (lo, hi) in meta['cg']['chunks'].items():
#       chrom = meta['chunk_keys'][int(chunk_id)][0]
#       si[lo:hi] are that chrom's reference-row indices for these sites
```

- `*_log_theta.npy[i, t]` = `log(theta[site i, type t])` → `exp` to get the
  methylation frequency (0–1) of cell type `t` at that site.
- `*_log1m_theta.npy` = `log(1 - theta)` (precomputed only to speed scoring;
  it is recoverable as `log1p(-exp(log_theta))`).
- `*_sites.npy[i]` = the **row index within that chromosome's reference axis**
  of site `i` (i.e. which reference cytosine), **ascending within each
  chunk's `[lo, hi)`** (scoring binary-searches it). Map to a genomic
  coordinate by reading the same `build_ref` reference `.cz` chunk at that row
  (or, more conveniently, use `site_importance(reference=...)`).

Because `load()` only mmaps these, a model can be **100s of GB on disk yet
score with a small RAM footprint** (the 312 GB all-sites BG model loads in
0.5 s and scores 1000 MiSeq cells in ~4 min on 16 threads); pruning at fit
time (`top_*` / `min_range_*` / `top_per_class`) shrinks the tables but costs
accuracy on shallow cells.

### Biological interpretation — `site_importance()`

`clf.site_importance(reference=None, top=None, include_theta=True)` ranks the
model's kept cytosines by how discriminative they are and returns a
`pandas.DataFrame` sorted by importance. **Importance is exactly the signal
`fit()` selects on**: the across-cell-type methylation-frequency range
`theta.max - theta.min`. Large values = differentially methylated across cell
types (the biologically meaningful markers).

```python
imp = clf.site_importance(reference="ref.cz", top=1000)   # top 1000 markers
imp.to_csv("top_sites.csv", index=False)
```

Output columns:

| Column | Meaning |
|--------|---------|
| `context` | `CG` or `CH`. |
| `chrom` | chromosome (from the model's chunk key). |
| `ref_row` | index within that chromosome's reference axis (= `*_sites.npy` value). |
| `importance` | `theta.max - theta.min` across cell types (bigger = more discriminative). |
| `top_type` | cell type with the **highest** methylation at that site. |
| `min_type` | cell type with the **lowest** methylation there. |
| `pos`,`strand`,`ref_context` | genomic coordinate / context (only when `reference=` is given). |
| one column per cell type | that type's `theta` (methylation frequency), when `include_theta=True`. |

Typical uses: group by `context` for CG vs CH markers; annotate `pos` against
genes/enhancers/DMRs; for a target cell type, filter `top_type == <type>` with
high `importance` to get that type's characteristic (hyper-methylated) markers.
For large models pass `top=` to bound the table.

### Per-cell-type motif FASTA — `top_cytosine_fasta()`

`top_cytosine_fasta(importance, genome, ...)` turns a `site_importance` table
(built with `reference=` so it has `pos`/`strand`) into flanking-sequence
FASTA: for each cell type and each context (CG / CH), it takes the `top_n` most
important cytosines and extracts `flank` bp on each side from a genome FASTA
(minus-strand sites are reverse-complemented so the C stays centred). Feed the
per-type files to a motif finder (MEME/HOMER).

```python
from cytozip.model import top_cytosine_fasta

imp = clf.site_importance(reference="ref.cz")            # must include pos/strand
top_cytosine_fasta(
    imp, genome="genome.fa",          # indexed (.fai beside it) or pysam.FastaFile
    flank=50, top_n=200,              # window = 2*flank+1 bp, top 200 per (type, context)
    group_col="top_type",             # or "min_type"
    out_fasta="~/out/top_motifs.fa",  # one combined FASTA
    split_dir="~/out/motifs")         # + one FASTA per <cell_type>.<context>.fa
```

FASTA headers encode everything: `>{cell_type}|{context}|{chrom}:{pos}:{strand}|imp={importance}`.
Needs `pysam` (reads the genome via a `.fai` index); `pos_base` defaults to 1
(1-based coordinates), and edge windows are dropped unless
`drop_incomplete=False`.

### Other predict-time options

- `level_adjust` (bool): per-cell/per-type global logit offset, see above.
  Recommended whenever queries and pseudobulks differ in platform or depth.
- `stream` (`None`/`True`/`False`): sequential table scan vs per-cell random
  row reads; `None` decides automatically (see "How scoring is implemented").
- `cov_cap` (int): cap each site's effective coverage keeping `mc/cov`;
  `cov_cap=1` makes deep snm3C cells score on the same per-site scale as
  shallow cells (reads at one cytosine measure the same molecule, so they are
  not independent draws).
- `max_query_cg` / `max_query_ch` (on `predict*`): randomly keep at most that
  many of the query's **covered** cytosines per channel (downsampling); `None`
  uses all. Re-drawn per cell. With streaming there is no longer a speed
  reason to downsample shallow cells — use all their sites.
- `contexts`: `'cg'`, `'ch'` or `'cg+ch'` (one model serves all three).
- `prior_alpha` + `cell_counts`: temper the abundance prior (`0` = uniform).
- `abstain_threshold`: label a cell `'unassigned'` when top probability is below it.

## Bulk deconvolution (`deconvolve` / `deconvolve_bulk`)

The **same** cell-type pseudobulk reference used for classification can also
**deconvolve a bulk sample into cell-type fractions**. Instead of asking "which
single type is this cell?", deconvolution asks "what mixture of cell types
produced this bulk?" — given a bulk **WGBS** `.cz` (or a methylation-**array**
beta profile) and the per-type reference frequencies `theta[c,t]`, it solves
for fractions `f_t` such that `bulk_beta[c] ≈ sum_t f_t * theta[c,t]`.

### Method in one paragraph

At the model's discriminative (marker) sites, the bulk methylation level
`beta[c] = mc/cov` is modelled as a **coverage-weighted linear mixture** of the
reference cell types. The fractions are found by **constrained least squares**:
non-negativity (`f_t ≥ 0`) via NNLS, plus (by default) a **sum-to-one**
equality `sum_t f_t = 1` via SLSQP — a Houseman/CIBERSORT-style reference-based
deconvolution. Deep sites weigh more (`weight = cov`); a methylation array
(beta only, no coverage) falls back to ordinary least squares.

### Entry points

- **`CellTypeClassifier.deconvolve()`** — one bulk → a `pandas.Series` of
  fractions (index = cell types); `.attrs['r2']` / `.attrs['n_sites']` report
  fit quality. Also `deconvolve_batch()` (many bulks → a fractions DataFrame)
  and `deconvolve_multicell()` (many bulks packed in one cat `.cz`).
- **`deconvolve_bulk(...)`** — one-shot wrapper that fits (or reuses a saved
  model) and deconvolves, mirroring `predict_cell_type(...)`.

### Quick start

```python
from cytozip.model import CellTypeClassifier, deconvolve_bulk

# --- A) one-shot: fit reference + deconvolve + write fractions.csv ---
frac = deconvolve_bulk(
    query="bulk_wgbs.cz",                 # a .cz / dir / table / cat .cz / beta array
    pseudobulks="pseudobulk_dir/",        # or {cell_type: path} dict
    reference="ref.cz",                   # build_ref .cz (pos/strand/context)
    contexts="cg",                        # "cg" (default) | "ch" | "cg+ch"
    top_cg=50000,                         # prune markers to keep the model small
    outdir="~/out")                       # writes model + fractions.csv here

# --- B) explicit: reuse a fitted/saved model ---
clf = CellTypeClassifier.load("~/out/model")     # mmap-ed, low RAM
frac = clf.deconvolve("bulk_wgbs.cz", contexts="cg")
print(frac)                    # Series: fraction per cell type (sums to 1)
print(frac.attrs["r2"], frac.attrs["n_sites"])   # fit quality

# many bulks at once -> DataFrame (rows = samples, cols = types + r2 + n_sites)
frac_df = clf.deconvolve_batch(["bulkA.cz", "bulkB.cz"], contexts="cg", n_jobs=-1)
```

### Options

| Option | Meaning |
|--------|---------|
| `contexts` | `'cg'` (default; the only choice for arrays, and the usual one for WGBS), `'ch'`, or `'cg+ch'` to use both channels jointly. |
| `weight_by_cov` | weight each site by its bulk coverage (weighted LS). Default `True`; ignored for array beta input (no coverage). |
| `sum_to_one` | constrain fractions to sum to 1 (default `True`). `False` → plain NNLS (fractions need not sum to 1). |
| `allow_unknown` | with `sum_to_one=True`, relax to `sum ≤ 1` and report the remainder as an extra **`'unknown'`** fraction (an unmodelled compartment). |
| `min_cov` | only use bulk sites with `cov ≥ this` (default 1). |
| `n_jobs` | threads for `deconvolve_batch` / `deconvolve_multicell`. |

### Methylation-array (beta) input

An array (e.g. Illumina 450K/EPIC) has no coverage — pass a **full-axis 1-D
beta `np.ndarray`** aligned to the reference axis; it is treated as unit
coverage (`beta = mc/cov`), so weighting falls back to ordinary least squares.
Use `contexts='cg'` (arrays are CpG-only).

```python
import numpy as np
beta = np.load("array_beta_full_axis.npy")   # length == n reference cytosines
frac = clf.deconvolve(beta, contexts="cg")
```

### `query` forms & outputs

`deconvolve` / `deconvolve_bulk` accept the same auto-detected `query` forms as
`predict_cell_type` — a single `.cz`, a **cat** multi-sample `.cz`, a
**directory**, a `[sample_id, cz_path]` **table**, a `{sample_id: path}` dict /
list, a preloaded `(mc, cov)` pair, or (bulk-only) a full-axis **beta** array.
A single sample returns a `Series`; anything batch-like returns a DataFrame
(rows = samples; columns = cell-type fractions [+ `'unknown'`] then `r2`,
`n_sites`). With `outdir=`, fractions are written to `<outdir>/fractions.csv`
and the fitted model reused from `<outdir>/model` if already complete.

## Peak calling from methylation (`call_peaks` / `call_peaks_bdg`)

CpG **hypomethylation** marks open chromatin / regulatory elements, so the
per-site **unmethylated count** `umc = cov - mc` can be used as an ATAC-like
signal and fed to **MACS3** for peak calling. Two routes are provided (both in
`cytozip/dmr.py`), and both run on a **pseudobulk** single-track `.cz` (merge
same-type cells first with `merge_cz`; single cells are too sparse).

> **Always pass a coverage control** (`control='cov'`). `umc` is confounded by
> depth and CpG density; using total `cov` as the MACS3 input track makes peaks
> reflect *local unmethylation enrichment* (`umc/cov` above the global rate),
> not just deeply covered / CpG-island regions.

### Two routes

| | `call_peaks` (pseudo-reads) | `call_peaks_bdg` (bedGraph) |
|---|---|---|
| How | expands each site into `umc` pseudo-reads → `macs3 callpeak` | difference-array pileup → `macs3 bdgopt`→`bdgcmp`→`bdgpeakcall` |
| Memory | grows with `sum(umc)` (large on deep pseudobulks) | `O(n_sites)`, independent of `sum(umc)` |
| Output | `<name>_peaks.narrowPeak` (+ MACS3 files) | `<name>_peaks.narrowPeak` |
| Use when | small/medium tracks, want full MACS3 output | deep pseudobulks (recommended) |

### Quick start

```python
import cytozip as czip

# A) pseudo-read route + coverage control
czip.call_peaks(
    input="pseudobulk.cz", reference="mm10.allc.cz",
    index="mm10.CGN.index",        # CpG-only (CpH is a different signal)
    control="cov",                 # coverage control track (macs3 -c) — recommended
    genome_size="mm", fragment_size=300, qvalue=0.05,
    name="celltypeA")

# B) memory-efficient bedGraph route (preferred for deep pseudobulks)
czip.call_peaks_bdg(
    input="pseudobulk.cz", reference="mm10.allc.cz",
    index="mm10.CGN.index", control="cov",
    ext=300, method="ppois", cutoff=2.0,   # cutoff = -log10(p) for ppois
    name="celltypeA")
```

CLI:

```bash
czip call_peaks     -I pseudobulk.cz -r mm10.allc.cz -s mm10.CGN.index \
                    --control cov -g mm -n celltypeA
czip call_peaks_bdg -I pseudobulk.cz -r mm10.allc.cz --index mm10.CGN.index \
                    --control cov --ext 300 --cutoff 2.0 -n celltypeA
```

### Key options

| Option | Meaning |
|--------|---------|
| `signal` | `'unmeth'` = `cov-mc` (default, open-chromatin proxy) or `'meth'` = `mc`. |
| `control` | coverage-bias control track: `'cov'` (recommended) / `'mc'`. `call_peaks` also accepts `None` (genome background only, less specific); `call_peaks_bdg` always uses one. |
| `index` | context-filter index (e.g. a CpG-only `index_context` output) — use CpG for open chromatin. |
| `min_cov` | drop sites with `cov <` this (default 1). |
| `fragment_size` / `ext` | bp each site's count is spread over (default 300). |
| `qvalue` (`call_peaks`) | MACS3 `callpeak -q` cutoff. |
| `method` / `cutoff` / `min_len` / `max_gap` (`call_peaks_bdg`) | `bdgcmp` score method (`ppois`…), `bdgpeakcall` score cutoff, min peak length (default `ext`), max merge gap (default `ext//2`). |

`to_bedgraph(...)` additionally dumps a per-site `unmeth` / `meth` /
`frac_unmeth` bedGraph for browsers or manual `macs3 bdgpeakcall`.

> MACS3's Poisson model is an approximation to `umc ~ Binomial(cov, 1-p)`, so
> treat the reported p/q values as ranking thresholds, not exact FDR.

## Multi-reference pooling (`merge_cz_multiref` / `cz_to_anndata_multiref`)

The regular `merge_cz` and `cz_to_anndata` assume **every** per-cell `.cz` is
row-aligned to **one shared reference** (reference-less `mc`/`cov` where row
`i` is the reference's `i`-th cytosine). That breaks when cells come from
**different donors mapped to donor-specific genomes**: the same genomic
coordinate can be a C in one donor but not another (SNP), or a CG in one donor
but a CH in another. Then row `i` means a *different* position across donors,
so a plain row-wise sum (or a single `reference=`) is wrong.

The `*_multiref` variants fix this by aligning on **genomic coordinate
`(chrom, pos)`** instead of row index. Each cell declares its own reference
(and optional context index) via a single **`cz_table`**.

### The `cz_table`

A pandas DataFrame or a headered TSV, one row per cell. Recognised columns
(resolved by `cytozip.merge._resolve_cz_table`; path columns are
`expanduser`+`abspath`'d):

| Column | Required | Meaning |
|--------|----------|---------|
| `path` | ✅ | per-cell reference-less `.cz` (`mc`/`cov`) |
| `reference` | ✅ | that cell's own reference `.cz` (cells from the same donor repeat the same path) |
| `index` | optional | that cell's 1-D context index `.cz` (CG/CH); blank/NaN = no context filter. Used by `cz_to_anndata_multiref` only |
| `cell_id` | optional | row label; default = `basename(path)` with `ext` (or `.cz`) stripped |
| `cell_type` | for `merge_cell_type_multiref` | grouping column |

```
cell_id	path	reference	index	cell_type
c1	cells/c1.cz	ref/donor1.allc.cz	ref/donor1.CGN.idx.cz	Neuron
c2	cells/c2.cz	ref/donor2.allc.cz	ref/donor2.CGN.idx.cz	Neuron
c3	cells/c3.cz	ref/donor1.allc.cz	ref/donor1.CGN.idx.cz	Astro
```

There is no separate "donor" concept — the donor is *implicitly* the
`reference` value, so cells sharing a reference are grouped automatically.

### `merge_cz_multiref` — pseudobulk pooling

Sums `mc`/`cov` across cells onto a common **`target_reference`** axis
(typically the standard-genome `allc.cz`). The output is reference-less and
row-aligned to `target_reference` (so downstream tools attach coordinates the
same way as any other pseudobulk `.cz`).

**Principle (per chromosome):**

1. Read the target reference `pos` (and `context`) → output axis of length `N`;
   init `mc_sum` / `cov_sum` zeros of length `N`.
2. Group cells by their `reference`. For each reference:
   * read that reference's `pos` (and `context`);
   * map each of its rows to a target row with
     `np.searchsorted(target_pos, ref_pos)`, keeping only rows where the
     coordinate matches (and, unless `context_policy='ignore'`, where the
     context matches too);
   * sum that reference's cells **row-aligned** (fast `+=`) on the valid subset;
   * **scatter-add** the group total into `mc_sum` / `cov_sum` at the mapped
     target indices (positions are unique per chrom on both axes, so each
     target row is hit at most once per reference).
3. Clip to the output dtype, write the chrom shard; `catcz` shards → output.

The mapping is computed **once per reference** and reused across all that
reference's cells, so the per-cell cost is just a decode + gather + `+=`.
Work is parallelised across chromosomes (`jobs`).

**Mismatch handling:**

* Position in a donor reference but **not** in the target (donor-specific SNP
  C) → dropped.
* Target position **absent** from a donor (mutated away) → that donor
  contributes no coverage there.
* `context_policy` controls how the per-position context (the actual
  trinucleotide, e.g. `CGA` / `CAG`, stored in both the cell's reference and
  the target) is matched:
  - `'strict'` (default) → require the exact 3-mer. A downstream SNP that
    changes the +2 base (`CGA` → `CGG`, still a CpG) is a mismatch and dropped.
  - `'category'` → only distinguish CG vs CH (2nd base `G` or not), so the CpG
    above stays pooled while a true CG↔CH change is separated.
  - `'ignore'` → pool purely by coordinate, regardless of context.

```python
import cytozip as cz            # merge_cz_multiref is exported from cytozip.merge

cz.merge_cz_multiref(
    cz_table="cells.tsv",                       # or a pandas DataFrame
    target_reference="hg38_with_chrL.allc.cz",  # common output axis
    output="Neuron.pseudobulk.cz",
    context_policy="strict",                    # 'strict' (default) | 'category' | 'ignore'
    formats=["H", "H"],                         # uint16 mc,cov
    jobs=24)
```

```shell
czip merge_cz_multiref --cz_table cells.tsv \
  --target_reference hg38_with_chrL.allc.cz \
  -O Neuron.pseudobulk.cz --context_policy strict -j 24
```

**`merge_cell_type_multiref`** is a thin wrapper: it groups `cz_table` by its
`cell_type` column and calls `merge_cz_multiref` once per type, writing
`{outdir}/{cell_type}.cz`.

```shell
czip merge_cell_type_multiref --cz_table cells.tsv -O pseudobulk_dir/ \
  --target_reference hg38_with_chrL.allc.cz -j 64
```

### `cz_to_anndata_multiref` — per-cell feature matrix

Builds a `(n_cells, n_features)` AnnData exactly like `cz_to_anndata`, but each
cell is aggregated with **its own reference** (for the `pos` axis) and its own
optional context `index`.

**Why no coordinate pooling is needed here:** the output is *per-cell*, so each
cell independently maps its `mc`/`cov` onto the feature intervals using its own
reference. There is no cross-cell row alignment to get wrong. Context mismatch
is handled naturally by the per-cell `index` column: a CG-in-donor1 /
CH-in-donor2 position is included by donor1's CG index and excluded by donor2's
CG index, so each cell is counted correctly.

Cells are grouped by `(reference, index)` so each reference position map and
context index is opened/resolved **once** per group and reused; groups with
`jobs>1` run a fresh process pool pinned to that group's reference+index (no
cross-reference contamination). Only per-cell files are supported (a merged
multi-donor `.cz` cannot be split back to per-donor references).

```python
from cytozip.features import cz_to_anndata_multiref

adata = cz_to_anndata_multiref(
    cz_table="cells.tsv",              # path column = per-cell .cz; reference + optional index
    features="genes.gtf",             # BED / GTF path, DataFrame, or int bin size
    output="Neuron.genes.h5ad",
    score="posterior_frac",
    jobs=24)
```

```shell
czip cz_to_anndata_multiref --cz_table cells.tsv -f genes.gtf \
  -O Neuron.genes.h5ad -j 24
```

> If your per-cell `.cz` already contain only the target context (e.g.
> donor-specific `CGN` files), omit the `index` column entirely.

## Single-cytosine matrix (`cz_to_anndata_sites`)

`cz_to_anndata` aggregates over *regions* (genes / bins / BED). When you need
the methylation level of **every cytosine in many cells** — e.g. per-CpG raw
fractions or posterior fractions for a site-level model — use
`cz_to_anndata_sites`. It is the fastest route in cytozip for this:

* each cell's chromosome chunk is bulk-decompressed **once** (parallel
  libdeflate; or block-gathered when the context index selects <~1.5% of
  rows), the rows are restricted to the context index, and only **covered**
  sites (`cov >= min_cov`) are kept;
* the result is assembled as **sparse CSR** `layers['mc']` / `layers['cov']`
  (`uint32`) — no dense `n_cells x n_sites` intermediate. Single-cell data is
  ~2-5% covered, so memory is ≈ `nnz * 12 B` (int32 index + mc + cov);
* `.X` is computed on the stored entries only: raw `mc/cov` or the per-cell
  empirical-Bayes posterior mean `(mc + a_c) / (cov + a_c + b_c)` (same
  Beta-Binomial fit as `cz_to_anndata`; `a_c, b_c, prior_mean, rho` land in
  `adata.obs`).

Benchmark (hg38, 300 single cells, chr19, CGN index = 2.21M sites,
nnz = 13.6M): **8.8 s** with `jobs=8`, 27 s with `jobs=1` (file opens on
GPFS dominate). The dense alternative (`CzWindowLoader.load_chrom` + numpy)
takes ~160 s and 5 GB for the same matrix.

### Quick start

```python
import cytozip as cz

adata = cz.cz_to_anndata_sites(
    "pseudobulk/cells/",                 # dir of per-cell .cz, a list of paths,
                                         # or ONE catcz-merged .cz (chrom, cell_id)
    reference="~/Ref/hg38/hg38_with_chrL.allc.cz",
    index="~/Ref/hg38/hg38_with_chrL.CGN.cz",   # CG sites only (strongly recommended)
    chroms=["chr19"],                    # one or more chromosomes, in this order
    score="posterior_frac",              # or 'frac' | 'mc' | 'cov' | 'umc'
    min_cov=1,                           # cov < min_cov -> treated as uncovered
    jobs=8,
    output="chr19.CG.sites.h5ad")

adata                     # AnnData: obs = cells, var = sites
adata.var.head()          # chrom, start (0-based), end, pos (1-based), strand, context
adata.layers["mc"]        # csr_matrix uint32, covered sites only
adata.layers["cov"]       # same sparsity pattern as mc
adata.X                   # csr_matrix float32 posterior fraction on covered sites
adata.obs[["alpha", "beta", "prior_mean", "rho"]]   # per-cell Beta prior
```

```shell
czip cz_to_anndata_sites -I pseudobulk/cells/ -r hg38.allc.cz -s hg38.CGN.cz \
     -c chr19 --score posterior_frac -O chr19.CG.sites.h5ad -j 8
# a catcz-merged input works the same:
czip cz_to_anndata_sites -I all_cells.cz -r hg38.allc.cz -s hg38.CGN.cz -c chr1,chr2 -O out.h5ad -j 8
```

### Working with the result

Uncovered sites are **implicit zeros** in `.X` and every layer (default
`nan_policy='zero'`), *not* measured zeros. The covered mask is the stored
structure of `layers['cov']`:

```python
import numpy as np
from cytozip.features import covered_mask, to_dense

mask = covered_mask(adata)                 # sparse bool, True where cov > 0
mc, cov = adata.layers["mc"], adata.layers["cov"]        # identical sparsity pattern
frac = cov.astype(np.float32); frac.data = mc.data / cov.data   # raw frac, sparse

# dense views only when you really need them (n_cells * n_sites * 4 bytes!)
X_nan = to_dense(adata, fill="nan")          # NaN at uncovered sites
X_prior = to_dense(adata, fill="prior_mean") # fill each cell's prior mean (posterior_frac)

# per-site summaries without densifying
cov = adata.layers["cov"]
n_cells_covered = np.diff(cov.tocsc().indptr)            # cells covering each site
mean_frac = np.asarray(adata.X.sum(0)).ravel() / np.maximum(n_cells_covered, 1)
keep = n_cells_covered >= 10                             # e.g. sites seen in >= 10 cells
adata_f = adata[:, keep].copy()
```

Tips

* **Memory / scale.** `n_sites` is the number of index rows (CGN ≈ 28M for
  hg38); `var` holds one string name per site, so build genome-wide
  matrices **per chromosome** (`chroms=[...]`) and concatenate / filter
  afterwards, or pass `use_samples=` to subset cells.
* `nan_policy='nan'` / `'prior_mean'` densify `.X` — only for small matrices.
* `var_names='pos'` gives bare positions (unique only within one chromosome).
* Cells whose chunk has a different row count than the reference (not
  row-aligned) are skipped for that chromosome with a warning; a file lacking
  `mc`/`cov` columns (a reference or index file inside the input directory)
  raises a clear error — point `-I` at the cell files only.
* Compared with `pivot_fraction` (wide TSV of `%.3g` fractions for browsing)
  this produces an analysis-ready sparse AnnData with counts, posterior and
  per-cell priors; use `pivot_*` only when a text table is the goal.

## To-Do List
- [x] Peak calling using umc (see "Peak calling from methylation" above)
- [x] Cell type prediction using Bayes model (see "Cell-type prediction" above)
- [x] Bulk deconvolution into cell-type fractions (see "Bulk deconvolution" above)
- [x] Online cz visualizing tool: modify pyGenomeTrack to support .cz file
- [ ] Benchmark time usage and memory usage for ALLCools -> mcds -> h5ad and cz2anndata for single-cell and pseodubulk data.
