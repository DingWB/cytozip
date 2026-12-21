# cytozip: index-free, chunk-compressed storage for scalable single-cell DNA methylation analysis
[![Anaconda-Server Badge](https://anaconda.org/bioconda/cytozip/badges/version.svg)](https://anaconda.org/bioconda/cytozip)
[![Anaconda-Server Badge](https://anaconda.org/bioconda/cytozip/badges/platforms.svg)](https://anaconda.org/bioconda/cytozip)
[![Anaconda-Server Badge](https://anaconda.org/bioconda/cytozip/badges/downloads.svg)](https://anaconda.org/bioconda/cytozip)

A scalable, cloud-native ecosystem for single-cell and population DNA methylation analysis
## Installation
### conda
https://anaconda.org/bioconda/cytozip
```shell
mamba install -c wubinding -c bioconda -c conda-forge cytozip
# or
conda install -c wubinding -c bioconda -c conda-forge cytozip
# -c wubinding is optional, which may be the latest version
# keep -c conda-forge: without it the solver can pick bioconda's ancient
# anndata-0.6.22 (ModuleNotFoundError: No module named 'pandas.core.index')
```

### pip
```shell
# Prerequisites (one of):
conda install -c bioconda htslib libdeflate samtools         # recommended (Linux & macOS)
# apt-get install libhts-dev libdeflate-dev samtools          # Debian/Ubuntu
# brew install libdeflate htslib samtools libomp              # macOS (Homebrew)
pip install cytozip
# or reinstall
pip uninstall -y cytozip && pip install git+http://github.com/DingWB/cytozip

```

### Supported platforms
| | Linux | macOS (Intel / Apple Silicon) | Windows |
|---|---|---|---|
| conda / pip install | yes | yes | not supported natively (use WSL) |
| multi-threaded inflate / DMR (OpenMP) | gcc | conda-forge clang + `llvm-openmp`, or Homebrew `libomp`; plain Apple clang builds a single-threaded fallback | – |
| `bam_to_cz` fast htslib backend | yes | yes (htslib from conda/Homebrew); otherwise falls back to `samtools mpileup` | – |

On macOS `setup.py` probes the compiler: with conda-forge compilers (`conda install c-compiler llvm-openmp`)
or Homebrew `libomp` the extensions are built with OpenMP; with stock Apple clang they build without it
(`prange` loops run serially) — everything still works, only block inflate and DMR permutation run on one core.
Windows is not supported because `pysam` / `htslib` / `samtools` have no Windows builds; use WSL2.

## Implementation
|                                  | allcools | ballcools | cytozip |
| -------------------------------- | -------- | --------- | ----- |
| Format                           | .tsv.gz  | .ballc    | .cz   |
| Compression algorithm            | bgzip    | bgzip     | cytozip |
| Support Random Access ?          | Yes      | Yes       | Yes   |
| Need extra index file for query? | Yes      | yes       | No    |
| Quickly Merge?                   | No       | No        | Yes   |

![img.png](docs/images/tab1.png)
<!---
![docs/images/img.png](docs/images/design.png)
-->
## Usage

[Documentation](https://dingwb.github.io/cytozip)

### mhb: binary mHap (read-level haplotype) files

`cytozip.mhap` stores mHap records (`chrom start end vector count strand`, as produced by
`yap`'s `bam2mhap`, mHapSuite or mHapTk) in a self-contained binary container `.mhb`: columnar
blocks (varint positions, bit-packed vectors, deflate) with the block index in the file footer, so
no `.tbi` is needed. A single-cell file is ~2.3x smaller than `.mhap.gz + .tbi` and loads
10-20x faster; the index gives read counts, chromosome slices and region queries directly.

```shell
czip mhap to_mhb -I 'mhap/*.mhap.gz' -j 48            # text -> binary (and back: czip mhap to_mhap)
czip mhap view -I cell.CG.mhb -r chr1:10000-20000    # print records as mhap text (--info: header)
czip mhap merge -I 'mhap/*.CG.mhb' -O pseudobulk.CG.mhb -j 96   # pseudobulk merge, counts summed
czip mhap downsample -I pseudobulk.CG.mhb -n 50000000           # exact read-level downsampling
czip mhap to_cz -O cell.cz -r ref.allc.cz --cg cell.CG.mhb --ch cell.CH.mhb  # call mc / cov into .cz
czip mhap tanghulu -I pseudobulk.CG.mhb -r chr1:1000000-1001000 --reference ref.allc.cz -O tanghulu.pdf
czip mhap r2 -I pseudobulk.CG.mhb -r chr1:1000000-1002000 --reference ref.allc.cz -O r2.pdf
```

Optional dependencies: `isal` (3x faster deflate / gzip), `pyarrow` (faster text parsing),
`matplotlib` (plots). `yap` writes `.mhb` directly with `mhap_format = mhb` in the mapping config.

## Example dataset

[https://figshare.com/articles/dataset/cytozip_example_data/32095567](https://figshare.com/articles/dataset/cytozip_example_data/32095567)
