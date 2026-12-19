# Batch conversion of methylation array samples with `array2cz` [Python]

> Contributed by [Avik Singh](https://github.com/SinghAVik); source: [SinghAVik/CZBenchmarks/array2cz_User_Guide.md](https://github.com/SinghAVik/CZBenchmarks/blob/main/array2cz_User_Guide.md).

This walkthrough converts Illumina methylation array data from GEO to `.cz` files. The result is one `.cz` file for each sample and one reference file for the probes. The example is GSE41826: 145 samples on the HumanMethylation450 (450K) array. The probe positions are on the hg19 genome build.

**What you get**

* `cz/samples/`: 145 sample files, one for each GSM ID (for example `GSM1024873.cz`).
* `cz/hm450_probes.cz`: the probe reference file.
* `cz/sample_sheet.tsv`: the sample information from GEO (title, GSM ID, diagnosis, sex, age and other fields).

## 1. Setup

Install cytozip for Python:

```shell
pip install cytozip
```

Make folders for sample data and outputs:

```shell
mkdir -p GSE41826/raw GSE41826/cz/samples && cd GSE41826
```

Download the GSE41826 series matrix:

```shell
wget -P raw/ https://ftp.ncbi.nlm.nih.gov/geo/series/GSE41nnn/GSE41826/matrix/GSE41826_series_matrix.txt.gz
```

Download the associated Illumina HumanMethylation450 chip manifest:

```shell
wget -P raw/ https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL13nnn/GPL13534/suppl/GPL13534_HumanMethylation450_15017482_v.1.1.csv.gz
```

Optional: download the GenomeStudio FinalReport for the detection p-value of each probe in each sample.

```shell
wget -P raw/ https://ftp.ncbi.nlm.nih.gov/geo/series/GSE41nnn/GSE41826/suppl/GSE41826_FinalReport_zkaminsky_CETStrimmed.txt.gz
```

## 2. Convert the data

`array2cz` needs two tables:

* A long table with one row for each probe in each sample. It has the columns `sample_id`, `probe_id`, and one column for each value to store, for example `beta` and `pval`.
* A manifest with one row for each probe. It has the columns `probe_id`, `chrom` and `pos`, plus other probe information to keep.

Steps 2.1 to 2.5 make these tables from the downloaded files. Steps 2.6 to 2.8 run the conversion.

Start Python in the `GSE41826/` folder, and import the two packages:

```python
import pandas as pd
from cytozip.array import array2cz
```

### 2.1 Load the beta values

```python
betaMatrix = pd.read_csv(
    "raw/GSE41826_series_matrix.txt.gz",
    sep="\t",     # the file is tab-separated
    comment="!",  # skip the header lines; the first line left is the column names
    index_col=0   # use the probe IDs (column ID_REF) as the row index
)
```
Test the betaMatrix:

```python
print(betaMatrix.shape)
print(betaMatrix.iloc[:3, :4])
```

```text
(480492, 145)
            GSM1024873  GSM1024874  GSM1024875  GSM1024876
ID_REF                                                    
cg00000029    0.623261    0.511191    0.563197    0.540890
cg00000108    0.933737    0.947231    0.937874    0.936387
cg00000109    0.784065    0.783920    0.897161    0.827485
```

### 2.2 Save the sample information

Read the `!Sample_` lines from the header of the series matrix. Each line holds one field, with one value for each sample:

```python
header = pd.read_table(
    "raw/GSE41826_series_matrix.txt.gz",
    header=None,
    names=range(len(betaMatrix.columns) + 1),  # the field name, then one value for each sample
    nrows=100,  # the header of GSE41826 has 64 lines
    dtype=str
)
count = header[0].groupby(header[0]).cumcount()
header[0] = header[0].where(count == 0, header[0] + "_" + count.astype(str))

isSample = header.iloc[:, 0].str.startswith("!Sample_")
sampleSheet = header[isSample].set_index(0).T
sampleSheet.to_csv("cz/sample_sheet.tsv", sep="\t", index=False)
```

```python
print(sampleSheet.shape)
print(sampleSheet[["!Sample_geo_accession", "!Sample_title", "!Sample_characteristics_ch1_1"]].head(3))
```

```text
(145, 35)
0 !Sample_geo_accession !Sample_title !Sample_characteristics_ch1_1
1            GSM1024873        5175-G         diagnosis: Depression
2            GSM1024874        5175-N         diagnosis: Depression
3            GSM1024875         813-N            diagnosis: Control
```

### 2.3 Prepare the manifest

The manifest has three blocks: `[Heading]` (lines 1 to 7), `[Assay]` (one row for each probe), and `[Controls]` (control probes). Read the probe ID, chromosome and position that `array2cz` needs, plus the strand and design type, and give the columns the names that `array2cz` uses:

```python
cols = {"Name": "probe_id", "CHR": "chrom", "MAPINFO": "pos",
        "Strand": "strand", "Infinium_Design_Type": "design"}

manifest = pd.read_csv(
    "raw/GPL13534_HumanMethylation450_15017482_v.1.1.csv.gz",
    skiprows=7,  # skip the [Heading] block; line 8 holds the column names
    usecols=list(cols),
    dtype=str
).rename(columns=cols)[list(cols.values())]
```

Remove the rows that have no position, and put each column in the form that `array2cz` uses:

```python
manifest = manifest.dropna(subset=["pos"])
manifest["chrom"] = "chr" + manifest["chrom"]
manifest["pos"] = manifest["pos"].astype(int)
manifest["strand"] = manifest["strand"].map({"F": "+", "R": "-"})
```

```python
print(manifest.shape)
print(manifest.head(3))
```

```text
(485512, 5)
     probe_id chrom       pos strand design
0  cg00035864  chrY   8553009      +     II
1  cg00050873  chrY   9363356      -      I
2  cg00061679  chrY  25314171      -     II
```

Optional: save the updated manifest to a TSV file.

```python
manifest.to_csv("cz/manifest_cols.tsv", sep="\t", index=False)
```

### 2.4 Match the probes

Keep only the probes that are in both tables:

```python
betaMatrix = betaMatrix[betaMatrix.index.isin(manifest["probe_id"])]
manifest = manifest[manifest["probe_id"].isin(betaMatrix.index)]
```

```python
print(betaMatrix.shape, manifest.shape)
```

```text
(480429, 145) (480429, 5)
```

Both tables have 480,429 probes. If the two numbers differ, the match did not work.

### 2.5 Optional: get the detection p-values

The FinalReport has 9 columns for each sample. Their names start with the array name of the sample, for example `1_5175-G(P1A1)_7766130090_R01C01.Detection Pval`. The same array name is in the `!Sample_description` column of `sampleSheet`. Use it to link each p-value column to its GSM ID:

```python
pvalCols = dict(zip(sampleSheet["!Sample_description"] + ".Detection Pval",
                    sampleSheet["!Sample_geo_accession"]))

pvals = pd.read_csv(
    "raw/GSE41826_FinalReport_zkaminsky_CETStrimmed.txt.gz",
    sep="\t",
    usecols=["TargetID", *pvalCols],
    index_col="TargetID"
).rename(columns=pvalCols)
```

Put the rows and columns of the p-values in the same order as `betaMatrix`:

```python
pvals = pvals.reindex(index=betaMatrix.index, columns=betaMatrix.columns)
```

```python
print(pvals.iloc[:3, :4])
```

```text
            GSM1024873  GSM1024874  GSM1024875  GSM1024876
ID_REF                                                    
cg00000029         0.0         0.0         0.0         0.0
cg00000108         0.0         0.0         0.0         0.0
cg00000109         0.0         0.0         0.0         0.0
```

### 2.6 Build the data table for one sample

`array2cz` needs a table with the columns `sample_id`, `probe_id`, and one column for each value to store (for example `beta` and `pval`), with one row for each probe in each sample.

The rows can be in any order. `array2cz` puts them in the order of the manifest, sorted by chromosome and position, so that all sample files have the same row order as the reference file.

To make the table for one sample:

```python
gsm = betaMatrix.columns[0]

df = pd.DataFrame({
    "sample_id": gsm,
    "probe_id": betaMatrix.index,
    "beta": betaMatrix[gsm].values,
    "pval": pvals[gsm].values,  # remove this line if you did not do 2.5
})
```

```python
print(df.shape)
print(df.head(3))
```

```text
(480429, 4)
    sample_id    probe_id      beta  pval
0  GSM1024873  cg00000029  0.623261   0.0
1  GSM1024873  cg00000108  0.933737   0.0
2  GSM1024873  cg00000109  0.784065   0.0
```

### 2.7 Run `array2cz` for a single sample

```python
array2cz(df, manifest, "cz/samples",
         output_reference="cz/hm450_probes.cz",
         manifest_name="GPL13534_HumanMethylation450_15017482_v.1.1.csv",
         value_cols=("beta", "pval"),
         overwrite=True)
```

```text
['~/GSE41826/cz/samples/GSM1024873.cz']
```

#### The arguments:

* `df`: the long table of one sample (2.6).
* `manifest`: the probe information (2.3 and 2.4).
* `"cz/samples"`: the folder for the sample files. `array2cz` makes it if it does not exist.
* `output_reference`: the path of the reference file. `array2cz` writes the manifest columns (`pos`, `probe_id`, `strand`, `design`) to this file. It also writes this path into the header of the sample file.
* `manifest_name`: a text that goes into the header of the reference file, so you can see which manifest made it.
* `value_cols`: the columns of `df` to store, in this order. If you did not do 2.5, use `value_cols=("beta",)`.
* `overwrite=True`: replace files from an earlier run. Without it, `array2cz` stops if a file exists.


#### Look at the header of the reference file:

```shell
czip header -I cz/hm450_probes.cz
```

```text
magic  :  b'CZIP'
version  :  0.1
total_size  :  4023862
message  :  GPL13534_HumanMethylation450_15017482_v.1.1.csv
formats  :  ['I', '16s', '1s', '2s']
columns  :  ['pos', 'probe_id', 'strand', 'design']
sort_col  :  0
delta_cols  :  [0]
chunk_dims  :  ['chrom']
header_size  :  116
```

#### Look at the first rows of the reference file:

```shell
czip view -I cz/hm450_probes.cz --show_dims 0 | head
```

```text
chrom	pos	probe_id	strand	design
chr1	15865	cg13869341	+	I
chr1	18827	cg14008030	+	II
chr1	29407	cg12045430	+	I
chr1	29425	cg20826792	+	I
chr1	29435	cg00381604	+	I
chr1	68849	cg20253340	+	II
chr1	69591	cg21870274	-	II
chr1	91550	cg03130891	-	II
chr1	135252	cg24335620	-	II
```

#### Look at the header of the sample file:

```shell
czip header -I cz/samples/GSM1024873.cz
```

```text
magic  :  b'CZIP'
version  :  0.1
total_size  :  1944513
message  :  {"source": "array2cz", "reference": "~/GSE41826/cz/hm450_probes.cz"}
formats  :  ['f', 'f']
columns  :  ['beta', 'pval']
sort_col  :  None
delta_cols  :  []
chunk_dims  :  ['chrom']
header_size  :  148
```

#### Look at the first rows of the sample file:

```shell
czip view -I cz/samples/GSM1024873.cz --show_dims 0 | head
```

```text
chrom	beta	pval
chr1	0.83066535	0.0
chr1	0.7046545	0.0
chr1	0.12177406	0.0
chr1	0.26786694	0.0
chr1	0.104270205	0.0
chr1	0.5858466	0.0
chr1	0.7333006	0.0
chr1	0.11222132	0.0
chr1	0.85293895	0.0
```

### 2.8 Run `array2cz` for all samples

```python
for gsm in betaMatrix.columns:
    df = pd.DataFrame({
        "sample_id": gsm,
        "probe_id": betaMatrix.index,
        "beta": betaMatrix[gsm].values,
        "pval": pvals[gsm].values,  # remove this line if you did not do 2.5
    })
    array2cz(df, manifest, "cz/samples",
             output_reference="cz/hm450_probes.cz",
             manifest_name="GPL13534_HumanMethylation450_15017482_v.1.1.csv",
             value_cols=("beta", "pval"), # use ("beta",) if you did not do 2.5
             overwrite=True)
```

Each pass writes `cz/samples/<gsm>.cz`. The loop overwrites the sample file from the 2.7 test.

#### See the sample files:

```shell
ls cz/samples | head
```

```text
GSM1024873.cz
GSM1024874.cz
GSM1024875.cz
GSM1024876.cz
GSM1024877.cz
GSM1024878.cz
GSM1024879.cz
GSM1024880.cz
GSM1024881.cz
GSM1024882.cz
```

There should be a total of 145 files, one for each sample.

<!-- Later sections go here as ## 3., ## 4., ... (for example: use your own dataset, cz_to_anndata, call_dmr_array, deconvolve_bulk). -->
