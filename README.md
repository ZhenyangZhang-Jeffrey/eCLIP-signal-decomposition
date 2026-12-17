# eCLIP signal decomposition: pre-mRNA versus mature mRNA

eCLIP maps where an RNA-binding protein (RBP) touches RNA: every read marks a crosslink site. At an exon position the
crosslinked RNA can be an unspliced pre-mRNA or a spliced mature mRNA, and the read itself usually does not say which.

This repository trains sequence models that, for one RBP in one cell line,

1. predict the **profile** of crosslinks along every gene (single-nucleotide resolution),
2. predict the **total** number of crosslinks per gene, and
3. **split** the signal at every position into a pre-mRNA part and a mature-mRNA part,

from the gene sequence and the RNA-seq of that cell line. Two models share one convolutional network and differ only in
how the two RNA species are combined: the **mixing model** (`--model mine`) and the **direct model** (`--model direct`).
Both were trained for 12 RBPs in HepG2 and applied, without retraining, to K562 for the 9 RBPs that have a K562 eCLIP.

**Main results** (test genes, never seen in training; details in [section 6](#6-results))

| | Mixing model | Direct model | Reference: replicate 1 against replicate 2 |
|---|---|---|---|
| Profile, PCC in 300-nt windows at peaks | 0.38 – 0.62 | 0.38 – 0.62 | 0.14 – 0.28 |
| Gene totals, Spearman | 0.88 – 0.95 | 0.74 – 0.91 | 0.96 – 0.99 |
| Gene totals, genes within 2-fold | 65 – 78% | 42 – 68% | 87 – 99% |
| Split at junction reads, better than a constant | 10 of 12 proteins | 0 of 12 proteins | |
| Known motif of the protein recovered | 5 fully, 4 partly, 3 not | same verdicts | |

Ranges are over the 12 proteins. Last updated 2026-12-17.

## Contents

1. [Models](#1-models)
2. [Repository layout](#2-repository-layout)
3. [Setup](#3-setup)
4. [Running the pipeline](#4-running-the-pipeline)
5. [Outputs and metrics](#5-outputs-and-metrics)
6. [Results](#6-results)
7. [Caveats](#7-caveats)
8. [Data and software](#8-data-and-software)

## 1. Models

One network (the trunk) scores every position twice: on the gene sequence, as it is in the pre-mRNA, and on the spliced
sequence, as it is in the mature mRNA. `f = exp(network output)`.

```
trunk (shared)
  f_pre(x) = CNN(gene sequence, RNA-seq track)        every position x of the gene
  f_mat(x) = CNN(spliced sequence, RNA-seq track)     exon positions only

mixing model (--model mine)
  lam_pre(x) = s * w(x)^beta * f_pre(x) * exp(delta)
  lam_mat(x) = (1 - w(x))^beta * f_mat(x) * exp(delta)
  profile     p(x) = [lam_pre(x) + lam_mat(x)] / sum over the gene
  pre share   q(x) = lam_pre(x) / [lam_pre(x) + lam_mat(x)]
  gene total  fitted after training:
              log N = a0 + a . [log sum(lam), log exon TPM, log intron TPM, log L_e, log L_i]

direct model (--model direct)
  p_i(x) = softmax of the pre-mRNA scores over the gene        (sums to 1)
  p_e(x) = softmax of the mature scores over the exons         (sums to 1)
  A_i = c_i * intron TPM * (L_i + L_e) + b
  A_e = c_e * exon TPM * L_e + b
  prediction(x) = A_i * p_i(x) + A_e * p_e(x)     gene total = A_i + A_e     q(x) = A_i * p_i(x) / prediction(x)
```

- `w(x)`: the unspliced fraction seen in RNA-seq, i.e. the read density of the intron divided by that of its two flanking
  exons (clipped to 0.002 – 0.98). Exon positions take the `w` of the intron at the nearer junction.
- `s`, `beta`: two fixed numbers per protein and cell line. They convert the unspliced fraction of the RNA-seq library into
  the one of the eCLIP library and are measured on the size-matched input control (SMInput), from reads that span a
  splice junction: `logit(pre-mRNA fraction) = log s + beta * logit(w)`. RBFOX2 in HepG2: s = 1.65, beta = 0.395
  (12 proteins: s 0.95 – 2.10, beta 0.38 – 0.50).
- `delta`: 16 learned level offsets (intron or exon, times 8 bins of the distance to the nearest junction). A learned
  exon gain scales the network output at exon positions in both branches.
- `c_i`, `c_e`, `b`: the three learned constants of the direct model. `L_i`, `L_e`: usable intron and exon positions.
- Loss, both models: multinomial likelihood of the crosslinks over the positions of a gene, plus a binomial likelihood of
  the junction reads (pre-mRNA or mature) under `q`. The direct model adds the squared error of the log gene total.
- Trunk: one convolution (kernel 19), two convolutions (kernel 7) and seven dilated convolutions (kernel 7, dilation
  1 – 64), 64 channels, residual, 0.27 M parameters, receptive field ±396 nt. It contains no operation across distant
  positions, so far from a junction the two branches give exactly the same score.

The difference that matters: in the direct model the pre-mRNA share of a whole gene is `A_i / (A_i + A_e)`, fixed by TPM,
length and three constants. In the mixing model the two branches are not normalised separately, so the sequence also
decides how much of a gene's signal each species gets.

## 2. Repository layout

```
scripts/                         the pipeline (section 4)
  config.py                      all paths, relative to the repository root
  encode_files.json              ENCODE accessions of every file used (extended by download.py)
  download.py  prep.py  train.py  evaluate.py  ci_ce.py  motifs.py
  data.py  model.py              shared: gene table and split, datasets, the two models
  tests/test_model.py            seven invariants of the model code (no data needed)
drafts/                          figures and checks that are not part of the pipeline
results/<RBP>/<cell>/<model>/    metrics, per-gene tables, motifs, trained weights (seed*/best.pt)
results/ci_ce_scatter/           c_i and c_e of all proteins
results/cisbp_check/             cluster motifs against each protein's own CisBP-RNA motif
results/transfer_K562/           HepG2 models applied to K562, one row per protein and setting
results/slides/                  the figures shown below (PDF and PNG) and their data
raw/  processed/  external/      not in the repository: input data, intermediate data, two lab packages (section 3)
CURRENT_MODEL.md                 step-by-step explanation of the mixing model (in Chinese)
SUPERVISOR_SKETCH_VS_CURRENT.md  detailed comparison of the two models (in Chinese)
archive_2026-11/                 code and results from before the rewrite of 2026-12-02
```

## 3. Setup

**Hardware.** Everything here ran on one Linux machine with a 16 GB GPU (NVIDIA RTX 5080). Training needs that much:
the longest gene (1.5 Mb) takes about 12 GB. Disk: ENCODE BAM files take 11 GB (HepG2 RNA-seq), 35 GB (K562 RNA-seq) and
2 – 3 GB per protein and cell line; the processed data of all 21 protein × cell-line pairs take 34 GB.

**Environment.** Python 3.12 with PyTorch. The exact environment used for the results is recorded in
`gens2f_env_export.yaml` and `gens2f_requirements.txt` (PyTorch 2.11.0 with CUDA 12.8, numpy 2.5, pandas 3.0, pysam 0.23).
A fresh environment needs:

```bash
conda create -n eclip python=3.12 && conda activate eclip
pip install torch --index-url https://download.pytorch.org/whl/cu128    # choose the build for your CUDA version
pip install numpy pandas pyarrow scipy statsmodels scikit-learn joblib pysam matplotlib logomaker memelite

# two lab packages, needed by motifs.py only; DRG must be an editable install (its scripts/ folder is called directly)
git clone https://github.com/sasselab/DRG.git  external/DRG  && pip install -e external/DRG     # used at commit d917eb0
git clone https://github.com/LXsasse/TISM.git  external/TISM && pip install -e external/TISM    # used at commit 21d3a57
```

**Reference data.** Put these under `raw/reference/` (paths are set in `scripts/config.py`):

| File | What |
|---|---|
| `GRCh38.genome.fa` (+ `.fai`) | GRCh38 genome with UCSC names (`chr1` … `chr22`, `chrX`, `chrY`) |
| `gencode.v29.annotation.gtf.gz` | GENCODE release 29, the annotation of the ENCODE alignments |
| `cisbp_rna/` | CisBP-RNA build 2.00, human: `RBP_Information_all_motifs.txt`, `pwms_all_motifs/*.txt`, and a `source.json` with a `"version"` entry. Needed by `motifs.py` only |

The ENCODE files themselves (eCLIP and RNA-seq alignments) are fetched by `download.py`.

**Check the installation** (no data needed, under a minute):

```bash
python scripts/tests/test_model.py        # prints T1 ... T7 and ALL PASS
```

## 4. Running the pipeline

All commands run from the repository root. Every step skips work whose output already exists.

| Step | Command | Time | Writes |
|---|---|---|---|
| 0 Download | `python scripts/download.py --cell HepG2`<br>`python scripts/download.py --rbp RBFOX2 --cell HepG2` | network | `raw/encode/` |
| 1 Prepare data | `python scripts/prep.py --rbp RBFOX2 --cell HepG2` | 15 – 25 min once per cell line, then about 2 min per protein | `processed/` |
| 2 Train | `python scripts/train.py --rbp RBFOX2 --cell HepG2 --model mine --seeds 0 1 2` | 50 – 60 min per seed | `results/RBFOX2/HepG2/mine/seed*/` |
| 3 Evaluate | `python scripts/evaluate.py --rbp RBFOX2 --cell HepG2 --model mine` | minutes | `metrics.txt`, `metrics.json`, `genes.parquet` |
| 4 c_i and c_e | `python scripts/ci_ce.py --rbp RBFOX2 --cell HepG2 --model mine` | minutes | `ci_ce.json`, `ci_ce_genes.parquet` |
| 5 Motifs | `python scripts/motifs.py --rbp RBFOX2 --cell HepG2 --model mine` | 5 – 10 min | `motifs/` |

A complete run for one protein, both models:

```bash
RBP=RBFOX2; CELL=HepG2
python scripts/download.py --cell $CELL                     # RNA-seq: two BAM files and two RSEM tables
python scripts/download.py --rbp $RBP --cell $CELL          # eCLIP: two replicates and the input control
python scripts/prep.py     --rbp $RBP --cell $CELL          # BAM -> one .npz per gene; also measures s and beta
for MODEL in mine direct; do
  python scripts/train.py    --rbp $RBP --cell $CELL --model $MODEL --seeds 0 1 2
  python scripts/evaluate.py --rbp $RBP --cell $CELL --model $MODEL
  python scripts/ci_ce.py    --rbp $RBP --cell $CELL --model $MODEL
  python scripts/motifs.py   --rbp $RBP --cell $CELL --model $MODEL
done
```

- **Another protein or cell line**: change `--rbp` and `--cell`; results go to `results/<RBP>/<cell>/`. `download.py` looks
  the eCLIP experiment up on ENCODE. When a protein has several experiments in a cell line, name one with
  `--experiment ENCSR...` (used here: `ENCSR268ETU` for HNRNPK and `ENCSR432XUP` for SRSF1 in K562). A new cell line first
  needs its total RNA-seq experiment in `scripts/encode_files.json`: `"<cell>": {"experiment": "ENCSR..."}` under `rnaseq`.
- **Seeds**: every seed is one model; `evaluate.py`, `ci_ce.py` and `motifs.py` load every `seed*/best.pt` they find and use
  the ensemble.
- **Without training**: the trained weights of all 12 HepG2 proteins are in `results/`. After steps 0 and 1, steps 3 – 5
  reproduce the numbers below without step 2. Running step 2 again overwrites the weights.
- **Quick trial**: `train.py --limit 200 --epochs 2` and `motifs.py --limit 100` run on a subset.

**Transfer to another cell line** (models trained on HepG2, evaluated on K562; run steps 0 and 1 for K562 first):

```bash
python scripts/evaluate.py --rbp RBFOX2 --cell K562 --model direct --trained-on HepG2                 # direct model
python scripts/evaluate.py --rbp RBFOX2 --cell K562 --model mine   --trained-on HepG2 --keep-s-beta   # mixing, s and beta of HepG2
python scripts/evaluate.py --rbp RBFOX2 --cell K562 --model mine   --trained-on HepG2                 # mixing, s and beta of K562
# the same options work for ci_ce.py; then the references and the summary table:
python drafts/transfer_reference.py --rbp RBFOX2 --cell K562 --trained-on HepG2
python drafts/transfer_table.py --cell K562 --trained-on HepG2          # -> results/transfer_K562/summary.tsv
```

**Summaries and figures across proteins**:

```bash
python scripts/ci_ce.py --scatter                 # -> results/ci_ce_scatter/ci_ce.tsv and plots
python drafts/cisbp_own_motif_check.py            # -> results/cisbp_check/ (own-motif table of section 6.3)
python drafts/slide_figures_data.py               # model pass for the figures (GPU)
python drafts/slide_figures.py                    # -> results/slides/fig*.pdf and .png
```

## 5. Outputs and metrics

**`prep.py`**

| Folder | Content |
|---|---|
| `processed/rnaseq/<cell>/` | the top-TPM transcript of every expressed gene, gene / exon / intron tables, `w` of every intron, per-position RNA-seq depth |
| `processed/eclip/<RBP>/<cell>/` | crosslink sites (`rep1`, `rep2`, `merged`), junction reads (`rep1`, `rep2`, `SMInput`), `mixing.json` (s, beta), `dataset/` (one `.npz` per gene) |

One transcript per gene is modelled (the one with the highest TPM). A crosslink site is the base 1 nt upstream of the 5′
end of read 2, from uniquely mapped reads; the two replicates are summed.

**`train.py`** → `seed<k>/best.pt` (weights after the last of 24 epochs; no epoch selection), `history.csv`, `train.json`
(settings and learned constants). Genes are split by a hash of the gene name, so the split is the same for every protein:
20% test, 16% inner validation (monitoring only), 64% training. Genes with at least 100 crosslinks train the profile.

**`evaluate.py`** — all on test genes, each with the same quantity between the two experimental replicates:

| Metric | Definition |
|---|---|
| Total: Spearman, Pearson (log) | predicted against observed crosslinks per gene |
| Total: within 2-fold | share of genes whose prediction is within a factor of 2 (genes with ≥ 20 observed crosslinks) |
| Profile: window PCC | Pearson correlation of predicted and observed counts inside crosslink-enriched 300-nt windows (rule of RBPNet: 100-nt windows above the gene's rate, Poisson p < 0.01, ≥ 8 crosslinks, extended to 300 nt); mean over windows |
| Profile: per-gene PCC | Pearson correlation over the 100-nt bins of a gene; median over genes with ≥ 50 crosslinks |

**`ci_ce.py`** — crosslinks per unit of pre-mRNA (`c_i`) and per unit of mature mRNA (`c_e`):

```
N_pre = sum of observed crosslinks(x) * q(x)          N_mat = sum of observed crosslinks(x) * (1 - q(x))
c_i = N_pre / [intron TPM * (L_i + L_e)]              c_e = N_mat / [exon TPM * L_e]
```

reported pooled over genes and as the median over genes. `split_check` tests `q` directly: on junction reads of test
genes, each known to be pre-mRNA or mature, it gives the gain in log-likelihood per read over predicting one constant
fraction for all reads. `ip_vs_input` is model-free: the odds ratio of pre-mRNA among junction reads, IP against input.

**`motifs.py`** → `motifs/`

1. Peaks: 10-nt bins on test genes with ≥ 8 crosslinks and ≥ 10 times the background density in both replicates
   (background: the whole gene for intron bins, the gene's exons for exon bins).
2. Attributions: TISM for the log of the predicted signal within ±10 nt of the summit, for every base within ±50 nt;
   exact in-silico mutagenesis (ISM) on the same peaks as a check.
3. Seqlets and clusters: the scripts of the lab's DRG package with the settings of its example. A seqlet is a run of
   ≥ 4 bases with |z| > 1.96 (gaps ≤ 1); seqlets are clustered by complete linkage on the p-value of their aligned
   correlation (threshold 0.05), without reverse complement.
4. Comparison: every cluster motif against all human CisBP-RNA motifs with two methods (DRG's and memelite's tomtom);
   a match must be significant in both (q ≤ 0.1).

Files: `peaks.tsv`, `attributions.npz`, `seqlets.*`, `clusters.*`, `matches.tsv` (one row per cluster), `summary.json`,
`motifs.png`.

## 6. Results

HepG2, 12 proteins, both models. RBFOX2 is an ensemble of three seeds, the other proteins have one seed. "Replicates" is
always replicate 1 against replicate 2 of the same eCLIP experiment.

The figures below are a selection; `results/slides/` holds 16 figures as PDF and PNG, all covering the 12 proteins:
gene totals per protein (`fig20a` direct, `fig20b` mixing) and their summary (`fig20c`); profiles (`fig21a` tracks,
`fig21b` against replicates, `fig21c` distributions); peaks and motifs (`fig22a–c` attributions, `fig22d` motif
comparison, `fig22e` summary); c_i and c_e (`fig23`); transfer to K562 (`fig24a` mixing and `fig24a2` direct totals per
protein, `fig24b` totals summary, `fig24c` profiles summary).

### 6.1 Gene totals and profiles

| Protein | Total: Spearman<br>mixing / direct / replicates | Total: genes within 2-fold<br>mixing / direct / replicates | Profile: window PCC<br>mixing / direct / replicates | Profile: per-gene PCC<br>mixing / direct / replicates |
|---|---|---|---|---|
| HNRNPA1 | 0.93 / 0.90 / 0.98 | 73% / 66% / 93% | 0.47 / 0.47 / 0.19 | 0.70 / 0.71 / 0.56 |
| HNRNPC | 0.95 / 0.89 / 0.98 | 75% / 60% / 91% | 0.62 / 0.62 / 0.28 | 0.75 / 0.75 / 0.65 |
| HNRNPK | 0.91 / 0.75 / 0.99 | 74% / 44% / 99% | 0.45 / 0.45 / 0.18 | 0.76 / 0.76 / 0.64 |
| HNRNPL | 0.94 / 0.88 / 0.98 | 73% / 56% / 90% | 0.41 / 0.41 / 0.14 | 0.74 / 0.74 / 0.57 |
| IGF2BP3 | 0.91 / 0.77 / 0.98 | 70% / 45% / 94% | 0.45 / 0.45 / 0.21 | 0.78 / 0.78 / 0.69 |
| PABPN1 | 0.88 / 0.82 / 0.96 | 65% / 55% / 91% | 0.38 / 0.38 / 0.15 | 0.72 / 0.72 / 0.56 |
| PCBP2 | 0.93 / 0.76 / 0.96 | 76% / 43% / 87% | 0.44 / 0.44 / 0.18 | 0.78 / 0.78 / 0.68 |
| PTBP1 | 0.92 / 0.84 / 0.98 | 71% / 55% / 95% | 0.42 / 0.42 / 0.17 | 0.76 / 0.76 / 0.63 |
| QKI | 0.94 / 0.91 / 0.98 | 78% / 64% / 96% | 0.46 / 0.46 / 0.18 | 0.67 / 0.68 / 0.53 |
| RBFOX2 | 0.91 / 0.74 / 0.97 | 69% / 42% / 90% | 0.46 / 0.46 / 0.22 | 0.68 / 0.68 / 0.62 |
| SRSF1 | 0.91 / 0.80 / 0.96 | 74% / 53% / 89% | 0.43 / 0.43 / 0.17 | 0.85 / 0.85 / 0.77 |
| U2AF2 | 0.93 / 0.91 / 0.97 | 74% / 68% / 92% | 0.51 / 0.51 / 0.24 | 0.73 / 0.74 / 0.68 |

Totals: 2,706 test genes. Windows: 29,894 – 164,022 per protein. Per-gene PCC: 1,385 – 1,955 genes per protein.

- **Profiles are the same for both models** (window PCC differs by less than 0.001). The models share the network and the
  profile loss; within a window they differ by a gene-level constant, which a correlation does not see.
- **Totals are better in the mixing model for all 12 proteins**, but still below the agreement of the two replicates.
- The model exceeds "replicates" in the profile columns because it is compared with the sum of both replicates, while
  the replicates are compared one against the other. This does not mean the model is above the ceiling of the data
  (see [section 7](#7-caveats)).

![Gene totals of the two models](results/slides/fig20c_totals_summary.png)

*Gene totals. a, Spearman correlation of the mixing model against the direct model, one point per protein. b, c, the 12
proteins as box plots, next to the two replicates against each other.*

![Observed and predicted tracks of 12 proteins on one test gene](results/slides/fig21a_profile_tracks.png)

*Observed (black) and predicted (red, mixing model) crosslinks along the test gene SURF4, 25-nt bins, with the per-gene
PCC. SURF4 was chosen because all 12 proteins bind it; it is above the median gene for 10 of the 12 proteins.*

![Profile correlation against the replicate reference](results/slides/fig21b_profile_pcc.png)

*Profile correlation of the mixing model against the correlation between replicates, one point per protein.*

### 6.2 Split into pre-mRNA and mature mRNA; c_i and c_e

| Protein | Junction reads<br>(test genes) | Pre-mRNA fraction<br>observed / mixing / direct | Gain over a constant (nats per read)<br>mixing / direct | c_i / c_e (median over genes)<br>mixing / direct | IP against input<br>odds ratio |
|---|---|---|---|---|---|
| HNRNPL | 1,798 | 0.29 / 0.26 / 0.59 | +0.068 / −0.236 | 68.6 / 206.6 | 1.04 |
| HNRNPC | 2,929 | 0.33 / 0.22 / 0.63 | −0.027 / −0.269 | 66.9 / 273.5 | 2.38 |
| HNRNPK | 1,177 | 0.33 / 0.31 / 0.68 | +0.079 / −0.358 | 42.1 / 158.1 | 1.76 |
| QKI | 4,492 | 0.15 / 0.14 / 0.43 | +0.037 / −0.220 | 33.6 / 78.4 | 1.42 |
| U2AF2 | 9,349 | 0.46 / 0.47 / 0.67 | +0.008 / −0.162 | 30.1 / 79.5 | 4.16 |
| RBFOX2 | 5,706 | 0.29 / 0.33 / 0.59 | +0.070 / −0.208 | 29.0 / 68.6 | 1.41 |
| HNRNPA1 | 8,644 | 0.15 / 0.11 / 0.42 | +0.030 / −0.204 | 28.2 / 74.9 | 1.64 |
| PCBP2 | 4,518 | 0.11 / 0.18 / 0.53 | +0.012 / −0.630 | 21.6 / 64.1 | 1.15 |
| PTBP1 | 11,619 | 0.23 / 0.26 / 0.53 | +0.030 / −0.256 | 15.8 / 36.0 | 0.96 |
| SRSF1 | 37,107 | 0.30 / 0.35 / 0.51 | +0.038 / −0.128 | 6.4 / 13.7 | 2.86 |
| IGF2BP3 | 18,626 | 0.12 / 0.21 / 0.27 | +0.007 / −0.088 | 5.2 / 6.7 | 0.51 |
| PABPN1 | 20,023 | 0.05 / 0.10 / 0.36 | −0.006 / −0.351 | 4.6 / 8.4 | 0.41 |

Sorted by the c_i / c_e of the mixing model. A positive gain means the model's per-read pre-mRNA probability is better
than giving every read the same probability.

- **The mixing model's split agrees with the junction reads** (positive gain for 10 of 12 proteins). **The direct
  model's does not**: it is worse than a constant for all 12 and puts the pre-mRNA fraction 1.5 – 7.1 times too high.
- As a consequence the direct model's c_i / c_e is 1.3 – 4.1 times that of the mixing model. The two models rank the
  proteins almost identically (Spearman 0.97): HNRNPL, HNRNPC and HNRNPK prefer pre-mRNA most; PABPN1, IGF2BP3 and
  SRSF1, proteins known to act on mature mRNA, least.
- A post-hoc calibration (one odds factor per protein, fitted on training genes) changes the mixing model's c_i / c_e
  by less than 15% for 9 of 12 proteins; the direct model needs a 3 – 22-fold correction, after which its ratios
  approach those of the mixing model (`results_tables/split_calibration_table_HepG2.tsv`).
- c_i and c_e are not normalised by library size: compare the ratio, and only between proteins of one cell line.

![c_i and c_e of the 12 proteins](results/slides/fig23_ci_ce.png)

*a, b, c_i against c_e (median over genes) for each model; dashed lines mark a ratio of 10 and 100. c, the ratio of
the mixing model against that of the direct model.*

### 6.3 Motifs

Peaks on test genes, attributions and clusters as in section 5; mixing model. "Own motif" is stricter than a match to
the protein family: each cluster is compared with the motifs registered in CisBP-RNA for this very protein.

| Protein | Peaks<br>intron + exon | Seqlets | Largest signal-raising cluster<br>(seqlets) | Known motif<br>(CisBP-RNA) | Raising seqlets in clusters matching the own motif<br>mixing / direct | Rank of the protein for the largest cluster, of 269<br>mixing / direct | Own motif recovered |
|---|---|---|---|---|---|---|---|
| RBFOX2 | 2,035 + 119 | 1,531 | GCAUG (554) | GCAUG | 80% / 80% | 3 / 3 | yes |
| QKI | 1,822 + 74 | 2,196 | CUAAC (1,066) | ACUAAC | 100% / 100% | 1 / 1 | yes |
| HNRNPL | 2,199 + 98 | 835 | CACACUU (235) | ACACA | 68% / 61% | 1 / 1 | yes |
| PCBP2 | 1,256 + 539 | 1,036 | C-rich (135) ¹ | CCUUCCC | 71% / 83% | 3 / 2 | yes |
| HNRNPC | 7,768 + 417 | 5,744 | UUUU (3,029) | UUUUU | 93% / 94% | 1 / 1 | yes, not specific |
| PTBP1 | 1,412 + 80 | 667 | U-rich (195) | CUUUUCU | 98% / 91% | 9 / 32 | partly |
| U2AF2 | 2,079 + 341 | 1,141 | UCCAGG (182) | UUUUUUC | 29% / 29% | 236 / 15 | partly |
| HNRNPA1 | 1,008 + 93 | 503 | AGGGAG (138) | UAGGGA | 3% / 12% | 2 / 5 | partly |
| HNRNPK | 897 + 149 | 428 | CCCC (164) | CCAACCC, GCCCA | 7% / 2% | 8 / 8 | partly |
| SRSF1 | 259 + 470 | 248 | G/C-rich (43) ² | GGAGGA | 3% / 0% | 33 / 19 | no |
| IGF2BP3 | 91 + 375 | 206 | G/C-rich (100) ² | ACAAACA | 0% / 0% | 230 / 218 | no |
| PABPN1 | 30 + 31 | 39 | U-rich (33) | AGAAGA | 0% / 0% | 233 / 225 | no |

"Yes": the largest cluster matches the own motif significantly and the protein ranks in the top 3 of the 269 proteins
with a matrix. "No": under 5% of the raising seqlets match and the protein ranks below 10. The direct model gives the
same verdict for every protein.

¹ This cluster holds as many signal-lowering as signal-raising seqlets (70 and 65); its real sequences read CCCUCCC.
² The logo of this cluster reads as a run of G, but logos are built from hypothetical attributions (the base the model
would prefer at each position). The seqlets themselves are diverse G/C-rich stretches: none of the 43 (SRSF1) and 7 of
the 100 (IGF2BP3) contain GGGG.

- **Five proteins: the known motif is the main thing the model reads.** For RBFOX2, QKI and HNRNPL the sequence is
  distinctive. HNRNPC and PCBP2 are single-base repeats that 25 – 35 other proteins of the database also match.
- **Four proteins: related but not the same.** PTBP1: U-rich tracts with C, as known, but other proteins match better.
  U2AF2: the U-rich clusters match; the largest cluster is the polypyrimidine-AG end of introns, which has no entry in
  CisBP-RNA. HNRNPA1: AGGGAG shares the core of UAGGGA but stays below significance. HNRNPK: C-runs, closer to the PCBP
  family.
- **Three proteins: not recovered.** SRSF1, IGF2BP3 and PABPN1 bind mainly exons; the model reads G/C-rich or U-rich
  sequence without a fixed pattern. PABPN1 has only 61 peaks.
- About half of the peaks yield no seqlet at all (RBFOX2: 976 of 2,154).
- TISM and exact ISM agree (RBFOX2: correlation 0.78 over all positions, 0.85 as the median per peak).

![Attribution examples](results/slides/fig22a_attributions_1.png)

*One peak each for four proteins: observed and predicted crosslinks, attributions of the bases (the motif is enlarged in
the inset), and the cluster motif next to the protein's CisBP-RNA motif. The other eight proteins are in
`results/slides/fig22b_attributions_2.png` and `fig22c_attributions_3.png`.*

![Model motifs against CisBP-RNA](results/slides/fig22d_motifs_cisbp.png)

*For each protein: its own CisBP-RNA motif (the registered motif closest to the cluster), the largest signal-raising
cluster of the mixing model, and seqlets in that cluster / all seqlets. See footnotes 1 and 2 for PCBP2, SRSF1 and
IGF2BP3.*

### 6.4 Transfer to K562

The HepG2 models are applied to K562 without retraining and scored against the K562 eCLIP of the same protein. Nine of
the 12 proteins have a K562 eCLIP in ENCODE (not PCBP2, IGF2BP3, PABPN1). Three settings:

| Setting | Taken from K562 | Kept from HepG2 |
|---|---|---|
| direct model | RNA-seq (track, exon TPM, intron TPM) | weights, c_i, c_e, b |
| mixing model, s and beta of HepG2 | RNA-seq (track, `w`, both TPM) | weights, s, beta, total regression |
| mixing model, s and beta of K562 | the same, plus s and beta measured on the K562 input control | weights, total regression |

Only the last setting uses any K562 eCLIP data, and only the input control. Predicted totals are rescaled by one
constant before comparison, because the two libraries differ in depth.

| Protein | Window PCC<br>on K562 / K562 replicates / same model on HepG2 | Total: Spearman<br>direct / mixing | Total: genes within 2-fold<br>direct / mixing | Split: gain over a constant (nats per read)<br>direct / mixing, HepG2 s and beta / mixing, K562 s and beta |
|---|---|---|---|---|
| HNRNPA1 | 0.40 / 0.16 / 0.47 | 0.91 / 0.91 | 64% / 67% | −0.51 / +0.03 / +0.03 |
| HNRNPC | 0.39 / 0.18 / 0.62 | 0.93 / 0.94 | 67% / 71% | −1.13 / −0.09 / −0.00 |
| HNRNPK | 0.30 / 0.14 / 0.45 | 0.82 / 0.92 | 47% / 75% | −0.98 / +0.01 / +0.03 |
| HNRNPL | 0.37 / 0.17 / 0.41 | 0.92 / 0.91 | 65% / 63% | −0.76 / +0.00 / +0.03 |
| PTBP1 | 0.41 / 0.19 / 0.42 | 0.88 / 0.94 | 58% / 79% | −0.64 / −0.02 / +0.02 |
| QKI | 0.30 / 0.14 / 0.46 | 0.92 / 0.91 | 71% / 71% | −0.47 / +0.02 / +0.02 |
| RBFOX2 | 0.24 / 0.14 / 0.46 | 0.88 / 0.86 | 58% / 52% | −0.77 / −0.06 / +0.01 |
| SRSF1 | 0.31 / 0.15 / 0.43 | 0.90 / 0.90 | 65% / 67% | −0.22 / +0.03 / +0.02 |
| U2AF2 | 0.53 / 0.31 / 0.51 | 0.88 / 0.90 | 55% / 62% | −0.40 / −0.03 / −0.00 |

Window PCC and totals of the mixing model are those with the s and beta of K562; 2,908 test genes. The full table with
all settings and references is `results/transfer_K562/summary.tsv`.

- **Profiles transfer.** The window PCC on K562 is 0.24 – 0.53, that is 52 – 104% of the same model on HepG2, and for
  every protein above both references: the K562 replicates against each other (0.14 – 0.31) and the HepG2 eCLIP data
  used directly as the prediction (0.09 – 0.31). The three settings differ by at most 0.007.
- **How much is kept follows the quality of the K562 data.** Across the nine proteins, the ratio of the model's PCC
  (K562 / HepG2) correlates with the ratio of the replicate PCC (K562 / HepG2) at r = 0.94. RBFOX2 keeps least, and its
  K562 replicates agree least. This is a correlation over nine points; training on K562 for comparison was not done.
- **Totals are about equal for the two models on K562** (Spearman 0.82 – 0.93 and 0.86 – 0.94). The ranking of the direct
  model's totals is nearly that of intron TPM × gene length alone (Spearman within 0.015).
- **The split needs the s and beta of the target cell line.** The direct model is worse than a constant for all nine
  proteins (−0.22 to −1.13). The mixing model with the s and beta of HepG2 ranges from −0.09 to +0.03; with those of
  K562, from −0.00 to +0.03. s is lower in K562 for every protein (0.45 – 0.85 times), because the K562 RNA-seq carries
  relatively more intron signal.
- c_i / c_e is lower in K562 than in HepG2 for every protein (3.6 – 17.0 against 6.4 – 68.6 for the same nine). Most of
  this comes from differences between the libraries, so the ratio should not be compared across cell lines.

![Profiles on K562](results/slides/fig24c_transfer_profiles_summary.png)

*Window PCC of the mixing model. a, on K562 against on HepG2. b, on K562 against the K562 replicates. c, what the model
keeps against what the replicate agreement keeps.*

![Totals on K562](results/slides/fig24b_transfer_totals_summary.png)

*Spearman correlation of gene totals. a, b, on K562 against on HepG2 for each model. c, the two models on K562.*

## 7. Caveats

- **The replicate reference is not like for like.** The model is scored against the sum of two replicates, the
  replicates against each other, which is noisier. For RBFOX2 windows (replicates 0.22) a perfect model would reach
  about 0.6 against the summed data (√(2r / (1 + r))); the model reaches 0.46.
- **One seed** for 11 of the 12 proteins. For RBFOX2, seeds differ by about 0.001 in window PCC.
- **One transcript per gene** (highest TPM); other isoforms are not modelled. The test genes are the same for every
  protein and cell line.
- **Motif logos show hypothetical attributions**, not base frequencies; for mixed clusters the logo can suggest a
  sequence that the seqlets do not contain (section 6.3, footnote 2). DRG's p-values are permissive, hence the second
  method.
- **c_i and c_e** depend on how the exon signal is split and on library size; the ranking of proteins within a cell line
  is robust, absolute values are not.
- The example gene and the example peaks in the figures were picked for display and are better than typical.

## 8. Data and software

- **ENCODE**: eCLIP (two replicates and the size-matched input control per protein and cell line) and total RNA-seq
  (HepG2 `ENCSR181ZGR`, K562 `ENCSR109IQO`), GRCh38 alignments. Every file accession is in `scripts/encode_files.json`.
- **GENCODE** release 29 annotation; **CisBP-RNA** build 2.00.
- **DRG** (https://github.com/sasselab/DRG) for seqlets, clustering and motif comparison; **TISM**
  (https://github.com/LXsasse/TISM) for attributions; **memelite** for tomtom.
- The window rule of the profile metric and several figure layouts follow **RBPNet** (Horlacher et al., Genome Biology 2023).
