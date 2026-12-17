#!/usr/bin/env python
# All paths and names live here: raw data, intermediate data, results, and the ENCODE files of every protein x cell line
# (encode_files.json, extended by download.py). The other scripts only take --rbp / --cell / --model.
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)       # the repository root: data in raw/ and processed/, output in results/
RAW = f"{PROJ}/raw"
DATA = f"{PROJ}/processed"
RESULTS = f"{PROJ}/results"           # results: results/<RBP>/<cell>/<model>/
GTF = f"{RAW}/reference/gencode.v29.annotation.gtf.gz"
FASTA = f"{RAW}/reference/GRCh38.genome.fa"
CISBP = f"{RAW}/reference/cisbp_rna"
MODELS = ("mixing", "direct")       # mixing model (s * w^beta) and direct model (one softmax per species, weighted by TPM x length)
REGISTRY = f"{HERE}/encode_files.json"


def registry():                       # {"rnaseq": {cell: {bam, rsem}}, "eclip": {"RBP/cell": {rep1, rep2, SMInput}}}, paths relative to raw/encode
    return json.load(open(REGISTRY))

def raw(rel):
    return f"{RAW}/encode/{rel}"

def cell_dir(cell):                   # cell-line level: transcripts, gene table, w per intron, RNA-seq depth
    return f"{DATA}/rnaseq/{cell}"

def rbp_dir(rbp, cell):               # protein x cell line: crosslinks, junction reads, s and beta, packed dataset
    return f"{DATA}/eclip/{rbp}/{cell}"

def dataset_dir(rbp, cell):
    return f"{rbp_dir(rbp, cell)}/dataset"

def result_dir(rbp, cell, model=None):
    return f"{RESULTS}/{rbp}/{cell}" + (f"/{model}" if model else "")

def mk(path):
    os.makedirs(path, exist_ok=True)
    return path
