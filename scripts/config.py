#!/usr/bin/env python
# 路径和命名都在这里:原始数据、中间数据、结果各放在哪;一个"蛋白 x 细胞系"用到哪些 ENCODE 文件(encode_files.json,download.py 会往里加)。
# 其余脚本只收 --rbp / --cell / --model。
# All paths and names live here: raw data, intermediate data, results, and the ENCODE files of every protein x cell line
# (encode_files.json, extended by download.py). The other scripts only take --rbp / --cell / --model.
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = "/home/fgsasse_lrs_3/data/eclip_encode"
RAW = f"{PROJ}/raw"
DATA = f"{PROJ}/processed"            # 中间数据 / intermediate data
RESULTS = f"{PROJ}/results"           # 结果 / results: results/<RBP>/<cell>/<model>/
GTF = f"{RAW}/reference/gencode.v29.annotation.gtf.gz"
FASTA = f"{RAW}/reference/GRCh38.genome.fa"
CISBP = f"{RAW}/reference/cisbp_rna"  # CisBP-RNA 的 motif 文件 / CisBP-RNA motif files
MODELS = ("mine", "direct")       # 我的模型(s·w^β 混合)和导师的模型(两种分子各自 softmax,再按 TPM x 长度加权)
REGISTRY = f"{HERE}/encode_files.json"


def registry():                       # {"rnaseq": {细胞系: {bam, rsem}}, "eclip": {"蛋白/细胞系": {rep1, rep2, SMInput}}},路径相对 raw/encode
    return json.load(open(REGISTRY))

def raw(rel):                         # raw/encode 下的文件 / a file under raw/encode
    return f"{RAW}/encode/{rel}"

def cell_dir(cell):                   # 只和细胞系有关:转录本、基因表、每个内含子的 w、RNA-seq 逐位置深度 / cell-line level
    return f"{DATA}/rnaseq/{cell}"

def rbp_dir(rbp, cell):               # 一个蛋白 x 细胞系:交联位点、接缝读段、s 和 β、打包好的数据集 / protein x cell line level
    return f"{DATA}/eclip/{rbp}/{cell}"

def dataset_dir(rbp, cell):
    return f"{rbp_dir(rbp, cell)}/dataset"

def result_dir(rbp, cell, model=None):
    return f"{RESULTS}/{rbp}/{cell}" + (f"/{model}" if model else "")

def mk(path):
    os.makedirs(path, exist_ok=True)
    return path
