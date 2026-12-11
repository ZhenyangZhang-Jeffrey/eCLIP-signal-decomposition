#!/usr/bin/env python
# 幻灯片的图要用、而结果文件里没有现成的两份数据(要跑模型,所以单独一步;画图在 drafts/slide_figures.py):
#   example_<基因>.npz    一个测试基因上逐位置的实测交联、两种模型的预测(λ 按这个基因的实测总数缩放)和前体比例 q
#   split_reads.tsv       测试基因每个接缝读段位置:前体 / 总读段数,两种模型在那里的 q(已加检出校正,和 scripts/ci_ce.py 同口径)
# 输出 / output: results/slides/data/
# Two inputs of the slide figures that need a model pass: per-position observed and predicted signal of one test gene, and
# the models' q at the junction reads of test genes (same footing as the split check in scripts/ci_ce.py).
# 用法 / usage: python drafts/slide_figures_data.py [--rbp RBFOX2 --cell HepG2 --gene ENSG00000099904.15]
import argparse, sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/home/fgsasse_lrs_3/data/eclip_encode/scripts")
import config as C
import data as D

OUT = f"{C.PROJ}/results/slides/data"

ap = argparse.ArgumentParser()
ap.add_argument("--rbp", default="RBFOX2"); ap.add_argument("--cell", default="HepG2")
ap.add_argument("--gene", default="ENSG00000099904.15", help="例子基因(ZDHHC8,测试基因)/ the example gene (ZDHHC8, a test gene)")
ap.add_argument("--device", default="cuda")
a = ap.parse_args()
C.mk(OUT)
T = D.gene_table(a.rbp, a.cell)
g = T[T.gene_id == a.gene]
assert len(g) == 1 and g.split.iloc[0] == "test", "the example must be a test gene"
test = T[(T.split == "test") & T.modelled]
ex, reads = dict(gene_id=a.gene, chrom=g.chrom.iloc[0], strand=g.strand.iloc[0], start=int(g.start.iloc[0]), end=int(g.end.iloc[0])), None
for name in C.MODELS:
    models = D.load_models(a.rbp, a.cell, name, a.device)
    delta = models[0].label_delta.double()
    b, o = next(D.predict(models, g, a.device))                                 # 例子基因 / the example gene
    L, v = b["L"][0], b["valid"][0, :b["L"][0]]
    ll = o["log_lam"][0, :L].double()
    c = torch.where(v, b["c_obs"][0, :L], torch.zeros_like(b["c_obs"][0, :L])).double()
    p = torch.where(v, torch.exp(ll - torch.logsumexp(ll[v], 0)), torch.zeros_like(ll))
    ex.update({"obs": c.cpu().numpy(), "valid": v.cpu().numpy(), "is_exon": b["is_exon"][0, :L].cpu().numpy(),
               "seq": "".join("ACGUN"[i] for i in torch.where(b["x_pre"][0, :, :L].sum(0) > 0, b["x_pre"][0, :, :L].argmax(0), 4).cpu().numpy()),
               f"lam_{name}": (p * c.sum()).cpu().numpy(), f"q_{name}": o["q"][0, :L].double().cpu().numpy(), "n_seeds": len(models)})
    rows = []                                                                    # 测试基因的接缝读段 / junction reads of test genes
    for b, o in D.predict(models, test, a.device):
        if b["lab_bi"].numel():
            qi, db = o["q"].double().clamp(1e-6, 1 - 1e-6)[b["lab_bi"], b["lab_pos"]], b["lab_dbin"]
            if delta.numel() > 1:
                qi = torch.sigmoid(torch.logit(qi) + delta[db.clamp_min(0)] * (db >= 0).double())
            rows.append(pd.DataFrame({"gene_id": np.array(b["genes"])[b["lab_bi"].cpu().numpy()], "pos": b["lab_pos"].cpu().numpy(),
                                      "pre": b["lab_pre"].cpu().numpy(), "n": b["lab_n"].cpu().numpy(), f"q_{name}": qi.cpu().numpy()}))
    r = pd.concat(rows)
    reads = r if reads is None else reads.merge(r, on=["gene_id", "pos", "pre", "n"])
np.savez(f"{OUT}/example_{a.rbp}_{a.gene.split('.')[0]}.npz", **ex)
reads.to_csv(f"{OUT}/split_reads_{a.rbp}.tsv", sep="\t", index=False)
for name in C.MODELS:                                                           # 核对:应当等于 ci_ce.json 里的数 / must equal the official split check
    q, n, pre = reads[f"q_{name}"], reads.n, reads.pre
    obs = pre.sum() / n.sum()
    gain = -(obs * np.log(obs) + (1 - obs) * np.log1p(-obs)) + (pre * np.log(q) + (n - pre) * np.log1p(-q)).sum() / n.sum()
    print(f"{name}: reads {int(n.sum())}, observed {obs:.4f}, model {(n * q).sum() / n.sum():.4f}, gain {gain:+.4f}")
print(f"example {a.gene}: L {len(ex['obs'])}, crosslinks {ex['obs'].sum():.0f} -> {OUT}")
