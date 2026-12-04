#!/usr/bin/env python
# 只做诊断 / diagnostic only. 不用模型:把两组 s、β 各自套到一个细胞系的 w 上,看给出的前体比例和跨接缝读段实测的差多少。
# Model-free: apply each cell line's (s, beta) to a cell line's intron w and compare the implied pre fraction of junction reads
# with the observed one (SMInput = what the constants were fitted on in their own cell; IP = rep1 + rep2). CPU only.
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/home/fgsasse_lrs_3/data/eclip_encode/scripts")
import config as C, data as D, prep as P
import statsmodels.api as sm

RBP, KEY = "RBFOX2", ["chrom", "strand", "intron_start", "intron_end"]

def junctions(cell, libs):
    d, cd = C.rbp_dir(RBP, cell), C.cell_dir(cell)
    S = pd.concat([P.usable(f"{d}/labels_{lib}.parquet") for lib in libs])
    J = S[S.evidence_from == "read2"].groupby(KEY, observed=True).pre.agg(["sum", "size"]).reset_index()
    J = pd.read_parquet(f"{cd}/introns.parquet").rename(columns={"start": "intron_start", "end": "intron_end"}).merge(
        pd.read_parquet(f"{cd}/intron_w.parquet")[["gene_id", "rank", "w"]], on=["gene_id", "rank"]).merge(J, on=KEY)
    return J[J.w.notna()]

rows = []
for cell in ("HepG2", "K562"):
    for name, libs in (("SMInput", ["SMInput"]), ("IP", ["rep1", "rep2"])):
        J = junctions(cell, libs)
        x = np.log(J.w / (1 - J.w)).to_numpy()
        n, pre = J["size"].to_numpy(float), J["sum"].to_numpy(float)
        fit = sm.GLM(np.column_stack([pre, n - pre]), sm.add_constant(x[:, None]), family=sm.families.Binomial()).fit()
        r = dict(cell=cell, library=name, junctions=len(J), reads=int(n.sum()), median_w=float(np.median(np.repeat(J.w.to_numpy(), n.astype(int)))),
                 observed=float(pre.sum() / n.sum()), own_fit_s=float(np.exp(fit.params[0])), own_fit_beta=float(fit.params[1]))
        for c in ("HepG2", "K562"):
            mx = D.mixing(RBP, c)
            p = 1 / (1 + np.exp(-(mx["log2_s"] * np.log(2) + mx["beta"] * x)))
            ll = (pre * np.log(p) + (n - pre) * np.log1p(-p)).sum() / n.sum()
            r[f"implied_by_{c}"] = float((n * p).sum() / n.sum())
            r[f"loglik_per_read_{c}"] = float(ll)
        rows.append(r)
R = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(R.round(4).to_string(index=False))
R.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "constants_on_junctions.tsv"), sep="\t", index=False)
