#!/usr/bin/env python
# Reference for the transfer numbers, not part of the pipeline: the training cell line's eCLIP DATA used as the prediction for the
# target cell line (same test genes, windows and readouts as evaluate.py; totals median-aligned in the same way). CPU only.
# Usage: python drafts/transfer_reference.py --rbp QKI [--cell K562 --trained-on HepG2]  ->  results/<RBP>/<cell>/reference_<training cell>_data.json
import argparse, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import config as C, data as D, evaluate as E

ap = argparse.ArgumentParser()
ap.add_argument("--rbp", required=True); ap.add_argument("--cell", default="K562"); ap.add_argument("--trained-on", default="HepG2")
a = ap.parse_args()
T = D.gene_table(a.rbp, a.cell)
test = T[T.split == "test"].reset_index(drop=True)
i1, i2, ih = D.xl_index(a.rbp, a.cell, "rep1"), D.xl_index(a.rbp, a.cell, "rep2"), D.xl_index(a.rbp, a.trained_on, "merged")
src_split = dict(zip(*(lambda t: (t.gene_id, t.split))(D.gene_table(a.rbp, a.trained_on))))
rows, wins = [], []
for r in test.itertuples(index=False):
    valid = np.load(r.file)["valid"].astype(bool)
    if r.strand == "-":
        valid = valid[::-1]
    co = (str(r.chrom), str(r.strand), int(r.start), int(r.end))
    c1, c2, h = D.counts_in_gene(i1, *co), D.counts_in_gene(i2, *co), D.counts_in_gene(ih, *co)
    cm = c1 + c2
    if r.modelled:
        for s, e in E.select_windows(cm):
            if cm[s:e][valid[s:e]].sum() > 0:
                wins.append(dict(gene_id=r.gene_id, data=E.pcc(h[s:e], cm[s:e]), replicates=E.pcc(c1[s:e], c2[s:e]), n=float(h[s:e].sum())))
    v1, v2, vh = np.where(valid, c1, 0.0), np.where(valid, c2, 0.0), np.where(valid, h, 0.0)
    N = float((v1 + v2).sum())
    row = dict(gene_id=r.gene_id, modelled=bool(r.modelled), N=N, N_src=float(vh.sum()), pcc100=np.nan, rep100=np.nan, src_split=src_split.get(r.gene_id, "absent"))
    if N >= 50:
        keep = E.binsum(valid, 100) > 0
        row["pcc100"] = E.pcc(E.binsum(vh, 100)[keep], E.binsum(v1 + v2, 100)[keep], 3, np.nan)
        row["rep100"] = E.pcc(E.binsum(v1, 100)[keep], E.binsum(v2, 100)[keep], 3, np.nan)
    rows.append(row)
G, W = pd.DataFrame(rows), pd.DataFrame(wins)
big = G.N >= 20
pred = G.N_src * float(np.median((G.N[big] + 1) / (G.N_src[big] + 1)))          # median-aligned as in evaluate.py
Gm = G[G.modelled]
out = dict(rbp=a.rbp, cell=a.cell, data_of=a.trained_on, total=E.total_metrics(G.N, pred), windows=int(len(W)), window_pcc=float(W.data.mean()),
           window_pcc_replicates=float(W.replicates.mean()), windows_without_source_crosslinks=float((W.n == 0).mean()),
           genes=int(Gm.pcc100.notna().sum()), gene_pcc_100nt=float(Gm.pcc100.median()), gene_pcc_100nt_replicates=float(Gm.rep100.median()),
           source_split_of_test_genes=G.src_split.value_counts().to_dict())
json.dump(out, open(f"{C.mk(C.result_dir(a.rbp, a.cell))}/reference_{a.trained_on}_data.json", "w"), indent=1)
print(json.dumps(out, indent=1))
