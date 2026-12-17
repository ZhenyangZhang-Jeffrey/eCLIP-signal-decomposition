# Reference for the transfer numbers: how well do the HepG2 eCLIP DATA themselves predict the K562 eCLIP data
# (same K562 test genes, same windows, same readouts as evaluate.py). CPU only.
import sys, json, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)).split("/results/")[0], "scripts"))
import config as C, data as D, evaluate as E

T = D.gene_table("RBFOX2", "K562")
test = T[T.split == "test"].reset_index(drop=True)
iK1, iK2 = D.xl_index("RBFOX2", "K562", "rep1"), D.xl_index("RBFOX2", "K562", "rep2")
iH = D.xl_index("RBFOX2", "HepG2", "merged")
TH = D.gene_table("RBFOX2", "HepG2")
hep_split = dict(zip(TH.gene_id, TH.split))
rows, wins = [], []
for n, r in enumerate(test.itertuples(index=False)):
    valid = np.load(r.file)["valid"].astype(bool)
    if r.strand == "-":
        valid = valid[::-1]
    co = (str(r.chrom), str(r.strand), int(r.start), int(r.end))
    c1, c2, h = D.counts_in_gene(iK1, *co), D.counts_in_gene(iK2, *co), D.counts_in_gene(iH, *co)
    cm = c1 + c2
    if r.modelled:
        for s, e in E.select_windows(cm):
            if cm[s:e][valid[s:e]].sum() > 0:
                wins.append(dict(gene_id=r.gene_id, hepg2=E.pcc(h[s:e], cm[s:e]), replicates=E.pcc(c1[s:e], c2[s:e]), hep_n=float(h[s:e].sum())))
    v1, v2, vh = np.where(valid, c1, 0.0), np.where(valid, c2, 0.0), np.where(valid, h, 0.0)
    N = float((v1 + v2).sum())
    row = dict(gene_id=r.gene_id, modelled=bool(r.modelled), N=N, N_hep=float(vh.sum()), pcc100=np.nan, rep100=np.nan, hep_split=hep_split.get(r.gene_id, "absent"))
    if N >= 50:
        keep = E.binsum(valid, 100) > 0
        row["pcc100"] = E.pcc(E.binsum(vh, 100)[keep], E.binsum(v1 + v2, 100)[keep], 3, np.nan)
        row["rep100"] = E.pcc(E.binsum(v1, 100)[keep], E.binsum(v2, 100)[keep], 3, np.nan)
    rows.append(row)
G, W = pd.DataFrame(rows), pd.DataFrame(wins)
G.to_parquet("xcell_genes.parquet", index=False); W.to_parquet("xcell_windows.parquet", index=False)
big = G.N >= 20
pred = G.N_hep * float(np.median((G.N[big] + 1) / (G.N_hep[big] + 1)))
Gm = G[G.modelled]
out = dict(total=E.total_metrics(G.N, pred), windows=int(len(W)), window_pcc_hepg2_data=float(W.hepg2.mean()), window_pcc_replicates=float(W.replicates.mean()),
           windows_without_hepg2_crosslinks=float((W.hep_n == 0).mean()),
           genes=int(Gm.pcc100.notna().sum()), gene_pcc100_hepg2_data=float(Gm.pcc100.median()), gene_pcc100_replicates=float(Gm.rep100.median()),
           hepg2_split_of_k562_test_genes=G.hep_split.value_counts().to_dict())
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "xcell_ref.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
