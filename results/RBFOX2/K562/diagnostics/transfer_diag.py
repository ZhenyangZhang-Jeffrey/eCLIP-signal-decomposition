# Diagnostic only (nothing is written into the project): where does the transfer HepG2 -> K562 lose accuracy?
# Same readouts as evaluate.py --cell K562 --trained-on HepG2, for four variants:
#   pure        HepG2 weights, HepG2 s / beta, K562 inputs as stored            (= the official transfer number until 2026-12-02)
#   own_const   the same, but s / beta measured on the K562 SMInput           (= the official transfer number since 2026-12-03)
#   cov_matched the same as pure, but the RNA-seq track computed from depth / (k_K562 / k_HepG2)
#   both
import argparse, json, math, os, sys
import numpy as np, pandas as pd, torch
for p in ("/home/fgsasse_lrs_3/data/eclip_encode/scripts", "/home/fgsasse_lrs_3/data/eclip_encode/scripts_new"):
    if os.path.isfile(f"{p}/evaluate.py"):
        sys.path.insert(0, p); break
import config as C, data as D, evaluate as E

HERE = os.path.dirname(os.path.abspath(__file__))
COV = {"dir": None}
_orig = D.GeneSet.__getitem__
def _get(self, k):
    it = _orig(self, k)
    if COV["dir"]:
        c = np.load(f"{COV['dir']}/{it['gene']}.npz")["cov"].astype(np.float32)
        assert c.shape == it["cov"].shape
        it["cov"] = c
    return it
D.GeneSet.__getitem__ = _get

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="mine"); ap.add_argument("--device", default="cuda"); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--variants", default="pure,own_const,cov_matched,both")
a = ap.parse_args()

models = D.load_models("RBFOX2", "HepG2", a.model, a.device)
T = D.gene_table("RBFOX2", "K562")
test = T[T.split == "test"].reset_index(drop=True)
if a.limit:
    test = test.sort_values("L").head(a.limit).reset_index(drop=True)
mH, mK = D.mixing("RBFOX2", "HepG2"), D.mixing("RBFOX2", "K562")

def set_const(mx):
    for m in models:
        if hasattr(m, "log_s"):
            m.log_s.fill_(float(mx["log2_s"]) * math.log(2.0)); m.beta.fill_(float(mx["beta"]))

rows = []
for v in a.variants.split(","):
    set_const(mK if v in ("own_const", "both") else mH)
    COV["dir"] = f"{HERE}/cov_matched" if v in ("cov_matched", "both") else None
    G, W = E.run("RBFOX2", "K562", models, test, a.device)
    G = G.merge(test[["gene_id", "modelled", "N_rep1", "N_rep2"]], on="gene_id")
    W = W[W.gene_id.isin(set(test.gene_id[test.modelled]))] if len(W) else W
    big = G.N >= 20
    if big.any():
        G["pred_total"] *= float(np.median((G.N[big] + 1) / (G.pred_total[big] + 1)))
    t, Gm = E.total_metrics(G.N, G.pred_total), G[G.modelled]
    rows.append(dict(variant=v, spearman=t["spearman"], pearson_log=t["pearson_log"], within_2fold=t["within_2fold"], windows=len(W),
                     window_pcc=float(W.model.mean()) if len(W) else np.nan, genes=int(Gm.pcc100.notna().sum()), gene_pcc100=float(Gm.pcc100.median())))
    print(rows[-1], flush=True)
R = pd.DataFrame(rows)
R.to_csv(f"{HERE}/transfer_diag_{a.model}{'_limit%d' % a.limit if a.limit else ''}.tsv", sep="\t", index=False)
print(R.round(4).to_string(index=False))
