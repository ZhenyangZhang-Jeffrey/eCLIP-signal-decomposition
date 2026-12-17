#!/usr/bin/env python
# Diagnostic only, not part of the pipeline. When a model trained on one cell line is applied to another, what does the
# choice of s and beta (the training cell's or the target cell's) do to
#   (a) the split: the model's pre-mRNA fraction against the observed one at junction reads of the target's test genes
#       (same computation as split_check in ci_ce.py), and
#   (b) the c_i and c_e derived from that split (same computation as ci_ce.py)?
# What the choice of s / beta (training cell's or target cell's) does to the pre / mature split at the target cell's junction
# reads and to c_i / c_e, for a model trained on one cell line and applied to another. Same formulas as scripts/ci_ce.py.
# Usage: python transfer_split_check.py [--device cuda] [--limit N] [--runs validate,mixing:source,mixing:target,direct:source]
import argparse, json, math, os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)).split("/results/")[0], "scripts"))
import config as C, data as D

HERE = os.path.dirname(os.path.abspath(__file__))
RBP = "RBFOX2"


def run(src, cell, model, const, device, limit=0):
    models = D.load_models(RBP, src, model, device)
    mx = {"source": D.mixing(RBP, src), "target": D.mixing(RBP, cell)}
    for m in models:                                   # s and beta of the chosen cell line (only "mixing" has them)
        if hasattr(m, "log_s"):
            m.log_s.fill_(float(mx[const]["log2_s"]) * math.log(2.0)); m.beta.fill_(float(mx[const]["beta"]))
    T = D.gene_table(RBP, cell)
    if limit:
        T = T.sort_values("L").head(limit).reset_index(drop=True)
    rows, lab = [], []
    for b, o in D.predict(models, T, device):
        v, ex = b["valid"], b["is_exon"]
        c = torch.where(v, b["c_obs"], torch.zeros_like(b["c_obs"])).double()
        q = torch.where(v, o["q"].double(), torch.zeros_like(c))
        n_pre, n_mat = (c * q).sum(1).cpu().numpy(), (c * (1 - q) * ex).sum(1).cpu().numpy()
        n_ex = (c * ex).sum(1).cpu().numpy()
        rows += [dict(gene_id=g, N_pre=float(x), N_mat=float(y), N_exon=float(z)) for g, x, y, z in zip(b["genes"], n_pre, n_mat, n_ex)]
        if b["lab_bi"].numel():
            qi = o["q"].double().clamp(1e-6, 1 - 1e-6)[b["lab_bi"], b["lab_pos"]]
            lab.append(pd.DataFrame(dict(gene_id=np.array(b["genes"])[b["lab_bi"].cpu().numpy()], q_raw=qi.cpu().numpy(), dbin=b["lab_dbin"].cpu().numpy(),
                                         pre=b["lab_pre"].double().cpu().numpy(), n=b["lab_n"].double().cpu().numpy())))
    G = T[["gene_id", "split", "modelled", "N", "n_exon", "n_intron", "tpm_exon", "tpm_intron"]].merge(pd.DataFrame(rows), on="gene_id")
    G["x_pre"], G["x_mat"] = G.tpm_intron * (G.n_intron + G.n_exon), G.tpm_exon * G.n_exon
    G["c_i"], G["c_e"] = G.N_pre / G.x_pre.where(G.x_pre > 0), G.N_mat / G.x_mat.where(G.x_mat > 0)
    ok = G.modelled & (G.N_pre > 0) & (G.N_mat > 0) & G.c_i.notna() & G.c_e.notna()
    pooled = dict(c_i=float(G.N_pre.sum() / G.x_pre.sum()), c_e=float(G.N_mat.sum() / G.x_mat.sum()))
    pooled["ratio"] = pooled["c_i"] / pooled["c_e"]
    out = dict(trained_on=src, cell=cell, model=model, s_beta_from=const, s=float(2 ** mx[const]["log2_s"]), beta=float(mx[const]["beta"]),
               seeds=len(models), genes=int(len(G)), crosslinks=float(G.N.sum()), pre_share=float(G.N_pre.sum() / G.N.sum()),
               pre_share_of_exon_crosslinks=float(1 - G.N_mat.sum() / G.N_exon.sum()),
               pooled=pooled, median=dict(genes=int(ok.sum()), c_i=float(G.c_i[ok].median()), c_e=float(G.c_e[ok].median()), ratio=float((G.c_i / G.c_e)[ok].median())))
    Lb = pd.concat(lab).merge(T[["gene_id", "split", "modelled"]], on="gene_id")
    Lb = Lb[(Lb.split == "test") & Lb.modelled]
    n, obs = Lb.n.sum(), Lb.pre.sum() / Lb.n.sum()
    out["split_check"] = dict(reads=int(n), observed_pre_fraction=float(obs))
    for which in ("target", "source"):                 # whose detection offsets correct the readout (the target's are a property of its own library)
        d = np.asarray(mx[which]["label_delta"], float)
        db = Lb.dbin.to_numpy()
        z = np.log(Lb.q_raw / (1 - Lb.q_raw)).to_numpy() + np.where(db >= 0, d[np.clip(db, 0, None)], 0.0)
        qq = 1 / (1 + np.exp(-z))
        nll = -(Lb.pre * np.log(qq) + (Lb.n - Lb.pre) * np.log1p(-qq)).sum() / n
        out["split_check"][f"readout_offsets_{which}"] = dict(model_pre_fraction=float((Lb.n * qq).sum() / n),
                                                             gain_over_constant=float(-(obs * np.log(obs) + (1 - obs) * np.log1p(-obs)) - nll))
    return out, G


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--runs", default="validate,mixing:source,mixing:target,direct:source")
    a = ap.parse_args()
    res = {}
    for r in a.runs.split(","):
        if r == "validate":                            # self-check: the HepG2 model on HepG2 must reproduce ci_ce.json
            out, _ = run("HepG2", "HepG2", "mixing", "source", a.device, a.limit)
            ref = json.load(open(f"{C.result_dir(RBP, 'HepG2', 'mixing')}/ci_ce.json"))
            mix = out["split_check"]["readout_offsets_source"]
            print("validate (HepG2 on HepG2, mixing): pooled ratio %.6f / %.6f | median ratio %.6f / %.6f | split model %.6f / %.6f gain %.6f / %.6f (this script / ci_ce.json)" % (
                out["pooled"]["ratio"], ref["pooled"]["ratio"], out["median"]["ratio"], ref["median"]["ratio"], mix["model_pre_fraction"],
                ref["split_check"]["model_pre_fraction"], mix["gain_over_constant"], ref["split_check"]["gain_over_constant"]), flush=True)
            continue
        model, const = r.split(":")
        out, G = run("HepG2", "K562", model, const, a.device, a.limit)
        res[r] = out
        print(json.dumps(out, indent=1), flush=True)
        if not a.limit:
            G.to_parquet(f"{HERE}/transfer_split_{model}_{const}_genes.parquet", index=False)
    if not a.limit and res:
        json.dump(res, open(f"{HERE}/transfer_split_check.json", "w"), indent=1)
