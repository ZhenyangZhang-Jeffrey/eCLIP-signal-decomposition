#!/usr/bin/env python
# c_i and c_e: crosslinks per unit of pre-mRNA and per unit of mature mRNA, from the model's split of the observed crosslinks.
#   per gene: N_pre = sum of crosslinks x q(x), N_mat = sum of crosslinks x (1 - q(x))   (q = the model's pre-mRNA share)
#             c_i = N_pre / [intron TPM x (L_i + L_e)],  c_e = N_mat / [exon TPM x L_e]
# Reported pooled over genes and as the median over shape genes; not normalised by library size, so only c_i / c_e compares
# across proteins. Also: the trained constants of "direct", a model-free read-out (pre-mRNA fraction of junction reads, IP
# against SMInput) and a check of the split at junction reads of test genes. --trained-on / --keep-s-beta as in evaluate.py.
# Output: results/<RBP>/<cell>/<model>/ci_ce.json, ci_ce_genes.parquet; --scatter -> results/ci_ce_scatter/
# Usage: python scripts/ci_ce.py --rbp RBFOX2 --cell HepG2 --model mixing [--trained-on HepG2 [--keep-s-beta]]
#        python scripts/ci_ce.py --scatter
import argparse, glob, json, os, sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import data as D

KEY = ["chrom", "strand", "intron_start", "intron_end"]


# usable junction reads of a library per intron: pre count and total
def junction_reads(rbp, cell, lib):
    L = pd.read_parquet(f"{C.rbp_dir(rbp, cell)}/labels_{lib}.parquet")
    ss5 = np.where(L.strand == "+", L.intron_start, L.intron_end - 1)
    up = np.where(L.strand == "+", L.xl_pos < ss5, L.xl_pos > ss5)
    L = L[L.in_exon.to_numpy() & up & (L.overhang >= 6).to_numpy() & (L.evidence_from == "read2").to_numpy()]
    return L.assign(pre=(L.label == "pre").astype(int)).groupby(KEY, observed=True).pre.agg(pre="sum", n="size")


def ip_vs_input(rbp, cell):
    I = pd.read_parquet(f"{C.cell_dir(cell)}/introns.parquet").rename(columns={"start": "intron_start", "end": "intron_end"})
    W = pd.read_parquet(f"{C.cell_dir(cell)}/intron_w.parquet")
    use = I.merge(W.loc[W.w.notna(), ["gene_id", "rank"]], on=["gene_id", "rank"]).set_index(KEY).index   # the model's introns with a usable w
    pick = lambda lib: (lambda t: t[t.index.isin(use)])(junction_reads(rbp, cell, lib))
    ip, sm = pick("rep1").add(pick("rep2"), fill_value=0), pick("SMInput")
    J = ip.join(sm, how="inner", lsuffix="_ip", rsuffix="_sm")           # introns with reads in both
    a, b, c, d = J.pre_ip, J.n_ip - J.pre_ip, J.pre_sm, J.n_sm - J.pre_sm
    n = J.n_ip + J.n_sm
    return dict(ip_reads=int(ip.n.sum()), ip_pre_fraction=float(ip.pre.sum() / ip.n.sum()), input_reads=int(sm.n.sum()),
                input_pre_fraction=float(sm.pre.sum() / sm.n.sum()), odds_ratio=float((a * d / n).sum() / (b * c / n).sum()), paired_introns=int(len(J)))


def run(a):
    src = a.trained_on or a.cell
    models = D.load_models(a.rbp, src, a.model, a.device, mixing_from=a.cell if a.trained_on else None, keep_s_beta=a.keep_s_beta)
    T = D.gene_table(a.rbp, a.cell)
    delta = models[0].label_delta.double()
    rows, lab = [], []
    for b, o in D.predict(models, T, a.device):
        v, ex = b["valid"], b["is_exon"]
        c = torch.where(v, b["c_obs"], torch.zeros_like(b["c_obs"])).double()
        q = torch.where(v, o["q"].double(), torch.zeros_like(c))
        n_pre, n_mat = (c * q).sum(1).cpu().numpy(), (c * (1 - q) * ex).sum(1).cpu().numpy()
        rows += [dict(gene_id=g, N_pre=float(x), N_mat=float(y)) for g, x, y in zip(b["genes"], n_pre, n_mat)]
        if b["lab_bi"].numel():                                           # q at junction reads (with the detection offset, like the observed fraction)
            qi, db = o["q"].double().clamp(1e-6, 1 - 1e-6)[b["lab_bi"], b["lab_pos"]], b["lab_dbin"]
            if delta.numel() > 1:
                qi = torch.sigmoid(torch.logit(qi) + delta[db.clamp_min(0)] * (db >= 0).double())
            lab.append(pd.DataFrame(dict(gene_id=np.array(b["genes"])[b["lab_bi"].cpu().numpy()], q=qi.cpu().numpy(),
                                         pre=b["lab_pre"].double().cpu().numpy(), n=b["lab_n"].double().cpu().numpy())))
    G = T[["gene_id", "split", "modelled", "N", "n_exon", "n_intron", "tpm_exon", "tpm_intron"]].merge(pd.DataFrame(rows), on="gene_id")
    G["x_pre"], G["x_mat"] = G.tpm_intron * (G.n_intron + G.n_exon), G.tpm_exon * G.n_exon
    G["c_i"], G["c_e"] = G.N_pre / G.x_pre.where(G.x_pre > 0), G.N_mat / G.x_mat.where(G.x_mat > 0)
    ok = G.modelled & (G.N_pre > 0) & (G.N_mat > 0) & G.c_i.notna() & G.c_e.notna()
    pooled = dict(c_i=float(G.N_pre.sum() / G.x_pre.sum()), c_e=float(G.N_mat.sum() / G.x_mat.sum()))
    pooled["ratio"] = pooled["c_i"] / pooled["c_e"]
    out = dict(rbp=a.rbp, cell=a.cell, model=a.model, trained_on=src, mixing_from=src if a.keep_s_beta else a.cell, seeds=len(models),
               crosslinks=float(G.N.sum()), pre_share=float(G.N_pre.sum() / G.N.sum()),
               pooled=pooled, median=dict(genes=int(ok.sum()), c_i=float(G.c_i[ok].median()), c_e=float(G.c_e[ok].median()), ratio=float((G.c_i / G.c_e)[ok].median())),
               ip_vs_input=ip_vs_input(a.rbp, a.cell))
    if a.model == "direct":                                           # the model's trained constants (mean over seeds)
        k = [m.constants() for m in models]
        out["trained_constants"] = dict(c_i=float(np.mean([x["c_i"] for x in k])), c_e=float(np.mean([x["c_e"] for x in k])), b=float(np.mean([x["b"] for x in k])))
        out["trained_constants"]["ratio"] = out["trained_constants"]["c_i"] / out["trained_constants"]["c_e"]
    Lb = pd.concat(lab).merge(T[["gene_id", "split", "modelled"]], on="gene_id")
    Lb = Lb[(Lb.split == "test") & Lb.modelled]
    n, obs = Lb.n.sum(), Lb.pre.sum() / Lb.n.sum()
    nll = -(Lb.pre * np.log(Lb.q) + (Lb.n - Lb.pre) * np.log1p(-Lb.q)).sum() / n
    out["split_check"] = dict(reads=int(n), observed_pre_fraction=float(obs), model_pre_fraction=float((Lb.n * Lb.q).sum() / n),
                              gain_over_constant=float(-(obs * np.log(obs) + (1 - obs) * np.log1p(-obs)) - nll))
    d = C.mk(C.result_dir(a.rbp, a.cell, a.model))
    pre = (f"transfer_from_{src}_" if a.trained_on else "") + ("keep_s_beta_" if a.keep_s_beta else "")
    json.dump(out, open(f"{d}/{pre}ci_ce.json", "w"), indent=1)
    G.to_parquet(f"{d}/{pre}ci_ce_genes.parquet", index=False)
    print(json.dumps(out, indent=1))
    print(f"-> {d}/{pre}ci_ce.json")


def scatter():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R = [json.load(open(f)) for f in sorted(glob.glob(f"{C.RESULTS}/*/*/*/ci_ce.json"))]
    if not R:
        sys.exit("no ci_ce.json yet")
    T = pd.DataFrame([dict(rbp=r["rbp"], cell=r["cell"], model=r["model"], pooled_c_i=r["pooled"]["c_i"], pooled_c_e=r["pooled"]["c_e"], pooled_ratio=r["pooled"]["ratio"],
                           median_c_i=r["median"]["c_i"], median_c_e=r["median"]["c_e"], median_ratio=r["median"]["ratio"],
                           ip_vs_input_odds_ratio=r["ip_vs_input"]["odds_ratio"],
                           **{f"trained_{k}": r.get("trained_constants", {}).get(k, np.nan) for k in ("c_i", "c_e", "ratio")}) for r in R])
    d = C.mk(f"{C.RESULTS}/ci_ce_scatter")
    T.to_csv(f"{d}/ci_ce.tsv", sep="\t", index=False)
    for model, t in T.groupby("model"):
        kinds = ("pooled", "median") + (("trained",) if t.trained_c_i.notna().any() else ())   # direct: one more panel with its trained constants
        one = t.cell.nunique() == 1
        fig, axes = plt.subplots(1, len(kinds), figsize=(4.5 * len(kinds), 4.2))
        for ax, kind in zip(axes, kinds):
            x, y = t[f"{kind}_c_e"].to_numpy(), t[f"{kind}_c_i"].to_numpy()
            ax.scatter(x, y, s=40, color="#2a78d6")
            ax.set(xscale="log", yscale="log", xlabel="c_e", ylabel="c_i", title=kind)
            ax.margins(0.16)
        fig.tight_layout()
        fig.canvas.draw()
        for ax, kind in zip(axes, kinds):                                       # first label position that is free and inside the axes
            x, y = t[f"{kind}_c_e"].to_numpy(), t[f"{kind}_c_i"].to_numpy()
            pts, used, frame = ax.transData.transform(np.c_[x, y]), [], ax.get_window_extent()
            for i, r in enumerate(t.itertuples()):
                for dx, dy, ha, va in ((6, 3, "left", "bottom"), (6, -3, "left", "top"), (-6, 3, "right", "bottom"), (-6, -3, "right", "top"),
                                       (0, 7, "center", "bottom"), (0, -7, "center", "top")):
                    a = ax.annotate(r.rbp if one else f"{r.rbp} {r.cell}", (x[i], y[i]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=8)
                    bb = a.get_window_extent()
                    if not any(bb.overlaps(o) for o in used) and not any(bb.contains(*p) for p in np.delete(pts, i, 0)) and frame.contains(bb.x0, bb.y0) and frame.contains(bb.x1, bb.y1):
                        break
                    a.remove()
                else:
                    a = ax.annotate(r.rbp if one else f"{r.rbp} {r.cell}", (x[i], y[i]), xytext=(6, 3), textcoords="offset points", fontsize=8)
                used.append(a.get_window_extent())
        fig.savefig(f"{d}/ci_ce_{model}.png", dpi=160)
        plt.close(fig)
    print(T.to_string(index=False)); print(f"-> {d}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rbp"); ap.add_argument("--cell"); ap.add_argument("--model", choices=C.MODELS)
    ap.add_argument("--trained-on", default=None, help="cell line the model was trained on, default = the same")
    ap.add_argument("--keep-s-beta", action="store_true", help="transfer with the training cell line's s and beta")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--scatter", action="store_true", help="collect all proteins and plot")
    a = ap.parse_args()
    if a.keep_s_beta and not (a.trained_on and a.model == "mixing"):
        ap.error("--keep-s-beta only with --model mixing and --trained-on")
    if a.scatter:
        scatter()
    elif a.rbp and a.cell and a.model:
        run(a)
    else:
        ap.error("give --rbp --cell --model, or --scatter")
