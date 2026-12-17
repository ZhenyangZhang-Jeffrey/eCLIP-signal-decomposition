#!/usr/bin/env python
# The three inputs of the slide figures that need a model pass (the figures are drawn by drafts/slide_figures.py):
#   windows   per protein x model: PCC of every 300-nt window on test genes (model against observed, replicate against
#             replicate) -> window_pcc.parquet
#   tracks    one test gene bound by all 12 proteins: observed crosslinks and both models' predictions -> tracks_<gene>.npz
#   peaks     candidate peaks per protein (found by motifs.py, carrying the protein's main motif): observed, predicted and
#             attributions over the summit +-50 nt -> peaks_<RBP>.npz
# The predicted lambda is scaled to the gene's observed total, i.e. it is in crosslinks per nucleotide.
# Output: results/slides/data/
# Usage: python drafts/slide_figures_data.py [windows tracks peaks] [--gene ENSG00000148248.13]
import argparse, glob, os, sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import config as C
import data as D
import evaluate as E

OUT, CELL = f"{C.PROJ}/results/slides/data", "HepG2"
RBPS = sorted(p.split("/")[-4] for p in glob.glob(f"{C.RESULTS}/*/{CELL}/mixing/ci_ce.json"))


def gene_tracks(models, row, device):         # one gene: observed, prediction scaled to the total, pre-mRNA share
    b, o = next(D.predict(models, row, device))
    L = b["L"][0]
    v, ll = b["valid"][0, :L], o["log_lam"][0, :L].double()
    c = torch.where(v, b["c_obs"][0, :L], torch.zeros_like(b["c_obs"][0, :L])).double()
    lam = torch.where(v, torch.exp(ll - torch.logsumexp(ll[v], 0)), torch.zeros_like(ll)) * c.sum()
    return c.cpu().numpy(), lam.cpu().numpy(), o["q"][0, :L].double().cpu().numpy(), b["is_exon"][0, :L].cpu().numpy()


def windows(a):
    rows = []
    for rbp in RBPS:
        T = D.gene_table(rbp, CELL)
        test = T[T.split == "test"].reset_index(drop=True)
        for name in C.MODELS:
            _, W = E.run(rbp, CELL, D.load_models(rbp, CELL, name, a.device), test[test.modelled], a.device)
            rows.append(W.rename(columns={"model": "pcc"}).assign(rbp=rbp, model=name))   # model against observed
            print(f"{rbp} {name}: {len(W):,} windows, mean PCC {W.model.mean():.4f}, replicates {W.replicates.mean():.4f}", flush=True)
    W = pd.concat(rows)[["rbp", "model", "pcc", "replicates"]].astype({"rbp": "category", "model": "category", "pcc": "float32", "replicates": "float32"})
    W.to_parquet(f"{OUT}/window_pcc.parquet", index=False, compression="zstd")   # only the four columns the figure needs


def tracks(a):
    out = dict(gene_id=a.gene, rbps=np.array(RBPS))
    for rbp in RBPS:
        T = D.gene_table(rbp, CELL)
        g = T[T.gene_id == a.gene]
        assert len(g) == 1 and g.split.iloc[0] == "test" and g.modelled.iloc[0], (rbp, "not a modelled test gene")
        for name in C.MODELS:
            c, lam, q, ex = gene_tracks(D.load_models(rbp, CELL, name, a.device), g, a.device)
            out.update({f"obs_{rbp}": c, f"lam_{name}_{rbp}": lam, f"q_{name}_{rbp}": q, "is_exon": ex})
    out.update(chrom=g.chrom.iloc[0], strand=g.strand.iloc[0], start=int(g.start.iloc[0]), end=int(g.end.iloc[0]))
    np.savez_compressed(f"{OUT}/tracks_{a.gene.split('.')[0]}.npz", **{k: (v.astype(np.float32) if isinstance(v, np.ndarray) and v.dtype == np.float64 else v) for k, v in out.items()})
    print("tracks:", a.gene, "L", len(out["is_exon"]))


def peaks(a, n=40, half=50):
    for rbp in RBPS:
        d = f"{C.result_dir(rbp, CELL, 'mixing')}/motifs"
        P = pd.read_csv(f"{d}/peaks.tsv", sep="\t").assign(row=lambda x: np.arange(len(x)))
        M = pd.read_csv(f"{d}/matches.tsv", sep="\t")
        S = pd.read_csv(f"{d}/seqlets.txt", sep=" ", names=["seqlet", "effect", "extreme", "positions"]).merge(pd.read_csv(f"{d}/clusters.txt", sep=" ", names=["seqlet", "cluster"]), on="seqlet")
        S["peak"] = S.seqlet.str.rsplit("_", n=2).str[0]
        # target clusters: the protein's own family, else the largest signal-raising cluster
        fam = M.cluster[M.family & (M.effect > 0)].tolist() or M[M.effect > 0].sort_values("seqlets", ascending=False).cluster.head(1).tolist()
        Z = np.load(f"{d}/attributions.npz")
        att = (Z["values"][:, 0].transpose(0, 2, 1) * Z["seqfeatures"])            # (peak, position, 4): attribution of the actual base
        pos_mass = np.clip(att.sum(2), 0, None)
        cand = []
        for s in S[S.cluster.isin(fam) & (S.effect > 0)].itertuples():
            x = np.array(s.positions.split(","), int)
            k = int(P.row[P.peak == s.peak].iloc[0])
            if abs(x.mean() - half) <= 20:                                          # the motif within 20 nt of the summit
                cand.append(dict(row=k, lo=int(x.min()), hi=int(x.max()), cluster=s.cluster, share=float(pos_mass[k, x.min():x.max() + 1].sum() / max(pos_mass[k].sum(), 1e-9))))
        Cd = pd.DataFrame(cand).sort_values("share", ascending=False).drop_duplicates("row").merge(P, on="row")
        Cd = Cd[Cd.crosslinks >= Cd.crosslinks.median()].sort_values("share", ascending=False).drop_duplicates("gene_id").head(n).reset_index(drop=True)
        T = D.gene_table(rbp, CELL)
        models = {m: D.load_models(rbp, CELL, m, a.device) for m in C.MODELS}
        obs, lam = np.zeros((len(Cd), 2 * half + 1)), {m: np.zeros((len(Cd), 2 * half + 1)) for m in C.MODELS}
        for i, r in Cd.iterrows():
            for m in C.MODELS:
                c, l, _, _ = gene_tracks(models[m], T[T.gene_id == r.gene_id], a.device)
                sl = slice(r.pos - half, r.pos + half + 1)
                obs[i], lam[m][i] = c[sl], l[sl]
        np.savez(f"{OUT}/peaks_{rbp}.npz", obs=obs, lam_mixing=lam["mixing"], lam_direct=lam["direct"], att=att[Cd.row.to_numpy()], seq=np.array(Cd.seq.str.replace("T", "U")),
                 target_clusters=np.array(fam))
        Cd.drop(columns=["seq"]).to_csv(f"{OUT}/peaks_{rbp}.tsv", sep="\t", index=False)
        print(f"{rbp}: target clusters {fam}, {len(Cd)} candidate peaks, best share {Cd.share.max():.2f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="*", default=["windows", "tracks", "peaks"])
    ap.add_argument("--gene", default="ENSG00000148248.13", help="the shared example gene (a test gene)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    C.mk(OUT)
    for w in a.what:
        {"windows": windows, "tracks": tracks, "peaks": peaks}[w](a)
