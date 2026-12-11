#!/usr/bin/env python
# 幻灯片的图要用、而结果文件里没有现成的三份数据(要跑模型,所以单独一步;画图在 drafts/slide_figures.py):
#   windows   每个蛋白 x 模型:测试基因上每个 300-nt 窗口的 PCC(模型对实测、两个重复互相比)-> window_pcc.parquet
#   tracks    一个 12 个蛋白都结合的测试基因:每个蛋白逐位置的实测交联和两种模型的预测 -> tracks_<基因>.npz
#   peaks     每个蛋白若干候选峰(motifs.py 找到的、带这个蛋白主要 motif 的峰):峰顶 ±50 nt 的实测、预测和归因 -> peaks_<蛋白>.npz
#   预测的 λ 都按该基因的实测总数缩放,和实测同单位(每个核苷酸的交联数)。
# 输出 / output: results/slides/data/
# Three inputs of the slide figures that need a model pass: per-window PCC of every protein x model on test genes, observed and
# predicted tracks of all proteins on one shared test gene, and observed / predicted / attribution windows of candidate peaks.
# 用法 / usage: python drafts/slide_figures_data.py [windows tracks peaks] [--gene ENSG00000148248.13]
import argparse, glob, sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/home/fgsasse_lrs_3/data/eclip_encode/scripts")
import config as C
import data as D
import evaluate as E

OUT, CELL = f"{C.PROJ}/results/slides/data", "HepG2"
RBPS = sorted(p.split("/")[-4] for p in glob.glob(f"{C.RESULTS}/*/{CELL}/mine/ci_ce.json"))


def gene_tracks(models, row, device):         # 一个基因:实测、按总数缩放的预测、前体比例 / one gene: observed, prediction scaled to the total, pre-mRNA share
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
            rows.append(W.rename(columns={"model": "pcc"}).assign(rbp=rbp, model=name))   # pcc = 模型对实测 / model against observed
            print(f"{rbp} {name}: {len(W):,} windows, mean PCC {W.model.mean():.4f}, replicates {W.replicates.mean():.4f}", flush=True)
    W = pd.concat(rows)[["rbp", "model", "pcc", "replicates"]].astype({"rbp": "category", "model": "category", "pcc": "float32", "replicates": "float32"})
    W.to_parquet(f"{OUT}/window_pcc.parquet", index=False, compression="zstd")   # 只留画图要的四列 / only the four columns the figure needs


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
        d = f"{C.result_dir(rbp, CELL, 'mine')}/motifs"
        P = pd.read_csv(f"{d}/peaks.tsv", sep="\t").assign(row=lambda x: np.arange(len(x)))
        M = pd.read_csv(f"{d}/matches.tsv", sep="\t")
        S = pd.read_csv(f"{d}/seqlets.txt", sep=" ", names=["seqlet", "effect", "extreme", "positions"]).merge(pd.read_csv(f"{d}/clusters.txt", sep=" ", names=["seqlet", "cluster"]), on="seqlet")
        S["peak"] = S.seqlet.str.rsplit("_", n=2).str[0]
        # 目标类:和这个蛋白同家族的类;一个都没有就取让信号变高的最大一类 / target clusters: the protein's own family, else the largest signal-raising cluster
        fam = M.cluster[M.family & (M.effect > 0)].tolist() or M[M.effect > 0].sort_values("seqlets", ascending=False).cluster.head(1).tolist()
        Z = np.load(f"{d}/attributions.npz")
        att = (Z["values"][:, 0].transpose(0, 2, 1) * Z["seqfeatures"])            # (峰, 位置, 4):实际碱基的归因 / attribution of the actual base
        pos_mass = np.clip(att.sum(2), 0, None)
        cand = []
        for s in S[S.cluster.isin(fam) & (S.effect > 0)].itertuples():
            x = np.array(s.positions.split(","), int)
            k = int(P.row[P.peak == s.peak].iloc[0])
            if abs(x.mean() - half) <= 20:                                          # motif 在峰顶 ±20 nt 以内 / the motif within 20 nt of the summit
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
        np.savez(f"{OUT}/peaks_{rbp}.npz", obs=obs, lam_mine=lam["mine"], lam_direct=lam["direct"], att=att[Cd.row.to_numpy()], seq=np.array(Cd.seq.str.replace("T", "U")),
                 target_clusters=np.array(fam))
        Cd.drop(columns=["seq"]).to_csv(f"{OUT}/peaks_{rbp}.tsv", sep="\t", index=False)
        print(f"{rbp}: target clusters {fam}, {len(Cd)} candidate peaks, best share {Cd.share.max():.2f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="*", default=["windows", "tracks", "peaks"])
    ap.add_argument("--gene", default="ENSG00000148248.13", help="12 个蛋白共用的例子基因(测试基因)/ the shared example gene (a test gene)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    C.mk(OUT)
    for w in a.what:
        {"windows": windows, "tracks": tracks, "peaks": peaks}[w](a)
