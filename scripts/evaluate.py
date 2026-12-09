#!/usr/bin/env python
# 评估一个模型,只在测试基因上(训练时没见过),两类读数:
#   总数的相关性      预测的基因交联总数对实测总数:Spearman、log 上的 Pearson、2 倍以内的基因比例(实测 >= 20 的基因)
#   单个形状的相关性  (a) 窗口:交联富集的 300-nt 窗口里,预测形状对实测的 Pearson,对窗口取平均
#                     (b) 基因:每个基因按 100 nt 一格,预测对实测的 Pearson,对基因取中位数(交联 >= 50 的基因)
#   形状两项只在交联不少于 100 的测试基因上算(和训练形状用的门槛相同);每一项旁边给出参照:两个实验重复互相比。
# 跨细胞系(--trained-on HepG2 --cell K562):用在 HepG2 上训练的模型,换成 K562 的 RNA-seq 输入,在 K562 的 eCLIP 上评估。
#   权重(导师的模型还有 c_i、c_e、b)来自训练的细胞系。我的模型的 s、β 有两种做法:
#     默认             换 RNA-seq,s、β 也换成目标细胞系自己的(它的 mixing.json,从它的输入对照重新量)
#     --keep-s-beta    只换 RNA-seq,s、β 沿用训练细胞系的(目标细胞系完全没有 eCLIP 输入对照时只能这样)
#   导师的模型没有 s、β,它的迁移就是"只换 RNA-seq"。
# 输出 / output: results/<蛋白>/<细胞系>/<模型>/metrics.json、metrics.txt、genes.parquet
#   (跨细胞系时文件名前加 transfer_from_<细胞系>_;带 --keep-s-beta 时是 transfer_from_<细胞系>_keep_s_beta_)
# Evaluate a model on test genes: correlation of gene totals and correlation of individual profiles (enriched 300-nt windows and
# per-gene 100-nt bins), each with the replicate-against-replicate reference; --trained-on evaluates a model on another cell line
# (weights from the training cell line; s and beta of "mine" are the target cell line's own by default, the training cell line's
# with --keep-s-beta = only the RNA-seq is swapped; "direct" has no s / beta, its constants c_i, c_e, b come with the weights).
# 用法 / usage: python scripts/evaluate.py --rbp RBFOX2 --cell HepG2 --model mine
#               python scripts/evaluate.py --rbp RBFOX2 --cell K562 --model mine --trained-on HepG2 [--keep-s-beta]
import argparse, json, os, sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, poisson, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import data as D


def total_metrics(y, mu):                   # 预测总数 mu 对实测总数 y / predicted against observed totals
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    big = y >= 20
    err = np.abs(np.log2((mu[big] + 1) / (y[big] + 1)))
    return dict(genes=int(len(y)), spearman=float(spearmanr(y, mu).statistic), pearson_log=float(pearsonr(np.log10(y + 1), np.log10(mu + 1))[0]),
                within_2fold=float((err < 1).mean()))


# 交联富集的窗口(RBPNet 的规则):100-nt 滑窗里的交联数显著高于基因平均(泊松 p < 0.01)、不少于 8 个,再扩成 300 nt
# Enriched windows (RBPNet's rule): 100-nt windows above the gene's rate (Poisson p < 0.01) with >= 8 crosslinks, extended to 300 nt
def select_windows(c, w=100, final=300, jump=50, min_n=8, min_h=2, p=0.01):
    L = len(c)
    if L < w or c.sum() == 0:
        return []
    cs = np.concatenate([[0.0], np.cumsum(c)])
    sums = cs[w:] - cs[:-w]
    highs = np.lib.stride_tricks.sliding_window_view(c, w).max(1)
    hits = np.flatnonzero((poisson.sf(sums - 1, c.sum() * w / L) < p) & (sums >= min_n) & (highs >= min_h))
    sel, last = [], -10 ** 9
    for i in hits:
        if i >= last + jump:
            sel.append(int(i)); last = int(i)
    ext = (final - w) // 2
    return [(max(0, i - ext), min(L, i + w + ext)) for i in sel]


def profile(log_lam, valid, s, e):          # 一段范围内的预测形状(相对值),不可用的位置为 0 / relative predicted profile, 0 where unusable
    ll, v = log_lam[s:e], valid[s:e]
    return np.where(v, np.exp(np.clip(ll - ll[v].max(), -700, 0)), 0.0) if v.any() else np.zeros(e - s)


def pcc(x, y, min_n=2, undefined=0.0):
    return undefined if len(x) < min_n or x.std() == 0 or y.std() == 0 else float(np.corrcoef(x, y)[0, 1])


def binsum(x, w):
    n = -(-len(x) // w)
    return np.pad(x.astype(np.float64), (0, n * w - len(x))).reshape(n, w).sum(1)


# 在一批基因上算:预测总数、窗口 PCC、每个基因的 100-nt PCC / totals, window PCC and per-gene 100-nt PCC over a set of genes
def run(rbp, cell, models, tab, device="cuda"):
    i1, i2 = D.xl_index(rbp, cell, "rep1"), D.xl_index(rbp, cell, "rep2")
    co = {r.gene_id: (str(r.chrom), str(r.strand), int(r.start), int(r.end)) for r in tab.itertuples(index=False)}
    genes, windows = [], []
    for b, o in D.predict(models, tab, device):
        log_total = o["log_total"].double().cpu().numpy()
        for j, g in enumerate(b["genes"]):
            L = b["L"][j]
            ll, valid = o["log_lam"][j, :L].cpu().numpy(), b["valid"][j, :L].cpu().numpy()
            c1, c2 = D.counts_in_gene(i1, *co[g]), D.counts_in_gene(i2, *co[g])
            cm = c1 + c2
            for s, e in select_windows(cm):
                pred = profile(ll, valid, s, e)
                v = valid[s:e] & (pred > 0)
                if cm[s:e][v].sum() > 0 and pred[v].std() > 0:
                    windows.append(dict(gene_id=g, start=s, model=pcc(pred, cm[s:e]), replicates=pcc(c1[s:e], c2[s:e])))
            v1, v2 = np.where(valid, c1, 0.0), np.where(valid, c2, 0.0)
            N, lam = float((v1 + v2).sum()), profile(ll, valid, 0, L)
            row = dict(gene_id=g, N=N, pred_total=float(np.exp(log_total[j])), pcc100=np.nan, rep100=np.nan)
            if lam.sum() > 0 and N >= 50:
                keep = binsum(valid, 100) > 0
                row["pcc100"] = pcc(binsum(lam / lam.sum() * N, 100)[keep], binsum(v1 + v2, 100)[keep], 3, np.nan)
                row["rep100"] = pcc(binsum(v1, 100)[keep], binsum(v2, 100)[keep], 3, np.nan)
            genes.append(row)
    return pd.DataFrame(genes), pd.DataFrame(windows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rbp", required=True); ap.add_argument("--cell", required=True)
    ap.add_argument("--model", required=True, choices=C.MODELS)
    ap.add_argument("--trained-on", default=None, help="模型是在哪个细胞系上训练的;不给 = 同一个 / cell line the model was trained on, default = the same")
    ap.add_argument("--keep-s-beta", action="store_true", help="跨细胞系时 s、β 沿用训练细胞系的(只换 RNA-seq)/ transfer with the training cell line's s and beta")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.keep_s_beta and not (a.trained_on and a.model == "mine"):
        ap.error("--keep-s-beta 只用于 --model mine 加 --trained-on / only with --model mine and --trained-on")
    src = a.trained_on or a.cell
    models = D.load_models(a.rbp, src, a.model, a.device, mixing_from=a.cell if a.trained_on else None, keep_s_beta=a.keep_s_beta)
    T = D.gene_table(a.rbp, a.cell)
    test = T[T.split == "test"].reset_index(drop=True)
    G, W = run(a.rbp, a.cell, models, test, a.device)
    G = G.merge(test[["gene_id", "modelled", "N_rep1", "N_rep2"]], on="gene_id")
    W = W[W.gene_id.isin(set(test.gene_id[test.modelled]))]
    if a.trained_on:                        # 换了细胞系,文库大小不同:先把预测总数整体乘一个常数(中位数对齐),相关性不受影响
        G["pred_total"] *= float(np.median((G.N[G.N >= 20] + 1) / (G.pred_total[G.N >= 20] + 1)))
    rest = T[T.split != "test"]
    scale = rest.N_rep1.sum() / rest.N_rep2.sum()
    Gm = G[G.modelled]
    out = dict(rbp=a.rbp, cell=a.cell, model=a.model, trained_on=src, mixing_from=src if a.keep_s_beta else a.cell, seeds=len(models),
               total=dict(model=total_metrics(G.N, G.pred_total), replicates=total_metrics(G.N_rep1, G.N_rep2 * scale)),
               profile=dict(windows=int(len(W)), window_pcc=float(W.model.mean()), window_pcc_replicates=float(W.replicates.mean()),
                            genes=int(Gm.pcc100.notna().sum()), gene_pcc_100nt=float(Gm.pcc100.median()), gene_pcc_100nt_replicates=float(Gm.rep100.median())))
    d = C.mk(C.result_dir(a.rbp, a.cell, a.model))
    pre = (f"transfer_from_{src}_" if a.trained_on else "") + ("keep_s_beta_" if a.keep_s_beta else "")
    t, p = out["total"], out["profile"]
    how = f", trained on {src}" + (f", s and beta of {out['mixing_from']}" if a.model == "mine" else "") if a.trained_on else ""
    txt = [f"{a.rbp} {a.cell}, model {a.model} ({len(models)} seed{'s' if len(models) > 1 else ''}{how}), test genes",
           "", f"{'':<34}{'model':>10}{'replicates':>12}",
           f"{'total: Spearman':<34}{t['model']['spearman']:>10.3f}{t['replicates']['spearman']:>12.3f}",
           f"{'total: Pearson (log)':<34}{t['model']['pearson_log']:>10.3f}{t['replicates']['pearson_log']:>12.3f}",
           f"{'total: genes within 2-fold':<34}{t['model']['within_2fold'] * 100:>9.0f}%{t['replicates']['within_2fold'] * 100:>11.0f}%",
           f"{'profile: window PCC':<34}{p['window_pcc']:>10.3f}{p['window_pcc_replicates']:>12.3f}",
           f"{'profile: per-gene PCC, 100 nt':<34}{p['gene_pcc_100nt']:>10.3f}{p['gene_pcc_100nt_replicates']:>12.3f}",
           "", f"genes for totals {t['model']['genes']:,}; windows {p['windows']:,}; genes for the per-gene PCC {p['genes']:,}"]
    print("\n".join(txt))
    json.dump(out, open(f"{d}/{pre}metrics.json", "w"), indent=1)
    open(f"{d}/{pre}metrics.txt", "w").write("\n".join(txt) + "\n")
    G.to_parquet(f"{d}/{pre}genes.parquet", index=False)
    print(f"-> {d}/{pre}metrics.txt")


if __name__ == "__main__":
    main()
