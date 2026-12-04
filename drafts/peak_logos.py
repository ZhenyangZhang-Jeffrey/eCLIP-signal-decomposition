#!/usr/bin/env python
# 草稿(还没进 scripts/):单个峰的归因字母图。每个峰一格:峰顶 ±30 nt,字母高度 = 这个碱基的归因(TISM),线以上 = 让预测信号变高。
# 浅色底 = 被解释的窗口(峰顶 ±10 nt);黑线 = 属于这个蛋白家族 motif 的 seqlet,灰线 = 其他 seqlet。画最强的 N 个峰,每个基因最多一个。
# 读 motifs.py 已经存好的文件,不用显卡。输出 motifs/peak_logos.png 和 peak_logos.tsv(每一格是哪个峰,从左到右、从上到下)。
# Draft: attribution logos of single peaks (TISM of the actual base, summit +-30 nt) from the files motifs.py wrote; no GPU.
# 用法 / usage: python drafts/peak_logos.py --rbp RBFOX2 --cell HepG2 --model mine [--n 12]
import argparse, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import logomaker, matplotlib.pyplot as plt

sys.path.insert(0, "/home/fgsasse_lrs_3/data/eclip_encode/scripts")
import config as C

ap = argparse.ArgumentParser()
ap.add_argument("--rbp", required=True); ap.add_argument("--cell", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--n", type=int, default=12)
a = ap.parse_args()
d = f"{C.result_dir(a.rbp, a.cell, a.model)}/motifs"
Z = np.load(f"{d}/attributions.npz")
P = pd.read_csv(f"{d}/peaks.tsv", sep="\t").assign(row=lambda x: np.arange(len(x)))
S = pd.read_csv(f"{d}/seqlets.txt", sep=" ", names=["seqlet", "effect", "extreme", "positions"]).merge(pd.read_csv(f"{d}/clusters.txt", sep=" ", names=["seqlet", "cluster"]), on="seqlet")
S["peak"] = S.seqlet.str.rsplit("_", n=2).str[0]
M = pd.read_csv(f"{d}/matches.tsv", sep="\t")
S["family"] = S.cluster.isin(M.cluster[M.family])
top = P.sort_values("crosslinks", ascending=False).drop_duplicates("gene_id").head(a.n)      # 最强的 N 个峰,每个基因一个 / the N strongest peaks, one per gene
HALF, SHOW, W = 50, 30, 10
fig, axes = plt.subplots(-(-len(top) // 2), 2, figsize=(13, 1.45 * -(-len(top) // 2)), squeeze=False)
for ax, r in zip(axes.ravel(), top.itertuples()):                                         # 从左到右、从上到下 = 从强到弱 / row by row = strongest first
    v, s = Z["values"][r.row, 0].T, Z["seqfeatures"][r.row]                                  # (位置, 4):TISM;实际的碱基 / TISM; the actual bases
    m = pd.DataFrame((v * s)[HALF - SHOW:HALF + SHOW + 1], columns=list("ACGU"), index=np.arange(-SHOW, SHOW + 1))
    ax.axvspan(-W - 0.5, W + 0.5, color="#f1f1ea", zorder=0)
    logomaker.Logo(m, ax=ax, show_spines=False, color_scheme=dict(A="#008a17", C="#257de0", G="#f2a600", U="#ec4647"))
    ax.axhline(0, color="#555555", lw=0.6)
    lo, hi = min(m.values.min(), -0.05), max(m.values.max(), 0.05)
    for q in S[S.peak == r.peak].itertuples():                                               # seqlet 的位置 / where the seqlets are
        x = np.array(q.positions.split(","), int) - HALF
        ax.plot([x.min() - 0.4, x.max() + 0.4], [lo - 0.12 * (hi - lo)] * 2, color="#111111" if q.family else "#9a9a9a", lw=2.6, solid_capstyle="butt")
    ax.set_xlim(-SHOW - 0.6, SHOW + 0.6); ax.set_ylim(lo - 0.2 * (hi - lo), hi * 1.05)
    ax.set_xticks(range(-SHOW, SHOW + 1, 10)); ax.tick_params(labelsize=8, length=2)
    if ax not in axes[-1]:                                                                    # 横坐标的数字只留最下面一行 / x labels on the bottom row only
        ax.set_xticklabels([])
    ax.spines["left"].set_visible(True); ax.spines["bottom"].set_visible(True); ax.locator_params(axis="y", nbins=3)
for ax in axes.ravel()[len(top):]:
    ax.axis("off")
fig.tight_layout()
fig.savefig(f"{d}/peak_logos.png", dpi=170, facecolor="white")
top[["peak", "chrom", "strand", "genome_pos", "crosslinks", "rep1", "rep2", "seqlets", "family_seqlet", "clusters"]].to_csv(f"{d}/peak_logos.tsv", sep="\t", index=False)
print(top[["peak", "crosslinks", "seqlets", "family_seqlet", "clusters"]].to_string(index=False)); print(f"-> {d}/peak_logos.png")
