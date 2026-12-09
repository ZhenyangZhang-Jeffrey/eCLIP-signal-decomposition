#!/usr/bin/env python
# 草稿:每个蛋白一行,左 = CisBP-RNA 里这个蛋白自己的 motif(取和右边最像的那一条),右 = motifs.py 得到的、让信号变高的最大一类。
# 两边都画成信息量字母图(字母越高越确定),并排对齐。先跑 drafts/cisbp_own_motif_check.py(它写出这里读的表)。
# Draft: per protein, the protein's own CisBP-RNA motif (the one closest to the right-hand motif) next to the largest signal-raising
# cluster of motifs.py, both as information-content logos, aligned. Reads the table written by drafts/cisbp_own_motif_check.py.
# 用法 / usage: python drafts/cisbp_side_by_side.py  ->  results/cisbp_check/side_by_side_<model>.png
import sys
import numpy as np, pandas as pd, logomaker, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/home/fgsasse_lrs_3/data/eclip_encode/scripts")
import config as C
from drg_tools.io_utils import readin_motif_files

ORDER = ["RBFOX2", "QKI", "HNRNPL", "PCBP2", "HNRNPC", "U2AF2", "PTBP1", "HNRNPA1", "HNRNPK", "SRSF1", "IGF2BP3", "PABPN1"]
R = pd.read_csv(f"{C.PROJ}/results/cisbp_check/own_motif_check.tsv", sep="\t")
bits = lambda m: m * (2 + (m * np.log2(np.clip(m, 1e-9, 1))).sum(1, keepdims=True))      # 概率 -> 信息量 / probabilities -> bits

for model in C.MODELS:
    pairs = []
    for rbp in ORDER:
        r = R[(R.rbp == rbp) & (R.model == model) & (R.effect > 0)].sort_values("seqlets", ascending=False, kind="stable").iloc[0]   # 让信号变高的最大一类 / largest raising cluster
        Q, names, _ = readin_motif_files(f"{C.result_dir(rbp, 'HepG2', model)}/motifs/clusters_pfm.meme")
        mine = bits(np.asarray(Q[list(names.astype(int)).index(r.cluster)], float))
        known = bits(np.loadtxt(f"{C.CISBP}/pwms_all_motifs/{r.own_motif_tomtom.split()[0]}.txt", skiprows=1, usecols=(1, 2, 3, 4), ndmin=2))
        # 对齐:滑动,取重叠部分点积最大的位置 / alignment: the offset with the largest dot product over the overlap
        score = lambda o: sum(known[i] @ mine[i - o] for i in range(max(o, 0), min(len(known), o + len(mine))))
        o = max(range(1 - len(mine), len(known)), key=score)
        pairs.append((rbp, known, mine, max(-o, 0), max(o, 0)))
    width = max(max(s1 + len(a), s2 + len(b)) for _, a, b, s1, s2 in pairs)
    fig, axes = plt.subplots(len(pairs), 2, figsize=(2 * (0.9 + 0.3 * width), 0.8 * len(pairs)), squeeze=False)
    for row, (rbp, known, mine, s1, s2) in zip(axes, pairs):
        for ax, m, s in zip(row, (known, mine), (s1, s2)):
            logomaker.Logo(pd.DataFrame(np.vstack([np.zeros((s, 4)), m]), columns=list("ACGU")), ax=ax, show_spines=False,
                           color_scheme=dict(A="#008a17", C="#257de0", G="#f2a600", U="#ec4647"))
            ax.set_xlim(-0.6, width - 0.4); ax.set_ylim(0, 2); ax.set_xticks([]); ax.set_yticks([])
            ax.axhline(0, color="#c2c2c2", lw=0.8)
        row[0].set_ylabel(rbp, rotation=0, ha="right", va="center", fontsize=10, color="#191919")
    axes[0, 0].set_title("CisBP-RNA", fontsize=11); axes[0, 1].set_title(f"model ({model})", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{C.PROJ}/results/cisbp_check/side_by_side_{model}.png", dpi=200, facecolor="white")
    plt.close(fig)
    print("->", f"{C.PROJ}/results/cisbp_check/side_by_side_{model}.png")
