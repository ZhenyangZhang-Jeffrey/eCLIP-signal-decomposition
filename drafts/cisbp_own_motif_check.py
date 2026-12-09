#!/usr/bin/env python
# 核对用,不属于正式流程,不改 motifs/ 里的任何结果 / a check, not part of the pipeline; nothing inside motifs/ is changed.
# 问题:motifs.py 得到的每一类 motif,和 CisBP-RNA 里"这个蛋白自己"登记的 motif 是不是同一个序列?
#   matches.tsv 只留了每类排在最前面的 5 个匹配;这里把每一类对数据库里全部 motif 的 p / q 重算一遍(同一个 compare 函数),
#   再专门看这个蛋白自己的 motif:两种算法是否都显著(q <= 0.1)、这个蛋白在数据库全部蛋白里排第几(按 tomtom 的 p 值)。
# 输出 / output: results/cisbp_check/
#   own_motif_check.tsv  每个蛋白 x 模型 x 类一行:own_both = 两种算法都显著;own_rank_tomtom = 这个蛋白排第几;n_both = 有多少个蛋白两种算法都显著
#   summary.tsv          每个蛋白 x 模型一行:own_share_of_raising = 让信号变高的 seqlet 里,属于 own_both 的类的比例;
#                        top_* = 让信号变高的最大一类(类的平均作用 > 0 里 seqlet 最多的)
# For every cluster motif of motifs.py: is the protein's OWN CisBP-RNA motif significant in both comparisons (q <= 0.1), and where does
# the protein rank among all proteins of the database (tomtom p)? Recomputed with the same compare() as motifs.py (matches.tsv keeps only
# the top 5). summary.tsv: share of the signal-raising seqlets that sit in clusters matching the own motif, and the largest raising cluster.
# 用法 / usage: python drafts/cisbp_own_motif_check.py [--rbps RBFOX2,QKI] [--models mine,direct]
import argparse, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/home/fgsasse_lrs_3/data/eclip_encode/scripts")
import config as C
import motifs as Mo
from drg_tools.io_utils import readin_motif_files

ap = argparse.ArgumentParser()
ap.add_argument("--rbps", default="RBFOX2,QKI,HNRNPL,PCBP2,HNRNPC,U2AF2,PTBP1,HNRNPA1,HNRNPK,SRSF1,IGF2BP3,PABPN1")
ap.add_argument("--models", default=",".join(C.MODELS)); ap.add_argument("--cell", default="HepG2")
a = ap.parse_args()
out = C.mk(f"{C.PROJ}/results/cisbp_check")

mats, DB = Mo.load_cisbp()
prot = DB.protein.to_numpy()
rows, summ = [], []
for rbp in a.rbps.split(","):
    own = DB[DB.protein == rbp]
    assert len(own), f"{rbp}: no motif with a matrix in CisBP-RNA"
    for model in a.models.split(","):
        d = f"{C.result_dir(rbp, a.cell, model)}/motifs"
        Q, names, _ = readin_motif_files(f"{d}/clusters_pfm.meme")
        M = pd.read_csv(f"{d}/matches.tsv", sep="\t").set_index("cluster")
        p1, q1, p2, q2 = Mo.compare(Q, mats)
        part = []
        for k, c in enumerate(names.astype(int)):
            # 每个蛋白取它最好的一条 / the best motif of every protein, per algorithm
            b1, b2 = pd.Series(p1[k][DB.col], index=prot).groupby(level=0).min(), pd.Series(p2[k][DB.col], index=prot).groupby(level=0).min()
            s1, s2 = pd.Series(q1[k][DB.col], index=prot).groupby(level=0).min(), pd.Series(q2[k][DB.col], index=prot).groupby(level=0).min()
            both = (s1 <= Mo.Q_CUT) & (s2 <= Mo.Q_CUT)
            o1, o2 = own.iloc[np.argmin(p1[k][own.col])], own.iloc[np.argmin(p2[k][own.col])]
            m = M.loc[c]
            part.append(dict(rbp=rbp, model=model, cluster=c, seqlets=int(m.seqlets), exon_seqlets=int(m.exon_seqlets), peaks=int(m.peaks), effect=float(m.effect),
                             consensus=m.consensus, stored_match=m["match"], stored_best=m["best"], stored_family=bool(m["family"]),
                             own_q_drg=float(s1[rbp]), own_q_tomtom=float(s2[rbp]), own_both=bool(both[rbp]),
                             own_rank_drg=int((b1 < b1[rbp]).sum() + 1), own_rank_tomtom=int((b2 < b2[rbp]).sum() + 1), proteins=len(b1),
                             n_both=int(both.sum()), own_motif_drg=f"{o1.motif} ({o1.type})", own_motif_tomtom=f"{o2.motif} ({o2.type})",
                             top_tomtom="; ".join(b2.sort_values().index[:3])))
        G = pd.DataFrame(part).sort_values("seqlets", ascending=False)
        assert ((G.stored_match == rbp) == G.own_both).all(), "matches.tsv 和重算的结果对不上 / matches.tsv disagrees with the recomputation"
        rows.append(G)
        # 每个 seqlet 自己的作用方向(> 0 = 让预测信号变高)/ the sign of every seqlet's own effect
        S = pd.read_csv(f"{d}/seqlets.txt", sep=" ", names=["seqlet", "effect", "extreme", "positions"]).merge(
            pd.read_csv(f"{d}/clusters.txt", sep=" ", names=["seqlet", "cluster"]), on="seqlet")
        up, top = S[S.effect > 0], G[G.effect > 0].iloc[0]
        summ.append(dict(rbp=rbp, model=model, peaks=len(pd.read_csv(f"{d}/peaks.tsv", sep="\t", usecols=["peak"])), seqlets=len(S), raising_seqlets=len(up),
                         own_share_of_raising=float(up.cluster.isin(G.cluster[G.own_both]).mean()), clusters=len(G), own_clusters=int(G.own_both.sum()),
                         top_cluster=top.consensus, top_seqlets=int(top.seqlets), top_effect=float(top.effect), top_own_both=bool(top.own_both),
                         top_own_q_drg=float(top.own_q_drg), top_own_q_tomtom=float(top.own_q_tomtom), top_own_rank=int(top.own_rank_tomtom),
                         top_n_both=int(top.n_both), proteins=int(top.proteins)))
        print(rbp, model, len(G), "clusters", flush=True)
pd.concat(rows).to_csv(f"{out}/own_motif_check.tsv", sep="\t", index=False, float_format="%.4g")
pd.DataFrame(summ).to_csv(f"{out}/summary.tsv", sep="\t", index=False, float_format="%.4g")
print("->", out)
