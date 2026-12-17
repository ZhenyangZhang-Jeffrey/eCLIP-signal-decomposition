#!/usr/bin/env python
# A check, not part of the pipeline; nothing inside motifs/ is changed.
# For every cluster motif of motifs.py: is the protein's OWN CisBP-RNA motif significant in both comparisons (q <= 0.1), and where
# does the protein rank among all proteins of the database (tomtom p)? Recomputed with the same compare() as motifs.py
# (matches.tsv keeps only the top 5 matches).
# Output: results/cisbp_check/
#   own_motif_check.tsv  one row per protein x model x cluster: own_both = significant in both; own_rank_tomtom = rank of the
#                        protein; n_both = number of proteins significant in both
#   summary.tsv          one row per protein x model: own_share_of_raising = share of the signal-raising seqlets in own_both
#                        clusters; top_* = the largest raising cluster (most seqlets among the clusters with a mean effect > 0)
# Usage: python drafts/cisbp_own_motif_check.py [--rbps RBFOX2,QKI] [--models mixing,direct]
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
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
            # the best motif of every protein, per algorithm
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
        assert ((G.stored_match == rbp) == G.own_both).all(), "matches.tsv disagrees with the recomputation"
        rows.append(G)
        # the sign of every seqlet's own effect (> 0 raises the predicted signal)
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
