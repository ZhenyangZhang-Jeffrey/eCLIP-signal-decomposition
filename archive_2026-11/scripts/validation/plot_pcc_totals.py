#!/usr/bin/env python
# 按导师草图出图(测试折基因):
#   (1) total binding:每个外显子 / 内含子的总交联数,预测 vs 观测(散点 + PCC);
#   (2) per-sequence PCC:每个基因「预测曲线 vs 观测曲线」沿整条基因的 Pearson r,分 all / exon-only / intron-only 位置;
#   (3) 这些 PCC 的分布(直方图、箱线图、exon PCC vs intron PCC 散点);
#   (4) 示例基因轨迹(观测 vs 预测,20 nt 分箱,外显子加底纹)。
# Figures for the advisor's sketch on test-fold genes: total binding per exon / intron (predicted vs observed),
# per-sequence PCC (per gene, along the whole gene; all / exon-only / intron-only positions), their distributions,
# example gene tracks.
#   预测 = 模型 λ(只定义到每基因一个常数),所以片段总量 = 基因观测总数 x 模型预测的片段份额 pi_seg;
#   length-only 基线 = 基因观测总数 x 片段长度份额。因为两轴共用基因总数,同时给出「只看份额」的 PCC
#   (log pi_seg vs log 观测份额,基因总数不参与)。观测 = rep1 + rep2 合并(与 RBPNet 窗口评价一致);
#   rep1 / rep2 单独算的数字写进 csv。这里的 per-sequence PCC 是整条基因的相关,不是 RBPNet 的 300-nt 富集窗口 PCC。
# usage: python scripts/validation/plot_pcc_totals.py --run processed/baseline/runs_v12c_combo_segtot_fixed
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="processed/baseline/runs_v12c_combo_segtot_fixed")
ap.add_argument("--rep1", default="processed/baseline/dataset_rep1_minxl100_v4")
ap.add_argument("--fold", type=int, default=None)
ap.add_argument("--n-folds", type=int, default=5)
ap.add_argument("--device", default="cuda")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--min-xl", type=int, default=50,
                help="a compartment's per-gene PCC enters the plots only if it has >= this many merged crosslinks")
ap.add_argument("--track-bin", type=int, default=20, help="bin width (nt) for the example tracks")
ap.add_argument("--out", default=None)
a = ap.parse_args()
name = a.run.rstrip("/").split("/")[-1]
out_base = a.out or f"{C.OUT_DIR}/pcc_totals_{name}"
log = C.Logger(out_base + ".txt")

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, OBS = "#0b0b0b", "#52514e", "#e6e5e1", "#8a8984"
COL = {"all": BLUE, "exon": ORANGE, "intron": AQUA}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "font.size": 9, "axes.titlesize": 10})


def pcc_nan(x, y):
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def binned(x, w=10):
    n = len(x) // w * w
    return x[:n].reshape(-1, w).sum(1)


def rebin_fixed(x, w):   # 画图用:固定 w nt 一个 bin(求和),最后一个 bin 可能短 / fixed-width bins for drawing
    L = len(x); edges = np.append(np.arange(0, L, w), L)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    return cs[edges[1:]] - cs[edges[:-1]], edges


model, A, ck = C.load_checkpoint(a.run, a.device)
fold = a.fold if a.fold is not None else (A["fold"] if A else 0)
M = C.manifest(a.rep1)
test = C.test_fold_genes(M.gene_id, fold, a.n_folds)
Mt = M[M.gene_id.isin(test)].reset_index(drop=True)
if a.limit:
    Mt = Mt.iloc[:a.limit]
log(f"model {ck}\ntest fold {fold}: {len(Mt)} genes, {Mt.L.sum() / 1e6:.1f} Mb")
log("prediction = model lambda (defined up to one constant per gene); observed = rep1 + rep2 merged crosslinks")
log("per-sequence PCC = Pearson r along the WHOLE gene (not the RBPNet 300-nt enriched-window PCC)\n")

idx1, idx2 = C.xl_index("rep1"), C.xl_index("rep2")
G, S, TR = [], [], {}
for k, r in enumerate(Mt.itertuples(index=False)):
    P = C.predict_gene(model, f"{C.PROJ}/{a.rep1}/{r.gene_id}.npz", a.device)
    c1 = C.counts_in_gene(idx1, r.chrom, r.strand, r.start, r.end)
    c2 = C.counts_in_gene(idx2, r.chrom, r.strand, r.start, r.end)
    cm = c1 + c2
    L, valid, seg, is_exon = P["L"], P["valid"], P["seg"], P["is_exon"]
    lam = C.profile(P["log_lam"], valid, 0, L)          # 正比于 λ,无效位置为 0 / proportional to lambda, 0 where invalid
    row = dict(gene=r.gene_id, L=L, n_valid=int(valid.sum()), xl_merged=float(cm[valid].sum()),
               xl_rep1=float(c1[valid].sum()), xl_rep2=float(c2[valid].sum()),
               xl_invalid=float(cm[~valid].sum()))
    # ---- per-sequence PCC / 每基因曲线相关 ----
    for comp, m in (("all", valid), ("exon", valid & is_exon), ("intron", valid & ~is_exon)):
        row[f"n_{comp}"] = int(m.sum()); row[f"xl_{comp}"] = float(cm[m].sum())
        row[f"pcc_{comp}"] = pcc_nan(lam[m], cm[m])
        row[f"pcc_{comp}_10nt"] = pcc_nan(binned(lam[m]), binned(cm[m]))
        row[f"pcc_{comp}_rep1"] = pcc_nan(lam[m], c1[m])
        row[f"pcc_{comp}_rep2"] = pcc_nan(lam[m], c2[m])
        row[f"pcc_{comp}_rep12"] = pcc_nan(c1[m], c2[m])               # 重复样本一致性 / replicate concordance
        row[f"pcc_{comp}_rep12_10nt"] = pcc_nan(binned(c1[m]), binned(c2[m]))
    # ---- segment totals / 每片段总量 ----
    sid = seg[valid]; ns = int(sid.max()) + 1
    n_val = np.bincount(sid, minlength=ns)
    lam_seg = np.bincount(sid, weights=lam[valid], minlength=ns)
    obs = np.bincount(sid, weights=cm[valid], minlength=ns)
    obs1 = np.bincount(sid, weights=c1[valid], minlength=ns)
    obs2 = np.bincount(sid, weights=c2[valid], minlength=ns)
    exo = np.bincount(sid, weights=is_exon[valid].astype(float), minlength=ns) > 0.5 * np.maximum(n_val, 1)
    keep = n_val > 0
    pi_model = lam_seg / lam_seg.sum(); pi_len = n_val / n_val.sum()
    N = obs.sum()
    for j in np.flatnonzero(keep):
        S.append(dict(gene=r.gene_id, seg=int(j), is_exon=bool(exo[j]), n_valid=int(n_val[j]),
                      obs=float(obs[j]), obs_rep1=float(obs1[j]), obs_rep2=float(obs2[j]), gene_total=float(N),
                      pi_model=float(pi_model[j]), pi_len=float(pi_len[j]),
                      pred_model=float(N * pi_model[j]), pred_len=float(N * pi_len[j])))
    row["n_seg_dataset"] = int(len(np.unique(seg))); row["n_seg"] = int(keep.sum())
    row["n_seg_exon"] = int((keep & exo).sum()); row["n_seg_intron"] = int((keep & ~exo).sum())
    row["pcc_segtot_model"] = pcc_nan(np.log1p(N * pi_model[keep]), np.log1p(obs[keep])) if keep.sum() >= 3 else np.nan
    row["pcc_segtot_len"] = pcc_nan(np.log1p(N * pi_len[keep]), np.log1p(obs[keep])) if keep.sum() >= 3 else np.nan
    row["lam_raw_sum"] = float(np.exp(np.clip(P["log_lam"][valid].astype(np.float64), -700, 700)).sum())
    G.append(row)
    # ---- 示例轨迹候选 / candidate example tracks: short, well covered in BOTH compartments ----
    if 3_000 <= L <= 40_000 and row["xl_all"] >= 300 and row["xl_exon"] >= a.min_xl and row["xl_intron"] >= a.min_xl:
        ob, edges = rebin_fixed(cm, a.track_bin); pb, _ = rebin_fixed(lam, a.track_bin)
        ex = valid & is_exon
        bounds = np.flatnonzero(np.diff(np.concatenate([[0], ex.astype(int), [0]])))
        TR[r.gene_id] = dict(obs=ob, pred=pb, edges=edges, exons=list(zip(bounds[::2], bounds[1::2])), L=L)
    if (k + 1) % 200 == 0:
        print(f"  {k + 1}/{len(Mt)} genes", flush=True)

G, S = pd.DataFrame(G), pd.DataFrame(S)
G.to_csv(out_base + "_genes.csv", index=False); S.to_csv(out_base + "_segments.csv", index=False)

# =============================== text summary ===============================
log("==================== 1. total binding per segment (test-fold genes) ====================")
log("  predicted segment total = gene's observed total x model share pi_seg; length-only = gene total x length share")
log("  (both axes share the gene total, so the share-based PCC below is the cleaner number)")
log(f"  {'segments':<10}{'n':>7}{'PCC log1p model':>17}{'PCC log1p length':>18}{'Spearman model':>16}{'Spearman length':>17}")
tot = {}
for lab, d in (("exon", S[S.is_exon]), ("intron", S[~S.is_exon]), ("all", S)):
    tot[lab] = dict(n=len(d), genes=d.gene.nunique(),
                    pcc=pcc_nan(np.log1p(d.pred_model.to_numpy()), np.log1p(d.obs.to_numpy())),
                    pcc_len=pcc_nan(np.log1p(d.pred_len.to_numpy()), np.log1p(d.obs.to_numpy())),
                    sp=spearmanr(d.pred_model, d.obs).statistic, sp_len=spearmanr(d.pred_len, d.obs).statistic)
    log(f"  {lab:<10}{tot[lab]['n']:>7}{tot[lab]['pcc']:>17.3f}{tot[lab]['pcc_len']:>18.3f}{tot[lab]['sp']:>16.3f}{tot[lab]['sp_len']:>17.3f}")
log("  same, on shares (log pi_seg vs log observed share; gene total not used; segments with >= 1 count):")
Sp = S[S.obs > 0]
for lab, d in (("exon", Sp[Sp.is_exon]), ("intron", Sp[~Sp.is_exon]), ("all", Sp)):
    sh = np.log(d.obs / d.gene_total).to_numpy()
    tot[lab].update(n_sh=len(d), pcc_sh=pcc_nan(np.log(d.pi_model.to_numpy()), sh), pcc_sh_len=pcc_nan(np.log(d.pi_len.to_numpy()), sh))
    log(f"  {lab:<10}{tot[lab]['n_sh']:>7}{tot[lab]['pcc_sh']:>17.3f}{tot[lab]['pcc_sh_len']:>18.3f}")
better = (G.pcc_segtot_model > G.pcc_segtot_len).mean() * 100
log(f"  per-gene PCC of segment totals (log1p, genes with >= 3 segments, n={G.pcc_segtot_model.notna().sum()}):"
    f" model mean {G.pcc_segtot_model.mean():.3f} median {G.pcc_segtot_model.median():.3f};"
    f" length-only mean {G.pcc_segtot_len.mean():.3f} median {G.pcc_segtot_len.median():.3f};"
    f" model > length-only in {better:.1f}% of genes")
gt = G[G.xl_merged > 0]
log(f"  per-gene total (NOT modelled: the loss is within-gene only): PCC(log sum lambda, log N_gene) = "
    f"{pcc_nan(np.log(gt.lam_raw_sum.to_numpy()), np.log(gt.xl_merged.to_numpy())):.3f};"
    f" PCC(log L, log N_gene) = {pcc_nan(np.log(gt.L.to_numpy().astype(float)), np.log(gt.xl_merged.to_numpy())):.3f}")
diff = (G.n_seg_exon - G.n_seg_intron).value_counts().sort_index()
log(f"  segment bookkeeping: {int(G.n_seg_dataset.sum())} segments in the dataset, {len(S)} with >= 1 valid position"
    f" (segments fully masked = no usable w or overlap mask are dropped, as in training);"
    f" exon - intron segments per gene: {', '.join(f'{int(k)}: {int(v)}' for k, v in diff.items())};"
    f" genes with no valid exon {int((G.n_seg_exon == 0).sum())}, no valid intron {int((G.n_seg_intron == 0).sum())}")

log("\n==================== 2. per-sequence PCC (one value per gene, prediction vs counts along the whole gene) ====================")
log(f"  compartments with < {a.min_xl} merged crosslinks are excluded from that compartment's row")
log(f"  {'positions':<10}{'counts':<8}{'n genes':>8}{'mean':>8}{'median':>8}{'mean10nt':>10}{'med10nt':>9}"
    f"{'rep1v2':>8}{'rep1v2 10nt':>12}")
for comp in ("all", "exon", "intron"):
    d = G[G[f"xl_{comp}"] >= a.min_xl]
    for cnt, suf in (("merged", ""), ("rep1", "_rep1"), ("rep2", "_rep2")):
        v = d[f"pcc_{comp}{suf}"].dropna()
        extra = (f"{d[f'pcc_{comp}_10nt'].mean():>10.3f}{d[f'pcc_{comp}_10nt'].median():>9.3f}"
                 f"{d[f'pcc_{comp}_rep12'].mean():>8.3f}{d[f'pcc_{comp}_rep12_10nt'].mean():>12.3f}") if suf == "" else ""
        log(f"  {comp:<10}{cnt:<8}{len(v):>8}{v.mean():>8.3f}{v.median():>8.3f}{extra}")
dA = G[G.xl_all >= a.min_xl]
frac = {c: (dA[c].dropna() > 0.5).mean() * 100 for c in ("pcc_all", "pcc_all_10nt", "pcc_all_rep12", "pcc_all_rep12_10nt")}
log(f"  genes with per-sequence PCC > 0.5 (all positions, n={len(dA)}): model 1 nt {frac['pcc_all']:.1f}%, 10 nt {frac['pcc_all_10nt']:.1f}%;"
    f" rep1 vs rep2 1 nt {frac['pcc_all_rep12']:.1f}%, 10 nt {frac['pcc_all_rep12_10nt']:.1f}%")
ok = G[(G.xl_exon >= a.min_xl) & (G.xl_intron >= a.min_xl)]
log(f"  exon PCC vs intron PCC across genes (both >= {a.min_xl} counts, n={len(ok)}):"
    f" Spearman {spearmanr(ok.pcc_exon, ok.pcc_intron, nan_policy='omit').statistic:.3f};"
    f" exon > intron in {(ok.pcc_exon > ok.pcc_intron).mean() * 100:.1f}% of genes")

# =============================== figures 1-6: one panel per file ===============================
sub = f"{name}, test fold {fold}, {len(G)} test genes; observed = rep1 + rep2 merged"
sub_seq = sub + "\nper-sequence PCC = Pearson r along the whole gene (not the RBPNet 300-nt window PCC)"


def save(fig, axx, title, subtitle, suffix):
    axx.set_title(title, fontsize=10.5)
    fig.text(0.5, 0.995, subtitle, ha="center", va="top", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=[0, 0, 1, 0.95 if "\n" in subtitle else 0.965])
    fig.savefig(f"{out_base}_{suffix}.png", dpi=150); plt.close(fig)


# 1, 2: total binding per exon / intron
for num, lab, d, col in ((1, "exon", S[S.is_exon], ORANGE), (2, "intron", S[~S.is_exon], AQUA)):
    fig, axx = plt.subplots(figsize=(6.6, 6.2))
    x, y = np.log10(1 + d.pred_model.to_numpy()), np.log10(1 + d.obs.to_numpy())
    axx.scatter(x, y, s=5, alpha=0.25, c=col, edgecolors="none", rasterized=True)
    hi = max(x.max(), y.max()) + 0.1
    axx.plot([0, hi], [0, hi], ls="--", c=INK2, lw=0.8)
    t = tot[lab]
    axx.set(xlabel=f"predicted total per {lab} = gene total x model share  (log10 1+count)",
            ylabel="observed total (log10 1+count)", xlim=(0, hi), ylim=(0, hi))
    axx.text(0.03, 0.97,
             f"PCC, log1p counts (gene total shared by both axes):\n   model {t['pcc']:.3f}, length-only {t['pcc_len']:.3f}  (+{t['pcc'] - t['pcc_len']:.3f})\n"
             f"PCC, shares (gene total not used, n={t['n_sh']:,}):\n   model {t['pcc_sh']:.3f}, length-only {t['pcc_sh_len']:.3f}  (+{t['pcc_sh'] - t['pcc_sh_len']:.3f})\n"
             f"Spearman model {t['sp']:.3f}, length-only {t['sp_len']:.3f}",
             transform=axx.transAxes, va="top", fontsize=8.5, color=INK)
    save(fig, axx, f"total binding per {lab}: n={t['n']:,} {lab}s in {t['genes']} genes", sub, f"{num}_total_binding_{lab}")

# 3: total binding, one PCC per gene
fig, axx = plt.subplots(figsize=(6.6, 5.4))
bins = np.linspace(-0.6, 1, 33)
v1, v0 = G.pcc_segtot_model.dropna(), G.pcc_segtot_len.dropna()
axx.hist(v1, bins, color=BLUE, alpha=0.75, label=f"model  (median {v1.median():.2f})")
axx.hist(v0, bins, histtype="step", color=INK2, lw=1.4, ls="--", label=f"length-only  (median {v0.median():.2f})")
axx.set(xlabel="per-gene PCC of segment totals (log1p, across the gene's exons + introns)", ylabel="genes")
axx.legend(frameon=False, fontsize=9, loc="upper left")
axx.text(0.03, 0.80, f"model > length-only\nin {better:.0f}% of genes", transform=axx.transAxes, va="top", fontsize=9, color=INK)
save(fig, axx, f"total binding, one PCC per gene (n={len(v1)} genes with >= 3 segments)", sub, "3_total_binding_per_gene")

# 4: per-sequence PCC histogram
fig, axx = plt.subplots(figsize=(6.6, 5.4))
bins = np.linspace(-0.3, 1, 27)
for comp in ("all", "exon", "intron"):
    v = G.loc[G[f"xl_{comp}"] >= a.min_xl, f"pcc_{comp}"].dropna()
    axx.hist(v, bins, histtype="step", color=COL[comp], lw=1.8, label=f"{comp} positions  (median {v.median():.2f}, n={len(v)})")
vr = dA.pcc_all_rep12.dropna()
axx.hist(vr, bins, histtype="step", color=INK2, lw=1.2, ls="--", label=f"rep1 vs rep2, all positions  (median {vr.median():.2f})")
axx.axvline(0.5, c=INK2, lw=0.9, ls=":")
axx.text(0.63, 0.72, f"genes with PCC > 0.5:\nmodel {frac['pcc_all']:.0f}% (1 nt), {frac['pcc_all_10nt']:.0f}% (10 nt)\n"
         f"rep1 vs rep2 {frac['pcc_all_rep12']:.0f}% (1 nt), {frac['pcc_all_rep12_10nt']:.0f}% (10 nt)",
         transform=axx.transAxes, va="top", fontsize=8, color=INK)
axx.set(xlabel="per-sequence PCC (whole gene, 1 nt, model vs merged counts)", ylabel="genes")
axx.legend(frameon=False, fontsize=8)
save(fig, axx, "per-sequence PCC (whole gene, 1 nt): one value per test gene", sub_seq, "4_per_sequence_pcc_hist")

# 5: exon PCC vs intron PCC
fig, axx = plt.subplots(figsize=(6.2, 6.2))
axx.scatter(ok.pcc_exon, ok.pcc_intron, s=9, alpha=0.45, c=BLUE, edgecolors="none")
axx.plot([-0.3, 1], [-0.3, 1], ls="--", c=INK2, lw=0.8)
axx.axhline(0, c=GRID, lw=0.8); axx.axvline(0, c=GRID, lw=0.8)
axx.set(xlabel="exon PCC (exon positions only, 1 nt)", ylabel="intron PCC (intron positions only, 1 nt)", xlim=(-0.3, 1), ylim=(-0.3, 1))
axx.text(0.03, 0.97, f"Spearman {spearmanr(ok.pcc_exon, ok.pcc_intron, nan_policy='omit').statistic:.2f}\n"
         f"median exon {ok.pcc_exon.median():.2f}, intron {ok.pcc_intron.median():.2f}",
         transform=axx.transAxes, va="top", fontsize=9, color=INK)
save(fig, axx, f"exon PCC vs intron PCC per gene (n={len(ok)}, both >= {a.min_xl} counts)", sub_seq, "5_exon_vs_intron_pcc")

# 6: boxplots, model vs replicate concordance at 1 nt and 10 nt
fig, axx = plt.subplots(figsize=(8.5, 5.6))
data, pos, labels, face, edge = [], [], [], [], []
for gi, comp in enumerate(("all", "exon", "intron")):
    d = G[G[f"xl_{comp}"] >= a.min_xl]
    for bi, (suf, tag, filled) in enumerate((("", "1 nt\nmodel", True), ("_rep12", "1 nt\nrep1 vs rep2", False),
                                             ("_10nt", "10 nt\nmodel", True), ("_rep12_10nt", "10 nt\nrep1 vs rep2", False))):
        data.append(d[f"pcc_{comp}{suf}"].dropna().to_numpy()); pos.append(gi * 5 + bi); labels.append(tag)
        face.append(COL[comp] if filled else "white"); edge.append(COL[comp])
    axx.text(gi * 5 + 1.5, 1.09, f"{comp} positions (n={len(d)})", ha="center", va="top", fontsize=9.5, color=COL[comp], fontweight="bold")
bp = axx.boxplot(data, positions=pos, widths=0.7, showfliers=False, patch_artist=True,
                 medianprops=dict(color=INK, lw=1.4), whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
for patch, f, e in zip(bp["boxes"], face, edge):
    patch.set(facecolor=f, edgecolor=e, alpha=0.85, lw=1.3)
for x0, dd in zip(pos, data):
    axx.text(x0, -0.23, f"{np.median(dd):.2f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
axx.set_xticks(pos); axx.set_xticklabels(labels, fontsize=7.5)
axx.axhline(0, c=GRID, lw=0.8); axx.set_ylim(-0.25, 1.1); axx.set_yticks(np.arange(-0.2, 1.01, 0.2))
axx.set(ylabel="per-sequence PCC (whole gene)")
save(fig, axx, "per-sequence PCC: model (filled) vs rep1-vs-rep2 (open); numbers = medians", sub_seq, "6_per_sequence_pcc_boxplot")

# =============================== figure B: example tracks ===============================
cand = G[G.gene.isin(TR.keys()) & G.pcc_all.notna()].sort_values("pcc_all")   # 3-40 kb, >= 300 crosslinks, exon and intron each >= min_xl
picks = []
if len(cand):
    for qv, tag in ((0.9, "high (90th pct)"), (0.5, "median"), (0.1, "low (10th pct)")):
        target = cand.pcc_all.quantile(qv)
        j = (cand.pcc_all - target).abs().idxmin()
        if j not in [p[0] for p in picks]:
            picks.append((j, tag))
fig, ax = plt.subplots(len(picks), 1, figsize=(16, 3.3 * len(picks)), squeeze=False)
for axx, (j, tag) in zip(ax[:, 0], picks):
    g = cand.loc[j]; t = TR[g.gene]
    xs = 0.5 * (t["edges"][1:] + t["edges"][:-1]); wd = np.diff(t["edges"])
    sc = t["obs"].sum() / max(t["pred"].sum(), 1e-12)
    ymax = max(t["obs"].max(), (t["pred"] * sc).max())
    for (s, e) in t["exons"]:
        axx.axvspan(s, e, color=ORANGE, alpha=0.13, lw=0)
        axx.add_patch(plt.Rectangle((s, -0.16 * ymax), e - s, 0.09 * ymax, color=INK2, lw=0))
    axx.plot([0, t["L"]], [-0.115 * ymax] * 2, c=INK2, lw=0.8, zorder=0)
    axx.bar(xs, t["obs"], width=wd, color=OBS, label="observed crosslinks (rep1 + rep2)")
    axx.plot(xs, t["pred"] * sc, c=BLUE, lw=1.3, label="model lambda, scaled to the same total")
    axx.plot([], [], color=ORANGE, alpha=0.3, lw=8, label="exon (shaded; black boxes = gene model)")
    axx.set(xlim=(0, t["L"]), ylim=(-0.18 * ymax, 1.05 * ymax), xlabel="position in gene (5' -> 3', nt)",
            ylabel=f"counts per {a.track_bin} nt",
            title=f"{tag}: {g.gene}  L={g.L:,} nt, {g.xl_merged:.0f} crosslinks  |  PCC (whole gene, 1 nt): all {g.pcc_all:.2f} "
                  f"(10 nt {g.pcc_all_10nt:.2f}), exon {g.pcc_exon:.2f}, intron {g.pcc_intron:.2f};  rep1 vs rep2 {g.pcc_all_rep12:.2f}")
    axx.legend(frameon=False, fontsize=8, loc="upper right")
fig.suptitle(f"example genes: 90th / 50th / 10th percentile of whole-gene PCC among {len(cand)} test genes with 3-40 kb, "
             f">= 300 crosslinks and >= {a.min_xl} in both exons and introns ({a.track_bin}-nt bins)", fontsize=11, color=INK)
fig.tight_layout(rect=[0, 0, 1, 0.97]); fig.savefig(out_base + "_examples.png", dpi=130); plt.close(fig)
log(f"\n-> {out_base}.txt / _genes.csv / _segments.csv / _1..6_*.png / _examples.png")
