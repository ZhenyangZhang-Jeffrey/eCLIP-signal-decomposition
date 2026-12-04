#!/usr/bin/env python
# 峰 -> 归因 -> motif -> 和 CisBP-RNA 比较:模型在结合峰附近看的是哪些碱基,这些碱基拼出来的 motif 是不是已知的结合序列。
#   1 峰     测试基因上两个重复都找得到的峰,内含子和外显子上都取:10 nt 一格(看格子中心算内含子还是外显子),
#            每个重复都 >= 8 个交联且 >= 背景密度的 10 倍;峰顶 = 格里同类位置中交联最多的那个。
#            背景:内含子格 = 整个基因的平均密度;外显子格 = 这个基因外显子上的平均密度
#            (外显子上有成熟 mRNA 的信号,本来就比全基因平均高得多,拿全基因平均当背景的话几乎整个外显子都会被叫成峰)
#   2 归因   被解释的量 = 集成模型预测的"峰顶 ±10 nt 信号总量"的对数(只算和峰同类的位置;外显子位置 = 前体 + 成熟)。
#            只对序列求归因(基因组上的峰顶 ±50 nt),RNA-seq 轨道保持真实值。
#            外显子里的一个碱基同时在前体和成熟两条序列里,换它的时候两条一起换;内含子里的碱基只在前体序列里。
#            导师的模型里两支还各自除以整条基因的总和(softmax);归因时这个总和当常数,只解释峰附近的得分,
#            所以和"换掉碱基后整条基因重算"相比会差一点(占了基因信号很大一块的峰差得最多,实测到 0.03);我的模型两者完全相等。
#            TISM(求一次梯度,近似"把一个碱基换成另外三种,预测变多少")是主方法;ISM(真的逐个换)在同一批峰上做一遍,核对两者是否一致
#   3 seqlet 实验室 DRG 的默认:归因除以全局标准差,连续 >= 4 个 |z| > 1.96 的碱基(中间最多隔 1 个)算一个 seqlet
#   4 聚类   DRG 默认:两两对齐后相关性的 p 值当距离,complete linkage,阈值 0.05;每一类合成一个 motif。RNA 是单链,全程不取反向互补
#   5 比较   motif 先变成概率矩阵(DRG 的 exp、去掉两端弱的位置、逐位置归一),再和 CisBP-RNA 的人类 motif 逐个比,两种算法各算一遍:
#            DRG 的 tomtom 式比较(对齐后相关性的 p 值)和 memelite 的 tomtom;每个 motif 内做 BH 校正,q <= 0.1 算显著。
#            DRG 的 p 值很宽松(随便一段 4-6 nt 的序列,数据库里也有几十到上百个"显著"),所以"匹配"= 两种算法都显著,按 DRG 的 p 值排名取第一个
# 输出 / output: results/<蛋白>/<细胞系>/<模型>/motifs/(带 --limit N 时写到 motifs/limitN/,不和完整结果混)
#   peaks.tsv         每个峰一行:pos(在基因里的位置,5' 端起)、genome_pos(基因组坐标)都从 0 数;region = intron / exon;
#                     d_junc = 峰顶到最近接缝的距离;rep1 / rep2 = 这一格里两个重复的交联数;crosslinks = 峰顶 ±10 nt 的交联数;
#                     seq = 峰顶 ±50 nt 的序列;最后几列:seqlet 个数、有没有同家族蛋白的 seqlet、被解释的量、
#                     pre_share(模型认为这个峰的信号里前体占多少;内含子峰 = 1)
#   attributions.npz  DRG 的格式,两条轨道 tism、ism;seqlets.npz / .txt、clusters.txt / .meme = DRG 脚本的输出;clusters_pfm.meme = 概率矩阵
#   matches.tsv       每类一行:seqlets(其中 exon_seqlets 个来自外显子峰)、peaks(出现在几个峰里)、effect(> 0 = 这些碱基让预测信号变高)、
#                     consensus、match(匹配到的蛋白)、
#                     (这个蛋白自己在显著匹配里就写它自己,否则写最像的那个;best 一栏总是最像的那个)、
#                     evidence(direct = 这个蛋白自己的实验;inferred = 从相似蛋白推来或 JPLE 重建)、两种算法的 q、family(匹配里有没有同家族的蛋白)
#   summary.json(by_region = 内含子峰、外显子峰分开数)  motifs.png(最大的几类;线以上的字母让预测信号变高)
# Peaks -> attributions -> motifs -> comparison with CisBP-RNA. (1) reproducible peaks on test genes, in introns and in exons (a 10-nt
# bin counts as exonic when its centre is; background density = the whole gene for intron bins, the gene's exons for exon bins);
# (2) TISM of the log of the ensemble's predicted signal summed over the summit +-10 nt (positions of the peak's own kind; pre + mature
# at exon positions), sequence only, genomic window +-50 nt, a base inside an exon is changed in the pre-mRNA and the spliced sequence
# together, exact ISM on the same peaks as a check (the direct model's gene-wide softmax sums are held fixed, so its attributions
# explain the local score and differ slightly from a whole-gene recomputation; for my model the two are identical);
# (3) seqlets and (4) clusters with the lab's DRG scripts at their defaults, no reverse complement; (5) cluster motifs as probability
# matrices against the human CisBP-RNA motifs, by DRG's tomtom-like comparison and by memelite's tomtom (q <= 0.1 each). DRG's p-values
# are very permissive (a random 4-6-mer gets dozens to hundreds of "significant" motifs), so a "match" has to be significant in both;
# the first one in DRG's ranking is reported.
# 用法 / usage: python scripts/motifs.py --rbp RBFOX2 --cell HepG2 --model mine [--device cuda] [--limit N] [--overwrite]
import argparse, json, math, os, re, subprocess, sys, time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import data as D
import drg_tools
from model import NEG_INF as NEG
from drg_tools.io_utils import readin_motif_files, write_meme_file

DRG = os.path.join(os.path.dirname(os.path.dirname(drg_tools.__file__)), "scripts")   # 实验室 DRG 仓库的脚本 / the lab's DRG scripts
BIN, MIN_CALL, FOLD, MIN_REP = 10, 8, 10.0, 30    # 峰:格宽、每个重复最少交联数、高出背景密度的倍数、基因在每个重复里最少交联数 / peak definition
W, HALF = 10, 50                                  # 被解释的窗口 = 峰顶 ±W,归因窗口 = 峰顶 ±HALF / explained window, attribution window
SEQLET = (1.96, 1, 4, "global")                   # DRG 默认:z 阈值、最大间隔、最少碱基数、归一化 / z cut, max gap, min size, normalisation
CLUSTER = ("complete", 0.05, "correlation_pvalue")   # DRG 默认:linkage、距离阈值、距离 / linkage, distance threshold, metric
Q_CUT, N_LOGO = 0.1, 8                            # 显著的 q 值阈值;图里画几个 motif / significance threshold; motifs drawn in the figure
# 关掉 TF32:ISM 比的是很小的预测差 / TF32 off: ISM compares small differences between predictions
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False


# ---------- 1 峰 / peaks ----------
def binned(x):                                    # 每 BIN 个位置求和 / sums over bins of BIN positions
    n = -(-len(x) // BIN)
    return np.pad(np.asarray(x, np.float64), (0, n * BIN - len(x))).reshape(n, BIN).sum(1)


def call_peaks(rbp, cell):
    T = D.gene_table(rbp, cell)
    T = T[(T.split == "test") & T.modelled].reset_index(drop=True)
    i1, i2, ds, rows = D.xl_index(rbp, cell, "rep1"), D.xl_index(rbp, cell, "rep2"), D.GeneSet(T), []
    for k, r in enumerate(T.itertuples()):
        it = ds[k]
        v, ex = it["valid"], it["is_exon"]
        c1, c2 = (np.where(v, D.counts_in_gene(i, str(r.chrom), str(r.strand), int(r.start), int(r.end)), 0.0) for i in (i1, i2))
        if min(c1.sum(), c2.sum()) < MIN_REP:
            continue
        X1, X2, n, ve = binned(c1), binned(c2), binned(v), v & ex             # n = 每格里可用的位置数 / usable positions per bin
        exb = ex[np.minimum(np.arange(len(n)) * BIN + BIN // 2, it["L"] - 1)]     # 一格算外显子还是内含子:看格子中心 / a bin is exonic when its centre is
        # 背景:内含子格 = 整个基因的平均密度,外显子格 = 这个基因外显子上的平均密度 / background: whole gene for intron bins, the gene's exons for exon bins
        called = lambda X, c: (X >= MIN_CALL) & (X >= np.where(exb, FOLD * c[ve].sum() * n / max(ve.sum(), 1), FOLD * X.sum() * (n / v.sum())))
        for b in np.flatnonzero(called(X1, c1) & called(X2, c2)):         # 两个重复都叫出来 = 可重复 / called in both replicates
            s = slice(b * BIN, (b + 1) * BIN)
            p = s.start + int(np.argmax(np.where(ex[s] == exb[b], (c1 + c2)[s], -1.0)))   # 峰顶:格里同类位置中交联最多的 / summit among the positions of the bin's kind
            if not v[p] or not HALF <= p < it["L"] - HALF:                # 不要:峰顶不可用、归因窗口伸出基因 / skipped: unusable summit, attribution window leaving the gene
                continue
            rows.append(dict(peak=f"{r.gene_id}:{p}", gene_id=r.gene_id, chrom=r.chrom, strand=r.strand, pos=p,
                             genome_pos=int(r.start + p if r.strand == "+" else r.end - 1 - p), region="exon" if exb[b] else "intron",
                             d_junc=int(it["d_junc"][p]), rep1=int(X1[b]), rep2=int(X2[b]),
                             crosslinks=int((c1 + c2)[p - W:p + W + 1].sum()), seq="".join("ACGTN"[i] for i in it["seq_pre"][p - HALF:p + HALF + 1])))
    return pd.DataFrame(rows)


# ---------- 2 归因 / attributions ----------
class Target(torch.nn.Module):
    """输入基因上一段 one-hot 序列 (B, 4, 长度),输出 (B, 1):集成预测的峰顶 ±W nt 信号总量的对数。每个成员在每个位置上 =
    增益 x 主干输出 + 常数(丰度权重、水平校正,不依赖序列),成员之间对信号取平均。外显子峰还要加上成熟那一支:拼接后的序列里,
    落在这一段里的碱基取自输入 x(所以换一个外显子碱基,两条序列一起变),其余用原序列。
    Log of the ensemble's predicted signal summed over the summit +-W nt. Exon peaks add the mature branch, whose spliced sequence
    takes the bases that lie inside the crop from the input x, so a changed exon base changes both sequences."""

    def __init__(self, models, gain, pre, mat=None):
        super().__init__()                        # pre = (轨道, 常数, 被解释位置的下标);mat = (原序列, 取数下标, 轨道, 常数, 下标) / (track, const, at); (reference, source index, track, const, at)
        self.models, self.gain, self.pre, self.mat = torch.nn.ModuleList(models), gain, pre, mat

    def branch(self, x, track, const, at):        # RNA-seq 轨道保持真实值 / the RNA-seq track stays at its real values
        z = torch.cat([x, track.expand(x.shape[0], -1, -1)], 1)
        return torch.stack([g * m.trunk(z)[:, at] + c for m, g, c in zip(self.models, self.gain, const)])

    def forward(self, x):
        ll = self.branch(x, *self.pre)
        if self.mat is not None:
            ref, src = self.mat[:2]
            ll = torch.logaddexp(ll, self.branch(torch.cat([x, ref.expand(x.shape[0], -1, -1)], 2)[:, :, src], *self.mat[2:]))
        return torch.logsumexp(torch.logsumexp(ll, 0) - math.log(len(ll)), 1, keepdim=True)


def attribute(P, rbp, cell, name, device):
    from tism.torch_grad import takegrad
    from tism.utils import ism
    models = D.load_models(rbp, cell, name, device)
    for m in models:
        m.requires_grad_(False)
    G = D.gene_table(rbp, cell)
    G = G[G.gene_id.isin(P.gene_id)].reset_index(drop=True)
    R, n, rows = models[0].receptive_radius, len(P), P.groupby("gene_id").indices
    att, seq = np.zeros((n, 2, 4, 2 * HALF + 1), np.float32), np.zeros((n, 2 * HALF + 1, 4), np.float32)
    y, err, share, sec, done = np.zeros(n), np.zeros(n), np.ones(n), dict(tism=0.0, ism=0.0), 0
    for b in D.loader(G, R):
        b = D.to(b, device)
        with torch.no_grad():
            outs = [m(b) for m in models]
        cov0 = torch.cat([b["cov"], b["cov"].new_zeros(len(outs[0]["q"]), 1)], 1)   # 末尾多一格 0,给拼接序列的补齐位置用 / one zero slot for the padding of the spliced sequence
        for j, g in enumerate(b["genes"]):
            L, Tm = b["L"][j], int(b["mat_valid"][j].sum())
            ll, q = (torch.stack([o[key][j, :L] for o in outs]).double() for key in ("log_lam", "q"))
            lp, lm = torch.where(q > 0, ll + torch.log(q), NEG), torch.where(q < 1, ll + torch.log1p(-q), NEG)   # 两支各自的 log 信号 / log signal of each branch
            # 每个成员在每个位置上"一支的 log 信号 − 增益后的主干输出":不依赖序列的常数 / per member and branch, log signal minus scaled trunk output: sequence-independent
            c_pre, c_mat = ((t - torch.stack([o[key][j, :L] for o in outs])).float() for t, key in ((lp, "logf_pre"), (lm, "logf_mat")))
            full = torch.logsumexp(ll, 0) - math.log(len(outs))
            inv = torch.full((L,), -1, device=ll.device)                  # 基因里的位置 -> 拼接后序列里的位置 / gene position -> position in the spliced sequence
            inv[b["mat_index"][j, :Tm]] = torch.arange(Tm, device=ll.device)
            for k in rows[g]:
                p, exon = int(P.pos.iloc[k]), P.region.iloc[k] == "exon"
                use = b["valid"][j, :L] & (b["is_exon"][j, :L] == exon)   # 被解释的量只算和峰同类的可用位置 / only usable positions of the peak's own kind are explained
                # 窗口两侧各加 R:模型在窗口里的输出只依赖这一段。5' 端到基因起点为止(模型在那里就是边界),3' 端以外是 batch 里补的 0
                # the window +-R is all the model sees; cut at the gene start (the model's own edge), zeros of the batch beyond the 3' end
                lo, hi = max(p - W - R, 0), p + W + R + 1
                at = torch.arange(p - W, p + W + 1, device=use.device)[use[p - W:p + W + 1]]
                x, mid = b["x_pre"][j:j + 1, :, lo:hi].cpu(), slice(p - HALF - lo, p + HALF + 1 - lo)
                gain, mat = [float(torch.exp(m.exon_log_gain)) if exon else 1.0 for m in models], None   # 外显子位置两支都乘外显子增益 / exon gain on both branches at exon positions
                if exon:                                                  # 成熟那一支:拼接后序列里同样取 ±R 的一段 / the mature branch: the same +-R crop of the spliced sequence
                    am = inv[at]
                    ms = slice(max(int(am.min()) - R, 0), int(am.max()) + R + 1)
                    ref, gi = b["x_mat"][j:j + 1, :, ms], torch.where(b["mat_valid"][j, ms], b["mat_index"][j, ms], -1)   # gi = 每个位置在基因里的位置 / gene position of every base
                    # 这个碱基落在基因那一段里就从 x 取,否则用原序列 / a base inside the gene crop is read from x, any other from the reference
                    src = torch.where((gi >= lo) & (gi < lo + x.shape[2]), gi - lo, x.shape[2] + torch.arange(len(gi), device=gi.device))
                    assert (am >= 0).all() and torch.equal(torch.cat([x.to(device), ref], 2)[:, :, src], ref), (g, p)
                    mat = (ref, src, cov0[j, gi][None, None], c_mat[:, at], am - ms.start)
                f = Target(models, gain, (b["cov"][j:j + 1, None, lo:hi], c_pre[:, at], at - lo), mat).eval()
                with torch.no_grad():                                     # 自检:截一段算出来的 = 整条基因算出来的 / check: the crop reproduces the full gene
                    y[k] = float(f(x.to(device)))
                    err[k] = abs(y[k] - float(torch.logsumexp(full[at], 0)))
                    share[k] = float(torch.exp(torch.logsumexp(lp[:, at].flatten(), 0) - torch.logsumexp(ll[:, at].flatten(), 0)))
                assert err[k] < 1e-3, (g, p, y[k], err[k])
                t0 = time.time()
                t = takegrad(x, f, tracks=0, output="tism", device=device)[0, 0][:, mid]
                sec["tism"] += time.time() - t0
                t0 = time.time()
                with torch.no_grad():
                    i = ism(x, f, tracks=0, device=device, start=mid.start, end=mid.stop, batch_size=512)[0, 0][:, mid]
                sec["ism"] += time.time() - t0
                # 每个位置减去四种碱基的平均 = DRG 用的"假设归因"/ centred over the four bases = the hypothetical attributions DRG works with
                att[k], seq[k] = np.stack([t - t.mean(0), i - i.mean(0)]), x[0, :, mid].T.numpy()
                done += 1
                if done % 100 == 0:
                    print(f"  {done:,}/{n:,} peaks  TISM {sec['tism']:.0f} s  ISM {sec['ism']:.0f} s", flush=True)
    assert np.isfinite(att).all()
    return att, seq, y, err, share, sec, len(models)


# ---------- 3-5 DRG 的脚本、概率矩阵、数据库 / the DRG scripts, probability matrices, the database ----------
def drg(script, *args):
    subprocess.run([sys.executable, f"{DRG}/{script}", *map(str, args)], check=True)


# motif(z 值)-> 概率矩阵,即 DRG 的 parse_motifs_tomeme.py --transform exp,strip=0.1,norm:取 exp、去掉两端不到最强位置 10% 的位置、逐位置归一。
# DRG 的脚本遇到裁完不足 3 个位置的 motif 会直接退出(一个碱基特别强的 seqlet 就会这样),所以这三步写在这里,这种 motif 不裁。
# z-scored motif -> probability matrix, as DRG's exp,strip=0.1,norm. The DRG script exits at the first motif that keeps fewer than 3
# positions (one very strong base is enough), so the three steps are repeated here and such a motif is left untrimmed.
def to_pfm(m):
    e = np.exp(np.asarray(m, np.float64))
    k = np.flatnonzero(e.sum(1) >= 0.1 * e.sum(1).max())
    e = e[k[0]:k[-1] + 1] if k[-1] - k[0] >= 2 else e
    return e / e.sum(1, keepdims=True)


def load_cisbp():                                 # CisBP-RNA 的人类 motif:矩阵 + 每个(motif, 蛋白)一行 / human motifs: matrices + one row per (motif, protein)
    T = pd.read_csv(f"{C.CISBP}/RBP_Information_all_motifs.txt", sep="\t")
    path = lambda m: f"{C.CISBP}/pwms_all_motifs/{m}.txt"
    ids = [m for m in T.Motif_ID.unique() if os.path.exists(path(m)) and os.path.getsize(path(m)) > 0]
    T = T[T.Motif_ID.isin(ids)]
    # direct = 这个蛋白自己的实验测出来的;inferred = 从相似蛋白的实验推过来的,或 JPLE 重建的
    # direct = measured on this protein; inferred = taken from a related protein, or reconstructed by JPLE
    DB = pd.DataFrame(dict(col=T.Motif_ID.map({m: i for i, m in enumerate(ids)}).to_numpy(), motif=T.Motif_ID.to_numpy(), protein=T.RBP_Name.to_numpy(),
                           evidence=np.where((T.RBP_Status == "D") & (T.Motif_Type != "JPLE"), "direct", "inferred"), type=T.Motif_Type.to_numpy()))
    return [np.loadtxt(path(m), skiprows=1, usecols=(1, 2, 3, 4), ndmin=2) for m in ids], DB


# 每个 motif 对数据库里每个 motif 的 p 值和 q 值(每个 motif 内做 BH 校正):先 DRG 的方法,再 memelite 的 tomtom;都不取反向互补
# p and q (BH within each motif) of every motif against every database motif: DRG's method, then memelite's tomtom; no reverse complement
def compare(Q, mats):
    # DRG 的 run_tomtomlike_motifcomparison.py 调用的就是这个函数(那个脚本还用旧名 compare_ppms,现在的 drg_tools 里已经改名,脚本本身跑不起来)
    # the function behind DRG's run_tomtomlike_motifcomparison.py (the script still imports its old name compare_ppms and no longer runs)
    from drg_tools.motif_analysis import _align_compute_similarity_motifs as compare_ppms
    from joblib import Parallel, delayed
    from memelite import tomtom
    from statsmodels.stats.multitest import multipletests
    bh = lambda P: np.array([multipletests(p, alpha=Q_CUT, method="fdr_bh")[1] for p in P])
    parts = [i for i in np.array_split(np.arange(len(Q)), 4) if len(i)]
    res = Parallel(n_jobs=4)(delayed(compare_ppms)([Q[i] for i in part], mats, one_half=False, fill_logp_self=1000, min_sim=4, infocont=False,
                                                   reverse_complement=[np.zeros(len(part), int), np.zeros(len(mats), int)]) for part in parts)
    p_drg = 10.0 ** -np.concatenate([r[1] for r in res]).astype(np.float64)
    p_tom = tomtom([np.ascontiguousarray(q.T) for q in Q], [np.ascontiguousarray(m.T) for m in mats], reverse_complement=False, n_jobs=4)[0]
    return p_drg, bh(p_drg), p_tom, bh(p_tom)


# ---------- 图 / figure ----------
def figure(path, motifs, labels):                 # 最大的几类 motif 的字母图,唯一的文字是匹配到的蛋白 / logos of the largest clusters, labelled with the match only
    import matplotlib
    matplotlib.use("Agg")
    import logomaker
    import matplotlib.pyplot as plt
    width = max(len(m) for m in motifs)
    lo, hi = min(np.minimum(m, 0).sum(1).min() for m in motifs), max(np.maximum(m, 0).sum(1).max() for m in motifs)
    fig, axes = plt.subplots(len(motifs), 1, figsize=(1.6 + 0.34 * width, 0.95 * len(motifs)), squeeze=False)
    for ax, m, lab in zip(axes[:, 0], motifs, labels):                    # 线以上的字母 = 这个碱基让预测信号变高 / letters above the line raise the predicted signal
        logomaker.Logo(pd.DataFrame(m, columns=list("ACGU")), ax=ax, show_spines=False, flip_below=False,
                       color_scheme=dict(A="#008a17", C="#257de0", G="#f2a600", U="#ec4647"))
        ax.axhline(0, color="#c2c2c2", lw=0.8, zorder=0)
        ax.set_xlim(-0.6, width - 0.4); ax.set_ylim(1.05 * lo, 1.05 * hi)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=11, color="#191919")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rbp", required=True); ap.add_argument("--cell", required=True)
    ap.add_argument("--model", required=True, choices=C.MODELS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="只取前 N 个峰(快速测试)/ first N peaks only (quick test)")
    ap.add_argument("--overwrite", action="store_true", help="已经做过的步骤也重做 / redo steps that are already done")
    a = ap.parse_args()
    out = C.mk(f"{C.result_dir(a.rbp, a.cell, a.model)}/motifs" + (f"/limit{a.limit}" if a.limit else ""))
    f = lambda name: f"{out}/{name}"
    # 旧版的结果(只有内含子峰,peaks.tsv 里没有 region 一栏)全部重做 / results of the intron-only version (no region column) are redone
    stale = os.path.exists(f("peaks.tsv")) and "region" not in pd.read_csv(f("peaks.tsv"), sep="\t", nrows=0).columns
    redo, t0 = a.overwrite or stale, time.time()

    # 一步要不要做:它的输出不全、给了 --overwrite、或者前面有一步重做了 / a step runs if its output is missing, with --overwrite, or after an earlier step ran
    def todo(*names):
        nonlocal redo, t0
        redo, t0 = redo or not all(os.path.exists(f(n)) for n in names), time.time()
        return redo

    def done(step, note):
        print(f"[{step}] {note}  ({time.time() - t0:.0f} s)", flush=True)

    if todo("peaks.tsv"):
        P = call_peaks(a.rbp, a.cell)
        P.head(a.limit or None).to_csv(f("peaks.tsv"), sep="\t", index=False)
        done("peaks", f"{len(P):,} reproducible peaks ({(P.region == 'intron').sum():,} in introns, {(P.region == 'exon').sum():,} in exons) "
                      f"in {P.gene_id.nunique():,} test genes" + (f"; --limit keeps the first {a.limit}" if a.limit else ""))
    P = pd.read_csv(f("peaks.tsv"), sep="\t")[["peak", "gene_id", "chrom", "strand", "pos", "genome_pos", "region", "d_junc", "rep1", "rep2", "crosslinks", "seq"]]

    if todo("attributions.npz"):
        att, seq, y, err, share, s2, n_seeds = attribute(P, a.rbp, a.cell, a.model, a.device)
        # DRG 的格式:names、values (峰, 轨道, 4, 长度)、experiments;序列(seqfeatures、genenames)也放在同一个文件里,DRG 脚本的两个输入都用它
        # the DRG format; the same file also carries the sequences, so it serves as both inputs of the DRG scripts
        np.savez_compressed(f("attributions.npz"), names=P.peak.to_numpy(str), values=att, experiments=np.array(["tism", "ism"]), seqfeatures=seq,
                            genenames=P.peak.to_numpy(str), target=y, pre_share=share, crop_error=err, seeds=n_seeds)
        done("attributions", f"{len(P):,} peaks, {n_seeds} seeds; TISM {s2['tism']:.0f} s, ISM {s2['ism']:.0f} s; largest crop error {err.max():.1e}")
    Z = np.load(f("attributions.npz"))
    assert list(Z["names"]) == list(P.peak), "attributions.npz 和 peaks.tsv 对不上:加 --overwrite 重做 / attributions.npz does not match peaks.tsv: rerun with --overwrite"

    if todo("seqlets.npz", "seqlets.txt"):
        drg("sequence_attributions/run_extract_motifs_from_attributionmaps.py", f("attributions.npz"), f("attributions.npz"), *SEQLET, "--select_tracks", "tism")
        for ext in (".npz", ".txt"):
            os.replace(f("attributionstism_{3}motifs{0}_{1}_{2}".format(*SEQLET)) + ext, f("seqlets" + ext))
        done("seqlets", "DRG run_extract_motifs_from_attributionmaps.py")
    if todo("clusters.txt", "clusters.meme"):
        drg("interpret_models/compute_pwm_correlation_cluster_and_combine.py", f("seqlets.npz"), CLUSTER[0], "--distance_threshold", CLUSTER[1],
            "--distance_metric", CLUSTER[2], "--clusternames", "--outname", f("clusters"))
        stem = f("clusters_cld{}{}".format(*CLUSTER[:2]) + "".join(w[:3] for w in CLUSTER[2].split("_")))
        os.replace(stem + ".txt", f("clusters.txt")); os.replace(stem + "pfms.meme", f("clusters.meme"))
        done("clusters", "DRG compute_pwm_correlation_cluster_and_combine.py")
    S = pd.read_csv(f("seqlets.txt"), sep=" ", names=["seqlet", "effect", "extreme", "positions"]).merge(
        pd.read_csv(f("clusters.txt"), sep=" ", names=["seqlet", "cluster"]), on="seqlet")
    S["peak"] = S.seqlet.str.rsplit("_", n=2).str[0]
    S["exon"] = S.peak.map(P.set_index("peak").region).eq("exon")
    Zm, zn, _ = readin_motif_files(f("clusters.meme"))                    # 每一类合成的 motif(z 值)/ the combined motif of every cluster (z-scores)
    assert len(zn) == S.cluster.nunique(), "clusters.meme 里的 motif 数和类数不一致 / motif count in clusters.meme differs from the cluster count"
    if todo("clusters_pfm.meme"):
        write_meme_file([to_pfm(m) for m in Zm], zn, "ACGT", f("clusters_pfm.meme"), round=3)

    fam = re.sub(r"\d+$", "", a.rbp)              # 同家族 = 名字去掉末尾数字后相同(RBFOX2 -> RBFOX1/2/3)/ family = same name without the trailing digits
    if todo("matches.tsv"):
        Q, names, _ = readin_motif_files(f("clusters_pfm.meme"))
        mats, DB = load_cisbp()
        p1, q1, p2, q2 = compare(Q, mats)

        def hits(p, q):                           # 一个 motif 的显著匹配,每个蛋白留最好的一条,按 p 值排 / significant matches of one motif, best row per protein
            h = DB.assign(p=p[DB.col], q=q[DB.col]).sort_values(["p", "evidence"])
            return h[h.q <= Q_CUT].drop_duplicates("protein")
        show = lambda h: "; ".join(f"{r.protein} ({r.evidence}, {r.type}, q={r.q:.1e})" for r in h.head(5).itertuples())
        rows = []
        for k, c in enumerate(names.astype(int)):
            h1, h2 = hits(p1[k], q1[k]), hits(p2[k], q2[k])
            both = h1.merge(h2[["protein", "q"]].rename(columns=dict(q="tomtom_q")), on="protein")   # 两种算法都显著,顺序 = DRG 的排名 / significant in both, in DRG's order
            # 写哪个名字:这个蛋白自己在显著匹配里就写它自己,否则写最像的那个(best 一栏总是最像的那个)
            # the name reported: the protein itself when it is among the significant matches, otherwise the closest one (column best = always the closest)
            own = both[both.protein == a.rbp]
            top = own.iloc[0] if len(own) else both.iloc[0] if len(both) else dict(protein="", evidence="", type="", q=np.nan, tomtom_q=np.nan)
            rows.append(dict(cluster=c, consensus="".join("ACGU"[i] for i in Q[k].argmax(1)), match=top["protein"], evidence=top["evidence"], type=top["type"],
                             q=top["q"], tomtom_q=top["tomtom_q"], best=both.protein.iloc[0] if len(both) else "", family=bool(both.protein.str.startswith(fam).any()),
                             n_drg=len(h1), drg_matches=show(h1), n_tomtom=len(h2), tomtom_matches=show(h2)))
        M = S.groupby("cluster").agg(seqlets=("seqlet", "size"), exon_seqlets=("exon", "sum"), peaks=("peak", "nunique"),
                                     effect=("effect", "mean")).reset_index().merge(pd.DataFrame(rows), on="cluster")
        M.sort_values(["seqlets", "peaks"], ascending=False).to_csv(f("matches.tsv"), sep="\t", index=False, float_format="%.3g")
        done("matches", f"{len(Q):,} cluster motifs against {len(mats):,} CisBP-RNA motifs")
    M = pd.read_csv(f("matches.tsv"), sep="\t").fillna({c: "" for c in ("match", "evidence", "type", "best", "drg_matches", "tomtom_matches")})

    # ---------- 汇总和图 / summary and figure ----------
    S["family"] = S.cluster.isin(M.cluster[M.family])
    per = S.groupby("peak").agg(seqlets=("seqlet", "size"), family_seqlet=("family", "any"),
                                clusters=("cluster", lambda s: ",".join(map(str, sorted(set(s))))))
    P = P.merge(per, left_on="peak", right_index=True, how="left").fillna(dict(seqlets=0, family_seqlet=False, clusters=""))
    P = P.astype(dict(seqlets=int, family_seqlet=bool)).assign(target=Z["target"], pre_share=Z["pre_share"])
    P.to_csv(f("peaks.tsv"), sep="\t", index=False, float_format="%.4g")
    v, lone = Z["values"].astype(np.float64), ~P.family_seqlet            # lone = 没有同家族 seqlet 的峰 / peaks without a seqlet of the family
    r_peak = [np.corrcoef(x[0].ravel(), x[1].ravel())[0, 1] for x in v]
    rest = S[S.peak.isin(P.peak[lone])].groupby("cluster").peak.nunique().sort_values(ascending=False).head(10)
    num = lambda x: None if pd.isna(x) else float(x)
    row = lambda r: dict(cluster=int(r.cluster), seqlets=int(r.seqlets), exon_seqlets=int(r.exon_seqlets), peaks=int(r.peaks), effect=float(r.effect),
                         consensus=r.consensus, match=r.match or "no match", evidence=r.evidence, q=num(r.q), tomtom_q=num(r.tomtom_q), matches_family=bool(r.family))
    part = lambda p: dict(peaks=len(p), genes=int(p.gene_id.nunique()), seqlets=int(p.seqlets.sum()), peaks_with_seqlet=int((p.seqlets > 0).sum()),
                          peaks_without_family_seqlet=int((~p.family_seqlet).sum()), median_pre_share=num(p.pre_share.median()))
    summary = dict(
        rbp=a.rbp, cell=a.cell, model=a.model, seeds=int(Z["seeds"]), limit=a.limit, peaks=len(P), genes=int(P.gene_id.nunique()),
        by_region={k: part(P[P.region == k]) for k in ("intron", "exon")},
        seqlets=len(S), seqlets_raising_signal=int((S.effect > 0).sum()), peaks_with_seqlet=int((P.seqlets > 0).sum()),
        clusters=len(M), clusters_with_2_or_more_seqlets=int((M.seqlets >= 2).sum()),
        tism_vs_ism=dict(pearson_all_positions_and_bases=float(np.corrcoef(v[:, 0].ravel(), v[:, 1].ravel())[0, 1]),
                         pearson_per_peak_median=float(np.median(r_peak)), pearson_per_peak_min=float(np.min(r_peak))),
        largest_crop_error=float(Z["crop_error"].max()), family=fam, top_cluster=row(M.iloc[0]),
        comparison=dict(clusters_with_match=int(M.match.ne("").sum()), clusters_matching_family=int(M.family.sum()),
                        median_proteins_significant_by_drg=float(M.n_drg.median()), median_proteins_significant_by_tomtom=float(M.n_tomtom.median())),
        peaks_without_family_seqlet=dict(peaks=int(lone.sum()), share=float(lone.mean()), without_any_seqlet=int((P.seqlets == 0).sum()),
                                         carry_instead=[dict(row(M[M.cluster == c].iloc[0]), peaks_without_family_seqlet=int(n)) for c, n in rest.items()]),
        database=json.load(open(f"{C.CISBP}/source.json"))["version"])
    json.dump(summary, open(f("summary.json"), "w"), indent=1)
    zi, top = {int(c): i for i, c in enumerate(zn)}, M.head(N_LOGO)
    # DRG 把让信号变低的 seqlet 翻了号,画图时翻回来 / DRG flips the sign of seqlets that lower the signal; flipped back for the figure
    figure(f("motifs.png"), [np.asarray(Zm[zi[c]], float) * np.sign(e) for c, e in zip(top.cluster, top.effect)], [m or "no match" for m in top.match])
    print(json.dumps({k: summary[k] for k in ("peaks", "by_region", "seqlets", "clusters", "tism_vs_ism", "top_cluster", "comparison")}, indent=1))
    print(f"-> {out}/")


if __name__ == "__main__":
    main()
