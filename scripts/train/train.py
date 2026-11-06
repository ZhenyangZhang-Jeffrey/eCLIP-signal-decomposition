from __future__ import annotations

import argparse
import copy
import functools
import glob
import hashlib
import json
import math
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "model"))   # 模型在scripts/model / Model lives in scripts/model
from model import BaselineDecomp, BaselineSpec, TrunkSpec, NEG_INF, LEVEL_EDGES  # noqa: E402

DIST_BINS = (0, 25, 50, 75, 108, 250, 10 ** 9)
COMP = np.array([3, 2, 1, 0, 4], np.int8)   # 互补碱基 / Complement: A<->T, C<->G, N->N


# 距离箱的名字 / Name of a distance bin
def bin_name(j):
    lo, hi = DIST_BINS[j], DIST_BINS[j + 1]
    return f"d{lo}_{'inf' if hi > 10 ** 8 else hi}"


# 对照臂:只改w / Control arms: only w is altered
def apply_arm(a_pre, a_mat, seg, valid, is_exon, arm, key):
    if arm == "A":
        return a_pre, a_mat
    ap = np.array(a_pre, np.float32, copy=True)
    am = np.array(a_mat, np.float32, copy=True)
    v = valid
    if not v.any():
        return ap, am
    sv = seg[v]
    uq, first = np.unique(sv, return_index=True)
    w_seg = ap[v][first].astype(np.float64)
    if arm == "C":
        rng = np.random.default_rng(
            int(hashlib.blake2b(key.encode(), digest_size=8).hexdigest(), 16) % (2 ** 63))
        w_new = w_seg[rng.permutation(len(uq))]
    elif arm == "D":
        w_new = np.full(len(uq), float(w_seg.mean()))
    else:
        raise ValueError(f"未知的臂 {arm!r}(只有 A / C / D)")
    lut = np.zeros(int(seg.max()) + 1, np.float64)
    lut[uq] = w_new
    wv = lut[sv]
    ap[v] = wv
    am[v] = np.where(is_exon[v], 1.0 - wv, 0.0)
    return ap, am


# 一个基因一个样本 / One gene per sample
class GeneSet(torch.utils.data.Dataset):

    def __init__(self, files, rows=None, arm="A", perm_seed=0, label_holdout=None,
                 len_channel="on", len_pool=None):
        self.files = [files[i] for i in rows] if rows is not None else list(files)
        self.arm, self.perm_seed = arm, perm_seed
        self.label_holdout = set(label_holdout or ())
        self.len_channel, self.len_pool = len_channel, len_pool
        if len_channel == "shuffle" and (len_pool is None or len(len_pool) == 0):
            raise ValueError("len_channel='shuffle' 需要 len_pool / needs a pool of intron log-lengths")

    # 长度通道的消融臂 / Ablation arms of the two length channels
    def _len_arm(self, lf, is_exon, gene):
        if self.len_channel == "on":
            return lf
        if self.len_channel == "off":                      # 4通道 / plain 4-channel input
            return np.zeros_like(lf)
        if self.len_channel == "const":                    # 基因级常数,去掉阶跃 / gene-level constant, steps removed
            v = np.unique(lf[0][~is_exon])
            return np.full_like(lf, float(v.mean()) if len(v) else 0.0)
        if self.len_channel == "shuffle":                  # 换成别的基因的长度,保留阶跃 / other genes' lengths, steps kept
            rng = np.random.default_rng(int(hashlib.blake2b(
                f"len|{self.perm_seed}|{gene}".encode(), digest_size=8).hexdigest(), 16) % (2 ** 63))
            u = np.unique(lf)
            new = rng.choice(self.len_pool, size=len(u)).astype(np.float32)
            return new[np.searchsorted(u, lf)]
        raise ValueError(f"未知的 len_channel {self.len_channel!r}")

    def __len__(self):
        return len(self.files)

    # 读npz并统一成5'->3' / Load one .npz, orient 5'->3'
    def __getitem__(self, k):
        z = np.load(self.files[k], allow_pickle=False)
        strand = str(z["meta"][1])
        L = int(z["seq_pre"].shape[0])
        seq_pre = z["seq_pre"]; seq_mat = z["seq_mat"]
        mat_index = z["mat_index"].astype(np.int64)
        seg = z["seg"].astype(np.int64); valid = z["valid"].astype(bool)
        is_exon = z["is_exon"].astype(bool)
        a_pre = z["a_pre"]; a_mat = z["a_mat"]; d_junc = z["d_junc"].astype(np.int64)
        xp, xc = z["xl_pos"].astype(np.int64), z["xl_cnt"].astype(np.float32)
        len_feat = (z["len_feat"] if "len_feat" in z.files
                    else np.zeros((2, L), np.float32))
        # 位置分辨的 RNA-seq 丰度轨道(阶段 10);旧数据集没有 -> 全 0 / abundance track; zeros for datasets without it
        cov = z["cov"].astype(np.float32) if "cov" in z.files else np.zeros(L, np.float32)
        lab_pos = (z["lab_pos"].astype(np.int64) if "lab_pos" in z.files
                   else np.zeros(0, np.int64))
        lab_pre = (z["lab_pre"].astype(np.int64) if "lab_pre" in z.files
                   else np.zeros(0, np.int64))
        lab_n = (z["lab_n"].astype(np.int64) if "lab_n" in z.files
                 else np.zeros(0, np.int64))
        # 距离箱(到 5'ss),用来查检出偏移 δ;旧数据集没有这一列 -> 全部 -1 = 不加偏移
        # distance bin to the 5'ss for the detection offset; -1 = no offset (old datasets)
        lab_dbin = (z["lab_dbin"].astype(np.int64) if "lab_dbin" in z.files
                    else np.full(len(lab_pos), -1, np.int64))
        gene = os.path.basename(self.files[k])[:-4]
        len_mix = len_feat.mean(0).astype(np.float32)   # 混合层用的长度(消融臂之前)/ length for the mixing layer, before any ablation
        len_feat = self._len_arm(len_feat, is_exon, gene)

        if strand == "-":
            seq_pre = COMP[seq_pre][::-1].copy()
            seq_mat = COMP[seq_mat][::-1].copy()
            mat_index = (L - 1 - mat_index)[::-1].copy()
            seg = seg[::-1].copy(); valid = valid[::-1].copy()
            is_exon = is_exon[::-1].copy()
            a_pre = a_pre[::-1].copy(); a_mat = a_mat[::-1].copy()
            d_junc = d_junc[::-1].copy()
            cov = cov[::-1].copy()
            xp = L - 1 - xp
            len_feat = len_feat[::-1, ::-1].copy()   # 反向并交换上下游 / Reverse and swap up/downstream
            len_mix = len_mix[::-1].copy()
            if len(lab_pos):
                lab_pos = L - 1 - lab_pos

        c_obs = np.zeros(L, np.float32)
        if len(xp):
            np.add.at(c_obs, xp, xc)
        seg = np.where(seg < 0, 0, seg)
        a_pre, a_mat = apply_arm(a_pre, a_mat, seg, valid, is_exon,
                                 self.arm, f"{self.perm_seed}|{gene}")
        len_mat = len_feat[:, mat_index] if len(mat_index) else np.zeros((2, 0), np.float32)
        held = gene in self.label_holdout
        return dict(seq_pre=seq_pre, seq_mat=seq_mat, mat_index=mat_index,
                    len_feat=len_feat, len_mat=len_mat, len_mix=len_mix,
                    lab_pos=lab_pos if not held else np.zeros(0, np.int64),
                    lab_pre=lab_pre if not held else np.zeros(0, np.int64),
                    lab_n=lab_n if not held else np.zeros(0, np.int64),
                    lab_dbin=lab_dbin if not held else np.zeros(0, np.int64),
                    hol_pos=lab_pos if held else np.zeros(0, np.int64),
                    hol_pre=lab_pre if held else np.zeros(0, np.int64),
                    hol_n=lab_n if held else np.zeros(0, np.int64),
                    hol_dbin=lab_dbin if held else np.zeros(0, np.int64),
                    seg=seg, valid=valid, is_exon=is_exon, a_pre=a_pre, a_mat=a_mat,
                    d_junc=d_junc, c_obs=c_obs, cov=cov, L=L, T=int(seq_mat.shape[0]),
                    gene=gene)


# 碱基编码转one-hot / Base codes to one-hot
def onehot(codes, L):
    x = np.zeros((4, L), np.float32)
    n = codes.shape[0]
    ok = codes < 4
    x[codes[ok], np.arange(n)[ok]] = 1.0
    return x


N_CH = 6   # ACGT+上下游内含子长度 / ACGT + flanking intron lengths


# 拼成6通道输入 / Build the 6-channel input
def features(codes, lf, L):
    x = np.zeros((N_CH, L), np.float32)
    n = codes.shape[0]
    ok = codes < 4
    x[codes[ok], np.arange(n)[ok]] = 1.0
    x[4:6, :lf.shape[1]] = lf
    return x


PAD_R = TrunkSpec().receptive_radius()


# 补零拼成一个batch / Pad genes into one batch
def collate(items, pad=None):
    B = len(items)
    R = PAD_R if pad is None else pad
    L = max(it["L"] for it in items) + R   # 补到max+R使两支一致 / Pad to max+R so both branches match
    T = max(it["T"] for it in items) + R
    out = dict(
        x_pre=torch.zeros(B, N_CH, L), x_mat=torch.zeros(B, N_CH, T),
        mat_index=torch.zeros(B, T, dtype=torch.long),
        mat_valid=torch.zeros(B, T, dtype=torch.bool),
        a_pre=torch.zeros(B, L), a_mat=torch.zeros(B, L),
        seg=torch.zeros(B, L, dtype=torch.long),
        valid=torch.zeros(B, L, dtype=torch.bool),
        is_exon=torch.zeros(B, L, dtype=torch.bool),
        d_junc=torch.full((B, L), 10 ** 9, dtype=torch.long),
        c_obs=torch.zeros(B, L), len_mix=torch.zeros(B, L), cov=torch.zeros(B, L))
    for b, it in enumerate(items):
        l, t = it["L"], it["T"]
        out["x_pre"][b] = torch.from_numpy(features(it["seq_pre"], it["len_feat"], L))
        out["x_mat"][b] = torch.from_numpy(features(it["seq_mat"], it["len_mat"], T))
        out["mat_index"][b, :t] = torch.from_numpy(it["mat_index"])
        out["mat_valid"][b, :t] = True
        for k in ("a_pre", "a_mat", "c_obs"):
            out[k][b, :l] = torch.from_numpy(np.ascontiguousarray(it[k]))
        if "len_mix" in it:   # 手工 item 可缺省 / manual items may omit it
            out["len_mix"][b, :l] = torch.from_numpy(np.ascontiguousarray(it["len_mix"]))
        if "cov" in it:
            out["cov"][b, :l] = torch.from_numpy(np.ascontiguousarray(it["cov"]))
        for k in ("seg", "valid", "is_exon", "d_junc"):
            out[k][b, :l] = torch.from_numpy(np.ascontiguousarray(it[k]))
    out["n_seg"] = int(out["seg"].max().item()) + 1
    out["genes"] = [it["gene"] for it in items]
    for src, dst in (("lab", "lab"), ("hol", "hol")):
        bi, ps, pr, nn, db = [], [], [], [], []
        for b, it in enumerate(items):
            k = len(it[f"{src}_pos"])
            if k:
                bi.append(np.full(k, b, np.int64)); ps.append(it[f"{src}_pos"])
                pr.append(it[f"{src}_pre"]); nn.append(it[f"{src}_n"])
                db.append(it.get(f"{src}_dbin", np.full(k, -1, np.int64)))   # 手工 item 可缺省 / manual items may omit
        cat = (lambda L_: torch.from_numpy(np.concatenate(L_)) if L_
               else torch.zeros(0, dtype=torch.long))
        out[f"{dst}_bi"], out[f"{dst}_pos"] = cat(bi), cat(ps)
        out[f"{dst}_pre"], out[f"{dst}_n"] = cat(pr), cat(nn)
        out[f"{dst}_dbin"] = cat(db)
    return out


# 按核苷酸预算切batch / Batches by nucleotide budget
class TokenBudgetBatches(torch.utils.data.Sampler):

    def __init__(self, lengths, budget, shuffle=True, seed=0):
        self.batches = []
        order = np.argsort(np.asarray(lengths))
        cur, cur_max = [], 0
        for i in order:
            l = int(lengths[i])
            newmax = max(cur_max, l)
            if cur and newmax * (len(cur) + 1) > budget:
                self.batches.append(cur); cur, cur_max = [int(i)], l
            else:
                cur.append(int(i)); cur_max = newmax
        if cur:
            self.batches.append(cur)
        self.shuffle, self.seed, self.epoch = shuffle, seed, 0

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        idx = list(range(len(self.batches)))
        if self.shuffle:
            np.random.default_rng(self.seed + self.epoch).shuffle(idx)
            self.epoch += 1
        for i in idx:
            yield self.batches[i]


# 按基因哈希划分数据 / Split genes by stable hash
def split_by_gene(genes, fold, n_folds=5, inner_frac=0.2, salt="baseline_v1"):
    def h(g, tag):
        return int(hashlib.blake2b(f"{salt}|{tag}|{g}".encode(),
                                   digest_size=8).hexdigest(), 16)
    genes = np.asarray([str(g) for g in genes])
    uniq = np.unique(genes)
    if len(uniq) < n_folds + 2:
        raise ValueError(f"只有 {len(uniq)} 个基因,切不出 {n_folds} 折 + 内部验证集")
    test_g = {g for g in uniq if h(g, "fold") % n_folds == fold}
    rest = sorted((g for g in uniq if g not in test_g), key=lambda g: h(g, "inner"))
    inner_g = set(rest[:max(1, int(round(inner_frac * len(rest))))])
    test = np.isin(genes, list(test_g))
    inner = np.isin(genes, list(inner_g))
    return np.flatnonzero((~test) & (~inner)), np.flatnonzero(inner), np.flatnonzero(test)


# 留出标记的校准 / Calibration on held-out labels
@torch.no_grad()
def _label_calibration(h, n_boot=3000, n_bins=5, seed=0):
    if len(h) == 0:
        return None
    q, npre, ntot = h[:, 0], h[:, 1], h[:, 2]
    keep = (ntot > 0) & np.isfinite(q) & (q > 1e-6) & (q < 1 - 1e-6)
    q, npre, ntot = q[keep], npre[keep], ntot[keep]
    if len(q) < 20:
        return dict(n_positions=int(len(q)), note="留出标记太少,不出校准")
    N = float(ntot.sum())
    qo = float(npre.sum() / N)
    qm = float(np.average(q, weights=ntot))
    nll_model = float(-(npre * np.log(q) + (ntot - npre) * np.log1p(-q)).sum() / N)
    nll_const = float(-(qo * np.log(qo) + (1 - qo) * np.log1p(-qo)))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ntot), (n_boot, len(ntot)))
    gains = np.empty(n_boot)
    for t in range(n_boot):
        i = idx[t]
        nn = ntot[i].sum()
        qb = npre[i].sum() / nn
        gains[t] = (-(qb * np.log(qb) + (1 - qb) * np.log1p(-qb))
                    + (npre[i] * np.log(q[i]) + (ntot[i] - npre[i]) * np.log1p(-q[i])).sum() / nn)

    order = np.argsort(q)
    cuts = np.array_split(order, min(n_bins, max(2, len(q) // 40)))
    bx, by, bw = [], [], []
    for c in cuts:
        if ntot[c].sum() <= 0:
            continue
        bx.append(float(np.average(q[c], weights=ntot[c])))
        by.append(float(npre[c].sum() / ntot[c].sum()))
        bw.append(float(ntot[c].sum()))
    bx, by, bw = np.array(bx), np.array(by), np.array(bw)
    slope = float(np.polyfit(bx, by, 1, w=np.sqrt(bw))[0]) if len(bx) >= 2 else None

    x = np.log(q / (1 - q)); y = np.log((npre + 0.5) / (ntot - npre + 0.5))
    slope_pp = float(np.polyfit(x, y, 1, w=np.sqrt(ntot))[0])

    return dict(n_positions=int(len(q)), n_labels=int(N),
                reads_per_position=float(N / len(q)),
                slope_binned=slope, n_bins_used=int(len(bx)),
                bins=[dict(q_model=float(a), q_obs=float(b), n_labels=float(c))
                      for a, b, c in zip(bx, by, bw)],
                gain_vs_const=float(nll_const - nll_model),
                gain_ci=[float(np.percentile(gains, 2.5)),
                         float(np.percentile(gains, 97.5))],
                gain_p_le_0=float((gains <= 0).mean()),
                nll_model_per_read=nll_model, nll_const_per_read=nll_const,
                q_model_mean=qm, q_obs_mean=qo,
                odds_ratio=float((qo / (1 - qo)) / (qm / (1 - qm))),
                slope_per_position_DILUTED=slope_pp)


# 全部留出基因上评校准 / Calibration over all held-out genes
def label_eval(model, files, rows, hold_genes, lengths, token_budget, device="cpu",
               len_channel="on", len_pool=None):
    model.eval()
    ds = GeneSet(files, rows, arm="A", label_holdout=hold_genes,
                 len_channel=len_channel, len_pool=len_pool)
    dl = torch.utils.data.DataLoader(
        ds, batch_sampler=TokenBudgetBatches(lengths, token_budget, shuffle=False),
        collate_fn=functools.partial(collate, pad=model.receptive_radius), num_workers=0)
    out = []
    with torch.no_grad():
        for b in dl:
            b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
            if b["hol_bi"].numel() == 0:
                continue
            o = model(b)
            qh = o["q"][b["hol_bi"], b["hol_pos"]].detach()
            # 加了检出偏移 δ 的版本:与训练时标记似然看到的是同一个量
            # with the detection offset applied: the same quantity the training likelihood sees
            db = b.get("hol_dbin")
            if db is not None and db.numel() and model.label_delta.numel() > 1:
                d = model.label_delta[db.clamp_min(0)] * (db >= 0).to(qh.dtype)
                qd = torch.sigmoid(torch.logit(qh.clamp(1e-6, 1 - 1e-6)) + d)
            else:
                qd = qh
            out.append(np.stack([qh.cpu().numpy(), b["hol_pre"].cpu().numpy(),
                                 b["hol_n"].cpu().numpy(), qd.cpu().numpy()], 1))
    H = np.concatenate(out) if out else np.zeros((0, 4))
    res = _label_calibration(H[:, :3])
    if res is not None and model.label_delta.numel() > 1:
        # 带 δ 的校准是主结果;不带 δ 的保留为 raw,方便与没有 δ 的旧跑对照
        res_d = _label_calibration(H[:, [3, 1, 2]])
        res = dict(res_d, raw_no_delta=res)
    return res


# 段内均匀基线的NLL / NLL of the uniform-within-segment baseline
def uniform_nll(b):
    seg, valid = b["seg"], b["valid"]
    sz = torch.zeros(seg.shape[0], b["n_seg"], device=seg.device).scatter_add(1, seg, valid.float())
    return (b["c_obs"] * torch.log(sz.gather(1, seg).clamp_min(1)))[valid].sum()


# 段总量的"按长度分配"基线:各段占比 = 段内有效位置数占比 / Segment-total baseline: share proportional to segment length
def uniform_seg_nll(b):
    seg, valid = b["seg"], b["valid"]
    sz = torch.zeros(seg.shape[0], b["n_seg"], device=seg.device).scatter_add(1, seg, valid.float())
    log_pi = torch.log(sz.clamp_min(1)) - torch.log(sz.sum(1, keepdim=True).clamp_min(1))
    c = torch.where(valid, b["c_obs"], torch.zeros_like(b["c_obs"]))
    N = torch.zeros_like(sz).scatter_add(1, seg, c)
    return -(N * log_pi).sum()


# 按距离箱评估 / Evaluate by distance bin
def evaluate(model, loader, device="cpu"):
    model.eval()
    nb = len(DIST_BINS) - 1
    nll_s, xl_s, div_s, div_n = (np.zeros(nb) for _ in range(4))
    nll_i, xl_i = 0.0, 0.0
    nll_all, xl_all, nll_unif = 0.0, 0.0, 0.0
    segtot, segtot_unif = 0.0, 0.0
    lab_nll, lab_n, lab_pre = 0.0, 0.0, 0.0
    q_num = q_den = 0.0
    hol = []
    with torch.no_grad():
        for b in loader:
            b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
            out = model(b)
            lp, c, dj = out["log_p"], b["c_obs"], b["d_junc"]
            ok = b["valid"] & torch.isfinite(lp)
            nll_pos = -(c * torch.where(ok, lp, torch.zeros_like(lp)))
            nll_all += float(nll_pos[ok].sum()); xl_all += float(c[ok].sum())
            nll_unif += float(uniform_nll(b))
            segtot += float(model.seg_total_nll(b, out).sum()); segtot_unif += float(uniform_seg_nll(b))
            lab_nll += float(model.label_nll(b, out).sum())
            lab_n += float(b["lab_n"].sum()); lab_pre += float(b["lab_pre"].sum())
            div = (out["logf_pre"] - out["logf_mat"]).abs()
            exon = ok & b["is_exon"] & (b["a_mat"] > 0)
            intr = ok & (~b["is_exon"])
            nll_i += float(nll_pos[intr].sum()); xl_i += float(c[intr].sum())
            for j in range(nb):
                m = exon & (dj >= DIST_BINS[j]) & (dj < DIST_BINS[j + 1])
                if bool(m.any()):
                    nll_s[j] += float(nll_pos[m].sum()); xl_s[j] += float(c[m].sum())
                    div_s[j] += float(div[m].sum());     div_n[j] += float(m.sum())
            prox = exon & (dj <= model.receptive_radius)
            q_num += float((out["q"] * c)[prox].sum()); q_den += float(c[prox].sum())
            if b["hol_bi"].numel():
                qh = out["q"][b["hol_bi"], b["hol_pos"]].detach().cpu().numpy()
                hol.append(np.stack([qh, b["hol_pre"].cpu().numpy(),
                                     b["hol_n"].cpu().numpy()], 1))

    bins = {bin_name(j): dict(
        nll_exon_per_xl=(nll_s[j] / xl_s[j]) if xl_s[j] > 0 else None,
        n_xl=xl_s[j],
        mean_abs_logf_diff=(div_s[j] / div_n[j]) if div_n[j] > 0 else None,
        n_pos=div_n[j]) for j in range(nb)}
    far = bins[bin_name(nb - 1)]["mean_abs_logf_diff"]
    cal = _label_calibration(np.concatenate(hol) if hol else np.zeros((0, 3)))
    pi = lab_pre / lab_n if lab_n > 0 else None
    lab_const = (-(pi * math.log(pi) + (1 - pi) * math.log1p(-pi))
                 if pi is not None and 0 < pi < 1 else None)
    return dict(by_dist=bins, label_calibration=cal,
                nll_count_per_xl=(nll_all / xl_all) if xl_all > 0 else None,
                nll_uniform_per_xl=(nll_unif / xl_all) if xl_all > 0 else None,
                nll_segtot_per_xl=(segtot / xl_all) if xl_all > 0 else None,
                nll_uniform_seg_per_xl=(segtot_unif / xl_all) if xl_all > 0 else None,
                n_xl=xl_all,
                nll_label_per_read=(lab_nll / lab_n) if lab_n > 0 else None,
                nll_label_const_per_read=lab_const,
                n_label=lab_n,
                nll_intron_per_xl=(nll_i / xl_i) if xl_i > 0 else None,
                pre_share_prox=(q_num / q_den) if q_den > 0 else None,
                far_divergence=far,
                F2_fires=bool(far is not None and far > 1e-5))


# 数字格式化 / Format a number
def _f(v, nd=4):
    return f"{v:.{nd}f}" if v is not None and np.isfinite(v) else "nan"


# 画训练曲线图 / Plot the training curves
def plot_curves(hist, steps, best_ep, path):
    H, S = pd.DataFrame(hist), pd.DataFrame(steps)
    e = H.epoch
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))

    a = ax[0, 0]
    a.plot(e, H.train_nll_count_per_xl, "o-", ms=3, label="train")
    a.plot(e, H.inner_nll_count_per_xl, "o-", ms=3, label="inner val")
    u = H.inner_nll_uniform_per_xl.iloc[-1]
    if pd.notna(u):
        a.axhline(u, ls="--", c="gray", label="uniform within segment")
    if "inner_nll_segtot_per_xl" in H:
        a.plot(e, H.train_nll_segtot_per_xl, "^--", ms=3, c="C0", alpha=0.6, label="between segments: train")
        a.plot(e, H.inner_nll_segtot_per_xl, "^--", ms=3, c="C1", alpha=0.6, label="between segments: inner val")
        us = H.inner_nll_uniform_seg_per_xl.iloc[-1]
        if pd.notna(us):
            a.axhline(us, ls=":", c="gray", label="segments by length")
    a.set(title="crosslink NLL per crosslink (within / between segments)", xlabel="epoch", ylabel="nats")

    a = ax[0, 1]
    a.plot(e, H.train_nll_label_per_read, "o-", ms=3, label="train")
    a.plot(e, H.inner_nll_label_per_read, "o-", ms=3, label="inner val")
    k = H.inner_nll_label_const_per_read.iloc[-1]
    if pd.notna(k):
        a.axhline(k, ls="--", c="gray", label="best constant")
    a.set(title="species-label NLL per read", xlabel="epoch", ylabel="nats")

    a = ax[0, 2]
    for j in range(len(DIST_BINS) - 1):
        col = f"inner_{bin_name(j)}"
        if col in H:
            a.plot(e, H[col], "o-", ms=3, label=bin_name(j))
    a.plot(e, H.inner_val, "k-", lw=2, label="mean d<108 (selection)")
    a.set(title="inner val: exon NLL per crosslink by distance", xlabel="epoch", ylabel="nats")

    for a in ax[0]:
        if best_ep >= 0:
            a.axvline(best_ep, ls=":", c="red", label=f"best epoch {best_ep}")
        a.legend(fontsize=8)

    a = ax[1, 0]
    g = S.uniform_per_xl - S.nll_count_per_xl
    a.plot(S.step, g, lw=0.4, alpha=0.4)
    a.plot(S.step, g.rolling(25, min_periods=1).mean(), lw=1.5)
    for s0 in S.groupby("epoch").step.min().iloc[1:]:
        a.axvline(s0, lw=0.5, c="gray", alpha=0.4)
    a.set(title="per batch: gain over uniform (nats / crosslink)", xlabel="step", ylabel="nats")

    a = ax[1, 1]
    a.plot(S.step, S.grad_norm, lw=0.5)
    a.set(title="gradient norm per step (before clipping)", xlabel="step", yscale="log")

    a = ax[1, 2]
    a.plot(e, H.log2_s, "o-", ms=3, c="C0", label="log2 s")
    a.set(xlabel="epoch", ylabel="log2 s")
    b = a.twinx()
    b.plot(e, H.beta, "s-", ms=3, c="C3", label="beta")
    b.set_ylabel("beta")
    a.set_title("log2 s and beta")
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = b.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# 全数据集内含子log长度的池子,给shuffle臂用 / Pool of intron log-lengths for the shuffle arm
def build_len_pool(files):
    pool = []
    for f in files:
        z = np.load(f, allow_pickle=False)
        if "len_feat" in z.files:
            pool.append(np.unique(z["len_feat"][0][~z["is_exon"].astype(bool)]))
    return np.concatenate(pool).astype(np.float32) if pool else np.zeros(0, np.float32)


# 实测感受野半径 / Measure the receptive radius
def probe_receptive_radius(spec=None, tol=1e-9):
    from model import Trunk
    spec = spec or TrunkSpec()
    tr = Trunk(spec).eval()
    L = 4 * spec.receptive_radius() + 51
    x = torch.zeros(1, spec.in_channels, L); x[0, 0] = 1.0
    with torch.no_grad():
        base = float(tr(x)[0, L // 2]); meas = 0
        for off in range(1, L // 2):
            y = x.clone()
            y[0, :4, L // 2 + off] = 0.0; y[0, 1, L // 2 + off] = 1.0
            if abs(float(tr(y)[0, L // 2]) - base) > tol:
                meas = off
    return meas


# 真实batch上查NaN / Check for NaN on real batches
def check_finite(model, loader, n_steps=4, lr=1e-3, device="cpu"):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    it = iter(loader)
    with torch.autograd.detect_anomaly():
        for s in range(n_steps):
            try:
                b = next(it)
            except StopIteration:
                it = iter(loader); b = next(it)
            b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
            opt.zero_grad()
            loss = model.nll(b, model(b)).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"step {s}: loss 非有限 {float(loss)}")
            loss.backward()
            bad = [n for n, p in model.named_parameters()
                   if p.grad is not None and not torch.isfinite(p.grad).all()]
            if bad:
                raise FloatingPointError(f"step {s}: 梯度非有限 {bad[:4]}")
            opt.step()
    return True


# 训练入口 / Training entry point
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="prep_data.py pack 的输出目录 / packed dataset directory")
    ap.add_argument("--out", default="processed/baseline/runs")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--token-budget", type=int, default=400_000,
                    help="一个batch的核苷酸上限 / max(L)*B per batch")
    ap.add_argument("--max-len", type=int, default=2_400_000,
                    help="跳过更长的基因 / skip genes longer than this")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--beta-init", type=float, default=0.353,
                    help="w的校准斜率初值 / initial calibration slope of w")
    ap.add_argument("--beta-fixed", action="store_true",
                    help="固定beta不训练 / keep beta fixed")
    ap.add_argument("--label-delta", default=None,
                    help="检出偏移 JSON(scripts/analysis/label_detection_offset.py 的输出)。"
                         "给了就把 delta_sminput 按距离箱加到标记似然的 logit 上;"
                         "不给 = 旧行为 / path to the detection-offset JSON; omit = off")
    ap.add_argument("--label-weight", type=float, default=1.0,
                    help="物种标记项的权重 / weight of the species-label term")
    ap.add_argument("--unified-mix", action="store_true",
                    help="统一混合方程 λ = s·w^β·f_pre + (1-w)^β·f_mat(外显子内含子同形,q 不变)/ unified mixing equation")
    ap.add_argument("--seg-total-weight", type=float, default=0.0,
                    help="段总量项权重:各段交联总数~多项(各段Σλ占比);1 = 全基因多项似然 / weight of the segment-total term")
    ap.add_argument("--len-coef-init", type=float, default=None,
                    help="混合层长度项 c_len 的初值(logit / log10 内含子长度;SMInput 测得 0.36);不给 = 不加 / init of c_len; omit = off")
    ap.add_argument("--len-coef-fixed", action="store_true", help="固定 c_len 不训练 / keep c_len fixed")
    ap.add_argument("--len-channel", default="on", choices=["on", "off", "const", "shuffle"],
                    help="长度通道消融:on原样;off清零;const基因级常数;shuffle换成别的基因的长度但保留阶跃 / "
                         "length-channel ablation: on; off = zeros; const = gene-level constant; shuffle = other genes' lengths, steps kept")
    ap.add_argument("--n-dilated", type=int, default=5,
                    help="空洞卷积层数:5 -> R=108,6 -> R=204 / dilated layers: 5 -> R=108, 6 -> R=204")
    ap.add_argument("--dropout", type=float, default=0.0,
                    help="主干残差分支的dropout / dropout on the trunk's residual branches")
    ap.add_argument("--loss-norm", default="gene", choices=["gene", "unit"],
                    help="gene: 每基因求和再对基因平均;unit: 交联项除以交联数、标记项除以标记读段数 / "
                         "gene: sum per gene, mean over genes; unit: count term per crosslink, label term per labelled read")
    ap.add_argument("--label-holdout-frac", type=float, default=0.2,
                    help="按基因留出的标记比例 / fraction of genes whose labels are held out")
    ap.add_argument("--arm", default="A", choices=["A", "C", "D"],
                    help="A正确w;C段间打乱;D基因均值 / A true w; C shuffled; D gene mean")
    ap.add_argument("--perm-seed", type=int, default=0,
                    help="C臂的置换种子 / permutation seed for arm C")
    ap.add_argument("--log2-s-fixed", type=float, default=None,
                    help="固定log2 s / freeze log2 s at this value")
    ap.add_argument("--level-offsets", action="store_true",
                    help="混合层加水平校正项 δ[(内含子/外显子)×到接缝距离箱],两项同加,q 不变 / "
                         "level offsets per (intron/exon) x distance-to-junction bin on both terms, q unchanged")
    ap.add_argument("--exon-gain", action="store_true",
                    help="外显子位置两支的 log f 乘以可学的 γ_exon(初值 1);γ < 1 压平外显子的峰 / learned gamma on log f at exon positions")
    ap.add_argument("--channels", type=int, default=64, help="主干通道数 / trunk channels")
    ap.add_argument("--cov-channel", action="store_true",
                    help="RNA-seq 丰度轨道作为主干第 7 个输入通道(数据集要有 cov)/ abundance track as an extra trunk input channel")
    ap.add_argument("--cov-level", action="store_true",
                    help="混合层加 c[外显子/内含子]·丰度轨道,两项同加,q 不变 / abundance-track level term on both terms")
    ap.add_argument("--intron-level-cov", action="store_true",
                    help="内含子位置加 c_w·log w + c_len·log 长度,两项同加,q 不变 / intron-level covariates on both terms")
    ap.add_argument("--lr-decay", default="none", choices=["none", "cosine"],
                    help="学习率按轮余弦衰减到 5% / cosine decay of the learning rate to 5% over the epochs")
    ap.add_argument("--ema", type=float, default=0.0,
                    help="权重 EMA 的衰减率(0 = 不用);评估和 best.pt 用 EMA 权重 / EMA decay; evaluation and best.pt use the EMA weights")
    ap.add_argument("--overfit-n", type=int, default=0)
    ap.add_argument("--probe-rf", action="store_true")
    ap.add_argument("--check-finite", action="store_true")
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    if a.probe_rf:
        spec = TrunkSpec(); meas = probe_receptive_radius(spec)
        print(json.dumps(dict(declared_R=spec.receptive_radius(), measured_R=meas,
                              full_width=2 * meas + 1,
                              F1_fires=meas != spec.receptive_radius()), indent=1))
        return 0
    if not a.data:
        ap.error("--data 是必需的(除了 --probe-rf)")

    man = pd.read_parquet(os.path.join(a.data, "manifest.parquet"))
    man = man[man.L <= a.max_len].reset_index(drop=True)
    files = [os.path.join(a.data, f"{g}.npz") for g in man.gene_id]
    missing = [f for f in files[:50] if not os.path.exists(f)]
    if missing:
        sys.exit(f"manifest 与磁盘不符,例:{missing[0]}")

    tr_i, iv_i, te_i = split_by_gene(man.gene_id, a.fold, a.n_folds)
    hold_g = {g for g in man.gene_id.astype(str)   # 按基因留出标记 / Hold out labels by gene hash
              if (int(hashlib.blake2b(f"labhold|{g}".encode(), digest_size=8).hexdigest(), 16)
                  % 1000) / 1000.0 < a.label_holdout_frac}
    if a.overfit_n:
        tr_i = tr_i[:a.overfit_n]; iv_i = te_i = tr_i
    print(f"  基因 train {len(tr_i):,} / inner {len(iv_i):,} / test {len(te_i):,};"
          f" 训练集总核苷酸 {man.L.iloc[tr_i].sum()/1e6:.1f} Mb")

    len_pool = build_len_pool(files) if a.len_channel == "shuffle" else None
    if len_pool is not None:
        print(f"  长度池 / length pool: {len(len_pool):,} 个内含子 / introns")

    trunk = TrunkSpec(in_channels=N_CH + (1 if a.cov_channel else 0), dropout=a.dropout, n_dilated=a.n_dilated, channels=a.channels)
    R = trunk.receptive_radius()
    print(f"  感受野半径 / receptive radius R = {R}")

    def mk(idx, shuffle):
        ds = GeneSet(files, idx, arm=a.arm, perm_seed=a.perm_seed,
                     label_holdout=hold_g, len_channel=a.len_channel, len_pool=len_pool)
        lens = man.L.iloc[idx].to_numpy()
        smp = TokenBudgetBatches(lens, a.token_budget, shuffle=shuffle, seed=a.seed)
        return torch.utils.data.DataLoader(ds, batch_sampler=smp,
                                           collate_fn=functools.partial(collate, pad=R),   # 补到max+R / pad to max+R
                                           num_workers=a.num_workers)
    dl_tr, dl_iv, dl_te = mk(tr_i, True), mk(iv_i, False), mk(te_i, False)

    label_delta, label_delta_src = None, None
    if a.label_delta:
        _ld = json.load(open(a.label_delta))
        label_delta = tuple(float(x) for x in _ld["delta_sminput"])
        label_delta_src = dict(path=a.label_delta, bins=_ld["bins"], ref_bin=_ld["ref_bin"],
                               unreliable_bins=_ld.get("delta_unreliable_bins", []))
        print(f"标记检出偏移 δ: " + "  ".join(f"{n}={d:+.3f}" for n, d in zip(_ld["bin_names"], label_delta)))
    spec = BaselineSpec(trunk=trunk, label_weight=a.label_weight, beta_init=a.beta_init, label_delta=label_delta,
                        beta_trainable=not a.beta_fixed, unified_mix=a.unified_mix,
                        seg_total_weight=a.seg_total_weight,
                        len_coef_init=a.len_coef_init, len_coef_trainable=not a.len_coef_fixed,
                        level_offsets=a.level_offsets, exon_gain=a.exon_gain,
                        cov_channel=a.cov_channel, cov_level=a.cov_level, intron_level_cov=a.intron_level_cov)
    model = BaselineDecomp(spec).to(a.device)
    if a.log2_s_fixed is not None:
        with torch.no_grad():
            model.log_s.fill_(a.log2_s_fixed * math.log(2))
        model.log_s.requires_grad_(False)
    if a.check_finite:
        check_finite(model, dl_tr, device=a.device)
        print(json.dumps(dict(F3_fires=False, note="真实 batch 4 步优化全程有限"), indent=1))
        return 0
    check_finite(BaselineDecomp(spec).to(a.device), dl_tr, device=a.device)

    tag = f"arm{a.arm}_fold{a.fold}_seed{a.seed}"
    run = os.path.join(a.out, os.path.basename(a.data.rstrip("/")), tag)
    os.makedirs(run, exist_ok=True)
    if len_pool is not None:
        np.save(os.path.join(run, "len_pool.npy"), len_pool)   # 评估脚本要用同一个池 / evaluation reuses the same pool
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.lr * 0.05)
             if a.lr_decay == "cosine" else None)
    ema = copy.deepcopy(model) if a.ema > 0 else None   # 评估和保存用的 EMA 权重 / EMA weights for evaluation and best.pt
    eval_model = ema if ema is not None else model
    t0, hist, steps, best, best_ep, step = time.time(), [], [], math.inf, -1, 0

    for ep in range(a.epochs):
        model.train(); te = time.time()
        tot = nb = 0
        s_cnt = s_lab = s_unif = s_xl = s_n = s_seg = s_useg = 0.0
        gn = []
        for b in dl_tr:
            b = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in b.items()}
            opt.zero_grad()
            out = model(b)
            t = model.nll_terms(b, out)
            stw = model.spec.seg_total_weight
            if a.loss_norm == "unit":   # 每个交联、每条标记读段各一票 / one vote per crosslink and per labelled read
                n_xl = b["c_obs"][b["valid"]].sum().clamp_min(1.0)
                loss = ((t["count"].sum() + stw * t["seg_total"].sum()) / n_xl
                        + model.spec.label_weight * t["label"].sum() / b["lab_n"].sum().clamp_min(1).to(t["label"].dtype))
            else:
                loss = (t["count"] + model.spec.label_weight * t["label"] + stw * t["seg_total"]).mean()
            loss.backward()
            g = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0))
            opt.step()
            if ema is not None:
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.mul_(a.ema).add_(pm.detach(), alpha=1.0 - a.ema)
            cnt, lab = float(t["count"].detach().sum()), float(t["label"].detach().sum())
            sgt, useg = float(t["seg_total"].detach().sum()), float(uniform_seg_nll(b))
            unif = float(uniform_nll(b))
            xl, n = float(b["c_obs"][b["valid"]].sum()), float(b["lab_n"].sum())
            tot += float(loss.detach()); nb += 1; step += 1
            s_cnt += cnt; s_lab += lab; s_unif += unif; s_xl += xl; s_n += n; gn.append(g)
            s_seg += sgt; s_useg += useg
            steps.append(dict(step=step, epoch=ep, loss=float(loss), n_genes=len(b["genes"]),
                              n_xl=xl, n_label=n,
                              nll_count_per_xl=cnt / xl if xl > 0 else None,
                              uniform_per_xl=unif / xl if xl > 0 else None,
                              nll_segtot_per_xl=sgt / xl if xl > 0 else None,
                              nll_label_per_read=lab / n if n > 0 else None,
                              grad_norm=g))
        if sched is not None:
            sched.step()
        ev = evaluate(eval_model, dl_iv, a.device)
        near = [ev["by_dist"][bin_name(j)]["nll_exon_per_xl"] for j in range(4)]
        near = [v for v in near if v is not None]
        inner = float(np.mean(near)) if near else math.inf
        log2s = float(model.log_s.item() / math.log(2))
        hist.append(dict(epoch=ep, train_loss=tot / max(nb, 1),
                         train_nll_count_per_xl=s_cnt / s_xl if s_xl > 0 else None,
                         train_uniform_per_xl=s_unif / s_xl if s_xl > 0 else None,
                         train_nll_label_per_read=s_lab / s_n if s_n > 0 else None,
                         train_nll_segtot_per_xl=s_seg / s_xl if s_xl > 0 else None,
                         train_uniform_seg_per_xl=s_useg / s_xl if s_xl > 0 else None,
                         inner_val=inner,
                         inner_nll_count_per_xl=ev["nll_count_per_xl"],
                         inner_nll_uniform_per_xl=ev["nll_uniform_per_xl"],
                         inner_nll_segtot_per_xl=ev["nll_segtot_per_xl"],
                         inner_nll_uniform_seg_per_xl=ev["nll_uniform_seg_per_xl"],
                         inner_nll_label_per_read=ev["nll_label_per_read"],
                         inner_nll_label_const_per_read=ev["nll_label_const_per_read"],
                         inner_nll_intron_per_xl=ev["nll_intron_per_xl"],
                         **{f"inner_{k}": v["nll_exon_per_xl"] for k, v in ev["by_dist"].items()},
                         log2_s=log2s, beta=float(model.beta.item()),
                         len_coef=float(model.len_coef.item()) if hasattr(model, "len_coef") else None,
                         far_divergence=ev["far_divergence"],
                         pre_share_prox=ev["pre_share_prox"],
                         grad_norm_mean=float(np.mean(gn)) if gn else None,
                         grad_norm_max=float(np.max(gn)) if gn else None,
                         n_steps=nb, epoch_time_s=round(time.time() - te, 1)))
        if inner < best:
            best, best_ep = inner, ep
            torch.save(eval_model.state_dict(), os.path.join(run, "best.pt"))
        pd.DataFrame(hist).to_csv(os.path.join(run, "history.csv"), index=False)
        pd.DataFrame(steps).to_csv(os.path.join(run, "steps.csv"), index=False)
        plot_curves(hist, steps, best_ep, os.path.join(run, "loss_curves.png"))
        h = hist[-1]
        print(f"ep {ep:3d} | nll/xl train {_f(h['train_nll_count_per_xl'])} inner {_f(h['inner_nll_count_per_xl'])}"
              f" (uniform {_f(h['inner_nll_uniform_per_xl'])})"
              f" | segtot/xl train {_f(h['train_nll_segtot_per_xl'], 3)} inner {_f(h['inner_nll_segtot_per_xl'], 3)}"
              f" (bylen {_f(h['inner_nll_uniform_seg_per_xl'], 3)})"
              f" | label/read train {_f(h['train_nll_label_per_read'])} inner {_f(h['inner_nll_label_per_read'])}"
              f" (const {_f(h['inner_nll_label_const_per_read'])})"
              f" | inner_near {inner:.4f}{' *' if best_ep == ep else '  '}"
              f" | log2s {log2s:+.3f} beta {h['beta']:.3f}"
              + (f" c_len {h['len_coef']:+.3f}" if h['len_coef'] is not None else "")
              + f" q_prox {_f(h['pre_share_prox'], 3)}"
              f" far_div {ev['far_divergence'] or 0:.1e} grad {_f(h['grad_norm_mean'], 2)}"
              f" | {h['epoch_time_s']:.0f}s", flush=True)
        if abs(log2s) > 5:
            print("  !! F4:|log2 s| > 5,s 与 f 的水平几乎不可分 —— 停下重新考虑"
                  "自由 s 这个选择", flush=True)

    model.load_state_dict(torch.load(os.path.join(run, "best.pt")))
    ev = evaluate(model, dl_te, a.device)
    cal_wide = label_eval(model, files, np.arange(len(man)), hold_g,
                          man.L.to_numpy(), a.token_budget, a.device,
                          len_channel=a.len_channel, len_pool=len_pool)
    out = dict(args=vars(a), declared_R=model.receptive_radius,
               n_params=sum(p.numel() for p in model.parameters()),
               n_train=int(len(tr_i)), n_inner=int(len(iv_i)), n_test=int(len(te_i)),
               best_epoch=best_ep, runtime_s=round(time.time() - t0, 1),
               arm=a.arm, perm_seed=a.perm_seed,
               label_weight=a.label_weight, label_holdout_frac=a.label_holdout_frac,
               n_holdout_genes=len(hold_g),
               log2_s_fixed=a.log2_s_fixed,
               log2_s=float(model.log_s.item() / math.log(2)),
               beta=float(model.beta.item()), beta_init=a.beta_init,
               beta_trainable=not a.beta_fixed,
               len_coef=float(model.len_coef.item()) if hasattr(model, "len_coef") else None,
               label_delta=list(label_delta) if label_delta else None,
               label_delta_src=label_delta_src,
               level_delta=model.level_delta.detach().cpu().tolist() if hasattr(model, "level_delta") else None,
               level_edges=list(LEVEL_EDGES) if hasattr(model, "level_delta") else None,
               exon_gain=float(torch.exp(model.exon_log_gain).item()) if hasattr(model, "exon_log_gain") else None,
               cov_coef=model.cov_coef.detach().cpu().tolist() if hasattr(model, "cov_coef") else None,
               intron_cov=model.intron_cov.detach().cpu().tolist() if hasattr(model, "intron_cov") else None,
               heldout=ev, label_calibration_wide=cal_wide, history=hist)
    json.dump(out, open(os.path.join(run, "run_manifest.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in
                      ("declared_R", "n_params", "best_epoch", "log2_s")}, indent=1))
    if out["exon_gain"] is not None:
        print(f"  exon gain gamma_exon = {out['exon_gain']:.3f}")
    if out["cov_coef"] is not None:
        print(f"  cov level coef [exon, intron] = {out['cov_coef'][0]:+.3f}, {out['cov_coef'][1]:+.3f}")
    if out["intron_cov"] is not None:
        print(f"  intron level cov [c_w, c_len] = {out['intron_cov'][0]:+.3f}, {out['intron_cov'][1]:+.3f}")
    if out["level_delta"] is not None:   # 学到的水平校正,内含子一行、外显子一行 / learned level offsets
        nb = len(LEVEL_EDGES) + 1
        names = [f"<{LEVEL_EDGES[0]}"] + [f"{LEVEL_EDGES[i - 1]}-{LEVEL_EDGES[i]}" for i in range(1, nb - 1)] + [f">={LEVEL_EDGES[-1]}"]
        for lab, off in (("intron", 0), ("exon", nb)):
            print(f"  level offsets {lab:6s}: " + "  ".join(f"{n}={d:+.2f}" for n, d in zip(names, out["level_delta"][off:off + nb])))
    print(f"  F2(远端分歧应为 0): far_divergence = {ev['far_divergence']}, "
          f"fires = {ev['F2_fires']}")
    print(f"产物: {run}/run_manifest.json  best.pt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
