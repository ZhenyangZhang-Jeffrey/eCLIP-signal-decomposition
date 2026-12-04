#!/usr/bin/env python
# 模型。两种都用同一个卷积主干,只是"混合层"不同,训练时用 --model 选:
#   mine        我的模型:  λ_pre(x) = s·w(x)^β·f_pre(x)·e^δ,λ_mat(x) = (1−w(x))^β·f_mat(x)·e^δ,相加后在整个基因上归一。
#               s、β 是固定的两个数(从 SMInput 的接缝读段量出来,见 prep.py 的 mixing.json);基因总数训练完以后另外拟合。
#   direct      导师的模型:前体、成熟各自 softmax 成和为 1 的形状 p_i、p_e,再乘各自的总量
#               A_i = c_i·TPM_i·(L_i+L_e) + b,A_e = c_e·TPM_e·L_e + b,相加;总数 = A_i + A_e,和形状一起训练。
# 共用的部分:主干(同一个网络读两次:整个基因的序列 -> f_pre;外显子拼起来的序列 -> f_mat)、外显子增益、16 个水平校正、
#   形状损失(段内 + 段间 = 整个基因的多项分布)、接缝读段损失。
# 约束:主干里不能有任何跨位置的操作(每个位置的输出只依赖左右各 R nt),否则两支在远离接缝处不再相同。
# Two models on one shared trunk, differing only in the mixing layer (see above); shared: trunk read twice (gene sequence ->
#   f_pre, spliced sequence -> f_mat), exon gain, level offsets, shape loss (within + between segments) and junction-read loss.
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG_INF = -1e9
# 水平校正的距离箱(到最近接缝的距离,nt)/ distance bins (nt to the nearest junction) of the level offsets
LEVEL_EDGES = (25, 50, 100, 200, 500, 1000, 5000)
TPM_EPS = 0.03                        # 取 log 前加在 TPM 上的小数 / pseudo-count on TPM
TOTAL_NAMES = ("log sum of lambda", "log exon TPM", "log intron TPM", "log usable exon positions", "log usable intron positions")


@dataclass
class TrunkSpec:
    channels: int = 64
    stem_kernel: int = 19
    n_fixed: int = 2
    fixed_kernel: int = 7
    n_dilated: int = 7
    dilated_kernel: int = 7
    dropout: float = 0.2
    in_channels: int = 5              # ACGT + RNA-seq 逐位置轨道 / ACGT + the RNA-seq track

    # 算感受半径 / Sum layer widths into the receptive radius
    def receptive_radius(self) -> int:
        w = self.stem_kernel
        w += self.n_fixed * (self.fixed_kernel - 1)
        for k in range(self.n_dilated):
            w += (self.dilated_kernel - 1) * (2 ** k)
        assert w % 2 == 1, "全宽应为奇数,否则中心位置无定义"
        return (w - 1) // 2

# ChannelNorm防止模型看到全局信息
class ChannelNorm(nn.Module):

    def __init__(self, c: int):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x):
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class Trunk(nn.Module):
    def __init__(self, spec: TrunkSpec):
        super().__init__()
        self.spec = spec
        c = spec.channels
        self.stem = nn.Conv1d(spec.in_channels, c, spec.stem_kernel, padding=spec.stem_kernel // 2)
        self.fixed = nn.ModuleList([nn.Conv1d(c, c, spec.fixed_kernel, padding=spec.fixed_kernel // 2) for _ in range(spec.n_fixed)])
        self.dil = nn.ModuleList([nn.Conv1d(c, c, spec.dilated_kernel, dilation=2 ** k, padding=(spec.dilated_kernel // 2) * 2 ** k)
                                  for k in range(spec.n_dilated)])
        self.norm = nn.ModuleList([ChannelNorm(c) for _ in range(spec.n_fixed + spec.n_dilated)])
        self.head = nn.Conv1d(c, 1, 1)
        self.drop = nn.Dropout(spec.dropout) if spec.dropout > 0 else nn.Identity()

    def forward(self, x):
        h = F.gelu(self.stem(x))
        for i, conv in enumerate(list(self.fixed) + list(self.dil)):   # 残差块 / residual blocks
            h = h + self.drop(F.gelu(self.norm[i](conv(h))))
        return self.head(h).squeeze(1)


# 按段求 logsumexp / log-sum-exp within each segment
def segment_logsumexp(x, seg, n_seg, valid):
    xm = torch.where(valid, x, torch.full_like(x, NEG_INF))
    idx = torch.where(valid, seg, torch.zeros_like(seg))
    mx = xm.new_full((x.shape[0], n_seg), NEG_INF).scatter_reduce(1, idx, xm, reduce="amax", include_self=True)
    ex = torch.where(valid, torch.exp(xm - mx.gather(1, seg)), torch.zeros_like(x))
    tot = torch.zeros_like(mx).scatter_add(1, idx, ex)
    return mx + torch.log(tot.clamp_min(1e-30))


# 负二项分布的负对数似然:n 观测总数,eta = log 均值 / NB negative log-likelihood (mean exp(eta), size exp(log_size))
def nb_nll(n, eta, log_size):
    lm = torch.logaddexp(log_size, eta)
    r = torch.exp(log_size)
    return -(torch.lgamma(n + r) - torch.lgamma(r) - torch.lgamma(n + 1.0) + r * (log_size - lm) + n * (eta - lm))


class Decomp(nn.Module):
    """两种模型共用的部分;子类只实现 mix()。/ Shared part of both models; subclasses implement mix()."""

    def __init__(self, mixing: dict, trunk: TrunkSpec | None = None):
        super().__init__()
        self.trunk = Trunk(trunk or TrunkSpec())
        ld = mixing.get("label_delta")
        # 接缝读段的检出校正(按到接缝的距离分档),固定不学 / fixed detection offsets of the junction-read labels
        self.register_buffer("label_delta", torch.tensor(list(ld) if ld else [0.0], dtype=torch.float32), persistent=False)
        self.register_buffer("level_edges", torch.tensor(LEVEL_EDGES, dtype=torch.float32), persistent=False)
        self.level_delta = nn.Parameter(torch.zeros(2 * (len(LEVEL_EDGES) + 1)))   # 水平校正:前半内含子、后半外显子 / introns first, then exons
        self.exon_log_gain = nn.Parameter(torch.zeros(()))                       # 外显子增益 γ = exp(·) / exon gain

    @property
    def receptive_radius(self) -> int:
        return self.trunk.spec.receptive_radius()

    # 两支的 log f,对齐到基因坐标。RNA-seq 轨道接在 ACGT 后面;成熟支按坐标映射取外显子位置上的同一条轨道。
    # log f of both branches in gene coordinates; the mature branch takes the RNA-seq track at the exon positions through the map
    def branch_logf(self, batch):
        tr = batch["cov"][:, None, :]
        x_pre = torch.cat([batch["x_pre"], tr], 1)
        tr_ext = torch.cat([tr, tr.new_zeros(tr.shape[0], 1, 1)], 2)             # 末尾多一格 0,给补齐位置用 / one zero slot for padding
        idx = torch.where(batch["mat_valid"], batch["mat_index"], torch.full_like(batch["mat_index"], tr.shape[2]))
        x_mat = torch.cat([batch["x_mat"], tr_ext.gather(2, idx[:, None, :])], 1)
        logf_pre, logf_t = self.trunk(x_pre), self.trunk(x_mat)
        B, L = logf_pre.shape
        src = torch.where(batch["mat_valid"], logf_t, torch.full_like(logf_t, NEG_INF))
        out = logf_pre.new_full((B, L + 1), NEG_INF).scatter(1, idx, src)
        return logf_pre, out[:, :L]

    def level_offset(self, batch):                                              # 每个位置的水平校正 δ / per-position level offset
        nb = self.level_edges.numel() + 1
        db = torch.bucketize(batch["d_junc"].to(self.level_edges.dtype), self.level_edges, right=True)
        return self.level_delta[batch["is_exon"].long() * nb + db]

    def forward(self, batch) -> dict:
        logf_pre, logf_mat = self.branch_logf(batch)
        g = torch.exp(self.exon_log_gain)                                        # 外显子位置两支同乘 γ / both branches scaled at exon positions
        logf_pre = torch.where(batch["is_exon"], g * logf_pre, logf_pre)
        logf_mat = torch.where(logf_mat > NEG_INF / 2, g * logf_mat, logf_mat)
        t_pre, t_mat, log_total = self.mix(batch, logf_pre, logf_mat, self.level_offset(batch))
        log_lam = torch.logaddexp(t_pre, t_mat)
        valid = batch["valid"]
        log_seg = segment_logsumexp(log_lam, batch["seg"], batch["n_seg"], valid)   # 每段 Σλ 的 log / log of per-segment sums
        log_p = torch.where(valid, log_lam - log_seg.gather(1, batch["seg"]), torch.full_like(log_lam, NEG_INF))
        q = torch.where(valid & (log_lam > NEG_INF / 2), torch.exp(t_pre - log_lam), torch.zeros_like(log_lam))
        out = dict(logf_pre=logf_pre, logf_mat=logf_mat, log_lam=log_lam, log_p=log_p, q=q, log_seg=log_seg)
        if log_total is None:                                                    # mine:总数 = 训练后拟合的回归(没拟合时系数是 0)
            log_total = self.total_bias + self.total_features(batch, log_lam).to(self.total_coef.dtype) @ self.total_coef
        out["log_total"] = log_total
        return out

    # 总数回归的 5 个特征:log Σλ、log 外显子 TPM、log 内含子 TPM、log 可用外显子位置数、log 可用内含子位置数
    # the five features of the total regression
    @staticmethod
    def total_features(batch, log_lam):
        v, ex = batch["valid"], batch["is_exon"]
        ll = log_lam.double()
        tpm = batch["tpm"].double()                                              # (B, 2):内含子 TPM、外显子 TPM / intron TPM, exon TPM
        return torch.stack([torch.logsumexp(torch.where(v, ll, torch.full_like(ll, NEG_INF)), 1),
                            torch.log(tpm[:, 1] + TPM_EPS), torch.log(tpm[:, 0] + TPM_EPS),
                            torch.log((v & ex).sum(1).double() + 1.0), torch.log((v & ~ex).sum(1).double() + 1.0)], 1)

    # ---- 损失 / losses(每个基因一个值 / one value per gene)----
    def loss_terms(self, batch, out) -> dict:
        valid, c = batch["valid"], torch.where(batch["valid"], batch["c_obs"], torch.zeros_like(batch["c_obs"]))
        count = -(c * torch.where(valid, out["log_p"], torch.zeros_like(out["log_p"]))).sum(1)   # 段内形状 / shape within segments
        ls = out["log_seg"]                                                      # 段间分配 / allocation between segments
        present = ls > NEG_INF / 2
        gene = torch.logsumexp(torch.where(present, ls, torch.full_like(ls, NEG_INF)), dim=1, keepdim=True)
        N = torch.zeros_like(ls).scatter_add(1, batch["seg"], c)
        seg_total = -(N * torch.where(present, ls - gene, torch.zeros_like(ls))).sum(1)
        return dict(count=count, seg_total=seg_total, label=self.label_nll(batch, out), total=self.total_loss(batch, out))

    # 接缝读段的二项损失:logit P(读段来自前体) = logit q + 检出校正 / binomial loss on junction reads
    def label_nll(self, batch, out):
        q = out["q"].clamp(1e-6, 1.0 - 1e-6)
        bi, pos = batch["lab_bi"], batch["lab_pos"]
        if bi.numel() == 0:
            return q.new_zeros(q.shape[0])
        qi, db = q[bi, pos], batch["lab_dbin"]
        if self.label_delta.numel() > 1:
            qi = torch.sigmoid(torch.logit(qi) + self.label_delta[db.clamp_min(0)] * (db >= 0).to(q.dtype)).clamp(1e-6, 1.0 - 1e-6)
        npre, nmat = batch["lab_pre"].to(q.dtype), (batch["lab_n"] - batch["lab_pre"]).to(q.dtype)
        return q.new_zeros(q.shape[0]).index_add(0, bi, -(npre * torch.log(qi) + nmat * torch.log1p(-qi)))

    def total_loss(self, batch, out):                                            # 只有导师的模型在训练里管总数 / only the supervisor's model trains the total
        return out["log_p"].new_zeros(out["log_p"].shape[0])


class Mine(Decomp):
    """我的模型:丰度(s·w^β、(1−w)^β)乘得分,相加后归一。/ abundance (s·w^beta, (1-w)^beta) times score, summed, then normalised."""

    def __init__(self, mixing: dict, trunk: TrunkSpec | None = None):
        super().__init__(mixing, trunk)
        self.register_buffer("log_s", torch.tensor(float(mixing["log2_s"]) * math.log(2.0)))
        self.register_buffer("beta", torch.tensor(float(mixing["beta"])))
        # 总数回归(训练后由 train.py 拟合并写进来)/ total regression, fitted after training by train.py
        self.register_buffer("total_coef", torch.zeros(len(TOTAL_NAMES), dtype=torch.float64))
        self.register_buffer("total_bias", torch.zeros((), dtype=torch.float64))
        self.register_buffer("total_log_size", torch.zeros((), dtype=torch.float64))

    def mix(self, batch, logf_pre, logf_mat, d):
        a_pre, a_mat = batch["a_pre"].clamp_min(0), batch["a_mat"].clamp_min(0)
        t_pre = self.log_s + self.beta * torch.log(a_pre.clamp_min(1e-12)) + logf_pre + d
        t_mat = self.beta * torch.log(a_mat.clamp_min(1e-12)) + logf_mat + d
        t_pre = torch.where(a_pre > 0, t_pre, torch.full_like(t_pre, NEG_INF))
        t_mat = torch.where(a_mat > 0, t_mat, torch.full_like(t_mat, NEG_INF))
        return t_pre, t_mat, None


class Direct(Decomp):
    """导师的模型:两种分子各自 softmax,再按 TPM x 长度 x 常数 + b 加权。三个常数写成 k、r、b0:c_e = k,c_i = k·r,b = k·b0;
    形状和拆分只取决于 r、b0,k 只由总数那一项(log 的均方误差)决定。
    One softmax per species, weighted by TPM x length x constant + b; constants as k, r, b0 with c_e = k, c_i = k r, b = k b0."""

    TOTAL_WEIGHT = 1.0

    def __init__(self, mixing: dict, trunk: TrunkSpec | None = None):
        super().__init__(mixing, trunk)
        c = mixing.get("direct_init") or dict(c_i=0.0152, c_e=0.000698, b=0.755)   # 起点:只按总数拟合的值(train.py 现算)/ starting point
        self.log_k = nn.Parameter(torch.tensor(math.log(c["c_e"])))
        self.log_r = nn.Parameter(torch.tensor(math.log(c["c_i"] / c["c_e"])))
        self.log_b0 = nn.Parameter(torch.tensor(math.log(c["b"] / c["c_e"])))

    def constants(self) -> dict:
        k, r, b0 = (float(torch.exp(x.detach())) for x in (self.log_k, self.log_r, self.log_b0))
        return dict(c_i=k * r, c_e=k, b=k * b0)

    def mix(self, batch, logf_pre, logf_mat, d):
        valid, ex = batch["valid"], batch["is_exon"]
        m_pre, m_mat = valid & (batch["a_pre"] > 0), valid & (batch["a_mat"] > 0)   # 这个位置有没有前体 / 成熟 / where each species exists
        neg = torch.full_like(logf_pre, NEG_INF)
        l_pre, l_mat = torch.where(m_pre, logf_pre + d, neg), torch.where(m_mat, logf_mat + d, neg)
        lp_i = l_pre - torch.logsumexp(l_pre, 1, keepdim=True)                   # log p_i:前体的形状,和为 1 / pre profile
        lp_e = l_mat - torch.logsumexp(l_mat, 1, keepdim=True)                   # log p_e:成熟的形状,和为 1 / mature profile
        dt = self.log_k.dtype
        tpm, n_ex, n_in = batch["tpm"].to(dt), (valid & ex).sum(1).to(dt), (valid & ~ex).sum(1).to(dt)
        k, r, b0 = torch.exp(self.log_k), torch.exp(self.log_r), torch.exp(self.log_b0)
        A_i = k * (r * tpm[:, 0] * (n_in + n_ex) + b0)                           # 前体的总量 / pre total
        A_e = torch.where(m_mat.any(1), k * (tpm[:, 1] * n_ex + b0), torch.zeros_like(A_i))   # 成熟的总量 / mature total
        t_pre = torch.where(m_pre, torch.log(A_i)[:, None].to(lp_i.dtype) + lp_i, neg)
        t_mat = torch.where(m_mat, torch.log(A_e.clamp_min(1e-30))[:, None].to(lp_e.dtype) + lp_e, neg)
        return t_pre, t_mat, torch.log(A_i + A_e)

    def total_loss(self, batch, out):                                            # 纸上的 MSE(log 预测总数 − log 实测总数),只在训练时加
        if not self.training:
            return super().total_loss(batch, out)
        n = torch.where(batch["valid"], batch["c_obs"], torch.zeros_like(batch["c_obs"])).sum(1)
        return self.TOTAL_WEIGHT * (out["log_total"].to(n.dtype) - torch.log(n + 1.0)) ** 2


def build(name: str, mixing: dict) -> Decomp:
    return {"mine": Mine, "direct": Direct}[name](mixing)


# 几个种子的集成:λ 在线性尺度上取平均,q 按 λ 加权平均,总数取成员预测的平均 / ensemble of seeds
def ensemble_forward(models, batch) -> dict:
    outs = [m(batch) for m in models]
    if len(outs) == 1:
        return outs[0]
    ll = torch.stack([o["log_lam"] for o in outs])
    shift = ll.amax(0)
    rel = torch.exp((ll - shift).clamp(min=-80))
    lam_rel = rel.mean(0)
    q = (torch.stack([o["q"] for o in outs]) * rel).mean(0) / lam_rel.clamp_min(1e-30)
    log_lam = torch.where(shift > NEG_INF / 2, torch.log(lam_rel.clamp_min(1e-30)) + shift, torch.full_like(shift, NEG_INF))
    valid = batch["valid"]
    log_seg = segment_logsumexp(log_lam, batch["seg"], batch["n_seg"], valid)
    log_p = torch.where(valid, log_lam - log_seg.gather(1, batch["seg"]), torch.full_like(log_lam, NEG_INF))
    q = torch.where(valid & (log_lam > NEG_INF / 2), q, torch.zeros_like(q))
    log_total = torch.logsumexp(torch.stack([o["log_total"].double() for o in outs]), 0) - math.log(len(outs))
    return dict(log_lam=log_lam, log_p=log_p, q=q, log_seg=log_seg, log_total=log_total,
                logf_pre=torch.stack([o["logf_pre"] for o in outs]).mean(0), logf_mat=torch.stack([o["logf_mat"] for o in outs]).mean(0))
