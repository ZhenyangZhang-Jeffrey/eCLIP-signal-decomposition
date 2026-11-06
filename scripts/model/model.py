from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["NEG_INF", "LEVEL_EDGES", "TrunkSpec", "ChannelNorm", "Trunk", "segment_logsumexp",
           "segment_normalise", "multinomial_nll", "BaselineSpec", "BaselineDecomp"]


NEG_INF = -1e9

# 水平校正项的距离箱边界(到最近接缝的距离,nt):[0,25) [25,50) [50,100) [100,200) [200,500) [500,1000) [1000,5000) [5000,inf)
# Distance-bin edges (nt to the nearest junction) for the mixing-layer level offsets
LEVEL_EDGES = (25, 50, 100, 200, 500, 1000, 5000)

@dataclass
class TrunkSpec:
    channels: int = 64
    stem_kernel: int = 19
    n_fixed: int = 2
    fixed_kernel: int = 7
    n_dilated: int = 5
    dilated_kernel: int = 7
    dropout: float = 0.0
    in_channels: int = 4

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
        self.stem = nn.Conv1d(spec.in_channels, c, spec.stem_kernel,
                              padding=spec.stem_kernel // 2)
        self.fixed = nn.ModuleList([nn.Conv1d(c, c, spec.fixed_kernel,
                                              padding=spec.fixed_kernel // 2)
                                    for _ in range(spec.n_fixed)])
        self.dil = nn.ModuleList([nn.Conv1d(c, c, spec.dilated_kernel, dilation=2 ** k,
                                            padding=(spec.dilated_kernel // 2) * 2 ** k)
                                  for k in range(spec.n_dilated)])
        self.norm = nn.ModuleList([ChannelNorm(c)
                                   for _ in range(spec.n_fixed + spec.n_dilated)])
        self.head = nn.Conv1d(c, 1, 1)
        self.drop = nn.Dropout(spec.dropout) if spec.dropout > 0 else nn.Identity()

    def forward(self, x):
        h = F.gelu(self.stem(x))
        for i, conv in enumerate(list(self.fixed) + list(self.dil)):
            h = h + self.drop(F.gelu(self.norm[i](conv(h))))
        return self.head(h).squeeze(1)


# 按段求logsumexp / Log-sum-exp within each segment
def segment_logsumexp(x: torch.Tensor, seg: torch.Tensor, n_seg: int,
                      valid: torch.Tensor) -> torch.Tensor:
    B, L = x.shape
    xm = torch.where(valid, x, torch.full_like(x, NEG_INF))
    idx = torch.where(valid, seg, torch.zeros_like(seg))
    mx = xm.new_full((B, n_seg), NEG_INF)
    mx = mx.scatter_reduce(1, idx, xm, reduce="amax", include_self=True)
    gathered = mx.gather(1, seg)
    ex = torch.where(valid, torch.exp(xm - gathered), torch.zeros_like(x))
    tot = torch.zeros_like(mx).scatter_add(1, idx, ex)
    return mx + torch.log(tot.clamp_min(1e-30))


# 段内归一化成log概率 / Normalise to log-probabilities per segment
def segment_normalise(log_lam: torch.Tensor, seg: torch.Tensor, n_seg: int,
                      valid: torch.Tensor) -> torch.Tensor:
    lse = segment_logsumexp(log_lam, seg, n_seg, valid)
    out = log_lam - lse.gather(1, seg)
    return torch.where(valid, out, torch.full_like(out, NEG_INF))


# 计算多项分布负对数似然 / Multinomial negative log-likelihood
def multinomial_nll(counts: torch.Tensor, log_p: torch.Tensor,
                    valid: torch.Tensor) -> torch.Tensor:
    c = torch.where(valid, counts, torch.zeros_like(counts))
    lp = torch.where(valid, log_p, torch.zeros_like(log_p))
    return -(c * lp).sum(dim=1)


@dataclass
class BaselineSpec:
    trunk: TrunkSpec = field(default_factory=lambda: TrunkSpec(in_channels=6))
    log2_s_init: float = 0.0
    label_weight: float = 0.0
    beta_init: float = 0.353
    beta_trainable: bool = True
    # 统一混合方程:λ = s·w^β·f_pre + (1-w)^β·f_mat,外显子和内含子同一形式,不再除以 s·w^β+(1-w)^β;q 不变
    # Unified mixing: same form for exons and introns, no per-position denominator; q is unchanged
    unified_mix: bool = False
    # 段总量项的权重:每个基因的各段交联总数 ~ 多项(各段 Σλ 的占比);0 = 不加(旧行为)
    # Weight of the segment-total term (per gene, segment totals ~ Multinomial(share of Σλ)); 0 = off
    seg_total_weight: float = 0.0
    # 混合层的内含子长度项:log λ_pre 加 c_len·(log10 内含子长度 − 3),只在 unified_mix 下可用;None = 不加
    # Length term in the mixing layer: log λ_pre += c_len·(log10 intron length − 3); unified_mix only; None = off
    len_coef_init: float | None = None
    len_coef_trainable: bool = True
    # 标记似然的检出偏移 δ(按到 5'ss 的距离箱),固定不学。来自 SMInput 的配对内含子
    # MH log-OR(scripts/analysis/label_detection_offset.py)。None = 不加(旧行为)。
    # Fixed per-distance-bin detection offset on the label logit; None = off.
    label_delta: tuple | None = None
    # 混合层的水平校正项(2026-11-04,阶段 9):按(外显子/内含子)×(到最近接缝的距离箱)各一个可学的偏移 δ,
    # 同时加到 pre 和 mature 两项的 log λ 上。两项同加一个数,q 不变,只改段与段之间的水平。False = 不加(旧行为)。
    # Level offsets in the mixing layer: one learned offset per (exon/intron) x (distance-to-junction bin), added to
    # both terms, so q is unchanged and only the level between segments moves. False = off (old behaviour).
    level_offsets: bool = False
    # 外显子增益 γ_exon(2026-11-04,阶段 9):外显子位置上两支的 log f 都乘以 γ = exp(g),g 可学、初值 0;内含子保持 γ = 1。
    # γ < 1 把外显子上的峰压平。诊断发现校正了水平之后外显子的强峰仍被高估(预测越高高估越多),常数偏移修不了。
    # Exon gain: log f of both branches at exon positions is multiplied by gamma = exp(g), learned, init 0; introns keep 1.
    # gamma < 1 flattens exon peaks; the residual exon over-prediction grows with the predicted value, which an offset cannot fix.
    exon_gain: bool = False
    # 位置分辨的 RNA-seq 丰度轨道(2026-11-05,阶段 10;数据集要有 cov,见 prep_data.py pack --cov-dir)。
    # cov_channel:轨道作为主干的第 7 个输入通道;cov_level:混合层加 c[外显子/内含子]·轨道,两项同加,q 不变。
    # Position-resolved RNA-seq abundance track: an extra trunk input channel (cov_channel) and/or a level term
    # c[exon/intron]*track on both terms (cov_level, q unchanged). Needs `cov` in the dataset.
    cov_channel: bool = False
    cov_level: bool = False
    # 内含子水平协变项(2026-11-05,阶段 10):内含子位置加 c_w·log w + c_len·(log10 内含子长度 − 3),两项同加。
    # 内含子位置 λ_mat = 0,所以 q 不变,只改内含子段总量随 w 和长度的变化(固定的 β 对标记是对的,对段总量可能不够陡)。
    # Intron-level covariates c_w*log w + c_len*log-length at intron positions on both terms; q unchanged there.
    intron_level_cov: bool = False


# pre/mature信号分解模型 / Pre/mature signal decomposition model
class BaselineDecomp(nn.Module):

    def __init__(self, spec: BaselineSpec | None = None):
        super().__init__()
        self.spec = spec or BaselineSpec()
        self.trunk = Trunk(self.spec.trunk)
        self.log_s = nn.Parameter(torch.tensor(self.spec.log2_s_init * 0.6931471805599453))
        ld = self.spec.label_delta
        # persistent=False:δ 不进 state_dict,所以带/不带 δ 的 checkpoint 可以互相加载
        # (validation/ 里的脚本加载旧 best.pt 不会因 shape 不同而失败);δ 的值记在 run_manifest.json
        self.register_buffer("label_delta",
                             torch.tensor(list(ld) if ld else [0.0], dtype=torch.float32),
                             persistent=False)
        self.beta = nn.Parameter(torch.tensor(float(self.spec.beta_init)),
                                 requires_grad=bool(self.spec.beta_trainable))
        if self.spec.len_coef_init is not None:   # 只在开启时才有这个参数,旧 checkpoint 照常加载 / parameter exists only when enabled
            if not self.spec.unified_mix:
                raise ValueError("len_coef 需要 unified_mix=True / len_coef requires the unified mixing equation")
            self.len_coef = nn.Parameter(torch.tensor(float(self.spec.len_coef_init)),
                                         requires_grad=bool(self.spec.len_coef_trainable))
        if self.spec.level_offsets:   # 只在开启时才有这个参数,旧 checkpoint 照常加载 / parameter exists only when enabled
            self.register_buffer("level_edges", torch.tensor(LEVEL_EDGES, dtype=torch.float32), persistent=False)
            self.level_delta = nn.Parameter(torch.zeros(2 * (len(LEVEL_EDGES) + 1)))   # 前半内含子、后半外显子 / introns first, then exons
        if self.spec.exon_gain:
            self.exon_log_gain = nn.Parameter(torch.zeros(()))
        if self.spec.cov_level:        # [外显子, 内含子] 的轨道系数 / track coefficients [exon, intron]
            self.cov_coef = nn.Parameter(torch.zeros(2))
        if self.spec.intron_level_cov:  # [c_w, c_len]
            self.intron_cov = nn.Parameter(torch.zeros(2))
        for m in self.modules():
            if isinstance(m, (nn.GroupNorm, nn.BatchNorm1d, nn.LayerNorm)) \
                    and not isinstance(m, ChannelNorm):
                if not any(m is c.ln for c in self.modules() if isinstance(c, ChannelNorm)):
                    raise TypeError(
                        f"Cross-position normalisation {type(m).__name__} found in the trunk "
                        f"(violates C1): it makes the receptive field the whole sequence, "
                        f"so the shared f_theta constraint becomes vacuous")

    @property
    
    def receptive_radius(self) -> int:
        return self.spec.trunk.receptive_radius()

    # 算两支log f并对齐坐标 / Compute both branches' log f in genome coordinates
    def branch_logf(self, batch):
        x_pre, x_mat = batch["x_pre"], batch["x_mat"]
        if self.spec.cov_channel:   # 丰度轨道作为第 7 个输入通道,成熟支按坐标映射取同一轨道 / track as an extra channel on both branches
            cov = batch["cov"]
            x_pre = torch.cat([x_pre, cov[:, None, :]], 1)
            cov_ext = torch.cat([cov, cov.new_zeros(cov.shape[0], 1)], 1)
            idx = torch.where(batch["mat_valid"], batch["mat_index"], torch.full_like(batch["mat_index"], cov.shape[1]))
            x_mat = torch.cat([x_mat, cov_ext.gather(1, idx)[:, None, :]], 1)
        logf_pre = self.trunk(x_pre)
        logf_t = self.trunk(x_mat)
        B, L = logf_pre.shape
        ok = batch["mat_valid"]
        dump = torch.full_like(batch["mat_index"], L)
        idx = torch.where(ok, batch["mat_index"], dump)
        src = torch.where(ok, logf_t, torch.full_like(logf_t, NEG_INF))
        out = logf_pre.new_full((B, L + 1), NEG_INF).scatter(1, idx, src)
        return logf_pre, out[:, :L]

    # 每个位置的水平偏移 δ[(内含子/外显子) × 距离箱] / Per-position level offset
    def level_offset(self, batch):
        nb = self.level_edges.numel() + 1
        db = torch.bucketize(batch["d_junc"].to(self.level_edges.dtype), self.level_edges, right=True)   # 0..nb-1
        return self.level_delta[batch["is_exon"].long() * nb + db]

    # 混合两支并算出p和q / Mix the branches and compute p and q
    def forward(self, batch) -> dict:
        logf_pre, logf_mat = self.branch_logf(batch)
        if self.spec.exon_gain:   # 外显子位置两支同乘 γ / both branches scaled by gamma at exon positions (mature positions are all exonic)
            g = torch.exp(self.exon_log_gain)
            logf_pre = torch.where(batch["is_exon"], g * logf_pre, logf_pre)
            logf_mat = torch.where(logf_mat > NEG_INF / 2, g * logf_mat, logf_mat)
        a_pre = batch["a_pre"].clamp_min(0)
        a_mat = batch["a_mat"].clamp_min(0)
        la_pre = torch.log(a_pre.clamp_min(1e-12))
        la_mat = torch.log(a_mat.clamp_min(1e-12))

        if self.spec.unified_mix:   # 统一形式 / unified form: log λ_pre = log s + β log w + log f_pre, log λ_mat = β log(1-w) + log f_mat
            t_pre = self.log_s + self.beta * la_pre + logf_pre
            if self.spec.len_coef_init is not None:   # s 随内含子长度变 / s depends on the intron length
                t_pre = t_pre + self.len_coef * batch["len_mix"]
            t_mat = self.beta * la_mat + logf_mat
        else:                       # 旧形式:外显子按 w_eff 归一化,内含子 s·w·f_pre / old form: exons via w_eff, introns s·w·f_pre
            both = (a_pre > 0) & (a_mat > 0)
            logit_eff = self.log_s + self.beta * (la_pre - la_mat)
            log_wp = -torch.nn.functional.softplus(-logit_eff)
            log_wm = -torch.nn.functional.softplus(logit_eff)
            t_pre = torch.where(both, log_wp, la_pre + self.log_s) + logf_pre
            t_mat = torch.where(both, log_wm, la_mat) + logf_mat
        if self.spec.level_offsets:   # 水平校正:两项同加,q 不变 / level offset on both terms, q unchanged
            d = self.level_offset(batch)
            t_pre, t_mat = t_pre + d, t_mat + d
        if self.spec.cov_level:       # 丰度轨道的水平项:两项同加,q 不变 / abundance-track level term on both terms, q unchanged
            cv = torch.where(batch["is_exon"], self.cov_coef[0], self.cov_coef[1]) * batch["cov"]
            t_pre, t_mat = t_pre + cv, t_mat + cv
        if self.spec.intron_level_cov:   # 内含子水平协变项(内含子位置 λ_mat = 0,q 不变)/ intron-level covariates, q unchanged
            ic = self.intron_cov[0] * la_pre + self.intron_cov[1] * batch["len_mix"]
            ic = torch.where(batch["is_exon"], torch.zeros_like(ic), ic)
            t_pre, t_mat = t_pre + ic, t_mat + ic
        t_pre = torch.where(a_pre > 0, t_pre, torch.full_like(t_pre, NEG_INF))
        t_mat = torch.where(a_mat > 0, t_mat, torch.full_like(t_mat, NEG_INF))
        log_lam = torch.logaddexp(t_pre, t_mat)

        valid = batch["valid"]
        log_seg = segment_logsumexp(log_lam, batch["seg"], batch["n_seg"], valid)   # (B, n_seg) 每段 Σλ 的 log / log of per-segment Σλ
        log_p = log_lam - log_seg.gather(1, batch["seg"])
        log_p = torch.where(valid, log_p, torch.full_like(log_p, NEG_INF))

        log_q = t_pre - log_lam
        q = torch.where(valid & (log_lam > NEG_INF / 2), torch.exp(log_q),
                        torch.zeros_like(log_q))
        return dict(logf_pre=logf_pre, logf_mat=logf_mat,
                    log_lam=log_lam, log_p=log_p, q=q, log_seg=log_seg)

    # 段总量项:每个基因,各段交联总数 ~ 多项(各段 Σλ 占全基因 Σλ 的比例);段内项 + 这一项 = 全基因多项似然
    # Segment-total term: per gene, segment totals ~ Multinomial(share of Σλ); within-segment + this = whole-gene multinomial
    def seg_total_nll(self, batch, out) -> torch.Tensor:
        ls = out["log_seg"]
        present = ls > NEG_INF / 2
        gene = torch.logsumexp(torch.where(present, ls, torch.full_like(ls, NEG_INF)), dim=1, keepdim=True)
        log_pi = torch.where(present, ls - gene, torch.zeros_like(ls))
        c = torch.where(batch["valid"], batch["c_obs"], torch.zeros_like(batch["c_obs"]))
        N = torch.zeros_like(ls).scatter_add(1, batch["seg"], c)
        return -(N * log_pi).sum(dim=1)

    # 计算标记读段二项损失 / Binomial loss on species-labelled reads
    def label_nll(self, batch, out) -> torch.Tensor:
        q = out["q"].clamp(1e-6, 1.0 - 1e-6)
        bi, pos = batch["lab_bi"], batch["lab_pos"]
        if bi.numel() == 0:
            return q.new_zeros(q.shape[0])
        qi = q[bi, pos]
        # 标记层看到的不是 q,而是 q 经检出几何扭曲后的量:
        #   logit P(标记为 pre) = logit q + δ(距离箱)
        # δ 固定(来自 SMInput),所以梯度仍只进 q。dbin = -1(旧数据集)-> 不加。
        # The label layer sees q distorted by detection geometry; delta is fixed.
        db = batch.get("lab_dbin")
        if db is not None and db.numel() and self.label_delta.numel() > 1:
            d = self.label_delta[db.clamp_min(0)] * (db >= 0).to(q.dtype)
            qi = torch.sigmoid(torch.logit(qi) + d).clamp(1e-6, 1.0 - 1e-6)
        npre = batch["lab_pre"].to(q.dtype)
        nmat = (batch["lab_n"] - batch["lab_pre"]).to(q.dtype)
        nll_i = -(npre * torch.log(qi) + nmat * torch.log1p(-qi))
        out_v = q.new_zeros(q.shape[0])
        return out_v.index_add(0, bi, nll_i)

    def nll_terms(self, batch, out) -> dict:
        return dict(count=multinomial_nll(batch["c_obs"], out["log_p"], batch["valid"]),
                    label=self.label_nll(batch, out),
                    seg_total=self.seg_total_nll(batch, out))

    def nll(self, batch, out) -> torch.Tensor:
        t = self.nll_terms(batch, out)
        return (t["count"] + self.spec.label_weight * t["label"]
                + self.spec.seg_total_weight * t["seg_total"])
