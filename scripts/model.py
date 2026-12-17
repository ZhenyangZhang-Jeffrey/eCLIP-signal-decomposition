#!/usr/bin/env python
# Two models on one shared convolutional trunk; they differ only in the mixing layer (--model):
#   mixing  lam_pre(x) = s * w(x)^beta * f_pre(x) * e^delta,  lam_mat(x) = (1 - w(x))^beta * f_mat(x) * e^delta,
#           summed and normalised over the gene. s and beta are fixed (measured on SMInput junction reads, see prep.py);
#           the gene total is fitted after training.
#   direct  one softmax per species (p_i, p_e), each times its total A_i = c_i * TPM_i * (L_i + L_e) + b,
#           A_e = c_e * TPM_e * L_e + b; the total A_i + A_e is trained together with the shape.
# Shared: the trunk reads the gene sequence (-> f_pre) and the spliced sequence (-> f_mat); exon gain, level offsets,
# shape loss (multinomial over the gene, within + between segments), junction-read loss.
# The trunk must not contain any cross-position operation (an output depends on +-R nt only); otherwise the two
# branches would differ away from junctions.
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG_INF = -1e9
# distance bins (nt to the nearest junction) of the level offsets
LEVEL_EDGES = (25, 50, 100, 200, 500, 1000, 5000)
TPM_EPS = 0.03                        # pseudo-count on TPM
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
    in_channels: int = 5              # ACGT + the RNA-seq track

    def receptive_radius(self) -> int:
        w = self.stem_kernel
        w += self.n_fixed * (self.fixed_kernel - 1)
        for k in range(self.n_dilated):
            w += (self.dilated_kernel - 1) * (2 ** k)
        assert w % 2 == 1, "the full width must be odd, otherwise the centre position is undefined"
        return (w - 1) // 2

# ChannelNorm keeps the model from seeing global information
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
        for i, conv in enumerate(list(self.fixed) + list(self.dil)):
            h = h + self.drop(F.gelu(self.norm[i](conv(h))))
        return self.head(h).squeeze(1)


def segment_logsumexp(x, seg, n_seg, valid):
    xm = torch.where(valid, x, torch.full_like(x, NEG_INF))
    idx = torch.where(valid, seg, torch.zeros_like(seg))
    mx = xm.new_full((x.shape[0], n_seg), NEG_INF).scatter_reduce(1, idx, xm, reduce="amax", include_self=True)
    ex = torch.where(valid, torch.exp(xm - mx.gather(1, seg)), torch.zeros_like(x))
    tot = torch.zeros_like(mx).scatter_add(1, idx, ex)
    return mx + torch.log(tot.clamp_min(1e-30))


# NB negative log-likelihood (mean exp(eta), size exp(log_size))
def nb_nll(n, eta, log_size):
    lm = torch.logaddexp(log_size, eta)
    r = torch.exp(log_size)
    return -(torch.lgamma(n + r) - torch.lgamma(r) - torch.lgamma(n + 1.0) + r * (log_size - lm) + n * (eta - lm))


class Decomp(nn.Module):
    """Shared part of both models; subclasses implement mix()."""

    def __init__(self, mixing: dict, trunk: TrunkSpec | None = None):
        super().__init__()
        self.trunk = Trunk(trunk or TrunkSpec())
        ld = mixing.get("label_delta")
        # fixed detection offsets of the junction-read labels
        self.register_buffer("label_delta", torch.tensor(list(ld) if ld else [0.0], dtype=torch.float32), persistent=False)
        self.register_buffer("level_edges", torch.tensor(LEVEL_EDGES, dtype=torch.float32), persistent=False)
        self.level_delta = nn.Parameter(torch.zeros(2 * (len(LEVEL_EDGES) + 1)))   # level offsets: introns first, then exons
        self.exon_log_gain = nn.Parameter(torch.zeros(()))                       # log of the exon gain

    @property
    def receptive_radius(self) -> int:
        return self.trunk.spec.receptive_radius()

    # log f of both branches in gene coordinates; the mature branch takes the RNA-seq track at the exon positions through the map
    def branch_logf(self, batch):
        tr = batch["cov"][:, None, :]
        x_pre = torch.cat([batch["x_pre"], tr], 1)
        tr_ext = torch.cat([tr, tr.new_zeros(tr.shape[0], 1, 1)], 2)             # one zero slot for padding
        idx = torch.where(batch["mat_valid"], batch["mat_index"], torch.full_like(batch["mat_index"], tr.shape[2]))
        x_mat = torch.cat([batch["x_mat"], tr_ext.gather(2, idx[:, None, :])], 1)
        logf_pre, logf_t = self.trunk(x_pre), self.trunk(x_mat)
        B, L = logf_pre.shape
        src = torch.where(batch["mat_valid"], logf_t, torch.full_like(logf_t, NEG_INF))
        out = logf_pre.new_full((B, L + 1), NEG_INF).scatter(1, idx, src)
        return logf_pre, out[:, :L]

    def level_offset(self, batch):
        nb = self.level_edges.numel() + 1
        db = torch.bucketize(batch["d_junc"].to(self.level_edges.dtype), self.level_edges, right=True)
        return self.level_delta[batch["is_exon"].long() * nb + db]

    def forward(self, batch) -> dict:
        logf_pre, logf_mat = self.branch_logf(batch)
        g = torch.exp(self.exon_log_gain)                                        # both branches scaled at exon positions
        logf_pre = torch.where(batch["is_exon"], g * logf_pre, logf_pre)
        logf_mat = torch.where(logf_mat > NEG_INF / 2, g * logf_mat, logf_mat)
        t_pre, t_mat, log_total = self.mix(batch, logf_pre, logf_mat, self.level_offset(batch))
        log_lam = torch.logaddexp(t_pre, t_mat)
        valid = batch["valid"]
        log_seg = segment_logsumexp(log_lam, batch["seg"], batch["n_seg"], valid)
        log_p = torch.where(valid, log_lam - log_seg.gather(1, batch["seg"]), torch.full_like(log_lam, NEG_INF))
        q = torch.where(valid & (log_lam > NEG_INF / 2), torch.exp(t_pre - log_lam), torch.zeros_like(log_lam))
        out = dict(logf_pre=logf_pre, logf_mat=logf_mat, log_lam=log_lam, log_p=log_p, q=q, log_seg=log_seg)
        if log_total is None:                                                    # mixing: the total is a regression fitted after training (coefficients are 0 until then)
            log_total = self.total_bias + self.total_features(batch, log_lam).to(self.total_coef.dtype) @ self.total_coef
        out["log_total"] = log_total
        return out

    # the five features of the total regression
    @staticmethod
    def total_features(batch, log_lam):
        v, ex = batch["valid"], batch["is_exon"]
        ll = log_lam.double()
        tpm = batch["tpm"].double()                                              # (B, 2): intron TPM, exon TPM
        return torch.stack([torch.logsumexp(torch.where(v, ll, torch.full_like(ll, NEG_INF)), 1),
                            torch.log(tpm[:, 1] + TPM_EPS), torch.log(tpm[:, 0] + TPM_EPS),
                            torch.log((v & ex).sum(1).double() + 1.0), torch.log((v & ~ex).sum(1).double() + 1.0)], 1)

    # ---- losses (one value per gene) ----
    def loss_terms(self, batch, out) -> dict:
        valid, c = batch["valid"], torch.where(batch["valid"], batch["c_obs"], torch.zeros_like(batch["c_obs"]))
        count = -(c * torch.where(valid, out["log_p"], torch.zeros_like(out["log_p"]))).sum(1)   # shape within segments
        ls = out["log_seg"]                                                      # allocation between segments
        present = ls > NEG_INF / 2
        gene = torch.logsumexp(torch.where(present, ls, torch.full_like(ls, NEG_INF)), dim=1, keepdim=True)
        N = torch.zeros_like(ls).scatter_add(1, batch["seg"], c)
        seg_total = -(N * torch.where(present, ls - gene, torch.zeros_like(ls))).sum(1)
        return dict(count=count, seg_total=seg_total, label=self.label_nll(batch, out), total=self.total_loss(batch, out))

    # binomial loss on junction reads: logit P(read from pre-mRNA) = logit q + detection offset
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

    def total_loss(self, batch, out):                                            # only the direct model trains the total
        return out["log_p"].new_zeros(out["log_p"].shape[0])


class Mixing(Decomp):
    """Mixing model: abundance (s * w^beta, (1 - w)^beta) times score, summed, then normalised."""

    def __init__(self, mixing: dict, trunk: TrunkSpec | None = None):
        super().__init__(mixing, trunk)
        self.register_buffer("log_s", torch.tensor(float(mixing["log2_s"]) * math.log(2.0)))
        self.register_buffer("beta", torch.tensor(float(mixing["beta"])))
        # total regression, fitted after training by train.py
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
    """Direct model: one softmax per species, weighted by TPM x length x constant + b. The constants are stored as k, r, b0
    with c_e = k, c_i = k * r, b = k * b0: shape and split depend on r and b0 only, k only on the total term."""

    TOTAL_WEIGHT = 1.0

    def __init__(self, mixing: dict, trunk: TrunkSpec | None = None):
        super().__init__(mixing, trunk)
        c = mixing.get("direct_init") or dict(c_i=0.0152, c_e=0.000698, b=0.755)   # starting point: the fit to the totals alone (computed by train.py)
        self.log_k = nn.Parameter(torch.tensor(math.log(c["c_e"])))
        self.log_r = nn.Parameter(torch.tensor(math.log(c["c_i"] / c["c_e"])))
        self.log_b0 = nn.Parameter(torch.tensor(math.log(c["b"] / c["c_e"])))

    def constants(self) -> dict:
        k, r, b0 = (float(torch.exp(x.detach())) for x in (self.log_k, self.log_r, self.log_b0))
        return dict(c_i=k * r, c_e=k, b=k * b0)

    def mix(self, batch, logf_pre, logf_mat, d):
        valid, ex = batch["valid"], batch["is_exon"]
        m_pre, m_mat = valid & (batch["a_pre"] > 0), valid & (batch["a_mat"] > 0)   # where each species exists
        neg = torch.full_like(logf_pre, NEG_INF)
        l_pre, l_mat = torch.where(m_pre, logf_pre + d, neg), torch.where(m_mat, logf_mat + d, neg)
        lp_i = l_pre - torch.logsumexp(l_pre, 1, keepdim=True)                   # log p_i: pre-mRNA profile, sums to 1
        lp_e = l_mat - torch.logsumexp(l_mat, 1, keepdim=True)                   # log p_e: mature profile, sums to 1
        dt = self.log_k.dtype
        tpm, n_ex, n_in = batch["tpm"].to(dt), (valid & ex).sum(1).to(dt), (valid & ~ex).sum(1).to(dt)
        k, r, b0 = torch.exp(self.log_k), torch.exp(self.log_r), torch.exp(self.log_b0)
        A_i = k * (r * tpm[:, 0] * (n_in + n_ex) + b0)
        A_e = torch.where(m_mat.any(1), k * (tpm[:, 1] * n_ex + b0), torch.zeros_like(A_i))
        t_pre = torch.where(m_pre, torch.log(A_i)[:, None].to(lp_i.dtype) + lp_i, neg)
        t_mat = torch.where(m_mat, torch.log(A_e.clamp_min(1e-30))[:, None].to(lp_e.dtype) + lp_e, neg)
        return t_pre, t_mat, torch.log(A_i + A_e)

    def total_loss(self, batch, out):                                            # MSE(log predicted total - log observed total), added during training only
        if not self.training:
            return super().total_loss(batch, out)
        n = torch.where(batch["valid"], batch["c_obs"], torch.zeros_like(batch["c_obs"])).sum(1)
        return self.TOTAL_WEIGHT * (out["log_total"].to(n.dtype) - torch.log(n + 1.0)) ** 2


def build(name: str, mixing: dict) -> Decomp:
    return {"mixing": Mixing, "direct": Direct}[name](mixing)


# ensemble of seeds: lambda averaged on the linear scale, q weighted by lambda, totals averaged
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
