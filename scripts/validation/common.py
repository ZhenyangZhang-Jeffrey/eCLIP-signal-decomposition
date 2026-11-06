# 检验脚本共用的工具:载入训练好的模型、在留出标记上做推理、算 NLL 和 bootstrap 区间。
# Shared helpers for the validation scripts: load a trained run, run inference on labelled positions,
# compute per-read binomial NLL and bootstrap CIs.
import functools, glob, hashlib, json, os, sys

from scipy.stats import poisson

import numpy as np
import pandas as pd
import torch

PROJ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # 仓库根目录 / repo root
sys.path.insert(0, f"{PROJ}/scripts/train")
sys.path.insert(0, f"{PROJ}/scripts/model")
import train as T                                   # noqa: E402
from model import BaselineDecomp, BaselineSpec, TrunkSpec, NEG_INF, segment_logsumexp   # noqa: E402

DIST_BINS = [(0, 25), (25, 50), (50, 108), (108, 10 ** 9)]
OUT_DIR = f"{PROJ}/processed/baseline/validation"


def _abs(p):   # 相对路径按项目根解析 / relative paths are resolved against the project root
    return p if os.path.isabs(p) else f"{PROJ}/{p}"


# 载入一次训练的模型和参数 / Load model + args of one run directory
def load_run(run_root, dev="cuda"):
    mf = glob.glob(f"{_abs(run_root)}/*/*/run_manifest.json")
    assert len(mf) == 1, f"{run_root}: expected one run, found {mf}"
    man = json.load(open(mf[0])); A = man["args"]
    model = BaselineDecomp(BaselineSpec(label_weight=A["label_weight"], beta_init=A["beta_init"],
                                        beta_trainable=not A["beta_fixed"], **_mix_kw(man)))
    model.load_state_dict(torch.load(os.path.join(os.path.dirname(mf[0]), "best.pt"),
                                     map_location="cpu"))
    _attach_len_arm(model, A, os.path.dirname(mf[0]))
    return model.to(dev).eval(), A, man


# 训练时的结构设置(混合方程、R、检出偏移 δ),推理要一致 / Structural settings of the run; inference must match
def _mix_kw(man):
    man = man or {}; A = man.get("args", {})
    ld = man.get("label_delta")
    return dict(trunk=TrunkSpec(in_channels=T.N_CH + (1 if A.get("cov_channel") else 0), n_dilated=int(A.get("n_dilated", 5)),
                                channels=int(A.get("channels", 64))),
                unified_mix=bool(A.get("unified_mix", False)), seg_total_weight=float(A.get("seg_total_weight", 0.0)),
                len_coef_init=A.get("len_coef_init"), len_coef_trainable=not A.get("len_coef_fixed", False),
                label_delta=tuple(ld) if ld else None, level_offsets=bool(A.get("level_offsets", False)),
                exon_gain=bool(A.get("exon_gain", False)), cov_channel=bool(A.get("cov_channel", False)),
                cov_level=bool(A.get("cov_level", False)), intron_level_cov=bool(A.get("intron_level_cov", False)))


# 把训练时的长度通道消融臂挂到模型上,推理时用同样的变换 / Attach the run's length-channel arm so inference matches training
def _attach_len_arm(model, A, run_dir):
    model.len_channel = (A or {}).get("len_channel", "on")
    pool = os.path.join(run_dir, "len_pool.npy")
    model.len_pool = np.load(pool) if os.path.exists(pool) else None


def _len_kw(model):
    return dict(len_channel=getattr(model, "len_channel", "on"), len_pool=getattr(model, "len_pool", None))


# 与 train.py 相同的标记留出规则 / Same label-holdout rule as train.py
def label_holdout_genes(genes, frac=0.2):
    return {g for g in map(str, genes)
            if (int(hashlib.blake2b(f"labhold|{g}".encode(), digest_size=8).hexdigest(), 16)
                % 1000) / 1000.0 < frac}


def test_fold_genes(genes, fold=0, n_folds=5):
    genes = pd.Series(list(map(str, genes)))
    _, _, te = T.split_by_gene(genes, fold, n_folds)
    return set(genes.iloc[te])


def manifest(data_dir, max_len=2_400_000):
    M = pd.read_parquet(f"{PROJ}/{data_dir}/manifest.parquet")
    return M[M.L <= max_len].reset_index(drop=True)


# 在指定基因的标记位置上取 q 和 w_eff / Collect q and w_eff at labelled positions of chosen genes
def collect(model, data_dir, genes, arm="A", perm_seed=0, dev="cuda", budget=400_000):
    """genes 里每个基因的**全部**标记都当作留出标记取出(不进任何 loss,这里本来也不训练)。"""
    M = manifest(data_dir)
    rows = np.array([i for i, g in enumerate(M.gene_id) if g in genes])
    files = [f"{PROJ}/{data_dir}/{g}.npz" for g in M.gene_id]
    ds = T.GeneSet(files, rows, arm=arm, perm_seed=perm_seed, label_holdout=set(genes), **_len_kw(model))
    dl = torch.utils.data.DataLoader(
        ds, batch_sampler=T.TokenBudgetBatches(M.L.iloc[rows].to_numpy(), budget, shuffle=False),
        collate_fn=functools.partial(T.collate, pad=model.receptive_radius), num_workers=2)
    out = []
    with torch.no_grad():
        for b in dl:
            b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
            if b["hol_bi"].numel() == 0:
                continue
            o = model(b); bi, pos = b["hol_bi"], b["hol_pos"]
            lw = torch.log(b["a_pre"].clamp_min(1e-12)) - torch.log(b["a_mat"].clamp_min(1e-12))
            we = torch.sigmoid(model.log_s + model.beta * lw)
            qh, db = o["q"][bi, pos], b["hol_dbin"]
            if model.label_delta.numel() > 1 and db.numel():   # 检出偏移 δ 后的 q,即标记似然看到的量 / q with the detection offset, as the label likelihood sees it
                d = model.label_delta[db.clamp_min(0)] * (db >= 0).to(qh.dtype)
                qd = torch.sigmoid(torch.logit(qh.clamp(1e-6, 1 - 1e-6)) + d)
            else:
                qd = qh
            out.append(pd.DataFrame(dict(
                gene=np.array(b["genes"])[bi.cpu().numpy()], pos=pos.cpu().numpy(),
                q=qh.cpu().numpy(), q_delta=qd.cpu().numpy(), dbin=db.cpu().numpy(), w_eff=we[bi, pos].cpu().numpy(),
                n_pre=b["hol_pre"].cpu().numpy(), n=b["hol_n"].cpu().numpy(),
                d=b["d_junc"][bi, pos].cpu().numpy())))
    return pd.concat(out, ignore_index=True).sort_values(["gene", "pos"]).reset_index(drop=True)


def _ll(p, d):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return -(d.n_pre.to_numpy() * np.log(p) + (d.n - d.n_pre).to_numpy() * np.log1p(-p))


# 每条读段的二项 NLL / Binomial NLL per read
def nll(p, d):
    return float(_ll(p, d).sum() / d.n.sum())


# a-b 的每读段 NLL 差,按位置 bootstrap;正 = b 更好 / NLL(a)-NLL(b) per read, positive = b better
def boot_diff(a, b, d, B=2000, seed=0):
    la, lb, n = _ll(a, d), _ll(b, d), d.n.to_numpy()
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(n), (B, len(n)))
    diffs = (la[idx].sum(1) - lb[idx].sum(1)) / n[idx].sum(1)
    return float((la.sum() - lb.sum()) / n.sum()), np.percentile(diffs, [2.5, 97.5])


def fmt_diff(d, ci):
    return f"{d:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"


# 打印一个分层:常数 / w_eff / q 三个预测的 NLL,和 w_eff-q / Print one stratum
def report_stratum(name, d, const, log):
    if len(d) < 30:
        log(f"  {name}: too few positions ({len(d)})"); return
    dd, ci = boot_diff(d.w_eff, d.q, d)
    log(f"  {name}: {int(d.n.sum())} reads / {len(d)} positions / {d.gene.nunique()} genes;"
        f" obs pre {d.n_pre.sum() / d.n.sum():.3f}")
    log(f"      NLL/read  constant({const:.3f}) {nll(np.full(len(d), const), d):.4f}"
        f"   w_eff {nll(d.w_eff, d):.4f}   q {nll(d.q, d):.4f}   w_eff-q {fmt_diff(dd, ci)}")
    for lo, hi in DIST_BINS:
        s = d[(d.d >= lo) & (d.d < hi)]
        if len(s) < 30:
            continue
        dd, ci = boot_diff(s.w_eff, s.q, s)
        log(f"      d {lo:>3}-{hi if hi < 10 ** 8 else 'inf':<4} reads {int(s.n.sum()):>6}"
            f"  obs {s.n_pre.sum() / s.n.sum():.3f}  w_eff {np.average(s.w_eff, weights=s.n):.3f}"
            f"  q {np.average(s.q, weights=s.n):.3f}   w_eff-q {fmt_diff(dd, ci)}")


class Logger:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "w")

    def __call__(self, s=""):
        print(s, flush=True); self.f.write(s + "\n"); self.f.flush()


def _load_one(run_root, dev):
    ck = sorted(glob.glob(f"{_abs(run_root)}/*/*/best.pt"))
    assert len(ck) == 1, f"{run_root}: expected one best.pt, found {ck}"
    mf = os.path.join(os.path.dirname(ck[0]), "run_manifest.json")
    man = json.load(open(mf)) if os.path.exists(mf) else None
    A = man["args"] if man else None
    model = BaselineDecomp(BaselineSpec(**_mix_kw(man)))
    model.load_state_dict(torch.load(ck[0], map_location="cpu"))
    _attach_len_arm(model, A, os.path.dirname(ck[0]))
    return model.to(dev).eval(), A, ck[0]


# 几个 run 的集成(2026-11-04,阶段 9):λ 在线性尺度上取平均,q 按 λ 加权平均,再按段归一;混合层的 s、β、δ 取第一个成员的
# Ensemble of runs: lambda averaged on the linear scale, q lambda-weighted, then segment-normalised; s, beta, delta from member 0
class EnsembleDecomp(torch.nn.Module):
    def __init__(self, members):
        super().__init__()
        self.members = torch.nn.ModuleList(members)
        m0 = members[0]
        self.spec, self.log_s, self.beta, self.label_delta = m0.spec, m0.log_s, m0.beta, m0.label_delta
        self.len_channel, self.len_pool = getattr(m0, "len_channel", "on"), getattr(m0, "len_pool", None)

    @property
    def receptive_radius(self):
        return max(m.receptive_radius for m in self.members)

    def forward(self, batch):
        outs = [m(batch) for m in self.members]
        ll = torch.stack([o["log_lam"] for o in outs])              # (K, B, L)
        shift = ll.amax(0)                                          # 无效位置全是 NEG_INF,平移后 exp(0) 再取 log 回到 NEG_INF
        rel = torch.exp((ll - shift).clamp(min=-80))                # 0..1
        lam_rel = rel.mean(0)
        q = (torch.stack([o["q"] for o in outs]) * rel).mean(0) / lam_rel.clamp_min(1e-30)   # λ 加权的 q / lambda-weighted q
        log_lam = torch.where(shift > NEG_INF / 2, torch.log(lam_rel.clamp_min(1e-30)) + shift, torch.full_like(shift, NEG_INF))
        valid = batch["valid"]
        log_seg = segment_logsumexp(log_lam, batch["seg"], batch["n_seg"], valid)
        log_p = torch.where(valid, log_lam - log_seg.gather(1, batch["seg"]), torch.full_like(log_lam, NEG_INF))
        q = torch.where(valid & (log_lam > NEG_INF / 2), q, torch.zeros_like(q))
        return dict(logf_pre=torch.stack([o["logf_pre"] for o in outs]).mean(0),
                    logf_mat=torch.stack([o["logf_mat"] for o in outs]).mean(0),
                    log_lam=log_lam, log_p=log_p, q=q, log_seg=log_seg)


# 载入一个 run;用逗号隔开几个 run 则返回它们的集成 / load one run, or an ensemble of comma-separated runs
def load_checkpoint(run_root, dev="cuda"):
    roots = [r for r in str(run_root).split(",") if r]
    if len(roots) == 1:
        return _load_one(roots[0], dev)
    loaded = [_load_one(r, dev) for r in roots]
    return EnsembleDecomp([m for m, _, _ in loaded]).to(dev).eval(), loaded[0][1], ",".join(c for _, _, c in loaded)


def xl_index(lib, offset=1):
    X = pd.read_parquet(f"{PROJ}/processed/eclip_crosslinks/RBFOX2_HepG2_{lib}.parquet")
    pos = np.where(X.strand.to_numpy() == "+", X.pos.to_numpy() - offset, X.pos.to_numpy() + offset)
    X = X.assign(pos=pos)
    idx = {}
    for (chrom, strand), g in X.groupby(["chrom", "strand"], observed=True):
        o = np.argsort(g.pos.to_numpy(), kind="stable")
        idx[(str(chrom), str(strand))] = (g.pos.to_numpy()[o], g["count"].to_numpy()[o])
    return idx


def counts_in_gene(idx, chrom, strand, start, end):
    c = np.zeros(end - start, np.float64)
    pos, cnt = idx.get((chrom, strand), (np.zeros(0, int), np.zeros(0, int)))
    lo, hi = np.searchsorted(pos, start, "left"), np.searchsorted(pos, end, "left")
    np.add.at(c, pos[lo:hi] - start, cnt[lo:hi])
    return c[::-1].copy() if strand == "-" else c


def predict_gene(model, file, dev):
    item = T.GeneSet([file], [0], **_len_kw(model))[0]
    b = T.collate([item], pad=model.receptive_radius)
    b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
    with torch.no_grad():
        o = model(b)
    L = item["L"]
    g = lambda k: b[k][0, :L].cpu().numpy()
    log_lam = o["log_lam"][0, :L].cpu().numpy()
    log_p = o["log_p"][0, :L].cpu().numpy()
    valid, is_exon, a_pre = g("valid"), g("is_exon"), g("a_pre")
    lam0 = np.where(valid, np.where(is_exon, 1.0, float(np.exp(model.log_s.item())) * a_pre), 0.0)
    return dict(log_lam=log_lam, log_p=log_p, lam0=lam0, valid=valid, seg=g("seg"), is_exon=is_exon,
                c_obs=g("c_obs"), q=o["q"][0, :L].cpu().numpy(), L=L)


# RBPNet 的候选窗口规则 / RBPNet's candidate-window rule
def select_windows(c, w=100, final=300, jump=50, min_n=8, min_h=2, p=0.01):
    L = len(c)
    if L < w or c.sum() == 0:
        return []
    cs = np.concatenate([[0.0], np.cumsum(c)])
    sums = cs[w:] - cs[:-w]
    highs = np.lib.stride_tricks.sliding_window_view(c, w).max(1)
    mu = c.sum() * w / L
    pv = poisson.sf(sums - 1, mu)
    hits = np.flatnonzero((pv < p) & (sums >= min_n) & (highs >= min_h))
    sel, last = [], -10 ** 9
    for i in hits:
        if i >= last + jump:
            sel.append(int(i)); last = int(i)
    ext = (final - w) // 2
    return [(max(0, i - ext), min(L, i + w + ext)) for i in sel]


def pcc(x, y):
    if len(x) < 2 or x.std() == 0 or y.std() == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def profile(log_lam, valid, s, e):
    ll = log_lam[s:e]; v = valid[s:e]
    if not v.any():
        return np.zeros(e - s)
    return np.where(v, np.exp(np.clip(ll - ll[v].max(), -700, 0)), 0.0)


def seg_scaled(pred, seg, obs):
    out = np.zeros_like(pred)
    for sid in np.unique(seg):
        m = seg == sid
        tot = pred[m].sum()
        if tot > 0:
            out[m] = pred[m] / tot * obs[m].sum()
    return out


def window_type(seg, valid, is_exon, s, e):
    v = valid[s:e]
    if not v.any():
        return "invalid"
    if len(np.unique(seg[s:e][v])) > 1:
        return "junction"
    return "exon" if is_exon[s:e][v].all() else "intron"
