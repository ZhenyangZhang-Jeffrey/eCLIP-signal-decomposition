#!/usr/bin/env python
# 训练一个蛋白 x 细胞系的模型。--model mine(我的)或 direct(导师的),--seeds 可以给几个,每个种子一个模型,评估时取集成。
#   配方固定:24 轮,Adam 学习率 1e-3 余弦降到 5%,权重的滑动平均 0.999(评估和保存都用它),梯度裁剪 5,
#   每个基因的损失 = 段内形状 + 段间分配 + 接缝读段(导师的模型再加总数的 log 均方误差),对 batch 里的基因取平均。
#   训练形状的基因 = 交联不少于 100 的基因;其中 20% 的基因的接缝读段留出不参与训练。
#   不挑轮:保存最后一轮的权重(best.pt,文件名沿用)。history.csv 记每一轮在内部验证基因上的三个损失(整个基因的形状、接缝读段、
#   外显子里离接缝 108 nt 以内的位置),只用来核对。2026-12-03 以前按最后一项挑轮,它对主要结合内含子的蛋白(HNRNPC)会选到第 0 轮。
#   训练完:我的模型另外拟合总数(主干不动;在全部基因的训练部分上做负二项回归),写进同一个 best.pt。
# 输出 / output: results/<蛋白>/<细胞系>/<模型>/seed<k>/best.pt、history.csv、train.json
# Train the model of one protein x cell line; fixed recipe (see above); no epoch selection: best.pt holds the weights after the
#   last epoch, history.csv keeps three inner-validation losses per epoch as a check only (until 2026-12-03 the epoch was picked by
#   the near-junction loss, which chose epoch 0 for an intron binder); for --model mine the gene-total regression is fitted
#   afterwards on the frozen model and stored in the same best.pt.
# 用法 / usage (项目根目录 / from the project root):
#   python scripts/train.py --rbp RBFOX2 --cell HepG2 --model mine --seeds 0 1 2
#   python scripts/train.py --rbp RBFOX2 --cell HepG2 --model direct --seeds 0
import argparse, copy, json, math, os, sys, time

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import data as D
from model import TOTAL_NAMES, build, nb_nll

EPOCHS, LR, EMA, CLIP = 24, 1e-3, 0.999, 5.0
NEAR = (0, 25, 50, 75, 108)                 # 核对用的距离箱(到接缝的距离,nt)/ distance bins of the near-junction check


# 内部验证。near:外显子位置上、离接缝近的四个距离箱里,每个交联的损失取平均;shape:整个基因的形状损失,每个交联;label:接缝读段的损失,每条读段
# Inner validation. near: mean loss per crosslink over the four near bins; shape: whole-gene shape loss per crosslink;
# label: junction-read loss per read
def inner_losses(model, dl, device):
    model.eval()
    nll, xl = np.zeros(len(NEAR) - 1), np.zeros(len(NEAR) - 1)
    shape = n_xl = label = reads = 0.0
    with torch.no_grad():
        for b in dl:
            b = D.to(b, device)
            out = model(b)
            t = model.loss_terms(b, out)
            shape += float((t["count"] + t["seg_total"]).sum()); n_xl += float(b["c_obs"][b["valid"]].sum())
            label += float(t["label"].sum()); reads += float(b["lab_n"].sum())
            lp, c, dj = out["log_p"], b["c_obs"], b["d_junc"]
            ok = b["valid"] & torch.isfinite(lp) & b["is_exon"] & (b["a_mat"] > 0)
            pos = -(c * torch.where(ok, lp, torch.zeros_like(lp)))
            for j in range(len(NEAR) - 1):
                m = ok & (dj >= NEAR[j]) & (dj < NEAR[j + 1])
                nll[j] += float(pos[m].sum()); xl[j] += float(c[m].sum())
    return dict(near=float(np.mean(nll[xl > 0] / xl[xl > 0])) if (xl > 0).any() else math.inf, shape=shape / max(n_xl, 1), label=label / max(reads, 1))


# 导师模型三个常数的起点:只按总数拟合 log(c_i·a + c_e·e + 2b) 对 log(N + 1),a、e = 丰度 x 长度
# Starting values of the supervisor's constants: fitted to the totals only
def direct_init(tab):
    a = (tab.tpm_intron * (tab.n_intron + tab.n_exon)).to_numpy(float)
    e = (tab.tpm_exon * tab.n_exon).to_numpy(float)
    y = np.log(tab.N.to_numpy(float) + 1.0)
    f = lambda th: float(((np.log(np.exp(th[0]) * a + np.exp(th[1]) * e + np.exp(th[2]) + 1.0) - y) ** 2).mean())
    best = min((minimize(f, [math.log(x), math.log(z), 0.0], method="Nelder-Mead", options=dict(maxiter=20000, xatol=1e-7, fatol=1e-10))
                for x in (1e-5, 1e-4, 1e-3) for z in (1e-4, 1e-3, 1e-2)), key=lambda r: r.fun)
    return dict(c_i=float(np.exp(best.x[0])), c_e=float(np.exp(best.x[1])), b=float(np.exp(best.x[2]) / 2))


# 我的模型的总数:主干不动,在全部基因的训练部分上做负二项回归 log N = 截距 + 系数 x 5 个特征
# Total of my model: negative-binomial regression on the frozen model over the training part of all genes
def fit_total(model, tab, device):
    X, y = [], []
    for b, o in D.predict([model], tab, device):
        X.append(model.total_features(b, o["log_lam"]).cpu().numpy())
        y.append(torch.where(b["valid"], b["c_obs"], torch.zeros_like(b["c_obs"])).sum(1).double().cpu().numpy())
    X, y = np.concatenate(X), np.concatenate(y)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xt, yt = torch.tensor((X - mu) / sd), torch.tensor(y)
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    b0 = torch.tensor(float(np.log(y.mean() + 1e-9)), dtype=torch.float64, requires_grad=True)
    ls = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b0, ls], lr=1.0, max_iter=500, line_search_fn="strong_wolfe", tolerance_grad=1e-10, tolerance_change=1e-12)
    def closure():
        opt.zero_grad()
        loss = nb_nll(yt, (Xt @ w + b0).clamp(-30, 30), ls).mean()
        loss.backward()
        return loss
    opt.step(closure)
    coef = w.detach().numpy() / sd
    with torch.no_grad():
        model.total_coef.copy_(torch.tensor(coef)); model.total_bias.fill_(float(b0.detach()) - float((coef * mu).sum())); model.total_log_size.fill_(float(ls.detach()))
    return dict(zip(TOTAL_NAMES, map(float, coef)), intercept=float(model.total_bias), nb_size=float(np.exp(float(ls.detach()))), n_genes=int(len(y)))


def train_one(a, seed, T, mix):
    run = C.mk(f"{C.result_dir(a.rbp, a.cell, a.model)}/seed{seed}")
    torch.manual_seed(seed); np.random.seed(seed)
    model = build(a.model, mix).to(a.device)
    R = model.receptive_radius
    tr, iv = T[T.modelled & (T.split == "train")], T[T.modelled & (T.split == "inner")]
    if a.limit:
        tr = tr.iloc[:a.limit]
    dl_tr = D.loader(tr, R, shuffle=True, seed=seed, use_labels=~tr.label_holdout.to_numpy())
    dl_iv = D.loader(iv, R)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=LR * 0.05)
    ema = copy.deepcopy(model)
    hist, t0 = [], time.time()
    print(f"[{a.model} seed {seed}] train {len(tr):,} genes ({tr.L.sum() / 1e6:.0f} Mb), inner {len(iv):,}; R = {R}; parameters {sum(p.numel() for p in model.parameters()):,}", flush=True)
    for ep in range(a.epochs):
        model.train(); te = time.time()
        s = dict(count=0.0, seg_total=0.0, label=0.0, total=0.0); xl = reads = genes = 0.0
        for b in dl_tr:
            b = D.to(b, a.device)
            opt.zero_grad()
            t = model.loss_terms(b, model(b))
            loss = (t["count"] + t["label"] + t["seg_total"] + t["total"]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(EMA).add_(pm.detach(), alpha=1.0 - EMA)
            for k in s:
                s[k] += float(t[k].detach().sum())
            xl += float(b["c_obs"][b["valid"]].sum()); reads += float(b["lab_n"].sum()); genes += len(b["genes"])
        sched.step()
        iv_loss = inner_losses(ema, dl_iv, a.device)
        hist.append(dict(epoch=ep, shape_per_crosslink=(s["count"] + s["seg_total"]) / max(xl, 1), label_per_read=s["label"] / max(reads, 1),
                         total_per_gene=s["total"] / max(genes, 1), inner_near=iv_loss["near"], inner_shape=iv_loss["shape"], inner_label=iv_loss["label"],
                         seconds=round(time.time() - te, 1)))
        pd.DataFrame(hist).to_csv(f"{run}/history.csv", index=False)
        h = hist[-1]
        print(f"  ep {ep:2d} | shape/xl {h['shape_per_crosslink']:.4f} | label/read {h['label_per_read']:.4f} | "
              f"inner shape/xl {h['inner_shape']:.4f} label/read {h['inner_label']:.4f} near {h['inner_near']:.4f} | {h['seconds']:.0f}s", flush=True)
    model = ema.eval()                       # 不挑轮:最后一轮的权重(滑动平均)就是模型 / no epoch selection: the last epoch's (EMA) weights are the model
    info = dict(rbp=a.rbp, cell=a.cell, model=a.model, seed=seed, epochs=a.epochs, minutes=round((time.time() - t0) / 60, 1),
                inner={k: hist[-1][f"inner_{k}"] for k in ("shape", "label", "near")}, lowest_inner_shape_epoch=int(np.argmin([h["inner_shape"] for h in hist])),
                n_train=int(len(tr)), n_inner=int(len(iv)), mixing={k: mix[k] for k in ("log2_s", "beta", "label_delta")},
                exon_gain=float(torch.exp(model.exon_log_gain.detach())), level_delta=model.level_delta.detach().cpu().tolist())
    if a.model == "mine":                    # 总数:训练后拟合,和权重存在一起 / totals fitted afterwards and stored with the weights
        info["total"] = fit_total(model, T[T.split == "train"], a.device)
    else:
        info["constants"] = model.constants()
    torch.save(model.state_dict(), f"{run}/best.pt")
    json.dump(info, open(f"{run}/train.json", "w"), indent=1)
    print(f"[{a.model} seed {seed}] {a.epochs} epochs, {info['minutes']} min -> {run}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rbp", required=True); ap.add_argument("--cell", required=True)
    ap.add_argument("--model", required=True, choices=C.MODELS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--limit", type=int, default=0, help="只用前这么多个训练基因,试跑用 / first N training genes only, for a smoke run")
    a = ap.parse_args()
    T = D.gene_table(a.rbp, a.cell)
    mix = D.mixing(a.rbp, a.cell)
    if a.model == "direct":
        mix["direct_init"] = direct_init(T[T.split == "train"])
        print("direct model: constants start at", {k: round(v, 6) for k, v in mix["direct_init"].items()})
    for seed in a.seeds:
        if os.path.exists(f"{C.result_dir(a.rbp, a.cell, a.model)}/seed{seed}/train.json"):
            print(f"seed {seed}: already trained, skipped"); continue
        train_one(a, seed, T, mix)


if __name__ == "__main__":
    main()
