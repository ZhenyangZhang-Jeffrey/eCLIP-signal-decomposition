#!/usr/bin/env python
# 幻灯片 Results 部分的图(草稿:满意以后再决定放不放进 scripts/)。五个小标题,每个标题下若干张,都包含 12 个蛋白:
#   20 Correlation of gene totals              fig20a / b 每个蛋白的散点图(Direct / Mixing),fig20c 汇总
#   21 Correlation of individual profiles      fig21a 同一个测试基因上 12 个蛋白的实测和预测,fig21b 模型对重复,fig21c 每个蛋白的分布
#   22 Peaks, attributions and CisBP-RNA motifs  fig22a-c 每个蛋白一个峰的归因字母图,fig22d 学到的 motif 对 CisBP-RNA,fig22e 汇总
#   23 Comparison of c_i and c_e               fig23
#   24 Transfer to K562                        fig24a 每个蛋白的总数散点图,fig24b 总数的汇总,fig24c 形状的汇总
#   画法照这个领域论文的惯例(RBPNet 2023 Genome Biol 图 2、4;BPNet 2021 Nat Genet 图 1、2;Enformer 2021 图 1;Borzoi 2025 图 2、4):
#   小写粗体的分图字母、只留左和下两条轴、没有网格;散点 = 半透明小点 + y = x 线 + 角上的相关系数;每个蛋白一个点的图直接标蛋白名;
#   轨道图 Obs / Pred 上下并排、纵轴只标 0 和最大值;归因 = 按贡献缩放的字母(A 绿 C 蓝 G 橙 U 红),motif 处加底色并放大。
#   每张图 140 mm 宽,按最终大小设计,直接放进 16:9 的 Beamer 页面。
# 输出 / output: results/slides/fig*.pdf(矢量,透明底)和 .png(300 dpi,幻灯片底色)
# The figures of the Results slides, drawn after the conventions of papers in this field (see above); 140 mm wide at final size.
# 用法 / usage: python drafts/slide_figures.py [20a 20b 20c 21a 21b 21c 22a 22b 22c 22d 22e 23 24a 24b 24c]
import glob, json, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, "/home/fgsasse_lrs_3/data/eclip_encode/scripts")
import config as C

OUT, CELL = f"{C.PROJ}/results/slides", "HepG2"
SURF, INK, INK2 = "#fafafa", "#111111", "#5a5a5a"
OBS, MIXING, DIRECT, REP = "#2b2f36", "#a61e3c", "#2a78d6", "#8a8f98"
NT = dict(A="#109648", C="#255c99", G="#f7b32b", U="#d62839")                     # 字母图的惯用颜色 / the usual logo colours
NAME = dict(mine="Mixing", direct="Direct")
COL = dict(mine=MIXING, direct=DIRECT)
W, PT = 140.0, 72 / 25.4
RBPS = sorted(p.split("/")[-4] for p in glob.glob(f"{C.RESULTS}/*/{CELL}/mine/ci_ce.json"))
plt.rcParams.update({
    "font.family": ["Nimbus Sans", "Liberation Sans"], "font.size": 7, "text.color": INK, "pdf.fonttype": 3,
    "mathtext.fontset": "custom", "mathtext.rm": "Nimbus Sans", "mathtext.it": "Nimbus Sans:italic", "mathtext.bf": "Nimbus Sans:bold",
    "mathtext.cal": "Nimbus Sans:italic", "mathtext.sf": "Nimbus Sans", "mathtext.tt": "Nimbus Sans",
    "axes.facecolor": "none", "axes.linewidth": 0.5, "axes.edgecolor": INK, "axes.labelcolor": INK, "axes.labelsize": 7, "axes.labelpad": 2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 7, "axes.titlepad": 2.5,
    "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "legend.frameon": False, "legend.fontsize": 6.5, "legend.handletextpad": 0.4, "legend.borderaxespad": 0, "legend.columnspacing": 1.2})


# ---------- 画布、分图字母、保存 / canvas, panel letters, saving ----------
def canvas(h):                                # 140 mm 宽;add(x, y, w, h) 用毫米放坐标轴 / axes placed in millimetres on a 140-mm canvas
    fig = plt.figure(figsize=(W / 25.4, h / 25.4))
    return fig, lambda x, y, w, hh, **k: fig.add_axes([x / W, y / h, w / W, hh / h], **k)


def letter(ax, s, dx=-9.0, dy=2.0):           # 分图字母:小写粗体,在坐标轴左上角外面 / bold lower-case panel letter outside the top-left corner
    ax.annotate(s, (0, 1), (dx * PT, dy * PT), "axes fraction", "offset points", fontsize=9, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    fig.canvas.draw()                             # 先画一遍,坐标轴标题才有最终位置 / draw once so that axis labels have their final positions
    r = fig.canvas.get_renderer()                 # 自检:有没有字伸出画布 / check that no text runs off the canvas
    for tx in fig.findobj(matplotlib.text.Text):
        if tx.get_text().strip() and tx.get_visible() and "mathdefault" not in tx.get_text():   # 不看没画出来的对数刻度 / skip undrawn log tick labels
            bb = tx.get_window_extent(r)
            if bb.x1 > fig.bbox.x1 + 1 or bb.x0 < -1 or bb.y1 > fig.bbox.y1 + 1 or bb.y0 < -1:
                print(f"  !! text off the canvas in {name}: {tx.get_text()[:60]!r}")
    fig.savefig(f"{OUT}/{name}.pdf", transparent=True, dpi=600)
    fig.savefig(f"{OUT}/{name}.png", dpi=300, facecolor=SURF)
    plt.close(fig)
    print("->", f"{OUT}/{name}.pdf / .png")


def metrics(rbp, model, cell=CELL):
    d = C.result_dir(rbp, cell, model)
    return json.load(open(f"{d}/metrics.json")), json.load(open(f"{d}/ci_ce.json"))


# ---------- 每个蛋白一个点的散点图:标名字、y = x 线 / one point per protein: labels, y = x ----------
def label_points(ax, x, y, names, fs=6, also=None, passes=4):
    """给每个点标名字(RBPNet 图 2b 的标法):每个名字在自己的点周围若干个候选位置里,挑一个和别的名字、别的点都不重叠、
    又离自己的点最近的;轮流重排几遍。离得远的加一条细线。
    Every label takes, among candidate places around its point, the closest one that overlaps no other label and no point;
    a few rounds of re-placement; labels placed further away get a thin leader."""
    fig = ax.figure
    r, k = fig.canvas.get_renderer(), fig.dpi / 72
    P = ax.transData.transform(np.c_[x, y]).astype(float)
    Q = P if also is None else np.vstack([P, ax.transData.transform(np.asarray(also, float))])   # 要避开的全部点 / every point to keep clear of
    S = []
    for s in names:
        tt = ax.text(0, 0, s, fontsize=fs); bb = tt.get_window_extent(r); tt.remove()
        S.append([bb.width + 2.4 * k, bb.height + 1.6 * k])
    S, n = np.array(S), len(names)
    lo, hi = np.array([ax.bbox.x0, ax.bbox.y0]), np.array([ax.bbox.x1 + 16 * k, ax.bbox.y1 + 5 * k])
    ang = np.radians(np.arange(0, 360, 22.5))
    U = np.c_[np.cos(ang), np.sin(ang)]
    U /= np.abs(U).max(1, keepdims=True)                                # 方框沿这个方向贴着点 / the box touches the point along this direction
    cands = [(g, u) for g in (0, 3, 6, 10, 15, 21, 28, 36) for u in U]
    L = np.full((n, 2), np.nan)

    def cost(a, c):
        v = 0.9 * np.abs(c - P[a]).sum() + 300 * (np.clip(lo + S[a] / 2 - c, 0, None).sum() + np.clip(c - hi + S[a] / 2, 0, None).sum())
        for b in range(n):
            if b != a and np.isfinite(L[b, 0]):
                ov = np.clip((S[a] + S[b]) / 2 - np.abs(c - L[b]), 0, None)
                v += 60 * ov.prod() / (k * k)
        for jq, q in enumerate(Q):
            if jq != a:
                v += 4000 * float((np.abs(c - q) < S[a] / 2 + 2.2 * k).all())
        seg = np.linspace(0.12, 0.88, 7)[:, None]
        for b in range(n):                    # 引线不穿过别的名字,别的引线也不穿过这个名字 / no leader through another label, either way
            if b != a and np.isfinite(L[b, 0]):
                v += 900 * float((np.abs(P[a] + seg * (c - P[a]) - L[b]) < S[b] / 2).all(1).any())
                v += 900 * float((np.abs(P[b] + seg * (L[b] - P[b]) - c) < S[a] / 2).all(1).any())
        return v

    order = np.argsort([-(np.abs(P - p).max(1) < 28 * k).sum() for p in P])   # 最挤的先排 / the most crowded points first
    G = np.zeros(n)
    for _ in range(passes):
        for a in order:
            best = min(((cost(a, P[a] + u * (S[a] / 2 + (2.0 + g) * k)), g, tuple(u)) for g, u in cands), key=lambda z: z[0])
            G[a], L[a] = best[1], P[a] + np.array(best[2]) * (S[a] / 2 + (2.0 + best[1]) * k)
    for a in range(n):
        ax.annotate(names[a], (x[a], y[a]), (L[a] - P[a]) / k, textcoords="offset points", fontsize=fs, ha="center", va="center", zorder=5,
                    arrowprops=dict(arrowstyle="-", lw=0.35, color=INK2, shrinkA=0.3, shrinkB=2.2) if G[a] > 3 else None)


def diagonal(ax, lim):
    ax.plot(lim, lim, color=INK, lw=0.6, dashes=(3, 2.2), zorder=1)
    ax.set_xlim(lim); ax.set_ylim(lim)


def dots(ax, x, y, c, hollow=False, s=14, **k):
    ax.scatter(x, y, s=s, facecolor=SURF if hollow else c, edgecolor=c if hollow else SURF, linewidth=0.9 if hollow else 0.5, zorder=3, clip_on=False, **k)


def boxes(ax, groups, colors, labels, width=0.56, jitter=0.13, seed=0):   # 箱线图加每个蛋白一个点(RBPNet 图 4b 的画法)/ box plot with one jittered point per protein
    rng = np.random.default_rng(seed)
    for i, (v, c) in enumerate(zip(groups, colors)):
        v = np.asarray(v, float)
        ax.boxplot([v], positions=[i], widths=width, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=matplotlib.colors.to_rgba(c, 0.16), edgecolor=c, linewidth=0.8), medianprops=dict(color=c, linewidth=1.5),
                   whiskerprops=dict(color=c, linewidth=0.8), capprops=dict(color=c, linewidth=0.8))
        ax.scatter(i + rng.uniform(-jitter, jitter, len(v)), v, s=7, color=c, alpha=0.75, linewidth=0, zorder=3)
    ax.set_xticks(range(len(groups)), labels); ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.tick_params(axis="x", length=0, pad=3)


def log1p_axis(ax, which="xy", labels=True, ticks=(0, 100, 10000)):   # log(1 + 计数) 的轴,刻度写真实的数 / log(1 + count) axes labelled with the true counts
    lab = {0: "0", 10: "10", 100: "100", 1000: "1k", 10000: "10k"}
    for a in which:
        getattr(ax, f"set_{a}scale")("log")
        getattr(ax, f"set_{a}ticks")([t + 1 for t in ticks], [lab[t] for t in ticks] if labels else [""] * len(ticks))
    ax.minorticks_off()


# ---------- 20 每个基因的总数 / gene totals ----------
def totals_grid(model, name, tag, cell=CELL, rbps=None, src=None):   # 每个蛋白一格:预测总数对实测总数 / one panel per protein: predicted against observed totals
    rbps = rbps or RBPS
    fig, add = canvas(61)
    lim, n, cols, w = (0.7, 9e4), len(rbps), 6, 19.2
    for k, rbp in enumerate(rbps):
        r, c = divmod(k, cols)
        ax = add(13.5 + c * (w + 2.0), 33.0 - r * 25.5, w, w)
        d = C.result_dir(rbp, cell, model)
        G = pd.read_parquet(f"{d}/{src + '_' if src else ''}genes.parquet")
        m = json.load(open(f"{d}/{src + '_' if src else ''}metrics.json"))["total"]["model"]
        ax.plot(lim, lim, color=INK2, lw=0.5, zorder=1)
        ax.scatter(G.pred_total + 1, G.N + 1, s=1.5, color=COL[model], alpha=0.32, linewidth=0, zorder=2, rasterized=True)
        log1p_axis(ax); ax.set_xlim(lim); ax.set_ylim(lim)
        if k + cols < n:                         # 下面还有一格的不写横轴数字 / no x tick labels when a panel sits below
            ax.set_xticklabels([""] * 3)
        if c:
            ax.set_yticklabels([""] * 3)
        ax.set_title(rbp)
        ax.text(0.05, 0.955, f"{m['spearman']:.2f}", transform=ax.transAxes, va="top", fontsize=6.5)
        if k == 0:
            letter(ax, tag, dx=-11.5, dy=4.5)
    fig.text(0.5, 1 - 3.4 / 61, f"{NAME[model]} model, {cell}: crosslinks per gene, observed against predicted (test genes); number = Spearman's $\\mathit{{R}}$",
             ha="center", va="center", fontsize=7.5)
    fig.text((13.5 + (cols * (w + 2.0) - 2.0) / 2) / W, 2.3 / 61, "Predicted crosslinks per gene", ha="center", va="center")
    fig.text(3.2 / W, 31.5 / 61, "Observed crosslinks per gene", rotation=90, ha="center", va="center")
    save(fig, name)


def fig20c():                                 # 汇总:两个模型逐个蛋白比;和两个重复互相比的水平并排 / summary across proteins
    T = {(r, m): metrics(r, m)[0]["total"] for r in RBPS for m in C.MODELS}
    sp = {m: np.array([T[r, m]["model"]["spearman"] for r in RBPS]) for m in C.MODELS}
    w2 = {m: 100 * np.array([T[r, m]["model"]["within_2fold"] for r in RBPS]) for m in C.MODELS}
    rep_sp, rep_w2 = np.array([T[r, "mine"]["replicates"]["spearman"] for r in RBPS]), 100 * np.array([T[r, "mine"]["replicates"]["within_2fold"] for r in RBPS])
    fig, add = canvas(61)
    a = add(14, 13.5, 40, 40)
    a.plot([0.7, 1], [0.7, 1], color=INK, lw=0.6, dashes=(3, 2.2), zorder=1); a.set_xlim(0.72, 0.96); a.set_ylim(0.86, 0.96)
    a.text(0.893, 0.873, "$\\mathit{y}$ = $\\mathit{x}$", fontsize=6, color=INK2, ha="left", va="center")
    dots(a, sp["direct"], sp["mine"], OBS)
    a.set_xticks([0.75, 0.8, 0.85, 0.9, 0.95], ["0.75", "0.80", "0.85", "0.90", "0.95"]); a.set_yticks([0.86, 0.88, 0.9, 0.92, 0.94, 0.96], ["0.86", "0.88", "0.90", "0.92", "0.94", "0.96"])
    a.set_xlabel("Spearman's $\\mathit{R}$, Direct model"); a.set_ylabel("Spearman's $\\mathit{R}$, Mixing model")
    label_points(a, sp["direct"], sp["mine"], RBPS)
    a.set_title("Gene totals: Mixing against Direct"); letter(a, "a", dx=-11.5)
    for x0, s, (vals, rep), yl, lim, tk in ((69, "b", (sp, rep_sp), "Spearman's $\\mathit{R}$", (0.70, 1.0), [0.7, 0.8, 0.9, 1.0]), (108, "c", (w2, rep_w2), "Genes within 2-fold (%)", (30, 100), [40, 60, 80, 100])):
        b = add(x0, 13.5, 30.5, 40)
        boxes(b, [vals["direct"], vals["mine"], rep], [DIRECT, MIXING, REP], ["Direct", "Mixing", "Replicates"])
        b.set_ylim(lim); b.set_yticks(tk); b.set_ylabel(yl); letter(b, s, dx=-10.5)
    fig.text(14 / W, 1.4 / 61, "One point per protein ($\\mathit{n}$ = 12), test genes. Replicates: replicate 1 against replicate 2.", fontsize=6.5, color=INK2, va="bottom")
    save(fig, "fig20c_totals_summary")


# ---------- 23 c_i 和 c_e / c_i and c_e ----------
def fig23():
    R = pd.read_csv(f"{C.RESULTS}/ci_ce_scatter/ci_ce.tsv", sep="\t")
    R = R[R.cell == CELL].set_index(["rbp", "model"])
    fig, add = canvas(62)
    for x0, m, s in ((15, "mine", "a"), (58, "direct", "b")):
        ax = add(x0, 13.5, 33, 40)
        x, y = np.array([R.median_c_e[r, m] for r in RBPS]), np.array([R.median_c_i[r, m] for r in RBPS])
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-4, 1e-2); ax.set_ylim(6e-3, 0.2)
        for k in (10, 100):                   # c_i / c_e 相等的斜线 / lines of equal c_i / c_e
            xx = np.array(ax.get_xlim())
            ax.plot(xx, xx * k, color=INK2, lw=0.45, dashes=(3, 2.2), zorder=1)
            xe = min(ax.get_ylim()[1] / k, xx[1])     # 斜线离开图框的地方 / where the line leaves the panel
            ax.annotate(f"{k}×", (xe, xe * k), (2, 2) if xe < xx[1] else (-3.5, 0.5), textcoords="offset points", fontsize=6, color=INK2,
                        ha="left" if xe < xx[1] else "right", va="bottom", annotation_clip=False)
        dots(ax, x, y, COL[m]); label_points(ax, x, y, RBPS)
        ax.set_xlabel("$\\mathit{c_e}$ (per unit of mature mRNA)"); ax.set_ylabel("$\\mathit{c_i}$ (per unit of pre-mRNA)" if m == "mine" else "")
        ax.set_title(f"{NAME[m]} model", loc="left"); ax.minorticks_off(); letter(ax, s, dx=-12.5 if m == "mine" else -8, dy=5)
    c = add(104, 13.5, 33, 40)
    x, y = np.array([R.median_ratio[r, "direct"] for r in RBPS]), np.array([R.median_ratio[r, "mine"] for r in RBPS])
    c.set_xscale("log"); c.set_yscale("log"); diagonal(c, (3, 500)); dots(c, x, y, OBS); label_points(c, x, y, RBPS)
    c.set_xticks([10, 100], ["10", "100"]); c.set_yticks([10, 100], ["10", "100"]); c.minorticks_off()
    c.set_xlabel("$\\mathit{c_i}$ / $\\mathit{c_e}$, Direct model"); c.set_ylabel("$\\mathit{c_i}$ / $\\mathit{c_e}$, Mixing model"); c.set_title("Ratio: Mixing against Direct", loc="left"); letter(c, "c", dx=-11, dy=5)
    fig.text(15 / W, 1.3 / 62, "Median over genes; one point per protein. Dashed lines in a, b: $\\mathit{c_i}$ / $\\mathit{c_e}$ = 10 and 100.", fontsize=6.5, color=INK2, va="bottom")
    save(fig, "fig23_ci_ce")


# ---------- 24 换到 K562 / transfer to K562 ----------
def transfer():
    S = pd.read_csv(f"{C.RESULTS}/transfer_K562/summary.tsv", sep="\t")
    own, dr = (S[S.setting == k].set_index("rbp") for k in ("mine_own_s_beta", "direct_rnaseq_only"))
    return own, dr, sorted(own.index)


def fig24b():                                 # 总数:每个蛋白在 K562 上对在 HepG2 上;K562 上两个模型互相比 / totals: K562 against home, and the two models on K562
    own, dr, rb = transfer()
    fig, add = canvas(61)
    lim, tk = (0.72, 0.98), [0.8, 0.9]
    for x0, s, T, c, title in ((15, "a", dr, DIRECT, "Direct model"), (61, "b", own, MIXING, "Mixing model")):
        a = add(x0, 13.5, 34, 37)
        diagonal(a, lim); dots(a, T.home_spearman[rb], T.tot_spearman[rb], c); label_points(a, T.home_spearman[rb].to_numpy(), T.tot_spearman[rb].to_numpy(), rb)
        a.set_xticks(tk); a.set_yticks(tk); a.set_xlabel("HepG2 (training cell line)"); a.set_ylabel("K562 (transfer)" if s == "a" else "")
        a.set_title(title, loc="left"); letter(a, s, dx=-12 if s == "a" else -8, dy=5)
    c = add(107, 13.5, 30, 37)
    diagonal(c, (0.80, 0.96)); dots(c, dr.tot_spearman[rb], own.tot_spearman[rb], OBS); label_points(c, dr.tot_spearman[rb].to_numpy(), own.tot_spearman[rb].to_numpy(), rb)
    c.set_xticks([0.8, 0.85, 0.9, 0.95], ["0.80", "0.85", "0.90", "0.95"]); c.set_yticks([0.8, 0.85, 0.9, 0.95], ["0.80", "0.85", "0.90", "0.95"])
    c.set_xlabel("Direct model"); c.set_ylabel("Mixing model"); c.set_title("On K562: the two models", loc="left"); letter(c, "c", dx=-12, dy=5)
    fig.text(15 / W, 1.3 / 61, "Gene totals, Spearman's $\\mathit{R}$ on test genes. Models trained on HepG2, applied to K562 with K562 RNA-seq (9 proteins).", fontsize=6.5, color=INK2, va="bottom")
    save(fig, "fig24b_transfer_totals_summary")


def fig24c():                                 # 形状:K562 对 HepG2;模型对 K562 的两个重复;保留多少对数据本身的重复性 / profiles on K562
    own, dr, rb = transfer()
    fig, add = canvas(61)
    P = [("a", "Window PCC, Mixing model", own.home_win_pcc, own.win_pcc, "HepG2 (training cell line)", "K562 (transfer)", (0.1, 0.7), [0.2, 0.4, 0.6]),
         ("b", "On K562: model against replicates", own.rep_win_pcc, own.win_pcc, "PCC between K562 replicates", "PCC, Mixing model", (0.05, 0.6), [0.2, 0.4, 0.6])]
    for (s, title, xs, ys, xl, yl, lim, tk), x0 in zip(P, (15, 61)):
        a = add(x0, 13.5, 34, 37)
        diagonal(a, lim); dots(a, xs[rb], ys[rb], MIXING); label_points(a, xs[rb].to_numpy(), ys[rb].to_numpy(), rb)
        a.set_xticks(tk); a.set_yticks(tk); a.set_xlabel(xl); a.set_ylabel(yl); a.set_title(title, loc="left"); letter(a, s, dx=-12, dy=5)
    c = add(107, 13.5, 30, 37)
    x, y = (own.rep_win_pcc / own.home_rep_win_pcc)[rb].to_numpy(), (own.win_pcc / own.home_win_pcc)[rb].to_numpy()
    diagonal(c, (0.45, 1.4)); dots(c, x, y, MIXING); label_points(c, x, y, rb)
    c.set_xticks([0.6, 0.8, 1.0, 1.2], ["0.6", "0.8", "1.0", "1.2"]); c.set_yticks([0.6, 0.8, 1.0, 1.2], ["0.6", "0.8", "1.0", "1.2"])
    c.set_xlabel("Replicate PCC, K562 / HepG2"); c.set_ylabel("Model PCC, K562 / HepG2"); c.set_title("Kept in transfer", loc="left"); letter(c, "c", dx=-12, dy=5)
    c.text(0.05, 0.95, f"Pearson $\\mathit{{r}}$ = {np.corrcoef(x, y)[0, 1]:.2f}", transform=c.transAxes, va="top", fontsize=6.5)
    fig.text(15 / W, 1.3 / 61, "300-nt windows at peaks of test genes. The Direct model's PCC is within 0.01 of the Mixing model's for every protein.", fontsize=6.5, color=INK2, va="bottom")
    save(fig, "fig24c_transfer_profiles_summary")


# ---------- 21 单个基因上的形状 / individual profiles ----------
def nice(v):                                  # 纵轴上限:向上取到 1、2、3、4、5、6、8 x 10^k / axis maximum rounded up to a round number
    e = 10 ** np.floor(np.log10(max(v, 1e-9)))
    return float(next(m * e for m in (1, 2, 3, 4, 5, 6, 8, 10) if m * e >= v * 0.999))


def gene_model(ax, ex, L, unit=1e3):           # 基因结构:线 = 内含子,方块 = 外显子 / line = introns, boxes = exons
    d = np.diff(np.concatenate([[0], ex.astype(int), [0]]))
    ax.set_xlim(0, L / unit); ax.set_ylim(-1, 1); ax.axis("off")
    ax.plot([0, L / unit], [0, 0], color=OBS, lw=0.5)
    for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        ax.add_patch(plt.Rectangle((s / unit, -0.7), (e - s) / unit, 1.4, fc=OBS, ec="none", zorder=3))


def fig21a():                                 # 同一个测试基因上 12 个蛋白的实测和预测(BPNet 图 1e 的排法)/ 12 proteins on one shared test gene
    Z = np.load(glob.glob(f"{OUT}/data/tracks_*.npz")[0], allow_pickle=True)
    gid, ex, B = str(Z["gene_id"]), Z["is_exon"], 25
    L = len(ex)
    e = np.arange(0, L, B)
    x, bs = (e + B / 2) / 1e3, lambda a: np.add.reduceat(a, e)
    fig, add = canvas(66)
    for k, rbp in enumerate(RBPS):
        col, row = divmod(k, 6)
        x0, y0 = 17.5 + col * 70.5, 55.0 - row * 8.3
        r = pd.read_parquet(f"{C.result_dir(rbp, CELL, 'mine')}/genes.parquet").set_index("gene_id").pcc100[gid]
        for a, v, c in ((add(x0, y0, 42.5, 3.3), bs(Z[f"obs_{rbp}"]), OBS), (add(x0, y0 - 3.7, 42.5, 3.3), bs(Z[f"lam_mine_{rbp}"]), MIXING)):
            top = nice(v.max())
            a.bar(x, v, B / 1e3, color=c, lw=0)
            a.set_xlim(0, L / 1e3); a.set_ylim(0, top); a.set_xticks([]); a.set_yticks([top], [f"{top:g}"]); a.tick_params(labelsize=5.5, length=1.5, pad=1)
            if c == OBS:
                a.text(-0.135, -0.06, rbp, transform=a.transAxes, ha="right", va="center", fontweight="bold", fontsize=6.5)
                a.text(1.015, -0.06, f"$\\mathit{{r}}$ = {r:.2f}", transform=a.transAxes, va="center", fontsize=6.5)
                if k == 0:
                    letter(a, "a", dx=-17, dy=2.4)
        if row == 5:
            g = add(x0, y0 - 6.9, 42.5, 2.4); gene_model(g, ex, L)
            g.text(-0.012, 0.5, "5′", transform=g.transAxes, ha="right", va="center", fontsize=6, color=INK2); g.text(1.012, 0.5, "3′", transform=g.transAxes, va="center", fontsize=6, color=INK2)
            for kb in (0, 5, 10):             # 基因内的位置(kb)/ position in the gene (kb)
                g.plot([kb, kb], [-1.25, -1.75], color=INK2, lw=0.5, clip_on=False); g.text(kb, -2.0, f"{kb} kb" if kb else "0", ha="center", va="top", fontsize=5.5, color=INK2)
    y = 1 - 2.6 / 66
    t1 = fig.text(17.5 / W, y, "Crosslinks per 25 nt on", va="center", fontsize=7.5)
    t2 = fig.text(0, 0, " SURF4", fontsize=7.5, fontstyle="italic")
    t3 = fig.text(0, 0, " (test gene)", fontsize=7.5)
    rr = fig.canvas.get_renderer()
    for a, b in ((t1, t2), (t2, t3)):          # 斜体的基因名接在后面 / the italic gene name follows on the same line
        b.set_position((fig.transFigure.inverted().transform((a.get_window_extent(rr).x1, 0))[0], y)); b.set_va("center")
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc=OBS), plt.Rectangle((0, 0), 1, 1, fc=MIXING)], ["observed", "predicted, Mixing model"],
               loc="center right", bbox_to_anchor=(0.995, y), ncol=2, handlelength=0.9, handleheight=0.8, fontsize=7)
    fig.text(17.5 / W, 0.8 / 66, f"{Z['chrom']}:{int(Z['start']):,}–{int(Z['end']):,}, minus strand. Numbers at the tracks: axis maxima. $\\mathit{{r}}$: observed against predicted, 100-nt bins.",
             va="bottom", fontsize=6, color=INK2)
    save(fig, "fig21a_profile_tracks")


# ---------- 22 峰、归因、motif / peaks, attributions, motifs ----------
EX = dict(RBFOX2=("ENSG00000099904.15:8317", "ZDHHC8"), QKI=("ENSG00000182473.21:11743", "EXOC7"), HNRNPC=("ENSG00000156639.11:35874", "ZFAND3"),
          HNRNPA1=("ENSG00000145192.12:5928", "AHSG"), HNRNPK=("ENSG00000204991.10:3293", "SPIRE2"), HNRNPL=("ENSG00000150457.8:16804", "LATS2"),
          PCBP2=("ENSG00000087460.24:2371", "GNAS"), PTBP1=("ENSG00000197594.12:9713", "ENPP1"), U2AF2=("ENSG00000123562.16:3543", "MORF4L2"),
          SRSF1=("ENSG00000144381.16:11025", "HSPD1"), IGF2BP3=("ENSG00000213699.8:15698", "SLC35F6"), PABPN1=("ENSG00000153944.10:427156", "MSI2"))
ORDER = ["RBFOX2", "QKI", "HNRNPC", "HNRNPL", "PCBP2", "PTBP1", "U2AF2", "HNRNPA1", "HNRNPK", "SRSF1", "IGF2BP3", "PABPN1"]   # 先是 motif 对得上的 / own motif recovered first
BAND = "#e3e6f3"
bits = lambda m: m * (2 + (m * np.log2(np.clip(m, 1e-9, 1))).sum(1, keepdims=True))   # 概率 -> 信息量 / probabilities -> bits


def logo(ax, M, x=None):                      # 字母图:高度 = 这一列的数值 / letters scaled by the column values
    import logomaker
    df = pd.DataFrame(np.asarray(M, float), columns=list("ACGU"), index=np.arange(len(M)) if x is None else x)
    logomaker.Logo(df, ax=ax, color_scheme=NT, font_name="Nimbus Sans", font_weight="bold", show_spines=False, width=0.92, vpad=0.02)


def motif_pair(rbp, model, cluster=None):     # 模型的一类 motif 和 CisBP-RNA 里这个蛋白自己的 motif,对齐好 / a cluster motif and the protein's own CisBP-RNA motif, aligned
    from drg_tools.io_utils import readin_motif_files
    R = pd.read_csv(f"{C.RESULTS}/cisbp_check/own_motif_check.tsv", sep="\t")
    R = R[(R.rbp == rbp) & (R.model == model)]
    r = R[R.cluster == cluster].iloc[0] if cluster is not None else R[R.effect > 0].sort_values("seqlets", ascending=False, kind="stable").iloc[0]
    Q, names, _ = readin_motif_files(f"{C.result_dir(rbp, CELL, model)}/motifs/clusters_pfm.meme")
    mine = bits(np.asarray(Q[list(names.astype(int)).index(r.cluster)], float))
    cid = r.own_motif_tomtom.split()[0]
    known = bits(np.loadtxt(f"{C.CISBP}/pwms_all_motifs/{cid}.txt", skiprows=1, usecols=(1, 2, 3, 4), ndmin=2))
    score = lambda o: sum(known[i] @ mine[i - o] for i in range(max(o, 0), min(len(known), o + len(mine))))
    o = max(range(1 - len(mine), len(known)), key=score)
    pad = lambda m, s, n: np.vstack([np.zeros((s, 4)), m, np.zeros((n - s - len(m), 4))])
    n = max(max(-o, 0) + len(known), max(o, 0) + len(mine))
    return pad(mine, max(o, 0), n), pad(known, max(-o, 0), n), r, cid


def example(fig, add, x0, y0, rbp):            # 一个蛋白一格(RBPNet 图 4a 的排法):Obs、Pred、归因,motif 在小框里放大,右边是 motif 对照
    P = pd.read_csv(f"{OUT}/data/peaks_{rbp}.tsv", sep="\t")
    i = int(np.flatnonzero(P.peak == EX[rbp][0])[0])
    r, Z = P.iloc[i], np.load(f"{OUT}/data/peaks_{rbp}.npz", allow_pickle=True)
    obs, lam, att, x = Z["obs"][i], Z["lam_mine"][i], Z["att"][i], np.arange(-50, 51)
    a1, a2, a3 = add(x0 + 9.5, y0 + 19.8, 38, 4.0), add(x0 + 9.5, y0 + 14.9, 38, 4.0), add(x0 + 9.5, y0 + 4.0, 38, 9.6)
    for a, v, c, s in ((a1, obs, OBS, "Obs"), (a2, lam, MIXING, "Pred")):
        top = nice(max(obs.max(), lam.max()))
        a.bar(x, v, 0.85, color=c, lw=0)
        a.set_xlim(-50.6, 50.6); a.set_ylim(0, top); a.set_xticks([]); a.set_yticks([top], [f"{top:g}"]); a.tick_params(labelsize=5.5, length=1.5, pad=1)
        a.text(-0.155, 0.45, s, transform=a.transAxes, ha="right", va="center", fontsize=6.5)
    s1 = att.sum(1)                                                  # 每个位置上实际碱基的归因 / attribution of the actual base at each position
    v, lo, hi = nice(s1.max()), int(r.lo), int(r.hi)
    logo(a3, att, x)
    a3.axvspan(lo - 50.5, hi - 49.5, color=BAND, lw=0, zorder=-5); a3.axhline(0, color=INK, lw=0.4, zorder=1)
    a3.set_xlim(-50.6, 50.6); a3.set_ylim(min(s1.min() * 1.15, -0.1 * v), v); a3.set_yticks([0, v], ["0", f"{v:g}"]); a3.set_xticks([-50, -25, 0, 25, 50]); a3.tick_params(labelsize=5.5, length=1.5, pad=1)
    a3.spines.bottom.set_position(("outward", 1)); a3.text(-0.155, 0.5, "Attr.", transform=a3.transAxes, ha="right", va="center", fontsize=6.5)
    t = a1.annotate(rbp, (0, 1), (-8.5 * PT, 1.6 * PT), "axes fraction", "offset points", fontsize=7.5, fontweight="bold", va="bottom")
    t2 = a1.annotate(EX[rbp][1], (1, 0), (3, 0), t, "offset points", fontsize=6.5, fontstyle="italic", va="bottom", color=INK2)
    a1.annotate(f" {r.region}, {r.chrom}:{int(r.genome_pos) - 50:,}–{int(r.genome_pos) + 50:,} ({r.strand})".replace("(-)", "(−)"), (1, 0), (0.5, 0), t2, "offset points", fontsize=6, va="bottom", color=INK2)
    # 放大:motif 两侧各多 2 nt,放在归因少的那一边(BPNet 图 2b 的小框)/ zoom of the motif +-2 nt in an inset on the emptier side
    k0, k1 = max(lo - 2, 0), min(hi + 3, 101)
    left = np.abs(s1[:36]).sum() <= np.abs(s1[65:]).sum() if 36 <= (lo + hi) / 2 <= 64 else (lo + hi) / 2 > 50
    p = a3.get_position()
    z = fig.add_axes([p.x0 + (0.02 if left else 0.63) * p.width, p.y0 + 0.50 * p.height, 0.35 * p.width, 0.50 * p.height], zorder=6)
    z.patch.set_facecolor(BAND); z.patch.set_alpha(1)
    logo(z, att[k0:k1], np.arange(k0, k1))
    z.set_xlim(k0 - 0.7, k1 - 0.3); z.set_ylim(min(s1[k0:k1].min() * 1.1, 0), s1[k0:k1].max() * 1.1); z.set_xticks([]); z.set_yticks([])
    for sp in z.spines.values():
        sp.set_visible(True); sp.set_color("#9aa0bd"); sp.set_linewidth(0.4)
    xa = (lo - 50.5) if left else (hi - 49.5)                        # 细线从底色带连到小框 / a thin line from the band to the inset
    a3.annotate("", (xa, 0.40 * v), ((0.37 if left else 0.63), 0.62), xycoords="data", textcoords="axes fraction", arrowprops=dict(arrowstyle="-", lw=0.4, color="#9aa0bd", shrinkA=0, shrinkB=0))
    mine, known, m, cid = motif_pair(rbp, "mine", int(r.cluster))
    for yy, M, lab in ((17.9, mine, f"Model, $\\mathit{{n}}$ = {int(m.seqlets):,}"), (6.4, known, f"CisBP-RNA {cid.split('_')[0]}")):
        q = add(x0 + 51.5, y0 + yy, 15.5, 5.2)
        logo(q, M); q.set_xlim(-0.6, len(M) - 0.4); q.set_ylim(0, 2); q.set_xticks([]); q.set_yticks([0, 2]); q.tick_params(labelsize=5, length=1.2, pad=1)
        q.spines.bottom.set_visible(False); q.axhline(0, color=INK, lw=0.4)
        q.text(-0.12, 1.07, lab, transform=q.transAxes, fontsize=5.8, color=INK2, va="bottom")
    return a1, a3


def fig22a(part):                             # 12 个蛋白分三张,每张四个 / twelve proteins on three figures of four
    fig, add = canvas(64)
    for k, rbp in enumerate(ORDER[4 * part:4 * part + 4]):
        col, row = k % 2, k // 2
        a1, a3 = example(fig, add, 2.0 + col * 69.3, 35.3 - row * 29.0, rbp)
        if row == 1:
            a3.set_xlabel("Position relative to the peak summit (nt)", fontsize=6.5, labelpad=1)
    fig.text(11.8 / W, 0.5 / 64, "Obs, Pred: crosslinks per nt (Mixing model). Attr.: contribution of each base to the predicted peak. Logos: bits; $\\mathit{n}$ = seqlets.",
             va="bottom", fontsize=6, color=INK2)
    save(fig, f"fig22{'abc'[part]}_attributions_{part + 1}")


def verdicts(model="mine"):                   # 和 README 7.6 同一个标准 / the criteria of README 7.6
    S = pd.read_csv(f"{C.RESULTS}/cisbp_check/summary.tsv", sep="\t")
    S = S[S.model == model].set_index("rbp")
    same = S.top_own_both.astype(bool) & (S.top_own_rank <= 3)
    diff = (S.own_share_of_raising < 0.05) & ~(S.top_own_rank <= 10)
    return S.assign(verdict=np.where(same, "same", np.where(diff, "different", "similar")))


def fig22d():                                 # 每个蛋白:CisBP-RNA 里它自己的 motif,旁边是模型最大的一类(RBPNet 图 4e 的排法)/ own CisBP-RNA motif next to the model's largest cluster
    S = verdicts()
    fig, add = canvas(63)
    for k, rbp in enumerate(ORDER):
        col, row = divmod(k, 6)
        x0, y0 = 16.5 + col * 69.5, 49.6 - row * 8.9
        mine, known, m, cid = motif_pair(rbp, "mine")
        n = max(len(mine), 12)
        for xx, M in ((0, known), (21.3, mine)):
            q = add(x0 + xx, y0, 19.3, 6.4)
            logo(q, M); q.set_xlim(-0.6 - (n - len(M)) / 2, len(M) - 0.4 + (n - len(M)) / 2); q.set_ylim(0, 2); q.set_xticks([]); q.set_yticks([0, 2] if xx == 0 else []); q.tick_params(labelsize=5, length=1.2, pad=1)
            q.spines.bottom.set_visible(False); q.axhline(0, color=INK, lw=0.4)
            if xx:
                q.spines.left.set_visible(False)
            if row == 0:
                q.set_title("CisBP-RNA" if xx == 0 else "Model", fontsize=6.5, color=INK2, pad=3)
        q.text(-1.28, 0.5, rbp, transform=q.transAxes, ha="right", va="center", fontweight="bold", fontsize=6.5)
        q.text(1.03, 0.62, f"{int(m.seqlets):,} / {int(S.seqlets[rbp]):,}", transform=q.transAxes, va="center", fontsize=6)
        q.text(1.03, 0.22, S.verdict[rbp], transform=q.transAxes, va="center", fontsize=6, color=INK2)
        if row == 0:
            q.text(1.03, 1.0, "seqlets", transform=q.transAxes, va="bottom", fontsize=6.5, color=INK2)
    fig.text(4 / W, 1.2 / 63, "CisBP-RNA: the protein's own motif. Model: largest signal-raising cluster (Mixing model, test genes); seqlets: in it / all. Logos in bits.",
             va="bottom", fontsize=6, color=INK2)
    save(fig, "fig22d_motifs_cisbp")


def fig22e():                                 # 汇总:每个蛋白多少个峰;多少 seqlet 落在自己的 motif 上,两个模型比 / peaks per protein; share of seqlets on the own motif, both models
    S = {m: verdicts(m) for m in C.MODELS}
    J = {r: json.load(open(f"{C.result_dir(r, CELL, 'mine')}/motifs/summary.json"))["by_region"] for r in RBPS}
    rb = sorted(RBPS, key=lambda r: -(J[r]["intron"]["peaks"] + J[r]["exon"]["peaks"]))
    fig, add = canvas(58)
    a = add(21, 11, 47, 39)
    a.set_xscale("log"); a.set_xlim(8, 2e4); a.set_ylim(len(rb) - 0.4, -0.6)
    yy = np.arange(len(rb))
    dots(a, [J[r]["intron"]["peaks"] for r in rb], yy - 0.16, "#0a6b50", label="intron"); dots(a, [J[r]["exon"]["peaks"] for r in rb], yy + 0.16, "#d9730d", label="exon")
    a.hlines(yy, 8, 2e4, color="#e4e4e2", lw=0.5, zorder=0)
    a.set_yticks(range(len(rb)), rb); a.tick_params(axis="y", length=0, pad=4); a.spines.left.set_visible(False)
    a.set_xticks([10, 100, 1000, 10000], ["10", "100", "1,000", "10,000"]); a.minorticks_off(); a.set_xlabel("Peaks on test genes")
    a.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, handlelength=0.8, columnspacing=1.0); letter(a, "a", dx=-19, dy=3)
    b = add(92, 11, 39, 39)
    x, y = 100 * S["direct"].own_share_of_raising[RBPS].to_numpy(), 100 * S["mine"].own_share_of_raising[RBPS].to_numpy()
    diagonal(b, (-4, 104)); dots(b, x, y, OBS); label_points(b, x, y, RBPS)
    b.set_xticks([0, 50, 100]); b.set_yticks([0, 50, 100]); b.set_xlabel("Direct model (%)"); b.set_ylabel("Mixing model (%)")
    b.set_title("Seqlets on the own CisBP-RNA motif", loc="left"); letter(b, "b", dx=-12, dy=3)
    fig.text(21 / W, 1.2 / 58, "a: peaks found in both replicates. b: share of signal-raising seqlets in clusters that match the protein's own motif.", fontsize=6, color=INK2, va="bottom")
    save(fig, "fig22e_motif_summary")


# ---------- 21 形状的相关 / correlation of profiles ----------
def fig21b():                                 # 每个蛋白一个点:模型对两个重复互相比(RBPNet 图 2b 的画法,边上是箱线图)/ model against replicates, one point per protein
    Pm = {(r, m): metrics(r, m)[0]["profile"] for r in RBPS for m in C.MODELS}
    g = lambda key, m="mine": np.array([Pm[r, m][key] for r in RBPS])
    fig, add = canvas(62)
    P = [("a", "300-nt windows at peaks", g("window_pcc_replicates"), g("window_pcc"), (0.1, 0.32), (0.1, 0.7), [0.1, 0.2, 0.3], [0.2, 0.4, 0.6]),
         ("b", "Whole genes, 100-nt bins", g("gene_pcc_100nt_replicates"), g("gene_pcc_100nt"), (0.5, 0.82), (0.5, 0.9), [0.5, 0.6, 0.7, 0.8], [0.5, 0.6, 0.7, 0.8, 0.9])]
    for (s, title, x, y, lim, ylim, tk, ytk), x0 in zip(P, (16, 86)):
        a = add(x0, 12.5, 46, 37)
        a.plot([0, 1], [0, 1], color=INK, lw=0.6, dashes=(3, 2.2), zorder=1); a.set_xlim(lim); a.set_ylim(ylim)
        dots(a, x, y, MIXING); label_points(a, x, y, RBPS)
        a.set_xticks(tk); a.set_yticks(ytk); a.set_xlabel("PCC, replicate 1 against replicate 2"); a.set_ylabel("PCC, Mixing model")
        for b, v, vert in ((add(x0, 50.3, 46, 2.4), x, False), (add(x0 + 46.8, 12.5, 2.4, 37), y, True)):   # 边上的箱线图 / marginal box plots
            b.boxplot([v], vert=vert, widths=0.6, showfliers=False, patch_artist=True, boxprops=dict(facecolor=matplotlib.colors.to_rgba(MIXING if vert else REP, 0.25), edgecolor=INK, linewidth=0.5),
                      medianprops=dict(color=INK, linewidth=0.9), whiskerprops=dict(color=INK, linewidth=0.5), capprops=dict(linewidth=0))
            (b.set_ylim if vert else b.set_xlim)(ylim if vert else lim); b.axis("off")
        a.annotate(title, (0, 1), (0, 5.2 * PT), "axes fraction", "offset points", fontsize=7, va="bottom"); letter(a, s, dx=-13, dy=7.5)
    d = np.abs(g("window_pcc", "direct") - g("window_pcc", "mine")).max()
    fig.text(16 / W, 1.2 / 62, f"One point per protein (a: mean over windows; b: median over genes), test genes. Boxes: the 12 proteins. Direct: within {d:.3f} in a.",
             fontsize=6, color=INK2, va="bottom")
    save(fig, "fig21b_profile_pcc")


def fig21c():                                 # 每个蛋白:窗口 PCC 的分布(RBPNet 图 3a 的箱线图)/ per protein: distribution of the window PCC
    Wd = pd.read_parquet(f"{OUT}/data/window_pcc.parquet")
    fig, add = canvas(58)
    a = add(14, 15.5, 123, 35)
    for i, rbp in enumerate(RBPS):
        w = Wd[Wd.rbp == rbp]
        for j, (v, c) in enumerate(((w.pcc[w.model == "direct"], DIRECT), (w.pcc[w.model == "mine"], MIXING), (w.replicates[w.model == "mine"], REP))):
            a.boxplot([v.dropna().to_numpy()], positions=[i + (j - 1) * 0.26], widths=0.21, showfliers=False, patch_artist=True, whis=(5, 95),
                      boxprops=dict(facecolor=matplotlib.colors.to_rgba(c, 0.2), edgecolor=c, linewidth=0.7), medianprops=dict(color=c, linewidth=1.3),
                      whiskerprops=dict(color=c, linewidth=0.6), capprops=dict(linewidth=0))
    a.axhline(0, color=INK2, lw=0.4, zorder=0)
    a.set_xticks(range(len(RBPS)), RBPS, rotation=35, ha="right", rotation_mode="anchor"); a.set_xlim(-0.6, len(RBPS) - 0.4); a.tick_params(axis="x", length=0, pad=3)
    a.set_ylim(-0.2, 1.0); a.set_yticks([0, 0.5, 1.0], ["0", "0.5", "1"]); a.set_ylabel("PCC per 300-nt window")
    a.legend([plt.Rectangle((0, 0), 1, 1, fc=matplotlib.colors.to_rgba(c, 0.2), ec=c, lw=0.7) for c in (DIRECT, MIXING, REP)], ["Direct", "Mixing", "Replicate 1 against 2"],
             loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, handlelength=1.1, handleheight=0.8)
    n = Wd[Wd.model == "mine"].groupby("rbp").size()
    for i, rbp in enumerate(RBPS):
        a.text(i, -0.19, f"{n[rbp] / 1e3:.0f}k", ha="center", va="bottom", fontsize=5.5, color=INK2)
    fig.text(14 / W, 1.2 / 58, "Windows at crosslink peaks of test genes (number below each group). Box: quartiles and median; whiskers: 5th to 95th percentile.", fontsize=6, color=INK2, va="bottom")
    save(fig, "fig21c_profile_pcc_distributions")


FIGS = {"20a": lambda: totals_grid("direct", "fig20a_totals_direct", "a"), "20b": lambda: totals_grid("mine", "fig20b_totals_mixing", "b"), "20c": fig20c,
        "23": fig23, "24a": lambda: totals_grid("mine", "fig24a_transfer_totals", "a", cell="K562", src="transfer_from_HepG2",
                                                 rbps=sorted(p.split("/")[-4] for p in glob.glob(f"{C.RESULTS}/*/K562/mine/transfer_from_HepG2_metrics.json"))),
        "24b": fig24b, "24c": fig24c, "21a": fig21a, "22a": lambda: fig22a(0), "22b": lambda: fig22a(1), "22c": lambda: fig22a(2), "22d": fig22d, "22e": fig22e, "21b": fig21b, "21c": fig21c}

if __name__ == "__main__":
    C.mk(OUT)
    for n in sys.argv[1:] or list(FIGS):
        FIGS[n]()
