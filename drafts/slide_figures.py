#!/usr/bin/env python
# 幻灯片 Results 部分的五张图(第 20、21、22、24、26 页)。草稿:满意以后再决定放不放进 scripts/。
#   颜色和字体沿用幻灯片本身:底色 #fafafa,字体 Nimbus Sans,实测 = 深灰,来自前体 = 绿,来自成熟 = 橙;
#   两个模型 Direct = 蓝、Mixing = 深红(这一对在该底色上用配色校验程序查过,色觉障碍下也分得开)。
#   每张图 140 mm 宽,按最终大小设计,可以直接放进 16:9 的 Beamer 页面(\includegraphics 不用缩放)。
#   数据:已有的结果文件,加上 drafts/slide_figures_data.py 提取的两份(results/slides/data/)。
# 输出 / output: results/slides/fig<页码>_<名字>.pdf(矢量,透明底)和 .png(300 dpi,幻灯片底色)
# The five figures of the Results slides (20, 21, 22, 24, 26). Colours and font follow the deck itself; every figure is 140 mm
# wide and designed at final size for a 16:9 Beamer page. Data: existing result files plus the two extracts in results/slides/data/.
# 用法 / usage: python drafts/slide_figures.py [20 21 22 24 26]
import json, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch, Polygon
from matplotlib.path import Path

sys.path.insert(0, "/home/fgsasse_lrs_3/data/eclip_encode/scripts")
import config as C

OUT, RBP, CELL = f"{C.PROJ}/results/slides", "RBFOX2", "HepG2"
SURF, INK, INK2, GRID, AXIS = "#fafafa", "#1a1a1a", "#6b6b6b", "#e7e7e7", "#b9b6ad"
OBS, PRE, MAT, DIRECT, MIXING, REF, BAND = "#2b2f36", "#0a6b50", "#d9730d", "#2a78d6", "#a61e3c", "#9a9ea6", "#e7eaf4"
W, PT = 140.0, 72 / 25.4                      # 画布宽(mm);1 mm 合多少 pt / canvas width (mm); points per mm
plt.rcParams.update({
    "font.family": ["Nimbus Sans", "Liberation Sans"], "font.size": 7, "text.color": INK, "pdf.fonttype": 3,
    "axes.facecolor": "none", "axes.linewidth": 0.6, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.labelsize": 7, "axes.labelpad": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "xtick.major.size": 2.2, "ytick.major.size": 2.2, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.pad": 2, "ytick.major.pad": 2,
    "legend.frameon": False, "legend.fontsize": 6.5, "legend.handletextpad": 0.4, "legend.borderaxespad": 0, "legend.columnspacing": 1.2})


def canvas(h):                                # 140 mm 宽的画布;add(x, y, w, h) 用毫米放坐标轴 / a 140-mm canvas with axes placed in millimetres
    fig = plt.figure(figsize=(W / 25.4, h / 25.4))
    return fig, lambda x, y, w, hh, **k: fig.add_axes([x / W, y / h, w / W, hh / h], **k)


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", transparent=True)
    fig.savefig(f"{OUT}/{name}.png", dpi=300, facecolor=SURF)
    plt.close(fig)
    print("->", f"{OUT}/{name}.pdf / .png")


def head(ax, text, sub=None, dy=2.2, dx=0):   # 面板标题(粗体)和灰色副标题;dx、dy 以 mm 计 / panel title (bold) and a grey subtitle, offsets in mm
    t = ax.annotate(text, (0, 1), (dx * PT, (dy + (3.0 if sub else 0)) * PT), "axes fraction", "offset points", fontsize=7.5, fontweight="bold", va="bottom")
    if sub:
        ax.annotate(sub, (0, 1), (dx * PT, dy * PT), "axes fraction", "offset points", fontsize=6.5, color=INK2, va="bottom")
    return t


def after(ax, prev, text, **k):               # 紧接在上一段字后面再写一段(换样式用)/ more text right after a previous piece, for a change of style
    return ax.annotate(text, (1, 0), (0.7, 0), prev, "offset points", va="bottom", **k)


def dot(ax, x, y, color, hollow=False, ms=5.2, **k):   # 圆点,外面一圈底色 / a dot with a surface ring
    ax.plot(x, y, "o", ms=ms, mfc=SURF if hollow else color, mec=color if hollow else SURF, mew=1.2 if hollow else 0.8, clip_on=False, zorder=4, **k)


def hbar(ax, x0, x1, y, h, color, r=1.3):     # 横条:数据一端圆角,基线一端直角(r 以 pt 计)/ a bar with a rounded data end and a square baseline end
    bb, (xa, xb), (ya, yb) = ax.get_window_extent(), ax.get_xlim(), ax.get_ylim()
    k = 72 / ax.figure.dpi
    rx, ry = r * abs(xb - xa) / (bb.width * k), min(r * abs(yb - ya) / (bb.height * k), h / 2)
    rx = min(rx, abs(x1 - x0)) * (1 if x1 >= x0 else -1)
    v = [(x0, y - h / 2), (x1 - rx, y - h / 2), (x1, y - h / 2), (x1, y - h / 2 + ry), (x1, y + h / 2 - ry), (x1, y + h / 2), (x1 - rx, y + h / 2), (x0, y + h / 2), (x0, y - h / 2)]
    c = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(v, c), fc=color, ec="none", zorder=3))


def rows(ax, names, labels=True):             # 每个蛋白一行:浅色横线,不画纵轴 / one row per protein: hairline guides, no y axis
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.hlines(range(len(names)), *ax.get_xlim(), color=GRID, lw=0.6, zorder=1)
    ax.spines.left.set_visible(False)
    ax.set_yticks(range(len(names)), names if labels else [""] * len(names))
    ax.tick_params(axis="y", length=0, pad=5, labelsize=7, labelcolor=INK)


def metrics(rbp, model, cell=CELL):
    d = C.result_dir(rbp, cell, model)
    return json.load(open(f"{d}/metrics.json")), json.load(open(f"{d}/ci_ce.json"))


# ---- 第 20 页:一个测试基因上的实测和预测,加两个模型的形状相关 / slide 20: observed and predicted profile of a test gene ----
def fig20():
    Z = np.load(f"{OUT}/data/example_{RBP}_ENSG00000099904.npz", allow_pickle=True)
    obs, lam, q, ex = Z["obs"], Z["lam_mine"], Z["q_mine"], Z["is_exon"]
    L, B = len(obs), 25
    e = np.arange(0, L, B)
    x, bs = (e + B / 2) / 1e3, lambda a: np.add.reduceat(a, e)
    fig, add = canvas(62)
    a1, g, a2 = add(13, 43, 80, 12.5), add(13, 38.4, 80, 3.4), add(13, 24.7, 80, 12.5)
    a1.bar(x, bs(obs), B / 1e3, color=OBS, lw=0)
    a2.bar(x, bs(lam * q), B / 1e3, color=PRE, lw=0)
    a2.bar(x, bs(lam * (1 - q)), B / 1e3, bottom=bs(lam * q), color=MAT, lw=0)
    for a in (a1, a2):
        a.set_xlim(0, L / 1e3); a.set_ylim(0, 300); a.set_yticks([0, 150, 300]); a.set_xticks([])
    a2.invert_yaxis(); a2.spines.bottom.set_visible(False); a2.spines.top.set_visible(True)
    t = head(a1, "RBFOX2 crosslinks per 25 nt on")
    after(a1, after(a1, t, " ZDHHC8", fontsize=7.5, fontweight="bold", fontstyle="italic"), ", a test gene", fontsize=7.5, fontweight="bold")
    r = pd.read_parquet(f"{C.result_dir(RBP, CELL, 'mine')}/genes.parquet").set_index("gene_id").pcc100[str(Z["gene_id"])]
    a1.text(0.012, 0.80, "Observed", transform=a1.transAxes, fontweight="bold")
    a2.text(0.012, 0.12, "Predicted, Mixing model", transform=a2.transAxes, fontweight="bold")
    a1.text(0.988, 0.80, f"r = {r:.2f} (100-nt bins)", transform=a1.transAxes, ha="right", fontsize=6.5, color=INK2)
    a2.legend([Patch(fc=PRE), Patch(fc=MAT)], ["from pre-mRNA", "from mature mRNA"], loc="lower left", bbox_to_anchor=(0.62, 0.06), handlelength=0.9, handleheight=0.8, labelspacing=0.3)
    g.set_xlim(0, L / 1e3); g.set_ylim(-1, 1); g.axis("off")                    # 基因结构 / gene model
    d = np.diff(np.concatenate([[0], ex.astype(int), [0]]))
    g.plot([0, L / 1e3], [0, 0], color=OBS, lw=0.6)
    for s, t in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        g.add_patch(plt.Rectangle((s / 1e3, -0.62), (t - s) / 1e3, 1.24, fc=OBS, ec="none", zorder=3))
    g.plot([k for k in np.arange(0.6, L / 1e3, 0.9) if not ex[int(k * 1e3)]], [0] * sum(not ex[int(k * 1e3)] for k in np.arange(0.6, L / 1e3, 0.9)), ">", ms=2.4, mfc="none", mec=OBS, mew=0.5)
    g.text(-0.012, 0.5, "5′", transform=g.transAxes, ha="right", va="center", color=INK2); g.text(1.012, 0.5, "3′", transform=g.transAxes, va="center", color=INK2)
    a2.plot([L / 1e3 - 2, L / 1e3], [318, 318], color=INK2, lw=0.8, clip_on=False); a2.text(L / 1e3 - 1, 326, "2 kb", ha="center", va="top", fontsize=6.5, color=INK2)
    i, h = int(np.argmax(obs)), 30                                              # 放大:最高峰两侧各 30 nt,逐个核苷酸 / zoom: 30 nt either side of the summit
    z1, z2 = add(30, 9.6, 46, 6.4), add(30, 3.2, 46, 6.4)
    k = np.arange(-h, h + 1)
    z1.bar(k, obs[i - h:i + h + 1], 0.78, color=OBS, lw=0); z2.bar(k, (lam * q)[i - h:i + h + 1], 0.78, color=PRE, lw=0)
    z2.bar(k, (lam * (1 - q))[i - h:i + h + 1], 0.78, bottom=(lam * q)[i - h:i + h + 1], color=MAT, lw=0)
    for z in (z1, z2):
        z.set_xlim(-h - 0.6, h + 0.6); z.set_ylim(0, 100); z.set_yticks([0, 100] if z is z1 else [100]); z.set_xticks([])
        z.axvspan(-1.5, 4.5, color=BAND, lw=0, zorder=0)                         # UGCAUG
    z2.invert_yaxis(); z2.spines.bottom.set_visible(False); z2.spines.top.set_visible(True)
    z1.text(5.6, 82, "UGCAUG", fontsize=6.5, color="#4a4f8f", va="center"); z1.text(-h, 82, "per nucleotide", fontsize=6.5, color=INK2, va="center")
    z2.plot([h - 20, h], [108, 108], color=INK2, lw=0.8, clip_on=False); z2.text(h - 10, 113, "20 nt", ha="center", va="top", fontsize=6.5, color=INK2)
    f = lambda ax, p: fig.transFigure.inverted().transform(ax.transData.transform(p))
    fig.patches.append(Polygon([f(a2, ((i - h) / 1e3, 300)), f(a2, ((i + h) / 1e3, 300)), f(z1, (h + 0.6, 100)), f(z1, (-h - 0.6, 100))], closed=True, fc="#eeeeec", ec="none", transform=fig.transFigure, zorder=0))
    M = {m: metrics(RBP, m)[0]["profile"] for m in C.MODELS}                    # 右边:两种分辨率下的相关 / right: correlation at two resolutions
    b = add(113.5, 14.6, 20, 41)
    b.set_xlim(0, 0.8); b.set_ylim(8.1, -1.3); b.axis("off")
    head(b, "Correlation with observed", dx=-16.5)
    b.annotate("Pearson r over the test genes of RBFOX2", (0, 8.1), (-16.5 * PT, -3.2 * PT), "data", "offset points", fontsize=6.5, color=INK2, va="top")
    for y0, title, key in ((0, "300-nt windows at peaks", "window_pcc"), (4.9, "Whole gene, 100-nt bins", "gene_pcc_100nt")):
        b.annotate(title, (0, y0 - 0.95), (-16.5 * PT, 0), "data", "offset points", fontsize=7, color=INK2, va="baseline")
        for j, (name, v, c) in enumerate((("Mixing", M["mine"][key], MIXING), ("Direct", M["direct"][key], DIRECT), ("Replicates", M["mine"][key + "_replicates"], REF))):
            hbar(b, 0, v, y0 + j, 0.56, c)
            b.text(-0.035, y0 + j, name, ha="right", va="center"); b.text(v + 0.03, y0 + j, f"{v:.2f}", va="center")
    b.plot([0, 0], [-0.45, 2.45], color=AXIS, lw=0.6); b.plot([0, 0], [4.45, 7.35], color=AXIS, lw=0.6)
    save(fig, "fig20_profiles")


# ---- 第 21 页:每个基因的总数,预测对实测 / slide 21: gene totals, predicted against observed ----
def fig21():
    import data as D
    T = D.gene_table(RBP, CELL)
    rest = T[T.split != "test"]
    G = {m: pd.read_parquet(f"{C.result_dir(RBP, CELL, m)}/genes.parquet") for m in C.MODELS}
    M = {m: metrics(RBP, m)[0]["total"] for m in C.MODELS}
    P = [("Direct model", G["direct"].pred_total, G["direct"].N, DIRECT, M["direct"]["model"], "Predicted crosslinks per gene", "Observed crosslinks per gene"),
         ("Mixing model", G["mine"].pred_total, G["mine"].N, MIXING, M["mine"]["model"], "Predicted crosslinks per gene", None),
         ("Replicate 1 against 2", G["mine"].N_rep2 * rest.N_rep1.sum() / rest.N_rep2.sum(), G["mine"].N_rep1, "#70757d", M["mine"]["replicates"], "Replicate 2 (scaled)", "Replicate 1")]
    fig, add = canvas(57)
    lim = (0.75, 6e4)
    for (title, x, y, c, m, xl, yl), x0 in zip(P, (13, 54, 101)):
        ax = add(x0, 13, 36, 36)
        ax.fill_between(lim, [v / 2 for v in lim], [v * 2 for v in lim], color="#ecece9", lw=0, zorder=0)   # 2 倍以内 / within 2-fold
        ax.plot(lim, lim, color=AXIS, lw=0.6, zorder=1)
        ax.scatter(x + 1, y + 1, s=2.6, color=c, alpha=0.38, lw=0, zorder=2)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
        t, lab = [1, 11, 101, 1001, 10001], ["0", "10", "100", "1k", "10k"]          # 轴是 log(1 + x),刻度写真实的数 / a log(1 + x) axis labelled with the true counts
        ax.set_xticks(t, lab); ax.set_yticks(t, lab if yl else [""] * 5); ax.minorticks_off()
        ax.set_xlabel(xl); ax.set_ylabel(yl or "")
        head(ax, title)
        ax.text(0.96, 0.135, f"Spearman {m['spearman']:.2f}", transform=ax.transAxes, ha="right", fontweight="bold")
        ax.text(0.96, 0.045, f"{m['within_2fold']:.0%} within 2-fold", transform=ax.transAxes, ha="right")
    fig.text(13 / W, 1.3 / 57, f"RBFOX2, {len(G['mine']):,} test genes. Shaded band: within 2-fold (counted over genes with at least 20 crosslinks).", fontsize=6.5, color=INK2, va="bottom")
    save(fig, "fig21_totals")


# ---- 第 22 页:拆分,接缝读段上的核对 / slide 22: the split, checked at junction reads ----
def fig22():
    R = pd.read_csv(f"{OUT}/data/split_reads_{RBP}.tsv", sep="\t")
    S = {m: metrics(RBP, m)[1]["split_check"] for m in C.MODELS}
    fig, add = canvas(58)
    ax = add(13, 10.5, 36, 36)
    ax.plot([0, 1], [0, 1], color=AXIS, lw=0.6); ax.text(0.80, 0.86, "perfect", rotation=45, fontsize=6.5, color=INK2, ha="center", va="center")
    tab = []
    for m, c, name, off in (("direct", DIRECT, "Direct", (5, -1)), ("mine", MIXING, "Mixing", (-4, 7))):
        o = np.argsort(R[f"q_{m}"].to_numpy()); r = R.iloc[o]
        k = np.minimum((np.cumsum(r.n.to_numpy()) - 1) * 8 // r.n.sum(), 7)      # 按预测值分成读段数相等的 8 档 / eight bins of equal read count
        b = r.assign(w=r.n * r[f"q_{m}"]).groupby(k)[["pre", "n", "w"]].sum()
        ax.plot(b.w / b.n, b.pre / b.n, color=c, lw=1.4, solid_capstyle="round", zorder=3); dot(ax, b.w / b.n, b.pre / b.n, c, ms=4.6)
        ax.annotate(name, ((b.w / b.n).iloc[-1], (b.pre / b.n).iloc[-1]), off, textcoords="offset points", ha="left" if off[0] > 0 else "right", va="center")
        tab.append(pd.DataFrame(dict(model=m, reads=b.n, predicted=b.w / b.n, observed=b.pre / b.n)))
    pd.concat(tab).to_csv(f"{OUT}/data/fig22_calibration.tsv", sep="\t", index_label="bin")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_xlabel("Predicted pre-mRNA fraction"); ax.set_ylabel("Unspliced share of junction reads")
    head(ax, "Calibration", f"{S['mine']['reads']:,} junction reads of test genes, 8 bins")
    name = lambda a, j, s: a.annotate(s, (0, j), (-29 * PT, 0), "data", "offset points", va="center")   # 名字一列,左对齐 / a left-aligned name column
    b = add(92, 31, 40, 13.5); b.set_xlim(0, 0.75); b.set_ylim(2.6, -0.6); b.axis("off")       # 两个小图的 0 对齐在同一条竖线上 / both zero lines on one vertical
    head(b, "Mean pre-mRNA fraction", "at the junction reads", dx=-29); b.plot([0, 0], [-0.5, 2.5], color=AXIS, lw=0.6)
    for j, (s, v, c) in enumerate((("Observed", S["mine"]["observed_pre_fraction"], OBS), ("Mixing", S["mine"]["model_pre_fraction"], MIXING), ("Direct", S["direct"]["model_pre_fraction"], DIRECT))):
        hbar(b, 0, v, j, 0.56, c); name(b, j, s); b.text(v + 0.02, j, f"{v:.2f}", va="center")
    g = add(76, 9.5, 40, 9); g.set_xlim(-0.30, 0.45); g.set_ylim(1.6, -0.6); g.axis("off")
    head(g, "Gain over a constant fraction", "nats per read (0 = one fraction for all reads)", dx=-13); g.plot([0, 0], [-0.5, 1.5], color=AXIS, lw=0.6)
    for j, (s, m, c) in enumerate((("Mixing", "mine", MIXING), ("Direct", "direct", DIRECT))):
        v = S[m]["gain_over_constant"]
        hbar(g, 0, v, j, 0.56, c); name(g, j, s)
        g.text(v + (0.015 if v > 0 else -0.015), j, f"{v:+.2f}".replace("-", "−"), ha="left" if v > 0 else "right", va="center")
    save(fig, "fig22_split")


# ---- 第 24 页:12 个蛋白,三项读数 / slide 24: twelve proteins, three read-outs ----
def fig24():
    import glob
    rb = sorted(p.split("/")[-4] for p in glob.glob(f"{C.RESULTS}/*/{CELL}/mine/ci_ce.json"))
    X = {(r, m): metrics(r, m) for r in rb for m in C.MODELS}
    rb = sorted(rb, key=lambda r: -X[r, "mine"][1]["median"]["ratio"])          # 和第 25 页同一个顺序:c_i ÷ c_e 从大到小 / ordered by c_i / c_e as on slide 25
    P = [("Profiles", "window PCC", (0, 0.72), [0, 0.2, 0.4, 0.6], lambda a, b: a["profile"]["window_pcc"], lambda a: a["profile"]["window_pcc_replicates"]),
         ("Gene totals", "% of genes within 2-fold", (0, 100), [0, 25, 50, 75, 100], lambda a, b: 100 * a["total"]["model"]["within_2fold"], lambda a: 100 * a["total"]["replicates"]["within_2fold"]),
         ("Split", "gain over a constant, nats per read", (-0.72, 0.16), [-0.6, -0.4, -0.2, 0], lambda a, b: b["split_check"]["gain_over_constant"], None)]
    fig, add = canvas(62)
    tab = []
    for (title, sub, lim, ticks, val, ref), x0, w in zip(P, (19, 60, 101), (34, 34, 35)):
        ax = add(x0, 12, w, 41)
        ax.set_xlim(lim); ax.set_xticks(ticks, [str(t).replace("-", "−") for t in ticks]); rows(ax, rb, labels=x0 == 19); head(ax, title, sub)
        if lim[0] < 0:
            ax.axvline(0, color=AXIS, lw=0.8, zorder=2)
        for i, r in enumerate(rb):
            if ref:
                ax.plot(ref(X[r, "mine"][0]), i, "|", ms=6.5, mew=1.3, color=REF, zorder=3)
            for m, c, dy in (("direct", DIRECT, -0.17), ("mine", MIXING, 0.17)):
                dot(ax, val(*X[r, m]), i + dy, c, ms=4.6)
                tab.append(dict(rbp=r, model=m, readout=title, value=val(*X[r, m]), replicates=ref(X[r, "mine"][0]) if ref else np.nan))
    hs = [Line2D([], [], marker="o", ls="", ms=4.6, mfc=DIRECT, mec=SURF, mew=0.8), Line2D([], [], marker="o", ls="", ms=4.6, mfc=MIXING, mec=SURF, mew=0.8), Line2D([], [], marker="|", ls="", ms=6.5, mew=1.3, color=REF)]
    fig.legend(hs, ["Direct", "Mixing", "Replicate 1 against replicate 2"], loc="lower left", bbox_to_anchor=(19 / W, 1.3 / 62), ncol=3, handlelength=1)
    pd.DataFrame(tab).to_csv(f"{OUT}/data/fig24_proteins.tsv", sep="\t", index=False)
    save(fig, "fig24_proteins")


# ---- 第 26 页:换到 K562 / slide 26: transfer to K562 ----
def fig26():
    S = pd.read_csv(f"{C.RESULTS}/transfer_K562/summary.tsv", sep="\t")
    own, keep, dr = (S[S.setting == k].set_index("rbp") for k in ("mine_own_s_beta", "mine_rnaseq_only", "direct_rnaseq_only"))
    rb = (own.win_pcc / own.home_win_pcc).sort_values(ascending=False).index.tolist()
    fig, add = canvas(60)
    a = add(19, 8, 42, 35); a.set_xlim(0, 0.7); a.set_xticks([0, 0.2, 0.4, 0.6], ["0", "0.2", "0.4", "0.6"]); rows(a, rb)
    head(a, "Profiles: window PCC, Mixing model", dy=11)
    for i, r in enumerate(rb):
        a.plot([own.home_win_pcc[r], own.win_pcc[r]], [i, i], color=MIXING, lw=1.1, alpha=0.45, zorder=2)
        a.plot(own.rep_win_pcc[r], i, "|", ms=6.5, mew=1.3, color=REF, zorder=3)
        dot(a, own.home_win_pcc[r], i, MIXING, hollow=True, ms=4.4); dot(a, own.win_pcc[r], i, MIXING, ms=4.8)
        a.text(0.815, i, f"{own.win_pcc[r] / own.home_win_pcc[r]:.0%}", va="center", ha="right", clip_on=False)
    a.text(0.815, -0.95, "kept", va="center", ha="right", color=INK2, fontsize=6.5, clip_on=False)
    a.legend([Line2D([], [], marker="o", ls="", ms=4.4, mfc=SURF, mec=MIXING, mew=1.2), Line2D([], [], marker="o", ls="", ms=4.8, mfc=MIXING, mec=SURF, mew=0.8), Line2D([], [], marker="|", ls="", ms=6.5, mew=1.3, color=REF)],
             ["HepG2 (training)", "K562", "K562 replicates"], loc="lower left", bbox_to_anchor=(0, 1.13), ncol=3, handlelength=1, columnspacing=0.9)
    b = add(84, 8, 52, 35); b.set_xlim(0, 0.85); b.set_xticks([0, 0.2, 0.4, 0.6, 0.8], ["0", "0.2", "0.4", "0.6", "0.8"]); rows(b, rb, labels=False)
    head(b, "Split: pre-mRNA fraction at junction reads", dy=11)
    for i, r in enumerate(rb):
        b.plot(own.split_obs[r], i, "|", ms=8, mew=1.7, color=OBS, zorder=5)
        dot(b, dr.split_model[r], i, DIRECT, ms=4.8); dot(b, keep.split_model[r], i, MIXING, hollow=True, ms=4.4); dot(b, own.split_model[r], i, MIXING, ms=4.8)
    b.legend([Line2D([], [], marker="|", ls="", ms=8, mew=1.7, color=OBS), Line2D([], [], marker="o", ls="", ms=4.8, mfc=DIRECT, mec=SURF, mew=0.8),
              Line2D([], [], marker="o", ls="", ms=4.8, mfc=MIXING, mec=SURF, mew=0.8), Line2D([], [], marker="o", ls="", ms=4.4, mfc=SURF, mec=MIXING, mew=1.2)],
             ["Observed", "Direct", "Mixing, s and β of K562", "Mixing, s and β of HepG2"], loc="lower left", bbox_to_anchor=(0, 1.035), ncol=2, handlelength=1, columnspacing=1.6, labelspacing=0.35)
    for ax in (a, b):
        ax.set_xlabel("")
    save(fig, "fig26_transfer")


if __name__ == "__main__":
    C.mk(f"{OUT}/data")
    for n in sys.argv[1:] or ["20", "21", "22", "24", "26"]:
        {"20": fig20, "21": fig21, "22": fig22, "24": fig24, "26": fig26}[n]()
