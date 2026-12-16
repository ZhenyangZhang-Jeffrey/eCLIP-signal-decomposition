#!/usr/bin/env python
# Draft: c_i / c_e on its own (larger = more pre-mRNA / intron, smaller = more mature mRNA), one row per protein:
# dot = median over genes, grey line = middle half of the genes (25% - 75%), diamond = pooled over genes, cross = the direct
# model's trained constants. One panel per cell line (proteins compare within a cell line only).
# Usage: python drafts/ci_ce_ratio.py   ->   results/ci_ce_scatter/ci_ce_ratio_<model>.png
import glob, json, os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import config as C

rows = []
for f in sorted(glob.glob(f"{C.RESULTS}/*/*/*/ci_ce.json")):
    r, g = json.load(open(f)), pd.read_parquet(f.replace("ci_ce.json", "ci_ce_genes.parquet"))
    x = (g.c_i / g.c_e)[g.modelled & (g.N_pre > 0) & (g.N_mat > 0)].dropna()      # the genes behind ci_ce.py's median
    assert np.isclose(x.median(), r["median"]["ratio"], rtol=1e-6), f
    rows.append(dict(rbp=r["rbp"], cell=r["cell"], model=r["model"], pooled=r["pooled"]["ratio"], median=x.median(), q1=x.quantile(0.25), q3=x.quantile(0.75),
                     trained=r.get("trained_constants", {}).get("ratio", np.nan)))
T = pd.DataFrame(rows)
for model, t in T.groupby("model"):
    cells = sorted(t.cell.unique())
    fig, axes = plt.subplots(1, len(cells), figsize=(5.0 * len(cells), 1.1 + 0.3 * t.groupby("cell").size().max()), squeeze=False)
    for ax, cell in zip(axes[0], cells):
        s = t[t.cell == cell].sort_values("median").reset_index(drop=True)       # largest median on top
        y = np.arange(len(s))
        ax.hlines(y, s.q1, s.q3, color="#c3c8cf", lw=2.5, zorder=1, label="25-75% of genes")
        ax.plot(s["median"], y, "o", ms=7, color="#2a78d6", zorder=3, label="median over genes")
        ax.plot(s.pooled, y, "D", ms=9, mfc="none", mec="#191919", mew=1.3, zorder=4, label="pooled")       # open, readable on top of the dot
        if s.trained.notna().any():
            ax.plot(s.trained, y, "|", ms=13, color="#191919", mew=1.6, zorder=5, label="trained constants")
        lo, hi = np.nanmin(s[["q1", "pooled", "trained"]].to_numpy()), np.nanmax(s[["q3", "pooled", "trained"]].to_numpy())
        nice = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000], float)                        # axis ends on round ticks
        ticks = nice[np.searchsorted(nice, lo, "right") - 1:np.searchsorted(nice, hi, "left") + 1]
        ax.set(xscale="log", xlim=(ticks[0] / 1.05, ticks[-1] * 1.05), ylim=(-0.6, len(s) - 0.4), yticks=y, xlabel="c_i / c_e", title=cell)
        ax.set_yticklabels(s.rbp)
        ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis="x", which="major", color="#e6e8eb", lw=0.8, zorder=0); ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", which="minor", length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    axes[0, -1].legend(loc="lower right", frameon=False, fontsize=8.5, handletextpad=0.4)
    fig.tight_layout()
    fig.savefig(f"{C.RESULTS}/ci_ce_scatter/ci_ce_ratio_{model}.png", dpi=180, facecolor="white")
    plt.close(fig)
print(T.sort_values(["model", "cell", "median"], ascending=[True, True, False]).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
