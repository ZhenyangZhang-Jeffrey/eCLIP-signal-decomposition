#!/usr/bin/env python
# 汇总跨细胞系迁移的结果(只读结果文件,不用 GPU):每个蛋白 x 三种设置一行。
#   direct_rnaseq_only  导师的模型,只换 RNA-seq        mine_rnaseq_only  我的模型,只换 RNA-seq(s、β 沿用训练细胞系的)
#   mine_own_s_beta     我的模型,换 RNA-seq 并用目标细胞系自己的 s、β
#   rep_*  = 目标细胞系两个重复互相比;data_* = 直接拿训练细胞系的实测当预测;home_* = 同一个模型在训练细胞系自己的测试基因上
# One row per protein x transfer setting, collected from the result files: the model's readouts, the replicate reference (rep_),
# the training cell line's data used as the prediction (data_) and the same model at home (home_).
#   naive_spearman / home_naive_spearman = 不用模型:测试基因的实测总数对"内含子 TPM x 基因长度"的 Spearman(目标细胞系 / 训练细胞系)
#   (model-free: Spearman of the observed test-gene totals with intron TPM x gene length, target / training cell line)
# 用法 / usage: python drafts/transfer_table.py [--cell K562 --trained-on HepG2]  ->  results/transfer_<细胞系>/summary.tsv
import argparse, glob, json, os, sys
import pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, "/home/fgsasse_lrs_3/data/eclip_encode/scripts")
import config as C, data as D

ap = argparse.ArgumentParser(); ap.add_argument("--cell", default="K562"); ap.add_argument("--trained-on", default="HepG2")
a = ap.parse_args()
SET = (("direct_rnaseq_only", "direct", ""), ("mine_rnaseq_only", "mine", "keep_s_beta_"), ("mine_own_s_beta", "mine", ""))
load = lambda p: json.load(open(p)) if os.path.exists(p) else None


def naive(rbp, cell):                       # 不用模型的对照 / the model-free comparison
    t = (lambda T: T[T.split == "test"])(D.gene_table(rbp, cell))
    return float(spearmanr(t.N, t.tpm_intron * (t.n_intron + t.n_exon)).statistic)


rows = []
for d in sorted(glob.glob(f"{C.RESULTS}/*/{a.cell}")):
    rbp = d.split("/")[-2]
    ref = load(f"{d}/reference_{a.trained_on}_data.json")
    mx = {c: D.mixing(rbp, c) for c in (a.trained_on, a.cell) if os.path.exists(f"{C.rbp_dir(rbp, c)}/mixing.json")}
    nv = {c: naive(rbp, c) for c in mx}
    for name, model, k in SET:
        e, c = load(f"{d}/{model}/transfer_from_{a.trained_on}_{k}metrics.json"), load(f"{d}/{model}/transfer_from_{a.trained_on}_{k}ci_ce.json")
        if e is None:
            continue
        t, p, rp = e["total"]["model"], e["profile"], e["total"]["replicates"]
        r = dict(rbp=rbp, setting=name, seeds=e["seeds"], s_beta_from=e["mixing_from"] if model == "mine" else "",
                 s=mx[e["mixing_from"]]["s"] if model == "mine" else float("nan"), beta=mx[e["mixing_from"]]["beta"] if model == "mine" else float("nan"),
                 tot_spearman=t["spearman"], tot_pearson_log=t["pearson_log"], tot_within2=t["within_2fold"], win_pcc=p["window_pcc"], gene_pcc=p["gene_pcc_100nt"],
                 test_genes=t["genes"], windows=p["windows"], pcc_genes=p["genes"],
                 rep_spearman=rp["spearman"], rep_within2=rp["within_2fold"], rep_win_pcc=p["window_pcc_replicates"], rep_gene_pcc=p["gene_pcc_100nt_replicates"])
        if c:
            s = c["split_check"]
            r.update(split_reads=s["reads"], split_obs=s["observed_pre_fraction"], split_model=s["model_pre_fraction"], split_gain=s["gain_over_constant"],
                     ratio_pooled=c["pooled"]["ratio"], ratio_median=c["median"]["ratio"], crosslinks=c["crosslinks"],
                     ip_pre=c["ip_vs_input"]["ip_pre_fraction"], input_pre=c["ip_vs_input"]["input_pre_fraction"], odds_ratio=c["ip_vs_input"]["odds_ratio"])
        if ref:
            r.update(data_spearman=ref["total"]["spearman"], data_within2=ref["total"]["within_2fold"], data_win_pcc=ref["window_pcc"], data_gene_pcc=ref["gene_pcc_100nt"])
        h, hc = load(f"{C.result_dir(rbp, a.trained_on, model)}/metrics.json"), load(f"{C.result_dir(rbp, a.trained_on, model)}/ci_ce.json")
        if h:
            r.update(home_spearman=h["total"]["model"]["spearman"], home_within2=h["total"]["model"]["within_2fold"], home_win_pcc=h["profile"]["window_pcc"],
                     home_gene_pcc=h["profile"]["gene_pcc_100nt"], home_rep_win_pcc=h["profile"]["window_pcc_replicates"], home_rep_gene_pcc=h["profile"]["gene_pcc_100nt_replicates"])
        if hc:
            r.update(home_split_obs=hc["split_check"]["observed_pre_fraction"], home_split_model=hc["split_check"]["model_pre_fraction"], home_split_gain=hc["split_check"]["gain_over_constant"],
                     home_split_reads=hc["split_check"]["reads"], home_ratio_pooled=hc["pooled"]["ratio"], home_ratio_median=hc["median"]["ratio"],
                     home_crosslinks=hc["crosslinks"], home_odds_ratio=hc["ip_vs_input"]["odds_ratio"])
        r.update(naive_spearman=nv.get(a.cell), home_naive_spearman=nv.get(a.trained_on))
        rows.append(r)
R = pd.DataFrame(rows)
out = C.mk(f"{C.RESULTS}/transfer_{a.cell}")
R.to_csv(f"{out}/summary.tsv", sep="\t", index=False, float_format="%.6g")
pd.set_option("display.width", 250, "display.max_columns", 50)
print(R[["rbp", "setting", "s", "beta", "tot_spearman", "tot_within2", "win_pcc", "gene_pcc", "split_obs", "split_model", "split_gain"]].round(3).to_string(index=False))
print("->", f"{out}/summary.tsv")
