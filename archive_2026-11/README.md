# eCLIP signal decomposition: evaluation figures

> **2026-12-17:** `processed/` (160 MB: the `_v4` dataset, crosslinks, training logs and the model weights of
> run `v12c`) was removed from this folder. The figures, the code and the documentation below are unchanged, but the
> scripts cannot be rerun without that data. It is still in the history of this repository:
> `git checkout b66f861 -- archive_2026-11/processed`. This work is superseded by the current `scripts/` and
> `results/` (12 proteins, two models, different evaluation definitions); see the main README.

RBFOX2 HepG2 eCLIP 交联信号分解模型(pre-mRNA / mature-mRNA 两支共享 CNN 主干)的评价图,以及重画这些图所需的全部代码和最小数据。
Code and the minimal data needed to reproduce the evaluation figures of the RBFOX2 HepG2 eCLIP
pre-/mature-mRNA decomposition model (best run `v12c`, test fold 0, 998 held-out genes).

## 图 / figures (`figures/`)

| 文件 | 内容 |
|---|---|
| `fig1_total_binding_exon.png` | 每个外显子的总交联数,预测 vs 观测(散点 + PCC) |
| `fig2_total_binding_intron.png` | 每个内含子的总交联数,预测 vs 观测 |
| `fig3_total_binding_per_gene.png` | 每个基因一个「片段总量 PCC」,模型 vs 只按长度的基线 |
| `fig4_per_sequence_pcc_hist.png` | 每个基因一个 per-sequence PCC(整条基因,1 nt),分 all / exon-only / intron-only |
| `fig5_exon_vs_intron_pcc.png` | 每个基因的 exon PCC 对 intron PCC |
| `fig6_per_sequence_pcc_boxplot.png` | 1 nt 与 10 nt 分箱下,模型 vs 两个重复样本之间的一致性 |
| `fig7_example_tracks.png` | 三个示例基因:观测交联(20 nt 分箱)vs 模型 λ,外显子加底纹 |
| `numbers.txt` | 图上所有数字 |

读图要点 / how to read them:

- 模型的 λ 只定义到每个基因一个常数。片段总量 = 该基因的观测总数 × 模型预测的片段份额 π_seg;
  「length-only」基线 = 观测总数 × 片段长度份额。两轴共用基因总数,所以图上同时给出只看份额的 PCC
  (log π_seg 对 log 观测份额,基因总数不参与)。
  λ is defined only up to one constant per gene; predicted segment totals use the gene's observed total
  times the predicted share, so the share-based PCC is the cleaner number.
- per-sequence PCC 是沿整条基因算的 Pearson r,不是 RBPNet 的 300-nt 富集窗口 PCC。
- 观测 = rep1 + rep2 合并;rep1、rep2 单独的数字在 `*_genes.csv` 里。

## 目录 / layout

```
scripts/validation/plot_pcc_totals.py   画全部图的脚本 / makes all figures and tables
scripts/validation/common.py            载入模型、读交联、按基因推理的工具 / shared helpers
scripts/model/model.py                  模型定义 / model definition
scripts/train/train.py                  训练脚本;画图只用到其中的数据集类、collate 和折划分
processed/baseline/dataset_rep1_minxl100_v4/
    manifest.parquet                    全部 5,132 个基因的清单(折划分按基因名哈希,需要完整清单)
    prep_manifest.json                  数据集构建参数
    test_fold0_genes.txt                第 0 折 998 个测试基因
    ENSG*.npz                           这 998 个基因的输入(序列、w、片段结构、交联位置)
processed/baseline/runs_v12c_combo_segtot_fixed/.../armA_fold0_seed0/
    best.pt, run_manifest.json          训练好的模型和它的全部设置
processed/eclip_crosslinks/RBFOX2_HepG2_rep{1,2}.parquet   两个重复样本的交联位点计数
processed/baseline/validation/          脚本输出:数字表、每基因 / 每片段 csv、图
figures/                                上表中的七张图和数字表
```

只放了画图需要的数据:测试折的 998 个基因、两个交联表和一个模型。训练集基因、原始 fastq / bam、RNA-seq 不在这里。
Only what the figures need is included; training-fold genes, raw reads and RNA-seq are not.

## 运行 / run

```bash
pip install -r requirements.txt          # python 3.12; torch 需要和本机 CUDA 匹配 / torch build must match your CUDA
cd scripts/validation
KMP_AFFINITY=disabled python plot_pcc_totals.py --device cuda      # GPU 约 5 分钟 / ~5 min on a GPU
python plot_pcc_totals.py --device cpu --limit 20                   # 快速检查 / quick check on 20 genes
```

路径都相对仓库根目录自动解析,不需要改任何常量。输出写到 `processed/baseline/validation/pcc_totals_runs_v12c_combo_segtot_fixed*`。
可选参数:`--min-xl 50`(某 compartment 至少多少条交联才进分布图)、`--track-bin 20`(示例轨迹分箱宽度)。
