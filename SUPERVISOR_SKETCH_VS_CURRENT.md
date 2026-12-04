# 导师纸上的结构 和 现在的模型:对比

整理日期 2026-11-26,用来和导师讨论。公式写成纯文本。第 9 节是可以直接说的英文要点。

2026-12-02 更新:第 11 节是代码重写后两个模型各训练三个种子的结果(结论不变);第 10 节的路径已改成现在的。第 1 – 9 节保持 11 月 26 日的原样,里面的数字来自单个种子和当时的数据。

## 0. 一句话

两种写法学到的**结合形状一样好**;但纸上的结构把"前体和成熟各占多少"和"总数"都绑在 `TPM × 长度 × 常数` 上,
这两样因此明显变差。所以主线保持现在的模型。

## 1. 两个模型怎么算

```
纸上的结构 (sketch)
  p_pre(x) = softmax( CNN score on the pre-mRNA )      over all positions of the gene,  sum = 1
  p_mat(x) = softmax( CNN score on the mature mRNA )   over exon positions,             sum = 1
  A_pre = c_i × TPM_intron × (L_i + L_e) + b
  A_mat = c_e × TPM_exon   × L_e         + b
  counts(x) = A_pre × p_pre(x) + A_mat × p_mat(x)
  total     = A_pre + A_mat
  loss      = shape (multinomial)  +  MSE( log total − log measured total ),  trained together

现在的模型 (current)
  λ_pre(x) = s × w(x)^β × f_pre(x) × e^δ               s = 1.68, β = 0.40, fixed
  λ_mat(x) = (1 − w(x))^β × f_mat(x) × e^δ             exon positions only
  share        p(x) = [ λ_pre(x) + λ_mat(x) ] / sum over the gene
  pre fraction q(x) = λ_pre(x) / [ λ_pre(x) + λ_mat(x) ]
  loss      = shape (multinomial)  +  junction-read labels on q
  total N   : separate regression fitted afterwards ( Σλ, exon TPM, intron TPM, lengths )
  counts(x) = N × p(x)
```

- `w(x)`:x 所在的内含子的 TPM ÷ 两侧外显子的 TPM,也就是这个内含子还没被剪掉的比例。每个内含子一个值。
- `f_pre`、`f_mat`:卷积网络给前体、成熟打的得分(没有单独归一)。
- 接缝读段(junction-read labels):跨过外显子和内含子交界的读段,能直接看出它来自前体还是成熟。

## 2. 相同的地方

- 都分前体(pre-mRNA)和成熟(mature mRNA)两种分子,成熟的只在外显子上有。
- 都用同一个卷积网络分别读"整个基因的序列"和"外显子拼起来的序列"。
- 最后都是两部分相加。
- 形状那一项损失相同:在整个基因内部比较份额(多项分布)。
- 现在的模型也可以画成纸上的样子:`counts(x) = A_pre × p_pre(x) + A_mat × p_mat(x)`。区别只在两个权重怎么来。

## 3. 不同的地方

| | 纸上的结构 | 现在的模型 | 带来的差别 |
|---|---|---|---|
| 归一的先后 | 两种分子各自 softmax,再乘权重 | 先乘丰度、相加,最后归一一次 | 纸上:网络只决定"落在哪",两种分子各有多少完全由 TPM 定。现在:得分同时决定"落在哪"和"有多强" |
| 丰度 | 每个基因两个数(内含子 TPM、外显子 TPM),一次方 | 每个内含子一个 w,0.40 次方,再乘 s = 1.68 | 数据里 eCLIP 的前体比例随 RNA-seq 的比例增长,但远不是正比(见第 5 节) |
| 前体 : 成熟由什么定 | 两个全局常数 c_i、c_e | 每个位置的 q,由 w、s、β 和两个得分决定,并用接缝读段训练 | 纸上没有用接缝读段这份信息 |
| 总数 | A_pre + A_mat,和比例是同一组常数;和形状一起训练;log 均方误差 | 训练完以后另外拟合 6 个数,其中有序列得分 Σλ;负二项 | 纸上的总数不含序列的信息 |

## 4. 正面比较:把纸上的结构单独训练了一个模型

- 做法:只换混合层,其余完全相同(主干、输入、数据、基因划分、训练配方、随机种子 0)。
- 读数都在测试基因上(训练时没见过)。主线另有两个种子,最后一列是三个种子的范围。

| 读数 | 纸上的结构 | 现在的模型(种子 0) | 现在的模型,三个种子 |
|---|---|---|---|
| 窗口 PCC | 0.456 | 0.457 | 0.457 – 0.458 |
| 每个基因的 100-nt PCC | 0.700 | 0.702 | 0.700 – 0.703 |
| 形状比"均匀撒"好多少(nats / 交联) | 1.332 | 1.349 | 1.341 – 1.349 |
| 其中:外显子、内含子各自内部 | 1.053 | 1.054 | 1.051 – 1.054 |
| 其中:外显子和内含子之间怎么分 | 0.279 | 0.295 | 0.290 – 0.295 |
| 接缝窗口 PCC | 0.430 | 0.436 | 0.435 – 0.436 |
| 峰捕获 | 0.400 | 0.446 | 0.429 – 0.446 |
| **拆分**:接缝读段上比"猜一个常数"好多少,重复 1(nats / 读段) | **−0.245** | +0.076 | 0.075 – 0.077 |
| **拆分**:同上,重复 2 | **−0.237** | +0.064 | 0.062 – 0.064 |
| 接缝读段处预测的前体比例(实测 0.289) | 0.590 | 0.327 | |
| 留出接缝上实测和模型的相关 | 0.436 | 0.641 | 0.639 – 0.644 |
| **总数**:Spearman | **0.743** | 0.910 | |
| **总数**:2 倍以内的基因(两个重复之间 90%) | **42%** | 69% | |

- 形状:整体一样,只有外显子和内含子之间的分配略差。
- 拆分:负值的意思是还不如所有位置都猜同一个比例。它把前体估得太高(0.59 对 0.29)。
- 总数:明显差。

## 5. 为什么:同一组常数管不了三件事

把训练好的主干固定,只换常数重新算(测试基因):

| 常数按什么定 | c_i ÷ c_e | 拆分(nats / 读段) | 形状(nats / 交联) |
|---|---|---|---|
| 训练出来的(形状说了算) | 65 | −0.216 | 1.332 |
| 只按接缝读段 | 17,并且 b 很大 | +0.024 | 1.222 |
| 只按总数 | 22 | −0.004 | 1.288 |
| 现在的模型(参照) | 不适用 | +0.068 | 1.349 |

- 形状要 65,接缝读段要 17,总数要 22。
- 只按接缝读段定时 b 变得很大,等于让丰度几乎不起作用;即使这样,拆分也只有现在的三分之一。
  (这三行主干没有跟着重新训练,所以形状那一列偏悲观。)

直接看数据:纸上假设前体和成熟的比例正比于 `R = [内含子 TPM × (L_i + L_e)] ÷ [外显子 TPM × L_e]`。
把测试基因的 5,697 条接缝读段按所在基因的 R 分成 6 档:

| R(中位数) | 读段数 | 实测的前体比例 | 纸上结构的模型 | 现在的模型 |
|---|---|---|---|---|
| 0.06 | 947 | 0.265 | 0.390 | 0.274 |
| 0.13 | 939 | 0.204 | 0.434 | 0.248 |
| 0.16 | 960 | 0.310 | 0.576 | 0.325 |
| 0.23 | 943 | 0.258 | 0.657 | 0.335 |
| 0.47 | 955 | 0.329 | 0.722 | 0.372 |
| 0.91 | 953 | 0.364 | 0.758 | 0.407 |
| 全部 | 5,697 | 0.289 | 0.590 | 0.327 |

- R 从 0.06 到 0.91 涨了 15 倍,实测的前体比例只从 0.27 到 0.36,几乎是平的。
- 纸上结构的模型跟着 R 一路涨到 0.76;现在的模型从 0.27 到 0.41,走势对,整体略高。

同样的事在内含子层面也量过(2026-11-18,不用任何模型,直接数跨接缝的读段):

| w(RNA-seq 里的未剪接比例) | RNA-seq 自己 | eCLIP IP 里实测 |
|---|---|---|
| 0.002 – 0.005 | 0.002 | 0.17 |
| 0.01 – 0.02 | 0.011 | 0.31 |
| 0.05 – 0.1 | 0.048 | 0.47 |
| 0.2 – 0.5 | 0.21 | 0.71 |

- w 涨 100 倍,eCLIP 里的前体比例只涨 4 倍。所以不能直接用 TPM 的比例,现在的模型用的是 w 的 0.40 次方。

## 6. 之前单独试过的几个部件

| 纸上的做法 | 单独试的结果 | 现在的 |
|---|---|---|
| 混合时直接用 TPM 的比例(s = 1,β = 1) | 拆分 −0.21 / −0.17;100-nt PCC 0.646 | +0.076 / +0.064;0.702 |
| 总数 = TPM × 长度 × 常数,两项相加(只拟合三个常数) | Spearman 0.745,2 倍以内 45% | 0.910,69% |
| 总数和形状一起训练 | 70% | 分开训练 69% |
| 总数用 log 的均方误差 | 71%,但预测总和只有实测的 55% | 负二项:69%,预测总和是实测的 90% |

## 7. 我替纸上结构做的选择,以及局限

纸上没写的地方,都按对它有利的方式处理:

- 保留了接缝读段这一项训练目标(纸上没有)。
- 保留了现在模型里的 16 个水平校正和外显子增益,放在 softmax 之前。
- 总数那一项权重取 1。这样三个常数里决定比例的部分主要由形状和接缝读段来定,只有整体大小由总数定。
- c_i、c_e 当作两个全局常数,b 是两项共用的一个常数。

局限:

- 纸上的结构只训练了一个种子。拆分和总数的差距远大于种子之间的波动;"外显子和内含子之间的分配"差 0.011 到 0.016,也在三个种子的范围之外。
- 只在 HepG2 的 RBFOX2 上做过。

## 8. 想向导师确认的问题

1. c_i、c_e 是两个全局常数,还是由序列预测出来的(每个基因不同)?如果是后者,它对应的就是现在模型里的 Σλ,两种写法基本是一回事。
2. b 指的是什么:背景交联,还是只是一个拟合用的截距?
3. 能不能接受"比例由 w 的 0.40 次方加接缝读段来定、总数另外拟合"这种写法?数字上它更好,图也可以照纸上的样子画。

## 9. 英文要点(可以直接说)

1. I implemented the model from your sketch as a separate model and trained it with the same data, gene split and training recipe as my current model. Only the mixing layer differs.
2. The binding profile is equally good: window PCC 0.456 versus 0.457. Inside exons and inside introns the likelihood is the same.
3. The pre / mature decomposition is much worse. On junction-spanning reads, where the origin of a read is known, the sketch model is worse than predicting one constant fraction (−0.25 versus +0.08 nats per read). It predicts 59% pre-mRNA at these positions; the data say 29%.
4. The total count per gene is also worse: 42% of genes within two-fold, versus 69%.
5. The reason is that in the sketch the same constants set both the pre / mature ratio and the total. The profile shape wants c_i / c_e around 65, the junction reads want around 17, the totals want around 22.
6. Underneath, the eCLIP signal is not proportional to RNA-seq abundance. Across genes the abundance ratio changes 15-fold while the observed pre fraction only moves from 0.27 to 0.36. Across introns, a 100-fold change of the unspliced ratio in RNA-seq gives only a 4-fold change in eCLIP.
7. That is why my model uses w to the power 0.4 per intron instead of TPM, and calibrates the ratio with junction reads.
8. My model can be drawn exactly like your sketch: two profiles times two weights. The difference is where the weights come from.
9. The total is predicted by a small separate regression that includes a sequence term (the summed score). Training it together with the profile gave no gain (70% versus 69%).
10. Question: did you mean c_i and c_e as two global constants, or as something predicted from the sequence for each gene? If predicted, that is essentially what my model already does.

## 10. 东西在哪

| 内容 | 位置 |
|---|---|
| 两个模型的代码 | `scripts/model.py`:`Mine` 是现在的模型,`Supervisor` 是纸上的结构,共用同一个主干。训练时用 `scripts/train.py --model mine` 或 `--model supervisor` 选 |
| 两个模型的结果 | `results/RBFOX2/HepG2/mine/`、`results/RBFOX2/HepG2/supervisor/`;换到 K562 的在 `results/RBFOX2/K562/<模型>/` |
| 第 4 – 6 节用到的旧代码和两张文字表 | 2026-12-02 重写时从项目里删掉了,存在压缩包 `old_code_20261202.tar.gz` 里(`drafts/sheet_model/`、`drafts/tpm_direct/`);当时的模型权重没有保留 |
| 现在的模型的完整说明 | `CURRENT_MODEL.md` |
| 所有结果的总表 | `README.md` 第 7 节 |

## 11. 2026-12-02 更新:两个模型各三个种子

- 代码重写后,纸上的结构是代码里可以选的第二个模型。两个模型用完全相同的数据、主干、训练配方,各训练三个种子(0、1、2),评估时取集成。
- 数据有两处小改动(跨接缝读段的位置修正了 1 nt;判断接缝读段的注释只用 HepG2 自己的 RNA-seq),所以 s、β 从 1.68 / 0.40 变成 1.65 / 0.395。
- 评估用的基因也统一了(形状两项用交联不少于 100 的测试基因),所以"每个基因的 PCC"和第 4 节的 0.70 不能直接比。

RBFOX2 / HepG2,测试基因:

| 读数 | 纸上的结构 | 现在的模型 | 参照:两个重复互相比 |
|---|---|---|---|
| 形状:窗口 PCC | 0.460 | 0.460 | 0.216 |
| 形状:每个基因的 100-nt PCC | 0.683 | 0.684 | 0.620 |
| **拆分**:跨接缝读段上比"猜一个常数"好多少(nats / 读段) | **−0.208** | +0.070 | |
| 跨接缝读段处预测的前体比例(实测 0.288) | 0.587 | 0.326 | |
| **总数**:Spearman | **0.743** | 0.910 | 0.967 |
| **总数**:Pearson(取对数) | **0.773** | 0.909 | 0.964 |
| **总数**:2 倍以内的基因 | **42%** | 69% | 90% |
| c_i ÷ c_e:所有基因合起来算 / 每个基因各算一个取中位数 | 74.8 / 68.6 | 37.7 / 29.0 | |
| 模型自己训练出来的常数 | c_i = 0.0199,c_e = 0.000308,b = 0.328(c_i ÷ c_e = 64.8) | 没有这三个常数 | |
| motif:最大的一类 | GCAUG(612 个 seqlet),匹配 RBFOX2 | GCAUG(575 个 seqlet),匹配 RBFOX2 | |

换到 K562(权重来自 HepG2,输入换成 K562 的 RNA-seq;现在的模型的 s、β 用 K562 自己的,纸上的结构的三个常数来自 HepG2;2026-12-03 更新):

| 读数 | 纸上的结构 | 现在的模型 | 参照:K562 两个重复互相比 |
|---|---|---|---|
| 总数:Spearman | 0.882 | 0.858 | 0.984 |
| 总数:2 倍以内的基因 | 58% | 52% | 95% |
| 形状:窗口 PCC | 0.233 | 0.240 | 0.137 |
| 形状:每个基因的 100-nt PCC | 0.383 | 0.430 | 0.536 |
| **拆分**:跨接缝读段处预测的前体比例(实测 0.181) | **0.714** | 0.219 | |
| **拆分**:比"猜一个常数"好多少(nats / 读段) | **−0.771** | +0.005 | |

- 和 11 月 26 日单个种子的结论相同:形状一样好;拆分和总数,纸上的结构明显差(拆分比猜常数还差,总数 0.743 对 0.910)。
- 三个种子训练出来的常数很稳定(c_i 0.0198 – 0.0200,c_e 0.000306 – 0.000310,b 0.320 – 0.337)。
- c_i ÷ c_e:纸上的结构给出的值大约是现在的模型的两倍。原因是它把外显子上更多的交联算给了前体(预测的前体比例 0.587,实测 0.288),留给成熟 mRNA 的少,c_e 就小了一半;两个模型的 c_i 差不多(0.028 对 0.027)。
- 换到 K562 时,形状和总数两个模型差不多(总数是纸上的结构略好,0.882 对 0.858;形状是现在的模型略好)。现在的模型的总数靠一个在 HepG2 上拟合的回归(5 个系数),换细胞后不一定还合适;这是我的推测,没有单独验证。
- 换到 K562 时差别最大的是拆分:纸上的结构把 71% 的跨接缝读段算成前体,实测 18%。它的拆分直接由"TPM × 长度 × 常数"决定,而 K562 那份 RNA-seq 里内含子信号相对外显子比 HepG2 高约 2 倍,HepG2 上训练出来的常数放过去就偏了。现在的模型换成 K562 自己的 s、β(只需要 K562 的输入对照)后给 22%。
- 两个模型找到的 motif 一样:最大的一类都是 GCAUG,各有 7 类匹配 RBFOX 家族。

英文要点(三个种子的数字,可以替换第 9 节的第 2 – 4 条):

1. Both models are now in the code and are trained with three seeds each on the same data.
2. The binding profile is equally good: window PCC 0.460 for both; per-gene 100-nt PCC 0.683 versus 0.684.
3. The pre / mature decomposition of the sketch model is worse than predicting one constant fraction (−0.21 versus +0.07 nats per read). It predicts 59% pre-mRNA at junction reads; the data say 29%.
4. The total count per gene: Spearman 0.74 versus 0.91; 42% of genes within two-fold versus 69% (replicates: 0.97 and 90%).
5. The trained constants of the sketch model are stable across seeds: c_i 0.020, c_e 0.00031, b 0.33, so c_i / c_e is about 65. My model gives 38 (pooled) or 29 (median over genes) for the same ratio.
6. Transferred to K562 with HepG2 weights, profiles and totals of the two models are about equal (total Spearman 0.88 versus 0.86; window PCC 0.23 versus 0.24). The decomposition is not: the sketch model calls 71% of the junction reads pre-mRNA, my model 22% (with s and beta re-measured on the K562 input control), the data say 18%.
