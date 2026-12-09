#!/usr/bin/env python
# 数据和模型的读取,训练、评估、motif、c_i / c_e 四个脚本共用:
#   gene_table   一个蛋白 x 细胞系的基因表:文件、长度、TPM、哪些基因用来训练形状、训练 / 验证 / 测试怎么分
#   GeneSet      一个基因一个样本(读 .npz,统一成 5'->3');collate 把几个基因补零拼成一个 batch
#   load_models  读训练好的模型(几个种子 = 集成);predict 把模型在一批基因上跑一遍
#   xl_index     某个文库(rep1 / rep2 / merged)的交联位点,按基因取
# Shared by train / evaluate / motifs / ci_ce: gene table and split, one-gene-per-sample dataset and collation, loading trained
# models (several seeds = ensemble) and running them over genes, and per-library crosslink counts.
from __future__ import annotations

import functools, glob, hashlib, json, os

import numpy as np
import pandas as pd
import torch

import config as C
from model import NEG_INF, build, ensemble_forward

COMP = np.array([3, 2, 1, 0, 4], np.int8)   # 互补碱基 / complement: A<->T, C<->G, N->N
MIN_XL = 100                                # 交联不少于这么多的基因才用来训练形状 / genes with at least this many crosslinks train the shape
MAX_LEN = 2_400_000                         # 比这更长的基因不用 / longer genes are skipped
BUDGET = 400_000                            # 一个 batch 最多这么多核苷酸(最长基因 x 基因数)/ nucleotides per batch
HOLDOUT = 0.2                               # 这么大比例的基因,接缝读段不参与训练 / share of genes whose junction reads are withheld
N_FOLDS, FOLD = 5, 0


def _hash(s):
    return int(hashlib.blake2b(s.encode(), digest_size=8).hexdigest(), 16)


# 按基因名的哈希划分:测试集只看基因名(换数据集也不变),其余按另一个哈希排序取前 20% 做内部验证
# Hash split by gene name: the test set depends on the name only; 20% of the rest (by a second hash) is the inner validation set
def split_by_gene(genes, fold=FOLD, n_folds=N_FOLDS, inner_frac=0.2, salt="baseline_v1"):
    genes = np.asarray([str(g) for g in genes])
    uniq = np.unique(genes)
    test_g = {g for g in uniq if _hash(f"{salt}|fold|{g}") % n_folds == fold}
    rest = sorted((g for g in uniq if g not in test_g), key=lambda g: _hash(f"{salt}|inner|{g}"))
    inner_g = set(rest[:max(1, int(round(inner_frac * len(rest))))])
    return np.where(np.isin(genes, list(test_g)), "test", np.where(np.isin(genes, list(inner_g)), "inner", "train"))


# 一个蛋白 x 细胞系的基因表。modelled = 交联够多、用来训练形状的基因;它们自己划分一次,其余基因(只用于总数)按同一规则再划分一次。
# Gene table of a protein x cell line. modelled = genes that train the shape; they are split among themselves, the others likewise.
def gene_table(rbp, cell):
    d = C.dataset_dir(rbp, cell)
    M = pd.read_parquet(f"{d}/manifest.parquet")
    M = M[M.L <= MAX_LEN].reset_index(drop=True)
    G = pd.read_parquet(f"{d}/gene_level.parquet")
    M = M.merge(G[[c for c in G.columns if c == "gene_id" or c not in M.columns]], on="gene_id", how="left")
    M["file"] = [f"{d}/{g}.npz" for g in M.gene_id]
    M["modelled"] = M.n_xl >= MIN_XL
    M["split"] = ""
    for part in (M.modelled.to_numpy(), ~M.modelled.to_numpy()):
        if part.sum() >= N_FOLDS + 2:
            M.loc[part, "split"] = split_by_gene(M.gene_id[part])
    M["label_holdout"] = [(_hash(f"labhold|{g}") % 1000) / 1000.0 < HOLDOUT for g in M.gene_id.astype(str)]
    return M


def mixing(rbp, cell):                      # s、β、接缝读段的检出校正(prep.py 量出来的)/ mixing constants measured by prep.py
    return json.load(open(f"{C.rbp_dir(rbp, cell)}/mixing.json"))


# 一个基因一个样本 / one gene per sample
class GeneSet(torch.utils.data.Dataset):

    def __init__(self, table, use_labels=None):     # use_labels:每个基因的接缝读段进不进 batch(训练时留出一部分)/ per gene, whether its labels are used
        self.files = list(table.file)
        self.genes = [str(g) for g in table.gene_id]
        self.tpm = table[["tpm_intron", "tpm_exon"]].to_numpy(np.float32)
        self.use_labels = np.ones(len(table), bool) if use_labels is None else np.asarray(use_labels, bool)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, k):               # 读 .npz 并统一成 5'->3' / load one .npz and orient it 5'->3'
        z = np.load(self.files[k], allow_pickle=False)
        minus = str(z["meta"][1]) == "-"
        L = int(z["seq_pre"].shape[0])
        seq_pre, seq_mat = z["seq_pre"], z["seq_mat"]
        mat_index = z["mat_index"].astype(np.int64)
        seg, valid, is_exon = z["seg"].astype(np.int64), z["valid"].astype(bool), z["is_exon"].astype(bool)
        a_pre, a_mat, d_junc, cov = z["a_pre"], z["a_mat"], z["d_junc"].astype(np.int64), z["cov"].astype(np.float32)
        xp, xc = z["xl_pos"].astype(np.int64), z["xl_cnt"].astype(np.float32)
        lab = {k2: z[k2].astype(np.int64) for k2 in ("lab_pos", "lab_pre", "lab_n", "lab_dbin")}
        if minus:
            seq_pre, seq_mat = COMP[seq_pre][::-1].copy(), COMP[seq_mat][::-1].copy()
            mat_index = (L - 1 - mat_index)[::-1].copy()
            seg, valid, is_exon = seg[::-1].copy(), valid[::-1].copy(), is_exon[::-1].copy()
            a_pre, a_mat, d_junc, cov = a_pre[::-1].copy(), a_mat[::-1].copy(), d_junc[::-1].copy(), cov[::-1].copy()
            xp = L - 1 - xp
            lab["lab_pos"] = L - 1 - lab["lab_pos"]
        c_obs = np.zeros(L, np.float32)
        np.add.at(c_obs, xp, xc)
        if not self.use_labels[k]:
            lab = {k2: np.zeros(0, np.int64) for k2 in lab}
        return dict(seq_pre=seq_pre, seq_mat=seq_mat, mat_index=mat_index, seg=np.where(seg < 0, 0, seg), valid=valid, is_exon=is_exon,
                    a_pre=a_pre, a_mat=a_mat, d_junc=d_junc, c_obs=c_obs, cov=cov, L=L, T=int(seq_mat.shape[0]),
                    gene=self.genes[k], tpm=self.tpm[k], **lab)


def onehot(codes, L):                       # 碱基编码转 one-hot,N 为全 0 / base codes to one-hot, N = all zeros
    x = np.zeros((4, L), np.float32)
    ok = codes < 4
    x[codes[ok], np.arange(codes.shape[0])[ok]] = 1.0
    return x


# 补零拼成一个 batch。两条序列都补到"最长 + R",这样成熟支和前体支在远离接缝处看到的输入完全相同。
# Pad genes into a batch; both sequences are padded to max + R so that the two branches see identical inputs away from junctions.
def collate(items, pad):
    B = len(items)
    L, T = max(it["L"] for it in items) + pad, max(it["T"] for it in items) + pad
    out = dict(x_pre=torch.zeros(B, 4, L), x_mat=torch.zeros(B, 4, T), mat_index=torch.zeros(B, T, dtype=torch.long),
               mat_valid=torch.zeros(B, T, dtype=torch.bool), a_pre=torch.zeros(B, L), a_mat=torch.zeros(B, L),
               seg=torch.zeros(B, L, dtype=torch.long), valid=torch.zeros(B, L, dtype=torch.bool), is_exon=torch.zeros(B, L, dtype=torch.bool),
               d_junc=torch.full((B, L), 10 ** 9, dtype=torch.long), c_obs=torch.zeros(B, L), cov=torch.zeros(B, L))
    for b, it in enumerate(items):
        l, t = it["L"], it["T"]
        out["x_pre"][b] = torch.from_numpy(onehot(it["seq_pre"], L))
        out["x_mat"][b] = torch.from_numpy(onehot(it["seq_mat"], T))
        out["mat_index"][b, :t] = torch.from_numpy(it["mat_index"])
        out["mat_valid"][b, :t] = True
        for k in ("a_pre", "a_mat", "c_obs", "cov", "seg", "valid", "is_exon", "d_junc"):
            out[k][b, :l] = torch.from_numpy(np.ascontiguousarray(it[k]))
    out["n_seg"] = int(out["seg"].max().item()) + 1
    out["genes"], out["L"] = [it["gene"] for it in items], [it["L"] for it in items]
    out["tpm"] = torch.from_numpy(np.stack([it["tpm"] for it in items]))
    n = [len(it["lab_pos"]) for it in items]
    out["lab_bi"] = torch.from_numpy(np.repeat(np.arange(B), n))
    for k in ("lab_pos", "lab_pre", "lab_n", "lab_dbin"):
        out[k] = torch.from_numpy(np.concatenate([it[k] for it in items])) if sum(n) else torch.zeros(0, dtype=torch.long)
    return out


# 按核苷酸预算切 batch:基因按长度排序后依次装,"最长的长度 x 个数"不超过预算
# Batches by nucleotide budget: genes sorted by length, (longest length) x (number of genes) stays within the budget
class Batches(torch.utils.data.Sampler):

    def __init__(self, lengths, shuffle=False, seed=0, budget=BUDGET):
        self.batches, cur, cur_max = [], [], 0
        for i in np.argsort(np.asarray(lengths)):
            l = int(lengths[i])
            if cur and max(cur_max, l) * (len(cur) + 1) > budget:
                self.batches.append(cur); cur, cur_max = [int(i)], l
            else:
                cur.append(int(i)); cur_max = max(cur_max, l)
        if cur:
            self.batches.append(cur)
        self.shuffle, self.seed, self.epoch = shuffle, seed, 0

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        idx = list(range(len(self.batches)))
        if self.shuffle:                    # 每一轮的顺序只由(种子, 轮次)决定 / the order of an epoch depends on (seed, epoch) only
            np.random.default_rng(self.seed * 1_000_003 + self.epoch).shuffle(idx)
            self.epoch += 1
        for i in idx:
            yield self.batches[i]


def loader(table, pad, shuffle=False, seed=0, use_labels=None, workers=4):
    return torch.utils.data.DataLoader(GeneSet(table, use_labels), batch_sampler=Batches(table.L.to_numpy(), shuffle, seed),
                                       collate_fn=functools.partial(collate, pad=pad), num_workers=workers)


def to(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


# 读训练好的模型:results/<蛋白>/<细胞系>/<模型>/seed*/best.pt,有几个种子就是几个成员的集成。
# mixing_from:模型用到另一个细胞系时给它,s、β 和检出校正换成那个细胞系自己量出来的。
#   它们是"那份 RNA-seq 对那份 eCLIP 文库"的换算常数,只从输入对照量,不随权重走;沿用训练细胞的会把拆分算错。
#   keep_s_beta=True:s、β 仍用训练细胞系的("只换 RNA-seq"的迁移);检出校正照样用目标细胞系的,它是目标文库读段的性质,只用在读数上。
# Trained models of a protein x cell line x model: every seed*/best.pt found is one ensemble member.
# mixing_from: when the models are applied to another cell line, s, beta and the detection offsets are that cell line's own
# (they calibrate its RNA-seq against its eCLIP library from the input control and do not travel with the weights);
# keep_s_beta=True keeps the training cell line's s and beta (a transfer that swaps the RNA-seq only), the detection offsets stay the target's.
def load_models(rbp, cell, name, device="cuda", seeds=None, mixing_from=None, keep_s_beta=False):
    paths = sorted(glob.glob(f"{C.result_dir(rbp, cell, name)}/seed*/best.pt"))
    if seeds is not None:
        paths = [p for p in paths if int(os.path.basename(os.path.dirname(p))[4:]) in set(seeds)]
    if not paths:
        raise FileNotFoundError(f"{C.result_dir(rbp, cell, name)} 里没有训练好的模型:先运行 train.py / no trained model, run train.py first")
    mx, models = mixing(rbp, mixing_from or cell), []
    for p in paths:
        m = build(name, mx)
        m.load_state_dict(torch.load(p, map_location="cpu"))
        if mixing_from and hasattr(m, "log_s") and not keep_s_beta:   # s、β 存在 best.pt 里,读完权重再换 / s and beta are stored in best.pt, so set them after loading
            m.log_s.fill_(float(mx["log2_s"]) * np.log(2.0)); m.beta.fill_(float(mx["beta"]))
        models.append(m.to(device).eval())
    return models


# 把模型(集成)在表里的基因上跑一遍,每个 batch 给出(batch, 输出)/ run the (ensemble) model over the genes of a table
def predict(models, table, device="cuda", workers=4):
    with torch.no_grad():
        for b in loader(table, models[0].receptive_radius, workers=workers):
            b = to(b, device)
            yield b, ensemble_forward(models, b)


# 一个文库的交联位点,按(染色体, 链)排好 / crosslink sites of one library by (chromosome, strand)
def xl_index(rbp, cell, lib):
    X = pd.read_parquet(f"{C.rbp_dir(rbp, cell)}/crosslinks_{lib}.parquet")
    idx = {}
    for (chrom, strand), g in X.groupby(["chrom", "strand"], observed=True):
        o = np.argsort(g.pos.to_numpy(), kind="stable")
        idx[(str(chrom), str(strand))] = (g.pos.to_numpy()[o], g["count"].to_numpy()[o])
    return idx


def counts_in_gene(idx, chrom, strand, start, end):   # 一个基因范围内逐位置的交联数,5'->3' / per-position counts of a gene, 5'->3'
    c = np.zeros(end - start, np.float64)
    pos, cnt = idx.get((chrom, strand), (np.zeros(0, int), np.zeros(0, int)))
    lo, hi = np.searchsorted(pos, start, "left"), np.searchsorted(pos, end, "left")
    np.add.at(c, pos[lo:hi] - start, cnt[lo:hi])
    return c[::-1].copy() if strand == "-" else c
