#!/usr/bin/env python
# 数据准备:把 ENCODE 的 BAM 变成每个基因一个 .npz。只有两个选择:细胞系(--cell)和蛋白(--rbp)。
#   python scripts/prep.py --cell HepG2                  细胞系一层 -> processed/rnaseq/HepG2/(只用 RNA-seq 和注释)
#   python scripts/prep.py --rbp RBFOX2 --cell HepG2     蛋白一层   -> processed/eclip/RBFOX2/HepG2/(细胞系一层没做过会先做)
# 每一步的产物已经存在就跳过;--overwrite 重做(给了 --rbp 时只重做蛋白一层,细胞系一层的表不动)。数值设定都是下面的常量。
#
# Data preparation: ENCODE BAM files -> one .npz per gene. The only choices are the cell line (--cell) and the protein (--rbp).
# --cell alone prepares the cell-line level (RNA-seq and annotation only); with --rbp the protein level follows (the cell-line
# level is run first when it is missing). A step whose outputs exist is skipped; --overwrite redoes the steps (with --rbp only
# those of the protein level). The numerical settings are the constants below.
import argparse, collections, functools, json, multiprocessing, os, shutil, sys, time

import numpy as np
import pandas as pd
import pysam

import config

MAIN_CHROMS = [f"chr{c}" for c in list(range(1, 23)) + ["X", "Y"]]
CODE = np.full(256, 4, np.int8)                 # 碱基 -> 0..3,其他字符 4 / base -> 0..3, anything else 4
for _i, _c in enumerate("ACGT"):
    CODE[ord(_c)] = CODE[ord(_c.lower())] = _i
MIN_MAPQ = 255                                  # 只数唯一比对的读段(STAR 记 255)/ unique alignments only (255 in STAR)
# 内含子里要挖掉的:同一基因这些类型的其他转录本的外显子 / cut out of introns: exons of the gene's other transcripts of these types
MASK_TYPES = {"protein_coding", "processed_transcript", "nonsense_mediated_decay"}
EDGE = 10                                       # 内含子两端各不计的 nt 数 / nt ignored at each intron end
W_FLOOR, W_CEIL, MIN_EXON_COV = 0.002, 0.98, 2.0   # w 的上下界;两侧外显子深度低于 2 时 w 缺失 / bounds of w; w is missing below this exon depth
XL_OFFSET = 1                                   # 交联碱基在 read2 5' 端上游 1 nt / the crosslinked base is 1 nt upstream of the read-2 5' end
COV_SMOOTH, COV_EPS, COV_CLIP = 101, 0.25, 4.0  # RNA-seq 轨道:滑动窗口、log 里的伪深度、截断 / RNA-seq track: box window, pseudo-depth, clip
MIN_OVERHANG, USE_OVERHANG = 3, 6               # 接缝读段在接缝两侧至少各有的 nt:记录时 / 使用时 / nt on both sides of the junction: recorded / used
LAB_BINS, REF_BIN = [0, 10, 20, 40, 108, 10 ** 9], 2   # 交联位点到 5' 剪接位点距离的分箱;参照箱 20-40 / bins of the distance to the 5' splice site
REG = config.registry()
POOL = multiprocessing.get_context("fork").Pool
OVERWRITE = False
_OPEN, _CELL = {}, {}


def opened(path):                               # 每个进程各自打开一次 BAM / FASTA / one BAM or FASTA handle per process
    key = (os.getpid(), path)
    if key not in _OPEN:
        _OPEN[key] = pysam.FastaFile(path) if path.endswith(".fa") else pysam.AlignmentFile(path)
    return _OPEN[key]


def rna_bams(cell):                             # 这个细胞系的两个 RNA-seq BAM / the two RNA-seq BAM files of a cell line
    paths = [config.raw(p) for p in REG["rnaseq"].get(cell, {}).get("bam", {}).values()]
    if len(paths) != 2 or not all(os.path.exists(p + ".bai") for p in paths):
        sys.exit(f"{cell}:缺 RNA-seq BAM 或索引,先运行 download.py --cell {cell} / RNA-seq BAM or index missing, run download.py --cell {cell} first")
    return paths


def sense(r, minus):                            # 读段来自这条链上的 RNA(dUTP 文库:read1 反义、read2 同义)/ read from an RNA of this strand (dUTP library)
    return r.is_read1 != (r.is_reverse == minus)


def done(*paths):                               # 产物都在、又没要求重做 / every output exists and no redo was asked for
    return not OVERWRITE and all(os.path.exists(p) for p in paths)


def save(df, path):                             # 先写临时文件再改名 / write to a temporary file, then rename
    df.to_parquet(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)


def step(fn):                                   # 每一步报告结果和用时;跳过的步骤返回 None / every step reports its result and runtime; a skipped step returns None
    @functools.wraps(fn)
    def run(*a):
        t0 = time.time()
        msg = fn(*a)
        print(f"[{fn.__name__}] " + ("已存在,跳过 / exists, skipped" if msg is None else f"{msg}  ({time.time() - t0:.0f}s)"), flush=True)
    return run


@functools.lru_cache(None)
def gtf_exons():                                # GTF 的全部外显子行,坐标 0-based 半开 / every exon line of the GTF, 0-based half-open
    t = pd.read_csv(config.GTF, sep="\t", comment="#", header=None, usecols=[0, 2, 3, 4, 6, 8], names=["chrom", "feature", "start", "end", "strand", "attr"])
    t = t[t.feature == "exon"].reset_index(drop=True)
    for k in ("gene_id", "transcript_id", "transcript_type", "exon_id"):
        t[k] = t.attr.str.extract(f'{k} "([^"]+)"')[0]
    t["coding"] = t.attr.str.contains('"protein_coding"', regex=False)   # 基因或转录本的类型是 protein_coding / gene or transcript type
    t["start"] -= 1
    return t.drop(columns=["feature", "attr"])


def union(iv):                                  # 排好序的 (起, 止, 标签) 并成连续区间,相接的也并 / sorted (start, end, tag) -> merged runs [start, end, {tags}], touching ones too
    out = []
    for s, e, g in iv:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
            out[-1][2].add(g)
        else:
            out.append([s, e, {g}])
    return out


def merged(x):                                  # 一张表的 start / end 并成的连续区间 / the start / end columns of a table as merged runs
    return union(sorted(zip(x.start.tolist(), x.end.tolist(), [0] * len(x))))


def cut(iv, runs):                              # 每个 (起, 止, 标签) 落在 runs 之外的部分 / the parts of every (start, end, tag) outside the runs
    us, ue = np.array([u[0] for u in runs], np.int64), np.array([u[1] for u in runs], np.int64)
    out = []
    for s, e, g in iv:
        cur = s
        for k in range(np.searchsorted(ue, s, "right"), np.searchsorted(us, e, "left")):
            if us[k] > cur:
                out.append((cur, us[k], g))
            cur = ue[k]
        if cur < e:
            out.append((cur, e, g))
    return out


# ============================== 细胞系一层 / cell-line level ==============================

@step
def transcripts(cell):                          # 每个基因 TPM 最高的转录本(RSEM,两个重复取平均)/ the top-TPM transcript of every gene (RSEM, mean of both replicates)
    out = f"{config.cell_dir(cell)}/transcripts.parquet"
    if done(out):
        return
    rsem = REG["rnaseq"][cell].get("rsem", {})
    if set(rsem) != {"rep1", "rep2"}:
        sys.exit(f"{cell}:registry 里没有 RSEM 定量文件,先运行 download.py --cell {cell} / no RSEM files in the registry, run download.py --cell {cell} first")
    t = [pd.read_csv(config.raw(rsem[r]), sep="\t")[["transcript_id", "gene_id", "TPM"]].rename(columns={"TPM": f"tpm_{r}"}) for r in ("rep1", "rep2")]
    m = t[0].merge(t[1][["transcript_id", "tpm_rep2"]], on="transcript_id")
    m["tpm_mean"] = (m.tpm_rep1 + m.tpm_rep2) / 2.0
    tot = m.groupby("gene_id").tpm_mean.transform("sum")
    m["top_frac"] = np.where(tot > 0, m.tpm_mean / tot, 0.0)             # 它占这个基因全部 TPM 的比例 / its share of the gene's TPM
    m["n_iso"] = m.groupby("gene_id").transcript_id.transform("size")
    m = m.sort_values(["gene_id", "tpm_mean", "transcript_id"], ascending=[True, False, True])
    top = m.groupby("gene_id", as_index=False).first()
    save(top, out)
    return f"genes {len(top):,}, with TPM > 0 {int((top.tpm_mean > 0).sum()):,}"


@step
def annotation(cell):                           # 有表达的基因:基因、外显子、内含子表,和同链基因重叠的区间 / expressed genes: gene, exon, intron tables and same-strand gene overlaps
    d = config.cell_dir(cell)
    if done(*[f"{d}/{n}.parquet" for n in ("genes", "exons", "introns", "overlap_mask")]):
        return
    T = pd.read_parquet(f"{d}/transcripts.parquet")
    X = gtf_exons()
    X = X[X.transcript_id.isin(set(T.transcript_id[T.tpm_mean > 0])) & X.chrom.isin(MAIN_CHROMS)]
    genes, rec_e, rec_i = [], [], []
    for tid, x in X.groupby("transcript_id", sort=False):
        chrom, strand, gid = x.chrom.iloc[0], x.strand.iloc[0], x.gene_id.iloc[0]
        mg = [u[:2] for u in merged(x)]                                  # 相接或重叠的外显子并成一段 / touching or overlapping exons become one
        ins = [(mg[k][1], mg[k + 1][0]) for k in range(len(mg) - 1)]     # 内含子 = 外显子之间的间隙 / introns = gaps between exons
        genes.append((gid, tid, chrom, strand, mg[0][0], mg[-1][1], mg[-1][1] - mg[0][0], len(mg), len(ins), sum(e - s for s, e in mg)))
        rec_e += [(gid, tid, chrom, strand, s, e, k) for k, (s, e) in enumerate(mg)]
        rec_i += [(gid, tid, chrom, strand, s, e, k) for k, (s, e) in enumerate(ins)]
    G = pd.DataFrame(genes, columns="gene_id transcript_id chrom strand start end span n_exon n_intron exonic_nt".split())
    E, I = (pd.DataFrame(r, columns="gene_id transcript_id chrom strand start end rank".split()) for r in (rec_e, rec_i))
    mask = []                                                            # 同一条链上两个基因重叠的区间(这些位置不用)/ same-strand overlaps of two genes (positions not used)
    for (chrom, strand), g in G.groupby(["chrom", "strand"], sort=False):
        iv = g[["start", "end", "gene_id"]].sort_values("start").to_numpy()
        for k in range(len(iv)):
            s0, e0, g0 = iv[k]
            for j in range(k + 1, len(iv)):
                s1, e1, g1 = iv[j]
                if s1 >= e0:
                    break
                if g1 != g0:
                    mask.append((chrom, strand, max(s0, s1), min(e0, e1)))
    M = pd.DataFrame(mask, columns="chrom strand start end".split())
    for name, df in (("genes", G), ("exons", E), ("introns", I), ("overlap_mask", M[M.end > M.start] if len(M) else M)):
        save(df, f"{d}/{name}.parquet")
    return f"genes {len(G):,}, exons {len(E):,}, introns {len(I):,}, overlap intervals {len(M):,}"


def read_length(bams):                          # RNA-seq 读长;两个重复必须是同一个固定值 / RNA-seq read length, one fixed value for both replicates
    n = set()
    for p in bams:
        with pysam.AlignmentFile(p) as bf:
            n |= {r.query_length for r in bf.head(100000) if not r.flag & 0x904}
    if len(n) != 1:
        sys.exit(f"RNA-seq 读长不是单一值 {sorted(n)}:w 的有效长度需要固定读长 / read length is not a single value, the effective lengths of w need one")
    return n.pop()


def _count_gene(job):                           # 一个基因:每个内含子、每个外显子上的读段数,两个重复分开 / reads per intron and per exon of one gene, per replicate
    bams, chrom, minus, exs, ps, pe, pk, n_in = job
    ci, ce = np.zeros((n_in, 2), np.int64), np.zeros((len(exs), 2), np.int64)
    if len(exs) and len(ps):                                             # 没有可用内含子片段的基因不数 / genes without a usable intron piece are not counted
        lo, hi = int(min(ps.min(), exs[:, 0].min())), int(max(pe.max(), exs[:, 1].max()))
        for b, path in enumerate(bams):
            for r in opened(path).fetch(chrom, max(0, lo), hi):
                if r.flag & 0x904 or r.mapping_quality < MIN_MAPQ or not sense(r, minus):
                    continue
                hp, he = np.zeros(len(ps), bool), np.zeros(len(exs), bool)
                for bs, be in r.get_blocks():                            # 压到 >= 1 nt 就算;压到几个特征各记一次(featureCounts -O)/ >= 1 nt overlap; once per overlapped feature
                    hp |= (ps < be) & (pe > bs)
                    he |= (exs[:, 0] < be) & (exs[:, 1] > bs)
                hi_ = np.zeros(n_in, bool)
                hi_[pk[hp]] = True                                       # 同一个内含子的几个片段只记一次 / several pieces of one intron count once
                ci[hi_, b] += 1
                ce[he, b] += 1
    return ci, ce


@step
def intron_w(cell, workers):                    # 每个内含子的 w = 内含子的读段密度 ÷ 两侧外显子的读段密度 / w of an intron = its read density / that of its two flanking exons
    d = config.cell_dir(cell)
    if done(f"{d}/intron_w.parquet"):
        return
    G, E, I = (pd.read_parquet(f"{d}/{n}.parquet") for n in ("genes", "exons", "introns"))
    bams = rna_bams(cell)
    rl = read_length(bams)
    X = gtf_exons()                                                      # 同一基因其他转录本的外显子 / exons of the gene's other transcripts
    X = X[X.gene_id.isin(set(G.gene_id)) & (X.transcript_id != X.gene_id.map(dict(zip(G.gene_id, G.transcript_id))))]
    masks = {g: merged(v) for g, v in X[X.transcript_type.isin(MASK_TYPES)].groupby("gene_id", sort=False)}
    ex_by = {g: v.sort_values("rank")[["start", "end"]].to_numpy() for g, v in E.groupby("gene_id", sort=False)}
    meta, stats, jobs = G.set_index("gene_id"), {}, []
    for g, v in I.groupby("gene_id", sort=False):
        ins = v.sort_values("rank")[["start", "end"]].to_numpy().tolist()
        trim = [(s + EDGE, e - EDGE, k) for k, (s, e) in enumerate(ins) if e - EDGE > s + EDGE]   # 两端各去掉 EDGE nt / EDGE nt off each end
        pc = np.array(cut(trim, masks.get(g, [])), np.int64).reshape(-1, 3)                # 再挖掉其他转录本的外显子,剩下的片段 / minus other transcripts' exons: the pieces
        li, npc, mnt = (np.zeros(len(ins), np.int64) for _ in range(3))                           # 每个内含子:剩下的长度、片段数、挖掉的长度 / per intron: length left, pieces, length cut out
        np.add.at(li, pc[:, 2], pc[:, 1] - pc[:, 0])
        np.add.at(npc, pc[:, 2], 1)
        for s, e, k in trim:
            mnt[k] = (e - s) - li[k]
        stats[g] = (li, npc, mnt)
        jobs.append((g, bams, meta.chrom[g], meta.strand[g] == "-", ex_by[g], pc[:, 0], pc[:, 1], pc[:, 2], len(ins)))
    jobs.sort(key=lambda j: -meta.span[j[0]])                            # 长基因先做 / longest genes first
    with POOL(workers) as pool:
        counts = dict(zip((j[0] for j in jobs), pool.imap(_count_gene, (j[1:] for j in jobs), chunksize=8)))
    rows = []
    for r in I.itertuples(index=False):
        k, exs, (li, npc, mnt), (ci, ce) = r.rank, ex_by[r.gene_id], stats[r.gene_id], counts[r.gene_id]
        fl = list(range(k, min(len(exs), k + 2)))                        # 两侧的外显子 / the two flanking exons
        le, ci, ce = int((exs[fl, 1] - exs[fl, 0]).sum()), ci[k], ce[fl].sum(axis=0)
        # 等效深度 = 读段数 ÷ 有效长度 x 读长;有效长度 = 长度 + (读长 - 1) x 段数 / equivalent depth = reads / effective length x read length
        cov_i = float(ci.sum()) / (int(li[k]) + (rl - 1) * int(npc[k])) * rl if li[k] > 0 else np.nan
        cov_e = float(ce.sum()) / (le + (rl - 1) * len(fl)) * rl if le else 0.0
        rows.append((r.gene_id, r.chrom, r.strand, r.start, r.end, k, cov_i, cov_e, int(li[k]), int(mnt[k]), int(npc[k]),
                     int(ci.sum()), int(ce.sum()), int(ci[0]), int(ci[1]), int(ce[0]), int(ce[1])))
    W = pd.DataFrame(rows, columns="gene_id chrom strand start end rank cov_intron cov_exon intron_len_used masked_nt n_pieces "
                                   "n_intron n_exon n_intron_rep1 n_intron_rep2 n_exon_rep1 n_exon_rep2".split())
    W["w_raw"] = np.where((W.cov_exon > 0) & W.cov_intron.notna(), W.cov_intron / W.cov_exon, np.nan)
    W["w"] = W.w_raw.clip(W_FLOOR, W_CEIL)
    W.loc[(W.cov_exon < MIN_EXON_COV) | (W.intron_len_used <= 0), "w"] = np.nan   # 外显子太浅或内含子整段被挖掉:缺失 / shallow exons or a fully masked intron: missing
    save(W, f"{d}/intron_w.parquet")
    return f"read length {rl}, introns {len(W):,}, with w {int(W.w.notna().sum()):,}, median w {W.w.median():.4f}"


def _depth_gene(job):                           # 一个基因逐位置的 RNA-seq 深度:两个重复相加,本链,唯一比对 / per-position depth of one gene: both replicates, own strand, unique reads
    bams, chrom, start, end, minus, dst = job
    keep = lambda r: not r.flag & 0x904 and r.mapping_quality >= MIN_MAPQ and sense(r, minus)
    dep = np.zeros(end - start, np.int64)
    for path in bams:
        dep += np.asarray(opened(path).count_coverage(chrom, start, end, quality_threshold=0, read_callback=keep), dtype=np.int64).sum(0)
    np.savez_compressed(dst + ".tmp.npz", depth=dep.astype(np.uint32))
    os.replace(dst + ".tmp.npz", dst)


@step
def coverage(cell, workers):                    # coverage/<基因>.npz:逐位置深度,基因组方向 / per-position depth, genomic orientation
    d, bams = config.mk(f"{config.cell_dir(cell)}/coverage"), rna_bams(cell)
    G = pd.read_parquet(f"{config.cell_dir(cell)}/genes.parquet").sort_values("span", ascending=False)   # 长基因先做 / longest genes first
    jobs = [(bams, r.chrom, r.start, r.end, r.strand == "-", f"{d}/{r.gene_id}.npz") for r in G.itertuples(index=False)]
    jobs = [j for j in jobs if not done(j[-1])]
    if not jobs:
        return
    with POOL(workers) as pool:
        for _ in pool.imap_unordered(_depth_gene, jobs, chunksize=4):
            pass
    return f"genes {len(jobs):,}"


def cell_tables(cell):                          # 细胞系一层的表按基因整理好,子进程共用 / the cell-level tables arranged per gene, shared with worker processes
    d = config.cell_dir(cell)
    E, I, W, M = (pd.read_parquet(f"{d}/{n}.parquet") for n in ("exons", "introns", "intron_w", "overlap_mask"))
    by = lambda T: {g: v.sort_values("rank")[["start", "end"]].to_numpy() for g, v in T.groupby("gene_id", sort=False)}
    _CELL.update(dir=d, ex=by(E), intr=by(I), w=dict(zip(zip(W.gene_id, W["rank"]), W.w)),
                 mask={k: v[["start", "end"]].to_numpy() for k, v in M.groupby(["chrom", "strand"], sort=False)})
    return pd.read_parquet(f"{d}/genes.parquet")


def gene_base(g):                               # 一个基因里只和细胞系有关的逐位置数组;没有可用位置时返回 None / the arrays of a gene that depend on the cell line only; None without usable positions
    c, L = _CELL, g.end - g.start
    exs = c["ex"][g.gene_id] - g.start
    ins = c["intr"][g.gene_id] - g.start if g.gene_id in c["intr"] else np.zeros((0, 2), int)
    seq = CODE[np.frombuffer(opened(config.FASTA).fetch(g.chrom, g.start, g.end).encode(), np.uint8)].copy()
    seg, is_exon, w = np.full(L, -1, np.int32), np.zeros(L, bool), np.full(L, np.nan, np.float32)
    w_in = [c["w"].get((g.gene_id, k), np.nan) for k in range(len(ins))]
    for k, (s, e) in enumerate(exs):                                     # 外显子位置:用较近的那个接缝一侧内含子的 w / exon positions take the w of the intron at the nearer junction
        seg[s:e], is_exon[s:e] = k, True
        wl, wr = w_in[k - 1] if 0 <= k - 1 < len(w_in) else np.nan, w_in[k] if k < len(w_in) else np.nan
        if np.isnan(wl) or np.isnan(wr):                                 # 只有一侧有 w:整个外显子用它 / w on one side only: used for the whole exon
            w[s:e] = wr if np.isnan(wl) else wl
        else:
            half = (e - s) // 2
            w[s:s + half], w[s + half:e] = wl, wr
    for k, (s, e) in enumerate(ins):
        seg[s:e], w[s:e] = len(exs) + k, w_in[k]
    valid = (seg >= 0) & np.isfinite(w) & (seq < 4)                      # 可用位置:有 w、碱基是 ACGT、不在基因重叠区 / usable: w known, base is ACGT, outside gene overlaps
    for s, e in c["mask"].get((g.chrom, g.strand), ()):
        if e > g.start and s < g.end:
            valid[max(0, s - g.start):min(L, e - g.start)] = False
    if not valid.any():
        return None
    dep = np.load(f"{c['dir']}/coverage/{g.gene_id}.npz")["depth"].astype(np.float64)
    assert len(dep) == L, f"{g.gene_id}: coverage 长度和基因长度不一致 / depth length differs from the gene length"
    return dict(seq=seq, seg=seg, is_exon=is_exon, w=w, valid=valid, exs=exs, ins=ins, dep=dep)


@step
def depth_per_tpm(cell):                        # k:这个 RNA-seq 文库里 1 TPM 对应多少层深度 / k: RNA-seq depth per TPM in this library
    out = f"{config.cell_dir(cell)}/depth_per_tpm.json"
    if done(out):
        return
    G = cell_tables(cell).merge(pd.read_parquet(f"{config.cell_dir(cell)}/transcripts.parquet")[["gene_id", "tpm_mean", "top_frac"]], on="gene_id")
    ratio = []                                                           # 只用一个转录本占 90% 以上的基因 / genes dominated by one transcript only
    for g in G[(G.top_frac >= 0.9) & (G.tpm_mean >= 1) & (G.exonic_nt >= 2000)].itertuples(index=False):
        b = gene_base(g)
        if b is not None and (b["valid"] & b["is_exon"]).any():
            ratio.append(b["dep"][b["valid"] & b["is_exon"]].mean() / g.tpm_mean)
    k = float(np.median(ratio))
    json.dump(dict(k=k, n_genes=len(ratio), p25=float(np.quantile(ratio, 0.25)), p75=float(np.quantile(ratio, 0.75)),
                   rule="top_frac >= 0.9, tpm_mean >= 1, spliced length >= 2000; k = median(mean depth on usable exon positions / tpm_mean)"), open(out, "w"), indent=1)
    return f"k = {k:.3f} from {len(ratio):,} genes"


def _exon_used(job):                            # 这一批外显子各自在任一文库里有没有读段 / whether each exon of the batch has a read in any library
    bams, rows = job                                                     # 口径同 htseq-count -s reverse:MAPQ >= 10,比对上的碱基压到外显子 / as htseq-count -s reverse: MAPQ >= 10, an aligned base on the exon
    return [any(r.mapping_quality >= 10 and sense(r, minus) and any(bs < end and be > start for bs, be in r.get_blocks())
                for p in bams for r in opened(p).fetch(chrom, start, end)) for chrom, start, end, minus in rows]


# 无歧义注释(Zeiler 等 2025 的做法),接缝读段用:这个细胞系里 protein_coding 的转录本,每个外显子都有读段的算"有表达";
# 在它们之间,只当外显子、只当内含子的区间各自并起来(只留属于单个基因的);既当外显子又当内含子的区间哪一类都不算。
# Unambiguous annotation (after Zeiler et al. 2025), used for the junction reads: protein-coding transcripts whose exons all have
# reads in this cell line are "expressed"; among them, exon-only and intron-only intervals are merged (single-gene runs kept);
# an interval that is both belongs to neither.
@step
def unambiguous(cell, workers):
    out = f"{config.cell_dir(cell)}/unambiguous.parquet"
    if done(out):
        return
    bams = rna_bams(cell)
    X = gtf_exons()
    X = X[X.coding]
    U = X[["chrom", "start", "end", "strand"]].drop_duplicates().sort_values(["chrom", "start"])
    rows = list(zip(U.chrom, U.start.tolist(), U.end.tolist(), U.strand == "-"))
    with POOL(workers) as pool:
        U["used"] = np.concatenate(pool.map(_exon_used, [(bams, rows[i:i + 500]) for i in range(0, len(rows), 500)], chunksize=1))
    X = X.merge(U, on=["chrom", "start", "end", "strand"])
    X = X[X.exon_id.isin(set(X.exon_id[X.used])).groupby(X.transcript_id).transform("all")]
    X = X.sort_values(["transcript_id", "start"], kind="stable")
    nxt = X.groupby("transcript_id", sort=False).start.shift(-1)
    I = X.assign(start=X.end, end=nxt)[nxt > X.end].astype({"end": "int64"})   # 这些转录本的内含子 / introns of these transcripts
    ann = []
    for chrom, xe in X.groupby("chrom", sort=False):
        ie = I[I.chrom == chrom]
        for strand in "+-":
            ex, it = (sorted(set(zip(t.start[t.strand == strand], t.end[t.strand == strand], t.gene_id[t.strand == strand]))) for t in (xe, ie))
            ue, ui = union(ex), union(it)
            for kind, own, other in (("exon", ex, ui), ("intron", it, ue)):   # 外显子减内含子、内含子减外显子 / exon minus intron, intron minus exon
                ann += [(chrom, s, e, strand, kind, min(g)) for s, e, g in union(sorted(cut(own, other))) if len(g) == 1]
    A = pd.DataFrame(ann, columns=["chrom", "start", "end", "strand", "kind", "gene"])
    save(A, out)
    return "  ".join(f"{k} {v:,}" for k, v in A.kind.value_counts().items())


# ============================== 蛋白一层 / protein level ==============================

def xl_site(r):                                 # 交联位点和链:read2 5' 端上游 1 nt(逆转录停在交联碱基之前)/ crosslink site and strand: 1 nt upstream of the read-2 5' end
    return (r.reference_end - 1 + XL_OFFSET, "-") if r.is_reverse else (r.reference_start - XL_OFFSET, "+")


def _crosslinks(path):                          # 一个文库的交联位点:唯一比对的 read2,每个位置的读段数 / crosslink sites of a library: unique reads 2, count per position
    rows = []
    for chrom in MAIN_CHROMS:
        n = collections.Counter()
        for r in opened(path).fetch(chrom):
            if r.is_read2 and not r.flag & 0x900 and r.mapping_quality >= MIN_MAPQ:
                n[xl_site(r)] += 1
        rows += [(chrom, p, s, c) for (p, s), c in n.items()]
    return pd.DataFrame(rows, columns=["chrom", "pos", "strand", "count"]).astype({"chrom": "category"})


@step
def crosslinks(rbp, cell, workers):             # crosslinks_{rep1,rep2}.parquet;merged = rep1 + rep2 按位置相加 / merged = rep1 + rep2 summed per position
    d, libs = config.rbp_dir(rbp, cell), {k: v for k, v in REG["eclip"][f"{rbp}/{cell}"].items() if k != "SMInput"}   # 输入对照只用它的接缝读段 / of the input control only the junction reads are used
    if done(*[f"{d}/crosslinks_{lib}.parquet" for lib in (*libs, "merged")]):
        return
    with POOL(min(2, workers)) as pool:
        X = dict(zip(libs, pool.map(_crosslinks, [config.raw(p) for p in libs.values()])))
    X["merged"] = pd.concat([X["rep1"], X["rep2"]]).groupby(["chrom", "pos", "strand"], observed=True)["count"].sum().reset_index()
    for lib, x in X.items():
        save(x, f"{d}/crosslinks_{lib}.parquet")
    return "  ".join(f"{lib} {int(x['count'].sum()):,}" for lib, x in X.items())


def _evidence(r, exact, bnd):                   # 一条读段的证据 / evidence of one read: [(label, intron, overhang)]
    out, blocks = [], r.get_blocks()
    if exact and len(blocks) > 1:                                        # mature:N 缺口恰好等于一个内含子 / an N gap that equals an intron
        gap_n = [op == 3 for op, n in r.cigartuples if op == 3 or (op == 2 and n > 0)]
        for i, ((a0, a1), (b0, b1)) in enumerate(zip(blocks[:-1], blocks[1:])):
            rid = exact.get((a1, b0))
            if (i >= len(gap_n) or gap_n[i]) and rid is not None and min(a1 - a0, b1 - b0) >= MIN_OVERHANG:
                out.append(("mature", rid, min(a1 - a0, b1 - b0)))
    if bnd is not None:                                                  # pre:连续比对跨过内含子的边界 / a contiguous block across an intron boundary
        for a, b in blocks:
            if b - MIN_OVERHANG > a + MIN_OVERHANG:
                for j in range(np.searchsorted(bnd[0], a + MIN_OVERHANG, "left"), np.searchsorted(bnd[0], b - MIN_OVERHANG, "right")):
                    out.append(("pre", int(bnd[1][j]), int(min(bnd[0][j] - a, b - bnd[0][j]))))
    return out


def _inside(pos, iv):                           # 位置是否落在一组互不重叠的区间里 / whether positions fall into a set of disjoint intervals
    if iv is None:
        return np.zeros(len(pos), bool)
    i = np.searchsorted(iv[0], pos, "right") - 1
    return (i >= 0) & (pos < iv[1][np.maximum(i, 0)])


# 一个文库的接缝读段:每条 read2 的交联位点,加上它自己(没有时用它的 read1)给出的 pre / mature 证据;内含子取自无歧义注释
# Junction reads of one library: the crosslink site of every read 2 with the pre / mature evidence from it (or else from its
# read 1); introns are those of the unambiguous annotation
def _labels(job):
    path, dst, unamb = job
    A = pd.read_parquet(unamb)
    I = A[A.kind == "intron"].reset_index(drop=True)
    exact, bnd = {}, {}
    for key, g in I.groupby(["chrom", "strand"], sort=False):
        exact[key] = {(s, e): i for i, s, e in zip(g.index, g.start, g.end)}
        pos, rid = np.concatenate([g.start, g.end]), np.concatenate([g.index, g.index])
        o = np.argsort(pos, kind="stable")
        bnd[key] = (pos[o], rid[o])
    bf = opened(path)
    chroms = [c for c in bf.references if c in {k[0] for k in bnd}]
    mate, rows = {}, []
    for c in chroms:                                                     # 第一遍:有证据的 read1 / first pass: reads 1 that carry evidence
        for r in bf.fetch(c):
            if not (r.flag & 0x904 or r.is_read2):
                key = (c, "+" if r.is_reverse else "-")
                ev = _evidence(r, exact.get(key), bnd.get(key))
                if ev:
                    mate[r.query_name] = ev
    for c in chroms:                                                     # 第二遍:read2 / second pass: reads 2
        for r in bf.fetch(c):
            if r.flag & 0x904 or not r.is_read2:
                continue
            x, strand = xl_site(r)
            ev, src = _evidence(r, exact.get((c, strand)), bnd.get((c, strand))), "read2"
            if not ev and r.query_name in mate:
                ev, src = mate[r.query_name], "mate"
            rows += [(c, x, strand, lab, oh, src, rid) for lab, rid, oh in ev]
    L = pd.DataFrame(rows, columns=["chrom", "xl_pos", "strand", "label", "overhang", "evidence_from", "rid"])
    L["gene"], L["intron_start"], L["intron_end"] = (I[c].to_numpy()[L.rid] for c in ("gene", "start", "end"))
    L = L.drop(columns="rid").assign(in_exon=False)                      # 交联位点是否在无歧义外显子里 / whether the crosslink site lies in an unambiguous exon
    iv = {k: (g.start.to_numpy(), g.end.to_numpy()) for k, g in A[A.kind == "exon"].sort_values("start").groupby(["chrom", "strand"], sort=False)}
    for key, g in L.groupby(["chrom", "strand"], sort=False):
        L.loc[g.index, "in_exon"] = _inside(g.xl_pos.to_numpy(), iv.get(key))
    save(L, dst)
    return f"{len(L):,}"


@step
def labels(rbp, cell, workers):                 # labels_{rep1,rep2,SMInput}.parquet
    d, libs = config.rbp_dir(rbp, cell), REG["eclip"][f"{rbp}/{cell}"]
    if done(*[f"{d}/labels_{lib}.parquet" for lib in libs]):
        return
    with POOL(min(3, workers)) as pool:
        n = pool.map(_labels, [(config.raw(p), f"{d}/labels_{lib}.parquet", f"{config.cell_dir(cell)}/unambiguous.parquet") for lib, p in libs.items()])
    return "  ".join(f"{lib} {x}" for lib, x in zip(libs, n))


# 可用的接缝读段:交联位点在无歧义外显子里、在这个内含子 5' 剪接位点的上游、接缝两侧各 >= 6 nt
# Usable junction reads: crosslink site in an unambiguous exon, upstream of the intron's 5' splice site, >= 6 nt on both sides
def usable(path):
    L = pd.read_parquet(path)
    ss5 = np.where(L.strand == "+", L.intron_start, L.intron_end - 1)
    up = np.where(L.strand == "+", L.xl_pos < ss5, L.xl_pos > ss5)
    keep = L.in_exon.to_numpy() & up & (L.overhang.to_numpy() >= USE_OVERHANG)
    S = L[keep].copy()
    S["dbin"] = np.clip(np.searchsorted(LAB_BINS, np.abs(L.xl_pos.to_numpy() - ss5)[keep], side="right") - 1, 0, len(LAB_BINS) - 2)   # 距离箱 / distance bin
    S["pre"] = (S.label == "pre").astype(int)
    return S


@step
def mixing(rbp, cell):                          # mixing.json:s、β 和接缝读段的检出偏移,都从输入对照估 / s, beta and the detection offsets of junction reads, all from the input control
    d, cd = config.rbp_dir(rbp, cell), config.cell_dir(cell)
    if done(f"{d}/mixing.json"):
        return
    import statsmodels.api as sm
    S = {lib: usable(f"{d}/labels_{lib}.parquet") for lib in ("rep1", "rep2", "SMInput")}
    # s 和 β:输入对照里每个接缝的 pre 比例对该内含子的 w 做二项回归,logit(pre 比例) = log s + β logit w;只用 read2 自己的证据
    # s and beta: binomial regression of the input control's pre fraction per junction on the intron's w; read-2 evidence only
    key = ["chrom", "strand", "intron_start", "intron_end"]
    J = S["SMInput"][S["SMInput"].evidence_from == "read2"].groupby(key, observed=True).pre.agg(["sum", "size"]).reset_index()
    J = pd.read_parquet(f"{cd}/introns.parquet").rename(columns={"start": "intron_start", "end": "intron_end"}).merge(
        pd.read_parquet(f"{cd}/intron_w.parquet")[["gene_id", "rank", "w"]], on=["gene_id", "rank"]).merge(J, on=key)
    J = J[J.w.notna()]
    fit = sm.GLM(np.column_stack([J["sum"], J["size"] - J["sum"]]), sm.add_constant(np.log(J.w / (1 - J.w)).to_numpy()[:, None]), family=sm.families.Binomial()).fit()
    # 检出偏移:输入对照里,同一个内含子内部各距离箱对参照箱的 pre 优势比(Mantel-Haenszel,按内含子分层),再按 IP 各箱读段数加权居中
    # detection offsets: Mantel-Haenszel log odds ratio of pre, every distance bin against the reference bin within the same
    # intron (input control), then centred with the IP reads per bin as weights
    T = S["SMInput"].assign(intron=lambda x: x.chrom + ":" + x.strand + ":" + x.intron_start.astype(str) + "-" + x.intron_end.astype(str))
    T = T.groupby(["intron", "dbin"]).pre.agg(["sum", "size"]).unstack("dbin")
    nb = len(LAB_BINS) - 1
    lor, n_paired = np.zeros(nb), [int(T[("size", REF_BIN)].notna().sum())] * nb
    for b in set(range(nb)) - {REF_BIN}:
        a, n1, c, n0 = T.reindex(columns=[("sum", b), ("size", b), ("sum", REF_BIN), ("size", REF_BIN)]).dropna().to_numpy(float).T
        num, den = a * (n0 - c) / (n1 + n0), (n1 - a) * c / (n1 + n0)
        lor[b], n_paired[b] = np.log(num.sum() / den.sum()) if num.sum() > 0 and den.sum() > 0 else np.nan, len(a)
    n_ip = sum(np.bincount(S[lib].dbin, minlength=nb) for lib in ("rep1", "rep2")).astype(float)
    ok = np.isfinite(lor)
    delta = np.where(ok, lor - np.average(lor[ok], weights=n_ip[ok]), 0.0)
    ci = fit.conf_int()
    # 取整沿用至今的写法:s 两位小数,log2_s = log2(s) 三位,β 三位(RBFOX2 / HepG2 就是训练一直用的 1.68、0.748、0.399);未取整的拟合值在 fit 里
    # rounding as used so far: s to 2 decimals, log2_s = log2(s) to 3, beta to 3 (RBFOX2 / HepG2: 1.68, 0.748, 0.399); unrounded fit under "fit"
    s = round(float(np.exp(fit.params[0])), 2)
    json.dump(dict(s=s, log2_s=round(float(np.log2(s)), 3), beta=round(float(fit.params[1]), 3), label_delta=delta.tolist(), label_delta_bins=LAB_BINS,
                   fit=dict(log_s=float(fit.params[0]), log_s_ci95=ci[0].tolist(), beta=float(fit.params[1]), beta_ci95=ci[1].tolist(), n_junctions=len(J),
                            n_reads=int(J["size"].sum()), label_log_or=lor.tolist(), label_ref_bin=REF_BIN, label_paired_introns=n_paired, label_ip_reads=n_ip.tolist()),
                   method=dict(s_beta="binomial GLM on SMInput junction reads (usable layer, read-2 evidence): logit(pre fraction of junction k) = log s + beta * logit(w_k); "
                                      "s rounded to 2 decimals, log2_s = log2(s) and beta to 3",
                               label_delta="Mantel-Haenszel log odds ratio of pre between distance bins (crosslink site to 5' splice site) within the same intron, SMInput "
                                           "usable layer, against the reference bin, centred with the rep1 + rep2 reads per bin as weights; added to the logit of the "
                                           "label likelihood by distance bin (lab_dbin)")), open(f"{d}/mixing.json", "w"), indent=1)
    return f"s = {s} (log s = {fit.params[0]:.4f}), beta = {fit.params[1]:.4f}, {len(J):,} junctions, label_delta = " + " ".join(f"{x:+.3f}" for x in delta)


def xl_by_gene(G, path):                        # 交联按基因归组 {基因: (基因内位置, 读段数)} / crosslinks per gene {gene: (position in the gene, reads)}
    X = pd.read_parquet(path)
    pos, cnt, out = X.pos.to_numpy(), X["count"].to_numpy(), {}
    for (chrom, strand), gg in G.groupby(["chrom", "strand"], sort=False):
        m = ((X.chrom == chrom) & (X.strand == strand)).to_numpy()
        o = np.argsort(pos[m])
        p, n = pos[m][o], cnt[m][o]
        for g, s, e in zip(gg.gene_id, gg.start, gg.end):
            lo, hi = np.searchsorted(p, [s, e])
            out[g] = (p[lo:hi] - s, n[lo:hi])
    return out


# RNA-seq 轨道:深度做滑动平均,取 log(深度 + eps),在本基因的外显子位置、内含子位置内各自减去均值(段外为 0)
# RNA-seq track: box-smoothed depth, log(depth + eps), centred within the gene's exon positions and within its intron positions
def cov_track(dep, seg, is_exon):
    L = len(dep)
    cs, idx = np.concatenate([[0.0], np.cumsum(dep)]), np.arange(L)
    lo, hi = np.clip(idx - COV_SMOOTH // 2, 0, L), np.clip(idx + COV_SMOOTH // 2 + 1, 0, L)
    x, t = np.log((cs[hi] - cs[lo]) / np.maximum(hi - lo, 1) + COV_EPS), np.zeros(L, np.float32)
    for m in (is_exon & (seg >= 0), ~is_exon & (seg >= 0)):
        if m.any():
            t[m] = x[m] - x[m].mean()
    return np.clip(t, -COV_CLIP, COV_CLIP).astype(np.float16)


def _pack(i):                                   # 打包一个基因:写 .npz,返回 manifest 和 gene_level 各一行 / pack one gene: write the .npz, return its manifest row and gene_level row
    c = _CELL
    g = c["genes"][i]
    b = gene_base(g)
    if b is None:
        return None
    seq, seg, is_exon, w, valid, exs, ins, dep = (b[k] for k in ("seq", "seg", "is_exon", "w", "valid", "exs", "ins", "dep"))
    L, me, mi = len(seq), valid & is_exon, valid & ~is_exon
    tpos = np.concatenate([np.arange(s, e) for s, e in exs])             # 成熟 mRNA 的每个位置在基因里的位置 / gene position of every mature-mRNA position
    j, idx = np.sort(np.concatenate([ins[:, 0], ins[:, 1] - 1])), np.arange(L)   # 接缝 = 内含子的两端 / junctions = both ends of every intron
    k = np.searchsorted(j, idx)
    d_junc = np.minimum(np.abs(idx - j[np.clip(k - 1, 0, len(j) - 1)]), np.abs(idx - j[np.clip(k, 0, len(j) - 1)]))
    lab = c["lab"].get(g.gene_id, np.zeros((0, 4), np.int64))            # 接缝读段的标记:只留可用的外显子位置 / junction-read labels on usable exon positions only
    lab = lab[(lab[:, 0] >= g.start) & (lab[:, 0] < g.end)]
    lab = lab[me[lab[:, 0] - g.start]]
    xl = {lib: c["xl"][lib].get(g.gene_id, (np.zeros(0, int), np.zeros(0, int))) for lib in c["xl"]}
    xp, xc = xl["merged"]
    np.savez_compressed(f"{c['out']}/{g.gene_id}.npz", seq_pre=seq, seq_mat=seq[tpos], mat_index=tpos.astype(np.int32), seg=seg, valid=valid, is_exon=is_exon,
                        a_pre=np.where(valid, w, 0.0).astype(np.float32), a_mat=np.where(me, 1.0 - w, 0.0).astype(np.float32), d_junc=d_junc.astype(np.int32),
                        lab_pos=(lab[:, 0] - g.start).astype(np.int32), lab_pre=lab[:, 1].astype(np.int32), lab_n=lab[:, 2].astype(np.int32), lab_dbin=lab[:, 3].astype(np.int8),
                        xl_pos=xp.astype(np.int32), xl_cnt=xc.astype(np.int32), meta=np.array([g.chrom, g.strand, str(g.start), str(g.end)]),
                        cov=cov_track(dep, seg, is_exon))
    man = dict(gene_id=g.gene_id, transcript_id=g.transcript_id, chrom=g.chrom, strand=g.strand, start=g.start, end=g.end, L=L, T=len(tpos), n_seg=len(exs) + len(ins),
               n_valid=int(valid.sum()), n_valid_exon=int(me.sum()), n_lab_pos=len(lab), n_lab=int(lab[:, 2].sum()), n_xl=int(xc.sum()))
    lev = dict(gene_id=g.gene_id, N=float(xc[valid[xp]].sum()), n_exon=int(me.sum()), n_intron=int(mi.sum()),
               depth_exon=dep[me].mean() if me.any() else 0.0, depth_intron=dep[mi].mean() if mi.any() else 0.0,
               N_rep1=float(xl["rep1"][1][valid[xl["rep1"][0]]].sum()), N_rep2=float(xl["rep2"][1][valid[xl["rep2"][0]]].sum()))
    return man, lev


@step
def dataset(rbp, cell, workers):                # dataset/:每个基因一个 .npz,加 manifest.parquet 和 gene_level.parquet / one .npz per gene, manifest.parquet, gene_level.parquet
    d, cd, out = config.rbp_dir(rbp, cell), config.cell_dir(cell), config.dataset_dir(rbp, cell)
    if done(f"{out}/manifest.parquet", f"{out}/gene_level.parquet"):
        return
    shutil.rmtree(out, ignore_errors=True)
    G = cell_tables(cell)
    # 标记按基因、按位置汇总。交联计数用 merged,标记只用 rep1 的(rep2 的留作独立检验);一个位置对应两个内含子时取较近的距离箱
    # Labels per gene and position. Counts come from merged, labels from rep1 only (rep2 labels stay an independent test);
    # a position labelled from two introns takes the nearer distance bin
    I = pd.read_parquet(f"{cd}/introns.parquet").rename(columns={"start": "intron_start", "end": "intron_end"})
    Lb = usable(f"{d}/labels_rep1.parquet").merge(I[["chrom", "strand", "intron_start", "intron_end", "gene_id"]], on=["chrom", "strand", "intron_start", "intron_end"])
    Lb = Lb.groupby(["gene_id", "xl_pos"], observed=True).agg(n_pre=("pre", "sum"), n_tot=("pre", "size"), dbin=("dbin", "min")).reset_index()
    _CELL.update(out=config.mk(out), genes=list(G.itertuples(index=False)),
                 lab={g: v[["xl_pos", "n_pre", "n_tot", "dbin"]].to_numpy(np.int64) for g, v in Lb.groupby("gene_id", sort=False)},
                 xl={lib: xl_by_gene(G, f"{d}/crosslinks_{lib}.parquet") for lib in ("merged", "rep1", "rep2")})
    with POOL(workers) as pool:
        res = [r for r in pool.imap(_pack, range(len(G)), chunksize=16) if r is not None]
    M, Lv = pd.DataFrame([r[0] for r in res]), pd.DataFrame([r[1] for r in res])
    # gene_level:每个基因的观测总数和按基因的输入;外显子 / 内含子 TPM = 平均深度 ÷ k
    # gene_level: observed totals and gene-level inputs of every gene; exon / intron TPM = mean depth / k
    k = json.load(open(f"{cd}/depth_per_tpm.json"))["k"]
    Lv = Lv.merge(pd.read_parquet(f"{cd}/transcripts.parquet")[["gene_id", "tpm_mean"]], on="gene_id", how="left")
    Lv["tpm_mean"] = Lv.tpm_mean.fillna(0.0)
    Lv["tpm_exon"], Lv["tpm_intron"] = Lv.depth_exon / k, Lv.depth_intron / k
    save(Lv, f"{out}/gene_level.parquet")
    save(M, f"{out}/manifest.parquet")
    return f"genes {len(M):,} (n_xl >= 100: {int((M.n_xl >= 100).sum()):,}), {M.L.sum() / 1e6:.1f} Mb, crosslinks {M.n_xl.sum():,}, label reads {M.n_lab.sum():,}"


def main():
    global OVERWRITE
    ap = argparse.ArgumentParser(description="数据准备 / data preparation: prep.py --cell CELL [--rbp RBP]")
    ap.add_argument("--cell", required=True, help="细胞系,如 HepG2 / cell line")
    ap.add_argument("--rbp", help="蛋白,如 RBFOX2;不给就只做细胞系一层 / protein; without it only the cell-line level is prepared")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true", help="重做已有的产物(给了 --rbp 时只重做蛋白一层)/ redo existing outputs (with --rbp only those of the protein level)")
    a = ap.parse_args()
    if a.cell not in REG["rnaseq"] or (a.rbp and f"{a.rbp}/{a.cell}" not in REG["eclip"]):
        sys.exit(f"encode_files.json 里没有 {a.cell}" + (f" 或 {a.rbp}/{a.cell}" if a.rbp else "") + ":先运行 download.py / not in the registry, run download.py first")
    OVERWRITE = a.overwrite and not a.rbp
    config.mk(config.cell_dir(a.cell))
    transcripts(a.cell); annotation(a.cell); intron_w(a.cell, a.workers); coverage(a.cell, a.workers); depth_per_tpm(a.cell); unambiguous(a.cell, a.workers)
    if a.rbp:
        OVERWRITE = a.overwrite
        config.mk(config.rbp_dir(a.rbp, a.cell))
        crosslinks(a.rbp, a.cell, a.workers); labels(a.rbp, a.cell, a.workers); mixing(a.rbp, a.cell); dataset(a.rbp, a.cell, a.workers)


if __name__ == "__main__":
    main()
