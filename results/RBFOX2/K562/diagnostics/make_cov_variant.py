# Diagnostic only: RNA-seq track of the K562 test genes recomputed with the depth divided by k_K562 / k_HepG2,
# so that the pseudo-depth inside log(depth + 0.25) means the same expression level in both libraries. CPU only.
import sys, json, os
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)).split("/results/")[0], "scripts"))
import config as C, data as D, prep as P

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cov_matched")
os.makedirs(OUT, exist_ok=True)
kK = json.load(open(f"{C.cell_dir('K562')}/depth_per_tpm.json"))["k"]
kH = json.load(open(f"{C.cell_dir('HepG2')}/depth_per_tpm.json"))["k"]
RATIO = kK / kH

def one(job):
    gene, file, strand = job
    z = np.load(file)
    dep = np.load(f"{C.cell_dir('K562')}/coverage/{gene}.npz")["depth"].astype(np.float64)
    seg, is_exon = z["seg"], z["is_exon"].astype(bool)
    same = bool(np.array_equal(P.cov_track(dep, seg, is_exon), z["cov"]))          # the stored track is reproduced with ratio 1
    new = P.cov_track(dep / RATIO, seg, is_exon)
    v = z["valid"].astype(bool)
    old = z["cov"].astype(np.float32)
    np.savez_compressed(f"{OUT}/{gene}.npz", cov=(new[::-1].copy() if strand == "-" else new))   # stored 5'->3'
    newf = new.astype(np.float32)
    return same, float(old[v & ~is_exon].std()) if (v & ~is_exon).any() else np.nan, float(newf[v & ~is_exon].std()) if (v & ~is_exon).any() else np.nan, \
           float(old[v & is_exon].std()) if (v & is_exon).any() else np.nan, float(newf[v & is_exon].std()) if (v & is_exon).any() else np.nan

if __name__ == "__main__":
    T = D.gene_table("RBFOX2", "K562")
    test = T[T.split == "test"]
    jobs = list(zip(test.gene_id.astype(str), test.file, test.strand.astype(str)))
    with Pool(4) as pool:
        R = pool.map(one, jobs, chunksize=16)
    A = np.array([r[1:] for r in R], float)
    print(f"ratio k_K562 / k_HepG2 = {RATIO:.3f}; genes {len(R):,}; stored track reproduced with ratio 1: {sum(r[0] for r in R):,}")
    print("median within-gene SD of the track (usable positions): intron old %.3f new %.3f | exon old %.3f new %.3f" % tuple(np.nanmedian(A, 0)))
    # the same statistic for the HepG2 test genes, for comparison
    TH = D.gene_table("RBFOX2", "HepG2"); th = TH[TH.split == "test"]
    sd = []
    for f in th.file:
        z = np.load(f); v, e, c = z["valid"].astype(bool), z["is_exon"].astype(bool), z["cov"].astype(np.float32)
        sd.append((c[v & ~e].std() if (v & ~e).any() else np.nan, c[v & e].std() if (v & e).any() else np.nan))
    print("HepG2 test genes: intron %.3f | exon %.3f" % tuple(np.nanmedian(np.array(sd, float), 0)))
