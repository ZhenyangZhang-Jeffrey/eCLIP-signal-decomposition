#!/usr/bin/env python
# Invariants of the code on small random genes (no real data needed); run after changing the code:
#   T1 minus strand: the loaded gene equals the hand-made reverse complement; the coordinate map of the mature sequence is consistent
#   T2 exon positions further than R from a junction get identical scores in both branches (no cross-position operation in the trunk)
#   T3 padding and other genes in the batch do not change a gene's output
#   T4 shares sum to 1 within every segment; q = 1 in introns; whole-gene shares and loss equal the hand computation
#   T5 scaling a gene's lambda leaves the loss unchanged (mine); direct: each profile sums to 1, the weighted sum is the predicted total
#   T6 the junction-read loss equals the hand computation; held-out genes carry no labels
#   T7 total regression: features equal the hand computation; ensemble = mean of the members' predicted totals
# Usage: python scripts/tests/test_model.py
import os, sys, tempfile

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D
import model as Mo

MIX = dict(log2_s=0.748, beta=0.399, label_delta=[0.1, 0.3, 0.0, -0.2, -0.8])


def make_gene(path, rng, strand, exons):   # exons: [(start, end), ...] in gene coordinates, genomic orientation
    L = exons[-1][1]
    is_exon = np.zeros(L, bool)
    for s, e in exons:
        is_exon[s:e] = True
    seq = rng.integers(0, 4, L).astype(np.int8)
    bnd = np.flatnonzero(np.diff(is_exon.astype(np.int8)) != 0) + 1
    seg = np.searchsorted(bnd, np.arange(L), side="right")
    d = np.abs(np.arange(L)[:, None] - np.r_[bnd, bnd - 1][None, :]).min(1)
    w = rng.uniform(0.01, 0.4, seg.max() + 1)[seg].astype(np.float32)
    mat_index = np.flatnonzero(is_exon)
    xl = rng.choice(L, 60, replace=False)
    lab = rng.choice(np.flatnonzero(is_exon), 6, replace=False)
    np.savez(path, meta=np.array(["chr1", strand, "1000", str(1000 + L)]), seq_pre=seq, seq_mat=seq[is_exon], mat_index=mat_index.astype(np.int32),
             seg=seg.astype(np.int32), valid=np.ones(L, bool), is_exon=is_exon, a_pre=w, a_mat=np.where(is_exon, 1 - w, 0).astype(np.float32),
             d_junc=d.astype(np.int32), cov=rng.normal(0, 1, L).astype(np.float32), xl_pos=xl.astype(np.int32), xl_cnt=rng.integers(1, 9, 60).astype(np.float32),
             lab_pos=lab.astype(np.int32), lab_pre=rng.integers(0, 3, 6), lab_n=rng.integers(3, 6, 6), lab_dbin=rng.integers(0, 5, 6))


def main():
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    tmp = tempfile.mkdtemp()
    R = Mo.TrunkSpec().receptive_radius()
    specs = [("gA", "+", [(0, 1500), (2500, 4600), (5200, 7000)]), ("gB", "-", [(0, 1300), (2000, 4400), (5600, 6400)]), ("gC", "+", [(0, 900), (1700, 3000)])]
    for g, s, ex in specs:
        make_gene(f"{tmp}/{g}.npz", rng, s, ex)
    tab = pd.DataFrame(dict(gene_id=[g for g, _, _ in specs], file=[f"{tmp}/{g}.npz" for g, _, _ in specs], L=[ex[-1][1] for _, _, ex in specs],
                            tpm_intron=[0.5, 2.0, 0.1], tpm_exon=[10.0, 3.0, 40.0]))
    ds = D.GeneSet(tab)
    # T1
    z, it = np.load(f"{tmp}/gB.npz"), ds[1]
    assert np.array_equal(it["seq_pre"], D.COMP[z["seq_pre"]][::-1]) and np.array_equal(it["is_exon"], z["is_exon"][::-1])
    assert np.array_equal(it["seq_pre"][it["mat_index"]], it["seq_mat"]), "the coordinate map of the mature sequence is inconsistent"
    assert np.isclose(it["c_obs"].sum(), z["xl_cnt"].sum()) and it["c_obs"][len(z["seq_pre"]) - 1 - z["xl_pos"][0]] > 0
    print("  T1 strand and coordinate map: ok")
    mine, sup = Mo.build("mine", dict(MIX)).eval(), Mo.build("direct", dict(MIX)).eval()
    with torch.no_grad():
        for m in (mine, sup):
            m.level_delta.normal_(0, 0.2); m.exon_log_gain.fill_(-0.1)
    b = D.collate([ds[k] for k in range(3)], pad=R)
    with torch.no_grad():
        o, os_ = mine(b), sup(b)
    # T2
    far = b["valid"] & b["is_exon"] & (b["d_junc"] > R)
    assert far.any() and float((o["logf_pre"] - o["logf_mat"]).abs()[far].max()) < 1e-4, "the two branches differ away from junctions"
    near = b["valid"] & b["is_exon"] & (b["d_junc"] <= 20)
    assert float((o["logf_pre"] - o["logf_mat"]).abs()[near].mean()) > 1e-3
    print(f"  T2 branches identical beyond R: max diff {float((o['logf_pre'] - o['logf_mat']).abs()[far].max()):.1e}")
    # T3
    with torch.no_grad():
        one, wide = mine(D.collate([ds[0]], pad=R)), mine(D.collate([ds[0]], pad=R + 700))
    L0 = ds[0]["L"]
    d1 = float((one["log_lam"][0, :L0] - o["log_lam"][0, :L0]).abs().max()); d2 = float((one["log_lam"][0, :L0] - wide["log_lam"][0, :L0]).abs().max())
    assert d1 < 1e-4 and d2 < 1e-4, (d1, d2)
    print(f"  T3 padding and batch mates: {max(d1, d2):.1e}")
    # T4
    for out in (o, os_):
        p = torch.where(b["valid"], out["log_p"].exp(), torch.zeros(()))
        s = torch.zeros(3, b["n_seg"]).scatter_add(1, b["seg"], p)
        assert torch.allclose(s[s > 0], torch.ones(()), atol=1e-4)
        assert torch.allclose(out["q"][b["valid"] & ~b["is_exon"]], torch.ones(()), atol=1e-6)
    t = mine.loss_terms(b, o)
    for j in range(3):
        v = b["valid"][j]; ll = o["log_lam"][j][v].double(); c = b["c_obs"][j][v].double()
        hand = float(-(c * (ll - torch.logsumexp(ll, 0))).sum())
        assert abs(hand - float(t["count"][j] + t["seg_total"][j])) < 1e-2 * max(1.0, abs(hand)), "within + between segments != multinomial loss over the gene"
    print("  T4 normalisation, q, whole-gene loss: ok")
    # T5
    with torch.no_grad():
        m2 = Mo.build("mine", dict(MIX, log2_s=0.748)).eval(); m2.load_state_dict(mine.state_dict()); m2.level_delta += 1.7   # the same shift of log lambda everywhere
        t2 = m2.loss_terms(b, m2(b))
    assert torch.allclose(t["count"] + t["seg_total"], t2["count"] + t2["seg_total"], rtol=1e-4), "the loss changed after scaling lambda"
    lam = torch.where(b["valid"], (os_["log_lam"].double() - os_["log_total"].double()[:, None]).exp(), torch.zeros((), dtype=torch.double))
    assert torch.allclose(lam.sum(1), torch.ones(3, dtype=torch.double), atol=1e-5), "direct: weighted sum != predicted total"
    k = sup.constants()
    n_ex, n_in = (b["valid"] & b["is_exon"]).sum(1).double(), (b["valid"] & ~b["is_exon"]).sum(1).double()
    A = k["c_i"] * b["tpm"][:, 0].double() * (n_in + n_ex) + k["c_e"] * b["tpm"][:, 1].double() * n_ex + 2 * k["b"]
    assert torch.allclose(os_["log_total"].double().exp(), A, rtol=1e-4), "direct: the total differs from the formula"
    sup.train(); assert float(sup.loss_terms(b, sup(b))["total"].sum()) > 0; sup.eval()
    assert float(sup.loss_terms(b, os_)["total"].sum()) == 0 and float(t["total"].sum()) == 0
    print("  T5 scale invariance; the direct model's profiles and total: ok")
    # T6
    lab = t["label"]; hand = torch.zeros(3, dtype=torch.double)
    for i in range(len(b["lab_bi"])):
        j, pos = int(b["lab_bi"][i]), int(b["lab_pos"][i])
        q = float(o["q"][j, pos].clamp(1e-6, 1 - 1e-6)); q = 1 / (1 + np.exp(-(np.log(q / (1 - q)) + MIX["label_delta"][int(b["lab_dbin"][i])])))
        hand[j] += -(float(b["lab_pre"][i]) * np.log(q) + float(b["lab_n"][i] - b["lab_pre"][i]) * np.log(1 - q))
    assert torch.allclose(lab.double(), hand, rtol=1e-3, atol=1e-3), "the junction-read loss differs from the hand computation"
    held = D.collate([D.GeneSet(tab, use_labels=[False, True, True])[k] for k in range(3)], pad=R)
    assert (held["lab_bi"] != 0).all() and len(held["lab_bi"]) == 12
    print("  T6 label loss; hold-out: ok")
    # T7
    with torch.no_grad():
        mine.total_coef.copy_(torch.tensor([1.5, 0.5, 0.3, -0.2, -0.3], dtype=torch.float64)); mine.total_bias.fill_(-5.8)
        o = mine(b)
        m3 = Mo.build("mine", dict(MIX)).eval(); m3.load_state_dict(mine.state_dict()); m3.total_bias.fill_(-5.0)
        ens = Mo.ensemble_forward([mine, m3], b)
    for j in range(3):
        v, ex = b["valid"][j], b["is_exon"][j]
        f = [float(torch.logsumexp(o["log_lam"][j][v].double(), 0)), np.log(float(b["tpm"][j, 1]) + 0.03), np.log(float(b["tpm"][j, 0]) + 0.03),
             np.log(float((v & ex).sum()) + 1), np.log(float((v & ~ex).sum()) + 1)]
        assert abs(-5.8 + float(np.dot(f, [1.5, 0.5, 0.3, -0.2, -0.3])) - float(o["log_total"][j])) < 1e-4, "the total differs from the hand computation"
    assert torch.allclose(ens["log_total"].exp(), (o["log_total"].exp() + (o["log_total"] + 0.8).exp()) / 2, rtol=1e-6)
    assert torch.allclose(ens["log_lam"][b["valid"]], o["log_lam"][b["valid"]].double().float(), atol=1e-4)
    print("  T7 total regression and ensemble: ok")
    print("ALL PASS")


if __name__ == "__main__":
    main()
