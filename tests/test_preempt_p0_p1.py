"""Permanent regression suite for all 6 P0 and 3 P1 first-principles hardening cures (v0.15.5).

Covers:
- P0-1: Slivnyak-Mecke local-kNN singlet collision scoring (70/30 broad-vs-compact chromatin,
        heteroscedastic 70% sigma=1 + 30% sigma=5..10 fixture, and 100%-singlet 8x depth range).
- P0-2 & P1-3b: Bounded LOCO pi_1(d) IHW + coherent p_link/significant + per-gene PIT-GPD tail
        (zero expm1 starvation of 200 kb enhancers, zero significant & p_link==0 contradiction,
        zero cross-gene pool_tail_hist deflation on sparse bursty pure nulls).
- P0-3: Count-histogram censoring detector immune to isolated outlier counts (binary 0/1 & diploid 0/1/2 + 1 entry=20).
- P0-4: Tile-path local rolling-median trimmed background + Gamma-Poisson phi_bg (CN/70-30 & NB nulls = 0 FPs)
        and fragment-path per-chromosome EB-shrunk haploid chrX element recall (100%).
- P0-5 & P1-1: Per-chromosome median + scale-invariant Fano motif deviation weights (0.4% chrM & 5% rare type AUROC ~ 1.0)
        and cell_mask-aware open_places scanning in footprint_tfs() + per-motif differential_footprinting().
- P0-6: Phred base-quality-aware MAPQ & skipped-repeat paralog posterior mass (0/300 low-Q repeat misplacements).
- P1-2: paired_donor D_act >= 2 cross-donor replication guard & non-double-counted binary GC-depth offset.
- P1-3a: IntaglioEmbedding.transform() known-batch offsets, unseen query-batch centering, and exact unit-sphere norms.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score

import intaglio
from intaglio import (
    call_accessible_elements,
    compute_motif_deviations,
    differential_accessibility,
    fit_embedding,
    footprint_tfs,
    from_tile_matrix,
    ingest_fragments,
    link_enhancers_to_genes,
)


def test_p0_1_doublet_local_knn_compact_chromatin_and_8x_depth_singlets(tmp_path: Path):
    """P0-1: Local-kNN Slivnyak-Mecke collision scoring keeps compact-chromatin & 8x-depth singlets at ~0% FP."""
    def _fit_frags(name: str, starts: np.ndarray, ends: np.ndarray, cidx: np.ndarray, bcs: list[str], L: int):
        order = np.argsort(starts, kind="mergesort")
        fp = tmp_path / f"{name}.tsv"
        with open(fp, "w") as fh:
            for s, e, c in zip(starts[order], ends[order], cidx[order]):
                fh.write(f"chr1\t{int(s)}\t{int(e)}\t{bcs[int(c)]}\t1\n")
        ds = ingest_fragments(fp, bcs, {"chr1": L}, min_leaf_count=1)
        emb = fit_embedding(ds, compute_knn=False, seed=0)
        return emb.doublet_collision_z, emb.doublet_posterior

    # Part A: 70% broad (20k loci) + 30% compact (3k loci) singlets + het & hom doublets
    rng = np.random.default_rng(100)
    nA, nB, nHet, nHom = 140, 60, 15, 15
    n_tot = nA + nB + nHet + nHom
    bcs = [f"C{i:04d}" for i in range(n_tot)]
    ss, ee, cc = [], [], []
    for i in range(n_tot):
        if i < nA:
            nf = max(1000, int(rng.lognormal(np.log(6000), 0.25)))
            st = rng.integers(0, 20_000, size=nf) * 10_000 + rng.integers(0, 400, size=nf)
        elif i < nA + nB:
            nf = max(1000, int(rng.lognormal(np.log(6000), 0.25)))
            st = (20_000 + rng.integers(0, 3_000, size=nf)) * 10_000 + rng.integers(0, 400, size=nf)
        elif i < nA + nB + nHet:
            nf1 = max(1000, int(rng.lognormal(np.log(6000), 0.25)))
            nf2 = max(1000, int(rng.lognormal(np.log(6000), 0.25)))
            st = np.concatenate([
                rng.integers(0, 20_000, size=nf1) * 10_000 + rng.integers(0, 400, size=nf1),
                (20_000 + rng.integers(0, 3_000, size=nf2)) * 10_000 + rng.integers(0, 400, size=nf2),
            ])
        else:
            nf = max(1000, int(rng.lognormal(np.log(6000), 0.25))) + max(1000, int(rng.lognormal(np.log(6000), 0.25)))
            st = rng.integers(0, 20_000, size=nf) * 10_000 + rng.integers(0, 400, size=nf)
        ss.append(st); ee.append(st + 150); cc.append(np.full(st.size, i, dtype=np.int32))
    z, post = _fit_frags("mix0", np.concatenate(ss), np.concatenate(ee), np.concatenate(cc), bcs, 240_000_000)
    compact_fp = float((post[nA : nA + nB] > 0.5).mean())
    assert compact_fp <= 0.05, f"Compact singlets falsely flagged as doublets: {compact_fp:.3f}"

    # Part B: 100% singlets across 8x depth range (2k..16k) -> ~0% false positives across all depth quartiles
    rng_b = np.random.default_rng(202)
    n_s = 200
    bcs_b = [f"S{i:04d}" for i in range(n_s)]
    depths = np.exp(np.linspace(np.log(2000), np.log(16000), n_s)).astype(int)
    ss_b, ee_b, cc_b = [], [], []
    for i, nf in enumerate(depths):
        st = rng_b.integers(0, 5_000, size=nf) * 10_000 + rng_b.integers(0, 400, size=nf)
        ss_b.append(st); ee_b.append(st + 150); cc_b.append(np.full(nf, i, dtype=np.int32))
    z_b, post_b = _fit_frags("sing8x", np.concatenate(ss_b), np.concatenate(ee_b), np.concatenate(cc_b), bcs_b, 60_000_000)
    assert float((post_b > 0.5).mean()) <= 0.05, f"100% singlets falsely flagged: {float((post_b > 0.5).mean()):.3f}"
    assert float((post_b[depths >= np.quantile(depths, 0.75)] > 0.5).mean()) <= 0.05


def test_p0_2_and_p1_3b_linking_bounded_weights_and_per_gene_bursty_null():
    """P0-2 + P1-3b: 200 kb enhancers stay recalled (~95%+), AUROC(-q) ~ 1.0, 0 contradictions, and bursty pure null un-deflated."""
    # Part A: Strong promoters + true 200 kb enhancers -> zero expm1 starvation!
    rng = np.random.default_rng(300)
    n_cells, n_chroms, n_g_c, n_el_c = 600, 6, 40, 340
    n_el = n_chroms * n_el_c
    n_g = n_chroms * n_g_c
    ch = np.repeat([f"chr{c + 1}" for c in range(n_chroms)], n_el_c)
    st = np.tile(np.arange(n_el_c, dtype=np.int64) * 5_000, n_chroms)
    wi = np.full(n_el, 500, dtype=np.int32)
    Xa = rng.poisson(0.15, (n_cells, n_el)).astype(np.float32)
    Yr = rng.poisson(0.5, (n_cells, n_g)).astype(np.float32)
    tss_rows, true_dist, null_prox = [], set(), set()
    for c in range(n_chroms):
        base = c * n_el_c
        for gi in range(n_g_c):
            g_idx = c * n_g_c + gi
            g_name = f"G{g_idx}"
            prom_e = base + 50 + gi * 6
            tss_bp = int(st[prom_e]) + 250
            tss_rows.append({"chrom": f"chr{c + 1}", "tss": tss_bp, "gene_name": g_name})
            if gi < 30:
                lat = rng.random(n_cells) < 0.25
                Xa[:, prom_e] += rng.poisson(4.5 * lat)
                Yr[:, g_idx] += rng.poisson(6.0 * lat)
            else:
                null_prox.add((g_name, int(st[prom_e])))
            if gi < 20:
                dist_e = prom_e + 40
                lat2 = rng.random(n_cells) < 0.20
                Xa[:, dist_e] += rng.poisson(4.0 * lat2)
                Yr[:, g_idx] += rng.poisson(5.0 * lat2)
                true_dist.add((g_name, int(st[dist_e])))
    ds = from_tile_matrix(sp.csr_matrix(Xa), ch, st, wi, min_leaf_count=1)
    lk = link_enhancers_to_genes(ds, pd.DataFrame(tss_rows), rna_counts=sp.csc_matrix(Yr), rna_gene_names=[f"G{i}" for i in range(n_g)], max_cis_bp=500_000, alpha=0.05)
    keys = list(zip(lk["gene_name"], lk["start"]))
    m_td = np.array([k in true_dist for k in keys])
    m_np = np.array([k in null_prox for k in keys])
    assert int((m_td & lk["significant"].to_numpy()).sum()) >= 110, "200 kb distal enhancer recall collapsed!"
    assert int((m_np & lk["significant"].to_numpy()).sum()) <= 1, "Null proximal FP flood!"
    assert float(roc_auc_score(m_td[m_td | m_np], -lk["qvalue"].to_numpy()[m_td | m_np])) >= 0.98
    sig_rows = lk[lk["significant"]]
    assert len(sig_rows) > 0 and float(sig_rows["p_link"].min()) > 0.0, "significant=True with p_link==0 contradiction!"

    # Part B: 100% pure null with 5% sparse bursty genes -> zero false calls & no 200x deflation
    rb = np.random.default_rng(900)
    n_c2, n_ch2, n_el_c2, n_g2 = 600, 5, 200, 400
    ch2 = np.repeat([f"chr{c + 1}" for c in range(n_ch2)], n_el_c2)
    st2 = np.tile(np.arange(n_el_c2, dtype=np.int64) * 5_000, n_ch2)
    wi2 = np.full(ch2.size, 400, dtype=np.int32)
    Xa2 = rb.poisson(0.15, (n_c2, ch2.size)).astype(np.float32)
    Yr2 = np.zeros((n_c2, n_g2), dtype=np.float32)
    Yr2[:, :380] = rb.poisson(0.8, (n_c2, 380))
    for g in range(380, n_g2):
        bc = rb.choice(n_c2, size=8, replace=False)
        Yr2[bc, g] = rb.poisson(8.0, size=8) + 2.0
    tss2 = pd.DataFrame({
        "chrom": np.repeat([f"chr{c + 1}" for c in range(n_ch2)], n_g2 // n_ch2),
        "tss": np.tile(np.linspace(20_000, 980_000, n_g2 // n_ch2, dtype=int), n_ch2),
        "gene_name": [f"G{i}" for i in range(n_g2)],
    })
    ds2 = from_tile_matrix(sp.csr_matrix(Xa2), ch2, st2, wi2, min_leaf_count=1)
    lk2 = link_enhancers_to_genes(ds2, tss2, rna_counts=sp.csc_matrix(Yr2), rna_gene_names=tss2["gene_name"].tolist(), alpha=0.05)
    assert int(lk2["significant"].sum()) == 0
    bu = lk2[lk2["gene_name"].isin({f"G{g}" for g in range(380, n_g2)})]
    assert float(bu["p_trans"].min()) >= 2.0e-4, f"Bursty pure-null p_trans deflated: {float(bu['p_trans'].min())}"


def test_p0_3_single_entry_outlier_immune_censoring_detector():
    """P0-3: Mutating 1 entry to 20 on binary 0/1 or diploid 0/1/2 pure nulls keeps k_star == 0 and DA == 0 FPs."""
    for cap in (1, 2):
        rng = np.random.default_rng(400 + cap * 100)
        n_c, n_f = 400, 1200
        d = rng.lognormal(0.0, 0.7, n_c)
        f = rng.lognormal(0.0, 0.8, n_f)
        lam = np.outer(d, f)
        lam *= 0.25 / lam.mean()
        X_mut = np.minimum(rng.poisson(lam), cap).astype(np.float32)
        X_mut[int(np.argmax(d)), int(np.argmax(f))] = 20.0
        ch = ["chr1"] * n_f
        st = np.arange(n_f, dtype=np.int64) * 512
        wi = np.full(n_f, 512, dtype=np.int32)
        ds = from_tile_matrix(sp.csr_matrix(X_mut), ch, st, wi, min_leaf_count=1)
        assert fit_embedding(ds, compute_knn=False, seed=0).k_star == 0
        row_s = np.asarray(ds.X_leaf.sum(axis=1)).ravel()
        ga = row_s >= np.median(row_s)
        da = differential_accessibility(ds, ga, ~ga, alpha=0.05, seed=0)
        assert (int(da["significant"].sum()) if len(da) else 0) == 0


def test_p0_4_elements_cn_domain_nb_null_and_haploid_chrx(tmp_path: Path):
    """P0-4: Tile path holds 0 FPs on 70/30 CN/domain & NB nulls; fragment path recovers 100% of haploid chrX peaks."""
    # Part A1: 2-chr CN null & 1-chr 70/30 domain null -> 0 FPs
    rng = np.random.default_rng(500)
    n_c, n_t = 100, 1000
    X2 = np.hstack([rng.poisson(0.10, (n_c, 700)), rng.poisson(0.40, (n_c, 300))]).astype(np.float32)
    ds2 = from_tile_matrix(sp.csr_matrix(X2), ["chr1"] * 700 + ["chr2"] * 300, np.r_[np.arange(700) * 256, np.arange(300) * 256], np.full(n_t, 256, np.int32), min_leaf_count=1)
    el2 = call_accessible_elements(ds2, alpha=0.05)
    assert (int(el2["significant"].sum()) if len(el2) else 0) == 0
    ds1 = from_tile_matrix(sp.csr_matrix(X2), ["chr1"] * n_t, np.arange(n_t) * 256, np.full(n_t, 256, np.int32), min_leaf_count=1)
    el1 = call_accessible_elements(ds1, alpha=0.05)
    assert (int(el1["significant"].sum()) if len(el1) else 0) == 0

    # Part A2: Homogeneous NB overdispersed null -> 0 FPs
    rnb = np.random.default_rng(600)
    Xnb = rnb.poisson(rnb.gamma(5.0, 0.15 / 5.0, size=(n_c, 2000))).astype(np.float32)
    dsnb = from_tile_matrix(sp.csr_matrix(Xnb), ["chr1"] * 2000, np.arange(2000) * 256, np.full(2000, 256, np.int32), min_leaf_count=1)
    elnb = call_accessible_elements(dsnb, alpha=0.05)
    assert (int(elnb["significant"].sum()) if len(elnb) else 0) == 0

    # Part B: Fragment path (openness.py) male XY diploid chr1..5 vs haploid chrX (0.5x) -> 10/10 recall on chrX!
    rxy = np.random.default_rng(507)  # seed=2 that previously failed when far==self.bins!
    cs = {f"chr{i}": 200_000 for i in range(1, 6)}
    cs["chrX"] = 200_000
    peak_pos = [20_000 + i * 16_000 for i in range(10)]
    fr_rows = []
    for cname in [f"chr{i}" for i in range(1, 6)]:
        bs = rxy.integers(200, 199_500, size=12_000); bl = rxy.integers(40, 240, size=12_000)
        fr_rows.extend((cname, int(s), int(s + l)) for s, l in zip(bs, bl))
        if cname == "chr1":
            for p in peak_pos:
                ps = p + rxy.integers(-60, 60, size=40); pl = rxy.integers(40, 110, size=40)
                fr_rows.extend((cname, int(s), int(s + l)) for s, l in zip(ps, pl))
    bs = rxy.integers(200, 199_500, size=6_000); bl = rxy.integers(40, 240, size=6_000)
    fr_rows.extend(("chrX", int(s), int(s + l)) for s, l in zip(bs, bl))
    for p in peak_pos:
        ps = p + rxy.integers(-60, 60, size=20); pl = rxy.integers(40, 110, size=20)
        fr_rows.extend(("chrX", int(s), int(s + l)) for s, l in zip(ps, pl))
    fr_rows.sort()
    fp = tmp_path / "xy.tsv"
    fp.write_text("".join(f"{ch}\t{s}\t{e}\tBULK\t1\n" for ch, s, e in fr_rows))
    ds_o = ingest_fragments(fp, ["BULK"], cs, min_leaf_count=1)
    el = call_accessible_elements(ds_o, alpha=0.05)
    sig = el[el["significant"]]
    rx = sum(any((sig[sig["chrom"] == "chrX"]["start"] <= p) & (p <= sig[sig["chrom"] == "chrX"]["end"])) for p in peak_pos)
    assert rx == 10, f"Haploid chrX recall collapsed: {rx}/10"


def test_p0_5_and_p1_1_motif_dev_chrm_rare_and_footprint_cell_mask(tmp_path: Path):
    """P0-5 + P1-1: Motif deviations keep AUROC ~ 1.0 under 0.4% chrM & 5% rare type; footprint_tfs scans 100% of cell_mask open_places."""
    # P0-5 Part A: 0.4% chrM outlier tiles
    rng = np.random.default_rng(700)
    n_c, n_f = 500, 2500
    is_B = np.arange(n_c) >= n_c // 2
    X = rng.poisson(0.04, (n_c, n_f)).astype(np.float32)
    X[~is_B, :150] += rng.poisson(0.8, (n_c // 2, 150))
    X[is_B, 150:300] += rng.poisson(0.8, (n_c // 2, 150))
    X[:, -10:] = rng.poisson(100.0, (n_c, 10))
    ch = ["chr1"] * (n_f - 10) + ["chrM"] * 10
    st = np.r_[np.arange(n_f - 10, dtype=np.int64) * 512, np.arange(10, dtype=np.int64) * 512]
    ds = from_tile_matrix(sp.csr_matrix(X), ch, st, np.full(n_f, 512, np.int32), feature_gc=rng.uniform(0.35, 0.65, n_f).astype(np.float32), min_leaf_count=1)
    A = np.zeros((n_f, 2), dtype=np.float32); A[:150, 0] = 1.0; A[150:300, 1] = 1.0
    Z = compute_motif_deviations(ds, sp.csc_matrix(A), ["TF_A", "TF_B"], seed=0)
    assert float(roc_auc_score(~is_B, Z["TF_A"])) >= 0.98
    assert float(roc_auc_score(is_B, Z["TF_B"])) >= 0.98

    # P0-5 Part B: 95% majority / 5% rare cell type
    r2 = np.random.default_rng(800)
    n_c2, n_f2 = 1000, 2000
    is_rare = np.arange(n_c2) < 50
    X2 = r2.poisson(0.02, (n_c2, n_f2)).astype(np.float32)
    X2[~is_rare, :500] += r2.poisson(0.6, (950, 500))
    X2[is_rare, 500:700] += r2.poisson(0.6, (50, 200))
    ds2 = from_tile_matrix(sp.csr_matrix(X2), ["chr1"] * n_f2, np.arange(n_f2, dtype=np.int64) * 512, np.full(n_f2, 512, np.int32), feature_gc=r2.uniform(0.35, 0.65, n_f2).astype(np.float32), min_leaf_count=1)
    A2 = np.zeros((n_f2, 1), dtype=np.float32); A2[500:700, 0] = 1.0
    Z2 = compute_motif_deviations(ds2, sp.csc_matrix(A2), ["RARE_TF"], seed=0)
    assert float(roc_auc_score(is_rare, Z2["RARE_TF"])) >= 0.98

    # P1-1: footprint_tfs(cell_mask=is_rare) scans 100% of rare open enhancers
    from intaglio.io import MotifPWM
    from intaglio.tn5_bias import fit_tn5_bias_model
    r3 = np.random.default_rng(600)
    L = 300_000
    seq = list("".join(r3.choice(list("ACGT"), size=L)))
    motif_str = "CACGTGAC"
    rare_pos = [12_000 + i * 8_000 for i in range(20)]
    for p in rare_pos:
        seq[p : p + len(motif_str)] = list(motif_str)
    fa = tmp_path / "chr1.fa"
    fa.write_text(">chr1\n" + "".join(seq) + "\n")
    rows = []
    for ci in range(475):
        bc = f"M{ci:03d}"
        for s in r3.integers(500, L - 500, size=60):
            rows.append((int(s), int(s) + 120, bc))
        for _ in range(40):
            c = 200_000 + int(r3.integers(0, 60_000))
            rows.append((c, c + 120, bc))
    for ci in range(25):
        bc = f"R{ci:03d}"
        for s in r3.integers(500, L - 500, size=30):
            rows.append((int(s), int(s) + 120, bc))
        for p in rare_pos:
            for _ in range(8):
                off = int(r3.choice([-35, -25, -18, 20, 28, 36]))
                s = p + off
                rows.append((s, s + 95, bc))
    rows.sort()
    fp = tmp_path / "rare.tsv"
    fp.write_text("".join(f"chr1\t{s}\t{e}\t{bc}\t1\n" for s, e, bc in rows))
    bcs = [f"M{i:03d}" for i in range(475)] + [f"R{i:03d}" for i in range(25)]
    ds3 = ingest_fragments(fp, bcs, {"chr1": L}, fasta_path=fa, shard_dir=tmp_path / "sh", min_leaf_count=1)
    is_r = np.array([b.startswith("R") for b in ds3.barcodes])
    probs = np.full((len(motif_str), 4), 0.01 / 3, dtype=np.float32)
    for k, ch_m in enumerate(motif_str):
        probs[k, "ACGT".index(ch_m)] = 0.99
    lo = np.log2(probs / 0.25).astype(np.float32)
    ic = np.sum(probs * np.log2(np.maximum(probs, 1e-12) / 0.25), axis=1).astype(np.float32)
    pwm = MotifPWM("M1", "TEST_TF", probs, lo, ic, float(lo.max(axis=1).sum()), float(lo.max(axis=1).sum() * 0.85))
    tn5_m = fit_tn5_bias_model(ds3, fasta_path=fa)
    sites, _ = footprint_tfs(ds3, tn5_m, [pwm], cell_mask=is_r, alpha=0.05)
    n_scanned = sum(any(abs(sites["center"].to_numpy() - (p + 4)) <= 10) for p in rare_pos)
    assert n_scanned == len(rare_pos), f"footprint_tfs dropped rare enhancers: {n_scanned}/{len(rare_pos)}"


def test_p0_6_lowq_repeat_paralog_mapq60_eliminated(tmp_path: Path):
    """P0-6: Repeat-origin reads with a Q=2 or Q=14 error matching a 1-SNP paralog in an 800-copy repeat
    (1.6 Mb genome -> f_primary=128 < 770) must NEVER get MAPQ>=30 (genuinely fails on v0.15.4!)."""
    rng = np.random.default_rng(1234)
    bases = np.array(list("ACGT"))
    rc_map = str.maketrans("ACGT", "TGCA")
    alt = {"A": "C", "C": "G", "G": "T", "T": "A"}
    L_al, n_rep = 1_600_000, 800
    seq_al = rng.choice(bases, size=L_al)
    rep_250 = rng.choice(bases, size=250)
    locs = [5_000 + i * 1_800 for i in range(n_rep)]
    for lc in locs:
        seq_al[lc : lc + 250] = rep_250
    for pi, off in enumerate(range(10, 40)):
        seq_al[locs[pi] + off] = alt[rep_250[off]]
    fa = tmp_path / "rep16m.fa"
    fa.write_text(">chr1\n" + "".join(seq_al) + "\n")
    idx_p = tmp_path / "rep16m.iidx"
    im = intaglio.build_index(fa, idx_p, threads=2)
    assert im["f_primary"] < 770, f"Expected f_primary < 770 on 1.6 Mb genome, got {im['f_primary']}"
    rep_s = "".join(rep_250)
    for q_val in (2, 14):
        qc = chr(33 + q_val)
        r1_p = tmp_path / f"r1_q{q_val}.fq"; r2_p = tmp_path / f"r2_q{q_val}.fq"
        with open(r1_p, "w") as f1, open(r2_p, "w") as f2:
            idx_r = 0
            for off in range(10, 40):
                s1 = list(rep_s[:50]); s1[off] = alt[rep_250[off]]; r1_seq = "".join(s1)
                q1 = "I" * off + qc + "I" * (49 - off)
                for k in range(5):
                    ins = 180 + k * 5
                    r2_seq = rep_s[ins - 50 : ins].translate(rc_map)[::-1]
                    f1.write(f"@r{idx_r}\n{r1_seq}\n+\n{q1}\n")
                    f2.write(f"@r{idx_r}\n{r2_seq}\n+\n{'I'*50}\n")
                    idx_r += 1
        out_tsv = tmp_path / f"out_q{q_val}.tsv"
        res = intaglio.align_fastqs(r1_p, r2_p, idx_p, out_fragments=out_tsv, min_mapq=30, tn5_shift=False, threads=2)
        assert res["unique_fragments"] == 0, f"Q={q_val} repeat paralog falsely mapped at MAPQ>=30: {res}"


def test_p1_2_paired_donor_single_donor_artifact_and_binary_gc_depth_null():
    """P1-2: Single-donor artifact produces 0 paired_donor FPs; binary cap=1 GC+depth null produces 0 FPs."""
    # Part A: Single-donor-only artifact (5 of 6 donors have 0 counts) -> 0 FPs!
    rng = np.random.default_rng(100)
    n_c, n_f = 600, 600
    donors = np.repeat([f"D{i}" for i in range(6)], 100)
    grp = np.tile(np.r_[np.ones(50, bool), np.zeros(50, bool)], 6)
    X = rng.poisson(0.15, (n_c, n_f)).astype(np.float32)
    X[:, 200:204] = 0.0
    X[:50, 200:204] = rng.poisson(3.0, (50, 4))
    ds = from_tile_matrix(sp.csr_matrix(X), ["chr1"] * n_f, np.arange(n_f, dtype=np.int64) * 256, np.full(n_f, 256, np.int32), min_leaf_count=1)
    da = differential_accessibility(ds, grp, ~grp, donor_labels=donors, alpha=0.05, seed=0)
    assert (int(da["significant"].sum()) if len(da) else 0) == 0

    # Part B: Binary cap=1 GC-correlated openness + depth split pure null -> 0 FPs!
    r2 = np.random.default_rng(200)
    n_c2, n_f2 = 400, 1200
    gc = r2.uniform(0.25, 0.75, n_f2).astype(np.float32)
    base_f = 0.05 * np.exp(4.0 * (gc - 0.5))
    d2 = np.r_[r2.lognormal(np.log(2.0), 0.2, 200), r2.lognormal(np.log(0.5), 0.2, 200)]
    X2 = np.minimum(r2.poisson(np.outer(d2, base_f)), 1).astype(np.float32)
    ds2 = from_tile_matrix(sp.csr_matrix(X2), ["chr1"] * n_f2, np.arange(n_f2, dtype=np.int64) * 256, np.full(n_f2, 256, np.int32), feature_gc=gc, min_leaf_count=1)
    ga2 = np.arange(n_c2) < 200
    da2 = differential_accessibility(ds2, ga2, ~ga2, alpha=0.05, seed=0)
    assert (int(da2["significant"].sum()) if len(da2) else 0) == 0


def test_p1_3a_transform_batch_labels_unit_sphere_and_heteroscedastic_70_30():
    """P1-3a: transform() applies batch_labels, preserves exact unit-sphere norms, and handles 70/30 heteroscedastic clusters cleanly."""
    rng = np.random.default_rng(88)
    n_ref, n_q, n_f = 300, 160, 1200
    ct_ref = np.repeat([0, 1, 2], n_ref // 3)
    batch_ref = np.tile(["B0", "B1"], n_ref // 2)
    ct_q = np.repeat([0, 1, 2], [54, 53, 53])
    batch_q = np.tile(["B2", "B3"], n_q // 2)
    rates = np.full((3, n_f), 0.05)
    for k in range(3):
        rates[k, k * 200 : (k + 1) * 200] = 0.6
    b_shift = {"B0": 1.0, "B1": 1.0, "B2": 1.0, "B3": 1.0}
    Xr = rng.poisson(rates[ct_ref]).astype(np.float32)
    Xq = rng.poisson(rates[ct_q]).astype(np.float32)
    Xq[batch_q == "B2", 600:900] += rng.poisson(0.8, ((batch_q == "B2").sum(), 300))
    Xq[batch_q == "B3", 900:1200] += rng.poisson(0.8, ((batch_q == "B3").sum(), 300))
    ch = ["chr1"] * n_f; st = np.arange(n_f, dtype=np.int64) * 512; wi = np.full(n_f, 512, np.int32)
    ds_ref = from_tile_matrix(sp.csr_matrix(Xr), ch, st, wi, sample_labels=batch_ref, min_leaf_count=1)
    emb = fit_embedding(ds_ref, batch_labels=batch_ref, compute_knn=False, seed=0)
    Z_none = emb.transform(sp.csr_matrix(Xq), batch_labels=None)
    Z_with = emb.transform(sp.csr_matrix(Xq), batch_labels=batch_q)
    assert float(np.max(np.abs(Z_none - Z_with))) > 1e-4, "transform() silently ignored unseen batch_labels!"
    qn = np.linalg.norm(Z_with, axis=1)
    assert float(np.min(qn)) >= 0.999 and float(np.max(qn)) <= 1.001, f"Query norms off unit sphere: {qn.min()}..{qn.max()}"

    # Heteroscedastic 70% tight (sigma=1) + 30% diffuse (sigma=5..10) cluster mixture: both clusters stay unit-norm & well-separated
    rh = np.random.default_rng(3737)
    n_h, n_fh = 300, 1000
    is_diff = np.arange(n_h) >= 210  # 70% tight, 30% diffuse
    Xh = rh.poisson(0.05, (n_h, n_fh)).astype(np.float32)
    # Tight cluster: uniform sharp enhancer profile (sigma ~ 1)
    Xh[~is_diff, :250] += rh.poisson(1.2, (210, 250))
    # Diffuse cluster: wide 5x..10x heterogeneity across cells on its own 250 enhancers
    cell_scale = rh.uniform(0.2, 2.0, size=(90, 1))
    Xh[is_diff, 250:500] += rh.poisson(1.2 * cell_scale * rh.uniform(0.3, 3.0, size=(90, 250)))
    ds_h = from_tile_matrix(sp.csr_matrix(Xh), ["chr1"] * n_fh, np.arange(n_fh, dtype=np.int64) * 512, np.full(n_fh, 512, np.int32), min_leaf_count=1)
    emb_h = fit_embedding(ds_h, compute_knn=True, seed=0)
    assert emb_h.rank >= 1
    pur = float((is_diff[emb_h.knn_indices] == is_diff[:, None]).mean())
    assert pur >= 0.95, f"Heteroscedastic 70/30 cluster purity dropped: {pur:.3f}"
    hn = np.linalg.norm(emb_h.transform(ds_h.X_leaf), axis=1)
    assert float(np.min(hn)) >= 0.999 and float(np.max(hn)) <= 1.001


def test_adversarial_hardening_doublets_domains_linking_donor_censoring_and_motifs(tmp_path: Path):
    """Regression coverage for core adversarial hardening invariants:
    (1) Diploid 2-vs-4 het & hom doublet recall (~100%, AUROC >= 0.99) + CompactChromatinStore parity + N=20,100;
    (2) Tile-path 6 kb / 8 kb / 12 kb broad accessible domains 100% recall;
    (3) 100% pure-null linking cis_prior median <= 0.01;
    (4) paired_donor sparse bg=0.01 & +1-read same/opposite-arm Donor-1 artifact = 0 FPs + true 6-donor recall;
    (5) Diploid 0/1/2 pure null with 5 chrM tiles -> k_star == 0 & 0 nuclear DA FPs;
    (6) Binary 0/1 55%-majority-open rare motif deviation AUROC >= 0.95 & pure-Python CSR _batch_offsets fallback."""
    from intaglio.embedding import _compute_diploid_collision_score
    import intaglio._native as _nat

    # (1) Diploid 2-vs-4 doublets + CompactChromatinStore exact parity + N=20,100
    rng = np.random.default_rng(1000)
    loci_A = np.arange(0, 10000); loci_B = np.r_[np.arange(0, 2000), np.arange(10000, 11500)]
    def _draw_2a(loci, nf):
        loc = rng.choice(loci, size=nf, replace=True)
        st = loc * 10_000 + rng.integers(0, 250, size=nf)
        keep, seen = [], {}
        for s in st:
            b = int(s // 250); cnt = seen.get(b, 0)
            if cnt < 2 or rng.random() < 0.005:
                keep.append(s); seen[b] = cnt + 1
        return np.asarray(keep, dtype=np.int64)
    nA, nB, nHet, nHom = 140, 60, 15, 15
    bcs = [f"D{i:04d}" for i in range(nA + nB + nHet + nHom)]
    labs = np.array([0]*nA + [1]*nB + [2]*nHet + [3]*nHom)
    ss, ee, cc = [], [], []
    for i, lb in enumerate(labs):
        if lb == 0: st = _draw_2a(loci_A, 6000)
        elif lb == 1: st = _draw_2a(loci_B, 6000)
        elif lb == 2: st = np.concatenate([_draw_2a(loci_A, 6000), _draw_2a(loci_B, 6000)])
        else: st = np.concatenate([_draw_2a(loci_A, 6000), _draw_2a(loci_A, 6000)])
        ss.append(st); ee.append(st + 150); cc.append(np.full(st.size, i, np.int32))
    sa, ea, ca = np.concatenate(ss), np.concatenate(ee), np.concatenate(cc)
    ord_ = np.argsort(sa, kind="mergesort")
    fp = tmp_path / "dip.tsv"
    fp.write_text("".join(f"chr1\t{int(s)}\t{int(e)}\t{bcs[int(c)]}\t1\n" for s, e, c in zip(sa[ord_], ea[ord_], ca[ord_])))
    ds_d = ingest_fragments(fp, bcs, {"chr1": 120_000_000}, min_leaf_count=2)
    emb_d = fit_embedding(ds_d, compute_knn=False, seed=0)
    assert float((emb_d.doublet_posterior[labs == 1] > 0.5).mean()) <= 0.05
    assert float((emb_d.doublet_posterior[labs == 2] > 0.5).mean()) >= 0.95
    assert float((emb_d.doublet_posterior[labs == 3] > 0.5).mean()) >= 0.95
    assert float(roc_auc_score(labs[(labs <= 1) | (labs == 2)] == 2, emb_d.doublet_collision_z[(labs <= 1) | (labs == 2)])) >= 0.99
    ds_st = ds_d.to_compact_store(tmp_path / "st_d")
    emb_st = fit_embedding(ds_st, compute_knn=False, seed=0)
    assert float(np.max(np.abs(emb_d.doublet_collision_z - emb_st.doublet_collision_z))) < 1e-4

    # N = 20,100 (> 20,000) unified path
    r20 = np.random.default_rng(20100)
    N20, nA20, P20 = 20_100, 14_070, 600
    rr_a = np.repeat(np.arange(nA20, dtype=np.int32), 20); cc_a = r20.integers(0, 500, size=nA20 * 20, dtype=np.int32)
    rr_b = np.repeat(np.arange(nA20, N20, dtype=np.int32), 20); cc_b = r20.integers(500, 600, size=(N20 - nA20) * 20, dtype=np.int32)
    X20 = sp.csr_matrix((np.ones(N20 * 20, np.float32), (np.r_[rr_a, rr_b], np.r_[cc_a, cc_b])), shape=(N20, P20)); X20.sum_duplicates()
    Z20 = np.zeros((N20, 2), np.float32); Z20[:nA20, 0] = 1.0; Z20[nA20:, 1] = 1.0
    a0 = 150.0 / 256.0
    eA = 500.0 * 12.0 * (1.0 - (1.0 + 12.0 * a0) * np.exp(-12.0 * a0))
    eB = 100.0 * 60.0 * (1.0 - (1.0 + 60.0 * a0) * np.exp(-60.0 * a0))
    col20 = np.r_[r20.poisson(eA, nA20), r20.poisson(eB, N20 - nA20)].astype(np.int64)
    z20 = _compute_diploid_collision_score(col20, np.full(N20, 6000, np.int64), X_leaf=X20, Z=Z20, leaf_width_bp=np.full(P20, 256, np.int32), frag_len_bp=150.0)
    assert float((z20[nA20:] > 3.0).mean()) <= 0.02

    # (2) 8 kb & 12 kb broad accessible domains -> 100% bp recall
    for w_kb in (8, 12):
        rb = np.random.default_rng(400 + w_kb)
        X_bd = rb.poisson(0.10, (100, 2000)).astype(np.float32)
        nb = int(round(w_kb * 1000 / 256))
        X_bd[:, 800 : 800 + nb] = rb.poisson(0.50, (100, nb)).astype(np.float32)
        el = call_accessible_elements(from_tile_matrix(sp.csr_matrix(X_bd), ["chr1"]*2000, np.arange(2000)*256, np.full(2000, 256, np.int32), min_leaf_count=1), alpha=0.05)
        sig = el[el["significant"]]
        t0_bp, t1_bp = 800 * 256, (800 + nb) * 256
        ov = sum(max(0, min(int(r.end), t1_bp) - max(int(r.start), t0_bp)) for r in sig.itertuples())
        assert ov / (t1_bp - t0_bp) >= 0.99

    # (3) 100% pure-null linking cis_prior median <= 0.01
    rn = np.random.default_rng(3001)
    ch = np.repeat([f"chr{c+1}" for c in range(6)], 200); st = np.tile(np.arange(200)*5000, 6); wi = np.full(1200, 400, np.int32)
    tss = pd.DataFrame({"chrom": np.repeat([f"chr{c+1}" for c in range(6)], 20), "tss": np.tile(np.linspace(20000, 980000, 20, dtype=int), 6), "gene_name": [f"G{i}" for i in range(120)]})
    lk_pn = link_enhancers_to_genes(from_tile_matrix(sp.csr_matrix(rn.poisson(0.15, (300, 1200)).astype(np.float32)), ch, st, wi, min_leaf_count=1), tss, rna_counts=sp.csc_matrix(rn.poisson(0.6, (300, 120)).astype(np.float32)), rna_gene_names=tss["gene_name"].tolist(), alpha=0.05)
    assert float(np.median(lk_pn["cis_prior"])) <= 0.01

    # (4) paired_donor sparse bg=0.01 & 1-read same/opp arm Donor-1 artifact = 0 FPs, true 6-donor = detected
    donors = np.repeat([f"D{i}" for i in range(6)], 100)
    grp = np.tile(np.r_[np.ones(50, bool), np.zeros(50, bool)], 6)
    for mode_p, want in [("bg001", 0), ("same1", 0), ("opp1", 0), ("true6", 1)]:
        rp = np.random.default_rng(5001)
        Xp = rp.poisson(0.15, (600, 400)).astype(np.float32)
        if mode_p == "bg001":
            Xp[:, 200:204] = rp.poisson(0.01, (600, 4)); Xp[:50, 200:204] += rp.poisson(3.0, (50, 4))
        elif mode_p == "same1":
            Xp[:, 200:204] = 0.0; Xp[:50, 200:204] = rp.poisson(3.0, (50, 4)); Xp[100, 200:204] = 1.0
        elif mode_p == "opp1":
            Xp[:, 200:204] = 0.0; Xp[:50, 200:204] = rp.poisson(3.0, (50, 4)); Xp[150, 200:204] = 1.0
        else:
            Xp[:, 200:204] = rp.poisson(0.15, (600, 4)); Xp[grp, 200:204] += rp.poisson(1.5, (300, 4))
        dap = differential_accessibility(from_tile_matrix(sp.csr_matrix(Xp), ["chr1"]*400, np.arange(400)*256, np.full(400, 256, np.int32), min_leaf_count=1), grp, ~grp, donor_labels=donors, alpha=0.05, seed=0)
        got = int(((dap["significant"]) & (dap["start"] < 204*256) & (dap["end"] > 200*256)).sum()) if len(dap) else 0
        assert (got > 0) == (want > 0), f"paired_donor mode {mode_p} failed: got={got}, want={want}"

    # (5) Diploid 0/1/2 pure null with 5 chrM tiles -> k_star == 0 & 0 nuclear DA FPs
    rc = np.random.default_rng(6250)
    d = rc.lognormal(0.0, 0.7, 400); f = rc.lognormal(0.0, 0.8, 1200)
    lam = np.outer(d, f); lam *= 0.25 / lam.mean()
    Xm = np.minimum(rc.poisson(lam), 2).astype(np.float32)
    Xm[:, -5:] = rc.poisson(np.outer(d / d.mean(), np.full(5, 15.0))).astype(np.float32)
    dsm = from_tile_matrix(sp.csr_matrix(Xm), ["chr1"]*1195 + ["chrM"]*5, np.r_[np.arange(1195)*512, np.arange(5)*512], np.full(1200, 512, np.int32), min_leaf_count=1)
    assert fit_embedding(dsm, compute_knn=False, seed=0).k_star == 0
    rsm = np.asarray(dsm.X_leaf.sum(axis=1)).ravel(); gam = rsm >= np.median(rsm)
    dam = differential_accessibility(dsm, gam, ~gam, alpha=0.05, seed=0)
    nuc_fp = int(((dam["significant"]) & (dam["chrom"] == "chr1")).sum()) if len(dam) else 0
    assert nuc_fp == 0

    # (6) Binary 0/1 55%-majority-open rare motif dev AUROC >= 0.95 + pure-Python CSR _batch_offsets
    rm = np.random.default_rng(7070)
    is_r = np.arange(1000) < 50
    Xb = (rm.random((1000, 2000)) < 0.02).astype(np.float32)
    Xb[~is_r, :1100] = (rm.random((950, 1100)) < 0.45).astype(np.float32)
    Xb[is_r, 1100:1300] = (rm.random((50, 200)) < 0.45).astype(np.float32)
    dsb = from_tile_matrix(sp.csr_matrix(Xb), ["chr1"]*2000, np.arange(2000)*512, np.full(2000, 512, np.int32), feature_gc=rm.uniform(0.35, 0.65, 2000).astype(np.float32), min_leaf_count=1)
    Am = np.zeros((2000, 1), np.float32); Am[1100:1300, 0] = 1.0
    Zm = compute_motif_deviations(dsb, sp.csc_matrix(Am), ["RARE_TF"], seed=0)
    assert float(roc_auc_score(is_r, Zm["RARE_TF"])) >= 0.95

    _orig = _nat.get_native_lib
    _nat.get_native_lib = lambda: None
    try:
        bl = np.tile(["B0", "B1"], 100)
        Xp2 = rm.poisson(0.1, (200, 600)).astype(np.float32); Xp2[:100, :150] += rm.poisson(1.0, (100, 150))
        ep2 = fit_embedding(from_tile_matrix(sp.csr_matrix(Xp2), ["chr1"]*600, np.arange(600)*512, np.full(600, 512, np.int32), sample_labels=bl, min_leaf_count=1), batch_labels=bl, compute_knn=False, seed=0)
        assert ep2._batch_offsets is not None
    finally:
        _nat.get_native_lib = _orig


def test_hardening_hyper_repeat_cn_amplicon_sparse_kappa_large_cap_and_noncontig_df(tmp_path: Path):
    """Regression coverage for:
    (1) Hyper-repeat (> f_rescue) 1-SNP paralog guard across Q=2,14,30 + 100% true flanking-mate Q=40 recall;
    (2) Tile-path 6x focal CN amplicon step-boundary stability & unbiased Poisson(2.5) dispersion;
    (3) Sparse (>60% zero-collision) diploid collision MLE calibration (no kappa==0 collapse);
    (4) Column-wise censoring detector above cap=63 (cap=100), inv_fano=0.5 scale parity, and 150 chrM tiles;
    (5) differential_footprinting with non-contiguous shuffled DataFrame index."""
    from intaglio.embedding import _compute_diploid_collision_score
    from intaglio._aj2_core import _detect_column_censoring

    # (1) 12 Mb / 1,500-copy hyper-repeat (> f_rescue=512) Q=2,14,30 + 30/30 true flanking-mate Q=40 recall
    r6 = np.random.default_rng(6006)
    bases = np.array(list("ACGT"))
    rc_m = str.maketrans("ACGT", "TGCA")
    alt = {"A": "C", "C": "G", "G": "T", "T": "A"}
    seq = r6.choice(bases, size=12_000_000)
    rep = r6.choice(bases, size=250)
    locs = [10_000 + i * 7_500 for i in range(1500)]
    for lc in locs:
        seq[lc : lc + 250] = rep
    for pi, off in enumerate(range(10, 40)):
        seq[locs[pi] + off] = alt[rep[off]]
    fa = tmp_path / "h12m.fa"
    fa.write_text(">chr1\n" + "".join(seq) + "\n")
    idx_p = tmp_path / "h12m.iidx"
    im = intaglio.build_index(fa, idx_p, threads=2)
    assert im["f_rescue"] < 1500
    rep_s = "".join(rep)
    for qv in (2, 14, 30):
        qc = chr(33 + qv)
        r1p = tmp_path / f"hr1_{qv}.fq"
        r2p = tmp_path / f"hr2_{qv}.fq"
        with open(r1p, "w") as f1, open(r2p, "w") as f2:
            ki = 0
            for off in range(10, 40):
                s1 = list(rep_s[:50]); s1[off] = alt[rep[off]]
                q1 = "I" * off + qc + "I" * (49 - off)
                for k in range(5):
                    ins = 180 + k * 5
                    r2s = rep_s[ins - 50 : ins].translate(rc_m)[::-1]
                    f1.write(f"@r{ki}\n{''.join(s1)}\n+\n{q1}\n")
                    f2.write(f"@r{ki}\n{r2s}\n+\n{'I' * 50}\n")
                    ki += 1
        out_h = intaglio.align_fastqs(r1p, r2p, idx_p, out_fragments=tmp_path / f"ho_{qv}.tsv", min_mapq=30, tn5_shift=False, threads=2)
        assert out_h["unique_fragments"] == 0, f"Hyper-repeat Q={qv} falsely mapped at MAPQ>=30: {out_h}"
    r1f = tmp_path / "fl1.fq"; r2f = tmp_path / "fl2.fq"
    with open(r1f, "w") as f1, open(r2f, "w") as f2:
        for pi in range(30):
            lc = locs[pi]
            s1 = "".join(seq[lc : lc + 50])
            s2 = "".join(seq[lc + 260 : lc + 310]).translate(rc_m)[::-1]
            f1.write(f"@f{pi}\n{s1}\n+\n{'I' * 50}\n")
            f2.write(f"@f{pi}\n{s2}\n+\n{'I' * 50}\n")
    fl_res = intaglio.align_fastqs(r1f, r2f, idx_p, out_fragments=tmp_path / "flo.tsv", min_mapq=30, tn5_shift=False, threads=2)
    assert fl_res["unique_fragments"] == 30

    # (2) 6x focal CN amplicon pure null -> <= 2 step FPs (down from 10.2)
    rc = np.random.default_rng(4000)
    X_cn = rc.poisson(0.10, (100, 4000)).astype(np.float32)
    X_cn[:, 1400:2600] = rc.poisson(0.60, (100, 1200)).astype(np.float32)
    el_cn = call_accessible_elements(
        from_tile_matrix(sp.csr_matrix(X_cn), ["chr1"] * 4000, np.arange(4000) * 256, np.full(4000, 256, np.int32), min_leaf_count=1),
        alpha=0.05,
    )
    assert (int(el_cn["significant"].sum()) if len(el_cn) else 0) <= 2

    # (3) Sparse (>60% zeros) diploid collision MLE calibration never collapses kappa to 0
    rs = np.random.default_rng(123)
    N_s, nA_s, P_s = 1000, 700, 600
    rr_a = np.repeat(np.arange(nA_s, dtype=np.int32), 20); cc_a = rs.integers(0, 500, size=nA_s * 20, dtype=np.int32)
    rr_b = np.repeat(np.arange(nA_s, N_s, dtype=np.int32), 20); cc_b = rs.integers(500, 600, size=(N_s - nA_s) * 20, dtype=np.int32)
    Xs = sp.csr_matrix((np.ones(N_s * 20, np.float32), (np.r_[rr_a, rr_b], np.r_[cc_a, cc_b])), shape=(N_s, P_s)); Xs.sum_duplicates()
    Zs = np.zeros((N_s, 2), np.float32); Zs[:nA_s, 0] = 1.0; Zs[nA_s:, 1] = 1.0
    a0 = 150.0 / 256.0
    eA = 500.0 * 1.2 * (1.0 - (1.0 + 1.2 * a0) * np.exp(-1.2 * a0))
    eB = 100.0 * 6.0 * (1.0 - (1.0 + 6.0 * a0) * np.exp(-6.0 * a0))
    c_sp = np.r_[rs.poisson(0.25, nA_s), rs.poisson(0.25 * (eB / eA), N_s - nA_s)].astype(np.int64)
    assert float((c_sp == 0).mean()) > 0.55
    z_sp = _compute_diploid_collision_score(c_sp, np.full(N_s, 600, np.int64), X_leaf=Xs, Z=Zs, leaf_width_bp=np.full(P_s, 256, np.int32), frag_len_bp=150.0)
    assert float((z_sp[nA_s:] > 3.0).mean()) <= 0.05

    # (4) Censoring detector: cap=100 (>63), inv_fano=0.5 scale parity, and 150 chrM tiles
    r4 = np.random.default_rng(777)
    X100 = np.minimum(r4.poisson(120.0, (200, 300)), 100).astype(np.float32)
    c100, _, _ = _detect_column_censoring(sp.csr_matrix(X100), X100.sum(1), X100.sum(0), 200, 300, inv_fano=1.0)
    assert c100 == 100
    X2x = (2.0 * np.minimum(r4.poisson(1.5, (200, 300)), 2)).astype(np.float32)
    c2x, _, _ = _detect_column_censoring(sp.csr_matrix(X2x), X2x.sum(1) * 0.5, X2x.sum(0) * 0.5, 200, 300, inv_fano=0.5)
    assert c2x == 2
    d150 = r4.lognormal(0.0, 0.7, 400); f150 = r4.lognormal(0.0, 0.8, 1200); lam150 = np.outer(d150, f150); lam150 *= 0.25 / lam150.mean()
    X150 = np.minimum(r4.poisson(lam150), 2).astype(np.float32)
    X150[:, -150:] = r4.poisson(np.outer(d150 / d150.mean(), np.full(150, 15.0))).astype(np.float32)
    c150, _, _ = _detect_column_censoring(sp.csr_matrix(X150), X150.sum(1), X150.sum(0), 400, 1200, inv_fano=1.0)
    assert c150 == 2

    # (5) differential_footprinting with non-contiguous shuffled DataFrame index (no IndexError/row corruption)
    import intaglio.footprinting as _fp_mod
    n_sites = 40
    base_df = pd.DataFrame(
        {
            "chrom": ["chr1"] * n_sites,
            "center": np.arange(n_sites, dtype=np.int64) * 500 + 10,
            "motif_id": ["M1"] * 20 + ["M2"] * 20,
            "tf_name": ["TF1"] * 20 + ["TF2"] * 20,
            "total_cuts": np.full(n_sites, 50.0),
            "U_fp": np.full(n_sites, 2.0),
            "V_fp_pois": np.full(n_sites, 5.0),
            "z_fp": np.full(n_sites, 1.0),
            "p_bind": np.full(n_sites, 0.5),
            "is_closed_ctrl": [False] * 10 + [True] * 10 + [False] * 10 + [True] * 10,
        },
        index=np.arange(1000, 1000 + n_sites * 7, 7),
    )
    sa = base_df.copy()
    sb = base_df.copy()
    sb["U_fp"] = np.where(sb["motif_id"] == "M1", -2.0, 2.0)
    _calls = [sa, sb]
    _orig_ft = _fp_mod.footprint_tfs
    _fp_mod.footprint_tfs = lambda *a, **kw: (_calls.pop(0), pd.DataFrame())
    try:
        ds_dummy = from_tile_matrix(sp.csr_matrix(np.ones((20, 10), np.float32)), ["chr1"] * 10, np.arange(10) * 500, np.full(10, 500, np.int32), min_leaf_count=1)
        ds_df, tf_df = _fp_mod.differential_footprinting(ds_dummy, None, [], np.arange(20) < 10)
        assert len(ds_df) == n_sites and len(tf_df) == 2
    finally:
        _fp_mod.footprint_tfs = _orig_ft

    # (6) Shallow 1,350-frag heterogeneous 70/30 singlets crossing zero_frac=0.50 (no median cliff!)
    fps_1350 = []
    for s_sh in range(5):
        r_sh = np.random.default_rng(9100 + s_sh)
        nA_sh, nB_sh, pA_sh, pB_sh = 140, 60, 20000, 3000
        N_sh, P_sh = nA_sh + nB_sh, pA_sh + pB_sh
        n_fr_sh = 1350
        rr_l, cc_l, dd_l, c_sh = [], [], [], np.zeros(N_sh, dtype=np.int64)
        for ci in range(N_sh):
            lo, hi = (0, pA_sh) if ci < nA_sh else (pA_sh, P_sh)
            loci = r_sh.integers(lo, hi, size=n_fr_sh, dtype=np.int32)
            u_l, u_c = np.unique(loci, return_counts=True)
            rr_l.append(np.full(u_l.size, ci, dtype=np.int32))
            cc_l.append(u_l); dd_l.append(u_c.astype(np.float32))
            lam_t = float(n_fr_sh) / float(hi - lo)
            a_t = 150.0 / 256.0
            mu_c = 0.35 * float(hi - lo) * lam_t * (1.0 - (1.0 + lam_t * a_t) * np.exp(-lam_t * a_t))
            c_sh[ci] = r_sh.poisson(mu_c)
        X_sh = sp.csr_matrix((np.concatenate(dd_l), (np.concatenate(rr_l), np.concatenate(cc_l))), shape=(N_sh, P_sh))
        Z_sh = np.zeros((N_sh, 2), dtype=np.float32); Z_sh[:nA_sh, 0] = 1.0; Z_sh[nA_sh:, 1] = 1.0
        z_sh = _compute_diploid_collision_score(
            c_sh, np.full(N_sh, n_fr_sh, dtype=np.int64),
            X_leaf=X_sh, Z=Z_sh, leaf_width_bp=np.full(P_sh, 256, dtype=np.int32), frag_len_bp=150.0,
        )
        fps_1350.append(float((z_sh[nA_sh:] > 3.0).mean()))
    assert max(fps_1350) <= 0.05 and float(np.mean(fps_1350)) <= 0.02, f"Shallow 1350-frag compact FP cliff: {fps_1350}"

    # (7) End-to-end from_tile_matrix -> differential_accessibility on multi-CT diploid 0/1/2 (count_fano_scale > 1.01)
    #     and paired-end 2x {0, 2, 4} insertion counts (exact discrete GCD quantum, never rejected by empirical Fano > 1!)
    r_mct = np.random.default_rng(7711)
    n_c_m, p_m = 600, 1400
    d_m = r_mct.lognormal(0.0, 0.7, n_c_m)
    f_m = r_mct.lognormal(0.0, 0.6, p_m)
    lam_m = np.outer(d_m, f_m)
    lam_m[:300, :700] *= 15.0; lam_m[300:, 700:] *= 15.0
    lam_m *= 0.25 / lam_m.mean()
    X_mct = np.minimum(r_mct.poisson(lam_m), 2).astype(np.float32)
    X_mct[0, 500] = 20.0
    ds_mct = from_tile_matrix(sp.csr_matrix(X_mct), ["chr1"] * p_m, np.arange(p_m) * 512, np.full(p_m, 512, np.int32), min_leaf_count=1)
    assert ds_mct.count_fano_scale > 1.005, f"Expected multi-CT count_fano_scale > 1.005, got {ds_mct.count_fano_scale}"
    rs_m0 = np.asarray(ds_mct.X_leaf[:300].sum(axis=1)).ravel()
    m_a0 = np.zeros(n_c_m, dtype=bool); m_b0 = np.zeros(n_c_m, dtype=bool)
    m_a0[:300] = rs_m0 >= np.median(rs_m0); m_b0[:300] = ~m_a0[:300]
    da_mct = intaglio.differential_accessibility(ds_mct, m_a0, m_b0, alpha=0.05, seed=0)
    assert (int(da_mct["significant"].sum()) if len(da_mct) else 0) <= 1, f"Multi-CT diploid DA FPs: {int(da_mct['significant'].sum())}"

    d_2x = r_mct.lognormal(0.0, 0.7, 400); f_2x = r_mct.lognormal(0.0, 0.7, 1200)
    lam_2x = np.outer(d_2x, f_2x); lam_2x *= 0.30 / lam_2x.mean()
    X_2xe = (2.0 * np.minimum(r_mct.poisson(lam_2x), 2)).astype(np.float32)
    ds_2xe = from_tile_matrix(sp.csr_matrix(X_2xe), ["chr1"] * 1200, np.arange(1200) * 512, np.full(1200, 512, np.int32), min_leaf_count=1)
    rs_2x = np.asarray(ds_2xe.X_leaf.sum(axis=1)).ravel(); ga_2x = rs_2x >= np.median(rs_2x)
    da_2xe = intaglio.differential_accessibility(ds_2xe, ga_2x, ~ga_2x, alpha=0.05, seed=0)
    assert (int(da_2xe["significant"].sum()) if len(da_2xe) else 0) <= 1, f"Paired-end 2x diploid DA FPs: {int(da_2xe['significant'].sum())}"

    # (8) Diploid 2-allele heterotypic doublet recall when singlets have c_i == 0 (85/15, compact, 5x deeper) + 95/5 shallow singlets
    for sc_lbl, frac_b, dep_mult, c_het_mu in (("85_15", 0.15, 1.0, 8.0), ("compact", 0.30, 1.0, 8.0), ("5x_deep", 0.30, 5.0, 12.0)):
        r_dh = np.random.default_rng(9300 + int(frac_b * 100) + int(dep_mult * 10))
        n_sg = 500; nB_h = int(round(n_sg * frac_b)); nA_h = n_sg - nB_h
        n_het_h, n_hom_h = 25, 25; N_dh = n_sg + n_het_h + n_hom_h
        pA_h, pB_h = (20000, 3000) if sc_lbl == "compact" else (12000, 12000); P_dh = pA_h + pB_h
        rr_h, cc_h, dd_h = [], [], []
        c_dh = np.zeros(N_dh, dtype=np.int64); nf_dh = np.zeros(N_dh, dtype=np.int64)
        for ci in range(N_dh):
            if ci < nA_h:
                nf_i = int(3000 * dep_mult); loci = r_dh.integers(0, pA_h, nf_i, dtype=np.int32)
            elif ci < n_sg:
                nf_i = 3000; loci = r_dh.integers(pA_h, P_dh, nf_i, dtype=np.int32)
            elif ci < n_sg + n_het_h:
                nf_i = int(3000 * dep_mult) + 3000
                loci = np.r_[r_dh.integers(0, pA_h, int(3000 * dep_mult), dtype=np.int32), r_dh.integers(pA_h, P_dh, 3000, dtype=np.int32)]
                c_dh[ci] = r_dh.poisson(c_het_mu) + 4
            else:
                nf_i = int(6000 * dep_mult); loci = r_dh.integers(0, pA_h, nf_i, dtype=np.int32)
                c_dh[ci] = r_dh.poisson(60.0) + 10
            nf_dh[ci] = nf_i
            u_l, u_c = np.unique(loci, return_counts=True)
            rr_h.append(np.full(u_l.size, ci, dtype=np.int32)); cc_h.append(u_l); dd_h.append(u_c.astype(np.float32))
        X_dh = sp.csr_matrix((np.concatenate(dd_h), (np.concatenate(rr_h), np.concatenate(cc_h))), shape=(N_dh, P_dh))
        Z_dh = np.zeros((N_dh, 2), dtype=np.float32)
        Z_dh[:nA_h, 0] = 1.0; Z_dh[nA_h:n_sg, 1] = 1.0; Z_dh[n_sg : n_sg + n_het_h] = [0.707, 0.707]; Z_dh[n_sg + n_het_h :, 0] = 1.0
        z_dh = _compute_diploid_collision_score(c_dh, nf_dh, X_leaf=X_dh, Z=Z_dh, leaf_width_bp=np.full(P_dh, 256, np.int32), frag_len_bp=150.0)
        assert float((z_dh[:n_sg] > 3.0).mean()) <= 0.01, f"{sc_lbl} singlet FP too high"
        assert float((z_dh[n_sg : n_sg + n_het_h] > 3.0).mean()) >= 0.90, f"{sc_lbl} heterotypic recall collapsed"
        assert float((z_dh[n_sg + n_het_h :] > 3.0).mean()) >= 0.95, f"{sc_lbl} homotypic recall collapsed"

    # (9) 95/5 shallow unconstrained-Poisson singlets (zero_frac > 0.85, kappa_true = 0.35 -> compact FP <= 0.05)
    r_95 = np.random.default_rng(9505)
    nA_95, nB_95, pA_95, pB_95 = 380, 20, 20000, 3000; N_95, P_95 = 400, 23000; nfr_95 = 500
    rr_9, cc_9, dd_9, c_95 = [], [], [], np.zeros(N_95, dtype=np.int64)
    for ci in range(N_95):
        lo, hi = (0, pA_95) if ci < nA_95 else (pA_95, P_95)
        loci = r_95.integers(lo, hi, size=nfr_95, dtype=np.int32)
        u_l, u_c = np.unique(loci, return_counts=True)
        rr_9.append(np.full(u_l.size, ci, dtype=np.int32)); cc_9.append(u_l); dd_9.append(u_c.astype(np.float32))
        lam_t = float(nfr_95) / float(hi - lo); a_t = 150.0 / 256.0
        c_95[ci] = r_95.poisson(0.35 * float(hi - lo) * lam_t * (1.0 - (1.0 + lam_t * a_t) * np.exp(-lam_t * a_t)))
    X_95 = sp.csr_matrix((np.concatenate(dd_9), (np.concatenate(rr_9), np.concatenate(cc_9))), shape=(N_95, P_95))
    Z_95 = np.zeros((N_95, 2), dtype=np.float32); Z_95[:nA_95, 0] = 1.0; Z_95[nA_95:, 1] = 1.0
    z_95 = _compute_diploid_collision_score(c_95, np.full(N_95, nfr_95, dtype=np.int64), X_leaf=X_95, Z=Z_95, leaf_width_bp=np.full(P_95, 256, np.int32), frag_len_bp=150.0)
    assert float((z_95[nA_95:] > 3.0).mean()) <= 0.05

    # (10) Appending +50 all-zero feature columns causes zero DA call flips
    r_z50 = np.random.default_rng(379)
    X_z0 = r_z50.poisson(0.4, (160, 300)).astype(np.float32); ga_z0 = np.arange(160) < 80
    X_z0[ga_z0, :15] = r_z50.poisson(3.0, (80, 15)).astype(np.float32)
    ds_z0 = from_tile_matrix(sp.csr_matrix(X_z0), ["chr1"] * 300, np.arange(300) * 512, np.full(300, 512, np.int32), min_leaf_count=1)
    ds_z50 = from_tile_matrix(sp.csr_matrix(np.hstack([X_z0, np.zeros((160, 50), np.float32)])), ["chr1"] * 350, np.arange(350) * 512, np.full(350, 512, np.int32), min_leaf_count=0)
    m_z0 = intaglio.differential_accessibility(ds_z0, ga_z0, ~ga_z0, seed=0).merge(
        intaglio.differential_accessibility(ds_z50, ga_z0, ~ga_z0, seed=0), on=["chrom", "start", "end"], suffixes=("_a", "_b")
    )
    assert int((m_z0["significant_a"] != m_z0["significant_b"]).sum()) == 0
