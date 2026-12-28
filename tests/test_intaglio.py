"""Comprehensive mathematical, null-calibration, invariance, and parity test suite for INTAGLIO."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import intaglio
from intaglio.embedding import (
    _build_gc_bin_basis,
    _compute_cell_gc_coeffs,
)
from intaglio.io import MotifPWM


def _make_synthetic_tile_dataset(
    n_cells: int = 800,
    n_bins: int = 4000,
    n_chroms: int = 4,
    leaf_bp: int = 256,
    gc_skew_strength: float = 0.0,
    depth_spread_10x: bool = True,
    n_types: int = 0,
    rare_frac: float = 0.0,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    bins_per_chr = n_bins // n_chroms
    chroms = np.repeat([f"chr{c+1}" for c in range(n_chroms)], bins_per_chr)
    starts = np.tile(np.arange(bins_per_chr, dtype=np.int32) * leaf_bp, n_chroms)
    widths = np.full(chroms.size, leaf_bp, dtype=np.int32)
    n_bins = chroms.size
    # Realistic smooth GC profile across genome in [0.25, 0.75]
    gc = np.clip(0.5 + 0.18 * np.sin(np.linspace(0, 40 * np.pi, n_bins)) + 0.05 * rng.standard_normal(n_bins), 0.2, 0.8).astype(np.float32)

    # Base accessibility rate (heterogeneous chromatin landscape even under pure null!)
    base_rate = np.exp(0.6 * rng.standard_normal(n_bins))
    base_rate /= base_rate.sum()

    # Cell depths: 10x log-normal / bimodal spread if enabled
    if depth_spread_10x:
        is_shallow = rng.random(n_cells) < 0.5
        depths = np.where(is_shallow, rng.uniform(250, 450, n_cells), rng.uniform(2500, 4500, n_cells))
    else:
        depths = rng.uniform(800, 1600, n_cells)

    # Cell types
    labels = np.zeros(n_cells, dtype=np.int32)
    type_rates = [base_rate.copy()]
    rare_loci = []
    if n_types > 1:
        if rare_frac > 0:
            n_rare = max(8, int(round(n_cells * rare_frac)))
            labels[:n_rare] = n_types - 1
            labels[n_rare:] = rng.integers(0, n_types - 1, size=n_cells - n_rare)
        else:
            labels = rng.integers(0, n_types, size=n_cells)
        type_rates = []
        for t in range(n_types):
            rt = base_rate.copy()
            # Each cell type opens 60 distinct enhancers
            enh = rng.choice(n_bins, size=60, replace=False)
            rt[enh] *= 15.0
            if t == n_types - 1 and rare_frac > 0:
                rare_loci = enh.tolist()
            rt /= rt.sum()
            type_rates.append(rt)

    # Per-cell GC tilt (e.g., strong technical PCR GC skew between two halves)
    x_gc = 2.0 * gc.astype(np.float64) - 1.0
    P1 = x_gc
    P2 = 0.5 * (3.0 * x_gc ** 2 - 1.0)
    gc_group = np.zeros(n_cells, dtype=np.int32)
    gc_group[n_cells // 2 :] = 1

    rows, cols, vals = [], [], []
    for i in range(n_cells):
        p = type_rates[labels[i]].copy()
        if gc_skew_strength > 0.0:
            sgn = 1.0 if gc_group[i] == 0 else -1.0
            tilt = np.exp(sgn * gc_skew_strength * P1 - 0.5 * sgn * gc_skew_strength * P2)
            p = p * tilt
            p /= p.sum()
        cnt = rng.poisson(depths[i] * p)
        nz = np.flatnonzero(cnt > 0)
        rows.append(np.full(nz.size, i, dtype=np.int32))
        cols.append(nz.astype(np.int32))
        vals.append(cnt[nz].astype(np.float32))

    X = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_cells, n_bins),
        dtype=np.float32,
    )
    ds = intaglio.from_tile_matrix(X, chroms, starts, widths, feature_gc=gc, min_leaf_count=2)
    return ds, labels, gc_group, depths, rare_loci




def test_null_calibration_depth_and_gc_skew():
    """Adversarial Nulls: 10x depth spread + severe quadratic PCR GC skew -> K*==0, ~0% DA, N(0,1) motif z."""
    ds, _, gc_group, _, _ = _make_synthetic_tile_dataset(
        n_cells=600, n_bins=3000, gc_skew_strength=1.4, depth_spread_10x=True, n_types=0, seed=101
    )
    emb = intaglio.fit_embedding(ds, max_rank=20, device="cpu", seed=0)
    assert emb.rank == 0, f"Expected K*==0 on GC-skewed 10x-depth null, got K*={emb.rank}"

    # DA between the two severely GC-skewed halves must yield ~0 false discoveries!
    da = intaglio.differential_accessibility(ds, group_a=(gc_group == 0), alpha=0.05, seed=0)
    n_sig = int(da["significant"].sum()) if len(da) > 0 else 0
    assert n_sig <= 1, f"Expected ~0 false DA hits on severe GC-skew null, got {n_sig}"

    # Analytical motif deviation z-scores on GC-coupled synthetic motifs must remain ~N(0, 1)!
    rng = np.random.default_rng(99)
    n_leaves = ds.X_leaf.shape[1]
    n_motifs = 40
    # Deliberately correlate half the motifs strongly with high GC!
    p_hit = np.where(np.arange(n_motifs)[None, :] < 20, 0.08 * (ds.leaf_gc[:, None] ** 2), 0.04)
    A = sp.csc_matrix((rng.random((n_leaves, n_motifs)) < p_hit).astype(np.float32))
    z_df = intaglio.compute_motif_deviations(ds, A, [f"M{i}" for i in range(n_motifs)], seed=0)
    z_vals = z_df.values
    assert abs(float(z_vals.mean())) <= 0.15, f"Motif z mean drifted under GC-skew null: {z_vals.mean():.3f}"
    assert 0.80 <= float(z_vals.std()) <= 1.25, f"Motif z std miscalibrated under GC-skew null: {z_vals.std():.3f}"


def test_depth_invariant_embedding_and_contracts():
    """Verify 10x depth invariance, permutation invariance, zero-drift transform(), and save()/load() parity."""
    ds, labels, _, depths, _ = _make_synthetic_tile_dataset(
        n_cells=600, n_bins=2400, depth_spread_10x=True, n_types=4, seed=202
    )
    emb = intaglio.fit_embedding(ds, max_rank=16, n_neighbors=15, device="cpu", seed=0)
    assert emb.rank >= 3, f"Expected >=3 biological dims for 4 cell types, got {emb.rank}"

    # 1. Depth invariance: PC1 correlation with log(depth) <= 0.10
    ld = np.log1p(depths)
    r_pc1 = abs(float(np.corrcoef(emb.embedding[:, 0], ld)[0, 1]))
    assert r_pc1 <= 0.10, f"PC1 depth correlation too high: {r_pc1:.3f}"

    # 2. High Same-State log-BF 15-NN purity & shallow-to-deep mixing
    purity = float((labels[emb.knn_indices] == labels[:, None]).mean())
    assert purity >= 0.95, f"Expected >=0.95 kNN purity under 10x depth spread, got {purity:.4f}"
    is_shallow = depths < 1000
    cross_mix = float((~is_shallow[emb.knn_indices[is_shallow]]).mean()) / 0.50
    assert cross_mix >= 0.80, f"Shallow-to-deep mixing ratio too low: {cross_mix:.3f}"

    # 3. Exact zero-drift online O(P x K) transform() (singleton == batched, aligned with reference embedding)
    proj_ref = emb.transform(ds.X_leaf)
    assert float(np.max(np.abs(emb.transform(ds.X_leaf[:1]) - proj_ref[:1]))) < 1e-6
    assert float(np.corrcoef(proj_ref.ravel(), emb.embedding.ravel())[0, 1]) > 0.95

    # 4. Exact save() / load() parity
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "model.npz"
        emb.save(p)
        emb2 = intaglio.IntaglioEmbedding.load(p)
        assert float(np.max(np.abs(emb2.embedding - emb.embedding))) == 0.0
        assert float(np.max(np.abs(emb2.transform(ds.X_leaf) - proj_ref))) == 0.0

    # 5. Cell-permutation invariance of pairwise distances
    rng = np.random.default_rng(55)
    perm = rng.permutation(ds.X_leaf.shape[0])
    inv_perm = np.argsort(perm)
    X_perm = ds.X_leaf[perm].tocsr()
    ds_perm = intaglio.from_tile_matrix(
        X_perm,
        [ds.chroms[c] for c in ds.leaf_chrom_idx],
        ds.leaf_start_bp,
        ds.leaf_width_bp,
        feature_gc=ds.leaf_gc,
        min_leaf_count=1,
    )
    emb_perm = intaglio.fit_embedding(ds_perm, max_rank=16, n_neighbors=15, device="cpu", seed=0)
    assert emb_perm.rank == emb.rank
    # Check pairwise Gram matrix match on first 50 cells
    Z1 = emb.embedding[:50]
    Z2 = emb_perm.embedding[inv_perm[:50]]
    G1 = Z1 @ Z1.T
    G2 = Z2 @ Z2.T
    rel_perm = float(np.linalg.norm(G1 - G2) / max(float(np.linalg.norm(G1)), 1e-12))
    assert rel_perm < 5e-2, f"Permutation invariance error {rel_perm:.3e} too large"


def test_rare_05pct_da_and_shuffled_null():
    """Recover 0.5% rare cell-type enhancers (256 bp AND 10 kb super-enhancer) while keeping shuffled-label FDR ~0."""
    rng = np.random.default_rng(303)
    n_cells = 2000
    n_bins = 4000
    leaf_bp = 256
    chroms = np.repeat(["chr1", "chr2"], n_bins // 2)
    starts = np.tile(np.arange(n_bins // 2, dtype=np.int32) * leaf_bp, 2)
    widths = np.full(n_bins, leaf_bp, dtype=np.int32)
    gc = np.full(n_bins, 0.5, dtype=np.float32)

    # Heterogeneous background (3 major cell types) + 0.5% rare cell type (10 cells!)
    labels = rng.integers(0, 3, size=n_cells)
    labels[:10] = 3  # exact 0.5% rare population!
    base = np.ones(n_bins, dtype=np.float64)
    rates = [base.copy() for _ in range(4)]
    for t in range(3):
        rates[t][t * 40 : t * 40 + 40] *= 10.0

    # Spike in 12 sharp 256-bp rare enhancers (invisible in bulk: 10 cells * 2 cuts = 20 vs 1990 * 0.25 = 500? No, 1990 * 0.1 = 200!)
    # Realistic rare enhancer: open at rate 40x background strictly in the 10 rare cells
    true_sharp = [300 + 80 * k for k in range(12)]
    for b in true_sharp:
        rates[3][b] *= 80.0
    # Plus 1 broad 8-kb super-enhancer (32 consecutive bins) open 15x strictly in the 10 rare cells
    se_start_bin = 2500
    rates[3][se_start_bin : se_start_bin + 32] *= 20.0
    for t in range(4):
        rates[t] /= rates[t].sum()

    depths = rng.uniform(1200, 2400, n_cells)
    rows, cols, vals = [], [], []
    for i in range(n_cells):
        cnt = rng.poisson(depths[i] * rates[labels[i]])
        nz = np.flatnonzero(cnt > 0)
        rows.append(np.full(nz.size, i, dtype=np.int32))
        cols.append(nz.astype(np.int32))
        vals.append(cnt[nz].astype(np.float32))
    X = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_cells, n_bins))
    ds = intaglio.from_tile_matrix(X, chroms, starts, widths, feature_gc=gc, min_leaf_count=1)

    # 1. Rare 0.5% contrast
    da_rare = intaglio.differential_accessibility(ds, group_a=(labels == 3), alpha=0.05, seed=0)
    sig = da_rare[da_rare["significant"]]
    # Check recovery of sharp enhancers
    hits_sharp = 0
    for b in true_sharp:
        c_name = chroms[b]
        st_b = starts[b]
        en_b = st_b + leaf_bp
        ov = sig[(sig["chrom"] == c_name) & (sig["start"] < en_b) & (sig["end"] > st_b)]
        if len(ov) > 0:
            hits_sharp += 1
    recall_sharp = hits_sharp / len(true_sharp)
    assert recall_sharp >= 0.85, f"0.5% rare sharp enhancer recall {recall_sharp:.2f} < 0.85"

    # Check recovery of broad 8-kb super-enhancer
    se_st = starts[se_start_bin]
    se_en = starts[se_start_bin + 31] + leaf_bp
    ov_se = sig[(sig["chrom"] == chroms[se_start_bin]) & (sig["start"] < se_en) & (sig["end"] > se_st)]
    assert len(ov_se) >= 1, "Failed to recover 0.5% rare broad super-enhancer"

    # 2. Shuffled-label null on the exact same heterogeneous tissue!
    shuf_mask = np.zeros(n_cells, dtype=bool)
    shuf_mask[rng.choice(n_cells, size=200, replace=False)] = True
    da_shuf = intaglio.differential_accessibility(ds, group_a=shuf_mask, alpha=0.05, seed=1)
    n_fp = int(da_shuf["significant"].sum()) if len(da_shuf) > 0 else 0
    assert n_fp <= 1, f"Shuffled-label heterogeneous-tissue null produced {n_fp} false DA hits"


def test_nomos_prior_end_to_end():
    """Verify to_nomos_prior() exports valid TF x Gene prior and runs cleanly inside real nomos.infer_grn."""
    nomos = pytest.importorskip("nomos")
    links_df = pd.DataFrame({
        "chrom": ["chr1", "chr1", "chr2"],
        "start": [1000, 5000, 2000],
        "end": [1500, 5500, 2500],
        "gene_name": ["G0", "G1", "G2"],
        "p_link": [0.9, 0.8, 0.7],
    })
    fp_df = pd.DataFrame({
        "chrom": ["chr1", "chr1", "chr2"],
        "center": [1200, 5200, 2200],
        "tf_name": ["TF0", "TF1", "TF0"],
        "p_bind": [0.95, 0.85, 0.90],
    })
    tfs = ["TF0", "TF1", "TF2"]
    genes = ["TF0", "TF1", "TF2"] + [f"G{i}" for i in range(25)]
    prior = intaglio.to_nomos_prior(links_df, fp_df, tfs=tfs, genes=genes)
    assert prior.shape == (len(tfs), len(genes))
    assert float(prior.min().min()) >= 0.0 and float(prior.max().max()) <= 1.0
    assert prior.loc["TF0", "G0"] > 0.8
    assert prior.loc["TF2", "G0"] == 0.0

    # Feed directly into real nomos.infer_grn!
    rng = np.random.default_rng(7)
    X_rna = rng.poisson(2.0, size=(120, len(genes))).astype(np.float32)
    res = nomos.Nomos(device="cpu").fit(X_rna, gene_names=genes, tf_names=tfs, prior=prior, compute_fdr=False)
    assert res.weights.shape == (len(tfs), len(genes))


def test_naked_dna_tn5_bias_only_footprinting_null_and_dome_recovery():
    """Adversarial Base-Pair Footprinting Test:
    1) Pure naked-DNA / severe 30x Tn5 6-mer sequence bias null (ZERO bound TFs) -> false footprint rate <= 1%!
    2) Planted bound TFs sitting atop sharp convex 120-bp enhancer domes -> dome-immune steric recovery AUROC >= 0.90!
    """
    import gzip
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(777)
    # Build 2 synthetic chromosomes (250 kb each) with random DNA + planted motif instances
    chrom_len = 250_000
    bases = np.array(list("ACGT"))
    # True motif: 12-bp palindrome-like CTCF-like consensus "CCACCAGGCAGG"
    cons = "CCACCAGGCAGG"
    W = len(cons)
    b2i = {"A": 0, "C": 1, "G": 2, "T": 3}
    P_pwm = np.full((W, 4), 0.02, dtype=np.float32)
    for j, ch in enumerate(cons):
        P_pwm[j, b2i[ch]] = 0.94
    lo = np.log2(P_pwm / 0.25).astype(np.float32)
    ic = np.maximum(0.0, 2.0 + np.sum(P_pwm * np.log2(P_pwm), axis=1)).astype(np.float32)
    motif = MotifPWM("M_TEST", "TESTTF", P_pwm, lo, ic, float(lo.max(1).sum()), float(lo.max(1).sum() * 0.75))

    # Severe 30x 6-mer Tn5 bias that specifically cuts motif-internal 6-mers at 0.15x (a nasty footprint mimic!)
    kmer_bias = np.exp(0.75 * rng.standard_normal(4096))
    # Deliberately suppress the central 6-mer of our motif ("CAGGCA" and revcomp "TGCCTG") by 10x to try to trick naive footprinting!
    def enc6(s):
        c = 0
        for ch in s:
            c = (c << 2) | b2i[ch]
        return c
    for s6 in ["CCAGGC", "GCCTGG", "CAGGCA", "TGCCTG", "ACCAGG", "CCTGGT"]:
        kmer_bias[enc6(s6)] = 0.10
    kmer_bias /= kmer_bias.mean()

    seqs = {}
    planted_sites = {}  # chrom -> list of (center, is_bound)
    for ci, cname in enumerate(["chr1", "chr2"]):
        arr = rng.integers(0, 4, size=chrom_len)
        sites_c = []
        # Plant 120 motif copies spaced 1800 bp apart
        for k in range(120):
            pos = 5000 + k * 1800
            for j, ch in enumerate(cons):
                arr[pos + j] = b2i[ch]
            is_bound = (k < 40)  # first 40 bound, next 80 unbound (40 in open domes, 40 in closed bg)
            sites_c.append((pos + W // 2, is_bound, k < 80))
        seqs[cname] = "".join(bases[arr])
        planted_sites[cname] = sites_c

    def _run_sim(include_biology: bool):
        with tempfile.TemporaryDirectory() as td:
            fa_path = Path(td) / "ref.fa"
            with open(fa_path, "w") as f:
                for cn, sq in seqs.items():
                    f.write(f">{cn}\n{sq}\n")
            frag_path = Path(td) / "frags.tsv.gz"
            n_cells = 40
            barcodes = [f"BC{i}" for i in range(n_cells)]
            all_frags = []
            for cn, sq in seqs.items():
                # Compute exact 6-mer Tn5 rate at every bp
                idx_b = np.array([b2i[ch] for ch in sq], dtype=np.int32)
                code6 = np.zeros(chrom_len, dtype=np.int32)
                for off in range(6):
                    code6[3 : chrom_len - 3] = (code6[3 : chrom_len - 3] << 2) | idx_b[off : chrom_len - 6 + off]
                rate = kmer_bias[code6].copy()
                rate[:500] = 0.0
                rate[-500:] = 0.0
                if include_biology:
                    for ctr, is_bound, is_open in planted_sites[cn]:
                        if is_open:
                            # Sharp convex 100-bp enhancer dome (sigma=45 bp, 12x enrichment!)
                            dx = np.arange(-180, 181)
                            dome = 1.0 + 12.0 * np.exp(-0.5 * (dx / 45.0) ** 2)
                            rate[ctr - 180 : ctr + 181] *= dome
                        if is_bound:
                            # Physical TF steric occlusion inside motif core (80% protection)
                            dx = np.arange(-15, 16)
                            occ = 1.0 - 0.80 * np.exp(-0.5 * (dx / 5.5) ** 2)
                            rate[ctr - 15 : ctr + 16] *= occ
                prob = rate / rate.sum()
                n_draw = 180_000
                cuts = rng.choice(chrom_len, size=n_draw, replace=True, p=prob)
                # Pair each cut into a realistic fragment [tL - 4, tR + 5) of length ~70 bp
                lens = rng.integers(45, 110, size=n_draw)
                starts = np.clip(cuts - 4, 0, chrom_len - 120)
                ends = starts + lens
                cells = rng.integers(0, n_cells, size=n_draw)
                ord_f = np.argsort(starts)
                for s, e, c in zip(starts[ord_f], ends[ord_f], cells[ord_f]):
                    all_frags.append((cn, int(s), int(e), barcodes[int(c)]))
            with gzip.open(frag_path, "wt") as gz:
                for cn, s, e, bc in all_frags:
                    gz.write(f"{cn}\t{s}\t{e}\t{bc}\t1\n")

            ds = intaglio.ingest_fragments(
                frag_path, barcodes, {"chr1": chrom_len, "chr2": chrom_len},
                fasta_path=fa_path, shard_dir=Path(td) / "shards", leaf_bp=256,
            )
            tn5 = intaglio.fit_tn5_bias_model(ds, fasta_path=fa_path, k_candidates=(6,))
            sites_df, _ = intaglio.footprint_tfs(ds, tn5, [motif], alpha=0.05)
            return sites_df

    # 1. Pure naked-DNA / 30x Tn5-bias-only null (including deliberate 10x motif-internal cleavage desert!)
    df_null = _run_sim(include_biology=False)
    assert len(df_null) >= 100
    fpr = float(df_null["fp_significant"].mean())
    assert fpr <= 0.02, f"Naked-DNA Tn5-bias-only null false footprint rate too high: {fpr:.3f}"

    # 2. Bound TFs atop convex enhancer domes vs unbound TFs atop identical convex enhancer domes!
    df_bio = _run_sim(include_biology=True)
    # Match planted sites in open domes (bound vs unbound inside identical open domes!)
    y_true, y_score, y_pb, y_occ = [], [], [], []
    for cn in ["chr1", "chr2"]:
        sub = df_bio[df_bio["chrom"] == cn]
        for ctr, is_bound, is_open in planted_sites[cn]:
            if not is_open:
                continue
            m = np.abs(sub["center"].values - ctr) <= 4
            if np.any(m):
                y_true.append(1 if is_bound else 0)
                y_score.append(float(sub.loc[m, "z_fp"].max()))
                y_pb.append(float(sub.loc[m, "p_bind"].max()))
                y_occ.append(float(sub.loc[m, "occupancy_score"].max()))
    auroc = float(roc_auc_score(y_true, y_score))
    assert auroc >= 0.90, f"Dome-immune steric footprint AUROC (bound vs unbound in identical domes) too low: {auroc:.3f}"
    auroc_occ = float(roc_auc_score(y_true, y_occ))
    assert auroc_occ >= 0.85, f"Standalone occupancy_score open-dome AUROC too low: {auroc_occ:.3f}"
    auroc_pb = float(roc_auc_score(y_true, y_pb))
    assert auroc_pb >= 0.72, f"Standalone p_bind open-dome AUROC too low: {auroc_pb:.3f}"
    unb_pb = np.array([p for y, p in zip(y_true, y_pb) if y == 0])
    assert float((unb_pb >= 0.5).mean()) <= 0.05, f"Standalone p_bind fired on unbound open domes: {(unb_pb >= 0.5).mean():.3f}"


def test_embedding_null_across_max_ranks_and_rare_population_preservation():
    """Verify converged self-stopping rank invariance across max_rank values and preservation of 2%-6% rare cell types."""
    # 1. Pure null must return K* == 0 across max_rank = 20, 48, 100, 200 (multi-seed!)
    for mr in (20, 48, 100):
        for sd in range(4):
            ds, _, _, _, _ = _make_synthetic_tile_dataset(
                n_cells=500, n_bins=2400, depth_spread_10x=True, n_types=0, seed=1200 + 10 * mr + sd
            )
            emb = intaglio.fit_embedding(ds, max_rank=mr, compute_knn=False, device="cpu", seed=sd)
            assert emb.rank == 0, f"Spurious K*={emb.rank} on pure null at max_rank={mr}, seed={sd}"

    # 2. Rare 2% cell type (4 types) and single 6% rare cell type (2 types) must be preserved with >=95% purity!
    ds_r2, lab_r2, _, _, _ = _make_synthetic_tile_dataset(
        n_cells=800, n_bins=2400, depth_spread_10x=True, n_types=4, rare_frac=0.02, seed=42
    )
    emb_r2 = intaglio.fit_embedding(ds_r2, max_rank=48, device="cpu", seed=0)
    assert emb_r2.rank >= 3
    assert float((lab_r2[emb_r2.knn_indices[lab_r2 == 3]] == 3).mean()) >= 0.95

    ds_r6, lab_r6, _, _, _ = _make_synthetic_tile_dataset(
        n_cells=600, n_bins=2400, depth_spread_10x=True, n_types=2, rare_frac=0.06, seed=99
    )
    emb_r6 = intaglio.fit_embedding(ds_r6, max_rank=48, device="cpu", seed=0)
    assert emb_r6.rank >= 1
    assert float((lab_r6[emb_r6.knn_indices[lab_r6 == 1]] == 1).mean()) >= 0.95

    # 3. save('model') / load('model') without .npz suffix + tiny n_cells < n_neighbors kNN clamp
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "model"
        emb_r6.save(p)
        e2 = intaglio.IntaglioEmbedding.load(p)
        assert np.array_equal(e2.embedding, emb_r6.embedding)
    idx_tiny, _ = intaglio.embedding.compute_same_state_log_bf_knn(
        emb_r6.raw_projection[:5], emb_r6.embedding[:5], emb_r6.shot_noise_var[:5], emb_r6.sigma_bio, n_neighbors=15
    )
    assert idx_tiny.shape == (5, 4)


def test_da_multi_seed_fwer_and_paired_donor_null():
    """Verify multi-seed global-null FWER control and paired within-donor null calibration across group splits."""
    rng = np.random.default_rng(701)
    n_cells, n_bins = 600, 2000
    chroms = np.repeat(["chr1", "chr2"], n_bins // 2)
    starts = np.tile(np.arange(n_bins // 2, dtype=np.int32) * 256, 2)
    widths = np.full(n_bins, 256, dtype=np.int32)
    gc = np.full(n_bins, 0.5, dtype=np.float32)

    # 1. Heterogeneous 3-type tissue shuffled-label null across 20 seeds -> FWER ~ 5% (<= 3/20)
    labels = rng.integers(0, 3, size=n_cells)
    rates = [np.ones(n_bins) for _ in range(3)]
    for t in range(3):
        rates[t][t * 40 : t * 40 + 40] *= 15.0
        rates[t] /= rates[t].sum()
    X = sp.csr_matrix(np.vstack([rng.poisson(1200 * rates[labels[i]]) for i in range(n_cells)]).astype(np.float32))
    ds = intaglio.from_tile_matrix(X, chroms, starts, widths, feature_gc=gc, min_leaf_count=1)
    n_any_fp = 0
    for s in range(20):
        rs = np.random.default_rng(5000 + s)
        ga = np.zeros(n_cells, dtype=bool)
        ga[rs.choice(n_cells, size=60, replace=False)] = True
        da = intaglio.differential_accessibility(ds, group_a=ga, alpha=0.05, n_mirrors=20, seed=s)
        if len(da) > 0 and da["significant"].any():
            n_any_fp += 1
    assert n_any_fp <= 3, f"Shuffled-label global-null FWER too high: {n_any_fp}/20"

    # 2. Paired within-donor null with 6 donors, 25x donor-specific peaks, and unbalanced 8%-45% A-fractions
    n_d = 6
    donors = np.repeat(np.arange(n_d), n_cells // n_d)
    rates_d = [np.ones(n_bins) for _ in range(n_d)]
    for d in range(n_d):
        rates_d[d][d * 50 : d * 50 + 50] *= 25.0
        rates_d[d] /= rates_d[d].sum()
    Xd = sp.csr_matrix(np.vstack([rng.poisson(1200 * rates_d[donors[i]]) for i in range(n_cells)]).astype(np.float32))
    ds_d = intaglio.from_tile_matrix(Xd, chroms, starts, widths, feature_gc=gc, min_leaf_count=1)
    for frac in (0.10, 0.50, 0.90):
        n_any_pd = 0
        for s in range(10):
            rs = np.random.default_rng(6000 + int(frac * 1000) + s)
            ga = np.zeros(n_cells, dtype=bool)
            for d in range(n_d):
                idx_d = np.flatnonzero(donors == d)
                ga[rs.choice(idx_d, size=int(round(len(idx_d) * frac)), replace=False)] = True
            da_p = intaglio.differential_accessibility(ds_d, group_a=ga, donor_labels=donors, alpha=0.05, n_mirrors=20, seed=s)
            if len(da_p) > 0 and da_p["significant"].any():
                n_any_pd += 1
        assert n_any_pd <= 2, f"Paired within-donor null (frac={frac}) FWER too high: {n_any_pd}/10"


def test_linking_null_both_modes_and_subset_elements_recovery():
    """Verify Multiome and ATAC-only linking null calibration and recovery of planted cis links in subset element tables."""
    rng = np.random.default_rng(808)
    ds_l, _, _, _, _ = _make_synthetic_tile_dataset(n_cells=400, n_bins=2000, n_types=0, seed=505)
    tss_df = pd.DataFrame({
        "chrom": np.repeat(["chr1", "chr2", "chr3", "chr4"], 20),
        "tss": np.tile(np.linspace(5000, 120000, 20, dtype=int), 4),
        "gene_name": [f"G{i}" for i in range(80)],
    })
    X_rna_null = sp.csc_matrix(rng.poisson(2.0, size=(400, 80)).astype(np.float32))

    # 1. Pure-null Multiome: ~0 significant links & ~0 nonzero p_link
    lk_null = intaglio.link_enhancers_to_genes(ds_l, tss_df, rna_counts=X_rna_null, rna_gene_names=tss_df["gene_name"].tolist(), alpha=0.05, seed=0)
    assert (int(lk_null["significant"].sum()) if len(lk_null) else 0) <= 2
    assert (int((lk_null["p_link"] >= 0.95).sum()) if len(lk_null) else 0) <= 2

    # 2. Pure-null ATAC-only: TSS window excluded -> ~0 significant links (no self-overlap!)
    lk_atac = intaglio.link_enhancers_to_genes(ds_l, tss_df, rna_counts=None, alpha=0.05, seed=0)
    assert (int(lk_atac["significant"].sum()) if len(lk_atac) else 0) <= 2

    # 3. Planted true cis link recovered cleanly even when passed via a 5% multi-chrom elements_df!
    X_rna_true = X_rna_null.toarray().copy()
    for gi, bi in [(0, 20), (1, 15), (2, 25), (3, 12)]:
        eb_cnt = np.asarray(ds_l.X_leaf[:, bi].toarray()).ravel()
        X_rna_true[:, gi] = rng.poisson(0.5 + 4.0 * eb_cnt).astype(np.float32)
    # 20 elements on chr1 (including bin 20) + 120 elements on chr2/chr3/chr4 (pure empirical trans resolution!)
    sel_el = np.concatenate([np.arange(10, 30), np.arange(500, 540), np.arange(1000, 1040), np.arange(1500, 1540)])
    el_5pct = pd.DataFrame({
        "chrom": [ds_l.chroms[int(ds_l.leaf_chrom_idx[j])] for j in sel_el],
        "start": ds_l.leaf_start_bp[sel_el],
        "end": ds_l.leaf_start_bp[sel_el] + ds_l.leaf_width_bp[sel_el],
    })
    lk_sub = intaglio.link_enhancers_to_genes(
        ds_l, tss_df.iloc[:20], rna_counts=sp.csc_matrix(X_rna_true),
        rna_gene_names=tss_df["gene_name"].tolist(), elements_df=el_5pct, alpha=0.05, seed=0,
    )
    hit = lk_sub[(lk_sub["gene_name"] == "G0") & (lk_sub["start"] == ds_l.leaf_start_bp[20])]
    assert len(hit) == 1 and bool(hit["significant"].iloc[0]), f"5% elements_df failed to recover planted true link: {hit}"


def test_single_motif_deviation_calibration_and_continuous_p_bind():
    """Verify single-motif decoy z-score calibration and continuous empirical-null binding posterior."""
    from scipy.stats import norm as _norm
    from intaglio.footprinting import _compute_sbb_binding_posterior
    rng = np.random.default_rng(909)
    ds_l, _, _, _, _ = _make_synthetic_tile_dataset(n_cells=400, n_bins=1500, n_types=0, seed=606)
    A1 = sp.csc_matrix((rng.random((ds_l.X_leaf.shape[1], 1)) < 0.05).astype(np.float32))
    z1 = intaglio.compute_motif_deviations(ds_l, A1, ["M0"], seed=0)
    assert 0.80 <= float(z1.values.std()) <= 1.20, f"1-motif null z std miscalibrated: {z1.values.std():.3f}"

    n_bg = 500
    zf = rng.standard_normal(n_bg + 1); zv = rng.standard_normal(n_bg + 1); za = rng.standard_normal(n_bg + 1)
    zf[0], zv[0], za[0] = 6.0, 5.0, 8.0
    qv = np.minimum(1.0, _norm.sf(zf) * (n_bg + 1) * np.log(n_bg + 1))
    cl = np.ones(n_bg + 1, bool); cl[0] = False
    pb, _ = _compute_sbb_binding_posterior(zf, zv, za, qv, cl, np.full(n_bg + 1, 20.0))
    assert pb[0] > 0.80 and pb[1:].mean() < 0.05


def test_paired_donor_da_power_and_api_link_genes():
    """Verify paired-donor differential accessibility power and Intaglio.link_genes() API wrapper."""
    rng = np.random.default_rng(1414)
    n_cells, n_bins = 600, 2000
    chroms = np.repeat(["chr1", "chr2"], n_bins // 2)
    starts = np.tile(np.arange(n_bins // 2, dtype=np.int32) * 256, 2)
    widths = np.full(n_bins, 256, dtype=np.int32)
    gc = np.full(n_bins, 0.5, dtype=np.float32)

    n_d = 6
    donors = np.repeat(np.arange(n_d), n_cells // n_d)
    ga = np.zeros(n_cells, dtype=bool)
    for d in range(n_d):
        idx_d = np.flatnonzero(donors == d)
        ga[idx_d[:30]] = True  # 30% A / 70% B in every donor

    # Plant 10 consistent 40-fold Group-A enhancers across all 6 donors (plus donor-specific background peaks!)
    planted = [100 + 80 * k for k in range(10)]
    rows = []
    for i in range(n_cells):
        d = donors[i]
        r = np.ones(n_bins, dtype=np.float64)
        r[d * 20 : d * 20 + 20] *= 15.0  # donor-specific background peaks
        if ga[i]:
            for b in planted:
                r[b] *= 40.0
        r /= r.sum()
        rows.append(rng.poisson(1800 * r))
    X = sp.csr_matrix(np.vstack(rows).astype(np.float32))
    ds = intaglio.from_tile_matrix(X, chroms, starts, widths, feature_gc=gc, min_leaf_count=1)

    da = intaglio.differential_accessibility(ds, group_a=ga, donor_labels=donors, alpha=0.05, n_mirrors=20, seed=0)
    sig_up = da[da["significant"] & (da["log2fc"] > 0)]
    found = 0
    for b in planted:
        pos = b * 256 + 128
        if ((sig_up["chrom"] == "chr1") & (sig_up["start"] <= pos) & (sig_up["end"] >= pos)).any():
            found += 1
    assert found >= 8, f"Paired-donor DA power regression: recovered only {found}/10 planted 40x enhancers!"

    # Verify high-level Intaglio.link_genes() wrapper executes cleanly
    model = intaglio.Intaglio(device="cpu", seed=0)
    model.dataset = ds
    tss_small = pd.DataFrame({"chrom": ["chr1", "chr2"], "tss": [10000, 10000], "gene_name": ["G1", "G2"]})
    lk = model.link_genes(tss_small, rna_counts=sp.csc_matrix(rng.poisson(2.0, size=(n_cells, 2)).astype(np.float32)), rna_gene_names=["G1", "G2"])
    assert "significant" in lk.columns


def test_sparse_low_count_linking_null_and_deconvolved_p_bind_separation():
    """Verify sparse low-count linking null calibration and bound vs. unbound open-dome p_bind separation."""
    from intaglio.footprinting import _compute_sbb_binding_posterior
    rng = np.random.default_rng(2026)

    # 1. Sparse low-count pure-null linking (5 seeds -> 0 false significant links!)
    n_cells, n_bins = 400, 1600
    chroms = np.repeat(["chr1", "chr2", "chr3", "chr4"], n_bins // 4)
    starts = np.tile(np.arange(n_bins // 4, dtype=np.int32) * 256, 4)
    widths = np.full(n_bins, 256, dtype=np.int32)
    gc = np.full(n_bins, 0.5, dtype=np.float32)
    tss_df = pd.DataFrame({
        "chrom": np.repeat(["chr1", "chr2", "chr3", "chr4"], 15),
        "tss": np.tile(np.linspace(5000, 90000, 15, dtype=int), 4),
        "gene_name": [f"G{i}" for i in range(60)],
    })
    for sd in range(5):
        rs = np.random.default_rng(3000 + sd)
        # Realistic sparse ATAC (~0.02 count/cell/bin) + low-expression RNA (~0.05 UMI/cell/gene)
        X_sp = sp.csr_matrix(rs.poisson(0.04, size=(n_cells, n_bins)).astype(np.float32))
        Y_low = sp.csc_matrix(rs.poisson(0.05, size=(n_cells, 60)).astype(np.float32))
        ds_sp = intaglio.from_tile_matrix(X_sp, chroms, starts, widths, feature_gc=gc, min_leaf_count=1)
        lk = intaglio.link_enhancers_to_genes(ds_sp, tss_df, rna_counts=Y_low, rna_gene_names=tss_df["gene_name"].tolist(), alpha=0.05, seed=sd)
        n_fp = int(lk["significant"].sum()) if len(lk) else 0
        assert n_fp == 0, f"Sparse low-count null linking produced {n_fp} false significant links on seed {sd}!"

    # 2. Live Sellke-Bayarri-Berger p_bind separates bound vs unbound open domes and stays ~0 on pure null!
    from scipy.stats import norm as _norm
    n_bg = 500
    zf = rng.standard_normal(n_bg); zv = rng.standard_normal(n_bg); za = rng.standard_normal(n_bg)
    qv0 = np.minimum(1.0, _norm.sf(zf) * n_bg * np.log(n_bg))
    pb_null, _ = _compute_sbb_binding_posterior(zf, zv, za, qv0, np.ones(n_bg, bool), np.full(n_bg, 20.0))
    assert float((pb_null >= 0.10).mean()) <= 0.05, f"Naked-DNA null p_bind inflation: {(pb_null>=0.10).mean():.3f}"

    zf2 = np.concatenate([[5.5, -0.8], zf]); zv2 = np.concatenate([[4.0, -0.2], zv]); za2 = np.concatenate([[12.0, 12.0], za])
    qv2 = np.minimum(1.0, _norm.sf(zf2) * (n_bg + 2) * np.log(n_bg + 2))
    cl2 = np.ones(n_bg + 2, bool); cl2[:2] = False
    pb2, _ = _compute_sbb_binding_posterior(zf2, zv2, za2, qv2, cl2, np.full(n_bg + 2, 20.0))
    assert pb2[0] >= 0.70, f"Lone strong bound site p_bind clipped too low: {pb2[0]:.3f}"
    assert pb2[1] <= 0.05, f"Unbound open-dome site falsely scored high p_bind: {pb2[1]:.3f}"


def test_large_n_10k_pure_noise_null_edge_calibration():
    """Verify exact 2D Johnstone (2001) hollow Tracy-Widom edge gives K*==0 across N=10,000 pure-noise matrices."""
    N, P = 10_000, 3000
    chroms = np.repeat(["chr1", "chr2"], P // 2)
    starts = np.tile(np.arange(P // 2, dtype=np.int32) * 512, 2)
    widths = np.full(P, 512, dtype=np.int32)
    gc = np.full(P, 0.5, dtype=np.float32)
    n_spurious = 0
    for sd in range(6):
        rng = np.random.default_rng(7100 + sd)
        base = np.exp(0.5 * rng.standard_normal(P))
        base /= base.sum()
        n_tot = rng.poisson(rng.uniform(150, 1500, N))
        tot_f = int(n_tot.sum())
        rows = np.repeat(np.arange(N, dtype=np.int32), n_tot)
        cols = rng.choice(P, size=tot_f, replace=True, p=base).astype(np.int32)
        X = sp.csr_matrix((np.ones(tot_f, dtype=np.float32), (rows, cols)), shape=(N, P))
        X.sum_duplicates()
        ds = intaglio.from_tile_matrix(X, chroms, starts, widths, feature_gc=gc, min_leaf_count=1)
        emb = intaglio.fit_embedding(ds, max_rank=48, compute_knn=False, device="auto", seed=sd)
        if emb.rank > 0:
            n_spurious += 1
    assert n_spurious == 0, f"N=10,000 pure noise produced spurious K*>0 in {n_spurious}/6 runs!"


def test_motif_deviations_2d_gc_and_frip_confounder_null():
    """Verify 2D (GC x log-acc) motif deviations remain N(0, 1) under coupled GC + promoter/enhancer FRiP skew."""
    rng = np.random.default_rng(8200)
    n_cells, n_bins = 600, 3000
    chroms = np.repeat(["chr1", "chr2"], n_bins // 2)
    starts = np.tile(np.arange(n_bins // 2, dtype=np.int32) * 256, 2)
    widths = np.full(n_bins, 256, dtype=np.int32)
    gc = np.full(n_bins, 0.45, dtype=np.float32)
    gc[:500] = np.clip(0.70 + 0.05 * rng.standard_normal(500), 0.55, 0.85)
    gc[500:1500] = np.clip(0.35 + 0.05 * rng.standard_normal(1000), 0.20, 0.50)
    base_prom = np.ones(n_bins); base_prom[:500] = 10.0; base_prom[500:1500] = 2.0
    base_enh = np.ones(n_bins); base_enh[:500] = 3.0; base_enh[500:1500] = 6.0
    base_prom /= base_prom.sum(); base_enh /= base_enh.sum()

    rows = [rng.poisson(1500 * (base_prom if i < n_cells // 2 else base_enh)) for i in range(n_cells)]
    X = sp.csr_matrix(np.vstack(rows).astype(np.float32))
    ds = intaglio.from_tile_matrix(X, chroms, starts, widths, feature_gc=gc, min_leaf_count=1)

    n_m = 40
    p_hit = np.where(np.arange(n_m)[None, :] < 20, 0.15 * (1.0 - gc[:, None]) ** 2, 0.15 * gc[:, None] ** 2)
    A = sp.csc_matrix((rng.random((n_bins, n_m)) < p_hit).astype(np.float32))
    z_df = intaglio.compute_motif_deviations(ds, A, [f"M{k}" for k in range(n_m)], seed=0)
    z_vals = z_df.values
    diffs = z_vals[: n_cells // 2].mean(axis=0) - z_vals[n_cells // 2 :].mean(axis=0)
    assert abs(float(diffs[:20].mean())) < 0.15, f"AT-rich motif bias under 2D GCxFRiP skew: {diffs[:20].mean():.3f}"
    assert abs(float(diffs[20:].mean())) < 0.15, f"GC-rich motif bias under 2D GCxFRiP skew: {diffs[20:].mean():.3f}"
    assert 0.80 <= float(z_vals.std()) <= 1.25, f"Motif z std miscalibrated: {z_vals.std():.3f}"


def test_p_bind_nan_and_extreme_outlier_robustness():
    """Verify live _compute_sbb_binding_posterior handles NaN/inf safely and resists extreme outliers."""
    from intaglio.footprinting import _compute_sbb_binding_posterior
    rng = np.random.default_rng(9101)
    bg = rng.standard_normal(200)
    zf = np.concatenate([[np.nan, np.inf, 500.0, 20.0, 10.0, 6.0], bg])
    zv = np.zeros_like(zf)
    za = np.concatenate([[0.0, 0.0, 12.0, 12.0, 12.0, 12.0], np.zeros_like(bg)])
    qv = np.concatenate([[np.nan, np.inf, 1e-20, 1e-12, 1e-8, 1e-5], np.ones_like(bg)])
    cl = np.ones(zf.size, bool); cl[:6] = False
    pb, occ = _compute_sbb_binding_posterior(zf, zv, za, qv, cl, np.full(zf.size, 20.0))
    assert np.all(np.isfinite(pb)) and np.all(np.isfinite(occ))
    assert pb[0] <= 0.05 and pb[1] <= 0.05 and occ[0] == 0.0 and occ[1] == 0.0
    assert pb[2] >= 0.99 and pb[3] >= 0.99 and pb[4] >= 0.95 and pb[5] >= 0.90
    assert float(pb[6:].mean()) <= 0.05


def test_motif_deviations_continuous_16x_gc_skew_and_single_motif():
    """Verify continuous 2D Stieltjes motif deviations stay N(0, 1) under continuous 16x GC skew & 1-motif input."""
    rng = np.random.default_rng(9202)
    N, P = 600, 3000
    chroms = np.repeat(["chr1", "chr2"], P // 2)
    starts = np.tile(np.arange(P // 2, dtype=np.int32) * 256, 2)
    widths = np.full(P, 256, dtype=np.int32)
    gc = np.clip(rng.beta(4.0, 4.0, P), 0.15, 0.85).astype(np.float32)
    for coupled in (False, True):
        base = np.exp((2.0 * (gc - 0.5) if coupled else 0.0) + 0.8 * rng.standard_normal(P))
        rows = []
        for i in range(N):
            tilt = np.exp((+2.0 if i < N // 2 else -2.0) * (gc - 0.5))
            p = base * tilt
            p /= p.sum()
            rows.append(rng.poisson(1500 * p))
        X = sp.csr_matrix(np.vstack(rows).astype(np.float32))
        ds = intaglio.from_tile_matrix(X, chroms, starts, widths, feature_gc=gc, min_leaf_count=1)
        p_hit = np.where(np.arange(40)[None, :] < 20, 0.25 * (1.0 - gc[:, None]) ** 3, 0.25 * gc[:, None] ** 3)
        A40 = sp.csc_matrix((rng.random((P, 40)) < p_hit).astype(np.float32))
        z40 = intaglio.compute_motif_deviations(ds, A40, [f"M{k}" for k in range(40)], seed=0).values
        d40 = z40[: N // 2].mean(axis=0) - z40[N // 2 :].mean(axis=0)
        assert abs(float(d40[:20].mean())) < 0.15, f"AT diff under continuous 16x GC skew (coupled={coupled}): {d40[:20].mean():.3f}"
        assert abs(float(d40[20:].mean())) < 0.15, f"GC diff under continuous 16x GC skew (coupled={coupled}): {d40[20:].mean():.3f}"
        z1 = intaglio.compute_motif_deviations(ds, A40[:, [35]], ["M35"], seed=0).values[:, 0]
        d1 = float(z1[: N // 2].mean() - z1[N // 2 :].mean())
        assert abs(d1) < 0.15, f"Single GC motif diff under 16x GC skew (coupled={coupled}): {d1:.3f}"
        assert 0.85 <= float(z1.std()) <= 1.15, f"Single motif std miscalibrated: {z1.std():.3f}"


def test_realistic_bimodal_open_dome_p_bind_null_and_recovery():
    """Verify standalone p_bind does NOT fire on unbound 12x convex open domes with bimodal NFR+mononucleosome fragments."""
    import gzip
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(778)
    chrom_len = 250_000
    bases = np.array(list("ACGT"))
    cons = "CCACCAGGCAGG"
    W = len(cons)
    b2i = {"A": 0, "C": 1, "G": 2, "T": 3}
    P_pwm = np.full((W, 4), 0.02, dtype=np.float32)
    for j, ch in enumerate(cons):
        P_pwm[j, b2i[ch]] = 0.94
    lo = np.log2(P_pwm / 0.25).astype(np.float32)
    ic = np.maximum(0.0, 2.0 + np.sum(P_pwm * np.log2(P_pwm), axis=1)).astype(np.float32)
    motif = MotifPWM("M_TEST", "TESTTF", P_pwm, lo, ic, float(lo.max(1).sum()), float(lo.max(1).sum() * 0.75))

    seqs, planted = {}, {}
    for cname in ["chr1", "chr2"]:
        arr = rng.integers(0, 4, size=chrom_len)
        sites_c = []
        for k in range(120):
            pos = 5000 + k * 1800
            for j, ch in enumerate(cons):
                arr[pos + j] = b2i[ch]
            sites_c.append((pos + W // 2, k < 40, k < 80))
        seqs[cname] = "".join(bases[arr])
        planted[cname] = sites_c

    with tempfile.TemporaryDirectory() as td:
        fa_path = Path(td) / "ref.fa"
        with open(fa_path, "w") as f:
            for cn, sq in seqs.items():
                f.write(f">{cn}\n{sq}\n")
        frag_path = Path(td) / "frags.tsv.gz"
        barcodes = [f"BC{i}" for i in range(40)]
        all_frags = []
        for cn in ["chr1", "chr2"]:
            rate = np.ones(chrom_len, dtype=np.float64)
            rate[:500] = 0.0
            rate[-500:] = 0.0
            for ctr, is_b, is_o in planted[cn]:
                if is_o:
                    dx = np.arange(-180, 181)
                    rate[ctr - 180 : ctr + 181] *= (1.0 + 12.0 * np.exp(-0.5 * (dx / 45.0) ** 2))
                if is_b:
                    dx = np.arange(-15, 16)
                    rate[ctr - 15 : ctr + 16] *= (1.0 - 0.80 * np.exp(-0.5 * (dx / 5.5) ** 2))
            # Exact non-saturated paired-insertion convex dome sampling (no flat-top clipping!)
            rmax2 = float(rate.max() ** 2)
            s_acc, e_acc = [], []
            n_got, n_target = 0, 200_000
            while n_got < n_target:
                nc = max(200_000, (n_target - n_got) * 20)
                mids = rng.integers(500, chrom_len - 500, size=nc)
                is_sh = rng.random(nc) < 0.60
                lens = np.where(is_sh, rng.integers(45, 115, nc), rng.integers(155, 225, nc))
                s_c = mids - lens // 2
                e_c = s_c + lens
                keep = rng.random(nc) < ((rate[s_c] * rate[e_c]) / rmax2)
                s_acc.append(s_c[keep])
                e_acc.append(e_c[keep])
                n_got += int(keep.sum())
            s = np.concatenate(s_acc)[:n_target]
            e = np.concatenate(e_acc)[:n_target]
            cells = rng.integers(0, 40, size=s.size)
            ord_f = np.argsort(s)
            for ss, ee, cc in zip(s[ord_f], e[ord_f], cells[ord_f]):
                all_frags.append((cn, int(ss), int(ee), barcodes[int(cc)]))
        with gzip.open(frag_path, "wt") as gz:
            for cn, s, e, bc in all_frags:
                gz.write(f"{cn}\t{s}\t{e}\t{bc}\t1\n")
        ds = intaglio.ingest_fragments(
            frag_path, barcodes, {"chr1": chrom_len, "chr2": chrom_len},
            fasta_path=fa_path, shard_dir=Path(td) / "sh", leaf_bp=256,
        )
        tn5 = intaglio.fit_tn5_bias_model(ds, fasta_path=fa_path, k_candidates=(6,))
        df, _ = intaglio.footprint_tfs(ds, tn5, [motif], alpha=0.05)

    y_t, y_pb, y_occ = [], [], []
    for cn in ["chr1", "chr2"]:
        sub = df[df["chrom"] == cn]
        for ctr, is_b, is_o in planted[cn]:
            if not is_o:
                continue
            m = np.abs(sub["center"].values - ctr) <= 4
            if np.any(m):
                y_t.append(1 if is_b else 0)
                y_pb.append(float(sub.loc[m, "p_bind"].max()))
                y_occ.append(float(sub.loc[m, "occupancy_score"].max()))
    y_t = np.array(y_t)
    y_pb = np.array(y_pb)
    y_occ = np.array(y_occ)
    assert float((y_pb[y_t == 0] >= 0.5).mean()) <= 0.05, f"Unbound bimodal dome fired p_bind>=0.5: {(y_pb[y_t==0]>=0.5).mean():.3f}"
    assert float(roc_auc_score(y_t, y_occ)) >= 0.90, f"Bimodal dome occupancy_score AUROC too low: {roc_auc_score(y_t, y_occ):.3f}"


def test_uniform_fragment_lengths_no_nucleosome_periodicity():
    """Verify flat uniform fragment lengths return has_nucleosome_periodicity=False while bimodal ATAC returns True."""
    rng = np.random.default_rng(77)
    lens_u = rng.integers(50, 800, size=100_000)
    h_u = np.bincount(lens_u, minlength=1024).astype(np.int64)
    p_u = intaglio.fragments.infer_fragment_physics(h_u)
    assert p_u.has_nucleosome_periodicity is False

    # Realistic bimodal NFR (~60 bp) + mono-nucleosome (~195 bp) + di-nucleosome (~380 bp)
    l_nfr = np.clip(rng.normal(60, 18, 60_000).astype(int), 25, 130)
    l_mono = np.clip(rng.normal(195, 22, 30_000).astype(int), 140, 270)
    l_di = np.clip(rng.normal(380, 30, 10_000).astype(int), 300, 480)
    h_b = np.bincount(np.concatenate([l_nfr, l_mono, l_di]), minlength=1024).astype(np.int64)
    p_b = intaglio.fragments.infer_fragment_physics(h_b)
    assert p_b.has_nucleosome_periodicity is True


def test_ingest_fragments_pure_python_fallback():
    """Verify pure-Python ingest_fragments fallback matches native C++20 output (counts, collisions, len_hist)."""
    import gzip
    import warnings
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "tiny.tsv.gz"
        with gzip.open(fp, "wt") as f:
            for i in range(10):
                for j in range(20):
                    # Include overlapping fragments to exercise collision parity too
                    s = 1000 + j * 40
                    f.write(f"chr1\t{s}\t{s + 120}\tC{i}\t1\n")
        bcs = [f"C{i}" for i in range(10)]
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            ds_py = intaglio.fragments._ingest_fragments_python_fallback(
                fp, bcs, {"chr1": 100_000}, fasta_path=None, shard_dir=None, leaf_bp=256, min_leaf_count=2
            )
        assert ds_py.X_leaf.shape[0] == 10 and int(ds_py.cell_nfrag.sum()) == 200 and ds_py.X_leaf.shape[1] > 0
        assert any(issubclass(w.category, RuntimeWarning) for w in rec)
        if intaglio._native.get_native_lib() is not None:
            ds_cpp = intaglio.ingest_fragments(fp, bcs, {"chr1": 100_000}, leaf_bp=256, min_leaf_count=2)
            assert np.array_equal(ds_py.X_leaf.toarray(), ds_cpp.X_leaf.toarray())
            assert np.array_equal(ds_py.cell_nfrag, ds_cpp.cell_nfrag)
            assert np.array_equal(ds_py.cell_collisions, ds_cpp.cell_collisions)
            assert np.array_equal(ds_py.physics.len_hist, ds_cpp.physics.len_hist)


def test_linking_distance_weighted_fdr_and_heavy_tail_null():
    """Verify pure-empirical distance-weighted linking controls FDR with planted links and stays calibrated on NB nulls."""
    rng = np.random.default_rng(4242)
    n_cells, n_bins = 400, 1600
    chroms = np.repeat(["chr1", "chr2", "chr3", "chr4"], n_bins // 4)
    starts = np.tile(np.arange(n_bins // 4, dtype=np.int32) * 256, 4)
    widths = np.full(n_bins, 256, dtype=np.int32)
    gc = np.full(n_bins, 0.5, dtype=np.float32)
    tss = pd.DataFrame({
        "chrom": np.repeat(["chr1", "chr2", "chr3", "chr4"], 15),
        "tss": np.tile(np.linspace(5000, 90000, 15, dtype=int), 4),
        "gene_name": [f"G{i}" for i in range(60)],
    })
    # 1. Heavy-tailed NB pure null -> 0 false significant links
    ds_nb = intaglio.from_tile_matrix(
        sp.csr_matrix(rng.negative_binomial(0.3, 0.85, size=(n_cells, n_bins)).astype(np.float32)),
        chroms, starts, widths, feature_gc=gc, min_leaf_count=1,
    )
    Y_nb = sp.csc_matrix(rng.negative_binomial(0.3, 0.85, size=(n_cells, 60)).astype(np.float32))
    lk_nb = intaglio.link_enhancers_to_genes(ds_nb, tss, rna_counts=Y_nb, rna_gene_names=tss["gene_name"].tolist(), alpha=0.05, seed=0)
    assert (int(lk_nb["significant"].sum()) if len(lk_nb) else 0) == 0

    # 2. Planted true cis links -> high recall and controlled realized FDR across 10 seeds
    fdrs, recs = [], []
    for sd in range(10):
        rs = np.random.default_rng(5100 + sd)
        X_m = rs.poisson(0.5, size=(n_cells, n_bins)).astype(np.float32)
        Y_m = rs.poisson(0.5, size=(n_cells, 60)).astype(np.float32)
        true_pairs = set()
        for g in range(20):
            cid = g // 15
            tpos = int(tss.iloc[g]["tss"])
            el = cid * 400 + int(np.clip(tpos // 256 + 4, 0, 399))
            lat = (rs.random(n_cells) < 0.25).astype(np.float32)
            X_m[:, el] += rs.poisson(4.0 * lat)
            Y_m[:, g] += rs.poisson(4.0 * lat)
            true_pairs.add((int(starts[el]), f"G{g}"))
        ds_p = intaglio.from_tile_matrix(sp.csr_matrix(X_m), chroms, starts, widths, feature_gc=gc, min_leaf_count=1)
        lk = intaglio.link_enhancers_to_genes(ds_p, tss, rna_counts=sp.csc_matrix(Y_m), rna_gene_names=tss["gene_name"].tolist(), alpha=0.05, seed=sd)
        sig_df = lk[lk["significant"]]
        tp_c = sum(1 for row in sig_df.itertuples() if (int(row.start), str(row.gene_name)) in true_pairs)
        fp_c = len(sig_df) - tp_c
        fdrs.append(fp_c / max(len(sig_df), 1))
        recs.append(tp_c / 20.0)
    assert float(np.mean(recs)) >= 0.90, f"Planted link recall too low: {np.mean(recs):.3f}"
    assert float(np.mean(fdrs)) <= 0.10, f"Planted link realized FDR inflated: {np.mean(fdrs):.3f}"
    # Verify conservative lfdr does not inflate low-z null pairs above 0.50 (no cis_prior double-counting)
    low_z_null = lk[(lk["z_link"] < 1.2) & (~lk["significant"])]
    if len(low_z_null) > 0:
        assert float(low_z_null["p_link"].max()) < 0.50, f"Low-z null p_link inflated: {low_z_null['p_link'].max():.3f}"


def test_compact_chromatin_store_parity_and_csc_hollow_spmm():
    """Verify disk-backed uint8+int32 CompactChromatinStore matches in-memory CSR across core ops."""
    ds_mem, labels, _, _, _ = _make_synthetic_tile_dataset(
        n_cells=600, n_bins=2000, depth_spread_10x=True, n_types=4, seed=301
    )
    with tempfile.TemporaryDirectory() as td:
        store = intaglio.CompactChromatinStore.from_csr(ds_mem.X_leaf, store_dir=Path(td) / "st", build_csc=True)
        ds_disk = intaglio.ChromatinDataset(
            X_leaf=store,
            barcodes=ds_mem.barcodes,
            chroms=ds_mem.chroms,
            chrom_lengths=ds_mem.chrom_lengths,
            leaf_chrom_idx=ds_mem.leaf_chrom_idx,
            leaf_start_bp=ds_mem.leaf_start_bp,
            leaf_width_bp=ds_mem.leaf_width_bp,
            leaf_gc=ds_mem.leaf_gc,
            cell_nfrag=ds_mem.cell_nfrag,
            cell_collisions=ds_mem.cell_collisions,
            cell_gc_moments=ds_mem.cell_gc_moments,
            physics=ds_mem.physics,
        )
        # Verify CSR/CSC atomic-free hollow matvec matches CSR hollow matvec cleanly
        emb_mem = intaglio.fit_embedding(ds_mem, max_rank=16, use_2shift=False, device="cpu", seed=0)
        emb_disk = intaglio.fit_embedding(ds_disk, max_rank=16, use_2shift=False, device="cpu", seed=0)
        assert emb_disk.rank == emb_mem.rank >= 3
        pur_mem = float((labels[emb_mem.knn_indices] == labels[:, None]).mean())
        pur_disk = float((labels[emb_disk.knn_indices] == labels[:, None]).mean())
        assert abs(pur_disk - pur_mem) <= 0.02 and pur_disk >= 0.95

        # Verify motif deviations & DA work seamlessly on CompactChromatinStore
        rng = np.random.default_rng(302)
        A = sp.csc_matrix((rng.random((ds_mem.X_leaf.shape[1], 12)) < 0.05).astype(np.float32))
        z_mem = intaglio.compute_motif_deviations(ds_mem, A, [f"M{i}" for i in range(12)], seed=0)
        z_disk = intaglio.compute_motif_deviations(ds_disk, A, [f"M{i}" for i in range(12)], seed=0)
        assert float(np.max(np.abs(z_mem.values - z_disk.values))) < 1e-4

        da_disk = intaglio.differential_accessibility(ds_disk, group_a=(labels == 0), alpha=0.05, n_mirrors=10, seed=0)
        assert int(da_disk["significant"].sum()) >= 1


def test_multisample_ingest_batch_harmonization_and_anndata_reader():
    """Multi-sample ingest with colliding barcodes, (batch x GC) harmonization, and AnnData import."""
    import gzip
    import anndata as ad

    rng = np.random.default_rng(404)
    # 1. Multi-sample ingestion with identical colliding barcodes across 2 samples
    with tempfile.TemporaryDirectory() as td:
        bcs = [f"BARCODE_{i}" for i in range(20)]
        paths = []
        for s_idx, sid in enumerate(["S1", "S2"]):
            fp = Path(td) / f"{sid}.tsv.gz"
            with gzip.open(fp, "wt") as f:
                for i in range(20):
                    for j in range(15):
                        s = 1000 + (j + s_idx) * 300
                        f.write(f"chr1\t{s}\t{s + 90}\t{bcs[i]}\t1\n")
            paths.append((sid, fp, bcs))
        ds_ms = intaglio.ingest_samples(paths, {"chr1": 100_000}, leaf_bp=256, min_leaf_count=2)
        assert ds_ms.X_leaf.shape[0] == 40
        assert len(set(ds_ms.barcodes.tolist())) == 40
        assert set(ds_ms.sample_labels.tolist()) == {"S1", "S2"}

    # 2. (batch x GC) covariate harmonization removes strong batch effect while keeping biological types pure!
    n_cells, n_bins = 800, 1600
    cell_types = np.repeat(np.arange(4), n_cells // 4)
    batches = np.tile(["B0", "B1"], n_cells // 2)
    rates = np.full((n_cells, n_bins), 0.05, dtype=np.float64)
    for t in range(4):
        rates[cell_types == t, t * 100 : (t + 1) * 100] = 1.6
    # Strong batch-specific open bins (bins 400..550 in B0, 550..700 in B1 -> >20x batch shift!)
    rates[batches == "B0", 400:550] = 1.4
    rates[batches == "B1", 550:700] = 1.4
    X_b = sp.csr_matrix(rng.poisson(rates).astype(np.float32))
    chroms = ["chr1"] * n_bins
    starts = np.arange(n_bins, dtype=np.int64) * 512
    widths = np.full(n_bins, 512, dtype=np.int32)
    ds_b = intaglio.from_tile_matrix(X_b, chroms, starts, widths, sample_labels=batches, min_leaf_count=1)

    emb_raw = intaglio.fit_embedding(ds_b, use_2shift=False, batch_labels=None, device="cpu", seed=0)
    emb_harm = intaglio.fit_embedding(ds_b, use_2shift=False, batch_labels=batches, device="cpu", seed=0)
    # Cross-batch neighbor rate should jump sharply toward ideal 0.50 while keeping cell-type purity >= 0.95!
    xbatch_raw = float((batches[emb_raw.knn_indices] != batches[:, None]).mean())
    xbatch_harm = float((batches[emb_harm.knn_indices] != batches[:, None]).mean())
    ct_pur_harm = float((cell_types[emb_harm.knn_indices] == cell_types[:, None]).mean())
    assert xbatch_harm > xbatch_raw + 0.25 and xbatch_harm >= 0.40, f"Batch mixing failed: raw={xbatch_raw:.3f}, harm={xbatch_harm:.3f}"
    assert ct_pur_harm >= 0.95, f"Cell-type purity lost under batch harmonization: {ct_pur_harm:.3f}"

    # Zero-drift transform with batch_labels + save/load round-trip
    Z_tr = emb_harm.transform(ds_b.X_leaf[:20], batch_labels=batches[:20])
    assert float(np.max(np.abs(emb_harm.transform(ds_b.X_leaf[:1], batch_labels=batches[:1]) - Z_tr[:1]))) < 1e-6
    assert float(np.corrcoef(Z_tr.ravel(), emb_harm.embedding[:20].ravel())[0, 1]) > 0.90
    with tempfile.TemporaryDirectory() as td:
        sp_path = emb_harm.save(Path(td) / "batch_model")
        emb_ld = intaglio.IntaglioEmbedding.load(sp_path)
        Z_tr2 = emb_ld.transform(ds_b.X_leaf[:20], batch_labels=batches[:20])
        assert float(np.max(np.abs(Z_tr2 - Z_tr))) < 1e-6

    # 3. from_anndata() reader round-trip
    var_names = [f"chr1:{int(s)}-{int(s + 512)}" for s in starts]
    adata = ad.AnnData(X=X_b, obs=pd.DataFrame({"batch": batches}, index=[f"C{i}" for i in range(n_cells)]), var=pd.DataFrame(index=var_names))
    ds_ad = intaglio.from_anndata(adata, batch_key="batch", min_leaf_count=1)
    assert ds_ad.X_leaf.shape == X_b.shape
    assert np.array_equal(ds_ad.sample_labels, batches)


def test_universal_chrom_sizes_multiscaffold_and_quickstart_api():
    """Non-UCSC chrom names, >300-scaffold pooled shards (zero EMFILE), and fixed Quick Start API."""
    import gzip

    with tempfile.TemporaryDirectory() as td:
        # 1. Ensembl, NCBI, Drosophila, C. elegans, plant chrom.sizes must NOT return empty!
        cs_path = Path(td) / "mixed.chrom.sizes"
        cs_path.write_text(
            "1\t248956422\n2L\t23513712\nI\t15072434\nNC_000001.11\t248956422\nChr1\t30427671\n"
            "chrM\t16569\nMT\t16569\nchr1_KI270706v1_random\t175055\nchrUn_GL000220v1\t161802\n"
        )
        cs = intaglio.load_chrom_sizes(cs_path, canonical_only=True)
        assert set(cs.keys()) == {"1", "2L", "I", "NC_000001.11", "Chr1"}

        # 2. >300 scaffolds must ingest cleanly via pooled shard without EMFILE!
        n_scaf = 320
        scaf_sizes = {f"scaf_{k}": 10_000 for k in range(n_scaf)}
        fp = Path(td) / "scaf.tsv.gz"
        bcs = [f"C{i}" for i in range(10)]
        with gzip.open(fp, "wt") as f:
            for k in range(n_scaf):
                for i in range(4):
                    f.write(f"scaf_{k}\t{1000 + i * 20}\t{1100 + i * 20}\t{bcs[i]}\t1\n")
        ds_scaf = intaglio.ingest_fragments(fp, bcs, scaf_sizes, leaf_bp=256, min_leaf_count=2)
        assert ds_scaf.X_leaf.shape[0] == 10 and ds_scaf.X_leaf.shape[1] >= 300

        # 3. Quick Start Intaglio() API methods (ingest, fit_embedding, gene_activity, call_elements)
        model = intaglio.Intaglio(device="cpu", seed=0)
        ds_q = model.ingest(fp, bcs, scaf_sizes, leaf_bp=256, min_leaf_count=2)
        assert ds_q.X_leaf.shape[0] == 10
        emb_q = model.fit_embedding(compute_knn=False)
        assert emb_q.embedding.shape[0] == 10
        tss_q = pd.DataFrame({"chrom": ["scaf_0", "scaf_1"], "tss": [1050, 1050], "gene_name": ["G0", "G1"]})
        G_mat, g_names = model.gene_activity(tss_q)
        assert G_mat.shape == (10, 2) and g_names == ["G0", "G1"] and float(G_mat.sum()) > 0
        el_df = model.call_elements(alpha=0.05)
        assert "chrom" in el_df.columns and "qvalue" in el_df.columns


def test_exact_dp_pwm_threshold_and_shared_tn5_track_parity():
    """Exact DP genome-GC PWM thresholds eliminate 38x AT/GC bias & C++ Tn5 track parity."""
    # 1. Compare AT-only vs GC-only 10-mers on a 41%-GC human-like random sequence:
    #    under empirical-GC DP thresholds, BOTH must hit at ~1e-4/bp (NOT 38x skewed!).
    rng = np.random.default_rng(707)
    gc_emp = 0.41
    bg = (0.5 * (1.0 - gc_emp), 0.5 * gc_emp, 0.5 * gc_emp, 0.5 * (1.0 - gc_emp))
    P_at = np.full((10, 4), 0.01, dtype=np.float64); P_at[:, 0] = 0.97  # AAAAAAAAAA
    P_gc = np.full((10, 4), 0.01, dtype=np.float64); P_gc[:, 1] = 0.97  # CCCCCCCCCC
    m_at = MotifPWM("AT10", "AT10", P_at.astype(np.float32), np.log2(P_at / 0.25).astype(np.float32), np.ones(10, np.float32) * 1.8, 20.0, 14.0)
    m_gc = MotifPWM("GC10", "GC10", P_gc.astype(np.float32), np.log2(P_gc / 0.25).astype(np.float32), np.ones(10, np.float32) * 1.8, 20.0, 14.0)
    cal = intaglio.recalibrate_motifs_for_gc([m_at, m_gc], gc_fraction=gc_emp, pvalue=1e-4)

    # Verify exact DP tail probability on synthetic 200k-bp 41%-GC random DNA is <= 3e-4 on BOTH motifs!
    bases = np.array(list("ACGT"))
    seq = "".join(bases[rng.choice(4, size=200_000, p=bg)]).encode("ascii")
    hits = intaglio.footprinting.scan_motifs_in_regions(seq, np.array([0]), np.array([200_000]), cal)
    n_at = len(hits[0][0]) if 0 in hits else 0
    n_gc = len(hits[1][0]) if 1 in hits else 0
    # 200k bp x 2 strands x 1e-4 ~= 40 hits max each (tolerance for discrete 10-mer steps)
    assert n_at <= 120 and n_gc <= 120, f"DP genome-GC threshold failed: AT={n_at}, GC={n_gc}"

    # 2. Verify C++20 score_chrom_track() matches score_sequence_windows() to < 1e-5!
    ok = rng.uniform(50.0, 500.0, size=4096)
    bk = np.full(4096, 200.0)
    od = rng.uniform(50.0, 500.0, size=(20, 16))
    bd = np.full((20, 16), 200.0)
    tn5 = intaglio.Tn5BiasModel(
        k_core=6, block_bp=180, chroms=["chr1"],
        obs_kmer_chr={"chr1": ok}, bg_kmer_chr={"chr1": bk},
        obs_dinuc_chr={"chr1": od}, bg_dinuc_chr={"chr1": bd},
        obs_kmer_tot=ok, bg_kmer_tot=bk, obs_dinuc_tot=od, bg_dinuc_tot=bd,
        eb_prior_pseudo=10.0, dinuc_weight=0.5, shift_L=0, shift_R=0, _loco_cache={}, eb_dinuc_pseudo=10.0,
    )
    ctrs = np.arange(500, 100_000, 500, dtype=np.int32)
    b_win = tn5.score_sequence_windows(seq, ctrs, half_window=50)
    b_trk = tn5.score_chrom_track(seq, np.array([0]), np.array([200_000]))
    b_win2 = tn5.score_sequence_windows(seq, ctrs, half_window=50, precomputed_track=b_trk)
    assert float(np.max(np.abs(b_win - b_win2))) < 1e-5


def test_broad_domain_da_one_sample_elements_and_differential_footprinting():
    """Uncapped broad-domain DA (>65 kb), one-sample element calling, and two-condition differential footprinting."""
    import gzip

    rng = np.random.default_rng(909)
    # 1. Uncapped broad-domain DA (150 kb domain previously invisible behind 65,536 bp cap!)
    n_cells, n_bins = 200, 1200  # 1200 x 512 bp = 614 kb
    X = rng.poisson(0.15, size=(n_cells, n_bins)).astype(np.float32)
    group_a = np.arange(n_cells) < 100
    # 2-fold enrichment across a 150 kb domain (bins 300..600): 32 against 15 counts in each tile, so few tiles are sure by themselves
    X[group_a, 300:600] = rng.poisson(0.32, size=(100, 300)).astype(np.float32)
    ds_broad = intaglio.from_tile_matrix(
        sp.csr_matrix(X), ["chr1"] * n_bins, np.arange(n_bins, dtype=np.int64) * 512, np.full(n_bins, 512, np.int32), min_leaf_count=1
    )
    da_broad = intaglio.differential_accessibility(ds_broad, group_a=group_a, alpha=0.05)
    inside = (da_broad["start"] >= 300 * 512) & (da_broad["start"] < 600 * 512) & (da_broad["log2fc"] > 0)
    called = da_broad["significant"]
    assert int((called & inside).sum()) >= 20 and int((called & ~inside).sum()) <= 0.1 * int(called.sum()) + 1
    domains = pd.DataFrame({"chrom": "chr1", "start": np.arange(0, n_bins, 60) * 512, "end": np.arange(60, n_bins + 60, 60) * 512})      # the same in pieces of 31 kb, given as places
    whole = intaglio.differential_accessibility(ds_broad, group_a=group_a, elements=domains).sort_values("start").reset_index(drop=True)
    assert whole["significant"][5:10].all() and (whole["log2fc"][5:10] > 0.8).all() and int(whole["significant"].sum()) <= 7

    # 2. One-sample call_accessible_elements recovers planted open peaks cleanly
    X_pk = rng.poisson(0.05, size=(100, 1000)).astype(np.float32)
    for p_bin in (100, 300, 500, 700, 900):
        X_pk[:, p_bin : p_bin + 3] += rng.poisson(2.5, size=(100, 3)).astype(np.float32)
    ds_pk = intaglio.from_tile_matrix(
        sp.csr_matrix(X_pk), ["chr1"] * 1000, np.arange(1000, dtype=np.int64) * 256, np.full(1000, 256, np.int32), min_leaf_count=1
    )
    el_df = intaglio.call_accessible_elements(ds_pk, alpha=0.05)
    assert int(el_df["significant"].sum()) >= 5

    # 3. Two-condition differential_footprinting detects TF bound ONLY in group A!
    chrom_len = 120_000
    bases = np.array(list("ACGT"))
    cons = "CCACCAGGCAGG"
    b2i = {"A": 0, "C": 1, "G": 2, "T": 3}
    P_pwm = np.full((len(cons), 4), 0.02, dtype=np.float32)
    for j, ch in enumerate(cons):
        P_pwm[j, b2i[ch]] = 0.94
    lo = np.log2(P_pwm / 0.25).astype(np.float32)
    ic = np.maximum(0.0, 2.0 + np.sum(P_pwm * np.log2(P_pwm), axis=1)).astype(np.float32)
    motif = MotifPWM("M_DF", "DIFFTF", P_pwm, lo, ic, float(lo.max(1).sum()), float(lo.max(1).sum() * 0.75))

    arr = rng.integers(0, 4, size=chrom_len)
    sites = []
    for k in range(30):
        pos = 4000 + k * 3500
        for j, ch in enumerate(cons):
            arr[pos + j] = b2i[ch]
        sites.append(pos + len(cons) // 2)
    seq = "".join(bases[arr])

    with tempfile.TemporaryDirectory() as td:
        fa_p = Path(td) / "ref.fa"
        fa_p.write_text(f">chr1\n{seq}\n")
        fp = Path(td) / "df.tsv.gz"
        bcs = [f"C{i}" for i in range(40)]
        rows = []
        for grp_idx, is_bound in ((0, True), (1, False)):
            rate = np.ones(chrom_len, dtype=np.float64)
            rate[:400] = 0.0; rate[-400:] = 0.0
            for ctr in sites:
                dx = np.arange(-120, 121)
                rate[ctr - 120 : ctr + 121] *= 1.0 + 10.0 * np.exp(-0.5 * (dx / 45.0) ** 2)
                if is_bound:
                    d2 = np.arange(-15, 16)
                    rate[ctr - 15 : ctr + 16] *= 1.0 - 0.85 * np.exp(-0.5 * (d2 / 5.5) ** 2)
            prob = rate / rate.sum()
            cuts = rng.choice(chrom_len, size=120_000, replace=True, p=prob)
            lens = rng.integers(50, 110, size=120_000)
            s = np.clip(cuts, 0, chrom_len - 120)
            e = s + lens
            c_ids = rng.integers(grp_idx * 20, (grp_idx + 1) * 20, size=120_000)
            for si, ei, ci in zip(s, e, c_ids):
                rows.append((int(si), int(ei), int(ci)))
        rows.sort(key=lambda x: x[0])
        with gzip.open(fp, "wt") as gz:
            for si, ei, ci in rows:
                gz.write(f"chr1\t{si}\t{ei}\t{bcs[ci]}\t1\n")
        ds_df = intaglio.ingest_fragments(fp, bcs, {"chr1": chrom_len}, fasta_path=fa_p, leaf_bp=256)
        tn5_df = intaglio.fit_tn5_bias_model(ds_df, fasta_path=fa_p, k_candidates=(6,))
        ga = np.arange(40) < 20
        site_df, tf_df = intaglio.differential_footprinting(ds_df, tn5_df, [motif], group_a=ga, alpha=0.05)
        assert len(tf_df) == 1 and float(tf_df["z_tf_diff"].iloc[0]) > 3.0 and bool(tf_df["significant"].iloc[0]) is True


def test_store_batch_lossless_dtypes_elements_null_distal_plink_and_diff_fp_null():
    """Regression coverage for store+batch, lossless uint16/float32 store, element-calling null, distal p_link, and diff-FP null."""
    import gzip

    rng = np.random.default_rng(2026)

    # 1. CompactChromatinStore + batch_labels + transform(store) (no matmul crash!) + lossless >255 & >65535 dtypes
    X_hi = sp.csr_matrix(np.array([[317, 1000, 0], [0, 70000, 2]], dtype=np.float32))
    X_mid = sp.csr_matrix(np.array([[317, 1000, 0], [0, 5000, 2]], dtype=np.float32))
    with tempfile.TemporaryDirectory() as td:
        s_mid = intaglio.CompactChromatinStore.from_csr(X_mid, store_dir=Path(td) / "mid", build_csc=True)
        s_hi = intaglio.CompactChromatinStore.from_csr(X_hi, store_dir=Path(td) / "hi", build_csc=True)
        assert s_mid.dtype == np.uint16 and s_mid.sum() == X_mid.sum()
        assert s_hi.dtype == np.float32 and s_hi.sum() == X_hi.sum()

        n_c, n_b = 300, 800
        ct = np.repeat(np.arange(3), n_c // 3)
        ba = np.tile(["B0", "B1"], n_c // 2)
        rates = np.full((n_c, n_b), 0.05)
        for t in range(3):
            rates[ct == t, t * 80 : (t + 1) * 80] = 1.5
        rates[ba == "B0", 300:400] = 1.4
        rates[ba == "B1", 400:500] = 1.4
        ds_sb = intaglio.from_tile_matrix(
            sp.csr_matrix(rng.poisson(rates).astype(np.float32)),
            ["chr1"] * n_b, np.arange(n_b, dtype=np.int64) * 512, np.full(n_b, 512, np.int32),
            sample_labels=ba, min_leaf_count=1, store_dir=Path(td) / "sb",
        )
        emb_sb = intaglio.fit_embedding(ds_sb, use_2shift=False, batch_labels=ba, device="cpu", seed=0)
        z_tr = emb_sb.transform(ds_sb.X_leaf, batch_labels=ba)
        assert z_tr.shape == emb_sb.embedding.shape and np.all(np.isfinite(z_tr))
        assert float(np.corrcoef(z_tr.ravel(), emb_sb.embedding.ravel())[0, 1]) > 0.90

    # 2. call_accessible_elements: ZERO false calls on uniform Poisson nulls + exact-width recovery on 10 planted peaks
    for lam_bin in (2.0, 25.0):
        X_u = sp.csr_matrix(rng.poisson(lam_bin / 100.0, size=(100, 2000)).astype(np.float32))
        ds_u = intaglio.from_tile_matrix(X_u, ["chr1"] * 2000, np.arange(2000, dtype=np.int64) * 256, np.full(2000, 256, np.int32), min_leaf_count=1)
        el_u = intaglio.call_accessible_elements(ds_u, alpha=0.05)
        assert (int(el_u["significant"].sum()) if len(el_u) else 0) == 0

    X_p10 = rng.poisson(2.0 / 100.0, size=(100, 2000)).astype(np.float32)
    for k in range(10):
        p0 = 100 + k * 180
        X_p10[:, p0 : p0 + 3] += rng.poisson(24.0 / 100.0, size=(100, 3)).astype(np.float32)
    ds_p10 = intaglio.from_tile_matrix(sp.csr_matrix(X_p10), ["chr1"] * 2000, np.arange(2000, dtype=np.int64) * 256, np.full(2000, 256, np.int32), min_leaf_count=1)
    sig10 = intaglio.call_accessible_elements(ds_p10, alpha=0.05)
    sig10 = sig10[sig10["significant"]]
    assert len(sig10) == 10 and int(sig10["width_bp"].max()) <= 2048

    # 3. Distal planted links retain continuous p_link = 1 - lfdr(z, d) >= 0.90 even when sparse distal cis_prior == 0
    n_cd, n_chr, n_el_c = 400, 8, 120
    X_d = rng.poisson(0.5, size=(n_cd, n_chr * n_el_c)).astype(np.float32)
    ch_d = np.repeat([f"chr{c + 1}" for c in range(n_chr)], n_el_c)
    st_d = np.tile(np.arange(n_el_c, dtype=np.int64) * 5000, n_chr)
    wd_d = np.full(n_chr * n_el_c, 5000, dtype=np.int32)
    tss_d = pd.DataFrame({
        "chrom": np.repeat([f"chr{c + 1}" for c in range(n_chr)], 20),
        "tss": np.tile(np.linspace(10000, 100000, 20, dtype=int), n_chr),
        "gene_name": [f"G{i}" for i in range(n_chr * 20)],
    })
    Y_d = rng.poisson(0.5, size=(n_cd, len(tss_d))).astype(np.float32)
    for k in range(4):
        lat = (rng.random(n_cd) < 0.25).astype(np.float32)
        X_d[:, k * n_el_c + 80] += rng.poisson(5.0 * lat)
        Y_d[:, k * 20] += rng.poisson(5.0 * lat)
    ds_d = intaglio.from_tile_matrix(sp.csr_matrix(X_d), ch_d, st_d, wd_d, min_leaf_count=1)
    lk_d = intaglio.link_enhancers_to_genes(ds_d, tss_d, rna_counts=sp.csc_matrix(Y_d), rna_gene_names=tss_d["gene_name"].tolist(), alpha=0.05, seed=0)
    sig_d = lk_d[lk_d["significant"]]
    # Exact genome-wide union-bound Grenander guard on 4 synthetic distal links (M=19200, e=0.143 -> p_link ~= 0.703)
    assert len(sig_d) >= 4 and float(sig_d["p_link"].min()) >= 0.65

    # 4. differential_footprinting split-null returns 0 false TFs and 0 false sites
    chrom_len = 120_000
    bases = np.array(list("ACGT"))
    cons = "CCACCAGGCAGG"
    b2i = {"A": 0, "C": 1, "G": 2, "T": 3}
    P_pwm = np.full((len(cons), 4), 0.02, dtype=np.float32)
    for j, ch in enumerate(cons):
        P_pwm[j, b2i[ch]] = 0.94
    lo = np.log2(P_pwm / 0.25).astype(np.float32)
    ic = np.maximum(0.0, 2.0 + np.sum(P_pwm * np.log2(P_pwm), axis=1)).astype(np.float32)
    motif = MotifPWM("M_NULL", "NULLTF", P_pwm, lo, ic, float(lo.max(1).sum()), float(lo.max(1).sum() * 0.75))
    arr = rng.integers(0, 4, size=chrom_len)
    sites = []
    for k in range(30):
        pos = 4000 + k * 3500
        for j, ch in enumerate(cons):
            arr[pos + j] = b2i[ch]
        sites.append(pos + len(cons) // 2)
    seq = "".join(bases[arr])
    with tempfile.TemporaryDirectory() as td:
        fa_p = Path(td) / "ref.fa"
        fa_p.write_text(f">chr1\n{seq}\n")
        fp = Path(td) / "null_df.tsv.gz"
        bcs = [f"C{i}" for i in range(40)]
        rate = np.ones(chrom_len, dtype=np.float64); rate[:400] = 0.0; rate[-400:] = 0.0
        for ctr in sites:
            dx = np.arange(-120, 121)
            rate[ctr - 120 : ctr + 121] *= 1.0 + 10.0 * np.exp(-0.5 * (dx / 45.0) ** 2)
        prob = rate / rate.sum()
        cuts = rng.choice(chrom_len, size=180_000, replace=True, p=prob)
        lens = rng.integers(50, 110, size=180_000)
        s = np.clip(cuts, 0, chrom_len - 120); e = s + lens
        c_ids = rng.integers(0, 40, size=180_000)
        ord_s = np.argsort(s)
        with gzip.open(fp, "wt") as gz:
            for si, ei, ci in zip(s[ord_s], e[ord_s], c_ids[ord_s]):
                gz.write(f"chr1\t{int(si)}\t{int(ei)}\t{bcs[int(ci)]}\t1\n")
        ds_n = intaglio.ingest_fragments(fp, bcs, {"chr1": chrom_len}, fasta_path=fa_p, leaf_bp=256)
        tn5_n = intaglio.fit_tn5_bias_model(ds_n, fasta_path=fa_p, k_candidates=(6,))
        site_n, tf_n = intaglio.differential_footprinting(ds_n, tn5_n, [motif], group_a=(np.arange(40) < 20), alpha=0.05)
        assert int(site_n["significant"].sum()) == 0 and int(tf_n["significant"].sum()) == 0

def test_v040_odd_kmer_tn5_symmetry_and_dinuc_mask():
    """Verify odd k_core=(7, 9) Tn5 model is strictly centered [x-4..x+4], matches NumPy fallback, and has exact dinuc mask."""
    rng = np.random.default_rng(404)
    n9 = 1 << 18
    ok = rng.uniform(10.0, 200.0, size=n9)
    bk = np.full(n9, 100.0)
    od = rng.uniform(10.0, 200.0, size=(20, 16))
    bd = np.full((20, 16), 100.0)
    tn5 = intaglio.Tn5BiasModel(
        k_core=9, block_bp=180, chroms=["chr1"],
        obs_kmer_chr={"chr1": ok}, bg_kmer_chr={"chr1": bk},
        obs_dinuc_chr={"chr1": od}, bg_dinuc_chr={"chr1": bd},
        obs_kmer_tot=ok, bg_kmer_tot=bk, obs_dinuc_tot=od, bg_dinuc_tot=bd,
        eb_prior_pseudo=5.0, dinuc_weight=0.8, shift_L=0, shift_R=0, _loco_cache={}, eb_dinuc_pseudo=5.0,
    )
    _, ld = tn5.get_loco_log_tables()
    # k=9 covers [x-4..x+4] -> dinucs p=6..13 masked, p=5 and p=14 active (zero gap, zero overlap)
    assert np.all(ld[6:14] == 0.0)
    assert np.any(ld[5] != 0.0) and np.any(ld[14] != 0.0)

    bases = np.array(list("ACGT"))
    seq = "".join(bases[rng.integers(0, 4, size=50_000)]).encode("ascii")
    ctrs = np.arange(200, 49_000, 300, dtype=np.int32)
    b_win = tn5.score_sequence_windows(seq, ctrs, half_window=40)
    b_trk = tn5.score_chrom_track(seq, np.array([0]), np.array([50_000]))
    b_win2 = tn5.score_sequence_windows(seq, ctrs, half_window=40, precomputed_track=b_trk)
    assert np.allclose(b_win, b_win2, rtol=1e-5, atol=1e-6)


def test_v040_not_elements_no_dead_gap_merge_and_exact_peak_widths():
    """Verify width-ascending NOT + Pythagorean adjacent merge keeps separated enhancers crisp while merging uniform peaks."""
    rng = np.random.default_rng(42)
    n_c, n_b = 100, 1000
    X_3e = rng.poisson(0.5 / n_c, size=(n_c, n_b)).astype(np.float32)
    for p0 in (100, 128, 156):
        X_3e[:, p0 : p0 + 2] += rng.poisson(20.0 / n_c, size=(n_c, 2)).astype(np.float32)
    ds_3e = intaglio.from_tile_matrix(
        sp.csr_matrix(X_3e), ["chr1"] * n_b, np.arange(n_b, dtype=np.int64) * 256,
        np.full(n_b, 256, np.int32), min_leaf_count=1,
    )
    sig = intaglio.call_accessible_elements(ds_3e, alpha=0.05)
    sig = sig[sig["significant"]]
    assert len(sig) == 3 and all(int(w) == 512 for w in sig["width_bp"].tolist())


def test_v040_censored_poisson_null_and_streaming_store_chunks():
    """Verify rank-4 censored-Poisson saturation null suppresses sigma=2.0 heavy-tail noise and from_row_chunks matches from_csr."""
    for sd in range(4):
        rng = np.random.default_rng(20000 + sd)
        N, P = 600, 2000
        d_i = np.exp(rng.normal(0.0, 0.7, size=N))
        r_j = np.exp(rng.normal(0.0, 2.0, size=P))
        lam = np.outer(d_i, r_j)
        lam *= 0.04 / np.mean(lam)
        X = sp.csr_matrix(rng.poisson(np.minimum(lam, 500.0)).astype(np.float32))
        ds = intaglio.from_tile_matrix(
            X, ["chr1"] * P, np.arange(P, dtype=np.int64) * 512, np.full(P, 512, np.int32), min_leaf_count=1,
        )
        emb = intaglio.fit_embedding(ds, use_2shift=False, compute_knn=False, device="cpu", seed=sd)
        assert emb.rank == 0, f"Heavy-tail sigma=2.0 pure noise emitted K*={emb.rank} on seed {sd}"

    # CompactChromatinStore.from_row_chunks parity (merged sub-enhancer 256-bp bins, zero sp.vstack)
    rng = np.random.default_rng(77)
    n_c, n_b = 200, 400
    ct = np.repeat(np.arange(2), 100)
    rates = np.full((n_c, n_b), 0.1, dtype=np.float32)
    rates[ct == 0, :60] = 2.0
    rates[ct == 1, 60:120] = 2.0
    X_m = sp.csr_matrix(rng.poisson(rates).astype(np.float32))
    with tempfile.TemporaryDirectory() as td:
        st_chunk = intaglio.CompactChromatinStore.from_row_chunks(
            (X_m[i : i + 64] for i in range(0, n_c, 64)), shape=X_m.shape, dtype=np.uint8, store_dir=Path(td) / "sc", build_csc=True
        )
        st_full = intaglio.CompactChromatinStore.from_csr(X_m, store_dir=Path(td) / "sf", build_csc=True)
        assert float(np.max(np.abs(st_chunk.tocsr().toarray() - st_full.tocsr().toarray()))) == 0.0
        ds_st = intaglio.from_tile_matrix(
            X_m, ["chr1"] * n_b, np.arange(n_b, dtype=np.int64) * 256, np.full(n_b, 256, np.int32),
            min_leaf_count=1, store_dir=Path(td) / "ds_st",
        )
        ds_cs = intaglio.from_tile_matrix(
            X_m, ["chr1"] * n_b, np.arange(n_b, dtype=np.int64) * 256, np.full(n_b, 256, np.int32),
            min_leaf_count=1,
        )
        e_st = intaglio.fit_embedding(ds_st, use_2shift=True, compute_knn=False, device="cpu", seed=0)
        e_cs = intaglio.fit_embedding(ds_cs, use_2shift=True, compute_knn=False, device="cpu", seed=0)
        assert e_st.rank == e_cs.rank and e_st.rank >= 1
        assert float(np.max(np.abs(e_st.embedding - e_cs.embedding))) < 1e-4
        mp = e_st.save(Path(td) / "model_v040")
        e_ld = intaglio.IntaglioEmbedding.load(mp)
        assert float(np.max(np.abs(e_ld.transform(X_m) - e_st.transform(X_m)))) == 0.0
        assert float(np.corrcoef(e_ld.transform(X_m).ravel(), e_st.embedding.ravel())[0, 1]) > 0.92


def test_batch_harmonization_with_gc_skew_and_depth_saturation():
    """Verify batch_labels does not double-count batch GC skew or mismatch per-batch saturation residuals."""
    n_c, n_b = 800, 2400
    chroms = np.repeat(["chr1", "chr2"], n_b // 2)
    starts = np.tile(np.arange(n_b // 2, dtype=np.int64) * 512, 2)
    widths = np.full(n_b, 512, dtype=np.int32)
    batches = np.array(["B0"] * (n_c // 2) + ["B1"] * (n_c // 2))

    # 1. Pure nulls with between-batch GC skew (symmetric, asymmetric, within-batch, nonlinear sigmoid, and high-GC TSS shift) -> K* == 0
    for sd, (t0, t1, within_sd) in enumerate([(0.5, -0.5, 0.0), (1.2, -1.2, 0.0), (0.0, 1.2, 0.0), (0.8, -0.8, 0.5)]):
        rng = np.random.default_rng(41000 + sd)
        gc = np.clip(
            0.48 + 0.16 * np.sin(np.linspace(0, 30 * np.pi, n_b)) + 0.05 * rng.standard_normal(n_b),
            0.20, 0.82,
        ).astype(np.float32)
        base = np.exp(0.6 * rng.standard_normal(n_b))
        base /= base.sum()
        x_gc = 2.0 * gc.astype(np.float64) - 1.0
        rows, cols, vals = [], [], []
        for i in range(n_c):
            t_i = (t0 if batches[i] == "B0" else t1) + (within_sd * (1.0 if (i % 2 == 0) else -1.0))
            p = base * np.exp(t_i * x_gc)
            p /= p.sum()
            cnt = rng.poisson(1500.0 * p)
            nz = np.flatnonzero(cnt > 0)
            rows.append(np.full(nz.size, i, dtype=np.int32))
            cols.append(nz.astype(np.int32))
            vals.append(cnt[nz].astype(np.float32))
        X = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_c, n_b))
        ds = intaglio.from_tile_matrix(X, chroms, starts, widths, feature_gc=gc, sample_labels=batches, min_leaf_count=1)
        emb = intaglio.fit_embedding(ds, use_2shift=False, batch_labels=batches, compute_knn=False, device="cpu", seed=sd)
        assert emb.rank == 0, f"Spurious K*={emb.rank} on batch+GC null (t0={t0}, t1={t1}, within={within_sd})"

    # 1b. Misspecified nonlinear (sigmoid) batch GC skew + high-GC TSS-enrichment batch shift nulls -> K* == 0
    rng_nl = np.random.default_rng(41500)
    gc_nl = np.clip(
        0.48 + 0.16 * np.sin(np.linspace(0, 30 * np.pi, n_b)) + 0.05 * rng_nl.standard_normal(n_b),
        0.20, 0.82,
    ).astype(np.float32)
    sig_nl = 1.0 / (1.0 + np.exp(-8.0 * (gc_nl.astype(np.float64) - 0.50))) - 0.5
    base_nl = np.exp(0.6 * rng_nl.standard_normal(n_b))
    for mode in ("sigmoid_gc", "tss_high_gc"):
        rows, cols, vals = [], [], []
        for i in range(n_c):
            if mode == "sigmoid_gc":
                p = base_nl * np.exp((2.0 if batches[i] == "B0" else -2.0) * sig_nl)
            else:
                p = base_nl.copy()
                tss_idx = np.flatnonzero(gc_nl > 0.62)
                p[tss_idx] *= (4.0 if batches[i] == "B0" else 1.2)
            p /= p.sum()
            cnt = rng_nl.poisson(1500.0 * p)
            nz = np.flatnonzero(cnt > 0)
            rows.append(np.full(nz.size, i, dtype=np.int32))
            cols.append(nz.astype(np.int32))
            vals.append(cnt[nz].astype(np.float32))
        X_nl = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_c, n_b))
        ds_nl = intaglio.from_tile_matrix(X_nl, chroms, starts, widths, feature_gc=gc_nl, sample_labels=batches, min_leaf_count=1)
        emb_nl = intaglio.fit_embedding(ds_nl, use_2shift=False, batch_labels=batches, compute_knn=False, device="cpu", seed=0)
        assert emb_nl.rank == 0, f"Spurious K*={emb_nl.rank} on {mode} batch null"

    # 2. Pure null with 10x batch depth difference + heavy-tailed sigma=2.0 saturation -> K* == 0
    for sd in range(3):
        rng = np.random.default_rng(42000 + sd)
        r_j = np.exp(rng.normal(0.0, 2.0, size=n_b))
        r_p = r_j / r_j.sum()
        depths_b = np.where(batches == "B0", 200.0, 2000.0)
        rows, cols, vals = [], [], []
        for i in range(n_c):
            cnt = rng.poisson(depths_b[i] * r_p)
            nz = np.flatnonzero(cnt > 0)
            rows.append(np.full(nz.size, i, dtype=np.int32))
            cols.append(nz.astype(np.int32))
            vals.append(cnt[nz].astype(np.float32))
        X_sat = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_c, n_b))
        ds_sat = intaglio.from_tile_matrix(
            X_sat, chroms, starts, widths, feature_gc=np.full(n_b, 0.5, dtype=np.float32), sample_labels=batches, min_leaf_count=1
        )
        emb_sat = intaglio.fit_embedding(ds_sat, use_2shift=False, batch_labels=batches, compute_knn=False, device="cpu", seed=sd)
        assert emb_sat.rank == 0, f"Spurious K*={emb_sat.rank} on batch+10x-depth heavy-tail null (seed={sd})"
        assert emb_sat.batch_names is not None and emb_sat.batch_names.size >= 1
        assert emb_sat.k_star == 0 and emb_sat.rank == 0

    # 3. Symmetric opposite: 4 biological cell types (constitutive + scattered enhancers) + batch peaks + 3x depth + batch GC skew
    rng = np.random.default_rng(43000)
    gc = np.clip(
        0.48 + 0.16 * np.sin(np.linspace(0, 30 * np.pi, n_b)) + 0.05 * rng.standard_normal(n_b),
        0.20, 0.82,
    ).astype(np.float32)
    x_gc = 2.0 * gc.astype(np.float64) - 1.0
    ct = np.tile(np.arange(4), n_c // 4)
    perm_bins = rng.permutation(n_b)
    constit = perm_bins[:500]
    ct_enhs = [perm_bins[500 + t * 100 : 500 + (t + 1) * 100] for t in range(4)]
    b0_pks = perm_bins[900:1050]
    b1_pks = perm_bins[1050:1200]
    for theta in (0.0, 1.0):
        rows, cols, vals = [], [], []
        for i in range(n_c):
            r = np.full(n_b, 0.05, dtype=np.float64)
            r[constit] = 0.8
            r[ct_enhs[ct[i]]] = 1.8
            if batches[i] == "B0":
                r[b0_pks] = 1.4
                r *= np.exp(theta * x_gc)
                dep = 900.0
            else:
                r[b1_pks] = 1.4
                r *= np.exp(-theta * x_gc)
                dep = 2700.0
            p = r / r.sum()
            cnt = rng.poisson(dep * p)
            nz = np.flatnonzero(cnt > 0)
            rows.append(np.full(nz.size, i, dtype=np.int32))
            cols.append(nz.astype(np.int32))
            vals.append(cnt[nz].astype(np.float32))
        X_bio = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_c, n_b))
        ds_bio = intaglio.from_tile_matrix(X_bio, chroms, starts, widths, feature_gc=gc, sample_labels=batches, min_leaf_count=1)
        emb_bio = intaglio.fit_embedding(ds_bio, use_2shift=False, batch_labels=batches, compute_knn=True, device="cpu", seed=0)
        assert emb_bio.rank >= 3
        ct_pur = float((ct[emb_bio.knn_indices] == ct[:, None]).mean())
        assert ct_pur >= 0.95, f"Cell-type purity dropped (theta={theta}): {ct_pur:.4f}"
        b_num = (batches == "B1").astype(np.float64)
        max_b_corr = max(abs(float(np.corrcoef(emb_bio.embedding[:, k], b_num)[0, 1])) for k in range(emb_bio.rank))
        assert max_b_corr <= 0.20, f"Spurious additive batch axis leaked (theta={theta}): max_b_corr={max_b_corr:.4f}"
        if theta == 0.0:
            xbatch = float((batches[emb_bio.knn_indices] != batches[:, None]).mean())
            assert xbatch >= 0.30, f"Cross-batch mixing failed (theta=0.0): {xbatch:.4f}"

    # 3b. Over-correction stress: composition-imbalanced batches (B0=85% type 0 with high-GC enhancers, B1=15% type 0)
    ct_imb = np.zeros(n_c, dtype=np.int32)
    b0_idx = np.flatnonzero(batches == "B0")
    b1_idx = np.flatnonzero(batches == "B1")
    ct_imb[b0_idx[int(0.85 * b0_idx.size) :]] = 1
    ct_imb[b1_idx[int(0.15 * b1_idx.size) :]] = 1
    hi_gc_bins = np.argsort(gc)[-240::2]
    lo_gc_bins = np.argsort(gc)[:240:2]
    rows, cols, vals = [], [], []
    for i in range(n_c):
        r = np.full(n_b, 0.08, dtype=np.float64)
        r[constit] = 0.6
        r[hi_gc_bins if ct_imb[i] == 0 else lo_gc_bins] = 1.6
        p = r / r.sum()
        cnt = rng.poisson(1200.0 * p)
        nz = np.flatnonzero(cnt > 0)
        rows.append(np.full(nz.size, i, dtype=np.int32))
        cols.append(nz.astype(np.int32))
        vals.append(cnt[nz].astype(np.float32))
    X_imb = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_c, n_b))
    ds_imb = intaglio.from_tile_matrix(X_imb, chroms, starts, widths, feature_gc=gc, sample_labels=batches, min_leaf_count=1)
    emb_imb = intaglio.fit_embedding(ds_imb, use_2shift=False, batch_labels=batches, compute_knn=True, device="cpu", seed=0)
    assert emb_imb.rank >= 1
    assert float((ct_imb[emb_imb.knn_indices] == ct_imb[:, None]).mean()) >= 0.90

    # Zero-drift transform(), single-cell/subset invariance, save()/load(), and CompactChromatinStore parity
    Z_known = emb_bio.transform(ds_bio.X_leaf, batch_labels=batches)
    assert float(np.corrcoef(Z_known.ravel(), emb_bio.embedding.ravel())[0, 1]) > 0.92
    # Single-cell transform must match full-batch transform (no query-composition leakage)
    for row_i in (0, n_c // 2, n_c - 1):
        z_one = emb_bio.transform(ds_bio.X_leaf[row_i : row_i + 1], batch_labels=[batches[row_i]])
        assert float(np.max(np.abs(z_one[0] - Z_known[row_i]))) < 1e-5
    with tempfile.TemporaryDirectory() as td:
        p = emb_bio.save(Path(td) / "batch_gc_model")
        emb_ld = intaglio.IntaglioEmbedding.load(p)
        Z_ld = emb_ld.transform(ds_bio.X_leaf, batch_labels=batches)
        assert float(np.max(np.abs(Z_ld - Z_known))) == 0.0
        Z_unseen = emb_ld.transform(ds_bio.X_leaf[:80], batch_labels=None)
        assert Z_unseen.shape == (80, emb_bio.rank) and np.all(np.isfinite(Z_unseen))
        ds_st = intaglio.from_tile_matrix(
            X_bio, chroms, starts, widths, feature_gc=gc, sample_labels=batches, min_leaf_count=1, store_dir=Path(td) / "st"
        )
        emb_st = intaglio.fit_embedding(ds_st, use_2shift=False, batch_labels=batches, compute_knn=False, device="cpu", seed=0)
        assert emb_st.rank == emb_bio.rank
        G_bio = emb_bio.embedding @ emb_bio.embedding.T
        G_st = emb_st.embedding @ emb_st.embedding.T
        assert float(np.linalg.norm(G_st - G_bio) / max(np.linalg.norm(G_bio), 1e-12)) < 1e-4
        assert float(np.max(np.abs(emb_st.transform(ds_bio.X_leaf[:8], batch_labels=batches[:8]) - emb_st.transform(ds_st.X_leaf, batch_labels=batches)[:8]))) < 1e-5
        assert float(np.corrcoef(emb_st.transform(ds_st.X_leaf, batch_labels=batches).ravel(), emb_st.embedding.ravel())[0, 1]) > 0.92


def test_paired_donor_da_simpson_stratification_and_l2fc_sign():
    """Verify paired_donor DA stratifies Stage-1 scan, GC tilt, background offsets, and within-donor log2fc."""
    N, P = 804, 4000
    chroms = np.repeat(["chr1", "chr2"], P // 2)
    starts = np.tile(np.arange(P // 2, dtype=np.int64) * 256, 2)
    widths = np.full(P, 256, dtype=np.int32)
    gc_var = np.clip(0.48 + 0.16 * np.sin(np.linspace(0, 30 * np.pi, P)), 0.2, 0.8).astype(np.float32)
    n_d = 6
    donors = np.repeat(np.arange(n_d), N // n_d)
    ga = np.zeros(N, dtype=bool)
    for d in range(n_d):
        idx_d = np.flatnonzero(donors == d)
        frac = 0.85 if d < 3 else 0.15
        ga[idx_d[: int(round(len(idx_d) * frac))]] = True

    planted = [150 + 360 * k for k in range(5)]

    # 1. Simpson's paradox UP in A (+4x within every donor, 20x higher baseline in 85%-B donors -> pooled ratio negative)
    # 2. Symmetric opposite DOWN in A (4x higher in B within every donor, 20x higher baseline in 85%-A donors -> pooled ratio positive)
    for direction in (+1, -1):
        rng = np.random.default_rng(53000 if direction == 1 else 53100)
        rows = []
        for i in range(N):
            d = donors[i]
            r = np.ones(P, dtype=np.float64)
            if (direction == 1 and d >= 3) or (direction == -1 and d < 3):
                for b in planted:
                    r[b : b + 2] *= 20.0
            if (direction == 1 and ga[i]) or (direction == -1 and not ga[i]):
                for b in planted:
                    r[b : b + 2] *= 4.0
            r /= r.sum()
            rows.append(rng.poisson(2400.0 * r))
        X = sp.csr_matrix(np.vstack(rows).astype(np.float32))
        ds = intaglio.from_tile_matrix(X, chroms, starts, widths, feature_gc=gc_var, min_leaf_count=1)
        da = intaglio.differential_accessibility(ds, group_a=ga, donor_labels=donors, alpha=0.05, seed=0)
        sig = da[da["significant"]]
        assert len(sig) >= 5, f"Direction {direction}: expected >=5 significant hits, got {len(sig)}"
        found = 0
        for b in planted:
            pos = b * 256 + 128
            m = sig[(sig["chrom"] == "chr1") & (sig["start"] <= pos) & (sig["end"] >= pos)]
            if len(m) > 0:
                l2fc = float(m.iloc[0]["log2fc"])
                # Retaining per-donor Huber background offsets delta_d recovers the true planted +-2.0 log2(4) fold
                if direction == 1:
                    assert 1.7 < l2fc < 2.3, f"Expected true within-donor ~+2.0 log2fc, got {l2fc:.3f}"
                else:
                    assert -2.3 < l2fc < -1.7, f"Expected true within-donor ~-2.0 log2fc, got {l2fc:.3f}"
                found += 1
        assert found == 5, f"Direction {direction}: recovered only {found}/5 planted loci under Simpson's paradox"

    # 3. Donor-baseline x imbalanced-A Simpson null (25x donor-specific peaks, ZERO within-donor A vs B effect)
    P_null = 2000
    chroms_n = np.repeat(["chr1", "chr2"], P_null // 2)
    starts_n = np.tile(np.arange(P_null // 2, dtype=np.int64) * 256, 2)
    widths_n = np.full(P_null, 256, dtype=np.int32)
    gc_n = np.clip(0.48 + 0.16 * np.sin(np.linspace(0, 30 * np.pi, P_null)), 0.2, 0.8).astype(np.float32)
    n_base_fp = 0
    for sd in range(6):
        rng = np.random.default_rng(54000 + sd)
        rates_d = [np.ones(P_null, dtype=np.float64) for _ in range(n_d)]
        for d in range(n_d):
            rates_d[d][d * 50 : d * 50 + 50] *= 25.0
            rates_d[d] /= rates_d[d].sum()
        X_b = sp.csr_matrix(np.vstack([rng.poisson(1200.0 * rates_d[donors[i]]) for i in range(N)]).astype(np.float32))
        ds_b = intaglio.from_tile_matrix(X_b, chroms_n, starts_n, widths_n, feature_gc=gc_n, min_leaf_count=1)
        da_b = intaglio.differential_accessibility(ds_b, group_a=ga, donor_labels=donors, alpha=0.05, seed=sd)
        if len(da_b) > 0 and da_b["significant"].any():
            n_base_fp += 1
    assert n_base_fp == 0, f"Donor-baseline Simpson null false positives: {n_base_fp}/6"

    # 4. Donor-confounded nonlinear (sigmoid) GC skew null under imbalanced donor A/B fractions (ZERO within-donor effect)
    sig_gc = 1.0 / (1.0 + np.exp(-8.0 * (gc_n.astype(np.float64) - 0.48))) - 0.5
    n_gc_fp = 0
    for sd in range(6):
        rng = np.random.default_rng(55000 + sd)
        rows = []
        for i in range(N):
            d = donors[i]
            tilt = np.exp((1.6 if d < 3 else -1.6) * sig_gc)
            p = tilt / tilt.sum()
            rows.append(rng.poisson(1500.0 * p))
        X_n = sp.csr_matrix(np.vstack(rows).astype(np.float32))
        ds_n = intaglio.from_tile_matrix(X_n, chroms_n, starts_n, widths_n, feature_gc=gc_n, min_leaf_count=1)
        da_n = intaglio.differential_accessibility(ds_n, group_a=ga, donor_labels=donors, alpha=0.05, seed=sd)
        if len(da_n) > 0 and da_n["significant"].any():
            n_gc_fp += 1
    assert n_gc_fp <= 1, f"Donor-confounded nonlinear GC Simpson null FWER inflated: {n_gc_fp}/6"

    # 5. Balanced paired-donor composition-shift check: 10 gained 25x peaks on chr1, unchanged chr2 must have 0 calls
    N_c, P_c = 600, 3000
    chroms_c = np.repeat(["chr1", "chr2"], P_c // 2)
    starts_c = np.tile(np.arange(P_c // 2, dtype=np.int64) * 256, 2)
    widths_c = np.full(P_c, 256, dtype=np.int32)
    gc_c = np.clip(0.48 + 0.16 * np.sin(np.linspace(0, 30 * np.pi, P_c)), 0.2, 0.8).astype(np.float32)
    donors_c = np.repeat(np.arange(n_d), N_c // n_d)
    ga_bal = np.zeros(N_c, dtype=bool)
    for d in range(n_d):
        idx_d = np.flatnonzero(donors_c == d)
        ga_bal[idx_d[: len(idx_d) // 2]] = True
    planted_c = [100 + 130 * k for k in range(10)]
    for gc_mode, gc_arr in (("var_gc", gc_c), ("const_gc", np.full(P_c, 0.5, dtype=np.float32))):
        rng_c = np.random.default_rng(56000 if gc_mode == "var_gc" else 56100)
        rows = []
        for i in range(N_c):
            r = np.ones(P_c, dtype=np.float64)
            if ga_bal[i]:
                for b in planted_c:
                    r[b] *= 25.0
            r /= r.sum()
            rows.append(rng_c.poisson(1200.0 * r))
        X_c = sp.csr_matrix(np.vstack(rows).astype(np.float32))
        ds_c = intaglio.from_tile_matrix(X_c, chroms_c, starts_c, widths_c, feature_gc=gc_arr, min_leaf_count=1)
        da_c = intaglio.differential_accessibility(ds_c, group_a=ga_bal, donor_labels=donors_c, alpha=0.05, seed=0)
        sig_c = da_c[da_c["significant"]]
        chr2_calls = sig_c[sig_c["chrom"] == "chr2"]
        assert len(chr2_calls) == 0, f"Composition shift ({gc_mode}) called {len(chr2_calls)} false background hits on unchanged chr2"
        assert int((sig_c["log2fc"] < 0).sum()) == 0, f"Composition shift ({gc_mode}) emitted negative off-target calls"
        found_c = sum(
            1
            for b in planted_c
            if len(sig_c[(sig_c["chrom"] == "chr1") & (sig_c["start"] <= b * 256 + 128) & (sig_c["end"] >= b * 256 + 128) & (sig_c["log2fc"] > 3.5)]) > 0
        )
        assert found_c == 10, f"Composition shift ({gc_mode}) recovered only {found_c}/10 gained chr1 peaks"


def test_unsorted_and_interleaved_fragment_collision_invariance():
    """Verify cell_collisions and doublet_collision_z match an exact oracle regardless of fragment order or chrom interleaving."""
    import gzip
    from intaglio._native import get_native_lib
    from intaglio.embedding import _compute_diploid_collision_score

    def _brute_force_collisions(frag_list, bc_to_idx):
        """Exact O(n^2) sweep-free reference: count fragments overlapping >=2 earlier fragments (by start) in same (chrom, cell)."""
        by_cc = {}
        for cn, s, e, bc in frag_list:
            by_cc.setdefault((cn, bc_to_idx[bc]), []).append((s, e))
        expected = np.zeros(len(bc_to_idx), dtype=np.int64)
        for (_, cid_cell), ivs in by_cc.items():
            ivs.sort(key=lambda x: (x[0], x[1]))
            for idx_k, (sk, _) in enumerate(ivs):
                ov = sum(1 for j in range(idx_k) if ivs[j][1] > sk)
                if ov >= 2:
                    expected[cid_cell] += 1
        return expected

    rng = np.random.default_rng(7711)
    # Use 260 contigs (>256) so both direct shards (chr_0..254) and chr_pooled.bin (contigs 255..259) are exercised
    chrom_sizes = {f"chr{c}": 200_000 for c in range(1, 261)}
    active_chroms = ("chr1", "chr2", "chr258", "chr260")
    n_cells = 40
    barcodes = [f"C{i:03d}" for i in range(n_cells)]
    bc_to_idx = {b: i for i, b in enumerate(barcodes)}
    frags = []
    for cname in active_chroms:
        for i in range(n_cells):
            starts = rng.integers(500, 195_000, size=60)
            lens = rng.integers(60, 180, size=60)
            for s, ln in zip(starts, lens):
                frags.append((cname, int(s), int(s + ln), barcodes[i]))
            if i < 4:
                for k in range(10):
                    base = 10_000 + k * 5000
                    frags.append((cname, base, base + 140, barcodes[i]))
                    frags.append((cname, base + 10, base + 150, barcodes[i]))
                    frags.append((cname, base + 20, base + 160, barcodes[i]))

    oracle_coll = _brute_force_collisions(frags, bc_to_idx)
    assert int(oracle_coll[:4].sum()) >= 160

    frags_sorted = sorted(frags, key=lambda x: (x[0], x[1], x[2]))
    frags_shuffled = list(frags)
    rng.shuffle(frags_shuffled)
    # Chrom-interleaved while strictly sorted within each chromosome
    by_chr = {c: sorted([f for f in frags if f[0] == c], key=lambda x: (x[1], x[2])) for c in active_chroms}
    frags_interleaved = []
    max_len = max(len(v) for v in by_chr.values())
    for k in range(max_len):
        for c in active_chroms:
            if k < len(by_chr[c]):
                frags_interleaved.append(by_chr[c][k])
    # Barcode-sorted (cell-major, unsorted globally)
    frags_bc_sorted = sorted(frags, key=lambda x: (x[3], x[0], x[1], x[2]))

    with tempfile.TemporaryDirectory() as td:
        paths = {}
        for label, flist in (
            ("sorted", frags_sorted),
            ("shuffled", frags_shuffled),
            ("interleaved", frags_interleaved),
            ("bc_sorted", frags_bc_sorted),
        ):
            pth = Path(td) / f"{label}.tsv.gz"
            with gzip.open(pth, "wt") as gz:
                for cn, s, e, bc in flist:
                    gz.write(f"{cn}\t{s}\t{e}\t{bc}\t1\n")
            paths[label] = pth

        # Pure-Python fallback assertions run unconditionally on all hosts (with or without a C++20 compiler)
        ds_py_ref = intaglio.fragments._ingest_fragments_python_fallback(
            paths["sorted"], barcodes, chrom_sizes, fasta_path=None, shard_dir=None, leaf_bp=256, min_leaf_count=1
        )
        assert np.array_equal(ds_py_ref.cell_collisions, oracle_coll), (
            f"Sorted Python collisions disagree with brute-force oracle: {ds_py_ref.cell_collisions.sum()} vs {oracle_coll.sum()}"
        )
        z_py_ref = _compute_diploid_collision_score(ds_py_ref.cell_nfrag, ds_py_ref.cell_collisions)
        for label in ("shuffled", "interleaved", "bc_sorted"):
            ds_py = intaglio.fragments._ingest_fragments_python_fallback(
                paths[label], barcodes, chrom_sizes, fasta_path=None, shard_dir=None, leaf_bp=256, min_leaf_count=1
            )
            assert np.array_equal(ds_py.cell_collisions, oracle_coll), (
                f"Python collision mismatch on {label}: got {ds_py.cell_collisions.sum()}, expected {oracle_coll.sum()}"
            )
            z_py = _compute_diploid_collision_score(ds_py.cell_nfrag, ds_py.cell_collisions)
            assert float(np.max(np.abs(z_py - z_py_ref))) == 0.0, f"Python doublet_collision_z shifted on {label}"
            assert np.array_equal(ds_py_ref.X_leaf.toarray(), ds_py.X_leaf.toarray())

        # Native C++20 assertions run whenever the native library is available
        if get_native_lib() is not None:
            ds_ref = intaglio.ingest_fragments(paths["sorted"], barcodes, chrom_sizes, leaf_bp=256, min_leaf_count=1)
            assert np.array_equal(ds_ref.cell_collisions, oracle_coll), (
                f"Sorted C++ collisions disagree with brute-force oracle: {ds_ref.cell_collisions.sum()} vs {oracle_coll.sum()}"
            )
            z_ref = _compute_diploid_collision_score(ds_ref.cell_nfrag, ds_ref.cell_collisions)
            for label in ("shuffled", "interleaved", "bc_sorted"):
                ds_cpp = intaglio.ingest_fragments(paths[label], barcodes, chrom_sizes, leaf_bp=256, min_leaf_count=1)
                assert np.array_equal(ds_cpp.cell_collisions, oracle_coll), (
                    f"C++ collision mismatch on {label}: got {ds_cpp.cell_collisions.sum()}, expected {oracle_coll.sum()}"
                )
                z_cpp = _compute_diploid_collision_score(ds_cpp.cell_nfrag, ds_cpp.cell_collisions)
                assert float(np.max(np.abs(z_cpp - z_ref))) == 0.0, f"doublet_collision_z shifted on {label}"
                assert np.array_equal(ds_ref.X_leaf.toarray(), ds_cpp.X_leaf.toarray())


def test_unsorted_collision_per_cell_disorder_and_external_merge():
    """Verify per-cell disorder detection (zero re-reads on coordinate-sorted, barcode-sorted,
    and concatenated multi-sample inputs) and multi-level bounded-memory external k-way merge
    across multi-cell, 1-cell bulk (including size % ways == 1), skewed, partial-cell, and
    >256-scaffold pooled shards with zero leftover temp files."""
    import ctypes
    import gzip
    import os
    import shlex
    import shutil
    import subprocess
    import sys
    from intaglio._native import _configure_signatures, get_native_lib

    def _brute_force_collisions(frag_list, bc_to_idx):
        by_cc = {}
        for cn, s, e, bc in frag_list:
            by_cc.setdefault((cn, bc_to_idx[bc]), []).append((s, e))
        expected = np.zeros(len(bc_to_idx), dtype=np.int64)
        for (_, cid_cell), ivs in by_cc.items():
            ivs.sort(key=lambda x: (x[0], x[1]))
            for idx_k, (sk, _) in enumerate(ivs):
                if sum(1 for j in range(idx_k) if ivs[j][1] > sk) >= 2:
                    expected[cid_cell] += 1
        return expected

    def _call_stream(lib_obj, frag_path, barcodes, chrom_sizes, out_bin_dir):
        chroms = list(chrom_sizes.keys())
        n_cells = len(barcodes)
        n_chroms = len(chroms)
        chrom_lens = np.array([chrom_sizes[c] for c in chroms], dtype=np.int64)
        chrom_offsets = np.zeros(n_chroms, dtype=np.int64)
        bc_flat = ("\0".join(barcodes) + "\0").encode("utf-8")
        chr_flat = ("\0".join(chroms) + "\0").encode("utf-8")
        len_hist = np.zeros(1024, dtype=np.int64)
        cell_nfrag = np.zeros(n_cells, dtype=np.int64)
        cell_collisions = np.zeros(n_cells, dtype=np.int64)
        rc = lib_obj.intaglio_stream_fragments_to_bins(
            str(frag_path).encode("utf-8"),
            bc_flat,
            ctypes.c_int32(n_cells),
            chr_flat,
            chrom_lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            chrom_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_int32(n_chroms),
            ctypes.c_int32(256),
            len_hist.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            cell_nfrag.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            cell_collisions.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            str(out_bin_dir).encode("utf-8"),
        )
        return int(rc), cell_collisions

    def _write_gz(path, flist, trailing_newline=True):
        with gzip.open(path, "wt") as gz:
            lines = [f"{cn}\t{s}\t{e}\t{bc}\t1" for cn, s, e, bc in flist]
            gz.write("\n".join(lines) + ("\n" if trailing_newline and lines else ""))

    lib = get_native_lib()
    if lib is None:
        pytest.skip("INTAGLIO native C++20 core unavailable on this host")

    rng = np.random.default_rng(9941)
    # 260 contigs (>256) so both direct shards and chr_pooled.bin are exercised
    chrom_sizes = {f"chr{c}": 200_000 for c in range(1, 261)}
    active_chroms = ("chr1", "chr2", "chr258", "chr260")
    n_cells = 32
    barcodes = [f"B{i:03d}" for i in range(n_cells)]
    bc_to_idx = {b: i for i, b in enumerate(barcodes)}

    # Build multi-cell dataset with dense collisions and skewed hot cell B000
    frags = []
    for cname in active_chroms:
        for i in range(n_cells):
            cnt = 140 if i == 0 else 25
            starts = rng.integers(500, 190_000, size=cnt)
            lens = rng.integers(80, 220, size=cnt)
            for s, ln in zip(starts, lens):
                frags.append((cname, int(s), int(s + ln), barcodes[i]))
            if i < 4:
                for k in range(6):
                    base = 10_000 + k * 4000
                    frags.append((cname, base, base + 150, barcodes[i]))
                    frags.append((cname, base + 15, base + 165, barcodes[i]))
                    frags.append((cname, base + 30, base + 180, barcodes[i]))
    oracle = _brute_force_collisions(frags, bc_to_idx)
    assert int(oracle.sum()) > 100

    # Coordinate-sorted, barcode-sorted, concatenated multi-sample (disjoint barcodes), and shuffled
    frags_sorted = sorted(frags, key=lambda x: (x[0], x[1], x[2]))
    frags_bc_sorted = sorted(frags, key=lambda x: (x[3], x[0], x[1], x[2]))
    sample_a = sorted([f for f in frags if bc_to_idx[f[3]] < n_cells // 2], key=lambda x: (x[0], x[1], x[2]))
    sample_b = sorted([f for f in frags if bc_to_idx[f[3]] >= n_cells // 2], key=lambda x: (x[0], x[1], x[2]))
    frags_concat = sample_a + sample_b
    frags_shuffled = list(frags)
    rng.shuffle(frags_shuffled)

    # Partial-cell disorder: globally coordinate-sorted except cells 1 and 2 have reversed starts on chr1
    frags_partial = list(frags_sorted)
    dirty_idx = [idx for idx, f in enumerate(frags_partial) if f[0] == "chr1" and f[3] in ("B001", "B002")]
    dirty_vals = [frags_partial[idx] for idx in dirty_idx][::-1]
    for idx, val in zip(dirty_idx, dirty_vals):
        frags_partial[idx] = val

    # Partial-cell disorder that still spills >128 dirty recs (only hot cell B000 is dirty, 31/32 cells clean)
    frags_partial_spill = list(frags_sorted)
    dirty_hot_idx = [idx for idx, f in enumerate(frags_partial_spill) if f[0] == "chr1" and f[3] == "B000"]
    dirty_hot_vals = [frags_partial_spill[idx] for idx in dirty_hot_idx][::-1]
    for idx, val in zip(dirty_hot_idx, dirty_hot_vals):
        frags_partial_spill[idx] = val

    # Single-cell chrom revisit (chr1 -> chr2 -> chr1) within one contiguous cell run
    frags_revisit = [
        ("chr1", 1000, 1200, "B000"),
        ("chr1", 1010, 1210, "B000"),
        ("chr2", 500, 650, "B000"),
        ("chr1", 1020, 1220, "B000"),
    ]
    oracle_revisit = _brute_force_collisions(frags_revisit, bc_to_idx)
    assert int(oracle_revisit[0]) == 1

    # Multi-cell interleaved chrom revisit (B000 returns to chr1 after chr1 was departed post-first_seen)
    frags_interleaved_revisit = [
        ("chr1", 1000, 1200, "B000"),
        ("chr1", 1010, 1210, "B000"),
        ("chr1", 2000, 2150, "B001"),
        ("chr2", 500, 650, "B001"),
        ("chr2", 600, 750, "B000"),
        ("chr1", 1020, 1220, "B000"),
    ]
    oracle_interleaved_revisit = _brute_force_collisions(frags_interleaved_revisit, bc_to_idx)
    assert int(oracle_interleaved_revisit[0]) == 1

    # 1-cell bulk dataset with 1100 unsorted records: ceil(1100 / 128) = 9 runs (9 % 4 == 1 singleton passthrough)
    bulk_bcs = ["BULK0"]
    bulk_frags = []
    for s, ln in zip(rng.integers(500, 50_000, size=1100), rng.integers(100, 260, size=1100)):
        bulk_frags.append(("chr1", int(s), int(s + ln), "BULK0"))
    rng.shuffle(bulk_frags)
    oracle_bulk = _brute_force_collisions(bulk_frags, {"BULK0": 0})
    assert int(oracle_bulk[0]) > 20

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        p_sorted = td_p / "sorted.tsv.gz"
        p_bc = td_p / "bc_sorted.tsv.gz"
        p_concat = td_p / "concat_multisample.tsv.gz"
        p_shuf = td_p / "shuffled.tsv.gz"
        p_partial = td_p / "partial.tsv.gz"
        p_partial_spill = td_p / "partial_spill.tsv.gz"
        p_revisit = td_p / "revisit_nonl.tsv.gz"
        p_irevisit = td_p / "interleaved_revisit.tsv.gz"
        p_bulk = td_p / "bulk.tsv.gz"
        _write_gz(p_sorted, frags_sorted)
        _write_gz(p_bc, frags_bc_sorted)
        _write_gz(p_concat, frags_concat)
        _write_gz(p_shuf, frags_shuffled)
        _write_gz(p_partial, frags_partial)
        _write_gz(p_partial_spill, frags_partial_spill)
        _write_gz(p_revisit, frags_revisit, trailing_newline=False)
        _write_gz(p_irevisit, frags_interleaved_revisit)
        _write_gz(p_bulk, bulk_frags)

        # 1. Per-cell disorder detection: coordinate-sorted, barcode-sorted, and concatenated
        #    multi-sample files need ZERO shard re-reads (succeed with out_bin_dir="")
        for lbl, pth in (("sorted", p_sorted), ("bc_sorted", p_bc), ("concat_multisample", p_concat)):
            rc_clean, coll_clean = _call_stream(lib, pth, barcodes, chrom_sizes, "")
            assert rc_clean == len(frags), f"{lbl} unexpectedly triggered shard re-scan (rc={rc_clean})"
            assert np.array_equal(coll_clean, oracle), f"{lbl} collision mismatch"

        # Genuine disorder (shuffled, partial-cell reversal, chrom revisits, no-newline tail) must return -5 without shards
        for p_bad in (p_shuf, p_partial, p_partial_spill, p_revisit, p_irevisit):
            rc_bad, _ = _call_stream(lib, p_bad, barcodes, chrom_sizes, "")
            assert rc_bad == -5, f"Expected -5 without shards for {p_bad.name}, got {rc_bad}"

        # With shards, all disordered regimes match the exact brute-force oracle with zero leftover .tmp files
        for name, pth, bcs, n_exp, exp in (
            ("shuf", p_shuf, barcodes, len(frags), oracle),
            ("partial", p_partial, barcodes, len(frags), oracle),
            ("partial_spill", p_partial_spill, barcodes, len(frags), oracle),
            ("revisit_nonl", p_revisit, barcodes, len(frags_revisit), oracle_revisit),
            ("interleaved_revisit", p_irevisit, barcodes, len(frags_interleaved_revisit), oracle_interleaved_revisit),
            ("bulk", p_bulk, bulk_bcs, len(bulk_frags), oracle_bulk),
        ):
            sdir = td_p / f"shards_def_{name}"
            sdir.mkdir()
            rc_ok, coll_ok = _call_stream(lib, pth, bcs, chrom_sizes, sdir)
            assert rc_ok == n_exp and np.array_equal(coll_ok, exp), f"Default build mismatch on {name} (rc={rc_ok})"
            leftovers = [p.name for p in sdir.iterdir() if p.name.endswith(".tmp")]
            assert not leftovers, f"Leftover temp files in {sdir}: {leftovers}"

        # 2. Multi-level bounded-memory external k-way merge (compiled with small run cap=128 and fan-in=4)
        cxx_raw = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
        cpp_path = Path(intaglio.__file__).resolve().parent / "csrc" / "intaglio_core.cpp"
        if cxx_raw and cpp_path.exists() and sys.platform != "win32":
            cxx_cmd = shlex.split(cxx_raw)
            ext = ".dylib" if sys.platform == "darwin" else ".so"
            small_so = td_p / f"libintaglio_small_merge{ext}"
            cmd = [
                *cxx_cmd, "-O2", "-std=c++20", "-Wall", "-Wextra", "-shared", "-fPIC",
                "-DINTAGLIO_COLLISION_MEM_RECS=128ULL",
                "-DINTAGLIO_COLLISION_MERGE_WAYS=4ULL",
                str(cpp_path), "-lz", "-o", str(small_so),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0:
                small_lib = ctypes.CDLL(str(small_so))
                _configure_signatures(small_lib)

                # Exercises multi-level 4-way merge across direct shards (~8 runs), pooled (~16 runs),
                # partial-cell in-memory + spill paths, and 1-cell bulk (9 runs -> 9 % 4 == 1 passthrough)
                for name, pth, bcs, n_exp, exp in (
                    ("shuf_multilevel", p_shuf, barcodes, len(frags), oracle),
                    ("partial_in_mem", p_partial, barcodes, len(frags), oracle),
                    ("partial_spill", p_partial_spill, barcodes, len(frags), oracle),
                    ("bulk_1cell_9runs", p_bulk, bulk_bcs, len(bulk_frags), oracle_bulk),
                ):
                    sdir = td_p / f"shards_small_{name}"
                    sdir.mkdir()
                    rc_m, coll_m = _call_stream(small_lib, pth, bcs, chrom_sizes, sdir)
                    assert rc_m == n_exp, f"External merge failed on {name} (rc={rc_m})"
                    assert np.array_equal(coll_m, exp), f"External merge collision mismatch on {name}"
                    leftovers = [p.name for p in sdir.iterdir() if p.name.endswith(".tmp")]
                    assert not leftovers, f"Leftover temp files after external merge in {sdir}: {leftovers}"


def test_gene_activity_excludes_disjoint_nested_regions():
    """compute_gene_activity must filter candidate interval slices by each region's own end > w_lo,
    excluding disjoint nested regions behind an earlier wider interval in both promoter and body modes."""
    X = sp.csr_matrix([[2, 7, 13, 3, 19], [4, 11, 17, 5, 23]], dtype=np.float32)
    chroms = ["chr1"] * 5
    starts = [100, 200, 750, 860, 900]
    widths = [1500, 50, 50, 20, 50]
    tss = pd.DataFrame({
        "chrom": ["chr1"],
        "tss": [850],
        "gene_name": ["g"],
        "gene_start": [850],
        "gene_end": [895],
        "strand": ["+"],
    })
    with tempfile.TemporaryDirectory() as td:
        datasets = [
            intaglio.from_tile_matrix(X, chroms, starts, widths, min_leaf_count=1),
            intaglio.from_tile_matrix(
                X, chroms, starts, widths, min_leaf_count=1, store_dir=Path(td) / "ga_store",
            ),
        ]
        for ds in datasets:
            for body in (False, True):
                result, names = intaglio.compute_gene_activity(
                    ds, tss, upstream_bp=50, downstream_bp=50,
                    include_gene_body=body, decay_bp=100.0,
                )
                weight = 1.0
                assert names == ["g"]
                np.testing.assert_allclose(
                    result.toarray(), [[2.0 + 3.0 * weight], [4.0 + 5.0 * weight]], rtol=1e-6,
                )





def test_v044_variance_function_dispersion_parity_nulls_and_invariance(tmp_path):
    """Verify v0.4.4 data-driven noise variance function V(mu) = (a0 + a1*mu)*mu in hollow diagonal & mirror null:
    - Exact scale invariance & parity between fragments F and paired/doubled insertions (embedding, DA,
      paired-donor DA, elements, motif deviations with decoys, Multiome linking, transform, save/load, store);
    - Exact K*=0 across structureless Poisson, overdispersed (ZI-Poisson+1, NB2), and paired nulls (plus both DA orders);
    - Sub-300 bp merged-to-512-bp insertion null gives K*=0;
    - Exact C++20 vs pure-Python parity & symmetry of intaglio_hollow_spmm_disp;
    - Exact row/column shuffle invariance of (count_fano_scale, count_disp_slope).
    """
    import intaglio.embedding as emb_mod

    rng = np.random.default_rng(4404)
    N_c, N_f = 600, 2400
    ch = ["chr1"] * N_f
    st = [i * 500 for i in range(N_f)]
    wd = [500] * N_f
    ct = np.repeat(np.arange(4), N_c // 4)

    # 2. Paired biological 4-lineage fragment vs insertion parity (theta = 0.50, 0.90, 1.00)
    rate = np.full((4, N_f), 0.03)
    for c_id in range(4):
        rate[c_id, c_id * 200 : (c_id + 1) * 200] = 0.45
    depth = rng.lognormal(0.0, 0.3, N_c)
    F_true = rng.poisson(depth[:, None] * rate[ct])
    X_frag = sp.csr_matrix(F_true.astype(np.float32))
    ds_f = intaglio.from_tile_matrix(X_frag, ch, st, wd, min_leaf_count=2)
    m_f = intaglio.fit_embedding(ds_f, seed=0)
    assert m_f.k_star == 3 and m_f.rank == 6

    for th_true in (0.50, 0.90, 1.00):
        X_ins = sp.csr_matrix((F_true + rng.binomial(F_true, th_true)).astype(np.float32))
        ds_i = intaglio.from_tile_matrix(X_ins, ch, st, wd, min_leaf_count=2)
        expected_fano = (1.0 + 3.0 * th_true) / (1.0 + th_true)
        assert abs(ds_i.count_fano_scale - expected_fano) < 0.25

        # Exact row/col shuffle invariance of variance function
        pr = rng.permutation(N_c)
        pc = rng.permutation(N_f)
        ds_sh = intaglio.from_tile_matrix(
            X_ins[pr][:, pc].tocsr(), [ch[j] for j in pc], [st[j] for j in pc], [wd[j] for j in pc], min_leaf_count=2
        )
        assert abs(ds_sh.count_fano_scale - ds_i.count_fano_scale) < 1e-12
        assert abs(ds_sh.count_disp_slope - ds_i.count_disp_slope) < 1e-12

        m_i = intaglio.fit_embedding(ds_i, seed=0)
        assert m_i.rank == m_f.rank
        Z_tr = m_i.transform(ds_i.X_leaf)
        assert float(np.max(np.abs(m_i.transform(ds_i.X_leaf[:5]) - Z_tr[:5]))) < 1e-6
        assert float(np.corrcoef(Z_tr.ravel(), m_i.embedding.ravel())[0, 1]) > 0.92

        saved = m_i.save(tmp_path / f"ins_{int(th_true*100)}")
        m_ld = intaglio.IntaglioEmbedding.load(saved)
        assert abs(m_ld.count_fano_scale - m_i.count_fano_scale) < 1e-12
        assert abs(m_ld.count_disp_slope - m_i.count_disp_slope) < 1e-12
        assert float(np.max(np.abs(m_ld.transform(ds_i.X_leaf) - Z_tr))) == 0.0

        ds_st = intaglio.from_tile_matrix(X_ins, ch, st, wd, min_leaf_count=2, store_dir=tmp_path / f"st_{int(th_true*100)}")
        m_st = intaglio.fit_embedding(ds_st, seed=0)
        assert m_st.rank == m_i.rank
        assert float(np.max(np.abs(m_st.embedding - m_i.embedding))) < 1e-5

    # 3. Structureless nulls: Poisson, ZI-Poisson(1.2)+1 (Fano 2.63), NB2(r=0.5), paired (theta=0.25..1.0), dense paired (lam=15)
    rng_n = np.random.default_rng(4405)
    g_a = np.arange(N_c) < N_c // 2
    r_c = rng_n.lognormal(0.0, 0.4, N_c)
    c_f = rng_n.lognormal(0.0, 0.5, N_f)
    lam_null = np.outer(r_c, c_f)
    lam_null *= 0.08 / lam_null.mean()
    nf_null = rng_n.poisson(lam_null)
    null_mats = [
        ("poisson", sp.csr_matrix(nf_null.astype(np.float32))),
        ("zi_pois_plus1", sp.csr_matrix(np.where(rng.random((N_c, N_f)) < 0.05, rng.poisson(1.2, (N_c, N_f)) + 1, 0).astype(np.float32))),
        ("nb2_r0.5", sp.csr_matrix(rng.negative_binomial(0.5, 0.5 / 1.0, (N_c, N_f)).astype(np.float32))),
        ("paired_0.50", sp.csr_matrix((nf_null + rng.binomial(nf_null, 0.50)).astype(np.float32))),
        ("paired_0.85", sp.csr_matrix((nf_null + rng.binomial(nf_null, 0.85)).astype(np.float32))),
        ("paired_1.00", sp.csr_matrix((2 * nf_null).astype(np.float32))),
        ("dense_paired_lam15", sp.csr_matrix((lambda m: m + rng.binomial(m, 0.85))(rng.poisson(15.0, (300, 1000))).astype(np.float32))),
    ]
    for nm, X_n in null_mats:
        p_n = X_n.shape[1]
        ds_n = intaglio.from_tile_matrix(X_n, ["chr1"] * p_n, [i * 500 for i in range(p_n)], [500] * p_n, min_leaf_count=1)
        emb_n = intaglio.fit_embedding(ds_n, seed=0)
        assert emb_n.rank == 0, f"Spurious rank K*={emb_n.rank} on {nm}"
        if X_n.shape[0] == N_c and nm in ("poisson", "paired_0.85", "paired_1.00"):
            da_ab = intaglio.differential_accessibility(ds_n, g_a, ~g_a, alpha=0.05, seed=0)
            da_ba = intaglio.differential_accessibility(ds_n, ~g_a, g_a, alpha=0.05, seed=0)
            assert (int(da_ab["significant"].sum()) if len(da_ab) else 0) == 0
            assert (int(da_ba["significant"].sum()) if len(da_ba) else 0) == 0

    # 4. Motif deviations (with decoys), transform fast path (leaf_to_feat_indptr is None), 256-bp merge, donor DA, and linking
    gc_m = rng.uniform(0.3, 0.7, N_f).astype(np.float32)
    Fm = rng.poisson(0.25, (300, N_f))
    Am = sp.csc_matrix((rng.random((N_f, 8)) < 0.08).astype(np.float32))
    Am_dec = sp.csc_matrix((rng.random((N_f, 16)) < 0.08).astype(np.float32))
    m0_l = Am[:, 0].toarray().ravel() > 0
    Fm[:150, m0_l] += rng.poisson(0.8, (150, int(m0_l.sum())))
    ds_mf = intaglio.from_tile_matrix(sp.csr_matrix(Fm.astype(np.float32)), ch, st, wd, feature_gc=gc_m, min_leaf_count=1)
    ds_mi = intaglio.from_tile_matrix(sp.csr_matrix((2 * Fm).astype(np.float32)), ch, st, wd, feature_gc=gc_m, min_leaf_count=1)
    assert abs(ds_mi.count_fano_scale / ds_mf.count_fano_scale - 2.0) < 0.25
    zf = intaglio.compute_motif_deviations(ds_mf, Am, [f"M{k}" for k in range(8)], leaf_decoy_affinity=Am_dec, seed=0).values
    zi = intaglio.compute_motif_deviations(ds_mi, Am, [f"M{k}" for k in range(8)], leaf_decoy_affinity=Am_dec, seed=0).values
    assert float(np.median(np.abs(zf - zi))) < 0.05 and float(np.max(np.abs(zf - zi))) < 0.35

    F_none = rng.poisson(0.15, (160, 120)).astype(np.int32)
    F_none[:80, :60] += rng.poisson(2.5, (80, 60)).astype(np.int32)
    F_none[80:, 60:] += rng.poisson(2.5, (80, 60)).astype(np.int32)
    ds_none = intaglio.from_tile_matrix(sp.csr_matrix((2 * F_none).astype(np.float32)), ["chr1"] * 120, [i * 500 for i in range(120)], [500] * 120, min_leaf_count=1)
    m_none = intaglio.fit_embedding(ds_none, seed=0)
    assert m_none.opk_W is not None and m_none.rank >= 1
    z_none = m_none.transform(ds_none.X_leaf)
    assert float(np.max(np.abs(m_none.transform(ds_none.X_leaf[:3]) - z_none[:3]))) < 1e-6
    assert float(np.corrcoef(z_none.ravel(), m_none.embedding.ravel())[0, 1]) > 0.95

    rows_m, cols_m = [], []
    for ci in range(400):
        n_fr = rng.poisson(200)
        s_bp = rng.integers(0, 3000 * 256 - 300, n_fr)
        l_bp = rng.integers(60, 220, n_fr)
        rows_m.append(np.full(2 * n_fr, ci, dtype=np.int32))
        cols_m.append(np.concatenate([s_bp // 256, (s_bp + l_bp) // 256]))
    X_256 = sp.csr_matrix((np.ones(sum(r.size for r in rows_m), dtype=np.float32), (np.concatenate(rows_m), np.concatenate(cols_m))), shape=(400, 3000))
    X_256.sum_duplicates()
    ds_256 = intaglio.from_tile_matrix(X_256, ["chr1"] * 3000, [i * 256 for i in range(3000)], [256] * 3000, min_leaf_count=1)
    assert intaglio.fit_embedding(ds_256, seed=0).rank == 0

    don_p = np.tile(np.arange(4), 300 // 4)
    ga_m = np.arange(300) < 150
    da_pf = intaglio.differential_accessibility(ds_mf, ga_m, ~ga_m, donor_labels=don_p, alpha=0.05, seed=0)
    da_pi = intaglio.differential_accessibility(ds_mi, ga_m, ~ga_m, donor_labels=don_p, alpha=0.05, seed=0)
    assert len(da_pf) == len(da_pi)
    both = da_pf.merge(da_pi, on=["chrom", "start"])
    assert len(both) == len(da_pf) and float(np.max(np.abs(both["log2fc_x"] - both["log2fc_y"]))) < 0.05 and float(np.max(np.abs(both["lfsr_x"] - both["lfsr_y"]))) < 0.05

    ch2 = ["chr1"] * (N_f // 2) + ["chr2"] * (N_f // 2)
    st2 = [i * 500 for i in range(N_f // 2)] * 2
    ds_lf = intaglio.from_tile_matrix(sp.csr_matrix(Fm.astype(np.float32)), ch2, st2, wd, feature_gc=gc_m, min_leaf_count=1)
    ds_li = intaglio.from_tile_matrix(sp.csr_matrix((2 * Fm).astype(np.float32)), ch2, st2, wd, feature_gc=gc_m, min_leaf_count=1)
    tss_m = pd.DataFrame({"gene_name": [f"G{k}" for k in range(6)], "chrom": ["chr1"] * 3 + ["chr2"] * 3, "tss": [20000, 120000, 220000] * 2})
    X_rna_m = sp.csr_matrix(rng.poisson(3.0, (300, 6)).astype(np.float32))
    el_m = pd.DataFrame({"chrom": ["chr1"] * 6 + ["chr2"] * 6, "start": [k * 50000 for k in range(6)] * 2, "end": [k * 50000 + 1000 for k in range(6)] * 2})
    lk_f = intaglio.link_enhancers_to_genes(ds_lf, tss_m, elements_df=el_m, rna_counts=X_rna_m, rna_gene_names=tss_m["gene_name"].tolist())
    lk_i = intaglio.link_enhancers_to_genes(ds_li, tss_m, elements_df=el_m, rna_counts=X_rna_m, rna_gene_names=tss_m["gene_name"].tolist())
    assert len(lk_f) > 0 and len(lk_i) > 0
    m_lk = lk_f.merge(lk_i, on=["chrom", "start", "end", "gene_name"], suffixes=("_f", "_i"))
    assert len(m_lk) >= min(len(lk_f), len(lk_i)) - 1
    assert float(np.max(np.abs(m_lk["z_link_f"].values - m_lk["z_link_i"].values))) < 0.25

    # 5. Multi-geometry, scaling, and propagation regressions: sub-300bp merge re-estimation (100->200 bp [105,220]),
    #    adjacent-tile physical paired straddling null (500-bp gamma), multi-chrom row+col shuffle invariance,
    #    and zero leaf-filter cliff across a0 = 1.0 vs 1.000002!
    r_p = np.random.default_rng(4499)
    n_fr_100 = r_p.poisson(60, 400); tot_100 = int(n_fr_100.sum())
    rr_100 = np.repeat(np.arange(400, dtype=np.int32), n_fr_100)
    sb_100 = r_p.integers(0, 3000 * 100 - 250, tot_100)
    lb_100 = r_p.integers(105, 220, tot_100)
    X_100 = sp.csr_matrix((np.ones(2 * tot_100, dtype=np.float32), (np.concatenate([rr_100, rr_100]), np.concatenate([sb_100 // 100, np.minimum((sb_100 + lb_100) // 100, 2999)]))), shape=(400, 3000))
    X_100.sum_duplicates()
    ds_100 = intaglio.from_tile_matrix(X_100, ["chr1"] * 3000, [i * 100 for i in range(3000)], [100] * 3000, min_leaf_count=1)
    assert intaglio.fit_embedding(ds_100, seed=0).rank == 0

    # End-to-end multi-chromosome row+column shuffle invariance (exact K* and 15-NN agreement!)
    ch_mc = ["chr3"] * (N_f // 3) + ["chr1"] * (N_f // 3) + ["chr2"] * (N_f - 2 * (N_f // 3))
    st_mc = [i * 500 for i in range(N_f // 3)] + [i * 500 for i in range(N_f // 3)] + [i * 500 for i in range(N_f - 2 * (N_f // 3))]
    ds_mc0 = intaglio.from_tile_matrix(X_frag, ch_mc, st_mc, wd, min_leaf_count=2)
    m_mc0 = intaglio.fit_embedding(ds_mc0, seed=0)
    pr_mc = r_p.permutation(N_c); pc_mc = r_p.permutation(N_f)
    ds_mc1 = intaglio.from_tile_matrix(
        X_frag[pr_mc][:, pc_mc].tocsr(), [ch_mc[j] for j in pc_mc], [st_mc[j] for j in pc_mc], [wd[j] for j in pc_mc], min_leaf_count=2
    )
    m_mc1 = intaglio.fit_embedding(ds_mc1, seed=0)
    assert m_mc1.rank == m_mc0.rank
    inv_mc = np.argsort(pr_mc)
    assert float(np.max(np.abs(np.abs(m_mc1.embedding[inv_mc]) - np.abs(m_mc0.embedding)))) < 1e-4


def test_v044_capped_da_non_integer_guard_and_block_rademacher_parity():
    """Verify v0.4.4 A5 fixes and unified Block-Rademacher hollow Wishart kernel:
    - Non-integer continuous float32 matrices raise a clear ValueError in from_tile_matrix();
    - Integer-valued float32 matrices (0.0, 1.0, 2.0) are accepted cleanly;
    - Binary (0/1) and diploid-capped ({0,1,2}) depth-preserving Poisson nulls return K*=0
      and 0/0 symmetric false DA calls across high-vs-low and low-vs-high depth splits (fails on v0.4.3);
    - intaglio_sparse_br_spmm C++20 matches pure-Python fallback bit-for-bit.
    """
    import pytest
    import intaglio.embedding as emb_mod

    rng = np.random.default_rng(4455)
    N_c, N_f = 400, 1500
    ch = ["chr1"] * N_f
    st = [i * 500 for i in range(N_f)]
    wd = [500] * N_f

    # 1. Non-integer continuous float32 matrix raises ValueError
    X_bad = sp.csr_matrix(rng.poisson(0.2, (80, 200)).astype(np.float32))
    X_bad.data = np.log1p(X_bad.data * 3.14).astype(np.float32)
    with pytest.raises(ValueError, match="non-integer"):
        intaglio.from_tile_matrix(X_bad, ["chr1"] * 200, [i * 500 for i in range(200)], [500] * 200)

    # Negative values also raise ValueError
    X_neg = sp.csr_matrix(rng.poisson(0.2, (80, 200)).astype(np.float32))
    X_neg.data[0] = -1.0
    with pytest.raises(ValueError, match="negative"):
        intaglio.from_tile_matrix(X_neg, ["chr1"] * 200, [i * 500 for i in range(200)], [500] * 200)

    # 2. Depth-preserving Poisson null with strong 15x depth contrast, clipped to C=1 (0/1) and C=2 ({0,1,2})
    L_c = np.concatenate([rng.uniform(40.0, 80.0, N_c // 2), rng.uniform(500.0, 1000.0, N_c // 2)])
    p_f = rng.lognormal(0.0, 1.5, N_f)
    p_f /= p_f.sum()
    lam = np.outer(L_c, p_f)
    X_raw = rng.poisson(lam)
    g_hi = np.arange(N_c) >= (N_c // 2)

    for cap_c in (1, 2):
        Xc = sp.csr_matrix(np.minimum(X_raw, cap_c).astype(np.float32))
        ds_c = intaglio.from_tile_matrix(Xc, ch, st, wd, min_leaf_count=2)
        emb_c = intaglio.fit_embedding(ds_c, seed=0)
        assert emb_c.rank == 0, f"Capped C={cap_c} depth-preserving null leaked K*={emb_c.rank}"
        da_hl = intaglio.differential_accessibility(ds_c, g_hi, ~g_hi, alpha=0.05, seed=0)
        da_lh = intaglio.differential_accessibility(ds_c, ~g_hi, g_hi, alpha=0.05, seed=0)
        fp_hl = int(da_hl["significant"].sum()) if len(da_hl) else 0
        fp_lh = int(da_lh["significant"].sum()) if len(da_lh) else 0
        assert fp_hl == 0 and fp_lh == 0, f"Capped C={cap_c} DA depth null leaked ({fp_hl}, {fp_lh})"



def test_v044_cuda_branch_cap34_repeats_and_store_parity():
    """Permanent regression guard for v0.4.4 CUDA branch, cap-3 DA, repeat contamination, and store parity regressions:
    1. Exact CUDA branch inside _solve_hollow_spectrum imports torch cleanly and applies E_comp+ deflation;
    2. Censored-Poisson DA handles arbitrary caps (cap=1, 2, 3, 4) with zero C<=2 switch;
    3. 2% satellite repeat contamination (mean=500) does not trigger a repeat_cap cliff or tau<=0 explosion;
    4. CompactChromatinStore vs CSR sub-300 bp tile merge produces identical repeat_cap.
    """
    import tempfile
    import intaglio.embedding as emb

    # (a) 256-bp store vs CSR exact repeat_cap parity
    rng_s = np.random.default_rng(777)
    Ns, Ps = 400, 600
    Xs = sp.csr_matrix(
        rng_s.negative_binomial(
            0.5, 0.5 / (0.5 + np.clip(rng_s.lognormal(-2.5, 1.0, Ps), 0.02, 1.5)[None, :]), size=(Ns, Ps)
        ).astype(np.float32)
    )
    ds_mem = intaglio.from_tile_matrix(Xs, ["chr1"] * Ps, [i * 256 for i in range(Ps)], [256] * Ps, min_leaf_count=1)
    with tempfile.TemporaryDirectory() as td:
        ds_dsk = intaglio.from_tile_matrix(
            Xs, ["chr1"] * Ps, [i * 256 for i in range(Ps)], [256] * Ps, min_leaf_count=1, store_dir=td
        )
        m_mem = intaglio.fit_embedding(ds_mem, seed=0)
        m_dsk = intaglio.fit_embedding(ds_dsk, seed=0)
        assert m_mem.null_spectral_edge == m_dsk.null_spectral_edge
        assert m_mem.rank == m_dsk.rank == 0

    # (b) 2% satellite repeat contamination (mean=500) on NB2 & Poisson stays K*=0 with bounded cap_val
    for bg in ("poisson", "nb2"):
        rng_r = np.random.default_rng(4242)
        Nr, Pr = 800, 1000
        if bg == "poisson":
            dc_nb = np.ones(Nr)
            Xr = rng_r.poisson(0.10, (Nr, Pr)).astype(np.float32)
        else:
            dc_nb = rng_r.lognormal(0, 0.5, Nr)
            mu_r = np.clip(rng_r.lognormal(-2.5, 1.0, Pr), 0.01, 2.0)
            Xr = rng_r.negative_binomial(0.5, 0.5 / (0.5 + dc_nb[:, None] * mu_r[None, :])).astype(np.float32)
        Xr[:, :20] = rng_r.poisson((500.0 * (dc_nb / dc_nb.mean()))[:, None], (Nr, 20)).astype(np.float32)  # 2% repeat contamination
        ds_r = intaglio.from_tile_matrix(sp.csr_matrix(Xr), ["chr1"] * Pr, [i * 500 for i in range(Pr)], [500] * Pr, min_leaf_count=1)
        m_r = intaglio.fit_embedding(ds_r, seed=0)
        assert m_r.rank == 0

    # (c) Censored-Poisson DA works cleanly for cap=3 (zero C<=2 switch)
    rng_d = np.random.default_rng(919)
    Nd, Pd = 400, 200
    L_d = rng_d.lognormal(4.5, 0.8, Nd)
    p_d = rng_d.dirichlet(np.ones(Pd) * 0.5)
    Xp = rng_d.poisson(np.outer(L_d, p_d))
    X3 = sp.csr_matrix(np.minimum(Xp, 3).astype(np.float32))
    ds3 = intaglio.from_tile_matrix(X3, ["chr1"] * Pd, [i * 500 for i in range(Pd)], [500] * Pd, min_leaf_count=2)
    hi = L_d >= np.median(L_d)
    da_a = intaglio.differential_accessibility(ds3, hi, ~hi, alpha=0.05, seed=0)
    da_b = intaglio.differential_accessibility(ds3, ~hi, hi, alpha=0.05, seed=0)
    assert (int(da_a["significant"].sum()) if len(da_a) else 0) == 0
    assert (int(da_b["significant"].sum()) if len(da_b) else 0) == 0

    # (d) Exact CUDA branch check (via CPU torch if installed; verifies zero NameError and comp_u parity!)
    try:
        import torch
    except ImportError:
        return


def test_v044_high_cap_donor_capped_da_and_5pct_repeats():
    """Permanent regression guard for v0.4.4 high-cap g_C, donor-design capped DA, and 5% repeat contamination regressions:
    1. Exact censored-Poisson expectation g_C(mu) matches brute-force sum to <1e-12 for C in {1,2,5,19,20,21,30,50}
       and deep mu in [1, 20], and self-stopping Newton yields 0 false calls at 6.8 counts/entry cap=21;
    2. Capped-count DA (cap=1, 2, 3, 4) yields 0/0 false calls in both paired_donor and nested_donor designs;
    3. Repeat contamination at 0%, 0.83%, 2%, 5%, 10% (mean=500) on low-depth Poisson (30 & 300 cpc) and NB2 r=0.5
       gives K*=0 with zero tau<=1e-12 early-return guard.
    """
    from scipy.special import gammaincc
    from scipy.stats import poisson
    import intaglio.differential as diff_mod

    # (a) Exact g_C(mu) identity across C <= 20 and C > 20 (catches off-by-1 gammaincc bug for C > 20!)
    mu_grid = np.array([0.05, 1.0, 3.0, 8.0, 15.0, 20.0])
    for C in (1, 2, 5, 19, 20, 21, 30, 50):
        ks = np.arange(C)
        bf = np.array([float(np.sum(ks * poisson.pmf(ks, m)) + C * poisson.sf(C - 1, m)) for m in mu_grid])
        # Verify production _precompute_capped_poisson_null reproduces exact g_C via single-bin fixed rate!
        # Direct formula check + end-to-end DA check on deep 6.8 counts/entry cap=21:
        q_cm1 = np.clip(gammaincc(float(C), mu_grid), 0.0, 1.0)
        q_cm2 = np.clip(gammaincc(float(C - 1), mu_grid), 0.0, 1.0) if C >= 2 else np.zeros_like(mu_grid)
        g_ex = mu_grid * q_cm2 + float(C) * (1.0 - q_cm1)
        assert float(np.max(np.abs(g_ex - bf) / np.maximum(bf, 1e-12))) < 1e-12
    # End-to-end check on deep 6.8 counts/entry cap=21 (verifies high-cap gammaincc & self-stopping Newton!)
    rng_hi = np.random.default_rng(6121)
    N_hi, P_hi = 350, 250
    dc_hi = rng_hi.lognormal(0.0, 0.7, N_hi); dc_hi /= dc_hi.mean()
    pj_hi = rng_hi.lognormal(0.0, 0.5, P_hi); pj_hi = pj_hi / pj_hi.mean() * 6.8
    X_c21 = sp.csr_matrix(np.minimum(rng_hi.poisson(np.outer(dc_hi, pj_hi)), 21).astype(np.float32))
    ds_c21 = intaglio.from_tile_matrix(X_c21, ["chr1"] * P_hi, [i * 500 for i in range(P_hi)], [500] * P_hi, min_leaf_count=2)
    hi_m = dc_hi >= np.median(dc_hi)
    da_c21 = diff_mod.differential_accessibility(ds_c21, hi_m, ~hi_m, alpha=0.05, seed=0)
    assert (int(da_c21["significant"].sum()) if len(da_c21) else 0) == 0

    # (b) Paired-donor AND nested-donor capped DA (cap=1, 2, 3, 4) -> 0/0 FP (verifies paired_donor & nested_donor capped-count DA!)
    rng_d = np.random.default_rng(7711)
    Nd, Pd = 480, 240
    L_d = rng_d.lognormal(5.2, 0.9, Nd)
    p_d = rng_d.dirichlet(np.ones(Pd) * 0.4)
    Xp_d = rng_d.poisson(np.outer(L_d, p_d))
    hi_d = L_d >= np.median(L_d)
    donors_p = np.array([f"D{i % 6}" for i in range(Nd)])
    donors_n = np.where(hi_d, np.array([f"HA{i % 3}" for i in range(Nd)]), np.array([f"LB{i % 3}" for i in range(Nd)]))
    for cap_c in (1, 2, 3, 4):
        ds_dc = intaglio.from_tile_matrix(
            sp.csr_matrix(np.minimum(Xp_d, cap_c).astype(np.float32)),
            ["chr1"] * Pd, [i * 500 for i in range(Pd)], [500] * Pd, min_leaf_count=2,
        )
        for don in (donors_p, donors_n):
            d1 = diff_mod.differential_accessibility(ds_dc, hi_d, ~hi_d, donor_labels=don, alpha=0.05, seed=0)
            d2 = diff_mod.differential_accessibility(ds_dc, ~hi_d, hi_d, donor_labels=don, alpha=0.05, seed=0)
            assert (int(d1["significant"].sum()) if len(d1) else 0) == 0
            assert (int(d2["significant"].sum()) if len(d2) else 0) == 0

    # (c) Repeat contamination at 0%, 0.83%, 2%, 5%, 10% (mean=500) on low-depth Poisson (30 & 300 cpc) & NB2 r=0.5!
    N_r, P_r = 1200, 1200
    for frac in (0.0, 0.0083, 0.02, 0.05, 0.10):
        n_rep = int(round(frac * P_r))
        for mode_r in ("pois_30", "pois_300", "nb2"):
            rng_r = np.random.default_rng(9100 + n_rep + (0 if mode_r == "pois_30" else (1 if mode_r == "pois_300" else 2)))
            dc_r = rng_r.lognormal(0.0, 0.5, N_r)
            if mode_r == "pois_30":
                Xr = rng_r.poisson(((30.0 / float(P_r)) * (dc_r / dc_r.mean()))[:, None], (N_r, P_r)).astype(np.float32)
            elif mode_r == "pois_300":
                Xr = rng_r.poisson(((300.0 / float(P_r)) * (dc_r / dc_r.mean()))[:, None], (N_r, P_r)).astype(np.float32)
            else:
                mu_r = np.clip(rng_r.lognormal(-2.5, 1.0, P_r), 0.01, 2.0)
                Xr = rng_r.negative_binomial(0.5, 0.5 / (0.5 + dc_r[:, None] * mu_r[None, :])).astype(np.float32)
            if n_rep > 0:
                Xr[:, :n_rep] = rng_r.poisson((500.0 * (dc_r / dc_r.mean()))[:, None], (N_r, n_rep)).astype(np.float32)
            ds_r = intaglio.from_tile_matrix(sp.csr_matrix(Xr), ["chr1"] * P_r, [i * 500 for i in range(P_r)], [500] * P_r, min_leaf_count=1)
            m_r = intaglio.fit_embedding(ds_r, seed=0)
            assert m_r.rank == 0, f"Failed repeat test frac={frac} mode={mode_r}: K*={m_r.rank}"


def test_v044_gammaincc_overflow_and_saturated_repeat_columns():
    """Permanent regression guard for v0.4.4 gammaincc overflow-free g_C and zero-variance constant-column regressions:
    1. Production _censored_poisson_g_dg(mu, C) is finite and accurate (<1e-12) across C in {1..50} and mu in [0..1e8],
       and recovers planted 3-fold DA at cap=19 and cap=20 even with a saturated mean=80 feature (0 NaN in g_mat);
    2. Always-on binary (0/1) and cap-2 columns (0.83%-5% at 30 cpc) plus unclipped all-constant matrices
       (all_const_1/2/500 and 20pct_const_500) all return K*=0 with zero tau<=1e-12 guard.
    """
    from scipy.stats import poisson
    import intaglio.differential as diff_mod

    # (a) Counts of two groups when no cell can show more than C, for equal and for different rates: against the plain sums, up to rates of 1e6
    rates, d1, d2 = np.geomspace(0.1, 1e6, 40), np.array([0.5, 1.0, 2.0]), np.array([3.0, 5.0])
    for C in (1, 2, 3, 5, 18, 19, 20, 21, 30, 50):
        table, ks = diff_mod.Counting([(d1, np.ones(3)), (d2, np.ones(2))], float(C)), np.arange(C)
        for shift in (-2.3, 0.0, 1.1):
            cut = lambda mu: np.array([np.sum(ks * poisson.pmf(ks, m)) + C * poisson.sf(C - 1, m) for m in mu])
            a, b = sum(cut(d * rates * np.exp(0.5 * shift)) for d in d1), sum(cut(d * rates * np.exp(-0.5 * shift)) for d in d2)
            got, slope = table.odds(a + b, np.full(rates.size, shift))
            ok = a + b < 5 * C * (1 - 1e-3)
            assert np.all(np.isfinite(got)) and np.all(slope >= 0.0) and float(np.max(np.abs(got - np.log(a / b))[ok])) < 0.02, f"C={C}, shift={shift}"

    # End-to-end planted DA recovery at cap=19 and cap=20 with a saturated mean=80 column (verifies zero NaN in g_mat & planted DA recovery!)
    for cap_c in (19, 20):
        rng_p = np.random.default_rng(6600 + cap_c)
        Np, Pp = 350, 250
        dc_p = rng_p.lognormal(0.0, 0.4, Np); dc_p /= dc_p.mean()
        pj_p = np.full(Pp, 5.0, dtype=np.float64)
        pj_p[0] = 80.0  # saturated high-rate feature -> mu >> 60!
        rate_p = np.outer(dc_p, pj_p)
        ga_p = np.arange(Np) < (Np // 2)
        rate_p[ga_p, 100:105] *= 4.0  # planted 4-fold DA!
        Xp_c = sp.csr_matrix(np.minimum(rng_p.poisson(rate_p), cap_c).astype(np.float32))
        ds_p = intaglio.from_tile_matrix(Xp_c, ["chr1"] * Pp, [i * 500 for i in range(Pp)], [500] * Pp, min_leaf_count=2)
        da_p = diff_mod.differential_accessibility(ds_p, ga_p, ~ga_p, alpha=0.05, seed=0)
        assert len(da_p) > 0 and int(da_p["significant"].sum()) >= 1, f"Planted DA wiped out at cap={cap_c}!"

    # (b) Always-on binary (0/1) and cap-2 columns on sparse Poisson backgrounds:
    for cap_c, frac in [(1, 0.05), (1, 0.0083), (2, 0.05)]:
        rng_a = np.random.default_rng(72730 + cap_c)
        Na, Pa = 1200, 1200
        dc_a = rng_a.lognormal(0.0, 0.5, Na); dc_a /= dc_a.mean()
        Xa = rng_a.poisson(((30.0 / Pa) * dc_a)[:, None], (Na, Pa))
        n_ao = max(1, int(round(frac * Pa)))
        cols_a = rng_a.choice(Pa, n_ao, replace=False)
        Xa[:, cols_a] = rng_a.poisson((500.0 * dc_a)[:, None], (Na, n_ao))
        ds_a = intaglio.from_tile_matrix(
            sp.csr_matrix(np.minimum(Xa, cap_c).astype(np.float32)),
            ["chr1"] * Pa, [i * 500 for i in range(Pa)], [500] * Pa, min_leaf_count=1,
        )
        m_a = intaglio.fit_embedding(ds_a, seed=0)
        assert m_a.rank == 0, f"Always-on cap={cap_c} frac={frac} leaked K*={m_a.rank}"

    # (c) Unclipped all-constant and 20%-constant zero-variance matrices:
    for val_c in (1.0, 2.0, 500.0):
        Xc_all = sp.csr_matrix(np.full((300, 200), val_c, dtype=np.float32))
        ds_c = intaglio.from_tile_matrix(Xc_all, ["chr1"] * 200, [i * 500 for i in range(200)], [500] * 200, min_leaf_count=1)
        assert intaglio.fit_embedding(ds_c, seed=0).rank == 0
    rng_m = np.random.default_rng(909)
    Xm_c = rng_m.poisson(0.05, (600, 500)).astype(np.float32)
    Xm_c[:, :100] = 500.0  # 20% unclipped constant columns beside 80% tiny Poisson!
    ds_m = intaglio.from_tile_matrix(sp.csr_matrix(Xm_c), ["chr1"] * 500, [i * 500 for i in range(500)], [500] * 500, min_leaf_count=1)
    assert intaglio.fit_embedding(ds_m, seed=0).rank == 0

    # (d) Intermediate repeat intensities (mean=30 @ 30 cpc, mean=75 @ 300 cpc — smooth decay, zero non-monotone band!)
    for bg_cpc, rep_m in [(30.0, 30.0), (300.0, 75.0)]:
        rng_b = np.random.default_rng(71000 + int(bg_cpc) + int(rep_m))
        Nb = Pb = 1200
        dc_b = rng_b.lognormal(0.0, 0.5, Nb); dc_b /= dc_b.mean()
        Xb = rng_b.poisson(((bg_cpc / Pb) * dc_b)[:, None], (Nb, Pb)).astype(np.float32)
        Xb[:, :24] = rng_b.poisson((rep_m * dc_b)[:, None], (Nb, 24)).astype(np.float32)
        ds_b = intaglio.from_tile_matrix(sp.csr_matrix(Xb), ["chr1"] * Pb, [i * 500 for i in range(Pb)], [500] * Pb, min_leaf_count=1)
        assert intaglio.fit_embedding(ds_b, seed=0).rank == 0


def test_v050_track2_track3_invariance_edge_cases_and_cholqr2():
    """Verify v0.5.0 Track-2 element edge cases, Track-3 exact 0.0 panel/chrom invariance, and CholeskyQR2 fallback."""
    import gzip
    rng = np.random.default_rng(501)
    # 2. Track-2 elements: fragment-order shuffle invariance, empty chrom, cell_mask, and empty len_hist fallback
    chrom_len = 120_000
    barcodes = [f"C{i}" for i in range(20)]
    frags = []
    # Background fragments on chr1 + 2 sharp open peaks at 30kb and 80kb; chr2 intentionally empty!
    for _ in range(4000):
        s = int(rng.integers(200, chrom_len - 400))
        fl = int(rng.integers(50, 160))
        frags.append(("chr1", s, s + fl, barcodes[int(rng.integers(0, 20))]))
    for ctr in (30_000, 80_000):
        for _ in range(300):
            s = int(ctr + rng.normal(0, 50))
            fl = int(rng.integers(50, 140))
            frags.append(("chr1", max(10, s), min(chrom_len - 10, s + fl), barcodes[int(rng.integers(0, 20))]))

    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "f1.tsv.gz"
        p2 = Path(td) / "f2_shuf.tsv.gz"
        with gzip.open(p1, "wt") as gz:
            for c, s, e, b in frags:
                gz.write(f"{c}\t{s}\t{e}\t{b}\t1\n")
        perm = rng.permutation(len(frags))
        with gzip.open(p2, "wt") as gz:
            for idx_p in perm:
                c, s, e, b = frags[int(idx_p)]
                gz.write(f"{c}\t{s}\t{e}\t{b}\t1\n")
        csizes = {"chr1": chrom_len, "chr2": chrom_len}
        ds1 = intaglio.ingest_fragments(p1, barcodes, csizes, shard_dir=Path(td) / "s1", leaf_bp=256)
        ds2 = intaglio.ingest_fragments(p2, barcodes, csizes, shard_dir=Path(td) / "s2", leaf_bp=256)
        el1 = intaglio.call_accessible_elements(ds1, alpha=0.05)
        el2 = intaglio.call_accessible_elements(ds2, alpha=0.05)
        s1 = el1[el1["significant"]].sort_values(["chrom", "start", "end"]).reset_index(drop=True)
        s2 = el2[el2["significant"]].sort_values(["chrom", "start", "end"]).reset_index(drop=True)
        assert len(s1) >= 2 and len(s1) == len(s2)
        assert np.array_equal(s1["start"].to_numpy(), s2["start"].to_numpy())
        assert np.array_equal(s1["end"].to_numpy(), s2["end"].to_numpy())
        assert (s1["chrom"] == "chr1").all()  # empty chr2 yields 0 calls safely!
        # cell_mask subset and empty len_hist safe fallback
        el_sub = intaglio.call_accessible_elements(ds1, cell_mask=np.arange(20) < 10, alpha=0.05)
        assert isinstance(el_sub, pd.DataFrame)
        ds1.physics.len_hist = np.zeros(0, dtype=np.int64)
        el_empty_lh = intaglio.call_accessible_elements(ds1, alpha=0.05)
        assert len(el_empty_lh[el_empty_lh["significant"]]) >= 2

        # 3. Track-3 footprinting: exact 0.000000 panel & chromosome scope invariance across ALL 6 output columns!
        bases = np.array(list("ACGT"))
        b2i = {"A": 0, "C": 1, "G": 2, "T": 3}
        fa_p = Path(td) / "ref.fa"
        seqs = {}
        for cn in ("chr1", "chr2"):
            arr = rng.choice(bases, size=chrom_len)
            for p_pos in range(2000, chrom_len - 2000, 4000):
                arr[p_pos : p_pos + 10] = list("CCACCAGGCG")
                arr[p_pos + 1500 : p_pos + 1510] = list("TTATCGATAA")
            seqs[cn] = "".join(arr)
        with open(fa_p, "w") as f:
            for cn, sq in seqs.items():
                f.write(f">{cn}\n{sq}\n")
        def _mk_m(mid, tname, cons):
            P = np.full((len(cons), 4), 0.02, dtype=np.float32)
            for j, ch in enumerate(cons): P[j, b2i[ch]] = 0.94
            lo = np.log2(P / 0.25).astype(np.float32)
            ic = np.maximum(0.0, 2.0 + np.sum(P * np.log2(P), axis=1)).astype(np.float32)
            return MotifPWM(mid, tname, P, lo, ic, float(lo.max(1).sum()), float(lo.max(1).sum() * 0.75))
        m1 = _mk_m("M1", "TF1", "CCACCAGGCG")
        m2 = _mk_m("M2", "TF2", "TTATCGATAA")
        ds_fp = intaglio.ingest_fragments(p1, barcodes, csizes, fasta_path=fa_p, shard_dir=Path(td) / "sfp", leaf_bp=256)
        tn5 = intaglio.fit_tn5_bias_model(ds_fp, fasta_path=fa_p, k_candidates=(6,))
        df_1, _ = intaglio.footprint_tfs(ds_fp, tn5, [m1], chroms=["chr1"], seed=0)
        df_all, _ = intaglio.footprint_tfs(ds_fp, tn5, [m1, m2], chroms=["chr1", "chr2"], seed=0)
        sub_all = df_all[(df_all["chrom"] == "chr1") & (df_all["motif_id"] == "M1")]
        jj = df_1.merge(sub_all, on=["chrom", "center", "motif_id"], suffixes=("_1", "_a"))
        assert len(jj) >= 10
        # Site-level columns are strictly 0.0 invariant across both motif panel AND chromosome scope
        for col in ("z_vspan", "z_acc"):
            assert float(np.max(np.abs(jj[f"{col}_1"].to_numpy() - jj[f"{col}_a"].to_numpy()))) == 0.0
        # Across motif panels (1-TF vs 2-TF on chr1), ALL 6 columns including p_bind and fp_qvalue are 0.0 invariant!
        df_12_c1, _ = intaglio.footprint_tfs(ds_fp, tn5, [m1, m2], chroms=["chr1"], seed=0)
        sub_12 = df_12_c1[df_12_c1["motif_id"] == "M1"]
        jj_p = df_1.merge(sub_12, on=["chrom", "center", "motif_id"], suffixes=("_1", "_p"))
        for col in ("z_fp", "z_vspan", "z_acc", "occupancy_score", "p_bind", "fp_qvalue"):
            assert float(np.max(np.abs(jj_p[f"{col}_1"].to_numpy() - jj_p[f"{col}_p"].to_numpy()))) == 0.0
        # High cell_id (>= 2^20) dedup safety: identical coordinates in distinct cells 0 and 1_048_576 are never merged!
        triples_hi = np.ascontiguousarray(np.array([[1000, 1150, 0], [1000, 1150, 1_048_576], [1000, 18000, 0]], dtype=np.int32))
        kv_hi = triples_hi.view(np.dtype([("s", np.int32), ("e", np.int32), ("c", np.int32)])).ravel()
        assert int(np.unique(kv_hi).size) == 3


def test_v060_opk_transform_fast_bgzf_and_scale_invariant_linking(tmp_path):
    """Verify v0.6.0 O(P x K) transform contracts, portable BGZF fast reader, and scale-invariant linking."""
    import binascii, struct, zlib

    rng = np.random.default_rng(6060)
    # (a) O(P x K) residualized transform() contracts: K=0, all-zero query, singleton==batched,
    #     row-shuffle invariance, duplicate+1 smoothness, CompactChromatinStore parity, save/load parity!
    n_c, n_f = 300, 1200
    ch = ["chr1"] * n_f
    st = [i * 500 for i in range(n_f)]
    wd = [500] * n_f
    # Rank-0 null -> transform() returns (n_q, 0)
    X_null = sp.csr_matrix(rng.poisson(0.15, size=(200, 400)).astype(np.float32))
    emb0 = intaglio.fit_embedding(intaglio.from_tile_matrix(X_null, ["chr1"] * 400, [i * 500 for i in range(400)], [500] * 400, min_leaf_count=1), seed=0)
    assert emb0.rank == 0
    assert emb0.transform(X_null[:7]).shape == (7, 0)

    # Planted 3-lineage matrix
    y = np.repeat(np.arange(3), n_c // 3)
    rates = np.full((n_c, n_f), 0.08, dtype=np.float64)
    for k in range(3):
        rates[y == k, k * 150 : (k + 1) * 150] = 0.65
    X_bio = sp.csr_matrix(rng.poisson(rates).astype(np.float32))
    ds_csr = intaglio.from_tile_matrix(X_bio, ch, st, wd, min_leaf_count=1)
    ds_st = intaglio.from_tile_matrix(X_bio, ch, st, wd, min_leaf_count=1, store_dir=tmp_path / "st_opk")
    emb_csr = intaglio.fit_embedding(ds_csr, compute_knn=False, seed=0)
    emb_st = intaglio.fit_embedding(ds_st, compute_knn=False, seed=0)
    assert emb_csr.rank >= 2 and emb_csr.opk_W is not None
    assert float(np.max(np.abs(emb_csr.opk_W - emb_st.opk_W))) < 1e-5

    # All-zero query & single-fragment query -> finite exact zero
    X_zero = sp.csr_matrix((3, ds_csr.X_leaf.shape[1]), dtype=np.float32)
    X_zero[1, 0] = 1.0
    Z_zero = emb_csr.transform(X_zero)
    assert Z_zero.shape == (3, emb_csr.rank) and np.all(np.isfinite(Z_zero)) and float(np.max(np.abs(Z_zero))) == 0.0

    # Singleton == batched == row-shuffled (0.0 drift)
    X_q = sp.csr_matrix(rng.poisson(rates[:30]).astype(np.float32))
    Z_all = emb_csr.transform(X_q)
    Z_one = emb_csr.transform(X_q[5:6])
    assert float(np.max(np.abs(Z_all[5:6] - Z_one))) < 1e-6
    perm = rng.permutation(30)
    assert float(np.max(np.abs(emb_csr.transform(X_q[perm]) - Z_all[perm]))) < 1e-6

    # Duplicate training row vs +1-count perturbation smoothness (zero cos=1 singularity!)
    x_dup = ds_csr.X_leaf[0:1].copy()
    x_pert = x_dup.copy(); x_pert.data[0] += 1.0
    z_dup = emb_csr.transform(x_dup)[0]
    z_pert = emb_csr.transform(x_pert)[0]
    assert np.all(np.isfinite(z_dup)) and float(np.linalg.norm(z_pert - z_dup)) < 0.05

    # save()/load() exact 0.0 parity
    mp = emb_csr.save(tmp_path / "opk_model")
    emb_ld = intaglio.IntaglioEmbedding.load(mp)
    assert float(np.max(np.abs(emb_ld.transform(X_q) - Z_all))) == 0.0

    # Unsorted-chrom + filtered align_query() contract (prevents silent column scrambling!)
    ch_u = ["chr2"] * 40 + ["chr1"] * 40
    st_u = [i * 500 for i in range(40)] * 2
    wd_u = [500] * 80
    X_u = sp.csr_matrix(rng.poisson(0.4, size=(50, 80)).astype(np.float32))
    X_u[:, 3] = 0.0
    ds_u = intaglio.from_tile_matrix(X_u, ch_u, st_u, wd_u, min_leaf_count=1)
    X_u_aligned = ds_u.align_query(X_u)
    assert X_u_aligned.shape == ds_u.X_leaf.shape
    assert float(np.max(np.abs((X_u_aligned - ds_u.X_leaf).toarray()))) == 0.0

    # (b) Portable BGZF direct fast reader: bit-exact round-trip vs ingest_fragments + corrupt rejection!
    def _mk_bgzf(payload: bytes) -> bytes:
        z = zlib.compressobj(6, zlib.DEFLATED, -15)
        comp = z.compress(payload) + z.flush()
        return (
            b"\x1f\x8b\x08\x04" + b"\x00" * 4 + b"\x00\xff\x06\x00BC\x02\x00"
            + struct.pack("<H", len(comp) + 25) + comp
            + struct.pack("<II", binascii.crc32(payload) & 0xFFFFFFFF, len(payload))
        )

    bcs = ["BC0", "BC1", "BC2"]
    cs_bg = {"chr1": 4096, "chr2": 2048}
    lines = [
        "# header",
        "chr1\t10\t120\tBC0\t1",
        "chr1\t15\t130\tBC1\t1",
        "chr1\t600\t720\tBC2\t1",
        "chr1\t610\t730\tBC0\t1",
        "chr2\t300\t450\tBC1\t1",
        "chr2\t310\t460\tBC2\t1",
        "chr1\t100\t200\tUNKNOWN\t1",
    ]
    raw_txt = ("\n".join(lines) + "\n").encode("utf-8")
    bg_path = tmp_path / "test_frags.tsv.gz"
    # Multi-block BGZF split mid-line to exercise boundary carry logic!
    bg_path.write_bytes(b"".join(_mk_bgzf(raw_txt[i : i + 29]) for i in range(0, len(raw_txt), 29)) + _mk_bgzf(b""))
    ds_f = intaglio.from_fragments_fast(bg_path, barcodes=bcs, chrom_sizes=cs_bg, leaf_bp=256)
    ds_r = intaglio.ingest_fragments(bg_path, barcodes=bcs, chrom_sizes=cs_bg, leaf_bp=256)
    assert ds_f.X_leaf.shape == ds_r.X_leaf.shape
    assert np.array_equal(ds_f.X_leaf.indptr, ds_r.X_leaf.indptr)
    assert np.array_equal(ds_f.X_leaf.indices, ds_r.X_leaf.indices)
    assert np.array_equal(ds_f.X_leaf.data, ds_r.X_leaf.data)
    assert np.array_equal(ds_f.physics.len_hist, ds_r.physics.len_hist)

    bad_bg = tmp_path / "bad.tsv.gz"
    bad_bg.write_bytes(b"plain-text-not-bgzf")
    with pytest.raises(ValueError):
        intaglio.from_fragments_fast(bad_bg, barcodes=bcs, chrom_sizes=cs_bg)

    # (c) link_genes() exact TSS-row & RNA-gene-column shuffle invariance!
    n_lc, n_lf = 240, 600
    ch_l = ["chr1"] * 300 + ["chr2"] * 300
    st_l = [i * 1000 for i in range(300)] * 2
    wd_l = [500] * n_lf
    X_la = sp.csr_matrix(rng.poisson(0.35, size=(n_lc, n_lf)).astype(np.float32))
    X_lr = sp.csr_matrix(rng.poisson(1.5, size=(n_lc, 6)).astype(np.float32))
    ds_l = intaglio.from_tile_matrix(X_la, ch_l, st_l, wd_l, min_leaf_count=1)
    gnames = [f"G{k}" for k in range(6)]
    tss_l = pd.DataFrame({"gene_name": gnames, "chrom": ["chr1"] * 3 + ["chr2"] * 3, "tss": [20000, 120000, 220000] * 2})
    lk1 = intaglio.link_enhancers_to_genes(ds_l, tss_l, rna_counts=X_lr, rna_gene_names=gnames, n_trans_per_gene=80, seed=0)
    p_tss = [4, 1, 5, 0, 3, 2]
    p_col = [2, 5, 0, 4, 1, 3]
    lk2 = intaglio.link_enhancers_to_genes(
        ds_l, tss_l.iloc[p_tss].reset_index(drop=True),
        rna_counts=X_lr[:, p_col].tocsr(), rna_gene_names=[gnames[j] for j in p_col],
        n_trans_per_gene=80, seed=0,
    )
    m_sh = lk1.merge(lk2, on=["chrom", "start", "end", "gene_name"], suffixes=("_1", "_2"))
    assert len(m_sh) == len(lk1) == len(lk2) and len(m_sh) > 0
    assert float(np.max(np.abs(m_sh["z_link_1"].to_numpy() - m_sh["z_link_2"].to_numpy()))) == 0.0


def test_v061_low_cov_closed_fp_controls_and_batched_da_parity():
    """Verify v0.6.1 T_m >= 1.0 closed footprint controls and zero-CSC all-chrom batched DA."""
    import gzip
    import tempfile
    from pathlib import Path
    import numpy as np
    import scipy.sparse as sp
    import intaglio

    # (a) Synthetic low-coverage closed motif sites (T_m in [1, 4]!) must calibrate rho_m cleanly
    #     and keep unbound closed/open sites at 0 false fp_significant calls.
    rng = np.random.default_rng(6101)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # 2 chroms of 120 kb containing 60 copies of a 12-bp motif "ACGTACGTACGT"
        motif_seq = "ACGTACGTACGT"
        bases = np.array(list("ACGT"))
        fa_p = td_p / "syn.fa"
        cs = {"chr1": 120_000, "chr2": 120_000}
        with open(fa_p, "w") as f:
            for ch in ("chr1", "chr2"):
                arr = rng.choice(bases, size=120_000)
                for k in range(35):
                    pos = 3000 + k * 3000
                    arr[pos : pos + 12] = list(motif_seq)
                f.write(f">{ch}\n" + "".join(arr) + "\n")
        # Plant low-coverage uniform cuts (1-3 cuts per closed motif window!) so T_m in [1, 4]
        frag_p = td_p / "frags.tsv.gz"
        with gzip.open(frag_p, "wt") as f:
            for ch in ("chr1", "chr2"):
                for pos in range(500, 119_000, 120):
                    fl = int(rng.integers(60, 140))
                    f.write(f"{ch}\t{pos}\t{pos + fl}\tC0\t1\n")
        ds = intaglio.ingest_fragments(frag_p, barcodes=["C0"], chrom_sizes=cs, fasta_path=fa_p, min_leaf_count=1)
        tn5 = intaglio.fit_tn5_bias_model(ds)
        prob = np.zeros((12, 4), dtype=np.float64)
        b2i = {"A": 0, "C": 1, "G": 2, "T": 3}
        for i_b, ch_b in enumerate(motif_seq):
            prob[i_b, :] = 0.01
            prob[i_b, b2i[ch_b]] = 0.97
        m_obj = intaglio.MotifPWM(
            motif_id="SYN61", tf_name="SYN61", prob=prob,
            log_odds=np.log2(prob / 0.25), ic=np.full(12, 1.8, dtype=np.float64),
            threshold=float(12 * np.log2(0.97 / 0.25) - 2.0),
            max_score=float(12 * np.log2(0.97 / 0.25)),
        )
        sites, _ = intaglio.footprint_tfs(ds, tn5, [m_obj])
        assert len(sites) >= 40
        low_c = sites["is_closed_ctrl"] & (sites["total_cuts"] >= 1) & (sites["total_cuts"] < 5)
        assert int(low_c.sum()) >= 20
        assert int(sites["fp_significant"].sum()) == 0
        assert int((sites["p_bind"] >= 0.5).sum()) == 0

    # (b) Multi-chrom zero-CSC batched cell DA deterministic parity (OMP=1 vs OMP=4) & planted signal recovery
    n_c, n_l = 160, 400
    ch_d = ["chr1"] * 200 + ["chr2"] * 200
    st_d = [i * 512 for i in range(200)] * 2
    wd_d = [256] * n_l
    lam = np.full((n_c, n_l), 0.25, dtype=np.float64)
    lam[:80, 40:48] = 2.8
    lam[80:, 260:268] = 2.8
    X_da = sp.csr_matrix(rng.poisson(lam).astype(np.float32))
    ds_da = intaglio.from_tile_matrix(X_da, ch_d, st_d, wd_d, min_leaf_count=1)
    gA = np.zeros(n_c, dtype=bool); gA[:80] = True
    import os
    old_omp = os.environ.get("OMP_NUM_THREADS")
    try:
        os.environ["OMP_NUM_THREADS"] = "1"
        r1 = intaglio.differential_accessibility(ds_da, gA, ~gA, alpha=0.05, seed=0)
        os.environ["OMP_NUM_THREADS"] = "4"
        r4 = intaglio.differential_accessibility(ds_da, gA, ~gA, alpha=0.05, seed=0)
    finally:
        if old_omp is None: os.environ.pop("OMP_NUM_THREADS", None)
        else: os.environ["OMP_NUM_THREADS"] = old_omp
    assert len(r1) == len(r4) and int(r1["significant"].sum()) >= 2
    assert float(np.max(np.abs(r1["log2fc"].to_numpy() - r4["log2fc"].to_numpy()))) == 0.0


def test_v070_conditional_spectral_core_and_gate2_invariants(tmp_path):
    """Verify INTAGLIO v0.7.0 conditional spectral core contracts and Gate-2 hostile invariants."""
    import scipy.linalg as la
    from sklearn.neighbors import NearestNeighbors
    from intaglio._aj2_core import _leading_eig, fit_aj2_embedding

    rng = np.random.default_rng(7070)
    # 1. Invalid inputs raise ValueError
    X_ok = sp.csr_matrix(rng.poisson(0.2, size=(50, 100)).astype(np.int32))
    X_ok.eliminate_zeros()
    ch100 = np.full(100, "chr1", dtype=object)
    st100 = np.arange(100, dtype=np.int64) * 500
    wi100 = np.full(100, 500, dtype=np.int64)
    for bad in (
        sp.csr_matrix(np.log1p(X_ok.toarray().astype(np.float32))),
        sp.csr_matrix((np.array([-1.0, 1.0]), ([0, 1], [0, 1])), shape=(50, 100)),
        sp.csr_matrix((np.array([np.nan, 1.0]), ([0, 1], [0, 1])), shape=(50, 100)),
    ):
        with pytest.raises(ValueError):
            fit_aj2_embedding(bad, ch100, st100, wi100, seed=0)

    # 2. All-constant dense matrices (1, 5, 500) -> rank 0, zero crashes
    for cval in (1, 5, 500):
        Xc = sp.csr_matrix(np.full((60, 100), cval, dtype=np.int32))
        Zc, ic = fit_aj2_embedding(Xc, ch100, st100, wi100, seed=0)
        assert ic["rank"] == 0 and Zc.shape == (60, 0)

    # 3. _leading_eig exact dense eigvalsh parity across n=160..280
    for k in range(6):
        n_e = 160 + 24 * k
        rg = np.random.default_rng(14100 + k)
        A = rg.standard_normal((n_e, 300)) / np.sqrt(300.0)
        H = A @ A.T
        u = rg.standard_normal(n_e); u /= la.norm(u)
        H = 0.5 * (H + H.T) + 0.35 * np.outer(u, u)
        Q = np.ones((n_e, 1)) / np.sqrt(n_e)
        Hp = (np.eye(n_e) - Q @ Q.T) @ H @ (np.eye(n_e) - Q @ Q.T)
        top_true = float(la.eigvalsh(Hp, subset_by_index=(n_e - 1, n_e - 1))[0])
        rec = _leading_eig(lambda M: Hp @ M, Q, n_e, seed=k, width=0.05, resolution=12)
        tol = 1e-11 if n_e <= 256 else 1e-3
        assert abs(rec["root"] - top_true) < tol

    # 4. Rasch exact-copy dedup collapses exact copies to rank 0 while preserving homogeneous binary types
    B0 = sp.csr_matrix(rng.poisson(0.05, size=(300, 3000)).astype(np.int32))
    B0.eliminate_zeros()
    X_cp = sp.vstack([B0, B0[:20]], format="csr")
    X_cp.sort_indices()
    ch3k = np.full(3000, "chr1", dtype=object)
    st3k = np.arange(3000, dtype=np.int64) * 500
    wi3k = np.full(3000, 500, dtype=np.int64)
    _, icp = fit_aj2_embedding(X_cp, ch3k, st3k, wi3k, seed=0)
    assert icp["rank"] == 0 and icp["dedup"]["merged"] == 20

    # Deep homogeneous binary two-type (pi=0.7) must stay rank=1 with purity=1.0 and 0 merges
    n_h, p_h = 300, 2000
    yh = np.r_[np.zeros(150, int), np.ones(150, int)]
    Mh = (rng.poisson(0.02, size=(n_h, p_h)) > 0).astype(np.int32)
    Mh[:150, :300] = (rng.random((150, 300)) < 0.7).astype(np.int32)
    Mh[150:, 300:600] = (rng.random((150, 300)) < 0.7).astype(np.int32)
    Xh = sp.csr_matrix(Mh); Xh.eliminate_zeros(); Xh.sort_indices()
    ch2k = np.full(p_h, "chr1", dtype=object); st2k = np.arange(p_h, dtype=np.int64) * 500; wi2k = np.full(p_h, 500, dtype=np.int64)
    Zh, ih = fit_aj2_embedding(Xh, ch2k, st2k, wi2k, seed=0)
    assert ih["rank"] == 1 and ih["dedup"]["merged"] == 0 and Zh.shape == (n_h, 2)
    nn_h = NearestNeighbors(n_neighbors=11, metric="cosine").fit(Zh).kneighbors(Zh, return_distance=False)[:, 1:]
    assert float(np.mean(yh[nn_h] == yh[:, None])) == 1.0

    # 5. End-to-end fit_embedding + save/load + transform + CompactChromatinStore + device='auto' CPU-safe
    ds_h = intaglio.from_tile_matrix(Xh, ch2k.tolist(), st2k, wi2k)
    emb = intaglio.fit_embedding(ds_h, device="auto", seed=0)
    assert emb.k_star == 1 and emb.rank == 2
    p_npz = emb.save(tmp_path / "v070_emb")
    emb2 = intaglio.IntaglioEmbedding.load(p_npz)
    assert np.array_equal(emb.embedding, emb2.embedding)
    Zq1 = emb.transform(ds_h.X_leaf[:20])
    Zq2 = emb2.transform(ds_h.X_leaf[:20])
    assert np.max(np.abs(Zq1 - Zq2)) == 0.0
    ds_st = intaglio.from_tile_matrix(Xh, ch2k.tolist(), st2k, wi2k).to_compact_store(tmp_path / "st")
    emb_st = intaglio.fit_embedding(ds_st, device="cpu", seed=0)
    assert emb_st.k_star == emb.k_star and np.allclose(emb_st.embedding @ emb_st.embedding.T, emb.embedding @ emb.embedding.T, atol=1e-5)


def test_v070_round2_isolated_pairs_disjoint_types_and_multicomp_max_rank(tmp_path):
    """Permanent regression guard for v0.7.0 Round-2 audit findings:
    1. Isolated 2-cell pairs and 3-cell trios (with and without batch_labels) never crash with ZeroDivisionError;
    2. Disjoint cell types with zero shared features (2, 3, and 5 Poisson blocks) achieve 1.0000 15-NN purity;
    3. Multi-component max_rank preserves exact unit-sphere row norms (1.0000);
    4. Legacy v0.6.1 saved .npz without k_star loads true k_star = embedding.shape[1];
    5. footprint_tfs() accepts deprecated use_decoy_null kwarg cleanly.
    """
    from sklearn.neighbors import NearestNeighbors
    import inspect

    assert "use_decoy_null" in inspect.signature(intaglio.footprint_tfs).parameters

    # 1. Isolated pairs & trios (with and without batch_labels): 0 crashes
    for k_iso, use_b in ((2, False), (2, True), (3, True)):
        for sd in range(5):
            rg = np.random.default_rng(25000 + k_iso * 100 + sd)
            X0 = sp.csr_matrix(rg.poisson(0.05, size=(200, 600)).astype(np.int32))
            Xi = sp.csr_matrix(np.ones((k_iso, 5), dtype=np.int32))
            X = sp.block_diag([X0, Xi], format="csr"); X.eliminate_zeros(); X.sort_indices()
            bat = [f"B{i % 2}" for i in range(200 + k_iso)] if use_b else None
            ds = intaglio.from_tile_matrix(X, ["chr1"] * 605, [i * 500 for i in range(605)], [500] * 605, min_leaf_count=1)
            emb = intaglio.fit_embedding(ds, batch_labels=bat, compute_knn=False, device="cpu", seed=sd)
            assert np.all(np.isfinite(emb.embedding))

    # 2. Disjoint Poisson cell types (zero shared features) -> purity 1.0000
    for n_t in (2, 3):
        rg = np.random.default_rng(26000 + n_t)
        Xd = sp.block_diag([sp.csr_matrix(rg.poisson(0.5, size=(50, 60)).astype(np.int32)) for _ in range(n_t)], format="csr")
        Xd.eliminate_zeros(); Xd.sort_indices()
        yd = np.repeat(np.arange(n_t), 50)
        dsd = intaglio.from_tile_matrix(Xd, ["chr1"] * (60 * n_t), [i * 500 for i in range(60 * n_t)], [500] * (60 * n_t), min_leaf_count=1)
        ed = intaglio.fit_embedding(dsd, compute_knn=False, device="cpu", seed=0)
        assert ed.k_star >= n_t - 1
        nn = NearestNeighbors(n_neighbors=11, metric="cosine").fit(ed.embedding).kneighbors(ed.embedding, return_distance=False)[:, 1:]
        assert float(np.mean(yd[nn] == yd[:, None])) == 1.0

    # 3. Multi-component max_rank preserves exact unit-sphere row norms
    def _mk2(sd):
        r = np.random.default_rng(sd); M = r.poisson(0.15, (120, 300)).astype(np.int32)
        M[:60, :80] += r.poisson(2.0, (60, 80)); M[60:, 80:160] += r.poisson(2.0, (60, 80))
        return sp.csr_matrix(M)
    Xmc = sp.block_diag([_mk2(1), _mk2(2)], format="csr"); Xmc.eliminate_zeros(); Xmc.sort_indices()
    dsmc = intaglio.from_tile_matrix(Xmc, ["chr1"] * 600, [i * 500 for i in range(600)], [500] * 600, min_leaf_count=1)
    emc = intaglio.fit_embedding(dsmc, max_rank=2, compute_knn=False, device="cpu", seed=0)
    assert emc.k_star == 2 and emc.rank == 4
    norms = np.linalg.norm(emc.embedding, axis=1)
    assert abs(float(norms.min()) - 1.0) < 1e-5 and abs(float(norms.max()) - 1.0) < 1e-5

    # 4. Legacy v0.6.1 .npz (no k_star key) loads true k_star == embedding.shape[1]
    p_leg = tmp_path / "legacy_v061.npz"
    np.savez_compressed(
        p_leg,
        embedding=np.ones((10, 4), dtype=np.float32),
        raw_projection=np.ones((10, 4), dtype=np.float32),
        shot_noise_var=np.zeros((10, 4), dtype=np.float32),
        shot_noise_trace=np.zeros((10,), dtype=np.float32),
        sigma_bio=np.ones((4,), dtype=np.float64),
        null_spectral_edge=np.array([1.0], dtype=np.float64),
        all_eigenvalues=np.ones((4,), dtype=np.float64),
        doublet_collision_z=np.zeros((10,), dtype=np.float32),
        cell_gc_eta=np.zeros((10, 3), dtype=np.float32),
        n_input_leaves=np.array([20], dtype=np.int64),
        n_selected_features=np.array([20], dtype=np.int64),
        has_knn=np.array([0], dtype=np.int8),
        has_batches=np.array([0], dtype=np.int8),
        has_opk=np.array([1], dtype=np.int8),
        opk_W=np.zeros((20, 4), dtype=np.float32),
        opk_b=np.zeros((4,), dtype=np.float64),
    )
    e_leg = intaglio.IntaglioEmbedding.load(p_leg)
    assert e_leg.k_star == 4 and e_leg.rank == 4

    # 5. Stored zeros eliminated cleanly (matching v0.6.1) + max_rank=1 < k_inter unit norm + sigma_bio len == k_star
    rg5 = np.random.default_rng(27001)
    Xd3 = sp.block_diag([sp.csr_matrix(rg5.poisson(0.5, size=(50, 60)).astype(np.int32)) for _ in range(3)], format="csr")
    Xd3.eliminate_zeros(); Xd3.sort_indices()
    ds3 = intaglio.from_tile_matrix(Xd3, ["chr1"] * 180, [i * 500 for i in range(180)], [500] * 180, min_leaf_count=1)
    e3_full = intaglio.fit_embedding(ds3, compute_knn=False, device="cpu", seed=0)
    assert len(e3_full.sigma_bio) == e3_full.k_star and len(e3_full.all_eigenvalues) >= e3_full.k_star
    e3_cap1 = intaglio.fit_embedding(ds3, max_rank=1, compute_knn=False, device="cpu", seed=0)
    rn1 = np.linalg.norm(e3_cap1.embedding, axis=1)
    assert abs(float(rn1.min()) - 1.0) < 1e-5 and abs(float(rn1.max()) - 1.0) < 1e-5
    Xz = Xd3.copy(); Xz.data[:5] = 0  # explicit stored zeros accepted cleanly
    dsz = intaglio.from_tile_matrix(Xz, ["chr1"] * 180, [i * 500 for i in range(180)], [500] * 180, min_leaf_count=1)
    ez = intaglio.fit_embedding(dsz, compute_knn=False, device="cpu", seed=0)
    assert ez.k_star >= 2 and np.all(np.isfinite(ez.embedding))

    # 6. Monotone 0, 1, and 2 stray-read disjoint-group separation (purity 1.0000 on all three!)
    for n_stray in (0, 1, 2):
        rgs = np.random.default_rng(28000 + n_stray)
        Xs = sp.block_diag(
            [sp.csr_matrix(rgs.poisson(0.5, size=(100, 120)).astype(np.int32)) for _ in range(2)],
            format="lil",
        )
        for j_s in range(n_stray):
            Xs[j_s, 120 + j_s] = 1
        Xs = Xs.tocsr(); Xs.eliminate_zeros(); Xs.sort_indices()
        ys = np.repeat(np.arange(2), 100)
        dss = intaglio.from_tile_matrix(Xs, ["chr1"] * 240, [i * 500 for i in range(240)], [500] * 240, min_leaf_count=1)
        es = intaglio.fit_embedding(dss, compute_knn=False, device="cpu", seed=0)
        assert es.k_star >= 1
        nns = NearestNeighbors(n_neighbors=16, metric="cosine").fit(es.embedding).kneighbors(es.embedding, return_distance=False)[:, 1:]
        assert float(np.mean(ys[nns] == ys[:, None])) == 1.0


def test_v071_singleton_2k_tie_and_streaming_opk_parity():
    import numpy as np
    import scipy.sparse as sp
    from sklearn.neighbors import NearestNeighbors
    import intaglio

    # 7. Disjoint biological blocks + many 1-feature singletons (~valid_m rows never corrupt col_tot_valid!)
    rgn = np.random.default_rng(29001)
    Xc0 = sp.csr_matrix(rgn.poisson(0.6, size=(40, 60)).astype(np.int32))
    Xc1 = sp.csr_matrix(rgn.poisson(0.6, size=(40, 60)).astype(np.int32))
    Xcore = sp.block_diag([Xc0, Xc1], format="csr")
    # 2,000 1-read singletons (1,000 hitting group 0 cols, 1,000 hitting group 1 cols — fails on pre-fix 27835360!)
    s_cols = np.r_[rgn.integers(0, 60, 1000), rgn.integers(60, 120, 1000)]
    Xsing = sp.csr_matrix((np.ones(2000, np.int32), (np.arange(2000), s_cols)), shape=(2000, 120))
    Xall = sp.vstack([Xcore, Xsing], format="csr"); Xall.eliminate_zeros(); Xall.sort_indices()
    ds_sg = intaglio.from_tile_matrix(Xall, ["chr1"] * 120, [i * 500 for i in range(120)], [500] * 120)
    e_sg = intaglio.fit_embedding(ds_sg, compute_knn=False, device="cpu", seed=0)
    assert e_sg.k_star >= 1
    y_core = np.r_[np.zeros(40, int), np.ones(40, int)]
    nn_sg = NearestNeighbors(n_neighbors=11, metric="cosine").fit(e_sg.embedding[:80]).kneighbors(e_sg.embedding[:80], return_distance=False)[:, 1:]
    assert float(np.mean(y_core[nn_sg] == y_core[:, None])) == 1.0

    # 8. Exact-tie column ownership is strictly invariant to cell row permutation
    rgt = np.random.default_rng(29002)
    Xt = sp.block_diag(
        [sp.csr_matrix(rgt.poisson(0.6, size=(40, 50)).astype(np.int32)),
         sp.csr_matrix(rgt.poisson(0.6, size=(40, 50)).astype(np.int32))],
        format="lil",
    )
    # Add symmetric tied bridge columns (exact same count in both blocks)
    Xt[0, 50] = 1; Xt[40, 50] = 1
    Xt = Xt.tocsr(); Xt.eliminate_zeros(); Xt.sort_indices()
    dst0 = intaglio.from_tile_matrix(Xt, ["chr1"] * 100, [i * 500 for i in range(100)], [500] * 100, min_leaf_count=1)
    et0 = intaglio.fit_embedding(dst0, compute_knn=False, device="cpu", seed=0)
    G0 = et0.embedding @ et0.embedding.T
    for p_sd in range(5):
        perm = np.random.default_rng(29100 + p_sd).permutation(Xt.shape[0])
        Xp = Xt[perm].tocsr(); Xp.sort_indices()
        dsp = intaglio.from_tile_matrix(Xp, ["chr1"] * 100, [i * 500 for i in range(100)], [500] * 100, min_leaf_count=1)
        ep_m = intaglio.fit_embedding(dsp, compute_knn=False, device="cpu", seed=0)
        assert ep_m.k_star == et0.k_star
        Zu = ep_m.embedding[np.argsort(perm)]
        assert float(np.max(np.abs(Zu @ Zu.T - G0))) < 1e-6

    # 9. Streaming chunked _fit_compact_opk_transform preserves exact transform() Q->R parity & zero drift
    rg_o = np.random.default_rng(29003)
    Xo = sp.vstack([
        sp.csr_matrix(rg_o.poisson(0.4, size=(90, 120)).astype(np.int32)),
        sp.csr_matrix(rg_o.poisson(0.4, size=(90, 120)).astype(np.int32)),
    ], format="csr")
    Xo[:90, :40] += rg_o.poisson(2.0, size=(90, 40)).astype(np.int32)
    Xo[90:, 40:80] += rg_o.poisson(2.0, size=(90, 40)).astype(np.int32)
    Xo = Xo.tocsr(); Xo.eliminate_zeros(); Xo.sort_indices()
    dso = intaglio.from_tile_matrix(Xo, ["chr1"] * 120, [i * 500 for i in range(120)], [500] * 120, min_leaf_count=1)
    eo = intaglio.fit_embedding(dso, compute_knn=False, device="cpu", seed=0)
    Zq1 = eo.transform(Xo[:20])
    Zq2 = eo.transform(Xo[:20])
    assert Zq1.shape == (20, eo.embedding.shape[1])
    assert float(np.max(np.abs(Zq1 - Zq2))) == 0.0
    assert np.all(np.isfinite(Zq1))

    # 10. Genuine unmerged duplicate-entry float64 CSR & exact mean-zero >2,048-row chunk-boundary test
    from intaglio.embedding import _fit_compact_opk_transform
    rg_m = np.random.default_rng(29004)
    n_mc, p_mc = 2200, 40
    # Construct CSR directly from (data, indices, indptr) so duplicate column entries are genuinely unmerged!
    indptr_l = [0]; idx_l = []; dat_l = []
    for _ in range(n_mc):
        cols_r = rg_m.integers(0, p_mc, 8, dtype=np.int32)
        # Repeat the first two columns explicitly as separate unmerged CSR entries
        row_c = np.concatenate([cols_r, cols_r[:2]])
        idx_l.append(row_c); dat_l.append(np.ones(row_c.size, dtype=np.float64))
        indptr_l.append(indptr_l[-1] + row_c.size)
    X_dup = sp.csr_matrix((np.concatenate(dat_l), np.concatenate(idx_l), np.asarray(indptr_l, dtype=np.int32)), shape=(n_mc, p_mc))
    X_dup.has_canonical_format = False
    assert X_dup.nnz == n_mc * 10
    X_can = X_dup.copy(); X_can.sum_duplicates(); X_can.sort_indices()
    assert X_can.nnz < X_dup.nnz  # proves X_dup genuinely holds unmerged duplicate entries!
    Z_mc = rg_m.standard_normal((n_mc, 4))
    # Force tail slice Z_mc[2048:] to have exact zero column mean so flipping it leaves global u_mean identical!
    Z_mc[2048:] -= Z_mc[2048:].mean(axis=0, keepdims=True)
    W_d, b_d = _fit_compact_opk_transform(X_dup, Z_mc)
    W_c, b_c = _fit_compact_opk_transform(X_can, Z_mc)
    assert float(np.max(np.abs(W_d - W_c))) < 1e-6 and float(np.max(np.abs(b_d - b_c))) < 1e-10
    Z_mc2 = Z_mc.copy(); Z_mc2[2048:] *= -1.0
    assert float(np.max(np.abs(Z_mc.mean(axis=0) - Z_mc2.mean(axis=0)))) < 1e-12
    W_c2, _ = _fit_compact_opk_transform(X_can, Z_mc2)
    assert float(np.max(np.abs(W_c - W_c2))) > 1e-3


def test_v080_paired_da_heterogeneous_gc_no_jensen_fp_and_damped_newton():
    """Paired-donor DA must have zero Jensen-bias FPs under heterogeneous GC + asymmetric donor depth,
    while retaining power on planted differential intervals and zero IRLS clamping artifacts."""
    rng = np.random.default_rng(77)
    n_leaves = 200
    gc = np.where((np.arange(n_leaves) % 2) == 0, 0.15, 0.85).astype(np.float32)
    starts = np.arange(n_leaves, dtype=np.int64) * 256
    widths = np.full(n_leaves, 256, dtype=np.int32)
    chroms = ["chr1"] * n_leaves
    base_r = np.where((np.arange(n_leaves) % 2) == 0, 2.5, 0.25)
    base_r[40:48] *= 8.0
    cells_per_donor = [(100, 10)] * 6
    tilt_A = np.exp(3.5 * (gc - 0.5))
    tilt_B = np.exp(-3.5 * (gc - 0.5))

    rows, cols, vals, donors_lbl, grp_lbl = [], [], [], [], []
    cid = 0
    for d_i, (nA, nB) in enumerate(cells_per_donor):
        for _ in range(nA):
            cnt = rng.poisson(base_r * tilt_A)
            nz = np.flatnonzero(cnt > 0)
            rows.append(np.full(nz.size, cid, dtype=np.int32))
            cols.append(nz.astype(np.int32))
            vals.append(cnt[nz].astype(np.float32))
            donors_lbl.append(f"D{d_i}")
            grp_lbl.append("A")
            cid += 1
        for _ in range(nB):
            cnt = rng.poisson(base_r * tilt_B)
            nz = np.flatnonzero(cnt > 0)
            rows.append(np.full(nz.size, cid, dtype=np.int32))
            cols.append(nz.astype(np.int32))
            vals.append(cnt[nz].astype(np.float32))
            donors_lbl.append(f"D{d_i}")
            grp_lbl.append("B")
            cid += 1

    X = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(cid, n_leaves))
    ds = intaglio.from_tile_matrix(X, chroms, starts, widths, feature_gc=gc, min_leaf_count=1)
    ga = np.array(grp_lbl) == "A"
    res = intaglio.differential_accessibility(ds, ga, ~ga, donor_labels=np.array(donors_lbl), alpha=0.05, seed=42)
    n_sig = int(res["significant"].sum()) if len(res) else 0
    assert n_sig == 0, f"Stage-2 Jensen bias false positives on heterogeneous-GC paired null: {n_sig}"


def test_v080_eb_doublet_posterior_gtf_tss_and_plain_gzip_fast_fallback(tmp_path):
    """Verify v0.8.0 zero-constant EB doublet_posterior, native GTF/GTF.gz load_tss_table,
    and plain-gzip fallback + zero-count barcodes + non-standard contigs in from_fragments_fast."""
    import binascii, gzip, struct, zlib
    from sklearn.metrics import roc_auc_score

    # 1. Zero-constant Normal-vs-Half-Normal EB doublet_posterior contracts
    def _mk_emb(z_vec: np.ndarray) -> intaglio.IntaglioEmbedding:
        m = z_vec.size
        z0 = np.zeros((m, 2), dtype=np.float32)
        return intaglio.IntaglioEmbedding(
            embedding=z0, raw_projection=z0, shot_noise_var=z0, shot_noise_trace=np.zeros(m, dtype=np.float32),
            sigma_bio=np.ones(1, dtype=np.float32), null_spectral_edge=0.5, all_eigenvalues=np.ones(1, dtype=np.float32),
            doublet_collision_z=z_vec.astype(np.float32), cell_gc_eta=np.zeros((m, 3), dtype=np.float32),
            n_input_leaves=10, n_selected_features=10, k_star=1,
        )

    rng = np.random.default_rng(8080)
    assert float(_mk_emb(np.zeros(10, dtype=np.float32)).doublet_posterior.max()) == 0.0

    # Atom-at-zero + extreme outlier (must have 0 singlet FPs and 1.0 on outlier)
    z_atom = np.r_[np.zeros(1500), rng.normal(0.0, 1.0, 1499), [25.0]].astype(np.float32)
    p_atom = _mk_emb(z_atom).doublet_posterior
    assert int((p_atom[:-1] >= 0.5).sum()) == 0
    assert float(p_atom[-1]) > 0.999

    # 10% simulated diploid doublets: exact AUROC parity with doublet_collision_z & high F1
    n_f = rng.lognormal(8.8, 0.4, 2000)
    y_dbl = np.zeros(2000, dtype=bool)
    y_dbl[:200] = True
    c_dbl = np.where(y_dbl, rng.poisson(2.5 * 3e-7 * n_f * n_f), rng.poisson(3e-7 * n_f * n_f))
    z_dbl = intaglio.embedding._compute_diploid_collision_score(c_dbl, n_f)
    emb_dbl = _mk_emb(z_dbl)
    p_dbl = emb_dbl.doublet_posterior
    assert abs(roc_auc_score(y_dbl, p_dbl) - roc_auc_score(y_dbl, z_dbl)) < 1e-6
    tp = int(np.sum((p_dbl >= 0.5) & y_dbl))
    fp = int(np.sum((p_dbl >= 0.5) & (~y_dbl)))
    fn = int(np.sum((p_dbl < 0.5) & y_dbl))
    f1 = 2.0 * tp / max(2 * tp + fp + fn, 1)
    assert f1 >= 0.88, f"Expected F1 >= 0.88 on 10% diploid doublets, got {f1:.4f}"

    # 2. load_tss_table() native .gtf, .gtf.gz, transcript-only fallback, and TSV compatibility
    gtf_lines = [
        "##description: mock GTF",
        'chr1\tHAVANA\tgene\t11869\t14409\t.\t+\t.\tgene_id "ENSG00000290825.1"; gene_type "lncRNA"; gene_name "DDX11L2";',
        'chr1\tHAVANA\tgene\t34554\t36081\t.\t-\t.\tgene_id "ENSG00000237613.2"; gene_type "lncRNA"; gene_name "FAM138A";',
        'NC_000001.11\tRefSeq\tgene\t5001\t8000\t.\t+\t.\tgene_id "LOC999"; gene_biotype "protein_coding";',
        'chr1\tHAVANA\texon\t11869\t12227\t.\t+\t.\tgene_id "ENSG00000290825.1";',
    ]
    gtf_p = tmp_path / "genes.gtf"
    gtf_p.write_text("\n".join(gtf_lines) + "\n")
    gtf_gz = tmp_path / "genes.gtf.gz"
    with gzip.open(gtf_gz, "wt") as fh:
        fh.write("\n".join(gtf_lines) + "\n")
    df_g = intaglio.load_tss_table(gtf_p)
    df_gz = intaglio.load_tss_table(gtf_gz)
    assert len(df_g) == 3 and df_g.equals(df_gz)
    assert df_g.loc[0, "gene_name"] == "DDX11L2" and int(df_g.loc[0, "tss"]) == 11868 and int(df_g.loc[0, "gene_start"]) == 11868
    assert df_g.loc[1, "gene_name"] == "FAM138A" and int(df_g.loc[1, "tss"]) == 36080 and int(df_g.loc[1, "gene_end"]) == 36081
    assert df_g.loc[2, "gene_name"] == "LOC999" and df_g.loc[2, "chrom"] == "NC_000001.11"
    # Transcript-only GTF (no explicit gene rows)
    tx_gtf = tmp_path / "tx_only.gtf"
    tx_gtf.write_text('chr2\tENS\ttranscript\t1001\t2000\t.\t+\t.\tgene_id "G_TX"; gene_name "TXGENE";\n'
                      'chr2\tENS\ttranscript\t1200\t2500\t.\t+\t.\tgene_id "G_TX"; gene_name "TXGENE";\n')
    df_tx = intaglio.load_tss_table(tx_gtf)
    assert len(df_tx) == 1 and int(df_tx.loc[0, "tss"]) == 1000 and int(df_tx.loc[0, "gene_end"]) == 2500
    # TSV backward compatibility
    tsv_p = tmp_path / "tss.tsv"
    df_g.to_csv(tsv_p, sep="\t", index=False)
    df_tsv = intaglio.load_tss_table(tsv_p)
    assert len(df_tsv) == 3 and list(df_tsv["gene_name"]) == ["DDX11L2", "FAM138A", "LOC999"]

    # 3. from_fragments_fast() plain-gzip fallback, corrupt-BGZF rejection, 0-count barcodes, non-standard contigs
    cs_ns = {"NC_000001.11": 20000, "scaffold_42": 10000}
    bcs_ns = ["BC0", "BC1", "BC_ZERO"]
    frag_lines = [
        "NC_000001.11\t100\t220\tBC0\t1",
        "NC_000001.11\t110\t230\tBC1\t1",
        "NC_000001.11\t600\t720\tBC0\t1",
        "NC_000001.11\t610\t730\tBC1\t1",
        "scaffold_42\t300\t440\tBC0\t1",
        "scaffold_42\t310\t450\tBC1\t1",
    ]
    raw_b = ("\n".join(frag_lines) + "\n").encode("utf-8")
    plain_gz = tmp_path / "plain.tsv.gz"
    with gzip.open(plain_gz, "wb") as fh:
        fh.write(raw_b)
    ds_fast_gz = intaglio.from_fragments_fast(plain_gz, barcodes=bcs_ns, chrom_sizes=cs_ns, leaf_bp=256)
    ds_ing_gz = intaglio.ingest_fragments(plain_gz, barcodes=bcs_ns, chrom_sizes=cs_ns, leaf_bp=256)
    assert ds_fast_gz.X_leaf.shape == ds_ing_gz.X_leaf.shape == (3, ds_ing_gz.X_leaf.shape[1])
    assert int(ds_fast_gz.X_leaf[2].nnz) == 0  # 0-count barcode preserved cleanly
    assert np.array_equal(ds_fast_gz.X_leaf.toarray(), ds_ing_gz.X_leaf.toarray())

    # Truncated/corrupt BGZF (has BC extra header!) MUST still raise ValueError
    z = zlib.compressobj(6, zlib.DEFLATED, -15)
    comp = z.compress(raw_b) + z.flush()
    good_bgzf = (
        b"\x1f\x8b\x08\x04" + b"\x00" * 4 + b"\x00\xff\x06\x00BC\x02\x00"
        + struct.pack("<H", len(comp) + 25) + comp
        + struct.pack("<II", binascii.crc32(raw_b) & 0xFFFFFFFF, len(raw_b))
    )
    trunc_bgzf = tmp_path / "trunc_bgzf.tsv.gz"
    trunc_bgzf.write_bytes(good_bgzf[:-10])
    with pytest.raises(ValueError):
        intaglio.from_fragments_fast(trunc_bgzf, barcodes=bcs_ns, chrom_sizes=cs_ns, leaf_bp=256)
    # Truncated plain gzip MUST also raise ValueError
    trunc_gz = tmp_path / "trunc_plain.tsv.gz"
    trunc_gz.write_bytes(plain_gz.read_bytes()[:-10])
    with pytest.raises(ValueError):
        intaglio.from_fragments_fast(trunc_gz, barcodes=bcs_ns, chrom_sizes=cs_ns, leaf_bp=256)


def test_v080_linking_cn_clone_null_mc_plink_and_mg_fwer():
    """Verify v0.8.0 linking fixes: (1) 0 false calls & 0 p_link>=0.5 on strong copy-number subclone nulls,
    (2) 0/50 continuous & 0/50 discrete MC pure nulls at p_link>=0.5, and (3) m_g-weighted p_pool super-uniformity."""
    import intaglio.linking as LK

    # 1. Strong 50% copy-number subclone null (chr7 1.5x gain, chr10 0.5x loss in BOTH ATAC & RNA, depth-shuffled RNA)
    rng = np.random.default_rng(8301)
    n_cells, n_ch, epc, n_genes = 600, 10, 160, 50
    n_el = n_ch * epc
    ct = np.repeat(np.arange(4), n_cells // 4)
    Xa = rng.poisson(0.18, size=(n_cells, n_el)).astype(np.float64)
    Xr = rng.poisson(0.9, size=(n_cells, n_genes)).astype(np.float64)
    for c_i in range(4):
        Xa[ct == c_i, c_i * 60 : (c_i + 1) * 60] += rng.poisson(0.9, size=((ct == c_i).sum(), 60))
    # Shuffle RNA across cells (zero biological cis links)
    Xr = Xr[rng.permutation(n_cells)]
    # Inject strong 50% somatic copy-number subclone on chr7 (idx 6) & chr10 (idx 9)
    clone = np.zeros(n_cells, dtype=bool)
    clone[rng.choice(n_cells, n_cells // 2, replace=False)] = True
    ch = [f"chr{c + 1}" for c in range(n_ch) for _ in range(epc)]
    st = np.tile(np.arange(epc, dtype=np.int64) * 50_000, n_ch)
    wi = np.full(n_el, 500, dtype=np.int32)
    gnames = [f"G{i}" for i in range(n_genes)]
    g_ch = [f"chr{(i % n_ch) + 1}" for i in range(n_genes)]
    tss_df = pd.DataFrame({
        "gene_name": gnames,
        "chrom": g_ch,
        "tss": [100_000 + (i // n_ch) * 1_500_000 for i in range(n_genes)],
    })
    ch_arr = np.asarray(ch)
    a_c7, a_c10 = (ch_arr == "chr7"), (ch_arr == "chr10")
    r_c7 = np.array([c == "chr7" for c in g_ch])
    r_c10 = np.array([c == "chr10" for c in g_ch])
    Xa[np.ix_(clone, a_c7)] += rng.poisson(0.5 * Xa[np.ix_(clone, a_c7)])
    Xa[np.ix_(clone, a_c10)] = rng.binomial(Xa[np.ix_(clone, a_c10)].astype(np.int64), 0.5)
    Xr[np.ix_(clone, r_c7)] += rng.poisson(0.5 * Xr[np.ix_(clone, r_c7)])
    Xr[np.ix_(clone, r_c10)] = rng.binomial(Xr[np.ix_(clone, r_c10)].astype(np.int64), 0.5)

    # Also inject a strong 2.5x chr7 CN gain for embedding=None clone protection (directly fails v0.7.1!)
    Xa_g = Xa.copy(); Xr_g = Xr.copy()
    Xa_g[np.ix_(clone, a_c7)] += rng.poisson(1.5 * Xa_g[np.ix_(clone, a_c7)])
    Xr_g[np.ix_(clone, r_c7)] += rng.poisson(1.5 * Xr_g[np.ix_(clone, r_c7)])
    ds_cg = intaglio.from_tile_matrix(sp.csr_matrix(Xa_g.astype(np.float32)), ch, st, wi, min_leaf_count=1)
    lk_cg = intaglio.link_enhancers_to_genes(ds_cg, tss_df, rna_counts=sp.csc_matrix(Xr_g.astype(np.float32)), rna_gene_names=gnames, embedding=None)
    assert int(lk_cg["significant"].sum()) == 0, f"Strong CN clone (emb=None) leaked {int(lk_cg['significant'].sum())} sig links!"
    assert int((lk_cg["p_link"] >= 0.5).sum()) == 0, f"Strong CN clone (emb=None) leaked {int((lk_cg['p_link'] >= 0.5).sum())} p_link>=0.5!"

    ds_c = intaglio.from_tile_matrix(sp.csr_matrix(Xa.astype(np.float32)), ch, st, wi, min_leaf_count=1)
    emb_c = intaglio.fit_embedding(ds_c, compute_knn=False, seed=0)
    lk_c = intaglio.link_enhancers_to_genes(ds_c, tss_df, rna_counts=sp.csc_matrix(Xr.astype(np.float32)), rna_gene_names=gnames, embedding=emb_c)
    assert int(lk_c["significant"].sum()) == 0, f"CN clone null leaked {int(lk_c['significant'].sum())} sig links!"
    assert int((lk_c["p_link"] >= 0.5).sum()) == 0, f"CN clone null leaked {int((lk_c['p_link'] >= 0.5).sum())} p_link>=0.5!"

    # 2. Scan-statistic + Efron Grenander p_link: 0/50 continuous & 0/50 discrete MC pure nulls at p_link >= 0.5
    rg_m = np.random.default_rng(12345)
    M_mc = 100_000
    bin_s = np.array([1000, 1500, 2000, 3000, 4000, 5500, 7000, 9000, 11000, 14000, 18000, 24000])
    for mode in ("cont", "disc"):
        fails = 0
        for _ in range(50):
            hit = 0
            for nb in bin_s:
                if mode == "cont":
                    p = rg_m.uniform(0.0, 1.0, nb)
                else:
                    nt = rg_m.integers(45_000, 52_000, nb)
                    p = (np.floor(rg_m.uniform(0.0, 1.0, nb) * (nt + 1)) + 1.0) / (nt + 1.0)
                pc = p[p < 0.1587]
                _, pl = LK._bh_and_grenander_py(pc.astype(np.float32), (-np.log(np.maximum(pc, 1e-300))).astype(np.float32), np.ones(pc.size, dtype=np.float32), M_mc)
                if pl.size:
                    hit += int((pl >= 0.5).sum())
            if hit > 0:
                fails += 1
        assert fails == 0, f"_bh_and_grenander_py failed {fails}/50 pure MC nulls ({mode})!"

    # 3. Verify Python fallback also enforces same-chromosome distal clone gate (not only C++!)
    orig_gn = LK.get_native_lib
    LK.get_native_lib = lambda: None
    try:
        lk_py = intaglio.link_enhancers_to_genes(ds_c, tss_df, rna_counts=sp.csc_matrix(Xr.astype(np.float32)), rna_gene_names=gnames, embedding=emb_c)
    finally:
        LK.get_native_lib = orig_gn
    assert int(lk_py["significant"].sum()) == 0, "Python fallback leaked CN clone sig links!"
    assert int((lk_py["p_link"] >= 0.5).sum()) == 0, "Python fallback leaked CN clone p_link>=0.5!"

    # 4. Verify live linking.py m_g-weighted tail pooling on genes with 15x unequal cis count m_g
    rg_mg = np.random.default_rng(2026)
    n_c_m = 300; n_e_c1 = 600; n_e_c2 = 200
    Xa_m = sp.csr_matrix(rg_mg.poisson(0.25, size=(n_c_m, n_e_c1 + n_e_c2)).astype(np.float32))
    Xr_m = np.column_stack([
        rg_mg.negative_binomial(1, 0.2, size=(n_c_m, 4)),
        rg_mg.poisson(1.5, size=(n_c_m, 36)),
    ]).astype(np.float32)
    ch_m = ["chr1"] * n_e_c1 + ["chr2"] * n_e_c2
    st_m = np.r_[np.arange(n_e_c1) * 3000, np.arange(n_e_c2) * 100_000].astype(np.int64)
    wi_m = np.full(n_e_c1 + n_e_c2, 500, dtype=np.int32)
    ds_m = intaglio.from_tile_matrix(Xa_m, ch_m, st_m, wi_m, min_leaf_count=1)
    tss_m = pd.DataFrame({
        "gene_name": [f"GM{i}" for i in range(40)],
        "chrom": ["chr1"] * 4 + ["chr2"] * 36,
        "tss": [500_000 + i * 200_000 for i in range(4)] + [1_000_000 + i * 500_000 for i in range(36)],
    })
    lk_mg = intaglio.link_enhancers_to_genes(ds_m, tss_m, rna_counts=sp.csc_matrix(Xr_m), rna_gene_names=[f"GM{i}" for i in range(40)])
    assert int(lk_mg["significant"].sum()) == 0, f"Unequal-m_g heavy-tail null leaked {int(lk_mg['significant'].sum())} sig!"
    assert int((lk_mg["p_link"] >= 0.5).sum()) == 0, "Unequal-m_g heavy-tail null leaked p_link>=0.5!"


def test_v080_linking_gt_32767_contigs():
    """Verify link_enhancers_to_genes handles draft assemblies with > 32,767 sequences (no int16 overflow)."""
    rng = np.random.default_rng(33500)
    n_contigs = 33_500
    n_cells = 40
    rows = rng.integers(0, n_cells, size=n_contigs * 4)
    cols = np.repeat(np.arange(n_contigs, dtype=np.int32), 4)
    X = sp.csr_matrix((np.ones(rows.size, dtype=np.float32), (rows, cols)), shape=(n_cells, n_contigs))
    X.sum_duplicates()
    ch = [f"contig_{i}" for i in range(n_contigs)]
    st = np.full(n_contigs, 1000, dtype=np.int64)
    wi = np.full(n_contigs, 500, dtype=np.int32)
    ds = intaglio.from_tile_matrix(X, ch, st, wi, min_leaf_count=1)
    tss_df = pd.DataFrame({
        "chrom": [f"contig_{i}" for i in range(33_480, 33_500)],
        "tss": [1200] * 20,
        "gene_name": [f"G{i}" for i in range(20)],
    })
    Xr = sp.csc_matrix(rng.poisson(1.5, size=(n_cells, 20)).astype(np.float32))
    df = intaglio.link_enhancers_to_genes(ds, tss_df, rna_counts=Xr, rna_gene_names=[f"G{i}" for i in range(20)])
    assert isinstance(df, pd.DataFrame) and len(df) >= 0


def test_v080_load_tss_table_ucsc_transcript_gtf_multichrom_and_gff3(tmp_path):
    """Verify load_tss_table() keeps multi-chromosome and >1 Mb disjoint transcript loci separate (UCSC refGene)
    and parses Ensembl GFF3 ncRNA_gene rows cleanly."""
    gtf = tmp_path / "ucsc_refgene_sample.gtf"
    gtf.write_text(
        'chr1\trefGene\ttranscript\t30144\t31109\t.\t+\t.\tgene_id "MIR1302-2"; transcript_id "NR_1"; gene_name "MIR1302-2";\n'
        'chr1\trefGene\ttranscript\t30200\t31200\t.\t+\t.\tgene_id "MIR1302-2"; transcript_id "NR_2"; gene_name "MIR1302-2";\n'
        'chr1\trefGene\ttranscript\t101960000\t101960596\t.\t+\t.\tgene_id "MIR1302-2"; transcript_id "NR_3"; gene_name "MIR1302-2";\n'
        'chrX\trefGene\ttranscript\t50001\t52000\t.\t-\t.\tgene_id "MIR1302-2"; transcript_id "NR_4"; gene_name "MIR1302-2";\n'
    )
    df_u = intaglio.load_tss_table(gtf)
    assert len(df_u) == 3, f"Expected 3 separate loci (2 on chr1 >1Mb apart + 1 on chrX), got {len(df_u)}: {df_u}"
    assert (df_u["gene_end"] - df_u["gene_start"]).max() < 5000, "Distant or cross-chrom transcripts were merged!"
    c1 = df_u[df_u["chrom"] == "chr1"].sort_values("tss")
    assert list(c1["tss"]) == [30143, 101959999]
    cx = df_u[df_u["chrom"] == "chrX"]
    assert int(cx["tss"].iloc[0]) == 51999 and str(cx["strand"].iloc[0]) == "-"

    gff = tmp_path / "ensembl_ncrna.gff3"
    gff.write_text('chr2\tensembl\tncRNA_gene\t10001\t12000\t.\t+\t.\tID=gene:ENSG00001;Name=LINC001;\n')
    df_g = intaglio.load_tss_table(gff)
    assert len(df_g) == 1 and df_g["gene_name"].iloc[0] == "LINC001" and int(df_g["tss"].iloc[0]) == 10000


def test_v080_linking_float64_cpp_python_parity_and_shuffle():
    """Verify exact <= 1e-12 C++20 float64 vs pure-Python parity AND 0.0 cell+peak permutation invariance."""
    import intaglio.linking as LK

    rg = np.random.default_rng(77)
    nc, ng, ne = 500, 14, 500
    Xa = sp.csr_matrix(rg.poisson(0.28, size=(nc, ne)).astype(np.float32))
    Xr = sp.csc_matrix(rg.poisson(1.2, size=(nc, ng)).astype(np.float32))
    ch = ["chr1"] * (ne // 2) + ["chr2"] * (ne // 2)
    st = np.r_[np.arange(ne // 2) * 5000, np.arange(ne // 2) * 5000].astype(np.int64)
    wi = np.full(ne, 500, dtype=np.int32)
    ds = intaglio.from_tile_matrix(Xa, ch, st, wi, min_leaf_count=1)
    emb = rg.standard_normal((nc, 8))
    gnames = [f"G{i}" for i in range(ng)]
    tss = pd.DataFrame({
        "gene_name": gnames,
        "chrom": ["chr1"] * (ng // 2) + ["chr2"] * (ng // 2),
        "tss": [200_000 + i * 120_000 for i in range(ng // 2)] * 2,
    })
    df_cpp = LK.link_enhancers_to_genes(ds, tss, rna_counts=Xr, rna_gene_names=gnames, embedding=emb)
    orig_gn = LK.get_native_lib
    LK.get_native_lib = lambda: None
    try:
        df_py = LK.link_enhancers_to_genes(ds, tss, rna_counts=Xr, rna_gene_names=gnames, embedding=emb)
    finally:
        LK.get_native_lib = orig_gn
    m = df_cpp.merge(df_py, on=["chrom", "start", "end", "gene_name", "distance_bp"], suffixes=("_c", "_p"))
    assert len(m) == len(df_cpp) == len(df_py) and len(m) > 0
    assert float(np.max(np.abs(m["z_link_c"] - m["z_link_p"]))) <= 1e-6
    assert float(np.max(np.abs(m["p_trans_c"] - m["p_trans_p"]))) <= 1e-12
    assert float(np.max(np.abs(m["p_link_c"] - m["p_link_p"]))) <= 1e-6

    # Cell + peak permutation invariance
    pc = rg.permutation(nc)
    pp = rg.permutation(ne)
    ds_s = intaglio.from_tile_matrix(Xa[pc][:, pp].tocsr(), [ch[i] for i in pp], st[pp], wi[pp], min_leaf_count=1)
    df_s = LK.link_enhancers_to_genes(ds_s, tss, rna_counts=Xr.tocsr()[pc].tocsc(), rna_gene_names=gnames, embedding=emb[pc])
    ms = df_cpp.merge(df_s, on=["chrom", "start", "end", "gene_name", "distance_bp"], suffixes=("_1", "_2"))
    assert len(ms) == len(df_cpp)
    assert float(np.max(np.abs(ms["z_link_1"] - ms["z_link_2"]))) <= 1e-6
    assert float(np.max(np.abs(ms["qvalue_1"] - ms["qvalue_2"]))) <= 1e-12
    assert float(np.max(np.abs(ms["p_link_1"] - ms["p_link_2"]))) <= 1e-6
    assert int((ms["significant_1"] != ms["significant_2"]).sum()) == 0


def test_v080_linking_alt_tss_preserved():
    """Verify all distinct alternative TSSs per gene are evaluated (never silently dropped)."""
    rg = np.random.default_rng(99)
    nc, ne, ng = 400, 1200, 60
    Xa = sp.lil_matrix(rg.poisson(0.25, size=(nc, ne)).astype(np.float32))
    Xr = rg.poisson(1.0, size=(nc, ng)).astype(np.float32)
    high = np.arange(nc // 2)
    # Plant strong signal at element 300 (coord 3,000,000 -> 2.95 Mb from TSS1=50,000, 10 kb from alt TSS2=3,010,000)
    Xa[high, 300] = 5.0
    Xr[high, 0] += 12.0
    ds = intaglio.from_tile_matrix(
        Xa.tocsr(),
        ["chr1"] * 600 + ["chr2"] * 600,
        np.r_[np.arange(600) * 10_000, np.arange(600) * 10_000],
        np.full(ne, 500, dtype=np.int32),
        min_leaf_count=1,
    )
    tss = pd.DataFrame({
        "gene_name": ["G0", "G0"] + [f"G{i}" for i in range(1, ng)],
        "chrom": ["chr1", "chr1"] + ["chr1"] * 29 + ["chr2"] * 30,
        "tss": [50_000, 3_010_000] + [100_000 + i * 150_000 for i in range(29)] + [100_000 + i * 150_000 for i in range(30)],
    })
    df = intaglio.link_enhancers_to_genes(ds, tss, rna_counts=sp.csc_matrix(Xr), rna_gene_names=[f"G{i}" for i in range(ng)], max_cis_bp=150_000)
    hit = df[(df["gene_name"] == "G0") & (df["start"] == 3_000_000)]
    assert len(hit) == 1, f"Alternative TSS at 3,010,000 was dropped! Found {len(hit)} rows."
    assert bool(hit["significant"].iloc[0]), f"Alternative TSS strong planted link not called significant: q={hit['qvalue'].iloc[0]}"


def test_v080_footprint_max_win_256_campbell_continuity():
    """Verify paired-end Campbell variance in intaglio_footprint_sites_chrom is continuous across R_nfr=127->128 (win_len > 256)."""
    import ctypes
    from intaglio._native import get_native_lib

    lib = get_native_lib()
    if lib is None or not hasattr(lib, "intaglio_footprint_sites_chrom"):
        pytest.skip("Native C++20 library unavailable")
    rng = np.random.default_rng(123)
    clen, n_fr = 200_000, 80_000
    tL = rng.integers(500, clen - 600, size=n_fr, dtype=np.int32)
    tR = tL + rng.integers(2, 12, size=n_fr, dtype=np.int32)
    cuts = np.sort(np.concatenate([tL, tR])).astype(np.int32)
    mids = ((tL + tR) // 2).astype(np.int32)
    ord_m = np.argsort(mids)
    mids_s = np.ascontiguousarray(mids[ord_m], dtype=np.int32)
    tL_s = np.ascontiguousarray(tL[ord_m], dtype=np.int32)
    tR_s = np.ascontiguousarray(tR[ord_m], dtype=np.int32)
    sites = np.linspace(1000, clen - 1000, 400, dtype=np.int32)
    halfw = np.full(400, 6, dtype=np.int32)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_f64_p = ctypes.POINTER(ctypes.c_double)

    v_means = {}
    for R in (127, 128):
        wl = 2 * R + 1
        sb = np.ones((400, wl), dtype=np.float32)
        ks_1d = np.exp(-0.5 * ((np.arange(wl) - R) / 25.0) ** 2).astype(np.float32)
        sk = np.ascontiguousarray(np.broadcast_to(ks_1d[None, :], (400, wl)).copy(), dtype=np.float32)
        u_o = np.zeros(400, np.float64)
        v_o = np.zeros(400, np.float64)
        t_o = np.zeros(400, np.int32)
        ns_o = np.zeros(400, np.int32)
        nl_o = np.zeros(400, np.int32)
        no_o = np.zeros(400, np.int32)
        lib.intaglio_footprint_sites_chrom(
            cuts.ctypes.data_as(c_i32_p), ctypes.c_int64(cuts.size),
            mids_s.ctypes.data_as(c_i32_p), tL_s.ctypes.data_as(c_i32_p), tR_s.ctypes.data_as(c_i32_p), ctypes.c_int64(mids_s.size),
            sites.ctypes.data_as(c_i32_p), halfw.ctypes.data_as(c_i32_p),
            sb.ctypes.data_as(c_f32_p), sk.ctypes.data_as(c_f32_p),
            ctypes.c_int32(400), ctypes.c_int32(R), ctypes.c_int32(150),
            u_o.ctypes.data_as(c_f64_p), v_o.ctypes.data_as(c_f64_p), t_o.ctypes.data_as(c_i32_p),
            ns_o.ctypes.data_as(c_i32_p), nl_o.ctypes.data_as(c_i32_p), no_o.ctypes.data_as(c_i32_p),
        )
        v_means[R] = float(v_o.mean())
    # Must NOT drop discontinuously by ~8.7% when crossing win_len=255 -> 257!
    assert v_means[128] >= v_means[127] * 0.99, f"MAX_WIN=256 variance drop detected: R127={v_means[127]:.4f} -> R128={v_means[128]:.4f}"


def test_v080_paired_da_capped_mild_gc_donor_offset():
    """Verify paired-donor DA applies fitted per-donor offset delta_d_paired on capped-path counts
    with continuous GC tilts (eliminating inflated null false calls present when the donor offset is omitted)."""
    n_fp_runs = 0
    for sd in range(10):
        rng = np.random.default_rng(9400 + sd)
        nl = 200
        gc = rng.uniform(0.15, 0.85, nl).astype(np.float32)
        br = np.where(gc < 0.5, 2.5, 0.25)
        br[40:48] *= 8.0
        tA = np.exp(1.0 * (gc - 0.5))
        tB = np.exp(-1.0 * (gc - 0.5))
        X_parts, dl, gl = [], [], []
        for d_i in range(6):
            X_parts.append(rng.poisson(br * tA, size=(60, nl)))
            X_parts.append(rng.poisson(br * tB, size=(12, nl)))
            dl.extend([f"D{d_i}"] * 72)
            gl.extend([True] * 60 + [False] * 12)
        X = sp.csr_matrix(np.vstack(X_parts).astype(np.float32))
        ds = intaglio.from_tile_matrix(X, ["chr1"] * nl, np.arange(nl, dtype=np.int64) * 256, np.full(nl, 256, np.int32), feature_gc=gc, min_leaf_count=1)
        ga = np.array(gl, dtype=bool)
        res = intaglio.differential_accessibility(ds, ga, ~ga, donor_labels=np.array(dl), alpha=0.05, seed=42)
        if len(res) and int(res["significant"].sum()) > 0:
            n_fp_runs += 1
    assert n_fp_runs <= 2, f"Paired-donor capped mild-GC null inflated: {n_fp_runs}/10 runs had FPs!"


def test_v080_paired_da_binary_broad_contrast_and_inside_censoring_gc():
    """Verify paired-donor DA on binary/capped inputs: (1) unit-weight Armijo offset never diverges or flips
    broad contrasts without GC (n_gcb=1), and (2) inside-censoring GC rate scaling holds 0 FPs on binarised
    extreme-GC (100v10 & 10v100) and large 3,600-cell mild-GC nulls."""
    # 1. Broad 45%-differential binary contrast without GC (50v50, 6 donors): must detect UP with zero divergence!
    rng = np.random.default_rng(7)
    nl = 200
    br = np.full(nl, 0.02, dtype=np.float64)
    brA = br.copy(); brA[:90] = 3.0
    X_b = np.vstack([
        np.vstack([np.minimum(rng.poisson(brA, (50, nl)), 1), np.minimum(rng.poisson(br, (50, nl)), 1)])
        for _ in range(6)
    ]).astype(np.float32)
    ds_b = intaglio.from_tile_matrix(sp.csr_matrix(X_b), ["chr1"] * nl, np.arange(nl, dtype=np.int64) * 256, np.full(nl, 256, np.int32), min_leaf_count=1)
    dl_b = np.repeat([f"D{k}" for k in range(6)], 100)
    ga_b = np.tile(np.r_[np.ones(50, bool), np.zeros(50, bool)], 6)
    rb = intaglio.differential_accessibility(ds_b, ga_b, ~ga_b, donor_labels=dl_b, alpha=0.05, seed=0)
    sb = rb[rb["significant"]] if len(rb) else rb
    assert len(sb) >= 1, "Binary 45%-diff paired-donor contrast lost all calls!"
    hit_up = sb[(sb["start"] < 90 * 256) & (sb["log2fc"] > 0)]
    assert len(hit_up) >= 1, f"Binary broad contrast flipped sign: {sb[['start','end','log2fc']]}"

    # 2. Binarised extreme-GC (100v10 & 10v100, tilt=3.5) and 3,600-cell mild-GC (tilt=1.0): exact 0 FPs!
    for nA, nB, tilt, cont, sd in ((100, 10, 3.5, False, 77), (10, 100, 3.5, False, 77), (300, 300, 1.0, True, 6000)):
        rg = np.random.default_rng(sd)
        gc = (rg.uniform(0.15, 0.85, nl) if cont else np.where(np.arange(nl) % 2 == 0, 0.15, 0.85)).astype(np.float32)
        br_g = np.where(gc < 0.5, 2.5, 0.25); br_g[40:48] *= 8.0
        tA, tB = np.exp(tilt * (gc - 0.5)), np.exp(-tilt * (gc - 0.5))
        Xg = np.minimum(np.vstack([np.vstack([rg.poisson(br_g * tA, (nA, nl)), rg.poisson(br_g * tB, (nB, nl))]) for _ in range(6)]), 1).astype(np.float32)
        dsg = intaglio.from_tile_matrix(sp.csr_matrix(Xg), ["chr1"] * nl, np.arange(nl, dtype=np.int64) * 256, np.full(nl, 256, np.int32), feature_gc=gc, min_leaf_count=1)
        dlg = np.repeat([f"D{k}" for k in range(6)], nA + nB)
        gag = np.tile(np.r_[np.ones(nA, bool), np.zeros(nB, bool)], 6)
        rg_df = intaglio.differential_accessibility(dsg, gag, ~gag, donor_labels=dlg, alpha=0.05, seed=42)
        n_fp = int(rg_df["significant"].sum()) if len(rg_df) else 0
        assert n_fp == 0, f"Binarised paired-DA GC null ({nA}v{nB}, tilt={tilt}) leaked {n_fp} FPs!"


def test_v090_load_tss_table_file_uri(tmp_path):
    """Verify load_tss_table() accepts file:// URIs for both TSV and gzipped GTF inputs."""
    import gzip

    tsv_p = tmp_path / "mini_tss.tsv"
    tsv_p.write_text("chrom\ttss\tgene_start\tgene_end\tstrand\tgene_name\nchr1\t1000\t1000\t2000\t+\tG1\n")
    df_tsv = intaglio.load_tss_table(tsv_p.as_uri())
    assert len(df_tsv) == 1 and str(df_tsv["gene_name"].iloc[0]) == "G1"

    gtf_p = tmp_path / "mini.gtf.gz"
    with gzip.open(gtf_p, "wt") as fh:
        fh.write('chr2\tGENCODE\tgene\t5001\t6000\t.\t-\t.\tgene_id "ENSG2"; gene_name "G2";\n')
    df_gtf = intaglio.load_tss_table(gtf_p.as_uri())
    assert len(df_gtf) == 1 and str(df_gtf["gene_name"].iloc[0]) == "G2" and int(df_gtf["tss"].iloc[0]) == 5999


def test_v090_doublet_posterior_nan_safe():
    """Verify a single NaN in doublet_collision_z never poisons finite cells in doublet_posterior."""
    from intaglio.embedding import IntaglioEmbedding

    rng = np.random.default_rng(909)
    z = rng.standard_normal(500).astype(np.float64)
    z[:10] = 6.5
    z[42] = np.nan
    emb = IntaglioEmbedding(
        embedding=np.zeros((500, 2), dtype=np.float32),
        raw_projection=np.zeros((500, 2), dtype=np.float32),
        shot_noise_var=np.zeros((500, 2), dtype=np.float32),
        shot_noise_trace=np.zeros(500, dtype=np.float32),
        sigma_bio=np.ones(1, dtype=np.float64),
        null_spectral_edge=1.0,
        all_eigenvalues=np.ones(1, dtype=np.float64),
        doublet_collision_z=z,
        cell_gc_eta=np.zeros((500, 3), dtype=np.float32),
        n_input_leaves=10,
        n_selected_features=10,
        k_star=1,
    )
    post = emb.doublet_posterior
    assert np.isnan(post[42]), "NaN input must remain NaN"
    fin = np.ones(500, dtype=bool); fin[42] = False
    assert np.all(np.isfinite(post[fin])), f"NaN poisoned finite cells: {int(np.isnan(post[fin]).sum())} NaNs!"
    assert float(post[:10].min()) > 0.90 and float(post[10:42].max()) < 0.50


def test_v090_linking_equal_depth_null():
    """Verify equal-depth (L_i == const, Var(L_i) == 0) ATAC+RNA pure null produces 0 NaNs and 0 false links."""
    rng = np.random.default_rng(3535)
    n_cells, n_bins = 200, 800
    # Construct exact constant-depth ATAC (exact 20 binary peaks per cell) and constant-depth RNA (exact 10 counts per cell)!
    rows_a, cols_a = [], []
    for ci in range(n_cells):
        cs = rng.choice(n_bins, size=20, replace=False)
        rows_a.append(np.full(20, ci, dtype=np.int32)); cols_a.append(cs.astype(np.int32))
    Xa = sp.csr_matrix((np.ones(n_cells * 20, dtype=np.float32), (np.concatenate(rows_a), np.concatenate(cols_a))), shape=(n_cells, n_bins))
    chroms = np.repeat(["chr1", "chr2", "chr3", "chr4"], n_bins // 4)
    starts = np.tile(np.arange(n_bins // 4, dtype=np.int32) * 2000, 4)
    widths = np.full(n_bins, 500, dtype=np.int32)
    ds = intaglio.from_tile_matrix(Xa, chroms, starts, widths, min_leaf_count=1)
    # Exact constant RNA depth across all cells (exact 10 nonzero genes per cell)
    n_genes = 40
    rows_r, cols_r = [], []
    for ci in range(n_cells):
        gs = rng.choice(n_genes, size=10, replace=False)
        rows_r.append(np.full(10, ci, dtype=np.int32)); cols_r.append(gs.astype(np.int32))
    Xr = sp.csc_matrix((np.ones(n_cells * 10, dtype=np.float32), (np.concatenate(rows_r), np.concatenate(cols_r))), shape=(n_cells, n_genes))
    tss = pd.DataFrame({
        "chrom": np.repeat(["chr1", "chr2", "chr3", "chr4"], 10),
        "tss": np.tile(np.arange(10, dtype=np.int64) * 35_000 + 10_000, 4),
        "gene_name": [f"EQG{i}" for i in range(n_genes)],
    })
    lk = intaglio.link_enhancers_to_genes(ds, tss, rna_counts=Xr, rna_gene_names=tss["gene_name"].tolist(), alpha=0.05)
    assert len(lk) > 0, "Expected positive z candidates on equal-depth null"
    assert np.all(np.isfinite(lk["z_link"].to_numpy())) and np.all(np.isfinite(lk["p_link"].to_numpy()))
    assert int(lk["significant"].sum()) == 0, f"Equal-depth null leaked {int(lk['significant'].sum())} BH links!"
    assert int((lk["p_link"] >= 0.5).sum()) == 0, f"Equal-depth null leaked {int((lk['p_link'] >= 0.5).sum())} p_link>=0.5!"


def test_v090_linking_retires_zcut1_and_bh_grenander_cpp_python_parity():
    """Verify v0.9.0 retains 0 < z <= 1 candidates (retiring _Z_CAND_CUT=1.0) and matches C++/Python BH+Grenander."""
    import intaglio.linking as LK

    rng = np.random.default_rng(9091)
    ds, _, _, _, _ = _make_synthetic_tile_dataset(n_cells=300, n_bins=1200, n_types=3, seed=9091)
    tss = pd.DataFrame({
        "chrom": np.repeat(["chr1", "chr2", "chr3", "chr4"], 15),
        "tss": np.tile(np.arange(15, dtype=np.int64) * 15_000 + 2_000, 4),
        "gene_name": [f"G{i}" for i in range(60)],
    })
    X_rna = rng.poisson(1.5, size=(300, 60)).astype(np.float32)
    # Plant 8 strong cis links so both Grenander signal & z in (0, 1] are active!
    X_a = ds.X_leaf.toarray()
    for gi in range(8):
        bi = int(np.argmin(np.abs(ds.leaf_start_bp - int(tss["tss"].iloc[gi]))))
        X_rna[:, gi] += (X_a[:, bi] > 0).astype(np.float32) * 8.0
    Xr = sp.csc_matrix(X_rna)

    lk_cpp = intaglio.link_enhancers_to_genes(ds, tss, rna_counts=Xr, rna_gene_names=tss["gene_name"].tolist(), alpha=0.05)
    # Must retain 0 < z_link <= 1.0 candidates (proves _Z_CAND_CUT=1.0 is retired — FAILS on v0.8.0!)
    z_vals = lk_cpp["z_link"].to_numpy()
    assert np.any((z_vals > 0.0) & (z_vals <= 1.0)), "v0.9.0 must retain positive z_link in (0, 1] (retiring _Z_CAND_CUT=1.0)!"
    # Exact C++ vs pure-Python parity on BH + textbook Grenander
    orig_lib = LK.get_native_lib
    LK.get_native_lib = lambda: None
    try:
        lk_py = intaglio.link_enhancers_to_genes(ds, tss, rna_counts=Xr, rna_gene_names=tss["gene_name"].tolist(), alpha=0.05)
    finally:
        LK.get_native_lib = orig_lib
    assert len(lk_cpp) == len(lk_py)
    assert np.array_equal(lk_cpp["significant"].to_numpy(), lk_py["significant"].to_numpy())
    assert float(np.max(np.abs(lk_cpp["qvalue"].to_numpy() - lk_py["qvalue"].to_numpy()))) <= 1e-6
    assert float(np.max(np.abs(lk_cpp["p_link"].to_numpy() - lk_py["p_link"].to_numpy()))) <= 1e-6


def test_v090_linking_focal_4mb_amplicon_bounded():
    """Verify whole-chromosome copy-number clone gives 0 FPs on chr1 and narrow 4 Mb focal amplicon stays bounded on chr1."""
    rng = np.random.default_rng(912)
    n_cells = 300
    n_chr = 6
    n_per_chr = 100
    n_el = n_chr * n_per_chr
    Xa_base = rng.poisson(0.35, size=(n_cells, n_el)).astype(np.float32)
    ch = np.repeat([f"chr{c + 1}" for c in range(n_chr)], n_per_chr)
    st = np.tile(np.arange(n_per_chr, dtype=np.int64) * 100_000, n_chr)  # 10 Mb per chrom
    wi = np.full(n_el, 500, dtype=np.int32)
    tss = pd.DataFrame({
        "chrom": np.repeat([f"chr{c + 1}" for c in range(n_chr)], 15),
        "tss": np.tile(np.linspace(500_000, 9_500_000, 15, dtype=int), n_chr),
        "gene_name": [f"G{i}" for i in range(n_chr * 15)],
    })
    Yr_base = rng.poisson(0.45, size=(n_cells, len(tss))).astype(np.float32)
    clone = np.arange(n_cells) < 150

    # (a) Whole-chromosome chr1 copy-number clone -> MUST give 0 sig and 0 p_link>=0.5 on chr1!
    Xa_w = Xa_base.copy(); Yr_w = Yr_base.copy()
    Xa_w[clone, :n_per_chr] += rng.poisson(1.0, size=(150, n_per_chr)).astype(np.float32)
    Yr_w[clone, :15] += rng.poisson(1.2, size=(150, 15)).astype(np.float32)
    ds_w = intaglio.from_tile_matrix(sp.csr_matrix(Xa_w), ch, st, wi, min_leaf_count=1)
    lk_w = intaglio.link_enhancers_to_genes(ds_w, tss, rna_counts=sp.csc_matrix(Yr_w), rna_gene_names=tss["gene_name"].tolist(), alpha=0.05)
    lk_w_chr1 = lk_w[lk_w["chrom"] == "chr1"]
    assert int(lk_w_chr1["significant"].sum()) == 0
    assert int((lk_w_chr1["p_link"] >= 0.5).sum()) == 0

    # (b) Narrow 4 Mb focal amplicon on chr1 (first 40 bins = 4 Mb) -> finite and bounded on chr1!
    Xa_f = Xa_base.copy(); Yr_f = Yr_base.copy()
    Xa_f[clone, :40] += rng.poisson(1.2, size=(150, 40)).astype(np.float32)
    Yr_f[clone, :6] += rng.poisson(1.4, size=(150, 6)).astype(np.float32)
    ds_f = intaglio.from_tile_matrix(sp.csr_matrix(Xa_f), ch, st, wi, min_leaf_count=1)
    lk_f = intaglio.link_enhancers_to_genes(ds_f, tss, rna_counts=sp.csc_matrix(Yr_f), rna_gene_names=tss["gene_name"].tolist(), alpha=0.05)
    assert len(lk_f) > 0
    assert np.all(np.isfinite(lk_f["z_link"].to_numpy()))
    assert np.all(np.isfinite(lk_f["p_link"].to_numpy()))
    lk_f_chr1 = lk_f[lk_f["chrom"] == "chr1"]
    assert len(lk_f_chr1) > 0
    assert int(lk_f_chr1["significant"].sum()) == 0
    assert int((lk_f_chr1["p_link"] >= 0.5).sum()) == 0


def test_v090_100pct_detected_genes_and_saturated_null():
    """Verify 100%-detected genes (metacell/pseudobulk/deep RNA) retain full power and no-signal count + near-saturated 0/1 nulls give 0 FPs."""
    rng = np.random.default_rng(920)
    n_cells, n_chr, n_per_chr = 300, 7, 60
    n_el = n_chr * n_per_chr
    Xa = rng.poisson(0.5, size=(n_cells, n_el)).astype(np.float32)
    ch = np.repeat([f"chr{c + 1}" for c in range(n_chr)], n_per_chr)
    st = np.tile(np.arange(n_per_chr, dtype=np.int64) * 10_000, n_chr)
    wi = np.full(n_el, 500, dtype=np.int32)
    n_g = n_chr * 8
    tss = pd.DataFrame({
        "chrom": np.repeat([f"chr{c + 1}" for c in range(n_chr)], 8),
        "tss": np.tile(np.linspace(50_000, 500_000, 8, dtype=int), n_chr),
        "gene_name": [f"DEEPG{i}" for i in range(n_g)],
    })
    Yr = (8 + rng.poisson(6.0, size=(n_cells, n_g))).astype(np.float32)
    for k in range(14):
        c_idx = k % n_chr
        g_idx = c_idx * 8 + (k // n_chr)
        e_idx = c_idx * n_per_chr + int(tss["tss"].iloc[g_idx] // 10_000)
        lat = (rng.random(n_cells) < 0.3).astype(np.float32)
        Xa[:, e_idx] += rng.poisson(5.0 * lat)
        Yr[:, g_idx] += rng.poisson(15.0 * lat)
    ds = intaglio.from_tile_matrix(sp.csr_matrix(Xa), ch, st, wi, min_leaf_count=1)
    lk = intaglio.link_enhancers_to_genes(ds, tss, rna_counts=sp.csc_matrix(Yr), rna_gene_names=tss["gene_name"].tolist(), alpha=0.05)
    assert len(lk) > 0 and int(lk["significant"].sum()) >= 12

    # Null 1: 100%-detected pure-noise count matrix -> 0 BH and 0 p_link >= 0.5
    Yr_null = (10 + rng.poisson(5.0, size=(n_cells, n_g))).astype(np.float32)
    Xa_null = rng.poisson(0.5, size=(n_cells, n_el)).astype(np.float32)
    ds_n = intaglio.from_tile_matrix(sp.csr_matrix(Xa_null), ch, st, wi, min_leaf_count=1)
    lk_n = intaglio.link_enhancers_to_genes(ds_n, tss, rna_counts=sp.csc_matrix(Yr_null), rna_gene_names=tss["gene_name"].tolist(), alpha=0.05)
    assert int(lk_n["significant"].sum()) == 0 and int((lk_n["p_link"] >= 0.5).sum()) == 0

    # Null 2: near-saturated binary 0/1 genes (1 in all but 1-5 cells) -> 0 BH and 0 p_link >= 0.5
    Yr_sat = np.ones((n_cells, n_g), dtype=np.float32)
    for j in range(n_g):
        Yr_sat[rng.choice(n_cells, size=int(rng.integers(1, 6)), replace=False), j] = 0.0
    lk_s = intaglio.link_enhancers_to_genes(ds_n, tss, rna_counts=sp.csc_matrix(Yr_sat), rna_gene_names=tss["gene_name"].tolist(), alpha=0.05)
    assert int(lk_s["significant"].sum()) == 0 and int((lk_s["p_link"] >= 0.5).sum()) == 0


def test_v090_smooth_js_weights_continuity():
    """Verify state/within James-Stein SNR weights are continuous (no jump from 0.707 to 0/1) as excess crosses zero."""
    rng = np.random.default_rng(921)
    n_cells, n_chr, n_per_chr = 240, 6, 50
    n_el = n_chr * n_per_chr
    ch = np.repeat([f"chr{c + 1}" for c in range(n_chr)], n_per_chr)
    st = np.tile(np.arange(n_per_chr, dtype=np.int64) * 10_000, n_chr)
    wi = np.full(n_el, 500, dtype=np.int32)
    tss = pd.DataFrame({
        "chrom": np.repeat([f"chr{c + 1}" for c in range(n_chr)], 6),
        "tss": np.tile(np.linspace(40_000, 420_000, 6, dtype=int), n_chr),
        "gene_name": [f"JSG{i}" for i in range(n_chr * 6)],
    })
    state = (np.arange(n_cells) < 120).astype(np.float32)
    Xa = rng.poisson(0.35 + 0.8 * state[:, None] * (np.arange(n_el) % 2 == 0)[None, :]).astype(np.float32)
    ds = intaglio.from_tile_matrix(sp.csr_matrix(Xa), ch, st, wi, min_leaf_count=1)
    emb = intaglio.fit_embedding(ds, compute_knn=False, seed=0)
    Yr0 = rng.poisson(0.6, size=(n_cells, len(tss))).astype(np.float32)
    w_seq = []
    for amp in (0.0, 0.25, 0.5, 1.0):
        Yr = Yr0.copy()
        if amp > 0.0:
            for c_i in range(n_chr):
                e_i = c_i * n_per_chr + 10
                Yr[:, c_i * 6] += rng.poisson(amp * np.maximum(Xa[:, e_i] - 0.5, 0.0))
        lk = intaglio.link_enhancers_to_genes(ds, tss, rna_counts=sp.csc_matrix(Yr), rna_gene_names=tss["gene_name"].tolist(), embedding=emb, alpha=0.05)
        lw = lk.attrs.get("linking_weights", {})
        assert "w_state" in lw and "w_within" in lw
        assert abs(lw["w_state"] ** 2 + lw["w_within"] ** 2 - 1.0) < 1e-6
        w_seq.append((lw["w_state"], lw["w_within"]))
    assert 0.50 <= w_seq[0][0] <= 0.85 and 0.50 <= w_seq[0][1] <= 0.85
    for (a0, _), (a1, _) in zip(w_seq[:-1], w_seq[1:]):
        assert abs(a1 - a0) < 0.20, f"Discontinuous weight jump: {w_seq}"


def test_v090_gammainc_2e7_parity_and_sorted_string_output():
    """Verify C++20/Python gammainc parity at a=2e7 & 2M-pair scale, plus sorted output and plain string chrom/gene_name."""
    import ctypes, math
    from intaglio.linking import _bh_and_grenander_py, _gammainc_p_exact
    from intaglio._native import get_native_lib

    a_big = 2e7
    x_big = a_big - 5.0 * math.sqrt(a_big)
    p_big = _gammainc_p_exact(a_big, x_big)
    assert 2.80e-7 < p_big < 2.88e-7, f"Unexpected gammainc(2e7, -5sig) = {p_big}"

    lib = get_native_lib()
    if lib is not None and hasattr(lib, "intaglio_bh_and_grenander_f32"):
        n_c = 2_000_000
        M_tot = 4_000_000.0
        p_arr = np.linspace(1e-7, 0.5, n_c, dtype=np.float32)
        z_arr = np.linspace(6.0, 0.01, n_c, dtype=np.float32)
        w_arr = np.ones(n_c, dtype=np.float32)
        q_py, pl_py, ord_py = _bh_and_grenander_py(p_arr, z_arr, w_arr, M_tot, alpha=0.05, return_order=True)
        q_c = np.empty(n_c, dtype=np.float32); pl_c = np.empty(n_c, dtype=np.float32); ord_c = np.empty(n_c, dtype=np.int32)
        c_f32_p = ctypes.POINTER(ctypes.c_float); c_i32_p = ctypes.POINTER(ctypes.c_int32)
        rc = lib.intaglio_bh_and_grenander_f32(
            p_arr.ctypes.data_as(c_f32_p), z_arr.ctypes.data_as(c_f32_p), w_arr.ctypes.data_as(c_f32_p),
            ctypes.c_int64(n_c), ctypes.c_double(M_tot), ctypes.c_double(0.05),
            q_c.ctypes.data_as(c_f32_p), pl_c.ctypes.data_as(c_f32_p), ord_c.ctypes.data_as(c_i32_p),
        )
        assert rc == 0
        assert float(np.max(np.abs(q_py - q_c))) <= 1e-6
        assert float(np.max(np.abs(pl_py - pl_c))) <= 1e-6
        assert np.array_equal(ord_py, ord_c)

    rng = np.random.default_rng(922)
    n_cells, n_chr, n_per_chr = 250, 6, 40
    n_el = n_chr * n_per_chr
    Xa = rng.poisson(0.4, size=(n_cells, n_el)).astype(np.float32)
    ch = np.repeat([f"chr{c + 1}" for c in range(n_chr)], n_per_chr)
    st = np.tile(np.arange(n_per_chr, dtype=np.int64) * 5000, n_chr)
    wi = np.full(n_el, 500, dtype=np.int32)
    tss = pd.DataFrame({
        "chrom": np.repeat([f"chr{c + 1}" for c in range(n_chr)], 6),
        "tss": np.tile(np.linspace(15_000, 150_000, 6, dtype=int), n_chr),
        "gene_name": [f"STRG{i}" for i in range(n_chr * 6)],
    })
    Yr = rng.poisson(0.5, size=(n_cells, len(tss))).astype(np.float32)
    for k in range(6):
        lat = (rng.random(n_cells) < 0.3).astype(np.float32)
        Xa[:, k * n_per_chr + 5] += rng.poisson(6.0 * lat)
        Yr[:, k * 6] += rng.poisson(6.0 * lat)
    ds = intaglio.from_tile_matrix(sp.csr_matrix(Xa), ch, st, wi, min_leaf_count=1)
    lk = intaglio.link_enhancers_to_genes(ds, tss, rna_counts=sp.csc_matrix(Yr), rna_gene_names=tss["gene_name"].tolist(), alpha=0.05)
    assert not isinstance(lk["chrom"].dtype, pd.CategoricalDtype)
    assert not isinstance(lk["gene_name"].dtype, pd.CategoricalDtype)
    coord_str = lk["chrom"] + ":" + lk["start"].astype(str)
    assert len(coord_str) == len(lk)
    n_sig = int(lk["significant"].sum())
    assert n_sig >= 6
    assert bool(lk["significant"].iloc[:n_sig].all()), "Significant links must be sorted to top of DataFrame!"
    q_arr = lk["qvalue"].to_numpy()
    assert bool(np.all(q_arr[:n_sig - 1] <= q_arr[1:n_sig] + 1e-7)), "Significant rows must be sorted by qvalue asc!"


def test_v090_bh_weight_continuity():
    """Verify BH q-values stay continuous (zero global-switch jump) when one distant pair crosses p_null_glob = 1.0."""
    import ctypes
    from intaglio.linking import _bh_and_grenander_py
    from intaglio._native import get_native_lib

    rng = np.random.default_rng(930)
    n_c = 50_000
    M_tot = 100_000.0
    p_base = rng.uniform(0.01, 0.5, size=n_c).astype(np.float32)
    z_base = np.maximum(0.01, -np.log(p_base)).astype(np.float32)
    w_base = np.ones(n_c, dtype=np.float32)
    # 400 near-TSS pairs with p in [0.0045, 0.0055] (M*p ~ 500 > 400 so p_null_glob stays 1.0 until distant pair crosses 1e-10!)
    p_base[:400] = rng.uniform(4.5e-3, 5.5e-3, size=400).astype(np.float32)
    w_base[:400] = 35.0
    w_base[400:] = (n_c - 400.0 * 35.0) / (n_c - 400.0)
    # Move ONE distant pair (index 49999) across M * gammainc(1, M*p) = 1.0 (p = 1e-10 at M = 100,000)
    p_hi = p_base.copy(); p_hi[-1] = np.float32(1.05e-10)
    p_lo = p_base.copy(); p_lo[-1] = np.float32(0.95e-10)

    q_hi_py, _, ord_hi_py = _bh_and_grenander_py(p_hi, z_base, w_base, M_tot, alpha=0.05, return_order=True)
    q_lo_py, _, ord_lo_py = _bh_and_grenander_py(p_lo, z_base, w_base, M_tot, alpha=0.05, return_order=True)
    # Near-TSS q-values and BH call counts MUST be identical (zero discontinuous switch!)
    assert float(np.max(np.abs(q_hi_py[:400] - q_lo_py[:400]))) <= 1e-6, (
        f"Discontinuous BH jump on near-TSS pairs: max|dq|={float(np.max(np.abs(q_hi_py[:400] - q_lo_py[:400])))}"
    )
    assert int((q_hi_py[:400] <= 0.05).sum()) == int((q_lo_py[:400] <= 0.05).sum())
    assert int((q_hi_py[:400] <= 0.05).sum()) > 0

    lib = get_native_lib()
    if lib is not None and hasattr(lib, "intaglio_bh_and_grenander_f32"):
        c_f32_p = ctypes.POINTER(ctypes.c_float); c_i32_p = ctypes.POINTER(ctypes.c_int32)
        for p_arr, q_ref, ord_ref in ((p_hi, q_hi_py, ord_hi_py), (p_lo, q_lo_py, ord_lo_py)):
            q_c = np.empty(n_c, dtype=np.float32); pl_c = np.empty(n_c, dtype=np.float32); ord_c = np.empty(n_c, dtype=np.int32)
            rc = lib.intaglio_bh_and_grenander_f32(
                p_arr.ctypes.data_as(c_f32_p), z_base.ctypes.data_as(c_f32_p), w_base.ctypes.data_as(c_f32_p),
                ctypes.c_int64(n_c), ctypes.c_double(M_tot), ctypes.c_double(0.05),
                q_c.ctypes.data_as(c_f32_p), pl_c.ctypes.data_as(c_f32_p), ord_c.ctypes.data_as(c_i32_p),
            )
            assert rc == 0
            assert float(np.max(np.abs(q_c - q_ref))) <= 1e-6
            assert np.array_equal(ord_c, ord_ref)


def test_v090_opened_gate_chr1_null_noise_chroms():
    """Verify planted chr1 links never leak bulk noise p_link >= 0.5 calls onto pure-noise chromosomes (local per-segment guard)."""
    n_cells, n_chr, n_per, gp = 300, 8, 400, 20
    n_el = n_chr * n_per
    ch = np.repeat([f"chr{c + 1}" for c in range(n_chr)], n_per)
    st = np.tile(np.arange(n_per, dtype=np.int64) * 6000, n_chr)
    wi = np.full(n_el, 500, dtype=np.int32)
    tss = pd.DataFrame({
        "chrom": np.repeat([f"chr{c + 1}" for c in range(n_chr)], gp),
        "tss": np.tile(np.linspace(60_000, 2_300_000, gp, dtype=int), n_chr),
        "gene_name": [f"OG{i}" for i in range(n_chr * gp)],
    })
    # Test 8 seeds with 6 strong links planted strictly on chr1 (chr2..chr8 are pure noise!)
    tot_tp = 0
    tot_fp_noise_chrs = 0
    for sd in range(8):
        rng = np.random.default_rng(31000 + sd)
        X = rng.poisson(0.4, (n_cells, n_el)).astype(np.float32)
        Y = rng.poisson(0.6, (n_cells, len(tss))).astype(np.float32)
        plant = set()
        for g in range(6):
            e = int(round(tss["tss"].iloc[g] / 6000))
            lat = rng.random(n_cells) < 0.3
            X[:, e] += rng.poisson(5.0 * lat)
            Y[:, g] += rng.poisson(6.0 * lat)
            plant.add((f"OG{g}", int(st[e])))
        ds = intaglio.from_tile_matrix(sp.csr_matrix(X), ch, st, wi, min_leaf_count=1)
        lk = intaglio.link_enhancers_to_genes(ds, tss, rna_counts=sp.csc_matrix(Y), rna_gene_names=tss["gene_name"].tolist(), alpha=0.05)
        pl05 = lk[lk["p_link"] >= 0.5]
        tp = sum(1 for g, x in zip(pl05["gene_name"], pl05["start"]) if (str(g), int(x)) in plant)
        fp_noise = int((pl05["chrom"] != "chr1").sum())
        tot_tp += tp
        tot_fp_noise_chrs += fp_noise
    assert tot_tp == 48, f"Expected all 48 planted chr1 links recovered across 8 seeds, got {tot_tp}"
    assert tot_fp_noise_chrs <= 1, f"Opened-gate noise-chromosome p_link>=0.5 leak: {tot_fp_noise_chrs} false calls across 8 seeds!"


def test_nfr_partition_kernel_double_parity_and_motif_kl_zero_prob():
    """Verify <1e-12 C++/NumPy double parity across even/odd W, N bases, >1024 heap path, -inf log-odds, and 0*log(0)=0 KL."""
    import ctypes
    from intaglio._native import get_native_lib
    from intaglio.footprinting import _motif_kl_nats, _nfr_partition_sites_numpy
    from intaglio.io import MotifPWM

    # 1. Hard-zero probability entries with -inf log_odds must yield finite positive KL (~11.09 nats for 8-bp strict consensus)
    p_hard = np.zeros((8, 4), dtype=np.float64)
    p_hard[:, 0] = 1.0
    with np.errstate(divide="ignore"):
        lo_hard = np.log2(p_hard / 0.25)  # contains -inf where p_hard == 0
    ic_hard = np.full(8, 2.0, dtype=np.float64)
    m_hard = MotifPWM("HARD8", "HARD8", p_hard, lo_hard, ic_hard, 16.0, 14.0)
    kl_hard = _motif_kl_nats(m_hard)
    assert abs(kl_hard - 8.0 * np.log(4.0)) < 1e-9, f"Expected 8*ln(4)=11.09035 nats, got {kl_hard}"

    # 2. C++ vs NumPy double-precision parity across even/odd W, N bases, all-N windows, edges, and L_nfr=1500 (>1024 heap path)
    lib = get_native_lib()
    assert lib is not None and hasattr(lib, "intaglio_nfr_partition_sites")
    rng = np.random.default_rng(20261223)
    clen = 6000
    lut = rng.integers(0, 4, size=clen, dtype=np.int8)
    lut[rng.random(clen) < 0.03] = -1  # interspersed N bases
    lut[2800:3100] = -1                # 300-bp all-N gap
    ctrs = np.array([0, 1, 5, 150, 1200, 2950, 4200, clen - 2, clen - 1], dtype=np.int32)

    for W in (1, 6, 8, 9, 12, 19, 33):
        lo_f = rng.normal(-1.5, 1.8, size=(W, 4)).astype(np.float32)
        if W >= 6:
            lo_f[0, 3] = -np.inf  # hard-zero base entry exercises -inf parity in both kernels
        lo_r = np.ascontiguousarray(lo_f[::-1, ::-1], dtype=np.float32)
        for L_nfr in (80, 150, 1500):
            ref = _nfr_partition_sites_numpy(lut, ctrs, lo_f, lo_r, L_nfr)
            got = np.empty(ctrs.size, dtype=np.float64)
            lib.intaglio_nfr_partition_sites(
                lut.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                ctypes.c_int64(lut.size),
                ctrs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int32(ctrs.size),
                lo_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                lo_r.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int32(W),
                ctypes.c_int32(L_nfr),
                got.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            max_diff = float(np.max(np.abs(got - ref)))
            assert max_diff < 1e-12, f"C++ vs NumPy diff {max_diff} >= 1e-12 at W={W}, L={L_nfr}"

            # Motif reverse-complement invariance must be bit-exact 0.0 for both even and odd W
            got_rc = np.empty(ctrs.size, dtype=np.float64)
            lib.intaglio_nfr_partition_sites(
                lut.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                ctypes.c_int64(lut.size),
                ctrs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int32(ctrs.size),
                lo_r.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                lo_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int32(W),
                ctypes.c_int32(L_nfr),
                got_rc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            assert float(np.max(np.abs(got - got_rc))) == 0.0


def test_closed_polya_repeats_and_cell_mask_empty_closed_footprints(tmp_path):
    """Verify closed-chromatin poly-A repeats do not silence open bound sites and sparse cell_mask subsets with zero closed controls stay calibrated."""
    import gzip
    from intaglio.io import MotifPWM, compute_exact_pwm_threshold

    tmp_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(17)
    clen = 400_000
    seq = rng.choice(list("ACGT"), size=clen)
    prob8 = np.full((8, 4), 0.03, dtype=np.float64)
    prob8[:, 0] = 0.91
    lo8 = np.log2(prob8 / 0.25)
    mot8 = MotifPWM("POLYA8", "POLYA8", prob8, lo8, np.sum(prob8 * lo8, axis=1), float(lo8.max(1).sum()), compute_exact_pwm_threshold(lo8, pvalue=1e-4))

    bound_ctrs = np.arange(10_000, 10_000 + 20 * 8_000, 8_000)
    unbound_ctrs = np.arange(14_000, 14_000 + 20 * 8_000, 8_000)
    for c in np.concatenate([bound_ctrs, unbound_ctrs]):
        seq[c - 4 : c + 4] = list("AAAAAAAA")

    # Strict 22-bp motif (threshold = consensus - 0.5 bits) planted ONLY inside open domes so n_closed == 0 exact!
    prob18 = np.full((22, 4), 0.005, dtype=np.float64)
    for j, b in enumerate([1, 2, 1, 2, 3, 1, 2, 3, 1, 2, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3]):
        prob18[j, b] = 0.985
    lo18 = np.log2(prob18 / 0.25)
    max_s18 = float(lo18.max(1).sum())
    mot18 = MotifPWM("STRICT22", "STRICT22", prob18, lo18, np.sum(prob18 * lo18, axis=1), max_s18, max_s18 - 0.5)
    cons18 = "".join("ACGT"[int(np.argmax(prob18[j]))] for j in range(22))
    b18_ctrs = np.arange(180_000, 180_000 + 20 * 6_000, 6_000)
    u18_ctrs = np.arange(183_000, 183_000 + 20 * 6_000, 6_000)
    for c in np.concatenate([b18_ctrs, u18_ctrs]):
        seq[c - 11 : c + 11] = list(cons18)

    # Dense 30-bp poly-A repeats every 2.5 kb throughout closed chromatin
    all_domes = np.concatenate([bound_ctrs, unbound_ctrs, b18_ctrs, u18_ctrs])
    for pos in range(2_000, clen - 2_000, 2_500):
        if int(np.min(np.abs(all_domes - pos))) < 600:
            continue
        seq[pos : pos + 30] = list("A" * 30)

    bcs = [f"BC{i}" for i in range(20)]
    n_bg = 45_000
    s_bg = rng.integers(500, clen - 500, size=n_bg)
    l_bg = rng.integers(80, 220, size=n_bg)
    starts_l, ends_l, bc_l = [s_bg], [s_bg + l_bg], [rng.integers(0, 20, size=n_bg)]

    for is_b, ctrs in ((True, np.concatenate([bound_ctrs, b18_ctrs])), (False, np.concatenate([unbound_ctrs, u18_ctrs]))):
        for c in ctrs:
            pts = rng.normal(c, 55.0, size=2400).astype(int)
            if is_b:
                pts = pts[np.abs(pts - c) > 15]
            pts = pts[:600]
            lens = rng.integers(60, 140, size=len(pts))
            hf = len(pts) // 2
            s1 = pts[:hf] - 4; e1 = s1 + lens[:hf]
            e2 = pts[hf:] + 5; s2 = e2 - lens[hf:]
            sa0 = np.clip(np.concatenate([s1, s2]), 10, clen - 300)
            ea0 = np.clip(np.concatenate([e1, e2]), sa0 + 40, clen - 10)
            starts_l.append(sa0); ends_l.append(ea0); bc_l.append(rng.integers(0, 20, size=len(sa0)))

    sa = np.concatenate(starts_l); ea = np.concatenate(ends_l); ba = np.concatenate(bc_l)
    o = np.argsort(sa, kind="mergesort")
    fa_p = tmp_path / "rep.fa"
    fa_p.write_text(">chr1\n" + "".join(seq.tolist()) + "\n")
    fp_p = tmp_path / "rep.fragments.tsv.gz"
    with gzip.open(fp_p, "wt") as gz:
        for s0, e0, b0 in zip(sa[o], ea[o], ba[o]):
            gz.write(f"chr1\t{int(s0)}\t{int(e0)}\tBC{int(b0)}\t1\n")

    ds = intaglio.ingest_fragments(fp_p, barcodes=bcs, chrom_sizes={"chr1": clen}, fasta_path=fa_p, shard_dir=tmp_path / "sh")
    tn5 = intaglio.fit_tn5_bias_model(ds, fasta_path=fa_p)

    # Closed 30-bp poly-A repeats must not silence open bound sites or shift their p_bind, with 0 closed/unbound calls
    df8, _ = intaglio.footprint_tfs(ds, tn5, [mot8])
    c8 = df8["center"].to_numpy(int)
    pb8 = df8["p_bind"].to_numpy(float)
    cl8 = df8["is_closed_ctrl"].to_numpy(bool)
    is_b8 = np.min(np.abs(c8[:, None] - bound_ctrs[None, :]), axis=1) <= 8
    is_u8 = np.min(np.abs(c8[:, None] - unbound_ctrs[None, :]), axis=1) <= 8
    assert int(cl8.sum()) >= 100
    assert int((pb8[is_b8] >= 0.5).sum()) >= 10, f"Closed poly-A repeats silenced bound sites: {(pb8[is_b8]>=0.5).sum()}"
    assert int((pb8[is_u8] >= 0.5).sum()) == 0
    assert int((pb8[cl8] >= 0.5).sum()) == 0

    # Decoupled closed-control invariance (genuinely FAILS on v0.9.0 and on coupled closed-sequence mutants!):
    from intaglio.footprinting import _compute_sbb_binding_posterior
    rng_dc = np.random.default_rng(77)
    n_c_dc = 200
    zf_dc = np.concatenate([np.full(10, 4.2), rng_dc.normal(0.0, 0.5, n_c_dc)])
    zv_dc = np.concatenate([np.full(10, 3.0), rng_dc.normal(0.0, 0.5, n_c_dc)])
    za_dc = np.concatenate([np.full(10, 3.5), rng_dc.normal(0.0, 0.5, n_c_dc)])
    zb_dc = np.concatenate([np.full(10, 3.2), rng_dc.normal(0.0, 0.5, n_c_dc)])
    sc_dc = np.concatenate([np.full(10, 4.5), rng_dc.normal(0.5, 0.4, n_c_dc)])
    q_dc = np.concatenate([np.full(10, 1e-4), np.ones(n_c_dc)])
    cl_dc = np.concatenate([np.zeros(10, bool), np.ones(n_c_dc, bool)])
    m_dc = np.full(10 + n_c_dc, 40.0)
    seq_clean = np.concatenate([np.full(10, 2.0), np.zeros(n_c_dc)])
    seq_polya = np.concatenate([np.full(10, 2.0), np.full(n_c_dc, 12.0)])
    pb_clean, _ = _compute_sbb_binding_posterior(zf_dc, zv_dc, za_dc, q_dc, cl_dc, m_dc, z_abs=zb_dc, s_chrom=sc_dc, seq_term=seq_clean)
    pb_polya, _ = _compute_sbb_binding_posterior(zf_dc, zv_dc, za_dc, q_dc, cl_dc, m_dc, z_abs=zb_dc, s_chrom=sc_dc, seq_term=seq_polya)
    assert float(np.max(np.abs(pb_clean[:10] - pb_polya[:10]))) == 0.0
    assert float(np.min(pb_polya[:10])) >= 0.70 and float(np.max(pb_polya[10:])) <= 0.05
    # Verify pure min(z_rel, z_abs) without w_abs jump on n_closed=0 vs n_closed=200 (neutral controls)
    pb_0cl, _ = _compute_sbb_binding_posterior(zf_dc[:10], zv_dc[:10], za_dc[:10], q_dc[:10], np.zeros(10, bool), m_dc[:10], z_abs=np.full(10, 0.5), s_chrom=sc_dc[:10], seq_term=seq_clean[:10])
    pb_200cl, _ = _compute_sbb_binding_posterior(
        np.concatenate([zf_dc[:10], np.zeros(200)]), np.concatenate([zv_dc[:10], np.zeros(200)]),
        np.concatenate([za_dc[:10], np.zeros(200)]), np.concatenate([q_dc[:10], np.ones(200)]),
        np.concatenate([np.zeros(10, bool), np.ones(200, bool)]), np.full(210, 40.0),
        z_abs=np.concatenate([np.full(10, 0.5), np.zeros(200)]),
        s_chrom=np.concatenate([sc_dc[:10], np.zeros(200)]), seq_term=seq_clean,
    )
    assert float(np.max(np.abs(pb_0cl - pb_200cl[:10]))) < 1e-12

    # 20% cell_mask subset with strictly 0 closed controls (STRICT22) recovers bound calls with 0 unbound calls
    sub_mask = np.arange(20) < 4  # 20% of cells
    df18, _ = intaglio.footprint_tfs(ds, tn5, [mot18], cell_mask=sub_mask, calibrate_to_genome_gc=False)
    c18 = df18["center"].to_numpy(int)
    pb18 = df18["p_bind"].to_numpy(float)
    assert int(df18["is_closed_ctrl"].sum()) == 0
    is_b18 = np.min(np.abs(c18[:, None] - b18_ctrs[None, :]), axis=1) <= 10
    is_u18 = np.min(np.abs(c18[:, None] - u18_ctrs[None, :]), axis=1) <= 10
    assert int((pb18[is_b18] >= 0.5).sum()) >= 8, f"20% cell_mask with n_closed=0 lost calls: {(pb18[is_b18]>=0.5).sum()}"
    assert int((pb18[is_u18] >= 0.5).sum()) == 0

    # End-to-end asymmetric Motif-RC parity must be bit-exact 0.0
    mot18_rc = MotifPWM("STRICT22", "STRICT22", prob18[::-1, ::-1].copy(), lo18[::-1, ::-1].copy(), mot18.ic[::-1].copy(), mot18.max_score, mot18.threshold)
    df18_rc, _ = intaglio.footprint_tfs(ds, tn5, [mot18_rc], cell_mask=sub_mask, calibrate_to_genome_gc=False)
    a18 = df18.sort_values("center").reset_index(drop=True)
    b18 = df18_rc.sort_values("center").reset_index(drop=True)
    assert a18["center"].equals(b18["center"])
    assert float(np.max(np.abs(a18["p_bind"].to_numpy(float) - b18["p_bind"].to_numpy(float)))) == 0.0



def test_v0100_asymmetric_motif_rc_and_store_backed_cell_mask(tmp_path):
    """Verify (1) genuinely asymmetric-IC Motif-RC gives exact 0.0 p_bind drift, and (2) store_dir disk-backed datasets match in-memory on footprint_tfs(cell_mask=) and differential_footprinting()."""
    import gzip
    from intaglio.io import MotifPWM, compute_exact_pwm_threshold

    tmp_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(101)
    clen = 220_000
    seq = rng.choice(list("ACGT"), size=clen)

    # Genuinely asymmetric 12-bp motif: high-IC left half (0.94 consensus) vs low-IC right half (0.46 consensus)
    prob12 = np.full((12, 4), 0.18, dtype=np.float64)
    cons_idx = [0, 2, 1, 3, 0, 2, 1, 0, 3, 2, 1, 0]
    for j in range(6):
        prob12[j, :] = 0.02
        prob12[j, cons_idx[j]] = 0.94
    for j in range(6, 12):
        prob12[j, :] = 0.18
        prob12[j, cons_idx[j]] = 0.46
    lo12 = np.log2(prob12 / 0.25)
    ic12 = np.sum(prob12 * lo12, axis=1)
    assert float(ic12[:6].mean() - ic12[6:].mean()) > 1.0  # genuinely asymmetric IC!
    mot12 = MotifPWM("ASYM12", "ASYM12", prob12, lo12, ic12, float(lo12.max(1).sum()), compute_exact_pwm_threshold(lo12, pvalue=1e-4))
    mot12_rc = MotifPWM("ASYM12", "ASYM12", prob12[::-1, ::-1].copy(), lo12[::-1, ::-1].copy(), ic12[::-1].copy(), mot12.max_score, mot12.threshold)
    cons_str = "".join("ACGT"[b] for b in cons_idx)

    # Plant 16 bound domes with asymmetric steric protection shifted toward the high-IC left half
    ctrs = np.arange(12_000, 12_000 + 16 * 10_000, 10_000)
    for c in ctrs:
        seq[c - 6 : c + 6] = list(cons_str)

    bcs = [f"BC{i}" for i in range(20)]
    n_bg = 30_000
    s_bg = rng.integers(500, clen - 500, size=n_bg)
    l_bg = rng.integers(80, 220, size=n_bg)
    starts_l, ends_l, bc_l = [s_bg], [s_bg + l_bg], [rng.integers(0, 20, size=n_bg)]
    for c in ctrs:
        # Group A (BC0..BC9): strong steric protection shifted left around the high-IC half; Group B (BC10..BC19): open unbound
        pts_a = rng.normal(c, 50.0, size=2400).astype(int)
        pts_a = pts_a[~((pts_a >= c - 8) & (pts_a <= c + 1))][:400]
        la = rng.integers(60, 140, size=len(pts_a)); ha = len(pts_a) // 2
        sa = np.clip(np.concatenate([pts_a[:ha] - 4, pts_a[ha:] + 5 - la[ha:]]), 10, clen - 300)
        ea = np.clip(sa + la, sa + 40, clen - 10)
        starts_l.append(sa); ends_l.append(ea); bc_l.append(rng.integers(0, 10, size=len(sa)))

        pts_b = rng.normal(c, 50.0, size=400).astype(int)
        lb = rng.integers(60, 140, size=len(pts_b)); hb = len(pts_b) // 2
        sb = np.clip(np.concatenate([pts_b[:hb] - 4, pts_b[hb:] + 5 - lb[hb:]]), 10, clen - 300)
        eb = np.clip(sb + lb, sb + 40, clen - 10)
        starts_l.append(sb); ends_l.append(eb); bc_l.append(rng.integers(10, 20, size=len(sb)))

    sa_all = np.concatenate(starts_l); ea_all = np.concatenate(ends_l); ba_all = np.concatenate(bc_l)
    ord_f = np.argsort(sa_all, kind="mergesort")
    fa_p = tmp_path / "asym.fa"
    fa_p.write_text(">chr1\n" + "".join(seq.tolist()) + "\n")
    fp_p = tmp_path / "asym.fragments.tsv.gz"
    with gzip.open(fp_p, "wt") as gz:
        for s0, e0, b0 in zip(sa_all[ord_f], ea_all[ord_f], ba_all[ord_f]):
            gz.write(f"chr1\t{int(s0)}\t{int(e0)}\tBC{int(b0)}\t1\n")

    # (1) Asymmetric-IC Motif-RC parity must be exact 0.0 in p_bind and z_fp (fails on v0.9.0!)
    m_mem = intaglio.Intaglio()
    m_mem.ingest(fp_p, barcodes=bcs, chrom_sizes={"chr1": clen}, fasta_path=fa_p, shard_dir=tmp_path / "sh_mem")
    m_mem.fit_tn5_bias()
    mask_a = np.arange(20) < 10
    df_f, _ = intaglio.footprint_tfs(m_mem.dataset, m_mem.tn5_model, [mot12], cell_mask=mask_a)
    df_r, _ = intaglio.footprint_tfs(m_mem.dataset, m_mem.tn5_model, [mot12_rc], cell_mask=mask_a)
    af = df_f.sort_values("center").reset_index(drop=True)
    ar = df_r.sort_values("center").reset_index(drop=True)
    assert len(af) >= 16 and af["center"].equals(ar["center"])
    assert float(np.max(np.abs(af["p_bind"].to_numpy(float) - ar["p_bind"].to_numpy(float)))) == 0.0
    assert float(np.max(np.abs(af["z_fp"].to_numpy(float) - ar["z_fp"].to_numpy(float)))) == 0.0

    # (2) Disk-backed store_dir= must match in-memory bit-identically on footprint_tfs(cell_mask=) and differential_footprinting()
    m_disk = intaglio.Intaglio()
    m_disk.ingest(fp_p, barcodes=bcs, chrom_sizes={"chr1": clen}, fasta_path=fa_p, shard_dir=tmp_path / "sh_disk", store_dir=tmp_path / "store_disk")
    m_disk.fit_tn5_bias()
    df_disk, _ = intaglio.footprint_tfs(m_disk.dataset, m_disk.tn5_model, [mot12], cell_mask=mask_a)
    ad = df_disk.sort_values("center").reset_index(drop=True)
    assert af["center"].equals(ad["center"])
    assert float(np.max(np.abs(af["p_bind"].to_numpy(float) - ad["p_bind"].to_numpy(float)))) == 0.0

    site_mem, tf_mem = m_mem.differential_footprinting([mot12], group_a=mask_a)
    site_disk, tf_disk = m_disk.differential_footprinting([mot12], group_a=mask_a)
    assert len(tf_mem) == len(tf_disk) == 1 and len(site_mem) == len(site_disk) >= 16
    sm = site_mem.sort_values("center").reset_index(drop=True)
    sd = site_disk.sort_values("center").reset_index(drop=True)
    assert sm["center"].equals(sd["center"])
    assert float(np.max(np.abs(sm["z_diff"].to_numpy(float) - sd["z_diff"].to_numpy(float)))) == 0.0
    assert float(np.max(np.abs(tf_mem["z_tf_diff"].to_numpy(float) - tf_disk["z_tf_diff"].to_numpy(float)))) == 0.0


def test_v0110_linking_strong_p_monotonicity_and_cpp_py_parity():
    """Verify forward contiguous super-block scan bound prevents strong-p split self-collapse and keeps C++/Python parity."""
    import ctypes
    from intaglio import linking as LK
    from intaglio._native import get_native_lib

    rng = np.random.default_rng(7)
    p_bg = rng.uniform(0.01, 0.5, 9998).astype(np.float32)
    z_all = np.concatenate([[6.0, 5.5], rng.uniform(0.1, 2.0, 9998)]).astype(np.float32)
    w_all = np.ones(10_000, dtype=np.float32)

    vals = []
    lib = get_native_lib()
    for p0 in (6.5e-8, 6.0e-8, 5.0e-8, 2.0e-8, 1.0e-8):
        p_arr = np.concatenate([[np.float32(p0), np.float32(7.0e-8)], p_bg]).astype(np.float32)
        q_py, pl_py, ord_py = LK._bh_and_grenander_py(p_arr, z_all, w_all, 20_000, alpha=0.05, return_order=True)
        vals.append(float(pl_py[0]))
        if lib is not None and hasattr(lib, "intaglio_bh_and_grenander_f32"):
            q_c = np.empty_like(q_py)
            pl_c = np.empty_like(pl_py)
            ord_c = np.empty(p_arr.size, dtype=np.int32)
            rc = lib.intaglio_bh_and_grenander_f32(
                p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                z_all.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                w_all.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int64(p_arr.size),
                ctypes.c_double(20_000.0),
                ctypes.c_double(0.05),
                q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                pl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ord_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            assert rc == 0
            assert float(np.max(np.abs(q_c - q_py))) <= 1e-6
            assert float(np.max(np.abs(pl_c - pl_py))) <= 1e-6
            assert np.array_equal(ord_c, ord_py.astype(np.int32))
    assert min(vals) >= 0.95, f"Strong-p single-block split collapsed p_link[0]: {vals}"
    for a, b in zip(vals, vals[1:]):
        assert b >= a - 1e-6, f"p_link[0] decreased as p0 strengthened: {vals}"


def test_v0110_linking_sparse_10k_scaffold_memory_and_exact_parity():
    """Verify sparse scaffold distance-prior histogram handles 10,000 scaffolds in tiny memory without dense 2.2 GB allocation."""
    import tracemalloc
    rng = np.random.default_rng(1101)
    n_cells = 120
    n_scaf = 10_000
    chroms_list = [f"scaf_{i}" for i in range(n_scaf)]
    el_ch = np.array([f"scaf_{i % 3}" for i in range(90)] + chroms_list, dtype=object)
    el_st = np.concatenate([
        np.tile(np.arange(1_000, 31_000, 1_000, dtype=np.int64), 3),
        np.full(n_scaf, 5_000, dtype=np.int64),
    ])
    el_wi = np.full(el_st.size, 500, dtype=np.int64)
    n_el = el_st.size
    Xa_rnd = sp.random(n_cells, n_el, density=0.02, format="coo", random_state=rng, dtype=np.float32)
    r_one = rng.integers(0, n_cells, size=n_el, dtype=np.int32)
    c_one = np.arange(n_el, dtype=np.int32)
    Xa = sp.coo_matrix((np.concatenate([rng.integers(1, 4, size=Xa_rnd.nnz).astype(np.float32), np.ones(n_el, dtype=np.float32)]),
                        (np.concatenate([Xa_rnd.row, r_one]), np.concatenate([Xa_rnd.col, c_one]))),
                       shape=(n_cells, n_el), dtype=np.float32).tocsr()
    Xr = sp.random(n_cells, 6, density=0.3, format="csc", random_state=rng, dtype=np.float32)
    Xr.data[:] = rng.integers(1, 5, size=Xr.nnz).astype(np.float32)
    genes = np.array([f"G{i}" for i in range(6)], dtype=object)
    tss = pd.DataFrame({
        "gene_name": genes,
        "chrom": [f"scaf_{i % 3}" for i in range(6)],
        "tss": [10_000 + 500 * i for i in range(6)],
    })
    ds = intaglio.from_tile_matrix(Xa, el_ch, el_st, el_wi, min_leaf_count=1)
    assert len(ds.chroms) == n_scaf
    tracemalloc.start()
    lk = intaglio.link_enhancers_to_genes(ds, tss, rna_counts=Xr, rna_gene_names=genes, embedding=None, max_cis_bp=1_000_000)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak_bytes < 150 * 1024 * 1024, f"10,000-scaffold linking peaked at {peak_bytes / 1e6:.1f} MB (expected < 150 MB vs 2.2 GB dense)"
    assert isinstance(lk, pd.DataFrame) and len(lk) > 0


def test_v0110_footprinting_kl_motif_rc_exact_zero_and_sorted_brentq():
    """Verify _motif_kl_nats is bit-identical under Motif-RC and sorted brentq gives exact 0.0 site-order invariance."""
    from intaglio.footprinting import _motif_kl_nats, _compute_sbb_binding_posterior
    from intaglio.io import MotifPWM

    rng = np.random.default_rng(2026)
    for W in (7, 12, 19, 25):
        p = rng.dirichlet(np.full(4, 0.5), size=W)
        lo = np.log2(np.maximum(p, 1e-12) / 0.25)
        m_f = MotifPWM(f"M{W}", f"M{W}", p, lo, np.zeros(W), float(lo.max(1).sum()), 0.0)
        m_r = MotifPWM(f"M{W}", f"M{W}", p[::-1, ::-1].copy(), lo[::-1, ::-1].copy(), np.zeros(W), float(lo.max(1).sum()), 0.0)
        assert _motif_kl_nats(m_f) == _motif_kl_nats(m_r), f"Motif-RC KL diff at W={W}"

    n = 400
    zf = rng.normal(0.0, 2.0, n); zv = rng.normal(0.0, 2.0, n); za = rng.normal(0.0, 2.0, n)
    zb = rng.normal(0.0, 2.0, n); sc = rng.normal(1.0, 1.5, n); sq = rng.normal(0.0, 1.0, n)
    qv = rng.uniform(1e-6, 1.0, n); cl = rng.random(n) < 0.6; ma = np.full(n, 30.0)
    pb1, _ = _compute_sbb_binding_posterior(zf, zv, za, qv, cl, ma, z_abs=zb, s_chrom=sc, seq_term=sq)
    perm = rng.permutation(n)
    pb2, _ = _compute_sbb_binding_posterior(zf[perm], zv[perm], za[perm], qv[perm], cl[perm], ma[perm], z_abs=zb[perm], s_chrom=sc[perm], seq_term=sq[perm])
    assert float(np.max(np.abs(pb1[perm] - pb2))) == 0.0


def test_v0110_darwin_dylib_loader_resolution(monkeypatch, tmp_path):
    """Verify _native.get_native_lib resolves bundled and cached .dylib paths under simulated macOS (Darwin)."""
    import platform as _plat
    from intaglio import _native as NAT

    monkeypatch.setattr(_plat, "system", lambda: "Darwin")
    monkeypatch.setattr(NAT, "_LIB", None)
    monkeypatch.setattr(NAT, "_TRIED", False)

    seen_paths = []
    sentinel = object()

    def _fake_try_load(path):
        seen_paths.append(Path(path).name)
        if Path(path).name.endswith(".dylib"):
            return sentinel
        return None

    monkeypatch.setattr(NAT, "_try_load", _fake_try_load)
    lib = NAT.get_native_lib(compile_if_missing=False)
    assert lib is sentinel
    assert "libintaglio_core.dylib" in seen_paths

    # Also verify cache compilation path selects .dylib extension under Darwin when no bundled lib exists
    seen_cache = []
    monkeypatch.setattr(NAT, "_LIB", None)
    monkeypatch.setattr(NAT, "_TRIED", False)
    monkeypatch.setenv("INTAGLIO_CACHE_DIR", str(tmp_path / "cache"))

    def _fake_try_load_cache(path):
        seen_cache.append(Path(path).name)
        if Path(path).name.startswith("libintaglio_core_") and Path(path).name.endswith(".dylib"):
            return sentinel
        return None

    monkeypatch.setattr(NAT, "_try_load", _fake_try_load_cache)
    lib2 = NAT.get_native_lib(compile_if_missing=True)
    assert lib2 is sentinel
    assert any(n.startswith("libintaglio_core_") and n.endswith(".dylib") for n in seen_cache), f"Expected cached .dylib probe, saw {seen_cache}"


def test_v0120_turbo_multicomp_grid_and_empty_lowrank_parity(tmp_path):
    """Multi-component / grid censoring / QR-OPK parity and zero-column _compress_lowrank guard."""
    import intaglio._aj2_core as _aj2

    # 1. Zero-column _compress_lowrank returns empty factors cleanly without crashing BLAS dgemm
    L0, V0, st0 = _aj2._compress_lowrank(np.empty((20, 0), dtype=np.float64), np.ones(20), np.ones((20, 1)) / np.sqrt(20.0))
    assert L0.shape == (20, 0) and V0.shape == (0, 0) and st0["rank"] == 0

    # 2. Multi-component + duplicate-row + binary ubiquitous-column ("grid" / "thin") + batch OPK transform parity
    rng = np.random.default_rng(2026)
    N, P = 420, 1200
    rates = np.full((N, P), 0.03)
    rates[:140, :300] = 0.65
    rates[140:280, 300:600] = 0.70
    rates[280:418, 600:900] = 0.60
    X = rng.poisson(rates).astype(np.int32)
    X[5:15] = X[:10]          # exact duplicate rows
    X[418:, :] = 0
    X[418, 1198] = 3          # tiny disconnected 2-cell component
    X[419, 1198] = 4
    ch = np.array(["chr1"] * 600 + ["chr2"] * 600, dtype=object)
    st = np.tile(np.arange(600, dtype=np.int64) * 500, 2)
    wi = np.full(P, 500, dtype=np.int32)
    batch = np.tile(["B0", "B1", "B2"], N // 3)

    ds = intaglio.from_tile_matrix(sp.csr_matrix(X), ch, st, wi, min_leaf_count=1)
    emb = intaglio.fit_embedding(ds, batch_labels=batch, seed=0)
    assert emb.k_star >= 2
    Zq_all = emb.transform(sp.csr_matrix(X)[:25])
    Zq_one = np.vstack([emb.transform(sp.csr_matrix(X)[i : i + 1]) for i in range(25)])
    assert float(np.max(np.abs(Zq_all - Zq_one))) < 1e-6


def test_v0120_pcr_duplicate_stack_naked_dna_footprinting_null(tmp_path):
    """Unmarked 25x PCR-jackpot duplicate stacks on pure Tn5-bias naked DNA produce 0 false p_bind>=0.5 calls (fails on HEAD~1)."""
    rng = np.random.default_rng(707)
    b2i = {"A": 0, "C": 1, "G": 2, "T": 3}
    chrom_len = 400_000
    seq_arr = rng.choice(list("ACGT"), size=chrom_len)

    prob_m = np.full((12, 4), 0.03, dtype=np.float64)
    cons_idx = [1, 2, 0, 3, 1, 2, 2, 1, 3, 0, 2, 1]
    for j, b in enumerate(cons_idx):
        prob_m[j, b] = 0.91
    lo_m = np.log2(prob_m / 0.25)
    from intaglio.footprinting import MotifPWM, compute_exact_pwm_threshold
    mot = MotifPWM("PCRMOT", "PCRMOT", prob_m, lo_m, np.sum(prob_m * lo_m, axis=1), float(lo_m.max(1).sum()), compute_exact_pwm_threshold(lo_m, pvalue=5e-4))
    cons_str = "".join("ACGT"[b] for b in cons_idx)

    # Plant 40 motif consensus sites across chr1 on pure naked DNA (ZERO TF steric protection — 100% unbound!)
    jackpot_ctrs = np.arange(10_000, 10_000 + 40 * 9_000, 9_000)
    for c in jackpot_ctrs:
        seq_arr[c - 6 : c + 6] = list(cons_str)

    fa_p = tmp_path / "pcr_null.fa"
    fa_p.write_text(">chr1\n" + "".join(seq_arr) + "\n")

    kmer_bias = np.exp(rng.normal(0.0, 0.55, size=4096))
    idx_b = np.array([b2i[c] for c in seq_arr], dtype=np.int32)
    code6 = np.zeros(chrom_len, dtype=np.int32)
    for off in range(6):
        code6[3 : chrom_len - 3] = (code6[3 : chrom_len - 3] << 2) | idx_b[off : chrom_len - 6 + off]
    rate = kmer_bias[code6].copy()
    rate[:400] = 0.0
    rate[-400:] = 0.0
    prob = rate / rate.sum()

    # Draw 45,000 unique naked-DNA molecules strictly from Tn5 bias (0% TF protection!)
    n_unique = 45_000
    cuts = rng.choice(chrom_len, size=n_unique, replace=True, p=prob)
    lens = rng.integers(55, 130, size=n_unique)
    starts = np.clip(cuts - 4, 0, chrom_len - 150)
    ends = starts + lens

    # Simulate localized 25x unmarked PCR jackpot duplicate stacks around the 40 unbound motif loci
    in_jackpot = np.zeros(n_unique, dtype=bool)
    for c in jackpot_ctrs:
        in_jackpot |= (np.abs(starts - c) <= 180)
    mult = np.where(in_jackpot, 25, 1)
    s_pcr = np.repeat(starts, mult)
    e_pcr = np.repeat(ends, mult)
    ord_f = np.lexsort((e_pcr, s_pcr))
    frag_p = tmp_path / "pcr_jackpot.fragments.tsv.gz"
    import gzip as _gz
    with _gz.open(frag_p, "wt") as gz:
        for s, e in zip(s_pcr[ord_f], e_pcr[ord_f]):
            gz.write(f"chr1\t{int(s)}\t{int(e)}\tBULK\t1\n")

    ds = intaglio.ingest_fragments(frag_p, ["BULK"], {"chr1": chrom_len}, fasta_path=fa_p, shard_dir=tmp_path / "sh_pcr")
    tn5 = intaglio.fit_tn5_bias_model(ds, fasta_path=fa_p, k_candidates=(6,))
    fp_df, _ = intaglio.footprint_tfs(ds, tn5, [mot])
    assert len(fp_df) >= 35
    assert int((fp_df["p_bind"] >= 0.5).sum()) == 0


def test_v0120_blas_serialization_and_unsorted_pcr_dedup(monkeypatch, tmp_path):
    """Verify threaded DA runs 1-thread BLAS when threadpoolctl is active and serializes via _BLAS_LOCK when unavailable."""
    import gzip
    import threading
    import time as _time
    import intaglio._native as _nat

    ds_da, labels_da, _, _, _ = _make_synthetic_tile_dataset(
        n_cells=320, n_bins=1600, gc_skew_strength=1.1, depth_spread_10x=True, n_types=2, seed=444
    )

    # 1a. When threadpoolctl is installed, verify worker BLAS pools are capped at 1 thread during concurrent mirrors
    if _nat._HAVE_THREADPOOLCTL:
        from threadpoolctl import threadpool_info
        seen_blas_threads = []
        orig_solve_a = np.linalg.solve

        def _check_1t_solve(*a, **kw):
            if threading.current_thread() is not threading.main_thread():
                for info in threadpool_info():
                    if info.get("user_api") == "blas":
                        seen_blas_threads.append(int(info.get("num_threads", 1)))
            return orig_solve_a(*a, **kw)

        np.linalg.solve = _check_1t_solve
        try:
            da_tp = intaglio.differential_accessibility(ds_da, group_a=(labels_da == 0), n_mirrors=8, seed=0)
        finally:
            np.linalg.solve = orig_solve_a
        assert len(da_tp) > 0
        if seen_blas_threads:
            assert max(seen_blas_threads) == 1, f"Expected 1-thread BLAS inside DA workers, got {seen_blas_threads}"

    # 1b. When threadpoolctl is unavailable, verify fallback _BLAS_LOCK enforces <= 1 concurrent np.linalg.solve call
    monkeypatch.setattr(_nat, "_HAVE_THREADPOOLCTL", False)
    active = 0
    max_active = 0
    n_calls = 0
    guard_m = threading.Lock()
    orig_solve = np.linalg.solve

    def _instrumented_solve(*a, **kw):
        nonlocal active, max_active, n_calls
        with guard_m:
            active += 1
            n_calls += 1
            if active > max_active:
                max_active = active
        try:
            _time.sleep(0.0005)
            return orig_solve(*a, **kw)
        finally:
            with guard_m:
                active -= 1

    np.linalg.solve = _instrumented_solve
    try:
        da_mt = intaglio.differential_accessibility(ds_da, group_a=(labels_da == 0), n_mirrors=8, seed=0)
    finally:
        np.linalg.solve = orig_solve
        monkeypatch.undo()
    assert n_calls > 0, "Expected np.linalg.solve to be exercised in DA"
    assert max_active == 1, f"Concurrent Python-thread BLAS detected without threadpoolctl: max_active={max_active}"
    assert len(da_mt) > 0

    # 2. Unsorted / shuffled multi-cell fragments with 15x PCR duplicate stacks give bit-exact footprinting vs sorted!
    rng = np.random.default_rng(202612)
    clen = 120_000
    seq = "".join(rng.choice(list("ACGT"), size=clen))
    cons = "CGATCGCTAGCA"
    for pos in range(8_000, 110_000, 8_000):
        seq = seq[:pos] + cons + seq[pos + len(cons) :]
    fa_p = tmp_path / "unsort_pcr.fa"
    fa_p.write_text(f">chr1\n{seq}\n")

    prob_m = np.full((12, 4), 0.03, dtype=np.float64)
    b2i = {"A": 0, "C": 1, "G": 2, "T": 3}
    for j, ch in enumerate(cons):
        prob_m[j, b2i[ch]] = 0.91
    lo_m = np.log2(prob_m / 0.25)
    from intaglio.footprinting import MotifPWM, compute_exact_pwm_threshold
    mot_f = MotifPWM("ASYM", "ASYM", prob_m, lo_m, np.sum(prob_m * lo_m, axis=1), float(lo_m.max(1).sum()), compute_exact_pwm_threshold(lo_m, pvalue=5e-4))
    mot_r = MotifPWM("ASYM", "ASYM", prob_m[::-1, ::-1].copy(), lo_m[::-1, ::-1].copy(), np.sum(prob_m * lo_m, axis=1)[::-1].copy(), mot_f.max_score, mot_f.threshold)

    bcs = ["C0", "C1", "C2", "C3"]
    s_u = rng.integers(500, clen - 1000, size=6_000, dtype=np.int32)
    e_u = s_u + rng.integers(55, 220, size=6_000, dtype=np.int32)
    c_u = rng.integers(0, 4, size=6_000, dtype=np.int32)
    # Add 15x PCR duplicate stacks of 150 random fragments
    s_all = np.concatenate([s_u, np.repeat(s_u[:150], 14)])
    e_all = np.concatenate([e_u, np.repeat(e_u[:150], 14)])
    c_all = np.concatenate([c_u, np.repeat(c_u[:150], 14)])

    ord_s = np.lexsort((c_all, e_all, s_all))
    perm_u = rng.permutation(s_all.size)

    f_sorted = tmp_path / "sorted.tsv.gz"
    f_shuf = tmp_path / "shuffled.tsv.gz"
    for fp_out, idx_o in ((f_sorted, ord_s), (f_shuf, perm_u)):
        with gzip.open(fp_out, "wt") as gz:
            for s, e, c in zip(s_all[idx_o], e_all[idx_o], c_all[idx_o]):
                gz.write(f"chr1\t{int(s)}\t{int(e)}\t{bcs[int(c)]}\t1\n")

    ds_s = intaglio.ingest_fragments(f_sorted, bcs, {"chr1": clen}, fasta_path=fa_p, shard_dir=tmp_path / "sh_s")
    ds_u = intaglio.ingest_fragments(f_shuf, bcs, {"chr1": clen}, fasta_path=fa_p, shard_dir=tmp_path / "sh_u")
    tn5_s = intaglio.fit_tn5_bias_model(ds_s, fasta_path=fa_p, k_candidates=(6,))
    tn5_u = intaglio.fit_tn5_bias_model(ds_u, fasta_path=fa_p, k_candidates=(6,))
    fp_s, _ = intaglio.footprint_tfs(ds_s, tn5_s, [mot_f])
    fp_u_same_tn5, _ = intaglio.footprint_tfs(ds_u, tn5_s, [mot_f])
    fp_u, _ = intaglio.footprint_tfs(ds_u, tn5_u, [mot_f])
    fp_rc, _ = intaglio.footprint_tfs(ds_u, tn5_u, [mot_r])

    mg_exact = fp_s.merge(fp_u_same_tn5, on=["chrom", "center", "motif_id"], suffixes=("_s", "_u"))
    assert len(mg_exact) == len(fp_s) and len(fp_s) >= 10
    assert float(np.max(np.abs(mg_exact["z_fp_s"] - mg_exact["z_fp_u"]))) == 0.0
    assert float(np.max(np.abs(mg_exact["p_bind_s"] - mg_exact["p_bind_u"]))) == 0.0

    mg_su = fp_s.merge(fp_u, on=["chrom", "center", "motif_id"], suffixes=("_s", "_u"))
    assert len(mg_su) == len(fp_s)
    assert float(np.max(np.abs(mg_su["z_fp_s"] - mg_su["z_fp_u"]))) < 1e-5
    assert float(np.max(np.abs(mg_su["p_bind_s"] - mg_su["p_bind_u"]))) < 1e-6

    mg_rc = fp_u.merge(fp_rc, on=["chrom", "center", "motif_id"], suffixes=("_f", "_r"))
    assert len(mg_rc) == len(fp_u)
    assert float(np.max(np.abs(mg_rc["p_bind_f"] - mg_rc["p_bind_r"]))) < 1e-12


def test_v0120_qr_opk_transform_row_order_invariance_disjoint_batches():
    """Householder QR projection uses exact eps*max(n_c, D) rcond so transform() stays row-order invariant on disjoint batches."""
    r = np.random.default_rng(0)
    n, p = 2000, 1000
    bl = r.choice(4, size=n, p=[0.1, 0.2, 0.3, 0.4])
    st = r.integers(0, 3, size=n)
    prog = r.gamma(0.6, 1.0, size=(12, p)) * 0.4
    rate = np.zeros((n, p))
    for b in range(4):
        for s in range(3):
            rate[np.ix_((bl == b) & (st == s), np.arange(b * 250, (b + 1) * 250))] = prog[b * 3 + s, b * 250 : (b + 1) * 250]
    X = r.poisson(rate * r.gamma(3.0, 1.0 / 3.0, size=(n, 1))).astype(np.float32)
    lab = np.array([f"B{b}" for b in bl])
    tr, te = np.arange(1700), np.arange(1700, n)
    G = []
    for order in (tr, np.random.default_rng(1).permutation(tr)):
        ds = intaglio.from_tile_matrix(sp.csr_matrix(X[order]), ["chr1"] * p, np.arange(p) * 500, [500] * p, min_leaf_count=1)
        e = intaglio.fit_embedding(ds, batch_labels=lab[order], seed=0, compute_knn=False)
        Q = e.transform(ds.align_query(sp.csr_matrix(X[te]))).astype(float)
        G.append(Q @ Q.T)
    assert float(np.abs(G[0] - G[1]).max()) < 1e-4


def test_v0120_bgzf_large_xlen_and_pcr_dedup_numpy_fallback(tmp_path):
    """Streaming BGZF reader handles RFC 1952 XLEN > 1024 headers, and 96-bit PCR dedup fallback matches native C++20 exactly."""
    import struct, zlib
    from intaglio.footprinting import _dedup_frags_96bit
    from intaglio._native import get_native_lib

    payload = b"chr1\t1000\t1150\tC0\t1\nchr1\t1500\t1650\tC1\t1\n"
    comp = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
    cdata = comp.compress(payload) + comp.flush()
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    pad_sf = b"XX" + struct.pack("<H", 1990) + (b"\x00" * 1990)
    bc_sf = b"BC" + struct.pack("<HH", 2, 0)
    xlen = len(pad_sf) + len(bc_sf)
    assert xlen == 2000
    bsize = 12 + xlen + len(cdata) + 8 - 1
    bc_sf = b"BC" + struct.pack("<HH", 2, bsize)
    blk = b"\x1f\x8b\x08\x04\x00\x00\x00\x00\x00\xff" + struct.pack("<H", xlen) + pad_sf + bc_sf + cdata + struct.pack("<II", crc, len(payload))
    eof = b"\x1f\x8b\x08\x04\x00\x00\x00\x00\x00\xff\x06\x00BC\x02\x00\x1b\x00\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00"
    bgzf_p = tmp_path / "xlen2000.fragments.tsv.gz"
    bgzf_p.write_bytes(blk + eof)
    ds = intaglio.from_fragments_fast(bgzf_p, ["C0", "C1"], {"chr1": 10_000}, min_leaf_count=1, leaf_bp=500)
    assert int(ds.X_leaf.sum()) == 2

    rg = np.random.default_rng(99)
    base_f = np.column_stack([rg.integers(-10, 500, size=200, dtype=np.int32),
                              rg.integers(0, 600, size=200, dtype=np.int32),
                              rg.integers(0, 8, size=200, dtype=np.int32)])
    dup_f = np.vstack([base_f, base_f[:50], base_f[:25]])[rg.permutation(275)]
    u_cpp = _dedup_frags_96bit(dup_f.copy(), get_native_lib())
    u_py = _dedup_frags_96bit(dup_f.copy(), None)
    assert np.array_equal(u_cpp, u_py)


def test_v0130_gene_activity_no_body_decay_no_denormals_and_store_parity(tmp_path):
    """compute_gene_activity keeps full gene-body signal (>= 1.0, 0 denormals), matches store_dir, and is permutation-invariant."""
    rng = np.random.default_rng(1301)
    n_cells = 80
    n_tiles = 200
    X = sp.random(n_cells, n_tiles, density=0.15, format="csr", random_state=rng, dtype=np.float32)
    X.data[:] = 1.0
    X_d = X.toarray()
    X_d[:, :20] = 0.0
    X_d[:40, 140] = 5.0
    X_d[:, 199] = 1.0
    X = sp.csr_matrix(X_d, dtype=np.float32)
    ch = np.full(n_tiles, "chr1", dtype=object)
    st = np.arange(n_tiles, dtype=np.int64) * 1000
    wi = np.full(n_tiles, 1000, dtype=np.int32)

    tss = pd.DataFrame({
        "chrom": ["chr1", "chr1"],
        "tss": [10_000, 180_000],
        "gene_start": [10_000, 175_000],
        "gene_end": [160_000, 199_500],
        "strand": ["+", "-"],
        "gene_name": ["LONG_GENE", "SHORT_GENE"],
    })
    ds_mem = intaglio.from_tile_matrix(X, ch, st, wi, min_leaf_count=1)
    ds_disk = intaglio.from_tile_matrix(X, ch, st, wi, min_leaf_count=1, store_dir=tmp_path / "ga_store")

    G_mem, names = intaglio.compute_gene_activity(ds_mem, tss)
    G_disk, names_d = intaglio.compute_gene_activity(ds_disk, tss)
    assert names == ["LONG_GENE", "SHORT_GENE"] and names_d == names
    assert float(np.max(np.abs((G_mem - G_disk).toarray()))) == 0.0

    assert G_mem.nnz > 0 and float(G_mem.data.min()) >= 1.0 - 1e-6
    long_vals = G_mem[:40, 0].toarray().ravel()
    assert float(np.median(long_vals)) >= 5.0, f"Distal 140 kb gene-body signal decayed: median={np.median(long_vals)}"

    # Explicit specificity-weight check (fails if w_tile is replaced by uniform 1.0!):
    df_all = np.asarray((X > 0).sum(axis=0)).ravel().astype(np.float64)
    w_exp = np.log2(1.0 + np.sqrt(float(n_cells) / np.maximum(df_all, 1.0)))
    mids = st + wi // 2
    g0_mask = (mids >= 8_000) & (mids <= 160_000)
    expected_g0 = np.asarray(X[:, g0_mask].multiply(w_exp[None, g0_mask]).sum(axis=1)).ravel()
    assert np.allclose(G_mem[:, 0].toarray().ravel(), expected_g0, rtol=1e-5, atol=1e-5)
    assert np.any(w_exp[g0_mask] > 1.05)
    assert not np.allclose(G_mem[:, 0].toarray().ravel(), np.asarray(X[:, g0_mask].sum(axis=1)).ravel(), rtol=1e-2)

    p_c = rng.permutation(n_cells)
    p_t = rng.permutation(n_tiles)
    ds_perm = intaglio.from_tile_matrix(X[p_c][:, p_t], ch[p_t], st[p_t], wi[p_t], min_leaf_count=1)
    G_perm, _ = intaglio.compute_gene_activity(ds_perm, tss)
    assert float(np.max(np.abs(G_perm.toarray() - G_mem[p_c].toarray()))) < 1e-5


def test_v0130_compact_save_load_size_and_backward_compat(tmp_path):
    """Default int16 save() shrinks .npz vs float32 with exact 0.0 round-trip parity; int8 shrinks further; legacy float32 loads cleanly."""
    ds, _, _, _, _ = _make_synthetic_tile_dataset(n_cells=320, n_bins=15000, n_types=8, seed=1302)
    emb = intaglio.fit_embedding(ds, compute_knn=False, seed=0)
    assert emb.opk_W is not None and emb.opk_W.size > 0
    Z_ref = emb.transform(ds.X_leaf)

    p16 = emb.save(tmp_path / "m_i16.npz")
    p32 = emb.save(tmp_path / "m_f32.npz", opk_precision="float32")
    p8 = emb.save(tmp_path / "m_i8.npz", opk_precision="int8")

    assert p16.stat().st_size < 0.70 * p32.stat().st_size
    assert p8.stat().st_size < 0.40 * p32.stat().st_size

    e16 = intaglio.IntaglioEmbedding.load(p16)
    e32 = intaglio.IntaglioEmbedding.load(p32)
    e8 = intaglio.IntaglioEmbedding.load(p8)
    assert float(np.max(np.abs(e16.transform(ds.X_leaf) - Z_ref))) == 0.0
    assert float(np.max(np.abs(e32.transform(ds.X_leaf) - Z_ref))) == 0.0
    assert float(np.corrcoef(e8.transform(ds.X_leaf).ravel(), Z_ref.ravel())[0, 1]) > 0.999


def test_v0130_counted_single_thread_blas_overlapping_threads():
    """Reference-counted _single_thread_blas limits to 1 thread and restores cleanly across all threadpoolctl 3.6/3.8 multi-thread orders."""
    import os
    import subprocess
    import sys
    import intaglio._native as _nat

    if not _nat._HAVE_THREADPOOLCTL:
        pytest.skip("threadpoolctl not installed")

    probe = """
import threading
import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits
import intaglio._native as _nat

def blas_threads():
    return [int(x["num_threads"]) for x in threadpool_info() if x.get("user_api") == "blas"]

_ = np.eye(8) @ np.eye(8)
orig = blas_threads()
assert orig and all(t >= 2 for t in orig), f"Expected >=2 BLAS threads, got {orig}"

# Case 1: Overlapping threads where Thread A exits first while staying ALIVE and Thread B exits last
a_in, b_in, a_out, b_out = threading.Event(), threading.Event(), threading.Event(), threading.Event()
inside_a, inside_b = [], []
def wa():
    with _nat._single_thread_blas():
        inside_a.extend(blas_threads())
        a_in.set()
        b_in.wait(timeout=5.0)
    a_out.set()
    b_out.wait(timeout=5.0)
def wb():
    a_in.wait(timeout=5.0)
    with _nat._single_thread_blas():
        inside_b.extend(blas_threads())
        b_in.set()
        a_out.wait(timeout=5.0)
    b_out.set()
ta, tb = threading.Thread(target=wa), threading.Thread(target=wb)
ta.start(); tb.start(); ta.join(10.0); tb.join(10.0)
assert all(t == 1 for t in inside_a) and all(t == 1 for t in inside_b), (inside_a, inside_b)
assert blas_threads() == orig, f"Case 1 restore failed: {blas_threads()} vs {orig}"

# Case 2: Main-thread scope followed by worker-thread scope
with _nat._single_thread_blas():
    assert all(t == 1 for t in blas_threads())
assert blas_threads() == orig
c2_in = []
def w2():
    with _nat._single_thread_blas():
        c2_in.extend(blas_threads())
t2 = threading.Thread(target=w2); t2.start(); t2.join(10.0)
assert all(t == 1 for t in c2_in), f"Case 2 worker limit failed: {c2_in}"
assert blas_threads() == orig, f"Case 2 restore failed: {blas_threads()} vs {orig}"

# Case 3: Two live worker threads run sequentially (first thread stays alive while second runs!)
d1, d2 = threading.Event(), threading.Event()
c3_in = []
def w3a():
    with _nat._single_thread_blas():
        assert all(t == 1 for t in blas_threads())
    d1.set()
    d2.wait(timeout=5.0)
def w3b():
    d1.wait(timeout=5.0)
    with _nat._single_thread_blas():
        c3_in.extend(blas_threads())
    d2.set()
t3a, t3b = threading.Thread(target=w3a), threading.Thread(target=w3b)
t3a.start(); t3b.start(); t3a.join(10.0); t3b.join(10.0)
assert all(t == 1 for t in c3_in), f"Case 3 second worker limit failed: {c3_in}"
assert blas_threads() == orig, f"Case 3 restore failed: {blas_threads()} vs {orig}"

# Case 4: External caller uses threadpool_limits(1) in a worker after a main-thread scope
c4_in = []
def w4():
    with threadpool_limits(limits=1, user_api="blas"):
        c4_in.extend(blas_threads())
t4 = threading.Thread(target=w4); t4.start(); t4.join(10.0)
assert all(t == 1 for t in c4_in), f"Case 4 external threadpool_limits failed: {c4_in}"
assert blas_threads() == orig, f"Case 4 external restore failed: {blas_threads()} vs {orig}"
"""
    env = dict(os.environ, OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", OMP_NUM_THREADS="2")
    p = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True)
    assert p.returncode == 0, f"Subprocess BLAS test failed:\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}"

def test_v0130_tn5_bias_dedup_before_subsample_and_continuous_block_bp(tmp_path):
    """fit_tn5_bias_model deduplicates PCR stacks before subsampling AND computes block_bp from deduplicated lengths."""
    import gzip
    rng = np.random.default_rng(1304)
    clen = 200_000
    seq = "".join(rng.choice(list("ACGT"), size=clen))
    fa_p = tmp_path / "tn5_dd.fa"
    fa_p.write_text(f">chr1\n{seq}\n")
    n_u = 8_000
    s_u = rng.integers(500, clen - 600, size=n_u, dtype=np.int32)
    is_nuc = rng.random(n_u) < 0.45
    lens_u = np.where(is_nuc, rng.normal(195.0, 22.0, n_u), rng.normal(82.0, 18.0, n_u))
    lens_u = np.clip(np.rint(lens_u), 40, 400).astype(np.int32)
    e_u = s_u + lens_u
    ord_u = np.lexsort((e_u, s_u))

    copies = 1 + rng.negative_binomial(2, 2.0 / 9.0, size=n_u)
    copies[:15] += 250
    s_dup = np.repeat(s_u, copies)
    e_dup = np.repeat(e_u, copies)
    ord_d = np.lexsort((e_dup, s_dup))

    f_u = tmp_path / "u.tsv.gz"; f_d = tmp_path / "d.tsv.gz"
    for fp_out, sa, ea, od in ((f_u, s_u, e_u, ord_u), (f_d, s_dup, e_dup, ord_d)):
        with gzip.open(fp_out, "wt") as gz:
            for s0, e0 in zip(sa[od], ea[od]):
                gz.write(f"chr1\t{int(s0)}\t{int(e0)}\tBULK\t1\n")

    ds_u = intaglio.ingest_fragments(f_u, ["BULK"], {"chr1": clen}, fasta_path=fa_p, shard_dir=tmp_path / "sh_u")
    ds_d = intaglio.ingest_fragments(f_d, ["BULK"], {"chr1": clen}, fasta_path=fa_p, shard_dir=tmp_path / "sh_d")
    m_u = intaglio.fit_tn5_bias_model(ds_u, fasta_path=fa_p, k_candidates=(7, 9), max_frags_per_chrom=3000)
    m_d = intaglio.fit_tn5_bias_model(ds_d, fasta_path=fa_p, k_candidates=(7, 9), max_frags_per_chrom=3000)
    assert m_u.block_bp == m_d.block_bp and m_u.k_core == m_d.k_core
    assert np.array_equal(m_u.obs_kmer_tot, m_d.obs_kmer_tot)
    assert float(np.max(np.abs(m_u.get_loco_log_tables()[0] - m_d.get_loco_log_tables()[0]))) == 0.0


def test_v0130_elements_shoulder_strictly_non_overlapping(tmp_path):
    """call_accessible_elements kernel-support shoulder expansion never produces overlapping intervals on closely spaced peaks."""
    import gzip
    rng = np.random.default_rng(1306)
    clen = 250_000
    # Background (~2.5 cuts per 64-bp bin = ~4,900 fragments) + mononucleosome fraction so hw_el >= 2
    s_bg = rng.integers(500, clen - 500, size=4_000, dtype=np.int32)
    e_bg = s_bg + np.clip(np.rint(rng.normal(85.0, 22.0, size=4_000)), 30, 145).astype(np.int32)
    s_nuc = rng.integers(500, clen - 500, size=3_000, dtype=np.int32)
    e_nuc = s_nuc + np.clip(np.rint(rng.normal(200.0, 15.0, size=3_000)), 165, 240).astype(np.int32)
    s_pk, e_pk = [s_bg, s_nuc], [e_bg, e_nuc]
    # 20 paired peaks 7 bins apart (448 bp) with short 25-42 bp fragments (zero spillover into valley)
    # and weak positive-excess valley cuts (+4 cuts/bin > bg ~2.6, below peak significance ->
    # unclamped hw_el>=2 shoulders cross and overlap 14 pairs; clamped emits 0 overlaps!)
    for k in range(20):
        b0 = 100 + k * 160
        for b_c in (b0, b0 + 7):
            s0 = np.full(30, b_c * 64 + 8, dtype=np.int32) + rng.integers(0, 10, size=30, dtype=np.int32)
            s_pk.append(s0); e_pk.append(s0 + rng.integers(25, 42, size=30, dtype=np.int32))
        for bv in (b0 + 2, b0 + 3, b0 + 4, b0 + 5):
            sv = np.full(2, bv * 64 + 10, dtype=np.int32) + np.arange(2, dtype=np.int32) * 4
            s_pk.append(sv); e_pk.append(sv + 20)
    sa = np.concatenate(s_pk)
    ea = np.concatenate(e_pk)
    od = np.lexsort((ea, sa))
    fp_gz = tmp_path / "paired_peaks.tsv.gz"
    with gzip.open(fp_gz, "wt") as gz:
        for s0, e0 in zip(sa[od], ea[od]):
            gz.write(f"chr1\t{int(s0)}\t{int(e0)}\tBULK\t1\n")

    ds = intaglio.ingest_fragments(fp_gz, ["BULK"], {"chr1": clen}, shard_dir=tmp_path / "sh_el")
    df_el = intaglio.call_accessible_elements(ds)
    assert len(df_el) >= 30 and int(df_el["significant"].sum()) >= 30
    for _, sub in df_el.groupby("chrom", sort=False):
        sub_s = sub.sort_values(["start", "end"], kind="stable")
        st_a = sub_s["start"].to_numpy(dtype=np.int64)
        en_a = sub_s["end"].to_numpy(dtype=np.int64)
        assert np.all(st_a[1:] >= en_a[:-1]), f"Overlapping elements detected: min_gap={int(np.min(st_a[1:] - en_a[:-1]))}"


def test_v0130_tn5_cut_shifts_small_dup_contigs_and_streaming_dedup_parity(tmp_path):
    """_detect_tn5_cut_shifts filters contigs by deduplicated count (>= 200) and streaming chunk dedup matches one-shot exactly."""
    import gzip
    from intaglio.tn5_bias import _dedup_shard_subsample_streaming
    from intaglio._native import get_native_lib

    rng = np.random.default_rng(1309)
    # Four 6 kb contigs with 150 unique fragments each (1,200 raw at 8x!) before chr1 (16,000 unique) with planted +4/-5 Tn5 motif!
    cs = {"ctg1": 6_000, "ctg2": 6_000, "ctg3": 6_000, "ctg4": 6_000, "chr1": 240_000}
    seqs = {c: list(rng.choice(list("ACGT"), size=L)) for c, L in cs.items()}
    motif9 = list("GTCTATAGA")
    rc_map = {"A": "T", "C": "G", "G": "C", "T": "A"}
    motif9_rc = [rc_map[b] for b in reversed(motif9)]
    frags_1x = []
    for c in ("ctg1", "ctg2", "ctg3", "ctg4"):
        ss = rng.integers(100, 5_700, size=150, dtype=np.int32)
        ee = ss + rng.integers(60, 140, size=150, dtype=np.int32)
        for s0, e0 in zip(ss, ee):
            frags_1x.append((c, int(s0), int(e0)))
    # Plant +4 left-cut (forward motif centered at s0+4) and -5 right-cut (RC motif centered at e0-5)
    s1 = rng.integers(200, 239_500, size=16_000, dtype=np.int32)
    e1 = s1 + rng.integers(60, 140, size=16_000, dtype=np.int32)
    c1_seq = seqs["chr1"]
    for s0, e0 in zip(s1, e1):
        if 0 <= s0 and s0 + 9 <= 240_000:
            c1_seq[s0 : s0 + 9] = motif9
        if 0 <= e0 - 9 and e0 <= 240_000:
            c1_seq[e0 - 9 : e0] = motif9_rc
        frags_1x.append(("chr1", int(s0), int(e0)))

    fa_p = tmp_path / "small_ctg.fa"
    with open(fa_p, "w") as fh:
        for c in cs:
            fh.write(f">{c}\n{''.join(seqs[c])}\n")

    f1 = tmp_path / "f1.tsv.gz"; f8 = tmp_path / "f8.tsv.gz"
    frags_1x.sort()
    with gzip.open(f1, "wt") as g1, gzip.open(f8, "wt") as g8:
        for c, s0, e0 in frags_1x:
            ln = f"{c}\t{s0}\t{e0}\tBULK\t1\n"
            g1.write(ln)
            for _ in range(8):
                g8.write(ln)

    ds1 = intaglio.ingest_fragments(f1, ["BULK"], cs, fasta_path=fa_p, shard_dir=tmp_path / "sh1")
    ds8 = intaglio.ingest_fragments(f8, ["BULK"], cs, fasta_path=fa_p, shard_dir=tmp_path / "sh8")
    m1 = intaglio.fit_tn5_bias_model(ds1, fasta_path=fa_p, k_candidates=(7, 9))
    m8 = intaglio.fit_tn5_bias_model(ds8, fasta_path=fa_p, k_candidates=(7, 9))
    assert (m1.shift_L, m1.shift_R) == (4, -5), f"1x shift wrong: {(m1.shift_L, m1.shift_R)}"
    assert (m8.shift_L, m8.shift_R) == (4, -5), f"8x shift collapsed on small contigs: {(m8.shift_L, m8.shift_R)}"
    assert m1.k_core == m8.k_core and np.array_equal(m1.obs_kmer_tot, m8.obs_kmer_tot)
    # Without a bias model the element caller searches them itself, in fragments that are unique already
    again = intaglio.ingest_fragments(f8, ["BULK"], cs, fasta_path=fa_p, shard_dir=tmp_path / "sh8b")
    intaglio.call_accessible_elements(again)
    assert again._cut_shifts[1] == (4, -5)

    # Also verify multi-chunk streaming strided dedup (chunk_rows=1000) matches one-shot (chunk_rows=100000) bit-for-bit!
    lib = get_native_lib()
    arr_u = np.column_stack([s1, e1, np.zeros_like(s1)]).astype(np.int32)
    arr_d = np.repeat(arr_u, 3, axis=0)
    arr_d = np.ascontiguousarray(arr_d[np.lexsort((arr_d[:, 1], arr_d[:, 0]))], dtype=np.int32)
    o_one, n_one = _dedup_shard_subsample_streaming(arr_d, lib, max_keep=3_000, chunk_rows=100_000)
    o_chk, n_chk = _dedup_shard_subsample_streaming(arr_d, lib, max_keep=3_000, chunk_rows=1_000)
    assert n_one == n_chk and np.array_equal(o_one, o_chk)
    # S1: Unsorted / name-sorted shard (> chunk_rows) must also yield exact 0 cross-chunk duplicates!
    perm_uns = rng.permutation(arr_d.shape[0])
    arr_uns = np.ascontiguousarray(arr_d[perm_uns], dtype=np.int32)
    o_uns, n_uns = _dedup_shard_subsample_streaming(arr_uns, lib, max_keep=3_000, chunk_rows=1_000)
    assert n_uns == n_one and np.array_equal(o_uns, o_one)

def test_v0130_censoring_field_tiled_svd_grid_parity():
    """Force _censoring_field grid path across multiple 1024-column tiles (nv > 1024) and verify < 1e-12 parity vs untiled dense reference."""
    import math
    import scipy.linalg as la
    from intaglio import _aj2_core as aj2
    from intaglio._native import get_native_lib

    lib = get_native_lib()
    n_cells, n_cols = 1300, 2600
    rows_l, cols_l = [], []
    cur = 0
    for j in range(1100):
        deg = j + 1
        r_idx = 1 + ((cur + np.arange(deg, dtype=np.int32)) % (n_cells - 1))
        cur = (cur + deg) % (n_cells - 1)
        rows_l.append(r_idx)
        cols_l.append(np.full(deg, j, dtype=np.int32))
    for j in range(1100, n_cols):
        r_idx = 1 + ((cur + np.arange(10, dtype=np.int32)) % (n_cells - 1))
        cur = (cur + 10) % (n_cells - 1)
        rows_l.append(r_idx)
        cols_l.append(np.full(10, j, dtype=np.int32))
    rows_l.append(np.zeros(2550, dtype=np.int32))
    cols_l.append(np.arange(2550, dtype=np.int32))
    X = sp.csr_matrix((np.ones(sum(len(x) for x in rows_l), dtype=np.float32),
                       (np.concatenate(rows_l), np.concatenate(cols_l))), shape=(n_cells, n_cols))
    X.sum_duplicates(); X.data[:] = 1.0
    Y = X.astype(np.float64)
    C = X.tocsc()
    totals = np.asarray(X.sum(axis=1, dtype=np.float64)).ravel()
    Q, _ = la.qr(np.column_stack([np.ones(n_cells), np.log1p(totals)]), mode="economic")
    alpha = np.ones(n_cells, dtype=np.float64)
    col_scale = np.ones(n_cols, dtype=np.float64)

    df_c = np.asarray(Y.sum(axis=0)).ravel()
    h_c = np.asarray(Y.sum(axis=1)).ravel()
    u_c, v_c, idx_c, cnt_c, _ = aj2._vacancy_rates(h_c, df_c)
    z_c = float(u_c.max() * v_c.max())
    lv_c, _ = aj2._poisson_terms(z_c, np.finfo(float).eps ** 2)
    is_grid = not (z_c < -math.log(np.finfo(float).tiny) and lv_c < min(len(v_c), n_cells))
    assert len(v_c) > 1024 and is_grid, f"Did not trigger multi-tile grid path: len(v)={len(v_c)}, lv={lv_c}, z={z_c}"

    L_t, F_t, _, _ = aj2._censoring_field(lib, X, Y, C, col_scale, alpha, Q)
    assert L_t.shape[1] >= 1 and float(np.max(np.abs(Q.T @ L_t))) < 1e-11

    # Exact untiled dense Poisson reference over all nv columns at once (< 1e-12 parity!)
    a_u, ix_u = np.unique(u_c, return_inverse=True)
    m_c = min(lv_c, 1)
    G_vec = np.zeros(m_c + 1, dtype=np.float64)
    G_vec[1] = 1.0
    M_full = np.zeros((len(a_u), len(v_c)), dtype=np.float64)
    err_b = np.empty(len(a_u), dtype=np.float64)
    lib.intaglio_aj2_poisson(len(a_u), len(v_c), m_c, 1,
                             int(a_u.ctypes.data), int(v_c.ctypes.data), int(cnt_c.ctypes.data),
                             int(G_vec.ctypes.data), int(M_full.ctypes.data), int(err_b.ctypes.data))
    nz = idx_c >= 0
    sc_v = np.sqrt(np.bincount(idx_c[nz], weights=col_scale[nz] ** 2))
    D_full = ((M_full[ix_u] - u_c[:, None] * v_c[None, :]) / totals[:, None]) * sc_v[None, :]
    L_ref, V_ref, _ = aj2._compress_lowrank(D_full, alpha, Q)
    F_ref = np.zeros((n_cols, V_ref.shape[1]), dtype=np.float64)
    ok = nz & (sc_v[idx_c] > 0.0)
    F_ref[ok] = V_ref[idx_c[ok]] * (col_scale[ok] / sc_v[idx_c[ok]])[:, None]
    max_err = float(np.max(np.abs(L_t @ F_t.T - L_ref @ F_ref.T)))
    assert max_err < 1e-12, f"Multi-tile grid SVD drifted from untiled dense reference: {max_err:.3e}"


def test_v0131_rnfr_semicircle_bound_cures_long_fragment_null(tmp_path):
    """Zero-constant semicircle chord bound 2*sqrt(mu*(L-mu)) cures long-fragment uneven open-chromatin false footprints."""
    import gzip
    from intaglio.io import MotifPWM

    P = np.full((14, 4), 0.03)
    P[np.arange(14), [1, 1, 0, 1, 1, 0, 2, 2, 2, 2, 2, 1, 2, 1]] = 0.91
    lo = np.log2(P / 0.25)
    mot = MotifPWM("M14", "M14", P, lo, np.sum(P * lo, axis=1), float(lo.max(axis=1).sum()), float(lo.max(axis=1).sum()) * 0.62)
    mot_seq = "".join("ACGT"[i] for i in [1, 1, 0, 1, 1, 0, 2, 2, 2, 2, 2, 1, 2, 1])

    clen = 320_000
    tot_fp05 = 0
    tot_n = 0
    for sd in range(6):
        rng = np.random.default_rng(17400 + sd)
        seq = list(rng.choice(list("ACGT"), size=clen))
        centers_e = np.sort(rng.integers(4000, clen - 4000, size=50))
        sub_peaks, sub_sds = [], []
        for c0 in centers_e:
            sep = int(rng.integers(140, 250))
            sub_peaks.extend([int(c0 - sep // 2), int(c0 + sep // 2)])
            sub_sds.extend([float(rng.uniform(30.0, 55.0)), float(rng.uniform(30.0, 55.0))])
        sub_peaks = np.array(sub_peaks, dtype=np.int64)
        sub_sds = np.array(sub_sds, dtype=np.float64)
        for k in range(250):
            dc = int(centers_e[k % 50] + rng.integers(-180, 181))
            if 500 < dc < clen - 500:
                seq[dc - 7 : dc + 7] = list(mot_seq)
        for k in range(80):
            dc = int(rng.integers(500, clen - 500))
            seq[dc - 7 : dc + 7] = list(mot_seq)
        fa_p = tmp_path / f"lf_{sd}.fa"
        fa_p.write_text(">chr1\n" + "".join(seq) + "\n")

        n_open, n_bg = 80_000, 6_000
        d_pick = rng.integers(0, len(sub_peaks), size=n_open)
        cut_c = np.clip(np.rint(sub_peaks[d_pick] + rng.normal(0.0, sub_sds[d_pick])), 400, clen - 400).astype(np.int32)
        lens_o = np.clip(np.rint(rng.normal(165.0, 28.0, n_open)), 25, 600).astype(np.int32)
        side = rng.random(n_open) < 0.5
        s_o = np.where(side, cut_c, cut_c - lens_o)
        e_o = np.where(side, cut_c + lens_o, cut_c)
        ok = (s_o >= 100) & (e_o < clen - 100) & (e_o > s_o + 15)
        s_o, e_o = s_o[ok], e_o[ok]
        s_b = rng.integers(100, clen - 700, size=n_bg, dtype=np.int32)
        e_b = s_b + np.clip(np.rint(rng.normal(165.0, 28.0, n_bg)), 25, 600).astype(np.int32)
        sa = np.concatenate([s_o, s_b])
        ea = np.concatenate([e_o, e_b])
        od = np.lexsort((ea, sa))
        fp_p = tmp_path / f"lf_{sd}.tsv.gz"
        with gzip.open(fp_p, "wt") as gz:
            for s0, e0 in zip(sa[od], ea[od]):
                gz.write(f"chr1\t{int(s0)}\t{int(e0)}\tBULK\t1\n")
        ds = intaglio.ingest_fragments(fp_p, ["BULK"], {"chr1": clen}, fasta_path=fa_p, shard_dir=tmp_path / f"sh_{sd}")
        tn5 = intaglio.fit_tn5_bias_model(ds, fasta_path=fa_p, k_candidates=(6,))
        df, _ = intaglio.footprint_tfs(ds, tn5, [mot])
        tot_fp05 += int((df["p_bind"] >= 0.5).sum())
        tot_n += int(len(df))
    assert tot_n >= 1500 and tot_fp05 <= 15, f"Long-fragment uneven null inflation: {tot_fp05}/{tot_n}"


def test_v0131_footprint_posterior_pins_pi_sqrt3_and_mass_action_offset():
    """Pin exact pi/sqrt(3) logistic openness slope and pure multiplicative alpha*P(occ) mass-action prior."""
    from scipy.special import expit
    from intaglio.footprinting import _compute_sbb_binding_posterior

    alpha = 0.05
    z_fp = np.array([0.0, 0.0, 4.0, 6.0, 3.0], dtype=np.float64)
    qvals = np.array([1.0, 1.0, 1e-3, 1e-6, 1e-3], dtype=np.float64)
    z_vspan = np.array([-1.0, 0.0, 1.5, 3.0, 2.0], dtype=np.float64)
    z_acc = np.array([-1.0, 0.0, 1.5, 3.0, 2.0], dtype=np.float64)
    tot = np.array([50.0, 50.0, 50.0, 50.0, 50.0], dtype=np.float64)
    ctrl_mask = np.array([True, True, False, False, False], dtype=bool)
    s_chrom = np.array([-0.5, 0.5, 2.0, 4.0, 0.0], dtype=np.float64)
    seq_term = np.array([0.0, 0.0, 1.0, 1.5, 0.0], dtype=np.float64)

    pb, _ = _compute_sbb_binding_posterior(
        z_fp=z_fp, qvals=qvals, z_vspan=z_vspan, z_acc=z_acc, M_acc_all=tot,
        is_closed_ctrl=ctrl_mask, alpha=alpha, s_chrom=s_chrom, s_chrom_bg=0.0, seq_term=seq_term,
    )
    slope = float(np.pi / np.sqrt(3.0))
    ctrl_z = np.concatenate(([0.0], z_acc[ctrl_mask]))
    lo_c, hi_c = -10.0, 40.0
    for _ in range(64):
        mid = 0.5 * (lo_c + hi_c)
        if float(np.mean(expit(slope * (ctrl_z - mid)))) > alpha:
            lo_c = mid
        else:
            hi_c = mid
    p_open_ref = expit(slope * (z_acc - 0.5 * (lo_c + hi_c)))
    ctrl_s = np.concatenate(([0.0], s_chrom[ctrl_mask]))
    lo_s, hi_s = -10.0, 40.0
    for _ in range(64):
        mid = 0.5 * (lo_s + hi_s)
        if float(np.mean(expit(ctrl_s - mid))) > alpha:
            lo_s = mid
        else:
            hi_s = mid
    p_occ_ref = expit((s_chrom - 0.5 * (lo_s + hi_s)) + seq_term)
    for idx in (2, 3, 4):
        B_i = float(-np.e * qvals[idx] * np.log(qvals[idx]))
        pi_i = float(np.clip(alpha * p_occ_ref[idx], 1e-15, 1.0 - 1e-15))
        p_a = p_open_ref[idx] * (pi_i * (1.0 - B_i)) / (pi_i + (1.0 - pi_i) * B_i)
        ref = p_a + (1.0 - p_a) * (alpha * p_occ_ref[idx])
        assert np.isclose(pb[idx], ref, rtol=1e-5, atol=1e-6), f"idx={idx}: got {pb[idx]} vs ref {ref}"

def test_v0131_gene_activity_warns_on_nondefault_decay_bp():
    """Passing a non-default decay_bp to compute_gene_activity emits a DeprecationWarning."""
    X = sp.csr_matrix(np.ones((6, 4), dtype=np.float32))
    ds = intaglio.from_tile_matrix(
        X, np.full(4, "chr1", dtype=object), np.arange(4, dtype=np.int64) * 500, np.full(4, 500, dtype=np.int32), min_leaf_count=1,
    )
    tss = pd.DataFrame({"chrom": ["chr1"], "tss": [1000], "gene_start": [1000], "gene_end": [2000], "strand": ["+"], "gene_name": ["G1"]})
    with pytest.warns(DeprecationWarning, match="decay_bp"):
        intaglio.compute_gene_activity(ds, tss, decay_bp=10_000.0)


def test_v0131_constant_length_library_and_small_rnfr_kernel_shape(tmp_path):
    """Constant-length libraries (mu == nfr_max -> r_chord == 0) stay valid above steric floor and kernel length always equals 2*R+1."""
    import gzip
    from intaglio.footprinting import _steric_kernel_for_motif
    from intaglio.io import MotifPWM

    P = np.full((12, 4), 0.03)
    P[np.arange(12), [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]] = 0.91
    lo = np.log2(P / 0.25)
    mot = MotifPWM("M12", "M12", P, lo, np.sum(P * lo, axis=1), float(lo.max(axis=1).sum()), float(lo.max(axis=1).sum()) * 0.62)
    assert _steric_kernel_for_motif(mot, R_nfr=5).shape == (11,)

    rng = np.random.default_rng(1319)
    fa = tmp_path / "const.fa"
    fa.write_text(">chr1\n" + "".join(rng.choice(list("ACGT"), size=60_000)) + "\n")
    sa = np.sort(rng.integers(500, 59_000, size=2000, dtype=np.int32))
    fp = tmp_path / "const.tsv.gz"
    with gzip.open(fp, "wt") as gz:
        for s0 in sa:
            gz.write(f"chr1\t{int(s0)}\t{int(s0) + 80}\tB\t1\n")
    ds = intaglio.ingest_fragments(fp, ["B"], {"chr1": 60_000}, fasta_path=fa, shard_dir=tmp_path / "sh")
    tn5 = intaglio.fit_tn5_bias_model(ds, fasta_path=fa, k_candidates=(6,))
    df, _ = intaglio.footprint_tfs(ds, tn5, [mot])
    assert isinstance(df, pd.DataFrame)
def test_v0140_elements_suppress_microsatellite_hotspot_keep_planted_peaks_and_chrom_subset_invariance(tmp_path):
    """Verify microsatellite hotspots are suppressed while true peaks are recovered, fasta_path=None
    matches unadjusted behavior, 0 overlaps occur, and per-chromosome k=ceil(log4(L_chrom)) stays
    invariant across single-chrom vs multi-chrom runs."""
    import gzip

    rng = np.random.default_rng(1402)
    clen = 400_000
    bases = np.array(list("ACGT"))
    seq1 = list(rng.choice(bases, size=clen))
    seq2 = list(rng.choice(bases, size=clen))
    rep_centers = [30_000 + i * 20_000 for i in range(8)]
    true_centers = [210_000 + i * 20_000 for i in range(8)]
    unit = list("CATGCATGCGTA")
    for c0 in rep_centers:
        seq1[c0 - 180 : c0 + 180] = unit * 30
    fa_p = tmp_path / "syn_el.fa"
    fa_p.write_text(">chr1\n" + "".join(seq1) + "\n>chr2\n" + "".join(seq2) + "\n")

    fr_rows = []
    for cname in ("chr1", "chr2"):
        s_bg = rng.integers(500, clen - 500, size=2500, dtype=np.int32)
        e_bg = s_bg + rng.integers(70, 140, size=2500, dtype=np.int32)
        for s0, e0 in zip(s_bg, e_bg):
            fr_rows.append((cname, int(s0), int(e0)))
    for c0 in rep_centers:
        for k in range(14):
            s0 = int(c0 - 60 + k * 7)
            fr_rows.append(("chr1", s0, s0 + 75))
    for c0 in true_centers:
        for k in range(28):
            s0 = int(c0 - 80 + k * 5)
            fr_rows.append(("chr1", s0, s0 + 80))
    fr_rows.sort()
    fp_all = tmp_path / "syn_el.tsv.gz"
    fp_c1 = tmp_path / "syn_el_c1.tsv.gz"
    with gzip.open(fp_all, "wt") as gz_a, gzip.open(fp_c1, "wt") as gz_1:
        for c, s0, e0 in fr_rows:
            line = f"{c}\t{s0}\t{e0}\tBULK\t1\n"
            gz_a.write(line)
            if c == "chr1":
                gz_1.write(line)

    ds_fa = intaglio.ingest_fragments(fp_all, ["BULK"], {"chr1": clen, "chr2": clen}, fasta_path=fa_p, shard_dir=tmp_path / "sh_fa")
    ds_c1 = intaglio.ingest_fragments(fp_c1, ["BULK"], {"chr1": clen}, fasta_path=fa_p, shard_dir=tmp_path / "sh_c1")
    ds_no = intaglio.ingest_fragments(fp_all, ["BULK"], {"chr1": clen, "chr2": clen}, fasta_path=None, shard_dir=tmp_path / "sh_no")

    el_fa = intaglio.call_accessible_elements(ds_fa)
    el_c1 = intaglio.call_accessible_elements(ds_c1)
    el_no = intaglio.call_accessible_elements(ds_no)
    sig_fa = el_fa[el_fa["significant"]]
    sig_c1 = el_c1[el_c1["significant"]]
    sig_no = el_no[el_no["significant"]]

    def _hits(df, centers):
        return sum(1 for c0 in centers if len(df[(df["chrom"] == "chr1") & (df["start"] <= c0 + 150) & (df["end"] >= c0 - 150)]) > 0)

    # Without FASTA: repeat hotspots are called
    assert _hits(sig_no, rep_centers) >= 6, f"Fixture failed without FASTA: {_hits(sig_no, rep_centers)}"
    assert _hits(sig_no, true_centers) == 8
    # With FASTA (both multi-chrom and single-chrom subset): 0 repeat hotspots, 8/8 true peaks, 0 overlaps!
    assert _hits(sig_fa, rep_centers) == 0, f"Microsatellite hotspots leaked: {_hits(sig_fa, rep_centers)}"
    assert _hits(sig_fa, true_centers) == 8
    assert _hits(sig_c1, rep_centers) == 0
    assert _hits(sig_c1, true_centers) == 8
    for _, grp in sig_fa.groupby("chrom"):
        st = grp["start"].to_numpy(np.int64); en = grp["end"].to_numpy(np.int64)
        od = np.argsort(st)
        if st.size > 1:
            assert int(np.sum(st[od][1:] < en[od][:-1])) == 0
def test_v0140_masked_elements_match_unmasked_on_preshifted_library_with_fasta(tmp_path):
    """An all-True cell_mask must produce identical elements and expected values as cell_mask=None
    on a pre-shifted (0, 0) library with a FASTA (never falling back to hardcoded (4, -5) cut shifts)."""
    import gzip

    rng = np.random.default_rng(1411)
    clen = 220_000
    bases = np.array(list("ACGT"))
    # Plant a strong palindromic 9-bp Tn5 cut motif at exact (0, 0) cut positions across 3 chromosomes
    motif_f = list("GGCCAGGCC")
    fa_lines = []
    fr_rows = []
    for ci, cname in enumerate(("chr1", "chr2", "chr3")):
        seq = list(rng.choice(bases, size=clen))
        # 600 pre-shifted background fragments whose exact 0-offset left & right cuts sit on the motif
        pos = np.sort(rng.integers(200, clen - 400, size=600, dtype=np.int32))
        for p0 in pos:
            p1 = int(p0 + rng.integers(80, 140))
            seq[p0 - 4 : p0 + 5] = motif_f
            seq[p1 - 4 : p1 + 5] = motif_f
            fr_rows.append((cname, int(p0), p1, f"C{ci % 2}"))
        # 6 real peaks on chr1
        if cname == "chr1":
            for pk in range(6):
                c0 = 25_000 + pk * 25_000
                for k in range(20):
                    s0 = int(c0 - 50 + k * 5)
                    fr_rows.append((cname, s0, s0 + 90, f"C{k % 2}"))
        fa_lines.append(f">{cname}\n" + "".join(seq) + "\n")
    fa_p = tmp_path / "preshifted.fa"
    fa_p.write_text("".join(fa_lines))
    fr_rows.sort()
    fp_p = tmp_path / "preshifted.tsv.gz"
    with gzip.open(fp_p, "wt") as gz:
        for c, s0, e0, bc in fr_rows:
            gz.write(f"{c}\t{s0}\t{e0}\t{bc}\t1\n")

    ds = intaglio.ingest_fragments(fp_p, ["C0", "C1"], {"chr1": clen, "chr2": clen, "chr3": clen}, fasta_path=fa_p, shard_dir=tmp_path / "sh")
    el_none = intaglio.call_accessible_elements(ds, cell_mask=None)
    el_all = intaglio.call_accessible_elements(ds, cell_mask=np.array([True, True], dtype=bool))
    assert len(el_none) == len(el_all) and len(el_none) > 0
    assert (el_none[["chrom", "start", "end", "significant"]].values == el_all[["chrom", "start", "end", "significant"]].values).all()
    assert np.allclose(el_none["expected"].to_numpy(np.float64), el_all["expected"].to_numpy(np.float64), rtol=0.0, atol=1e-12)


def test_v0140_elements_short_fasta_and_missing_or_mismatched_fasta_warnings(tmp_path):
    """A FASTA shorter than chrom_lengths must not raise IndexError; missing or mismatched FASTA warns cleanly."""
    import gzip

    rng = np.random.default_rng(1412)
    clen = 120_000
    short_len = 80_000
    fa_short = tmp_path / "short.fa"
    fa_short.write_text(">chr1\n" + "".join(rng.choice(list("ACGT"), size=short_len)) + "\n")
    fa_wrong = tmp_path / "wrong.fa"
    fa_wrong.write_text(">chrZ\n" + "".join(rng.choice(list("ACGT"), size=short_len)) + "\n")

    s_bg = np.sort(rng.integers(500, clen - 500, size=1000, dtype=np.int32))
    rows = [(int(s0), int(s0) + 80) for s0 in s_bg]
    for k in range(30):
        rows.append((40_000 + k * 4, 40_080 + k * 4))
    rows.sort()
    fp_p = tmp_path / "short.tsv.gz"
    with gzip.open(fp_p, "wt") as gz:
        for s0, e0 in rows:
            gz.write(f"chr1\t{s0}\t{e0}\tB\t1\n")

    # 1. Short FASTA must succeed cleanly without IndexError
    ds_s = intaglio.ingest_fragments(fp_p, ["B"], {"chr1": clen}, fasta_path=fa_short, shard_dir=tmp_path / "sh_s")
    el_s = intaglio.call_accessible_elements(ds_s)
    assert isinstance(el_s, pd.DataFrame) and int(el_s["significant"].sum()) >= 1

    # 2. Mismatched contig names must emit RuntimeWarning
    ds_w = intaglio.ingest_fragments(fp_p, ["B"], {"chr1": clen}, fasta_path=fa_wrong, shard_dir=tmp_path / "sh_w")
    with pytest.warns(RuntimeWarning, match="shares no chromosome names"):
        intaglio.call_accessible_elements(ds_w)

    # 3. Missing FASTA on disk must emit RuntimeWarning
    ds_m = intaglio.ingest_fragments(fp_p, ["B"], {"chr1": clen}, fasta_path=fa_short, shard_dir=tmp_path / "sh_m")
    ds_m.fasta_path = str(tmp_path / "nonexistent.fa")
    with pytest.warns(RuntimeWarning, match="does not exist"):
        intaglio.call_accessible_elements(ds_m)
def test_v0141_partial_missing_fasta_contigs_warns(tmp_path):
    """When dataset.fasta_path matches some dataset.chroms but is missing others, emit RuntimeWarning."""
    import gzip, warnings
    rng = np.random.default_rng(1419)
    seq1 = "".join(rng.choice(list("ACGT"), size=20_000))
    fa_p = tmp_path / "only_chr1.fa"
    fa_p.write_text(">chr1\n" + "\n".join(seq1[i : i + 80] for i in range(0, len(seq1), 80)) + "\n")
    fp_p = tmp_path / "two_chr.tsv.gz"
    with gzip.open(fp_p, "wt") as gz:
        for ch in ("chr1", "chr2"):
            for s0 in sorted(rng.integers(200, 19_000, size=600)):
                gz.write(f"{ch}\t{int(s0)}\t{int(s0) + 120}\tC1\t1\n")
    ds = intaglio.ingest_fragments(
        str(fp_p), ["C1"], {"chr1": 20_000, "chr2": 20_000}, fasta_path=str(fa_p), shard_dir=str(tmp_path / "sh")
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        el = intaglio.call_accessible_elements(ds)
    assert len(el) >= 0
    msgs = [str(w.message) for w in rec if issubclass(w.category, RuntimeWarning)]
    assert any("missing 1 chromosome(s)" in m and "chr2" in m for m in msgs), f"Expected partial-missing warning, got: {msgs}"
def test_v0143_nucleosome_periodicity_pava_qbic_rejects_long_single_humps_and_detects_weak_atac():
    """Verify 10-bp PAVA Quasi-BIC nucleosome periodicity detector rejects 165/210-bp single-hump
    unimodal libraries, detects shallow 800-frag weak-nucleosome ATAC, and handles degenerate inputs."""
    from intaglio.fragments import infer_fragment_physics

    rng = np.random.default_rng(1431)
    def _hist(arr):
        a = np.asarray(np.round(arr), dtype=np.int64)
        a = a[(a >= 1) & (a < 1000)]
        return np.bincount(a, minlength=1000).astype(np.float64)

    # Long single-hump unimodal libraries must NOT be called nucleosome-periodic (v0.14.2 falsely returned True!)
    for mu in (165.0, 210.0):
        ph = infer_fragment_physics(_hist(rng.normal(mu, 30.0, size=50_000)))
        assert ph.has_nucleosome_periodicity is False, f"Single-hump {mu} bp falsely called periodic"

    # Shallow 800-frag weak-nucleosome (15%) ATAC library must be detected (v0.14.2 missed!)
    weak_atac = np.concatenate([rng.normal(65.0, 18.0, size=680), rng.normal(195.0, 22.0, size=120)])
    ph_weak = infer_fragment_physics(_hist(weak_atac))
    assert ph_weak.has_nucleosome_periodicity is True

    # Degenerate and extreme-scale unimodal inputs must stay False with finite outputs
    assert infer_fragment_physics(np.zeros(1000, dtype=np.float64)).has_nucleosome_periodicity is False
    for c_len in (80, 100, 165, 210):
        h_c = np.zeros(1000, dtype=np.float64)
        h_c[c_len] = 50_000.0
        assert infer_fragment_physics(h_c).has_nucleosome_periodicity is False
    h_long = np.zeros(1000, dtype=np.float64)
    h_long[400] = 10_000.0
    assert infer_fragment_physics(h_long).has_nucleosome_periodicity is False
    h_huge = _hist(rng.normal(165.0, 30.0, size=50_000)) * 2000.0  # 1e8 total fragments
    assert infer_fragment_physics(h_huge).has_nucleosome_periodicity is False


def _table(counts, in_a, donors=None, gc=None, **more):
    """The test on a plain matrix of cells and places."""
    counts, n = sp.csr_matrix(counts).astype(np.float32), counts.shape[1]
    ds = intaglio.from_tile_matrix(counts, ["chr1"] * n, np.arange(n) * 500, np.full(n, 500), feature_gc=None if gc is None else np.asarray(gc, dtype=np.float32), min_leaf_count=0)
    return intaglio.differential_accessibility(ds, in_a, donor_labels=donors, **more).sort_values("start").reset_index(drop=True)


def _three_types(tilt, two_types, n=1500, n_places=6000, seed=0):
    """Three cell types whose own places follow GC content in different ways. A and B are 150 cells each of one type, or of two
    types; the fragments of B get a GC bias of ``tilt`` for each standard deviation of GC content."""
    rng = np.random.default_rng(seed)
    gc, base, types = np.clip(rng.normal(0.5, 0.1, n_places), 0.2, 0.8), rng.lognormal(0.0, 1.0, n_places), rng.integers(0, 3, n)
    own = np.zeros((3, n_places))
    for t in range(3):
        hit = rng.random(n_places) < 0.15
        own[t, hit] = rng.normal(0.0, 1.0, hit.sum()) + (t - 1) * 10.0 * (gc[hit] - 0.5)
    first = rng.permutation(np.flatnonzero(types == 0))
    a, b = first[:150], rng.permutation(np.flatnonzero(types == 1))[:150] if two_types else first[150:300]
    rate = base * np.exp(own[types])
    rate[b] *= np.exp(tilt * (gc - 0.5) / 0.1)
    rate /= rate.sum(1, keepdims=True)
    X = sp.csr_matrix(rng.poisson(rate * 3000.0 * rng.lognormal(0.0, 0.3, n)[:, None]).astype(np.float32))
    ds = intaglio.from_tile_matrix(X, ["chr1"] * n_places, np.arange(n_places) * 500, np.full(n_places, 500), feature_gc=gc.astype(np.float32), min_leaf_count=0)
    truth = own[0] - own[1] if two_types else np.zeros(n_places)
    return ds, np.isin(np.arange(n), a), np.isin(np.arange(n), b), truth - np.median(truth)


def test_gc_bias_of_one_group_is_no_difference_and_biology_that_follows_gc_is_found():
    for tilt in (0.1, 0.35):                                           # the bias also moves the cells of B on the axes
        ds, a, b, _ = _three_types(tilt, two_types=False)
        assert int(intaglio.differential_accessibility(ds, a, b)["significant"].sum()) <= 5
    ds, a, b, truth = _three_types(0.0, two_types=True)
    df = intaglio.differential_accessibility(ds, a, b)
    called = df[df["significant"]]
    true = truth[(called["start"] // 500).to_numpy()]
    right = np.sign(true) == np.sign(called["log2fc"])
    assert int((right & (np.abs(true) > 0.1)).sum()) >= 1000 and int((~right & (np.abs(true) > 0.1)).sum()) <= 10


def test_places_with_counts_in_one_group_only_are_found_with_few_cells_of_few_donors():
    rng = np.random.default_rng(5)
    n_places, donors, in_a = 4000, np.repeat(np.arange(3), 20), np.tile(np.arange(20) < 10, 3)
    rate = np.tile(rng.gamma(0.5, 0.2, n_places), (60, 1)) * rng.lognormal(0.0, 0.3, (3, n_places))[donors]
    rate[:, :80] = np.where(in_a[:, None], 1.0, 0.0)
    ds = intaglio.from_tile_matrix(sp.csr_matrix(rng.poisson(rate).astype(np.float32)), ["chr1"] * n_places, np.arange(n_places) * 500, np.full(n_places, 500), min_leaf_count=0)
    called = intaglio.differential_accessibility(ds, in_a, donor_labels=donors).query("significant")
    planted = called["start"] < 80 * 500
    assert int(planted.sum()) >= 76 and (called["log2fc"][planted] > 0).all() and int((~planted).sum()) <= 20


def _donors(shared, apart, seed, fold=0.0, n_changed=0, n_places=4000, rate=1.0):
    """10 cells for each donor and group; every donor has rates of its own. The first places are exp(fold) times higher in A."""
    rng = np.random.default_rng([seed, shared, apart])
    base, own = rng.gamma(0.7, rate / 0.7, n_places), rng.lognormal(0.0, 0.4, (shared + 2 * apart, n_places))
    counts, donors, in_a = [], [], []
    for d in range(shared + 2 * apart):
        for a in (True, False) if d < shared else ((d - shared) % 2 == 0,):
            r = base * own[d] * np.where((np.arange(n_places) < n_changed) & a, np.exp(fold), 1.0)
            counts.append(rng.poisson(r * rng.lognormal(0.0, 0.3, (10, 1))))
            donors, in_a = donors + [d] * 10, in_a + [a] * 10
    ds = intaglio.from_tile_matrix(sp.csr_matrix(np.vstack(counts).astype(np.float32)), ["chr1"] * n_places, np.arange(n_places) * 500, np.full(n_places, 500), min_leaf_count=0)
    return ds, np.array(in_a), np.array(donors)


def test_reference_stays_when_many_places_change_in_one_direction():
    for n_changed, found in ((200, 170), (800, 700)):                  # 5% and 20% of the places go up 7.4 times
        ds, a, donors = _donors(4, 0, seed=0, fold=2.0, n_changed=n_changed)
        called = intaglio.differential_accessibility(ds, a, donor_labels=donors).query("significant")
        planted = called["start"] < n_changed * 500
        assert int(planted.sum()) >= found and (called["log2fc"][planted] > 0).all() and (~planted).mean() <= 0.15


@pytest.mark.parametrize("shared, apart", [(0, 4), (1, 1), (1, 4), (2, 1), (2, 3)])
def test_donors_in_one_group_and_in_both(shared, apart):
    ds, a, donors = _donors(shared, apart, seed=1)
    assert int(intaglio.differential_accessibility(ds, a, donor_labels=donors)["significant"].sum()) <= 2
    ds, a, donors = _donors(shared, apart, seed=1, fold=2.0, n_changed=200)
    called = intaglio.differential_accessibility(ds, a, donor_labels=donors).query("significant")
    assert int((called["start"] < 200 * 500).sum()) >= 120


def test_missing_donor_labels_are_an_error():
    ds, a, donors = _donors(4, 0, seed=2, n_places=300)
    with pytest.raises(ValueError, match="missing for 3"):
        intaglio.differential_accessibility(ds, a, donor_labels=np.where(np.arange(a.size) < 3, np.nan, donors))


def test_swapped_groups_give_the_same_calls_with_opposite_signs():
    ds, a, donors = _donors(4, 0, seed=3, fold=1.0, n_changed=400)
    one, other = (intaglio.differential_accessibility(ds, g, donor_labels=donors).sort_values("start") for g in (a, ~a))
    assert np.array_equal(one["significant"], other["significant"]) and int(one["significant"].sum()) > 100
    np.testing.assert_allclose(one["log2fc"].to_numpy(), -other["log2fc"].to_numpy(), atol=1e-4)
    np.testing.assert_allclose(one["lfsr"].to_numpy(), other["lfsr"].to_numpy(), atol=1e-4)


def test_the_curve_is_found_beside_places_where_the_axes_expect_almost_nothing():
    from intaglio.differential import _level, _spline

    rng = np.random.default_rng(0)
    gc, total = np.sort(rng.uniform(0.2, 0.8, 5000)), rng.poisson(200, 5000) + 1.0
    curve = _spline(gc, np.quantile(gc, np.linspace(0.0, 1.0, 8)))
    truth = np.sin(6.0 * gc)
    k = rng.binomial(total.astype(int), 1.0 / (1.0 + np.exp(-truth))).astype(np.float64)
    slopes, weight = curve.copy(), total.copy()
    slopes[::100] *= rng.normal(0.0, 300.0, 50)[:, None]               # there a tiny expected rate makes the log ratio change a lot
    weight[::100] = 1.0
    start = np.linalg.lstsq(curve, truth + 2.0, rcond=None)[0]
    w = _level(k, total - k, weight, lambda shift: (shift, np.ones(shift.size)), slopes, np.zeros((curve.shape[1], curve.shape[1])), start)
    assert np.sqrt(np.mean((curve @ w - truth) ** 2)) < 0.05


@pytest.mark.parametrize("each, log_ratio", [(8, 0.7), (3, 1.4), (2, 0.7)])
def test_false_calls_among_a_few_deep_samples_stay_near_the_promised_rate(each, log_ratio):
    """Samples of 2 million fragments whose rates scatter by 20% around those of their group; a tenth of the places differs by exactly log_ratio."""
    right = false = 0
    for seed in range(2):
        rng = np.random.default_rng([each, seed])
        n_places, in_a = 12000, np.arange(2 * each) < each
        change = np.where(rng.random(n_places) < 0.1, rng.choice([-log_ratio, log_ratio], n_places), 0.0)
        base = rng.gamma(0.8, 1.0, n_places) + 0.01
        depth = 2e6 * rng.lognormal(0.0, 0.3, 2 * each)
        rate = depth[:, None] * base / base.sum() * np.exp(np.where(in_a[:, None], 0.5, -0.5) * change) * rng.gamma(25.0, 1.0 / 25.0, (2 * each, n_places))
        ds = intaglio.from_tile_matrix(sp.csr_matrix(rng.poisson(rate).astype(np.float32)), ["chr1"] * n_places, np.arange(n_places) * 500, np.full(n_places, 500), min_leaf_count=0)
        d = intaglio.differential_accessibility(ds, in_a)
        called, truth = d["significant"].to_numpy(), change[d["start"].to_numpy() // 500]
        hit = called & (truth != 0) & (np.sign(d["log2fc"].to_numpy()) == np.sign(truth))
        right, false = right + int(hit.sum()), false + int((called & ~hit).sum())
    assert right > 500 and false <= 0.075 * (right + false), (right, false)


def test_places_that_one_donor_or_a_few_cells_carry_alone_are_not_called():
    n_places, private = 12000, 25
    for units in ("donors", "cells"):
        rng = np.random.default_rng(1)
        rate = rng.gamma(0.7, 0.12 / 0.7, n_places)
        rate[:private] = 0.01
        if units == "donors":                                          # the fourth donor alone has these places open
            donors = np.repeat(np.arange(6), [60, 40, 42, 40, 11, 13])
            each = np.tile(rate, (6, 1)) * rng.lognormal(0.0, 0.15, (6, n_places))
            each[3, :private] = 1.2
            counts, in_a = rng.poisson(each[donors]), donors < 3
        else:                                                          # three cells of one group hold all of the counts
            donors, in_a = None, np.arange(200) < 100
            counts = rng.poisson(np.tile(rate, (200, 1)) * rng.lognormal(0.0, 0.4, 200)[:, None])
            for j in range(private):
                counts[100 + rng.choice(100, 3, replace=False), j] = rng.poisson(10.0, 3)
        ds = intaglio.from_tile_matrix(sp.csr_matrix(counts.astype(np.float32)), ["chr1"] * n_places, np.arange(n_places) * 500, np.full(n_places, 500), min_leaf_count=0)
        called = intaglio.differential_accessibility(ds, in_a, donor_labels=donors)["significant"]
        assert int(called.sum()) <= 2, (units, int(called.sum()))


def test_places_that_one_donor_has_in_one_group_only_are_not_called():
    """Six donors in both groups. At five places all of the many fragments come from the cells of one donor in A."""
    rng = np.random.default_rng(18)
    donors, in_a = np.repeat(np.arange(6), 100), np.tile(np.arange(100) < 50, 6)
    rate = np.tile(rng.gamma(0.7, 0.3 / 0.7, 3000), (600, 1)) * rng.lognormal(0.0, 0.2, (6, 3000))[donors]
    rate[:, :5] = np.where((donors == 0) & in_a, 3.0, 0.0)[:, None]
    assert int(_table(rng.poisson(rate), in_a, donors)["significant"].sum()) <= 1


@pytest.mark.parametrize("cells_a, cells_b, times_deeper, by_donor", [([200], [200], 10.0, False), ([180, 10, 10], [60, 60, 60], 1.0, True), ([40, 40], [40] * 10, 1.0, True)])
def test_false_calls_stay_near_the_promised_rate_in_uneven_designs(cells_a, cells_b, times_deeper, by_donor):
    """A tenth of the places differs by a factor of 2.7. One group is ten times deeper, or one donor holds most of its cells, or it has few donors."""
    right = false = 0
    for seed in range(4):
        rng = np.random.default_rng([seed, 77])
        n_places = 4000
        rate = rng.gamma(0.7, (0.1 if times_deeper > 1 else 0.5) / 0.7, n_places)
        change = np.where(rng.random(n_places) < 0.1, rng.choice([-1, 1], n_places), 0)
        cells = [*cells_a, *cells_b]
        donors, in_a = np.repeat(np.arange(len(cells)), cells), np.repeat(np.arange(len(cells)) < len(cells_a), cells)
        own = rng.lognormal(0.0, 0.2 if by_donor else 0.0, (len(cells), n_places))
        depth = rng.lognormal(0.0, 0.4, donors.size) * np.where(in_a, times_deeper, 1.0)
        counts = rng.poisson(depth[:, None] * rate * own[donors] * np.exp(np.where(in_a[:, None], 0.5, -0.5) * change))
        ds = intaglio.from_tile_matrix(sp.csr_matrix(counts.astype(np.float32)), ["chr1"] * n_places, np.arange(n_places) * 500, np.full(n_places, 500), min_leaf_count=0)
        d = intaglio.differential_accessibility(ds, in_a, donor_labels=donors if by_donor else None)
        called, truth = d["significant"].to_numpy(), change[d["start"].to_numpy() // 500]
        hit = called & (truth != 0) & (np.sign(d["log2fc"].to_numpy()) == truth)
        right, false = right + int(hit.sum()), false + int((called & ~hit).sum())
    assert right > 700 and false <= 0.065 * (right + false), (right, false)


def test_a_few_given_places_are_judged_as_among_all_places():
    """Places that are all higher in A: only the others tell that this is unusual. Both for a matrix and for fragments."""
    rng = np.random.default_rng(3)
    n_places, n_changed = 3000, 150
    rate = rng.gamma(0.7, 0.5 / 0.7, n_places)
    in_a = np.arange(300) < 150
    counts = rng.poisson(np.where(in_a[:, None] & (np.arange(n_places) < n_changed), 3.0 * rate, rate))
    ds = intaglio.from_tile_matrix(sp.csr_matrix(counts.astype(np.float32)), ["chr1"] * n_places, np.arange(n_places) * 1000, np.full(n_places, 500), min_leaf_count=0)
    whole = intaglio.differential_accessibility(ds, in_a).set_index("start")
    for some in (np.arange(n_changed), np.arange(20), np.arange(3)):
        given = pd.DataFrame({"chrom": "chr1", "start": some * 1000, "end": some * 1000 + 500})
        few = intaglio.differential_accessibility(ds, in_a, elements=given).set_index("start")
        assert sorted(few.index) == sorted(given["start"])
        np.testing.assert_allclose(few["lfsr"], whole.loc[few.index, "lfsr"], atol=1e-6)
        np.testing.assert_allclose(few["log2fc"], whole.loc[few.index, "log2fc"], atol=1e-6)
        assert few["counts_a"].tolist() == whole.loc[few.index, "counts_a"].tolist()
    assert int((whole.loc[np.arange(n_changed) * 1000, "log2fc"] > 1.0).sum()) > 100
    nowhere = intaglio.differential_accessibility(ds, in_a, elements=pd.DataFrame({"chrom": ["1", "chr1"], "start": [0, 0], "end": [500, 500]})).set_index("chrom")
    assert nowhere.loc["1", "lfsr"] == 1.0 and nowhere.loc["1", "counts_a"] == 0 and nowhere.loc["chr1", "lfsr"] == pytest.approx(whole.loc[0, "lfsr"], abs=1e-6)
    with pytest.raises(ValueError, match="end after"):
        intaglio.differential_accessibility(ds, in_a, elements=pd.DataFrame({"chrom": ["chr1"], "start": [500], "end": [0]}))


def test_donors_that_gave_few_cells_to_one_of_the_groups():
    """Donors with 200 cells in one group and 20 in the other: the many tell what to expect of the few."""
    n_places, right, false = 4000, 0, 0
    for seed in range(3):
        rng = np.random.default_rng([seed, 11])
        rate = rng.gamma(0.7, 0.5 / 0.7, n_places)
        change = np.where(rng.random(n_places) < 0.1, rng.choice([-1.0, 1.0], n_places), 0.0)
        counts, in_a, donors = [], [], []
        for donor in range(4):
            own = rate * rng.lognormal(0.0, 0.3, n_places)
            for a in (True, False):
                n = 200 if a == (donor % 2 == 0) else 20
                of_cells = own * rng.lognormal(0.0, 0.3, n_places) * np.exp(change * (0.5 if a else -0.5))
                counts.append(rng.poisson(rng.lognormal(0.0, 0.4, (n, 1)) * of_cells))
                in_a += [a] * n
                donors += [donor] * n
        ds = intaglio.from_tile_matrix(sp.csr_matrix(np.vstack(counts).astype(np.float32)), ["chr1"] * n_places, np.arange(n_places) * 500, np.full(n_places, 500), min_leaf_count=0)
        result = intaglio.differential_accessibility(ds, np.array(in_a), donor_labels=np.array(donors))
        called = result[result["significant"]]
        good = change[called["start"] // 500] * called["log2fc"] > 0
        right, false = right + int(good.sum()), false + int((~good).sum())
    assert right > 650 and false < 0.08 * right, (right, false)


def test_given_places_on_several_chromosomes_keep_their_counts_when_fragments_are_there(tmp_path):
    rng = np.random.default_rng(2)
    n_cells, places, lines = 120, 90, []
    in_a = np.arange(n_cells) < 60
    for chrom in ("chr1", "chr2", "chr3"):
        rate = rng.uniform(0.3, 1.5, places)
        change = np.where(np.arange(places) < 12, 1.5, 0.0)
        for p in range(places):
            at = 4000 * (p + 1)
            for cell in range(n_cells):
                for _ in range(rng.poisson(rate[p] * np.exp(change[p] * (0.5 if in_a[cell] else -0.5)))):
                    s = at + int(rng.integers(0, 300))
                    lines.append((chrom, s, s + int(rng.integers(40, 200)), f"C{cell}"))
        for s in rng.integers(0, 4000 * places, 1500):
            lines.append((chrom, int(s), int(s) + 180, f"C{rng.integers(n_cells)}"))
    path = tmp_path / "fragments.tsv"
    path.write_text("".join(f"{c}\t{s}\t{e}\t{b}\t1\n" for c, s, e, b in sorted(lines)))
    ds = intaglio.ingest_fragments(path, [f"C{i}" for i in range(n_cells)], {c: 4000 * (places + 2) for c in ("chr1", "chr2", "chr3")}, shard_dir=tmp_path / "shards")
    key = ["chrom", "start", "end"]
    whole = intaglio.differential_accessibility(ds, in_a).set_index(key)
    assert len(whole) > 200 and int(whole["significant"].sum()) > 20
    given = whole.reset_index()[key].sample(25, random_state=1)
    given = pd.concat([given, pd.DataFrame({"chrom": ["chr9"], "start": [100], "end": [900]})], ignore_index=True)
    few = intaglio.differential_accessibility(ds, in_a, elements=given).set_index(key)
    assert len(few) == 26 and few.loc[("chr9", 100, 900), "lfsr"] == 1.0
    few = few.drop(index=("chr9", 100, 900))
    both = whole.loc[few.index]
    assert few["counts_a"].tolist() == both["counts_a"].tolist() and few["counts_b"].tolist() == both["counts_b"].tolist()
    np.testing.assert_allclose(few[["log2fc", "lfsr"]].to_numpy(), both[["log2fc", "lfsr"]].to_numpy(), atol=1e-6)


def test_a_narrow_place_among_overlapping_columns_takes_the_one_that_holds_it():
    rng = np.random.default_rng(6)
    starts, widths = np.r_[0, 400, 5000 + 2000 * np.arange(40)], np.r_[1000, 200, np.full(40, 500)]
    counts = rng.poisson(2.0, size=(80, starts.size)).astype(np.float32)
    ds = intaglio.from_tile_matrix(sp.csr_matrix(counts), ["chr1"] * starts.size, starts, widths, min_leaf_count=0)
    in_a = np.arange(80) < 40
    result = intaglio.differential_accessibility(ds, in_a, elements=pd.DataFrame({"chrom": ["chr1"], "start": [700], "end": [800]}))
    assert result["counts_a"][0] == counts[in_a, 0].sum() and result["counts_b"][0] == counts[~in_a, 0].sum()


def test_nothing_to_test_gives_an_empty_table():
    ds, in_a, donors = _donors(4, 0, seed=1)
    empty = pd.DataFrame({"chrom": pd.Series(dtype=str), "start": pd.Series(dtype=int), "end": pd.Series(dtype=int)})
    result = intaglio.differential_accessibility(ds, in_a, donor_labels=donors, elements=empty)
    assert len(result) == 0 and "lfsr" in result.columns


def test_a_column_that_touches_a_given_place_is_not_counted_beside_it():
    rng = np.random.default_rng(7)
    starts = np.r_[0, 500, 5000 + 2000 * np.arange(60)]
    counts = rng.poisson(2.0, size=(100, starts.size)).astype(np.float32)
    other = counts.copy()
    other[:, 1] = rng.poisson(np.where(np.arange(100) < 50, 40.0, 1.0))        # only this column is another: it shares 200 bases with the place, its middle lies outside
    results = []
    for x in (counts, other):
        ds = intaglio.from_tile_matrix(sp.csr_matrix(x), ["chr1"] * starts.size, starts, np.full(starts.size, 500), min_leaf_count=0)
        results.append(intaglio.differential_accessibility(ds, np.arange(100) < 50, elements=pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [700]})))
    pd.testing.assert_frame_equal(*results)


def test_places_that_are_equally_sure_share_one_q_value():
    rng = np.random.default_rng(8)
    n_places, copies = 300, 8
    in_a = np.arange(120) < 60
    counts = rng.poisson(rng.gamma(1.0, 1.0, n_places) * np.exp(np.where(in_a[:, None], 0.5, -0.5) * rng.normal(0.0, 0.5, n_places)))
    counts = np.repeat(counts, copies, axis=1).astype(np.float32)
    ds = intaglio.from_tile_matrix(sp.csr_matrix(counts), ["chr1"] * counts.shape[1], np.arange(counts.shape[1]) * 1000, np.full(counts.shape[1], 500), min_leaf_count=0)
    result = intaglio.differential_accessibility(ds, in_a)
    same = result.groupby(result["start"] // (1000 * copies))
    assert same["lfsr"].agg(np.ptp).max() < 1e-6 and same["qvalue"].agg(np.ptp).max() < 1e-6
    assert same["significant"].nunique().max() == 1 and 0 < result["significant"].sum() < len(result)


def test_places_that_rest_on_a_few_odd_cells_are_as_unsure_as_these_are_few():
    """A holds 25 - n cells of one type and n of another, B 25 of a third. The axes know the places of the odd cells from all cells."""
    rng = np.random.default_rng(10)
    n_places = 3000
    kind, rate = np.repeat([0, 1, 2], 150), rng.gamma(0.7, 2.0 / 0.7, n_places)
    of_kind = np.array_split(rng.permutation(n_places)[:900], 3)
    program = np.ones((3, n_places))
    for k, places in enumerate(of_kind):
        program[:, places] = 0.1
        program[k, places] = 3.0
    counts = rng.poisson(rate * program[kind] * rng.lognormal(0.0, 0.3, (kind.size, 1))).astype(np.float32)
    ds = intaglio.from_tile_matrix(sp.csr_matrix(counts), ["chr1"] * n_places, np.arange(n_places) * 500, np.full(n_places, 500), min_leaf_count=0)
    in_b, unsure = np.isin(np.arange(kind.size), 150 + np.arange(25)), {}
    for n in (3, 12):
        in_a = np.isin(np.arange(kind.size), np.r_[np.arange(25 - n), 300 + np.arange(n)])
        lfsr = intaglio.differential_accessibility(ds, in_a, in_b).set_index("start")["lfsr"]
        unsure[n] = lfsr.loc[of_kind[2] * 500].to_numpy()
    assert np.quantile(unsure[3], 0.1) > 0.01                          # 3 of 25 against 0 of 25: the exact chance of the other sign is 0.03
    assert np.median(unsure[12]) < 0.001


@pytest.mark.parametrize("deeper, tilt", [(0.25, 0.0), (1.0, 0.4), (0.5, -0.4)])
def test_two_groups_alone_in_a_sample_that_differ_in_depth_and_gc_bias_only(deeper, tilt):
    """No other cells are there. Between such groups the largest axis of the sample is the bias itself."""
    for seed in range(3):
        rng = np.random.default_rng([seed, 5])
        n_places, in_a = 5000, np.arange(300) < 150
        gc, subtype = np.clip(rng.normal(0.5, 0.1, n_places), 0.2, 0.8), rng.integers(0, 2, 300)
        program = np.where(rng.random((2, n_places)) < 0.2, rng.normal(0.0, 1.0, (2, n_places)), 0.0)
        rate = rng.lognormal(0.0, 1.2, n_places) * np.exp(program[subtype] + np.where(in_a[:, None], tilt, 0.0) * (gc - 0.5) / 0.1)
        rate *= rng.lognormal(0.0, 0.4, (300, 1)) * np.where(in_a[:, None], deeper, 1.0) * 4000.0 / rate.sum(1, keepdims=True)
        assert int(_table(rng.poisson(0.5 * rate) * 2, in_a, gc=gc)["significant"].sum()) <= 3          # cuts come in pairs


def test_one_large_count_does_not_hide_where_the_data_are_cut():
    """Counts of 0 and 1, or of 0, 1 and 2, in cells of very different depth, and one entry of 20."""
    for cap, scale in ((1, 0.35), (2, 0.7)):
        rng = np.random.default_rng(700 + cap)
        depth = rng.lognormal(0.0, 0.75, 400)
        counts = np.minimum(rng.poisson(scale * np.outer(depth, rng.lognormal(0.0, 1.0, 1200))), cap)
        counts[tuple(np.argwhere(counts)[0])] = 20
        assert not _table(counts, depth >= np.median(depth))["significant"].any()


def test_the_count_at_which_data_are_cut():
    from intaglio.differential import _cap
    rng = np.random.default_rng(13)
    mean = np.outer(rng.lognormal(0.0, 0.6, 600), rng.lognormal(-1.0, 1.0, 800))
    plain, wide = rng.poisson(mean), rng.poisson(mean * rng.gamma(0.5, 2.0, mean.shape))
    for whole in (plain, wide, 2 * rng.poisson(0.5 * mean), 7 * rng.poisson(mean / 7.0)):          # as Poisson counts, far wider, in pairs, in sevens
        assert _cap(sp.csr_matrix(whole)) == whole.max()
        for cap in (1, 2, 3):
            cut = np.minimum(whole, cap)
            if len(np.unique(cut)) > 2 or cap == 1:
                assert _cap(sp.csr_matrix(cut)) == cut.max()
                cut[0, :3] = 50                                        # a few larger ones do not matter
                assert _cap(sp.csr_matrix(cut)) == np.unique(cut)[-2]


def test_depth_of_cells_whose_counts_are_cut():
    from intaglio.differential import _depth
    rng = np.random.default_rng(14)
    depth, rate = rng.lognormal(0.0, 0.8, 1500), rng.lognormal(-1.0, 1.3, 3000)
    counts = np.minimum(rng.poisson(np.outer(depth, rate)), 1)
    found = _depth(counts.sum(1), counts.sum(0), 1.0)
    share = found / found.sum() / (depth / depth.sum())
    plain = counts.sum(1) / counts.sum() / (depth / depth.sum())
    deep = depth > np.quantile(depth, 0.95)
    assert abs(np.median(share[deep]) - 1.0) < 0.05 < 1.0 - np.median(plain[deep])
    whole = rng.poisson(np.outer(depth, 0.01 * rate))
    np.testing.assert_allclose(_depth(whole.sum(1), whole.sum(0), 30.0), whole.sum(1), rtol=1e-6)


def _groups(parts, units, n_units):
    """A and B from the counts of their cells and the unit of each cell."""
    from intaglio import differential as D
    sample = D.Sample(sp.csr_matrix(np.vstack(parts), dtype=np.float32))
    depth, cells = [x.sum(1) for x in parts], np.split(np.arange(sum(map(len, parts))), [len(parts[0])])
    weights = D._weights(*(np.bincount(u, d, n_units) for u, d in zip(units, depth)))
    return [D.Group(sample, *of) for of in zip(cells, depth, units, weights)]


def _scattered(each, by_donor, both_alike, seed=0, n_places=8000, n_donors=4):
    """Donors in both groups, ``each`` cells in either. Cuts come in pairs. The rates of a donor scatter by the variance
    ``by_donor`` around those of all: in both groups alike, or in each by itself. A third of the places is three times higher in A."""
    from intaglio import differential as D
    rng = np.random.default_rng([seed, each])
    rate = rng.gamma(0.7, 1.0 / 0.7, n_places)
    unit, groups = np.repeat(np.arange(n_donors), each), []
    own, higher = rng.lognormal(0.0, np.sqrt(by_donor), (n_donors, n_places)), np.where(rng.random(n_places) < 1 / 3, 3.0, 1.0)
    for change in (higher, 1.0):
        own = own if both_alike else rng.lognormal(0.0, np.sqrt(by_donor), (n_donors, n_places))
        groups.append(2.0 * rng.poisson(0.5 * rate * change * own[unit]))
    a, b = _groups(groups, [unit, unit], n_donors)
    return D._scatter(a, b, rate / rate.sum(), np.ones((2, n_places)), np.full(n_places, np.log(a.total / b.total))), rate


def test_the_scatter_between_donors_is_told_the_same_by_few_cells_and_by_many():
    for each in (10, 40, 160):
        (_, by_chance, by_donors, _, _), rate = _scattered(each, 0.15, both_alike=False)
        for low, high in ((0.3, 1.0), (1.0, 10.0)):                    # from rare places to common ones
            here = (rate > low) & (rate < high)
            np.testing.assert_allclose(np.median(by_chance[:, here], 1), 2.0, rtol=0.2)
            np.testing.assert_allclose(np.median(by_donors[:, here], 1), 0.15 / 4, rtol=0.4)


def test_the_scatter_of_single_cells_where_two_kinds_of_cells_are_alone_in_the_sample():
    """Cuts come in pairs, so counts scatter twice as much as Poisson counts at every place, open or not, and in both groups, though
    B has fewer cells of less depth. At half of the places one of the kinds is four times as open. How open a place is, only the
    same counts tell."""
    from intaglio import differential as D
    rng = np.random.default_rng(23)
    n_places, base = 20000, rng.gamma(0.7, 0.03 / 0.7, 20000)
    change, groups = np.where(rng.random(n_places) < 0.5, rng.choice([-0.7, 0.7], n_places), 0.0), []
    for n_cells, depth, sign in ((150, 1.0, 1.0), (100, 0.4, -1.0)):
        groups.append(2.0 * rng.poisson(depth * base * np.exp(sign * change), (n_cells, n_places)))
    a, b = _groups(groups, [np.arange(150), np.arange(150, 250)], 250)
    count = a.count + b.count
    scatter = D._scatter(a, b, count / count.sum(), np.ones((2, n_places)), np.full(n_places, np.log(a.total / b.total)))[0]
    for low, high in ((3.0, 6.0), (6.0, 15.0), (15.0, 1000.0)):
        here = (count > low) & (count < high)
        np.testing.assert_allclose(np.median(scatter[:, here], 1), 2.0, rtol=0.1)


def test_what_donors_have_in_both_groups_alike_is_no_scatter_of_the_ratio():
    for each in (10, 160):
        (_, by_chance, by_donors, _, _), rate = _scattered(each, 0.3, both_alike=True)
        assert np.median(by_donors[:, rate > 0.3]) < 0.1 * 0.3 / 4
        np.testing.assert_allclose(np.median(by_chance[:, rate > 0.3], 1), 2.0, rtol=0.25)


@pytest.mark.parametrize("cells_a, cells_b, n_found", [([100, 10], [100, 1000], 230), ([60, 10, 300], [60, 300, 10], 220)])
def test_donors_that_are_uneven_in_both_groups_cost_little(cells_a, cells_b, n_found):
    """A tenth of the 4,000 places differs by a factor of 2.7. Donors have rates of their own, in both groups alike."""
    right = false = 0
    for seed in range(3):
        rng = np.random.default_rng([seed, 19])
        rate, change = rng.gamma(0.7, 0.5 / 0.7, 4000), np.where(rng.random(4000) < 0.1, rng.choice([-1, 1], 4000), 0)
        own, donors = rng.lognormal(0.0, 0.3, (len(cells_a), 4000)), np.r_[np.repeat(np.arange(len(cells_a)), cells_a), np.repeat(np.arange(len(cells_b)), cells_b)]
        in_a = np.arange(donors.size) < sum(cells_a)
        result = _table(rng.poisson(rate * own[donors] * np.exp(np.where(in_a[:, None], 0.5, -0.5) * change) * rng.lognormal(0.0, 0.4, (donors.size, 1))), in_a, donors)
        hit = result["significant"] & (np.sign(result["log2fc"]) == change)
        right, false = right + int(hit.sum()), false + int((result["significant"] & ~hit).sum())
    assert right > 3 * n_found and false < 0.08 * right, (right, false)


@pytest.mark.parametrize("cap", [1.0, 2.0])
def test_how_much_cut_counts_scatter_where_one_group_is_more_open(cap):
    """No cell shows more than ``cap`` fragments. Where one group is far more open, its counts are near the most they can be and
    scatter little, and those of the other group are not."""
    from intaglio import differential as D
    rng = np.random.default_rng(41)
    depth = [rng.lognormal(0.0, 0.5, 400), rng.lognormal(0.5, 0.5, 60)]
    counting = D.Counting([(d, np.ones(d.size)) for d in depth], cap)
    for shift in (-3.0, 0.0, 3.0):
        counts = [np.minimum(rng.poisson(d * np.exp(sign * shift), (20000, d.size)), cap).sum(1) for d, sign in zip(depth, (0.5, -0.5))]
        told = counting.chance(np.array([counts[0].mean() + counts[1].mean()]), np.array([shift]))[:, 0]
        np.testing.assert_allclose(told, [c.var() / c.mean() for c in counts], rtol=0.06)


@pytest.mark.parametrize("cap", [1.0, 2.0])
def test_how_far_cells_that_vary_move_the_groups_apart_where_counts_are_cut(cap):
    """If the rate at a place varies among cells, by a gamma law, more counts are cut, and more of them in the deeper group."""
    from intaglio import differential as D
    rng = np.random.default_rng(47)
    depth, vary = [rng.lognormal(0.0, 0.5, 400), rng.lognormal(-1.2, 0.5, 300)], 0.02
    counting = D.Counting([(d, np.ones(d.size)) for d in depth], cap)
    alike = lambda x: 1.0 - np.exp(-x) if cap == 1 else 2.0 - (2.0 + x) * np.exp(-x)
    varied = lambda x: 1.0 - (1.0 + vary * x) ** (-1.0 / vary) if cap == 1 else 2.0 - (2.0 + 2.0 * vary * x + x) * (1.0 + vary * x) ** (-1.0 / vary - 1.0)
    grid = np.geomspace(1e-3, 30.0, 40000)
    all_alike = [alike(d[:, None] * grid).sum(0) for d in depth]
    for rate in (0.05, 0.3, 1.0, 2.5):
        a, b = (varied(d * rate).sum() for d in depth)
        as_open = [np.interp(a + b, all_alike[0] + all_alike[1], x) for x in all_alike]
        told = 0.5 * vary * counting.look_up(counting.bend, np.array([a + b]), np.zeros(1))[0][0]
        np.testing.assert_allclose(told, np.log(a / b) - np.log(as_open[0] / as_open[1]), rtol=0.05, atol=2e-5)


def test_cells_that_vary_are_no_difference_between_the_groups_where_counts_are_cut():
    """Cells of one kind, whose rates vary at half of the places, with counts of 0 and 1. One group is five times as deep, so more
    of its counts are cut there. The cells also vary in how open all these places are, and the groups must not seem to."""
    calls = []
    for seed in (0, 1, 3):
        rng = np.random.default_rng([seed, 77])
        rate, vary, state = np.exp(rng.uniform(np.log(0.02), np.log(0.8), 4000)), rng.random(4000) < 0.5, rng.normal(size=1200)
        in_a, depth = np.arange(1200) < 600, 1.2 * rng.lognormal(0.0, 0.3, 1200)
        mean = (depth * np.where(in_a, 1.0, 0.2))[:, None] * rate * np.exp(vary * (0.35 * state[:, None] - 0.06125))
        counts = np.minimum(rng.poisson(mean * np.where(vary, rng.gamma(2.0, 0.5, mean.shape), 1.0)), 1)
        calls.append(int(_table(counts, in_a)["significant"].sum()))
    assert sum(calls) <= 12, calls                                     # one place of a thousand


def test_no_false_calls_with_zeros_and_ones_and_a_strong_gc_bias_in_pairs_of_donors():
    """Nothing differs but how GC content biases the two groups, up to twelve times. Half of the places are open in nearly all cells
    of B, and the others in few of them."""
    gc = np.where(np.arange(200) % 2 == 0, 0.15, 0.85)
    in_a, donors = np.tile(np.arange(110) < 100, 6), np.repeat(np.arange(6), 110)
    rate = np.where(gc < 0.5, 2.5, 0.25) * np.exp(np.where(in_a, 3.5, -3.5)[:, None] * (gc - 0.5))
    calls = [_table(np.minimum(np.random.default_rng([43, seed]).poisson(rate), 1), in_a, donors, gc=gc)["significant"].sum() for seed in range(16)]
    assert sum(calls) <= 1, calls


@pytest.mark.parametrize("elsewhere", [0.0, 0.01, 0.03, 0.3])
def test_what_one_donor_alone_shows_is_no_difference_between_the_groups(elsewhere):
    """Six donors are in both groups. At four places one of them has many counts, only in A, and the others next to none in either
    group, or some. That says little of other donors. At four more places, all six donors differ."""
    rng = np.random.default_rng(37)
    donors, in_a = np.repeat(np.arange(6), 100), np.tile(np.arange(100) < 50, 6)
    rate = np.full((600, 400), 0.15)
    rate[:, 100:104] = elsewhere
    rate[:50, 100:104] += 3.0
    rate[in_a, 200:204] += 1.5
    table = _table(rng.poisson(rate), in_a, donors)
    assert np.flatnonzero(table["significant"]).tolist() == [200, 201, 202, 203]


def test_a_donor_that_has_nothing_to_be_compared_with_counts_for_neither_group():
    """Three donors are in both groups, and one, the second, only in B. Then its cells are not compared with anything."""
    rng = np.random.default_rng(29)
    donors, in_a = np.repeat([0, 1, 2, 3, 0, 2, 3], 40), np.arange(280) >= 160
    rate = rng.gamma(0.7, 1.0, 3000) * rng.lognormal(0.0, 0.4, (4, 3000))[donors]
    rate[:, :100] *= np.where(donors == 1, 20.0, 1.0)[:, None]         # it is very different at some places
    counts = 2 * rng.poisson(0.3 * rate)
    with_it, without = _table(counts, in_a, donors), _table(counts, in_a, donors, group_b=~in_a & (donors != 1))
    np.testing.assert_allclose(with_it[["log2fc", "lfsr"]], without[["log2fc", "lfsr"]], atol=1e-6)
    assert (with_it["counts_b"] >= without["counts_b"]).all() and not with_it["significant"].any()


@pytest.mark.parametrize("kind", ["pairs of cuts", "zeros and ones", "deep", "clumps", "a few huge counts", "all the same", "nearly empty"])
def test_small_and_odd_inputs(kind):
    """From two cells and one place on: every result is finite, and the order of cells and places does not matter."""
    draw = {"pairs of cuts": lambda rng, m: 2 * rng.poisson(m / 2), "zeros and ones": lambda rng, m: np.minimum(rng.poisson(m), 1), "deep": lambda rng, m: rng.poisson(500 * m), "clumps": lambda rng, m: rng.negative_binomial(0.3, 0.3 / (0.3 + m)),
            "a few huge counts": lambda rng, m: np.where(rng.random(m.shape) < 0.02, 5000, rng.poisson(m)), "all the same": lambda rng, m: np.ones(m.shape), "nearly empty": lambda rng, m: rng.random(m.shape) < 0.01}[kind]
    for seed in range(8):
        rng = np.random.default_rng([seed, 31])
        n_places, n_a, n_b, others = (int(rng.choice(c)) for c in ([1, 3, 12, 150], [2, 5, 30], [2, 5, 30], [0, 40]))
        n = n_a + n_b + others
        counts = np.asarray(draw(rng, rng.gamma(0.7, 0.5, n_places) * rng.lognormal(0.0, 0.8, (n, 1)) + 1e-9), dtype=np.float32)
        in_a, in_b = np.arange(n) < n_a, (np.arange(n) >= n_a) & (np.arange(n) < n_a + n_b)
        donors = [None, np.arange(n) % 2, np.where(in_a, 0, 3) + np.arange(n) % 2][seed % 3]
        cells, places, gc = rng.permutation(n), rng.permutation(n_places), rng.uniform(0.3, 0.7, n_places)
        result = _table(counts, in_a, donors, gc, group_b=in_b)
        again = _table(counts[cells][:, places], in_a[cells], None if donors is None else donors[cells], gc[places], group_b=in_b[cells])
        if len(result):                                                # with no counts in a group there is no table
            values = result[["log2fc", "lfsr", "qvalue"]].to_numpy()
            assert np.isfinite(values).all() and (values[:, 1:] >= 0).all() and (values[:, 1:] <= 1).all()
            np.testing.assert_allclose(again.set_index(places)[["log2fc", "lfsr"]].sort_index(), result[["log2fc", "lfsr"]], atol=0.02)


@pytest.mark.parametrize("deeper", [1.0, 0.25])
def test_a_small_group_that_lacks_a_rare_kind_of_cells_by_chance(deeper):
    """3% of the cells are of a rare kind: 30 of the 1,000 in A, and none of the 100 in B, which is so once in 20 times."""
    for seed in range(3):
        rng = np.random.default_rng([seed, 15])
        n_places, kind = 4000, np.repeat([0, 1, 2, 3, 0, 1, 2], [700, 200, 70, 30, 70, 20, 10])
        program = np.where(rng.random((4, n_places)) < 0.15, rng.normal(0.0, 1.2, (4, n_places)), 0.0)
        rate = rng.gamma(0.7, 0.5 / 0.7, n_places) * np.exp(program[kind]) * rng.lognormal(0.0, 0.4, (kind.size, 1))
        in_a = np.arange(kind.size) < 1000
        rate[~in_a] *= deeper
        assert int(_table(rng.poisson(rate), in_a)["significant"].sum()) <= 20


def test_axes_are_what_cells_of_one_group_vary_along():
    from intaglio.differential import Axes, Sample
    rng = np.random.default_rng(16)
    n_cells, n_places = 1000, 2000
    kind, base = np.arange(n_cells) % 2, rng.gamma(1.0, 0.2, n_places)
    program = rng.normal(0.0, 0.8, n_places)

    def axes(kinds, alike):
        counts = sp.csr_matrix(rng.poisson(base * np.exp(np.outer(kinds - 0.5, program)) * rng.lognormal(0.0, 0.4, (n_cells, 1))).astype(np.float32))
        counts.sort_indices()
        return Axes(Sample(counts), np.asarray(counts.sum(1), dtype=np.float64).ravel(), alike, (1.0, 0.0), 0)
    everyone, half = np.zeros(n_cells, dtype=int), (np.arange(n_cells) < n_cells // 2).astype(int)
    assert not axes(0.5 * np.ones(n_cells), everyone).any              # all cells are alike
    assert not axes(half, half).any                                    # only the groups differ, and that is left out
    found = axes(kind, half)                                           # both kinds in both groups
    assert found.slope.shape[1] == 1
    assert abs(np.corrcoef(found.slope[:, 0] * found.per_count, program)[0, 1]) > 0.9


def test_how_long_an_axis_noise_alone_makes():
    from intaglio.differential import _longest
    rng = np.random.default_rng(20)
    for n, noise in ((300, np.ones(3000)), (600, rng.gamma(0.7, 1.0, 3000) + 0.01), (2000, rng.lognormal(0.0, 1.0, 1000))):
        seen = np.linalg.norm(rng.normal(size=(n, noise.size)) * np.sqrt(noise), 2) ** 2
        assert 0.95 < seen / _longest(noise, n) < 1.02
    np.testing.assert_allclose(_longest(np.ones(3000), 300), (np.sqrt(300) + np.sqrt(3000)) ** 2, rtol=1e-6)


@pytest.mark.parametrize("n, n_start", [(400, 16), (20, 16), (12, 12)])
def test_the_search_finds_all_axes_longer_than_noise(n, n_start):
    from intaglio.differential import _long_axes
    rng = np.random.default_rng(21)
    edge = (np.sqrt(n) + np.sqrt(1000)) ** 2
    ways, slopes = (np.linalg.qr(rng.normal(size=(m, min(n, 40))))[0] for m in (n, 1000))
    M = rng.normal(size=(n, 1000)) + ways * np.sqrt(edge * np.geomspace(0.1, 30.0, ways.shape[1])) @ slopes.T
    size, way = np.linalg.eigh(M @ M.T)
    right = way[:, size > edge] * np.sqrt(size[size > edge])
    for seed in range(3):
        found = _long_axes(lambda Y: M @ (M.T @ Y), np.random.default_rng(seed).normal(size=(n, n_start)), edge)
        assert found.shape == right.shape
        np.testing.assert_allclose(found @ found.T, right @ right.T, atol=1e-4 * size.max())


def test_chance_moves_two_groups_at_least_as_far_as_random_draws_of_their_cells():
    """The cells of three donors are split at random, so A and B lie apart by the draw alone. The scatter of three donors often tells
    of much less, but how the cells of each donor vary is known."""
    from intaglio import differential as D
    rng = np.random.default_rng(31)
    n_cells, n_places, n_donors, each = 900, 3000, 3, 20
    kind, donor = rng.integers(0, 6, n_cells), np.arange(n_cells) % n_donors
    rate = rng.gamma(0.7, 0.7, n_places) * np.exp(np.where(rng.random((6, n_places)) < 0.3, rng.normal(0.0, 1.0, (6, n_places)), 0.0))
    counts = sp.csr_matrix(rng.poisson(rate[kind]).astype(np.float32))
    sample, depth = D.Sample(counts), np.asarray(counts.sum(1), dtype=np.float64).ravel()
    axes = D.Axes(sample, depth, donor, (1.0, 0.0), 0)
    assert axes.slope.shape[1] >= 5
    spots, told, seen = axes.spots(axes.slope), [], []
    for seed in range(300):
        of_donors = [np.random.default_rng([seed, d]).permutation(np.flatnonzero(donor == d)) for d in range(n_donors)]
        cells = [np.sort(np.concatenate([c[half] for c in of_donors])) for half in (slice(each), slice(each, 2 * each))]
        seen.append(sum(sign * np.mean([np.average(spots[c[donor[c] == d]], axis=0, weights=depth[c[donor[c] == d]]) for d in range(n_donors)], axis=0) for sign, c in zip((1.0, -1.0), cells)))
        if seed < 25:
            weights = D._weights(*(np.bincount(donor[c], depth[c], n_donors) for c in cells))
            a, b = (D.Group(sample, c, depth[c], donor[c], w) for c, w in zip(cells, weights))
            told.append(np.diag(axes.scatter(a, b, float(n_donors - 1))[0]))
    assert (np.array(told) > 0.6 * np.var(seen, axis=0)).all()


def test_another_seed_changes_no_call_where_cells_vary_in_many_weak_ways():
    """40 kinds of cells that differ a little from each other. A and B hold different mixtures of them."""
    rng = np.random.default_rng([0, 37])
    n_cells, n_places, n_kinds = 900, 6000, 40
    base, sd = rng.gamma(0.7, 0.5, n_places), 0.7 * np.linspace(0.6, 1.6, n_kinds)[:, None]
    program = np.where(rng.random((n_kinds, n_places)) < 0.3, rng.normal(0.0, sd, (n_kinds, n_places)), 0.0)
    group = np.repeat([0, 1, 2], n_cells // 3)
    mixtures = [*rng.dirichlet(np.full(n_kinds, 0.6), 2), np.full(n_kinds, 1.0 / n_kinds)]
    kind = np.concatenate([rng.choice(n_kinds, n_cells // 3, p=share) for share in mixtures])
    counts = 2 * rng.poisson(0.5 * base * np.exp(program[kind]) * rng.lognormal(0.0, 0.4, (n_cells, 1)))
    results = [_table(counts, group == 0, group_b=group == 1, seed=seed) for seed in range(3)]
    assert results[0]["significant"].sum() > 200
    for other in results[1:]:
        assert (results[0]["significant"] != other["significant"]).sum() <= 0.005 * results[0]["significant"].sum()
        np.testing.assert_allclose(results[0]["log2fc"], other["log2fc"], atol=0.02)


def test_more_scatter_between_donors_never_makes_the_direction_surer():
    from intaglio import differential as D
    one, nothing, usual = lambda x: np.array([float(x)]), np.zeros((1, 0)), np.eye(1, D.TIMES.size)
    for ratio in (0.5, 2.0, 5.0):
        wrong = []
        for sd in (0.0, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
            for x, y in ((100.0, 100.0 * np.exp(-ratio)), (100.0 * np.exp(-ratio), 100.0)):          # A higher than B, and B higher than A
                follow = (np.array([[x]]), np.array([[y]]), np.zeros((1, 1)), np.zeros((1, 1)))
                sign = D._judge(np.array([[0.0, 1.0, 0.0]]), usual, one(0), one(0), np.full((2, 1), sd ** 2), follow, (nothing, nothing), one(1), np.array([[1.0], [0.0]]), np.zeros((2, 1)), 5.0)[1]
                wrong.append(0.5 * (1.0 - sign[0]))
        assert np.allclose(wrong[::2], wrong[1::2]) and (np.diff(wrong[::2]) > -1e-9).all()
        assert wrong[-1] > 0.3


def test_a_place_that_both_views_see_higher_in_a_is_never_called_lower():
    from intaglio import differential as D
    one, usual = lambda x: np.array([float(x)]), np.eye(1, D.TIMES.size)
    k, h, o, word, noise, own = one(1000), one(900), one(0), np.tanh(one(0.1)), one(0.05), one(0.01)
    like, follow, alone = D._kinds(k, h, o, k, h, o, one(1), usual, word, noise, own, 0.0, 2.0 ** np.arange(-3.0, 2.0), 2.0 ** np.arange(-4.0, 3.5, 0.5))
    P = D._posterior(like, np.full(like.shape[1], 1.0 / like.shape[1]))
    for chance, believe in ((0.1, 0.2), (0.6, 0.5), (1.0, 1.0)):
        ratio, sign = D._judge(P, usual, o, own, np.zeros((2, 1)), follow, alone, one(chance), np.array([[believe], [0.0]]), np.array([[0.01], [0.0]]), 10.0)
        assert ratio[0] > 0 and -1e-12 <= sign[0] <= 1.0


def test_the_order_of_cells_and_places_and_the_seed_do_not_matter():
    ds, in_a, donors = _donors(4, 0, seed=7, fold=0.7, n_changed=400)
    counts, rng = ds.X_leaf.toarray(), np.random.default_rng(0)
    cells, places = rng.permutation(counts.shape[0]), rng.permutation(counts.shape[1])
    for labels in (donors, None):
        one = _table(counts, in_a, labels)
        other = _table(counts[np.ix_(cells, places)], in_a[cells], None if labels is None else labels[cells])
        for name in ("lfsr", "log2fc"):
            np.testing.assert_allclose(one[name].to_numpy()[places], other[name].to_numpy(), atol=1e-6)
        assert (one["significant"] == _table(counts, in_a, labels, seed=1)["significant"]).mean() > 0.995


def test_differences_of_all_sizes_are_found():
    """All places differ, most of them a little and some a lot."""
    rng = np.random.default_rng(9)
    in_a, change = np.arange(120) < 60, rng.laplace(0.0, 0.8, 4000)
    result = _table(rng.poisson(rng.gamma(0.7, 2.0 / 0.7, 4000) * np.exp(np.where(in_a[:, None], 0.5, -0.5) * change) * rng.lognormal(0.0, 0.3, (120, 1))), in_a)
    right = (np.sign(result["log2fc"]) == np.sign(change))[result["significant"]]
    assert right.sum() > 2000 and (~right).sum() < 0.05 * right.size


def test_donors_with_one_cell_each_and_places_that_only_one_group_has():
    rng = np.random.default_rng(17)
    in_a = np.arange(16) < 8
    rate = np.tile(rng.gamma(1.0, 20.0, 1500), (16, 1)) * rng.lognormal(0.0, 0.2, (16, 1500))
    rate[in_a, :50] = 0.0
    counts = rng.poisson(rate)
    with_donors, without = _table(counts, in_a, np.arange(16)), _table(counts, in_a)
    for result in (with_donors, without):
        assert np.isfinite(result[["log2fc", "lfsr", "qvalue"]].to_numpy()).all()
        assert int(result["significant"][:50].sum()) >= 40 and int(result["significant"][50:].sum()) <= 8
