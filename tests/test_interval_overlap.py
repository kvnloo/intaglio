import numpy as np
import pandas as pd
import scipy.sparse as sp

import intaglio


def test_differential_accessibility_excludes_disjoint_nested_leaves():
    rng = np.random.default_rng(7)
    group_a = np.arange(160) < 80
    ch = ["chr1"] * 19 + ["chr2"] * 16
    st = [0, 100, 7000] + [20000 + 1000 * i for i in range(16)] + [1000 * i for i in range(16)]
    wd = [10000, 200, 500] + [500] * 32
    X = rng.poisson(2.0, size=(160, len(ch))).astype(np.float32)
    X[:, 0] = rng.poisson(1.0, size=160)
    X[group_a, 1], X[~group_a, 1] = rng.poisson(18.0, size=80), 0.0
    X[group_a, 2], X[~group_a, 2] = rng.poisson(0.5, size=80), rng.poisson(10.0, size=80)
    ds = intaglio.from_tile_matrix(sp.csr_matrix(X), ch, st, wd, min_leaf_count=1)
    inv_fano = 1.0 / max(float(ds.count_fano_scale), 1.0)
    exp = [float(X[group_a, 2].sum()) * inv_fano, float(X[~group_a, 2].sum()) * inv_fano]
    paired = np.tile(np.arange(4), 40)
    nested = np.concatenate([np.repeat(np.arange(4), 20), np.repeat(np.arange(4, 8), 20)])
    for donors in (None, paired, nested):
        df = intaglio.differential_accessibility(ds, group_a, ~group_a, donor_labels=donors, n_mirrors=8, seed=0)
        hit = df[(df["chrom"] == "chr1") & (df["start"] >= 5000) & (df["start"] < 10000)]
        assert len(hit) == 1
        row = hit.iloc[0]
        np.testing.assert_allclose([row["counts_a"], row["counts_b"]], exp, rtol=1e-4)
        assert row["log2fc"] < -2.0 and row["z_sandwich"] < -10.0 and row["score"] < -10.0


def test_differential_accessibility_off_grid_straddling_neighbors_and_one_based_tiles():
    rng = np.random.default_rng(11)
    group_a = np.arange(160) < 80
    paired = np.tile(np.arange(4), 40)
    nested = np.concatenate([np.repeat(np.arange(4), 20), np.repeat(np.arange(4, 8), 20)])

    # Non-overlapping off-grid peaks: neutral high-count peak [200, 600) straddles st_bp=500,
    # followed by differential peak [650, 1150) in bin 1 ([500, 1000)) and neutral flank [1200, 1700).
    ch = ["chr1"] * 19 + ["chr2"] * 16
    st = [200, 650, 1200] + [10000 + 1000 * i for i in range(16)] + [1000 * i for i in range(16)]
    wd = [400, 500, 500] + [500] * 32
    X = rng.poisson(2.0, size=(160, len(ch))).astype(np.float32)
    X[:, 0] = rng.poisson(5.0, size=160)  # ~400 vs ~400 neutral straddler
    X[:, 2] = rng.poisson(5.0, size=160)  # ~400 vs ~400 neutral right flank
    cell_in_donor = np.arange(160) % 20
    X[:, 1] = np.where(group_a, (cell_in_donor < 15).astype(np.float32), (cell_in_donor < 3).astype(np.float32))
    ds = intaglio.from_tile_matrix(sp.csr_matrix(X), ch, st, wd, min_leaf_count=1)
    inv_fano = 1.0 / max(float(ds.count_fano_scale), 1.0)
    exp = [float(X[group_a, 1].sum()) * inv_fano, float(X[~group_a, 1].sum()) * inv_fano]
    for donors in (None, paired, nested):
        df = intaglio.differential_accessibility(ds, group_a, ~group_a, donor_labels=donors, n_mirrors=8, seed=0)
        hit = df[(df["chrom"] == "chr1") & (df["start"] == 500) & (df["end"] == 1000)]
        assert len(hit) == 1
        row = hit.iloc[0]
        np.testing.assert_allclose([row["counts_a"], row["counts_b"]], exp, rtol=1e-4)
        assert row["log2fc"] > 2.0 and row["z_sandwich"] > 5.0 and row["score"] > 2.0

    # 1-based fixed-width tiles (1, 501, 1001, ...): tile [1, 501) ends at 501 > 500.
    st_1b = [1, 501, 1001] + [10001 + 1000 * i for i in range(16)] + [1001 + 1000 * i for i in range(16)]
    wd_1b = [500] * len(ch)
    ds_1b = intaglio.from_tile_matrix(sp.csr_matrix(X), ch, st_1b, wd_1b, min_leaf_count=1)
    inv_fano_1b = 1.0 / max(float(ds_1b.count_fano_scale), 1.0)
    exp_1b = [float(X[group_a, 1].sum()) * inv_fano_1b, float(X[~group_a, 1].sum()) * inv_fano_1b]
    df_1b = intaglio.differential_accessibility(ds_1b, group_a, ~group_a, n_mirrors=8, seed=0)
    hit_1b = df_1b[(df_1b["chrom"] == "chr1") & (df_1b["start"] == 500) & (df_1b["end"] == 1000)]
    assert len(hit_1b) == 1
    row_1b = hit_1b.iloc[0]
    np.testing.assert_allclose([row_1b["counts_a"], row_1b["counts_b"]], exp_1b, rtol=1e-4)
    assert row_1b["log2fc"] > 2.0 and row_1b["z_sandwich"] > 5.0 and row_1b["score"] > 2.0


def test_linking_excludes_disjoint_nested_leaves_for_elements_and_tss():
    rng = np.random.default_rng(7)
    prog1 = np.arange(120) < 60
    ch = ["chr1"] * 13 + ["chr2"] * 30
    st = [0, 100, 15000] + [40000 + 2000 * i for i in range(10)] + [2000 * i for i in range(30)]
    wd = [20000, 200, 500] + [500] * 40
    X = rng.binomial(1, 0.25, size=(120, len(ch))).astype(np.float32)
    X[:, 0] = rng.binomial(1, 0.05, size=120)
    X[:, 1], X[:, 2] = np.where(prog1, 1.0, 0.0), np.where(prog1, 0.0, rng.binomial(1, 0.25, size=120))
    X[:, 3] = np.where(prog1, 1.0, 0.0)  # positive-control cis element at [40000, 40500)
    ds = intaglio.from_tile_matrix(sp.csr_matrix(X), ch, st, wd, min_leaf_count=1)
    el_df = pd.DataFrame({"chrom": ["chr1"] + ch[3:], "start": [15000] + st[3:], "end": [15500] + [s + 500 for s in st[3:]]})
    rna = np.column_stack([np.where(prog1, 20.0, 0.0), rng.poisson(2.0, size=120)]).astype(np.float32)
    tss = pd.DataFrame({"chrom": ["chr1", "chr2"], "tss": [10000, 10000], "gene_name": ["G1", "G2"]})
    lk_el = intaglio.link_enhancers_to_genes(ds, tss, rna_counts=sp.csc_matrix(rna), rna_gene_names=["G1", "G2"], elements_df=el_df, seed=0)
    assert lk_el[(lk_el["gene_name"] == "G1") & (lk_el["start"] == 15000)].empty
    pos_el = lk_el[(lk_el["gene_name"] == "G1") & (lk_el["start"] == 40000)]
    assert len(pos_el) == 1 and float(pos_el.iloc[0]["z_link"]) > 2.5

    # ATAC-only M_tss: G1 TSS at 15250 has only disjoint nested leaf 1 ([100, 300)), so G1 -> [40000, 40500) must not link;
    # positive-control G3 TSS at 44250 overlaps leaf 5 ([44000, 44500), prog1-active) and links to [40000, 40500).
    X_atac = X.copy()
    X_atac[:, 1], X_atac[:, 3], X_atac[:, 5] = np.where(prog1, 10.0, 0.0), np.where(prog1, 1.0, 0.0), np.where(prog1, 10.0, 0.0)
    ds_atac = intaglio.from_tile_matrix(sp.csr_matrix(X_atac), ch, st, wd, min_leaf_count=1)
    tss_atac = pd.DataFrame({"chrom": ["chr1", "chr1", "chr2"], "tss": [15250, 44250, 10250], "gene_name": ["G1", "G3", "G2"]})
    el_atac = pd.DataFrame({"chrom": ch[3:], "start": st[3:], "end": [s + 500 for s in st[3:]]})
    lk_tss = intaglio.link_enhancers_to_genes(ds_atac, tss_atac, elements_df=el_atac, seed=0)
    assert lk_tss[(lk_tss["gene_name"] == "G1") & (lk_tss["start"] == 40000)].empty
    pos_tss = lk_tss[(lk_tss["gene_name"] == "G3") & (lk_tss["start"] == 40000)]
    assert len(pos_tss) == 1 and float(pos_tss.iloc[0]["z_link"]) > 2.5


def test_linking_cis_window_sorts_overlapping_elements_by_midpoint():
    rng = np.random.default_rng(7)
    prog1 = np.arange(120) < 60
    ch = ["chr1"] * 3 + ["chr2"] * 80
    st = [0, 1000, 2000] + [2000 * i for i in range(80)]
    wd = [500, 99000, 500] + [500] * 80
    X = rng.binomial(1, 0.25, size=(120, len(ch))).astype(np.float32)
    X[:, 0], X[:, 1], X[:, 2] = rng.binomial(1, 0.6, size=120), rng.binomial(1, 0.6, size=120), np.where(prog1, 1.0, 0.0)
    rna = np.column_stack([np.where(prog1, 20.0, 0.0), rng.poisson(2.0, size=120)]).astype(np.float32)
    tss = pd.DataFrame({"chrom": ["chr1", "chr2"], "tss": [2300, 10000], "gene_name": ["G1", "G2"]})
    ds = intaglio.from_tile_matrix(sp.csr_matrix(X), ch, st, wd, min_leaf_count=1)
    ds_disj = intaglio.from_tile_matrix(sp.csr_matrix(X), ch, [0, 90000, 2000] + st[3:], [500, 10000, 500] + wd[3:], min_leaf_count=1)
    el_df = pd.DataFrame({"chrom": ch, "start": st, "end": [s + w for s, w in zip(st, wd)]})
    for ds_i, el_i in ((ds, None), (ds_disj, el_df)):
        lk = intaglio.link_enhancers_to_genes(ds_i, tss, rna_counts=sp.csc_matrix(rna), rna_gene_names=["G1", "G2"], elements_df=el_i, max_cis_bp=5000, seed=0)
        hit = lk[(lk["gene_name"] == "G1") & (lk["start"] == 2000) & (lk["end"] == 2500)]
        assert len(hit) == 1 and int(hit.iloc[0]["distance_bp"]) == 50 and float(hit.iloc[0]["z_link"]) > 2.5
