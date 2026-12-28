import gzip

import numpy as np
import pandas as pd
import scipy.sparse as sp

import intaglio


DONORS = (None, np.tile(np.arange(4), 40), np.repeat(np.arange(8), 20))       # cells alone; four donors in both groups; four in each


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
    for donors in DONORS:
        df = intaglio.differential_accessibility(ds, group_a, ~group_a, donor_labels=donors)
        assert len(df) == len(ch)
        row = df[(df["chrom"] == "chr1") & (df["start"] == 7000)].iloc[0]
        assert (row["counts_a"], row["counts_b"]) == (X[group_a, 2].sum(), X[~group_a, 2].sum())
        assert row["log2fc"] < -2.0 and row["significant"]
        row = df[(df["chrom"] == "chr1") & (df["start"] == 100)].iloc[0]
        assert row["counts_b"] == 0 and row["log2fc"] > 2.0 and row["significant"]


def test_differential_accessibility_off_grid_straddling_neighbors_and_one_based_tiles():
    rng = np.random.default_rng(11)
    group_a = np.arange(160) < 80

    # Non-overlapping off-grid peaks: neutral high-count peak [200, 600) straddles 500,
    # followed by differential peak [650, 1150) and neutral flank [1200, 1700).
    ch = ["chr1"] * 19 + ["chr2"] * 16
    st = [200, 650, 1200] + [10000 + 1000 * i for i in range(16)] + [1000 * i for i in range(16)]
    wd = [400, 500, 500] + [500] * 32
    X = rng.poisson(2.0, size=(160, len(ch))).astype(np.float32)
    X[:, 0] = rng.poisson(5.0, size=160)  # ~400 vs ~400 neutral straddler
    X[:, 2] = rng.poisson(5.0, size=160)  # ~400 vs ~400 neutral right flank
    cell_in_donor = np.arange(160) % 20
    X[:, 1] = np.where(group_a, (cell_in_donor < 15).astype(np.float32), (cell_in_donor < 3).astype(np.float32))
    # 1-based fixed-width tiles (1, 501, 1001, ...): tile [1, 501) ends at 501 > 500.
    st_1b = [1, 501, 1001] + [10001 + 1000 * i for i in range(16)] + [1001 + 1000 * i for i in range(16)]
    for starts, widths in ((st, wd), (st_1b, [500] * len(ch))):
        ds = intaglio.from_tile_matrix(sp.csr_matrix(X), ch, starts, widths, min_leaf_count=1)
        for donors in DONORS:
            df = intaglio.differential_accessibility(ds, group_a, ~group_a, donor_labels=donors)
            hit = df[(df["chrom"] == "chr1") & (df["start"] == starts[1]) & (df["end"] == starts[1] + 500)]
            assert len(hit) == 1
            row = hit.iloc[0]
            assert (row["counts_a"], row["counts_b"]) == (X[group_a, 1].sum(), X[~group_a, 1].sum())
            assert row["log2fc"] > 2.0 and row["significant"]


def test_given_places_hold_the_columns_whose_middle_lies_in_them():
    rng = np.random.default_rng(11)
    group_a = np.arange(160) < 80
    ch = ["chr1"] * 19 + ["chr2"] * 16
    st = [200, 650, 1200] + [10000 + 1000 * i for i in range(16)] + [1000 * i for i in range(16)]
    wd = [400, 500, 500] + [500] * 32
    X = rng.poisson(2.0, size=(160, len(ch))).astype(np.float32)
    X[:, 0], X[:, 2] = rng.poisson(5.0, size=160), rng.poisson(5.0, size=160)
    X[:, 1] = rng.poisson(np.where(group_a, 4.0, 0.5))
    ds = intaglio.from_tile_matrix(sp.csr_matrix(X), ch, st, wd, min_leaf_count=1)
    where = pd.DataFrame({"chrom": ["chr1", "chr1", "chr1", "chr1", "chr9"] + ch[3:], "start": [500, 0, 880, 5000, 0] + st[3:], "end": [1000, 1500, 940, 6000, 500] + [s + 500 for s in st[3:]]})
    holds = [[1], [0, 1, 2], [1], [], []] + [[k] for k in range(3, len(ch))]           # by the middles 400, 900 and 1450; the third is narrower than its column
    for donors in DONORS:
        df = intaglio.differential_accessibility(ds, group_a, ~group_a, donor_labels=donors, elements=where)
        got = where.merge(df, on=["chrom", "start", "end"], how="left")
        for own, a, b in zip(holds, got["counts_a"], got["counts_b"]):
            assert (a, b) == (X[np.ix_(group_a, own)].sum(), X[np.ix_(~group_a, own)].sum())
        assert got["significant"][0] and got["log2fc"][0] > 1.5
        assert (got["lfsr"][[3, 4]] == 1.0).all() and not got["significant"][[3, 4]].any()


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


def test_fragments_are_counted_once_in_every_place_that_holds_one_of_their_cuts(tmp_path):
    rng = np.random.default_rng(3)
    size, n_cells, rows = {"chr1": 60000, "chr2": 30000}, 12, []
    for chrom, n in (("chr1", 3000), ("chr2", 1500)):
        start = rng.integers(0, size[chrom] - 700, n)
        rows += [(chrom, int(s), int(s + w), int(c)) for s, w, c in zip(start, rng.integers(30, 600, n), rng.integers(0, n_cells, n))]
    rows += [rows[i] for i in rng.integers(0, len(rows), 600)]                      # PCR duplicates
    with gzip.open(tmp_path / "f.tsv.gz", "wt") as f:
        f.writelines(f"{c}\t{s}\t{e}\tC{x}\t1\n" for c, s, e, x in sorted(rows))
    ds = intaglio.ingest_fragments(tmp_path / "f.tsv.gz", [f"C{i}" for i in range(n_cells)], size)
    where = pd.DataFrame([(c, int(s), int(s + w)) for c in ("chr2", "chr1") for s, w in zip(rng.integers(0, size[c] - 3000, 60), rng.integers(1, 3000, 60))], columns=["chrom", "start", "end"])
    where = pd.concat([where, pd.DataFrame({"chrom": ["chrUn"], "start": [100], "end": [900]})], ignore_index=True)       # overlapping places, and one that no fragment can reach
    group_a = np.arange(n_cells) < 5
    got = where.merge(intaglio.differential_accessibility(ds, group_a, elements=where), on=["chrom", "start", "end"])
    assert len(got) == len(where)
    for row in got.itertuples():
        of = [x for c, s, e, x in set(rows) if c == row.chrom and (row.start <= s < row.end or row.start <= e - 1 < row.end)]
        assert (row.counts_a, row.counts_b) == (sum(x < 5 for x in of), sum(x >= 5 for x in of))
