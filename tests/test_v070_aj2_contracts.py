"""Regression tests for INTAGLIO v0.7.0 AJ2 contracts: contiguity, sigma_bio attribution, and real-count guards."""
import warnings
import numpy as np
import pytest
import scipy.sparse as sp

from intaglio import fit_embedding, from_tile_matrix
from intaglio._aj2_core import _csr_ptrs, _ptr


def test_ptr_and_csr_ptrs_reject_non_contiguous_without_dangling_pointer():
    """_ptr() and _csr_ptrs() must reject non-C-contiguous arrays instead of returning pointers to freed temporaries."""
    contig = np.arange(8, dtype=np.float64)
    assert _ptr(contig) == [int(contig.ctypes.data)]

    strided = np.arange(16, dtype=np.float64)[::2]
    assert not strided.flags.c_contiguous
    with pytest.raises(ValueError, match="C-contiguous"):
        _ptr(strided)

    f_order = np.asfortranarray(np.ones((4, 3), dtype=np.float64))
    assert not f_order.flags.c_contiguous
    with pytest.raises(ValueError, match="C-contiguous"):
        _ptr(f_order)

    X = sp.csr_matrix(
        (np.array([1.0, 2.0], dtype=np.float32), np.array([0, 1], dtype=np.int32), np.array([0, 1, 2], dtype=np.int32)),
        shape=(2, 2),
    )
    X.has_canonical_format = True
    assert len(_csr_ptrs(X)) == 3
    X.data = np.array([1.0, 9.0, 2.0, 9.0], dtype=np.float32)[::2]
    assert not X.data.flags.c_contiguous
    with pytest.raises(ValueError, match="C-contiguous"):
        _csr_ptrs(X)


def test_multicomponent_max_rank_sigma_bio_matches_kept_axes_and_order_invariant():
    """Under max_rank truncation across disconnected components, sigma_bio must match the kept axes and be order-invariant."""
    rng = np.random.default_rng(77)
    p1 = np.tile(np.where(np.arange(80) < 40, 2.5, 0.05), (40, 1))
    p2 = np.tile(np.where(np.arange(80) >= 40, 2.5, 0.05), (40, 1))
    weak = sp.csr_matrix(rng.poisson(np.vstack([p1, p2])).astype(np.float32))
    strong = sp.csr_matrix(rng.poisson(np.vstack([p1 * 2.0, p2 * 2.0])).astype(np.float32))

    X_ws = sp.block_diag((weak, strong), format="csr")
    X_sw = sp.block_diag((strong, weak), format="csr")
    chroms = ["chr1"] * 160
    starts = np.arange(160, dtype=np.int64) * 1000
    widths = np.full(160, 500, dtype=np.int32)

    emb_full = fit_embedding(from_tile_matrix(X_ws, chroms, starts, widths), seed=0)
    emb_ws = fit_embedding(from_tile_matrix(X_ws, chroms, starts, widths), max_rank=2, seed=0)
    emb_sw = fit_embedding(from_tile_matrix(X_sw, chroms, starts, widths), max_rank=2, seed=0)

    assert emb_full.k_star == 3 and emb_ws.k_star == 2 and emb_sw.k_star == 2
    assert float(np.linalg.norm(emb_ws.embedding[:80, 2:4])) == 0.0
    assert float(np.linalg.norm(emb_ws.embedding[80:, 2:4])) > 1.0
    # Kept intra-component axis is the stronger component (max of the two component sigma_bio values).
    expected_kept = float(np.max(emb_full.sigma_bio[1:]))
    assert np.isclose(emb_ws.sigma_bio[1], expected_kept, rtol=1e-6)
    assert np.allclose(emb_ws.sigma_bio, emb_sw.sigma_bio, rtol=1e-6)


def test_from_tile_matrix_and_transform_reject_complex_without_warning():
    """from_tile_matrix() and IntaglioEmbedding.transform() must reject complex matrices cleanly with zero ComplexWarning."""
    rng = np.random.default_rng(78)
    p1 = np.tile(np.where(np.arange(80) < 40, 2.5, 0.05), (40, 1))
    p2 = np.tile(np.where(np.arange(80) >= 40, 2.5, 0.05), (40, 1))
    A = sp.csr_matrix(rng.poisson(np.vstack([p1, p2])).astype(np.float32))
    chroms = ["chr1"] * 80
    starts = np.arange(80, dtype=np.int64) * 1000
    widths = np.full(80, 500, dtype=np.int32)

    ds = from_tile_matrix(A, chroms, starts, widths)
    emb = fit_embedding(ds, seed=0)
    assert emb.k_star >= 1

    c_dense = A.toarray().astype(np.complex128) + 1j
    c_csr = sp.csr_matrix(c_dense)
    complex_warn = getattr(getattr(np, "exceptions", np), "ComplexWarning", Warning)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for bad in (c_dense, c_csr):
            with pytest.raises(ValueError, match="non-real"):
                from_tile_matrix(bad, chroms, starts, widths)
            with pytest.raises(ValueError, match="real integer"):
                emb.transform(bad)
    assert not any(issubclass(w.category, complex_warn) for w in caught)
    # Valid binary boolean count matrices stay accepted cleanly.
    Z_bool = emb.transform(A.toarray() > 0)
    assert Z_bool.shape == emb.embedding.shape and bool(np.all(np.isfinite(Z_bool)))


def _inject_explicit_zeros(X_clean: sp.csr_matrix, rng: np.random.Generator, frac: float = 0.25) -> sp.csr_matrix:
    rows, cols = np.nonzero((X_clean.toarray() == 0) & (rng.random(X_clean.shape) < frac))
    Xc = X_clean.tocoo()
    X_ez = sp.coo_matrix(
        (np.concatenate([Xc.data.astype(np.float32), np.zeros(rows.size, dtype=np.float32)]),
         (np.concatenate([Xc.row, rows]), np.concatenate([Xc.col, cols]))),
        shape=X_clean.shape,
    ).tocsr()
    X_ez.sort_indices()
    X_ez.has_canonical_format = True
    assert X_ez.nnz > X_clean.nnz and (X_clean - X_ez).nnz == 0
    return X_ez


def test_explicit_stored_zeros_ingest_embed_transform_and_motifs():
    """Explicit stored zeros must yield exact 0.0 parity across ingest, embedding, transform, and motifs."""
    from intaglio import compute_motif_deviations

    rng = np.random.default_rng(101)
    n_c, n_f = 120, 200
    rates = np.full((n_c, n_f), 0.02, dtype=np.float64)
    rates[:60, :60], rates[60:, 60:120], rates[:, 120:] = 0.6, 0.6, 0.008
    X_clean = sp.csr_matrix(rng.poisson(rates).astype(np.float32))
    X_ez = _inject_explicit_zeros(X_clean, rng, frac=0.25)
    orig_nnz = X_ez.nnz

    chroms, starts, widths = ["chr1"] * n_f, np.arange(n_f, dtype=np.int64) * 1000, np.full(n_f, 500, dtype=np.int32)
    gc = rng.uniform(0.35, 0.65, size=n_f).astype(np.float32)
    ds_c = from_tile_matrix(X_clean, chroms, starts, widths, feature_gc=gc)
    ds_z = from_tile_matrix(X_ez, chroms, starts, widths, feature_gc=gc)
    assert X_ez.nnz == orig_nnz and ds_z.X_leaf.nnz == ds_c.X_leaf.nnz
    assert (ds_z.count_fano_scale, ds_z.count_disp_slope) == (ds_c.count_fano_scale, ds_c.count_disp_slope)

    emb_c, emb_z = fit_embedding(ds_c, seed=0), fit_embedding(ds_z, seed=0)
    assert emb_z.k_star == emb_c.k_star >= 1 and emb_z.n_selected_features == emb_c.n_selected_features
    assert float(np.max(np.abs(emb_z.embedding - emb_c.embedding))) == 0.0
    assert float(np.max(np.abs(emb_z.opk_W - emb_c.opk_W))) == 0.0
    assert float(np.max(np.abs(emb_z.opk_b - emb_c.opk_b))) == 0.0
    assert float(np.max(np.abs(emb_z.transform(ds_z.X_leaf) - emb_c.transform(ds_c.X_leaf)))) == 0.0

    motif_hits = sp.csr_matrix((rng.random((ds_c.X_leaf.shape[1], 6)) < 0.25).astype(np.float32))
    m_c = compute_motif_deviations(ds_c, motif_hits, [f"M{i}" for i in range(6)])
    m_z = compute_motif_deviations(ds_z, motif_hits, [f"M{i}" for i in range(6)])
    assert float(np.max(np.abs(m_z.to_numpy() - m_c.to_numpy()))) == 0.0

    X_bad = X_ez.copy()
    X_bad.data[0] = -1.0
    with pytest.raises(ValueError, match="negative or non-finite"):
        from_tile_matrix(X_bad, chroms, starts, widths)


def test_explicit_stored_zeros_direct_dataset_and_compact_store(tmp_path):
    """Direct ChromatinDataset and CompactChromatinStore with explicit zeros must match clean CSR."""
    from dataclasses import replace
    from intaglio.fragments import _estimate_noise_variance_function
    from intaglio.store import CompactChromatinStore

    rng = np.random.default_rng(202)
    n_c, n_f = 100, 160
    rates = np.full((n_c, n_f), 0.02, dtype=np.float64)
    rates[:50, :50], rates[50:, 50:100], rates[:3, :], rates[:, -5:] = 0.7, 0.7, 0.0, 0.0
    X_clean = sp.csr_matrix(rng.poisson(rates).astype(np.float32))
    X_ez = _inject_explicit_zeros(X_clean, rng, frac=0.25)

    ds_base = from_tile_matrix(X_clean, ["chr1"] * n_f, np.arange(n_f, dtype=np.int64) * 1000, np.full(n_f, 500, dtype=np.int32), min_leaf_count=0)
    st_c = CompactChromatinStore.from_csr(X_clean, store_dir=tmp_path / "st_c")
    st_z = CompactChromatinStore.from_csr(X_ez, store_dir=tmp_path / "st_z")
    assert _estimate_noise_variance_function(X_ez) == _estimate_noise_variance_function(X_clean)
    assert _estimate_noise_variance_function(st_z) == _estimate_noise_variance_function(st_c)

    emb_c = fit_embedding(ds_base, seed=0)
    for x_var in (X_ez, st_z):
        emb_v = fit_embedding(replace(ds_base, X_leaf=x_var), seed=0)
        assert emb_v.n_selected_features == emb_c.n_selected_features
        assert float(np.max(np.abs(emb_v.embedding - emb_c.embedding))) == 0.0
        assert float(np.max(np.abs(emb_v.opk_W - emb_c.opk_W))) == 0.0
        assert float(np.max(np.abs(emb_v.transform(X_ez) - emb_c.transform(X_clean)))) == 0.0

    X_all_zero = sp.csr_matrix((np.zeros(40, dtype=np.float32), (np.arange(40) % n_c, np.arange(40) % n_f)), shape=(n_c, n_f))
    emb_empty = fit_embedding(replace(ds_base, X_leaf=X_all_zero), seed=0)
    assert emb_empty.k_star == 0 and emb_empty.n_selected_features == 0 and emb_empty.embedding.shape == (n_c, 0)


def test_explicit_stored_zeros_linking_exact_parity():
    """link_enhancers_to_genes() must not convert explicit stored zeros into binary open calls."""
    from dataclasses import replace
    import pandas as pd
    from intaglio import link_enhancers_to_genes

    rng = np.random.default_rng(303)
    n_c, n_f = 200, 80
    rates = np.full((n_c, n_f), 0.05, dtype=np.float64)
    rates[:100, :20], rates[100:, 20:40], rates[:, 40:] = 0.8, 0.8, 0.5
    X_clean = sp.csr_matrix(rng.poisson(rates).astype(np.float32))
    X_ez = _inject_explicit_zeros(X_clean, rng, frac=0.4)

    chroms = ["chr1"] * 40 + ["chr2"] * 40
    starts, widths = np.tile(np.arange(40, dtype=np.int64) * 2000, 2), np.full(n_f, 500, dtype=np.int32)
    ds_c = from_tile_matrix(X_clean, chroms, starts, widths, min_leaf_count=0)
    rna = np.zeros((n_c, 2), dtype=np.float32)
    rna[:100, 0], rna[100:, 0], rna[:, 1] = rng.poisson(6.0, 100), rng.poisson(0.2, 100), rng.poisson(1.5, n_c)
    tss_df = pd.DataFrame({"gene_name": ["G0", "G1"], "chrom": ["chr1", "chr1"], "tss": [10000, 100000]})

    df_c = link_enhancers_to_genes(ds_c, tss_df, rna_counts=sp.csr_matrix(rna), rna_gene_names=["G0", "G1"])
    assert len(df_c) > 0 and int((df_c["p_link"] >= 0.5).sum()) >= 1
    for ds_z in (from_tile_matrix(X_ez, chroms, starts, widths, min_leaf_count=0), replace(ds_c, X_leaf=X_ez)):
        df_z = link_enhancers_to_genes(ds_z, tss_df, rna_counts=sp.csr_matrix(rna), rna_gene_names=["G0", "G1"])
        assert len(df_z) == len(df_c)
        assert float(np.max(np.abs(df_z["z_link"].to_numpy() - df_c["z_link"].to_numpy()))) == 0.0
        assert float(np.max(np.abs(df_z["p_link"].to_numpy() - df_c["p_link"].to_numpy()))) == 0.0


def test_from_tile_matrix_does_not_mutate_csr_array_with_stored_zeros():
    """from_tile_matrix() must copy writable and read-only float32 csr_array inputs before eliminating zeros."""
    rng = np.random.default_rng(404)
    X_clean = sp.csr_matrix(rng.poisson(0.3, size=(40, 30)).astype(np.float32))
    X_ez = _inject_explicit_zeros(X_clean, rng, frac=0.35)
    chroms, starts, widths = ["chr1"] * 30, np.arange(30, dtype=np.int64) * 1000, np.full(30, 500, dtype=np.int32)
    for read_only in (False, True):
        X_arr = sp.csr_array((X_ez.data.copy(), X_ez.indices.copy(), X_ez.indptr.copy()), shape=X_ez.shape)
        data0, idx0, ptr0 = X_arr.data.copy(), X_arr.indices.copy(), X_arr.indptr.copy()
        if read_only:
            for buf in (X_arr.data, X_arr.indices, X_arr.indptr):
                buf.flags.writeable = False
        ds = from_tile_matrix(X_arr, chroms, starts, widths, min_leaf_count=0)
        assert np.array_equal(X_arr.data, data0) and np.array_equal(X_arr.indices, idx0) and np.array_equal(X_arr.indptr, ptr0)
        assert not np.shares_memory(ds.X_leaf.data, X_arr.data) and ds.X_leaf.nnz == X_clean.nnz
