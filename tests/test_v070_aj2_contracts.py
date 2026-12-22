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
