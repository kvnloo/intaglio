"""Regression tests for backed AnnData (.h5ad) and dense matrix ingestion."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import intaglio
from intaglio.fragments import _coerce_to_csr


def _make_dense_counts() -> np.ndarray:
    rng = np.random.default_rng(7)
    dense = rng.poisson(0.6, size=(40, 24)).astype(np.float32)
    dense[:10, :6] += 2.0
    return dense


def _make_adata(fmt: str):
    ad = pytest.importorskip("anndata")
    dense = _make_dense_counts()
    X = {"csr": sp.csr_matrix(dense), "csc": sp.csc_matrix(dense), "dense": dense}[fmt]
    var = pd.DataFrame(
        {"chrom": ["chr1"] * 24, "start": np.arange(0, 24 * 500, 500), "end": np.arange(500, 25 * 500, 500)},
        index=[f"chr1:{i * 500}-{(i + 1) * 500}" for i in range(24)],
    )
    obs = pd.DataFrame(index=[f"cell_{i}" for i in range(40)])
    return ad.AnnData(X=X, obs=obs, var=var)


@pytest.mark.parametrize("fmt", ["csr", "csc", "dense"])
def test_from_anndata_supports_backed_h5ad(tmp_path, fmt: str):
    ad = pytest.importorskip("anndata")
    adata_mem = _make_adata(fmt)
    path = tmp_path / f"atac_{fmt}.h5ad"
    adata_mem.write_h5ad(path)

    ds_mem = intaglio.from_anndata(adata_mem, min_leaf_count=1)
    backed = ad.read_h5ad(path, backed="r")
    try:
        ds_backed = intaglio.from_anndata(backed, min_leaf_count=1)
        assert ds_backed.X_leaf.shape == ds_mem.X_leaf.shape
        np.testing.assert_allclose(ds_backed.X_leaf.toarray(), ds_mem.X_leaf.toarray(), atol=0.0)

        ds_view = intaglio.from_anndata(backed[:20, :], min_leaf_count=1)
        ds_mem_view = intaglio.from_anndata(adata_mem[:20, :].copy(), min_leaf_count=1)
        np.testing.assert_allclose(ds_view.X_leaf.toarray(), ds_mem_view.X_leaf.toarray(), atol=0.0)
        if fmt == "dense":
            chunked = _coerce_to_csr(backed.X, chunk_rows=16)
            np.testing.assert_allclose(chunked.toarray(), adata_mem.X, atol=0.0)
    finally:
        backed.file.close()


def test_from_anndata_backed_rejects_log1p_floats(tmp_path):
    ad = pytest.importorskip("anndata")
    adata = _make_adata("csr")
    adata.X = sp.csr_matrix(np.log1p(adata.X.toarray()).astype(np.float32))
    path = tmp_path / "log1p.h5ad"
    adata.write_h5ad(path)

    backed = ad.read_h5ad(path, backed="r")
    try:
        with pytest.raises(ValueError, match="non-integer"):
            intaglio.from_anndata(backed, min_leaf_count=1)
    finally:
        backed.file.close()


def test_from_tile_matrix_accepts_dense_ndarray_and_copy_control():
    dense = _make_dense_counts()
    X_csr = sp.csr_matrix(dense)
    assert _coerce_to_csr(X_csr, copy=False) is X_csr
    assert _coerce_to_csr(X_csr, copy=True) is not X_csr

    chroms = ["chr1"] * 24
    starts = np.arange(0, 24 * 500, 500, dtype=np.int64)
    widths = np.full(24, 500, dtype=np.int32)
    ds_dense = intaglio.from_tile_matrix(dense, chroms, starts, widths, min_leaf_count=1)
    ds_sparse = intaglio.from_tile_matrix(X_csr, chroms, starts, widths, min_leaf_count=1)
    np.testing.assert_allclose(ds_dense.X_leaf.toarray(), ds_sparse.X_leaf.toarray(), atol=0.0)


@pytest.mark.parametrize("fmt", ["csr", "csc", "dense"])
def test_embedding_transform_supports_backed_h5ad(tmp_path, fmt: str):
    ad = pytest.importorskip("anndata")
    adata_mem = _make_adata(fmt)
    path = tmp_path / f"transform_{fmt}.h5ad"
    adata_mem.write_h5ad(path)

    ds = intaglio.from_anndata(adata_mem, min_leaf_count=1)
    emb = intaglio.fit_embedding(ds, max_rank=4)
    z_mem = emb.transform(sp.csr_matrix(adata_mem.X))

    backed = ad.read_h5ad(path, backed="r")
    try:
        z_backed = emb.transform(backed.X)
        np.testing.assert_allclose(z_backed, z_mem, rtol=1e-5, atol=1e-5)
    finally:
        backed.file.close()
