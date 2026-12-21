"""Regression tests for backed AnnData (.h5ad) and dense matrix ingestion."""
from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import intaglio


def _make_adata(fmt: str) -> ad.AnnData:
    rng = np.random.default_rng(7)
    dense = rng.poisson(0.6, size=(40, 24)).astype(np.float32)
    dense[:10, :6] += 2.0
    if fmt == "csr":
        X = sp.csr_matrix(dense)
    elif fmt == "csc":
        X = sp.csc_matrix(dense)
    elif fmt == "dense":
        X = dense
    else:
        raise ValueError(fmt)
    var = pd.DataFrame(
        {"chrom": ["chr1"] * 24, "start": np.arange(0, 24 * 500, 500), "end": np.arange(500, 25 * 500, 500)},
        index=[f"chr1:{i * 500}-{(i + 1) * 500}" for i in range(24)],
    )
    obs = pd.DataFrame(index=[f"cell_{i}" for i in range(40)])
    return ad.AnnData(X=X, obs=obs, var=var)


@pytest.mark.parametrize("fmt", ["csr", "csc", "dense"])
def test_from_anndata_supports_backed_h5ad(tmp_path, fmt: str):
    adata_mem = _make_adata(fmt)
    path = tmp_path / f"atac_{fmt}.h5ad"
    adata_mem.write_h5ad(path)

    ds_mem = intaglio.from_anndata(adata_mem, min_leaf_count=1)
    backed = ad.read_h5ad(path, backed="r")
    try:
        ds_backed = intaglio.from_anndata(backed, min_leaf_count=1)
        assert ds_backed.X_leaf.shape == ds_mem.X_leaf.shape
        np.testing.assert_allclose(ds_backed.X_leaf.toarray(), ds_mem.X_leaf.toarray(), atol=0.0)

        # Sliced backed AnnData view
        ds_view = intaglio.from_anndata(backed[:20, :], min_leaf_count=1)
        ds_mem_view = intaglio.from_anndata(adata_mem[:20, :].copy(), min_leaf_count=1)
        np.testing.assert_allclose(ds_view.X_leaf.toarray(), ds_mem_view.X_leaf.toarray(), atol=0.0)
    finally:
        backed.file.close()


def test_from_tile_matrix_accepts_dense_ndarray():
    adata = _make_adata("dense")
    widths = (adata.var["end"] - adata.var["start"]).to_numpy(dtype=np.int32)
    ds_dense = intaglio.from_tile_matrix(
        adata.X,
        chroms_per_feature=adata.var["chrom"].tolist(),
        starts_per_feature=adata.var["start"].to_numpy(dtype=np.int64),
        widths_per_feature=widths,
        min_leaf_count=1,
    )
    ds_sparse = intaglio.from_tile_matrix(
        sp.csr_matrix(adata.X),
        chroms_per_feature=adata.var["chrom"].tolist(),
        starts_per_feature=adata.var["start"].to_numpy(dtype=np.int64),
        widths_per_feature=widths,
        min_leaf_count=1,
    )
    np.testing.assert_allclose(ds_dense.X_leaf.toarray(), ds_sparse.X_leaf.toarray(), atol=0.0)


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_embedding_transform_supports_backed_sparse(tmp_path, fmt: str):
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
