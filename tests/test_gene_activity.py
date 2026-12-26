"""Contracts of the pooled gene activity returned after fit_embedding()."""
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import intaglio


def _cells(n=360, types=3, tiles=900, genes=60, seed=5, depth=(150, 1500)):
    """Tile counts of ``types`` cell types: each opens its own block of tiles; genes from G51 on carry no biology."""
    rng = np.random.default_rng(seed)
    lab = np.arange(n) % types
    base = rng.gamma(2.0, 1.0, tiles)
    rate = np.tile(base, (types, 1))
    usable = tiles - tiles // 6
    for t in range(types):
        rate[t, np.arange(t, usable, types)] *= 6.0
    rate[:, usable:] = base[usable:]
    rate /= rate.sum(1, keepdims=True)
    rate[:, usable:] = rate[:, usable:].mean(0)
    X = sp.csr_matrix(rng.poisson(rng.uniform(*depth, n)[:, None] * rate[lab]).astype(np.float32))
    st = np.arange(tiles, dtype=np.int64) * 1000
    step = tiles // genes
    g0 = np.arange(genes) * step * 1000
    tss = pd.DataFrame({
        "chrom": "chr1", "tss": g0, "gene_start": g0, "gene_end": g0 + step * 1000 - 1, "strand": "+",
        "gene_name": [f"G{k}" for k in range(genes)],
    })
    return X, np.full(tiles, "chr1", dtype=object), st, np.full(tiles, 1000, dtype=np.int32), tss, lab


def _fit(X, ch, st, wi, **kw):
    m = intaglio.Intaglio(device="cpu", seed=0)
    m.dataset = intaglio.from_tile_matrix(X, ch, st, wi, min_leaf_count=1, **kw)
    m.fit_embedding()
    return m


@pytest.fixture(scope="module")
def fitted():
    X, ch, st, wi, tss, lab = _cells()
    m = _fit(X, ch, st, wi)
    assert m.embedding_model.k_star > 0
    return m, tss, lab


def _reference(Y, N, knn):
    """The definition written out with dense matrices."""
    n = len(N)
    A = np.zeros((n, n))
    np.add.at(A, (np.repeat(np.arange(n), knn.shape[1]), knn.ravel()), 1.0)
    P = A + A.T + np.eye(n)
    P = np.linalg.matrix_power(P / P.sum(1, keepdims=True), 4)
    U = P / (P @ N)[:, None]
    p = U @ Y
    h = np.diag(U) * N
    f = (1 - h) ** 2 + N * ((U**2) @ N) - h**2
    noise = ((U**2) @ ((Y - N[:, None] * p) ** 2 / f[:, None])).mean(0)
    r = np.maximum(0.0, 1.0 - noise / p.var(0))
    return (p.mean(0) + r * (p - p.mean(0))) * N.mean(), r


def test_values_match_the_written_out_definition(fitted):
    m, tss, _ = fitted
    raw, names = intaglio.compute_gene_activity(m.dataset, tss)
    A, names_a = m.gene_activity(tss)
    want, rel = _reference(raw.toarray().astype(np.float64), np.asarray(m.dataset.X_leaf.sum(1)).ravel(), m.embedding_model.knn_indices)
    assert names_a == names and A.shape == raw.shape and A.dtype == np.float32
    np.testing.assert_allclose(A.toarray(), want, rtol=2e-4)
    np.testing.assert_allclose(A.reliability, rel, atol=2e-3)


def test_genes_without_biology_come_out_flat_and_markers_get_sharper(fitted):
    m, tss, lab = fitted
    raw = intaglio.compute_gene_activity(m.dataset, tss)[0].toarray()
    raw = raw / np.asarray(m.dataset.X_leaf.sum(1)) * float(m.dataset.X_leaf.sum(1).mean())
    A = m.gene_activity(tss)[0].toarray()

    def spread(M):
        return np.array([np.std([M[lab == t, g].mean() for t in range(3)]) / M[:, g].mean() for g in range(M.shape[1])])

    def separation(M):
        return np.median([
            (lambda c: (c.max() - c.min()) / np.mean([M[lab == t, g].std() for t in range(3)]))(np.array([M[lab == t, g].mean() for t in range(3)]))
            for g in range(45)
        ])

    assert spread(A)[51:].max() < 0.2 * spread(raw)[51:].max()
    assert separation(A) > 3.0 * separation(raw)
    np.testing.assert_allclose(A.mean(0), raw.mean(0), rtol=0.05)


def test_no_structure_gives_the_same_value_for_every_cell():
    X, ch, st, wi, tss, _ = _cells(types=1, seed=9)
    m = _fit(X, ch, st, wi)
    assert m.embedding_model.k_star == 0
    A, _ = m.gene_activity(tss)
    D = A.toarray()
    assert np.all(D == D[:1]) and D.min() > 0.0 and np.all(A.reliability == 0.0)
    raw = intaglio.compute_gene_activity(m.dataset, tss)[0]
    np.testing.assert_allclose(D.sum(0), np.asarray(raw.sum(0)).ravel(), rtol=1e-5)


def test_indexes_and_converts_like_an_array(fitted):
    m, tss, lab = fitted
    A, _ = m.gene_activity(tss)
    D = A.toarray()
    n, g = A.shape
    mask = lab == 1
    for view, want in [
        (A[:, 3], D[:, [3]]), (A[-1], D[[-1]]), (A[mask], D[mask]), (A[10:40:3, [5, 2]], D[10:40:3][:, [5, 2]]),
        (A[mask][:, np.arange(g) % 2 == 0], D[mask][:, ::2]), (A[:, 4:9][[7, 3]][:, -1], D[[7, 3]][:, [8]]), (A[:, []], D[:, :0]),
    ]:
        assert view.shape == want.shape and np.array_equal(view.toarray(), want) and np.array_equal(np.asarray(view), want)
    assert A[7, 9] == D[7, 9] and len(A) == n and A.ndim == 2
    assert np.array_equal(A.tocsr().toarray(), D) and np.array_equal(A.tocsc().toarray(), D)
    np.testing.assert_allclose(np.log1p(A), np.log1p(D))
    np.testing.assert_allclose(A.sum(0).ravel(), D.sum(0, dtype=np.float64), rtol=1e-9)
    np.testing.assert_allclose(A.mean(1).ravel(), D.mean(1, dtype=np.float64), rtol=1e-5)
    np.testing.assert_allclose([A.sum(), A.mean()], [D.sum(dtype=np.float64), D.mean(dtype=np.float64)], rtol=1e-9)
    np.testing.assert_allclose(np.sum(A, axis=0), D.sum(0, dtype=np.float64)[None], rtol=1e-9)
    np.testing.assert_allclose(np.mean(A, axis=1).ravel(), D.mean(1, dtype=np.float64), rtol=1e-5)
    np.testing.assert_allclose([np.sum(A), np.mean(A), np.max(A), np.min(A)], [D.sum(dtype=np.float64), D.mean(dtype=np.float64), D.max(), D.min()], rtol=1e-9)
    np.testing.assert_allclose(np.std(A, axis=0), np.std(D, axis=0), rtol=1e-5)
    onehot = np.eye(3)[lab]
    for q in (onehot, sp.csr_matrix(onehot)):
        np.testing.assert_allclose(q.T @ A, onehot.T @ D, rtol=1e-5)
    np.testing.assert_allclose(A @ np.ones(g), D.sum(1), rtol=1e-5)
    out = np.zeros((n, g), dtype=np.float32)
    assert A.toarray(out=out) is out and np.array_equal(out, D)
    for bad in ((np.array([0, 1]), np.array([0, 1])), (np.ones(n, bool), [0])):
        with pytest.raises(IndexError):
            A[bad]
    with pytest.raises(IndexError):
        A[n]


def test_named_genes_come_in_the_order_asked(fitted):
    m, tss, _ = fitted
    full, names = m.gene_activity(tss)
    want = ["G17", "G3", "G40"]
    A, got = m.gene_activity(tss, genes=want)
    assert got == want
    assert np.array_equal(A.toarray(), full[:, [names.index(g) for g in want]].toarray())
    raw, got = intaglio.compute_gene_activity(m.dataset, tss, genes=want)
    assert got == want and sp.issparse(raw)
    with pytest.raises(ValueError, match="NOPE"):
        m.gene_activity(tss, genes=["G3", "NOPE"])


def test_order_of_cells_and_tiles_work_units_and_threads_do_not_matter(fitted, monkeypatch):
    m, tss, _ = fitted
    D = m.gene_activity(tss)[0].toarray()
    monkeypatch.setattr("intaglio.gene_activity._CELL_TILE", 37)
    monkeypatch.setattr("intaglio.gene_activity._WALK_TILE", 11)
    monkeypatch.setattr("intaglio.gene_activity._GENE_TILE", 7)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    np.testing.assert_allclose(m.gene_activity(tss)[0].toarray(), D, rtol=1e-5)
    monkeypatch.undo()
    X, ch, st, wi, _, _ = _cells()
    rng = np.random.default_rng(1)
    pc, pt = rng.permutation(X.shape[0]), rng.permutation(X.shape[1])
    q = _fit(X[pc][:, pt], ch[pt], st[pt], wi[pt])
    np.testing.assert_allclose(q.gene_activity(tss)[0].toarray(), D[pc], rtol=1e-3)


def test_neighbours_do_not_depend_on_fit_options(fitted):
    m, tss, _ = fitted
    D = m.gene_activity(tss)[0].toarray()
    for kw in (dict(n_neighbors=30), dict(n_neighbors=5), dict(compute_knn=False)):
        emb = intaglio.fit_embedding(m.dataset, seed=0, **kw)
        np.testing.assert_allclose(intaglio.compute_gene_activity(m.dataset, tss, embedding=emb)[0].toarray(), D, rtol=1e-4)


def test_a_saved_model_gives_the_same_values(fitted, tmp_path):
    m, tss, _ = fitted
    D = m.gene_activity(tss)[0].toarray()
    for kw in ({}, dict(compute_knn=False)):
        emb = intaglio.fit_embedding(m.dataset, seed=0, **kw)
        emb.save(tmp_path / "model")
        back = intaglio.IntaglioEmbedding.load(tmp_path / "model")
        np.testing.assert_allclose(intaglio.compute_gene_activity(m.dataset, tss, embedding=back)[0].toarray(), D, rtol=1e-5)


@pytest.mark.parametrize("n", [1, 2, 3, 9, 16, 17])
def test_few_cells(n):
    X, ch, st, wi, tss, _ = _cells(n=n, types=min(n, 3))
    m = _fit(X, ch, st, wi)
    A, names = m.gene_activity(tss)
    D = A.toarray()
    assert D.shape == (n, len(names)) and np.isfinite(D).all() and (D >= 0.0).all() and D.sum() > 0.0
    raw, _ = intaglio.compute_gene_activity(m.dataset, tss)
    assert (D[:, np.asarray(raw.sum(0)).ravel() == 0] == 0.0).all()


def test_cells_without_counts_get_the_average_and_link_nothing():
    X, ch, st, wi, tss, lab = _cells()
    m = _fit(X, ch, st, wi)
    empty = np.array([4, 100, 101, 250])
    Xe = X.tolil()
    Xe[empty] = 0
    e = _fit(sp.csr_matrix(Xe), ch, st, wi)
    A = e.gene_activity(tss)[0].toarray()
    rest = np.setdiff1d(np.arange(len(lab)), empty)
    assert np.isfinite(A).all()
    np.testing.assert_allclose(A[empty], np.tile(A[rest].mean(0), (4, 1)), rtol=1e-4)
    only = _fit(sp.csr_matrix(Xe)[rest], ch, st, wi)
    B = only.gene_activity(tss)[0].toarray()
    assert np.median(np.abs(A[rest] / B - 1.0)) < 0.02


def test_disk_backed_counts_and_raw_sums(fitted, tmp_path):
    m, tss, _ = fitted
    X, ch, st, wi, _, _ = _cells()
    d = _fit(X, ch, st, wi, store_dir=tmp_path / "store")
    np.testing.assert_allclose(d.gene_activity(tss)[0].toarray(), m.gene_activity(tss)[0].toarray(), rtol=1e-5)
    raw, _ = intaglio.compute_gene_activity(m.dataset, tss)
    assert sp.isspmatrix_csr(raw)
    fresh = intaglio.Intaglio(device="cpu", seed=0)
    fresh.dataset = m.dataset
    before, _ = fresh.gene_activity(tss)
    assert sp.isspmatrix_csr(before) and (before != raw).nnz == 0
    small = intaglio.from_tile_matrix(X[:50], ch, st, wi, min_leaf_count=1)
    with pytest.raises(ValueError, match="cells"):
        intaglio.compute_gene_activity(small, tss, embedding=m.embedding_model)


def test_zero_cells_and_unseen_nonzero_direct_construction():
    """Zero-cell matrix and direct GeneActivityMatrix construction with depth=0 / count>0 cells stay safe & exact."""
    from intaglio.gene_activity import GeneActivityMatrix

    empty = GeneActivityMatrix(sp.csr_matrix((0, 4), dtype=np.float32), np.zeros(0, dtype=np.float64), np.zeros((0, 0), dtype=np.int32))
    assert empty.shape == (0, 4)
    assert empty.toarray().shape == (0, 4)
    assert empty.reliability.shape == (4,) and np.all(empty.reliability == 0.0)

    rng = np.random.default_rng(7)
    n, g = 40, 5
    Y = rng.poisson(2.0, size=(n, g)).astype(np.float32)
    N = rng.uniform(50.0, 200.0, size=n)
    knn = np.stack([(np.arange(n) + k) % n for k in range(1, 6)], axis=1).astype(np.int32)
    N_z = N.copy()
    N_z[0] = 0.0
    Y_z = Y.copy()
    Y_z[0, :] = 0.0
    Y_bad = Y.copy()
    Y_bad[0, :] = 999.0  # spurious count on a zero-depth cell must not leak into mean or other cells
    A_clean = GeneActivityMatrix(sp.csr_matrix(Y_z), N_z, knn).toarray()
    A_bad = GeneActivityMatrix(sp.csr_matrix(Y_bad), N_z, knn).toarray()
    np.testing.assert_allclose(A_bad, A_clean, rtol=1e-6, atol=1e-6)


def test_many_empty_cells_on_highd_sphere_do_not_steal_neighbors_or_inflate_nulls():
    """Appending >=20 empty (depth=0) cells placed at Z=0 on a high-D unit sphere must not steal
    15-NN slots from active cells, must leave active-cell pooled scores unchanged, and must not
    inflate pure-Poisson null-gene reliability (fails on R1 0e4d5641)."""
    from types import SimpleNamespace
    from intaglio.embedding import _find_euclidean_candidates
    from intaglio.gene_activity import GeneActivityMatrix, fitted_neighbors

    rng = np.random.default_rng(2026)
    n_active, n_empty, d = 500, 25, 30
    centers = rng.standard_normal((20, d))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    Z_act = centers[np.arange(n_active) % 20] + 0.55 * rng.standard_normal((n_active, d))
    Z_act /= np.linalg.norm(Z_act, axis=1, keepdims=True)
    Z_all = np.vstack([Z_act, np.zeros((n_empty, d), dtype=np.float64)])

    # Simulate fit_embedding().knn_indices computed over all cells (where Z=0 empty cells steal low-cosine slots!)
    knn_all_raw = _find_euclidean_candidates(Z_all, 15)
    emb_all = SimpleNamespace(embedding=Z_all, knn_indices=knn_all_raw)
    emb_act = SimpleNamespace(embedding=Z_act, knn_indices=_find_euclidean_candidates(Z_act, 15))

    N_act = rng.uniform(200.0, 1200.0, size=n_active)
    N_all = np.concatenate([N_act, np.zeros(n_empty, dtype=np.float64)])
    rates = rng.uniform(0.002, 0.02, size=40)
    Y_act = sp.csr_matrix(rng.poisson(N_act[:, None] * rates[None, :]).astype(np.float32))
    Y_all = sp.vstack([Y_act, sp.csr_matrix((n_empty, 40), dtype=np.float32)], format="csr")

    seen_all = N_all > 0.0
    knn_fixed = fitted_neighbors(emb_all, seen=seen_all)
    # Zero empty cells may appear in any active cell's neighbour list
    assert np.all(seen_all[knn_fixed[:n_active]]), "Empty cells at Z=0 stole active-cell neighbour slots!"

    A_act = GeneActivityMatrix(Y_act, N_act, fitted_neighbors(emb_act, seen=N_act > 0.0))
    A_all = GeneActivityMatrix(Y_all, N_all, knn_fixed)
    np.testing.assert_allclose(A_all[:n_active].toarray(), A_act.toarray(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(A_all.reliability, A_act.reliability, atol=1e-6)
    assert float(np.median(A_all.reliability)) < 0.05


def test_kstar_zero_ignores_unseen_nonzero_counts_and_duplicate_genes_keep_first_order(fitted):
    """In the k_star==0 (P is None) path, spurious counts on depth=0 cells must not leak into rate;
    duplicate names in compute_gene_activity(..., genes=...) preserve first-seen order."""
    from intaglio.gene_activity import GeneActivityMatrix

    rng = np.random.default_rng(19)
    n, g = 40, 5
    Y = rng.poisson(2.0, size=(n, g)).astype(np.float32)
    N = rng.uniform(50.0, 200.0, size=n)
    N[0] = 0.0
    Y_clean = Y.copy(); Y_clean[0, :] = 0.0
    Y_bad = Y.copy(); Y_bad[0, :] = 999.0
    knn0 = np.zeros((n, 0), dtype=np.int32)
    A_clean = GeneActivityMatrix(sp.csr_matrix(Y_clean), N, knn0).toarray()
    A_bad = GeneActivityMatrix(sp.csr_matrix(Y_bad), N, knn0).toarray()
    np.testing.assert_allclose(A_bad, A_clean, rtol=1e-6, atol=1e-6)

    m, tss, _ = fitted
    _, got = m.gene_activity(tss, genes=["G17", "G3", "G17"])
    assert got == ["G17", "G3"]
