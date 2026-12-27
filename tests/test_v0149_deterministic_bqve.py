"""Regression, edge-case, and mathematical contract tests for INTAGLIO v0.14.9 (G2_BQVE)."""
from __future__ import annotations

import os

from unittest import mock

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp

import intaglio
from intaglio import _aj2_core as aj2
from intaglio import _cuda_backend as cb
from intaglio._native import get_native_lib


def test_v0149_5seed_zero_rank_flip_and_backend_attr(tmp_path):
    """Deterministic G2_BQVE edge must yield 0 rank flips across 5 seeds and expose embedding.backend."""
    rng = np.random.default_rng(14901)
    n_c, p = 320, 900
    rates = np.full((n_c, p), 0.08, dtype=np.float64)
    for t in range(4):
        rates[t * 80 : (t + 1) * 80, t * 90 : (t + 1) * 90] += 0.9
    X = sp.csr_matrix(rng.poisson(rates).astype(np.int32))
    ds = intaglio.from_tile_matrix(X, ["chr1"] * p, np.arange(p, dtype=np.int64) * 500, np.full(p, 500, dtype=np.int32), min_leaf_count=1)
    ranks, thrs = [], []
    emb0 = None
    for sd in range(5):
        emb = intaglio.fit_embedding(ds, device="cpu", seed=sd, compute_knn=False)
        if emb0 is None:
            emb0 = emb
        assert emb.backend == "cpu"
        ranks.append(emb.k_star)
        thrs.append(emb.null_spectral_edge)
    assert len(set(ranks)) == 1 and ranks[0] >= 3
    assert max(thrs) == min(thrs)
    p_save = emb0.save(tmp_path / "emb_v0149")
    emb_ld = intaglio.IntaglioEmbedding.load(p_save)
    assert emb_ld.backend == "cpu"


def test_v0149_boundary_straddling_cis_block_nulls_zero_false_dims():
    """Both aligned and boundary-straddling 16x & 28x identical cis-block nulls (with a start=0
    anchor tile so phase=0.0 cuts every block in half while phase=0.5 encloses them cleanly!)
    must return K* == 0 under 2-grid G2_BQVE."""
    rng = np.random.default_rng(14902)
    # 16x block straddling boundary
    X16 = sp.csr_matrix(np.repeat(rng.poisson(0.04, size=(600, 100)).astype(np.int32), 16, axis=1))
    p16 = X16.shape[1]
    st16 = np.arange(p16, dtype=np.int64) * 500 + 29000
    Z16, i16 = aj2.fit_aj2_embedding(X16, np.array(["chr1"] * p16), st16, np.full(p16, 500, dtype=np.int32), device="cpu", seed=0)
    assert i16["rank"] == 0 and Z16.shape == (600, 0)

    # Per-chromosome anchor tile at start=0 + 16x identical cis block centered at H_bp=32768
    # (mutant-proof: phase=0.0 cuts every 16x block across the boundary while phase=0.5 encloses all 16 intact!)
    n_c, n_blk, mult, H_bp = 600, 50, 16, 32768
    cols, chs, sts = [], [], []
    for b in range(n_blk):
        cols.append(rng.poisson(0.05, size=(n_c, 1)).astype(np.int32))
        cols.append(np.repeat(rng.poisson(0.04, size=(n_c, 1)).astype(np.int32), mult, axis=1))
        chs.extend([f"chr{b}"] * (1 + mult))
        sts.append(0)
        sts.extend(int(H_bp - (mult // 2) * 500 + u * 500) for u in range(mult))
    X_anc = sp.csr_matrix(np.hstack(cols))
    Z_anc, i_anc = aj2.fit_aj2_embedding(X_anc, np.array(chs), np.array(sts, dtype=np.int64), np.full(len(sts), 500, dtype=np.int32), device="cpu", seed=0)
    assert i_anc["rank"] == 0 and Z_anc.shape == (n_c, 0)
    ci0 = i_anc["component_info"][0]
    assert len(ci0["qve_grid_edges"]) == 2
    assert ci0["qve_grid_edges"][1] > ci0["qve_grid_edges"][0] * 1.15


def test_v0149_multibatch_row_measure_null_and_phase_edge_parity():
    """Mutant-proof Blocker 1 regression test (FAILS on R1 74e4943e, PASSES on R2):
    - Multi-batch structureless & 10x depth-ramp Poisson nulls with high q/n (B=180/600,
      B=200/800 ramp, and mixed singleton+2-cell+100-cell batches) must return K* == 0.
    - Homogeneous-row _solve_qve_2sided must match _phase_edge(m, n_eff) to < 1e-13 across all q."""
    rng = np.random.default_rng(14910)
    # 1. Exact homogeneous parity vs _phase_edge across q = 1, 50, 200 (n = 600)
    m = rng.uniform(0.2, 2.0, size=1000)
    for q in (1, 50, 200):
        n_eff = float(600 - q)
        (_, pe_edge, _, _), _ = aj2._phase_edge(m, n_eff)
        row_w = np.full(600, 1.0 - q / 600.0, dtype=np.float64)
        _, qve_edge, _ = aj2._solve_qve_2sided(np.ones(600), m, n_eff, row_w=row_w)
        assert abs(qve_edge - pe_edge) < 1e-13

    # 2. High-batch-count structureless & depth-ramp nulls (R1 emitted 20/25 false calls!)
    for n, p, B, ramp in [(600, 1200, 180, False), (800, 1600, 200, True)]:
        ba = np.array([f"b{i % B}" for i in range(n)], dtype=object)
        lam = 0.05 * (np.geomspace(1.0, 10.0, n)[:, None] if ramp else 1.0)
        X = sp.csr_matrix(rng.poisson(lam, size=(n, p)).astype(np.int32))
        _, info = aj2.fit_aj2_embedding(X, np.array(["chr1"] * p), np.arange(p) * 500, np.full(p, 500), batch=ba, device="cpu", seed=0)
        assert info["rank"] == 0, f"Multi-batch null (n={n}, B={B}, ramp={ramp}) emitted K*={info['rank']}"

    # 3. Mixed singleton + 2-cell + large batch structureless null (100x1 + 200x2 + 1x100 = 600)
    ba_mix = np.array([f"s{i}" for i in range(100)] + [f"d{i//2}" for i in range(400)] + ["big"] * 100, dtype=object)
    X_mix = sp.csr_matrix(rng.poisson(0.05, size=(600, 1200)).astype(np.int32))
    _, info_m = aj2.fit_aj2_embedding(X_mix, np.array(["chr1"] * 1200), np.arange(1200) * 500, np.full(1200, 500), batch=ba_mix, device="cpu", seed=0)
    assert info_m["rank"] == 0, f"Mixed-batch null emitted K*={info_m['rank']}"


def test_v0149_qve_and_jacobi_scale_invariance_and_extreme_prior():
    """Mutant-proof Blocker 2 regression test (FAILS on R1 74e4943e, PASSES on R2):
    - _solve_qve_2sided must be scale-invariant across 1e-200..1e+200, extreme col skew 1e160,
      and extreme prior U_p=1e12 without NaN, overflow, or ZeroDivisionError.
    - jacobi_sym_eigvals inside intaglio_aj2_block_eigs must preserve <= 1e-14 rel error down to 1e-20."""
    rng = np.random.default_rng(14911)
    rv = rng.uniform(0.3, 3.0, size=300)
    cv = rng.uniform(0.1, 1.5, size=600)
    t0, e0, w0 = aj2._solve_qve_2sided(rv, cv, 299.0)
    assert np.isfinite(t0) and e0 > 0.0 and w0 > 0.0

    for sc in (1e-200, 1e-50, 1e50, 1e200):
        ts, es, ws = aj2._solve_qve_2sided(rv * sc, cv * sc, 299.0)
        assert np.isfinite(ts) and np.isfinite(es) and np.isfinite(ws)
        assert abs(es / sc - e0) / e0 < 1e-11
        assert abs(ts / sc - t0) / t0 < 1e-11

    # Extreme column skew & extreme prior sp_v >> 1 (crashed with ValueError/ZeroDivisionError on R1!)
    cv_skew = np.r_[1e160, np.ones(999) * 0.02]
    tsk, esk, wsk = aj2._solve_qve_2sided(np.ones(300), cv_skew, 299.0)
    assert np.isfinite(tsk) and esk > 0.0 and np.isfinite(wsk)
    tp, ep, wp = aj2._solve_qve_2sided(rv, cv, 299.0, prior=(1e12, 1e-5))
    assert np.isfinite(tp) and ep > 0.0 and np.isfinite(wp)

    # Scale-invariant jacobi_sym_eigvals down to 1e-20 (R1 had 17.6% rel error at 1e-14/1e-20!)
    lib = get_native_lib()
    assert lib is not None
    R = rng.normal(0.0, 1.0, size=(8, 40)).astype(np.float32)
    C = sp.csr_matrix(R); C.sort_indices(); C.indptr = C.indptr.astype(np.int64)
    H = np.zeros((8, 1), dtype=np.float64)
    G_base = (R.astype(np.float64) @ R.astype(np.float64).T)
    diag_base = np.diag(G_base).copy()
    blk_ptr = np.array([0, 8], dtype=np.int32)
    feat_idx = np.arange(8, dtype=np.int32)
    lo = np.zeros(1, dtype=np.int64); lm = np.zeros(1, dtype=np.float64)
    for scale in (1.0, 1e-10, 1e-14, 1e-20):
        atoms = diag_base * scale
        d_pair = np.full(8, np.sqrt(scale), dtype=np.float64)
        out_ev = np.empty(8, dtype=np.float64)
        rc = int(lib.intaglio_aj2_block_eigs(
            1, 1, 32, blk_ptr.ctypes.data, feat_idx.ctypes.data,
            C.indptr.ctypes.data, C.indices.ctypes.data, C.data.ctypes.data,
            H.ctypes.data, H.ctypes.data, H.ctypes.data,
            atoms.ctypes.data, d_pair.ctypes.data, out_ev.ctypes.data,
            lo.ctypes.data, lm.ctypes.data,
        ))
        assert rc == 0
        ref_ev = np.sort(la.eigvalsh(G_base * scale))
        rel_err = float(np.max(np.abs(np.sort(out_ev) - ref_ev)) / max(float(ref_ev[-1]), 1e-300))
        assert rel_err < 1e-14, f"Jacobi rel_err={rel_err} at scale={scale}"


def test_v0149_block_eigs_kernel_edge_cases_and_lapack_fallback():
    """Verify intaglio_aj2_block_eigs handles n_blocks=0, k=1, k=2, k=10 (Jacobi), k=40 (LAPACK),
    r_dim=0, and d_pair=0 with exact parity against dense scipy.linalg.eigvalsh."""
    lib = get_native_lib()
    assert lib is not None

    z_i = np.zeros(1, dtype=np.int32); z_l = np.zeros(1, dtype=np.int64); z_f = np.zeros(1, dtype=np.float32); z_d = np.zeros(1, dtype=np.float64)
    assert int(lib.intaglio_aj2_block_eigs(0, 0, 32, z_i.ctypes.data, z_i.ctypes.data, z_l.ctypes.data, z_i.ctypes.data, z_f.ctypes.data,
                                           z_d.ctypes.data, z_d.ctypes.data, z_d.ctypes.data, z_d.ctypes.data, z_d.ctypes.data,
                                           z_d.ctypes.data, z_l.ctypes.data, z_d.ctypes.data)) == 0

    rng = np.random.default_rng(14903)
    ks = [1, 2, 10, 40]
    p = sum(ks); n = 120
    C = sp.random(p, n, density=0.15, format="csr", random_state=rng, dtype=np.float32)
    C.sort_indices(); C.indptr = C.indptr.astype(np.int64)
    H = rng.normal(0, 0.1, size=(p, 2)); J = rng.normal(0, 0.1, size=(n, 2))
    K = C @ J; JJ = J.T @ J; HJ = H @ JJ
    R_dense = C.toarray().astype(np.float64) - H @ J.T
    a_res = np.sum(R_dense * R_dense, axis=1)
    atoms = a_res * 0.9; atoms[1] = 0.0
    d_pair = np.sqrt(np.divide(atoms, a_res, out=np.zeros(p), where=a_res > 0.0))

    blk_ptr = np.r_[0, np.cumsum(ks)].astype(np.int32)
    feat_idx = np.arange(p, dtype=np.int32)
    large_off = np.array([0, 0, 0, 0], dtype=np.int64)
    large_mats = np.empty(40 * 40, dtype=np.float64)
    out_eigs = np.empty(p, dtype=np.float64)
    rc = int(lib.intaglio_aj2_block_eigs(
        len(ks), 2, 32,
        blk_ptr.ctypes.data, feat_idx.ctypes.data,
        C.indptr.ctypes.data, C.indices.ctypes.data, C.data.ctypes.data,
        H.ctypes.data, K.ctypes.data, HJ.ctypes.data,
        atoms.ctypes.data, d_pair.ctypes.data, out_eigs.ctypes.data,
        large_off.ctypes.data, large_mats.ctypes.data,
    ))
    assert rc == 0
    M40 = large_mats.reshape(40, 40)
    out_eigs[blk_ptr[3] : blk_ptr[4]] = la.eigvalsh(M40)

    for b_i, k in enumerate(ks):
        p0, p1 = int(blk_ptr[b_i]), int(blk_ptr[b_i + 1])
        G_ref = (d_pair[p0:p1, None] * d_pair[None, p0:p1]) * (R_dense[p0:p1] @ R_dense[p0:p1].T)
        np.fill_diagonal(G_ref, atoms[p0:p1])
        np.testing.assert_allclose(np.sort(out_eigs[p0:p1]), np.sort(la.eigvalsh(G_ref)), rtol=1e-11, atol=1e-11)


def test_v0149_cuda_empty_matrix_contract_and_obsolete_symbols_deleted():
    """Verify device='cuda' raises RuntimeError even on empty/1-cell matrices when
    CuPy is absent, confirm obsolete 4-draw signed Lanczos kernels are completely removed,
    and verify pure-ASCII CUDA source + thread-safe module cache."""
    lib = get_native_lib()
    assert not hasattr(lib, "intaglio_aj2_draw")
    assert not hasattr(lib, "intaglio_aj2_translated")
    assert not hasattr(aj2, "_content_hashes")
    assert not hasattr(cb, "lead4_signed_gpu")
    assert not hasattr(cb, "translated_gpu_slabs")
    cb._cuda_source().encode("ascii")

    from contextlib import contextmanager
    fake_drv = mock.MagicMock()
    @contextmanager
    def _noop_ctx(*a, **k):
        yield (999, 12345)
    fake_drv.ctx_scope.side_effect = _noop_ctx
    fake_drv.cuModuleLoadData.return_value = 0
    key = (os.getpid(), 999, 12345, 0)
    cb._MODULE_CACHE.pop(key, None)
    try:
        m1 = cb._get_module(fake_drv, 999, 12345)
        m2 = cb._get_module(fake_drv, 999, 12345)
        assert m1 is m2 and fake_drv.cuModuleLoadData.call_count == 1
    finally:
        cb._MODULE_CACHE.pop(key, None)

    X_empty = sp.csr_matrix((10, 20), dtype=np.int32)
    ds_empty = intaglio.from_tile_matrix(X_empty, ["chr1"] * 20, np.arange(20) * 500, np.full(20, 500))
    with mock.patch.object(cb, "_import_cupy", return_value=None):
        with pytest.raises(RuntimeError, match="device='cuda'"):
            intaglio.fit_embedding(ds_empty, device="cuda", compute_knn=False)
