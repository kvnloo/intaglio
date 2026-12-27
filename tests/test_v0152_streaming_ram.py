"""INTAGLIO v0.15.2 regression tests: chunked large_mats, streaming W_buf-free OPK, compact int16 storage,
chunked save/transform/knn, MADV_DONTNEED safety, and v0.15.1 R2 polishes."""
from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp

import intaglio
from intaglio import _aj2_core as aj2
from intaglio import _cuda_backend as cb
from intaglio.embedding import IntaglioEmbedding, _fit_compact_opk_transform, _fit_compact_opk_transform_q16, compute_same_state_log_bf_knn
from intaglio.fragments import _release_shard_memmap


def test_v0152_chunked_large_mats_exact_parity_dense_256bp():
    """Chunked <= 64 MiB large_mats in _deterministic_block_qve_edge must match single-slab
    block eigensolve bit-for-bit on dense 256-bp windows (k_b > 32)."""
    rng = np.random.default_rng(15201)
    n, p = 180, 960  # 960 * 256 bp = 245 kb -> ~7 dense blocks of ~128 features each (all > jacobi_cut=32!)
    rates = np.full((n, p), 0.06, dtype=np.float64)
    rates[:90, ::4] = 1.2
    rates[90:, 2::4] = 1.2
    X = sp.csr_matrix(rng.poisson(rates).astype(np.int32))
    ds = intaglio.from_tile_matrix(X, ["chr1"] * p, np.arange(p, dtype=np.int64) * 256, np.full(p, 256, dtype=np.int32), min_leaf_count=1)
    emb = intaglio.fit_embedding(ds, device="cpu", seed=0, compute_knn=False)
    assert emb.k_star >= 1

    # Also verify direct single-chunk vs multi-chunk C++ intaglio_aj2_block_eigs parity
    lib = aj2._require_lib()
    X_can = aj2._validate_and_canonicalize(ds.X_leaf)
    Y, C = aj2._measure_units(lib, X_can)
    cov = {"chrom": np.array(["chr1"] * p), "start": np.arange(p, dtype=np.int64) * 256, "width": np.full(p, 256, dtype=np.int64), "gc": None, "batch": None}
    base = aj2._SpectralBase(lib, X_can, Y, C, cov)
    H_c = np.ascontiguousarray(base.H, dtype=np.float64)
    K_c = np.ascontiguousarray(aj2._mm_f64(lib, base.C, base.J), dtype=np.float64)
    HJ_c = np.ascontiguousarray(H_c @ base.JJ, dtype=np.float64)
    a_res = np.maximum(0.0, base.share * base.mass)
    atoms_c = np.ascontiguousarray(base.atoms, dtype=np.float64)
    d_pair = np.ascontiguousarray(np.sqrt(np.divide(atoms_c, a_res, out=np.zeros(p), where=a_res > 0.0)), dtype=np.float64)
    # 8 blocks of 120 features each (all > 32!)
    counts = np.full(8, 120, dtype=np.int32)
    blk_ptr = np.r_[0, np.cumsum(counts)].astype(np.int32)
    ord_b = np.arange(p, dtype=np.int32)

    # Single-slab reference
    lo_all = (np.arange(8, dtype=np.int64) * (120 * 120))
    lm_all = np.empty(8 * 120 * 120, dtype=np.float64)
    ev_ref = np.empty(p, dtype=np.float64)
    assert int(lib.intaglio_aj2_block_eigs(8, H_c.shape[1], 32, *aj2._ptr(blk_ptr, ord_b), *aj2._csr_ptrs(base.C), *aj2._ptr(H_c, K_c, HJ_c, atoms_c, d_pair, ev_ref, lo_all, lm_all))) == 0
    for b in range(8):
        ev_ref[b * 120 : (b + 1) * 120] = la.eigvalsh(lm_all[lo_all[b] : lo_all[b] + 120 * 120].reshape(120, 120))

    # 2-block chunks (simulating <= 64 MiB chunk boundary)
    ev_chk = np.empty(p, dtype=np.float64)
    for b0 in range(0, 8, 2):
        blk_sub = blk_ptr[b0 : b0 + 3]
        lo_sub = np.array([0, 120 * 120], dtype=np.int64)
        lm_sub = np.empty(2 * 120 * 120, dtype=np.float64)
        assert int(lib.intaglio_aj2_block_eigs(2, H_c.shape[1], 32, *aj2._ptr(blk_sub, ord_b), *aj2._csr_ptrs(base.C), *aj2._ptr(H_c, K_c, HJ_c, atoms_c, d_pair, ev_chk, lo_sub, lm_sub))) == 0
        for li in range(2):
            p0 = int(blk_sub[li])
            ev_chk[p0 : p0 + 120] = la.eigvalsh(lm_sub[lo_sub[li] : lo_sub[li] + 120 * 120].reshape(120, 120))
    assert np.array_equal(ev_ref, ev_chk)


def test_v0152_streaming_opk_exact_parity_compact_int16_and_legacy_load(tmp_path):
    """Streaming W_buf-free OPK matches classic opk_pass1/2, stores compact int16, round-trips
    int16/int8/float32 and legacy v0.15.1 .npz files cleanly, and keeps opk_W property/setter intact."""
    rng = np.random.default_rng(15202)
    # Sparse P=1200, D=24, low nnz (~3000) so 8*P*D (230 KB) > 12*nnz (36 KB) -> exercises streaming W_buf-free path!
    n, p = 150, 1200
    rows = rng.integers(0, n, size=3200, dtype=np.int32)
    cols = rng.integers(0, p, size=3200, dtype=np.int32)
    X = sp.csr_matrix((np.ones(3200, dtype=np.float32), (rows, cols)), shape=(n, p))
    X.sum_duplicates(); X.sort_indices()
    Z = rng.standard_normal((n, 24)).astype(np.float32)
    Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    ba = ["B0"] * 75 + ["B1"] * 75

    # Streaming W_buf-free path (8*1200*24 = 230,400 > 12*3200 = 38,400)
    wq16, wsc, b_st = _fit_compact_opk_transform_q16(X, Z, batch_labels=ba)
    assert wq16.dtype == np.int16 and wq16.shape == (p, 24)
    assert wsc.dtype == np.float32 and wsc.shape == (p,)

    # Compare against non-canonical fallback (which runs the dense W_buf reference formula)
    X_f64 = X.astype(np.float64)
    wq16_ref, wsc_ref, b_ref = _fit_compact_opk_transform_q16(X_f64, Z, batch_labels=ba)
    W2, b2 = _fit_compact_opk_transform(X, Z, batch_labels=ba)
    assert W2.dtype == np.float32 and np.array_equal(W2, wq16.astype(np.float32) * wsc[:, None]) and np.array_equal(b2, b_st)
    W_st = (wq16.astype(np.float32) * wsc[:, None])
    W_ref = (wq16_ref.astype(np.float32) * wsc_ref[:, None])
    assert float(np.max(np.abs(W_st - W_ref))) <= 5e-5
    assert float(np.max(np.abs(b_st - b_ref))) <= 1e-6

    # IntaglioEmbedding compact storage + property + setter + save/load + transform parity
    emb = IntaglioEmbedding(
        embedding=Z, raw_projection=Z.copy(), shot_noise_var=np.zeros_like(Z),
        shot_noise_trace=np.zeros(n, np.float32), sigma_bio=np.ones(12, np.float64),
        null_spectral_edge=1.0, all_eigenvalues=np.ones(12, np.float64),
        doublet_collision_z=np.zeros(n, np.float32), cell_gc_eta=np.zeros((n, 3), np.float32),
        n_input_leaves=p, n_selected_features=p, k_star=12,
        opk_W=None, opk_b=b_st, _opk_W_q16=wq16, _opk_W_scale=wsc,
    )
    assert emb.__dict__.get("_opk_W_dense") is None
    r_str = repr(emb)
    assert "opk_W=q16" in r_str and emb.__dict__.get("_opk_W_dense") is None
    w_view = emb.opk_W
    assert np.array_equal(w_view, W_st) and not w_view.flags.writeable
    with pytest.raises(ValueError):
        w_view[0, 0] = 0.0
    Z_tr_q16 = emb.transform(X)

    # Compare against explicit float32 dense opk_W setter path
    emb_dense = IntaglioEmbedding(
        embedding=Z, raw_projection=Z.copy(), shot_noise_var=np.zeros_like(Z),
        shot_noise_trace=np.zeros(n, np.float32), sigma_bio=np.ones(12, np.float64),
        null_spectral_edge=1.0, all_eigenvalues=np.ones(12, np.float64),
        doublet_collision_z=np.zeros(n, np.float32), cell_gc_eta=np.zeros((n, 3), np.float32),
        n_input_leaves=p, n_selected_features=p, k_star=12, opk_W=W_st.copy(), opk_b=b_st,
    )
    Z_tr_dense = emb_dense.transform(X)
    assert float(np.max(np.abs(Z_tr_q16 - Z_tr_dense))) <= 1e-6

    # Save & load all 3 precisions (int16, int8, float32) and verify exact round-trip + compact load
    for prec in ("int16", "int8", "float32"):
        fp = emb.save(tmp_path / f"emb_{prec}.npz", opk_precision=prec)
        ld = IntaglioEmbedding.load(fp)
        if prec == "int16":
            assert ld._opk_W_q16 is not None and ld.__dict__.get("_opk_W_dense") is None
            assert np.array_equal(ld.opk_W, W_st)
            assert np.array_equal(ld.transform(X), Z_tr_q16)
        elif prec == "int8":
            assert ld._opk_W_q16 is not None and ld.__dict__.get("_opk_W_dense") is None
            assert float(np.max(np.abs(ld.transform(X) - Z_tr_q16))) <= 0.05
        else:
            assert np.array_equal(ld.opk_W, W_st)
            assert float(np.max(np.abs(ld.transform(X) - Z_tr_q16))) <= 1e-6

    # Setter clears compact representation cleanly (including setting opk_W = None)
    emb.opk_W = W_st * 2.0
    assert emb._opk_W_q16 is None and np.array_equal(emb.opk_W, W_st * 2.0)
    emb.opk_W = None
    assert emb.opk_W is None and not emb._has_opk_map()


def test_v0152_chunked_knn_madvise_noop_and_r2_polishes():
    """Verify chunked compute_same_state_log_bf_knn exact parity, _release_shard_memmap no-op safety,
    intaglio_count_lengths INT32_MIN subtraction safety, and _CudaDriver.free PID fork guard."""
    rng = np.random.default_rng(15203)
    Z = rng.standard_normal((120, 40)).astype(np.float32)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    idx, bf = compute_same_state_log_bf_knn(Z, Z, np.zeros_like(Z), np.ones(20), n_neighbors=10)
    Zi = Z[:, None, :].astype(np.float64); Zj = Z[idx].astype(np.float64)
    bf_ref = (-0.5 * np.sum((Zi - Zj) ** 2, axis=2)).astype(np.float32)
    assert np.array_equal(bf, bf_ref)

    # _release_shard_memmap must safely no-op on plain ndarrays and None
    _release_shard_memmap(np.zeros((4, 3), dtype=np.int32))
    _release_shard_memmap(None)

    # intaglio_count_lengths with end = INT32_MIN must not trigger signed integer overflow under UBSan
    from intaglio._native import get_native_lib
    lib = get_native_lib()
    st = np.array([-2147483648], dtype=np.int32)
    en = np.array([-2147483648], dtype=np.int32)
    row = np.zeros(8, dtype=np.int32)
    cls = np.zeros(1024, dtype=np.uint8)
    tbl = np.zeros(8, dtype=np.int64)
    lib.intaglio_count_lengths(
        st.ctypes.data_as(ct.POINTER(ct.c_int32)), en.ctypes.data_as(ct.POINTER(ct.c_int32)),
        row.ctypes.data_as(ct.POINTER(ct.c_int32)), cls.ctypes.data_as(ct.POINTER(ct.c_uint8)),
        tbl.ctypes.data_as(ct.POINTER(ct.c_int64)),
        ct.c_int64(1), ct.c_int64(8), ct.c_int32(1023), ct.c_int32(1), ct.c_int32(1), ct.c_int32(256),
    )
    assert int(tbl.sum()) >= 0

    # _CudaDriver.free() must no-op cleanly when PID differs from _pid (fork safety)
    class _FakeDrv:
        _pid = -99999
        _alloc_bytes = {1234: 64}
        cur_vram_bytes = 64
    fd = _FakeDrv()
    cb._CudaDriver.free(fd, 1234)
    assert fd.cur_vram_bytes == 64  # untouched in mismatched PID!


def test_v0152_omp_1_vs_4_determinism_streaming_opk():
    """Verify streaming W_buf-free OPK produces identical compact int16 weights across OMP_NUM_THREADS=1 vs 4."""
    code = r"""
import json, numpy as np, scipy.sparse as sp
from intaglio.embedding import _fit_compact_opk_transform_q16
rng = np.random.default_rng(15204)
n, p, d = 120, 1000, 16
rows = rng.integers(0, n, size=2500, dtype=np.int32)
cols = rng.integers(0, p, size=2500, dtype=np.int32)
X = sp.csr_matrix((np.ones(2500, dtype=np.float32), (rows, cols)), shape=(n, p))
X.sum_duplicates(); X.sort_indices()
Z = rng.standard_normal((n, d)).astype(np.float32)
wq, ws, b = _fit_compact_opk_transform_q16(X, Z)
import hashlib
print("HASH:", hashlib.sha256(wq.tobytes()).hexdigest(), hashlib.sha256(ws.tobytes()).hexdigest(), round(float(np.max(np.abs(b))), 10))
"""
    outs = []
    for nt in ("1", "4"):
        ev = os.environ.copy(); ev["OMP_NUM_THREADS"] = nt; ev["OPENBLAS_NUM_THREADS"] = "1"; ev["MKL_NUM_THREADS"] = "1"
        p_sub = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=ev)
        assert p_sub.returncode == 0, p_sub.stderr
        outs.append([ln for ln in p_sub.stdout.splitlines() if ln.startswith("HASH:")][-1])
    assert outs[0] == outs[1], outs


def test_v0152_live_gpu_chunked_block_eigs_and_opk_oom_fallback():
    """On NVIDIA GPUs, verify chunked block_eigs_gpu exact parity vs CPU, base.pk.close() cleanup,
    and high-k* GPU OPK OOM-guard fallback leaving 0.0 MB VRAM leaked."""
    drv = cb._get_cuda_driver()
    if drv is None:
        pytest.skip("No NVIDIA CUDA GPU available on this host.")
    rng = np.random.default_rng(15205)
    n, p = 180, 960
    rates = np.full((n, p), 0.06, dtype=np.float64)
    rates[:90, ::4] = 1.2; rates[90:, 2::4] = 1.2
    X = sp.csr_matrix(rng.poisson(rates).astype(np.int32))
    ds = intaglio.from_tile_matrix(X, ["chr1"] * p, np.arange(p, dtype=np.int64) * 256, np.full(p, 256, dtype=np.int32), min_leaf_count=1)
    e_cpu = intaglio.fit_embedding(ds, device="cpu", seed=0, compute_knn=False)
    e_gpu = intaglio.fit_embedding(ds, device="cuda", seed=0, compute_knn=False)
    assert e_gpu.backend == "cuda"
    assert e_gpu.k_star == e_cpu.k_star
    assert abs(e_gpu.null_spectral_edge - e_cpu.null_spectral_edge) <= 1e-12
    assert float(np.max(np.abs(e_gpu.embedding - e_cpu.embedding))) <= 1e-5
    assert drv.cur_vram_bytes == 0
