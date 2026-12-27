"""INTAGLIO v0.15.1 regression tests: zero-CuPy ctypes CUDA driver backend, lifecycle safety, fatbin integrity, and BGZF invariance."""
from __future__ import annotations

import ctypes as ct
import gzip
from pathlib import Path
import subprocess
import sys
from unittest import mock

import numpy as np
import pytest
import scipy.sparse as sp

import intaglio
from intaglio import _cuda_backend as cb


def test_v0151_fatbin_bundled_valid_and_zero_cupy_import():
    """Bundled fatbin.gz and pure-ASCII .cu exist, decompress to valid NVIDIA fatbin magic,
    and importing/checking CUDA never imports cupy."""
    cu_path = Path(intaglio.__file__).with_name("csrc") / "intaglio_cuda.cu"
    fb_path = Path(intaglio.__file__).with_name("csrc") / "intaglio_cuda.fatbin.gz"
    assert cu_path.is_file() and fb_path.is_file()
    cu_src = cb._cuda_source()
    cu_src.encode("ascii")
    assert "RuntimeCodec" in cu_src and "opk_load_##SFX" in cu_src and "DECL_WORD_SUITE(u4, V)" in cu_src and "DECL_WORD_SUITE(u8, U)" in cu_src

    raw = cb._fatbin_bytes()
    assert len(raw) > 50_000
    assert raw[:4] == b"\x50\xed\x55\xba"  # NVIDIA FATBIN_MAGIC

    sig_map = dict(cb._CudaDriver._SIGNATURES)
    assert sig_map["cuMemAlloc_v2"] == [ct.POINTER(ct.c_uint64), ct.c_size_t]
    assert sig_map["cuMemFree_v2"] == [ct.c_uint64]
    assert sig_map["cuMemcpyHtoD_v2"] == [ct.c_uint64, ct.c_void_p, ct.c_size_t]
    assert sig_map["cuMemcpyDtoH_v2"] == [ct.c_void_p, ct.c_uint64, ct.c_size_t]
    assert "cuCtxPushCurrent_v2" in sig_map and "cuCtxPopCurrent_v2" in sig_map
    assert "cuDevicePrimaryCtxGetState" in sig_map

    # Verify in a clean subprocess (unaffected by pytest plugins) that intaglio never imports cupy
    p_sub = subprocess.run(
        [sys.executable, "-c", "import sys, intaglio; from intaglio import _cuda_backend as cb; cb._get_cuda_driver(); assert 'cupy' not in sys.modules"],
        capture_output=True, text=True,
    )
    assert p_sub.returncode == 0, p_sub.stderr


def test_v0151_device_error_and_cpu_fallback_without_driver():
    """Verify device='cpu'|'auto'|'cuda'|invalid contracts (including <2-active-row branch) with zero CuPy wording."""
    rng = np.random.default_rng(15101)
    X = sp.csr_matrix(rng.poisson(0.5, size=(50, 70)).astype(np.int32))
    ds = intaglio.from_tile_matrix(X, ["chr1"] * 70, np.arange(70) * 500, np.full(70, 500))
    # <2 active rows dataset
    X_one = sp.csr_matrix(([1.0, 2.0], ([0, 0], [0, 1])), shape=(10, 10), dtype=np.float32)
    ds_one = intaglio.from_tile_matrix(X_one, ["chr1"] * 10, np.arange(10) * 500, np.full(10, 500), min_leaf_count=1)

    with pytest.raises(ValueError, match="Unsupported device"):
        intaglio.fit_embedding(ds, device="invalid_dev", compute_knn=False)

    with mock.patch.object(cb, "_get_cuda_driver", return_value=None):
        e_cpu = intaglio.fit_embedding(ds, device="cpu", compute_knn=False, seed=0)
        e_auto = intaglio.fit_embedding(ds, device="auto", compute_knn=False, seed=0)
        assert e_cpu.backend == "cpu" and e_auto.backend == "cpu"
        assert np.array_equal(e_cpu.embedding, e_auto.embedding)
        for ds_case in (ds, ds_one):
            with pytest.raises(RuntimeError, match="NVIDIA CUDA GPU") as ei:
                intaglio.fit_embedding(ds_case, device="cuda", compute_knn=False, seed=0)
            assert "CuPy" not in str(ei.value) and "cupy" not in str(ei.value).lower()


def test_v0151_bgzf_recompression_level1_vs_level9_bit_exact(tmp_path):
    """Fragment ingest must be bit-exact across gzip/BGZF compression levels (-1 vs -9)."""
    rng = np.random.default_rng(15102)
    bcs = [f"CELL_{i:03d}" for i in range(40)]
    lines = []
    for i in range(4000):
        s = int(rng.integers(100, 199_000))
        e = s + int(rng.integers(55, 220))
        bc = bcs[int(rng.integers(0, len(bcs)))]
        lines.append(f"chr1\t{s}\t{e}\t{bc}\t1\n")
    payload = "".join(lines).encode("ascii")

    p1 = tmp_path / "frags_lvl1.tsv.gz"
    p9 = tmp_path / "frags_lvl9.tsv.gz"
    with gzip.open(p1, "wb", compresslevel=1) as f:
        f.write(payload)
    with gzip.open(p9, "wb", compresslevel=9) as f:
        f.write(payload)

    ds1 = intaglio.ingest_fragments(p1, barcodes=bcs, chrom_sizes={"chr1": 200_000}, shard_dir=tmp_path / "sh1")
    ds9 = intaglio.ingest_fragments(p9, barcodes=bcs, chrom_sizes={"chr1": 200_000}, shard_dir=tmp_path / "sh9")
    assert ds1.X_leaf.shape == ds9.X_leaf.shape
    assert np.array_equal(ds1.X_leaf.indptr, ds9.X_leaf.indptr)
    assert np.array_equal(ds1.X_leaf.indices, ds9.X_leaf.indices)
    assert np.array_equal(ds1.X_leaf.data, ds9.X_leaf.data)
    assert np.array_equal(ds1.cell_nfrag, ds9.cell_nfrag)
    assert np.array_equal(ds1.cell_collisions, ds9.cell_collisions)


def test_v0151_live_ctypes_gpu_parity_zero_leak_and_context_preservation():
    """On NVIDIA GPUs, verify zero-CuPy ctypes parity vs CPU, 0.0 MB VRAM leak, and context preservation."""
    drv = cb._get_cuda_driver()
    if drv is None:
        pytest.skip("No NVIDIA CUDA GPU available on this host.")

    rng = np.random.default_rng(15103)
    n, p = 240, 600
    ct_lbl = np.repeat(np.arange(3), n // 3)
    rates = np.full((n, p), 0.06, dtype=np.float64)
    for g in range(3):
        rates[ct_lbl == g, g * 40 : (g + 1) * 40] = 1.6
    X = sp.csr_matrix(rng.poisson(rates).astype(np.int32))
    ds = intaglio.from_tile_matrix(X, ["chr1"] * p, np.arange(p) * 5000, np.full(p, 500), min_leaf_count=1)

    cur_before = ct.c_void_p()
    drv.check(drv.cuCtxGetCurrent(ct.byref(cur_before)), "cuCtxGetCurrent before")
    e_cpu = intaglio.fit_embedding(ds, device="cpu", seed=0, compute_knn=False)
    e_gpu = intaglio.fit_embedding(ds, device="cuda", seed=0, compute_knn=False)
    cur_after = ct.c_void_p()
    drv.check(drv.cuCtxGetCurrent(ct.byref(cur_after)), "cuCtxGetCurrent after")

    assert e_gpu.backend == "cuda"
    assert e_gpu.k_star == e_cpu.k_star and e_gpu.k_star >= 2
    assert abs(e_gpu.null_spectral_edge - e_cpu.null_spectral_edge) <= 1e-12
    assert float(np.max(np.abs(e_gpu.embedding - e_cpu.embedding))) <= 1e-5
    assert drv.cur_vram_bytes == 0
    assert int(cur_before.value or 0) == int(cur_after.value or 0)


def test_v0151_live_gpu_lifecycle_ctx_destroy_reset_and_oom_zero_leak():
    """On NVIDIA GPUs, verify:
    1) Caller-owned cuCtxCreate_v2 -> fit -> cuCtxDestroy_v2 -> exit(0) (and destroy+recreate reuse) never segfaults on atexit,
    2) Primary-context reset (cuDevicePrimaryCtxReset_v2) recovers cleanly on subsequent fit_embedding,
    3) Injecting CUDA_ERROR_OUT_OF_MEMORY at every allocation site 1..15 leaves drv.cur_vram_bytes == 0 while the exception is live.
    """
    drv = cb._get_cuda_driver()
    if drv is None:
        pytest.skip("No NVIDIA CUDA GPU available on this host.")

    # 1. Subprocess caller-context destroy & destroy+recreate reuse (must exit rc==0 without SIGABRT/SIGSEGV on atexit)
    sub_code = r"""
import ctypes as ct, numpy as np, scipy.sparse as sp, intaglio
from intaglio import _cuda_backend as cb
drv = cb._get_cuda_driver()
cuCtxCreate_v2 = drv.lib.cuCtxCreate_v2
cuCtxCreate_v2.argtypes = [ct.POINTER(ct.c_void_p), ct.c_uint, ct.c_int]; cuCtxCreate_v2.restype = ct.c_int
cuCtxDestroy_v2 = drv.lib.cuCtxDestroy_v2
cuCtxDestroy_v2.argtypes = [ct.c_void_p]; cuCtxDestroy_v2.restype = ct.c_int
rng = np.random.default_rng(15104)
n, p = 180, 300
rates = np.full((n, p), 0.08, dtype=np.float64); rates[:90, :40] = 1.6; rates[90:, 40:80] = 1.6
X = sp.csr_matrix(rng.poisson(rates).astype(np.int32))
ds = intaglio.from_tile_matrix(X, ["chr1"] * p, np.arange(p) * 5000, np.full(p, 500), min_leaf_count=1)
dev = ct.c_int(0); drv.check(drv.cuDeviceGet(ct.byref(dev), 0))
c1 = ct.c_void_p(); drv.check(cuCtxCreate_v2(ct.byref(c1), 0, dev))
e1 = intaglio.fit_embedding(ds, device="cuda", seed=0, compute_knn=False)
drv.check(cuCtxDestroy_v2(c1))
c2 = ct.c_void_p(); drv.check(cuCtxCreate_v2(ct.byref(c2), 0, dev))
e2 = intaglio.fit_embedding(ds, device="cuda", seed=0, compute_knn=False)
drv.check(cuCtxDestroy_v2(c2))
assert e1.backend == "cuda" and e2.backend == "cuda" and np.array_equal(e1.embedding, e2.embedding)
"""
    p_sub = subprocess.run([sys.executable, "-c", sub_code], capture_output=True, text=True)
    assert p_sub.returncode == 0, f"rc={p_sub.returncode}\n{p_sub.stdout}\n{p_sub.stderr}"

    # 2. Primary-context reset recovery (cuDevicePrimaryCtxReset_v2) in clean subprocess
    reset_code = r"""
import ctypes as ct, numpy as np, scipy.sparse as sp, intaglio
from intaglio import _cuda_backend as cb
drv = cb._get_cuda_driver()
cuPrimaryReset = drv.lib.cuDevicePrimaryCtxReset_v2
cuPrimaryReset.argtypes = [ct.c_int]; cuPrimaryReset.restype = ct.c_int
rng = np.random.default_rng(15105)
n, p = 180, 300
rates = np.full((n, p), 0.08, dtype=np.float64); rates[:90, :40] = 1.6; rates[90:, 40:80] = 1.6
X = sp.csr_matrix(rng.poisson(rates).astype(np.int32))
ds = intaglio.from_tile_matrix(X, ["chr1"] * p, np.arange(p) * 5000, np.full(p, 500), min_leaf_count=1)
e1 = intaglio.fit_embedding(ds, device="cuda", seed=0, compute_knn=False)
dev = ct.c_int(0); drv.check(drv.cuDeviceGet(ct.byref(dev), 0))
drv.check(cuPrimaryReset(dev))
e2 = intaglio.fit_embedding(ds, device="cuda", seed=0, compute_knn=False)
assert e1.backend == "cuda" and e2.backend == "cuda" and np.array_equal(e1.embedding, e2.embedding)
assert drv.cur_vram_bytes == 0
"""
    p_rst = subprocess.run([sys.executable, "-c", reset_code], capture_output=True, text=True)
    assert p_rst.returncode == 0, f"rc={p_rst.returncode}\n{p_rst.stdout}\n{p_rst.stderr}"

    # 3. Partial-init OOM injection sweep: cur_vram_bytes == 0 even WHILE except RuntimeError as e holds traceback!
    from intaglio._native import get_native_lib
    lib = get_native_lib()
    rng = np.random.default_rng(15106)
    X_oom = sp.csr_matrix(rng.poisson(0.3, size=(120, 200)).astype(np.float32))
    X_oom.eliminate_zeros(); X_oom.sort_indices()
    orig_alloc = drv.cuMemAlloc_v2
    for fail_at in range(1, 16):
        calls = [0]
        def _fake_alloc(ptr_ref, nbytes, _orig=orig_alloc, _fa=fail_at, _c=calls):
            _c[0] += 1
            if _c[0] == _fa:
                return 2  # CUDA_ERROR_OUT_OF_MEMORY
            return _orig(ptr_ref, nbytes)
        drv.cuMemAlloc_v2 = _fake_alloc
        try:
            try:
                tape = cb.try_create_cuda_tape(lib, X_oom, require=True)
                if tape is not None:
                    tape.close()
            except RuntimeError as exc:
                assert exc is not None
                assert drv.cur_vram_bytes == 0, f"VRAM leaked at fail_at={fail_at}: {drv.cur_vram_bytes} B"
        finally:
            drv.cuMemAlloc_v2 = orig_alloc
    assert drv.cur_vram_bytes == 0
