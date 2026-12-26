"""Regression & scale tests for v0.14.7 int64 CSR indptr (>2^31 nonzeros),
zero-copy L1-striped SpMM parity, 1-pass col_stats parity, and v0.14.6 BAM header guard."""
import ctypes
import os
import struct
import zlib
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import pytest

from intaglio._native import get_native_lib
from intaglio import _aj2_core as aj2


def test_int64_indptr_above_2_31_sparse_mmap_stress(tmp_path):
    """Exercise native C++20 intaglio_aj2_* kernels at REAL int64_t offsets > 2^31 (2,200,000,000)
    using OS sparse files (<10 MB actual RAM/disk) so any int32 indptr/k truncation immediately crashes/fails."""
    lib = get_native_lib()
    assert lib is not None

    OFFSET_HI = 2_200_000_000  # strictly > 2^31 - 1 (2,147,483,647)
    N_ACTIVE = 5
    TOTAL_LEN = OFFSET_HI + N_ACTIVE

    # Sparse files backed by zero holes except the 5 entries at [OFFSET_HI : OFFSET_HI + 5]!
    f_idx = tmp_path / "idx_2p2b.bin"
    f_val = tmp_path / "val_2p2b.bin"
    f_out = tmp_path / "out_2p2b.bin"
    for p in (f_idx, f_val, f_out):
        with open(p, "wb") as fh:
            fh.truncate(TOTAL_LEN * 4)

    idx_mm = np.memmap(f_idx, dtype=np.int32, mode="r+", shape=(TOTAL_LEN,))
    val_mm = np.memmap(f_val, dtype=np.float32, mode="r+", shape=(TOTAL_LEN,))
    out_mm = np.memmap(f_out, dtype=np.float32, mode="r+", shape=(TOTAL_LEN,))

    active_idx = np.array([1, 3, 5, 7, 9], dtype=np.int32)
    active_val = np.array([2.0, 4.0, 6.0, 8.0, 10.0], dtype=np.float32)
    idx_mm[OFFSET_HI : OFFSET_HI + N_ACTIVE] = active_idx
    val_mm[OFFSET_HI : OFFSET_HI + N_ACTIVE] = active_val
    idx_mm.flush()
    val_mm.flush()

    # Construct 2-row CSR where row 0 has 0 entries? Better: row 0 spans [0, 0] and row 1 spans [OFFSET_HI, OFFSET_HI+5]
    # Wait: rp must be non-decreasing; row 0 can be [OFFSET_HI, OFFSET_HI] (0 entries at offset > 2^31!),
    # row 1 spans [OFFSET_HI, OFFSET_HI + 5]!
    n, p = 12, 12
    rp = np.full(n + 1, OFFSET_HI, dtype=np.int64)
    rp[2:] = OFFSET_HI + N_ACTIVE  # ONLY row 1 has the 5 entries at [2.2e9, 2.2e9+5)

    # 1. intaglio_aj2_m24
    s2 = np.zeros(n, dtype=np.float64); s4 = np.zeros(n, dtype=np.float64)
    lib.intaglio_aj2_m24(n, rp.ctypes.data, val_mm.ctypes.data, s2.ctypes.data, s4.ctypes.data)
    np.testing.assert_allclose(s2[1], np.sum(active_val.astype(np.float64) ** 2), rtol=1e-12)
    np.testing.assert_allclose(s4[1], np.sum(active_val.astype(np.float64) ** 4), rtol=1e-12)
    assert s2[0] == 0.0 and s2[2] == 0.0

    # 2. intaglio_aj2_bp_pairs
    mass = np.zeros(n, dtype=np.float64); pair = np.zeros(n, dtype=np.float64)
    rc_bp = lib.intaglio_aj2_bp_pairs(n, rp.ctypes.data, val_mm.ctypes.data, mass.ctypes.data, pair.ctypes.data)
    assert rc_bp == 0
    np.testing.assert_allclose(mass[1], np.sum(active_val.astype(np.float64) ** 2), rtol=1e-12)
    np.testing.assert_allclose(pair[1], np.sum(active_val.astype(np.float64) ** 2) ** 2 - np.sum(active_val.astype(np.float64) ** 4), rtol=1e-12)

    # 3. intaglio_aj2_row_hashes & intaglio_aj2_content
    rh = np.zeros(n, dtype=np.uint64)
    lib.intaglio_aj2_row_hashes(n, rp.ctypes.data, idx_mm.ctypes.data, val_mm.ctypes.data, rh.ctypes.data)
    assert rh[1] != 0 and rh[0] == 0

    rank_arr = np.arange(p, dtype=np.int32)
    ch_out = np.zeros(n, dtype=np.uint64)
    lib.intaglio_aj2_content(n, rp.ctypes.data, idx_mm.ctypes.data, val_mm.ctypes.data, rank_arr.ctypes.data, ch_out.ctypes.data)
    assert ch_out[1] != ch_out[0]

    # 4. intaglio_aj2_draw (reads val_mm[OFFSET_HI..] -> writes out_mm[OFFSET_HI..])
    keys = np.arange(1, p + 1, dtype=np.uint64) * 17
    blks = np.arange(n, dtype=np.int32)
    lib.intaglio_aj2_draw(n, rp.ctypes.data, idx_mm.ctypes.data, val_mm.ctypes.data, keys.ctypes.data, blks.ctypes.data, 42, out_mm.ctypes.data)
    np.testing.assert_array_equal(np.abs(out_mm[OFFSET_HI : OFFSET_HI + N_ACTIVE]), active_val)

    # 5. intaglio_aj2_multiply
    A_rhs = np.arange(p * 2, dtype=np.float64).reshape(p, 2) + 1.0
    B_out = np.zeros((n, 2), dtype=np.float64)
    lib.intaglio_aj2_multiply(n, 2, rp.ctypes.data, idx_mm.ctypes.data, val_mm.ctypes.data, A_rhs.ctypes.data, B_out.ctypes.data)
    exp_b1 = active_val.astype(np.float64) @ A_rhs[active_idx]
    np.testing.assert_allclose(B_out[1], exp_b1, rtol=1e-12)

    # 6. intaglio_aj2_build_stripes + intaglio_aj2_compact_striped + intaglio_aj2_compact + intaglio_aj2_many!
    sr = 4
    ns = (p + sr - 1) // sr
    sptr = np.empty((ns + 1, n), dtype=np.int64)
    lib.intaglio_aj2_build_stripes(p, n, sr, 4, rp.ctypes.data, idx_mm.ctypes.data, sptr.ctypes.data)
    assert int(sptr[0, 1]) == OFFSET_HI and int(sptr[ns, 1]) == OFFSET_HI + N_ACTIVE
    v = np.linspace(0.5, 2.5, p, dtype=np.float64)
    w2 = np.ones(n, dtype=np.float64) * 1.5
    nt = int(lib.intaglio_aj2_threads())
    tmp = np.empty((nt, p, 8), dtype=np.float64)
    y_c = np.zeros(p, dtype=np.float64)
    y_s = np.zeros(p, dtype=np.float64)
    lib.intaglio_aj2_compact(p, n, 4, 4, rp.ctypes.data, idx_mm.ctypes.data, val_mm.ctypes.data, v.ctypes.data, w2.ctypes.data, tmp.ctypes.data, y_c.ctypes.data)
    lib.intaglio_aj2_compact_striped(p, n, sr, 4, 4, sptr.ctypes.data, idx_mm.ctypes.data, val_mm.ctypes.data, v.ctypes.data, w2.ctypes.data, tmp.ctypes.data, y_s.ctypes.data)
    exp_y = np.zeros(p, dtype=np.float64)
    dot_u = float(active_val.astype(np.float64) @ v[active_idx]) * 1.5
    exp_y[active_idx] = active_val.astype(np.float64) * dot_u
    np.testing.assert_allclose(y_c, exp_y, rtol=1e-12)
    np.testing.assert_allclose(y_s, exp_y, rtol=1e-12)

    V8 = np.zeros((p, 8), dtype=np.float64); V8[:, 0] = v
    Y8 = np.zeros((p, 8), dtype=np.float64)
    lib.intaglio_aj2_many(p, n, 4, rp.ctypes.data, idx_mm.ctypes.data, val_mm.ctypes.data, V8.ctypes.data, w2.ctypes.data, tmp.ctypes.data, Y8.ctypes.data)
    np.testing.assert_allclose(Y8[:, 0], exp_y, rtol=1e-12)

    # 7. intaglio_aj2_submatrix_count + fill (reading from OFFSET_HI > 2^31!)
    col_remap = np.arange(p, dtype=np.int32)
    rp_sub = np.empty(n + 1, dtype=np.int64)
    lib.intaglio_aj2_submatrix_count(n, 0, rp.ctypes.data, idx_mm.ctypes.data, col_remap.ctypes.data, rp_sub.ctypes.data)
    assert int(rp_sub[n]) == N_ACTIVE
    ri_sub = np.empty(N_ACTIVE, dtype=np.int32); rx_sub = np.empty(N_ACTIVE, dtype=np.float32)
    lib.intaglio_aj2_submatrix_fill(n, 0, rp.ctypes.data, idx_mm.ctypes.data, val_mm.ctypes.data, col_remap.ctypes.data, 0, rp_sub.ctypes.data, ri_sub.ctypes.data, rx_sub.ctypes.data)
    np.testing.assert_array_equal(ri_sub, active_idx)
    np.testing.assert_array_equal(rx_sub, active_val)

    del idx_mm, val_mm, out_mm


def test_striped_collision_and_col_stats_exact_parity():
    """Zero-copy L1-striped _Collision and 1-pass OpenMP col_stats must match unstriped reference to <=1e-13."""
    lib = get_native_lib()
    assert lib is not None
    rng = np.random.default_rng(147)
    n, p = 5000, 600  # n > STRIPE_ROWS (4096) so striped path activates!
    probs = np.full((n, p), 0.06)
    probs[:1500, :200] = 0.25; probs[1500:3200, 200:400] = 0.25; probs[3200:, 400:] = 0.25
    X = sp.csr_matrix(rng.poisson(probs).astype(np.float32))
    X.sum_duplicates(); X.sort_indices()
    X.indptr = np.ascontiguousarray(X.indptr, dtype=np.int64)
    X.indices = np.ascontiguousarray(X.indices, dtype=np.int32)

    # 1. col_stats parity
    mc = np.empty(p, dtype=np.float64); qc = np.empty(p, dtype=np.float64); rs = np.empty(n, dtype=np.float64)
    lib.intaglio_aj2_col_stats(n, p, *aj2._csr_ptrs(X), *aj2._ptr(mc, qc, rs))
    Xd = X.toarray().astype(np.float64)
    np.testing.assert_allclose(mc, Xd.sum(axis=0), rtol=1e-12)
    np.testing.assert_allclose(qc, (Xd * Xd).sum(axis=0), rtol=1e-12)
    np.testing.assert_allclose(rs, Xd.sum(axis=1), rtol=1e-12)

    # 2. striped vs unstriped _Collision exact parity
    C = aj2._transpose_csr(lib, X)
    pk = aj2._Collision(lib, C)
    # Force stripes even for < 1M nnz
    ns = (n + pk.STRIPE_ROWS - 1) // pk.STRIPE_ROWS
    sptr = np.empty((ns + 1, p), dtype=np.int64)
    lib.intaglio_aj2_build_stripes(n, p, pk.STRIPE_ROWS, pk.ix.itemsize, int(C.indptr.ctypes.data), int(pk.ix.ctypes.data), int(sptr.ctypes.data))
    v = rng.standard_normal(n)
    w = rng.uniform(0.5, 2.0, p)
    pk.one = w; pk._has_w = True
    pk.sptr = None
    y_base = pk.one_col(v)
    pk.sptr = sptr
    y_striped = pk.one_col(v)
    assert float(np.linalg.norm(y_striped - y_base) / max(np.linalg.norm(y_base), 1.0)) < 1e-14
    np.testing.assert_allclose(y_striped, y_base, rtol=1e-11, atol=1e-11)

    # Also test uint16/w2 intaglio_aj2_many parity vs one_col!
    V4 = rng.standard_normal((n, 4))
    Y_many = pk.dot(V4)
    Y_ref = np.column_stack([pk.one_col(V4[:, k]) for k in range(4)])
    assert float(np.linalg.norm(Y_many - Y_ref) / max(np.linalg.norm(Y_ref), 1.0)) < 1e-14
    np.testing.assert_allclose(Y_many, Y_ref, rtol=1e-11, atol=1e-11)


def test_bam_header_huge_nref_oom_guard(tmp_path):
    """A tiny crafted BAM header claiming n_ref = 50_000_000 (200 MB vector reservation) must return -3 cleanly
    WITHOUT reserving 200 MB of heap/virtual memory (mutant-proof on both real Linux and gVisor:
    fails on v0.14.6 where cid.reserve(50_000_000) spikes VmData/VmPeak by +195 MB!)."""
    import subprocess, sys

    def _make_bam(n_ref: int, name: str) -> Path:
        raw_hdr = b"BAM\x01" + struct.pack("<II", 0, n_ref)
        comp = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
        cd = comp.compress(raw_hdr) + comp.flush()
        bsize = 18 + len(cd) + 8 - 1
        blk = (
            bytes([0x1F, 0x8B, 0x08, 0x04, 0, 0, 0, 0, 0, 0xFF, 6, 0, ord("B"), ord("C"), 2, 0])
            + struct.pack("<H", bsize)
            + cd
            + struct.pack("<II", zlib.crc32(raw_hdr) & 0xFFFFFFFF, len(raw_hdr))
        )
        eof = bytes([0x1F, 0x8B, 0x08, 0x04, 0, 0, 0, 0, 0, 0xFF, 6, 0, ord("B"), ord("C"), 2, 0, 0x1B, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        p = tmp_path / name
        p.write_bytes(blk + eof)
        return p

    bp_ok = _make_bam(0, "zero_ref.bam")
    bp_huge = _make_bam(50_000_000, "huge_nref.bam")
    sd = tmp_path / "sd"; sd.mkdir()

    # Direct in-process check (covered under ASan/UBSan as well)
    lib = get_native_lib()
    assert lib is not None
    cl = np.array([10000], dtype=np.int64); lh = np.zeros(1024, dtype=np.int64); nf = np.zeros(1, dtype=np.int64); nc = np.zeros(1, dtype=np.int64)
    i64p = ctypes.POINTER(ctypes.c_int64)
    rc_dir = int(lib.intaglio_stream_bam_to_bins(
        os.fsencode(bp_huge), b"", 30, b"BULK\x00", 1, b"chr1\x00", cl.ctypes.data_as(i64p), 1,
        lh.ctypes.data_as(i64p), nf.ctypes.data_as(i64p), nc.ctypes.data_as(i64p), os.fsencode(sd),
    ))
    assert rc_dir == -3

    # Isolated subprocess check on Linux (disabling glibc mmap & brk-trim so any unguarded cid.reserve(50M)
    # permanently grows VmData by ~200 MB even on kernels without VmPeak, such as gVisor).
    if sys.platform.startswith("linux") and "LD_PRELOAD" not in os.environ:
        probe = (
            "import ctypes, os, numpy as np\n"
            "from intaglio._native import get_native_lib\n"
            "lib = get_native_lib()\n"
            "try:\n"
            "    libc = ctypes.CDLL('libc.so.6')\n"
            "    libc.mallopt(-4, 0)\n"       # M_MMAP_MAX = 0 (force brk heap)
            "    libc.mallopt(-1, -1)\n"      # M_TRIM_THRESHOLD = -1 (retain brk high-water in VmData)
            "except Exception: pass\n"
            "def vm_kb():\n"
            "    d = {ln.split(':')[0]: int(ln.split()[1]) for ln in open('/proc/self/status') if ln.startswith(('VmPeak:', 'VmData:'))}\n"
            "    return d.get('VmPeak', d.get('VmData', -1))\n"
            "cl = np.array([10000], dtype=np.int64); lh = np.zeros(1024, dtype=np.int64); nf = np.zeros(1, dtype=np.int64); nc = np.zeros(1, dtype=np.int64)\n"
            "i64p = ctypes.POINTER(ctypes.c_int64)\n"
            "def call(p): return int(lib.intaglio_stream_bam_to_bins(os.fsencode(p), b'', 30, b'BULK' + bytes([0]), 1, b'chr1' + bytes([0]), cl.ctypes.data_as(i64p), 1, lh.ctypes.data_as(i64p), nf.ctypes.data_as(i64p), nc.ctypes.data_as(i64p), os.fsencode(%r)))\n"
            "call(%r)\n"  # warm up BGZF/OpenMP buffers
            "b0 = vm_kb()\n"
            "rc = call(%r)\n"
            "b1 = vm_kb()\n"
            "assert rc == -3, f'rc={rc}'\n"
            "if b0 > 0 and b1 > 0:\n"
            "    assert (b1 - b0) < 65536, f'Vm jumped by {b1 - b0} kB (missing n_ref guard!)'\n"
        ) % (str(sd), str(bp_ok), str(bp_huge))
        pr = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
        assert pr.returncode == 0, pr.stdout + pr.stderr


def test_from_tile_matrix_returns_valid_scipy_csr_below_int32_nnz():
    """R2 Blocker 1 guard: from_tile_matrix() / from_anndata() must return homogeneous (int32, int32)
    SciPy CSR for nnz <= 2^31 - 1 so .tocoo(), .eliminate_zeros(), .multiply(), and .sort_indices() work."""
    import intaglio
    rng = np.random.default_rng(1471)
    arr = rng.poisson(0.5, size=(80, 30)).astype(np.float32)
    arr[:, 0] = 0.0
    X = sp.csr_matrix(arr)
    chroms = ["chr2"] * 15 + ["chr1"] * 15
    starts = [i * 500 for i in range(30)]
    widths = [500] * 30
    ds = intaglio.from_tile_matrix(X, chroms, starts, widths, min_leaf_count=1)
    assert ds.X_leaf.indptr.dtype == np.int32
    assert ds.X_leaf.indices.dtype == np.int32
    assert ds.X_leaf.tocoo().nnz == ds.X_leaf.nnz
    ds.X_leaf.eliminate_zeros()
    w = np.ones((ds.X_leaf.shape[0], 1), dtype=np.float32)
    assert ds.X_leaf.multiply(w).nnz == ds.X_leaf.nnz
    ds.X_leaf.has_sorted_indices = False
    ds.X_leaf.sort_indices()


def test_zero_copy_borrow_collision_int32_safety_and_int64_indices_opk():
    """R2 Blocker 2 guard: (a) _validate_and_canonicalize borrows standard float32/int32/int32 CSR data/indices
    zero-copy without mutating X_in; (b) _Collision handles int32-indptr CSR without SIGSEGV;
    (c) _fit_compact_opk_transform accepts int64-indices CSR (as produced by SciPy >2^31 nnz)."""
    from intaglio.embedding import _fit_compact_opk_transform

    lib = get_native_lib()
    rng = np.random.default_rng(1472)
    X_std = sp.csr_matrix(rng.poisson(0.3, size=(60, 40)).astype(np.float32))
    X_std.eliminate_zeros(); X_std.sum_duplicates(); X_std.sort_indices()
    assert X_std.indptr.dtype == np.int32 and X_std.indices.dtype == np.int32

    X_val = aj2._validate_and_canonicalize(X_std)
    assert X_std.indptr.dtype == np.int32
    assert X_val.indptr.dtype == np.int64 and X_val.indices.dtype == np.int32
    assert np.shares_memory(X_val.data, X_std.data)
    assert np.shares_memory(X_val.indices, X_std.indices)

    C_i32 = sp.csr_matrix(np.eye(20, dtype=np.float32))
    assert C_i32.indptr.dtype == np.int32
    pk = aj2._Collision(lib, C_i32)
    y = pk.one_col(np.ones(20, dtype=np.float64))
    np.testing.assert_allclose(y, np.ones(20, dtype=np.float64), rtol=1e-12)

    X_i64 = X_std.copy()
    X_i64.indptr = X_i64.indptr.astype(np.int64)
    X_i64.indices = X_i64.indices.astype(np.int64)
    Z_ref = rng.standard_normal((60, 4))
    Z_ref /= np.linalg.norm(Z_ref, axis=1, keepdims=True)
    m32 = _fit_compact_opk_transform(X_std, Z_ref)
    m64 = _fit_compact_opk_transform(X_i64, Z_ref)
    for a64, a32 in zip(m64, m32):
        np.testing.assert_allclose(np.asarray(a64), np.asarray(a32), rtol=1e-12, atol=1e-12)


def test_compact_striped_fixed_thread_bit_exact_determinism():
    """R2 Blocker 3 guard: intaglio_aj2_compact_striped must be 100% bit-exact deterministic across
    repeated identical calls at fixed OMP_NUM_THREADS (fails under schedule(dynamic, 1) on R1 c6116034)."""
    lib = get_native_lib()
    rng = np.random.default_rng(1473)
    n, p = 70000, 4096
    nnz_e = 1_400_000
    rows = rng.integers(0, n, size=nnz_e, dtype=np.int32)
    cols = rng.integers(0, p, size=nnz_e, dtype=np.int32)
    vals = rng.uniform(0.5, 3.0, size=nnz_e).astype(np.float32)
    C = sp.csr_matrix((vals, (cols, rows)), shape=(p, n))
    C.sum_duplicates(); C.sort_indices()
    C.indptr = np.ascontiguousarray(C.indptr, dtype=np.int64)
    C.indices = np.ascontiguousarray(C.indices, dtype=np.int32)
    pk = aj2._Collision(lib, C)
    assert pk.sptr is not None
    v = rng.standard_normal(n)
    y0 = pk.one_col(v)
    for _ in range(19):
        yi = pk.one_col(v)
        assert np.array_equal(yi, y0), f"Non-deterministic striped SpMM: max|dy|={float(np.max(np.abs(yi - y0)))}"
