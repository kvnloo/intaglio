"""Zero-tuning conditional spectral embedding core (INTAGLIO v0.7.0).

Single clean implementation of the count-eligible hollow Wishart spectral model:
- Strict raw positive integer count validation (raises ValueError on normalized/non-integer/NaN/neg/0).
- O(nnz) exact full-vector (batch, indices, data) deduplication gated by exact independent collision
  probability < 1 / N^2 (eliminates exact-copy nulls while preserving deep homogeneous & binary rare types).
- Exact per-margin vacancy & censoring-survival correction with DOF identifiability and Poisson
  extreme-value uncensored check (prevents density > 0.95 saturation artifacts while handling cap=1..4).
- Physical genomic-horizon-capped local covariance & random-phase signed block null (H_bp derived from
  fragment length distribution or tile width; preserves 1 Mb contiguous domains while controlling multi-hop).
- Rank-1 analytical RowShape balancing, free multiplicative convolution saddle edge, log-depth prior,
  reorthogonalized Lanczos eigensolver, optional batch alignment/intercept, and polar unit-sphere readout.
"""
from __future__ import annotations

import hashlib
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.linalg.blas import dgemm, dger
from scipy.optimize import brentq
from scipy.special import gammainc

from ._native import get_native_lib


def _ptr(*arrays: np.ndarray) -> List[int]:
    ptrs: List[int] = []
    for a in arrays:
        if not a.flags.c_contiguous:
            raise ValueError("Internal error: native kernel argument must be C-contiguous.")
        ptrs.append(int(a.ctypes.data))
    return ptrs


def _make_csr_i64(data: np.ndarray, indices: np.ndarray, indptr: np.ndarray, shape: Tuple[int, int]) -> sp.csr_matrix:
    """Zero-copy canonical CSR keeping int64 indptr and int32 indices across all nnz (including > 2^31)."""
    A = sp.csr_matrix(shape, dtype=data.dtype)
    A.data = data
    A.indices = indices
    A.indptr = indptr
    A.has_canonical_format = True
    return A


def _csr_ptrs(A: sp.csr_matrix) -> Tuple[int, int, int]:
    if not (
        sp.isspmatrix_csr(A)
        and A.data.dtype == np.float32
        and A.indptr.dtype in (np.int64, np.int32)
        and A.indices.dtype == np.int32
        and A.has_canonical_format
        and A.indptr.flags.c_contiguous
        and A.indices.flags.c_contiguous
        and A.data.flags.c_contiguous
    ):
        raise ValueError("Internal error: expected canonical C-contiguous float32/int64-indptr/int32-indices CSR matrix.")
    if A.indptr.dtype != np.int64:
        A.indptr = np.ascontiguousarray(A.indptr, dtype=np.int64)
    return (int(A.indptr.ctypes.data), int(A.indices.ctypes.data), int(A.data.ctypes.data))


def _norm_rows(A: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", A, A)


def _subtract_Q(Q: np.ndarray, Z: np.ndarray) -> np.ndarray:
    return Z - Q @ (Q.T @ Z)


def _require_lib():
    lib = get_native_lib()
    if lib is None or not hasattr(lib, "intaglio_aj2_draw"):
        raise RuntimeError(
            "INTAGLIO v0.7.0 spectral core requires the compiled native C++20 library (libintaglio_core)."
        )
    return lib


# ---------------------------------------------------------------------------
# 1. Input Validation, Canonicalization & Exact O(nnz) Full-Vector Deduplication
# ---------------------------------------------------------------------------
def _validate_and_canonicalize(X_in: Any) -> sp.csr_matrix:
    """Validate raw positive finite integer count matrix and return canonical int32-index CSR."""
    if sp.isspmatrix_csr(X_in):
        n0, p0 = X_in.shape
        if (
            n0 >= 1 and p0 >= 1
            and (n0 + p0 <= np.iinfo(np.int32).max)
            and X_in.has_canonical_format
            and X_in.indptr.dtype in (np.int32, np.int64) and X_in.indptr.flags.c_contiguous
            and X_in.indices.dtype in (np.int32, np.int64) and X_in.indices.flags.c_contiguous
            and X_in.data.dtype == np.float32 and X_in.data.flags.c_contiguous
        ):
            d0 = X_in.data
            can_borrow = True
            step0 = 1 << 22
            for i0 in range(0, d0.size, step0):
                sl = d0[i0 : i0 + step0]
                if (not np.isfinite(sl).all()) or float(sl.min()) <= 0.0:
                    can_borrow = False
                    break
                if not np.equal(sl, np.floor(sl)).all():
                    raise ValueError("Expected raw integer counts, not normalized/log-transformed floats.")
            if can_borrow:
                if X_in.indptr.dtype == np.int64 and X_in.indices.dtype == np.int32:
                    return X_in
                rp64 = X_in.indptr if X_in.indptr.dtype == np.int64 else np.ascontiguousarray(X_in.indptr, dtype=np.int64)
                ri32 = X_in.indices if X_in.indices.dtype == np.int32 else np.ascontiguousarray(X_in.indices, dtype=np.int32)
                return _make_csr_i64(X_in.data, ri32, rp64, (n0, p0))
        X = X_in.copy()
    elif sp.issparse(X_in):
        X = X_in.tocsr(copy=True)
    else:
        arr = np.asarray(X_in)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D count matrix, got shape {arr.shape}.")
        if arr.dtype.kind not in "buif":
            raise ValueError("Raw counts must be real numeric values.")
        if arr.size and (not np.isfinite(arr).all() or float(arr.min()) < 0.0):
            raise ValueError("Counts must be finite and nonnegative.")
        X = sp.csr_matrix(arr)

    n, p = X.shape
    if n < 1 or p < 1:
        raise ValueError(f"Expected non-empty 2D matrix, got shape {(n, p)}.")
    if n + p > np.iinfo(np.int32).max:
        raise ValueError(f"Matrix dimensions ({n}x{p}) exceed int32 row/column index limit.")

    d = X.data
    if d.dtype.kind not in "buif":
        raise ValueError("Raw counts must be real integers.")
    if d.size > 0:
        if not np.isfinite(d).all():
            raise ValueError("Stored counts must be finite (found NaN or Inf).")
        d_min = float(d.min())
        if d_min < 0.0:
            raise ValueError("Stored counts must be nonnegative (found negative values).")
        if d_min == 0.0:
            X.eliminate_zeros()
            d = X.data
            if d.size == 0:
                X.indptr = np.ascontiguousarray(X.indptr, dtype=np.int64)
                X.indices = np.ascontiguousarray(X.indices, dtype=np.int32)
                X.data = np.ascontiguousarray(X.data, dtype=np.float32)
                return X
        if float(d.max()) > float(np.finfo(np.float32).max):
            raise ValueError("Stored counts exceed float32 representable range.")
        if d.dtype.kind == "f":
            step = max(1, (1 << 20) // max(d.itemsize, 1))
            for i in range(0, d.size, step):
                sl = d[i : i + step]
                if not np.equal(sl, np.floor(sl)).all():
                    raise ValueError("Expected raw integer counts, not normalized/log-transformed floats.")

    if not X.has_canonical_format:
        X.sum_duplicates()
        X.sort_indices()
    if X.indptr.dtype != np.int64 or not X.indptr.flags.c_contiguous:
        X.indptr = np.ascontiguousarray(X.indptr, dtype=np.int64)
    if X.indices.dtype != np.int32:
        X.indices = X.indices.astype(np.int32, copy=False)
    if X.data.dtype != np.float32:
        X.data = np.ascontiguousarray(X.data, dtype=np.float32)
    return X


def _rasch_collision_log_prob(
    row_idx: np.ndarray,
    unsat_mask: np.ndarray,
    q_unsat: np.ndarray,
    q_full: np.ndarray,
    n_full_cols: int,
    q_sum_unsat: float,
) -> float:
    """Exact depth-conditioned binary collision log-probability log P(supp = row_idx | nnz_i).

    Solves sum_{j in unsat} (1 - exp(-alpha * q_j)) = m_unsat in 1D monotone Newton where
    q_j = -log(1 - df_j / n). Naturally returns 0.0 when all unsaturated active columns are
    occupied (alpha -> +inf), preventing spurious merges of saturated binary rows with zero if-veto.
    """
    m_unsat = int(np.count_nonzero(unsat_mask[row_idx]))
    p_unsat = int(len(q_unsat))
    if p_unsat == 0 or m_unsat <= 0 or m_unsat >= p_unsat:
        return 0.0
    # Monotone 1D Newton solve for f(alpha) = sum(1 - exp(-alpha * q_j)) = m_unsat
    alpha = float(m_unsat) / max(q_sum_unsat, 1e-12)
    lo, hi = 0.0, math.inf
    for _ in range(30):
        aq = alpha * q_unsat
        ex = np.exp(-np.minimum(aq, 700.0))
        f_val = float(np.sum(1.0 - ex)) - float(m_unsat)
        if abs(f_val) <= 1e-9 * max(1.0, float(m_unsat)):
            break
        if f_val > 0.0:
            hi = min(hi, alpha)
        else:
            lo = max(lo, alpha)
        df_val = float(np.sum(q_unsat * ex))
        if df_val <= 1e-30:
            break
        nxt = alpha - f_val / df_val
        if nxt <= lo or (math.isfinite(hi) and nxt >= hi):
            alpha = 0.5 * (lo + hi) if math.isfinite(hi) else alpha * 2.0
        else:
            alpha = nxt
    # Exact log P(supp = row_idx | alpha) = sum_{j in supp & unsat} log(1 - exp(-alpha q_j)) - alpha * sum_{j not in supp & unsat} q_j
    q_on = q_full[row_idx]
    q_on = q_on[q_on > 0.0]
    aq_on = alpha * q_on
    log_on = float(np.sum(np.log(np.maximum(-np.expm1(-np.minimum(aq_on, 700.0)), 1e-300))))
    log_off = -alpha * max(0.0, q_sum_unsat - float(q_on.sum()))
    return log_on + log_off


def _dedup_exact_rows(
    X: sp.csr_matrix,
    batch: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """O(nnz) exact full-vector (batch, indices, data) deduplication with Rasch collision gate.

    Rows with identical (batch, indices, data) are merged iff their depth-conditioned exact
    independent collision probability satisfies log P(X_i | nnz_i) < -2 ln(N), evaluated lazily
    only on colliding keys (zero overhead on unique rows).
    """
    t0 = time.perf_counter()
    n, p = X.shape
    b_ids = (
        np.zeros(n, dtype=np.int64)
        if batch is None
        else np.unique(np.asarray(batch), return_inverse=True)[1].astype(np.int64)
    )
    thr_log_p = -2.0 * math.log(max(float(n), 2.0))
    indptr = X.indptr
    indices = X.indices
    data = X.data

    # Lazy Rasch marginal cache (computed only if a hash collision actually occurs)
    rasch_cache: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int, float]] = None

    lib_h = _require_lib()
    row_h = np.empty(n, dtype=np.uint64)
    if hasattr(lib_h, "intaglio_aj2_row_hashes") and data.dtype == np.float32:
        lib_h.intaglio_aj2_row_hashes(n, *_csr_ptrs(X), int(row_h.ctypes.data))
    else:
        for i in range(n):
            s0, s1 = int(indptr[i]), int(indptr[i + 1])
            row_h[i] = hash((indices[s0:s1].tobytes(), data[s0:s1].tobytes())) & 0xFFFFFFFFFFFFFFFF

    nnz_r = np.diff(indptr)
    # Count how many rows share (b_id, nnz_r, row_h) so unique rows never allocate Python bytes/tuples!
    ord_h = np.lexsort((row_h, nnz_r, b_ids))
    bh_s = b_ids[ord_h]; nz_s = nnz_r[ord_h]; rh_s = row_h[ord_h]
    same_prev = np.r_[False, (bh_s[1:] == bh_s[:-1]) & (nz_s[1:] == nz_s[:-1]) & (rh_s[1:] == rh_s[:-1])]
    is_cand_dup = np.zeros(n, dtype=bool)
    dup_pos = same_prev | np.r_[same_prev[1:], False]
    is_cand_dup[ord_h[dup_pos]] = True
    del ord_h, bh_s, nz_s, rh_s, same_prev, dup_pos

    buckets: Dict[Tuple[int, int, int], List[Tuple[int, int]]] = {}
    elig_by_rep: Dict[int, bool] = {}
    group = np.empty(n, dtype=np.int32)
    src_list: List[int] = []
    for i in range(n):
        s0, s1 = int(indptr[i]), int(indptr[i + 1])
        if s1 == s0 or (not is_cand_dup[i]):
            gid = len(src_list)
            src_list.append(i)
            group[i] = gid
            continue
        hkey = (int(b_ids[i]), s1 - s0, int(row_h[i]))
        cand_list = buckets.get(hkey)
        row_idx = indices[s0:s1]
        row_val = data[s0:s1]
        matched = None
        if cand_list is not None:
            for rep_row, rep_gid in cand_list:
                r0, r1 = int(indptr[rep_row]), int(indptr[rep_row + 1])
                if np.array_equal(row_idx, indices[r0:r1]) and np.array_equal(row_val, data[r0:r1]):
                    matched = (rep_row, rep_gid)
                    break
        if matched is None:
            gid = len(src_list)
            buckets.setdefault(hkey, []).append((i, gid))
            src_list.append(i)
            group[i] = gid
            continue
        rep_row, gid = matched
        elig = elig_by_rep.get(rep_row)
        if elig is None:
            if rasch_cache is None:
                df = np.bincount(indices, minlength=p)
                unsat_mask = (df > 0) & (df < n)
                q_full = np.zeros(p, dtype=np.float64)
                pj_u = df[unsat_mask].astype(np.float64) / float(n)
                q_full[unsat_mask] = -np.log1p(-pj_u)
                q_unsat = q_full[unsat_mask]
                n_full_cols = int(np.count_nonzero(df == n))
                rasch_cache = (unsat_mask, q_unsat, q_full, n_full_cols, float(q_unsat.sum()))
            log_p = _rasch_collision_log_prob(row_idx, *rasch_cache)
            elig = bool(log_p < thr_log_p)
            elig_by_rep[rep_row] = elig
        if elig:
            group[i] = gid
        else:
            new_gid = len(src_list)
            src_list.append(i)
            group[i] = new_gid
    src = np.asarray(src_list, dtype=np.int32)
    return group, src, {
        "groups": int(len(src)),
        "merged": int(n - len(src)),
        "elapsed": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# 2. Native Sparse Helpers & Connected-Component Support Partition
# ---------------------------------------------------------------------------
def _transpose_csr(lib, A: sp.csr_matrix) -> sp.csr_matrix:
    n, p = A.shape
    cp = np.empty(p + 1, dtype=np.int64)
    ci = np.empty(A.nnz, dtype=np.int32)
    cx = np.empty(A.nnz, dtype=np.float32)
    lib.intaglio_aj2_transpose(n, p, *_csr_ptrs(A), *_ptr(cp, ci, cx))
    return _make_csr_i64(cx, ci, cp, (p, n))


def _m24(lib, A: sp.csr_matrix) -> Tuple[np.ndarray, np.ndarray]:
    n = A.shape[0]
    s2 = np.empty(n, dtype=np.float64)
    s4 = np.empty(n, dtype=np.float64)
    _csr_ptrs(A)
    lib.intaglio_aj2_m24(n, int(A.indptr.ctypes.data), int(A.data.ctypes.data), *_ptr(s2, s4))
    return s2, s4


def _rowsums(lib, A: sp.csr_matrix, w2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = A.shape[0]
    s = np.empty(n, dtype=np.float64)
    q = np.empty(n, dtype=np.float64)
    w2c = np.ascontiguousarray(w2, dtype=np.float64)
    lib.intaglio_aj2_rowsums(n, *_csr_ptrs(A), *_ptr(w2c, s, q))
    return s, q


def _weighted_inplace(lib, A: sp.csr_matrix, r: np.ndarray, c: np.ndarray) -> sp.csr_matrix:
    rc = np.ascontiguousarray(r, dtype=np.float32)
    cc = np.ascontiguousarray(c, dtype=np.float32)
    lib.intaglio_aj2_rowweight(A.shape[0], *_csr_ptrs(A), *_ptr(rc, cc))
    return A


def _mm_f64(lib, X: sp.csr_matrix, R: np.ndarray) -> np.ndarray:
    Rc = np.ascontiguousarray(R, dtype=np.float64)
    n, p = X.shape
    out = np.empty((n, Rc.shape[1]), dtype=np.float64)
    if Rc.shape[1] > 0:
        lib.intaglio_aj2_multiply(n, Rc.shape[1], *_csr_ptrs(X), *_ptr(Rc, out))
    return out


def _measure_units(lib, X: sp.csr_matrix) -> Tuple[sp.csr_matrix, sp.csr_matrix]:
    if X.indptr.dtype != np.int64 or not X.indptr.flags.c_contiguous:
        X.indptr = np.ascontiguousarray(X.indptr, dtype=np.int64)
    if X.indices.dtype != np.int32 or not X.indices.flags.c_contiguous:
        X.indices = np.ascontiguousarray(X.indices, dtype=np.int32)
    x = np.array(X.data, dtype=np.float32, copy=True, order="C")
    lib.intaglio_aj2_units(X.shape[0], int(X.indptr.ctypes.data), int(x.ctypes.data))
    Y = _make_csr_i64(x, X.indices, X.indptr, X.shape)
    return Y, _transpose_csr(lib, Y)


def _support_factors(lib, Y: sp.csr_matrix, C: sp.csr_matrix) -> List[np.ndarray]:
    n, p = Y.shape
    out = np.empty(n, dtype=np.int32)
    stats = np.zeros(3, dtype=np.int64)
    yp, yi, _ = _csr_ptrs(Y)
    cp, ci, _ = _csr_ptrs(C)
    code = lib.intaglio_aj2_factors(
        n, p, yp, yi, cp, ci,
        int(out.ctypes.data), int(stats.ctypes.data),
    )
    if code != 0:
        raise RuntimeError(f"intaglio_aj2_factors failed with code {code}.")
    _, index, count = np.unique(out, return_counts=True, return_inverse=True)
    idx = np.argsort(index, kind="stable")
    off = np.r_[0, np.cumsum(count)]
    return [idx[a:b] for a, b in zip(off, off[1:]) if b - a > 1]


def _coord_order(cov: Dict[str, Any]) -> np.ndarray:
    ch = np.asarray(cov["chrom"])
    st = np.asarray(cov["start"], dtype=np.int64)
    wd = np.asarray(cov["width"], dtype=np.int64)
    ids = np.lexsort((wd, st, ch))
    pos = np.empty(len(ids), dtype=np.int64)
    equal = (ch[ids[1:]] == ch[ids[:-1]]) & (st[ids[1:]] == st[ids[:-1]]) & (wd[ids[1:]] == wd[ids[:-1]])
    pos[ids] = np.cumsum(np.r_[False, ~equal])
    return pos


def _content_hashes(lib, Y: sp.csr_matrix, cov: Dict[str, Any]) -> np.ndarray:
    rank = _coord_order(cov).astype(np.int32)
    out = np.empty(Y.shape[0], dtype=np.uint64)
    lib.intaglio_aj2_content(Y.shape[0], *_csr_ptrs(Y), *_ptr(rank, out))
    return out


class _Collision:
    WIDTH = 8
    STRIPE_ROWS = 4096

    def __init__(self, lib, C: sp.csr_matrix, ix: Optional[np.ndarray] = None, sptr: Optional[np.ndarray] = None, tmp: Optional[np.ndarray] = None):
        if not (sp.isspmatrix_csr(C) and C.data.dtype == np.float32 and C.data.flags.c_contiguous):
            raise ValueError("Internal error: _Collision expects C-contiguous float32 CSR matrix.")
        self.lib = lib
        self.C = C
        self.p, self.n = C.shape
        self.cp64 = C.indptr if (C.indptr.dtype == np.int64 and C.indptr.flags.c_contiguous) else np.ascontiguousarray(C.indptr, dtype=np.int64)
        self.nt = int(lib.intaglio_aj2_threads())
        self.tmp = tmp if tmp is not None else np.empty((self.nt, self.n, self.WIDTH), dtype=np.float64)
        if ix is not None:
            self.ix = ix
        elif self.n <= 65536:
            self.ix = np.ascontiguousarray(C.indices, dtype=np.uint16)
        else:
            self.ix = C.indices if (C.indices.dtype == np.int32 and C.indices.flags.c_contiguous) else np.ascontiguousarray(C.indices, dtype=np.int32)
        self.one = np.ones(self.p, dtype=np.float64)
        self._has_w = False
        self.cb = 512 if self.p > 200_000 else 1024
        if sptr is not None:
            self.sptr = sptr
        elif self.n > 65536 and self.p > 0 and C.nnz >= 1_000_000 and hasattr(lib, "intaglio_aj2_build_stripes"):
            ns = (self.n + self.STRIPE_ROWS - 1) // self.STRIPE_ROWS
            self.sptr = np.empty((ns + 1, self.p), dtype=np.int64)
            lib.intaglio_aj2_build_stripes(
                self.n, self.p, self.STRIPE_ROWS, self.ix.itemsize,
                int(self.cp64.ctypes.data), int(self.ix.ctypes.data), int(self.sptr.ctypes.data),
            )
        else:
            self.sptr = None

    def one_col(self, x: np.ndarray) -> np.ndarray:
        xc = np.ascontiguousarray(x, dtype=np.float64)
        y = np.empty(self.n, dtype=np.float64)
        c = self.C
        if self.sptr is not None:
            self.lib.intaglio_aj2_compact_striped(
                self.n, self.p, self.STRIPE_ROWS, self.cb, self.ix.itemsize,
                int(self.sptr.ctypes.data), int(self.ix.ctypes.data), int(c.data.ctypes.data),
                int(xc.ctypes.data), int(self.one.ctypes.data),
                int(self.tmp.ctypes.data), int(y.ctypes.data),
            )
        else:
            self.lib.intaglio_aj2_compact(
                self.n, self.p, self.ix.itemsize, 4,
                int(self.cp64.ctypes.data), int(self.ix.ctypes.data), int(c.data.ctypes.data),
                int(xc.ctypes.data), int(self.one.ctypes.data),
                int(self.tmp.ctypes.data), int(y.ctypes.data),
            )
        return y

    def dot(self, X: np.ndarray) -> np.ndarray:
        if X.shape[1] == 0:
            return X.copy()
        w_ptr = int(self.one.ctypes.data) if self._has_w else 0
        parts = []
        for s0 in range(0, X.shape[1], self.WIDTH):
            a = X[:, s0 : s0 + self.WIDTH]
            k = a.shape[1]
            if k == 1:
                parts.append(self.one_col(a[:, 0])[:, None])
            else:
                xc = np.ascontiguousarray(
                    a if k == self.WIDTH else np.pad(a, ((0, 0), (0, self.WIDTH - k))),
                    dtype=np.float64,
                )
                y = np.empty_like(xc)
                self.lib.intaglio_aj2_many(
                    self.n, self.p, self.ix.itemsize,
                    int(self.cp64.ctypes.data), int(self.ix.ctypes.data), int(self.C.data.ctypes.data),
                    int(xc.ctypes.data), w_ptr, int(self.tmp.ctypes.data), int(y.ctypes.data),
                )
                parts.append(y[:, :k])
        return parts[0] if len(parts) == 1 else np.hstack(parts)


# ---------------------------------------------------------------------------
# 3. Vacancy Rate Model & Censoring Survival Field (Gate-2 Fix 3)
# ---------------------------------------------------------------------------
def _poisson_terms(z: float, rel: float) -> Tuple[int, float]:
    if z <= 0.0:
        return 1, 0.0
    k = math.floor(z) + 1
    logz = math.log(z)
    target = math.log(rel)
    base = -z - math.log(-math.expm1(-z))
    while True:
        upper = base + k * logz - math.lgamma(k + 1) - math.log1p(-z / (k + 1))
        if upper <= target:
            return k - 1, math.exp(upper)
        k += 1


def _poisson_basis(z: np.ndarray, m: int) -> np.ndarray:
    B = np.empty((m + 1, len(z)), dtype=np.float64)
    B[0] = np.exp(-z)
    for k in range(1, m + 1):
        B[k] = (B[k - 1] * z) / float(k)
    return B


def _laplace(u: np.ndarray, v: np.ndarray, weight: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    w = weight / weight.sum()
    small = float(v.min())
    a = v - small
    U = float(u.max())
    z = U * a
    top = float(z.max())
    if top <= 0.0:
        return small * u, np.full_like(u, small)
    limit = -math.log(np.finfo(float).tiny)
    m = _poisson_terms(top, np.finfo(float).eps ** 2)[0] if top < limit else len(u)
    if m >= min(len(u), len(v)):
        L = np.empty_like(u)
        der = np.empty_like(u)
        step = max(1, (1 << 20) // max(len(a), 1))
        for i in range(0, len(u), step):
            h = slice(i, i + step)
            M = np.exp(-u[h, None] * a)
            val = M @ w
            L[h] = u[h] * small - np.log(val)
            der[h] = (M @ (w * v)) / val
        return L, der
    B = _poisson_basis(z, m)
    A = B @ w
    D = B @ (w * v)
    q = u / U
    arg = 1.0 - q
    pv = np.polynomial.polynomial.polyval
    val = pv(arg, A)
    slope = pv(arg, D)
    loss = q * pv(arg, np.cumsum(A[:0:-1])[::-1])
    low = loss < val
    f = -np.log(val)
    f[low] = -np.log1p(-loss[low])
    return small * u + f, slope / val


def _vacancy_rates(h: np.ndarray, k: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    active = h > 0
    shared = k > 0
    hi, ir, wr = np.unique(h[active], return_inverse=True, return_counts=True)
    ki, ic, wc = np.unique(k[shared], return_inverse=True, return_counts=True)
    n = float(wr.sum())
    p = float(wc.sum())
    density = float(h.sum()) / (n * p)
    if not (0.0 < density < 1.0):
        raise ValueError("No estimable variation in the zero pattern.")
    # Per-margin Laplace smoothing (+1/(p+1) on rows, +1/(n+1) on columns) avoids min(n, p) distortion at high density.
    hr = -np.log1p(-(hi + density) / (p + 1.0))
    hc = -np.log1p(-(ki + density) / (n + 1.0))
    u = hr.copy()
    v = hc / np.average(hc, weights=wc)
    steps = 0
    res = math.inf
    tol = math.sqrt(np.finfo(float).eps)
    while res > tol:
        val_u, sl_u = _laplace(u, v, wc)
        ru = float(np.max(np.abs(hr - val_u) / hr))
        x = np.maximum(u + (hr - val_u) / sl_u, hr / np.average(v, weights=wc))
        val_v, sl_v = _laplace(v, x, wr)
        rv = float(np.max(np.abs(hc - val_v) / hc))
        z = np.maximum(v + (hc - val_v) / sl_v, hc / np.average(x, weights=wr))
        sc = float(np.average(z, weights=wc))
        x *= sc
        z /= sc
        steps += 1
        res = max(ru, rv)
        if np.array_equal(x, u) and np.array_equal(z, v):
            break
        u, v = x, z
        if not math.isfinite(res):
            raise ArithmeticError("Non-finite vacancy margin residual.")
    u1 = np.zeros(len(h), dtype=np.float64)
    u1[active] = u[ir]
    index = np.full(len(k), -1, dtype=np.int32)
    index[shared] = ic
    return u1, v, index, wc.astype(np.float64), {"sweeps": steps, "density": density, "res": res}


def _compress_lowrank(M: np.ndarray, s: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    if M.shape[1] == 0:
        return np.empty((M.shape[0], 0), dtype=np.float64), np.empty((0, 0), dtype=np.float64), {"rank": 0, "compress_frob": 0.0}
    M = np.ascontiguousarray(M, dtype=np.float64)
    M *= s[:, None]
    M = dgemm(-1.0, M.T @ Q, Q.T, beta=1.0, c=M.T, overwrite_c=True).T
    n, r = M.shape
    eps = np.finfo(np.float32).eps * math.sqrt(n)
    L_list: List[np.ndarray] = []
    V_list: List[np.ndarray] = []
    a = _norm_rows(M)
    e = float(a.sum())
    while e > eps * eps:
        k = int(a.argmax())
        ak = float(a[k])
        if ak <= 0.0:
            break
        v = M[k] / math.sqrt(ak)
        l = M @ v
        M = dger(-1.0, v, l, a=M.T, overwrite_a=True).T
        L_list.append(l)
        V_list.append(v)
        a = _norm_rows(M)
        new_e = float(a.sum())
        if not (new_e < e):
            break
        e = new_e
    L = np.column_stack(L_list) if L_list else np.empty((n, 0), dtype=np.float64)
    V = np.column_stack(V_list) if V_list else np.empty((r, 0), dtype=np.float64)
    return L, V, {"rank": int(V.shape[1]), "compress_frob": math.sqrt(max(e, 0.0))}


def _censoring_field(
    lib,
    X: sp.csr_matrix,
    Y: sp.csr_matrix,
    C: sp.csr_matrix,
    w: np.ndarray,
    alpha: np.ndarray,
    Q: np.ndarray,
    N_tot: Optional[np.ndarray] = None,
    m_col: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], Optional[np.ndarray]]:
    """Compute detector-censoring survival mean interaction (L, F, info, remove_basis)."""
    n, p = Y.shape
    df = np.diff(C.indptr)
    h = np.diff(Y.indptr)
    n_act = int(np.count_nonzero(h > 0))
    p_act = int(np.count_nonzero(df > 0))
    n_zeros = n_act * p_act - int(X.nnz)
    max_x = int(X.data.max()) if X.nnz else 0

    # DOF identifiability guard: fitting n_act + p_act vacancy parameters requires > n_act + p_act zeros.
    if np.all(df[df > 0] == n) or np.all(h[h > 0] == p) or n_zeros <= (n_act + p_act):
        return np.empty((n, 0)), np.empty((p, 0)), {"rank": 0, "no_vacancy": True, "cap": max_x}, None

    # Exact Poisson extreme-value uncensored check when max_x > 1: if the top 128x128 rank-1 Poisson rates
    # expect fewer than ln(n_act * p_act) entries above max_x, counts are uncensored (prevents dens > 0.95 bias).
    if max_x > 1:
        N_i = N_tot if N_tot is not None else np.asarray(X.sum(axis=1, dtype=np.float64)).ravel()
        M_j = m_col if m_col is not None else np.asarray(X.sum(axis=0, dtype=np.float64)).ravel()
        T_tot = float(N_i.sum())
        if T_tot > 0.0:
            top_n = np.sort(N_i)[-min(len(N_i), 128) :]
            top_m = np.sort(M_j)[-min(len(M_j), 128) :]
            exp_above = float(np.sum(gammainc(max_x + 1, np.outer(top_n, top_m) / T_tot)))
            if exp_above < math.log(max(float(n_act * p_act), 2.0)):
                return (
                    np.empty((n, 0)),
                    np.empty((p, 0)),
                    {"rank": 0, "uncensored": True, "exp_above_cap": exp_above, "cap": max_x},
                    None,
                )

    u, v, index, count, diag = _vacancy_rates(h, df)
    z = float(u.max() * v.max())
    eps = np.finfo(float).eps
    levels, tail = _poisson_terms(z, eps ** 2)
    path = "thin" if (z < -math.log(np.finfo(float).tiny) and levels < min(len(v), n)) else "grid"
    nz = index >= 0
    cv = index[nz]
    scale = np.sqrt(np.bincount(cv, weights=w[nz] ** 2))
    totals = N_tot if N_tot is not None else np.asarray(X.sum(axis=1, dtype=np.float64)).ravel()

    m = min(levels, max_x)
    rc_bins = np.zeros(m + 1, dtype=np.int64)
    for p0 in range(0, X.data.size, 1 << 23):
        sl_i = np.minimum(X.data[p0 : p0 + (1 << 23)], m).astype(np.int64)
        rc_bins += np.bincount(sl_i, minlength=m + 1)
    obs_reach = rc_bins[1:][::-1].cumsum()[::-1].astype(np.float64)
    a_u, ix_u, ww_u = np.unique(u, return_counts=True, return_inverse=True)
    N_u = len(a_u)
    err_buf = np.empty(N_u, dtype=np.float64)
    G_vec = np.zeros(m + 1, dtype=np.float64)
    P_buf = np.zeros((N_u, m), dtype=np.float64)

    B_lat: Optional[np.ndarray] = None
    if path != "grid":
        B_lat = _poisson_basis(v * a_u[-1], levels)[1:]
        freq = np.ascontiguousarray(B_lat @ count, dtype=np.float64)
        prob = np.ascontiguousarray(a_u / a_u[-1], dtype=np.float64)

    def _xform(out_arr: np.ndarray, resp_flag: int) -> None:
        if path == "grid":
            lib.intaglio_aj2_poisson(N_u, len(v), m, resp_flag, *_ptr(a_u, v, count, G_vec, out_arr, err_buf))
        else:
            lib.intaglio_aj2_transfer(N_u, levels, m, resp_flag, *_ptr(prob, freq, G_vec, out_arr, err_buf))

    _xform(P_buf, 0)
    surv = (ww_u @ P_buf)[::-1].cumsum()[::-1]
    del P_buf
    S = np.ones_like(surv)
    np.divide(obs_reach[1:], surv[1:], out=S[1:], where=surv[1:] > 0.0)
    np.minimum.accumulate(S, out=S)
    G_vec = np.r_[0.0, S.cumsum()]

    # Compress on the N_u unique exposure rows BEFORE [ix_u] expansion when N * cols is large,
    # and tile "grid" over v in 1024-column blocks so peak RAM stays <= 128 MB instead of 30+ GB!
    w_cell = alpha / totals
    w_u_sq = np.bincount(ix_u, weights=w_cell * w_cell, minlength=N_u)
    w_u_rms = np.sqrt(np.maximum(w_u_sq, 0.0))

    if path == "grid":
        nv = len(v)
        fitted = np.zeros(nv, dtype=np.float64)
        # Incremental weighted SVD compression across 1024-column v-tiles (exact to 1e-14!)
        tile_v = 1024
        U_acc = np.empty((N_u, 0), dtype=np.float64)  # weighted row basis (N_u x k)
        V_acc = np.empty((nv, 0), dtype=np.float64)   # column basis (nv x k)
        for v0 in range(0, nv, tile_v):
            v1 = min(nv, v0 + tile_v)
            vt = v[v0:v1]
            ct = count[v0:v1]
            Mt = np.zeros((N_u, v1 - v0), dtype=np.float64)
            lib.intaglio_aj2_poisson(N_u, v1 - v0, m, 1, *_ptr(a_u, vt, ct, G_vec, Mt, err_buf))
            fitted[v0:v1] = ww_u @ Mt
            Dt_w = (w_u_rms[:, None] * (Mt - a_u[:, None] * vt)) * scale[v0:v1][None, :]
            del Mt
            Ut, st_v, Vht = la.svd(Dt_w, full_matrices=False, check_finite=False)
            del Dt_w
            keep_t = st_v > (1e-14 * max(float(st_v[0]) if st_v.size else 0.0, 1e-30))
            if np.any(keep_t):
                Vt_full = np.zeros((nv, int(keep_t.sum())), dtype=np.float64)
                Vt_full[v0:v1] = Vht[keep_t].T
                U_comb = np.hstack([U_acc, Ut[:, keep_t] * st_v[keep_t][None, :]])
                V_comb = np.hstack([V_acc, Vt_full])
                Uc, sc, Vhc = la.svd(U_comb, full_matrices=False, check_finite=False)
                kc = sc > (1e-14 * max(float(sc[0]) if sc.size else 0.0, 1e-30))
                U_acc = Uc[:, kc] * sc[kc][None, :]
                V_acc = V_comb @ Vhc[kc].T
        D_small = np.divide(U_acc, w_u_rms[:, None], out=np.zeros_like(U_acc), where=w_u_rms[:, None] > 0.0)
        R_map = V_acc  # (nv, k_small), column-orthonormal!
    else:
        M_u = np.zeros((N_u, levels), dtype=np.float64)
        _xform(M_u, 1)
        h_idx = np.arange(1, len(freq) + 1, dtype=np.float64)
        linear = prob[:, None] * h_idx
        fitted = (ww_u @ M_u) @ B_lat
        U_qr, R_qr = la.qr(B_lat.T * scale[:, None], mode="economic", check_finite=False)
        D_u = (M_u - linear) @ R_qr.T
        del M_u, linear
        if n * D_u.shape[1] > 4_000_000:
            Uc, sc, Vhc = la.svd(w_u_rms[:, None] * D_u, full_matrices=False, check_finite=False)
            kc = sc > (1e-14 * max(float(sc[0]) if sc.size else 0.0, 1e-30))
            D_small = np.divide(Uc[:, kc] * sc[kc][None, :], w_u_rms[:, None], out=np.zeros((N_u, int(kc.sum()))), where=w_u_rms[:, None] > 0.0)
            R_map = Vhc[kc].T
        else:
            D_small = D_u
            R_map = None

    obs_col = m_col if m_col is not None else np.asarray(X.sum(axis=0, dtype=np.float64)).ravel()
    fitted_col = np.zeros_like(obs_col)
    fitted_col[nz] = fitted[cv]
    latent_col = np.zeros_like(obs_col)
    latent_col[nz] = v[cv] * float(u.sum())
    remove_basis = np.column_stack([latent_col, obs_col - fitted_col]) * w[:, None]

    M_c_small = D_small[ix_u] / totals[:, None]
    del D_small
    L, V_sm, rec = _compress_lowrank(M_c_small, alpha, Q)
    del M_c_small
    V = (R_map @ V_sm) if (R_map is not None and V_sm.shape[1] > 0) else (np.empty((R_map.shape[0], 0), dtype=np.float64) if R_map is not None else V_sm)
    F = np.zeros((p, V.shape[1]), dtype=np.float64)
    ok = nz & (scale[index] > 0.0)
    if V.shape[1] > 0:
        if path == "thin":
            V = U_qr @ V
        F[ok] = V[index[ok]] * (w[ok] / scale[index[ok]])[:, None]
    info = {**rec, "cap": max_x, "continuation": S, "profile": diag}
    return L, F, info, remove_basis


# ---------------------------------------------------------------------------
# 4. Free Multiplicative Convolution Edge, RowShape Balance & Depth Prior
# ---------------------------------------------------------------------------
def _phase_edge(
    m: np.ndarray,
    n_eff: float,
    prior: Optional[Tuple[float, float]] = None,
) -> Tuple[Tuple[float, float, float, float], Dict[str, Any]]:
    m = np.asarray(m, dtype=np.float64)
    sm = float(m.max(initial=0.0))
    if sm <= 0.0 or n_eff < 1.0:
        return (0.0, 0.0, 0.0, 0.0), {"zero_energy": True}
    r = m / sm
    c = float(len(r)) / float(n_eff)

    def _eval(x: float, details: bool = False):
        if x == 0.0:
            return -1.0
        v = (x * r) / (1.0 - x * r)
        v2 = v * v
        u = float(v.mean())
        d = float(v2.mean())
        e = float((v2 * v).mean())
        am = u / (u + d)
        bm = am * (1.0 - am * am * (1.0 + (3.0 * d + 2.0 * e) / u))
        # tau = [1.0] identically: af = 1 / (1 + u), bf = 0 -> a = am, adot = bm + u / (1 + u)^2
        a = am
        adot = bm + u / ((1.0 + u) ** 2)
        t = x / sm
        h = hp = hpp = 0.0
        if prior is not None:
            U_p, frac = prior
            s = U_p * t
            rt = math.sqrt((1.0 - s) ** 2 + 4.0 * frac * s)
            h = 2.0 * frac * s / (rt + 1.0 - s)
            hp = 0.5 * U_p * (1.0 + (s - 1.0 + 2.0 * frac) / rt)
            hpp = 2.0 * frac * (1.0 - frac) * U_p * U_p / (rt ** 3)
        eq = c * u - a * (1.0 + c * u + h - hp * t)
        if not details:
            return eq
        curv = c * u * (1.0 - a - adot / a) / (a * a * t ** 3) + hpp / t
        lim = (1.0 + c * u + h) / t - c * float(m.mean())
        width = math.copysign(abs(0.5 * curv) ** (1.0 / 3.0), curv) * (n_eff ** (-2.0 / 3.0))
        thresh = lim + width * ((1.5 * math.log(max(n_eff, 2.0))) ** (2.0 / 3.0))
        return (thresh, lim, width, t), {"odds": u, "saddle_residual": eq / a}

    hi = math.sqrt(n_eff) / (1.0 + math.sqrt(n_eff))
    hi = 0.5 * (1.0 + hi)
    x_root = brentq(_eval, 0.0, hi, xtol=np.finfo(float).tiny)
    return _eval(x_root, details=True)


def _solve_rowshape_scale(lib, a: np.ndarray, d_eff: float) -> Tuple[float, int]:
    ac = np.ascontiguousarray(a, dtype=np.float64)
    upper = math.sqrt(d_eff)
    amax = float(ac.max())
    z = min((upper / (1.0 + upper)) / amax, math.sqrt(d_eff / float(ac @ ac)))
    work = np.empty(2, dtype=np.float64)
    lower = 0.0
    higher = (upper / (1.0 + upper)) / amax
    k = 0
    eps = np.finfo(float).eps
    while True:
        lib.intaglio_aj2_odds(len(ac), z, *_ptr(ac, work))
        k += 1
        f_v, m3 = float(work[0]), float(work[1])
        next_z = z * (1.0 - (f_v - d_eff) / (2.0 * (f_v + m3)))
        if abs(f_v - d_eff) <= eps * (d_eff + 2.0 * (f_v + m3)) or z == next_z:
            break
        if f_v > d_eff:
            higher = min(higher, z)
        else:
            lower = max(lower, z)
        if np.nextafter(lower, math.inf) >= higher:
            break
        z = next_z if (lower < next_z < higher) else (0.5 * (lower + higher))
    return z, k


def _design_Q(d: np.ndarray, s: np.ndarray, batch: Optional[np.ndarray]) -> np.ndarray:
    if batch is not None:
        _, g = np.unique(batch, return_inverse=True)
        cols = np.eye(int(g.max()) + 1, dtype=np.float64)[g]
    else:
        cols = np.ones((len(d), 1), dtype=np.float64)
    return la.orth(cols * (d * s)[:, None])


def _gc_projection(
    lib,
    Y: sp.csr_matrix,
    C: sp.csr_matrix,
    J: np.ndarray,
    H: np.ndarray,
    w: np.ndarray,
    d_row: np.ndarray,
    t_saddle: float,
    cov: Dict[str, Any],
    total: np.ndarray,
    variance: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    p = len(w)
    g = cov.get("gc")
    if g is None or t_saddle <= 0.0:
        return np.empty((p, 0), dtype=np.float64), {"rank": 0, "observed": False}
    g = np.asarray(g, dtype=np.float64)
    width = np.asarray(cov["width"], dtype=np.float64)
    if g.shape != (p,) or not np.isfinite(g).all() or float(g.min()) < 0.0 or float(g.max()) > 1.0:
        return np.empty((p, 0), dtype=np.float64), {"rank": 0, "observed": False}
    resolution = max(1, int(round(float(np.average(width, weights=np.maximum(total, 1e-12))))))
    _, codes = np.unique(np.rint(g * resolution), return_inverse=True)
    a = total * w
    den = np.sqrt(np.bincount(codes, weights=a * a))
    m = len(den)
    q = np.divide(a, den[codes], out=np.zeros_like(a), where=den[codes] > 0.0)
    h_vec = den / max(float(la.norm(den)), 1e-30)
    R_sp = sp.csr_matrix((q, codes, np.arange(p + 1, dtype=np.int32)), shape=(p, m))
    V = (Y @ R_sp).toarray() - J @ (R_sp.T @ H).T
    V -= np.outer(V @ h_vec, h_vec)
    b = np.bincount(codes, weights=q * q * variance)
    v = b * h_vec
    base_m = np.diag(b) + np.outer(h_vec, h_vec) * float(h_vec @ v) - np.outer(h_vec, v) - np.outer(v, h_vec)
    ev, P_mat = la.eigh(V.T @ V - base_m)
    cut = 1.0 / t_saddle
    top = ev > cut
    if not np.any(top):
        return np.empty((p, 0), dtype=np.float64), {"rank": 0, "observed": True}
    selected = q[:, None] * P_mat[:, top][codes]
    # Depth-slope extension (response.extend(..., 'slope'))
    df = np.diff(C.indptr)
    n = Y.shape[0]
    df_grid = np.arange(n + 1, dtype=np.float64)
    p_df = (df_grid + 0.5) / (float(n) + 1.0)
    z_df = -np.log1p(-p_df)
    D_mat = np.column_stack((np.ones_like(z_df), z_df * (1.0 - p_df) / p_df))
    k_d = D_mat.shape[1]
    q_s = selected.shape[1]
    C_g = np.empty((k_d * q_s, k_d * q_s), dtype=np.float64)
    for i in range(q_s):
        for j in range(i + 1):
            wt = np.bincount(df, weights=selected[:, i] * selected[:, j], minlength=n + 1)
            blk = D_mat.T @ (wt[:, None] * D_mat)
            C_g[i * k_d : (i + 1) * k_d, j * k_d : (j + 1) * k_d] = blk
            C_g[j * k_d : (j + 1) * k_d, i * k_d : (i + 1) * k_d] = blk.T
    ev_c, U_c = la.eigh(C_g)
    ok_c = ev_c > np.finfo(float).eps * len(C_g) * max(float(ev_c[-1]), 1e-30)
    U_c = U_c[:, ok_c] / np.sqrt(ev_c[ok_c])
    out = np.zeros((p, int(ok_c.sum())), dtype=np.float64)
    for i in range(q_s):
        out += selected[:, i, None] * (D_mat @ U_c[i * k_d : (i + 1) * k_d])[df]
    wv, Vv = la.eigh(out.T @ out)
    out = out @ ((Vv / np.sqrt(np.maximum(wv, 1e-30))) @ Vv.T)
    return out, {"rank": int(top.sum()), "interaction_rank": int(ok_c.sum()), "observed": True}


class _SpectralBase:
    """Conditional hollow Wishart cell operator with censoring, composition & GC projections."""

    def __init__(self, lib, X: sp.csr_matrix, Y: sp.csr_matrix, C: sp.csr_matrix, cov: Dict[str, Any]):
        self.lib = lib
        self.n = n = Y.shape[0]
        self.Y = Y
        self.C = C
        self.calls = 0
        self.info: Dict[str, Any] = {}

        p = X.shape[1]
        m_col = np.empty(p, dtype=np.float64)
        q_col = np.empty(p, dtype=np.float64)
        self.N_tot = N_tot = np.empty(n, dtype=np.float64)
        lib.intaglio_aj2_col_stats(n, p, *_csr_ptrs(X), *_ptr(m_col, q_col, N_tot))
        inv_m = np.divide(1.0, m_col, out=np.zeros_like(m_col), where=m_col > 0.0)
        self.w = w = np.sqrt(np.divide(np.maximum(0.0, 1.0 - inv_m), q_col, out=np.zeros_like(q_col), where=q_col > 0.0))

        self.d = np.diff(Y.indptr).astype(np.float64)
        _, r2 = _rowsums(lib, Y, w * w)
        self.relative_square = _m24(lib, Y)[0]
        rz = float(r2 @ ((np.sqrt(N_tot) / np.maximum(self.d, 1.0)) ** 2))
        if rz <= 0.0 or float(N_tot.min()) <= 0.0 or float(self.d.min()) <= 0.0:
            self.info["degenerate"] = "zero row support or energy"
            return
        scale = math.sqrt(float(n) / rz)
        self.s = s = scale * (np.sqrt(N_tot) / self.d)
        self.Q = Q = _design_Q(self.d, s, cov.get("batch"))
        self.ne = float(n - Q.shape[1])
        if self.ne <= 0.0:
            self.info["degenerate"] = "zero residual design dimension"
            return

        L, F, occ_info, rem_basis = _censoring_field(lib, X, Y, C, w, s * self.d, Q, N_tot=N_tot, m_col=m_col)
        totals = _mm_f64(lib, C, np.ones((n, 1)))[:, 0] if cov.get("gc") is not None else None
        _weighted_inplace(lib, Y, s, w)
        _weighted_inplace(lib, C, w, s)

        self.mass = np.empty(p, dtype=np.float64)
        self.pair_mass = np.empty(p, dtype=np.float64)
        rc = lib.intaglio_aj2_bp_pairs(p, int(C.indptr.ctypes.data), int(C.data.ctypes.data), *_ptr(self.mass, self.pair_mass))
        if rc != 0:
            raise RuntimeError("intaglio_aj2_bp_pairs failed.")

        self.QY = M = _mm_f64(lib, C, Q)
        self.J = np.column_stack([Q, L])
        self.H = np.column_stack([M, F])
        self.pk = _Collision(lib, C)

        var = self._moments()
        if self.info.get("degenerate"):
            return

        # Complete rank-1 feature composition projection
        m_comp = (m_col * w) if rem_basis is None else rem_basis.sum(axis=1)
        sz_c = float(la.norm(m_comp))
        self.R = np.empty((p, 0), dtype=np.float64)
        if sz_c > 0.0:
            R1 = (m_comp / sz_c)[:, None]
            G1 = _mm_f64(lib, Y, R1) - self.J @ (self.H.T @ R1)
            self.R = R1
            self.J = np.column_stack([self.J, G1])
            self.H = np.column_stack([self.H, R1])
            var = self._moments()
            if self.info.get("degenerate"):
                return

        # Optional GC projection
        R_gc, gc_info = _gc_projection(lib, Y, C, self.J, self.H, w, self.d, self.info["t"], cov, totals, var)
        if R_gc.shape[1] > 0:
            R_gc = la.orth(R_gc - self.R @ (self.R.T @ R_gc))
            if R_gc.shape[1] > 0:
                G_gc = _mm_f64(lib, Y, R_gc) - self.J @ (self.H.T @ R_gc)
                self.J = np.column_stack([self.J, G_gc])
                self.H = np.column_stack([self.H, R_gc])
                self.R = np.column_stack([self.R, R_gc])
                self._moments()
        self.info["occupancy"] = occ_info
        self.info["gc"] = gc_info

    def _moments(self) -> np.ndarray:
        J, H, Q = self.J, self.H, self.Q
        K = _mm_f64(self.lib, self.C, J)
        G = _mm_f64(self.lib, self.Y, H)
        self.YH = G
        self.HH = H.T @ H
        self.JJ = J.T @ J
        res = _m24(self.lib, self.Y)[0] + np.einsum("ij,ij->i", J, J @ self.HH - 2.0 * G)
        d_hh = np.sqrt(np.maximum(np.diag(self.HH), 0.0))
        Jc = np.ascontiguousarray(J, dtype=np.float64)
        Hc = np.ascontiguousarray(H, dtype=np.float64)
        self.lib.intaglio_aj2_refresh(self.Y.shape[0], self.Y.shape[1], J.shape[1], *_csr_ptrs(self.Y), *_ptr(Jc, Hc, d_hh, res))
        lev = _norm_rows(Q)
        self.diag = np.divide(res, 1.0 - lev, out=np.zeros_like(lev), where=lev < 1.0 - np.finfo(float).eps)

        a = self.mass + np.einsum("ij,ij->i", H, H @ self.JJ - 2.0 * K)
        d_jj = np.sqrt(np.maximum(np.diag(self.JJ), 0.0))
        self.lib.intaglio_aj2_refresh(self.C.shape[0], self.C.shape[1], H.shape[1], *_csr_ptrs(self.C), *_ptr(Hc, Jc, d_jj, a))
        self.share = np.divide(a, self.mass, out=np.zeros_like(a), where=self.mass > 0.0)
        self.atoms = np.where(self.mass > 0.0, self.share * np.sqrt(self.pair_mass), a)
        m_pos = self.atoms[self.atoms > 0.0]
        if len(m_pos) < 2 or float(a.sum()) <= np.finfo(float).eps * self.n:
            self.info["degenerate"] = "insufficient cross-feature residual energy"
            return a
        vals, extra = _phase_edge(m_pos, self.ne)
        self.info.update(zip(("threshold", "edge", "tw", "t"), vals))
        self.info["active_atoms"] = int(len(m_pos))
        self.info["saddle"] = extra
        return a

    def apply(self, U: np.ndarray) -> np.ndarray:
        V = _subtract_Q(self.Q, U)
        z = self.J.T @ V
        K = self.pk.dot(V) - self.YH @ z - self.J @ (self.YH.T @ V - self.HH @ z)
        self.calls += 1
        return _subtract_Q(self.Q, K - self.diag[:, None] * V)


class _BalancedPriorOp:
    """Analytical RowShape-balanced operator with log-depth free prior deformation."""

    def __init__(self, lib, base: _SpectralBase, cov: Dict[str, Any], X: sp.csr_matrix):
        self.base = base
        self.n = base.n
        omega = 1.0 - _norm_rows(base.Q)
        omega[base.s == 0.0] = 0.0
        self.ne = float(omega.sum())
        m_pos = base.atoms[base.atoms > 0.0]
        z_scale, _ = _solve_rowshape_scale(lib, m_pos, self.ne)
        t_vec = np.where(omega > 0.0, z_scale, 0.0)
        self.T = np.sqrt(t_vec)
        self.Q = la.orth(self.T[:, None] * base.Q)
        self.diag = t_vec * base.diag
        self.s = base.s * self.T
        self.d = base.d
        self.atoms = m_pos * z_scale
        self.exposure_noise = float((self.s * self.s) @ base.relative_square)
        vals, _ = _phase_edge(self.atoms, self.ne)
        self.info = base.info.copy()
        self.info.update(zip(("threshold", "edge", "tw", "t"), vals))

        # Centered within-batch log-depth prior vector b
        a_exp = self.d * self.s
        unit = base.N_tot
        logd = np.log(unit, out=np.zeros_like(a_exp), where=unit > 0.0)
        batch = cov.get("batch")
        blocks = np.zeros(self.n, dtype=np.int64) if batch is None else np.unique(batch, return_inverse=True)[1]
        raw = np.zeros_like(a_exp)
        for code in np.unique(blocks):
            ok = (blocks == code) & (a_exp > 0.0)
            if not np.any(ok):
                continue
            v = logd[ok] - float(logd[ok].min())
            raw[ok] = a_exp[ok] * (v - float(np.average(v, weights=a_exp[ok] ** 2)))
        raw = _subtract_Q(self.Q, raw)
        energy = float(raw @ raw)
        if energy > 0.0 and self.info["t"] > 0.0:
            self.b = raw / math.sqrt(energy)
            self.amplitude = (energy / (energy + self.exposure_noise)) / float(self.info["t"])
            vals_p, _ = _phase_edge(self.atoms, self.ne, prior=(self.amplitude, 1.0 / self.ne))
            self.info.update(zip(("threshold", "edge", "tw", "t"), vals_p))
        else:
            self.b = np.zeros_like(raw)
            self.amplitude = 0.0
        self.info["prior"] = float(self.amplitude)

    def response(self, U: np.ndarray) -> np.ndarray:
        V = self.T[:, None] * _subtract_Q(self.Q, U)
        return _subtract_Q(self.Q, self.T[:, None] * self.base.apply(V))

    def apply(self, U: np.ndarray) -> np.ndarray:
        R = _subtract_Q(self.Q, U)
        out = _subtract_Q(self.Q, self.T[:, None] * self.base.apply(self.T[:, None] * R))
        if self.amplitude > 0.0:
            out = out + self.b[:, None] * (self.amplitude * (self.b @ U))
        return out


# ---------------------------------------------------------------------------
# 5. Genomic-Horizon Signed Null Edge (Gate-2 Fix 2) & Lanczos Solver
# ---------------------------------------------------------------------------
def _orth_dgs(B: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Double Gram-Schmidt orthogonalization of y against Fortran-order B (n, m)."""
    u1 = B.T @ y
    alpha = float(u1[-1])
    y -= B @ u1
    u2 = B.T @ y
    y -= B @ u2
    return alpha, float(la.norm(y))


def _leading_eig(apply_fn, Q: np.ndarray, n: int, seed: int, width: float, resolution: int) -> Dict[str, Any]:
    if n <= 256:
        H = apply_fn(np.eye(n, dtype=np.float64))
        H = 0.5 * (H + H.T)
        ev_top = float(la.eigvalsh(H, subset_by_index=(n - 1, n - 1))[0])
        return {"root": ev_top, "steps": n, "converged": True, "exact_dense": True}
    rng = np.random.default_rng(seed)
    q = _subtract_Q(Q, rng.standard_normal(n))
    nq = float(la.norm(q))
    if nq <= 0.0:
        return {"root": 0.0, "steps": 0, "converged": True}
    q /= nq
    min_steps = min(n, max(resolution, 24))
    B = np.empty((n, min(n, max(2, min_steps))), order="F", dtype=np.float64)
    diag: List[float] = []
    off: List[float] = []
    v = 0.0
    prev_v = -math.inf
    consec = 0
    did_conv = False
    for j in range(n):
        if j == B.shape[1]:
            prev = B
            B = np.empty((n, min(n, 2 * j)), order="F", dtype=np.float64)
            B[:, :j] = prev
            del prev
        B[:, j] = q
        J = B[:, : j + 1]
        y = apply_fn(q[:, None]).ravel()
        alpha, b = _orth_dgs(J, y)
        diag.append(alpha)
        over = (j + 1 == n) or (b <= np.finfo(float).eps * max(1.0, abs(alpha)))
        if over or (j + 1 >= min_steps):
            ev, U_t = la.eigh_tridiagonal(diag, off, select="i", select_range=(j, j))
            v = float(ev[0])
            residual = abs(b * float(U_t[-1, 0]))
            tol = max(width / math.sqrt(n), np.finfo(np.float32).eps * abs(v))
            if over:
                did_conv = True
                break
            if residual <= tol and abs(v - prev_v) <= tol:
                consec += 1
                if consec >= 2:
                    did_conv = True
                    break
            else:
                consec = 0
            prev_v = v
        q = y / b
        off.append(b)
    return {"root": v, "steps": len(diag), "converged": did_conv}


def _signed_horizon_edge(
    lib,
    prior: _BalancedPriorOp,
    hashes: np.ndarray,
    cov: Dict[str, Any],
    seed: int,
    horizon_bp: Optional[int] = None,
) -> Dict[str, Any]:
    """Random-phase genomic-horizon-capped signed block null edge (Gate-2 Fix 2)."""
    t0 = time.perf_counter()
    base = prior.base
    n, f = base.Y.shape
    mass_c = _m24(lib, base.C)[0]
    q_proj = np.sum(base.QY * base.QY, axis=1)
    c_val = np.divide(q_proj, mass_c, out=np.zeros(f), where=mass_c > 0.0)
    order = _coord_order(cov).astype(np.int32)
    p_sites = int(order.max()) + 1
    chrom_codes = np.unique(np.asarray(cov["chrom"]), return_inverse=True)[1].astype(np.int32)
    chrom = np.empty(p_sites, dtype=np.int32)
    chrom[order] = chrom_codes
    st_f = np.asarray(cov["start"], dtype=np.int64)
    wi_f = np.asarray(cov["width"], dtype=np.int64)
    H_bp = int(horizon_bp) if horizon_bp is not None else max(32768, int(32 * np.median(wi_f)))
    site_pos = np.empty(p_sites, dtype=np.int64)
    site_pos[order] = st_f

    parts = np.r_[0, np.flatnonzero(np.diff(chrom)) + 1, p_sites].astype(np.int32)
    max_k_h = 1
    for a0, b0 in zip(parts, parts[1:]):
        ps = site_pos[a0:b0]
        if len(ps) > 1:
            r_idx = np.searchsorted(ps, ps + H_bp, side="right")
            max_k_h = max(max_k_h, int(np.max(r_idx - np.arange(len(ps)))))

    v_r = np.sqrt(c_val) / (1.0 + c_val)
    a_r = np.divide(v_r, np.sqrt(mass_c), out=np.zeros_like(v_r), where=mass_c > 0.0)
    g_r = v_r * v_r * np.maximum(0.0, 1.0 - c_val)
    B_qy = np.ascontiguousarray(base.QY, dtype=np.float64)
    idx_ord = np.argsort(order, kind="stable").astype(np.int32)
    ptr_ord = np.r_[0, np.bincount(order).cumsum()].astype(np.int32)
    lengths = np.diff(parts).astype(np.int64)
    k_cap = max(2, min(int(lengths.max()), max_k_h))
    widths = [1 << i for i in range((k_cap - 1).bit_length() + 1) if (1 << i) <= k_cap] or [1]

    best = -math.inf
    found = False
    for k_w in widths:
        work = np.zeros(6, dtype=np.int64)
        r_out = np.zeros(5, dtype=np.float64)
        err = lib.intaglio_aj2_translated(
            n, B_qy.shape[1], len(parts) - 1, k_w,
            *_ptr(parts, ptr_ord, idx_ord), *_csr_ptrs(base.C), *_ptr(a_r, B_qy, g_r, work, r_out),
        )
        if err != 0:
            raise RuntimeError(f"intaglio_aj2_translated failed with code {err}.")
        if work[1] > 0 and r_out[1] > best:
            best = float(r_out[1])
            found = True
        if best >= 1.0:
            break
    ratio = best if found else 0.0
    rho = min(1.0, max(0.0, ratio))
    q_w = np.divide(c_val, c_val + rho, out=np.zeros_like(c_val), where=c_val > 0.0)
    prob = np.bincount(order, weights=q_w)
    z_pos = np.empty(p_sites, dtype=np.float64)
    for i0, j0 in zip(parts, parts[1:]):
        ps = site_pos[i0:j0]
        pr = prob[i0:j0]
        z_pos[i0] = 0.5 * pr[0]
        if len(ps) > 1:
            d_bp = np.maximum(ps[1:] - ps[:-1], 0).astype(np.float64) / float(H_bp)
            d_pr = 0.5 * (pr[:-1] + pr[1:])
            z_pos[i0 + 1 : j0] = z_pos[i0] + np.cumsum(np.maximum(d_pr, d_bp))

    d_info = prior.info
    width = float(d_info["tw"])
    pad = math.sqrt(2.0) * 3.5 * width
    denom_s = max(float(d_info["edge"]) + max(0.0, float(prior.diag.max())), 1e-12)
    arg_s = max(1.0 + 1e-12, 1.0 + 2.0 * max(pad, 1e-12) / denom_s)
    steps = max(2, min(n, int(math.ceil(math.acosh(math.sqrt(max(n, 2))) / math.acosh(arg_s)))))
    row_mass = _rowsums(lib, base.Y, base.share)[1]
    Q0 = base.Q
    lev0 = _norm_rows(Q0)
    share_c = np.ascontiguousarray(base.share, dtype=np.float64)

    roots_signed: List[float] = []
    v_draw = np.empty_like(base.C.data)
    for j_draw in range(4):
        phase = j_draw / 4.0
        nonce = int(seed + 17 + 99991 * j_draw)
        m_blk = np.floor(z_pos + phase).astype(np.int64)
        changes = (chrom[1:] != chrom[:-1]) | (m_blk[1:] != m_blk[:-1])
        h_blk = np.ascontiguousarray(np.cumsum(np.r_[False, changes], dtype=np.int32)[order], dtype=np.int32)

        lib.intaglio_aj2_draw(f, *_csr_ptrs(base.C), *_ptr(hashes, h_blk), nonce, int(v_draw.ctypes.data))
        C_s = _make_csr_i64(v_draw, base.C.indices, base.C.indptr, base.C.shape)
        pk_s = _Collision(lib, C_s, ix=base.pk.ix, sptr=base.pk.sptr, tmp=base.pk.tmp)
        pk_s.one = share_c
        pk_s._has_w = True
        R0 = np.column_stack([pk_s.one_col(col) for col in Q0.T])
        v0 = row_mass + np.einsum("ij,ij->i", Q0, Q0 @ (Q0.T @ R0) - 2.0 * R0)
        D_s = np.divide(v0, 1.0 - lev0, out=np.zeros_like(v0), where=lev0 < 1.0 - np.finfo(float).eps)

        def _apply_s(U_in: np.ndarray) -> np.ndarray:
            Rm = _subtract_Q(prior.Q, U_in)
            Vm = _subtract_Q(Q0, prior.T[:, None] * Rm)
            Gm = np.column_stack([pk_s.one_col(col) for col in Vm.T])
            Hm = _subtract_Q(Q0, Gm - D_s[:, None] * Vm)
            out = _subtract_Q(prior.Q, prior.T[:, None] * Hm)
            if prior.amplitude > 0.0:
                out = out + prior.b[:, None] * (prior.amplitude * (prior.b @ U_in))
            return out

        rec = _leading_eig(_apply_s, prior.Q, n, int(seed + 7919 + 104729 * j_draw), width, steps)
        roots_signed.append(float(rec["root"]))
        del C_s, pk_s
    del v_draw

    edge = max(roots_signed)
    threshold = edge + pad
    d_info["edge"] = edge
    d_info["threshold"] = threshold
    d_info["companion"] = {"ratio": ratio, "allowance": rho, "k_cap": k_cap, "H_bp": H_bp}
    d_info["signed_roots"] = roots_signed
    d_info["signed_s"] = time.perf_counter() - t0
    return d_info["companion"]


def _lanczos_above_edge(op: _BalancedPriorOp, seed: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    n = op.n
    d = op.info
    t_thr = float(d["threshold"])
    width = float(d["tw"])
    lower = -max(0.0, float(op.diag.max()))
    margin = t_thr - float(d["edge"])
    if width <= 0.0 or t_thr <= 0.0 or n < 2 or margin <= 0.0:
        return np.empty(0), np.empty((n, 0)), {"steps": 0, "rank": 0}
    resolution = max(2, int(math.ceil(math.acosh(math.sqrt(n)) / math.acosh(1.0 + 2.0 * margin / max(float(d["edge"]) - lower, 1e-12)))))
    init = min(n, max(2, 2 * resolution))
    Q_buf = np.empty((n, init), order="F", dtype=np.float64)
    alpha: List[float] = []
    beta: List[float] = []
    q = _subtract_Q(op.Q, np.random.default_rng(seed).standard_normal(n))
    nq = float(la.norm(q))
    if nq <= 0.0:
        return np.empty(0), np.empty((n, 0)), {"steps": 0, "rank": 0}
    q /= nq
    check = resolution
    ev = np.empty(0)
    V = np.empty((0, 0))
    above = 0
    size = 0
    for j in range(n):
        if Q_buf.shape[1] <= j:
            tmp = np.empty((n, min(2 * j, n)), order="F", dtype=np.float64)
            tmp[:, :j] = Q_buf
            Q_buf = tmp
        Q_buf[:, j] = q
        B = Q_buf[:, : j + 1]
        y = op.apply(q[:, None]).ravel()
        coef, b = _orth_dgs(B, y)
        alpha.append(coef)
        size = j + 1
        finished = (size == n) or (b < np.finfo(float).eps * max(1.0, abs(coef)))
        if finished or size >= check:
            ev, V = la.eigh_tridiagonal(alpha, beta)
            above = int(np.sum(ev > t_thr))
            rho_r = b * np.abs(V[-1, ::-1])
            tail = float(np.max(rho_r[: above + 1], initial=0.0))
            tol = max(width / math.sqrt(n), np.finfo(np.float32).eps * abs(float(ev[-1])))
            if finished or (size - above >= resolution and tail <= tol):
                break
            check = max(size + int(math.ceil(math.log2(n))), resolution + above)
        beta.append(b)
        q = y / b
    vals = ev[::-1]
    U = Q_buf[:, :size] @ V[:, ::-1][:, :above]
    return vals[:above], U, {"steps": size, "rank": above, "eigenvalues_raw": vals[: above + 1]}


# ---------------------------------------------------------------------------
# 6. Readout (Batch Alignment / Intercept + Polar Unit-Sphere Geometry)
# ---------------------------------------------------------------------------
def _polar_geometry(X: np.ndarray, a: np.ndarray, k_eff: float) -> np.ndarray:
    n, k = X.shape
    if k == 0:
        return np.empty((n, 0), dtype=np.float64)
    q = _norm_rows(X)
    rad = np.sqrt(q)
    ok = rad > 0.0
    aa = float(a @ a)
    e = (a * a) * (float(q.sum()) / aa if (aa > 0.0 and np.any(ok)) else 0.0)
    phi = 0.5 * np.arctan2(2.0 * math.sqrt(max(k_eff, 1e-12)) * rad * np.sqrt(np.maximum(e, 0.0)), e - q)
    direction = np.divide(X, rad[:, None], out=np.zeros_like(X), where=ok[:, None])
    return np.column_stack((direction * np.cos(phi)[:, None], direction * np.sin(phi)[:, None]))


def _fit_component(
    lib,
    X: sp.csr_matrix,
    Y: sp.csr_matrix,
    C: sp.csr_matrix,
    cov: Dict[str, Any],
    seed: int,
    horizon_bp: Optional[int],
    max_rank: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    if Y.shape[0] < 3 or Y.shape[1] < 2:
        return np.empty((Y.shape[0], 0), dtype=np.float64), {"degenerate": True, "rank": 0, "columns": 0, "eigen": np.empty(0), "threshold": 0.0}
    hashes = _content_hashes(lib, Y, cov)
    base = _SpectralBase(lib, X, Y, C, cov)
    if base.info.get("degenerate") or (Y.shape[0] - base.Q.shape[1]) <= 1:
        return np.empty((Y.shape[0], 0), dtype=np.float64), {**base.info, "rank": 0, "columns": 0, "eigen": np.empty(0), "threshold": 0.0}
    op = _BalancedPriorOp(lib, base, cov, X)
    if float(op.info.get("tw", 0.0)) <= 0.0 or not math.isfinite(float(op.info.get("edge", 0.0))):
        return np.empty((Y.shape[0], 0), dtype=np.float64), {**op.info, "rank": 0, "columns": 0, "eigen": np.empty(0), "threshold": 0.0}
    _signed_horizon_edge(lib, op, hashes, cov, seed, horizon_bp=horizon_bp)
    roots, U, cert = _lanczos_above_edge(op, seed)
    if max_rank is not None and max_rank >= 0 and len(roots) > int(max_rank):
        roots = roots[: int(max_rank)]
        U = U[:, : int(max_rank)]
    if len(roots) == 0:
        return np.empty((Y.shape[0], 0), dtype=np.float64), {
            **op.info, "rank": 0, "columns": 0, "eigen": np.empty(0), "certificate": cert,
        }
    t_thr = float(op.info["threshold"])
    mu = float(np.mean((op.T * op.T) * base.diag))
    var = float((op.atoms @ op.atoms) / op.ne)
    b_sig = roots - (t_thr * t_thr) / roots
    null_sc = (mu ** 3) / max(var, 1e-30)
    quantum = float(b_sig @ b_sig) / max(float(b_sig.sum()), 1e-30)
    scale = null_sc + quantum
    weight = scale * np.log1p(b_sig / max(scale, 1e-30))
    k_eff = float((weight.sum() ** 2) / max(float(weight @ weight), 1e-30))
    gain = np.sqrt(weight) / roots
    X_resp = op.response(U) * gain
    a_exp = op.d * op.s
    aa = float(a_exp @ a_exp)
    if aa > 0.0:
        a_exp = a_exp * math.sqrt(float(len(a_exp)) / aa)
    groups = cov.get("batch")
    if groups is not None and len(np.unique(groups)) > 1:
        V = op.T[:, None] * _subtract_Q(op.Q, U)
        q_dim = base.Q.shape[1]
        M_b = base.YH[:, :q_dim].T @ V - base.HH[:q_dim, :] @ (base.J.T @ V)
        R_b = op.T[:, None] * (base.Q @ M_b)
        if float(a_exp @ a_exp) > 0.0:
            R_b -= np.outer(a_exp, (a_exp @ R_b) / float(a_exp @ a_exp))
        # Restore raw batch intercept (preserving within-batch geometry without covariance distortion)
        X_resp = X_resp + (R_b * gain)
    Z = _polar_geometry(X_resp, a_exp, k_eff)
    return Z, {
        **op.info,
        "rank": int(len(roots)),
        "columns": int(Z.shape[1]),
        "eigen": roots,
        "raw_response": X_resp,
        "sigma_bio": b_sig,
        "k_eff": k_eff,
        "certificate": cert,
    }


def fit_aj2_embedding(
    X_in: Any,
    chrom: np.ndarray,
    start: np.ndarray,
    width: np.ndarray,
    gc: Optional[np.ndarray] = None,
    batch: Optional[np.ndarray] = None,
    horizon_bp: Optional[int] = None,
    max_rank: Optional[int] = None,
    seed: int = 0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run the complete INTAGLIO v0.7.0 conditional spectral core on a raw integer count matrix."""
    t0 = time.perf_counter()
    lib = _require_lib()
    X = _validate_and_canonicalize(X_in)
    n, p = X.shape
    cov: Dict[str, Any] = {
        "chrom": np.asarray(chrom),
        "start": np.asarray(start, dtype=np.int64),
        "width": np.asarray(width, dtype=np.int64),
        "gc": None if gc is None else np.asarray(gc, dtype=np.float64),
        "batch": None if batch is None else np.asarray(batch),
    }
    if len(cov["chrom"]) != p or len(cov["start"]) != p or len(cov["width"]) != p:
        raise ValueError("Feature coordinate arrays (chrom, start, width) must match X.shape[1].")
    if cov["batch"] is not None and len(cov["batch"]) != n:
        raise ValueError("batch array length must match X.shape[0].")

    group, src, dedup_info = _dedup_exact_rows(X, cov["batch"])
    same = len(src) == n
    if same:
        X_q = X
    else:
        X_q = X[src].tocsr()
        X_q.indptr = np.ascontiguousarray(X_q.indptr, dtype=np.int64)
        X_q.indices = np.ascontiguousarray(X_q.indices, dtype=np.int32)
        X_q.data = np.ascontiguousarray(X_q.data, dtype=np.float32)
        X_q.has_canonical_format = True
    if not X_q.has_canonical_format:
        X_q.sort_indices()
    cov_q = dict(cov)
    if cov_q["batch"] is not None:
        cov_q["batch"] = cov_q["batch"][src]

    Y_all, C_all = _measure_units(lib, X_q)
    subsets = _support_factors(lib, Y_all, C_all)
    n_q = X_q.shape[0]
    single_full = (len(subsets) == 1 and len(subsets[0]) == n_q)
    if not single_full:
        # Release Y_all and C_all BEFORE building per-component X0, Y0, C0 (saves 4-8 GB peak RSS on multi-component atlases!)
        del Y_all, C_all
    parts: List[Tuple[np.ndarray, np.ndarray, Dict[str, Any]]] = []
    p_q = X_q.shape[1]
    for idx in subsets:
        if single_full:
            X0, Y0, C0, c0 = X_q, Y_all, C_all, cov_q
            del Y_all, C_all
        else:
            idx_i32 = np.ascontiguousarray(idx, dtype=np.int32)
            # Determine active feature columns strictly in rows idx_i32 without copying X_q[idx] twice!
            col_hit = np.zeros(p_q, dtype=bool)
            rp_q = X_q.indptr
            ri_q = X_q.indices
            for r_id in idx_i32:
                s0_r, s1_r = int(rp_q[r_id]), int(rp_q[r_id + 1])
                if s1_r > s0_r:
                    col_hit[ri_q[s0_r:s1_r]] = True
            keys = np.flatnonzero(col_hit)
            col_remap = np.full(p_q, -1, dtype=np.int32)
            col_remap[keys] = np.arange(keys.size, dtype=np.int32)
            rp_0 = np.empty(idx_i32.size + 1, dtype=np.int64)
            lib.intaglio_aj2_submatrix_count(
                idx_i32.size, int(idx_i32.ctypes.data),
                int(X_q.indptr.ctypes.data), int(X_q.indices.ctypes.data),
                int(col_remap.ctypes.data), int(rp_0.ctypes.data),
            )
            nnz_0 = int(rp_0[idx_i32.size])
            ri_0 = np.empty(nnz_0, dtype=np.int32)
            rx_0 = np.empty(nnz_0, dtype=np.float32)
            lib.intaglio_aj2_submatrix_fill(
                idx_i32.size, int(idx_i32.ctypes.data),
                int(X_q.indptr.ctypes.data), int(X_q.indices.ctypes.data), int(X_q.data.ctypes.data),
                int(col_remap.ctypes.data), 0,
                int(rp_0.ctypes.data), int(ri_0.ctypes.data), int(rx_0.ctypes.data),
            )
            X0 = _make_csr_i64(rx_0, ri_0, rp_0, (idx_i32.size, keys.size))
            del col_hit, col_remap
            Y0, C0 = _measure_units(lib, X0)
            c0 = {
                "chrom": cov_q["chrom"][keys],
                "start": cov_q["start"][keys],
                "width": cov_q["width"][keys],
                "gc": None if cov_q["gc"] is None else cov_q["gc"][keys],
                "batch": None if cov_q["batch"] is None else cov_q["batch"][idx],
            }
        Z_sub, info_sub = _fit_component(lib, X0, Y0, C0, c0, seed, horizon_bp, max_rank=max_rank)
        if "raw_response" in info_sub:
            del info_sub["raw_response"]
        parts.append((idx, Z_sub, info_sub))
        del X0, Y0, C0

    # Inter-block significance test directly on the fitted blocks (`subsets` from _support_factors).
    # Fast-path: when len(subsets) <= 1 there is <= 1 fitted block (zero extra work or RAM on connected atlases!).
    row_bcomp = np.full(n_q, -1, dtype=np.int32)
    bcomp_subsets: List[np.ndarray] = subsets
    big_bcomps: List[int] = []
    k_inter = 0
    if len(subsets) >= 2:
        n_bcomp = len(subsets)
        for bi, idx_b in enumerate(subsets):
            row_bcomp[idx_b] = bi
        cid_all = row_bcomp if same else row_bcomp[group]
        valid_m = cid_all >= 0
        # Assign each feature to its majority block (by incidence count across valid cells) to count true
        # cross-block incidences k_cross cleanly — handles 0, 1 (stray bridge), or few stray reads smoothly!
        nnz_row = np.diff(X.indptr).astype(np.float64)
        E_tot = float(nnz_row[valid_m].sum())
        orig_bcomp_counts = np.bincount(cid_all[valid_m], minlength=n_bcomp)
        bcomp_edges = np.bincount(cid_all[valid_m], weights=nnz_row[valid_m], minlength=n_bcomp)
        n_valid = int(np.count_nonzero(valid_m))

        # Per-block feature incidence counts strictly over valid_m rows (sum(col_tot_valid) == E_tot identically;
        # exact ties remain unowned (-1) for strict permutation invariance!).
        col_tot_valid = np.zeros(p, dtype=np.float64)
        block_col_max = np.zeros(p, dtype=np.int64)
        block_col_owner = np.full(p, -1, dtype=np.int32)
        block_sub_cols: List[Tuple[np.ndarray, np.ndarray]] = []
        for bi, idx_b in enumerate(subsets):
            X_bi = X_q[idx_b] if same else X[np.flatnonzero(cid_all == bi)]
            u_c, c_c = np.unique(X_bi.indices, return_counts=True)
            block_sub_cols.append((u_c, c_c))
            col_tot_valid[u_c] += c_c
            tied = c_c == block_col_max[u_c]
            if np.any(tied):
                block_col_owner[u_c[tied]] = -1
            better = c_c > block_col_max[u_c]
            block_col_max[u_c[better]] = c_c[better]
            block_col_owner[u_c[better]] = bi
        p_act_total = int(np.count_nonzero(col_tot_valid > 0))

        def _is_sig_bcomp(bi: int) -> bool:
            n_c = int(orig_bcomp_counts[bi])
            if n_c < 3 or len(subsets[bi]) < 3 or n_c >= n_valid or E_tot <= 0.0:
                return False
            u_c, c_c = block_sub_cols[bi]
            own_mask = block_col_owner[u_c] == bi
            p_c_cols = int(np.count_nonzero(own_mask))
            if p_c_cols <= 0 or p_c_cols >= p_act_total:
                return False
            E_c = float(bcomp_edges[bi])
            F_c = float(col_tot_valid[u_c[own_mask]].sum())
            # Exact cross-block incidences: cells in bi hitting outside features + outside cells hitting bi's features
            k_cross = float(c_c[~own_mask].sum()) + float((col_tot_valid[u_c[own_mask]] - c_c[own_mask]).sum())
            mu_cross = (E_c * (E_tot - F_c) + (E_tot - E_c) * F_c) / E_tot
            if mu_cross <= k_cross or mu_cross <= 0.0:
                return False
            # Exact Poisson KL deviance D_Pois(k_cross || mu_cross) vs. combinatorial MDL + 2*ln(N)
            dev = mu_cross - k_cross + (k_cross * math.log(k_cross / mu_cross) if k_cross > 0.0 else 0.0)
            log_comb_n = math.lgamma(n_valid + 1) - math.lgamma(n_c + 1) - math.lgamma(n_valid - n_c + 1)
            log_comb_p = math.lgamma(p_act_total + 1) - math.lgamma(p_c_cols + 1) - math.lgamma(p_act_total - p_c_cols + 1)
            return dev > (log_comb_n + log_comb_p + 2.0 * math.log(max(float(n_valid), 2.0)))

        big_bcomps = [bi for bi in range(n_bcomp) if _is_sig_bcomp(bi)]
        k_inter = max(0, len(big_bcomps) - 1) if len(big_bcomps) >= 2 else 0

    comp_keeps = [int(p_i[2].get("rank", 0)) for p_i in parts]
    if max_rank is not None and max_rank >= 0:
        rem_cap = int(max_rank)
        k_inter = min(k_inter, rem_cap)
        rem_cap -= k_inter
        if sum(comp_keeps) > rem_cap:
            ranked_axes: List[Tuple[float, int, int]] = []
            for ci, (_, _, info_sub) in enumerate(parts):
                evs = np.asarray(info_sub.get("eigen", []), dtype=np.float64)
                thr = float(info_sub.get("threshold", 0.0))
                for ax_i in range(comp_keeps[ci]):
                    sc = float(evs[ax_i] - thr) if ax_i < len(evs) else 0.0
                    ranked_axes.append((sc, ci, ax_i))
            ranked_axes.sort(key=lambda t: (-t[0], t[1], t[2]))
            new_keeps = [0] * len(parts)
            for _, ci, _ in ranked_axes[:rem_cap]:
                new_keeps[ci] += 1
            comp_keeps = new_keeps

    tot_intra_rank = sum(comp_keeps)
    tot_rank = k_inter + tot_intra_rank
    tot_cols = 2 * tot_rank
    Z_q = np.zeros((n_q, tot_cols), dtype=np.float64)

    col_off = 0
    if k_inter > 0:
        M_b = len(big_bcomps)
        H_mat = np.zeros((M_b, M_b - 1), dtype=np.float64)
        for j in range(M_b - 1):
            denom_h = math.sqrt(float((j + 1) * (j + 2)))
            H_mat[: j + 1, j] = 1.0 / denom_h
            H_mat[j + 1, j] = -float(j + 1) / denom_h
        if k_inter == M_b - 1:
            H_use = H_mat
            rn = np.maximum(np.linalg.norm(H_use, axis=1, keepdims=True), 1e-12)
            H_unit_cos = H_use / rn
            H_unit_sin = np.zeros_like(H_unit_cos)
        else:
            # Place all M_b components on unit circle/torus across BOTH cos and sin halves (exact 1.0 norm, zero collapse!)
            ang = 2.0 * math.pi * np.arange(M_b, dtype=np.float64) / float(M_b)
            H_cos = np.column_stack([np.cos((j + 1) * ang) for j in range(k_inter)])
            H_sin = np.column_stack([np.sin((j + 1) * ang) for j in range(k_inter)])
            rn = np.maximum(np.sqrt(np.sum(H_cos * H_cos + H_sin * H_sin, axis=1, keepdims=True)), 1e-12)
            H_unit_cos = H_cos / rn
            H_unit_sin = H_sin / rn
        # Check which rows in each big_bcomp also receive intra-component coordinates
        has_intra_row = np.zeros(n_q, dtype=bool)
        for ci_k, (idx_k, _, _) in enumerate(parts):
            if comp_keeps[ci_k] > 0:
                has_intra_row[idx_k] = True
        for bi_pos, bi_id in enumerate(big_bcomps):
            rows_b = bcomp_subsets[bi_id]
            sc_r = np.where(has_intra_row[rows_b], 1.0 / math.sqrt(2.0), 1.0)[:, None]
            Z_q[rows_b, 0:k_inter] = H_unit_cos[bi_pos][None, :] * sc_r
            Z_q[rows_b, k_inter : 2 * k_inter] = H_unit_sin[bi_pos][None, :] * sc_r
        col_off = 2 * k_inter

    all_ev: List[np.ndarray] = []
    all_sig: List[np.ndarray] = [np.ones(k_inter, dtype=np.float64)] if k_inter > 0 else []
    edge_max = 0.0
    for ci, (idx, Z_sub, info_sub) in enumerate(parts):
        k_full = int(info_sub.get("rank", 0))
        k_keep = comp_keeps[ci]
        if k_keep > 0 and Z_sub.shape[1] == 2 * k_full:
            if k_keep == k_full:
                Z_blk = Z_sub
            else:
                Z_blk = np.column_stack((Z_sub[:, :k_keep], Z_sub[:, k_full : k_full + k_keep]))
                rn_b = np.linalg.norm(Z_blk, axis=1, keepdims=True)
                Z_blk = np.divide(Z_blk, rn_b, out=np.zeros_like(Z_blk), where=rn_b > 0.0)
            in_big = np.isin(row_bcomp[idx], big_bcomps) if k_inter > 0 else np.zeros(len(idx), dtype=bool)
            scale_i = np.where(in_big, 1.0 / math.sqrt(2.0), 1.0)[:, None]
            Z_q[idx, col_off : col_off + 2 * k_keep] = Z_blk * scale_i
            col_off += 2 * k_keep
            all_ev.append(np.asarray(info_sub.get("eigen", []), dtype=np.float64)[:k_keep])
            all_sig.append(np.asarray(info_sub.get("sigma_bio", []), dtype=np.float64)[:k_keep])
        edge_max = max(edge_max, float(info_sub.get("threshold", info_sub.get("edge", 0.0))))

    Z_out = Z_q if same else Z_q[group]
    if k_inter > 0:
        all_ev.append(np.full(k_inter, edge_max + 1.0, dtype=np.float64))
    ev_cat = np.sort(np.concatenate(all_ev))[::-1] if all_ev else np.empty(0, dtype=np.float64)
    sig_cat = np.concatenate(all_sig) if all_sig else np.empty(0, dtype=np.float64)
    return Z_out, {
        "rank": tot_rank,
        "columns": tot_cols,
        "threshold": edge_max,
        "eigen": ev_cat,
        "sigma_bio": sig_cat,
        "dedup": dedup_info,
        "components": len(subsets),
        "inter_component_rank": k_inter,
        "component_info": [p_i[2] for p_i in parts],
        "elapsed": time.perf_counter() - t0,
    }
