"""Zero-tuning conditional spectral chromatin embedding (INTAGLIO v0.7.0).

Single clean generation built on the count-eligible hollow Wishart spectral core (`_aj2_core.py`)
with exact O(nnz) Rasch-gated full-vector deduplication, exact per-margin censoring survival,
genomic-horizon random-phase signed block null, raw batch-intercept alignment, polar unit-sphere
readout, and compact streaming O(P x D) zero-drift online `transform()`.
"""
from __future__ import annotations

import math

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.sparse as sp

from ._aj2_core import fit_aj2_embedding
from .fragments import ChromatinDataset, CompactChromatinStore, _coerce_to_csr

SparseLike = Union[sp.csr_matrix, CompactChromatinStore]


# ---------------------------------------------------------------------------
# GC Bin Basis Helpers (used by linking.py)
# ---------------------------------------------------------------------------
def _build_gc_bin_basis(bin_id: np.ndarray, pi_emp: np.ndarray, n_bins: int) -> Tuple[np.ndarray, np.ndarray]:
    """Build exact feature x GC-bin incidence matrix B_gc and per-bin mass."""
    n_f = len(bin_id)
    B_gc = np.zeros((n_f, n_bins), dtype=np.float32)
    B_gc[np.arange(n_f), bin_id] = 1.0
    bin_mass = np.bincount(bin_id, weights=pi_emp, minlength=n_bins).astype(np.float64)
    return B_gc, bin_mass


def _compute_cell_gc_coeffs(h_bins: np.ndarray, bin_mass: np.ndarray) -> np.ndarray:
    """Exact per-cell GC-bin baseline coefficients (zero-sum over weighted bins)."""
    tot_h = np.maximum(h_bins.sum(axis=1, keepdims=True), 1.0)
    tot_m = max(float(bin_mass.sum()), 1e-12)
    m_safe = np.maximum(bin_mass[None, :], 1e-12)
    alpha = (h_bins / m_safe) - (tot_h / tot_m)
    alpha[:, bin_mass <= 0.0] = 0.0
    return alpha.astype(np.float32)


# ---------------------------------------------------------------------------
# Diploid Allelic Collision Score & Exact Same-State kNN
# ---------------------------------------------------------------------------
def _compute_diploid_collision_score(
    cell_collisions: np.ndarray,
    cell_nfrag: np.ndarray,
    X_leaf: Any = None,
    Z: Optional[np.ndarray] = None,
    leaf_width_bp: Optional[np.ndarray] = None,
    frag_len_bp: float = 150.0,
) -> np.ndarray:
    """Exact Slivnyak-Mecke Poisson line-process diploid collision z-score conditioned on each cell's
    own depth n_i and local neighborhood chromatin openness profile.

    Under a singlet Poisson fragment process of local rate lambda_{ij} = n_i * p_{ij} inside tile j
    of width w_j and typical fragment length l, the exact probability that an arriving fragment overlaps
    >= 2 preceding fragments (CollisionSweep) is 1 - (1 + rho_{ij}) * exp(-rho_{ij}) with rho_{ij} =
    lambda_{ij} * (l / w_j), scaling naturally as O(n_i^3 / M_eff(i)^2) at low occupancy and linearly
    at saturation. Conditioning on each cell's local kNN openness profile eliminates both compact-vs-broad
    chromatin inversions and high-depth singlet false positives.
    """
    c = np.asarray(cell_collisions, dtype=np.float64)
    n = np.maximum(np.asarray(cell_nfrag, dtype=np.float64), 1.0)
    n_cells = c.size
    if n_cells == 0 or float(c.max()) <= 0.0:
        return np.zeros_like(c, dtype=np.float32)

    if X_leaf is not None and n_cells >= 2:
        # Compute per-cell expected triple-overlap intensity from local kNN (or global when rank==0) profile
        is_st = isinstance(X_leaf, CompactChromatinStore)
        n_leaves = int(X_leaf.shape[1])
        if n_leaves > 0:
            w_bp = (
                np.maximum(np.asarray(leaf_width_bp, dtype=np.float64), 1.0)
                if leaf_width_bp is not None
                else np.full(n_leaves, 256.0, dtype=np.float64)
            )
            alpha_j = np.clip(float(max(frag_len_bp, 1.0)) / w_bp, 1e-4, 4.0)
            # Unified streaming Slivnyak-Mecke openness model across ALL N and BOTH CSR & CompactChromatinStore:
            # Partition embedding space Z into K_cl spherical prototypes (or K_cl = 1 when rank == 0), stream
            # row-normalized cluster openness profiles P_cl in identical 4096-row chunks, evaluate each prototype's
            # exact Slivnyak-Mecke triple-overlap curve E_cl(k, n), and calibrate ONE global singlet-bulk geometry
            # factor kappa (never local kNN kappa_loc, so co-localized 4-allele doublets cannot mask themselves!).
            use_local = (Z is not None) and (Z.ndim == 2) and (Z.shape[0] == n_cells) and (Z.shape[1] >= 1) and (n_cells >= 8)
            if use_local:
                Z64 = np.asarray(Z, dtype=np.float64)
                zn = np.linalg.norm(Z64, axis=1, keepdims=True)
                Z_u = Z64 / np.where(zn > 1e-12, zn, 1.0)
                k_cl = min(32, max(4, int(round(math.sqrt(float(n_cells) / 8.0)))))
                # Row-permutation-invariant deterministic farthest-point seeding on unit-sphere Z_u
                w_dir = np.arange(1, Z_u.shape[1] + 1, dtype=np.float64)
                w_dir /= np.linalg.norm(w_dir)
                seed_idx = [int(np.argmax(Z_u @ w_dir))]
                min_sim = Z_u @ Z_u[seed_idx[0]]
                for _ in range(1, k_cl):
                    nxt = int(np.argmin(min_sim))
                    if float(min_sim[nxt]) >= 1.0 - 1e-12:
                        break
                    seed_idx.append(nxt)
                    min_sim = np.maximum(min_sim, Z_u @ Z_u[nxt])
                C_cl = Z_u[seed_idx].copy()
                # 6 deterministic spherical k-means refinement steps
                for _ in range(6):
                    assign = np.argmax(Z_u @ C_cl.T, axis=1)
                    new_C = []
                    for ci_k in range(C_cl.shape[0]):
                        mk = assign == ci_k
                        if not np.any(mk):
                            continue
                        mu_k = Z_u[mk].mean(axis=0)
                        nm_k = float(np.linalg.norm(mu_k))
                        if nm_k > 1e-12:
                            new_C.append(mu_k / nm_k)
                    if not new_C:
                        break
                    C_cl = np.asarray(new_C, dtype=np.float64)
                cl_id = np.argmax(Z_u @ C_cl.T, axis=1).astype(np.int32)
                n_cl = int(C_cl.shape[0])
            else:
                cl_id = np.zeros(n_cells, dtype=np.int32)
                n_cl = 1

            # Single identical 4096-row streaming pass over CSR or CompactChromatinStore -> exact bit parity!
            P_cl = np.zeros((n_cl, n_leaves), dtype=np.float64)
            cnt_cl = np.zeros(n_cl, dtype=np.float64)
            if is_st:
                chunk_iter = X_leaf.iter_row_chunks(4096, dtype=np.float32)
            else:
                X_csr_u = X_leaf if sp.isspmatrix_csr(X_leaf) else X_leaf.tocsr()
                chunk_iter = ((i0, min(n_cells, i0 + 4096), X_csr_u[i0 : min(n_cells, i0 + 4096)]) for i0 in range(0, n_cells, 4096))
            for i0, i1, Xc in chunk_iter:
                Xc_c = Xc if sp.isspmatrix_csr(Xc) else Xc.tocsr()
                rs_c = np.asarray(Xc_c.sum(axis=1), dtype=np.float64).ravel()
                ok_c = rs_c > 0.0
                if not np.any(ok_c):
                    continue
                inv_rs = np.where(ok_c, 1.0 / np.maximum(rs_c, 1.0), 0.0)
                P_sub = Xc_c.astype(np.float64).multiply(inv_rs[:, None]).tocsr()
                cl_sub = cl_id[i0:i1]
                for ci_k in np.unique(cl_sub[ok_c]):
                    mk = (cl_sub == ci_k) & ok_c
                    P_cl[ci_k] += np.asarray(P_sub[mk].sum(axis=0), dtype=np.float64).ravel()
                    cnt_cl[ci_k] += float(np.count_nonzero(mk))

            expected_raw = np.zeros(n_cells, dtype=np.float64)
            for ci_k in range(n_cl):
                if cnt_cl[ci_k] <= 0.0:
                    continue
                p_k = P_cl[ci_k] / cnt_cl[ci_k]
                nz = p_k > 0.0
                if not np.any(nz):
                    continue
                p_j = p_k[nz]
                a_j = alpha_j[nz]
                mk = cl_id == ci_k
                n_k = n[mk]
                n_lo, n_hi = float(n_k.min()), float(n_k.max())
                if n_hi <= n_lo * (1.0 + 1e-9):
                    lam_g = n_lo * p_j
                    rho_g = lam_g * a_j
                    expected_raw[mk] = float(np.sum(lam_g * (1.0 - (1.0 + rho_g) * np.exp(-rho_g))))
                else:
                    g_n = np.exp(np.linspace(math.log(n_lo), math.log(n_hi), 64))
                    g_e = np.empty(64, dtype=np.float64)
                    for gi, nv in enumerate(g_n):
                        lam_g = nv * p_j
                        rho_g = lam_g * a_j
                        g_e[gi] = float(np.sum(lam_g * (1.0 - (1.0 + rho_g) * np.exp(-rho_g))))
                    expected_raw[mk] = np.interp(np.log(n_k), np.log(g_n), g_e)

            valid = expected_raw > 1e-9
            if np.any(valid):
                # Unified Anscombe sqrt(E_i)-weighted median initialization + singlet-bulk Jeffreys Poisson MLE IRLS:
                # the sqrt(E_i)-weighted median is unbiased at all high-E compact singlets (unlike a lower-half mean),
                # stays strictly inside singlets even at 25% high-depth doublets, avoids the unweighted zero-fraction cliff
                # on shallow 70/30..95/5 singlets, and equals 0 (Jeffreys floor 0.5/sum(E_bulk)) on true diploid 2-allele
                # singlets (c_i == 0) so doublets never contaminate the singlet null!
                c_v = c[valid]
                e_v = expected_raw[valid]
                rat_v = c_v / e_v
                ord_v = np.argsort(rat_v, kind="stable")
                cum_w = np.cumsum(np.sqrt(e_v[ord_v]))
                cut_i = int(np.searchsorted(cum_w, 0.5 * cum_w[-1]))
                wmed = float(rat_v[ord_v[min(cut_i, rat_v.size - 1)]])
                bulk = rat_v <= wmed
                kappa = max(wmed, 0.5 / max(float(np.sum(e_v[bulk])), 1e-12))
                for _ in range(5):
                    exp_v = np.maximum(kappa * e_v, 1e-6)
                    z_v = (c_v - exp_v) / np.sqrt(np.maximum(exp_v, 1.0))
                    nb = np.abs(z_v) <= 3.0
                    if int(np.count_nonzero(nb)) < max(1, c_v.size // 2):
                        break
                    nkap = (float(np.sum(c_v[nb])) + 0.5) / max(float(np.sum(e_v[nb])), 1e-12)
                    if abs(nkap - kappa) <= 1e-6 * max(kappa, 1.0):
                        kappa = nkap
                        break
                    kappa = nkap
                expected = np.maximum(kappa * expected_raw, 1e-6)
                z_raw = (c - expected) / np.sqrt(np.maximum(expected, 1.0))
                med_z = float(np.median(z_raw))
                mad_z = float(np.median(np.abs(z_raw - med_z))) * 1.4826
                sd_scale = max(1.0, mad_z)
                return np.clip(z_raw / sd_scale, -10.0, 50.0).astype(np.float32)

    # 2-argument fallback when X_leaf is not supplied
    rate = c / (n * n)
    med = float(np.median(rate))
    expected = med * (n * n)
    sd = np.sqrt(np.maximum(expected, 1.0))
    z = (c - expected) / sd
    return np.clip(z, -10.0, 50.0).astype(np.float32)


def _find_euclidean_candidates(
    X: np.ndarray,
    n_candidates: int,
) -> np.ndarray:
    """Return (n_cells, k) exact Euclidean nearest-neighbor indices excluding self."""
    n = X.shape[0]
    k = min(max(n_candidates, 1), max(n - 1, 0))
    if k == 0 or X.shape[1] == 0:
        return np.zeros((n, 0), dtype=np.int32)
    try:
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", n_jobs=-1)
        nn.fit(X)
        idx = nn.kneighbors(X, return_distance=False)
        out = np.empty((n, k), dtype=np.int32)
        for i in range(n):
            row = [j for j in idx[i] if j != i][:k]
            out[i] = row
        return out
    except Exception:
        X64 = X.astype(np.float64, copy=False)
        sq = np.sum(X64 * X64, axis=1)
        out = np.empty((n, k), dtype=np.int32)
        blk = 2048
        for s0 in range(0, n, blk):
            s1 = min(n, s0 + blk)
            D2 = np.maximum(sq[s0:s1, None] + sq[None, :] - 2.0 * (X64[s0:s1] @ X64.T), 0.0)
            for r in range(s1 - s0):
                D2[r, s0 + r] = np.inf
            part = np.argpartition(D2, k - 1, axis=1)[:, :k]
            row_idx = np.arange(s1 - s0)[:, None]
            order = np.argsort(D2[row_idx, part], axis=1)
            out[s0:s1] = part[row_idx, order]
        return out


def compute_same_state_log_bf_knn(
    theta_hat: np.ndarray,
    theta_star: np.ndarray,
    S_diag: np.ndarray,
    sigma_bio: np.ndarray,
    n_neighbors: int = 15,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact k-nearest neighbors and pairwise cosine/Gaussian same-state log-scores."""
    Z = theta_star if theta_star is not None else theta_hat
    n, D = Z.shape
    k = min(max(int(n_neighbors), 1), max(n - 1, 0))
    if k == 0 or D == 0:
        return np.zeros((n, 0), dtype=np.int32), np.zeros((n, 0), dtype=np.float32)
    idx = _find_euclidean_candidates(Z, k)
    log_bf = np.empty((n, k), dtype=np.float32)
    blk = max(1, min(2048, (32 * 1024 * 1024) // max(k * D * 8, 1)))
    for s0 in range(0, n, blk):
        s1 = min(n, s0 + blk)
        Zi = Z[s0:s1, None, :].astype(np.float64, copy=False)
        Zj = Z[idx[s0:s1]].astype(np.float64, copy=False)
        dist2 = np.sum((Zi - Zj) ** 2, axis=2)
        # Unit-sphere log-similarity score (-0.5 * ||z_i - z_j||^2 = z_i . z_j - 1)
        log_bf[s0:s1] = (-0.5 * dist2).astype(np.float32)
    return idx.astype(np.int32), log_bf


# ---------------------------------------------------------------------------
# Compact Zero-Constant Streaming O(P x D) Residualized Projection
# ---------------------------------------------------------------------------
def _fit_compact_opk_transform_q16(
    X_leaf: SparseLike,
    Z_ref: np.ndarray,
    batch_labels: Optional[Sequence[str]] = None,
    _gpu_tape: Any = None,
    _gpu_active_idx: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit compact zero-constant O(P x D) residualized query projection onto frozen ``Z_ref``.

    Computes exact column-wise rate-residualized feature weights stored directly in per-row
    symmetric int16 (``W_q16``, ``W_scale``) without materializing an ``O(P x D)`` float64
    intermediate buffer on CPU, keeping peak RAM bounded even on multi-million-tile genomes
    with thousands of retained dimensions.
    """
    n_c, P = X_leaf.shape
    D = int(Z_ref.shape[1])
    if D == 0 or n_c == 0 or P == 0:
        return (
            np.zeros((P, D), dtype=np.int16),
            np.full((P,), 1e-30, dtype=np.float32),
            np.zeros((D,), dtype=np.float64),
        )

    is_st = isinstance(X_leaf, CompactChromatinStore)
    X_csr = None if is_st else _coerce_to_csr(X_leaf, copy=False)
    chunk_sz = 2048

    def _iter_chunks():
        if is_st:
            yield from X_leaf.iter_row_chunks(chunk_sz, dtype=np.float32)
        else:
            for s0 in range(0, n_c, chunk_sz):
                s1 = min(n_c, s0 + chunk_sz)
                yield s0, s1, (X_csr if (s0 == 0 and s1 == n_c) else X_csr[s0:s1])

    Z_ref64 = Z_ref.astype(np.float64, copy=False)
    u_mean = Z_ref64.mean(axis=0)
    Z_c = Z_ref64 - u_mean[None, :]

    if batch_labels is not None:
        _, b_ids = np.unique(np.asarray(batch_labels, dtype=str), return_inverse=True)
        n_b = int(b_ids.max()) + 1
    else:
        b_ids = None
        n_b = 1

    d_cell = np.empty(n_c, dtype=np.float64)
    col_sum_r = np.zeros(P, dtype=np.float64)
    col_sum_r2 = np.zeros(P, dtype=np.float64)
    col_nnz = np.zeros(P, dtype=np.int64)
    if n_b > 1:
        b_cnt = np.bincount(b_ids, minlength=n_b).astype(np.float64)
        b_Z_sum = np.zeros((n_b, D), dtype=np.float64)
        np.add.at(b_Z_sum, b_ids, Z_c)
        b_Z_mean = b_Z_sum / np.maximum(b_cnt[:, None], 1.0)
        Z_eff = Z_c - b_Z_mean[b_ids]
        b_r_sum = np.zeros((n_b, P), dtype=np.float64)
    else:
        Z_eff = Z_c
        b_r_sum = None

    from ._native import get_native_lib
    _lib_opk = get_native_lib()
    _use_fast_opk = (
        (not is_st)
        and sp.isspmatrix_csr(X_csr)
        and X_csr.has_canonical_format
        and (n_c + P <= np.iinfo(np.int32).max)
        and X_csr.indptr.dtype in (np.int32, np.int64) and X_csr.indptr.flags.c_contiguous
        and X_csr.indices.dtype in (np.int32, np.int64) and X_csr.indices.flags.c_contiguous
        and X_csr.data.dtype == np.float32 and X_csr.data.flags.c_contiguous
        and hasattr(_lib_opk, "intaglio_aj2_opk_stats")
        and hasattr(_lib_opk, "intaglio_aj2_opk_loo_stream")
        and hasattr(_lib_opk, "intaglio_aj2_opk_proj_q16")
        and (X_csr.nnz == 0 or float(X_csr.data.min()) > 0.0)
    )
    _wbuf_bytes = int(P) * int(D) * 8
    _use_gpu_opk = (
        _use_fast_opk
        and _gpu_tape is not None
        and (not getattr(_gpu_tape, "_closed", True))
        and _gpu_tape.p == P
        and _gpu_tape.nz == X_csr.nnz
        and (_gpu_tape.n == n_c if _gpu_active_idx is None else _gpu_tape.n == int(len(_gpu_active_idx)))
        and _wbuf_bytes <= (2 << 30)
    )
    if _use_gpu_opk:
        # Guard against late VRAM OOM on high-k* runs: fall back cleanly to W_buf-free streaming CPU OPK.
        try:
            free_vram, _ = _gpu_tape.drv.mem_info(target_ctx=_gpu_tape.ctx_ptr)
            need_opk = _wbuf_bytes + 24 * int(P) + (int(n_b) * int(P) * 8 if n_b > 1 else 0) + int(n_c) * int(D) * 16 + (128 << 20)
            if int(free_vram) < need_opk:
                _use_gpu_opk = False
        except Exception:
            _use_gpu_opk = False

    def _solve_ols(Z_loo_mat: np.ndarray) -> np.ndarray:
        if n_c >= 4 * max(D, 1) and D > 0:
            import scipy.linalg as _sla
            Q_zl, R_zl = _sla.qr(Z_loo_mat, mode="economic", check_finite=False)
            rhs_zl = Q_zl.T @ Z_c
            del Q_zl
            A_m, _, _, _ = np.linalg.lstsq(R_zl, rhs_zl, rcond=float(np.finfo(np.float64).eps) * max(n_c, D))
            return A_m
        A_m, _, _, _ = np.linalg.lstsq(Z_loo_mat, Z_c, rcond=None)
        return A_m

    def _compute_scale_f() -> Tuple[np.ndarray, np.ndarray]:
        mu_r = col_sum_r / max(float(n_c), 1.0)
        n_dof = max(float(n_c - n_b), 1.0)
        if b_r_sum is not None:
            mu_b = b_r_sum / np.maximum(b_cnt[:, None], 1.0)
            ss_between = np.sum(b_cnt[:, None] * ((mu_b - mu_r[None, :]) ** 2), axis=0)
            var_f = np.maximum(col_sum_r2 - float(n_c) * (mu_r ** 2) - ss_between, 0.0) / n_dof
        else:
            var_f = np.maximum(col_sum_r2 - float(n_c) * (mu_r ** 2), 0.0) / n_dof
        active = col_nnz >= 2
        if np.any(active):
            v_pos = var_f[active & (var_f > 0.0)]
            v_floor = float(np.median(v_pos)) if v_pos.size > 0 else 1e-12
        else:
            v_floor = 1e-12
        v_floor = max(v_floor, 1e-30)
        sf = np.where(active, 1.0 / (n_dof * (var_f + v_floor)), 0.0)
        return mu_r, sf

    if _use_gpu_opk:
        from ._cuda_backend import opk_pass1_gpu, opk_pass2_gpu
        d_cell.fill(0.0)
        if _gpu_active_idx is None:
            d_cell[:] = _gpu_tape.N
        else:
            d_cell[_gpu_active_idx] = _gpu_tape.N
        inv_d_all = np.ascontiguousarray(np.where(d_cell > 0.0, 1.0 / np.maximum(d_cell, 1.0), 0.0), dtype=np.float64)
        b_i32 = np.ascontiguousarray(b_ids, dtype=np.int32) if b_ids is not None else np.zeros(1, dtype=np.int32)
        z_eff_c = np.ascontiguousarray(Z_eff, dtype=np.float64)
        col_sum_r[:], col_sum_r2[:], col_nnz[:], W_buf, b_r_gpu = opk_pass1_gpu(
            _gpu_tape, n_c, _gpu_active_idx, D, n_b, inv_d_all, b_i32, z_eff_c,
        )
        if b_r_sum is not None and b_r_gpu is not None:
            b_r_sum[:] = b_r_gpu
        mu_rate, scale_f = _compute_scale_f()
        feat_blk = max(1024, min(262144, (64 << 20) // max(D * 8, 8)))
        for f0 in range(0, P, feat_blk):
            f1 = min(P, f0 + feat_blk)
            W_buf[f0:f1] *= scale_f[f0:f1, None]
        w_mean = mu_rate @ W_buf
        Z_loo = opk_pass2_gpu(_gpu_tape, X_csr.indptr, D, inv_d_all, W_buf, w_mean, scale_f, z_eff_c)
        A_mat = _solve_ols(Z_loo)
        del Z_loo
        W_q16 = np.empty((P, D), dtype=np.int16)
        W_scale = np.empty((P,), dtype=np.float32)
        b_acc = np.zeros(D, dtype=np.float64)
        for f0 in range(0, P, feat_blk):
            f1 = min(P, f0 + feat_blk)
            blk = (W_buf[f0:f1] @ A_mat).astype(np.float32)
            sc_r = np.maximum(np.max(np.abs(blk), axis=1).astype(np.float64) / 32767.0, 1e-30).astype(np.float32)
            q16 = np.rint(blk / sc_r[:, None]).clip(-32767.0, 32767.0).astype(np.int16)
            W_q16[f0:f1] = q16
            W_scale[f0:f1] = sc_r
            deq = (q16.astype(np.float32) * sc_r[:, None]).astype(np.float64)
            b_acc += mu_rate[f0:f1] @ deq
        del W_buf
        return W_q16, W_scale, (b_acc - u_mean).astype(np.float64)

    if _use_fast_opk:
        d_cell.fill(0.0)
        for _r0 in range(0, n_c, 16384):
            _r1 = min(n_c, _r0 + 16384)
            _ip_b = X_csr.indptr[_r0 : _r1 + 1]
            _p0, _p1 = int(_ip_b[0]), int(_ip_b[-1])
            if _p1 > _p0:
                _d64 = X_csr.data[_p0:_p1].astype(np.float64)
                _loc = _ip_b - _p0
                _nz_b = np.flatnonzero(_loc[1:] > _loc[:-1])
                d_cell[_r0 + _nz_b] = np.add.reduceat(_d64, _loc[_nz_b])
        inv_d_all = np.ascontiguousarray(np.where(d_cell > 0.0, 1.0 / np.maximum(d_cell, 1.0), 0.0), dtype=np.float64)
        rp64_opk = X_csr.indptr if X_csr.indptr.dtype == np.int64 else np.ascontiguousarray(X_csr.indptr, dtype=np.int64)
        ci32_opk = X_csr.indices if X_csr.indices.dtype == np.int32 else np.ascontiguousarray(X_csr.indices, dtype=np.int32)
        cp_t = np.empty(P + 1, dtype=np.int64)
        ci_t = np.empty(X_csr.nnz, dtype=np.int32)
        cx_t = np.empty(X_csr.nnz, dtype=np.float32)
        _lib_opk.intaglio_aj2_transpose(
            n_c, P,
            int(rp64_opk.ctypes.data), int(ci32_opk.ctypes.data), int(X_csr.data.ctypes.data),
            int(cp_t.ctypes.data), int(ci_t.ctypes.data), int(cx_t.ctypes.data),
        )
        b_i32 = np.ascontiguousarray(b_ids, dtype=np.int32) if b_ids is not None else np.zeros(1, dtype=np.int32)
        z_eff_c = np.ascontiguousarray(Z_eff, dtype=np.float64)
        # Runtime/memory layout selection (exact same OPK math): stream W_buf-free whenever
        # an O(P x D) float64 buffer would exceed the sparse matrix size (12 * nnz) or 1.5 GiB.
        _stream_wbuf_free = (_wbuf_bytes > 12 * int(X_csr.nnz)) or (_wbuf_bytes > (3 << 29))
        if _stream_wbuf_free:
            _lib_opk.intaglio_aj2_opk_stats(
                n_c, P, n_b,
                int(cp_t.ctypes.data), int(ci_t.ctypes.data), int(cx_t.ctypes.data),
                int(inv_d_all.ctypes.data), int(b_i32.ctypes.data),
                int(col_sum_r.ctypes.data), int(col_sum_r2.ctypes.data), int(col_nnz.ctypes.data),
                int(b_r_sum.ctypes.data) if b_r_sum is not None else 0,
            )
            mu_rate, scale_f = _compute_scale_f()
            mu_c = np.ascontiguousarray(mu_rate, dtype=np.float64)
            sf_c = np.ascontiguousarray(scale_f, dtype=np.float64)
            w_mean = np.empty(D, dtype=np.float64)
            Z_loo = np.empty((n_c, D), dtype=np.float64)
            rc_loo = int(_lib_opk.intaglio_aj2_opk_loo_stream(
                n_c, P, D,
                int(rp64_opk.ctypes.data), int(ci32_opk.ctypes.data), int(X_csr.data.ctypes.data),
                int(cp_t.ctypes.data), int(ci_t.ctypes.data), int(cx_t.ctypes.data),
                int(inv_d_all.ctypes.data), int(sf_c.ctypes.data), int(mu_c.ctypes.data),
                int(z_eff_c.ctypes.data), int(w_mean.ctypes.data), int(Z_loo.ctypes.data),
            ))
            if rc_loo != 0:
                raise MemoryError("intaglio_aj2_opk_loo_stream allocation failed.")
            A_mat = _solve_ols(Z_loo)
            del Z_loo
            Z_A = np.ascontiguousarray(z_eff_c @ A_mat, dtype=np.float64)
            W_q16 = np.empty((P, D), dtype=np.int16)
            W_scale = np.empty((P,), dtype=np.float32)
            b_acc = np.zeros(D, dtype=np.float64)
            rc_proj = int(_lib_opk.intaglio_aj2_opk_proj_q16(
                n_c, P, D,
                int(cp_t.ctypes.data), int(ci_t.ctypes.data), int(cx_t.ctypes.data),
                int(inv_d_all.ctypes.data), int(sf_c.ctypes.data), int(mu_c.ctypes.data),
                int(Z_A.ctypes.data), int(W_q16.ctypes.data), int(W_scale.ctypes.data), int(b_acc.ctypes.data),
            ))
            del cp_t, ci_t, cx_t, Z_A
            if rc_proj != 0:
                raise MemoryError("intaglio_aj2_opk_proj_q16 allocation failed.")
            return W_q16, W_scale, (b_acc - u_mean).astype(np.float64)

        W_buf = np.zeros((P, D), dtype=np.float64)
        _lib_opk.intaglio_aj2_opk_pass1(
            n_c, P, D, n_b,
            int(cp_t.ctypes.data), int(ci_t.ctypes.data), int(cx_t.ctypes.data),
            int(inv_d_all.ctypes.data), int(b_i32.ctypes.data), int(z_eff_c.ctypes.data),
            int(col_sum_r.ctypes.data), int(col_sum_r2.ctypes.data), int(col_nnz.ctypes.data),
            int(W_buf.ctypes.data), int(b_r_sum.ctypes.data) if b_r_sum is not None else 0,
        )
        del cp_t, ci_t, cx_t
        mu_rate, scale_f = _compute_scale_f()
        feat_blk = max(1024, min(262144, (64 << 20) // max(D * 8, 8)))
        for f0 in range(0, P, feat_blk):
            f1 = min(P, f0 + feat_blk)
            W_buf[f0:f1] *= scale_f[f0:f1, None]
        w_mean = mu_rate @ W_buf
        Z_loo = np.zeros((n_c, D), dtype=np.float64)
        wm_c = np.ascontiguousarray(w_mean, dtype=np.float64)
        sf_c = np.ascontiguousarray(scale_f, dtype=np.float64)
        _lib_opk.intaglio_aj2_opk_pass2(
            n_c, D,
            int(rp64_opk.ctypes.data), int(ci32_opk.ctypes.data), int(X_csr.data.ctypes.data),
            int(inv_d_all.ctypes.data), int(W_buf.ctypes.data), int(wm_c.ctypes.data),
            int(sf_c.ctypes.data), int(z_eff_c.ctypes.data), int(Z_loo.ctypes.data),
        )
        A_mat = _solve_ols(Z_loo)
        del Z_loo
        W_q16 = np.empty((P, D), dtype=np.int16)
        W_scale = np.empty((P,), dtype=np.float32)
        b_acc = np.zeros(D, dtype=np.float64)
        for f0 in range(0, P, feat_blk):
            f1 = min(P, f0 + feat_blk)
            blk = (W_buf[f0:f1] @ A_mat).astype(np.float32)
            sc_r = np.maximum(np.max(np.abs(blk), axis=1).astype(np.float64) / 32767.0, 1e-30).astype(np.float32)
            q16 = np.rint(blk / sc_r[:, None]).clip(-32767.0, 32767.0).astype(np.int16)
            W_q16[f0:f1] = q16
            W_scale[f0:f1] = sc_r
            deq = (q16.astype(np.float32) * sc_r[:, None]).astype(np.float64)
            b_acc += mu_rate[f0:f1] @ deq
        del W_buf
        return W_q16, W_scale, (b_acc - u_mean).astype(np.float64)

    # Generic CompactChromatinStore / non-canonical sparse fallback
    W_buf = np.zeros((P, D), dtype=np.float64)
    for s0, s1, Xc in _iter_chunks():
        Xc64 = Xc.astype(np.float64, copy=True)
        Xc64.sum_duplicates()
        if Xc64.nnz > 0 and float(Xc64.data.min()) <= 0.0:
            Xc64.eliminate_zeros()
        dc = np.asarray(Xc64.sum(axis=1)).ravel()
        d_cell[s0:s1] = dc
        inv_d = np.where(dc > 0.0, 1.0 / np.maximum(dc, 1.0), 0.0)
        Xc64.data *= np.repeat(inv_d, np.diff(Xc64.indptr))
        col_sum_r += np.bincount(Xc64.indices, weights=Xc64.data, minlength=P)
        col_sum_r2 += np.bincount(Xc64.indices, weights=Xc64.data * Xc64.data, minlength=P)
        col_nnz += np.bincount(Xc64.indices, minlength=P)
        W_buf += np.asarray(Xc64.T @ Z_eff[s0:s1], dtype=np.float64)
        if b_r_sum is not None:
            bc = b_ids[s0:s1]
            for b_i in range(n_b):
                m_b = bc == b_i
                if np.any(m_b):
                    b_r_sum[b_i] += np.asarray(Xc64[m_b].sum(axis=0)).ravel()

    mu_rate, scale_f = _compute_scale_f()
    feat_blk = max(1024, min(262144, (64 << 20) // max(D * 8, 8)))
    for f0 in range(0, P, feat_blk):
        f1 = min(P, f0 + feat_blk)
        W_buf[f0:f1] *= scale_f[f0:f1, None]

    Z_loo = np.zeros((n_c, D), dtype=np.float64)
    w_mean = mu_rate @ W_buf
    for s0, s1, Xc in _iter_chunks():
        Xc64 = Xc.astype(np.float64, copy=True)
        Xc64.sum_duplicates()
        inv_d = np.where(d_cell[s0:s1] > 0.0, 1.0 / np.maximum(d_cell[s0:s1], 1.0), 0.0)
        Xc64.data *= np.repeat(inv_d, np.diff(Xc64.indptr))
        raw_p = np.asarray(Xc64 @ W_buf, dtype=np.float64) - w_mean[None, :]
        Xc64.data *= Xc64.data
        self_h = np.asarray(Xc64 @ scale_f).ravel()
        Z_loo[s0:s1] = raw_p - self_h[:, None] * Z_eff[s0:s1]

    A_mat = _solve_ols(Z_loo)
    del Z_loo
    W_q16 = np.empty((P, D), dtype=np.int16)
    W_scale = np.empty((P,), dtype=np.float32)
    b_acc = np.zeros(D, dtype=np.float64)
    for f0 in range(0, P, feat_blk):
        f1 = min(P, f0 + feat_blk)
        blk = (W_buf[f0:f1] @ A_mat).astype(np.float32)
        sc_r = np.maximum(np.max(np.abs(blk), axis=1).astype(np.float64) / 32767.0, 1e-30).astype(np.float32)
        q16 = np.rint(blk / sc_r[:, None]).clip(-32767.0, 32767.0).astype(np.int16)
        W_q16[f0:f1] = q16
        W_scale[f0:f1] = sc_r
        deq = (q16.astype(np.float32) * sc_r[:, None]).astype(np.float64)
        b_acc += mu_rate[f0:f1] @ deq
    del W_buf
    return W_q16, W_scale, (b_acc - u_mean).astype(np.float64)


def _fit_compact_opk_transform(
    X_leaf: SparseLike,
    Z_ref: np.ndarray,
    batch_labels: Optional[Sequence[str]] = None,
    _gpu_tape: Any = None,
    _gpu_active_idx: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Backward-compatible 2-tuple wrapper returning dense float32 ``(opk_W, opk_b)``."""
    W_q16, W_scale, b_proj = _fit_compact_opk_transform_q16(
        X_leaf, Z_ref, batch_labels=batch_labels, _gpu_tape=_gpu_tape, _gpu_active_idx=_gpu_active_idx,
    )
    W32 = (W_q16.astype(np.float32) * W_scale[:, None]).astype(np.float32) if W_q16.size > 0 else np.zeros(W_q16.shape, dtype=np.float32)
    return W32, b_proj


# ---------------------------------------------------------------------------
# Frozen IntaglioEmbedding Model & Public fit_embedding() Entrypoint
# ---------------------------------------------------------------------------
@dataclass
class IntaglioEmbedding:
    """Frozen, zero-drift INTAGLIO chromatin embedding model & results."""

    embedding: np.ndarray               # (n_cells, 2*K*) unit-sphere polar coordinates
    raw_projection: np.ndarray          # (n_cells, 2*K*) reference coordinates
    shot_noise_var: np.ndarray          # (n_cells, 2*K*) auxiliary variance buffer (zeros in v0.7.0)
    shot_noise_trace: np.ndarray        # (n_cells,) auxiliary trace buffer
    sigma_bio: np.ndarray               # (K*,) excess spectral signal roots - threshold^2 / roots
    null_spectral_edge: float           # genomic-horizon signed hollow Wishart spectral threshold
    all_eigenvalues: np.ndarray         # top eigenvalues exceeding the signed spectral threshold
    doublet_collision_z: np.ndarray     # (n_cells,) diploid allelic collision z-score
    cell_gc_eta: np.ndarray             # (n_cells, 3) auxiliary GC tilt summary
    n_input_leaves: int
    n_selected_features: int
    k_star: int = 0                     # number of detected spectral axes K* (embedding has D = 2 * K* columns)
    knn_indices: Optional[np.ndarray] = None
    knn_log_bf: Optional[np.ndarray] = None
    batch_names: Optional[np.ndarray] = None
    count_fano_scale: float = 1.0
    count_disp_slope: float = 0.0
    opk_W: Optional[np.ndarray] = None  # (n_input_leaves, 2*K*) compact O(P x D) projection
    opk_b: Optional[np.ndarray] = None  # (2*K*,) float64 reference projection offset
    backend: str = "cpu"                # active compute backend used ("cpu" or "cuda")
    _opk_W_q16: Optional[np.ndarray] = field(default=None, repr=False)
    _opk_W_scale: Optional[np.ndarray] = field(default=None, repr=False)
    _batch_offsets: Optional[np.ndarray] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if isinstance(self.__dict__.get("_opk_W_dense"), property):
            self._opk_W_dense = None

    def __repr__(self) -> str:
        """Concise summary that never materializes dense float32 opk_W from compact int16 storage."""
        n_cells, dim = self.embedding.shape if self.embedding.ndim == 2 else (len(self.embedding), 0)
        w_tag = "q16" if self._opk_W_q16 is not None else ("dense" if self._opk_W_dense is not None else "none")
        return (
            f"IntaglioEmbedding(n_cells={n_cells}, dim={dim}, k_star={self.k_star}, "
            f"n_selected_features={self.n_selected_features}, backend={self.backend!r}, opk_W={w_tag})"
        )

    @property
    def opk_W(self) -> Optional[np.ndarray]:
        dense = self.__dict__.get("_opk_W_dense")
        if dense is not None:
            return dense
        q16 = self._opk_W_q16
        sc = self._opk_W_scale
        if q16 is not None and sc is not None:
            out = (q16.astype(np.float32) * sc[:, None]).astype(np.float32)
            out.flags.writeable = False
            return out
        return None

    @opk_W.setter
    def opk_W(self, value: Optional[np.ndarray]) -> None:
        if isinstance(value, property):
            self.__dict__["_opk_W_dense"] = None
            return
        self.__dict__["_opk_W_dense"] = value
        if value is not None:
            self._opk_W_q16 = None
            self._opk_W_scale = None
        elif "_opk_W_q16" in self.__dict__:
            self._opk_W_q16 = None
            self._opk_W_scale = None

    def _has_opk_map(self) -> bool:
        return (
            self.opk_b is not None
            and (
                self.__dict__.get("_opk_W_dense") is not None
                or (self._opk_W_q16 is not None and self._opk_W_scale is not None)
            )
        )

    @property
    def rank(self) -> int:
        return int(self.embedding.shape[1])

    @property
    def doublet_posterior(self) -> np.ndarray:
        """Conjugate Normal-vs-Half-Normal Empirical-Bayes doublet posterior from allelic collision z-score.

        Models H0: z ~ N(0, 1) against H1: z | mu ~ N(mu, 1), mu ~ HalfNormal(0, tau^2), with prior
        doublet rate estimated from Benjamini-Yekutieli (2001) discovery mass (floor 1/N) and scale
        tau^2 from the excess second moment of the BY-weighted positive tail (unit-information floor 1).
        Strictly monotone in z (preserving exact AUROC) and identically 0 when no positive excess exists.
        """
        import math
        from scipy.special import expit, log_ndtr
        from scipy.stats import norm

        z64 = np.asarray(self.doublet_collision_z, dtype=np.float64)
        n = z64.size
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        finite = np.isfinite(z64)
        out = np.full(n, np.nan, dtype=np.float32)
        out[np.isposinf(z64)] = 1.0
        out[np.isneginf(z64)] = 0.0
        if not np.any(finite):
            return out
        zf = z64[finite]
        nf = zf.size
        if not np.any(zf > 0.0):
            out[finite] = 0.0
            return out
        p = norm.sf(zf)
        h_by = math.log(max(nf, 2)) + 0.5772156649015329
        ord_p = np.argsort(p)
        ranks = np.arange(1, nf + 1, dtype=np.float64)
        q_s = np.minimum(1.0, np.minimum.accumulate((p[ord_p] * float(nf) * h_by / ranks)[::-1])[::-1])
        q_by = np.empty(nf, dtype=np.float64)
        q_by[ord_p] = q_s
        w_disc = np.where(zf > 0.0, 1.0 - q_by, 0.0)
        pi1 = float(np.clip(np.mean(w_disc), 1.0 / float(max(nf, 2)), 0.5))
        w_sum = float(np.sum(w_disc))
        tau2 = max(1.0, float(np.sum(w_disc * zf * zf) / w_sum) - 1.0) if w_sum > 1e-6 else 1.0
        r = tau2 / (1.0 + tau2)
        sr = math.sqrt(r)
        log_bf = math.log(2.0) - 0.5 * math.log(1.0 + tau2) + 0.5 * r * (zf * zf) + log_ndtr(sr * zf)
        log_odds = math.log(pi1 / (1.0 - pi1)) + log_bf
        out[finite] = expit(log_odds).astype(np.float32)
        return out

    def transform(
        self,
        X_new: Any,
        cell_gc_eta: Optional[np.ndarray] = None,
        batch_labels: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        """Zero-drift online projection of unseen cells onto the frozen reference embedding.

        ``X_new`` must match the column order of ``dataset.X_leaf`` used during ``fit_embedding()``.
        When ``from_tile_matrix()`` or ``from_anndata()`` filtered or lex-sorted unsorted input
        features by ``(chrom, start)``, call ``dataset.align_query(X_raw)`` before ``transform()``.
        """
        D = self.rank
        is_st_q = isinstance(X_new, CompactChromatinStore)
        X_csr = None if is_st_q else _coerce_to_csr(X_new, copy=False)
        n_new, n_cols_q = X_new.shape if is_st_q else X_csr.shape
        if n_cols_q != self.n_input_leaves:
            raise ValueError(f"Expected {self.n_input_leaves} input leaves, got {n_cols_q}.")
        if D == 0 or n_new == 0:
            return np.zeros((n_new, D), dtype=np.float32)
        if not self._has_opk_map():
            raise RuntimeError("This saved IntaglioEmbedding has no O(P x D) transform map (opk_W/opk_b).")
        if (not is_st_q) and X_csr.nnz > 0:
            d_v = X_csr.data
            if d_v.dtype.kind not in "buif":
                raise ValueError("Input matrix must contain real integer counts.")
            if not np.all(np.isfinite(d_v)) or float(d_v.min()) < 0.0:
                raise ValueError("Input matrix must contain finite nonnegative counts.")
            if np.issubdtype(d_v.dtype, np.floating):
                if not np.equal(d_v, np.floor(d_v)).all():
                    raise ValueError("Input matrix contains non-integer values (e.g. log1p/TF-IDF); pass raw integer counts.")
        if batch_labels is not None and len(batch_labels) != n_new:
            raise ValueError(f"batch_labels length {len(batch_labels)} != n_new {n_new}.")

        def _finalize_transform(Z_raw: np.ndarray) -> np.ndarray:
            Z_f = Z_raw.astype(np.float64, copy=True)
            row_n = np.linalg.norm(Z_f, axis=1)
            active = row_n > 1e-12
            # Normalize onto the unit sphere BEFORE applying batch offsets so radial norm scaling is never conflated with batch translation!
            Z_f[active] /= row_n[active, None]
            Z_f[~active] = 0.0
            if batch_labels is not None and np.any(active):
                bl_arr = np.asarray([str(x) for x in batch_labels], dtype=object)
                known_map: Dict[str, int] = {}
                if (
                    self.batch_names is not None
                    and self._batch_offsets is not None
                    and self._batch_offsets.shape == (self.batch_names.size, D)
                ):
                    known_map = {str(nm): idx_b for idx_b, nm in enumerate(self.batch_names)}
                unseen_mask = np.zeros(n_new, dtype=bool)
                for b_val in np.unique(bl_arr):
                    bm = (bl_arr == b_val) & active
                    if not np.any(bm):
                        continue
                    kb = known_map.get(str(b_val))
                    if kb is not None:
                        # Frozen reference-batch offset: 100% single-cell & subset invariant!
                        Z_f[bm] -= self._batch_offsets[kb][None, :]
                    else:
                        unseen_mask |= bm
                if np.any(unseen_mask):
                    # Unseen query batches: align each unseen batch centroid to the unseen query mean
                    u_vals = np.unique(bl_arr[unseen_mask])
                    if u_vals.size >= 2:
                        g_mean = np.mean(Z_f[unseen_mask], axis=0)
                        for uv in u_vals:
                            um = (bl_arr == uv) & unseen_mask
                            if int(um.sum()) >= 2:
                                Z_f[um] -= (np.mean(Z_f[um], axis=0) - g_mean)[None, :]
            # Project active query embeddings onto the exact unit sphere matching fit_embedding()!
            rn_post = np.linalg.norm(Z_f, axis=1)
            nz_post = active & (rn_post > 1e-12)
            Z_f[nz_post] /= rn_post[nz_post, None]
            Z_f[~nz_post] = 0.0
            return Z_f.astype(np.float32)

        b64 = np.ascontiguousarray(self.opk_b, dtype=np.float64)
        out = np.zeros((n_new, D), dtype=np.float32)
        q16 = self._opk_W_q16
        sc = self._opk_W_scale
        use_q16 = (self.__dict__.get("_opk_W_dense") is None) and (q16 is not None) and (sc is not None)
        if use_q16:
            from ._native import get_native_lib
            lib_tr = get_native_lib()
            q16_c = np.ascontiguousarray(q16, dtype=np.int16)
            sc_c = np.ascontiguousarray(sc, dtype=np.float32)
            if (not is_st_q) and lib_tr is not None and hasattr(lib_tr, "intaglio_aj2_opk_transform_q16"):
                rp64 = np.ascontiguousarray(X_csr.indptr, dtype=np.int64)
                ri32 = np.ascontiguousarray(X_csr.indices, dtype=np.int32)
                rx32 = np.ascontiguousarray(X_csr.data, dtype=np.float32)
                rc_tr = int(lib_tr.intaglio_aj2_opk_transform_q16(
                    n_new, n_cols_q, D,
                    int(rp64.ctypes.data), int(ri32.ctypes.data), int(rx32.ctypes.data),
                    int(q16_c.ctypes.data), int(sc_c.ctypes.data), int(b64.ctypes.data),
                    int(out.ctypes.data),
                ))
                if rc_tr == 0:
                    return _finalize_transform(out)
        chunk_sz = 16384
        ch_iter = (
            X_new.iter_row_chunks(chunk_sz, dtype=np.float32)
            if is_st_q
            else (
                (s0, min(n_new, s0 + chunk_sz), X_csr if (s0 == 0 and n_new <= chunk_sz) else X_csr[s0 : min(n_new, s0 + chunk_sz)])
                for s0 in range(0, n_new, chunk_sz)
            )
        )
        if use_q16:
            from ._native import get_native_lib
            lib_tr = get_native_lib()
            q16_c = np.ascontiguousarray(q16, dtype=np.int16)
            sc_c = np.ascontiguousarray(sc, dtype=np.float32)
            for s0, s1, Xc in ch_iter:
                if lib_tr is not None and hasattr(lib_tr, "intaglio_aj2_opk_transform_q16"):
                    Xc_c = Xc.tocsr()
                    rp64 = np.ascontiguousarray(Xc_c.indptr, dtype=np.int64)
                    ri32 = np.ascontiguousarray(Xc_c.indices, dtype=np.int32)
                    rx32 = np.ascontiguousarray(Xc_c.data, dtype=np.float32)
                    sub_out = np.empty((s1 - s0, D), dtype=np.float32)
                    rc_tr = int(lib_tr.intaglio_aj2_opk_transform_q16(
                        s1 - s0, n_cols_q, D,
                        int(rp64.ctypes.data), int(ri32.ctypes.data), int(rx32.ctypes.data),
                        int(q16_c.ctypes.data), int(sc_c.ctypes.data), int(b64.ctypes.data),
                        int(sub_out.ctypes.data),
                    ))
                    if rc_tr == 0:
                        out[s0:s1] = sub_out
                        continue
                Xc64 = Xc.astype(np.float64)
                dc = np.asarray(Xc64.sum(axis=1)).ravel()
                ok = dc >= 2.0
                if np.any(ok):
                    Z_acc = np.zeros((s1 - s0, D), dtype=np.float64)
                    fb = max(1024, min(65536, (32 << 20) // max(D * 8, 8)))
                    Xc_csc = Xc64.tocsc()
                    for f0 in range(0, n_cols_q, fb):
                        f1 = min(n_cols_q, f0 + fb)
                        sub_x = Xc_csc[:, f0:f1]
                        if sub_x.nnz > 0:
                            W_sub = (q16_c[f0:f1].astype(np.float32) * sc_c[f0:f1, None]).astype(np.float64)
                            Z_acc += sub_x @ W_sub
                    Z_c = Z_acc / np.maximum(dc[:, None], 1.0) - b64[None, :]
                    Z_c[~ok] = 0.0
                    out[s0:s1] = Z_c.astype(np.float32)
            return _finalize_transform(out)

        W_dense = np.asarray(self.__dict__["_opk_W_dense"], dtype=np.float32)
        fb = max(1024, min(65536, (32 << 20) // max(D * 8, 8)))
        for s0, s1, Xc in ch_iter:
            Xc64 = Xc.astype(np.float64)
            dc = np.asarray(Xc64.sum(axis=1)).ravel()
            ok = dc >= 2.0
            if np.any(ok):
                if n_cols_q * D * 8 <= (64 << 20):
                    Z_acc = np.asarray(Xc64 @ W_dense.astype(np.float64), dtype=np.float64)
                else:
                    Z_acc = np.zeros((s1 - s0, D), dtype=np.float64)
                    Xc_csc = Xc64.tocsc()
                    for f0 in range(0, n_cols_q, fb):
                        f1 = min(n_cols_q, f0 + fb)
                        sub_x = Xc_csc[:, f0:f1]
                        if sub_x.nnz > 0:
                            Z_acc += sub_x @ W_dense[f0:f1].astype(np.float64)
                Z_c = Z_acc / np.maximum(dc[:, None], 1.0) - b64[None, :]
                Z_c[~ok] = 0.0
                out[s0:s1] = Z_c.astype(np.float32)
        return _finalize_transform(out)

    def save(self, path: str | Path, opk_precision: str = "int16") -> Path:
        """Save frozen INTAGLIO embedding model (adds .npz suffix if absent).

        ``opk_precision`` controls on-disk storage of the query projection matrix ``opk_W``:
        ``"int16"`` (default, per-row symmetric int16, ~1.8x smaller and ~2.1x-2.2x faster than float32
        with exact 0.0 round-trip parity for models fitted in v0.13.0+; legacy float32 files loaded and
        re-saved at default int16 quantize within ~1e-6), ``"int8"`` (~3.5x-3.6x smaller, ~3.4x-3.6x faster,
        ~0.9995 15-NN Jaccard), or ``"float32"`` (unquantized 32-bit; also required if the file must be
        read by INTAGLIO v0.12.0 or earlier).
        """
        if opk_precision not in ("int16", "int8", "float32"):
            raise ValueError(f"opk_precision must be 'int16', 'int8', or 'float32', got {opk_precision!r}")
        p = Path(path)
        if p.suffix != ".npz":
            p = p.with_suffix(p.suffix + ".npz")
        p.parent.mkdir(parents=True, exist_ok=True)
        has_batches = self.batch_names is not None and self.batch_names.size > 0
        has_opk = self._has_opk_map()
        payload = dict(
            embedding=self.embedding,
            raw_projection=self.raw_projection,
            shot_noise_var=self.shot_noise_var,
            shot_noise_trace=self.shot_noise_trace,
            sigma_bio=self.sigma_bio,
            null_spectral_edge=np.array([self.null_spectral_edge], dtype=np.float64),
            all_eigenvalues=self.all_eigenvalues,
            doublet_collision_z=self.doublet_collision_z,
            cell_gc_eta=self.cell_gc_eta,
            n_input_leaves=np.array([self.n_input_leaves], dtype=np.int64),
            n_selected_features=np.array([self.n_selected_features], dtype=np.int64),
            k_star=np.array([self.k_star], dtype=np.int64),
            has_knn=np.array([1 if self.knn_indices is not None else 0], dtype=np.int8),
            knn_indices=self.knn_indices if self.knn_indices is not None else np.zeros((0, 0), dtype=np.int32),
            knn_log_bf=self.knn_log_bf if self.knn_log_bf is not None else np.zeros((0, 0), dtype=np.float32),
            has_batches=np.array([1 if has_batches else 0], dtype=np.int8),
            batch_names=self.batch_names.astype(str) if has_batches else np.zeros(0, dtype=str),
            batch_offsets=(
                self._batch_offsets.astype(np.float32)
                if (has_batches and self._batch_offsets is not None)
                else np.zeros((0, 0), dtype=np.float32)
            ),
            count_fano_scale=np.array([self.count_fano_scale], dtype=np.float64),
            count_disp_slope=np.array([self.count_disp_slope], dtype=np.float64),
            has_opk=np.array([1 if has_opk else 0], dtype=np.int8),
            opk_b=self.opk_b.astype(np.float64) if has_opk else np.zeros(0, dtype=np.float64),
            backend=np.array([str(self.backend)], dtype=str),
        )
        if has_opk:
            q16_in = self._opk_W_q16
            sc_in = self._opk_W_scale
            dense_in = self.__dict__.get("_opk_W_dense")
            if dense_in is None and q16_in is not None and sc_in is not None:
                P_w, D_w = q16_in.shape
                if opk_precision == "int16" and q16_in.size > 0:
                    payload["opk_W_q16"] = np.ascontiguousarray(q16_in, dtype=np.int16)
                    payload["opk_W_scale"] = np.ascontiguousarray(sc_in, dtype=np.float32)
                elif opk_precision == "float32" or q16_in.size == 0:
                    payload["opk_W"] = (q16_in.astype(np.float32) * sc_in[:, None]).astype(np.float32)
                else:
                    # Stream compact int16 -> int8 in bounded row chunks (zero full-matrix float32 temporaries!)
                    q8 = np.empty((P_w, D_w), dtype=np.int8)
                    sc8 = np.empty((P_w,), dtype=np.float32)
                    rb = max(1024, min(65536, (32 << 20) // max(D_w * 4, 4)))
                    for r0 in range(0, P_w, rb):
                        r1 = min(P_w, r0 + rb)
                        blk32 = q16_in[r0:r1].astype(np.float32) * sc_in[r0:r1, None]
                        sc_b = np.maximum(np.max(np.abs(blk32), axis=1).astype(np.float64) / 127.0, 1e-30).astype(np.float32)
                        q8[r0:r1] = np.rint(blk32 / sc_b[:, None]).clip(-127.0, 127.0).astype(np.int8)
                        sc8[r0:r1] = sc_b
                    payload["opk_W_q8"] = q8
                    payload["opk_W_scale"] = sc8
            else:
                W32 = np.asarray(dense_in, dtype=np.float32)
                if opk_precision == "float32" or W32.size == 0:
                    payload["opk_W"] = W32
                else:
                    P_w, D_w = W32.shape
                    is16 = opk_precision == "int16"
                    qmax = 32767.0 if is16 else 127.0
                    q_out = np.empty((P_w, D_w), dtype=np.int16 if is16 else np.int8)
                    sc_out = np.empty((P_w,), dtype=np.float32)
                    rb = max(1024, min(65536, (32 << 20) // max(D_w * 4, 4)))
                    for r0 in range(0, P_w, rb):
                        r1 = min(P_w, r0 + rb)
                        blk32 = W32[r0:r1]
                        sc_b = np.maximum(np.max(np.abs(blk32), axis=1).astype(np.float64) / qmax, 1e-30).astype(np.float32)
                        q_out[r0:r1] = np.rint(blk32 / sc_b[:, None]).clip(-qmax, qmax).astype(q_out.dtype)
                        sc_out[r0:r1] = sc_b
                    payload["opk_W_q16" if is16 else "opk_W_q8"] = q_out
                    payload["opk_W_scale"] = sc_out
        else:
            payload["opk_W"] = np.zeros((0, 0), dtype=np.float32)
        np.savez_compressed(p, **payload)
        return p

    @classmethod
    def load(cls, path: str | Path) -> "IntaglioEmbedding":
        """Load frozen INTAGLIO embedding model (accepts path with or without .npz suffix)."""
        p = Path(path)
        if not p.exists() and p.suffix != ".npz":
            p_npz = p.with_suffix(p.suffix + ".npz")
            if p_npz.exists():
                p = p_npz
        with np.load(p, allow_pickle=False) as d:
            has_knn = bool(int(d["has_knn"][0])) if "has_knn" in d else False
            has_batches = bool(int(d["has_batches"][0])) if "has_batches" in d else False
            has_opk = bool(int(d["has_opk"][0])) if "has_opk" in d else False
            emb = d["embedding"]
            k_star = int(d["k_star"][0]) if "k_star" in d else int(emb.shape[1])
            opk_W = None
            opk_W_q16 = None
            opk_W_scale = None
            if has_opk:
                if "opk_W_q16" in d:
                    opk_W_q16 = np.ascontiguousarray(d["opk_W_q16"], dtype=np.int16)
                    opk_W_scale = np.ascontiguousarray(d["opk_W_scale"], dtype=np.float32)
                elif "opk_W_q8" in d:
                    opk_W_q16 = np.ascontiguousarray(d["opk_W_q8"], dtype=np.int16)
                    opk_W_scale = np.ascontiguousarray(d["opk_W_scale"], dtype=np.float32)
                elif "opk_W" in d:
                    opk_W = np.asarray(d["opk_W"], dtype=np.float32)
            return cls(
                embedding=emb,
                raw_projection=d["raw_projection"],
                shot_noise_var=d["shot_noise_var"],
                shot_noise_trace=d["shot_noise_trace"],
                sigma_bio=d["sigma_bio"],
                null_spectral_edge=float(d["null_spectral_edge"][0]),
                all_eigenvalues=d["all_eigenvalues"],
                doublet_collision_z=d["doublet_collision_z"] if "doublet_collision_z" in d else d["doublet_posterior"],
                cell_gc_eta=d["cell_gc_eta"],
                n_input_leaves=int(d["n_input_leaves"][0]),
                n_selected_features=int(d["n_selected_features"][0]),
                k_star=k_star,
                knn_indices=d["knn_indices"] if has_knn else None,
                knn_log_bf=d["knn_log_bf"] if has_knn else None,
                batch_names=d["batch_names"] if has_batches else None,
                count_fano_scale=float(d["count_fano_scale"][0]) if "count_fano_scale" in d else 1.0,
                count_disp_slope=float(d["count_disp_slope"][0]) if "count_disp_slope" in d else 0.0,
                opk_W=opk_W,
                opk_b=d["opk_b"] if has_opk else None,
                backend=str(d["backend"][0]) if "backend" in d else "cpu",
                _opk_W_q16=opk_W_q16,
                _opk_W_scale=opk_W_scale,
                _batch_offsets=(
                    np.asarray(d["batch_offsets"], dtype=np.float32)
                    if (has_batches and "batch_offsets" in d and d["batch_offsets"].size > 0)
                    else None
                ),
            )


def fit_embedding(
    dataset: ChromatinDataset,
    max_rank: Optional[int] = None,
    n_neighbors: int = 15,
    compute_knn: bool = True,
    use_2shift: bool = True,
    batch_labels: Optional[Sequence[str]] = None,
    device: str = "auto",
    seed: int = 0,
) -> IntaglioEmbedding:
    """Fit INTAGLIO's zero-tuning conditional spectral chromatin embedding.

    ``device`` accepts ``"auto"`` (uses zero-dependency NVIDIA CUDA Driver acceleration when a CUDA GPU
    and VRAM are available, otherwise falls back cleanly to multi-threaded C++20/OpenMP CPU),
    ``"cpu"`` (forces CPU), or ``"cuda"`` (requires an NVIDIA CUDA GPU and driver).
    ``use_2shift`` is retained for backward API compatibility.
    """
    from ._cuda_backend import validate_device

    del use_2shift  # operates directly on raw count features with zero bin-merging heuristic
    dev = validate_device(device)

    n_cells, n_input_leaves = dataset.X_leaf.shape
    X_csr = dataset.X_leaf.tocsr() if isinstance(dataset.X_leaf, CompactChromatinStore) else _coerce_to_csr(dataset.X_leaf, copy=False)
    if X_csr.nnz > 0 and X_csr.dtype.kind in "buif" and float(X_csr.data.min()) == 0.0:
        X_csr = X_csr.copy()
        X_csr.eliminate_zeros()
    if X_csr.nnz == 0 or n_cells < 2 or n_input_leaves < 2:
        if dev == "cuda":
            from ._cuda_backend import _import_cupy
            if _import_cupy() is None:
                raise RuntimeError("device='cuda' requested, but an NVIDIA CUDA GPU / driver is not available.")
        doublet_z = _compute_diploid_collision_score(dataset.cell_collisions, dataset.cell_nfrag)
        return IntaglioEmbedding(
            embedding=np.zeros((n_cells, 0), dtype=np.float32),
            raw_projection=np.zeros((n_cells, 0), dtype=np.float32),
            shot_noise_var=np.zeros((n_cells, 0), dtype=np.float32),
            shot_noise_trace=np.zeros((n_cells,), dtype=np.float32),
            sigma_bio=np.zeros((0,), dtype=np.float64),
            null_spectral_edge=0.0,
            all_eigenvalues=np.zeros((0,), dtype=np.float64),
            doublet_collision_z=doublet_z,
            cell_gc_eta=np.zeros((n_cells, 3), dtype=np.float32),
            n_input_leaves=n_input_leaves,
            n_selected_features=0,
            k_star=0,
            knn_indices=np.zeros((n_cells, 0), dtype=np.int32) if compute_knn else None,
            knn_log_bf=np.zeros((n_cells, 0), dtype=np.float32) if compute_knn else None,
            batch_names=None,
            count_fano_scale=float(getattr(dataset, "count_fano_scale", 1.0)),
            count_disp_slope=float(getattr(dataset, "count_disp_slope", 0.0)),
            opk_W=np.zeros((n_input_leaves, 0), dtype=np.float32),
            opk_b=np.zeros((0,), dtype=np.float64),
        )

    eff_batch = batch_labels
    batch_arr: Optional[np.ndarray] = None
    batch_names: Optional[np.ndarray] = None
    if eff_batch is not None:
        batch_arr = np.asarray(eff_batch, dtype=str)
        if len(batch_arr) != n_cells:
            raise ValueError(f"batch_labels length {len(batch_arr)} != n_cells {n_cells}.")
        uniq_b = np.unique(batch_arr)
        if uniq_b.size > 1:
            batch_names = uniq_b
        else:
            batch_arr = None

    chrom_arr = np.asarray(dataset.chroms, dtype=object)[dataset.leaf_chrom_idx]
    gc_arr: Optional[np.ndarray] = None
    if dataset.leaf_gc is not None and len(dataset.leaf_gc) == n_input_leaves:
        g_cand = np.asarray(dataset.leaf_gc, dtype=np.float64)
        if np.isfinite(g_cand).all() and float(np.ptp(g_cand)) > 1e-6:
            gc_arr = g_cand

    # Derive physical genomic horizon H_bp from fragment length distribution when available
    horizon_bp: Optional[int] = None
    if dataset.physics is not None and float(np.sum(dataset.physics.len_hist)) > 0.0:
        lh = np.asarray(dataset.physics.len_hist, dtype=np.float64)
        q999 = int(np.searchsorted(np.cumsum(lh) / float(lh.sum()), 0.999))
        horizon_bp = max(32768, 32 * max(q999, 1))

    # Filter out all-zero rows before calling core (zero-count cells receive 0 coordinates cleanly)
    row_nnz = np.diff(X_csr.indptr)
    active_rows = row_nnz > 0
    gpu_tape = None
    gpu_act_idx: Optional[np.ndarray] = None
    try:
        if int(np.count_nonzero(active_rows)) < 2:
            if dev == "cuda":
                from ._cuda_backend import _import_cupy
                if _import_cupy() is None:
                    raise RuntimeError("device='cuda' requested, but an NVIDIA CUDA GPU / driver is not available.")
            Z_full = np.zeros((n_cells, 0), dtype=np.float64)
            info = {"rank": 0, "columns": 0, "threshold": 0.0, "eigen": np.empty(0), "component_info": []}
        elif bool(np.all(active_rows)):
            Z_full, info = fit_aj2_embedding(
                X_csr,
                chrom=chrom_arr,
                start=dataset.leaf_start_bp,
                width=dataset.leaf_width_bp,
                gc=gc_arr,
                batch=batch_arr,
                horizon_bp=horizon_bp,
                max_rank=max_rank,
                seed=seed,
                device=dev,
                _return_gpu_tape=not isinstance(dataset.X_leaf, CompactChromatinStore),
            )
            gpu_tape = info.pop("_gpu_tape", None)
        else:
            act_idx = np.flatnonzero(active_rows)
            gpu_act_idx = act_idx
            X_act = X_csr[act_idx].tocsr()
            X_act.sort_indices()
            b_act = batch_arr[act_idx] if batch_arr is not None else None
            Z_act, info = fit_aj2_embedding(
                X_act,
                chrom=chrom_arr,
                start=dataset.leaf_start_bp,
                width=dataset.leaf_width_bp,
                gc=gc_arr,
                batch=b_act,
                horizon_bp=horizon_bp,
                max_rank=max_rank,
                seed=seed,
                device=dev,
                _return_gpu_tape=not isinstance(dataset.X_leaf, CompactChromatinStore),
            )
            gpu_tape = info.pop("_gpu_tape", None)
            Z_full = np.zeros((n_cells, Z_act.shape[1]), dtype=np.float64)
            if Z_act.shape[1] > 0:
                Z_full[act_idx] = Z_act

        k_star = int(info.get("rank", 0))

        Z_f32 = Z_full.astype(np.float32, copy=False)
        D_out = int(Z_f32.shape[1])
        ev_all = np.asarray(info.get("eigen", []), dtype=np.float64)
        tau_edge = float(info.get("threshold", 0.0))
        if "sigma_bio" in info:
            sig_bio = np.asarray(info["sigma_bio"], dtype=np.float64)[:k_star]
        else:
            sig_parts = [
                np.asarray(ci.get("sigma_bio", []), dtype=np.float64)
                for ci in info.get("component_info", [])
                if "sigma_bio" in ci and len(ci["sigma_bio"]) > 0
            ]
            k_inter = int(info.get("inter_component_rank", 0))
            if k_inter > 0:
                sig_parts = [np.ones(k_inter, dtype=np.float64)] + sig_parts
            sig_bio = np.concatenate(sig_parts)[:k_star] if sig_parts else np.maximum(ev_all[:k_star] - tau_edge, 0.0)

        opk_W_q16, opk_W_scale, opk_b = _fit_compact_opk_transform_q16(
            dataset.X_leaf if isinstance(dataset.X_leaf, CompactChromatinStore) else X_csr,
            Z_f32,
            batch_labels=batch_arr.tolist() if batch_arr is not None else None,
            _gpu_tape=gpu_tape,
            _gpu_active_idx=gpu_act_idx,
        )
    finally:
        if gpu_tape is not None:
            gpu_tape.close()
    _lh = getattr(getattr(dataset, "physics", None), "len_hist", None)
    if _lh is not None and float(np.sum(_lh)) > 0.0:
        _cs_l = np.cumsum(np.asarray(_lh, dtype=np.float64))
        _med_fl = float(np.searchsorted(_cs_l, 0.5 * _cs_l[-1]))
        _med_fl = max(50.0, min(_med_fl, 500.0))
    else:
        _med_fl = 150.0
    doublet_z = _compute_diploid_collision_score(
        dataset.cell_collisions,
        dataset.cell_nfrag,
        X_leaf=dataset.X_leaf,
        Z=Z_f32,
        leaf_width_bp=getattr(dataset, "leaf_width_bp", None),
        frag_len_bp=_med_fl,
    )
    batch_offsets_arr: Optional[np.ndarray] = None
    S_diag = np.zeros((n_cells, D_out), dtype=np.float32)
    tr_S = np.zeros((n_cells,), dtype=np.float32)

    knn_idx = None
    knn_bf = None
    if compute_knn:
        knn_idx, knn_bf = compute_same_state_log_bf_knn(
            Z_f32, Z_f32, S_diag, sig_bio, n_neighbors=n_neighbors
        )

    n_sel = int(np.count_nonzero(np.bincount(X_csr.indices, minlength=n_input_leaves) > 0))
    emb = IntaglioEmbedding(
        embedding=Z_f32,
        raw_projection=Z_f32.copy(),
        shot_noise_var=S_diag,
        shot_noise_trace=tr_S,
        sigma_bio=sig_bio,
        null_spectral_edge=tau_edge,
        all_eigenvalues=ev_all,
        doublet_collision_z=doublet_z,
        cell_gc_eta=np.zeros((n_cells, 3), dtype=np.float32),
        n_input_leaves=n_input_leaves,
        n_selected_features=n_sel,
        k_star=k_star,
        knn_indices=knn_idx,
        knn_log_bf=knn_bf,
        batch_names=batch_names,
        count_fano_scale=float(getattr(dataset, "count_fano_scale", 1.0)),
        count_disp_slope=float(getattr(dataset, "count_disp_slope", 0.0)),
        opk_W=None,
        opk_b=opk_b,
        backend=str(info.get("backend", "cpu")),
        _opk_W_q16=opk_W_q16,
        _opk_W_scale=opk_W_scale,
        _batch_offsets=None,
    )
    # Compute frozen reference per-batch residual offsets strictly on L2-normalized unit-sphere projections
    # via emb.transform() itself (single source of truth across C++, Python CSR, and CompactChromatinStore!).
    if batch_names is not None and batch_names.size > 0 and D_out > 0 and emb._has_opk_map():
        X_ref_bo = dataset.X_leaf if isinstance(dataset.X_leaf, CompactChromatinStore) else X_csr
        Z_u_ref = emb.transform(X_ref_bo, batch_labels=None).astype(np.float64)
        _bl_str = np.asarray([str(x) for x in batch_labels], dtype=object)
        _rn_r = np.linalg.norm(Z_u_ref, axis=1)
        bo_arr = np.zeros((batch_names.size, D_out), dtype=np.float32)
        for _bi, _bnm in enumerate(batch_names):
            _bm = (_bl_str == str(_bnm)) & (_rn_r > 1e-12)
            if np.any(_bm):
                bo_arr[_bi] = np.mean(Z_u_ref[_bm] - Z_f32[_bm].astype(np.float64), axis=0).astype(np.float32)
        emb._batch_offsets = bo_arr
    return emb
