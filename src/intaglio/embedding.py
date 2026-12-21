"""Depth- and GC-invariant peak-free chromatin embedding with optional marginal batch centering and zero-drift transform()."""
from __future__ import annotations

import ctypes
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.sparse as sp
from scipy.special import gammainc, gammaincc

from ._native import get_native_lib
from .fragments import ChromatinDataset, _coerce_to_csr, _estimate_noise_variance_function
from .store import CompactChromatinStore
from .tn5_bias import (
    GC_BINS,
    _build_gc_partition,
    _eval_stieltjes_deg2,
    _solve_exp_family_gc_mle,
    eval_gc_bin_tilts,
)

SparseLike = Union[sp.csr_matrix, CompactChromatinStore]


def _censored_poisson_mean(lam: np.ndarray, cap: int) -> np.ndarray:
    """Exact expectation E[min(Poisson(lam), cap)] for any integer ceiling cap >= 1 via incomplete gamma."""
    lc = np.maximum(np.asarray(lam, dtype=np.float64), 0.0)
    if cap <= 1:
        return -np.expm1(-lc)
    # Exact identity: E[min(Pois(lam), c)] = lam * Q(c - 1, lam) + c * P(c, lam) (exact & overflow-free for all c >= 2)
    fin = np.isfinite(lc)
    lc_f = np.where(fin, lc, 0.0)
    res = lc_f * gammaincc(float(cap - 1), lc_f) + float(cap) * gammainc(float(cap), lc_f)
    return np.where(fin, res, float(cap))


def _fit_censored_poisson_null_basis(
    cell_nfrag: np.ndarray,
    feat_counts: np.ndarray,
    repeat_cap: float,
    rank: Optional[int] = None,
    n_grid: int = 64,
    max_iter: int = 32,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Fit a low-rank residual correction for diploid/repeat-censored Poisson saturation.

    Under the pure null X_ij = min(Poisson(d_i * r_j), c), E[X_ij] = m_c(d_i * r_j) deviates from the
    linear rank-1 null n_i * pi_j whenever heavy-tailed feature rates approach the cap c. Solves for
    latent (d, r) via Sinkhorn fixed-point iteration on a compact (64 x 64) log-quantile grid (O(1) in
    N and P), then extracts the Fisher-Rao-weighted rank-R SVD of Delta = m_c(d * r) - n * pi.
    Returns (B_sat [P, R], alpha_sat [N, R], log_n_grid [G], A_grid_norm [G, R]), or None if saturation
    is negligible (max |1 - m_c(lam)/lam| < 1e-3).
    """
    cap = int(round(float(repeat_cap)))
    if cap < 1:
        return None
    n_pos_m = cell_nfrag >= 1.0
    c_pos_m = feat_counts >= 1.0
    if int(n_pos_m.sum()) < 8 or int(c_pos_m.sum()) < 8:
        return None
    S_tot = float(feat_counts.sum())
    if S_tot <= 0.0:
        return None

    # Quick upper-bound check: if max(n_i) * max(C_j) / S_tot is far below cap, saturation is negligible
    lam_ub = float(cell_nfrag[n_pos_m].max()) * float(feat_counts[c_pos_m].max()) / S_tot
    m_ub = float(_censored_poisson_mean(np.array([lam_ub]), cap)[0])
    if 1.0 - (m_ub / max(lam_ub, 1e-12)) < 1e-3:
        return None

    def _log_quantile_bins(vals: np.ndarray, g: int):
        lv = np.log(np.maximum(vals, 1.0))
        qs = np.unique(np.linspace(float(lv.min()), float(lv.max()), g + 1))
        if qs.size <= 2:
            return np.array([float(vals.mean())]), np.array([float(vals.size)]), np.zeros(vals.size, dtype=np.int32)
        bid = np.clip(np.digitize(lv, qs[1:-1]), 0, qs.size - 2).astype(np.int32)
        cnt = np.bincount(bid, minlength=qs.size - 1).astype(np.float64)
        sm = np.bincount(bid, weights=vals, minlength=qs.size - 1).astype(np.float64)
        ok = cnt > 0
        means = sm[ok] / cnt[ok]
        w = cnt[ok]
        return means, w, bid

    n_u, w_u, _ = _log_quantile_bins(cell_nfrag[n_pos_m].astype(np.float64), n_grid)
    c_v, w_v, _ = _log_quantile_bins(feat_counts[c_pos_m].astype(np.float64), n_grid)
    if n_u.size < 2 or c_v.size < 2:
        return None

    # Ensure strictly increasing grid for interpolation (tiny deduplication if ties occurred)
    ou = np.argsort(n_u); n_u, w_u = n_u[ou], w_u[ou]
    ov = np.argsort(c_v); c_v, w_v = c_v[ov], w_v[ov]
    s_grid = max(float(np.dot(w_u, n_u)), 1.0)
    d_u = n_u / np.sqrt(s_grid)
    r_v = c_v / np.sqrt(s_grid)

    for _ in range(max_iter):
        M = _censored_poisson_mean(d_u[:, None] * r_v[None, :], cap)
        col_m = np.maximum((w_u[:, None] * M).sum(axis=0), 1e-12)
        r_ratio = c_v / col_m
        r_v = r_v * np.clip(r_ratio, 0.2, 5.0)
        M = _censored_poisson_mean(d_u[:, None] * r_v[None, :], cap)
        row_m = np.maximum((M * w_v[None, :]).sum(axis=1), 1e-12)
        d_ratio = n_u / row_m
        d_u = d_u * np.clip(d_ratio, 0.2, 5.0)
        if max(float(np.max(np.abs(r_ratio - 1.0))), float(np.max(np.abs(d_ratio - 1.0)))) < 1e-6:
            break

    M = _censored_poisson_mean(d_u[:, None] * r_v[None, :], cap)
    M_lin = np.outer(n_u, c_v) / max(float(np.dot(w_v, c_v)), 1.0)
    Delta = M - M_lin
    if float(np.max(np.abs(Delta))) <= 1e-12:
        return None

    # Fisher-Rao-weighted rank-R SVD (matches C_bio's 1/n_i cell and 1/sqrt(pi_j) feature weighting)
    rw = np.sqrt(w_u) / np.maximum(n_u, 1.0)
    cw = np.sqrt(w_v) / np.sqrt(np.maximum(c_v, 1.0))
    Dw = rw[:, None] * Delta * cw[None, :]
    U, s, Vt = np.linalg.svd(Dw, full_matrices=False)
    if s.size == 0 or s[0] <= 1e-12:
        return None
    s2 = s * s
    e_cum = np.cumsum(s2) / max(float(np.sum(s2)), 1e-30)
    r_auto = int(np.searchsorted(e_cum, 1.0 - 1e-4)) + 1
    r_use = min(int(s.size), r_auto if rank is None else min(int(rank), int(np.sum(s > 1e-4 * s[0]))))
    if r_use == 0:
        return None

    A_grid = (U[:, :r_use] * s[:r_use][None, :]) / rw[:, None]  # (G_d, R)
    B_grid = Vt[:r_use, :].T / cw[:, None]                      # (G_r, R)
    A_grid_norm = A_grid / np.maximum(n_u[:, None], 1.0)

    log_n_u = np.log(np.maximum(n_u, 1.0))
    log_c_v = np.log(np.maximum(c_v, 1.0))
    log_c_all = np.log(np.maximum(feat_counts.astype(np.float64), 1.0))
    B_sat = np.empty((feat_counts.size, r_use), dtype=np.float32)
    for k in range(r_use):
        bk = np.interp(log_c_all, log_c_v, B_grid[:, k])
        bk = np.where(c_pos_m, bk, 0.0)
        B_sat[:, k] = bk.astype(np.float32)

    alpha_sat = _eval_saturation_alpha(cell_nfrag, log_n_u, A_grid_norm)
    return B_sat, alpha_sat, log_n_u.astype(np.float64), A_grid_norm.astype(np.float64)


def _eval_saturation_alpha(
    cell_nfrag: np.ndarray,
    log_n_grid: np.ndarray,
    A_grid_norm: np.ndarray,
) -> np.ndarray:
    """Evaluate frozen rank-R censored-Poisson saturation coefficients alpha_sat(n_i) for zero-drift transform()."""
    r_use = A_grid_norm.shape[1]
    out = np.zeros((cell_nfrag.size, r_use), dtype=np.float32)
    ok = cell_nfrag >= 2.0
    if not np.any(ok) or log_n_grid.size == 0:
        return out
    ln = np.log(np.maximum(cell_nfrag[ok].astype(np.float64), 1.0))
    for k in range(r_use):
        out[ok, k] = np.interp(ln, log_n_grid, A_grid_norm[:, k]).astype(np.float32)
    return out


def _build_gc_bin_basis(bin_id: np.ndarray, pi_emp: np.ndarray, n_bins: int) -> Tuple[np.ndarray, np.ndarray]:
    """Build strictly non-negative partition-of-unity GC basis B[j, b] = pi_emp[j] * 1[bin(j) == b]."""
    B = np.zeros((pi_emp.size, n_bins), dtype=np.float64)
    B[np.arange(pi_emp.size), bin_id] = pi_emp
    return B.astype(np.float32), B.sum(axis=0).astype(np.float64)


def _compute_cell_gc_coeffs(h_bins: np.ndarray, bin_mass: np.ndarray) -> np.ndarray:
    """Normalize per-cell GC bin tilts so sum_b alpha_{i,b} * bin_mass[b] = 1."""
    denom = h_bins.astype(np.float64) @ bin_mass
    safe = np.where(denom > 1e-12, denom, 1.0)
    alpha = np.where(
        (denom > 1e-12)[:, None],
        h_bins.astype(np.float64) / safe[:, None],
        1.0 / max(float(bin_mass.sum()), 1e-12),
    )
    return alpha.astype(np.float32)


def _build_batch_gc_basis(
    X_csr: SparseLike,
    batch_codes: np.ndarray,
    n_batches: int,
    gc_bin_id: np.ndarray,
    n_gc_bins: int,
    h_bins: np.ndarray,
    pi_global: np.ndarray,
    batch_feat_counts: Optional[Sequence[np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extend partition-of-unity null basis from GC_bin to (batch x GC_bin) with zero new constants.

    Each batch g has its own empirical feature marginal pi^{(g)}_j (shrunk gently to global pi only
    if a batch has zero total fragments), and cell i in batch g places all weight strictly on columns
    [g * n_gc_bins : (g + 1) * n_gc_bins], canceling batch/donor/chemistry marginal accessibility
    and per-batch GC skew natively inside the exact same hollow U-statistic operator.
    """
    n_cells, n_feat = X_csr.shape
    n_cols = n_batches * n_gc_bins
    B_bg = np.zeros((n_feat, n_cols), dtype=np.float32)
    batch_bin_mass = np.zeros((n_batches, n_gc_bins), dtype=np.float64)
    alpha_bg = np.zeros((n_cells, n_cols), dtype=np.float32)

    feat_ar = np.arange(n_feat)
    for g in range(n_batches):
        m_g = batch_codes == g
        if batch_feat_counts is not None:
            cnt_g = np.asarray(batch_feat_counts[g], dtype=np.float64)
        else:
            ind_g = m_g.astype(np.float64)
            cnt_g = np.asarray(ind_g @ X_csr).ravel().astype(np.float64)
        tot_g = float(cnt_g.sum())
        pi_g = (cnt_g / tot_g) if tot_g > 0.0 else pi_global
        off = g * n_gc_bins
        B_bg[feat_ar, off + gc_bin_id] = pi_g.astype(np.float32)
        bm_g = B_bg[:, off : off + n_gc_bins].sum(axis=0).astype(np.float64)
        batch_bin_mass[g] = bm_g
        if np.any(m_g):
            alpha_bg[m_g, off : off + n_gc_bins] = _compute_cell_gc_coeffs(h_bins[m_g], bm_g)

    return B_bg, alpha_bg, batch_bin_mass


# Backward-compatible aliases used by footprinting/linking/tests
_build_gl4_gc_basis = _build_gc_bin_basis
_compute_cell_gl4_coeffs = _compute_cell_gc_coeffs


def _robust_repeat_cap_from_col_sums(col_s: np.ndarray, n_c: int, disp_slope: float) -> float:
    n_f = int(col_s.size)
    if n_c <= 0 or n_f <= 0:
        return 2.0
    col_means = col_s / float(n_c)
    nz_cm = col_means[col_means > 0.0]
    # Robust bulk mean_per_bin uses trimmed/q90-capped column means so even 2%-5% satellite repeat
    # contamination (mean=500) cannot inflate the baseline repeat ceiling or wipe out real columns!
    mu_q90 = float(np.quantile(nz_cm, 0.90)) if nz_cm.size > 0 else 0.0
    mean_per_bin = float(np.minimum(col_means, max(mu_q90 * 20.0, 1.0)).sum()) / float(n_f)
    s_pos = max(float(disp_slope), 0.0)
    if s_pos <= 1e-6:
        return float(max(2, int(np.ceil(20.0 * mean_per_bin))))
    # NB2(r=1/a1) tail scales with a1 * mu_q90; immune up to 10% satellite repeat columns!
    return float(max(2, int(np.ceil(20.0 * mean_per_bin + 45.0 * s_pos * mu_q90))))


def _robust_repeat_cap(X_mat: SparseLike, inv_fano: float, disp_slope: float) -> float:
    n_c = int(X_mat.shape[0])
    col_s = np.asarray(X_mat.sum(axis=0)).ravel().astype(np.float64) * float(inv_fano)
    return _robust_repeat_cap_from_col_sums(col_s, n_c, disp_slope)


def _build_disjoint_enhancer_view(
    X_leaf: SparseLike,
    leaf_chrom_idx: np.ndarray,
    leaf_start_bp: np.ndarray,
    leaf_width_bp: np.ndarray,
    leaf_gc: np.ndarray,
    merge_sub_enhancer_bins: bool,
    count_fano_scale: float = 1.0,
    count_disp_slope: float = 0.0,
    is_external_matrix: bool = False,
) -> Tuple[SparseLike, np.ndarray, Optional[sp.csc_matrix], float, float, float]:
    """Build molecule-preserving disjoint enhancer tiles (merging sub-300 bp leaves to 2x width).

    Supports both in-memory CSR matrices and disk-backed CompactChromatinStore without unnecessary copies.
    """
    n_cells, n_leaves = X_leaf.shape
    base_bp = int(np.median(leaf_width_bp)) if n_leaves > 0 else 512

    inv_fano = 1.0 / max(float(count_fano_scale), 1.0)
    has_fano = inv_fano < 1.0 - 1e-9

    if isinstance(X_leaf, CompactChromatinStore):
        # Disk-backed store: keep streaming zero-copy store when already >= 300 bp or unmerged!
        tot_sum = float(X_leaf.sum()) * inv_fano
        if not merge_sub_enhancer_bins or base_bp > 300:
            mean_per_bin = tot_sum / max(float(n_cells * max(n_leaves, 1)), 1.0)
            cap_val = _robust_repeat_cap(X_leaf, inv_fano, count_disp_slope)
            if has_fano or (X_leaf.nnz > 0 and float(X_leaf.data.max()) * inv_fano > cap_val):
                out_dt = np.float32 if has_fano else (
                    np.uint8 if (np.issubdtype(X_leaf.dtype, np.integer) and cap_val <= 255.0) else (
                        np.uint16 if (np.issubdtype(X_leaf.dtype, np.integer) and cap_val <= 65535.0) else np.float32
                    )
                )
                def _cap_iter():
                    for _, _, Xc in X_leaf.iter_row_chunks(32768, dtype=np.float32):
                        if has_fano and Xc.nnz > 0:
                            Xc.data *= np.float32(inv_fano)
                        if Xc.nnz > 0 and float(Xc.data.max()) > cap_val:
                            np.minimum(Xc.data, cap_val, out=Xc.data)
                        yield Xc
                X_cap = CompactChromatinStore.from_row_chunks(_cap_iter(), shape=X_leaf.shape, dtype=out_dt, store_dir=None, build_csc=True)
                return X_cap, leaf_gc.astype(np.float32), None, cap_val, count_fano_scale, count_disp_slope
            return X_leaf, leaf_gc.astype(np.float32), None, cap_val, count_fano_scale, count_disp_slope
        # Stream chunk-by-chunk through disjoint 2x merge into a fresh compact store (bounded RAM!)
        win_bp = 2 * base_bp
        chr64 = leaf_chrom_idx.astype(np.int64)
        st64 = leaf_start_bp.astype(np.int64)
        keys = (chr64 << 36) | (st64 // win_bp)
        u, inv = np.unique(keys, return_inverse=True)
        n_u = int(u.size)
        M = sp.csr_matrix(
            (np.ones(n_leaves, dtype=np.float32), (np.arange(n_leaves, dtype=np.int32), inv.astype(np.int32))),
            shape=(n_leaves, n_u),
        )
        mean_per_bin = tot_sum / max(float(n_cells * max(n_u, 1)), 1.0)
        col_s_m0 = np.asarray(M.T @ (np.asarray(X_leaf.sum(axis=0)).ravel().astype(np.float64) * inv_fano)).ravel()
        cap_val = _robust_repeat_cap_from_col_sums(col_s_m0, n_cells, count_disp_slope)
        out_dt = np.float32 if has_fano else (
            np.uint8 if (np.issubdtype(X_leaf.dtype, np.integer) and cap_val <= 255.0) else (
                np.uint16 if (np.issubdtype(X_leaf.dtype, np.integer) and cap_val <= 65535.0) else np.float32
            )
        )
        # Pass 1: re-estimate merged variance function (if overdispersed) and count merged column totals
        eff_fano_s, eff_slope_s = count_fano_scale, count_disp_slope
        if (is_external_matrix or has_fano or eff_slope_s > 0.0) and X_leaf.nnz > 0:
            # Stream raw merged counts into a lightweight temporary store to compute exact merged (a0, a1)
            def _raw_m_iter():
                for _, _, Xc in X_leaf.iter_row_chunks(32768, dtype=np.float32):
                    yield (Xc @ M).tocsr()
            X_raw_m = CompactChromatinStore.from_row_chunks(_raw_m_iter(), shape=(n_cells, n_u), dtype=np.float32, store_dir=None, build_csc=False)
            eff_fano_s, eff_slope_s = _estimate_noise_variance_function(X_raw_m)
            inv_fano = 1.0 / max(eff_fano_s, 1.0)
            has_fano = inv_fano < 1.0 - 1e-9
            tot_sum = float(X_leaf.sum()) * inv_fano
            mean_per_bin = tot_sum / max(float(n_cells * max(n_u, 1)), 1.0)
            col_s_m1 = np.asarray(X_raw_m.sum(axis=0)).ravel().astype(np.float64) * inv_fano
            cap_val = _robust_repeat_cap_from_col_sums(col_s_m1, n_cells, eff_slope_s)
            out_dt = np.float32 if has_fano else out_dt
        ct = np.zeros(n_u, dtype=np.float64)
        for _, _, Xc in X_leaf.iter_row_chunks(32768, dtype=np.float32):
            Xm = (Xc @ M).tocsr()
            if has_fano and Xm.nnz > 0:
                Xm.data *= np.float32(inv_fano)
            if Xm.nnz > 0 and float(Xm.data.max()) > cap_val:
                np.minimum(Xm.data, cap_val, out=Xm.data)
            ct += np.asarray(Xm.sum(axis=0)).ravel()
        keep = ct >= 2.0
        if not np.any(keep):
            keep = ct > 0.0
        keep_idx = np.flatnonzero(keep).astype(np.int32)
        M_k_csr = M[:, keep_idx].tocsr()
        def _merge_iter():
            for _, _, Xc in X_leaf.iter_row_chunks(32768, dtype=np.float32):
                Xm = (Xc @ M_k_csr).tocsr()
                if has_fano and Xm.nnz > 0:
                    Xm.data *= np.float32(inv_fano)
                if Xm.nnz > 0 and float(Xm.data.max()) > cap_val:
                    np.minimum(Xm.data, cap_val, out=Xm.data)
                yield Xm
        Xa_store = CompactChromatinStore.from_row_chunks(_merge_iter(), shape=(n_cells, int(keep_idx.size)), dtype=out_dt, store_dir=None, build_csc=True)
        M_k = M[:, keep].tocsc().astype(np.float32)
        lc = np.asarray(X_leaf.sum(axis=0)).ravel().astype(np.float64)
        w_sum = np.asarray(lc @ M_k).ravel()
        cnt_l = np.maximum(np.asarray(M_k.sum(axis=0)).ravel(), 1.0)
        g_k = np.where(
            w_sum > 0.0,
            np.asarray((lc * leaf_gc.astype(np.float64)) @ M_k).ravel() / np.maximum(w_sum, 1e-12),
            np.asarray(leaf_gc.astype(np.float64) @ M_k).ravel() / cnt_l,
        ).astype(np.float32)
        return Xa_store, g_k, M_k, cap_val, eff_fano_s, eff_slope_s

    X_raw = X_leaf if (sp.isspmatrix_csr(X_leaf) and X_leaf.dtype == np.float32) else X_leaf.tocsr().astype(np.float32)

    if not merge_sub_enhancer_bins or base_bp > 300:
        X_in = X_raw
        if has_fano and X_in.nnz > 0:
            X_in = X_in.copy()
            X_in.data *= np.float32(inv_fano)
        mean_per_bin = float(X_in.sum()) / max(float(n_cells * max(n_leaves, 1)), 1.0)
        cap_val = _robust_repeat_cap(X_leaf, inv_fano, count_disp_slope)
        if X_in.nnz > 0 and float(X_in.data.max()) > cap_val:
            X_in = X_in.copy()
            np.minimum(X_in.data, cap_val, out=X_in.data)
        return X_in, leaf_gc.astype(np.float32), None, cap_val, count_fano_scale, count_disp_slope

    win_bp = 2 * base_bp
    chr64 = leaf_chrom_idx.astype(np.int64)
    st64 = leaf_start_bp.astype(np.int64)
    b = st64 // win_bp
    keys = (chr64 << 36) | b
    u, inv = np.unique(keys, return_inverse=True)
    n_u = int(u.size)
    M = sp.csr_matrix(
        (np.ones(n_leaves, dtype=np.float32), (np.arange(n_leaves, dtype=np.int32), inv.astype(np.int32))),
        shape=(n_leaves, n_u),
    )
    Xa = (X_raw @ M).tocsr()
    # Re-estimate variance function on merged 2x tiles (boundary-split cuts re-pair inside merged tiles!)
    eff_fano, eff_slope = count_fano_scale, count_disp_slope
    if (is_external_matrix or has_fano or eff_slope > 0.0) and Xa.nnz > 0:
        fano_m, slope_m = _estimate_noise_variance_function(Xa)
        eff_fano, eff_slope = fano_m, slope_m
        if eff_fano > 1.0 + 1e-9:
            Xa.data *= np.float32(1.0 / eff_fano)
    X_in = X_raw
    mean_per_bin = float(Xa.sum()) / max(float(n_cells * max(n_u, 1)), 1.0)
    cap_val = _robust_repeat_cap(Xa, 1.0, eff_slope)
    if Xa.nnz > 0 and float(Xa.data.max()) > cap_val:
        np.minimum(Xa.data, cap_val, out=Xa.data)
    ct = np.asarray(Xa.sum(axis=0)).ravel()
    keep = ct >= 2.0
    if not np.any(keep):
        keep = ct > 0.0
    Xa = Xa[:, keep].tocsr()
    if Xa.dtype != np.float32:
        Xa = Xa.astype(np.float32)
    M_k = M[:, keep].tocsc().astype(np.float32)

    lc = np.asarray(X_in.sum(axis=0)).ravel().astype(np.float64)
    w_sum = np.asarray(lc @ M_k).ravel()
    cnt_l = np.maximum(np.asarray(M_k.sum(axis=0)).ravel(), 1.0)
    g_k = np.where(
        w_sum > 0.0,
        np.asarray((lc * leaf_gc.astype(np.float64)) @ M_k).ravel() / np.maximum(w_sum, 1e-12),
        np.asarray(leaf_gc.astype(np.float64) @ M_k).ravel() / cnt_l,
    ).astype(np.float32)
    return Xa, g_k, M_k, cap_val, eff_fano, eff_slope


class _CpuMatvecCache:
    """Pre-caches contiguous int64 indptr + int32 indices once (prevents 38 GB re-copy per matvec!)."""
    def __init__(self, X_csr: SparseLike):
        self.X_csr = X_csr
        self.is_store = isinstance(X_csr, CompactChromatinStore)
        if self.is_store:
            self.indptr = X_csr.indptr
            self.indices = X_csr.indices
            self.store_dtype = X_csr.dtype
            self.data_u8 = X_csr.data if X_csr.dtype == np.dtype(np.uint8) else None
            self.data_f32 = X_csr.data if X_csr.dtype == np.dtype(np.float32) else None
            self.has_csc = bool(
                X_csr.has_csc and X_csr.csc_indptr is not None
                and X_csr.dtype in (np.dtype(np.uint8), np.dtype(np.float32))
            )
            self.csc_indptr = X_csr.csc_indptr
            self.csc_indices = X_csr.csc_indices
            self.csc_data_u8 = X_csr.csc_data if X_csr.dtype == np.dtype(np.uint8) else None
            self.csc_data_f32 = X_csr.csc_data if X_csr.dtype == np.dtype(np.float32) else None
        else:
            self.indptr = np.ascontiguousarray(X_csr.indptr, dtype=np.int64)
            self.indices = np.ascontiguousarray(X_csr.indices, dtype=np.int32)
            self.data_f32 = np.ascontiguousarray(X_csr.data, dtype=np.float32)
            self.data_u8 = None
            # Precompute CSC twin once for atomic-free feature-parallel Phase-2 CPU matvecs!
            X_csc = X_csr.tocsc()
            self.has_csc = True
            self.csc_indptr = np.ascontiguousarray(X_csc.indptr, dtype=np.int64)
            self.csc_indices = np.ascontiguousarray(X_csc.indices, dtype=np.int32)
            self.csc_data_f32 = np.ascontiguousarray(X_csc.data, dtype=np.float32)
            self.csc_data_u8 = None



def _compute_cell_content_hashes(X_csr: SparseLike) -> np.ndarray:
    """Compute deterministic 64-bit content hashes per cell from its sparse (indices, data).

    Invariant to cell row permutation and CompactChromatinStore chunk boundaries.
    """
    n_cells = int(X_csr.shape[0])
    out = np.zeros(n_cells, dtype=np.uint64)
    mask64 = np.uint64(0xFFFFFFFFFFFFFFFF)
    mult1 = np.uint64(0x9E3779B97F4A7C15)
    mult2 = np.uint64(0xBF58476D1CE4E5B9)
    mult3 = np.uint64(0x94D049BB133111EB)

    def _hash_chunk(Xc: sp.csr_matrix, dst: np.ndarray) -> None:
        m_c = int(Xc.shape[0])
        if m_c == 0:
            return
        ip = Xc.indptr
        lens = np.diff(ip)
        nz_r = np.flatnonzero(lens > 0)
        if nz_r.size == 0:
            return
        ix = Xc.indices.astype(np.uint64)
        dv = np.rint(Xc.data.astype(np.float64) * 1024.0).astype(np.int64).view(np.uint64)
        eh = ((ix * mult1) ^ (dv * mult2)) & mask64
        eh = ((eh ^ (eh >> np.uint64(30))) * mult3) & mask64
        h_nz = np.add.reduceat(eh, ip[nz_r])
        h_nz = (h_nz ^ (lens[nz_r].astype(np.uint64) * mult1)) & mask64
        h_nz = ((h_nz ^ (h_nz >> np.uint64(30))) * mult2) & mask64
        h_nz = ((h_nz ^ (h_nz >> np.uint64(27))) * mult3) & mask64
        dst[nz_r] = h_nz ^ (h_nz >> np.uint64(31))

    if isinstance(X_csr, CompactChromatinStore):
        for r0, r1, Xc in X_csr.iter_row_chunks(32768, dtype=np.float32):
            _hash_chunk(Xc, out[r0:r1])
    else:
        _hash_chunk(X_csr, out)
    return out


def _pair_t1_cov_cpp_or_py(
    X_csr: SparseLike,
    inv_d: np.ndarray,
    pj_s: np.ndarray,
    pk_s: np.ndarray,
) -> np.ndarray:
    """Compute exact t1[b] = sum_i inv_d[i] * X_i,pj_s[b] * X_i,pk_s[b] in O(nnz) via C++20 or Python fallback.
    Expects (pj_s, pk_s) already lexicographically sorted with pj_s < pk_s.
    """
    n_cells, n_feat = X_csr.shape
    n_p = int(pj_s.size)
    if n_p == 0:
        return np.zeros(0, dtype=np.float64)
    p_ip = np.zeros(n_feat + 1, dtype=np.int64)
    np.add.at(p_ip[1:], pj_s, 1)
    np.cumsum(p_ip, out=p_ip)
    pk_c = np.ascontiguousarray(pk_s, dtype=np.int32)
    t1 = np.zeros(n_p, dtype=np.float64)
    lib = get_native_lib()
    is_store = isinstance(X_csr, CompactChromatinStore)
    if lib is not None and hasattr(lib, "intaglio_local_band_cov"):
        if is_store:
            for r0, r1, Xc in X_csr.iter_row_chunks(32768, dtype=np.float32):
                if Xc.nnz == 0:
                    continue
                if not Xc.has_sorted_indices:
                    Xc.sort_indices()
                lib.intaglio_local_band_cov(
                    np.ascontiguousarray(Xc.indptr, dtype=np.int64).ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    np.ascontiguousarray(Xc.indices, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    np.ascontiguousarray(Xc.data, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    np.ascontiguousarray(inv_d[r0:r1], dtype=np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.c_int32(r1 - r0), ctypes.c_int32(n_feat),
                    p_ip.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    pk_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ctypes.c_int64(n_p),
                    t1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
        else:
            if not X_csr.has_sorted_indices:
                X_csr.sort_indices()
            lib.intaglio_local_band_cov(
                np.ascontiguousarray(X_csr.indptr, dtype=np.int64).ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                np.ascontiguousarray(X_csr.indices, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                np.ascontiguousarray(X_csr.data, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                inv_d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int32(n_cells), ctypes.c_int32(n_feat),
                p_ip.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                pk_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int64(n_p),
                t1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
    else:
        chunk_iter = (
            X_csr.iter_row_chunks(8192, dtype=np.float32)
            if is_store
            else ((s0, min(n_cells, s0 + 8192), X_csr if (s0 == 0 and n_cells <= 8192) else X_csr[s0 : min(n_cells, s0 + 8192)]) for s0 in range(0, n_cells, 8192))
        )
        for r0, r1, Xc in chunk_iter:
            if Xc.nnz == 0:
                continue
            sw = np.sqrt(inv_d[r0:r1])
            rr = np.repeat(np.arange(r1 - r0, dtype=np.int32), np.diff(Xc.indptr))
            Xw = sp.csr_matrix((Xc.data.astype(np.float64) * sw[rr], Xc.indices, Xc.indptr), shape=Xc.shape).tocsc()
            t1 += np.asarray(Xw[:, pj_s].multiply(Xw[:, pk_s]).sum(axis=0)).ravel()
    return t1


def _compositional_pos_spike(
    wf: np.ndarray,
    pi_vec: np.ndarray,
    var_res: np.ndarray,
) -> Tuple[float, Optional[np.ndarray]]:
    """Exact rank-1 positive eigencomponent of compositional heteroskedasticity bias E_comp.

    For independent features with heterogeneous Fano phi_j = var_j / pi_j, cell-total centering
    r_ij = X_ij - n_i * pi_j creates exact rank-2 off-diagonal bias
      E_comp = -(w*pi)(w*v)^T - (w*v)(w*pi)^T + (sum v)(w*pi)(w*pi)^T.
    Its unique positive eigenvalue lam_pos >= 0 is identically 0 when Fano is constant (Poisson,
    fragments, uniform paired), and exactly removes the spurious rank-1 compositional spike on
    heterogeneous-Fano matrices (e.g. NB2 r=0.25..0.5 at large N) in O(P) time with zero free knobs.
    """
    a = wf.astype(np.float64) * pi_vec.astype(np.float64)
    b = wf.astype(np.float64) * var_res.astype(np.float64)
    c = float(var_res.sum())
    na = float(np.linalg.norm(a))
    if na < 1e-30:
        return 0.0, None
    q1 = a / na
    alpha = float(q1 @ b)
    b_perp = b - alpha * q1
    nb = float(np.linalg.norm(b_perp))
    if nb < 1e-30:
        return 0.0, None
    q2 = b_perp / nb
    m11 = c * na * na - 2.0 * na * alpha
    m12 = -na * nb
    lam_pos = 0.5 * (m11 + float(np.sqrt(m11 * m11 + 4.0 * m12 * m12)))
    if lam_pos <= 1e-18:
        return 0.0, None
    vn = float(np.hypot(lam_pos, m12))
    u_pos = ((lam_pos / vn) * q1 + (m12 / vn) * q2).astype(np.float32)
    return float(lam_pos), u_pos


def _build_hollow_and_br_state(
    X_csr: SparseLike,
    wf: np.ndarray,
    B_gc: np.ndarray,
    alpha_gc: np.ndarray,
    omega: np.ndarray,
    feat_chrom: np.ndarray,
    feat_start: np.ndarray,
    feat_width: np.ndarray,
    bio_cov_factors: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    allow_local_straddling: bool = True,
    band_bp: int = 1000,
    repeat_cap: float = float("inf"),
) -> Tuple[sp.csr_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact zero-diagonal + optional same-chrom <=1kb straddling correction E_tot for mode=0,
    and variance-matched per-feature scaling c_scale = sqrt(var_res / s_x2) for the unified Block-Rademacher
    hollow Wishart null (one rule for all count regimes: Poisson, binary, paired insertions, NB2, overdispersed).

    Returns (E_tot, c_scale, var_res, inv_d).
    """
    n_cells, n_feat = X_csr.shape
    ni = np.asarray(X_csr.sum(axis=1)).ravel().astype(np.float64)
    wi = omega.astype(np.float64)
    ok = (ni >= 2.0) & (wi > 0.0)
    inv_d = np.ascontiguousarray(np.where(ok, wi / np.maximum(ni * (ni - 1.0), 1.0), 0.0), dtype=np.float64)

    B64 = B_gc.astype(np.float64)
    a64 = alpha_gc.astype(np.float64)
    cap_thresh = float(repeat_cap) - 1e-4 if np.isfinite(repeat_cap) and repeat_cap > 0.0 else float("inf")
    is_store = isinstance(X_csr, CompactChromatinStore)
    if is_store:
        s_x2 = np.zeros(n_feat, dtype=np.float64)
        col_w = np.zeros(n_feat, dtype=np.float64)
        col_w_clip = np.zeros(n_feat, dtype=np.float64)
        AX = np.zeros((B64.shape[1], n_feat), dtype=np.float64)
        W_ax = (inv_d * ni)[:, None] * a64
        for r0, r1, Xc in X_csr.iter_row_chunks(32768, dtype=np.float32):
            if Xc.nnz == 0:
                continue
            X2c = Xc.copy()
            X2c.data = X2c.data.astype(np.float64) ** 2
            s_x2 += np.asarray(inv_d[r0:r1] @ X2c).ravel()
            col_w += np.asarray(inv_d[r0:r1] @ Xc).ravel()
            if np.isfinite(cap_thresh) and float(Xc.data.max()) >= cap_thresh:
                m_cl = Xc.data >= cap_thresh
                Xcl = sp.csr_matrix((np.where(m_cl, Xc.data, 0.0).astype(np.float32), Xc.indices, Xc.indptr), shape=Xc.shape)
                col_w_clip += np.asarray(inv_d[r0:r1] @ Xcl).ravel()
            AX += W_ax[r0:r1].T @ Xc
    else:
        X2 = X_csr.copy()
        X2.data = X2.data.astype(np.float64) ** 2
        s_x2 = np.asarray(inv_d @ X2).ravel()
        col_w = np.asarray(inv_d @ X_csr).ravel()
        col_w_clip = np.zeros(n_feat, dtype=np.float64)
        if np.isfinite(cap_thresh) and X_csr.nnz > 0 and float(X_csr.data.max()) >= cap_thresh:
            m_cl = X_csr.data >= cap_thresh
            Xcl = sp.csr_matrix((np.where(m_cl, X_csr.data, 0.0).astype(np.float32), X_csr.indices, X_csr.indptr), shape=X_csr.shape)
            col_w_clip = np.asarray(inv_d @ Xcl).ravel()
        AX = (((inv_d * ni)[:, None] * a64).T) @ X_csr
    s_xmu = np.sum(B64 * AX.T, axis=1)
    M_ab = (a64.T * (inv_d * ni * ni)[None, :]) @ a64
    s_mu2 = np.sum((B64 @ M_ab) * B64, axis=1)
    var_tot = np.maximum(s_x2 - 2.0 * s_xmu + s_mu2, 0.0)

    if bio_cov_factors is not None:
        L1_b, M_bio_b = bio_cov_factors
        bio_var_raw = np.maximum(np.sum((L1_b @ M_bio_b) * L1_b, axis=1), 0.0)
        var_res = np.maximum(var_tot - bio_var_raw, 0.0)
    else:
        bio_var_raw = None
        var_res = var_tot

    wf64 = wf.astype(np.float64)
    # mode=0 subtracts col_w on diagonal; E_tot subtracts the remaining (var_res - col_w) -> exact noise diag == 0!
    h_jj = (wf64 ** 2) * (var_tot - col_w)
    D_corr = sp.diags(h_jj.astype(np.float32), format="csr")
    # Restore exact Poisson baseline variance strictly for entries clipped at repeat_cap
    # (identically 0 on unclipped matrices -> zero Jensen bias; prevents null-edge collapse on clipped repeats!)
    var_null = np.maximum(var_res, col_w_clip)
    c_scale = np.ascontiguousarray(
        np.sqrt(np.where(s_x2 > 1e-30, var_null / np.maximum(s_x2, 1e-30), 0.0)),
        dtype=np.float64,
    )

    if (not allow_local_straddling) or n_feat < 4 or n_cells < 2:
        return D_corr, c_scale, var_null, inv_d, var_res

    fc = np.asarray(feat_chrom, dtype=np.int32)
    fs = np.asarray(feat_start, dtype=np.int64)
    fe = fs + np.asarray(feat_width, dtype=np.int64)
    local_lags = []
    lag = 1
    while lag < n_feat:
        m = (fc[:-lag] == fc[lag:]) & ((fs[lag:] - fe[:-lag]) < int(band_bp))
        idx = np.flatnonzero(m)
        if idx.size == 0:
            break
        local_lags.append((lag, idx.astype(np.int32), (idx + lag).astype(np.int32)))
        lag += 1
    if not local_lags:
        return D_corr, c_scale, var_null, inv_d, var_res

    far_j_l, far_k_l = [], []
    far_lo, far_hi = 2 * int(band_bp), 10 * int(band_bp)
    lag_f = max(2, local_lags[-1][0] + 1)
    while lag_f < n_feat and len(far_j_l) < 4:
        gaps = fs[lag_f:] - fe[:-lag_f]
        m_f = (fc[:-lag_f] == fc[lag_f:]) & (gaps >= far_lo) & (gaps <= far_hi)
        idx_f = np.flatnonzero(m_f)
        if idx_f.size > 0:
            if idx_f.size > 4096:
                idx_f = idx_f[:: max(1, idx_f.size // 4096)]
            far_j_l.append(idx_f.astype(np.int32))
            far_k_l.append((idx_f + lag_f).astype(np.int32))
        elif np.any((fc[:-lag_f] == fc[lag_f:]) & (gaps < far_lo)):
            pass
        else:
            break
        lag_f += 1

    def _pair_raw_cov(pj_a: np.ndarray, pk_a: np.ndarray) -> np.ndarray:
        ord_p = np.lexsort((pk_a, pj_a))
        pj_s = pj_a[ord_p]
        pk_s = pk_a[ord_p]
        t1 = _pair_t1_cov_cpp_or_py(X_csr, inv_d, pj_s, pk_s)
        t23 = -np.einsum("pb,bp->p", B64[pj_s], AX[:, pk_s]) - np.einsum("pb,bp->p", B64[pk_s], AX[:, pj_s])
        t4 = np.einsum("pa,pa->p", B64[pj_s] @ M_ab, B64[pk_s])
        cov_s = t1 + t23 + t4
        out = np.empty_like(cov_s)
        out[ord_p] = cov_s
        return out

    r_far = 0.0
    if far_j_l:
        fj = np.concatenate(far_j_l)
        fk = np.concatenate(far_k_l)
        c_far = _pair_raw_cov(fj, fk)

        d_far = np.sqrt(np.maximum(col_w[fj] * col_w[fk], 0.0))
        den_f = float(d_far.sum())
        if den_f > 1e-18:
            r_far = max(0.0, float(c_far.sum()) / den_f)

    all_pj = np.concatenate([x[1] for x in local_lags])
    all_pk = np.concatenate([x[2] for x in local_lags])
    all_c = _pair_raw_cov(all_pj, all_pk)

    all_d = np.sqrt(np.maximum(col_w[all_pj] * col_w[all_pk], 0.0))
    all_gap = np.maximum(fs[all_pk] - fe[all_pj], 0)
    gap_bin = np.where(all_gap == 0, 0, 1 + (all_gap - 1) // 100)

    out_j, out_k, out_v = [], [], []
    diag_var = np.maximum(var_tot, 1e-30)
    for gb in np.unique(gap_bin):
        mb = gap_bin == gb
        den_b = float(all_d[mb].sum())
        if den_b <= 1e-18:
            continue
        c_b = all_c[mb]
        r_loc = float(c_b.sum()) / den_b
        rho_b = r_loc - r_far
        se_b = float(np.sqrt(np.sum((c_b - r_loc * all_d[mb]) ** 2))) / den_b if c_b.size >= 4 else 0.0
        if rho_b > max(1e-6, 3.0 * se_b):
            pj_b = all_pj[mb]
            pk_b = all_pk[mb]
            d_b = all_d[mb]
            e_raw = np.clip(c_b - r_far * d_b, 0.0, np.sqrt(diag_var[pj_b] * diag_var[pk_b]))
            out_j.append(pj_b)
            out_k.append(pk_b)
            out_v.append(wf64[pj_b] * wf64[pk_b] * e_raw)

    if not out_j:
        return D_corr, c_scale, var_null, inv_d, var_res

    pj = np.concatenate(out_j)
    pk = np.concatenate(out_k)
    ev = np.concatenate(out_v)
    r_all = np.concatenate([pj, pk])
    c_all = np.concatenate([pk, pj])
    E_off = sp.csr_matrix((np.concatenate([ev, ev]).astype(np.float32), (r_all, c_all)), shape=(n_feat, n_feat))
    return (E_off + D_corr).tocsr(), c_scale, var_null, inv_d, var_res


def _build_within_block_matrix(
    X_csr: SparseLike,
    wf: np.ndarray,
    inv_d: np.ndarray,
    c_scale: np.ndarray,
    var_res: np.ndarray,
    blk_idx: np.ndarray,
) -> sp.csr_matrix:
    """Build exact within-block symmetric matrix E_blk subtracted from the Block-Rademacher hollow Wishart null."""
    n_feat = int(X_csr.shape[1])
    w64 = wf.astype(np.float64)
    D_blk = sp.diags(((w64 ** 2) * var_res).astype(np.float32), format="csr")
    p_j, p_k = [], []
    lag = 1
    while lag < n_feat:
        ix = np.flatnonzero(blk_idx[:-lag] == blk_idx[lag:])
        if ix.size == 0:
            break
        p_j.append(ix.astype(np.int32))
        p_k.append((ix + lag).astype(np.int32))
        lag += 1
    if not p_j:
        return D_blk
    pj = np.concatenate(p_j)
    pk = np.concatenate(p_k)
    ord_p = np.lexsort((pk, pj))
    pj_s = pj[ord_p]
    pk_s = pk[ord_p]
    t1 = _pair_t1_cov_cpp_or_py(X_csr, inv_d, pj_s, pk_s)
    v_jk = (t1 * c_scale[pj_s] * c_scale[pk_s] * w64[pj_s] * w64[pk_s]).astype(np.float32)
    r_all = np.concatenate([pj_s, pk_s])
    c_all = np.concatenate([pk_s, pj_s])
    E_off = sp.csr_matrix((np.concatenate([v_jk, v_jk]), (r_all, c_all)), shape=(n_feat, n_feat))
    return (E_off + D_blk).tocsr()


def _sparse_br_matvec_cpu(
    X_csr: SparseLike,
    wf: np.ndarray,
    V: np.ndarray,
    cell_hash: np.ndarray,
    inv_d: np.ndarray,
    blk_idx: np.ndarray,
    c_scale: np.ndarray,
    E_blk: sp.csr_matrix,
    seed: int,
) -> np.ndarray:
    """Exact O(nnz) content-hashed Block-Rademacher hollow Wishart matvec (C++20 OpenMP + bit-exact Python fallback)."""
    n_cells, n_feat = X_csr.shape
    v_1d = np.ascontiguousarray(V[:, 0] if V.ndim == 2 else V, dtype=np.float64)
    w64 = wf.astype(np.float64)
    phi_c = np.ascontiguousarray(c_scale * w64 * v_1d, dtype=np.float64)
    blk_i32 = np.ascontiguousarray(blk_idx, dtype=np.int32)
    out_leaf = np.zeros(n_feat, dtype=np.float64)

    lib = get_native_lib()
    is_store = isinstance(X_csr, CompactChromatinStore)
    if lib is not None and hasattr(lib, "intaglio_sparse_br_spmm"):
        if is_store:
            for r0, r1, Xc in X_csr.iter_row_chunks(32768, dtype=np.float32):
                if Xc.nnz == 0:
                    continue
                lib.intaglio_sparse_br_spmm(
                    np.ascontiguousarray(Xc.indptr, dtype=np.int64).ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    np.ascontiguousarray(Xc.indices, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    np.ascontiguousarray(Xc.data, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    np.ascontiguousarray(cell_hash[r0:r1], dtype=np.uint64).ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                    np.ascontiguousarray(inv_d[r0:r1], dtype=np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    blk_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    phi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    c_scale.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.c_int32(r1 - r0), ctypes.c_int32(n_feat),
                    ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
                    out_leaf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
        else:
            lib.intaglio_sparse_br_spmm(
                np.ascontiguousarray(X_csr.indptr, dtype=np.int64).ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                np.ascontiguousarray(X_csr.indices, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                np.ascontiguousarray(X_csr.data, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                cell_hash.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                inv_d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                blk_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                phi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                c_scale.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int32(n_cells), ctypes.c_int32(n_feat),
                ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
                out_leaf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
    else:
        # Exact bit-identical pure-Python chunked fallback
        seed_mix = np.uint64(((int(seed) * 0x9E3779B97F4A7C15) ^ 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF)
        m2 = np.uint64(0xBF58476D1CE4E5B9)
        m3 = np.uint64(0x94D049BB133111EB)
        chunk_iter = (
            X_csr.iter_row_chunks(16384, dtype=np.float32)
            if is_store
            else ((s0, min(n_cells, s0 + 16384), X_csr if (s0 == 0 and n_cells <= 16384) else X_csr[s0 : min(n_cells, s0 + 16384)]) for s0 in range(0, n_cells, 16384))
        )
        for r0, r1, Xc in chunk_iter:
            if Xc.nnz == 0:
                continue
            rr = np.repeat(np.arange(r1 - r0, dtype=np.int32), np.diff(Xc.indptr))
            z = cell_hash[r0:r1][rr] ^ (blk_i32[Xc.indices].astype(np.uint32).astype(np.uint64) * m2) ^ seed_mix
            z = (z ^ (z >> np.uint64(30))) * m2
            z = (z ^ (z >> np.uint64(27))) * m3
            z = z ^ (z >> np.uint64(31))
            sg = np.where((z & np.uint64(1)) == np.uint64(1), -1.0, 1.0)
            Xs = sp.csr_matrix((Xc.data.astype(np.float64) * sg, Xc.indices, Xc.indptr), shape=Xc.shape)
            u = Xs @ phi_c
            out_leaf += c_scale * (Xs.T @ (inv_d[r0:r1] * u))

    y = (w64 * out_leaf).astype(np.float32)
    y = y - (E_blk @ v_1d.astype(np.float32))
    return y[:, None] if V.ndim == 2 else y


def _hollow_matvec_cpu_direct(
    X_csr: SparseLike,
    wf: np.ndarray,
    V: np.ndarray,
    B_gc: np.ndarray,
    alpha_gc: np.ndarray,
    omega: np.ndarray,
    mode: int = 0,
    seed: int = 0,
    cpu_cache: Optional[_CpuMatvecCache] = None,
) -> np.ndarray:
    """C++20/OpenMP hollow U-statistic (mode=0) or Rademacher-Hollow mirror-null (mode=1) matvec."""
    n_cells, n_feat = X_csr.shape
    q = V.shape[1]
    Phi = np.ascontiguousarray(wf[:, None] * V, dtype=np.float32)
    M_gc = (B_gc.T @ Phi).astype(np.float32)
    mu0_V = np.ascontiguousarray(alpha_gc @ M_gc, dtype=np.float32)
    om = np.ascontiguousarray(omega, dtype=np.float32)
    cache = cpu_cache if cpu_cache is not None else _CpuMatvecCache(X_csr)
    lib = get_native_lib()

    # Fast atomic-free feature-parallel path for BOTH CompactChromatinStore (u8) and CSR (f32) with CSC twin (mode=0)!
    if lib is not None and mode == 0 and cache.has_csc and hasattr(lib, "intaglio_hollow_spmm_csr_csc"):
        W_leaf = np.zeros((n_feat, q), dtype=np.float32)
        W_mu0 = np.zeros((n_cells, q), dtype=np.float32)
        is_u8 = cache.data_u8 is not None
        r_ptr = (cache.data_u8 if is_u8 else cache.data_f32).ctypes.data_as(ctypes.c_void_p)
        c_ptr = (cache.csc_data_u8 if is_u8 else cache.csc_data_f32).ctypes.data_as(ctypes.c_void_p)
        lib.intaglio_hollow_spmm_csr_csc(
            cache.indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            cache.indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            r_ptr,
            cache.csc_indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            cache.csc_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            c_ptr,
            ctypes.c_int32(1 if is_u8 else 0),
            ctypes.c_int32(n_cells),
            ctypes.c_int32(n_feat),
            ctypes.c_int32(q),
            Phi.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            mu0_V.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            om.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            W_leaf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            W_mu0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
    elif lib is not None and not cache.is_store:
        W_leaf = np.zeros((n_feat, q), dtype=np.float32)
        W_mu0 = np.zeros((n_cells, q), dtype=np.float32)
        lib.intaglio_hollow_spmm(
            cache.indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            cache.indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            cache.data_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int32(n_cells),
            ctypes.c_int32(n_feat),
            ctypes.c_int32(q),
            Phi.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            mu0_V.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            om.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int32(mode),
            ctypes.c_uint64(seed),
            W_leaf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            W_mu0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
    elif lib is not None and cache.is_store:
        # Chunk-stream CompactChromatinStore through C++20 kernel (bounded RAM for mode=1 or no-CSC!)
        W_leaf = np.zeros((n_feat, q), dtype=np.float32)
        W_mu0 = np.zeros((n_cells, q), dtype=np.float32)
        W_tmp = np.zeros((n_feat, q), dtype=np.float32)
        for c_i, (r0, r1, Xc) in enumerate(X_csr.iter_row_chunks(32768, dtype=np.float32)):
            ip = np.ascontiguousarray(Xc.indptr, dtype=np.int64)
            ix = np.ascontiguousarray(Xc.indices, dtype=np.int32)
            dt = np.ascontiguousarray(Xc.data, dtype=np.float32)
            m0c = np.ascontiguousarray(mu0_V[r0:r1], dtype=np.float32)
            omc = np.ascontiguousarray(om[r0:r1], dtype=np.float32)
            wm_c = np.zeros((r1 - r0, q), dtype=np.float32)
            lib.intaglio_hollow_spmm(
                ip.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ix.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                dt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int32(r1 - r0),
                ctypes.c_int32(n_feat),
                ctypes.c_int32(q),
                Phi.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                m0c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                omc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int32(mode),
                ctypes.c_uint64(seed),
                W_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                wm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            W_leaf += W_tmp
            W_mu0[r0:r1] = wm_c
    else:
        W_leaf = np.zeros((n_feat, q), dtype=np.float64)
        W_mu0 = np.zeros((n_cells, q), dtype=np.float64)
        rng = np.random.default_rng(seed)
        row_sum = np.asarray(X_csr.sum(axis=1)).ravel().astype(np.float64)
        chunk_iter = (
            X_csr.iter_row_chunks(4096, dtype=np.float32)
            if cache.is_store
            else ((s0, min(n_cells, s0 + 4096), X_csr if (s0 == 0 and n_cells <= 4096) else X_csr[s0 : min(n_cells, s0 + 4096)]) for s0 in range(0, n_cells, 4096))
        )
        for s0, s1, Xc in chunk_iter:
            ni = row_sum[s0:s1]
            wi = om[s0:s1].astype(np.float64)
            ok = (ni >= 2.0) & (wi > 0.0)
            if not np.any(ok):
                continue
            m0 = mu0_V[s0:s1].astype(np.float64)
            A = (Xc @ Phi).astype(np.float64) / np.maximum(ni[:, None], 1.0) - m0
            A[~ok] = 0.0
            inv_d = np.where(ok, wi / np.maximum(ni * (ni - 1.0), 1.0), 0.0)
            col_w = np.asarray(Xc.T @ inv_d).ravel()
            W_leaf -= col_w[:, None] * Phi
            W_leaf += Xc.T @ (inv_d[:, None] * m0)
            Vq = (Xc @ Phi).astype(np.float64) - ni[:, None] * m0
            Vq[~ok] = 0.0
            if mode == 0:
                W_mu0[s0:s1] = wi[:, None] * A
                W_leaf += Xc.T @ ((inv_d * ni)[:, None] * A)
            else:
                cnts = np.rint(Xc.data).astype(np.int64)
                b_draws = rng.binomial(np.maximum(cnts, 0), 0.5)
                s_data = (2 * b_draws - cnts).astype(np.float32)
                Sc = sp.csr_matrix((s_data, Xc.indices, Xc.indptr), shape=Xc.shape)
                s_bar = np.asarray(Sc.sum(axis=1)).ravel().astype(np.float64)
                B = ((Sc @ Phi).astype(np.float64) - s_bar[:, None] * m0) / np.maximum(ni[:, None], 1.0)
                B[~ok] = 0.0
                W_mu0[s0:s1] = inv_d[:, None] * ((ni * s_bar)[:, None] * B - Vq)
                W_leaf += Sc.T @ ((inv_d * ni)[:, None] * B)
        W_leaf = W_leaf.astype(np.float32)
        W_mu0 = W_mu0.astype(np.float32)

    C_gc = (alpha_gc.T @ W_mu0).astype(np.float32)
    W_leaf -= (B_gc @ C_gc).astype(np.float32)
    return (wf[:, None] * W_leaf).astype(np.float32)


class _CudaDirectCache:
    """Dynamic-VRAM GPU-resident or chunk-streaming CSR cache for million-cell hollow eigensolves."""
    def __init__(self, X_csr: SparseLike, wf: np.ndarray, B_gc: np.ndarray, alpha_gc: np.ndarray, chunk_cells: int = 32768):
        import torch
        warnings.filterwarnings("ignore", message=".*Sparse CSR tensor support.*")
        warnings.filterwarnings("ignore", message=".*Sparse invariant checks.*")
        self.dev = torch.device("cuda")
        self.n_cells, self.n_feat = X_csr.shape
        self.wf_t = torch.from_numpy(np.ascontiguousarray(wf, dtype=np.float32)).to(self.dev)
        self.B_t = torch.from_numpy(np.ascontiguousarray(B_gc, dtype=np.float32)).to(self.dev)
        self.row_sum = np.asarray(X_csr.sum(axis=1)).ravel().astype(np.float64)
        self.chunk_cells = chunk_cells
        self.X_csr = X_csr
        self.is_store = isinstance(X_csr, CompactChromatinStore)
        self.alpha_gc = alpha_gc

        # Dynamic VRAM check via torch.cuda.mem_get_info() (never OOMs 8-16 GB consumer GPUs!)
        # CSR + CSC twin with int64 indices + float32 values costs ~24 bytes/nnz + workspace
        est_bytes = int(X_csr.nnz) * 28 + self.n_feat * 64 * 16
        try:
            free_vram, _ = torch.cuda.mem_get_info(self.dev)
            self.resident = (est_bytes <= int(0.50 * free_vram))
        except Exception:
            self.resident = (X_csr.nnz <= 200_000_000)

        self.chunks = []
        if self.resident:
            for s0, s1, Xc in self._raw_chunk_iter():
                if Xc.nnz == 0:
                    continue
                crow = torch.from_numpy(Xc.indptr.astype(np.int64)).to(self.dev)
                ccol = torch.from_numpy(Xc.indices.astype(np.int64)).to(self.dev)
                cval = torch.from_numpy(Xc.data.astype(np.float32)).to(self.dev)
                X_sp = torch.sparse_csr_tensor(crow, ccol, cval, size=Xc.shape, device=self.dev)
                Xt = X_sp.to_sparse_csc().transpose(0, 1)
                al_t = torch.from_numpy(np.ascontiguousarray(alpha_gc[s0:s1], dtype=np.float32)).to(self.dev)
                ni_t = torch.from_numpy(self.row_sum[s0:s1].astype(np.float32)).to(self.dev)
                self.chunks.append((s0, s1, crow, ccol, X_sp, Xt, al_t, ni_t))

    def _raw_chunk_iter(self):
        if self.is_store:
            yield from self.X_csr.iter_row_chunks(self.chunk_cells, dtype=np.float32)
        else:
            for s0 in range(0, self.n_cells, self.chunk_cells):
                s1 = min(self.n_cells, s0 + self.chunk_cells)
                yield s0, s1, (self.X_csr if (s0 == 0 and s1 == self.n_cells) else self.X_csr[s0:s1])

    def iter_chunks(self):
        import torch
        if self.resident:
            for item in self.chunks:
                yield item
        else:
            for s0, s1, Xc in self._raw_chunk_iter():
                if Xc.nnz == 0:
                    continue
                crow = torch.from_numpy(Xc.indptr.astype(np.int64)).to(self.dev)
                ccol = torch.from_numpy(Xc.indices.astype(np.int64)).to(self.dev)
                cval = torch.from_numpy(Xc.data.astype(np.float32)).to(self.dev)
                X_sp = torch.sparse_csr_tensor(crow, ccol, cval, size=Xc.shape, device=self.dev)
                Xt = X_sp.to_sparse_csc().transpose(0, 1)
                al_t = torch.from_numpy(np.ascontiguousarray(self.alpha_gc[s0:s1], dtype=np.float32)).to(self.dev)
                ni_t = torch.from_numpy(self.row_sum[s0:s1].astype(np.float32)).to(self.dev)
                yield (s0, s1, crow, ccol, X_sp, Xt, al_t, ni_t)


def _hollow_matvec_cuda_tensor(
    cache: _CudaDirectCache,
    V_t,
    omega_t,
    mode: int = 0,
    seed: int = 0,
):
    """GPU hollow U-statistic (mode=0) or Rademacher-Hollow mirror-null (mode=1) matvec."""
    import torch
    dev = cache.dev
    n_feat = cache.n_feat
    q = V_t.shape[1]
    Phi_t = cache.wf_t[:, None] * V_t
    M_gc_t = cache.B_t.T @ Phi_t

    W_leaf_t = torch.zeros((n_feat, q), device=dev, dtype=torch.float32)
    C_gc_t = torch.zeros((cache.B_t.shape[1], q), device=dev, dtype=torch.float32)
    col_inv_d_t = torch.zeros(n_feat, device=dev, dtype=torch.float32)
    ones_f = torch.ones((n_feat, 1), device=dev, dtype=torch.float32) if mode == 1 else None

    for c_idx, (s0, s1, crow, ccol, X_sp, Xt, al_t, ni_t) in enumerate(cache.iter_chunks()):
        wi_t = omega_t[s0:s1]
        ok_t = (ni_t >= 2.0) & (wi_t > 0.0)
        if not bool(ok_t.any()):
            continue
        m0_t = al_t @ M_gc_t
        inv_d_t = torch.where(ok_t, wi_t / torch.clamp(ni_t * (ni_t - 1.0), min=1.0), torch.zeros_like(wi_t))
        A_t = torch.sparse.mm(X_sp, Phi_t) / torch.clamp(ni_t[:, None], min=1.0) - m0_t
        A_t = torch.where(ok_t[:, None], A_t, torch.zeros_like(A_t))

        col_inv_d_t = col_inv_d_t + torch.sparse.mm(Xt, inv_d_t[:, None]).squeeze(1)
        W_leaf_t = W_leaf_t + torch.sparse.mm(Xt, inv_d_t[:, None] * m0_t)

        if mode == 0:
            W_leaf_t = W_leaf_t + torch.sparse.mm(Xt, (inv_d_t * ni_t)[:, None] * A_t)
            C_gc_t = C_gc_t + al_t.T @ (wi_t[:, None] * A_t)
        else:
            g = torch.Generator(device=dev).manual_seed(int(seed + 131 * c_idx))
            val = X_sp.values().round().long()
            max_v = int(val.max().item()) if val.numel() > 0 else 0
            if max_v <= 6:
                s_val = torch.zeros_like(X_sp.values())
                for b_k in range(max_v):
                    rk = (torch.randint(0, 2, val.shape, generator=g, device=dev, dtype=torch.int8) * 2 - 1).float()
                    s_val = s_val + torch.where(val > b_k, rk, torch.zeros_like(rk))
            else:
                rng_b = np.random.default_rng(int(seed + 131 * c_idx))
                vc = val.cpu().numpy()
                s_val = torch.from_numpy((2 * rng_b.binomial(vc, 0.5) - vc).astype(np.float32)).to(dev)
            S_sp = torch.sparse_csr_tensor(crow, ccol, s_val, size=X_sp.shape, device=dev)
            St = S_sp.to_sparse_csc().transpose(0, 1)
            s_bar_t = torch.sparse.mm(S_sp, ones_f).squeeze(1)
            B_ch = (torch.sparse.mm(S_sp, Phi_t) - s_bar_t[:, None] * m0_t) / torch.clamp(ni_t[:, None], min=1.0)
            B_ch = torch.where(ok_t[:, None], B_ch, torch.zeros_like(B_ch))
            W_leaf_t = W_leaf_t + torch.sparse.mm(St, (inv_d_t * ni_t)[:, None] * B_ch)
            C_gc_t = C_gc_t + al_t.T @ ((inv_d_t * ni_t)[:, None] * (s_bar_t[:, None] * B_ch - A_t))

    W_leaf_t = W_leaf_t - col_inv_d_t[:, None] * Phi_t - cache.B_t @ C_gc_t
    return cache.wf_t[:, None] * W_leaf_t


def _ortho_cpu(Y: np.ndarray) -> np.ndarray:
    M, q = Y.shape
    if M <= 20000:
        Q, _ = np.linalg.qr(Y, mode="reduced")
        return Q.astype(np.float32)
    Q = np.ascontiguousarray(Y, dtype=np.float32)
    for _ in range(2):
        G = np.zeros((q, q), dtype=np.float64)
        for s0 in range(0, M, 1_000_000):
            b = Q[s0 : s0 + 1_000_000]
            G += (b.T @ b).astype(np.float64)
        G = 0.5 * (G + G.T)
        ev, U = np.linalg.eigh(G)
        mx = max(float(ev.max()), 1e-12)
        inv_s = np.where(ev > 1e-12 * mx, 1.0 / np.sqrt(np.maximum(ev, 1e-30)), 0.0)
        T32 = ((U * inv_s[None, :]) @ U.T).astype(np.float32)
        for s0 in range(0, M, 1_000_000):
            s1 = min(M, s0 + 1_000_000)
            Q[s0:s1] = Q[s0:s1] @ T32
        if float(ev.min()) > 1e-4 * mx:
            break
    return Q


def _ortho_gpu(Y_t):
    import torch
    for _ in range(2):
        G = (Y_t.T @ Y_t).double().cpu().numpy()
        G = 0.5 * (G + G.T)
        ev, U = np.linalg.eigh(G)
        mx = max(float(ev.max()), 1e-12)
        inv_s = np.where(ev > 1e-12 * mx, 1.0 / np.sqrt(np.maximum(ev, 1e-30)), 0.0)
        T_t = torch.from_numpy(((U * inv_s[None, :]) @ U.T).astype(np.float32)).to(Y_t.device)
        Y_t = Y_t @ T_t
        if float(ev.min()) > 1e-4 * mx:
            break
    return Y_t


def _lanczos_spectral_bounds_cpu(mv_fn, n_feat: int, max_steps: int = 80, tol: float = 3e-4, seed: int = 0) -> Tuple[float, float]:
    """Converged symmetric Lanczos algorithm returning (lambda_max(C), lambda_min(C))."""
    rng = np.random.default_rng(seed)
    q = rng.standard_normal(n_feat).astype(np.float64)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    q_prev = np.zeros(n_feat, dtype=np.float64)
    alphas, betas = [], []
    prev_top = 0.0
    beta = 0.0
    for step in range(max_steps):
        w = mv_fn(q[:, None].astype(np.float32))[:, 0].astype(np.float64)
        if step > 0:
            w -= beta * q_prev
        alpha = float(np.dot(q, w))
        w -= alpha * q
        alphas.append(alpha)
        beta = float(np.linalg.norm(w))
        if step >= 5:
            T = np.diag(alphas)
            if betas:
                b_arr = np.array(betas, dtype=np.float64)
                T += np.diag(b_arr, 1) + np.diag(b_arr, -1)
            ev_t = np.linalg.eigvalsh(T)
            top = float(ev_t[-1])
            if prev_top > 0.0 and abs(top - prev_top) / max(top, 1e-15) < tol:
                return top, float(ev_t[0])
            prev_top = top
        if beta < 1e-12:
            break
        betas.append(beta)
        q_prev = q
        q = w / beta
    T = np.diag(alphas)
    if betas:
        b_arr = np.array(betas[: len(alphas) - 1], dtype=np.float64)
        T += np.diag(b_arr, 1) + np.diag(b_arr, -1)
    ev_t = np.linalg.eigvalsh(T)
    return float(ev_t[-1]), float(ev_t[0])


def _lanczos_spectral_bounds_gpu(mv_fn, n_feat: int, dev, max_steps: int = 80, tol: float = 3e-4, seed: int = 0) -> Tuple[float, float]:
    """Converged GPU symmetric Lanczos algorithm returning (lambda_max(C), lambda_min(C))."""
    import torch
    g = torch.Generator(device=dev).manual_seed(int(seed))
    q = torch.randn(n_feat, generator=g, device=dev, dtype=torch.float32)
    q = q / torch.clamp(torch.linalg.norm(q), min=1e-12)
    q_prev = torch.zeros(n_feat, device=dev, dtype=torch.float32)
    alphas, betas = [], []
    prev_top = 0.0
    beta = 0.0
    for step in range(max_steps):
        w = mv_fn(q[:, None])[:, 0]
        if step > 0:
            w = w - beta * q_prev
        alpha = float(torch.dot(q, w).item())
        w = w - alpha * q
        alphas.append(alpha)
        beta = float(torch.linalg.norm(w).item())
        if step >= 5:
            T = np.diag(alphas)
            if betas:
                b_arr = np.array(betas, dtype=np.float64)
                T += np.diag(b_arr, 1) + np.diag(b_arr, -1)
            ev_t = np.linalg.eigvalsh(T)
            top = float(ev_t[-1])
            if prev_top > 0.0 and abs(top - prev_top) / max(top, 1e-15) < tol:
                return top, float(ev_t[0])
            prev_top = top
        if beta < 1e-12:
            break
        betas.append(beta)
        q_prev = q
        q = w / beta
    T = np.diag(alphas)
    if betas:
        b_arr = np.array(betas[: len(alphas) - 1], dtype=np.float64)
        T += np.diag(b_arr, 1) + np.diag(b_arr, -1)
    ev_t = np.linalg.eigvalsh(T)
    return float(ev_t[-1]), float(ev_t[0])


def _fast_chol_qr2(X: np.ndarray) -> np.ndarray:
    """Fast CholeskyQR2 for tall-skinny (P >> k) float32 matrices with exact np.linalg.qr fallback."""
    Q = np.ascontiguousarray(X, dtype=np.float32)
    n_r, k = Q.shape
    if n_r <= 4 * k or k == 0:
        Q_fb, _ = np.linalg.qr(Q, mode="reduced")
        return np.ascontiguousarray(Q_fb, dtype=np.float32)
    from scipy.linalg import cholesky as _sp_chol, solve_triangular as _sp_tri
    eye_k = np.eye(k, dtype=np.float64)
    for _ in range(2):
        G = (Q.T @ Q).astype(np.float64)
        if not np.all(np.isfinite(G)):
            Q_fb, _ = np.linalg.qr(Q, mode="reduced")
            return np.ascontiguousarray(Q_fb, dtype=np.float32)
        G = 0.5 * (G + G.T)
        try:
            R = _sp_chol(G, lower=False, check_finite=False)
            R_inv = _sp_tri(R, eye_k, lower=False, check_finite=False).astype(np.float32)
        except np.linalg.LinAlgError:
            Q_fb, _ = np.linalg.qr(Q, mode="reduced")
            return np.ascontiguousarray(Q_fb, dtype=np.float32)
        Q = Q @ R_inv
    return Q


def _solve_hollow_spectrum(
    X_csr: SparseLike,
    wf: np.ndarray,
    B_gc: np.ndarray,
    alpha_gc: np.ndarray,
    omega: np.ndarray,
    max_rank: Optional[int],
    n_null_draws: int = 4,
    seed: int = 0,
    use_cuda: bool = False,
    cuda_cache: Optional[_CudaDirectCache] = None,
    cpu_cache: Optional[_CpuMatvecCache] = None,
    local_band: Optional[sp.csr_matrix] = None,
    br_state: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Unified O(nnz) Block-Rademacher hollow Wishart null edge & self-stopping eigensolve.

    Uses ONE single distribution-free null rule across every count regime (Poisson, binary 0/1,
    paired Tn5 insertions, NB2, and overdispersed count matrices), preserving within-block
    adjacent-tile straddling correlations and exact positive-definite Wishart curvature while
    destroying long-range cell-type co-accessibility.
    """
    n_cells, n_feat = X_csr.shape
    om_w = omega.astype(np.float64)
    om_s = max(float(om_w.sum()), 1e-30)
    n_eff = max(2.0, (om_s * om_s) / max(float(np.sum(om_w * om_w)), 1e-30))
    # Exact Johnstone (2001) relative Tracy-Widom edge scale sigma_{N_eff,P} / lambda_+^{hollow}
    # using effective sample size n_eff and the TW1 upper-tail multiplier 3.5 (two-sample factor sqrt(2)):
    sn = float(np.sqrt(n_eff))
    sp_f = float(np.sqrt(float(max(n_feat, 2))))
    tw_sigma = (sn + sp_f) * ((1.0 / sn + 1.0 / sp_f) ** (1.0 / 3.0))
    tw_edge = max(2.0 * sn * sp_f + float(max(n_feat, 2)), 1.0)
    tw_rel = float(tw_sigma / tw_edge)
    tw_factor = 1.0 + float(np.sqrt(2.0)) * 3.5 * tw_rel
    tol_lanczos = max(2e-4, min(2e-3, 0.25 * tw_rel))
    tol_subspace = max(2e-4, min(2e-3, 0.50 * tw_rel))

    # Build the unified random-phase genomic Block-Rademacher hollow Wishart null edge (phase-shifted by blk_w / n_draws)
    assert br_state is not None, "br_state required for unified Block-Rademacher null"
    if len(br_state) == 8:
        cell_hash, inv_d, c_scale, var_null_br, var_res, feat_chrom, feat_start, feat_width = br_state
    else:
        cell_hash, inv_d, c_scale, var_null_br, feat_chrom, feat_start, feat_width = br_state
        var_res = var_null_br
    a_mean = (om_w @ alpha_gc.astype(np.float64)) / om_s
    pi_eff = np.maximum(B_gc.astype(np.float64) @ a_mean, 0.0)
    pi_s = float(pi_eff.sum())
    if pi_s > 1e-12:
        pi_eff /= pi_s
    comp_lam, comp_u = _compositional_pos_spike(wf, pi_eff, var_res)
    blk_w = max(4000, 4 * int(np.median(feat_width))) if feat_width.size > 0 else 4000
    f_chr64 = np.asarray(feat_chrom, dtype=np.int64)
    f_st64 = np.asarray(feat_start, dtype=np.int64)
    chr_stride = int(max(1, (int(f_st64.max()) + blk_w * 2) // blk_w + 1)) if f_st64.size > 0 else 1

    edges = []
    n_draws = max(2, int(n_null_draws))
    for draw in range(n_draws):
        phase = int((blk_w * draw) // n_draws)
        blk_raw = f_chr64 * chr_stride + ((f_st64 + phase) // blk_w)
        _, blk_idx = np.unique(blk_raw, return_inverse=True)
        E_blk = _build_within_block_matrix(X_csr, wf, inv_d, c_scale, var_null_br, blk_idx)
        rs = seed + 17 + 99991 * draw
        e_d, _ = _lanczos_spectral_bounds_cpu(
            lambda V, _bi=blk_idx, _eb=E_blk, _rs=rs: _sparse_br_matvec_cpu(
                X_csr, wf, V, cell_hash, inv_d, _bi, c_scale, _eb, _rs
            ),
            n_feat, max_steps=40, tol=tol_lanczos, seed=seed + 7919 + 104729 * draw,
        )
        edges.append(e_d)
    tau = float(max(edges)) * tw_factor

    if use_cuda:
        import torch
        cache = cuda_cache if cuda_cache is not None else _CudaDirectCache(X_csr, wf, B_gc, alpha_gc)
        dev = cache.dev
        om_t = torch.from_numpy(np.ascontiguousarray(omega, dtype=np.float32)).to(dev)
        eb_t = None
        if local_band is not None and local_band.nnz > 0:
            eb_t = torch.sparse_csr_tensor(
                torch.from_numpy(local_band.indptr.astype(np.int64)).to(dev),
                torch.from_numpy(local_band.indices.astype(np.int64)).to(dev),
                torch.from_numpy(local_band.data.astype(np.float32)).to(dev),
                size=local_band.shape, device=dev,
            )
        comp_u_t = torch.from_numpy(np.ascontiguousarray(comp_u, dtype=np.float32)).to(dev) if comp_u is not None else None
        comp_lam_f = float(comp_lam)
        def _gpu_bio_mv(V_t):
            out_t = _hollow_matvec_cuda_tensor(cache, V_t, om_t, mode=0)
            if eb_t is not None:
                out_t = out_t - torch.sparse.mm(eb_t, V_t)
            if comp_u_t is not None:
                out_t = out_t - torch.outer(comp_u_t, comp_lam_f * (comp_u_t @ V_t))
            return out_t

        lam1_bio, lam_min_bio = _lanczos_spectral_bounds_gpu(
            _gpu_bio_mv, n_feat, dev, max_steps=50, tol=tol_lanczos, seed=seed + 101,
        )
        if lam1_bio <= tau:
            return tau, np.array([lam1_bio], dtype=np.float64), np.zeros((n_feat, 0), dtype=np.float32)

        sigma_shift = max(0.0, -float(lam_min_bio))
        max_k_cap = max(1, min(n_feat - 1, n_cells - 1) if max_rank is None else min(int(max_rank), n_feat - 1, n_cells - 1))
        q_cur = min(max_k_cap + 8, max(24, min(max_k_cap + 8, 64)), max(2, n_feat - 1))
        g_rng = torch.Generator(device=dev)
        g_rng.manual_seed(int(seed + 13))
        Q = torch.randn((n_feat, q_cur), device=dev, generator=g_rng, dtype=torch.float32)
        Q, _ = torch.linalg.qr(Q, mode="reduced")
        prev_ev_top = None
        evals_np = np.zeros(0, dtype=np.float64)
        U_np = np.zeros((n_feat, 0), dtype=np.float32)
        for _outer in range(8):
            for it in range(16):
                CQ = _gpu_bio_mv(Q)
                if sigma_shift > 0.0:
                    SQ = CQ + sigma_shift * Q
                else:
                    SQ = CQ
                Q, _ = torch.linalg.qr(SQ, mode="reduced")
                if it >= 3 and (it % 2 == 1 or it == 15):
                    CQ2 = _gpu_bio_mv(Q)
                    T_s = (Q.T @ CQ2).to(torch.float64)
                    T_s = 0.5 * (T_s + T_s.T)
                    ev_t, W_t = torch.linalg.eigh(T_s)
                    idx_d = torch.argsort(ev_t, descending=True)
                    ev_t = ev_t[idx_d]
                    W_t = W_t[:, idx_d]
                    evals_np = ev_t.cpu().numpy()
                    U_np = (Q @ W_t.to(torch.float32)).cpu().numpy()
                    k_sig = int(np.sum(evals_np > tau))
                    if prev_ev_top is not None and k_sig > 0 and prev_ev_top.size >= k_sig:
                        rel_d = float(np.max(np.abs(evals_np[:k_sig] - prev_ev_top[:k_sig]) / np.maximum(np.abs(evals_np[:k_sig]), tau)))
                        if rel_d < tol_subspace:
                            break
                    prev_ev_top = evals_np.copy()
            k_sig = int(np.sum(evals_np > tau))
            if k_sig < q_cur - 4 or q_cur >= max_k_cap:
                break
            q_next = min(max_k_cap + 8, max(q_cur + 24, int(q_cur * 2)), max(2, n_feat - 1))
            if q_next <= q_cur:
                break
            extra = torch.randn((n_feat, q_next - q_cur), device=dev, generator=g_rng, dtype=torch.float32)
            Q = torch.cat([Q, extra], dim=1)
            Q, _ = torch.linalg.qr(Q, mode="reduced")
            q_cur = Q.shape[1]
            prev_ev_top = None
        return tau, evals_np, U_np

    c_cache = cpu_cache if cpu_cache is not None else _CpuMatvecCache(X_csr)
    lam1_bio, lam_min_bio = _lanczos_spectral_bounds_cpu(
        lambda V: (_hollow_matvec_cpu_direct(X_csr, wf, V, B_gc, alpha_gc, omega, mode=0, cpu_cache=c_cache) - (local_band @ V if local_band is not None else 0.0) - (np.outer(comp_u, comp_lam * (comp_u @ V)).astype(np.float32) if comp_u is not None else 0.0)),
        n_feat, max_steps=50, tol=tol_lanczos, seed=seed + 101,
    )
    if lam1_bio <= tau:
        return tau, np.array([lam1_bio], dtype=np.float64), np.zeros((n_feat, 0), dtype=np.float32)

    sigma_shift = max(0.0, -float(lam_min_bio))
    max_k_cap = max(1, min(n_feat - 1, n_cells - 1) if max_rank is None else min(int(max_rank), n_feat - 1, n_cells - 1))
    q_cur = min(max_k_cap + 8, max(24, min(max_k_cap + 8, 64)), max(2, n_feat - 1))
    def _cpu_bio_mv(V_in: np.ndarray) -> np.ndarray:
        res = _hollow_matvec_cpu_direct(X_csr, wf, V_in, B_gc, alpha_gc, omega, mode=0, cpu_cache=c_cache)
        if local_band is not None:
            res = res - (local_band @ V_in)
        if comp_u is not None:
            res = res - np.outer(comp_u, comp_lam * (comp_u @ V_in)).astype(np.float32)
        return res

    rng = np.random.default_rng(seed + 13)
    Q = rng.standard_normal((n_feat, q_cur)).astype(np.float32)
    Q = _fast_chol_qr2(Q)
    prev_ev_top = None
    evals = np.zeros(0, dtype=np.float64)
    U = np.zeros((n_feat, 0), dtype=np.float32)
    for _outer in range(8):
        CQ_cached = None
        for it in range(16):
            CQ = CQ_cached if CQ_cached is not None else _cpu_bio_mv(Q)
            CQ_cached = None
            SQ = (CQ + sigma_shift * Q) if sigma_shift > 0.0 else CQ
            Q = _fast_chol_qr2(SQ)
            if it >= 3 and (it % 2 == 1 or it == 15):
                CQ2 = _cpu_bio_mv(Q)
                CQ_cached = CQ2  # reuse on next iteration -> eliminates duplicate H @ Q matvec!
                T_s = (Q.T @ CQ2).astype(np.float64)
                T_s = 0.5 * (T_s + T_s.T)
                ev_l, W_l = np.linalg.eigh(T_s)
                idx_d = np.argsort(ev_l)[::-1]
                evals = ev_l[idx_d]
                U = (Q @ W_l[:, idx_d].astype(np.float32)).astype(np.float32)
                k_sig = int(np.sum(evals > tau))
                if prev_ev_top is not None and k_sig > 0 and prev_ev_top.size >= k_sig:
                    rel_d = float(np.max(np.abs(evals[:k_sig] - prev_ev_top[:k_sig]) / np.maximum(np.abs(evals[:k_sig]), tau)))
                    if rel_d < tol_subspace:
                        break
                prev_ev_top = evals.copy()
        k_sig = int(np.sum(evals > tau))
        if k_sig < q_cur - 4 or q_cur >= max_k_cap:
            break
        q_next = min(max_k_cap + 8, max(q_cur + 24, int(q_cur * 2)), max(2, n_feat - 1))
        if q_next <= q_cur:
            break
        extra = rng.standard_normal((n_feat, q_next - q_cur)).astype(np.float32)
        Q = np.concatenate([Q, extra], axis=1)
        Q = _fast_chol_qr2(Q)
        q_cur = Q.shape[1]
        prev_ev_top = None
    return tau, evals, U


def _project_cells_with_noise_cov(
    X_csr: SparseLike,
    Phi_K: np.ndarray,
    B_gc: np.ndarray,
    alpha_gc: np.ndarray,
    sigma_bio: np.ndarray,
    chunk_cells: int = 16384,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Chunked unbiased projections theta_hat, per-axis shot-noise variance S_diag, and EB coords theta_star."""
    n_cells = X_csr.shape[0]
    K = Phi_K.shape[1]
    if K == 0:
        z = np.zeros((n_cells, 0), dtype=np.float32)
        return z, z, np.zeros(n_cells, dtype=np.float32), z

    M_gc = (B_gc.T @ Phi_K).astype(np.float64)
    mu0_K = alpha_gc.astype(np.float64) @ M_gc
    row_sum = np.asarray(X_csr.sum(axis=1)).ravel().astype(np.float64)

    theta_hat = np.zeros((n_cells, K), dtype=np.float32)
    theta_star = np.zeros((n_cells, K), dtype=np.float32)
    tr_S = np.zeros(n_cells, dtype=np.float32)
    S_diag = np.zeros((n_cells, K), dtype=np.float32)

    sig = np.maximum(np.asarray(sigma_bio, dtype=np.float64), 1e-12)
    Phi64 = Phi_K.astype(np.float64)
    Phi_sq = Phi64 * Phi64

    is_store = isinstance(X_csr, CompactChromatinStore)
    chunk_iter = (
        X_csr.iter_row_chunks(chunk_cells, dtype=np.float32)
        if is_store
        else ((s0, min(n_cells, s0 + chunk_cells), X_csr if (s0 == 0 and n_cells <= chunk_cells) else X_csr[s0 : min(n_cells, s0 + chunk_cells)]) for s0 in range(0, n_cells, chunk_cells))
    )
    for s0, s1, Xc in chunk_iter:
        ni = row_sum[s0:s1]
        ok = ni >= 2.0
        raw_mean = (Xc @ Phi64) / np.maximum(ni[:, None], 1.0)
        th = raw_mean - mu0_K[s0:s1]
        th[~ok] = 0.0
        theta_hat[s0:s1] = th.astype(np.float32)

        raw_sq = (Xc @ Phi_sq) / np.maximum(ni[:, None], 1.0)
        var_diag = np.maximum(0.0, raw_sq - raw_mean * raw_mean) / np.maximum(ni[:, None] - 1.0, 1.0)
        var_diag[~ok] = sig[None, :] * 1e6
        S_diag[s0:s1] = var_diag.astype(np.float32)
        tr_S[s0:s1] = var_diag.sum(axis=1).astype(np.float32)

        shrink = sig[None, :] / (sig[None, :] + var_diag)
        theta_star[s0:s1] = (shrink * th).astype(np.float32)

    return theta_hat, theta_star, tr_S, S_diag


def _compute_diploid_collision_score(
    cell_nfrag: np.ndarray,
    cell_collisions: Optional[np.ndarray],
) -> np.ndarray:
    """Robust z-score of physical diploid >2-overlap allelic collisions (diagnostic)."""
    n_cells = cell_nfrag.size
    if cell_collisions is None or np.sum(cell_collisions) == 0 or n_cells < 4:
        return np.zeros(n_cells, dtype=np.float32)
    rate = cell_collisions.astype(np.float64) / np.maximum(cell_nfrag.astype(np.float64) ** 2, 1.0)
    med = float(np.median(rate))
    mad = float(np.median(np.abs(rate - med))) * 1.4826 + 1e-12
    return np.maximum(0.0, (rate - med) / mad).astype(np.float32)


def _find_euclidean_candidates(
    theta_star: np.ndarray,
    k_cand: int,
    use_cuda: bool = False,
    seed: int = 0,
) -> np.ndarray:
    """Scalable candidate neighbor retrieval: GPU batched exact top-k, PyNNDescent ANN (>20k CPU), or sklearn."""
    n_cells = theta_star.shape[0]
    if use_cuda and n_cells > 4096:
        try:
            import torch
            dev = torch.device("cuda")
            X_t = torch.from_numpy(np.ascontiguousarray(theta_star, dtype=np.float32)).to(dev)
            sq_t = (X_t * X_t).sum(dim=1)
            out = np.empty((n_cells, k_cand), dtype=np.int32)
            # Tile queries so (block, n_cells) distance tile stays <= 512 MB VRAM
            q_blk = max(128, min(4096, int((128 * 1024 * 1024) // max(n_cells, 1))))
            for s0 in range(0, n_cells, q_blk):
                s1 = min(n_cells, s0 + q_blk)
                q_t = X_t[s0:s1]
                d2 = sq_t[s0:s1, None] + sq_t[None, :] - 2.0 * (q_t @ X_t.T)
                _, top_i = torch.topk(d2, k=k_cand, dim=1, largest=False)
                out[s0:s1] = top_i.cpu().numpy().astype(np.int32)
            return out
        except Exception:
            pass

    omp_thr = int(os.environ.get("OMP_NUM_THREADS", "0") or 0)
    n_jobs = omp_thr if omp_thr > 0 else min(os.cpu_count() or 1, 16)

    if n_cells > 20_000:
        try:
            from pynndescent import NNDescent
            idx_ann = NNDescent(
                np.ascontiguousarray(theta_star, dtype=np.float32),
                n_neighbors=k_cand,
                metric="euclidean",
                n_jobs=n_jobs,
                random_state=seed,
            )
            return idx_ann.neighbor_graph[0].astype(np.int32)
        except Exception:
            pass

    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k_cand, metric="euclidean", n_jobs=n_jobs).fit(theta_star)
    _, cand_idx = nn.kneighbors(theta_star)
    return cand_idx.astype(np.int32)


def compute_same_state_log_bf_knn(
    theta_hat: np.ndarray,
    theta_star: np.ndarray,
    S_diag: np.ndarray,
    sigma_bio: np.ndarray,
    n_neighbors: int = 15,
    candidate_multiplier: int = 4,
    use_cuda: bool = False,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Retrieve candidates in Euclidean theta_star (GPU exact / ANN / sklearn) and re-score by Same-State Log-BF."""
    n_cells, K = theta_star.shape
    if n_cells <= 1 or K == 0:
        return np.zeros((n_cells, 0), dtype=np.int32), np.zeros((n_cells, 0), dtype=np.float32)

    k_out = min(n_neighbors, n_cells - 1)
    k_cand = min(n_cells, max(k_out * candidate_multiplier + 1, k_out + 1))
    cand_idx = _find_euclidean_candidates(theta_star, k_cand=k_cand, use_cuda=use_cuda, seed=seed)

    J0 = 1.0 / np.maximum(sigma_bio.astype(np.float64), 1e-12)
    J = 1.0 / np.maximum(S_diag.astype(np.float64), 1e-12)
    h = J * theta_hat.astype(np.float64)
    J0_plus_J = J0[None, :] + J
    quad_single = (h * h) / J0_plus_J
    log_single = np.log(J0_plus_J)
    log_J0 = np.log(J0)

    out_idx = np.empty((n_cells, k_out), dtype=np.int32)
    out_bf = np.empty((n_cells, k_out), dtype=np.float32)

    for s0 in range(0, n_cells, 2048):
        s1 = min(n_cells, s0 + 2048)
        ci = cand_idx[s0:s1]
        hi, Ji = h[s0:s1, None, :], J[s0:s1, None, :]
        qsi, lsi = quad_single[s0:s1, None, :], log_single[s0:s1, None, :]
        hj, Jj = h[ci], J[ci]
        qsj, lsj = quad_single[ci], log_single[ci]
        denom = J0[None, None, :] + Ji + Jj
        bf = 0.5 * np.sum(
            ((hi + hj) ** 2) / denom - qsi - qsj - (np.log(denom) + log_J0[None, None, :] - lsi - lsj),
            axis=2,
        )
        rows_ar = np.arange(s0, s1)[:, None]
        bf = np.where(ci == rows_ar, -1e30, bf)
        top_pos = np.argpartition(-bf, kth=min(k_out, bf.shape[1] - 1), axis=1)[:, :k_out]
        row_b = np.arange(s1 - s0)[:, None]
        ord_local = np.argsort(-bf[row_b, top_pos], axis=1)
        best_pos = top_pos[row_b, ord_local]
        out_idx[s0:s1] = ci[row_b, best_pos].astype(np.int32)
        out_bf[s0:s1] = bf[row_b, best_pos].astype(np.float32)

    return out_idx, out_bf



def _fit_compact_opk_transform(
    X_in: SparseLike,
    U_in: np.ndarray,
    batch_labels: Optional[Sequence[str]] = None,
    chunk_cells: int = 2048,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit zero-constant, compact O(P x K) residualized inductive projection aligned to U_in.

    Streams over X_in in bounded row chunks (supporting both CSR and CompactChromatinStore)
    without materializing dense N x P matrices, duplicating float64 CSR buffers, or retaining
    O(nnz_ref) reference counts. Uses exact Gauss-Markov inverse-variance feature weighting
    over all P features with nnz >= 2 (v_floor = 1.0 * median(var_f[nnz >= 2])) and analytical
    leave-one-out calibration to U_in.
    """
    n_cells, n_leaves = X_in.shape
    U64 = np.asarray(U_in, dtype=np.float64)
    K = int(U64.shape[1]) if U64.ndim == 2 else 0
    if K == 0 or n_cells < 4 or n_leaves == 0:
        return np.zeros((n_leaves, K), dtype=np.float32), np.zeros(K, dtype=np.float64)

    is_store = isinstance(X_in, CompactChromatinStore)
    X_csr_full = None if is_store else (X_in if sp.isspmatrix_csr(X_in) else X_in.tocsr())
    eff_chunk = min(chunk_cells, max(256, (n_cells + 3) // 4))

    def _iter_chunks():
        if is_store:
            yield from X_in.iter_row_chunks(eff_chunk, dtype=np.float32)
        else:
            for s0 in range(0, n_cells, eff_chunk):
                s1 = min(n_cells, s0 + eff_chunk)
                yield s0, s1, X_csr_full[s0:s1]

    if batch_labels is not None:
        b_u, b_inv = np.unique(np.asarray(batch_labels, dtype=str), return_inverse=True)
        if b_u.size > 1:
            Q0, _ = np.linalg.qr(np.eye(b_u.size, dtype=np.float64)[b_inv])
        else:
            Q0 = np.ones((n_cells, 1), dtype=np.float64) / np.sqrt(float(n_cells))
    else:
        Q0 = np.ones((n_cells, 1), dtype=np.float64) / np.sqrt(float(n_cells))

    u_mean = np.mean(U64, axis=0)
    U_c = U64 - Q0 @ (Q0.T @ U64)
    U_orth, _ = np.linalg.qr(U_c, mode="reduced")

    # Pass 1: zero-copy streaming feature moments + residualized loadings L_raw = X_rate^T U_orth
    sum_rate = np.zeros(n_leaves, dtype=np.float64)
    sum_rate_sq = np.zeros(n_leaves, dtype=np.float64)
    nnz_col = np.zeros(n_leaves, dtype=np.int64)
    L_raw = np.zeros((n_leaves, K), dtype=np.float64)
    for s0, s1, Xc in _iter_chunks():
        dc = np.maximum(np.asarray(Xc.sum(axis=1)).ravel().astype(np.float64), 1.0)
        inv_dc = 1.0 / dc
        row_nnz = np.diff(Xc.indptr)
        if Xc.nnz > 0:
            r_vals = Xc.data.astype(np.float64) * np.repeat(inv_dc, row_nnz)
            sum_rate += np.bincount(Xc.indices, weights=r_vals, minlength=n_leaves)
            sum_rate_sq += np.bincount(Xc.indices, weights=r_vals * r_vals, minlength=n_leaves)
            nnz_col += np.bincount(Xc.indices, minlength=n_leaves)
        # X_rate^T @ U_orth == Xc^T @ (inv_dc[:, None] * U_orth[s0:s1]) -> ZERO CSR copy!
        L_raw += np.asarray(Xc.T @ (inv_dc[:, None] * U_orth[s0:s1]), dtype=np.float64)

    inv_n = 1.0 / float(n_cells)
    mu_rate = sum_rate * inv_n
    var_f = np.maximum(sum_rate_sq * inv_n - mu_rate * mu_rate, 0.0)
    keep_f = nnz_col >= 2
    pos_v = var_f[keep_f]
    v_floor = float(np.median(pos_v)) if pos_v.size > 0 else 1e-12
    w_prec = np.where(keep_f, 1.0 / (var_f + max(v_floor, 1e-15)), 0.0)
    # In-place precision weighting (eliminates duplicate (P, K) float64 W_blue allocation!)
    L_raw *= w_prec[:, None]
    mu_W = mu_rate @ L_raw

    # Pass 2: zero-copy streaming exact analytical leave-one-out reference scores Z_ref_loo
    Z_ref_loo = np.empty((n_cells, K), dtype=np.float64)
    for s0, s1, Xc in _iter_chunks():
        dc = np.maximum(np.asarray(Xc.sum(axis=1)).ravel().astype(np.float64), 1.0)
        inv_dc = 1.0 / dc
        z_in = np.asarray(Xc @ L_raw, dtype=np.float64) * inv_dc[:, None] - mu_W[None, :]
        if Xc.nnz > 0:
            row_ids = np.repeat(np.arange(s1 - s0, dtype=np.int32), np.diff(Xc.indptr))
            x2_w = (Xc.data.astype(np.float64) ** 2) * w_prec[Xc.indices]
            self_diag = np.bincount(row_ids, weights=x2_w, minlength=s1 - s0) * (inv_dc * inv_dc)
        else:
            self_diag = np.zeros(s1 - s0, dtype=np.float64)
        Z_ref_loo[s0:s1] = z_in - self_diag[:, None] * U_orth[s0:s1]

    A_cal, _, _, _ = np.linalg.lstsq(Z_ref_loo, U64 - u_mean[None, :], rcond=None)
    W_proj = (L_raw @ A_cal).astype(np.float32)
    b_proj = (mu_rate @ W_proj.astype(np.float64) - u_mean).astype(np.float64)
    return W_proj, b_proj


@dataclass
class IntaglioEmbedding:
    """Frozen, zero-drift INTAGLIO chromatin embedding model & results."""
    embedding: np.ndarray               # (n_cells, K*) Empirical-Bayes coordinates theta_star
    raw_projection: np.ndarray          # (n_cells, K*) unbiased raw projection theta_hat
    shot_noise_var: np.ndarray          # (n_cells, K*) per-axis shot-noise variance S_diag
    shot_noise_trace: np.ndarray        # (n_cells,) Tr(S_i)
    sigma_bio: np.ndarray               # (K*,) soft-thresholded excess variance max(lambda_k - tau, 0)
    null_spectral_edge: float           # converged Rademacher-Hollow mirror-null threshold tau
    all_eigenvalues: np.ndarray         # top eigenvalues of C_bio
    doublet_collision_z: np.ndarray     # (n_cells,) diploid allelic collision z-score
    cell_gc_eta: np.ndarray             # (n_cells, 3) fitted cell Stieltjes degree-3 GC tilts
    n_input_leaves: int
    n_selected_features: int
    Phi_K: np.ndarray                   # (n_selected_features, K*)
    B_gc: np.ndarray                    # (n_selected_features, n_batches * B)
    gc_bin_mass: np.ndarray             # (B,) or (n_batches, B)
    feat_gc: np.ndarray                 # (n_selected_features,)
    bg_hist_w: np.ndarray               # (B,)
    bg_hist_Q: np.ndarray               # (B, 3)
    bg_leaf_w: np.ndarray               # (n_selected_features,)
    stieltjes_params: np.ndarray        # (11,) float64
    repeat_cap: float = 2.0
    leaf_to_feat_indptr: Optional[np.ndarray] = None
    leaf_to_feat_indices: Optional[np.ndarray] = None
    leaf_to_feat_data: Optional[np.ndarray] = None
    knn_indices: Optional[np.ndarray] = None
    knn_log_bf: Optional[np.ndarray] = None
    batch_names: Optional[np.ndarray] = None
    batch_bg_hist_w: Optional[np.ndarray] = None
    sat_log_n_grid: Optional[np.ndarray] = None
    sat_a_grid: Optional[np.ndarray] = None
    sat_batch_ids: Optional[np.ndarray] = None
    sat_batch_grid_splits: Optional[np.ndarray] = None
    sat_batch_rank_splits: Optional[np.ndarray] = None
    sat_batch_log_n_grid: Optional[np.ndarray] = None
    sat_batch_a_grid: Optional[np.ndarray] = None
    count_fano_scale: float = 1.0
    count_disp_slope: float = 0.0
    opk_W: Optional[np.ndarray] = None  # (n_input_leaves, K*) compact O(P x K) residualized projection
    opk_b: Optional[np.ndarray] = None  # (K*,) float64 reference projection offset

    @property
    def rank(self) -> int:
        return int(self.embedding.shape[1])

    @property
    def doublet_posterior(self) -> np.ndarray:
        """Backward-compatible alias returning sigmoid-mapped diploid collision score."""
        return (1.0 / (1.0 + np.exp(-np.clip(self.doublet_collision_z - 3.0, -20.0, 20.0)))).astype(np.float32)

    def _map_input_to_selected(self, X_new) -> sp.csr_matrix:
        X_csr = X_new.tocsr() if isinstance(X_new, CompactChromatinStore) else _coerce_to_csr(X_new, copy=False).astype(np.float32, copy=False)
        if X_csr.shape[1] != self.n_input_leaves:
            raise ValueError(f"Expected {self.n_input_leaves} input leaves, got {X_csr.shape[1]}.")
        if self.leaf_to_feat_indptr is None:
            if self.count_fano_scale > 1.0 + 1e-9 and X_csr.nnz > 0:
                X_csr = X_csr.copy()
                X_csr.data *= np.float32(1.0 / self.count_fano_scale)
            if X_csr.nnz > 0 and float(X_csr.data.max()) > self.repeat_cap:
                X_csr = X_csr.copy()
                np.minimum(X_csr.data, self.repeat_cap, out=X_csr.data)
            return X_csr
        M = sp.csc_matrix(
            (self.leaf_to_feat_data, self.leaf_to_feat_indices, self.leaf_to_feat_indptr),
            shape=(self.n_input_leaves, self.n_selected_features),
        )
        Xf = (X_csr @ M).tocsr()
        if self.count_fano_scale > 1.0 + 1e-9 and Xf.nnz > 0:
            Xf = Xf.copy()
            Xf.data *= np.float32(1.0 / self.count_fano_scale)
        if Xf.nnz > 0 and float(Xf.data.max()) > self.repeat_cap:
            Xf = Xf.copy()
            np.minimum(Xf.data, self.repeat_cap, out=Xf.data)
        return Xf

    def transform(
        self,
        X_new: Any,
        cell_gc_eta: Optional[np.ndarray] = None,
        batch_labels: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        """Zero-drift online projection of unseen cells onto the frozen reference operator.

        ``X_new`` must match the column order of ``dataset.X_leaf`` used during ``fit_embedding()``.
        When ``from_tile_matrix()`` or ``from_anndata()`` filtered or lex-sorted unsorted input
        features by ``(chrom, start)``, call ``dataset.align_query(X_raw)`` before ``transform()``.
        """
        K = self.rank
        if self.opk_W is not None and self.opk_b is not None:
            is_st_q = isinstance(X_new, CompactChromatinStore)
            X_csr = None if is_st_q else _coerce_to_csr(X_new, copy=False)
            n_new, n_cols_q = X_new.shape if is_st_q else X_csr.shape
            if n_cols_q != self.n_input_leaves:
                raise ValueError(f"Expected {self.n_input_leaves} input leaves, got {n_cols_q}.")
            if K == 0 or n_new == 0:
                return np.zeros((n_new, K), dtype=np.float32)
            if (not is_st_q) and X_csr.nnz > 0:
                d_v = X_csr.data
                if not np.all(np.isfinite(d_v)) or float(d_v.min()) < 0.0:
                    raise ValueError("Input matrix must contain finite nonnegative counts.")
                if np.issubdtype(d_v.dtype, np.floating):
                    non_int = np.abs(d_v - np.rint(d_v)) > 1e-3
                    if float(np.mean(non_int)) > 0.01:
                        raise ValueError("Input matrix appears to contain continuous non-integer values (e.g. log1p/TF-IDF); pass raw counts.")
            if batch_labels is not None and len(batch_labels) != n_new:
                raise ValueError(f"batch_labels length {len(batch_labels)} != n_new {n_new}.")
            W64 = self.opk_W.astype(np.float64)
            b64 = self.opk_b.astype(np.float64)
            out = np.zeros((n_new, K), dtype=np.float32)
            chunk_sz = 16384
            ch_iter = (
                X_new.iter_row_chunks(chunk_sz, dtype=np.float32)
                if is_st_q
                else ((s0, min(n_new, s0 + chunk_sz), X_csr if (s0 == 0 and n_new <= chunk_sz) else X_csr[s0 : min(n_new, s0 + chunk_sz)]) for s0 in range(0, n_new, chunk_sz))
            )
            for s0, s1, Xc in ch_iter:
                Xc64 = Xc.astype(np.float64)
                dc = np.asarray(Xc64.sum(axis=1)).ravel()
                ok = dc >= 2.0
                if np.any(ok):
                    Z_c = np.asarray(Xc64 @ W64, dtype=np.float64) / np.maximum(dc[:, None], 1.0) - b64[None, :]
                    Z_c[~ok] = 0.0
                    out[s0:s1] = Z_c.astype(np.float32)
            return out

        Xf = self._map_input_to_selected(X_new)
        n_new = Xf.shape[0]
        if K == 0:
            return np.zeros((n_new, 0), dtype=np.float32)

        has_multi_batch = (
            self.batch_names is not None
            and self.batch_names.size > 1
            and self.gc_bin_mass.ndim == 2
        )
        has_gc_basis = self.bg_hist_w.size > 1
        cell_mean = None
        n_bg = None
        if cell_gc_eta is None and has_gc_basis:
            Q = _eval_stieltjes_deg2(self.feat_gc, tuple(self.stieltjes_params.tolist()))
            w_f = self.bg_leaf_w.astype(np.float64)
            n_bg = np.asarray(Xf @ w_f).ravel().astype(np.float64)
            cell_Q = np.asarray(Xf @ (w_f[:, None] * Q), dtype=np.float64)
            cell_mean = cell_Q / np.maximum(n_bg[:, None], 1.0)

        if has_multi_batch:
            n_b = int(self.batch_names.size)
            n_gcb = int(self.bg_hist_Q.shape[0])
            alpha_gc = np.zeros((n_new, n_b * n_gcb), dtype=np.float32)
            has_batch_hw = (
                self.batch_bg_hist_w is not None
                and self.batch_bg_hist_w.ndim == 2
                and self.batch_bg_hist_w.shape == (n_b, n_gcb)
            )
            if batch_labels is not None:
                b2i = {str(b): i for i, b in enumerate(self.batch_names.tolist())}
                bl_arr = np.asarray(batch_labels, dtype=str).ravel()
                if bl_arr.size != n_new:
                    raise ValueError(f"batch_labels length {bl_arr.size} != n_new {n_new}.")
                g_codes = np.array([b2i.get(str(b), -1) for b in bl_arr], dtype=np.int32)
            else:
                g_codes = np.full(n_new, -1, dtype=np.int32)

            if cell_gc_eta is not None:
                h_bins_all = eval_gc_bin_tilts(np.asarray(cell_gc_eta, dtype=np.float64), self.bg_hist_Q)
            elif not has_gc_basis:
                h_bins_all = eval_gc_bin_tilts(np.zeros((n_new, 3), dtype=np.float64), self.bg_hist_Q)
            elif not has_batch_hw:
                eta_glob = _solve_exp_family_gc_mle(cell_mean, n_bg, self.bg_hist_w, self.bg_hist_Q, apply_js_shrinkage=True)
                h_bins_all = eval_gc_bin_tilts(eta_glob, self.bg_hist_Q)
            else:
                h_bins_all = None

            for g in range(n_b):
                m_g = g_codes == g
                if not np.any(m_g):
                    continue
                if h_bins_all is not None:
                    h_g = h_bins_all[m_g]
                else:
                    eta_g = _solve_exp_family_gc_mle(
                        cell_mean[m_g], n_bg[m_g], self.batch_bg_hist_w[g], self.bg_hist_Q, apply_js_shrinkage=True
                    )
                    h_g = eval_gc_bin_tilts(eta_g, self.bg_hist_Q)
                alpha_gc[m_g, g * n_gcb : (g + 1) * n_gcb] = _compute_cell_gc_coeffs(h_g, self.gc_bin_mass[g])

            m_unseen = g_codes < 0
            if np.any(m_unseen):
                w_u = 1.0 / float(n_b)
                for g2 in range(n_b):
                    if h_bins_all is not None:
                        h_u = h_bins_all[m_unseen]
                    else:
                        eta_u = _solve_exp_family_gc_mle(
                            cell_mean[m_unseen], n_bg[m_unseen], self.batch_bg_hist_w[g2], self.bg_hist_Q, apply_js_shrinkage=True
                        )
                        h_u = eval_gc_bin_tilts(eta_u, self.bg_hist_Q)
                    alpha_gc[m_unseen, g2 * n_gcb : (g2 + 1) * n_gcb] = w_u * _compute_cell_gc_coeffs(h_u, self.gc_bin_mass[g2])
        else:
            if cell_gc_eta is not None:
                eta = np.asarray(cell_gc_eta, dtype=np.float64)
            elif not has_gc_basis:
                eta = np.zeros((n_new, 3), dtype=np.float64)
            else:
                eta = _solve_exp_family_gc_mle(cell_mean, n_bg, self.bg_hist_w, self.bg_hist_Q, apply_js_shrinkage=True)
            h_bins = eval_gc_bin_tilts(eta, self.bg_hist_Q)
            alpha_gc = _compute_cell_gc_coeffs(h_bins, self.gc_bin_mass)

        has_sat_batch = (
            has_multi_batch
            and self.sat_batch_ids is not None
            and self.sat_batch_grid_splits is not None
            and self.sat_batch_rank_splits is not None
            and self.sat_batch_log_n_grid is not None
            and self.sat_batch_a_grid is not None
            and self.sat_batch_ids.size > 0
        )
        has_sat_single = self.sat_log_n_grid is not None and self.sat_a_grid is not None and self.sat_a_grid.size > 0
        if has_sat_batch or has_sat_single:
            n_new_frag = np.asarray(Xf.sum(axis=1)).ravel().astype(np.float64)
            if has_sat_batch:
                tot_sat_r = int(self.sat_batch_rank_splits[-1])
                alpha_sat = np.zeros((n_new, tot_sat_r), dtype=np.float32)
                w_u = 1.0 / float(self.batch_names.size)
                flat_pos = 0
                for b_idx in range(int(self.sat_batch_ids.size)):
                    g = int(self.sat_batch_ids[b_idx])
                    g0, g1 = int(self.sat_batch_grid_splits[b_idx]), int(self.sat_batch_grid_splits[b_idx + 1])
                    r0, r1 = int(self.sat_batch_rank_splits[b_idx]), int(self.sat_batch_rank_splits[b_idx + 1])
                    n_g_pts = g1 - g0
                    r_g = r1 - r0
                    ln_g = self.sat_batch_log_n_grid[g0:g1]
                    a_g = self.sat_batch_a_grid[flat_pos : flat_pos + n_g_pts * r_g].reshape(n_g_pts, r_g)
                    flat_pos += n_g_pts * r_g
                    m_g = g_codes == g
                    if np.any(m_g):
                        alpha_sat[m_g, r0:r1] = _eval_saturation_alpha(n_new_frag[m_g], ln_g, a_g)
                    if np.any(m_unseen):
                        alpha_sat[m_unseen, r0:r1] = w_u * _eval_saturation_alpha(n_new_frag[m_unseen], ln_g, a_g)
                if flat_pos != self.sat_batch_a_grid.size:
                    raise ValueError(f"Corrupt multi-batch saturation table: consumed {flat_pos} != {self.sat_batch_a_grid.size}.")
            else:
                alpha_sat = _eval_saturation_alpha(n_new_frag, self.sat_log_n_grid, self.sat_a_grid)
            alpha_use = np.hstack([alpha_gc, alpha_sat])
        else:
            alpha_use = alpha_gc
        _, theta_star, _, _ = _project_cells_with_noise_cov(Xf, self.Phi_K, self.B_gc, alpha_use, self.sigma_bio)
        return theta_star

    def save(self, path: str | Path) -> Path:
        """Save frozen INTAGLIO embedding model (adds .npz suffix if absent)."""
        p = Path(path)
        if p.suffix != ".npz":
            p = p.with_suffix(p.suffix + ".npz")
        p.parent.mkdir(parents=True, exist_ok=True)
        has_map = self.leaf_to_feat_indptr is not None
        has_batches = self.batch_names is not None and self.batch_names.size > 0
        has_batch_hw = self.batch_bg_hist_w is not None and self.batch_bg_hist_w.size > 0
        has_sat = self.sat_log_n_grid is not None and self.sat_a_grid is not None and self.sat_a_grid.size > 0
        has_sat_batch = (
            self.sat_batch_ids is not None
            and self.sat_batch_grid_splits is not None
            and self.sat_batch_rank_splits is not None
            and self.sat_batch_log_n_grid is not None
            and self.sat_batch_a_grid is not None
            and self.sat_batch_ids.size > 0
        )
        np.savez_compressed(
            p,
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
            Phi_K=self.Phi_K,
            B_gc=self.B_gc,
            gc_bin_mass=self.gc_bin_mass,
            feat_gc=self.feat_gc,
            bg_hist_w=self.bg_hist_w,
            bg_hist_Q=self.bg_hist_Q,
            bg_leaf_w=self.bg_leaf_w,
            stieltjes_params=self.stieltjes_params,
            repeat_cap=np.array([self.repeat_cap], dtype=np.float64),
            has_map=np.array([1 if has_map else 0], dtype=np.int8),
            leaf_to_feat_indptr=self.leaf_to_feat_indptr if has_map else np.zeros(0, dtype=np.int32),
            leaf_to_feat_indices=self.leaf_to_feat_indices if has_map else np.zeros(0, dtype=np.int32),
            leaf_to_feat_data=self.leaf_to_feat_data if has_map else np.zeros(0, dtype=np.float32),
            has_knn=np.array([1 if self.knn_indices is not None else 0], dtype=np.int8),
            knn_indices=self.knn_indices if self.knn_indices is not None else np.zeros((0, 0), dtype=np.int32),
            knn_log_bf=self.knn_log_bf if self.knn_log_bf is not None else np.zeros((0, 0), dtype=np.float32),
            has_batches=np.array([1 if has_batches else 0], dtype=np.int8),
            batch_names=self.batch_names.astype(str) if has_batches else np.zeros(0, dtype=str),
            has_batch_hw=np.array([1 if has_batch_hw else 0], dtype=np.int8),
            batch_bg_hist_w=self.batch_bg_hist_w if has_batch_hw else np.zeros((0, 0), dtype=np.float64),
            has_sat=np.array([1 if has_sat else 0], dtype=np.int8),
            sat_log_n_grid=self.sat_log_n_grid if has_sat else np.zeros(0, dtype=np.float64),
            sat_a_grid=self.sat_a_grid if has_sat else np.zeros((0, 0), dtype=np.float64),
            has_sat_batch=np.array([1 if has_sat_batch else 0], dtype=np.int8),
            sat_batch_ids=self.sat_batch_ids if has_sat_batch else np.zeros(0, dtype=np.int32),
            sat_batch_grid_splits=self.sat_batch_grid_splits if has_sat_batch else np.zeros(0, dtype=np.int32),
            sat_batch_rank_splits=self.sat_batch_rank_splits if has_sat_batch else np.zeros(0, dtype=np.int32),
            sat_batch_log_n_grid=self.sat_batch_log_n_grid if has_sat_batch else np.zeros(0, dtype=np.float64),
            sat_batch_a_grid=self.sat_batch_a_grid if has_sat_batch else np.zeros(0, dtype=np.float64),
            count_fano_scale=np.array([self.count_fano_scale], dtype=np.float64),
            count_disp_slope=np.array([self.count_disp_slope], dtype=np.float64),
            has_opk=np.array([1 if (self.opk_W is not None and self.opk_b is not None) else 0], dtype=np.int8),
            opk_W=self.opk_W.astype(np.float32) if self.opk_W is not None else np.zeros((0, 0), dtype=np.float32),
            opk_b=self.opk_b.astype(np.float64) if self.opk_b is not None else np.zeros(0, dtype=np.float64),
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> "IntaglioEmbedding":
        """Load frozen INTAGLIO embedding model (accepts path with or without .npz suffix)."""
        p = Path(path)
        if not p.exists() and p.suffix != ".npz":
            p_npz = p.with_suffix(p.suffix + ".npz")
            if p_npz.exists():
                p = p_npz
        d = np.load(p, allow_pickle=False)
        has_map = bool(int(d["has_map"][0]))
        has_knn = bool(int(d["has_knn"][0]))
        has_batches = bool(int(d["has_batches"][0])) if "has_batches" in d else False
        has_batch_hw = bool(int(d["has_batch_hw"][0])) if "has_batch_hw" in d else False
        has_sat = bool(int(d["has_sat"][0])) if "has_sat" in d else False
        has_sat_batch = bool(int(d["has_sat_batch"][0])) if "has_sat_batch" in d else False
        has_opk = bool(int(d["has_opk"][0])) if "has_opk" in d else False
        return cls(
            embedding=d["embedding"],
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
            Phi_K=d["Phi_K"],
            B_gc=d["B_gc"],
            gc_bin_mass=d["gc_bin_mass"],
            feat_gc=d["feat_gc"],
            bg_hist_w=d["bg_hist_w"],
            bg_hist_Q=d["bg_hist_Q"],
            bg_leaf_w=d["bg_leaf_w"],
            stieltjes_params=d["stieltjes_params"],
            repeat_cap=float(d["repeat_cap"][0]) if "repeat_cap" in d else 2.0,
            leaf_to_feat_indptr=d["leaf_to_feat_indptr"] if has_map else None,
            leaf_to_feat_indices=d["leaf_to_feat_indices"] if has_map else None,
            leaf_to_feat_data=d["leaf_to_feat_data"] if has_map else None,
            knn_indices=d["knn_indices"] if has_knn else None,
            knn_log_bf=d["knn_log_bf"] if has_knn else None,
            batch_names=d["batch_names"] if has_batches else None,
            batch_bg_hist_w=d["batch_bg_hist_w"] if has_batch_hw else None,
            sat_log_n_grid=d["sat_log_n_grid"] if has_sat else None,
            sat_a_grid=d["sat_a_grid"] if has_sat else None,
            sat_batch_ids=d["sat_batch_ids"] if has_sat_batch else None,
            sat_batch_grid_splits=d["sat_batch_grid_splits"] if has_sat_batch else None,
            sat_batch_rank_splits=d["sat_batch_rank_splits"] if has_sat_batch else None,
            sat_batch_log_n_grid=d["sat_batch_log_n_grid"] if has_sat_batch else None,
            sat_batch_a_grid=d["sat_batch_a_grid"] if has_sat_batch else None,
            count_fano_scale=float(d["count_fano_scale"][0]) if "count_fano_scale" in d else 1.0,
            count_disp_slope=float(d["count_disp_slope"][0]) if "count_disp_slope" in d else 0.0,
            opk_W=d["opk_W"] if has_opk else None,
            opk_b=d["opk_b"] if has_opk else None,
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
    """Fit INTAGLIO's zero-tuning, depth- and GC-invariant peak-free chromatin embedding (with optional marginal batch centering)."""
    use_cuda = False
    if device == "cuda":
        use_cuda = True
    elif device == "auto":
        try:
            import torch
            use_cuda = bool(torch.cuda.is_available())
        except Exception:
            use_cuda = False

    n_input_leaves = dataset.X_leaf.shape[1]

    # 1. Molecule-preserving disjoint enhancer tiling (1 molecule -> 1 tile; exact integer repeat cap)
    count_fano_scale = max(float(getattr(dataset, "count_fano_scale", 1.0)), 1.0)
    count_disp_slope = float(getattr(dataset, "count_disp_slope", 0.0))
    is_ext_mat = (dataset.physics is None) or (float(np.sum(dataset.physics.len_hist)) <= 0.0)
    if is_ext_mat and count_fano_scale == 1.0 and count_disp_slope == 0.0 and dataset.X_leaf.nnz > 0:
        count_fano_scale, count_disp_slope = _estimate_noise_variance_function(dataset.X_leaf)
    X_view, feat_gc_all, leaf_map_all, repeat_cap, count_fano_scale, count_disp_slope = _build_disjoint_enhancer_view(
        dataset.X_leaf,
        dataset.leaf_chrom_idx,
        dataset.leaf_start_bp,
        dataset.leaf_width_bp,
        dataset.leaf_gc,
        merge_sub_enhancer_bins=use_2shift,
        count_fano_scale=count_fano_scale,
        count_disp_slope=count_disp_slope,
        is_external_matrix=is_ext_mat,
    )

    # 2. Continuous marginal-count enrichment weight w_open(C_j) in [0, 1] with smooth sub-Poisson
    #    dispersion damping fano_w_j = min(1, Var_i(X_ij) / Mean_i(X_ij)):
    #    - Exact 1.0 on every Poisson or overdispersed ATAC peak (Var >= Mean);
    #    - Smoothly decays to 0 as a feature saturates toward a constant ceiling (zero step discontinuity
    #      between 100%-saturated and 99.9%-saturated columns, and exact 0 on identically constant features).
    n_c_v, n_f_v = X_view.shape
    if isinstance(X_view, CompactChromatinStore):
        col_tot_all = np.zeros(n_f_v, dtype=np.float64)
        col_s2_all = np.zeros(n_f_v, dtype=np.float64)
        for _, _, Xc in X_view.iter_row_chunks(32768, dtype=np.float32):
            if Xc.nnz == 0:
                continue
            d64 = Xc.data.astype(np.float64)
            col_tot_all += np.bincount(Xc.indices, weights=d64, minlength=n_f_v)
            col_s2_all += np.bincount(Xc.indices, weights=d64 * d64, minlength=n_f_v)
    else:
        if X_view.nnz > 0:
            d64 = X_view.data.astype(np.float64)
            col_tot_all = np.bincount(X_view.indices, weights=d64, minlength=n_f_v)
            col_s2_all = np.bincount(X_view.indices, weights=d64 * d64, minlength=n_f_v)
        else:
            col_tot_all = np.zeros(n_f_v, dtype=np.float64)
            col_s2_all = np.zeros(n_f_v, dtype=np.float64)
    col_var_num = np.maximum(col_s2_all - (col_tot_all * col_tot_all) / max(float(n_c_v), 1.0), 0.0)
    fano_w_all = np.where(col_tot_all > 0.0, np.minimum(1.0, col_var_num / np.maximum(col_tot_all, 1e-30)), 0.0)
    col_tot_var = col_tot_all * fano_w_all
    varying_mask = col_tot_var > 0.0
    if int(varying_mask.sum()) < 2:
        # Every feature is identically constant across all cells -> zero between-cell covariance (rank 0).
        return IntaglioEmbedding(
            embedding=np.zeros((n_c_v, 0), dtype=np.float32),
            raw_projection=np.zeros((n_c_v, 0), dtype=np.float32),
            shot_noise_var=np.zeros((n_c_v, 0), dtype=np.float32),
            shot_noise_trace=np.zeros(n_c_v, dtype=np.float32),
            sigma_bio=np.zeros(0, dtype=np.float32),
            null_spectral_edge=0.0,
            all_eigenvalues=np.zeros(0, dtype=np.float32),
            doublet_collision_z=np.zeros(n_c_v, dtype=np.float32),
            cell_gc_eta=np.zeros((n_c_v, 3), dtype=np.float32),
            n_input_leaves=n_input_leaves,
            n_selected_features=0,
            Phi_K=np.zeros((0, 0), dtype=np.float32),
            B_gc=np.zeros((0, 0), dtype=np.float32),
            gc_bin_mass=np.zeros(0, dtype=np.float64),
            feat_gc=np.zeros(0, dtype=np.float32),
            bg_hist_w=np.zeros(0, dtype=np.float64),
            bg_hist_Q=np.zeros((0, 3), dtype=np.float64),
            bg_leaf_w=np.zeros(0, dtype=np.float32),
            stieltjes_params=np.zeros(11, dtype=np.float64),
            repeat_cap=float(repeat_cap),
            count_fano_scale=float(count_fano_scale),
            count_disp_slope=float(count_disp_slope),
        )

    pos_all = col_tot_var[varying_mask]
    mean_c_all = float(np.mean(pos_all)) if pos_all.size > 0 else 0.0
    excess_all = np.where(col_tot_var > mean_c_all * (1.0 + 1e-12), col_tot_var - mean_c_all, 0.0)
    w_open_all = fano_w_all * (excess_all / (excess_all + np.sqrt(max(mean_c_all, 1.0))))

    nz_w = w_open_all > 0.0
    if int(nz_w.sum()) < 2:
        nz_w = varying_mask.copy()
        w_open_all = fano_w_all.copy()

    if np.all(nz_w):
        X_csr: SparseLike = X_view
        feat_gc = feat_gc_all
        w_open = w_open_all
        leaf_map = leaf_map_all
    elif isinstance(X_view, CompactChromatinStore):
        # Stream active nz_w columns into a compact store (bounded RAM & exact parity with in-memory CSR!)
        sel = np.flatnonzero(nz_w).astype(np.int32)
        def _sel_iter():
            for _, _, Xc in X_view.iter_row_chunks(32768, dtype=np.float32):
                yield Xc[:, sel].tocsr()
        X_csr = CompactChromatinStore.from_row_chunks(_sel_iter(), shape=(X_view.shape[0], int(sel.size)), dtype=X_view.dtype, store_dir=None, build_csc=True)
        feat_gc = feat_gc_all[nz_w]
        w_open = w_open_all[nz_w]
        if leaf_map_all is not None:
            leaf_map = leaf_map_all[:, nz_w].tocsc()
        else:
            leaf_map = sp.csc_matrix(
                (np.ones(sel.size, dtype=np.float32), (sel, np.arange(sel.size, dtype=np.int32))),
                shape=(n_input_leaves, sel.size),
            )
    else:
        X_csr = X_view[:, nz_w].tocsr()
        feat_gc = feat_gc_all[nz_w]
        w_open = w_open_all[nz_w]
        if leaf_map_all is not None:
            leaf_map = leaf_map_all[:, nz_w].tocsc()
        else:
            sel = np.flatnonzero(nz_w).astype(np.int32)
            leaf_map = sp.csc_matrix(
                (np.ones(sel.size, dtype=np.float32), (sel, np.arange(sel.size, dtype=np.int32))),
                shape=(n_input_leaves, sel.size),
            )

    n_cells, n_feat = X_csr.shape
    if leaf_map is None:
        feat_chrom = dataset.leaf_chrom_idx
        feat_start = dataset.leaf_start_bp
        feat_width = dataset.leaf_width_bp
    else:
        lm_csc = leaf_map.tocsc()
        feat_chrom = np.zeros(n_feat, dtype=np.int32)
        feat_start = np.zeros(n_feat, dtype=np.int64)
        feat_width = np.zeros(n_feat, dtype=np.int64)
        for j_m in range(n_feat):
            c0, c1 = lm_csc.indptr[j_m], lm_csc.indptr[j_m + 1]
            if c1 > c0:
                l_idx = lm_csc.indices[c0:c1]
                feat_chrom[j_m] = int(dataset.leaf_chrom_idx[l_idx[0]])
                s0_m = int(np.min(dataset.leaf_start_bp[l_idx]))
                e0_m = int(np.max(dataset.leaf_start_bp[l_idx] + dataset.leaf_width_bp[l_idx]))
                feat_start[j_m] = s0_m
                feat_width[j_m] = max(e0_m - s0_m, 1)
    feat_counts = np.asarray(X_csr.sum(axis=0)).ravel().astype(np.float64)
    cell_nfrag = np.asarray(X_csr.sum(axis=1)).ravel().astype(np.float64)
    S_tot = max(float(feat_counts.sum()), 1.0)

    # 3. Zero-copy Stieltjes degree-3 GC tilts + partition quadrature
    pos_c = feat_counts[feat_counts > 0]
    med_c = float(np.median(pos_c)) if pos_c.size > 0 else 1.0
    bg_leaf_w = np.minimum(feat_counts, med_c) / np.maximum(feat_counts, 1.0)
    bg_mass = feat_counts * bg_leaf_w
    gc_bin_id, bg_hist_w, bg_hist_Q, st_params = _build_gc_partition(feat_gc.astype(np.float64), bg_mass, n_bins=GC_BINS)
    n_gcb = int(bg_hist_Q.shape[0])

    batch_names_arr = None
    b_codes = None
    batch_feat_counts = None
    batch_bg_hist_w = None
    if batch_labels is not None:
        bl = np.asarray(batch_labels, dtype=str).ravel()
        if bl.size != n_cells:
            raise ValueError(f"batch_labels length {bl.size} != n_cells {n_cells}.")
        uniq_b, b_codes_raw = np.unique(bl, return_inverse=True)
        if uniq_b.size >= 2:
            batch_names_arr = uniq_b
            b_codes = b_codes_raw
            n_b = int(uniq_b.size)
            batch_feat_counts = np.zeros((n_b, n_feat), dtype=np.float64)
            if isinstance(X_csr, CompactChromatinStore):
                for r0, r1, Xc in X_csr.iter_row_chunks(32768, dtype=np.float32):
                    bc_c = b_codes[r0:r1]
                    B_ind = sp.csr_matrix(
                        (np.ones(r1 - r0, dtype=np.float64), (bc_c, np.arange(r1 - r0, dtype=np.int32))),
                        shape=(n_b, r1 - r0),
                    )
                    batch_feat_counts += np.asarray((B_ind @ Xc.astype(np.float64)).toarray(), dtype=np.float64)
            else:
                B_ind = sp.csr_matrix(
                    (np.ones(n_cells, dtype=np.float64), (b_codes, np.arange(n_cells, dtype=np.int32))),
                    shape=(n_b, n_cells),
                )
                batch_feat_counts = np.asarray((B_ind @ X_csr).toarray(), dtype=np.float64)
            batch_bg_hist_w = np.zeros((n_b, n_gcb), dtype=np.float64)
            w_f_bg = bg_leaf_w.astype(np.float64)
            for g in range(n_b):
                bm_g = np.bincount(gc_bin_id, weights=batch_feat_counts[g] * w_f_bg, minlength=n_gcb).astype(np.float64)
                tot_bm_g = float(bm_g.sum())
                batch_bg_hist_w[g] = (bm_g / tot_bm_g) if tot_bm_g > 0.0 else bg_hist_w

    if bg_hist_w.size <= 1 or float(bg_mass.sum()) <= 0.0:
        eta = np.zeros((n_cells, 3), dtype=np.float64)
    else:
        Q_gc = _eval_stieltjes_deg2(feat_gc, st_params)
        w_f = bg_leaf_w.astype(np.float64)
        n_bg = np.asarray(X_csr @ w_f).ravel().astype(np.float64)
        cell_Q = np.asarray(X_csr @ (w_f[:, None] * Q_gc), dtype=np.float64)
        cell_mean = cell_Q / np.maximum(n_bg[:, None], 1.0)
        if batch_bg_hist_w is not None and b_codes is not None:
            # Fit cell GC tilts strictly relative to each cell's own batch GC baseline so pi^{(g)}
            # does not double-count batch-level GC skew!
            eta = np.zeros((n_cells, 3), dtype=np.float64)
            for g in range(batch_bg_hist_w.shape[0]):
                m_g = b_codes == g
                if np.any(m_g):
                    eta[m_g] = _solve_exp_family_gc_mle(
                        cell_mean[m_g], n_bg[m_g], batch_bg_hist_w[g], bg_hist_Q, apply_js_shrinkage=True
                    )
        else:
            eta = _solve_exp_family_gc_mle(cell_mean, n_bg, bg_hist_w, bg_hist_Q, apply_js_shrinkage=True)
    h_bins = eval_gc_bin_tilts(eta, bg_hist_Q)

    # 4. Fisher-Rao Matrix-Bernstein feature weight & (batch x GC_bin) partition-of-unity null basis
    mb_floor = float(np.log(max(float(n_cells) * float(n_feat), 2.0)))
    pi_emp = feat_counts / S_tot
    wf = (w_open / np.sqrt(np.maximum(pi_emp + mb_floor / S_tot, 1e-15))).astype(np.float32)

    if batch_names_arr is not None and b_codes is not None:
        B_gc, alpha_gc, gc_bin_mass = _build_batch_gc_basis(
            X_csr, b_codes, int(batch_names_arr.size), gc_bin_id, n_gcb, h_bins, pi_emp,
            batch_feat_counts=batch_feat_counts,
        )
    else:
        B_gc, gc_bin_mass = _build_gc_bin_basis(gc_bin_id, pi_emp, n_bins=n_gcb)
        alpha_gc = _compute_cell_gc_coeffs(h_bins, gc_bin_mass)

    # 4b. Append low-rank diploid-censored Poisson saturation null columns when heavy-tailed rates approach repeat_cap
    sat_cap = float(repeat_cap)
    if X_csr.nnz > 0:
        if isinstance(X_csr, CompactChromatinStore):
            x_max_obs = float(max((float(Xc.data.max()) for _, _, Xc in X_csr.iter_row_chunks(32768) if Xc.nnz > 0), default=0.0))
        else:
            x_max_obs = float(X_csr.data.max())
        if x_max_obs > 0.0 and x_max_obs < sat_cap:
            sat_cap = x_max_obs
    sat_log_n_grid = None
    sat_a_grid = None
    sat_batch_ids = None
    sat_batch_grid_splits = None
    sat_batch_rank_splits = None
    sat_batch_log_n_grid = None
    sat_batch_a_grid = None
    if batch_names_arr is not None and b_codes is not None and batch_feat_counts is not None:
        # Fit saturation residuals per batch relative to each batch's own linear marginal pi^{(g)}
        b_sat_blocks = []
        a_sat_blocks = []
        sb_ids = []
        sg_list = []
        sa_flat_list = []
        g_splits = [0]
        r_splits = [0]
        for g in range(int(batch_names_arr.size)):
            m_g = b_codes == g
            if not np.any(m_g):
                continue
            sat_g = _fit_censored_poisson_null_basis(cell_nfrag[m_g], batch_feat_counts[g], sat_cap)
            if sat_g is None:
                continue
            B_sat_g, alpha_sat_g, ln_g, A_g = sat_g
            alpha_full_g = np.zeros((n_cells, B_sat_g.shape[1]), dtype=np.float32)
            alpha_full_g[m_g] = alpha_sat_g
            b_sat_blocks.append(B_sat_g)
            a_sat_blocks.append(alpha_full_g)
            sb_ids.append(g)
            sg_list.append(ln_g)
            sa_flat_list.append(A_g.ravel())
            g_splits.append(g_splits[-1] + int(ln_g.size))
            r_splits.append(r_splits[-1] + int(B_sat_g.shape[1]))
        if b_sat_blocks:
            B_gc = np.hstack([B_gc, *b_sat_blocks]).astype(np.float32)
            alpha_gc = np.hstack([alpha_gc, *a_sat_blocks]).astype(np.float32)
            sat_batch_ids = np.array(sb_ids, dtype=np.int32)
            sat_batch_grid_splits = np.array(g_splits, dtype=np.int32)
            sat_batch_rank_splits = np.array(r_splits, dtype=np.int32)
            sat_batch_log_n_grid = np.concatenate(sg_list).astype(np.float64)
            sat_batch_a_grid = np.concatenate(sa_flat_list).astype(np.float64)
    else:
        sat_res = _fit_censored_poisson_null_basis(cell_nfrag, feat_counts, sat_cap)
        if sat_res is not None:
            B_sat, alpha_sat, sat_log_n_grid, sat_a_grid = sat_res
            B_gc = np.hstack([B_gc, B_sat]).astype(np.float32)
            alpha_gc = np.hstack([alpha_gc, alpha_sat]).astype(np.float32)

    # 5. Pass 1: Warm-start Rao-Blackwell hollow U-statistic with depth-saturated squared weights
    pos_n = cell_nfrag[cell_nfrag >= 2.0]
    n_med = float(np.median(pos_n)) if pos_n.size > 0 else 100.0
    w0 = np.where(cell_nfrag >= 2.0, (cell_nfrag / (cell_nfrag + n_med)) ** 2, 0.0)
    omega0 = (w0 / max(float(w0.sum()), 1e-12)).astype(np.float32)
    dbl_z = _compute_diploid_collision_score(cell_nfrag, dataset.cell_collisions)

    cuda_cache = _CudaDirectCache(X_csr, wf, B_gc, alpha_gc) if use_cuda else None
    cpu_cache = None if use_cuda else _CpuMatvecCache(X_csr)

    # Exact per-feature residual dispersion psi_leaf = 1 + a1 * mu_tilde_eff from V(mu) = (a0 + a1*mu)*mu
    cell_hashes = _compute_cell_content_hashes(X_csr)
    local_band1, c_scale1, var_null1, inv_d1, var_res1 = _build_hollow_and_br_state(
        X_csr, wf, B_gc, alpha_gc, omega0, feat_chrom, feat_start, feat_width,
        bio_cov_factors=None, allow_local_straddling=is_ext_mat, band_bp=1000, repeat_cap=repeat_cap,
    )
    tau1, ev1, U1 = _solve_hollow_spectrum(
        X_csr, wf, B_gc, alpha_gc, omega0, max_rank=max_rank, seed=seed,
        use_cuda=use_cuda, cuda_cache=cuda_cache, cpu_cache=cpu_cache,
        local_band=local_band1,
        br_state=(cell_hashes, inv_d1, c_scale1, var_null1, var_res1, feat_chrom, feat_start, feat_width),
    )
    cap_eff = U1.shape[1] if max_rank is None else min(int(max_rank), U1.shape[1])
    K1 = min(int(np.sum(ev1 > tau1)), cap_eff)

    def _pack_result(th_star, th_hat, S_diag, tr_S, sig_K, tau_fin, ev_all, Phi_K, knn_idx, knn_bf):
        opk_W_fit, opk_b_fit = _fit_compact_opk_transform(dataset.X_leaf, th_star, batch_labels=batch_labels)
        return IntaglioEmbedding(
            embedding=th_star,
            raw_projection=th_hat,
            shot_noise_var=S_diag,
            shot_noise_trace=tr_S,
            sigma_bio=sig_K,
            null_spectral_edge=tau_fin,
            all_eigenvalues=ev_all.astype(np.float32),
            doublet_collision_z=dbl_z,
            cell_gc_eta=eta.astype(np.float32),
            n_input_leaves=n_input_leaves,
            n_selected_features=n_feat,
            Phi_K=Phi_K,
            B_gc=B_gc,
            gc_bin_mass=gc_bin_mass,
            feat_gc=feat_gc,
            bg_hist_w=bg_hist_w,
            bg_hist_Q=bg_hist_Q,
            bg_leaf_w=bg_leaf_w.astype(np.float32),
            stieltjes_params=np.array(st_params, dtype=np.float64),
            repeat_cap=repeat_cap,
            leaf_to_feat_indptr=leaf_map.indptr.astype(np.int32) if leaf_map is not None else None,
            leaf_to_feat_indices=leaf_map.indices.astype(np.int32) if leaf_map is not None else None,
            leaf_to_feat_data=leaf_map.data.astype(np.float32) if leaf_map is not None else None,
            knn_indices=knn_idx,
            knn_log_bf=knn_bf,
            batch_names=batch_names_arr,
            batch_bg_hist_w=batch_bg_hist_w,
            sat_log_n_grid=sat_log_n_grid,
            sat_a_grid=sat_a_grid,
            sat_batch_ids=sat_batch_ids,
            sat_batch_grid_splits=sat_batch_grid_splits,
            sat_batch_rank_splits=sat_batch_rank_splits,
            sat_batch_log_n_grid=sat_batch_log_n_grid,
            sat_batch_a_grid=sat_batch_a_grid,
            count_fano_scale=count_fano_scale,
            count_disp_slope=count_disp_slope,
            opk_W=opk_W_fit,
            opk_b=opk_b_fit,
        )

    if K1 == 0:
        empty = np.zeros((n_cells, 0), dtype=np.float32)
        return _pack_result(
            empty, empty, empty, np.zeros(n_cells, dtype=np.float32),
            np.zeros(0, dtype=np.float32), tau1, ev1,
            np.zeros((n_feat, 0), dtype=np.float32),
            np.zeros((n_cells, 0), dtype=np.int32) if compute_knn else None,
            np.zeros((n_cells, 0), dtype=np.float32) if compute_knn else None,
        )

    # 6. Pass 2: Gauss-Markov SNR precision weights
    Phi_1 = (wf[:, None] * U1[:, :K1]).astype(np.float32)
    sig1_net = np.maximum(ev1[:K1].astype(np.float64) - tau1, 1e-12)
    _, th_star1, tr_S1, _ = _project_cells_with_noise_cov(X_csr, Phi_1, B_gc, alpha_gc, sig1_net)

    sig_bio_tot = float(sig1_net.sum())
    w2 = np.where(
        cell_nfrag >= 2.0,
        ((cell_nfrag / (cell_nfrag + n_med)) ** 2)
        * (sig_bio_tot / np.maximum(sig_bio_tot + (float(np.sum(pi_emp * np.sum(Phi_1.astype(np.float64) ** 2, axis=1))) / np.maximum(cell_nfrag, 1.0)), 1e-12)),
        0.0,
    )
    omega2 = (w2 / max(float(w2.sum()), 1e-12)).astype(np.float32)

    # Pass-2 biological-variance deflation: subtract exact Pass-1 biological covariance (L1 @ M_bio_w2 @ L1^T)
    # from both the diagonal/local-band residual AND the Block-Rademacher null variance so major lineages never hide rare subtypes!
    th1_64 = th_star1.astype(np.float64)
    L1_64 = U1[:, :K1].astype(np.float64) / np.maximum(wf[:, None].astype(np.float64), 1e-12)
    ok2 = (cell_nfrag >= 2.0) & (omega2 > 0.0)
    inv_d2_w = np.where(ok2, omega2.astype(np.float64) / np.maximum(cell_nfrag * (cell_nfrag - 1.0), 1.0), 0.0)
    M_bio_w2 = (th1_64.T * (inv_d2_w * cell_nfrag * cell_nfrag)[None, :]) @ th1_64
    local_band2, c_scale2, var_null2, inv_d2, var_res2 = _build_hollow_and_br_state(
        X_csr, wf, B_gc, alpha_gc, omega2, feat_chrom, feat_start, feat_width,
        bio_cov_factors=(L1_64, M_bio_w2), allow_local_straddling=is_ext_mat, band_bp=1000, repeat_cap=repeat_cap,
    )
    tau2, ev2, U2 = _solve_hollow_spectrum(
        X_csr, wf, B_gc, alpha_gc, omega2, max_rank=max_rank, seed=seed + 31,
        use_cuda=use_cuda, cuda_cache=cuda_cache, cpu_cache=cpu_cache,
        local_band=local_band2,
        br_state=(cell_hashes, inv_d2, c_scale2, var_null2, var_res2, feat_chrom, feat_start, feat_width),
    )
    cap_eff2 = U2.shape[1] if max_rank is None else min(int(max_rank), U2.shape[1])
    K_star = min(int(np.sum(ev2 > tau2)), cap_eff2)

    if K_star == 0:
        empty = np.zeros((n_cells, 0), dtype=np.float32)
        return _pack_result(
            empty, empty, empty, np.zeros(n_cells, dtype=np.float32),
            np.zeros(0, dtype=np.float32), tau2, ev2,
            np.zeros((n_feat, 0), dtype=np.float32),
            np.zeros((n_cells, 0), dtype=np.int32) if compute_knn else None,
            np.zeros((n_cells, 0), dtype=np.float32) if compute_knn else None,
        )

    U_K = U2[:, :K_star].copy()
    for k in range(K_star):
        j_max = int(np.argmax(np.abs(U_K[:, k])))
        if U_K[j_max, k] < 0.0:
            U_K[:, k] = -U_K[:, k]

    Phi_K = (wf[:, None] * U_K).astype(np.float32)
    sig_K = np.maximum(ev2[:K_star].astype(np.float64) - tau2, 1e-12).astype(np.float32)
    th_hat, th_star, tr_S, S_diag = _project_cells_with_noise_cov(X_csr, Phi_K, B_gc, alpha_gc, sig_K)

    if compute_knn and n_cells > 1:
        knn_idx, knn_bf = compute_same_state_log_bf_knn(
            th_hat, th_star, S_diag, sig_K, n_neighbors=n_neighbors, use_cuda=use_cuda, seed=seed
        )
    else:
        knn_idx, knn_bf = None, None

    return _pack_result(th_star, th_hat, S_diag, tr_S, sig_K, tau2, ev2, Phi_K, knn_idx, knn_bf)
