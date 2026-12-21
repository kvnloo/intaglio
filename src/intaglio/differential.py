"""Continuous multi-scale peak-free differential accessibility and one-sample accessible-element calling."""
from __future__ import annotations

import ctypes
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import gammainc, gammaincc
from scipy.stats import norm

from ._native import get_native_lib
from .fragments import ChromatinDataset
from .store import CompactChromatinStore
from .tn5_bias import GC_BINS, _build_gc_partition, _eval_stieltjes_deg2


def _signed_binom_glr_vec(k: np.ndarray, m: np.ndarray, p0: np.ndarray) -> np.ndarray:
    """Signed Binomial Generalized Likelihood Ratio: sign(k - m*p0) * sqrt(2 * GLR_Bin(k, m; p0))."""
    k = np.asarray(k, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    p0 = np.clip(np.asarray(p0, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    valid = m > 0.0
    mu = m * p0
    p_hat = np.where(valid, np.clip(k / np.maximum(m, 1e-12), 0.0, 1.0), p0)
    glr = np.zeros_like(m, dtype=np.float64)
    m1 = valid & (k > 0.0)
    glr[m1] += k[m1] * np.log(np.maximum(p_hat[m1], 1e-15) / p0[m1])
    r = m - k
    m2 = valid & (r > 0.0)
    glr[m2] += r[m2] * np.log(np.maximum(1.0 - p_hat[m2], 1e-15) / (1.0 - p0[m2]))
    glr = np.maximum(glr, 0.0)
    z = np.sqrt(2.0 * glr)
    return np.where(k >= mu, z, -z)


def _run_rw_scan_1d(
    pref_A: np.ndarray,
    pref_AB: np.ndarray,
    pref_EA: np.ndarray,
    pref_EAB: np.ndarray,
    step_bp: float,
    L_eff_bp: float,
    min_w_bins: int,
    max_w_bins: int,
    screen_thresh: float = 0.0,
    max_out: Optional[int] = None,
    minimal_first: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run Rivera-Walther sparse continuous interval scan with Dumbgen-Spokoiny scale calibration.

    When `max_out=None`, sizes the output buffer dynamically (up to 262,144 intervals/chrom) so dense contrasts are never silently truncated.
    """
    n_bins = pref_A.size - 1
    if n_bins < min_w_bins:
        e_i = np.zeros(0, dtype=np.int32)
        e_f = np.zeros(0, dtype=np.float64)
        return e_i, e_i, e_f, e_f

    cap_out = int(max_out) if max_out is not None else max(8192, min(n_bins // max(1, min_w_bins) + 1, 262144))

    lib = get_native_lib()
    if lib is not None:
        pA = np.ascontiguousarray(pref_A, dtype=np.float64)
        pAB = np.ascontiguousarray(pref_AB, dtype=np.float64)
        pEA = np.ascontiguousarray(pref_EA, dtype=np.float64)
        pEAB = np.ascontiguousarray(pref_EAB, dtype=np.float64)
        out_s = np.empty(cap_out, dtype=np.int32)
        out_e = np.empty(cap_out, dtype=np.int32)
        out_t = np.empty(cap_out, dtype=np.float64)
        out_z = np.empty(cap_out, dtype=np.float64)
        n_hit = lib.intaglio_rivera_walther_scan(
            pA.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            pAB.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            pEA.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            pEAB.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int32(n_bins),
            ctypes.c_double(step_bp),
            ctypes.c_double(L_eff_bp),
            ctypes.c_int32(min_w_bins),
            ctypes.c_int32(max_w_bins),
            ctypes.c_double(screen_thresh),
            ctypes.c_int32(cap_out),
            ctypes.c_int32(1 if minimal_first else 0),
            out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_e.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_t.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out_s[:n_hit], out_e[:n_hit], out_t[:n_hit], out_z[:n_hit]

    cands = []
    w = max(1, min_w_bins)
    max_w = min(max_w_bins, n_bins)
    while w <= max_w:
        stride = max(1, w // 4)
        pen = float(np.sqrt(2.0 * np.log(max(np.e, np.e * L_eff_bp / (w * step_bp)))))
        starts = np.arange(0, n_bins - w + 1, stride, dtype=np.int32)
        ends = starts + w
        m = pref_AB[ends] - pref_AB[starts]
        nz = m >= 3.0
        if np.any(nz):
            s_v, e_v, m_v = starts[nz], ends[nz], m[nz]
            k_v = pref_A[e_v] - pref_A[s_v]
            eA_v = pref_EA[e_v] - pref_EA[s_v]
            eAB_v = pref_EAB[e_v] - pref_EAB[s_v]
            p0_v = np.where(eAB_v > 1e-12, eA_v / np.maximum(eAB_v, 1e-12), 0.5)
            z_v = _signed_binom_glr_vec(k_v, m_v, p0_v)
            t_v = np.where(z_v >= 0.0, z_v - pen, z_v + pen)
            hit = np.where(z_v >= 0.0, t_v >= screen_thresh, (-t_v) >= screen_thresh)
            for sv, ev, tv, zv in zip(s_v[hit], e_v[hit], t_v[hit], z_v[hit]):
                cands.append((int(sv), int(ev), float(tv), float(zv)))
        nw = int(np.floor(w * 1.25 + 0.5))
        w = max(w + 1, nw)

    if minimal_first:
        cands.sort(key=lambda x: (x[1] - x[0], -abs(x[2]), x[0]))
    else:
        cands.sort(key=lambda x: (-abs(x[2]), x[0], x[1]))
    kept = []
    for s, e, t_ms, gz in cands:
        if len(kept) >= cap_out:
            break
        if any(s < ke and ks < e for ks, ke, _, _ in kept):
            continue
        kept.append((s, e, t_ms, gz))

    if not kept:
        e_i = np.zeros(0, dtype=np.int32)
        e_f = np.zeros(0, dtype=np.float64)
        return e_i, e_i, e_f, e_f
    return (
        np.array([x[0] for x in kept], dtype=np.int32),
        np.array([x[1] for x in kept], dtype=np.int32),
        np.array([x[2] for x in kept], dtype=np.float64),
        np.array([x[3] for x in kept], dtype=np.float64),
    )


def _pooled_permutation_qvalues(
    obs_abs_scores: np.ndarray,
    null_abs_scores: np.ndarray,
    n_mirrors: int,
    null_max_scores: Optional[np.ndarray] = None,
    alpha: float = 0.05,
) -> np.ndarray:
    """Pooled label-permutation q-values with +1 finite-sample pseudo-count and Westfall-Young top-hit guard:
      FDP_hat(t) = (1 + sum_{m=1}^M #{null_m >= t}) / (M * max(1, #{obs >= t})).
    When `null_max_scores` is supplied and `M` has sufficient resolution (`1 / (M + 1) <= alpha`),
    floors `q` by the exact global-null Westfall-Young p-value `(1 + sum_m 1[max_m >= s_o[0]]) / (M + 1)`
    so `R = 2, V = 1` at `M = 20` cannot falsely reject the global null.
    """
    n_obs = obs_abs_scores.size
    if n_obs == 0:
        return np.zeros(0, dtype=np.float64)
    M = max(1, int(n_mirrors))
    ord_o = np.argsort(obs_abs_scores)[::-1]
    s_o = obs_abs_scores[ord_o]
    s_n = np.sort(null_abs_scores)
    idx_n = np.searchsorted(s_n, s_o, side="left")
    v_sum = (s_n.size - idx_n).astype(np.float64)
    ranks = np.arange(1, n_obs + 1, dtype=np.float64)
    fdp = (1.0 + v_sum) / (float(M) * ranks)
    q_sorted = np.minimum(1.0, np.minimum.accumulate(fdp[::-1])[::-1])
    if null_max_scores is not None and null_max_scores.size == M and (1.0 / float(M + 1)) <= float(alpha):
        p_wy_top = (1.0 + float(np.sum(null_max_scores >= s_o[0]))) / float(M + 1)
        q_sorted = np.maximum(q_sorted, min(1.0, p_wy_top))
    q_out = np.empty(n_obs, dtype=np.float64)
    q_out[ord_o] = q_sorted
    return q_out


# Backward-compatible alias
_pooled_knockoff_qvalues = _pooled_permutation_qvalues


def _fit_conditional_gc_p0(
    cnt_A: np.ndarray,
    cnt_B: np.ndarray,
    tot_A_n: float,
    tot_B_n: float,
    bg_leaf_w: np.ndarray,
    P_leaf: np.ndarray,
    n_gcb: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Conditional Binomial logistic IRLS for group-A vs group-B smooth GC log-odds."""
    n_leaves = cnt_A.size
    p0_global = float(np.clip(tot_A_n / max(tot_A_n + tot_B_n, 1e-12), 1e-12, 1.0 - 1e-12))
    if n_gcb <= 1:
        p0_leaf = np.full(n_leaves, p0_global, dtype=np.float64)
        return p0_leaf, np.ones(n_leaves, dtype=np.float64), np.ones(n_leaves, dtype=np.float64)

    w_m = (cnt_A + cnt_B) * bg_leaf_w
    w_k = cnt_A * bg_leaf_w
    D = P_leaf.shape[1]
    X_des = np.column_stack([np.ones(n_leaves, dtype=np.float64), P_leaf])
    beta = np.zeros(D + 1, dtype=np.float64)
    beta[0] = np.log(p0_global / (1.0 - p0_global))
    eye_p = 1e-6 * np.eye(D + 1)
    for _ in range(15):
        eta_lin = np.clip(X_des @ beta, -15.0, 15.0)
        p_hat = 1.0 / (1.0 + np.exp(-eta_lin))
        grad = X_des.T @ (w_k - w_m * p_hat)
        W_irls = w_m * p_hat * (1.0 - p_hat)
        H = (X_des.T * W_irls) @ X_des + eye_p
        step = np.linalg.solve(H, grad)
        beta += step
        if float(np.max(np.abs(step))) < 1e-7:
            break
    p0_leaf = np.clip(1.0 / (1.0 + np.exp(-np.clip(X_des @ beta, -15.0, 15.0))), 1e-12, 1.0 - 1e-12)
    log_ratio = (P_leaf @ beta[1:]) + (beta[0] - np.log(p0_global / (1.0 - p0_global)))
    half_lr = np.clip(0.5 * log_ratio, -6.0, 6.0)
    return p0_leaf, np.exp(half_lr), np.exp(-half_lr)


def _fit_conditional_gc_p0_paired(
    X_dA: sp.spmatrix,
    X_dAB: sp.spmatrix,
    n_dA: np.ndarray,
    n_dB: np.ndarray,
    bg_leaf_w: np.ndarray,
    P_leaf: np.ndarray,
    n_gcb: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Donor-stratified conditional Binomial logistic IRLS for within-donor GC log-odds and background offsets."""
    n_leaves = P_leaf.shape[0]
    n_donors = X_dA.shape[0]
    delta_d_full = np.zeros(n_donors, dtype=np.float64)

    D = P_leaf.shape[1]
    X_dA_csr = X_dA.tocsr()
    X_dAB_csr = X_dAB.tocsr()
    X_dA_csr.sort_indices()
    X_dAB_csr.sort_indices()

    donor_data = []
    act_d_ids = []
    for d in range(n_donors):
        r0, r1 = int(X_dAB_csr.indptr[d]), int(X_dAB_csr.indptr[d + 1])
        # Skip donors with zero counts in either group (zero conditional likelihood information)
        if r1 <= r0 or n_dA[d] <= 0.0 or n_dB[d] <= 0.0:
            continue
        cols = X_dAB_csr.indices[r0:r1]
        m_v = X_dAB_csr.data[r0:r1].astype(np.float64) * bg_leaf_w[cols]
        a0, a1 = int(X_dA_csr.indptr[d]), int(X_dA_csr.indptr[d + 1])
        a_on = np.zeros(cols.size, dtype=np.float64)
        if a1 > a0:
            a_cols = X_dA_csr.indices[a0:a1]
            pos = np.searchsorted(cols, a_cols)
            a_on[pos] = X_dA_csr.data[a0:a1].astype(np.float64)
        k_v = a_on * bg_leaf_w[cols]
        p0_d = float(np.clip(n_dA[d] / max(n_dA[d] + n_dB[d], 1e-12), 1e-12, 1.0 - 1e-12))
        logit0_d = float(np.log(p0_d / (1.0 - p0_d)))
        if n_gcb <= 1:
            tot_m = float(np.sum(m_v))
            tot_k = float(np.sum(k_v))
            if tot_m > 0.0 and 0.0 < tot_k < tot_m:
                p_bg = float(np.clip(tot_k / tot_m, 1e-12, 1.0 - 1e-12))
                delta_d_full[d] = float(np.clip(np.log(p_bg / (1.0 - p_bg)) - logit0_d, -12.0, 12.0))
        else:
            donor_data.append((cols, k_v, m_v, logit0_d))
            act_d_ids.append(d)

    if n_gcb <= 1 or not donor_data:
        return np.ones(n_leaves, dtype=np.float64), np.ones(n_leaves, dtype=np.float64), delta_d_full

    n_act = len(donor_data)
    beta_gc = np.zeros(D, dtype=np.float64)
    delta_d = np.zeros(n_act, dtype=np.float64)
    eye_d = np.eye(D, dtype=np.float64)

    # Exact block-Schur Newton IRLS over per-donor offsets delta_d + shared within-donor GC slope beta_gc
    for _ in range(15):
        g_b = np.zeros(D, dtype=np.float64)
        H_bb = np.zeros((D, D), dtype=np.float64)
        d_info = []
        for idx_d, (cols, k_v, m_v, logit0_d) in enumerate(donor_data):
            Pd = P_leaf[cols]
            eta = np.clip(logit0_d + delta_d[idx_d] + Pd @ beta_gc, -15.0, 15.0)
            p_hat = 1.0 / (1.0 + np.exp(-eta))
            res = k_v - m_v * p_hat
            w = m_v * p_hat * (1.0 - p_hat)
            h_aa = float(np.sum(w)) + 1e-6
            g_a = float(np.sum(res))
            h_ab = Pd.T @ w
            g_b += (Pd.T @ res) - (h_ab * (g_a / h_aa))
            H_bb += (Pd.T * w) @ Pd - np.outer(h_ab, h_ab) / h_aa
            d_info.append((g_a, h_aa, h_ab))
        ridge = max(1e-6, 1e-8 * float(np.trace(H_bb)) / float(max(D, 1)))
        step_b = np.linalg.solve(H_bb + ridge * eye_d, g_b)
        step_norm = float(np.linalg.norm(step_b))
        if step_norm > 3.0:
            step_b = step_b * (3.0 / step_norm)
        max_step = float(np.max(np.abs(step_b)))
        beta_gc += step_b
        for idx_d, (g_a, h_aa, h_ab) in enumerate(d_info):
            step_a = float(np.clip((g_a - float(np.dot(h_ab, step_b))) / h_aa, -3.0, 3.0))
            delta_d[idx_d] += step_a
            if abs(step_a) > max_step:
                max_step = abs(step_a)
        if max_step < 1e-7:
            break

    for idx_d, d in enumerate(act_d_ids):
        delta_d_full[d] = float(np.clip(delta_d[idx_d], -12.0, 12.0))
    half_lr = np.clip(0.5 * (P_leaf @ beta_gc), -6.0, 6.0)
    return np.exp(half_lr), np.exp(-half_lr), delta_d_full



def _censored_poisson_g_dg(mu: np.ndarray, C: int) -> Tuple[np.ndarray, np.ndarray]:
    """Exact censored-Poisson expectation g_C(mu) = E[min(Pois(mu), C)] and derivative g_C'(mu) for any integer C >= 1.

    Uses the exact incomplete-gamma identities (no series truncation, no overflow for any mu >= 0):
      - C == 1: g_1(mu) = -expm1(-mu),  g_1'(mu) = exp(-mu)
      - C >= 2: g_C(mu) = mu * gammaincc(C - 1, mu) + C * gammainc(C, mu),  g_C'(mu) = gammaincc(C, mu)
    """
    mu_p = np.maximum(np.asarray(mu, dtype=np.float64), 0.0)
    if C == 1:
        return -np.expm1(-mu_p), np.exp(-mu_p)
    q_cm1 = np.clip(gammaincc(float(C), mu_p), 0.0, 1.0)
    q_cm2 = np.clip(gammaincc(float(C - 1), mu_p), 0.0, 1.0)
    p_ge_c = np.clip(gammainc(float(C), mu_p), 0.0, 1.0)
    return mu_p * q_cm2 + float(C) * p_ge_c, q_cm1


def _precompute_capped_poisson_null(
    cnt_AB: np.ndarray,
    ab_depth: np.ndarray,
    cap_C: int,
    n_bins: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute exact censored-Poisson expected count table g_C(lam_j * c_b) ONCE for all cells in A U B.

    Because the pooled cell set A U B and pooled counts cnt_AB are invariant across every permutation mirror,
    precomputing `g_mat` (n_nz, n_b) once makes each mirror contrast a single O(P * n_b) matvec (~10 ms)
    instead of re-solving Newton 21 times (20x faster and strictly order-symmetric between A-vs-B and B-vs-A!).
    Returns (nz_mask, cell_bin_idx, g_mat).
    """
    _g_dg = _censored_poisson_g_dg

    pos_m = ab_depth > 0.0
    n_pos = int(pos_m.sum())
    nz = cnt_AB > 0.0
    if n_pos == 0 or not np.any(nz):
        return nz, np.zeros(ab_depth.size, dtype=np.int32), np.zeros((0, 1), dtype=np.float64)

    # Bin all cells in A U B by depth into n_b quantile bins (same bins for every mirror!)
    pos_d = ab_depth[pos_m]
    edges = np.unique(np.quantile(pos_d, np.linspace(0.0, 1.0, min(int(n_bins), n_pos) + 1)))
    if edges.size < 2:
        cell_bin = np.zeros(ab_depth.size, dtype=np.int32)
        c_bin = np.array([float(pos_d.mean())], dtype=np.float64)
        w_bin = np.array([float(n_pos)], dtype=np.float64)
    else:
        cell_bin = np.clip(np.searchsorted(edges[1:-1], ab_depth, side="right"), 0, edges.size - 2).astype(np.int32)
        cell_bin[~pos_m] = -1
        n_b = int(edges.size - 1)
        w_bin = np.bincount(cell_bin[pos_m], minlength=n_b).astype(np.float64)
        s_bin = np.bincount(cell_bin[pos_m], weights=pos_d, minlength=n_b).astype(np.float64)
        ok_b = w_bin > 0.0
        # Remap to non-empty bins
        b_remap = np.full(n_b, -1, dtype=np.int32)
        b_remap[ok_b] = np.arange(int(ok_b.sum()), dtype=np.int32)
        cell_bin = np.where(cell_bin >= 0, b_remap[np.maximum(cell_bin, 0)], -1)
        w_bin = w_bin[ok_b]
        c_bin = s_bin[ok_b] / w_bin

    c_scale = max(float(np.sum(w_bin * c_bin)) / max(float(w_bin.sum()), 1.0), 1e-12)
    c_cur = c_bin / c_scale
    target_bin_sum = c_bin.copy()
    tot_c = max(float(np.sum(w_bin * c_cur)), 1e-12)
    l_cur = cnt_AB[nz] / tot_c
    max_cap_sum = float(cap_C) * float(w_bin.sum())
    target = np.minimum(cnt_AB[nz], max_cap_sum * (1.0 - 1e-7))

    for _outer in range(50):
        l_prev = l_cur.copy()
        c_prev = c_cur.copy()
        for _ in range(8):
            mu = l_cur[:, None] * c_cur[None, :]
            g, dg = _g_dg(mu, cap_C)
            f_val = (g @ w_bin) - target
            df_val = np.maximum((dg * c_cur[None, :]) @ w_bin, 1e-15)
            step_l = f_val / df_val
            l_cur = np.maximum(l_cur - step_l, 1e-12)
            if float(np.max(np.abs(step_l) / np.maximum(l_cur, 1e-12))) < 1e-10:
                break
        for _ in range(4):
            mu = l_cur[:, None] * c_cur[None, :]
            g, dg = _g_dg(mu, cap_C)
            fb = g.sum(axis=0) - target_bin_sum
            dfb = np.maximum((dg * l_cur[:, None]).sum(axis=0), 1e-15)
            step_c = fb / dfb
            c_cur = np.maximum(c_cur - step_c, 1e-9)
            if float(np.max(np.abs(step_c) / np.maximum(c_cur, 1e-9))) < 1e-10:
                break
        rel_l = float(np.max(np.abs(l_cur - l_prev) / np.maximum(l_cur, 1e-12)))
        rel_c = float(np.max(np.abs(c_cur - c_prev) / np.maximum(c_cur, 1e-9)))
        if max(rel_l, rel_c) < 1e-10:
            break

    g_mat, _ = _g_dg(l_cur[:, None] * c_cur[None, :], cap_C)
    return nz, cell_bin, g_mat


def differential_accessibility(
    dataset: ChromatinDataset,
    group_a: np.ndarray,
    group_b: Optional[np.ndarray] = None,
    donor_labels: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    n_mirrors: Optional[int] = None,
    min_width_bp: Optional[int] = None,
    max_width_bp: Optional[int] = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Two-stage continuous multi-scale peak-free differential accessibility.

    - Zero-copy CSR group sums (`indicator @ X_leaf`) & batched sparse Stage-2 interval projection
      (eliminates 450 GB full-matrix CSC copies at 1M cells!).
    - Derives `n_mirrors = max(20, ceil(1 / alpha) - 1)` automatically when `n_mirrors=None`.
    - Scans Rivera-Walther ladder up to full chromosome length when `max_width_bp=None` (broad-mark safe!).
    """
    cols_out = [
        "chrom", "start", "end", "width_bp", "log2fc",
        "counts_a", "counts_b", "score", "z_sandwich", "qvalue", "significant",
    ]
    X_in = dataset.X_leaf
    is_store = isinstance(X_in, CompactChromatinStore)
    n_cells, n_leaves = X_in.shape

    mask_a = np.asarray(group_a, dtype=bool).ravel()
    if mask_a.size != n_cells:
        raise ValueError(f"group_a length {mask_a.size} != n_cells {n_cells}.")
    mask_b = (~mask_a) if group_b is None else (np.asarray(group_b, dtype=bool).ravel() & (~mask_a))

    idx_a = np.flatnonzero(mask_a)
    idx_b = np.flatnonzero(mask_b)
    if idx_a.size < 2 or idx_b.size < 2:
        return pd.DataFrame(columns=cols_out)

    # Derive permutation mirror count directly from requested alpha
    eff_mirrors = int(n_mirrors) if n_mirrors is not None else max(20, int(np.ceil(1.0 / max(float(alpha), 1e-4))) - 1)

    inv_fano = 1.0 / max(float(getattr(dataset, "count_fano_scale", 1.0)), 1.0)
    n_frag = np.asarray(X_in.sum(axis=1)).ravel().astype(np.float64) * inv_fano
    col_tot = np.asarray(X_in.sum(axis=0)).ravel().astype(np.float64) * inv_fano
    # Continuous self-triggering censored-Poisson ceiling check (zero C<=2 switch):
    # For any observed integer maximum C >= 1, test whether the uncapped Poisson upper tail
    # P(Pois(mu_top) > C) at the highest-rate cell*feature exceeds 1e-3 (meaning C actively censors
    # counts, e.g. cap = 1, 2, 3, 4, ...; on uncapped real data, x_max_raw >= mu_top + 4*sqrt(mu_top)
    # so the tail is negligible and the linear fast path is exact).
    cap_C_active = 0
    if X_in.nnz > 0:
        x_max_raw = float(X_in.data.max()) if not is_store else float(max((Xc.data.max() for _, _, Xc in X_in.iter_row_chunks(32768) if Xc.nnz > 0), default=0.0))
        s_tot_all = max(float(n_frag.sum()), 1.0)
        if x_max_raw >= 1.0 - 1e-4 and abs(x_max_raw - round(x_max_raw)) <= 1e-4:
            c_obs = int(round(x_max_raw))
            mu_top = (float(col_tot.max()) * float(n_frag.max())) / s_tot_all
            if (1.0 - float(gammaincc(float(c_obs + 1), max(mu_top, 0.0)))) > 1e-3:
                cap_C_active = c_obs
    pos_c = col_tot[col_tot > 0]
    med_c = float(np.median(pos_c)) if pos_c.size > 0 else 1.0
    bg_leaf_w = np.minimum(col_tot, med_c) / np.maximum(col_tot, 1.0)
    gc_arr = dataset.leaf_gc.astype(np.float64)
    _, _, hist_P, st_params = _build_gc_partition(gc_arr, col_tot * bg_leaf_w, n_bins=GC_BINS)
    n_gcb = hist_P.shape[0]
    P_leaf = _eval_stieltjes_deg2(gc_arr, st_params)

    i_ab = np.concatenate([idx_a, idx_b])
    is_a_ab = np.concatenate([np.ones(idx_a.size, dtype=bool), np.zeros(idx_b.size, dtype=bool)])
    ord_ab = np.argsort(i_ab)
    i_ab = i_ab[ord_ab]
    is_a_ab = is_a_ab[ord_ab]

    design = "cell"
    if donor_labels is not None:
        d_raw = np.asarray(donor_labels)[i_ab]
        uniq_d, d_inv = np.unique(d_raw, return_inverse=True)
        n_donors = uniq_d.size
        cnt_a_d = np.bincount(d_inv, weights=is_a_ab.astype(np.int64), minlength=n_donors)
        cnt_b_d = np.bincount(d_inv, weights=(~is_a_ab).astype(np.int64), minlength=n_donors)
        paired_d = (cnt_a_d >= 1) & (cnt_b_d >= 1)
        pure_a_d = (cnt_a_d >= 1) & (cnt_b_d == 0)
        pure_b_d = (cnt_b_d >= 1) & (cnt_a_d == 0)
        if int(paired_d.sum()) >= 2:
            design = "paired_donor"
            keep_d_ids = np.flatnonzero(paired_d)
            d_remap = np.full(n_donors, -1, dtype=np.int32)
            d_remap[keep_d_ids] = np.arange(keep_d_ids.size, dtype=np.int32)
            cell_d = d_remap[d_inv]
            ok_c = cell_d >= 0
            i_ab = i_ab[ok_c]
            is_a_ab = is_a_ab[ok_c]
            cell_d = cell_d[ok_c]
            n_donors_eff = int(keep_d_ids.size)
            donor_cells = [np.flatnonzero(cell_d == d) for d in range(n_donors_eff)]
            donor_n_a = [int(is_a_ab[dc].sum()) for dc in donor_cells]
        elif int(pure_a_d.sum()) >= 2 and int(pure_b_d.sum()) >= 2:
            design = "nested_donor"
            keep_d_ids = np.flatnonzero(pure_a_d | pure_b_d)
            d_remap = np.full(n_donors, -1, dtype=np.int32)
            d_remap[keep_d_ids] = np.arange(keep_d_ids.size, dtype=np.int32)
            cell_d = d_remap[d_inv]
            ok_c = cell_d >= 0
            i_ab = i_ab[ok_c]
            is_a_ab = is_a_ab[ok_c]
            cell_d = cell_d[ok_c]
            n_donors_eff = int(keep_d_ids.size)
            U_d = sp.csr_matrix(
                (np.full(i_ab.size, np.float32(inv_fano), dtype=np.float32), (cell_d, i_ab)),
                shape=(n_donors_eff, n_cells),
            )
            if is_store:
                X_unit_csc = sp.csc_matrix(np.vstack([X_in.dot_left(U_d[d].toarray().ravel()) for d in range(n_donors_eff)]), dtype=np.float32)
            else:
                X_unit_csc = (U_d @ X_in).tocsc()
            unit_depth = np.asarray(X_unit_csc.sum(axis=1)).ravel().astype(np.float64)
            unit_is_a_obs = pure_a_d[keep_d_ids]
        else:
            raise ValueError(
                f"donor_labels has neither >=2 paired donors nor >=2 pure-A and >=2 pure-B donors "
                f"(paired={int(paired_d.sum())}, pure_A={int(pure_a_d.sum())}, pure_B={int(pure_b_d.sum())})."
            )

    cap_cache = None
    X_csr_ref = None if is_store else (X_in if (sp.isspmatrix_csr(X_in) and X_in.dtype == np.float32) else X_in.tocsr().astype(np.float32))
    X_csc_ab = None if (is_store or design != "cell") else X_csr_ref[i_ab].tocsc()
    ab_depth = n_frag[i_ab]
    if cap_C_active > 0:
        ind_ab = np.zeros(n_cells, dtype=np.float64)
        ind_ab[i_ab] = inv_fano
        cnt_ab_pool = X_in.dot_left(ind_ab) if is_store else np.asarray(ind_ab @ X_csr_ref).ravel().astype(np.float64)
        nz_c0, cell_bin_c0, g_mat_c0 = _precompute_capped_poisson_null(cnt_ab_pool, ab_depth, cap_C_active, n_bins=32)
        nz_pos_map = np.full(n_leaves, -1, dtype=np.int32)
        nz_pos_map[nz_c0] = np.arange(int(nz_c0.sum()), dtype=np.int32)
        cap_cache = (nz_c0, cell_bin_c0, g_mat_c0, nz_pos_map)

    L_eff_bp = float(sum(int(dataset.chrom_lengths[c]) for c in dataset.chroms))
    base_step = max(1, int(dataset.physics.leaf_bp))
    min_w_bp = int(min_width_bp) if min_width_bp is not None else max(base_step, int(dataset.physics.nfr_upper_bp))
    min_w_bins = max(1, min_w_bp // base_step)

    chr_meta = []
    for cid, cname in enumerate(dataset.chroms):
        lidx = np.flatnonzero(dataset.leaf_chrom_idx == cid)
        if lidx.size == 0:
            continue
        st = dataset.leaf_start_bp[lidx].astype(np.int64)
        wd = dataset.leaf_width_bp[lidx].astype(np.int64)
        ord_l = np.argsort(st)
        lidx = lidx[ord_l]; st = st[ord_l]; wd = wd[ord_l]
        en = st + wd
        pref_max_en = np.maximum.accumulate(en)
        gb = (st // base_step).astype(np.int64)
        g_min = int(gb.min())
        gb_rel = (gb - g_min).astype(np.int32)
        n_grid = int(gb_rel.max()) + 1
        chr_meta.append((cid, cname, lidx, st, en, pref_max_en, gb_rel, g_min, n_grid))

    def _cell_group_sums(c_is_a: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
        """Zero-copy O(nnz) CSR group sums using indicator @ X (never copies the full matrix!)."""
        ind_a = np.zeros(n_cells, dtype=np.float64)
        ind_b = np.zeros(n_cells, dtype=np.float64)
        ind_a[i_ab[c_is_a]] = inv_fano
        ind_b[i_ab[~c_is_a]] = inv_fano
        if is_store:
            cnt_a = X_in.dot_left(ind_a)
            cnt_b = X_in.dot_left(ind_b)
        else:
            cnt_a = np.asarray(ind_a @ X_csr_ref).ravel().astype(np.float64)
            cnt_b = np.asarray(ind_b @ X_csr_ref).ravel().astype(np.float64)
        return cnt_a, cnt_b, float(ab_depth[c_is_a].sum()), float(ab_depth[~c_is_a].sum())

    def _cell_interval_fano_batched(
        lidx: np.ndarray,
        intervals: list,
        c_is_a: np.ndarray,
        w_A_full: np.ndarray,
        w_B_full: np.ndarray,
        bess_A: float,
        bess_B: float,
        is_a_full: np.ndarray,
        is_b_full: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute exact Stage-2 cell-level Fano overdispersion (phi_A, phi_B) for ALL intervals on a chrom
        in ONE chunked sparse product X_chunk @ M_int (zero per-interval CSC slicing, bounded RAM!)."""
        n_iv = len(intervals)
        rows_m, cols_m = [], []
        k_A_arr = np.empty(n_iv, dtype=np.float64)
        k_B_arr = np.empty(n_iv, dtype=np.float64)
        for iv_i, (l0, l1, kA, kB) in enumerate(intervals):
            rows_m.append(lidx[l0:l1].astype(np.int32))
            cols_m.append(np.full(l1 - l0, iv_i, dtype=np.int32))
            k_A_arr[iv_i] = kA
            k_B_arr[iv_i] = kB
        all_rows_m = np.concatenate(rows_m)
        all_cols_m = np.concatenate(cols_m)
        # Expand sum((y - k*w)^2) = sum(y^2) - 2*k*sum(y*w) + k^2*sum(w^2)
        sum_y2_A = np.zeros(n_iv, dtype=np.float64)
        sum_yw_A = np.zeros(n_iv, dtype=np.float64)
        sum_y2_B = np.zeros(n_iv, dtype=np.float64)
        sum_yw_B = np.zeros(n_iv, dtype=np.float64)
        sum_w2_A = float(np.sum(w_A_full * w_A_full))
        sum_w2_B = float(np.sum(w_B_full * w_B_full))

        if not is_store and X_csc_ab is not None:
            # Fast O(nnz_in_intervals) CSC column-slice path (50x-500x fewer nonzeros than streaming all chroms!)
            u_leaves, inv_u = np.unique(all_rows_m, return_inverse=True)
            M_sub = sp.csc_matrix(
                (np.full(all_rows_m.size, np.float32(inv_fano), dtype=np.float32), (inv_u.astype(np.int32), all_cols_m)),
                shape=(u_leaves.size, n_iv),
                dtype=np.float32,
            )
            Y_ab = (X_csc_ab[:, u_leaves] @ M_sub).tocsr()
            wA_ab = w_A_full[i_ab]
            wB_ab = w_B_full[i_ab]
            if np.any(c_is_a):
                Ya = Y_ab[c_is_a]
                Ya2 = Ya.astype(np.float64); Ya2.data = Ya2.data ** 2
                sum_y2_A = np.asarray(Ya2.sum(axis=0)).ravel()
                sum_yw_A = np.asarray(wA_ab[c_is_a] @ Ya).ravel()
            if np.any(~c_is_a):
                Yb = Y_ab[~c_is_a]
                Yb2 = Yb.astype(np.float64); Yb2.data = Yb2.data ** 2
                sum_y2_B = np.asarray(Yb2.sum(axis=0)).ravel()
                sum_yw_B = np.asarray(wB_ab[~c_is_a] @ Yb).ravel()
        else:
            M_int = sp.csc_matrix(
                (np.full(all_rows_m.size, np.float32(inv_fano), dtype=np.float32), (all_rows_m, all_cols_m)),
                shape=(n_leaves, n_iv),
                dtype=np.float32,
            )
            chunk_sz = 16384
            for r0, r1, Xc in X_in.iter_row_chunks(chunk_sz, dtype=np.float32):
                ma = is_a_full[r0:r1]
                mb = is_b_full[r0:r1]
                if not (np.any(ma) or np.any(mb)):
                    continue
                Y_c = Xc @ M_int
                if np.any(ma):
                    Ya = Y_c[ma]
                    Ya2 = Ya.astype(np.float64); Ya2.data = Ya2.data ** 2
                    sum_y2_A += np.asarray(Ya2.sum(axis=0)).ravel()
                    sum_yw_A += np.asarray(w_A_full[r0:r1][ma] @ Ya).ravel()
                if np.any(mb):
                    Yb = Y_c[mb]
                    Yb2 = Yb.astype(np.float64); Yb2.data = Yb2.data ** 2
                    sum_y2_B += np.asarray(Yb2.sum(axis=0)).ravel()
                    sum_yw_B += np.asarray(w_B_full[r0:r1][mb] @ Yb).ravel()

        rss_A = np.maximum(0.0, sum_y2_A - 2.0 * k_A_arr * sum_yw_A + (k_A_arr * k_A_arr) * sum_w2_A)
        rss_B = np.maximum(0.0, sum_y2_B - 2.0 * k_B_arr * sum_yw_B + (k_B_arr * k_B_arr) * sum_w2_B)
        phi_A = np.where(k_A_arr >= 1.0, bess_A * rss_A / np.maximum(k_A_arr, 1.0), 1.0)
        phi_B = np.where(k_B_arr >= 1.0, bess_B * rss_B / np.maximum(k_B_arr, 1.0), 1.0)
        return phi_A, phi_B

    def _run_one_contrast(contrast_spec):
        """Run identical Stage 1 + Stage 2 on observed contrast or one exchangeable permutation mirror."""
        if design == "paired_donor":
            c_is_a = contrast_spec
            rows_pa = np.flatnonzero(c_is_a)
            rows_pb = np.flatnonzero(~c_is_a)
            U_dA = sp.csr_matrix((np.full(rows_pa.size, np.float32(inv_fano), dtype=np.float32), (cell_d[rows_pa], i_ab[rows_pa])), shape=(n_donors_eff, n_cells))
            U_dB = sp.csr_matrix((np.full(rows_pb.size, np.float32(inv_fano), dtype=np.float32), (cell_d[rows_pb], i_ab[rows_pb])), shape=(n_donors_eff, n_cells))
            if is_store:
                X_dA_cur = sp.csc_matrix(np.vstack([X_in.dot_left(U_dA[d].toarray().ravel()) for d in range(n_donors_eff)]), dtype=np.float32)
                X_dB_cur = sp.csc_matrix(np.vstack([X_in.dot_left(U_dB[d].toarray().ravel()) for d in range(n_donors_eff)]), dtype=np.float32)
            else:
                X_dA_cur = (U_dA @ X_in).tocsc()
                X_dB_cur = (U_dB @ X_in).tocsc()
            n_dA_cur = np.asarray(X_dA_cur.sum(axis=1)).ravel().astype(np.float64)
            n_dB_cur = np.asarray(X_dB_cur.sum(axis=1)).ravel().astype(np.float64)
            cnt_A_leaf = np.asarray(X_dA_cur.sum(axis=0)).ravel().astype(np.float64)
            cnt_B_leaf = np.asarray(X_dB_cur.sum(axis=0)).ravel().astype(np.float64)
            tot_A = float(n_dA_cur.sum())
            tot_B = float(n_dB_cur.sum())
        elif design == "nested_donor":
            u_is_a = contrast_spec
            cnt_A_leaf = np.asarray(X_unit_csc[u_is_a].sum(axis=0)).ravel().astype(np.float64)
            cnt_B_leaf = np.asarray(X_unit_csc[~u_is_a].sum(axis=0)).ravel().astype(np.float64)
            tot_A = float(unit_depth[u_is_a].sum())
            tot_B = float(unit_depth[~u_is_a].sum())
            eA_s = max(float(unit_depth[u_is_a].sum()), 1e-12)
            eB_s = max(float(unit_depth[~u_is_a].sum()), 1e-12)
            w_A_u = unit_depth[u_is_a] / eA_s
            w_B_u = unit_depth[~u_is_a] / eB_s
            bess_A_u = 1.0 / max(1.0 - float(np.sum(w_A_u * w_A_u)), 1e-6)
            bess_B_u = 1.0 / max(1.0 - float(np.sum(w_B_u * w_B_u)), 1e-6)
        else:
            c_is_a = contrast_spec
            cnt_A_leaf, cnt_B_leaf, tot_A, tot_B = _cell_group_sums(c_is_a)
            # Hoist cell exposure weights ONCE per contrast (never recomputed inside interval loop!)
            is_a_full = np.zeros(n_cells, dtype=bool)
            is_b_full = np.zeros(n_cells, dtype=bool)
            is_a_full[i_ab[c_is_a]] = True
            is_b_full[i_ab[~c_is_a]] = True
            eA_s = max(tot_A, 1e-12)
            eB_s = max(tot_B, 1e-12)
            w_A_full = np.where(is_a_full, n_frag / eA_s, 0.0)
            w_B_full = np.where(is_b_full, n_frag / eB_s, 0.0)
            bess_A_c = 1.0 / max(1.0 - float(np.sum(w_A_full * w_A_full)), 1e-6)
            bess_B_c = 1.0 / max(1.0 - float(np.sum(w_B_full * w_B_full)), 1e-6)

        cnt_AB_leaf = cnt_A_leaf + cnt_B_leaf
        if design == "paired_donor":
            X_dAB_csr = (X_dA_cur + X_dB_cur).tocsr()
            hA_leaf, hB_leaf, delta_d_paired = _fit_conditional_gc_p0_paired(
                X_dA_cur, X_dAB_csr, n_dA_cur, n_dB_cur, bg_leaf_w, P_leaf, n_gcb
            )
            half_dd = np.clip(0.5 * delta_d_paired, -6.0, 6.0)
            eA_eff_d = n_dA_cur * np.exp(half_dd)
            eB_eff_d = n_dB_cur * np.exp(-half_dd)
            # Exact donor-stratified Stage-1 null expectation: sum_d (X_dA + X_dB) * p0_{d,j}
            ea_leaf = np.zeros(n_leaves, dtype=np.float64)
            w_dA_cap, w_dB_cap = None, None
            if cap_cache is not None and cap_cache[2].shape[0] > 0:
                nz_cap, cell_bin_cap, g_mat_cap, nz_pos_map = cap_cache
                n_b_cap = g_mat_cap.shape[1]
                w_dA_cap = np.zeros((n_donors_eff, n_b_cap), dtype=np.float64)
                w_dB_cap = np.zeros((n_donors_eff, n_b_cap), dtype=np.float64)
                for d_i in range(n_donors_eff):
                    dc = donor_cells[d_i]
                    cb_d = cell_bin_cap[dc]
                    ma_d = c_is_a[dc] & (cb_d >= 0)
                    mb_d = (~c_is_a[dc]) & (cb_d >= 0)
                    if np.any(ma_d):
                        w_dA_cap[d_i] = np.bincount(cb_d[ma_d], minlength=n_b_cap)
                    if np.any(mb_d):
                        w_dB_cap[d_i] = np.bincount(cb_d[mb_d], minlength=n_b_cap)
            for d_i in range(n_donors_eff):
                r0_d, r1_d = int(X_dAB_csr.indptr[d_i]), int(X_dAB_csr.indptr[d_i + 1])
                if r1_d <= r0_d:
                    continue
                cols_d = X_dAB_csr.indices[r0_d:r1_d]
                vals_d = X_dAB_csr.data[r0_d:r1_d].astype(np.float64)
                if w_dA_cap is not None:
                    loc_d = nz_pos_map[cols_d]
                    ok_l = loc_d >= 0
                    eAd_c = np.zeros(cols_d.size, dtype=np.float64)
                    eBd_c = np.zeros(cols_d.size, dtype=np.float64)
                    if np.any(ok_l):
                        eAd_c[ok_l] = (g_mat_cap[loc_d[ok_l]] @ w_dA_cap[d_i]) * hA_leaf[cols_d[ok_l]]
                        eBd_c[ok_l] = (g_mat_cap[loc_d[ok_l]] @ w_dB_cap[d_i]) * hB_leaf[cols_d[ok_l]]
                    p0_dj = np.clip(eAd_c / np.maximum(eAd_c + eBd_c, 1e-15), 1e-12, 1.0 - 1e-12)
                else:
                    eAd = float(eA_eff_d[d_i])
                    eBd = float(eB_eff_d[d_i])
                    num_d = eAd * hA_leaf[cols_d]
                    p0_dj = np.clip(num_d / np.maximum(num_d + eBd * hB_leaf[cols_d], 1e-12), 1e-12, 1.0 - 1e-12)
                ea_leaf[cols_d] += vals_d * p0_dj
            p0_leaf = np.where(cnt_AB_leaf > 0.0, np.clip(ea_leaf / np.maximum(cnt_AB_leaf, 1e-12), 1e-12, 1.0 - 1e-12), 0.5)
        else:
            p0_leaf, hA_leaf, hB_leaf = _fit_conditional_gc_p0(cnt_A_leaf, cnt_B_leaf, tot_A, tot_B, bg_leaf_w, P_leaf, n_gcb)
            if cap_cache is not None:
                nz_cap, cell_bin_cap, g_mat_cap, _ = cap_cache
                n_b_cap = g_mat_cap.shape[1]
                if g_mat_cap.shape[0] > 0:
                    c_is_a_eff = u_is_a[cell_d] if design == "nested_donor" else c_is_a
                    ba_m = c_is_a_eff & (cell_bin_cap >= 0)
                    bb_m = (~c_is_a_eff) & (cell_bin_cap >= 0)
                    wA_b = np.bincount(cell_bin_cap[ba_m], minlength=n_b_cap).astype(np.float64)
                    wB_b = np.bincount(cell_bin_cap[bb_m], minlength=n_b_cap).astype(np.float64)
                    eA_c = (g_mat_cap @ wA_b) * hA_leaf[nz_cap]
                    eB_c = (g_mat_cap @ wB_b) * hB_leaf[nz_cap]
                    p0_leaf = np.full(n_leaves, 0.5, dtype=np.float64)
                    p0_leaf[nz_cap] = np.clip(eA_c / np.maximum(eA_c + eB_c, 1e-15), 1e-12, 1.0 - 1e-12)

        records = []
        for cid, cname, lidx, st, en, pref_max_en, gb_rel, g_min, n_grid in chr_meta:
            cA = cnt_A_leaf[lidx]
            cAB = cnt_AB_leaf[lidx]
            if float(cAB.sum()) < 3.0:
                continue
            p0_c = p0_leaf[lidx]
            gA = np.bincount(gb_rel, weights=cA, minlength=n_grid)
            gAB = np.bincount(gb_rel, weights=cAB, minlength=n_grid)
            gEA = np.bincount(gb_rel, weights=p0_c * cAB, minlength=n_grid)
            gEAB = gAB

            pref_A = np.concatenate([[0.0], np.cumsum(gA)])
            pref_AB = np.concatenate([[0.0], np.cumsum(gAB)])
            pref_EA = np.concatenate([[0.0], np.cumsum(gEA)])
            pref_EAB = np.concatenate([[0.0], np.cumsum(gEAB)])

            # Uncapped max_width_bp scans up to full chromosome length
            max_w_bins_c = n_grid if max_width_bp is None else max(min_w_bins, int(max_width_bp) // base_step)
            s_b, e_b, t_ms, glr_z = _run_rw_scan_1d(
                pref_A, pref_AB, pref_EA, pref_EAB,
                step_bp=float(base_step), L_eff_bp=L_eff_bp,
                min_w_bins=min_w_bins, max_w_bins=max_w_bins_c,
                screen_thresh=-0.5, max_out=None,
            )
            if s_b.size == 0:
                continue

            # Pre-filter valid intervals on this chromosome
            valid_ivs = []
            for sb, eb, t_val, gz in zip(s_b, e_b, t_ms, glr_z):
                st_bp = int((int(sb) + g_min) * base_step)
                en_bp = int((int(eb) + g_min) * base_step)
                width_bp = max(base_step, en_bp - st_bp)
                l0 = int(np.searchsorted(pref_max_en, st_bp, side="right"))
                l1 = int(np.searchsorted(st, en_bp, side="left"))
                if l1 <= l0:
                    continue
                k_A = float(cA[l0:l1].sum())
                m_AB = float(cAB[l0:l1].sum())
                if m_AB < 3.0:
                    continue
                k_B = m_AB - k_A
                p0_I = float(np.clip(np.sum(p0_c[l0:l1] * cAB[l0:l1]) / max(m_AB, 1e-12), 1e-12, 1.0 - 1e-12))
                valid_ivs.append((st_bp, en_bp, width_bp, l0, l1, k_A, k_B, m_AB, p0_I, float(gz)))
            if not valid_ivs:
                continue

            if design == "cell":
                phi_A_all, phi_B_all = _cell_interval_fano_batched(
                    lidx, [(x[3], x[4], x[5], x[6]) for x in valid_ivs],
                    c_is_a, w_A_full, w_B_full, bess_A_c, bess_B_c, is_a_full, is_b_full,
                )
                for idx_v, (st_bp, en_bp, width_bp, l0, l1, k_A, k_B, m_AB, p0_I, gz) in enumerate(valid_ivs):
                    phi_eff = max(1.0, (1.0 - p0_I) * float(phi_A_all[idx_v]) + p0_I * float(phi_B_all[idx_v]))
                    z_sand = gz / np.sqrt(phi_eff)
                    pen = float(np.sqrt(2.0 * np.log(max(np.e, np.e * L_eff_bp / float(width_bp)))))
                    t_final = (z_sand - pen) if z_sand >= 0.0 else (z_sand + pen)
                    if (z_sand >= 0.0 and t_final <= 0.0) or (z_sand < 0.0 and t_final >= 0.0):
                        continue
                    rate_a = (k_A + 0.5) / max(m_AB * p0_I + 0.5, 1e-12)
                    rate_b = (k_B + 0.5) / max(m_AB * (1.0 - p0_I) + 0.5, 1e-12)
                    l2fc = float(np.log2(max(rate_a, 1e-12) / max(rate_b, 1e-12)))
                    records.append((cname, st_bp, en_bp, width_bp, l2fc, k_A, k_B, t_final, z_sand))
                continue

            if design == "paired_donor":
                X_cA = X_dA_cur[:, lidx]
                X_cB = X_dB_cur[:, lidx]
            else:
                X_cU = X_unit_csc[:, lidx]

            for st_bp, en_bp, width_bp, l0, l1, k_A, k_B, m_AB, p0_I, gz in valid_ivs:
                if design == "paired_donor":
                    X_iv_A = X_cA[:, l0:l1]
                    X_iv_B = X_cB[:, l0:l1]
                    yA_d = np.asarray(X_iv_A.sum(axis=1)).ravel().astype(np.float64)
                    yB_d = np.asarray(X_iv_B.sum(axis=1)).ravel().astype(np.float64)
                    eA_d, eB_d = eA_eff_d, eB_eff_d
                    m_d = yA_d + yB_d
                    X_iv_AB = X_iv_A + X_iv_B
                    if w_dA_cap is not None:
                        iv_leaves = lidx[l0:l1]
                        loc_iv = nz_pos_map[iv_leaves]
                        ok_iv = loc_iv >= 0
                        if np.any(ok_iv):
                            g_iv = g_mat_cap[loc_iv[ok_iv]]
                            hA_iv = hA_leaf[iv_leaves[ok_iv]]
                            hB_iv = hB_leaf[iv_leaves[ok_iv]]
                            # Exact donor-specific capped-Poisson expected counts summed over interval leaves!
                            eA_iv_d = (w_dA_cap @ (g_iv.T @ hA_iv))
                            eB_iv_d = (w_dB_cap @ (g_iv.T @ hB_iv))
                            p0_d = np.clip(eA_iv_d / np.maximum(eA_iv_d + eB_iv_d, 1e-15), 1e-12, 1.0 - 1e-12)
                        else:
                            p0_d = np.full(n_donors_eff, 0.5, dtype=np.float64)
                    else:
                        hA_sub = hA_leaf[lidx[l0:l1]]
                        hB_sub = hB_leaf[lidx[l0:l1]]
                        hA_d = np.where(m_d > 0.0, np.asarray(X_iv_AB @ hA_sub).ravel() / np.maximum(m_d, 1e-12), 1.0)
                        hB_d = np.where(m_d > 0.0, np.asarray(X_iv_AB @ hB_sub).ravel() / np.maximum(m_d, 1e-12), 1.0)
                        p0_d = np.clip((eA_d * hA_d) / np.maximum(eA_d * hA_d + eB_d * hB_d, 1e-12), 1e-12, 1.0 - 1e-12)
                    logit0 = np.log(p0_d / (1.0 - p0_d))
                    delta = 0.0
                    k_A_d_sum = float(np.sum(yA_d))
                    for _ in range(6):
                        p1_d = 1.0 / (1.0 + np.exp(-np.clip(logit0 + delta, -15.0, 15.0)))
                        g_dl = k_A_d_sum - float(np.sum(m_d * p1_d))
                        h_dl = float(np.sum(m_d * p1_d * (1.0 - p1_d))) + 1e-9
                        step_dl = np.clip(g_dl / h_dl, -3.0, 3.0)
                        delta += step_dl
                        if abs(step_dl) < 1e-6:
                            break
                    p1_d = np.clip(1.0 / (1.0 + np.exp(-np.clip(logit0 + delta, -15.0, 15.0))), 1e-12, 1.0 - 1e-12)
                    e_d = yA_d - m_d * p1_d
                    D_eff = float(e_d.size)
                    v_exp_1 = float(np.sum(m_d * p1_d * (1.0 - p1_d)))
                    phi_paired = max(1.0, (D_eff / max(D_eff - 1.0, 1.0)) * float(np.sum(e_d * e_d)) / max(v_exp_1, 1e-12))
                    p0_strat = float(np.clip(np.sum(m_d * p0_d) / max(m_AB, 1e-12), 1e-12, 1.0 - 1e-12))
                    gz_strat = float(_signed_binom_glr_vec(np.array([k_A_d_sum]), np.array([m_AB]), np.array([p0_strat]))[0])
                    z_sand = gz_strat / np.sqrt(phi_paired)
                else:
                    y_u = np.asarray(X_cU[:, l0:l1].sum(axis=1)).ravel().astype(np.float64)
                    r_A = y_u[u_is_a] - k_A * w_A_u
                    r_B = y_u[~u_is_a] - k_B * w_B_u
                    phi_A = (bess_A_u * float(np.sum(r_A * r_A)) / max(k_A, 1.0)) if k_A >= 1.0 else 1.0
                    phi_B = (bess_B_u * float(np.sum(r_B * r_B)) / max(k_B, 1.0)) if k_B >= 1.0 else 1.0
                    phi_eff = max(1.0, (1.0 - p0_I) * phi_A + p0_I * phi_B)
                    z_sand = gz / np.sqrt(phi_eff)

                pen = float(np.sqrt(2.0 * np.log(max(np.e, np.e * L_eff_bp / float(width_bp)))))
                t_final = (z_sand - pen) if z_sand >= 0.0 else (z_sand + pen)
                if (z_sand >= 0.0 and t_final <= 0.0) or (z_sand < 0.0 and t_final >= 0.0):
                    continue
                if design == "paired_donor":
                    # Common within-donor conditional log2 rate ratio with 0.5-count null-centered shrinkage
                    logit_s = float(np.log(p0_strat / (1.0 - p0_strat)))
                    delta_fc = float(delta)
                    for _ in range(10):
                        p1_fc = 1.0 / (1.0 + np.exp(-np.clip(logit0 + delta_fc, -15.0, 15.0)))
                        p_pr = 1.0 / (1.0 + np.exp(-np.clip(logit_s + delta_fc, -15.0, 15.0)))
                        g_fc = (k_A_d_sum + 0.5 * p0_strat) - float(np.sum(m_d * p1_fc)) - 0.5 * p_pr
                        h_fc = float(np.sum(m_d * p1_fc * (1.0 - p1_fc))) + 0.5 * p_pr * (1.0 - p_pr) + 1e-9
                        st_fc = float(np.clip(g_fc / h_fc, -3.0, 3.0))
                        delta_fc += st_fc
                        if abs(st_fc) < 1e-6:
                            break
                    l2fc = float(delta_fc / np.log(2.0))
                else:
                    rate_a = (k_A + 0.5) / max(m_AB * p0_I + 0.5, 1e-12)
                    rate_b = (k_B + 0.5) / max(m_AB * (1.0 - p0_I) + 0.5, 1e-12)
                    l2fc = float(np.log2(max(rate_a, 1e-12) / max(rate_b, 1e-12)))
                records.append((cname, st_bp, en_bp, width_bp, l2fc, k_A, k_B, t_final, z_sand))

        return records

    obs_spec = unit_is_a_obs if design == "nested_donor" else is_a_ab
    obs_recs = _run_one_contrast(obs_spec)
    if not obs_recs:
        return pd.DataFrame(columns=cols_out)

    rng = np.random.default_rng(seed + 4242)
    null_scores_all = []
    null_max_list = []
    actual_mirrors = 0

    if design == "paired_donor":
        mirror_specs = []
        for _ in range(eff_mirrors):
            perm = np.zeros(i_ab.size, dtype=bool)
            for dc, na_d in zip(donor_cells, donor_n_a):
                if na_d > 0:
                    perm[rng.choice(dc, size=na_d, replace=False)] = True
            mirror_specs.append(perm)
    elif design == "nested_donor":
        n_ua = int(unit_is_a_obs.sum())
        mirror_specs = []
        attempts = 0
        seen_perms = {tuple(unit_is_a_obs.tolist()), tuple((~unit_is_a_obs).tolist())}
        while len(mirror_specs) < eff_mirrors and attempts < eff_mirrors * 40:
            attempts += 1
            perm = np.zeros(n_donors_eff, dtype=bool)
            perm[rng.choice(n_donors_eff, size=n_ua, replace=False)] = True
            key_p = tuple(perm.tolist())
            if key_p not in seen_perms:
                seen_perms.add(key_p)
                mirror_specs.append(perm)
        if not mirror_specs:
            for _ in range(min(eff_mirrors, 4)):
                perm = np.zeros(n_donors_eff, dtype=bool)
                perm[rng.choice(n_donors_eff, size=n_ua, replace=False)] = True
                if not np.array_equal(perm, unit_is_a_obs):
                    mirror_specs.append(perm)
    else:
        n_ca = int(is_a_ab.sum())
        mirror_specs = []
        for _ in range(eff_mirrors):
            perm = np.zeros(i_ab.size, dtype=bool)
            perm[rng.choice(i_ab.size, size=n_ca, replace=False)] = True
            mirror_specs.append(perm)

    # All mirror contrasts are strictly read-only & independent; running them across threads parallelizes
    # GIL-releasing C++20 Rivera-Walther scans and SciPy sparse matvecs with bit-exact deterministic ordering.
    import os as _os_da
    from concurrent.futures import ThreadPoolExecutor as _TPE_da
    _omp_t = int(_os_da.environ.get("OMP_NUM_THREADS", "0") or 0)
    _n_w = min(len(mirror_specs), _omp_t if _omp_t > 0 else min(_os_da.cpu_count() or 1, 8))
    if _n_w > 1 and not is_store:
        with _TPE_da(max_workers=_n_w) as _ex:
            mirror_results = list(_ex.map(_run_one_contrast, mirror_specs))
    else:
        mirror_results = [_run_one_contrast(ms) for ms in mirror_specs]

    for m_recs in mirror_results:
        actual_mirrors += 1
        if m_recs:
            ms_abs = [abs(r[7]) for r in m_recs]
            null_scores_all.extend(ms_abs)
            null_max_list.append(max(ms_abs))
        else:
            null_max_list.append(0.0)

    df = pd.DataFrame(obs_recs, columns=cols_out[:9])
    obs_abs = np.abs(df["score"].values.astype(np.float64))
    null_abs = np.asarray(null_scores_all, dtype=np.float64)
    null_max_arr = np.asarray(null_max_list, dtype=np.float64)
    qvals = _pooled_permutation_qvalues(obs_abs, null_abs, n_mirrors=max(actual_mirrors, 1), null_max_scores=null_max_arr, alpha=alpha)
    df["qvalue"] = qvals
    df["significant"] = df["qvalue"] <= alpha
    df = df.sort_values(
        by=["significant", "qvalue", "score"],
        ascending=[False, True, False],
        key=lambda s: np.abs(s) if s.name == "score" else s,
    ).reset_index(drop=True)
    return df


def call_accessible_elements(
    dataset: ChromatinDataset,
    cell_mask: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    min_width_bp: Optional[int] = None,
    max_width_bp: Optional[int] = None,
) -> pd.DataFrame:
    """One-sample peak-free accessible-element caller (MACS3 successor).

    When raw fragment shards are present (`dataset.shard_dir is not None`), deduplicates exact
    `(start, end, cell_id)` PCR stacks, projects Tn5 cuts onto 64-bp sub-bins with an NFR-derived
    symmetric window (`~2 * nfr_upper_bp`), evaluates paired-end upper-bound dispersion-scaled
    Poisson upper tails (`f_pair = 1 + P(flen <= w_bp)`) against an unmasked `max(10 kb, 100 kb, global)`
    local background, and controls genome-wide FDR via Benjamini-Yekutieli. On tile-only matrices
    without fragment shards, falls back to the Rivera-Walther multiscale Binomial-GLR scan.
    """
    cols_out = ["chrom", "start", "end", "width_bp", "counts", "expected", "fold_enrichment", "score", "z_glr", "qvalue", "significant"]

    # High-resolution 64-bp sub-bin unmasked multi-scale local-background caller when raw fragment shards are available:
    # - Deduplicates identical (start, end, cell_id) PCR stacks;
    # - Uses unmasked max(10 kb, 100 kb, global) local background scaled by paired-end upper-bound dispersion
    #   f_pair = 1 + P(flen <= w_bp) derived strictly from dataset.physics.len_hist;
    # - Controls genome-wide FDR under arbitrary local correlation via independent-summit Benjamini-Yekutieli (2001).
    if dataset.shard_dir is not None and len(dataset.chroms) > 0:
        from scipy.special import gammainc as _gammainc_el
        from .fragments import read_chrom_shard

        n_cells_el = int(dataset.X_leaf.shape[0])
        cm_bool = None
        if cell_mask is not None:
            cm_bool = np.asarray(cell_mask, dtype=bool).ravel()
            if cm_bool.size != n_cells_el:
                raise ValueError(f"cell_mask length {cm_bool.size} != n_cells {n_cells_el}.")

        sub_bp = 64
        nfr_up = float(getattr(dataset.physics, 'nfr_upper_bp', 150.0) or 150.0)
        w_raw = max(3, int(round(2.0 * nfr_up / float(sub_bp))))
        w_bins = w_raw if (w_raw % 2 == 1) else (w_raw + 1)  # odd symmetric window ~ 2 * nfr_upper_bp
        w_bp = sub_bp * w_bins
        lh = np.asarray(dataset.physics.len_hist, dtype=np.float64)
        p_in_win = float(lh[: min(w_bp + 1, lh.size)].sum() / max(float(lh.sum()), 1.0)) if lh.size > 0 else 1.0
        f_pair = 1.0 + p_in_win
        n_chr_el = len(dataset.chroms)

        per_chr_el = []
        tot_cuts_el = 0
        tot_bins_el = 0
        for cid_e, cname_e in enumerate(dataset.chroms):
            clen_e = int(dataset.chrom_lengths[cname_e])
            nb_e = max(1, (clen_e + sub_bp - 1) // sub_bp)
            tot_bins_el += nb_e
            fr_mm = read_chrom_shard(dataset.shard_dir, cid_e, n_chr_el, memmap=True)
            if fr_mm.shape[0] == 0:
                continue
            fr_e = np.asarray(fr_mm[cm_bool[fr_mm[:, 2]]], dtype=np.int32) if cm_bool is not None else np.asarray(fr_mm, dtype=np.int32)
            if fr_e.shape[0] == 0:
                continue
            # Deduplicate exact 96-bit (start, end, cell_id) PCR stacks with zero bit-width aliasing
            triples_e = np.ascontiguousarray(fr_e[:, :3], dtype=np.int32)
            key_view_e = triples_e.view(np.dtype([("s", np.int32), ("e", np.int32), ("c", np.int32)])).ravel()
            _, uidx_e = np.unique(key_view_e, return_index=True)
            fr_e = fr_e[uidx_e]
            tot_cuts_el += 2 * int(fr_e.shape[0])
            tL_e = np.clip(fr_e[:, 0].astype(np.int64) // sub_bp, 0, nb_e - 1)
            tR_e = np.clip(fr_e[:, 1].astype(np.int64) // sub_bp, 0, nb_e - 1)
            c64_e = (np.bincount(tL_e, minlength=nb_e) + np.bincount(tR_e, minlength=nb_e)).astype(np.float64)
            per_chr_el.append((cname_e, clen_e, nb_e, np.concatenate([[0.0], np.cumsum(c64_e)])))

        if tot_cuts_el < 3:
            return pd.DataFrame(columns=cols_out)
        lam_glob_el = max(float(tot_cuts_el) / max(float(tot_bins_el), 1.0), 1e-6)
        n_ind_el = max(1.0, float(tot_bins_el))
        H_by_el = float(np.log(max(n_ind_el, 2.0)) + 0.5772156649)

        cands_el = []
        summit_p_el = []
        for cname_e, clen_e, nb_e, cs_e in per_chr_el:
            idx_ar = np.arange(nb_e)
            def _wm_el(w: int) -> np.ndarray:
                hw = w // 2
                lo = np.maximum(0, idx_ar - hw)
                hi = np.minimum(nb_e, idx_ar + (w - hw))
                return (cs_e[hi] - cs_e[lo]) / np.maximum(hi - lo, 1)
            sw_e = _wm_el(w_bins) * float(w_bins)
            mu_bg_e = np.maximum(np.maximum(_wm_el(156) * float(w_bins), _wm_el(1562) * float(w_bins)), lam_glob_el * float(w_bins))
            sel_e = np.flatnonzero((sw_e >= 3.0) & (sw_e > mu_bg_e + 2.5 * np.sqrt(np.maximum(f_pair * mu_bg_e, 0.5))))
            if sel_e.size == 0:
                continue
            pv_e = np.clip(_gammainc_el(sw_e[sel_e] / f_pair, mu_bg_e[sel_e] / f_pair), 1e-300, 1.0)
            br_e = np.flatnonzero(np.diff(sel_e) > 2) + 1
            st_g = np.concatenate([[0], br_e])
            en_g = np.concatenate([br_e, [sel_e.size]])
            for a_i, b_i in zip(st_g, en_g):
                p_sub = pv_e[a_i:b_i]
                p_min = float(np.min(p_sub))
                summit_p_el.append(p_min)
                cands_el.append((cname_e, clen_e, sel_e[a_i:b_i], p_sub, sw_e[sel_e[a_i:b_i]], mu_bg_e[sel_e[a_i:b_i]], cs_e))

        if not summit_p_el:
            return pd.DataFrame(columns=cols_out)
        sp_arr = np.asarray(summit_p_el, dtype=np.float64)
        ord_sp = np.argsort(sp_arr)
        ranks_sp = np.arange(1, sp_arr.size + 1, dtype=np.float64)
        q_s = np.minimum(1.0, np.minimum.accumulate((sp_arr[ord_sp] * n_ind_el * H_by_el / ranks_sp)[::-1])[::-1])
        q_all = np.empty_like(sp_arr)
        q_all[ord_sp] = q_s
        sig_mask_sp = q_all <= alpha
        p_cut_el = float(np.max(sp_arr[sig_mask_sp])) if np.any(sig_mask_sp) else 0.0

        min_w_bp_eff = int(min_width_bp) if min_width_bp is not None else 0
        max_w_bp_eff = int(max_width_bp) if max_width_bp is not None else 10**9
        recs_el = []
        for idx_c, (cname_e, clen_e, b_idx, b_pv, b_sw, b_mu, cs_e) in enumerate(cands_el):
            qv_c = float(q_all[idx_c])
            is_sig_c = bool(qv_c <= alpha)
            k_sub = b_idx[b_pv <= p_cut_el] if (is_sig_c and p_cut_el > 0.0) else b_idx
            if k_sub.size == 0:
                continue
            st_bp = max(0, int(k_sub[0] * sub_bp) - sub_bp)
            en_bp = min(clen_e, int((k_sub[-1] + 1) * sub_bp) + sub_bp)
            w_call = max(sub_bp, en_bp - st_bp)
            if w_call < min_w_bp_eff or w_call > max_w_bp_eff:
                continue
            b0_c = st_bp // sub_bp
            b1_c = min(cs_e.size - 1, (en_bp + sub_bp - 1) // sub_bp)
            cnt_c = float(cs_e[b1_c] - cs_e[b0_c])
            best_i = int(np.argmin(b_pv))
            mu_rate_per_bin = float(b_mu[best_i]) / float(w_bins)
            exp_c = max(mu_rate_per_bin * float(max(b1_c - b0_c, 1)), 1e-6)
            fe_c = float(b_sw[best_i]) / max(float(b_mu[best_i]), 1e-6)
            p_best = max(float(b_pv[best_i]), 1e-300)
            z_best = float(norm.isf(p_best)) if p_best > 1e-16 else float(np.sqrt(-2.0 * np.log(p_best)))
            recs_el.append((cname_e, st_bp, en_bp, w_call, cnt_c, exp_c, fe_c, z_best, z_best, qv_c, is_sig_c))

        if not recs_el:
            return pd.DataFrame(columns=cols_out)
        df_el = pd.DataFrame(recs_el, columns=cols_out)
        return df_el.sort_values(by=["significant", "qvalue", "score"], ascending=[False, True, False]).reset_index(drop=True)

    X_in = dataset.X_leaf
    n_cells, n_leaves = X_in.shape
    if cell_mask is not None:
        ind = np.asarray(cell_mask, dtype=bool).ravel().astype(np.float64)
        if ind.size != n_cells:
            raise ValueError(f"cell_mask length {ind.size} != n_cells {n_cells}.")
        leaf_cnt = X_in.dot_left(ind) if isinstance(X_in, CompactChromatinStore) else np.asarray(ind @ X_in).ravel().astype(np.float64)
    else:
        leaf_cnt = np.asarray(X_in.sum(axis=0)).ravel().astype(np.float64)

    inv_fano_el = 1.0 / max(float(getattr(dataset, "count_fano_scale", 1.0)), 1.0)
    if inv_fano_el < 1.0 - 1e-9:
        leaf_cnt = leaf_cnt * inv_fano_el
    if float(leaf_cnt.sum()) < 3.0:
        return pd.DataFrame(columns=cols_out)

    base_step = max(1, int(dataset.physics.leaf_bp))
    min_w_bp = int(min_width_bp) if min_width_bp is not None else max(base_step, int(dataset.physics.nfr_upper_bp))
    min_w_bins = max(1, min_w_bp // base_step)
    L_eff_bp = float(sum(int(dataset.chrom_lengths[c]) for c in dataset.chroms))

    # Unbiased iterative Poisson upper-tail trimmed background:
    # Mask ONLY bins exceeding mu + 4*sqrt(max(mu, 1)) (P < 3e-5 on uniform Poisson, so ZERO downward
    # bias on uniform nulls, while open chromatin peaks 5-100x above background are cleanly excluded!).
    tot_bins_all = max(L_eff_bp / float(base_step), float(n_leaves), 1.0)
    n_zero_bins = max(0.0, tot_bins_all - float(n_leaves))
    lam_global = float(leaf_cnt.sum()) / tot_bins_all
    for _ in range(4):
        hi_cut = lam_global + 4.0 * np.sqrt(max(lam_global, 1.0))
        bg_m = leaf_cnt <= hi_cut
        n_bg_tot = n_zero_bins + float(bg_m.sum())
        if n_bg_tot <= 0.0:
            break
        lam_new = float(leaf_cnt[bg_m].sum()) / n_bg_tot
        if abs(lam_new - lam_global) <= 1e-6 * max(lam_global, 1.0):
            lam_global = lam_new
            break
        lam_global = lam_new
    lam_global = max(lam_global, 1e-6)
    hi_cut_final = lam_global + 4.0 * np.sqrt(max(lam_global, 1.0))

    recs = []
    for cid, cname in enumerate(dataset.chroms):
        lidx = np.flatnonzero(dataset.leaf_chrom_idx == cid)
        if lidx.size == 0:
            continue
        st = dataset.leaf_start_bp[lidx].astype(np.int64)
        c_cnt = leaf_cnt[lidx]
        gb = (st // base_step).astype(np.int64)
        g_min = int(gb.min())
        gb_rel = (gb - g_min).astype(np.int32)
        n_grid = int(gb_rel.max()) + 1
        g_obs = np.bincount(gb_rel, weights=c_cnt, minlength=n_grid)
        # Local 10-kb background strictly over non-outlier bins (never diluting with closed-chromatin lam_global!)
        win_bg = min(n_grid, max(1, int(round(10_000.0 / base_step))))
        ker = np.ones(win_bg, dtype=np.float64)
        chr_bg_m = g_obs <= hi_cut_final
        bg_ind = chr_bg_m.astype(np.float64)
        bg_num = np.convolve(g_obs * bg_ind, ker, mode="same")
        bg_den = np.convolve(bg_ind, ker, mode="same")
        lam_chr = float(g_obs[chr_bg_m].mean()) if np.any(chr_bg_m) else lam_global
        lam_base = max(lam_global, lam_chr)
        g_loc = np.where(bg_den >= 1.0, bg_num / np.maximum(bg_den, 1.0), lam_base)
        g_exp = np.maximum(lam_base, g_loc)

        # Exact 1-sample Poisson GLR limit: Bin(k, k + C*mu; 1/(1+C)) -> Pois(k; mu) as C -> inf (C=1000)
        C_pois = 1000.0
        pref_A = np.concatenate([[0.0], np.cumsum(g_obs)])
        pref_exp = np.concatenate([[0.0], np.cumsum(g_exp)])
        pref_AB = pref_A + C_pois * pref_exp
        pref_EA = pref_AB / (1.0 + C_pois)
        pref_EAB = pref_AB

        # Pass 1: Minimal-Significant-Interval (NOT) width-ascending scan (uncapped when max_width_bp=None)
        max_w_bins_c = n_grid if max_width_bp is None else min(n_grid, max(min_w_bins, int(max_width_bp) // base_step))
        s_b1, e_b1, t_ms1, glr_z1 = _run_rw_scan_1d(
            pref_A, pref_AB, pref_EA, pref_EAB,
            step_bp=float(base_step), L_eff_bp=L_eff_bp,
            min_w_bins=min_w_bins, max_w_bins=max_w_bins_c,
            screen_thresh=0.0, max_out=None, minimal_first=True,
        )
        claimed = np.zeros(n_grid, dtype=bool)
        p1_ivs = []
        for sb, eb, tv, gz in zip(s_b1, e_b1, t_ms1, glr_z1):
            if gz <= 0.0 or tv <= 0.0:
                continue
            sbi, ebi = int(sb), int(eb)
            claimed[sbi:ebi] = True
            p1_ivs.append([sbi, ebi])

        # Exact Pythagorean Poisson-Binomial homogeneity merge of strictly adjacent Pass-1 intervals:
        # 2*GLR_Pois(I) + 2*GLR_Pois(J) = 2*GLR_Pois(I u J) + 2*GLR_Bin(k_I, k_I+k_J; mu_I/(mu_I+mu_J)).
        # Merge adjacent (e_I == s_J) when |z_split| <= Dumbgen-Spokoiny penalty (never bridges dead gaps!).
        p1_ivs.sort(key=lambda x: x[0])
        merged_p1 = []
        if p1_ivs:
            import math as _math
            _e_L = _math.e * L_eff_bp
            _log = _math.log
            _sqrt = _math.sqrt
            for sbi, ebi in p1_ivs:
                if merged_p1 and merged_p1[-1][1] == sbi:
                    ps, pe = merged_p1[-1]
                    k_i = float(pref_A[pe] - pref_A[ps])
                    mu_i = float(pref_exp[pe] - pref_exp[ps])
                    k_j = float(pref_A[ebi] - pref_A[sbi])
                    mu_j = float(pref_exp[ebi] - pref_exp[sbi])
                    m_ij = k_i + k_j
                    mu_ij = mu_i + mu_j
                    w_ij_bp = float((ebi - ps) * base_step)
                    pen2 = 2.0 * _log(max(_math.e, _e_L / w_ij_bp))
                    if m_ij > 0.0 and mu_ij > 1e-12:
                        p0 = min(max(mu_i / mu_ij, 1e-12), 1.0 - 1e-12)
                        ph = k_i / m_ij
                        glr = (k_i * _log(ph / p0) if k_i > 0.0 else 0.0) + (k_j * _log((1.0 - ph) / (1.0 - p0)) if k_j > 0.0 else 0.0)
                        two_glr = 2.0 * glr if glr > 0.0 else 0.0
                    else:
                        two_glr = 0.0
                    if two_glr <= pen2:
                        merged_p1[-1][1] = ebi
                        continue
                merged_p1.append([sbi, ebi])

            mp_arr = np.asarray(merged_p1, dtype=np.int64)
            sb_a = mp_arr[:, 0]
            eb_a = mp_arr[:, 1]
            obs_a = pref_A[eb_a] - pref_A[sb_a]
            exp_a = pref_exp[eb_a] - pref_exp[sb_a]
            m_a = obs_a + C_pois * exp_a
            gz_a = _signed_binom_glr_vec(obs_a, m_a, np.full_like(m_a, 1.0 / (1.0 + C_pois)))
            w_a = np.maximum(base_step, (eb_a - sb_a) * base_step)
            pen_a = np.sqrt(2.0 * np.log(np.maximum(np.e, np.e * L_eff_bp / w_a.astype(np.float64))))
            tv_a = gz_a - pen_a
            keep_m = (gz_a > 0.0) & (tv_a > 0.0)
            if np.any(keep_m):
                st_a = (sb_a[keep_m] + g_min) * base_step
                en_a = (eb_a[keep_m] + g_min) * base_step
                w_k = w_a[keep_m]
                obs_k = obs_a[keep_m]
                exp_k = exp_a[keep_m]
                fe_k = obs_k / np.maximum(exp_k, 1e-6)
                tv_k = tv_a[keep_m]
                gz_k = gz_a[keep_m]
                for idx_k in range(st_a.size):
                    recs.append((cname, int(st_a[idx_k]), int(en_a[idx_k]), int(w_k[idx_k]), float(obs_k[idx_k]), float(exp_k[idx_k]), float(fe_k[idx_k]), float(tv_k[idx_k]), float(gz_k[idx_k])))

        # Pass 2: Residual rescan with Pass-1 bins masked from both obs and exp (recovers broad domains without merging isolated enhancers)
        if np.any(claimed) and not np.all(claimed):
            g_obs_r = np.where(claimed, 0.0, g_obs)
            g_exp_r = np.where(claimed, 0.0, g_exp)
            pA_r = np.concatenate([[0.0], np.cumsum(g_obs_r)])
            pE_r = np.concatenate([[0.0], np.cumsum(g_exp_r)])
            pAB_r = pA_r + C_pois * pE_r
            pEA_r = pAB_r / (1.0 + C_pois)
            s_b2, e_b2, t_ms2, glr_z2 = _run_rw_scan_1d(
                pA_r, pAB_r, pEA_r, pAB_r,
                step_bp=float(base_step), L_eff_bp=L_eff_bp,
                min_w_bins=min_w_bins, max_w_bins=max_w_bins_c,
                screen_thresh=0.0, max_out=None, minimal_first=True,
            )
            for sb, eb, tv, gz in zip(s_b2, e_b2, t_ms2, glr_z2):
                if gz <= 0.0 or tv <= 0.0:
                    continue
                sbi, ebi = int(sb), int(eb)
                st_bp = int((sbi + g_min) * base_step)
                en_bp = int((ebi + g_min) * base_step)
                w_bp = max(base_step, en_bp - st_bp)
                obs_i = float(pA_r[ebi] - pA_r[sbi])
                exp_i = float(pE_r[ebi] - pE_r[sbi])
                fe = obs_i / max(exp_i, 1e-6)
                recs.append((cname, st_bp, en_bp, w_bp, obs_i, exp_i, fe, float(tv), float(gz)))

    if not recs:
        return pd.DataFrame(columns=cols_out)

    df = pd.DataFrame(recs, columns=cols_out[:9])
    # Exact one-sided p-value from Dumbgen-Spokoiny calibrated multiscale score
    pvals = norm.sf(df["score"].to_numpy(dtype=np.float64))
    ord_p = np.argsort(pvals)
    ranks = np.arange(1, pvals.size + 1, dtype=np.float64)
    q_s = np.minimum(1.0, np.minimum.accumulate((pvals[ord_p] * float(pvals.size) / ranks)[::-1])[::-1])
    qvals = np.empty_like(pvals)
    qvals[ord_p] = q_s
    df["qvalue"] = qvals
    df["significant"] = df["qvalue"] <= alpha
    return df.sort_values(by=["significant", "qvalue", "score"], ascending=[False, True, False]).reset_index(drop=True)
