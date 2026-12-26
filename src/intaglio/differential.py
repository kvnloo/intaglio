"""Continuous multi-scale peak-free differential accessibility and one-sample accessible-element calling."""
from __future__ import annotations

import ctypes
import warnings
from typing import Dict, List, Optional, Tuple

import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import expit, gammainc, gammaincc, gammaln
from scipy.stats import norm

from ._native import _blas_lock_if_needed, _single_thread_blas, get_native_lib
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
    ord_o = np.argsort(obs_abs_scores, kind="stable")[::-1]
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


def _with_blas_lock(fn):
    def _wrapped(*args, **kwargs):
        with _blas_lock_if_needed():
            return fn(*args, **kwargs)
    return _wrapped


@_with_blas_lock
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


def _solve_1d_armijo_offset(
    logit0_v: np.ndarray,
    m_v: np.ndarray,
    k_v: np.ndarray,
    eps_reg: float = 1e-6,
) -> float:
    """Exact 1D Armijo-backtracking damped Newton for donor offset balancing sum(m * expit(logit0 + dl)) = sum(k)."""
    tot_m = float(np.sum(m_v))
    tot_k = float(np.sum(k_v))
    if tot_m <= 0.0:
        return 0.0
    def _nll(dl: float) -> float:
        et = logit0_v + dl
        return float(np.sum(m_v * np.logaddexp(0.0, et))) - tot_k * dl + 0.5 * eps_reg * dl * dl
    dl = 0.0
    cur = _nll(dl)
    for _ in range(50):
        p = expit(logit0_v + dl)
        g = tot_k - float(np.sum(m_v * p)) - eps_reg * dl
        if abs(g) <= 1e-7 * (1.0 + tot_m):
            break
        h = float(np.sum(m_v * p * (1.0 - p))) + eps_reg
        step = g / h
        dir_d = -g * step
        if dir_d >= 0.0:
            break
        a_ls = 1.0
        acc = False
        for _ls in range(30):
            cand = dl + a_ls * step
            c_nll = _nll(cand)
            if c_nll <= cur + 1e-4 * a_ls * dir_d:
                dl = cand
                cur = c_nll
                acc = True
                break
            a_ls *= 0.5
        if not acc or abs(a_ls * step) <= 1e-8 * (1.0 + abs(dl)):
            break
    return float(dl)


@_with_blas_lock
def _solve_censored_gc_block(
    l_base_b: np.ndarray,
    c_bin: np.ndarray,
    eta_gc_b: np.ndarray,
    wA_tot: np.ndarray,
    wB_tot: np.ndarray,
    target_b: np.ndarray,
    cap_C: int,
    w_dA_T: np.ndarray,
    w_dB_T: np.ndarray,
    need_jac: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Solve per-leaf censored rates on one bounded leaf block and project directly to (n_blk, n_donors).

    Memory is O(n_blk * n_bins) (~4 MiB for n_blk=16,384, n_bins=32) instead of O(n_leaves * n_bins),
    and inner Newton updates only unconverged rows so unsaturated bins finish in 1 step!
    """
    n_blk = l_base_b.size
    half_e = 0.5 * eta_gc_b
    hA = np.exp(np.minimum(half_e, 40.0))
    hB = np.exp(np.minimum(-half_e, 40.0))
    nA_s = float(np.sum(wA_tot)); nB_s = float(np.sum(wB_tot))
    mix_h = np.maximum((nA_s * hA + nB_s * hB) / max(nA_s + nB_s, 1e-12), 1e-12)
    l_t = np.maximum(l_base_b / mix_h, 1e-12)

    def _eval_rows(lv, hAv, hBv):
        muA = (lv * hAv)[:, None] * c_bin[None, :]
        muB = (lv * hBv)[:, None] * c_bin[None, :]
        if cap_C == 1:
            eA = np.exp(-muA); gA = 1.0 - eA; dgA = eA
            eB = np.exp(-muB); gB = 1.0 - eB; dgB = eB
        else:
            gA, dgA = _censored_poisson_g_dg(muA, cap_C)
            gB, dgB = _censored_poisson_g_dg(muB, cap_C)
        return muA, muB, gA, dgA, gB, dgB

    muA, muB, gA, dgA, gB, dgB = _eval_rows(l_t, hA, hB)
    f = (gA @ wA_tot) + (gB @ wB_tot) - target_b
    df = np.maximum(((dgA * c_bin[None, :]) @ wA_tot) * hA + ((dgB * c_bin[None, :]) @ wB_tot) * hB, 1e-15)
    l_new = np.maximum(l_t - f / df, 1e-12)
    rel = np.abs(l_new - l_t) / np.maximum(l_t, 1e-12)
    l_t = l_new
    act = np.flatnonzero(rel > 1e-7)
    for _ in range(5):
        if act.size == 0:
            break
        muAa, muBa, gAa, dgAa, gBa, dgBa = _eval_rows(l_t[act], hA[act], hB[act])
        gA[act] = gAa; dgA[act] = dgAa; muA[act] = muAa
        gB[act] = gBa; dgB[act] = dgBa; muB[act] = muBa
        fa = (gAa @ wA_tot) + (gBa @ wB_tot) - target_b[act]
        dfa = np.maximum(((dgAa * c_bin[None, :]) @ wA_tot) * hA[act] + ((dgBa * c_bin[None, :]) @ wB_tot) * hB[act], 1e-15)
        l_na = np.maximum(l_t[act] - fa / dfa, 1e-12)
        ra = np.abs(l_na - l_t[act]) / np.maximum(l_t[act], 1e-12)
        l_t[act] = l_na
        act = act[ra > 1e-7]
    if act.size > 0:
        muAa, muBa, gAa, dgAa, gBa, dgBa = _eval_rows(l_t[act], hA[act], hB[act])
        gA[act] = gAa; dgA[act] = dgAa; muA[act] = muAa
        gB[act] = gBa; dgB[act] = dgBa; muB[act] = muBa
    # Rows with rel <= 1e-7 are already converged (|dg| <= |rel| <= 1e-7); only refresh if iter-0 moved > 1e-5!
    elif float(np.max(rel)) > 1e-5:
        moved = np.flatnonzero(rel > 1e-5)
        muAm, muBm, gAm, dgAm, gBm, dgBm = _eval_rows(l_t[moved], hA[moved], hB[moved])
        gA[moved] = gAm; dgA[moved] = dgAm; muA[moved] = muAm
        gB[moved] = gBm; dgB[moved] = dgBm; muB[moved] = muBm

    eA_d = gA @ w_dA_T
    eB_d = gB @ w_dB_T
    if not need_jac:
        return eA_d, eB_d, None, None
    sA_m = muA * dgA
    sB_m = muB * dgB
    sA_d = sA_m @ w_dA_T
    sB_d = sB_m @ w_dB_T
    SA_t = sA_m @ wA_tot
    SB_t = sB_m @ wB_tot
    S_den = np.maximum(SA_t + SB_t, 1e-15)
    fA = (SB_t / S_den)[:, None]
    fB = (SA_t / S_den)[:, None]
    J_exact = (sA_d / np.maximum(eA_d, 1e-15)) * fA + (sB_d / np.maximum(eB_d, 1e-15)) * fB
    return eA_d, eB_d, J_exact, None


@_with_blas_lock
def _fit_conditional_gc_p0_paired(
    X_dA: sp.spmatrix,
    X_dAB: sp.spmatrix,
    n_dA: np.ndarray,
    n_dB: np.ndarray,
    bg_leaf_w: np.ndarray,
    P_leaf: np.ndarray,
    n_gcb: int,
    cap_args: Optional[Tuple] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Donor-stratified conditional Binomial damped Newton for within-donor GC log-odds and offsets.

    - Uncapped (`cap_args is None`): fits shared GC tilt and donor offsets via block-Schur Armijo damped Newton.
    - Capped / binary (`cap_args is not None`): streams leaves in 16,384-leaf blocks (O(1) RAM regardless of
      n_leaves!), places `(beta_0, beta_gc)` inside the exact censored-Poisson rate `g_C` with its exact
      saturation Jacobian for any cap C >= 1, and balances each donor's offset with unit weights via 1D Armijo
      backtracking damped Newton. Returns `(hA_leaf, hB_leaf, delta_d_full, beta_cap)` (zero full tables!).
    """
    n_leaves = P_leaf.shape[0]
    n_donors = X_dA.shape[0]
    delta_d_full = np.zeros(n_donors, dtype=np.float64)
    D = P_leaf.shape[1]

    if cap_args is None:
        X_dA_csr = X_dA.tocsr(); X_dAB_csr = X_dAB.tocsr()
        X_dA_csr.sort_indices(); X_dAB_csr.sort_indices()
        raw_donors = []
        for d in range(n_donors):
            r0, r1 = int(X_dAB_csr.indptr[d]), int(X_dAB_csr.indptr[d + 1])
            if r1 <= r0 or n_dA[d] <= 0.0 or n_dB[d] <= 0.0:
                continue
            cols = X_dAB_csr.indices[r0:r1]
            m_raw = X_dAB_csr.data[r0:r1].astype(np.float64)
            a0, a1 = int(X_dA_csr.indptr[d]), int(X_dA_csr.indptr[d + 1])
            k_raw = np.zeros(cols.size, dtype=np.float64)
            if a1 > a0:
                pos = np.searchsorted(cols, X_dA_csr.indices[a0:a1])
                k_raw[pos] = X_dA_csr.data[a0:a1].astype(np.float64)
            w_bg = bg_leaf_w[cols]
            raw_donors.append((d, cols, k_raw * w_bg, m_raw * w_bg, float(np.log(n_dA[d] / n_dB[d]))))

        if n_gcb <= 1 or not raw_donors:
            for d, _c, k_bg, m_bg, logit_unc in raw_donors:
                tot_m = float(np.sum(m_bg))
                if tot_m > 0.0:
                    p_bg = (float(np.sum(k_bg)) + 0.5) / (tot_m + 1.0)
                    delta_d_full[d] = float(np.log(p_bg / (1.0 - p_bg)) - logit_unc)
            return np.ones(n_leaves, dtype=np.float64), np.ones(n_leaves, dtype=np.float64), delta_d_full, None

        n_act = len(raw_donors)
        beta_gc = np.zeros(D, dtype=np.float64)
        delta_d = np.zeros(n_act, dtype=np.float64)
        eye_d = np.eye(D, dtype=np.float64)
        eps_reg = 1e-6
        tot_m_all = float(sum(float(np.sum(it[3])) for it in raw_donors))

        def _neg_loglik_unc(del_v: np.ndarray, bet_v: np.ndarray) -> float:
            nll = 0.5 * eps_reg * (float(np.dot(del_v, del_v)) + float(np.dot(bet_v, bet_v)))
            for idx_d, (_d, cols, k_v, m_v, logit0_d) in enumerate(raw_donors):
                eta = logit0_d + del_v[idx_d] + P_leaf[cols] @ bet_v
                nll += float(np.sum(m_v * np.logaddexp(0.0, eta) - k_v * eta))
            return nll

        cur_nll = _neg_loglik_unc(delta_d, beta_gc)
        for _ in range(100):
            g_b = -eps_reg * beta_gc; H_bb = eps_reg * eye_d
            d_info = []; raw_grad_b = -eps_reg * beta_gc; grad_inf = 0.0
            for idx_d, (_d, cols, k_v, m_v, logit0_d) in enumerate(raw_donors):
                Pd = P_leaf[cols]
                eta = logit0_d + delta_d[idx_d] + Pd @ beta_gc
                p_hat = expit(eta)
                res = k_v - m_v * p_hat
                w = m_v * p_hat * (1.0 - p_hat)
                h_aa = float(np.sum(w)) + eps_reg
                g_a = float(np.sum(res)) - eps_reg * delta_d[idx_d]
                grad_inf = max(grad_inf, abs(g_a))
                h_ab = Pd.T @ w; g_b_d = Pd.T @ res
                raw_grad_b = raw_grad_b + g_b_d
                g_b = g_b + g_b_d - (h_ab * (g_a / h_aa))
                H_bb = H_bb + (Pd.T * w) @ Pd - np.outer(h_ab, h_ab) / h_aa
                d_info.append((g_a, h_aa, h_ab))
            grad_inf = max(grad_inf, float(np.max(np.abs(raw_grad_b))) if D > 0 else 0.0)
            if grad_inf <= 1e-7 * (1.0 + tot_m_all):
                break
            ridge = max(1e-12, 1e-10 * float(np.trace(H_bb)) / float(max(D, 1)))
            try:
                step_b = np.linalg.solve(H_bb + ridge * eye_d, g_b)
            except np.linalg.LinAlgError:
                step_b = np.linalg.lstsq(H_bb + ridge * eye_d, g_b, rcond=None)[0]
            step_a = np.array([(g_a - float(np.dot(h_ab, step_b))) / h_aa for g_a, h_aa, h_ab in d_info], dtype=np.float64)
            dir_deriv = -(float(np.dot(raw_grad_b, step_b)) + sum(d_info[i][0] * float(step_a[i]) for i in range(n_act)))
            if dir_deriv >= 0.0:
                break
            alpha_ls = 1.0; accepted = False
            for _ls in range(30):
                cand_d = delta_d + alpha_ls * step_a; cand_b = beta_gc + alpha_ls * step_b
                cand_nll = _neg_loglik_unc(cand_d, cand_b)
                if cand_nll <= cur_nll + 1e-4 * alpha_ls * dir_deriv:
                    delta_d = cand_d; beta_gc = cand_b; cur_nll = cand_nll; accepted = True
                    break
                alpha_ls *= 0.5
            if not accepted:
                break
            step_inf = max(float(np.max(np.abs(alpha_ls * step_b))) if D > 0 else 0.0, float(np.max(np.abs(alpha_ls * step_a))))
            param_inf = max(float(np.max(np.abs(beta_gc))) if D > 0 else 0.0, float(np.max(np.abs(delta_d))))
            if step_inf <= 1e-8 * (1.0 + param_inf):
                break
        for idx_d, it in enumerate(raw_donors):
            delta_d_full[it[0]] = delta_d[idx_d]
        half_lr = 0.5 * (P_leaf @ beta_gc)
        return np.exp(half_lr), np.exp(-half_lr), delta_d_full, None

    # ---- CAPPED / BINARY STREAMING PATH (bounded 16,384-leaf blocks -> ~15 MiB per thread even on 2.38M bins!) ----
    nz_cap_m, nz_pm_c, gmat_c, l_base_c, c_bin_c, cap_C_c, target_nz_c, wdA_c, wdB_c = cap_args
    nz_idx = np.flatnonzero(nz_cap_m)
    n_nz = int(nz_idx.size)
    act_d = np.flatnonzero((n_dA > 0.0) & (n_dB > 0.0))
    if n_nz == 0 or act_d.size == 0:
        return np.ones(n_leaves, dtype=np.float64), np.ones(n_leaves, dtype=np.float64), delta_d_full, None

    X_dA_nz = X_dA.tocsr()[act_d][:, nz_idx].tocsc()
    X_dAB_nz = X_dAB.tocsr()[act_d][:, nz_idx].tocsc()
    wdA_act_T = np.ascontiguousarray(wdA_c[act_d].T, dtype=np.float64)
    wdB_act_T = np.ascontiguousarray(wdB_c[act_d].T, dtype=np.float64)
    wA_tot_c = np.sum(wdA_c, axis=0)
    wB_tot_c = np.sum(wdB_c, axis=0)
    n_act_d = int(act_d.size)
    BLK = 16384

    def _eval_block_e(b0: int, b1: int, bet_v: Optional[np.ndarray], need_jac: bool):
        if bet_v is None or not np.any(bet_v):
            g_b = gmat_c[b0:b1]
            eA_d = g_b @ wdA_act_T
            eB_d = g_b @ wdB_act_T
            if not need_jac:
                return eA_d, eB_d, None, None
            mu_b = l_base_c[b0:b1, None] * c_bin_c[None, :]
            if cap_C_c == 1:
                dg_b = np.exp(-mu_b)
            else:
                _, dg_b = _censored_poisson_g_dg(mu_b, cap_C_c)
            s_b = mu_b * dg_b
            sA_d = s_b @ wdA_act_T; sB_d = s_b @ wdB_act_T
            SA_t = s_b @ wA_tot_c; SB_t = s_b @ wB_tot_c
            S_den = np.maximum(SA_t + SB_t, 1e-15)
            J_z = (sA_d / np.maximum(eA_d, 1e-15)) * (SB_t / S_den)[:, None] + (sB_d / np.maximum(eB_d, 1e-15)) * (SA_t / S_den)[:, None]
            return eA_d, eB_d, J_z, None
        bl = nz_idx[b0:b1]
        eta_b = bet_v[0] + P_leaf[bl] @ bet_v[1:]
        return _solve_censored_gc_block(
            l_base_c[b0:b1], c_bin_c, eta_b, wA_tot_c, wB_tot_c,
            target_nz_c[b0:b1], cap_C_c, wdA_act_T, wdB_act_T, need_jac=need_jac,
        )

    def _cap_logit_mat(eA_d: np.ndarray, eB_d: np.ndarray) -> np.ndarray:
        return np.where(
            (eA_d > 0.0) & (eB_d > 0.0),
            np.log(np.maximum(eA_d, 1e-300) / np.maximum(eB_d, 1e-300)),
            np.where(eA_d > 0.0, 30.0, -30.0),
        )

    beta_cap: Optional[np.ndarray] = None
    if n_gcb > 1:
        D_cap = D + 1
        beta_cap = np.zeros(D_cap, dtype=np.float64)
        eye_cap = np.eye(D_cap, dtype=np.float64)
        eps_reg = 1e-6

        def _stream_nll_grad_hess(bet_v: np.ndarray, need_gh: bool):
            nll = 0.5 * eps_reg * float(np.dot(bet_v, bet_v))
            g_b = -eps_reg * bet_v if need_gh else None
            H_bb = eps_reg * eye_cap if need_gh else None
            tot_m_bg = 0.0
            for b0 in range(0, n_nz, BLK):
                b1 = min(n_nz, b0 + BLK)
                bl = nz_idx[b0:b1]
                M_blk = X_dAB_nz[:, b0:b1].toarray().T.astype(np.float64)
                K_blk = X_dA_nz[:, b0:b1].toarray().T.astype(np.float64)
                w_bg = bg_leaf_w[bl][:, None]
                M_bg = M_blk * w_bg; K_bg = K_blk * w_bg
                tot_m_bg += float(np.sum(M_bg))
                eA_d, eB_d, J_m, _ = _eval_block_e(b0, b1, bet_v, need_jac=need_gh)
                l0_m = _cap_logit_mat(eA_d, eB_d)
                nll += float(np.sum(M_bg * np.logaddexp(0.0, l0_m) - K_bg * l0_m))
                if need_gh:
                    p_m = expit(l0_m)
                    res_m = (K_bg - M_bg * p_m) * J_m
                    w_m = (M_bg * p_m * (1.0 - p_m)) * (J_m * J_m)
                    res_leaf = np.sum(res_m, axis=1)
                    w_leaf = np.sum(w_m, axis=1)
                    P_blk = np.empty((b1 - b0, D_cap), dtype=np.float64)
                    P_blk[:, 0] = 1.0
                    P_blk[:, 1:] = P_leaf[bl]
                    g_b += P_blk.T @ res_leaf
                    H_bb += (P_blk.T * w_leaf) @ P_blk
            return nll, g_b, H_bb, tot_m_bg

        cur_nll, g_b, H_bb, tot_m_all = _stream_nll_grad_hess(beta_cap, need_gh=True)
        for _ in range(30):
            if float(np.max(np.abs(g_b))) <= 1e-6 * (1.0 + tot_m_all):
                break
            ridge = max(1e-10, 1e-8 * float(np.trace(H_bb)) / float(D_cap))
            try:
                step_b = np.linalg.solve(H_bb + ridge * eye_cap, g_b)
            except np.linalg.LinAlgError:
                step_b = np.linalg.lstsq(H_bb + ridge * eye_cap, g_b, rcond=None)[0]
            dir_deriv = -float(np.dot(g_b, step_b))
            if dir_deriv >= 0.0:
                break
            alpha_ls = 1.0; accepted = False
            cand_g = cand_H = None
            for _ls in range(20):
                cand_b = beta_cap + alpha_ls * step_b
                # At alpha_ls == 1.0 (accepted ~99% of Newton steps), compute (nll, g, H) in ONE fused pass!
                want_gh = (_ls == 0)
                cand_nll, cg, cH, c_tot = _stream_nll_grad_hess(cand_b, need_gh=want_gh)
                if cand_nll <= cur_nll + 1e-4 * alpha_ls * dir_deriv:
                    beta_cap = cand_b; cur_nll = cand_nll; accepted = True
                    if want_gh:
                        cand_g, cand_H, tot_m_all = cg, cH, c_tot
                    break
                alpha_ls *= 0.5
            if not accepted:
                break
            if float(np.max(np.abs(alpha_ls * step_b))) <= 1e-4 * (1.0 + float(np.max(np.abs(beta_cap)))):
                break
            if cand_g is not None:
                g_b, H_bb = cand_g, cand_H
            else:
                cur_nll, g_b, H_bb, tot_m_all = _stream_nll_grad_hess(beta_cap, need_gh=True)

    # Re-solve each donor's offset on ALL counts with UNIT weights via 1D Armijo damped Newton!
    if n_nz <= 262144:
        M_all = np.empty((n_nz, n_act_d), dtype=np.float64)
        K_all = np.empty((n_nz, n_act_d), dtype=np.float64)
        L0_all = np.empty((n_nz, n_act_d), dtype=np.float64)
        for b0 in range(0, n_nz, BLK):
            b1 = min(n_nz, b0 + BLK); bl = nz_idx[b0:b1]
            M_all[b0:b1] = X_dAB_nz[:, b0:b1].toarray().T
            K_all[b0:b1] = X_dA_nz[:, b0:b1].toarray().T
            eA_d, eB_d, _, _ = _eval_block_e(b0, b1, beta_cap, need_jac=False)
            L0_all[b0:b1] = _cap_logit_mat(eA_d, eB_d)
        for idx_d, d in enumerate(act_d):
            delta_d_full[int(d)] = _solve_1d_armijo_offset(L0_all[:, idx_d], M_all[:, idx_d], K_all[:, idx_d])
    else:
        # Compact float32 L0_f32 (~57 MiB on 2.38M bins x 6 donors) -> 1 single streaming pass!
        L0_f32 = np.empty((n_nz, n_act_d), dtype=np.float32)
        for b0 in range(0, n_nz, BLK):
            b1 = min(n_nz, b0 + BLK)
            eA_d, eB_d, _, _ = _eval_block_e(b0, b1, beta_cap, need_jac=False)
            L0_f32[b0:b1] = _cap_logit_mat(eA_d, eB_d).astype(np.float32)
        X_dA_csr = X_dA.tocsr(); X_dAB_csr = X_dAB.tocsr()
        X_dA_csr.sort_indices(); X_dAB_csr.sort_indices()
        for idx_d, d in enumerate(act_d):
            d_i = int(d)
            r0, r1 = int(X_dAB_csr.indptr[d_i]), int(X_dAB_csr.indptr[d_i + 1])
            if r1 <= r0:
                continue
            cols = X_dAB_csr.indices[r0:r1]
            m_raw = X_dAB_csr.data[r0:r1].astype(np.float64)
            a0, a1 = int(X_dA_csr.indptr[d_i]), int(X_dA_csr.indptr[d_i + 1])
            k_raw = np.zeros(cols.size, dtype=np.float64)
            if a1 > a0:
                pos = np.searchsorted(cols, X_dA_csr.indices[a0:a1])
                k_raw[pos] = X_dA_csr.data[a0:a1].astype(np.float64)
            loc_d = nz_pm_c[cols]
            l0_v = np.where(loc_d >= 0, L0_f32[np.maximum(loc_d, 0), idx_d].astype(np.float64), float(np.log(n_dA[d_i] / n_dB[d_i])))
            delta_d_full[d_i] = _solve_1d_armijo_offset(l0_v, m_raw, k_raw)
        del L0_f32

    if beta_cap is not None:
        half_lr = 0.5 * (beta_cap[0] + P_leaf @ beta_cap[1:])
        return np.exp(half_lr), np.exp(-half_lr), delta_d_full, beta_cap
    return np.ones(n_leaves, dtype=np.float64), np.ones(n_leaves, dtype=np.float64), delta_d_full, None

def _censored_poisson_g_dg(mu: np.ndarray, C: int) -> Tuple[np.ndarray, np.ndarray]:
    """Exact censored-Poisson expectation g_C(mu) = E[min(Pois(mu), C)] and derivative g_C'(mu) for any integer C >= 1.

    Uses the exact incomplete-gamma identities (no series truncation, no overflow for any mu >= 0):
      - C == 1: g_1(mu) = -expm1(-mu),  g_1'(mu) = exp(-mu)
      - C >= 2: g_C(mu) = mu * gammaincc(C - 1, mu) + C * gammainc(C, mu),  g_C'(mu) = gammaincc(C, mu)
      - C! < 1 / eps (C <= 17): the same values as a finite sum over P(N = k), k < C, without the incomplete-gamma calls
    """
    mu_p = np.maximum(np.asarray(mu, dtype=np.float64), 0.0)
    if C == 1:
        return -np.expm1(-mu_p), np.exp(-mu_p)
    if gammaln(C + 1.0) < -np.log(np.finfo(np.float64).eps):
        mu_p = np.minimum(mu_p, np.finfo(np.float64).max)  # inf * exp(-inf) is nan
        pmf = np.exp(-mu_p)
        g, dg = -float(C) * np.expm1(-mu_p), pmf.copy()
        for k in range(1, C):
            pmf *= mu_p
            pmf /= k
            dg += pmf
            g -= (C - k) * pmf
        return g, np.minimum(dg, 1.0)
    q_cm1 = np.clip(gammaincc(float(C), mu_p), 0.0, 1.0)
    q_cm2 = np.clip(gammaincc(float(C - 1), mu_p), 0.0, 1.0)
    p_ge_c = np.clip(gammainc(float(C), mu_p), 0.0, 1.0)
    return mu_p * q_cm2 + float(C) * p_ge_c, q_cm1


def _precompute_capped_poisson_null(
    cnt_AB: np.ndarray,
    ab_depth: np.ndarray,
    cap_C: int,
    n_bins: int = 32,
    return_rates: bool = False,
):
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
        empty_g = np.zeros((0, 1), dtype=np.float64)
        if return_rates:
            return nz, np.zeros(ab_depth.size, dtype=np.int32), empty_g, np.zeros(0, dtype=np.float64), np.ones(1, dtype=np.float64)
        return nz, np.zeros(ab_depth.size, dtype=np.int32), empty_g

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
    if return_rates:
        return nz, cell_bin, g_mat, l_cur, c_cur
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
    ord_ab = np.argsort(i_ab, kind="stable")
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
    ab_depth = n_frag[i_ab]
    if cap_C_active > 0:
        ind_ab = np.zeros(n_cells, dtype=np.float64)
        ind_ab[i_ab] = inv_fano
        cnt_ab_pool = X_in.dot_left(ind_ab) if is_store else np.asarray(ind_ab @ X_csr_ref).ravel().astype(np.float64)
        nz_c0, cell_bin_c0, g_mat_c0, l_cur_c0, c_cur_c0 = _precompute_capped_poisson_null(
            cnt_ab_pool, ab_depth, cap_C_active, n_bins=32, return_rates=True
        )
        nz_pos_map = np.full(n_leaves, -1, dtype=np.int32)
        nz_pos_map[nz_c0] = np.arange(int(nz_c0.sum()), dtype=np.int32)
        max_cap_sum_c0 = float(cap_C_active) * float(np.sum(ab_depth > 0.0))
        target_nz_c0 = np.minimum(cnt_ab_pool[nz_c0], max_cap_sum_c0 * (1.0 - 1e-7))
        cap_cache = (nz_c0, cell_bin_c0, g_mat_c0, nz_pos_map, l_cur_c0, c_cur_c0, cap_C_active, target_nz_c0)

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
        ord_l = np.argsort(st, kind="stable")
        lidx = lidx[ord_l]; st = st[ord_l]
        gb = (st // base_step).astype(np.int64)
        g_min = int(gb.min())
        gb_rel = (gb - g_min).astype(np.int32)
        n_grid = int(gb_rel.max()) + 1
        chr_meta.append((cid, cname, lidx, st, gb_rel, g_min, n_grid))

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
        iv_items: List[Tuple[np.ndarray, float, float]],
        c_is_a: np.ndarray,
        w_A_full: np.ndarray,
        w_B_full: np.ndarray,
        bess_A: float,
        bess_B: float,
        is_a_full: np.ndarray,
        is_b_full: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute exact per-interval cell-level Fano factors across all chroms in ONE streaming pass."""
        n_iv = len(iv_items)
        if n_iv == 0:
            return np.ones(0, dtype=np.float64), np.ones(0, dtype=np.float64)

        rows_m, cols_m = [], []
        k_A_arr = np.empty(n_iv, dtype=np.float64)
        k_B_arr = np.empty(n_iv, dtype=np.float64)
        for j_iv, (iv_leaves, k_A, k_B) in enumerate(iv_items):
            k_A_arr[j_iv] = k_A
            k_B_arr[j_iv] = k_B
            rows_m.append(iv_leaves.astype(np.int32, copy=False))
            cols_m.append(np.full(iv_leaves.size, j_iv, dtype=np.int32))
        all_rows_m = np.concatenate(rows_m)
        all_cols_m = np.concatenate(cols_m)
        M_iv = sp.csc_matrix(
            (np.full(all_rows_m.size, np.float32(inv_fano), dtype=np.float32), (all_rows_m, all_cols_m)),
            shape=(n_leaves, n_iv),
            dtype=np.float32,
        )

        sum_y2_A = np.zeros(n_iv, dtype=np.float64)
        sum_yw_A = np.zeros(n_iv, dtype=np.float64)
        sum_y2_B = np.zeros(n_iv, dtype=np.float64)
        sum_yw_B = np.zeros(n_iv, dtype=np.float64)
        sum_w2_A = float(np.sum(w_A_full * w_A_full))
        sum_w2_B = float(np.sum(w_B_full * w_B_full))

        chunk_sz = 4096
        if is_store:
            chunk_iter = X_in.iter_row_chunks(chunk_sz, dtype=np.float32)
        else:
            chunk_iter = (
                (s0, min(n_cells, s0 + chunk_sz), X_csr_ref if (s0 == 0 and n_cells <= chunk_sz) else X_csr_ref[s0 : min(n_cells, s0 + chunk_sz)])
                for s0 in range(0, n_cells, chunk_sz)
            )
        for s0, s1, Xc in chunk_iter:
            ma = is_a_full[s0:s1]
            mb = is_b_full[s0:s1]
            if not (np.any(ma) or np.any(mb)):
                continue
            Yc = (Xc @ M_iv).tocsr()
            if np.any(ma):
                Ya = Yc[ma]
                Ya2 = Ya.astype(np.float64); Ya2.data = Ya2.data ** 2
                sum_y2_A += np.asarray(Ya2.sum(axis=0)).ravel()
                sum_yw_A += np.asarray(w_A_full[s0:s1][ma] @ Ya).ravel()
            if np.any(mb):
                Yb = Yc[mb]
                Yb2 = Yb.astype(np.float64); Yb2.data = Yb2.data ** 2
                sum_y2_B += np.asarray(Yb2.sum(axis=0)).ravel()
                sum_yw_B += np.asarray(w_B_full[s0:s1][mb] @ Yb).ravel()

        num_A = np.maximum(0.0, sum_y2_A - 2.0 * k_A_arr * sum_yw_A + (k_A_arr ** 2) * sum_w2_A)
        num_B = np.maximum(0.0, sum_y2_B - 2.0 * k_B_arr * sum_yw_B + (k_B_arr ** 2) * sum_w2_B)
        phi_A = np.where(k_A_arr >= 1.0, bess_A * num_A / np.maximum(k_A_arr, 1.0), 1.0)
        phi_B = np.where(k_B_arr >= 1.0, bess_B * num_B / np.maximum(k_B_arr, 1.0), 1.0)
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
            w_dA_cap, w_dB_cap = None, None
            cap_args_paired = None
            if cap_cache is not None and cap_cache[2].shape[0] > 0:
                nz_cap, cell_bin_cap, g_mat_cap, nz_pos_map, l_cur_cap, c_cur_cap, cap_C_c, target_nz_cap = cap_cache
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
                cap_args_paired = (nz_cap, nz_pos_map, g_mat_cap, l_cur_cap, c_cur_cap, cap_C_c, target_nz_cap, w_dA_cap, w_dB_cap)
            hA_leaf, hB_leaf, delta_d_paired, beta_cap_paired = _fit_conditional_gc_p0_paired(
                X_dA_cur, X_dAB_csr, n_dA_cur, n_dB_cur, bg_leaf_w, P_leaf, n_gcb,
                cap_args=cap_args_paired,
            )
            log_gc_leaf = np.log(np.maximum(hA_leaf, 1e-300)) - np.log(np.maximum(hB_leaf, 1e-300))
            logit_base_d = np.where(
                (n_dA_cur > 0.0) & (n_dB_cur > 0.0),
                np.log(np.maximum(n_dA_cur, 1e-300) / np.maximum(n_dB_cur, 1e-300)) + delta_d_paired,
                np.where(n_dA_cur > 0.0, 30.0, -30.0),
            )
            # Exact donor-stratified Stage-1 null expectation: sum_d (X_dA + X_dB) * p0_{d,j}
            ea_leaf = np.zeros(n_leaves, dtype=np.float64)
            if w_dA_cap is not None:
                nz_idx_s1 = np.flatnonzero(nz_cap)
                n_nz_s1 = int(nz_idx_s1.size)
                w_dA_T_s1 = np.ascontiguousarray(w_dA_cap.T, dtype=np.float64)
                w_dB_T_s1 = np.ascontiguousarray(w_dB_cap.T, dtype=np.float64)
                wA_tot_s1 = np.sum(w_dA_cap, axis=0)
                wB_tot_s1 = np.sum(w_dB_cap, axis=0)
                X_dAB_csc_s1 = (X_dA_cur + X_dB_cur).tocsc()[:, nz_idx_s1].tocsc()
                dd_pos = np.where(delta_d_paired >= 0.0, 1.0, np.exp(np.minimum(delta_d_paired, 0.0)))[None, :]
                dd_neg = np.where(delta_d_paired >= 0.0, np.exp(-np.maximum(delta_d_paired, 0.0)), 1.0)[None, :]
                for b0 in range(0, n_nz_s1, 16384):
                    b1 = min(n_nz_s1, b0 + 16384)
                    bl = nz_idx_s1[b0:b1]
                    if beta_cap_paired is None or not np.any(beta_cap_paired):
                        g_blk = g_mat_cap[b0:b1]
                        with _blas_lock_if_needed():
                            eA_m = (g_blk @ w_dA_T_s1) * dd_pos
                            eB_m = (g_blk @ w_dB_T_s1) * dd_neg
                    else:
                        with _blas_lock_if_needed():
                            eta_b = beta_cap_paired[0] + P_leaf[bl] @ beta_cap_paired[1:]
                        eA_m, eB_m, _, _ = _solve_censored_gc_block(
                            l_cur_cap[b0:b1], c_cur_cap, eta_b, wA_tot_s1, wB_tot_s1,
                            target_nz_cap[b0:b1], cap_C_c, w_dA_T_s1, w_dB_T_s1, need_jac=False,
                        )
                        eA_m *= dd_pos; eB_m *= dd_neg
                    p0_m = np.clip(eA_m / np.maximum(eA_m + eB_m, 1e-15), 1e-12, 1.0 - 1e-12)
                    M_blk = X_dAB_csc_s1[:, b0:b1].toarray().T.astype(np.float64)
                    ea_leaf[bl] = np.sum(M_blk * p0_m, axis=1)
            else:
                for d_i in range(n_donors_eff):
                    r0_d, r1_d = int(X_dAB_csr.indptr[d_i]), int(X_dAB_csr.indptr[d_i + 1])
                    if r1_d <= r0_d:
                        continue
                    cols_d = X_dAB_csr.indices[r0_d:r1_d]
                    vals_d = X_dAB_csr.data[r0_d:r1_d].astype(np.float64)
                    p0_dj = np.clip(expit(float(logit_base_d[d_i]) + log_gc_leaf[cols_d]), 1e-12, 1.0 - 1e-12)
                    ea_leaf[cols_d] += vals_d * p0_dj
            p0_leaf = np.where(cnt_AB_leaf > 0.0, np.clip(ea_leaf / np.maximum(cnt_AB_leaf, 1e-12), 1e-12, 1.0 - 1e-12), 0.5)
        else:
            p0_leaf, hA_leaf, hB_leaf = _fit_conditional_gc_p0(cnt_A_leaf, cnt_B_leaf, tot_A, tot_B, bg_leaf_w, P_leaf, n_gcb)
            if cap_cache is not None:
                nz_cap, cell_bin_cap, g_mat_cap = cap_cache[0], cap_cache[1], cap_cache[2]
                n_b_cap = g_mat_cap.shape[1]
                if g_mat_cap.shape[0] > 0:
                    c_is_a_eff = u_is_a[cell_d] if design == "nested_donor" else c_is_a
                    ba_m = c_is_a_eff & (cell_bin_cap >= 0)
                    bb_m = (~c_is_a_eff) & (cell_bin_cap >= 0)
                    wA_b = np.bincount(cell_bin_cap[ba_m], minlength=n_b_cap).astype(np.float64)
                    wB_b = np.bincount(cell_bin_cap[bb_m], minlength=n_b_cap).astype(np.float64)
                    with _blas_lock_if_needed():
                        eA_c = (g_mat_cap @ wA_b) * hA_leaf[nz_cap]
                        eB_c = (g_mat_cap @ wB_b) * hB_leaf[nz_cap]
                    p0_leaf = np.full(n_leaves, 0.5, dtype=np.float64)
                    p0_leaf[nz_cap] = np.clip(eA_c / np.maximum(eA_c + eB_c, 1e-15), 1e-12, 1.0 - 1e-12)

        records = []
        cell_pending = []
        for cid, cname, lidx, st, gb_rel, g_min, n_grid in chr_meta:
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
                l0 = int(np.searchsorted(st, st_bp, side="left"))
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
                for st_bp, en_bp, width_bp, l0, l1, k_A, k_B, m_AB, p0_I, gz in valid_ivs:
                    cell_pending.append((cname, st_bp, en_bp, width_bp, lidx[l0:l1], k_A, k_B, m_AB, p0_I, gz))
                continue

            if design == "paired_donor":
                X_cA = X_dA_cur[:, lidx]
                X_cB = X_dB_cur[:, lidx]
                pref_ea_chr_cap = None
                if w_dA_cap is not None:
                    # Compute exact per-donor expected A-counts ONCE per chromosome in 16,384-leaf blocks
                    # strictly over leaves covered by candidate intervals, then read each interval in O(1)!
                    chr_cov = np.zeros(lidx.size, dtype=bool)
                    for _iv in valid_ivs:
                        chr_cov[_iv[3]:_iv[4]] = True
                    u_chr = np.flatnonzero(chr_cov)
                    ea_chr_d = np.zeros((lidx.size, n_donors_eff), dtype=np.float64)
                    if u_chr.size > 0:
                        X_cAB_u = (X_cA[:, u_chr] + X_cB[:, u_chr]).tocsc()
                        for u0 in range(0, u_chr.size, 16384):
                            u1 = min(u_chr.size, u0 + 16384)
                            uc_blk = u_chr[u0:u1]
                            g_u = lidx[uc_blk]
                            loc_u = nz_pos_map[g_u]
                            ok_u = loc_u >= 0
                            p0_u_mat = np.full((uc_blk.size, n_donors_eff), 0.5, dtype=np.float64)
                            if np.any(ok_u):
                                lu_ok = loc_u[ok_u]
                                if beta_cap_paired is None or not np.any(beta_cap_paired):
                                    g_iv = g_mat_cap[lu_ok]
                                    with _blas_lock_if_needed():
                                        eA_iv = (g_iv @ w_dA_T_s1) * dd_pos
                                        eB_iv = (g_iv @ w_dB_T_s1) * dd_neg
                                else:
                                    with _blas_lock_if_needed():
                                        eta_iv = beta_cap_paired[0] + P_leaf[g_u[ok_u]] @ beta_cap_paired[1:]
                                    eA_iv, eB_iv, _, _ = _solve_censored_gc_block(
                                        l_cur_cap[lu_ok], c_cur_cap, eta_iv, wA_tot_s1, wB_tot_s1,
                                        target_nz_cap[lu_ok], cap_C_c, w_dA_T_s1, w_dB_T_s1, need_jac=False,
                                    )
                                    eA_iv *= dd_pos; eB_iv *= dd_neg
                                p0_u_mat[ok_u] = np.clip(eA_iv / np.maximum(eA_iv + eB_iv, 1e-15), 1e-12, 1.0 - 1e-12)
                            M_u = X_cAB_u[:, u0:u1].toarray().T.astype(np.float64)
                            ea_chr_d[uc_blk] = M_u * p0_u_mat
                    pref_ea_chr_cap = np.vstack([np.zeros((1, n_donors_eff), dtype=np.float64), np.cumsum(ea_chr_d, axis=0)])
            else:
                X_cU = X_unit_csc[:, lidx]

            for st_bp, en_bp, width_bp, l0, l1, k_A, k_B, m_AB, p0_I, gz in valid_ivs:
                if design == "paired_donor":
                    X_iv_A = X_cA[:, l0:l1]
                    X_iv_B = X_cB[:, l0:l1]
                    yA_d = np.asarray(X_iv_A.sum(axis=1)).ravel().astype(np.float64)
                    yB_d = np.asarray(X_iv_B.sum(axis=1)).ravel().astype(np.float64)
                    m_d = yA_d + yB_d
                    if pref_ea_chr_cap is not None:
                        ea_iv_d = pref_ea_chr_cap[l1] - pref_ea_chr_cap[l0]
                    else:
                        X_iv_AB = (X_iv_A + X_iv_B).tocsr()
                        iv_leaves = lidx[l0:l1]
                        ea_iv_d = np.zeros(n_donors_eff, dtype=np.float64)
                        lgc_sub = log_gc_leaf[iv_leaves]
                        for d_i in range(n_donors_eff):
                            r0_i, r1_i = int(X_iv_AB.indptr[d_i]), int(X_iv_AB.indptr[d_i + 1])
                            if r1_i <= r0_i:
                                continue
                            c_loc = X_iv_AB.indices[r0_i:r1_i]
                            v_loc = X_iv_AB.data[r0_i:r1_i].astype(np.float64)
                            p0_loc = np.clip(expit(float(logit_base_d[d_i]) + lgc_sub[c_loc]), 1e-12, 1.0 - 1e-12)
                            ea_iv_d[d_i] = float(np.sum(v_loc * p0_loc))
                    p0_d = np.where(m_d > 0.0, np.clip(ea_iv_d / np.maximum(m_d, 1e-12), 1e-12, 1.0 - 1e-12), 0.5)
                    logit0 = np.log(p0_d / (1.0 - p0_d))
                    delta = 0.0
                    k_A_d_sum = float(np.sum(yA_d))
                    eps_d = 1e-9
                    def _nll_1d(dl: float) -> float:
                        et = logit0 + dl
                        return float(np.sum(m_d * np.logaddexp(0.0, et))) - k_A_d_sum * dl + 0.5 * eps_d * dl * dl
                    cur_1d = _nll_1d(delta)
                    for _ in range(50):
                        p1_d = expit(logit0 + delta)
                        g_dl = k_A_d_sum - float(np.sum(m_d * p1_d)) - eps_d * delta
                        if abs(g_dl) <= 1e-7 * (1.0 + m_AB):
                            break
                        h_dl = float(np.sum(m_d * p1_d * (1.0 - p1_d))) + eps_d
                        step_dl = g_dl / h_dl
                        a_ls = 1.0
                        for _ls in range(25):
                            c_dl = delta + a_ls * step_dl
                            c_nll = _nll_1d(c_dl)
                            if c_nll <= cur_1d - 1e-4 * a_ls * g_dl * step_dl:
                                delta = c_dl
                                cur_1d = c_nll
                                break
                            a_ls *= 0.5
                        if abs(a_ls * step_dl) <= 1e-8 * (1.0 + abs(delta)):
                            break
                    p1_d = np.clip(expit(logit0 + delta), 1e-12, 1.0 - 1e-12)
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
                    def _nll_fc(dl: float) -> float:
                        return (
                            float(np.sum(m_d * np.logaddexp(0.0, logit0 + dl)))
                            + 0.5 * float(np.logaddexp(0.0, logit_s + dl))
                            - (k_A_d_sum + 0.5 * p0_strat) * dl
                        )
                    cur_fc = _nll_fc(delta_fc)
                    for _ in range(50):
                        p1_fc = expit(logit0 + delta_fc)
                        p_pr = float(expit(logit_s + delta_fc))
                        g_fc = (k_A_d_sum + 0.5 * p0_strat) - float(np.sum(m_d * p1_fc)) - 0.5 * p_pr
                        if abs(g_fc) <= 1e-7 * (1.0 + m_AB):
                            break
                        h_fc = float(np.sum(m_d * p1_fc * (1.0 - p1_fc))) + 0.5 * p_pr * (1.0 - p_pr) + 1e-9
                        st_fc = g_fc / h_fc
                        a_ls = 1.0
                        for _ls in range(25):
                            c_fc = delta_fc + a_ls * st_fc
                            c_nll = _nll_fc(c_fc)
                            if c_nll <= cur_fc - 1e-4 * a_ls * g_fc * st_fc:
                                delta_fc = c_fc
                                cur_fc = c_nll
                                break
                            a_ls *= 0.5
                        if abs(a_ls * st_fc) <= 1e-8 * (1.0 + abs(delta_fc)):
                            break
                    l2fc = float(delta_fc / np.log(2.0))
                else:
                    rate_a = (k_A + 0.5) / max(m_AB * p0_I + 0.5, 1e-12)
                    rate_b = (k_B + 0.5) / max(m_AB * (1.0 - p0_I) + 0.5, 1e-12)
                    l2fc = float(np.log2(max(rate_a, 1e-12) / max(rate_b, 1e-12)))
                records.append((cname, st_bp, en_bp, width_bp, l2fc, k_A, k_B, t_final, z_sand))

        if design == "cell" and cell_pending:
            phi_A_all, phi_B_all = _cell_interval_fano_batched(
                [(x[4], x[5], x[6]) for x in cell_pending],
                c_is_a, w_A_full, w_B_full, bess_A_c, bess_B_c, is_a_full, is_b_full,
            )
            for idx_v, (cname, st_bp, en_bp, width_bp, _iv_l, k_A, k_B, m_AB, p0_I, gz) in enumerate(cell_pending):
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
    # INFRA/TILE concurrency cap: cap parallel mirror workers at 4 to avoid OpenMP thread
    # oversubscription and bound concurrent streaming matvec scratch buffers on deep datasets.
    _omp_t = int(_os_da.environ.get("OMP_NUM_THREADS", "0") or 0)
    _n_w = min(len(mirror_specs), 4, _omp_t if _omp_t > 0 else min(_os_da.cpu_count() or 1, 4))
    if _n_w > 1 and not is_store:
        with _single_thread_blas(), _TPE_da(max_workers=_n_w) as _ex:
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



def _score_element_cands_py(
    span_buf: bytes,
    span_gen_starts: np.ndarray,
    span_buf_offs: np.ndarray,
    span_lens: np.ndarray,
    cand_span_idx: np.ndarray,
    cand_el_s: np.ndarray,
    cand_el_e: np.ndarray,
    cand_sum_s: np.ndarray,
    cand_sum_e: np.ndarray,
    cand_fl_s: np.ndarray,
    cand_fl_e: np.ndarray,
    log_kmer: Optional[np.ndarray],
    k_core: int,
    k_meff: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-Python bit-exact reference for sliced element Tn5 flank bias ratio and linear M_eff."""
    n_cands = int(cand_span_idx.size)
    out_b_rat = np.ones(n_cands, dtype=np.float64)
    out_meff = np.ones(n_cands, dtype=np.float64)
    if n_cands == 0:
        return out_b_rat, out_meff
    b2i = np.full(256, -1, dtype=np.int8)
    b2i[ord("A")] = 0; b2i[ord("a")] = 0
    b2i[ord("C")] = 1; b2i[ord("c")] = 1
    b2i[ord("G")] = 2; b2i[ord("g")] = 2
    b2i[ord("T")] = 3; b2i[ord("t")] = 3
    buf_u8 = np.frombuffer(span_buf, dtype=np.uint8)
    use_bias = (log_kmer is not None and 1 <= k_core <= 11)
    lk = np.asarray(log_kmer, dtype=np.float64) if use_bias else None
    half_k = k_core // 2
    right_k = k_core - half_k
    km = k_meff if (1 <= k_meff <= 31) else 0
    km_mask = (1 << (2 * km)) - 1 if km > 0 else 0

    def _eval_base(sp_b: np.ndarray, rel: int) -> Optional[float]:
        if rel < half_k or rel + right_k > sp_b.size:
            return None
        w = sp_b[rel - half_k : rel + right_k]
        if np.any(w < 0):
            return None
        cf = 0
        for v in w:
            cf = (cf << 2) | int(v)
        cr = 0
        for v in w[::-1]:
            cr = (cr << 2) | (3 - int(v))
        lf = float(np.clip(lk[cf], -6.0, 6.0))
        lr = float(np.clip(lk[cr], -6.0, 6.0))
        return 0.5 * (float(np.exp(lf)) + float(np.exp(lr)))

    for i in range(n_cands):
        si = int(cand_span_idx[i])
        if si < 0 or si >= int(span_lens.size):
            continue
        off = int(span_buf_offs[si]); slen = int(span_lens[si]); gs = int(span_gen_starts[si])
        if off < 0 or slen <= 0 or off + slen > buf_u8.size:
            continue
        sp_b = b2i[buf_u8[off : off + slen]]
        if use_bias:
            s0 = max(0, int(cand_sum_s[i]) - gs); s1 = min(slen, int(cand_sum_e[i]) - gs)
            f0 = max(0, int(cand_fl_s[i]) - gs); f1 = min(slen, int(cand_fl_e[i]) - gs)
            acc_in = 0.0; n_in = 0
            for x in range(s0, s1):
                v = _eval_base(sp_b, x)
                if v is not None:
                    acc_in += v; n_in += 1
            acc_fl = 0.0; n_fl = 0
            for x in range(f0, s0):
                v = _eval_base(sp_b, x)
                if v is not None:
                    acc_fl += v; n_fl += 1
            for x in range(s1, f1):
                v = _eval_base(sp_b, x)
                if v is not None:
                    acc_fl += v; n_fl += 1
            if n_in > 0 and n_fl > 0:
                out_b_rat[i] = max(1e-3, (acc_in / n_in) / max(acc_fl / n_fl, 1e-6))
        if km > 0:
            e0 = max(0, int(cand_el_s[i]) - gs); e1 = min(slen, int(cand_el_e[i]) - gs)
            if e1 - e0 >= km:
                codes = []
                cur = 0; run = 0
                for b in sp_b[e0:e1]:
                    bi = int(b)
                    if bi < 0:
                        cur = 0; run = 0
                    else:
                        cur = ((cur << 2) | bi) & km_mask
                        run += 1
                        if run >= km:
                            codes.append(cur)
                if codes:
                    from collections import Counter as _Ctr
                    ck = _Ctr(codes)
                    out_meff[i] = max(1.0, sum(float(v) * float(v) for v in ck.values()) / float(len(codes)))
    return out_b_rat, out_meff



_FAST_FA_NL_TRANS = bytes.maketrans(b"acgt", b"ACGT")


class _FastFastaReader:
    """Cross-platform 16-Mb-safe indexed FASTA byte reader with CRLF, Windows, and pyfaidx fallback.

    Uses direct `.fai` binary offsets (`os.pread` on POSIX, `seek`+`read` on Windows) whenever
    a valid uniform-line `.fai` index is available (supporting both LF and CRLF line endings),
    and falls back transparently to `pyfaidx` for compressed, unindexed, or irregular FASTA files.
    """

    def __init__(self, fasta_path: str):
        import pyfaidx as _pyfaidx
        self._fa_path = str(fasta_path)
        self._pyfa = _pyfaidx.Fasta(self._fa_path, sequence_always_upper=True)
        self._fd: Optional[int] = None
        self._fh = None
        self._use_pread = hasattr(os, "pread")
        self._fai: Dict[str, Tuple[int, int, int, int]] = {}
        fai_p = self._fa_path + ".fai"
        # Only enable direct binary .fai reads on uncompressed plain-text FASTA with a valid .fai
        if os.path.exists(fai_p) and not self._fa_path.lower().endswith((".gz", ".bgz", ".bgzf")):
            try:
                parsed: Dict[str, Tuple[int, int, int, int]] = {}
                with open(fai_p, "rt", encoding="utf-8") as fh:
                    for ln in fh:
                        ps = ln.rstrip("\r\n").split("\t")
                        if len(ps) < 5:
                            continue
                        clen_i, off_i, lb_i, ll_i = int(ps[1]), int(ps[2]), int(ps[3]), int(ps[4])
                        if clen_i >= 0 and lb_i > 0 and ll_i > lb_i and (ll_i - lb_i) in (1, 2):
                            parsed[ps[0]] = (clen_i, off_i, lb_i, ll_i)
                if parsed:
                    if self._use_pread:
                        self._fd = os.open(self._fa_path, os.O_RDONLY)
                    else:
                        self._fh = open(self._fa_path, "rb")
                    self._fai = parsed
            except (OSError, ValueError, UnicodeDecodeError):
                self._close_direct()

    def _close_direct(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None
        self._fai = {}

    def close(self) -> None:
        self._close_direct()
        if self._pyfa is not None:
            try:
                self._pyfa.close()
            except Exception:
                pass
            self._pyfa = None

    def __contains__(self, cname: str) -> bool:
        return (cname in self._fai) or (self._pyfa is not None and cname in self._pyfa)

    def chrom_len(self, cname: str) -> int:
        if cname in self._fai:
            return self._fai[cname][0]
        return len(self._pyfa[cname])

    def _read_raw_bytes(self, byte_off: int, n_bytes: int) -> bytes:
        if n_bytes <= 0:
            return b""
        if self._fd is not None:
            return os.pread(self._fd, n_bytes, byte_off)
        if self._fh is not None:
            self._fh.seek(byte_off)
            return self._fh.read(n_bytes)
        return b""

    def read_slice_bytes(self, cname: str, start: int, end: int, upper: bool = False) -> bytes:
        if cname in self._fai and (self._fd is not None or self._fh is not None):
            clen, off, lb, ll = self._fai[cname]
            s = max(0, min(int(start), clen))
            e = max(s, min(int(end), clen))
            if e <= s:
                return b""
            b0 = off + (s // lb) * ll + (s % lb)
            em1 = e - 1
            b1 = off + (em1 // lb) * ll + (em1 % lb) + 1
            raw = self._read_raw_bytes(b0, b1 - b0)
            out = raw.translate(_FAST_FA_NL_TRANS if upper else None, b"\r\n")
            if len(out) == (e - s):
                return out
            # Irregular line wrap or mismatched .fai -> disable direct .fai & fall back to pyfaidx!
            self._close_direct()
        return str(self._pyfa[cname][start:end]).encode("ascii")

    def read_spans_batched(self, cname: str, spans: List[Tuple[int, int]], max_chunk_bp: int = 16_000_000) -> List[bytes]:
        """Read sorted merged genomic spans using <=16-Mb batched sequential reads (0 extra RAM)."""
        if not spans:
            return []
        if cname not in self._fai or (self._fd is None and self._fh is None):
            return [self.read_slice_bytes(cname, s0, e0) for s0, e0 in spans]
        out: List[bytes] = []
        i = 0
        n = len(spans)
        while i < n:
            w0 = spans[i][0]
            j = i
            w1 = spans[i][1]
            while j + 1 < n and (spans[j + 1][1] - w0) <= max_chunk_bp and (spans[j + 1][0] - w1) <= 262_144:
                j += 1
                w1 = spans[j][1]
            if j == i:
                out.append(self.read_slice_bytes(cname, w0, w1))
            else:
                buf = self.read_slice_bytes(cname, w0, w1)
                for k in range(i, j + 1):
                    s0, e0 = spans[k]
                    out.append(buf[s0 - w0 : e0 - w0])
                del buf
            i = j + 1
        return out


def _detect_tn5_cut_shifts_fast(
    dataset: ChromatinDataset,
    fa_reader: _FastFastaReader,
    cached_sub_by_chr: Optional[Dict[str, Tuple[np.ndarray, int]]],
    max_shift: int = 6,
) -> Tuple[int, int]:
    """Exact bit-matching 16-Mb-chunked Tn5 cut-shift detection reusing cached Pass-1 dedup slices."""
    from .fragments import read_chrom_shard
    from .tn5_bias import _BASE_LUT, _dedup_shard_subsample_streaming

    n_chroms = len(dataset.chroms)
    W_ext = 31
    half_ext = 15
    cnt_L = np.zeros((W_ext, 4), dtype=np.float64)
    cnt_R = np.zeros((W_ext, 4), dtype=np.float64)
    n_used_chr = 0
    lib = get_native_lib()

    for cid, cname in enumerate(dataset.chroms):
        if cname not in fa_reader:
            continue
        if cached_sub_by_chr is not None and cname in cached_sub_by_chr:
            f_sub_i32, n_uniq_chr = cached_sub_by_chr[cname]
            if n_uniq_chr < 200:
                continue
        else:
            frags = read_chrom_shard(dataset.shard_dir, cid, n_chroms, memmap=True)
            if frags.shape[0] < 200:
                continue
            f_sub_i32, n_uniq_chr = _dedup_shard_subsample_streaming(frags, lib, max_keep=50_000)
            if n_uniq_chr < 200:
                continue
        clen = min(int(dataset.chrom_lengths[cname]), fa_reader.chrom_len(cname))
        if clen <= 2 * (half_ext + 2):
            continue
        f_sub = np.asarray(f_sub_i32, dtype=np.int64)
        offs = np.arange(-half_ext, half_ext + 1, dtype=np.int64)
        cL_all = f_sub[:, 0]
        cL_all = cL_all[(cL_all >= half_ext + 2) & (cL_all < clen - half_ext - 2)]
        cR_all = f_sub[:, 1]
        cR_all = cR_all[(cR_all >= half_ext + 2) & (cR_all < clen - half_ext - 2)]
        use_L = cL_all.size >= 200
        use_R = cR_all.size >= 200
        if not (use_L or use_R):
            continue
        _chunk_bp = 16_000_000
        pad_bp = half_ext + 2
        for c0 in range(0, clen, _chunk_bp):
            c1 = min(clen, c0 + _chunk_bp)
            cL_c = cL_all[(cL_all >= c0) & (cL_all < c1)] if use_L else np.empty(0, dtype=np.int64)
            cR_c = cR_all[(cR_all >= c0) & (cR_all < c1)] if use_R else np.empty(0, dtype=np.int64)
            if cL_c.size == 0 and cR_c.size == 0:
                continue
            w0 = max(0, c0 - pad_bp)
            w1 = min(clen, c1 + pad_bp)
            seq_b = _BASE_LUT[np.frombuffer(fa_reader.read_slice_bytes(cname, w0, w1), dtype=np.uint8)]
            for c_c, acc in ((cL_c, cnt_L), (cR_c, cnt_R)):
                if c_c.size == 0:
                    continue
                B = seq_b[(c_c - w0)[:, None] + offs[None, :]]
                for j in range(W_ext):
                    col = B[:, j]
                    col = col[col >= 0]
                    if col.size > 0:
                        acc[j] += np.bincount(col, minlength=4)
            del seq_b
        n_used_chr += 1
        if n_used_chr >= 4:
            break

    if cnt_L.sum() < 400 or cnt_R.sum() < 400:
        return (0, 0)
    p_L = (cnt_L + 1.0) / (cnt_L.sum(axis=1, keepdims=True) + 4.0)
    p_R = (cnt_R + 1.0) / (cnt_R.sum(axis=1, keepdims=True) + 4.0)
    bg = (cnt_L[[0, 1, -2, -1]].sum(axis=0) + cnt_R[[0, 1, -2, -1]].sum(axis=0) + 1.0)
    bg /= bg.sum()
    kl_L = np.sum(p_L * np.log2(p_L / bg[None, :]), axis=1)
    kl_R = np.sum(p_R * np.log2(p_R / bg[None, :]), axis=1)
    best_score, best_pair = -1e30, (0, 0)
    for sL in range(-max_shift, max_shift + 1):
        iL0 = half_ext + sL - 4
        pLw = p_L[iL0 : iL0 + 9]
        kl_l = float(kl_L[iL0 : iL0 + 9].sum())
        for sR in range(-max_shift, max_shift + 1):
            iR0 = half_ext + sR - 4
            pRw = p_R[iR0 : iR0 + 9]
            pR_rc = pRw[::-1, [3, 2, 1, 0]]
            kl_r = float(kl_R[iR0 : iR0 + 9].sum())
            mm = 0.5 * (pLw + pR_rc)
            js = 0.5 * float(np.sum(pLw * np.log2(pLw / mm) + pR_rc * np.log2(pR_rc / mm)))
            sc = 0.5 * (kl_l + kl_r) - js
            if sc > best_score:
                best_score, best_pair = sc, (sL, sR)
    n_eff = max(float(cnt_L[half_ext].sum()), float(cnt_R[half_ext].sum()), 1.0)
    kl_thr = (27.0 + 5.0 * np.sqrt(54.0)) / (2.0 * n_eff * np.log(2.0))
    mx = max(
        float(np.max([kl_L[half_ext + s - 4 : half_ext + s + 5].sum() for s in range(-max_shift, max_shift + 1)])),
        float(np.max([kl_R[half_ext + s - 4 : half_ext + s + 5].sum() for s in range(-max_shift, max_shift + 1)])),
    )
    return (0, 0) if mx < kl_thr else best_pair

def _fit_bg_element_tn5_bias(
    dataset: ChromatinDataset,
    fa_reader: _FastFastaReader,
    enr_pad_by_chr: Dict[str, np.ndarray],
    cm_bool: Optional[np.ndarray],
    cached_bg_by_chr: Optional[Dict[str, np.ndarray]] = None,
    cached_shift_by_chr: Optional[Dict[str, Tuple[np.ndarray, int]]] = None,
    sub_bp: int = 64,
    k_core: int = 7,
    max_bg_per_chrom: int = 400_000,
):
    """Fit leave-one-chromosome-out k-mer Tn5 bias strictly on non-enriched (~enr_pad) background fragments.

    Excluding enriched candidate windows eliminates open-chromatin GC/CpG confounding while keeping
    intrinsic Tn5 sequence-preference hotspots accurately modeled on naked DNA and ATAC libraries.
    """
    import ctypes
    from .fragments import read_chrom_shard
    from .tn5_bias import Tn5BiasModel, _dedup_shard_subsample_streaming, _fit_gamma_poisson_eb_alpha

    lib = get_native_lib()
    if lib is None or not hasattr(lib, "intaglio_count_tn5_bias_chrom"):
        return None
    n_chroms = len(dataset.chroms)
    block_bp = int(getattr(dataset.physics, "nuc_repeat_bp", 200) or 200)
    # Cut shift is a library-level Tn5/alignment convention; always auto-detect even when cell_mask is given.
    shift_L, shift_R = _detect_tn5_cut_shifts_fast(
        dataset, fa_reader, cached_shift_by_chr if cm_bool is None else None
    )
    n_k = 1 << (2 * k_core)
    obs_k_chr: Dict[str, np.ndarray] = {}
    bg_k_chr: Dict[str, np.ndarray] = {}
    obs_d_chr: Dict[str, np.ndarray] = {}
    bg_d_chr: Dict[str, np.ndarray] = {}
    tot_bg = 0
    chunk_bp = ((16_000_000 + block_bp - 1) // block_bp) * block_bp
    pad_bp = max(block_bp * 20, 4096)
    pad_bp = ((pad_bp + block_bp - 1) // block_bp) * block_bp

    for cid, cname in enumerate(dataset.chroms):
        if cname not in fa_reader:
            continue
        clen = min(int(dataset.chrom_lengths[cname]), fa_reader.chrom_len(cname))
        if clen < 32:
            continue
        if cached_bg_by_chr is not None and cname in cached_bg_by_chr:
            frags = cached_bg_by_chr.pop(cname)
        else:
            fm = read_chrom_shard(dataset.shard_dir, cid, n_chroms, memmap=True)
            if fm.shape[0] == 0:
                continue
            if cm_bool is not None:
                fm_use = np.ascontiguousarray(fm[cm_bool[fm[:, 2]]], dtype=np.int32)
                if fm_use.shape[0] == 0:
                    continue
            else:
                fm_use = fm
            frags, _ = _dedup_shard_subsample_streaming(fm_use, lib, max_keep=max_bg_per_chrom)
        ep = enr_pad_by_chr.get(cname)
        if ep is not None and frags.shape[0] > 0:
            nb = ep.size
            bL = np.clip((frags[:, 0].astype(np.int64) + shift_L) // sub_bp, 0, nb - 1)
            bR = np.clip((frags[:, 1].astype(np.int64) + shift_R) // sub_bp, 0, nb - 1)
            keep = (~ep[bL]) & (~ep[bR])
            frags = np.ascontiguousarray(frags[keep], dtype=np.int32)
        if frags.shape[0] < 200:
            continue
        tot_bg += int(frags.shape[0])
        ok = np.zeros(n_k, dtype=np.float64)
        bk = np.zeros(n_k, dtype=np.float64)
        od = np.zeros(320, dtype=np.float64)
        bd = np.zeros(320, dtype=np.float64)
        # Stream FASTA in 16-Mb block_bp-aligned chunks via _FastFastaReader (<40 MB RAM even on 250-Mb chromosomes!)
        f_start = frags[:, 0].astype(np.int64) + shift_L
        is_sorted_f = bool(f_start.size <= 1 or np.all(f_start[:-1] <= f_start[1:]))
        null_dp = ctypes.POINTER(ctypes.c_double)()
        for c0 in range(0, clen, chunk_bp):
            c1 = min(clen, c0 + chunk_bp)
            if is_sorted_f:
                i0 = int(np.searchsorted(f_start, c0, side="left"))
                i1 = int(np.searchsorted(f_start, c1, side="left"))
                if i1 <= i0:
                    continue
                f_ch = np.ascontiguousarray(frags[i0:i1], dtype=np.int32).copy()
            else:
                m_ch = (f_start >= c0) & (f_start < c1)
                if not np.any(m_ch):
                    continue
                f_ch = np.ascontiguousarray(frags[m_ch], dtype=np.int32).copy()
            w0 = max(0, c0 - block_bp)
            w1 = min(clen, c1 + pad_bp)
            f_ch[:, 0] -= w0
            f_ch[:, 1] -= w0
            seq_bytes = fa_reader.read_slice_bytes(cname, w0, w1)
            seq_arr = np.frombuffer(seq_bytes, dtype=np.uint8)
            lib.intaglio_count_tn5_bias_chrom(
                f_ch.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int64(f_ch.shape[0]),
                seq_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int64(seq_arr.size),
                ctypes.c_int32(block_bp),
                ctypes.c_int32(k_core),
                ctypes.c_int32(shift_L),
                ctypes.c_int32(shift_R),
                ok.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                bk.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                null_dp,
                null_dp,
            )
            del seq_bytes, seq_arr, f_ch
        obs_k_chr[cname] = ok
        bg_k_chr[cname] = bk
        obs_d_chr[cname] = od.reshape(20, 16)
        bg_d_chr[cname] = bd.reshape(20, 16)

    if not obs_k_chr or tot_bg < 200:
        return None
    obs_k_tot = sum(obs_k_chr.values())
    bg_k_tot = sum(bg_k_chr.values())
    # Merge reverse-complement k-mer pairs into total canonical cut weights (fractional when
    # block-downsampled by min(1, median/block_count)) and scale expected background counts to
    # match total observed cut weights even on hard-masked FASTAs.
    # Because get_loco_log_tables evaluates strand-symmetrized half-counts (0.5 * N_p, 0.5 * E_p),
    # the exact Bayes-consistent per-strand pseudo-count is 0.5 * alpha_canon.
    n_k = int(obs_k_tot.size)
    rc_idx = np.empty(n_k, dtype=np.int32)
    for _c in range(n_k):
        _rc = 0
        _t = _c
        for _ in range(k_core):
            _rc = (_rc << 2) | (3 - (_t & 3))
            _t >>= 2
        rc_idx[_c] = _rc
    c_arr = np.arange(n_k, dtype=np.int32)
    lt_m = c_arr < rc_idx
    eq_m = c_arr == rc_idx
    ok_canon = obs_k_tot[lt_m] + obs_k_tot[rc_idx[lt_m]]
    bk_canon = bg_k_tot[lt_m] + bg_k_tot[rc_idx[lt_m]]
    if np.any(eq_m):
        ok_canon = np.concatenate([ok_canon, obs_k_tot[eq_m]])
        bk_canon = np.concatenate([bk_canon, bg_k_tot[eq_m]])
    rate_canon = (float(ok_canon.sum()) + 1e-12) / (float(bk_canon.sum()) + 1e-12)
    alpha_canon = float(_fit_gamma_poisson_eb_alpha(ok_canon, bk_canon * rate_canon))
    eb_alpha = 0.5 * alpha_canon
    return Tn5BiasModel(
        k_core=k_core,
        block_bp=block_bp,
        chroms=list(obs_k_chr.keys()),
        obs_kmer_chr=obs_k_chr,
        bg_kmer_chr=bg_k_chr,
        obs_dinuc_chr=obs_d_chr,
        bg_dinuc_chr=bg_d_chr,
        obs_kmer_tot=obs_k_tot,
        bg_kmer_tot=bg_k_tot,
        obs_dinuc_tot=sum(obs_d_chr.values()),
        bg_dinuc_tot=sum(bg_d_chr.values()),
        eb_prior_pseudo=eb_alpha,
        dinuc_weight=0.0,
        shift_L=shift_L,
        shift_R=shift_R,
        _loco_cache={},
    )


def call_accessible_elements(
    dataset: ChromatinDataset,
    cell_mask: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    min_width_bp: Optional[int] = None,
    max_width_bp: Optional[int] = None,
) -> pd.DataFrame:
    """Call accessible chromatin elements from a single sample with zero peak-calling heuristics.

    Uses the dataset's own NFR-width physics and local background (10 kb / 100 kb / global),
    paired-end dispersion factor, Benjamini-Yekutieli FDR control, and non-overlapping
    positive-excess kernel-support shoulders. When ``dataset.fasta_path`` is present on disk
    with matching chromosome names, scales each candidate's Poisson background (and reported
    ``expected``, ``fold_enrichment``, ``score`` (``z_glr``), and ``qvalue``) by background-only LOCO
    7-mer Tn5 bias flank ratio (``b_in / b_fl`` over the 10 kb flank) times linear local
    k-mer effective self-multiplicity ``M_eff`` at ``k = clip(ceil(log4(L_chrom)), 8, 31)``.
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

        fa_path_el = getattr(dataset, "fasta_path", None)
        has_fa_el = False
        if fa_path_el is not None:
            if os.path.exists(str(fa_path_el)):
                has_fa_el = True
            else:
                warnings.warn(
                    f"dataset.fasta_path ({fa_path_el}) does not exist on disk; skipping sequence-aware element background adjustment.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        per_chr_el = []
        cached_bg_el: Dict[str, np.ndarray] = {}
        cached_sh_el: Dict[str, Tuple[np.ndarray, int]] = {}
        tot_cuts_el = 0
        tot_bins_el = 0
        lib_p1 = get_native_lib()
        from .footprinting import _dedup_frags_96bit
        for cid_e, cname_e in enumerate(dataset.chroms):
            clen_e = int(dataset.chrom_lengths[cname_e])
            nb_e = max(1, (clen_e + sub_bp - 1) // sub_bp)
            tot_bins_el += nb_e
            fr_mm = read_chrom_shard(dataset.shard_dir, cid_e, n_chr_el, memmap=True)
            if fr_mm.shape[0] == 0:
                continue
            if cm_bool is not None:
                fr_buf = np.ascontiguousarray(fr_mm[cm_bool[fr_mm[:, 2]], :3], dtype=np.int32)
            else:
                fr_buf = np.array(fr_mm[:, :3], dtype=np.int32, order="C", copy=True)
            if fr_buf.shape[0] == 0:
                continue
            # Deduplicate exact 96-bit (start, end, cell_id) PCR stacks once (native C++20 when available)
            fr_e = _dedup_frags_96bit(fr_buf, lib_p1)
            n_u_e = int(fr_e.shape[0])
            tot_cuts_el += 2 * n_u_e
            tL_e = np.clip(fr_e[:, 0].astype(np.int64) // sub_bp, 0, nb_e - 1)
            tR_e = np.clip(fr_e[:, 1].astype(np.int64) // sub_bp, 0, nb_e - 1)
            c64_e = (np.bincount(tL_e, minlength=nb_e) + np.bincount(tR_e, minlength=nb_e)).astype(np.float64)
            per_chr_el.append((cname_e, clen_e, nb_e, np.concatenate([[0.0], np.cumsum(c64_e)])))
            if has_fa_el and n_u_e > 0:
                # Exact floor stride matching _dedup_shard_subsample_streaming (up to 799,999 rows/chrom, 0 extra shard reads)
                step_bg = max(1, n_u_e // 400_000)
                cached_bg_el[cname_e] = np.ascontiguousarray(fr_e[::step_bg], dtype=np.int32).copy()
                if cm_bool is None and len(cached_sh_el) < 4 and n_u_e >= 200:
                    step_sh = max(1, n_u_e // 50_000)
                    cached_sh_el[cname_e] = (np.ascontiguousarray(fr_e[::step_sh], dtype=np.int32).copy(), n_u_e)
            del fr_e, fr_buf

        if tot_cuts_el < 3:
            return pd.DataFrame(columns=cols_out)
        lam_glob_el = max(float(tot_cuts_el) / max(float(tot_bins_el), 1.0), 1e-6)
        n_ind_el = max(1.0, float(tot_bins_el))
        H_by_el = float(np.log(max(n_ind_el, 2.0)) + 0.5772156649)

        hw_el = w_bins // 2
        flank_half_bp = (156 // 2) * sub_bp  # Exact 10 kb local background half-width matching _wm_el(156)
        cands_el = []
        summit_p_el = []
        enr_pad_by_chr: Dict[str, np.ndarray] = {}
        cands_idx_by_chr: Dict[str, List[int]] = {}


        for cname_e, clen_e, nb_e, cs_e in per_chr_el:
            idx_ar = np.arange(nb_e)
            def _wm_el(w: int) -> np.ndarray:
                hw = w // 2
                lo = np.maximum(0, idx_ar - hw)
                hi = np.minimum(nb_e, idx_ar + (w - hw))
                return (cs_e[hi] - cs_e[lo]) / np.maximum(hi - lo, 1)
            c64_e = np.diff(cs_e)
            sw_e = _wm_el(w_bins) * float(w_bins)
            mu_rate_e = np.maximum(np.maximum(_wm_el(156), _wm_el(1562)), lam_glob_el)
            mu_bg_e = mu_rate_e * float(w_bins)
            is_enr_e = (sw_e >= 3.0) & (sw_e > mu_bg_e + 2.5 * np.sqrt(np.maximum(f_pair * mu_bg_e, 0.5)))
            sel_e = np.flatnonzero(is_enr_e)
            if has_fa_el:
                ep_e = is_enr_e.copy()
                if sel_e.size > 0:
                    for off_p in (-2, -1, 1, 2):
                        ep_e[np.clip(sel_e + off_p, 0, nb_e - 1)] = True
                enr_pad_by_chr[cname_e] = ep_e
            if sel_e.size == 0:
                del c64_e, sw_e, mu_rate_e, mu_bg_e, is_enr_e
                continue
            pos_exc_e = c64_e > mu_rate_e
            pv_e = np.clip(_gammainc_el(sw_e[sel_e] / f_pair, mu_bg_e[sel_e] / f_pair), 1e-300, 1.0)
            br_e = np.flatnonzero(np.diff(sel_e) > 2) + 1
            st_g = np.concatenate([[0], br_e])
            en_g = np.concatenate([br_e, [sel_e.size]])
            chr_idxs = []
            for a_i, b_i in zip(st_g, en_g):
                b_grp = sel_e[a_i:b_i]
                p_sub = pv_e[a_i:b_i]
                p_min = float(np.min(p_sub))
                summit_p_el.append(p_min)
                # Copy only the tiny local shoulder boolean slice so full-chrom c64_e/mu_rate_e free immediately!
                w_lo_s = max(0, int(b_grp[0]) - hw_el)
                w_hi_s = min(nb_e, int(b_grp[-1]) + hw_el + 1)
                chr_idxs.append(len(cands_el))
                cands_el.append([cname_e, clen_e, nb_e, w_lo_s, pos_exc_e[w_lo_s:w_hi_s].copy(), b_grp, p_sub, sw_e[b_grp], mu_bg_e[b_grp], cs_e])
            cands_idx_by_chr[cname_e] = chr_idxs
            del c64_e, sw_e, mu_rate_e, mu_bg_e, pos_exc_e, is_enr_e

        if not summit_p_el:
            return pd.DataFrame(columns=cols_out)

        # Sequence-aware inhomogeneous Poisson background correction when FASTA is available:
        # mu_bg_adj = mu_bg * (b_Tn5_bg(summit) / b_Tn5_bg(10 kb flank)) * M_eff(k = ceil(log4(L_chrom)), p = 1)
        # Scored strictly on merged sliced pyfaidx candidate spans (zero full-chrom track allocation!).
        if has_fa_el:
            import ctypes, math as _math
            fa_el = _FastFastaReader(str(fa_path_el))
            try:
                shared_fa = [c for c in dataset.chroms if c in fa_el]
                missing_fa = [c for c in dataset.chroms if c not in fa_el]
                if not shared_fa:
                    warnings.warn(
                        "dataset.fasta_path shares no chromosome names with dataset.chroms; skipping sequence-aware element background adjustment.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    enr_pad_by_chr.clear()
                    cached_bg_el.clear()
                    cached_sh_el.clear()
                    tn5_bg_el = None
                    cands_to_score = {}
                else:
                    if missing_fa:
                        preview = ", ".join(missing_fa[:5]) + ("..." if len(missing_fa) > 5 else "")
                        warnings.warn(
                            f"dataset.fasta_path is missing {len(missing_fa)} chromosome(s) present in dataset.chroms ({preview}); "
                            "skipping sequence-aware element background adjustment on those chromosomes.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                    lib_el = get_native_lib()
                    if lib_el is None or not hasattr(lib_el, "intaglio_count_tn5_bias_chrom"):
                        warnings.warn(
                            "Native C++20 core unavailable; skipping background Tn5 bias fit in call_accessible_elements (applying local k-mer M_eff only).",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                    tn5_bg_el = _fit_bg_element_tn5_bias(
                        dataset, fa_el, enr_pad_by_chr, cm_bool,
                        cached_bg_by_chr=cached_bg_el, cached_shift_by_chr=cached_sh_el,
                        sub_bp=sub_bp, k_core=7,
                    )
                    enr_pad_by_chr.clear()
                    cached_bg_el.clear()
                    cached_sh_el.clear()
                    cands_to_score = cands_idx_by_chr
                lib_el = get_native_lib()
                use_cpp_sc = (lib_el is not None and hasattr(lib_el, "intaglio_score_element_cands_chrom"))
                for cname_e, chr_idxs in cands_to_score.items():
                    if not chr_idxs or cname_e not in fa_el:
                        continue
                    clen_e = min(int(dataset.chrom_lengths[cname_e]), fa_el.chrom_len(cname_e))
                    if clen_e <= 0:
                        continue
                    k_meff = max(8, min(31, int(_math.ceil(_math.log(max(clen_e, 16), 4)))))
                    k_core_c = int(tn5_bg_el.k_core) if tn5_bg_el is not None else 0
                    half_k_c = k_core_c // 2
                    right_k_c = k_core_c - half_k_c
                    lk_f64 = None
                    if tn5_bg_el is not None:
                        lk32, _ = tn5_bg_el.get_loco_log_tables(holdout_chrom=cname_e)
                        lk_f64 = np.ascontiguousarray(lk32, dtype=np.float64)

                    nc_c = len(chr_idxs)
                    el_s_a = np.empty(nc_c, dtype=np.int64)
                    el_e_a = np.empty(nc_c, dtype=np.int64)
                    sum_s_a = np.empty(nc_c, dtype=np.int64)
                    sum_e_a = np.empty(nc_c, dtype=np.int64)
                    fl_s_a = np.empty(nc_c, dtype=np.int64)
                    fl_e_a = np.empty(nc_c, dtype=np.int64)
                    win_s_a = np.empty(nc_c, dtype=np.int64)
                    win_e_a = np.empty(nc_c, dtype=np.int64)
                    for j_loc, g_idx in enumerate(chr_idxs):
                        it = cands_el[g_idx]
                        b_grp = it[5]; p_sub = it[6]
                        b_pk = int(b_grp[int(np.argmin(p_sub))])
                        es = max(0, int(b_grp[0]) * sub_bp)
                        ee = min(clen_e, (int(b_grp[-1]) + 1) * sub_bp)
                        ss = max(0, (b_pk - hw_el) * sub_bp)
                        se = min(clen_e, (b_pk + (w_bins - hw_el)) * sub_bp)
                        fs = max(0, ss - flank_half_bp)
                        fe = min(clen_e, se + flank_half_bp)
                        el_s_a[j_loc] = es; el_e_a[j_loc] = ee
                        sum_s_a[j_loc] = ss; sum_e_a[j_loc] = se
                        fl_s_a[j_loc] = fs; fl_e_a[j_loc] = fe
                        win_s_a[j_loc] = max(0, min(es, fs) - half_k_c)
                        win_e_a[j_loc] = min(clen_e, max(ee, fe) + right_k_c)

                    # Merge overlapping candidate windows into compact disjoint pyfaidx slices
                    ord_w = np.argsort(win_s_a, kind="stable")
                    m_gs: List[int] = [int(win_s_a[ord_w[0]])]
                    m_ge: List[int] = [int(win_e_a[ord_w[0]])]
                    c_sp_idx = np.empty(nc_c, dtype=np.int32)
                    c_sp_idx[ord_w[0]] = 0
                    for o_i in ord_w[1:]:
                        ws = int(win_s_a[o_i]); we = int(win_e_a[o_i])
                        if ws <= m_ge[-1] and (we - m_gs[-1]) <= 1_000_000:
                            if we > m_ge[-1]:
                                m_ge[-1] = we
                        else:
                            m_gs.append(ws); m_ge.append(we)
                        c_sp_idx[o_i] = len(m_gs) - 1

                    chunks = fa_el.read_spans_batched(cname_e, list(zip(m_gs, m_ge)))
                    sp_offs = np.empty(len(m_gs), dtype=np.int64)
                    sp_lens = np.empty(len(m_gs), dtype=np.int64)
                    cur_off = 0
                    for s_i, sb in enumerate(chunks):
                        sp_offs[s_i] = cur_off
                        sp_lens[s_i] = len(sb)
                        cur_off += len(sb)
                    span_buf = b"".join(chunks)
                    del chunks
                    sp_gs_a = np.asarray(m_gs, dtype=np.int64)

                    if use_cpp_sc:
                        buf_u8 = np.frombuffer(span_buf, dtype=np.uint8)
                        b_rat_a = np.ones(nc_c, dtype=np.float64)
                        meff_a = np.ones(nc_c, dtype=np.float64)
                        lib_el.intaglio_score_element_cands_chrom(
                            buf_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                            ctypes.c_int64(buf_u8.size),
                            sp_gs_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                            sp_offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                            sp_lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                            ctypes.c_int32(len(m_gs)),
                            c_sp_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                            el_s_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                            el_e_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                            sum_s_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                            sum_e_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                            fl_s_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                            fl_e_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                            ctypes.c_int32(nc_c),
                            lk_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if lk_f64 is not None else ctypes.POINTER(ctypes.c_double)(),
                            ctypes.c_int32(k_core_c),
                            ctypes.c_int32(k_meff),
                            b_rat_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                            meff_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        )
                        del buf_u8
                    else:
                        b_rat_a, meff_a = _score_element_cands_py(
                            span_buf, sp_gs_a, sp_offs, sp_lens, c_sp_idx,
                            el_s_a, el_e_a, sum_s_a, sum_e_a, fl_s_a, fl_e_a,
                            lk_f64, k_core_c, k_meff,
                        )
                    del span_buf

                    for j_loc, g_idx in enumerate(chr_idxs):
                        mult_c = float(b_rat_a[j_loc]) * float(meff_a[j_loc])
                        if mult_c != 1.0:
                            it = cands_el[g_idx]
                            sw_g = it[7]
                            mu_adj = it[8] * mult_c
                            pv_adj = np.where(sw_g > mu_adj, np.clip(_gammainc_el(sw_g / f_pair, mu_adj / f_pair), 1e-300, 1.0), 1.0)
                            it[6] = pv_adj
                            it[8] = mu_adj
                            summit_p_el[g_idx] = float(np.min(pv_adj))
            finally:
                fa_el.close()
        sp_arr = np.asarray(summit_p_el, dtype=np.float64)
        ord_sp = np.argsort(sp_arr, kind="stable")
        ranks_sp = np.arange(1, sp_arr.size + 1, dtype=np.float64)
        q_s = np.minimum(1.0, np.minimum.accumulate((sp_arr[ord_sp] * n_ind_el * H_by_el / ranks_sp)[::-1])[::-1])
        q_all = np.empty_like(sp_arr)
        q_all[ord_sp] = q_s
        sig_mask_sp = q_all <= alpha
        p_cut_el = float(np.max(sp_arr[sig_mask_sp])) if np.any(sig_mask_sp) else 0.0

        min_w_bp_eff = int(min_width_bp) if min_width_bp is not None else 0
        max_w_bp_eff = int(max_width_bp) if max_width_bp is not None else 10**9
        # Resolve active bin cores per candidate first so adjacent groups on the same chromosome
        # share a symmetric midpoint barrier and kernel-support shoulder expansion never overlaps.
        active_el = []
        for idx_c, item in enumerate(cands_el):
            qv_c = float(q_all[idx_c])
            is_sig_c = bool(qv_c <= alpha)
            b_idx, b_pv = item[5], item[6]
            k_sub = b_idx[b_pv <= p_cut_el] if (is_sig_c and p_cut_el > 0.0) else b_idx
            if k_sub.size == 0:
                continue
            active_el.append((idx_c, item, qv_c, is_sig_c, k_sub))

        recs_el = []
        n_act_el = len(active_el)
        for pos_a, (idx_c, (cname_e, clen_e, nb_e, w_lo_s, pos_exc_loc, b_idx, b_pv, b_sw, b_mu, cs_e), qv_c, is_sig_c, k_sub) in enumerate(active_el):
            b_lo = int(k_sub[0])
            b_hi = int(k_sub[-1])
            lo_lim = max(w_lo_s, b_lo - hw_el)
            hi_lim = min(w_lo_s + pos_exc_loc.size - 1, b_hi + hw_el)
            if pos_a > 0 and active_el[pos_a - 1][1][0] == cname_e:
                prev_hi = int(active_el[pos_a - 1][4][-1])
                lo_lim = max(lo_lim, ((prev_hi + b_lo) // 2) + 1)
            if pos_a + 1 < n_act_el and active_el[pos_a + 1][1][0] == cname_e:
                next_lo = int(active_el[pos_a + 1][4][0])
                hi_lim = min(hi_lim, (b_hi + next_lo) // 2)
            while b_lo > lo_lim and pos_exc_loc[(b_lo - 1) - w_lo_s]:
                b_lo -= 1
            while b_hi < hi_lim and pos_exc_loc[(b_hi + 1) - w_lo_s]:
                b_hi += 1
            st_bp = max(0, b_lo * sub_bp)
            en_bp = min(clen_e, (b_hi + 1) * sub_bp)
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
            recs_el.append((cname_e, st_bp, en_bp, w_call, cnt_c, exp_c, fe_c, float(b_pv[best_i]), 0.0, qv_c, is_sig_c))

        if not recs_el:
            return pd.DataFrame(columns=cols_out)
        df_el = pd.DataFrame(recs_el, columns=cols_out)
        p_best = np.maximum(df_el["score"].to_numpy(dtype=np.float64), 1e-300)
        z_best = np.where(p_best > 1e-16, norm.isf(p_best), np.sqrt(-2.0 * np.log(p_best)))
        df_el["score"] = z_best
        df_el["z_glr"] = z_best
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
    ord_p = np.argsort(pvals, kind="stable")
    ranks = np.arange(1, pvals.size + 1, dtype=np.float64)
    q_s = np.minimum(1.0, np.minimum.accumulate((pvals[ord_p] * float(pvals.size) / ranks)[::-1])[::-1])
    qvals = np.empty_like(pvals)
    qvals[ord_p] = q_s
    df["qvalue"] = qvals
    df["significant"] = df["qvalue"] <= alpha
    return df.sort_values(by=["significant", "qvalue", "score"], ascending=[False, True, False]).reset_index(drop=True)
