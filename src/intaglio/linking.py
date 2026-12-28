"""Cross-modal enhancer-to-gene cis-linking and calibrated Noisy-OR TF-gene prior export for nomos."""
from __future__ import annotations

import ctypes
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import gammainc
from sklearn.isotonic import IsotonicRegression

from ._native import get_native_lib
from .fragments import ChromatinDataset
from .store import CompactChromatinStore
from .tn5_bias import fit_cell_gc_tilts


_EMPTY_LINK_COLS = [
    "chrom", "start", "end", "gene_name", "distance_bp",
    "z_link", "p_trans", "cis_prior", "qvalue", "p_link", "significant",
]

_MIN_DIST_NULL = 20
_GENE_TILE = 32


def _poly_columns(x: np.ndarray, deg: int) -> np.ndarray:
    """Centered, standardized polynomial columns [z, z^2, ..., z^deg] for smooth covariate removal."""
    v = np.asarray(x, dtype=np.float64).ravel()
    sd = float(np.std(v))
    if v.size == 0 or sd < 1e-10 or deg < 1:
        return np.zeros((v.size, 0), dtype=np.float64)
    z = (v - float(np.mean(v))) / sd
    return np.column_stack([z ** k for k in range(1, deg + 1)])


def _signed_pois_glr(K: np.ndarray, E: np.ndarray) -> np.ndarray:
    """Exact signed Poisson deviance normal deviate (saddlepoint-accurate down to nnz = 2)."""
    K_c = np.maximum(K, 0.0)
    E_c = np.maximum(E, 1e-12)
    term = np.where(K_c > 0.0, K_c * np.log(np.maximum(K_c, 1e-12) / E_c) - (K_c - E_c), E_c)
    z_mag = np.sqrt(np.maximum(2.0 * term, 0.0))
    return np.where(K_c >= E_c, z_mag, -z_mag)


def _gammainc_p_exact(a: float, x: float) -> float:
    """Exact regularized lower incomplete gamma P(a, x) matching C++20 intaglio_gammainc_p to <1e-12 up to a >= 2e7."""
    if x <= 0.0 or a <= 0.0:
        return 0.0 if x <= 0.0 else 1.0
    if a < 100.0:
        return float(gammainc(a, x))
    d = (x - a) / a
    inv_a = 1.0 / a
    inv_a2 = inv_a * inv_a
    stir = inv_a * (1.0 / 12.0 - inv_a2 * (1.0 / 360.0 - inv_a2 / 1260.0))
    if abs(d) < 0.05:
        term = -d * d
        log1p_m_d = 0.5 * term
        for k in range(3, 25):
            term *= -d
            add = term / float(k)
            log1p_m_d += add
            if abs(add) <= abs(log1p_m_d) * 1e-16:
                break
    else:
        log1p_m_d = math.log(x / a) - d
    log_pref = a * log1p_m_d + 0.5 * math.log(a / (2.0 * math.pi)) - stir
    max_it = max(400, int(25.0 * math.sqrt(a)) + 200)
    if x < a + 1.0:
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(max_it):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) <= abs(total) * 1e-15:
                break
        val = (total * math.exp(log_pref)) if log_pref > -700.0 else 0.0
        return 0.0 if val < 0.0 else (1.0 if val > 1.0 else val)
    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d_cf = 1.0 / b
    h = d_cf
    for it in range(1, max_it + 1):
        an = -float(it) * (float(it) - a)
        b += 2.0
        d_cf = an * d_cf + b
        if abs(d_cf) < fpmin:
            d_cf = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d_cf = 1.0 / d_cf
        delta = d_cf * c
        h *= delta
        if abs(delta - 1.0) <= 1e-15:
            break
    q = (math.exp(log_pref) * h) if log_pref > -700.0 else 0.0
    p_val = 1.0 - q
    return 0.0 if p_val < 0.0 else (1.0 if p_val > 1.0 else p_val)


def _bh_and_grenander_py(
    p_emp: np.ndarray,
    z_cis: np.ndarray,
    w_cand: np.ndarray,
    n_total_cis: float,
    alpha: float = 0.05,
    return_order: bool = False,
):
    """Pure-Python exact reference twin of C++20 ``intaglio_bh_and_grenander_f32``.

    Computes local per-segment scan-guarded Grenander (1956) monotone local FDR with Efron
    cumulative floor, exact O(B) weighted increasing PAVA, within-block monotone interpolation
    on signal blocks, exact Bayes posterior ``w_cand * (1 - lf) / (w_cand * (1 - lf) + lf)``,
    and unconditional weighted BH q-values (zero dataset-wide switch).
    """
    n_cand = int(p_emp.size)
    if n_cand == 0:
        empty_f = np.zeros(0, dtype=np.float32)
        if return_order:
            return empty_f, empty_f, np.zeros(0, dtype=np.intp)
        return empty_f, empty_f
    M = max(float(n_total_cis), float(n_cand))
    pf = np.asarray(p_emp, dtype=np.float32).astype(np.float64)
    zf = np.asarray(z_cis, dtype=np.float32).astype(np.float64)
    wf = np.asarray(w_cand, dtype=np.float32).astype(np.float64)

    ord_p = np.lexsort((np.arange(n_cand, dtype=np.int64), -zf, pf))
    ps_raw = np.clip(pf[ord_p], 0.0, 1.0)
    ranks = np.arange(1, n_cand + 1, dtype=np.float64)
    q_p = np.minimum(1.0, np.minimum.accumulate((ps_raw * M / ranks)[::-1])[::-1])

    chg = np.flatnonzero(ps_raw[1:] != ps_raw[:-1]) + 1
    starts = np.concatenate(([0], chg))
    ends = np.concatenate((chg, [n_cand]))

    stk: List[List[float]] = []
    prev_p = 0.0
    prev_F = 0.0
    for s_r, e_r in zip(starts, ends):
        pv = float(ps_raw[s_r])
        cur_F = float(e_r) / M
        dp = max(pv - prev_p, 1e-15)
        df_v = cur_F - prev_F
        seg = [dp, df_v, float(s_r), float(e_r), prev_p, pv]
        while stk and (stk[-1][1] / stk[-1][0]) <= (seg[1] / seg[0]):
            top = stk.pop()
            seg[0] += top[0]
            seg[1] += top[1]
            seg[2] = top[2]
            seg[4] = top[4]
        stk.append(seg)
        prev_p = pv
        prev_F = cur_F
    if prev_p < 1.0:
        dp = max(1.0 - prev_p, 1e-15)
        df_v = 1.0 - prev_F
        seg = [dp, df_v, float(n_cand), float(n_cand), prev_p, 1.0]
        while stk and (stk[-1][1] / stk[-1][0]) <= (seg[1] / seg[0]):
            top = stk.pop()
            seg[0] += top[0]
            seg[1] += top[1]
            seg[2] = top[2]
            seg[4] = top[4]
        stk.append(seg)

    blks = [(s[0], int(s[2]), min(int(s[3]), n_cand), s[4], s[5]) for s in stk if min(int(s[3]), n_cand) > int(s[2])]
    n_blks = len(blks)
    b_sr: List[int] = []
    b_er: List[int] = []
    b_lf: List[float] = []
    b_wt: List[float] = []
    for bi, (dp_s, sr_i, er_i, p_start, p_end) in enumerate(blks):
        k_blk = float(er_i - sr_i)
        e_blk = M * dp_s
        rate_ratio = min(1.0, e_blk / k_blk)
        p_fluct = min(1.0, M * _gammainc_p_exact(k_blk, e_blk)) if e_blk > 0.0 else 0.0
        # Pure alpha-derived BH prefix admissibility (zero hardcoded 0.5 cliff!):
        # A block inherits the cumulative prefix scan bound iff its cumulative prefix clears BH FDR (e_pre <= alpha * k_pre)
        # AND its own block expected rate does not exceed 1 - alpha (never letting pure-null rr ~ 1 blocks piggyback!)
        if er_i > 0 and rate_ratio <= (1.0 - alpha):
            k_pre = float(er_i)
            e_pre = M * p_end
            if e_pre <= alpha * k_pre:
                pf_pre = min(1.0, M * _gammainc_p_exact(k_pre, e_pre)) if e_pre > 0.0 else 0.0
                if pf_pre < p_fluct:
                    p_fluct = pf_pre
        for bj in range(bi + 1, n_blks):
            k_sup = float(blks[bj][2] - sr_i)
            dp_sup = max(blks[bj][4] - p_start, 1e-15)
            e_sup = M * dp_sup
            if e_sup >= k_sup:
                break
            pf_sup = min(1.0, M * _gammainc_p_exact(k_sup, e_sup))
            if pf_sup < p_fluct:
                p_fluct = pf_sup
        b_sr.append(sr_i)
        b_er.append(er_i)
        b_lf.append(min(1.0, max(rate_ratio, p_fluct, float(q_p[sr_i]))))
        b_wt.append(k_blk)

    # Exact O(B) weighted increasing PAVA over block-level lfdr
    pstk: List[List[float]] = []
    for bi, (vl, wt) in enumerate(zip(b_lf, b_wt)):
        cur = [vl * wt, wt, float(bi), float(bi + 1)]
        while pstk and (pstk[-1][0] / pstk[-1][1]) >= (cur[0] / cur[1]):
            top = pstk.pop()
            cur[0] += top[0]
            cur[1] += top[1]
            cur[2] = top[2]
        pstk.append(cur)

    out_plink = np.zeros(n_cand, dtype=np.float32)
    n_pb = len(pstk)
    for bi, (svw, sw, i0_f, i1_f) in enumerate(pstk):
        vc = svw / sw
        if vc >= 1.0 - 1e-12:
            continue
        r0 = b_sr[int(i0_f)]
        r1 = b_er[int(i1_f) - 1]
        sl = ord_p[r0:r1]
        vn = (pstk[bi + 1][0] / pstk[bi + 1][1]) if (bi + 1 < n_pb) else vc
        p_lo = float(ps_raw[r0])
        p_next = float(ps_raw[r1]) if r1 < n_cand else float(ps_raw[r1 - 1])
        dp_span = p_next - p_lo
        if (r1 - r0 > 1) and (dp_span > 1e-15) and (vn > vc):
            frac = np.clip((ps_raw[r0:r1] - p_lo) / dp_span, 0.0, 1.0)
            lf_seg = np.clip(vc + frac * (vn - vc), 0.0, 1.0)
        else:
            lf_seg = np.full(r1 - r0, min(1.0, max(0.0, vc)), dtype=np.float64)
        p_glob = 1.0 - lf_seg
        num = wf[sl] * p_glob
        den = num + lf_seg
        out_plink[sl] = np.where((p_glob > 0.0) & (den > 1e-15), num / np.maximum(den, 1e-15), 0.0).astype(np.float32)

    out_qvals = np.ones(n_cand, dtype=np.float32)
    p_ihw = np.minimum(1.0, pf / np.maximum(wf, 1e-6))
    ord_q = np.lexsort((np.arange(n_cand, dtype=np.int64), p_ihw))
    q_s = np.minimum(1.0, np.minimum.accumulate((p_ihw[ord_q] * M / ranks)[::-1])[::-1])
    out_qvals[ord_q] = q_s.astype(np.float32)
    if return_order:
        sig_f = out_qvals <= np.float32(alpha)
        ord_out = np.lexsort((
            np.arange(n_cand, dtype=np.int64),
            -np.asarray(z_cis, dtype=np.float32),
            -out_plink,
            out_qvals,
            ~sig_f,
        )).astype(np.intp)
        return out_qvals, out_plink, ord_out
    return out_qvals, out_plink

def _per_gene_gpd_tail_p(
    z_cand: np.ndarray,
    tail_vals: np.ndarray,
    n_null: int,
) -> np.ndarray:
    """Exact per-gene Generalized Pareto (PWM, xi >= 0) upper-tail p-value (Knijnenburg et al. 2009).

    Operates strictly on gene g's OWN empirical trans/distal null distribution (zero cross-gene pooling!).
    Constraining xi >= 0 guarantees heavy-tailed / sparse bursty genes are NEVER deflated below their own tail.
    """
    floor_p = 1.0 / (float(n_null) + 1.0)
    zc = np.asarray(z_cand, dtype=np.float64)
    if zc.size == 0 or tail_vals.size < 20:
        return np.full(zc.size, floor_p, dtype=np.float64)
    # Exact Probability Integral Transform E(z) = -log(2 * Phi(-z)):
    # For any Gaussian null gene Z ~ N(0,1), E(Z) ~ Exact Exponential(scale=1, shape=0) everywhere (zero Mills-ratio loss!),
    # while any heavy-tailed / sparse bursty gene has empirically larger scale sigma_E > 1 and/or Pareto shape xi_E > 0!
    from scipy.special import log_ndtr as _log_ndtr
    tv_raw = np.asarray(tail_vals, dtype=np.float64)
    tv_z = np.sort(tv_raw[tv_raw > 0.0])
    if tv_z.size < 16:
        return np.full(zc.size, floor_p, dtype=np.float64)
    tv_e = -(_log_ndtr(-tv_z) + math.log(2.0))
    u_e = float(tv_e[0])
    exc = tv_e[1:] - u_e
    K = exc.size
    if K < 15 or float(exc[-1]) <= 1e-12:
        return np.full(zc.size, floor_p, dtype=np.float64)
    # Hosking-Wallis (1987) PWM on E(Z) with James-Stein shrinkage of xi toward 0 (Var(xi_hat) = 2/K under Exp(1))
    a0 = float(np.mean(exc))
    ranks_k = (np.arange(1, K + 1, dtype=np.float64) - 0.35) / float(K)
    a1 = float(np.mean((1.0 - ranks_k) * exc))
    denom = a0 - 2.0 * a1
    if a0 <= 1e-12 or denom <= 1e-12:
        return np.full(zc.size, floor_p, dtype=np.float64)
    xi_raw = max(0.0, min(0.8, 2.0 - a0 / denom))
    xi = xi_raw * (xi_raw * xi_raw) / (xi_raw * xi_raw + 2.0 / float(K))
    sigma = max(1e-6, a0 * (1.0 - xi))  # Exact per-gene empirical tail scale (captures both sub-Gaussian & heavy-tailed genes!)
    q0 = float(K) / (float(n_null) + 1.0)
    zc_e = -(_log_ndtr(-np.maximum(0.0, zc)) + math.log(2.0))
    y_q = np.maximum(0.0, zc_e - u_e)
    if xi <= 1e-6:
        s_q = np.exp(-y_q / sigma)
    else:
        s_q = (1.0 + xi * y_q / sigma) ** (-1.0 / xi)
    p_out = np.where(zc > tv_z[-1], np.minimum(floor_p, q0 * s_q), floor_p)
    return np.clip(p_out, 1e-15, floor_p)


def _eval_gene_tile_python_f64(
    B_csr: sp.csr_matrix,
    chr_el: np.ndarray,
    tr_all: np.ndarray,
    Y: np.ndarray,
    Mu: np.ndarray,
    phi_inv: np.ndarray,
    UG_norm: np.ndarray,
    UB_norm: np.ndarray,
    K_man: int,
    wst_v: np.ndarray,
    wwit_v: np.ndarray,
    z_cand_cut: float,
    gene_cis_lo: np.ndarray,
    gene_cis_hi: np.ndarray,
    gene_cis_ptr: np.ndarray,
    gene_cis_loc: np.ndarray,
    pool_tail_hist: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-Python float64 tiled fallback matching the C++20 double kernel to <= 1e-12."""
    G_b = Y.shape[1]
    n_chr_el = int(chr_el.size)
    n_tr = int(tr_all.size)
    n_cis_tot = int(gene_cis_ptr[G_b])
    has_state = K_man > 0
    YM64 = np.hstack([Y, Mu])
    stream_tile = 16384

    # 1. Exact trans moments in float64 (tiled for bounded memory)
    sw1 = np.zeros(G_b, dtype=np.float64)
    sw2 = np.zeros(G_b, dtype=np.float64)
    ss1 = np.zeros(G_b, dtype=np.float64)
    ss2 = np.zeros(G_b, dtype=np.float64)
    for t0 in range(0, n_tr, stream_tile):
        t1 = min(n_tr, t0 + stream_tile)
        sel = tr_all[t0:t1]
        ke = np.asarray(B_csr[sel].astype(np.float64) @ YM64, dtype=np.float64)
        zw_t = _signed_pois_glr(ke[:, :G_b], ke[:, G_b:]) * phi_inv[None, :]
        sw1 += np.sum(zw_t, axis=0)
        sw2 += np.sum(zw_t * zw_t, axis=0)
        if has_state:
            cs_t = UB_norm[sel] @ UG_norm.T
            ss1 += np.sum(cs_t, axis=0)
            ss2 += np.sum(cs_t * cs_t, axis=0)
    mw_tr = sw1 / float(n_tr)
    vw_tr = sw2 / float(n_tr) - mw_tr * mw_tr
    inv_sdw_tr = 1.0 / np.where(vw_tr > 1.0, np.sqrt(np.maximum(vw_tr, 0.0)), 1.0)
    if has_state:
        ms_tr = ss1 / float(n_tr)
        vs_tr = ss2 / float(n_tr) - ms_tr * ms_tr
        inv_sds_tr = 1.0 / np.where(vs_tr > 1e-24, np.sqrt(np.maximum(vs_tr, 0.0)), 1e-12)
    else:
        ms_tr = np.zeros(G_b, dtype=np.float64)
        inv_sds_tr = np.ones(G_b, dtype=np.float64)

    # 2. Same-chromosome elements (cis + distal moments) in float64 tiles
    n_dist = gene_cis_lo + (n_chr_el - gene_cis_hi)
    zw_cis_raw = np.zeros(n_cis_tot, dtype=np.float64)
    cs_cis_raw = np.zeros(n_cis_tot, dtype=np.float64)
    sw1_d = np.zeros(G_b, dtype=np.float64)
    sw2_d = np.zeros(G_b, dtype=np.float64)
    ss1_d = np.zeros(G_b, dtype=np.float64)
    ss2_d = np.zeros(G_b, dtype=np.float64)
    for t0 in range(0, n_chr_el, stream_tile):
        t1 = min(n_chr_el, t0 + stream_tile)
        sel = chr_el[t0:t1]
        ke = np.asarray(B_csr[sel].astype(np.float64) @ YM64, dtype=np.float64)
        zw_c = _signed_pois_glr(ke[:, :G_b], ke[:, G_b:]) * phi_inv[None, :]
        cs_c = (UB_norm[sel] @ UG_norm.T) if has_state else None
        for j in range(G_b):
            c0, c1 = int(gene_cis_ptr[j]), int(gene_cis_ptr[j + 1])
            loc_j = gene_cis_loc[c0:c1]
            in_t = (loc_j >= t0) & (loc_j < t1)
            if np.any(in_t):
                rel = loc_j[in_t] - t0
                zw_cis_raw[c0:c1][in_t] = zw_c[rel, j]
                if has_state:
                    cs_cis_raw[c0:c1][in_t] = cs_c[rel, j]
            if int(n_dist[j]) >= _MIN_DIST_NULL:
                lo_j, hi_j = int(gene_cis_lo[j]), int(gene_cis_hi[j])
                le = min(t1, lo_j)
                if le > t0:
                    v = zw_c[: le - t0, j]
                    sw1_d[j] += float(np.sum(v))
                    sw2_d[j] += float(np.sum(v * v))
                    if has_state:
                        s = cs_c[: le - t0, j]
                        ss1_d[j] += float(np.sum(s))
                        ss2_d[j] += float(np.sum(s * s))
                rb = max(t0, hi_j)
                if t1 > rb:
                    v = zw_c[rb - t0 :, j]
                    sw1_d[j] += float(np.sum(v))
                    sw2_d[j] += float(np.sum(v * v))
                    if has_state:
                        s = cs_c[rb - t0 :, j]
                        ss1_d[j] += float(np.sum(s))
                        ss2_d[j] += float(np.sum(s * s))

    mw_d = np.zeros(G_b, dtype=np.float64)
    inv_sdw_d = np.ones(G_b, dtype=np.float64)
    ms_d = np.zeros(G_b, dtype=np.float64)
    inv_sds_d = np.ones(G_b, dtype=np.float64)
    ok_d = n_dist >= _MIN_DIST_NULL
    if np.any(ok_d):
        nd_f = n_dist[ok_d].astype(np.float64)
        mw_d[ok_d] = sw1_d[ok_d] / nd_f
        vw_d = sw2_d[ok_d] / nd_f - mw_d[ok_d] ** 2
        inv_sdw_d[ok_d] = 1.0 / np.where(vw_d > 1.0, np.sqrt(np.maximum(vw_d, 0.0)), 1.0)
        if has_state:
            ms_d[ok_d] = ss1_d[ok_d] / nd_f
            vs_d = ss2_d[ok_d] / nd_f - ms_d[ok_d] ** 2
            inv_sds_d[ok_d] = 1.0 / np.where(vs_d > 1e-24, np.sqrt(np.maximum(vs_d, 0.0)), 1e-12)

    out_z_cis = np.empty(n_cis_tot, dtype=np.float64)
    out_z_cis_trans = np.empty(n_cis_tot, dtype=np.float64)
    out_z_cis_dist = np.empty(n_cis_tot, dtype=np.float64)
    out_nge_tr = np.full(n_cis_tot, -1.0, dtype=np.float64)
    out_nge_dist = np.full(n_cis_tot, -1.0, dtype=np.float64)
    out_m1_tr = np.full(G_b, -1e300, dtype=np.float64)
    out_m1_dist = np.full(G_b, -1e300, dtype=np.float64)

    for j in range(G_b):
        c0, c1 = int(gene_cis_ptr[j]), int(gene_cis_ptr[j + 1])
        zw_t = (zw_cis_raw[c0:c1] - mw_tr[j]) * inv_sdw_tr[j]
        zt = (wst_v[j] * ((cs_cis_raw[c0:c1] - ms_tr[j]) * inv_sds_tr[j]) + wwit_v[j] * zw_t) if has_state else zw_t
        if bool(ok_d[j]):
            zw_dd = (zw_cis_raw[c0:c1] - mw_d[j]) * inv_sdw_d[j]
            zd = (wst_v[j] * ((cs_cis_raw[c0:c1] - ms_d[j]) * inv_sds_d[j]) + wwit_v[j] * zw_dd) if has_state else zw_dd
            ze = np.minimum(zt, zd)
        else:
            zd = zt
            ze = zt
        out_z_cis_trans[c0:c1] = zt
        out_z_cis_dist[c0:c1] = zd
        out_z_cis[c0:c1] = ze
        pm = ze > z_cand_cut
        out_nge_tr[c0:c1][pm] = 0.0
        if bool(ok_d[j]):
            out_nge_dist[c0:c1][pm] = 0.0

    # 3. Trans exceedance counts + m_g-weighted pooled trans tail histogram
    for t0 in range(0, n_tr, stream_tile):
        t1 = min(n_tr, t0 + stream_tile)
        sel = tr_all[t0:t1]
        ke = np.asarray(B_csr[sel].astype(np.float64) @ YM64, dtype=np.float64)
        zw_t = (_signed_pois_glr(ke[:, :G_b], ke[:, G_b:]) * phi_inv[None, :] - mw_tr[None, :]) * inv_sdw_tr[None, :]
        if has_state:
            cs_t = ((UB_norm[sel] @ UG_norm.T) - ms_tr[None, :]) * inv_sds_tr[None, :]
            Z_t = wst_v[None, :] * cs_t + wwit_v[None, :] * zw_t
        else:
            Z_t = zw_t
        for j in range(G_b):
            c0, c1 = int(gene_cis_ptr[j]), int(gene_cis_ptr[j + 1])
            m_g = int(c1 - c0)
            vj = Z_t[:, j]
            out_m1_tr[j] = max(out_m1_tr[j], float(np.max(vj)))
            ge2 = vj[np.isfinite(vj) & (vj >= 2.0)]
            if ge2.size > 0 and m_g > 0:
                bins = np.clip(((ge2 - 2.0) * 2000.0).astype(np.int64), 0, 65535)
                pool_tail_hist += np.bincount(bins, minlength=65536) * m_g
            pm = out_z_cis[c0:c1] > z_cand_cut
            if np.any(pm):
                zcp = out_z_cis[c0:c1][pm]
                hi_v = np.sort(vj[vj >= float(np.min(zcp))])
                if hi_v.size > 0:
                    out_nge_tr[c0:c1][pm] += (float(hi_v.size) - np.searchsorted(hi_v, zcp, side="left").astype(np.float64))

    # 4. Same-chr distal exceedance counts + m_g-weighted pooled distal tail histogram
    if np.any(ok_d):
        for t0 in range(0, n_chr_el, stream_tile):
            t1 = min(n_chr_el, t0 + stream_tile)
            sel = chr_el[t0:t1]
            ke = np.asarray(B_csr[sel].astype(np.float64) @ YM64, dtype=np.float64)
            zw_raw = _signed_pois_glr(ke[:, :G_b], ke[:, G_b:]) * phi_inv[None, :]
            cs_raw = (UB_norm[sel] @ UG_norm.T) if has_state else None
            for j in range(G_b):
                if not bool(ok_d[j]):
                    continue
                lo_j, hi_j = int(gene_cis_lo[j]), int(gene_cis_hi[j])
                parts = []
                le = min(t1, lo_j)
                if le > t0:
                    parts.append(slice(0, le - t0))
                rb = max(t0, hi_j)
                if t1 > rb:
                    parts.append(slice(rb - t0, t1 - t0))
                if not parts:
                    continue
                zw_seg = np.concatenate([zw_raw[sl, j] for sl in parts])
                zw_d = (zw_seg - mw_d[j]) * inv_sdw_d[j]
                if has_state:
                    cs_seg = np.concatenate([cs_raw[sl, j] for sl in parts])
                    vj = wst_v[j] * ((cs_seg - ms_d[j]) * inv_sds_d[j]) + wwit_v[j] * zw_d
                else:
                    vj = zw_d
                c0, c1 = int(gene_cis_ptr[j]), int(gene_cis_ptr[j + 1])
                out_m1_dist[j] = max(out_m1_dist[j], float(np.max(vj)))
                pm = out_z_cis[c0:c1] > z_cand_cut
                if np.any(pm):
                    zcp = out_z_cis_dist[c0:c1][pm]
                    hi_v = np.sort(vj[vj >= float(np.min(zcp))])
                    if hi_v.size > 0:
                        out_nge_dist[c0:c1][pm] += (float(hi_v.size) - np.searchsorted(hi_v, zcp, side="left").astype(np.float64))

    return out_z_cis, out_z_cis_trans, out_z_cis_dist, out_nge_tr, out_nge_dist, n_dist.astype(np.int32), out_m1_tr, out_m1_dist


def link_enhancers_to_genes(
    dataset: ChromatinDataset,
    tss_df: pd.DataFrame,
    rna_counts: Optional[sp.spmatrix] = None,
    rna_gene_names: Optional[Sequence[str]] = None,
    rna_barcodes: Optional[Sequence[str]] = None,
    elements_df: Optional[pd.DataFrame] = None,
    embedding: Optional[object] = None,
    max_cis_bp: int = 1_000_000,
    n_trans_per_gene: int = 5000,  # retained for API backward compatibility (v0.8.0 scores all trans deterministically)
    alpha: float = 0.05,
    seed: int = 0,
) -> pd.DataFrame:
    """Unsmoothed, depth-, GC-, and copy-number-controlled cross-modal enhancer-to-gene cis-linking.

    Decomposes technical-orthogonalized chromatin-expression coupling into cell-state manifold correlation
    on U_Z and saddlepoint conditional Poisson deviance within cell states weighted by one-sided positive-tail
    trans-null inverse-variance SNR (shrinking smoothly to 50/50 on pure nulls), retains all positive cis
    candidates (z > 0) for genes passing exact linear-algebra covariate-DOF identifiability
    (``nnz > p_depth``, with constant genes removed by ``r_var >= 1e-12``), calibrates deterministically per gene against BOTH all
    trans-chromosomal elements AND same-chromosome beyond-window distal elements (|d| > max_cis_bp;
    eliminates whole-chromosome and arm-level copy-number false positives, though narrow focal amplicons
    spanning a few megabases within a single cis window can still produce localized calls), applies
    m_g-weighted super-uniform pooled tail refinement, 1,000-bin-per-log-unit leave-one-chromosome-out log(d)
    Fisher-excess PAVA prior odds, and local per-segment scan-guarded Grenander monotone local FDR + Bayes posterior.
    """
    del n_trans_per_gene, seed  # Deterministic all-trans + distal calibration requires zero random sampling
    X_in = dataset.X_leaf
    is_store = isinstance(X_in, CompactChromatinStore)
    n_cells, n_leaves = X_in.shape
    if n_cells < 10 or len(tss_df) == 0:
        return pd.DataFrame(columns=_EMPTY_LINK_COLS)

    # 1. Fit per-cell Stieltjes degree-3 GC tilts in one consistent coordinate basis
    eta, _, _, _, _ = fit_cell_gc_tilts(dataset, use_huber_background=True)
    inv_fano_lk = 1.0 / max(float(getattr(dataset, "count_fano_scale", 1.0)), 1.0)
    cell_depth_full = np.asarray(X_in.sum(axis=1)).ravel().astype(np.float64) * inv_fano_lk

    # 2. Build element matrix X_el (user elements_df or identifiable genomic leaves, zero median cliff!)
    if elements_df is not None and len(elements_df) > 0:
        chr_to_cid = {c: i for i, c in enumerate(dataset.chroms)}
        rows_m, cols_m = [], []
        el_cids, el_st, el_en = [], [], []
        chr_leaves = {}
        for cid in range(len(dataset.chroms)):
            lidx = np.flatnonzero(dataset.leaf_chrom_idx == cid)
            if lidx.size > 0:
                st_c = dataset.leaf_start_bp[lidx].astype(np.int64)
                ord_c = np.argsort(st_c, kind="stable")
                lidx = lidx[ord_c]
                st_c = st_c[ord_c]
                en_c = st_c + dataset.leaf_width_bp[lidx].astype(np.int64)
                chr_leaves[cid] = (lidx, st_c, en_c, np.maximum.accumulate(en_c), bool(np.all(en_c > st_c)))

        for row in elements_df.itertuples(index=False):
            ch = str(row.chrom)
            if ch not in chr_to_cid or chr_to_cid[ch] not in chr_leaves:
                continue
            cid = chr_to_cid[ch]
            lidx, st_c, en_c, pmax_e, all_pos = chr_leaves[cid]
            st_q = int(row.start)
            i0 = int(np.searchsorted(pmax_e, st_q, side="right"))
            i1 = int(np.searchsorted(st_c, int(row.end), side="left"))
            if i1 <= i0:
                continue
            iv = lidx[i0:i1] if (all_pos and int(st_c[i0]) >= st_q) else lidx[i0 + np.flatnonzero(en_c[i0:i1] > st_q)]
            if iv.size == 0:
                continue
            eid = len(el_cids)
            el_cids.append(cid)
            el_st.append(st_q)
            el_en.append(int(row.end))
            rows_m.append(iv.astype(np.int32))
            cols_m.append(np.full(iv.size, eid, dtype=np.int32))
        if not el_cids:
            return pd.DataFrame(columns=_EMPTY_LINK_COLS)
        M_el = sp.csc_matrix(
            (np.full(sum(r.size for r in rows_m), np.float32(inv_fano_lk), dtype=np.float32),
             (np.concatenate(rows_m), np.concatenate(cols_m))),
            shape=(n_leaves, len(el_cids)),
        )
        if is_store:
            X_el = sp.vstack([(Xc @ M_el).tocsc() for _, _, Xc in X_in.iter_row_chunks(32768, dtype=np.float32)], format="csc")
        else:
            X_el = (X_in @ M_el).tocsc()
        el_cids = np.array(el_cids, dtype=np.int32)
        el_st = np.array(el_st, dtype=np.int64)
        el_en = np.array(el_en, dtype=np.int64)
    else:
        if is_store:
            col_nnz = np.zeros(n_leaves, dtype=np.int64)
            for _, _, Xc in X_in.iter_row_chunks(32768, dtype=np.float32):
                if Xc.nnz > 0:
                    col_nnz += np.bincount(Xc.indices[Xc.data > 0], minlength=n_leaves)
        else:
            X_csr_tmp = X_in.tocsr() if not sp.isspmatrix_csr(X_in) else X_in
            col_nnz = np.bincount(X_csr_tmp.indices[X_csr_tmp.data > 0], minlength=n_leaves)
        active = (col_nnz >= 2) & (col_nnz <= max(2, n_cells - 2))
        if int(np.count_nonzero(active)) < 5:
            active = col_nnz >= 1
        sel = np.flatnonzero(active)
        if sel.size == 0:
            return pd.DataFrame(columns=_EMPTY_LINK_COLS)
        X_el = (X_in.tocsc_cols(sel) if is_store else X_in[:, sel].tocsc()).astype(np.float32)
        if inv_fano_lk < 1.0 - 1e-9 and X_el.nnz > 0:
            X_el = X_el.copy()
            X_el.data *= np.float32(inv_fano_lk)
        el_cids = dataset.leaf_chrom_idx[sel].astype(np.int32)
        el_st = dataset.leaf_start_bp[sel].astype(np.int64)
        el_en = el_st + dataset.leaf_width_bp[sel].astype(np.int64)

    n_el = X_el.shape[1]
    if n_el < 5:
        return pd.DataFrame(columns=_EMPTY_LINK_COLS)

    el_mid = el_st + ((el_en - el_st) >> 1)
    ord_el = np.lexsort((el_en, el_st, el_mid, el_cids))
    X_el = X_el[:, ord_el].tocsc()
    el_cids = el_cids[ord_el]
    el_st = el_st[ord_el]
    el_en = el_en[ord_el]
    el_mid = el_mid[ord_el]

    # 3. Prepare raw unsmoothed gene expression Y — keeping ALL distinct alternative TSSs per gene!
    chr_to_cid = {c: i for i, c in enumerate(dataset.chroms)}
    atac_only = (rna_counts is None)
    if not atac_only:
        if rna_gene_names is None:
            raise ValueError("rna_gene_names must be provided when rna_counts is supplied.")
        Y_csc = sp.csc_matrix(rna_counts, dtype=np.float32)
        if rna_barcodes is not None:
            rb_map = {str(b): i for i, b in enumerate(rna_barcodes)}
            idx_align = [rb_map.get(str(b), -1) for b in dataset.barcodes]
            if any(i < 0 for i in idx_align):
                n_miss = sum(1 for i in idx_align if i < 0)
                raise ValueError(f"rna_barcodes is missing {n_miss} of {n_cells} dataset barcodes.")
            Y_csc = Y_csc.tocsr()[idx_align, :].tocsc()
        elif Y_csc.shape[0] != n_cells:
            raise ValueError(f"rna_counts has {Y_csc.shape[0]} rows, expected {n_cells} cells.")
        g2cols: Dict[str, List[int]] = {}
        for i_g, g_sym in enumerate(rna_gene_names):
            g2cols.setdefault(str(g_sym), []).append(i_g)
        rna_depth = np.asarray(Y_csc.astype(np.float64).sum(axis=1)).ravel()
        seen_gtss: set[Tuple[str, int, int]] = set()
        valid_genes: List[Tuple[str, int, int, List[int]]] = []
        for row in tss_df.itertuples(index=False):
            gn = str(row.gene_name)
            ch = str(row.chrom)
            if gn in g2cols and ch in chr_to_cid:
                key_gct = (gn, chr_to_cid[ch], int(row.tss))
                if key_gct not in seen_gtss:
                    seen_gtss.add(key_gct)
                    valid_genes.append((gn, key_gct[1], key_gct[2], g2cols[gn]))
    else:
        chr_l = {}
        for cid in range(len(dataset.chroms)):
            lidx = np.flatnonzero(dataset.leaf_chrom_idx == cid)
            if lidx.size > 0:
                st_c = dataset.leaf_start_bp[lidx].astype(np.int64)
                ord_c = np.argsort(st_c, kind="stable")
                lidx = lidx[ord_c]
                st_c = st_c[ord_c]
                en_c = st_c + dataset.leaf_width_bp[lidx].astype(np.int64)
                chr_l[cid] = (lidx, st_c, en_c, np.maximum.accumulate(en_c), bool(np.all(en_c > st_c)))

        seen_gtss_a: set[Tuple[str, int, int]] = set()
        for row in tss_df.itertuples(index=False):
            ch = str(row.chrom)
            if ch in chr_to_cid and chr_to_cid[ch] in chr_l:
                seen_gtss_a.add((str(row.gene_name), chr_to_cid[ch], int(row.tss)))

        rows_t, cols_t = [], []
        cand_genes = []
        for gn, cid, tpos in sorted(seen_gtss_a, key=lambda kv: (kv[1], kv[2], kv[0])):
            lidx, st_c, en_c, pmax_e, all_pos = chr_l[cid]
            lo = tpos - 1000
            i0 = int(np.searchsorted(pmax_e, lo, side="right"))
            i1 = int(np.searchsorted(st_c, tpos + 1000, side="left"))
            if i1 <= i0:
                continue
            iv = lidx[i0:i1] if (all_pos and int(st_c[i0]) >= lo) else lidx[i0 + np.flatnonzero(en_c[i0:i1] > lo)]
            if iv.size == 0:
                continue
            gid = len(cand_genes)
            cand_genes.append((gn, cid, tpos, [gid]))
            rows_t.append(iv.astype(np.int32))
            cols_t.append(np.full(iv.size, gid, dtype=np.int32))
        if not cand_genes:
            return pd.DataFrame(columns=_EMPTY_LINK_COLS)
        M_tss = sp.csc_matrix(
            (np.full(sum(r.size for r in rows_t), np.float32(inv_fano_lk), dtype=np.float32),
             (np.concatenate(rows_t), np.concatenate(cols_t))),
            shape=(n_leaves, len(cand_genes)),
            dtype=np.float32,
        )
        if is_store:
            Y_csc = sp.vstack([(Xc @ M_tss).tocsc() for _, _, Xc in X_in.iter_row_chunks(32768, dtype=np.float32)], format="csc")
        else:
            Y_csc = (X_in @ M_tss).tocsc()
        g_nnz = np.diff(Y_csc.indptr)
        valid_genes = [g for g in cand_genes if int(g_nnz[g[3][0]]) >= 2]
        rna_depth = cell_depth_full

    if not valid_genes:
        return pd.DataFrame(columns=_EMPTY_LINK_COLS)

    el_chr_bounds: Dict[int, Tuple[int, int]] = {}
    for cid in range(len(dataset.chroms)):
        lo = int(np.searchsorted(el_cids, cid, side="left"))
        hi = int(np.searchsorted(el_cids, cid, side="right"))
        if hi > lo:
            el_chr_bounds[cid] = (lo, hi)
    if len(el_chr_bounds) < 2:
        return pd.DataFrame(columns=_EMPTY_LINK_COLS)

    # 4. Build binary element-by-cell CSR (stripping explicit stored zeros/non-positives per PR #14!) + Q_tech + U_Z
    if X_el.nnz > 0 and not X_el.has_canonical_format:
        X_el_canon = X_el.copy()
        X_el_canon.sum_duplicates()
        B_csr = (X_el_canon > 0).T.tocsr().astype(np.float32)
        del X_el_canon
    else:
        B_csr = (X_el > 0).T.tocsr().astype(np.float32)
    del X_el
    B_csr.eliminate_zeros()
    B_csr.sort_indices()
    indptr64 = np.ascontiguousarray(B_csr.indptr, dtype=np.int64)
    indices32 = np.ascontiguousarray(B_csr.indices, dtype=np.int32)

    poly_deg = min(4, max(1, n_cells // 40))
    pa = _poly_columns(np.log1p(np.maximum(cell_depth_full, 0.0)), poly_deg)
    rna_poly_deg = min(poly_deg, max(1, int(Y_csc.shape[1]) - 1))
    pr = _poly_columns(np.log1p(np.maximum(rna_depth, 0.0)), rna_poly_deg) if not atac_only else np.zeros((n_cells, 0), dtype=np.float64)
    tech_blocks = [np.ones((n_cells, 1), dtype=np.float64), eta.astype(np.float64), pa, pr]
    if pa.shape[1] > 0 and pr.shape[1] > 0:
        tech_blocks.append(pa[:, :1] * pr[:, :1])
    D_tech = np.hstack(tech_blocks)
    if D_tech.shape[1] < n_cells - 2:
        U_t, s_t, _ = np.linalg.svd(D_tech, full_matrices=False)
        s_cut_t = 1e-10 * max(float(s_t[0]) if s_t.size else 0.0, 1e-12)
        Q_tech = np.ascontiguousarray(U_t[:, s_t > s_cut_t], dtype=np.float64)
    else:
        Q_tech = np.ones((n_cells, 1), dtype=np.float64) / np.sqrt(float(n_cells))

    U_Z = np.zeros((n_cells, 0), dtype=np.float64)
    if embedding is not None:
        Z_bio = embedding.embedding if hasattr(embedding, "embedding") else np.asarray(embedding)
        Z_bio = np.asarray(Z_bio, dtype=np.float64)
        if Z_bio.ndim == 2 and Z_bio.shape[0] == n_cells and Z_bio.shape[1] > 0:
            Z_res = Z_bio - Q_tech @ (Q_tech.T @ Z_bio)
            z_std = np.std(Z_res, axis=0)
            keep_z = np.isfinite(z_std) & (z_std > 1e-10)
            if np.any(keep_z) and (Q_tech.shape[1] + int(np.count_nonzero(keep_z))) < n_cells - 2:
                U_m, s_m, _ = np.linalg.svd(Z_res[:, keep_z], full_matrices=False)
                s_cut_m = 1e-8 * max(float(s_m[0]) if s_m.size else 0.0, 1e-12)
                U_Z = np.ascontiguousarray(U_m[:, s_m > s_cut_m], dtype=np.float64)

    # Exact linear-algebra depth-basis rank p_depth (degrades smoothly to 1 on equal-depth L_i == const!)
    D_depth_rna = np.hstack([np.ones((n_cells, 1), dtype=np.float64), pa if atac_only else pr])
    if D_depth_rna.shape[1] < n_cells - 2:
        _, s_dr, _ = np.linalg.svd(D_depth_rna, full_matrices=False)
        p_depth = max(1, int(np.count_nonzero(s_dr > 1e-10 * max(float(s_dr[0]) if s_dr.size else 0.0, 1e-12))))
    else:
        p_depth = 1

    K_man = int(U_Z.shape[1])
    Q_full = np.hstack([Q_tech, U_Z]) if K_man > 0 else Q_tech

    # Compute UB_norm in float64 in bounded element chunks (zero giant temporaries on 2.38M raw bins!)
    if K_man > 0:
        UB_norm = np.empty((n_el, K_man), dtype=np.float64)
        for e0 in range(0, n_el, 65536):
            e1 = min(n_el, e0 + 65536)
            blk = np.asarray(B_csr[e0:e1].astype(np.float64) @ U_Z, dtype=np.float64)
            blk /= np.sqrt(np.maximum(np.sum(blk * blk, axis=1), 1e-24))[:, None]
            UB_norm[e0:e1] = blk
        UB_norm = np.ascontiguousarray(UB_norm, dtype=np.float64)
    else:
        UB_norm = np.zeros((0, 0), dtype=np.float64)

    n_chroms = len(dataset.chroms)
    n_ld_hist = int(math.ceil(math.log1p(float(max_cis_bp)) * 1000.0)) + 2
    tot_cnt_ld = np.zeros(n_ld_hist, dtype=np.int64)
    neg_chr_sparse: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    chr_cand_span: Dict[int, Tuple[int, int]] = {}
    n_total_cis_tested = 0

    pos_rd = rna_depth[rna_depth > 0.0]
    med_rna_d = float(np.median(pos_rd)) if pos_rd.size > 0 else 1.0
    inv_rna_d = med_rna_d / np.maximum(rna_depth, 1.0)
    lh_lk = np.asarray(dataset.physics.len_hist, dtype=np.float64)
    if lh_lk.size > 1 and float(lh_lk.sum()) > 0.0:
        q99_fl = int(np.searchsorted(np.cumsum(lh_lk) / float(lh_lk.sum()), 0.99))
        atac_self_buf_bp = max(1000, q99_fl)
    else:
        atac_self_buf_bp = 1000

    valid_genes = sorted(valid_genes, key=lambda g: (g[1], g[2], g[0]))
    genes_by_chr: Dict[int, List[Tuple[str, int, List[int], int, int, np.ndarray]]] = {}
    for g_name, g_cid, g_tss, g_cols in valid_genes:
        if g_cid not in el_chr_bounds:
            continue
        c_lo, c_hi = el_chr_bounds[g_cid]
        if (n_el - (c_hi - c_lo)) < 5:
            continue
        i0 = c_lo + int(np.searchsorted(el_mid[c_lo:c_hi], g_tss - max_cis_bp, side="left"))
        i1 = c_lo + int(np.searchsorted(el_mid[c_lo:c_hi], g_tss + max_cis_bp, side="right"))
        if i1 <= i0:
            continue
        cis_e = np.arange(i0, i1, dtype=np.int32)
        if atac_only:
            not_self = (el_en[cis_e] <= g_tss - atac_self_buf_bp) | (el_st[cis_e] >= g_tss + atac_self_buf_bp)
            cis_e = cis_e[not_self]
            if cis_e.size == 0:
                continue
        # Record window offsets [i0 - c_lo, i1 - c_lo) inside chr_el for exact same-chr distal null!
        genes_by_chr.setdefault(g_cid, []).append((g_name, g_tss, g_cols, i0 - c_lo, i1 - c_lo, cis_e))

    if not genes_by_chr:
        return pd.DataFrame(columns=_EMPTY_LINK_COLS)

    # Data-driven 1-sided positive-tail trans-null inverse-variance SNR weights (retires fixed 50/50 split!)
    # Measures E[max(z_k, 0)^2] on cis vs deterministic strided trans probe; James-Stein shrunk smoothly to (sqrt(0.5), sqrt(0.5)) on nulls!
    all_idx = np.arange(n_el, dtype=np.int32)
    wst_glob = math.sqrt(0.5) if K_man > 0 else 0.0
    wwit_glob = math.sqrt(0.5) if K_man > 0 else 1.0
    if K_man > 0:
        n_probe = min(2000, n_el)
        el_probe = np.linspace(0, n_el - 1, n_probe, dtype=np.int32)
        B_probe = B_csr[el_probe]
        st_cis_s2 = st_cis_n = st_tr_s2 = st_tr_n = 0.0
        wt_cis_s2 = wt_cis_n = wt_tr_s2 = wt_tr_n = 0.0
        chr_r_st: List[float] = []
        chr_r_wt: List[float] = []
        sqrt_kman = math.sqrt(float(K_man))
        for g_cid_s, chr_genes_s in sorted(genes_by_chr.items()):
            c_lo_s, c_hi_s = el_chr_bounds[g_cid_s]
            m_tr_p = (el_probe < c_lo_s) | (el_probe >= c_hi_s)
            n_p_tr = int(np.count_nonzero(m_tr_p))
            if n_p_tr < 5:
                continue
            Bp_tr = B_probe[m_tr_p]
            UB_tr_p = UB_norm[el_probe[m_tr_p]]
            c_st_c2 = c_st_cn = c_st_t2 = c_st_tn = 0.0
            c_wt_c2 = c_wt_cn = c_wt_t2 = c_wt_tn = 0.0
            for ts_s in range(0, len(chr_genes_s), _GENE_TILE):
                tg_s = chr_genes_s[ts_s : ts_s + _GENE_TILE]
                fc_s = [it[2][0] for it in tg_s]
                Yr_s = Y_csc[:, fc_s].toarray().astype(np.float64)
                for ii_s, it_s in enumerate(tg_s):
                    if len(it_s[2]) > 1:
                        Yr_s[:, ii_s] = np.asarray(Y_csc[:, it_s[2]].astype(np.float64).sum(axis=1)).ravel()
                nnz_s = np.count_nonzero(Yr_s > 0.0, axis=0)
                ok_s = np.flatnonzero(nnz_s > p_depth)
                if ok_s.size == 0:
                    continue
                Ys = np.log1p(np.maximum(Yr_s[:, ok_s], 0.0) * inv_rna_d[:, None])
                ks = [tg_s[int(k)] for k in ok_s]
                Ms = np.maximum(Q_full @ (Q_full.T @ Ys), 1e-6)
                rv_s = np.sum((Ys - Ms) ** 2, axis=0)
                okv_s = np.flatnonzero(rv_s >= 1e-12)
                if okv_s.size == 0:
                    continue
                if okv_s.size < Ys.shape[1]:
                    Ys = Ys[:, okv_s]; Ms = Ms[:, okv_s]; rv_s = rv_s[okv_s]; ks = [ks[int(k)] for k in okv_s]
                pi_s = 1.0 / np.sqrt(np.maximum(rv_s / np.maximum(Ms.sum(axis=0), 1e-12), 1e-12))
                UG_s = U_Z.T @ Ys
                UGn_s = (UG_s / np.sqrt(np.maximum(np.sum(UG_s * UG_s, axis=0), 1e-24))[None, :]).T
                z_tr_s = np.maximum(sqrt_kman * (UB_tr_p @ UGn_s.T), 0.0)
                c_st_t2 += float(np.sum(z_tr_s * z_tr_s)); c_st_tn += float(z_tr_s.size)
                z_tr_w = np.maximum(_signed_pois_glr(Bp_tr @ Ys, np.maximum(Bp_tr @ Ms, 1e-12)) * pi_s[None, :], 0.0)
                c_wt_t2 += float(np.sum(z_tr_w * z_tr_w)); c_wt_tn += float(z_tr_w.size)
                for jk_s, it_s in enumerate(ks):
                    ce_s = it_s[5]
                    z_sc = np.maximum(sqrt_kman * (UB_norm[ce_s] @ UGn_s[jk_s]), 0.0)
                    c_st_c2 += float(np.dot(z_sc, z_sc)); c_st_cn += float(ce_s.size)
                    z_wc = np.maximum(_signed_pois_glr(B_csr[ce_s] @ Ys[:, jk_s], np.maximum(B_csr[ce_s] @ Ms[:, jk_s], 1e-12)) * pi_s[jk_s], 0.0)
                    c_wt_c2 += float(np.dot(z_wc, z_wc)); c_wt_cn += float(ce_s.size)
            st_cis_s2 += c_st_c2; st_cis_n += c_st_cn; st_tr_s2 += c_st_t2; st_tr_n += c_st_tn
            wt_cis_s2 += c_wt_c2; wt_cis_n += c_wt_cn; wt_tr_s2 += c_wt_t2; wt_tr_n += c_wt_tn
            if c_st_cn > 0.0 and c_st_t2 > 0.0 and c_st_tn > 0.0:
                chr_r_st.append((c_st_c2 / c_st_cn) / (c_st_t2 / c_st_tn) - 1.0)
            if c_wt_cn > 0.0 and c_wt_t2 > 0.0 and c_wt_tn > 0.0:
                chr_r_wt.append((c_wt_c2 / c_wt_cn) / (c_wt_t2 / c_wt_tn) - 1.0)
        del B_probe, el_probe
        v_st_c = st_cis_s2 / max(st_cis_n, 1.0); v_st_t = st_tr_s2 / max(st_tr_n, 1.0)
        v_wt_c = wt_cis_s2 / max(wt_cis_n, 1.0); v_wt_t = wt_tr_s2 / max(wt_tr_n, 1.0)
        se_st_pair = math.sqrt(5.0 / max(st_cis_n, 1.0) + 5.0 / max(st_tr_n, 1.0))
        se_wt_pair = math.sqrt(5.0 / max(wt_cis_n, 1.0) + 5.0 / max(wt_tr_n, 1.0))
        se_st_chr = float(np.std(chr_r_st, ddof=1) / math.sqrt(len(chr_r_st))) if len(chr_r_st) >= 2 else se_st_pair
        se_wt_chr = float(np.std(chr_r_wt, ddof=1) / math.sqrt(len(chr_r_wt))) if len(chr_r_wt) >= 2 else se_wt_pair
        se_st = max(se_st_pair, se_st_chr)
        se_wt = max(se_wt_pair, se_wt_chr)
        # Exact C^2-smooth, zero-multiplier positive-part James-Stein excess SNR weighting:
        # E_k = delta_k^3 / (delta_k^2 + se_k^2); equilibrates continuously to (sqrt(0.5), sqrt(0.5)) at delta -> 0.
        d_st = max(0.0, v_st_c / max(v_st_t, 1e-12) - 1.0)
        d_wt = max(0.0, v_wt_c / max(v_wt_t, 1e-12) - 1.0)
        e_st = (d_st * d_st * d_st) / max(d_st * d_st + se_st * se_st, 1e-30)
        e_wt = (d_wt * d_wt * d_wt) / max(d_wt * d_wt + se_wt * se_wt, 1e-30)
        s_ref = max(0.5 * (se_st + se_wt), 1e-12)
        wst_glob = math.sqrt((s_ref + e_st) / (2.0 * s_ref + e_st + e_wt))
        wwit_glob = math.sqrt((s_ref + e_wt) / (2.0 * s_ref + e_st + e_wt))

    gene_vocab: List[str] = []
    gene_vocab_map: Dict[str, int] = {}
    cand_gid: List[np.ndarray] = []
    cand_e: List[np.ndarray] = []
    cand_d: List[np.ndarray] = []
    cand_z: List[np.ndarray] = []
    cand_ptr_raw: List[np.ndarray] = []
    cand_pdist_gate: List[np.ndarray] = []
    cand_cid: List[np.ndarray] = []
    beat_idx_chunks: List[np.ndarray] = []
    beat_zt_chunks: List[np.ndarray] = []
    beat_mg_chunks: List[np.ndarray] = []
    n_cand_running = 0
    pool_tail_hist = np.zeros(65536, dtype=np.int64)
    pool_trans_tot = 0

    lib = get_native_lib()
    use_native = (lib is not None and hasattr(lib, "intaglio_link_chr_alltrans"))
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_f64_p = ctypes.POINTER(ctypes.c_double)

    for g_cid, chr_genes in sorted(genes_by_chr.items()):
        c_cand_start = n_cand_running
        c_neg_chunks: List[np.ndarray] = []
        c_lo, c_hi = el_chr_bounds[g_cid]
        chr_el = np.ascontiguousarray(all_idx[c_lo:c_hi], dtype=np.int32)
        tr_all = np.ascontiguousarray(all_idx[(all_idx < c_lo) | (all_idx >= c_hi)], dtype=np.int32)
        n_chr_el = int(chr_el.size)
        n_tr = int(tr_all.size)
        if n_tr < 5 or n_chr_el == 0:
            continue
        n_tr_f = float(n_tr)

        for tile_start in range(0, len(chr_genes), _GENE_TILE):
            tile_genes = chr_genes[tile_start : tile_start + _GENE_TILE]
            first_cols = [it[2][0] for it in tile_genes]
            Y_raw = Y_csc[:, first_cols].toarray().astype(np.float64)
            for idx_g, it in enumerate(tile_genes):
                if len(it[2]) > 1:
                    Y_raw[:, idx_g] = np.asarray(Y_csc[:, it[2]].astype(np.float64).sum(axis=1)).ravel()
            nnz_g = np.count_nonzero(Y_raw > 0.0, axis=0)
            ok_g = np.flatnonzero(nnz_g > p_depth)
            if ok_g.size == 0:
                continue

            Y = np.log1p(np.maximum(Y_raw[:, ok_g], 0.0) * inv_rna_d[:, None])
            keep = [tile_genes[int(k)] for k in ok_g]
            Mu = np.maximum(Q_full @ (Q_full.T @ Y), 1e-6)
            r_var = np.sum((Y - Mu) ** 2, axis=0)
            ok_v = np.flatnonzero(r_var >= 1e-12)
            if ok_v.size == 0:
                continue
            if ok_v.size < Y.shape[1]:
                Y = Y[:, ok_v]
                Mu = Mu[:, ok_v]
                r_var = r_var[ok_v]
                keep = [keep[int(k)] for k in ok_v]

            G_b = int(Y.shape[1])
            phi_inv = np.ascontiguousarray(1.0 / np.sqrt(np.maximum(r_var / np.maximum(Mu.sum(axis=0), 1e-12), 1e-12)), dtype=np.float64)

            if K_man > 0:
                UG = U_Z.T @ Y
                UG_norm = np.ascontiguousarray((UG / np.sqrt(np.maximum(np.sum(UG * UG, axis=0), 1e-24))[None, :]).T, dtype=np.float64)
                wst_v = np.full(G_b, wst_glob, dtype=np.float64)
                wwit_v = np.full(G_b, wwit_glob, dtype=np.float64)
            else:
                UG_norm = np.zeros((0, 0), dtype=np.float64)
                wst_v = np.zeros(G_b, dtype=np.float64)
                wwit_v = np.ones(G_b, dtype=np.float64)

            gene_cis_lo = np.ascontiguousarray([it[3] for it in keep], dtype=np.int32)
            gene_cis_hi = np.ascontiguousarray([it[4] for it in keep], dtype=np.int32)
            loc_list = [(it[5] - c_lo).astype(np.int32) for it in keep]
            gene_cis_ptr = np.zeros(G_b + 1, dtype=np.int32)
            gene_cis_ptr[1:] = np.cumsum([lc.size for lc in loc_list], dtype=np.int32)
            gene_cis_loc = np.ascontiguousarray(np.concatenate(loc_list), dtype=np.int32)
            n_cis_tot = int(gene_cis_loc.size)

            if use_native:
                Y_c = np.ascontiguousarray(Y, dtype=np.float64)
                Mu_c = np.ascontiguousarray(Mu, dtype=np.float64)
                out_z_cis = np.empty(n_cis_tot, dtype=np.float64)
                out_z_cis_trans = np.empty(n_cis_tot, dtype=np.float64)
                out_z_cis_dist = np.empty(n_cis_tot, dtype=np.float64)
                out_nge_tr = np.empty(n_cis_tot, dtype=np.float64)
                out_nge_dist = np.empty(n_cis_tot, dtype=np.float64)
                out_n_dist = np.empty(G_b, dtype=np.int32)
                out_m1_tr = np.empty(G_b, dtype=np.float64)
                out_m1_dist = np.empty(G_b, dtype=np.float64)
                ug_ptr = UG_norm.ctypes.data_as(c_f64_p) if K_man > 0 else ctypes.cast(0, c_f64_p)
                ub_ptr = UB_norm.ctypes.data_as(c_f64_p) if K_man > 0 else ctypes.cast(0, c_f64_p)
                lib.intaglio_link_chr_alltrans(
                    indptr64.ctypes.data_as(c_i64_p),
                    indices32.ctypes.data_as(c_i32_p),
                    chr_el.ctypes.data_as(c_i32_p),
                    ctypes.c_int32(n_chr_el),
                    tr_all.ctypes.data_as(c_i32_p),
                    ctypes.c_int32(n_tr),
                    ctypes.c_int32(n_cells),
                    ctypes.c_int32(G_b),
                    Y_c.ctypes.data_as(c_f64_p),
                    Mu_c.ctypes.data_as(c_f64_p),
                    phi_inv.ctypes.data_as(c_f64_p),
                    ug_ptr,
                    ub_ptr,
                    ctypes.c_int32(K_man),
                    wst_v.ctypes.data_as(c_f64_p),
                    wwit_v.ctypes.data_as(c_f64_p),
                    ctypes.c_double(0.0),
                    gene_cis_lo.ctypes.data_as(c_i32_p),
                    gene_cis_hi.ctypes.data_as(c_i32_p),
                    gene_cis_ptr.ctypes.data_as(c_i32_p),
                    gene_cis_loc.ctypes.data_as(c_i32_p),
                    out_z_cis.ctypes.data_as(c_f64_p),
                    out_z_cis_trans.ctypes.data_as(c_f64_p),
                    out_z_cis_dist.ctypes.data_as(c_f64_p),
                    out_nge_tr.ctypes.data_as(c_f64_p),
                    out_nge_dist.ctypes.data_as(c_f64_p),
                    out_n_dist.ctypes.data_as(c_i32_p),
                    out_m1_tr.ctypes.data_as(c_f64_p),
                    out_m1_dist.ctypes.data_as(c_f64_p),
                    pool_tail_hist.ctypes.data_as(c_i64_p),
                )
            else:
                (
                    out_z_cis, out_z_cis_trans, out_z_cis_dist,
                    out_nge_tr, out_nge_dist, out_n_dist,
                    out_m1_tr, out_m1_dist,
                ) = _eval_gene_tile_python_f64(
                    B_csr, chr_el, tr_all, Y, Mu, phi_inv, UG_norm, UB_norm, K_man,
                    wst_v, wwit_v, 0.0, gene_cis_lo, gene_cis_hi, gene_cis_ptr, gene_cis_loc,
                    pool_tail_hist,
                )

            # Collect genes in this batch with any candidate beating that gene's OWN trans or distal max
            # for exact per-gene GPD (PWM, xi >= 0) upper-tail evaluation (zero cross-gene pool_tail_hist deflation!).
            beat_tr_genes: List[int] = []
            for j in range(len(keep)):
                p0_g, p1_g = int(gene_cis_ptr[j]), int(gene_cis_ptr[j + 1])
                zc_j = out_z_cis[p0_g:p1_g]
                zct_j = out_z_cis_trans[p0_g:p1_g]
                pm_j = zc_j > 0.0
                if np.any(pm_j) and np.any((out_nge_tr[p0_g:p1_g][pm_j] == 0.0) & (zct_j[pm_j] > float(out_m1_tr[j]))):
                    beat_tr_genes.append(j)

            per_gene_tr_tail: Dict[int, np.ndarray] = {}
            if beat_tr_genes and n_tr >= 25:
                k_tail = min(250, max(20, int(0.10 * n_tr)))
                jb_arr = np.asarray(beat_tr_genes, dtype=np.int64)
                Yb = Y[:, jb_arr]; Mub = Mu[:, jb_arr]; phib = phi_inv[jb_arr]
                YM_b = np.hstack([Yb, Mub])
                Gb = jb_arr.size
                has_st_b = K_man > 0 and UG_norm.shape[0] > 0
                UG_b = UG_norm[jb_arr] if has_st_b else None
                wst_b = wst_v[jb_arr]; wwit_b = wwit_v[jb_arr]
                # Exact moments of trans null for jb_arr (2 streaming passes over tr_all, tiny Gb columns)
                sw = np.zeros(Gb, dtype=np.float64); sw2 = np.zeros(Gb, dtype=np.float64)
                ss = np.zeros(Gb, dtype=np.float64); ss2 = np.zeros(Gb, dtype=np.float64)
                st_tile = 4096
                for t0_b in range(0, n_tr, st_tile):
                    t1_b = min(n_tr, t0_b + st_tile)
                    sel_b = tr_all[t0_b:t1_b]
                    ke_b = np.asarray(B_csr[sel_b].astype(np.float64) @ YM_b, dtype=np.float64)
                    zw_b = _signed_pois_glr(ke_b[:, :Gb], ke_b[:, Gb:]) * phib[None, :]
                    sw += zw_b.sum(axis=0); sw2 += np.sum(zw_b * zw_b, axis=0)
                    if has_st_b:
                        cs_b = UB_norm[sel_b] @ UG_b.T
                        ss += cs_b.sum(axis=0); ss2 += np.sum(cs_b * cs_b, axis=0)
                mw_b = sw / n_tr_f
                vw_b = sw2 / n_tr_f - mw_b * mw_b
                inv_sdw_b = 1.0 / np.where(vw_b > 1.0, np.sqrt(np.maximum(vw_b, 0.0)), 1.0)
                ms_b = ss / n_tr_f
                vs_b = ss2 / n_tr_f - ms_b * ms_b
                inv_sds_b = 1.0 / np.where(vs_b > 1e-24, np.sqrt(np.maximum(vs_b, 0.0)), 1e-12)
                top_bufs = [np.empty(0, dtype=np.float64) for _ in range(Gb)]
                for t0_b in range(0, n_tr, st_tile):
                    t1_b = min(n_tr, t0_b + st_tile)
                    sel_b = tr_all[t0_b:t1_b]
                    ke_b = np.asarray(B_csr[sel_b].astype(np.float64) @ YM_b, dtype=np.float64)
                    zw_b = (_signed_pois_glr(ke_b[:, :Gb], ke_b[:, Gb:]) * phib[None, :] - mw_b[None, :]) * inv_sdw_b[None, :]
                    if has_st_b:
                        cs_b = ((UB_norm[sel_b] @ UG_b.T) - ms_b[None, :]) * inv_sds_b[None, :]
                        Zt_b = wst_b[None, :] * cs_b + wwit_b[None, :] * zw_b
                    else:
                        Zt_b = zw_b
                    for k_loc in range(Gb):
                        vj = Zt_b[:, k_loc]
                        vj = vj[np.isfinite(vj)]
                        if vj.size == 0:
                            continue
                        comb = vj if top_bufs[k_loc].size == 0 else np.concatenate([top_bufs[k_loc], vj])
                        if comb.size > k_tail:
                            comb = np.partition(comb, comb.size - k_tail)[-k_tail:]
                        top_bufs[k_loc] = comb
                for k_loc, j_orig in enumerate(beat_tr_genes):
                    per_gene_tr_tail[j_orig] = top_bufs[k_loc]

            for j, (gn, tpos, _, _, _, cis_e) in enumerate(keep):
                m_g = int(cis_e.size)
                pool_trans_tot += m_g * n_tr
                nd_j = int(out_n_dist[j])
                p0_g, p1_g = int(gene_cis_ptr[j]), int(gene_cis_ptr[j + 1])
                zc = out_z_cis[p0_g:p1_g]
                d = np.abs(el_mid[cis_e] - tpos)
                n_total_cis_tested += m_g
                pm = zc > 0.0
                if not np.all(pm):
                    d_nb = np.clip((np.log1p(d[~pm].astype(np.float64)) * 1000.0).astype(np.int32), 0, n_ld_hist - 1)
                    c_neg_chunks.append(d_nb)
                if np.any(pm):
                    n_p = int(pm.sum())
                    gid_v = gene_vocab_map.get(gn)
                    if gid_v is None:
                        gid_v = len(gene_vocab)
                        gene_vocab_map[gn] = gid_v
                        gene_vocab.append(gn)
                    zcp = zc[pm]
                    zct = out_z_cis_trans[p0_g:p1_g][pm]
                    zcd = out_z_cis_dist[p0_g:p1_g][pm]
                    nge_t = out_nge_tr[p0_g:p1_g][pm]
                    nge_d = out_nge_dist[p0_g:p1_g][pm]
                    ptr_r = (nge_t + 1.0) / (n_tr_f + 1.0)
                    bmax_t = (nge_t == 0.0) & (zct > float(out_m1_tr[j]))
                    if np.any(bmax_t) and (j in per_gene_tr_tail):
                        ptr_r[bmax_t] = _per_gene_gpd_tail_p(zct[bmax_t], per_gene_tr_tail[j], n_tr)
                    if nd_j >= _MIN_DIST_NULL:
                        bmax_d = (nge_d == 0.0) & (zcd > float(out_m1_dist[j]))
                        pdist_g = np.where(bmax_d, 0.0, (nge_d + 1.0) / (float(nd_j) + 1.0))
                    else:
                        pdist_g = np.zeros(n_p, dtype=np.float64)
                    cand_gid.append(np.full(n_p, gid_v, dtype=np.int32))
                    cand_e.append(cis_e[pm].astype(np.int32, copy=False))
                    cand_d.append(d[pm].astype(np.int32, copy=False))
                    cand_z.append(zcp.astype(np.float32))
                    cand_ptr_raw.append(ptr_r.astype(np.float32))
                    cand_pdist_gate.append(pdist_g.astype(np.float32))
                    cand_cid.append(np.full(n_p, g_cid, dtype=np.int16 if n_chroms < 32767 else np.int32))
                    n_cand_running += n_p
        if c_neg_chunks:
            nb_all = c_neg_chunks[0] if len(c_neg_chunks) == 1 else np.concatenate(c_neg_chunks)
            ub, uc = np.unique(nb_all, return_counts=True)
            ub_i32 = ub.astype(np.int32, copy=False)
            uc_i64 = uc.astype(np.int64, copy=False)
            neg_chr_sparse[g_cid] = (ub_i32, uc_i64)
            tot_cnt_ld[ub_i32] += uc_i64
        if n_cand_running > c_cand_start:
            chr_cand_span[g_cid] = (c_cand_start, n_cand_running)

    del B_csr, indptr64, indices32, UB_norm, Y_csc

    if not cand_e or n_total_cis_tested == 0:
        return pd.DataFrame(columns=_EMPTY_LINK_COLS)

    gid_all = np.concatenate(cand_gid); del cand_gid
    el_all = np.concatenate(cand_e); del cand_e
    dist_all = np.concatenate(cand_d); del cand_d
    z_cis_all = np.concatenate(cand_z); del cand_z
    p_trans = np.concatenate(cand_ptr_raw); del cand_ptr_raw
    p_dist_gate = np.concatenate(cand_pdist_gate); del cand_pdist_gate
    cid_all = np.concatenate(cand_cid); del cand_cid

    # 5. Strictly per-gene trans + same-chromosome distal null gate (zero cross-gene pool_tail_hist deflation!)
    p_emp = np.maximum(p_trans, p_dist_gate)
    del p_trans, p_dist_gate

    # 6. Bounded Leave-One-Chromosome-Out (LOCO) monotone non-null proportion pi_1(d) in [0, 1]:
    #    Under H0, symmetric Z gives P(z <= 0) = 0.5 and one-sided p_emp | (z > 0) ~ Uniform(0, 0.5),
    #    so y = -0.5 for z <= 0 and y = 1.0 - 2.0 * p_emp for z > 0 has EXACT null mean 0.0
    #    (0.5*(-0.5) + 0.5*(1 - 2*0.25) = 0), exact null variance 7/24, strictly bounded range [-1, 1],
    #    and E[y | d] = pi_1(d) in [0, 1]!
    y_neg_val = -0.5
    tot_sumy_ld = tot_cnt_ld.astype(np.float64) * y_neg_val
    ld_cand = np.clip((np.log1p(dist_all.astype(np.float64)) * 1000.0).astype(np.int32), 0, n_ld_hist - 1)
    for i0 in range(0, p_emp.size, 1_048_576):
        i1 = min(p_emp.size, i0 + 1_048_576)
        yc_blk = 1.0 - 2.0 * np.clip(p_emp[i0:i1].astype(np.float64), 0.0, 1.0)
        ld_blk = ld_cand[i0:i1]
        np.add.at(tot_cnt_ld, ld_blk, 1)
        np.add.at(tot_sumy_ld, ld_blk, yc_blk)

    active_cids = sorted(set(neg_chr_sparse.keys()) | set(chr_cand_span.keys()))
    n_active_chrs = len(active_cids)
    x_grid = np.arange(n_ld_hist, dtype=np.float64)
    eps0 = 1.0 / math.sqrt(max(float(n_total_cis_tested), 100.0))
    iso = IsotonicRegression(increasing=False, y_min=0.0, y_max=1.0, out_of_bounds="clip")

    cnt_c = np.zeros(n_ld_hist, dtype=np.int64)
    sumy_c = np.zeros(n_ld_hist, dtype=np.float64)
    pi_cis_d = np.zeros(p_emp.size, dtype=np.float32)
    w_cand = np.ones(p_emp.size, dtype=np.float32)
    for c in active_cids:
        span = chr_cand_span.get(c)
        if span is None:
            continue
        s_c, e_c = span
        cnt_c.fill(0)
        sumy_c.fill(0.0)
        neg_pair = neg_chr_sparse.get(c)
        if neg_pair is not None:
            ub_c, uc_c = neg_pair
            cnt_c[ub_c] = uc_c
            sumy_c[ub_c] = uc_c.astype(np.float64) * y_neg_val
        ld_c = ld_cand[s_c:e_c]
        for i0 in range(s_c, e_c, 1_048_576):
            i1 = min(e_c, i0 + 1_048_576)
            yc_blk = 1.0 - 2.0 * np.clip(p_emp[i0:i1].astype(np.float64), 0.0, 1.0)
            ld_blk = ld_cand[i0:i1]
            np.add.at(cnt_c, ld_blk, 1)
            np.add.at(sumy_c, ld_blk, yc_blk)
        c_oo = (tot_cnt_ld - cnt_c) if n_active_chrs > 1 else tot_cnt_ld
        s_oo = (tot_sumy_ld - sumy_c) if n_active_chrs > 1 else tot_sumy_ld
        nz_oo = c_oo > 0
        if int(np.count_nonzero(nz_oo)) >= 2:
            y_mean = s_oo[nz_oo] / c_oo[nz_oo]
            w_nz = c_oo[nz_oo].astype(np.float64)
            pi_nz = iso.fit(x_grid[nz_oo], y_mean, sample_weight=w_nz).predict(x_grid[nz_oo])
            chg = np.flatnonzero(np.diff(pi_nz) != 0.0) + 1
            starts = np.concatenate(([0], chg))
            ends = np.concatenate((chg, [pi_nz.size]))
            pi_lap = np.empty_like(pi_nz)
            for a0, a1 in zip(starts, ends):
                nb = float(np.sum(w_nz[a0:a1]))
                val_b = pi_nz[a0] * (nb / (nb + 1.0))
                v_b = (7.0 / 24.0) / max(nb, 1.0)
                val_b = (val_b * val_b * val_b) / max(val_b * val_b + v_b, 1e-30)
                pi_lap[a0:a1] = min(1.0, max(0.0, val_b))
            pi_lap = iso.fit(x_grid[nz_oo], pi_lap, sample_weight=w_nz).predict(x_grid[nz_oo])
            pi_curve = np.interp(x_grid, x_grid[nz_oo], pi_lap)
        else:
            pi_curve = np.zeros(n_ld_hist, dtype=np.float64)
        # Tempered Roeder-Wasserman square-root prior weight from bounded pi_1(d) in [0, 1]
        raw_w_curve = np.sqrt(np.clip(pi_curve, 0.0, 1.0) + eps0)
        mw = float(np.sum(cnt_c * raw_w_curve)) / max(float(cnt_c.sum()), 1.0)
        w_curve = (raw_w_curve / max(mw, 1e-12)).astype(np.float32)
        pi_cis_d[s_c:e_c] = np.clip(pi_curve[ld_c], 0.0, 1.0).astype(np.float32)
        w_cand[s_c:e_c] = w_curve[ld_c]
    del tot_cnt_ld, tot_sumy_ld, cnt_c, sumy_c, neg_chr_sparse, chr_cand_span, ld_cand, x_grid

    # 7 & 8. Coherent weighted BH q-values + Grenander local FDR on the SAME super-uniform weighted p_ihw scale
    #        (guarantees p_link and significant never contradict: p_link > 0 whenever qvalue <= alpha!)
    p_ihw = np.minimum(1.0, p_emp.astype(np.float64) / np.maximum(w_cand.astype(np.float64), 1e-6)).astype(np.float32)
    w_unit = np.ones(p_ihw.size, dtype=np.float32)
    del w_cand
    use_native_bhg = (lib is not None and hasattr(lib, "intaglio_bh_and_grenander_f32") and p_ihw.size <= 2_147_483_647)
    if use_native_bhg:
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        p_f32 = np.ascontiguousarray(p_ihw, dtype=np.float32)
        z_f32 = np.ascontiguousarray(z_cis_all, dtype=np.float32)
        qvals = np.empty(p_f32.size, dtype=np.float32)
        p_link = np.empty(p_f32.size, dtype=np.float32)
        ord_out = np.empty(p_f32.size, dtype=np.int32)
        rc_bhg = lib.intaglio_bh_and_grenander_f32(
            p_f32.ctypes.data_as(c_f32_p),
            z_f32.ctypes.data_as(c_f32_p),
            w_unit.ctypes.data_as(c_f32_p),
            ctypes.c_int64(p_f32.size),
            ctypes.c_double(float(n_total_cis_tested)),
            ctypes.c_double(float(alpha)),
            qvals.ctypes.data_as(c_f32_p),
            p_link.ctypes.data_as(c_f32_p),
            ord_out.ctypes.data_as(c_i32_p),
        )
        del w_unit, p_ihw
        if rc_bhg != 0:
            raise RuntimeError(f"intaglio_bh_and_grenander_f32 failed with code {rc_bhg}.")
    else:
        qvals, p_link, ord_out = _bh_and_grenander_py(
            p_ihw, z_cis_all, w_unit, float(n_total_cis_tested), alpha=float(alpha), return_order=True
        )
        del w_unit, p_ihw

    # Assemble sorted, plain-string-compatible DataFrame (freeing intermediates incrementally to bound peak RAM)
    ch_vocab = np.asarray([str(c) for c in dataset.chroms], dtype=object)
    ch_col = ch_vocab[cid_all[ord_out]]; del cid_all, ch_vocab
    el_ord = el_all[ord_out]; del el_all
    coord_dt = np.int32 if int(el_en.max()) < 2_147_483_647 else np.int64
    st_col = el_st[el_ord].astype(coord_dt)
    en_col = el_en[el_ord].astype(coord_dt)
    del el_ord
    gn_vocab = np.asarray([str(g) for g in gene_vocab], dtype=object)
    gn_col = gn_vocab[gid_all[ord_out]]; del gid_all, gn_vocab
    d_col = dist_all[ord_out]; del dist_all
    z_col = z_cis_all[ord_out]; del z_cis_all
    p_col = p_emp[ord_out]; del p_emp
    pi_col = pi_cis_d[ord_out]; del pi_cis_d
    q_col = qvals[ord_out]; del qvals
    pl_col = p_link[ord_out]; del p_link
    del ord_out
    sig_col = (q_col <= np.float32(alpha)) & (pl_col > np.float32(0.0))
    df = pd.DataFrame(
        {
            "chrom": ch_col,
            "start": st_col,
            "end": en_col,
            "gene_name": gn_col,
            "distance_bp": d_col,
            "z_link": z_col,
            "p_trans": p_col,
            "cis_prior": pi_col,
            "qvalue": q_col,
            "p_link": pl_col,
            "significant": sig_col,
        },
        copy=False,
    )
    df.attrs["linking_weights"] = {"w_state": float(wst_glob), "w_within": float(wwit_glob)}
    del ch_col, st_col, en_col, gn_col, d_col, z_col, p_col, pi_col, q_col, pl_col, sig_col
    return df

def to_nomos_prior(
    links_df: pd.DataFrame,
    footprints_df: pd.DataFrame,
    tfs: Optional[Sequence[str]] = None,
    genes: Optional[Sequence[str]] = None,
    min_p_bind: float = 0.05,
    min_p_link: float = 0.50,
) -> pd.DataFrame:
    """Export calibrated dimensionless Noisy-OR TF x Gene prior matrix for nomos.Nomos().fit(..., prior=df)."""
    if tfs is None:
        tfs_list = sorted(footprints_df["tf_name"].astype(str).unique().tolist()) if len(footprints_df) > 0 else []
    else:
        tfs_list = [str(t) for t in tfs]
    if genes is None:
        genes_list = sorted(links_df["gene_name"].astype(str).unique().tolist()) if len(links_df) > 0 else []
    else:
        genes_list = [str(g) for g in genes]

    if not tfs_list or not genes_list:
        return pd.DataFrame(0.0, index=tfs_list, columns=genes_list, dtype=np.float32)

    tf_to_i = {t: i for i, t in enumerate(tfs_list)}
    g_to_j = {g: j for j, g in enumerate(genes_list)}
    log_one_minus = np.zeros((len(tfs_list), len(genes_list)), dtype=np.float64)

    if len(links_df) == 0 or len(footprints_df) == 0:
        return pd.DataFrame(0.0, index=tfs_list, columns=genes_list, dtype=np.float32)

    lk = links_df[(links_df["p_link"] >= min_p_link) & (links_df["gene_name"].astype(str).isin(g_to_j))].copy()
    fp = footprints_df[(footprints_df["p_bind"] >= min_p_bind) & (footprints_df["tf_name"].astype(str).isin(tf_to_i))].copy()
    if len(lk) == 0 or len(fp) == 0:
        return pd.DataFrame(0.0, index=tfs_list, columns=genes_list, dtype=np.float32)

    for ch, fp_c in fp.groupby("chrom", sort=False):
        lk_c = lk[lk["chrom"] == ch]
        if len(lk_c) == 0:
            continue
        ctrs = fp_c["center"].to_numpy(dtype=np.int64)
        ord_f = np.argsort(ctrs, kind="stable")
        ctrs = ctrs[ord_f]
        tfs_c = np.array([tf_to_i[str(t)] for t in fp_c["tf_name"].iloc[ord_f]], dtype=np.int32)
        pbs_c = fp_c["p_bind"].to_numpy(dtype=np.float64)[ord_f]

        for row in lk_c.itertuples(index=False):
            i0 = int(np.searchsorted(ctrs, int(row.start), side="left"))
            i1 = int(np.searchsorted(ctrs, int(row.end), side="right"))
            if i1 <= i0:
                continue
            gj = g_to_j[str(row.gene_name)]
            pl = float(row.p_link)
            best_pb = {}
            for k in range(i0, i1):
                ti = int(tfs_c[k])
                pb = float(pbs_c[k])
                if ti not in best_pb or pb > best_pb[ti]:
                    best_pb[ti] = pb
            for ti, pb in best_pb.items():
                p_edge = min(0.999999, max(0.0, pb * pl))
                log_one_minus[ti, gj] += np.log1p(-p_edge)

    prior = (1.0 - np.exp(log_one_minus)).astype(np.float32)
    return pd.DataFrame(prior, index=tfs_list, columns=genes_list)
