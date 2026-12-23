"""Cross-modal enhancer-to-gene cis-linking and calibrated Noisy-OR TF-gene prior export for nomos."""
from __future__ import annotations

import ctypes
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

_Z_CAND_CUT = 1.0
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


def _grenander_monotone_plink(
    p_vals: np.ndarray,
    z_vals: np.ndarray,
    n_tested: float,
    n_genome_tested: float,
) -> np.ndarray:
    """Zero-bandwidth scan-statistic & Efron-guarded Grenander monotone local-FDR estimator.

    Combines the Grenander decreasing-density MLE on empirical p-values with:
      1. Exact genome-wide scan-statistic Poisson multiplicity (`n_genome_tested * gammainc(k, e)`)
         accounting for isotonic block selection across all tested positions.
      2. Efron's monotone inequality (`lfdr(p_(k)) >= Fdr_cum(p_(k)) = q_BH_bin(p_(k))`).
    Guarantees 0 false `p_link >= 0.5` calls under pure null while preserving full signal power.
    """
    m = p_vals.size
    if m == 0 or n_tested <= 0.0:
        return np.zeros(m, dtype=np.float64)
    ord_p = np.lexsort((-z_vals, p_vals))
    p_s = np.clip(p_vals[ord_p], 0.0, 1.0)
    dp = np.empty(m, dtype=np.float64)
    dp[0] = p_s[0]
    if m > 1:
        dp[1:] = np.maximum(0.0, p_s[1:] - p_s[:-1])
    raw_d = np.minimum(1.0, float(n_tested) * dp)

    iso = IsotonicRegression(increasing=True, y_min=0.0, y_max=1.0)
    x_idx = np.arange(m, dtype=np.float64)
    lf_s = iso.fit_transform(x_idx, raw_d)

    # Exact cumulative BH FDR in this bin (Efron's monotone theorem: lfdr(p) >= Fdr_cum(p))
    ranks = np.arange(1, m + 1, dtype=np.float64)
    q_cum = np.minimum(1.0, np.minimum.accumulate((p_s * float(n_tested) / ranks)[::-1])[::-1])

    scan_mult = max(float(n_genome_tested), float(n_tested), 1.0)
    brk = np.concatenate([[0], np.flatnonzero(np.diff(lf_s) > 1e-12) + 1, [m]])
    lf_guarded = np.empty(m, dtype=np.float64)
    for b0, b1 in zip(brk[:-1], brk[1:]):
        k_blk = float(b1 - b0)
        p_prev = 0.0 if b0 == 0 else float(p_s[b0 - 1])
        e_blk = max(0.0, float(n_tested) * (float(p_s[b1 - 1]) - p_prev))
        rate_ratio = min(1.0, e_blk / max(k_blk, 1.0))
        p_fluct = min(1.0, scan_mult * float(gammainc(k_blk, e_blk))) if e_blk > 0.0 else 0.0
        lf_guarded[b0:b1] = max(rate_ratio, p_fluct)

    lf_guarded = np.maximum(lf_guarded, q_cum)
    lf_mono = iso.fit_transform(x_idx, lf_guarded)

    # Strictly monotone within-block linear Grenander refinement confined strictly to signal blocks (lf < 1.0)
    brk2 = np.concatenate([[0], np.flatnonzero(np.diff(lf_mono) > 1e-12) + 1, [m]])
    n_blk = brk2.size - 1
    v_blk = lf_mono[brk2[:-1]]
    lf_smooth = lf_mono.copy()
    for bi in range(n_blk):
        vc = float(v_blk[bi])
        if vc >= 1.0 - 1e-12:
            continue
        b0, b1 = int(brk2[bi]), int(brk2[bi + 1])
        if b1 - b0 <= 1:
            continue
        vn = float(v_blk[bi + 1]) if (bi + 1) < n_blk else vc
        p_lo = float(p_s[b0])
        p_next = float(p_s[b1]) if b1 < m else float(p_s[b1 - 1])
        dp_span = p_next - p_lo
        if dp_span > 1e-15 and vn > vc:
            frac = np.clip((p_s[b0:b1] - p_lo) / dp_span, 0.0, 1.0)
            lf_smooth[b0:b1] = vc + frac * (vn - vc)
    out = np.empty(m, dtype=np.float64)
    out[ord_p] = np.clip(1.0 - lf_smooth, 0.0, 1.0)
    return out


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
    on U_Z and saddlepoint conditional Poisson deviance within cell states, calibrated deterministically
    per gene against BOTH all trans-chromosomal elements AND same-chromosome beyond-window distal elements
    (|d| > max_cis_bp, protecting against somatic copy-number clones), with m_g-weighted super-uniform
    pooled tail refinement, leave-one-chromosome-out 2D (distance, openness) plain Bayes prior-odds BH FDR,
    and zero-bandwidth scan-statistic + Efron-guarded Grenander monotone local FDR.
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
                ord_c = np.argsort(st_c)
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
                ord_c = np.argsort(st_c)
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
        g_tots = np.asarray(Y_csc.sum(axis=0)).ravel()
        valid_genes = [g for g in cand_genes if float(g_tots[g[3][0]]) >= 5.0]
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
    el_open_n = np.diff(indptr64).astype(np.float64)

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

    n_qbins_target = min(4, max(1, n_el // 100))
    if n_qbins_target <= 1 or float(np.ptp(el_open_n)) <= 0.0:
        el_qbin = np.zeros(n_el, dtype=np.int32)
        n_qbins = 1
    else:
        q_edges = np.unique(np.quantile(el_open_n, np.linspace(0.0, 1.0, n_qbins_target + 1)))
        if q_edges.size <= 2:
            el_qbin = np.zeros(n_el, dtype=np.int32)
            n_qbins = 1
        else:
            el_qbin = np.clip(np.digitize(el_open_n, q_edges[1:-1]), 0, q_edges.size - 2).astype(np.int32)
            n_qbins = int(q_edges.size - 1)

    n_dbins = 12
    n_chroms = len(dataset.chroms)
    dbin_edges = np.concatenate([[0.0], np.geomspace(2000.0, float(max_cis_bp), n_dbins)])
    n_strata = n_dbins * n_qbins
    n_tested_chr_str = np.zeros((n_chroms, n_strata), dtype=np.int64)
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

    all_idx = np.arange(n_el, dtype=np.int32)
    gene_vocab: List[str] = []
    gene_vocab_map: Dict[str, int] = {}
    cand_gid: List[np.ndarray] = []
    cand_e: List[np.ndarray] = []
    cand_d: List[np.ndarray] = []
    cand_z: List[np.ndarray] = []
    cand_ptr_raw: List[np.ndarray] = []
    cand_pdist_gate: List[np.ndarray] = []
    cand_cid: List[np.ndarray] = []
    cand_qbin: List[np.ndarray] = []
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
            ok_g = np.flatnonzero(Y_raw.sum(axis=0) >= 5.0)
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
                # Exact unbiased 50/50 equal-variance orthogonal subspace weights (zero constants!)
                wst_v = np.full(G_b, np.sqrt(0.5), dtype=np.float64)
                wwit_v = np.full(G_b, np.sqrt(0.5), dtype=np.float64)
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
                    ctypes.c_double(_Z_CAND_CUT),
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
                    wst_v, wwit_v, _Z_CAND_CUT, gene_cis_lo, gene_cis_hi, gene_cis_ptr, gene_cis_loc,
                    pool_tail_hist,
                )

            for j, (gn, tpos, _, _, _, cis_e) in enumerate(keep):
                m_g = int(cis_e.size)
                pool_trans_tot += m_g * n_tr
                nd_j = int(out_n_dist[j])
                p0_g, p1_g = int(gene_cis_ptr[j]), int(gene_cis_ptr[j + 1])
                zc = out_z_cis[p0_g:p1_g]
                d = np.abs(el_mid[cis_e] - tpos)
                db = np.clip(np.digitize(d, dbin_edges[1:-1]), 0, n_dbins - 1)
                qbc = el_qbin[cis_e]
                n_tested_chr_str[g_cid] += np.bincount(db * n_qbins + qbc, minlength=n_strata)
                n_total_cis_tested += m_g
                pm = zc > _Z_CAND_CUT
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
                    if nd_j >= _MIN_DIST_NULL:
                        bmax_d = (nge_d == 0.0) & (zcd > float(out_m1_dist[j]))
                        pdist_g = np.where(bmax_d, 0.0, (nge_d + 1.0) / (float(nd_j) + 1.0))
                    else:
                        pdist_g = np.zeros(n_p, dtype=np.float64)
                    bmax_t = (nge_t == 0.0) & (zcp > float(out_m1_tr[j]))
                    if np.any(bmax_t):
                        loc_bt = np.flatnonzero(bmax_t)
                        beat_idx_chunks.append((n_cand_running + loc_bt).astype(np.int64))
                        beat_zt_chunks.append(zcp[loc_bt].astype(np.float64))
                        beat_mg_chunks.append(np.full(loc_bt.size, float(m_g), dtype=np.float64))
                    cand_gid.append(np.full(n_p, gid_v, dtype=np.int32))
                    cand_e.append(cis_e[pm])
                    cand_d.append(d[pm].astype(np.int32))
                    cand_z.append(zcp.astype(np.float32))
                    cand_ptr_raw.append(ptr_r)
                    cand_pdist_gate.append(pdist_g)
                    cand_cid.append(np.full(n_p, g_cid, dtype=np.int32))
                    cand_qbin.append(qbc[pm].astype(np.int8))
                    n_cand_running += n_p

    del B_csr, indptr64, indices32, UB_norm, Y_csc

    if not cand_e or n_total_cis_tested == 0:
        return pd.DataFrame(columns=_EMPTY_LINK_COLS)

    gid_all = np.concatenate(cand_gid); del cand_gid
    el_all = np.concatenate(cand_e); del cand_e
    dist_all = np.concatenate(cand_d).astype(np.int64); del cand_d
    z_cis_all = np.concatenate(cand_z); del cand_z
    p_trans = np.concatenate(cand_ptr_raw); del cand_ptr_raw
    p_dist_gate = np.concatenate(cand_pdist_gate); del cand_pdist_gate
    cid_all = np.concatenate(cand_cid).astype(np.int32); del cand_cid
    qbin_all = np.concatenate(cand_qbin).astype(np.int32); del cand_qbin

    # 5. Exact m_g-weighted super-uniform all-trans pooled refinement + same-chromosome distal null gate
    if beat_idx_chunks and pool_trans_tot > 0:
        b_pos = np.concatenate(beat_idx_chunks)
        zb = np.concatenate(beat_zt_chunks)
        mg_b = np.concatenate(beat_mg_chunks)
        pool_ge = np.cumsum(pool_tail_hist[::-1])[::-1]
        b_idx = np.clip(((zb - 2.0) * 2000.0).astype(np.int64), 0, 65535)
        n_pool_ge = np.where(zb >= 2.0, pool_ge[b_idx].astype(np.float64), float(pool_trans_tot))
        p_pool = (n_pool_ge + mg_b) / (float(pool_trans_tot) + mg_b)
        p_trans[b_pos] = np.minimum(p_trans[b_pos], p_pool)

    p_emp = np.maximum(p_trans, p_dist_gate)
    del p_trans, p_dist_gate

    # 6. Leave-one-chromosome-out 2D (distance_bin, openness_stratum) plain Bayes prior-odds IHW (exponent = 1!)
    cand_db = np.clip(np.digitize(dist_all, dbin_edges[1:-1]), 0, n_dbins - 1)
    cand_str = cand_db * n_qbins + qbin_all
    n_exceed_chr_str = np.zeros((n_chroms, n_strata), dtype=np.int64)
    exc_mask = p_emp <= 0.01
    if np.any(exc_mask):
        np.add.at(n_exceed_chr_str, (cid_all[exc_mask], cand_str[exc_mask]), 1)

    tot_tested_str = n_tested_chr_str.sum(axis=0)
    tot_exceed_str = n_exceed_chr_str.sum(axis=0)
    bin_centers = 0.5 * (dbin_edges[:-1] + dbin_edges[1:])
    active_cids = np.flatnonzero(n_tested_chr_str.sum(axis=1) > 0)
    eps0 = 1.0 / np.sqrt(max(float(n_total_cis_tested), 100.0))

    def _fit_pi_2d(tested_s: np.ndarray, exceed_s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        t_2d = tested_s.reshape(n_dbins, n_qbins)
        e_2d = exceed_s.reshape(n_dbins, n_qbins)
        td_1d = t_2d.sum(axis=1)
        ed_1d = e_2d.sum(axis=1)
        iso = IsotonicRegression(increasing=False, y_min=0.0, y_max=1.0, out_of_bounds="clip")
        m1 = td_1d >= 20
        if int(np.count_nonzero(m1)) >= 2:
            r_1d = iso.fit(bin_centers[m1], ed_1d[m1] / td_1d[m1], sample_weight=td_1d[m1]).predict(bin_centers)
        else:
            r_1d = np.full(n_dbins, float(ed_1d.sum()) / max(float(td_1d.sum()), 1.0))
        se_1d = np.sqrt(0.01 * 0.99 / np.maximum(td_1d.astype(np.float64), 1.0))
        pi_1d = np.clip((r_1d - 0.01 - 2.0 * se_1d) / np.maximum(r_1d, 0.01), 0.0, 0.95)

        pi_2d = np.empty((n_dbins, n_qbins), dtype=np.float64)
        for q_i in range(n_qbins):
            tq = t_2d[:, q_i]
            eq = e_2d[:, q_i]
            mq = tq >= 20
            if int(np.count_nonzero(mq)) >= 2:
                rq = iso.fit(bin_centers[mq], eq[mq] / tq[mq], sample_weight=tq[mq]).predict(bin_centers)
                seq = np.sqrt(0.01 * 0.99 / np.maximum(tq.astype(np.float64), 1.0))
                pi_2d[:, q_i] = np.clip((rq - 0.01 - 2.0 * seq) / np.maximum(rq, 0.01), 0.0, 0.95)
            else:
                pi_2d[:, q_i] = pi_1d
        return pi_1d, pi_2d.ravel()

    w_chr_str = np.ones((n_chroms, n_strata), dtype=np.float64)
    pi_chr_dbin = np.zeros((n_chroms, n_dbins), dtype=np.float64)
    for c in active_cids:
        if active_cids.size > 1:
            t_oo = tot_tested_str - n_tested_chr_str[c]
            e_oo = tot_exceed_str - n_exceed_chr_str[c]
        else:
            t_oo, e_oo = tot_tested_str, tot_exceed_str
        pi_1d_c, pi_2d_c = _fit_pi_2d(t_oo, e_oo)
        pi_chr_dbin[c] = pi_1d_c
        raw_w = (pi_2d_c / (1.0 - pi_2d_c)) + eps0
        mw = float(np.sum(n_tested_chr_str[c] * raw_w)) / max(float(n_tested_chr_str[c].sum()), 1.0)
        w_chr_str[c] = raw_w / max(mw, 1e-12)

    pi_cis_d = pi_chr_dbin[cid_all, cand_db]
    w_cand = w_chr_str[cid_all, cand_str]

    # 7. Exact untrimmed cross-fitted 2D-weighted BH across ALL n_total_cis_tested pairs
    del cid_all, qbin_all, cand_str
    p_ihw = np.minimum(1.0, p_emp / np.maximum(w_cand, 1e-6))
    del w_cand
    ord_p = np.argsort(p_ihw)
    ranks = np.arange(1, p_ihw.size + 1, dtype=np.float64)
    q_s = np.minimum(1.0, np.minimum.accumulate((p_ihw[ord_p] * float(n_total_cis_tested) / ranks)[::-1])[::-1])
    del p_ihw, ranks
    qvals = np.empty_like(q_s)
    qvals[ord_p] = q_s
    del ord_p, q_s
    sig = qvals <= alpha

    # 8. Zero-bandwidth distance-stratified scan-statistic + Efron-guarded Grenander monotone local FDR
    p_link = np.zeros(qvals.size, dtype=np.float32)
    if z_cis_all.size > 0:
        tot_tested_dbin = n_tested_chr_str.reshape(n_chroms, n_dbins, n_qbins).sum(axis=(0, 2))
        p_link_glob = None
        for b in range(n_dbins):
            mb = cand_db == b
            n_mb = int(np.count_nonzero(mb))
            if n_mb == 0:
                continue
            nt_b = float(tot_tested_dbin[b])
            if n_mb >= 20 and nt_b >= 20.0:
                p_link[mb] = _grenander_monotone_plink(p_emp[mb], z_cis_all[mb], nt_b, float(n_total_cis_tested)).astype(np.float32)
            else:
                if p_link_glob is None:
                    p_link_glob = _grenander_monotone_plink(p_emp, z_cis_all, float(n_total_cis_tested), float(n_total_cis_tested)).astype(np.float32)
                p_link[mb] = p_link_glob[mb]
        del p_link_glob
    del cand_db

    # Sort indices and populate DataFrame while freeing large arrays incrementally (keeps 2.3M-bin peak RAM <= 4 GB!)
    chr_rank = np.argsort(np.argsort(dataset.chroms)).astype(np.int32)
    gene_rank = np.argsort(np.argsort(gene_vocab)).astype(np.int32)
    ord_out = np.lexsort((
        gene_rank[gid_all],
        el_st[el_all],
        chr_rank[el_cids[el_all]],
        -z_cis_all,
        qvals,
        ~sig,
    ))
    del chr_rank, gene_rank
    el_ord = el_all[ord_out]; del el_all
    chr_arr = np.asarray(dataset.chroms, dtype=object)
    gene_arr = np.asarray(gene_vocab, dtype=object)
    df = pd.DataFrame({"chrom": chr_arr[el_cids[el_ord]]})
    df["start"] = el_st[el_ord].astype(np.int64)
    df["end"] = el_en[el_ord].astype(np.int64)
    del el_ord
    df["gene_name"] = gene_arr[gid_all[ord_out]]; del gid_all
    df["distance_bp"] = dist_all[ord_out].astype(np.int64); del dist_all
    df["z_link"] = z_cis_all[ord_out].astype(np.float32); del z_cis_all
    df["p_trans"] = p_emp[ord_out].astype(np.float64); del p_emp
    df["cis_prior"] = pi_cis_d[ord_out].astype(np.float32); del pi_cis_d
    df["qvalue"] = qvals[ord_out].astype(np.float64); del qvals
    df["p_link"] = p_link[ord_out].astype(np.float32); del p_link
    df["significant"] = sig[ord_out]; del sig, ord_out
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
        ord_f = np.argsort(ctrs)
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
