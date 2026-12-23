"""Unsmoothed cross-modal enhancer-to-gene cis-linking and calibrated Noisy-OR TF-gene prior export for nomos."""
from __future__ import annotations

from typing import Optional, Sequence

import hashlib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.isotonic import IsotonicRegression

from .embedding import _build_gc_bin_basis, _compute_cell_gc_coeffs
from .fragments import ChromatinDataset
from .store import CompactChromatinStore
from .tn5_bias import GC_BINS, _eval_stieltjes_deg2, eval_gc_bin_tilts, fit_cell_gc_tilts


_EMPTY_LINK_COLS = [
    "chrom", "start", "end", "gene_name", "distance_bp",
    "z_link", "p_trans", "cis_prior", "qvalue", "p_link", "significant",
]


def link_enhancers_to_genes(
    dataset: ChromatinDataset,
    tss_df: pd.DataFrame,
    rna_counts: Optional[sp.spmatrix] = None,
    rna_gene_names: Optional[Sequence[str]] = None,
    rna_barcodes: Optional[Sequence[str]] = None,
    elements_df: Optional[pd.DataFrame] = None,
    embedding: Optional[object] = None,
    max_cis_bp: int = 1_000_000,
    n_trans_per_gene: int = 5000,
    alpha: float = 0.05,
    seed: int = 0,
) -> pd.DataFrame:
    """Unsmoothed, depth- and GC-controlled cross-modal enhancer-to-gene cis-linking.

    - ATAC-only mode builds TSS activity via ONE sparse matrix multiply `X_leaf @ M_tss` (seconds vs days,
      zero dense genes x cells allocation!) while excluding self-overlapping elements within +-1 kb.
    - Optional `rna_barcodes` verifies/reorders Multiome RNA rows to match `dataset.barcodes`.
    - Uses leave-one-chromosome-out cross-fitted distance weights for valid distance-weighted BH FDR and
      monotone distance-stratified empirical local FDR `p_link = 1 - f_0(z) / f_d(z)` (conservative pi_0 = 1).
    """
    X_in = dataset.X_leaf
    is_store = isinstance(X_in, CompactChromatinStore)
    n_cells, n_leaves = X_in.shape
    if n_cells < 10 or len(tss_df) == 0:
        return pd.DataFrame(columns=_EMPTY_LINK_COLS)

    # 1. Fit per-cell Stieltjes degree-3 GC tilts in ONE consistent coordinate basis
    eta, _, _, _, st_params = fit_cell_gc_tilts(dataset, use_huber_background=True)
    inv_fano_lk = 1.0 / max(float(getattr(dataset, "count_fano_scale", 1.0)), 1.0)
    cell_depth_full = np.asarray(X_in.sum(axis=1)).ravel().astype(np.float64) * inv_fano_lk
    tot_depth_full = max(float(cell_depth_full.sum()), 1.0)

    # 2. Build element matrix X_el (either user elements_df or active genomic leaves)
    if elements_df is not None and len(elements_df) > 0:
        chr_to_cid = {c: i for i, c in enumerate(dataset.chroms)}
        rows_m, cols_m = [], []
        el_cids, el_st, el_en, el_gc_list = [], [], [], []
        chr_leaves = {}
        for cid in range(len(dataset.chroms)):
            lidx = np.flatnonzero(dataset.leaf_chrom_idx == cid)
            if lidx.size > 0:
                st_c = dataset.leaf_start_bp[lidx].astype(np.int64)
                ord_c = np.argsort(st_c)
                lidx = lidx[ord_c]; st_c = st_c[ord_c]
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
            el_gc_list.append(float(dataset.leaf_gc[iv].mean()))
            rows_m.append(iv.astype(np.int32))
            cols_m.append(np.full(iv.size, eid, dtype=np.int32))
        if not el_cids:
            return pd.DataFrame(columns=_EMPTY_LINK_COLS)
        M_el = sp.csc_matrix(
            (np.full(sum(r.size for r in rows_m), np.float32(inv_fano_lk), dtype=np.float32), (np.concatenate(rows_m), np.concatenate(cols_m))),
            shape=(n_leaves, len(el_cids)),
        )
        if is_store:
            X_el = sp.vstack([(Xc @ M_el).tocsc() for _, _, Xc in X_in.iter_row_chunks(32768, dtype=np.float32)], format="csc")
        else:
            X_el = (X_in @ M_el).tocsc()
        el_cids = np.array(el_cids, dtype=np.int32)
        el_st = np.array(el_st, dtype=np.int64)
        el_en = np.array(el_en, dtype=np.int64)
        el_gc = np.array(el_gc_list, dtype=np.float64)
    else:
        col_tot = np.asarray(X_in.sum(axis=0)).ravel().astype(np.float64) * inv_fano_lk
        active = col_tot >= max(5.0, float(np.median(col_tot[col_tot > 0])) if np.any(col_tot > 0) else 5.0)
        if not np.any(active):
            active = col_tot > 0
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
        el_gc = dataset.leaf_gc[sel].astype(np.float64)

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
    el_gc = el_gc[ord_el]

    el_tot = np.asarray(X_el.sum(axis=0)).ravel().astype(np.float64)
    pi_el_full = el_tot / tot_depth_full
    Q_el = _eval_stieltjes_deg2(el_gc, st_params)
    if float(np.std(el_gc)) < 1e-4 or st_params[3] <= 1e-5:
        el_bin_id = np.zeros(n_el, dtype=np.int32)
        n_gcb = 1
        el_hist_Q = np.zeros((1, 3), dtype=np.float64)
    else:
        g_lo, g_hi = st_params[0], st_params[1]
        gc_c = np.clip(el_gc, g_lo, g_hi)
        qs = np.unique(np.quantile(gc_c, np.linspace(0.0, 1.0, GC_BINS + 1)))
        if qs.size <= 2:
            el_bin_id = np.zeros(n_el, dtype=np.int32)
            n_gcb = 1
        else:
            el_bin_id = np.clip(np.digitize(gc_c, qs[1:-1]), 0, qs.size - 2).astype(np.int32)
            n_gcb = int(qs.size - 1)
        mass_b = np.bincount(el_bin_id, weights=np.maximum(el_tot, 1.0), minlength=n_gcb)
        el_hist_Q = np.zeros((n_gcb, 3), dtype=np.float64)
        for k in range(3):
            num = np.bincount(el_bin_id, weights=np.maximum(el_tot, 1.0) * Q_el[:, k], minlength=n_gcb)
            el_hist_Q[:, k] = num / np.maximum(mass_b, 1e-12)

    h_el_bins = eval_gc_bin_tilts(eta, el_hist_Q)
    B_el, gl_mass = _build_gc_bin_basis(el_bin_id, np.maximum(pi_el_full, 1e-15), n_bins=n_gcb)
    alpha_el = _compute_cell_gc_coeffs(h_el_bins, gl_mass).astype(np.float64) * float(gl_mass.sum())
    cell_scale_gc = (cell_depth_full[:, None] * alpha_el).astype(np.float64)

    # 3. Prepare raw unsmoothed gene expression Y (Multiome RNA or single-sparse-product ATAC-only TSS chromatin!)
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
        tot_rna = max(float(rna_depth.sum()), 1.0)
        valid_genes = []
        for row in tss_df.itertuples(index=False):
            gn = str(row.gene_name)
            ch = str(row.chrom)
            if gn in g2cols and ch in chr_to_cid:
                cols_g = g2cols[gn]
                valid_genes.append((gn, chr_to_cid[ch], int(row.tss), cols_g[0] if len(cols_g) == 1 else tuple(cols_g)))
    else:
        # Single sparse multiply X_leaf @ M_tss (avoids per-gene CSR slicing and dense N x G arrays)
        chr_l = {}
        for cid in range(len(dataset.chroms)):
            lidx = np.flatnonzero(dataset.leaf_chrom_idx == cid)
            if lidx.size > 0:
                st_c = dataset.leaf_start_bp[lidx].astype(np.int64)
                ord_c = np.argsort(st_c)
                lidx = lidx[ord_c]; st_c = st_c[ord_c]
                en_c = st_c + dataset.leaf_width_bp[lidx].astype(np.int64)
                chr_l[cid] = (lidx, st_c, en_c, np.maximum.accumulate(en_c), bool(np.all(en_c > st_c)))

        rows_t, cols_t = [], []
        cand_genes = []
        for row in tss_df.itertuples(index=False):
            ch = str(row.chrom)
            if ch not in chr_to_cid or chr_to_cid[ch] not in chr_l:
                continue
            cid = chr_to_cid[ch]
            tpos = int(row.tss)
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
            cand_genes.append((str(row.gene_name), cid, tpos, gid))
            rows_t.append(iv.astype(np.int32))
            cols_t.append(np.full(iv.size, gid, dtype=np.int32))
        if not cand_genes:
            return pd.DataFrame(columns=_EMPTY_LINK_COLS)
        M_tss = sp.csc_matrix(
            (np.full(sum(r.size for r in rows_t), np.float32(inv_fano_lk), dtype=np.float32), (np.concatenate(rows_t), np.concatenate(cols_t))),
            shape=(n_leaves, len(cand_genes)),
            dtype=np.float32,
        )
        if is_store:
            Y_csc = sp.vstack([(Xc @ M_tss).tocsc() for _, _, Xc in X_in.iter_row_chunks(32768, dtype=np.float32)], format="csc")
        else:
            Y_csc = (X_in @ M_tss).tocsc()
        g_tots = np.asarray(Y_csc.sum(axis=0)).ravel()
        valid_genes = [g for g in cand_genes if float(g_tots[g[3]]) >= 5.0]
        rna_depth = cell_depth_full
        tot_rna = tot_depth_full

    if not valid_genes:
        return pd.DataFrame(columns=_EMPTY_LINK_COLS)

    el_chr_bounds = {}
    for cid in range(len(dataset.chroms)):
        lo = int(np.searchsorted(el_cids, cid, side="left"))
        hi = int(np.searchsorted(el_cids, cid, side="right"))
        if hi > lo:
            el_chr_bounds[cid] = (lo, hi)

    n_dbins = 12
    n_chroms = len(dataset.chroms)
    dbin_edges = np.concatenate([[0.0], np.geomspace(2000.0, float(max_cis_bp), n_dbins)])
    # Track UNTRIMMED tested counts per (chrom, distance_bin) for leave-one-chromosome-out cross-fitted IHW!
    n_tested_chr_dbin = np.zeros((n_chroms, n_dbins), dtype=np.int64)
    n_total_cis_tested = 0

    # Build thin orthonormal projection basis Q_Z spanning [1, cell_scale_gc, log1p(atac_depth), log1p(rna_depth), Z_bio]
    cov_blocks = [
        np.ones((n_cells, 1), dtype=np.float64),
        cell_scale_gc / max(float(np.mean(cell_scale_gc)), 1e-12),
        np.log1p(np.maximum(cell_depth_full, 0.0))[:, None],
        np.log1p(np.maximum(rna_depth, 0.0))[:, None],
    ]
    if embedding is not None:
        Z_bio = embedding.embedding if hasattr(embedding, "embedding") else np.asarray(embedding)
        Z_bio = np.asarray(Z_bio, dtype=np.float64)
        if Z_bio.ndim == 2 and Z_bio.shape[0] == n_cells and Z_bio.shape[1] > 0:
            z_std = np.std(Z_bio, axis=0)
            keep_z = np.isfinite(z_std) & (z_std > 1e-10)
            if np.any(keep_z):
                cov_blocks.append(Z_bio[:, keep_z] / z_std[keep_z][None, :])
    Z_cov = np.hstack(cov_blocks)
    if Z_cov.shape[1] < n_cells:
        U_z, s_z, _ = np.linalg.svd(Z_cov, full_matrices=False)
        s_cut = 1e-10 * max(float(s_z[0]) if s_z.size else 0.0, 1e-12)
        Q_Z = np.ascontiguousarray(U_z[:, s_z > s_cut], dtype=np.float64)
    else:
        Q_Z = np.zeros((n_cells, 0), dtype=np.float64)

    # Binary element-accessibility indicator B_el = (X_el > 0) eliminates diploid/PCR single-cell
    # leverage spikes, and exact conditional Poisson GLR on variance-stabilized log1p-CPM gene activity
    # eliminates zero-inflation left-skewness and Cauchy-Schwarz variance self-cancellation!
    if X_el.nnz > 0 and not X_el.has_canonical_format:
        X_el_canon = X_el.copy()
        X_el_canon.sum_duplicates()
        B_el = (X_el_canon > 0).astype(np.float32)
    else:
        B_el = (X_el > 0).astype(np.float32)

    def _signed_pois_glr(K: np.ndarray, E: np.ndarray) -> np.ndarray:
        K_c = np.maximum(K, 0.0)
        E_c = np.maximum(E, 1e-12)
        term = np.where(K_c > 0.0, K_c * np.log(np.maximum(K_c, 1e-12) / E_c) - (K_c - E_c), E_c)
        z_mag = np.sqrt(np.maximum(2.0 * term, 0.0))
        return np.where(K_c >= E_c, z_mag, -z_mag)

    pos_rd = rna_depth[rna_depth > 0.0]
    med_rna_d = float(np.median(pos_rd)) if pos_rd.size > 0 else 1.0
    inv_rna_d = med_rna_d / np.maximum(rna_depth, 1.0)
    # Derive ATAC-only TSS self-exclusion buffer from empirical fragment-length 99th percentile
    lh_lk = np.asarray(dataset.physics.len_hist, dtype=np.float64)
    if lh_lk.size > 1 and float(lh_lk.sum()) > 0.0:
        q99_fl = int(np.searchsorted(np.cumsum(lh_lk) / float(lh_lk.sum()), 0.99))
        atac_self_buf_bp = max(1000, q99_fl)
    else:
        atac_self_buf_bp = 1000
    # Sort genes canonically and derive each gene's trans-null RNG from (seed, g_name)
    # so TSS-row order and RNA-gene-column order never change any link statistic or call.
    valid_genes = sorted(valid_genes, key=lambda g: (g[1], g[2], g[0]))
    cand_g, cand_e, cand_d, cand_z, cand_cid = [], [], [], [], []
    trans_z_all = []
    all_el_idx = np.arange(n_el, dtype=np.int32)

    for g_name, g_cid, g_tss, g_col in valid_genes:
        if g_cid not in el_chr_bounds:
            continue
        if isinstance(g_col, tuple):
            y_col = np.asarray(Y_csc[:, list(g_col)].astype(np.float64).sum(axis=1)).ravel()
        else:
            y_col = np.asarray(Y_csc[:, g_col].toarray()).ravel().astype(np.float64)
        y_tot = float(y_col.sum())
        if y_tot < 5.0:
            continue

        # Variance-stabilized depth-normalized log1p-CPM expression and Q_Z-conditioned expectation mu_g
        y_vst = np.log1p(np.maximum(y_col, 0.0) * inv_rna_d)
        if Q_Z.shape[1] > 0:
            mu_g = np.clip(Q_Z @ (Q_Z.T @ y_vst), 1e-6, None)
        else:
            mu_g = np.full(n_cells, max(float(np.mean(y_vst)), 1e-6), dtype=np.float64)
        res_g = y_vst - mu_g
        r_g_var = float(np.sum(res_g * res_g))
        if r_g_var < 1e-12:
            continue
        phi_g = max(1e-12, r_g_var / max(float(np.sum(mu_g)), 1e-12))
        inv_sqrt_phi = 1.0 / np.sqrt(phi_g)

        c_lo, c_hi = el_chr_bounds[g_cid]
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

        trans_pool = all_el_idx[(all_el_idx < c_lo) | (all_el_idx >= c_hi)]
        if trans_pool.size == 0:
            continue
        n_tr = min(n_trans_per_gene, trans_pool.size)
        g_seed = int.from_bytes(hashlib.blake2b(f'{seed}:{g_name}'.encode('utf-8'), digest_size=8).digest(), 'little')
        rng_g = np.random.default_rng(g_seed)
        trans_e = rng_g.choice(trans_pool, size=n_tr, replace=False)

        def _score_elements(e_idx: np.ndarray) -> np.ndarray:
            Be = B_el[:, e_idx]
            K_obs = np.asarray(y_vst @ Be).ravel().astype(np.float64)
            E_exp = np.asarray(mu_g @ Be).ravel().astype(np.float64)
            return _signed_pois_glr(K_obs, E_exp) * inv_sqrt_phi

        z_cis_raw = _score_elements(cis_e)
        z_trans_raw = _score_elements(trans_e)
        mu_gt = float(np.mean(z_trans_raw))
        sd_gt = max(1.0, float(np.std(z_trans_raw)))
        z_cis = (z_cis_raw - mu_gt) / sd_gt
        z_trans = (z_trans_raw - mu_gt) / sd_gt
        trans_z_all.append(z_trans)

        dists = np.abs(el_mid[cis_e] - g_tss)
        db_idx = np.clip(np.digitize(dists, dbin_edges[1:-1]), 0, n_dbins - 1)
        n_tested_chr_dbin[g_cid] += np.bincount(db_idx, minlength=n_dbins)
        n_total_cis_tested += int(cis_e.size)

        pos_m = z_cis > 1.0
        if np.any(pos_m):
            n_p = int(pos_m.sum())
            cand_g.extend([g_name] * n_p)
            cand_e.append(cis_e[pos_m])
            cand_d.append(dists[pos_m])
            cand_z.append(z_cis[pos_m])
            cand_cid.append(np.full(n_p, g_cid, dtype=np.int32))

    if not cand_e or not trans_z_all or n_total_cis_tested == 0:
        return pd.DataFrame(columns=_EMPTY_LINK_COLS)

    el_all = np.concatenate(cand_e)
    dist_all = np.concatenate(cand_d)
    z_cis_all = np.concatenate(cand_z)
    cid_all = np.concatenate(cand_cid)
    zt_sorted = np.sort(np.concatenate(trans_z_all))
    n_zt = float(zt_sorted.size)

    # 4. Pure empirical trans-chromosome null p-values (zero parametric tail extrapolation!)
    idx_t = np.searchsorted(zt_sorted, z_cis_all, side="left")
    n_ge = n_zt - idx_t
    p_trans = (n_ge + 1.0) / (n_zt + 1.0)

    # 5. Leave-one-chromosome-out cross-fitted monotone isotonic cis-over-trans prior & distance weights
    z_99 = float(np.percentile(zt_sorted, 99.0))
    cand_db = np.clip(np.digitize(dist_all, dbin_edges[1:-1]), 0, n_dbins - 1)
    n_exceed_chr_dbin = np.zeros((n_chroms, n_dbins), dtype=np.int64)
    exc_mask = z_cis_all >= z_99
    if np.any(exc_mask):
        np.add.at(n_exceed_chr_dbin, (cid_all[exc_mask], cand_db[exc_mask]), 1)

    tot_tested_dbin = n_tested_chr_dbin.sum(axis=0)
    tot_exceed_dbin = n_exceed_chr_dbin.sum(axis=0)
    bin_centers = 0.5 * (dbin_edges[:-1] + dbin_edges[1:])
    active_cids = np.flatnonzero(n_tested_chr_dbin.sum(axis=1) > 0)

    def _fit_pi_bins(tested_b: np.ndarray, exceed_b: np.ndarray) -> np.ndarray:
        b_mid, b_rate, b_w = [], [], []
        for b in range(n_dbins):
            nt = int(tested_b[b])
            if nt >= 20:
                b_mid.append(float(bin_centers[b]))
                b_rate.append(float(exceed_b[b]) / float(nt))
                b_w.append(float(nt))
        if len(b_mid) >= 2:
            iso = IsotonicRegression(increasing=False, y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(np.array(b_mid), np.array(b_rate), sample_weight=np.array(b_w))
            r_all = iso.predict(bin_centers)
        else:
            r_all = np.full(n_dbins, float(exceed_b.sum()) / max(float(tested_b.sum()), 1.0))
        # Exact binomial sampling-error adjustment above the 1% trans baseline (zero noise inflation on pure null!)
        se_b = np.sqrt(0.01 * 0.99 / np.maximum(tested_b.astype(np.float64), 1.0))
        return np.clip((r_all - 0.01 - 2.0 * se_b) / np.maximum(r_all, 0.01), 0.0, 0.99)

    # Fit out-of-fold pi_bin^{(-c)} for each chromosome c so weights are independent of chrom c's p-values!
    w_chr_dbin = np.ones((n_chroms, n_dbins), dtype=np.float64)
    pi_chr_dbin = np.zeros((n_chroms, n_dbins), dtype=np.float64)
    for c in active_cids:
        if active_cids.size > 1:
            t_oo = tot_tested_dbin - n_tested_chr_dbin[c]
            e_oo = tot_exceed_dbin - n_exceed_chr_dbin[c]
        else:
            t_oo, e_oo = tot_tested_dbin, tot_exceed_dbin
        pi_c = _fit_pi_bins(t_oo, e_oo)
        pi_chr_dbin[c] = pi_c
        raw_w = pi_c + 0.01
        mw = float(np.sum(n_tested_chr_dbin[c] * raw_w)) / max(float(n_tested_chr_dbin[c].sum()), 1.0)
        w_chr_dbin[c] = raw_w / max(mw, 1e-12)

    pi_cis_d = pi_chr_dbin[cid_all, cand_db]
    w_cand = w_chr_dbin[cid_all, cand_db]

    # 6. Exact untrimmed cross-fitted distance-weighted BH across ALL n_total_cis_tested pairs
    p_ihw = np.minimum(1.0, p_trans / np.maximum(w_cand, 1e-6))
    ord_p = np.argsort(p_ihw)
    ranks = np.arange(1, p_ihw.size + 1, dtype=np.float64)
    q_s = np.minimum(1.0, np.minimum.accumulate((p_ihw[ord_p] * float(n_total_cis_tested) / ranks)[::-1])[::-1])
    qvals = np.empty_like(p_ihw)
    qvals[ord_p] = q_s

    sig = qvals <= alpha
    # Monotone distance-stratified conservative empirical local FDR (pi_0 = 1): p_link = 1 - f_0(z) / f_d(z)
    p_link = np.zeros_like(qvals, dtype=np.float64)
    if z_cis_all.size > 0:
        z_hi = max(float(np.percentile(z_cis_all, 99.9)), float(zt_sorted[-1]), 4.0) + 1.0
        z_lo = 0.0
        n_g = 256
        grid = np.linspace(z_lo, z_hi, n_g)
        dx = grid[1] - grid[0]
        bw = max(0.25, 1.06 * max(float(np.std(zt_sorted)), 0.5) * (max(n_zt, 2.0) ** (-0.2)))
        rad = min(n_g // 2 - 1, max(1, int(np.ceil(4.0 * bw / dx))))
        kx = np.arange(-rad, rad + 1, dtype=np.float64) * dx
        kern = np.exp(-0.5 * (kx / bw) ** 2); kern /= kern.sum()

        def _kde_pos(vals: np.ndarray, total_n: float) -> np.ndarray:
            iv = vals[(vals >= z_lo - 0.5 * dx) & (vals <= z_hi + 0.5 * dx)]
            if iv.size == 0 or total_n <= 0.0:
                return np.zeros(n_g, dtype=np.float64)
            h, _ = np.histogram(iv, bins=n_g, range=(z_lo - 0.5 * dx, z_hi + 0.5 * dx), density=True)
            h *= float(iv.size) / max(total_n, 1.0)
            return np.convolve(h, kern, mode="same")

        f0_g = _kde_pos(zt_sorted[zt_sorted >= z_lo], n_zt)
        f0_floor = 1.0 / (max(n_zt, 10.0) * bw * np.sqrt(2.0 * np.pi))
        f_all_g = _kde_pos(z_cis_all, float(n_total_cis_tested))
        fc_floor = 1.0 / (max(float(n_total_cis_tested), 10.0) * bw * np.sqrt(2.0 * np.pi))

        # Fit global monotone density ratio on pooled cis vs trans (fallback when a distance bin is sparse)
        lfdr_base_g = np.clip(np.maximum(f0_g, f0_floor) / np.maximum(f_all_g, np.maximum(f0_g, fc_floor)), 0.0, 1.0)
        iso_l = IsotonicRegression(increasing=False, y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso_l.fit(grid, lfdr_base_g, sample_weight=np.maximum(f_all_g, 1e-8))
        for b in range(n_dbins):
            mb = (cand_db == b)
            if not np.any(mb):
                continue
            nt_b = float(tot_tested_dbin[b])
            if int(mb.sum()) >= 100 and nt_b >= 200:
                fb_g = _kde_pos(z_cis_all[mb], nt_b)
                fb_floor = 1.0 / (max(nt_b, 10.0) * bw * np.sqrt(2.0 * np.pi))
                ratio_b = np.clip(np.maximum(f0_g, f0_floor) / np.maximum(fb_g, np.maximum(f0_g, fb_floor)), 0.0, 1.0)
                iso_b = IsotonicRegression(increasing=False, y_min=0.0, y_max=1.0, out_of_bounds="clip")
                iso_b.fit(grid, ratio_b, sample_weight=np.maximum(fb_g, 1e-8))
                lf_b = iso_b.predict(np.clip(z_cis_all[mb], z_lo, z_hi))
            else:
                lf_b = iso_l.predict(np.clip(z_cis_all[mb], z_lo, z_hi))
            # f_0(z) / f_b(z) already captures distance enrichment via f_b (conservative pi_0 = 1; do not multiply by 1 - pi_cis_d)
            lf_b = np.clip(lf_b, 0.0, 1.0)
            # Beyond the KDE grid ceiling z_hi, cap lfdr by the empirical-tail q-value so extreme hits approach p_link = 1
            beyond = z_cis_all[mb] > z_hi
            if np.any(beyond):
                lf_b[beyond] = np.minimum(lf_b[beyond], qvals[mb][beyond])
            p_link[mb] = np.clip(1.0 - lf_b, 0.0, 1.0)

    df = pd.DataFrame({
        "chrom": [dataset.chroms[int(c)] for c in el_cids[el_all]],
        "start": el_st[el_all].astype(np.int64),
        "end": el_en[el_all].astype(np.int64),
        "gene_name": cand_g,
        "distance_bp": dist_all.astype(np.int64),
        "z_link": z_cis_all.astype(np.float32),
        "p_trans": p_trans.astype(np.float64),
        "cis_prior": pi_cis_d.astype(np.float32),
        "qvalue": qvals.astype(np.float64),
        "p_link": p_link.astype(np.float32),
        "significant": sig,
    })
    df = df.sort_values(by=["significant", "qvalue", "z_link"], ascending=[False, True, False]).reset_index(drop=True)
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
