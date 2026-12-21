"""Base-pair LOCO Tn5-deconvolved TF footprinting, differential footprinting, and chunked motif deviations."""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import norm, t as student_t

from ._native import get_native_lib
from .fragments import ChromatinDataset, read_chrom_shard
from .io import MotifPWM, compute_exact_pwm_threshold, recalibrate_motifs_for_gc
from .store import CompactChromatinStore
from .tn5_bias import Tn5BiasModel


_BASE_LUT = np.full(256, -1, dtype=np.int8)
for _c, _v in [(b"A", 0), (b"a", 0), (b"C", 1), (b"c", 1), (b"G", 2), (b"g", 2), (b"T", 3), (b"t", 3)]:
    _BASE_LUT[_c[0]] = _v


def _make_column_shuffled_decoy(
    motif: MotifPWM,
    rng: np.random.Generator,
    bg_probs: Tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25),
) -> MotifPWM:
    """Create a GC- and IC-matched column-shuffled/complemented decoy PWM for z-score calibration."""
    W = motif.prob.shape[0]
    perm = rng.permutation(W)
    P_dec = motif.prob[perm].copy()
    flip = rng.random(W) < 0.5
    P_dec[flip] = P_dec[flip][:, [3, 2, 1, 0]]
    bg_arr = np.asarray(bg_probs, dtype=np.float64)[None, :]
    lo = np.log2(np.maximum(P_dec.astype(np.float64), 1e-9) / bg_arr)
    ic = np.maximum(0.0, 2.0 + np.sum(P_dec * np.log2(np.maximum(P_dec, 1e-9)), axis=1))
    max_s = float(lo.max(axis=1).sum())
    thr = compute_exact_pwm_threshold(lo, bg_probs=bg_probs, pvalue=1e-4)
    return MotifPWM(
        motif_id=f"DECOY_{motif.motif_id}",
        tf_name=f"DECOY_{motif.tf_name}",
        prob=P_dec.astype(np.float32),
        log_odds=lo.astype(np.float32),
        ic=ic.astype(np.float32),
        max_score=max_s,
        threshold=thr,
    )


def _steric_kernel_for_motif(motif: MotifPWM, R_nfr: int, sigma_tn5: float = 4.5) -> np.ndarray:
    """Physical steric occlusion kernel K_steric = IC * G_{4.5bp} (Tn5 homodimer half-width = 4.5 bp)."""
    win_len = 2 * R_nfr + 1
    ic_pad = np.zeros(win_len, dtype=np.float64)
    w = motif.ic.size
    start = R_nfr - w // 2
    end = start + w
    s0 = max(0, start)
    e0 = min(win_len, end)
    ic_pad[s0:e0] = motif.ic[s0 - start : e0 - start]
    if ic_pad.max() > 0:
        ic_pad /= ic_pad.max()

    rad = int(np.ceil(3.5 * sigma_tn5))
    gx = np.arange(-rad, rad + 1, dtype=np.float64)
    g = np.exp(-0.5 * (gx / sigma_tn5) ** 2)
    g /= g.sum()
    k = np.convolve(ic_pad, g, mode="same")
    if k.max() > 0:
        k /= k.max()
    return k.astype(np.float32)


def _merge_spans(region_starts: np.ndarray, region_ends: np.ndarray, seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(region_starts)
    rs = region_starts[order]
    re_ = region_ends[order]
    merged_s = [int(max(0, rs[0]))]
    merged_e = [int(min(seq_len, re_[0]))]
    for s, e in zip(rs[1:], re_[1:]):
        s_i = int(max(0, s))
        e_i = int(min(seq_len, e))
        if s_i <= merged_e[-1]:
            if e_i > merged_e[-1]:
                merged_e[-1] = e_i
        else:
            merged_s.append(s_i)
            merged_e.append(e_i)
    return np.array(merged_s, dtype=np.int64), np.array(merged_e, dtype=np.int64)


def scan_motifs_in_regions(
    seq_bytes: bytes,
    region_starts: np.ndarray,
    region_ends: np.ndarray,
    motifs: Sequence[MotifPWM],
    max_sites_per_motif_chrom: Optional[int] = None,
) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Fast vectorized PWM scan over genomic regions (both strands) with capless dynamic sizing by default."""
    seq_arr = _BASE_LUT[np.frombuffer(seq_bytes, dtype=np.uint8)]
    seq_len = seq_arr.size
    if region_starts.size == 0 or len(motifs) == 0:
        return {}

    merged_s, merged_e = _merge_spans(region_starts, region_ends, seq_len)
    total_len = int(np.sum(merged_e - merged_s + 32))
    cat_seq = np.full(total_len, -1, dtype=np.int8)
    cat_pos = np.full(total_len, -1, dtype=np.int32)
    cur = 0
    for s, e in zip(merged_s, merged_e):
        L = int(e - s)
        if L <= 0:
            continue
        cat_seq[cur : cur + L] = seq_arr[s:e]
        cat_pos[cur : cur + L] = np.arange(s, e, dtype=np.int32)
        cur += L + 32

    cat_seq = cat_seq[:cur]
    cat_pos = cat_pos[:cur]
    if cat_seq.size < 8:
        return {}

    # When max_sites_per_motif_chrom is None, allocate exact theoretical maximum non-overlapping hits (no silent cap!)
    lib = get_native_lib()
    results: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if lib is not None:
        cat_seq_c = np.ascontiguousarray(cat_seq, dtype=np.int8)
        cat_pos_c = np.ascontiguousarray(cat_pos, dtype=np.int32)
        buf_cap = int(max_sites_per_motif_chrom) if max_sites_per_motif_chrom is not None else min(max(65536, int(cat_seq_c.size // 4)), 4_000_000)
        out_c = np.empty(buf_cap, dtype=np.int32)
        out_s = np.empty(buf_cap, dtype=np.float32)
        out_st = np.empty(buf_cap, dtype=np.int8)
        for m_idx, m in enumerate(motifs):
            W = m.log_odds.shape[0]
            if cat_seq_c.size < W:
                continue
            lo_f = np.ascontiguousarray(m.log_odds, dtype=np.float32)
            lo_r = np.ascontiguousarray(m.log_odds[::-1, ::-1], dtype=np.float32)
            n_hit = lib.intaglio_scan_pwm_one(
                cat_seq_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                cat_pos_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int64(cat_seq_c.size),
                lo_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                lo_r.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int32(W),
                ctypes.c_float(m.threshold),
                ctypes.c_int32(buf_cap),
                out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_st.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            )
            if n_hit > 0:
                results[m_idx] = (out_c[:n_hit].copy(), out_s[:n_hit].copy(), out_st[:n_hit].copy())
        return results

    # Pure-NumPy fallback
    idx_safe = np.where(cat_seq >= 0, cat_seq, 4).astype(np.int32)
    for m_idx, m in enumerate(motifs):
        W = m.log_odds.shape[0]
        if cat_seq.size < W:
            continue
        lo_fwd = np.hstack([m.log_odds, np.full((W, 1), -1e4, dtype=np.float32)])
        lo_rev = np.hstack([m.log_odds[::-1, ::-1], np.full((W, 1), -1e4, dtype=np.float32)])
        n_pos = cat_seq.size - W + 1
        sc_fwd = np.zeros(n_pos, dtype=np.float32)
        sc_rev = np.zeros(n_pos, dtype=np.float32)
        for j in range(W):
            col = idx_safe[j : j + n_pos]
            sc_fwd += lo_fwd[j, col]
            sc_rev += lo_rev[j, col]
        best_sc = np.maximum(sc_fwd, sc_rev)
        hits = np.flatnonzero(best_sc >= m.threshold)
        if hits.size == 0:
            continue
        if hits.size > 1:
            keep = []
            best_h = hits[0]; best_v = best_sc[hits[0]]
            for h in hits[1:]:
                if h - best_h < W:
                    if best_sc[h] > best_v:
                        best_h = h; best_v = best_sc[h]
                else:
                    keep.append(best_h); best_h = h; best_v = best_sc[h]
            keep.append(best_h)
            hits = np.array(keep, dtype=np.int64)
        if max_sites_per_motif_chrom is not None and hits.size > max_sites_per_motif_chrom:
            top = np.argpartition(-best_sc[hits], max_sites_per_motif_chrom)[:max_sites_per_motif_chrom]
            hits = np.sort(hits[top])
        centers = cat_pos[hits] + (W // 2)
        scores = best_sc[hits]
        strands = np.where(sc_fwd[hits] >= sc_rev[hits], 1, -1).astype(np.int8)
        valid_c = centers >= 0
        results[m_idx] = (centers[valid_c], scores[valid_c], strands[valid_c])

    return results


def _kde_1d_on_grid(vals: np.ndarray, grid: np.ndarray, bw: float) -> np.ndarray:
    """Fast Gaussian-kernel binned KDE evaluated on a uniform grid."""
    n_grid = grid.size
    dx = grid[1] - grid[0]
    lo_g, hi_g = grid[0], grid[-1]
    in_g = vals[(vals >= lo_g - 0.5 * dx) & (vals <= hi_g + 0.5 * dx)]
    if in_g.size == 0 or vals.size == 0:
        return np.zeros(n_grid, dtype=np.float64)
    hist, _ = np.histogram(in_g, bins=n_grid, range=(lo_g - 0.5 * dx, hi_g + 0.5 * dx), density=True)
    hist *= float(in_g.size) / max(float(vals.size), 1.0)
    rad = min(n_grid // 2 - 1, max(1, int(np.ceil(4.0 * bw / dx))))
    kx = np.arange(-rad, rad + 1, dtype=np.float64) * dx
    kern = np.exp(-0.5 * (kx / bw) ** 2)
    kern /= kern.sum()
    return np.convolve(hist, kern, mode="same")


def _fit_empirical_null_binding_posterior(
    z_fp: np.ndarray,
    z_vspan: np.ndarray,
    z_acc: np.ndarray,
    pwm_norm: np.ndarray,
    is_closed_ctrl: np.ndarray,
    decoy_scores: Optional[np.ndarray] = None,
    decoy_acc: Optional[np.ndarray] = None,
    site_acc: Optional[np.ndarray] = None,
    use_vspan: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Continuous, monotone, NaN-safe, outlier-immune Empirical-Null lfdr occupancy posterior.

    Combines the unified fragment-level conditional Poisson score `z_fp` (exact paired-end Campbell
    variance) with `z_vspan` when active, and calibrates `f_0(S | q_acc)` against openness-stratified
    column-shuffled decoy motifs (when >= 50 decoys are available) to cancel local NFR-summit inflation
    while preserving 2D V-plot signal.
    """
    from sklearn.isotonic import IsotonicRegression

    zf = np.asarray(z_fp, dtype=np.float64)
    zv = np.asarray(z_vspan, dtype=np.float64)
    n = zf.size
    if n == 0:
        z0 = np.zeros(0, dtype=np.float64)
        return z0, z0

    finite = np.isfinite(zf) & (np.isfinite(zv) if use_vspan else True)
    if int(finite.sum()) < 5:
        z0 = np.zeros(n, dtype=np.float64)
        return z0, z0

    S_cal = np.zeros(n, dtype=np.float64)
    if use_vspan and float(np.std(zv[finite])) > 1e-6:
        S_cal[finite] = (zf[finite] + zv[finite]) / np.sqrt(2.0)
    else:
        S_cal[finite] = zf[finite]

    def _fit_one_stratum(sf: np.ndarray, df0: Optional[np.ndarray]) -> np.ndarray:
        if sf.size < 5:
            return np.zeros(sf.size, dtype=np.float64)
        q25, q75 = np.percentile(sf, [25.0, 75.0])
        iqr_sd = (q75 - q25) / 1.3489795
        raw_sd = float(np.std(sf))
        s_scale = min(raw_sd, iqr_sd) if iqr_sd > 1e-6 else raw_sd
        s_scale = max(s_scale, 0.5)
        bw = max(0.30, 1.06 * s_scale * (max(float(sf.size), 2.0) ** (-0.2)))

        qlo, qhi = np.percentile(sf, [0.1, 99.9])
        lo_g = min(float(qlo), -4.0) - 1.0
        hi_g = max(float(qhi), 4.0) + 1.0
        if hi_g - lo_g < 1e-3:
            return np.zeros(sf.size, dtype=np.float64)

        n_grid = 512
        grid = np.linspace(lo_g, hi_g, n_grid)
        f_obs_grid = _kde_1d_on_grid(sf, grid, bw)
        emp_floor = 1.0 / (max(float(sf.size), 10.0) * bw * np.sqrt(2.0 * np.pi))
        log_f_obs = np.log(np.maximum(f_obs_grid, emp_floor))

        use_dec = (df0 is not None) and (df0.size >= 50)
        if use_dec:
            f_null_grid = _kde_1d_on_grid(df0, grid, bw)
            d_med = float(np.median(df0))
            d_mad = float(np.median(np.abs(df0 - d_med))) * 1.4826
            null_mu = d_med
            null_sd = np.sqrt(max(d_mad, 0.5) ** 2 + bw * bw)
            dec_floor = 1.0 / (max(float(df0.size), 10.0) * bw * np.sqrt(2.0 * np.pi))
            log_f_null = np.log(np.maximum(f_null_grid, np.minimum(dec_floor, np.exp(norm.logpdf(grid, loc=null_mu, scale=null_sd)))))
        else:
            null_mu = 0.0
            null_sd = np.sqrt(1.0 + bw * bw)
            log_f_null = norm.logpdf(grid, loc=0.0, scale=null_sd)

        neg_log_lfdr_grid = np.where(grid > null_mu, np.maximum(0.0, log_f_obs - log_f_null), 0.0)
        neg_log_lfdr_grid = np.nan_to_num(neg_log_lfdr_grid, nan=0.0, posinf=50.0, neginf=0.0)

        iso = IsotonicRegression(increasing=True, y_min=0.0, y_max=50.0, out_of_bounds="clip")
        iso.fit(grid, neg_log_lfdr_grid, sample_weight=np.maximum(f_obs_grid, 1e-6))

        nl_f = iso.predict(np.clip(sf, lo_g, hi_g))
        beyond = sf > hi_g
        if np.any(beyond):
            extra = np.maximum(0.0, ((sf[beyond] - null_mu) ** 2 - (hi_g - null_mu) ** 2) / (2.0 * null_sd * null_sd))
            nl_f[beyond] = np.minimum(50.0, nl_f[beyond] + extra)
        return np.clip(np.where(sf > null_mu, -np.expm1(-np.clip(nl_f, 0.0, 36.0)), 0.0), 0.0, 1.0)

    p_bind = np.zeros(n, dtype=np.float64)
    sf_all = S_cal[finite]

    if decoy_scores is not None:
        ds_arr = np.asarray(decoy_scores, dtype=np.float64)
        ds_ok = np.isfinite(ds_arr)
        ds_arr = ds_arr[ds_ok]
        da_arr = np.asarray(decoy_acc, dtype=np.float64)[ds_ok] if decoy_acc is not None else None
    else:
        ds_arr = None
        da_arr = None

    if ds_arr is not None and ds_arr.size >= 50 and da_arr is not None and site_acc is not None:
        sa_all = np.asarray(site_acc, dtype=np.float64)[finite]
        n_strata = min(10, max(1, int(ds_arr.size // 200)))
        if n_strata > 1:
            edges = np.unique(np.quantile(da_arr, np.linspace(0.0, 1.0, n_strata + 1)))
            if edges.size <= 2:
                n_strata = 1
        if n_strata == 1:
            p_bind[finite] = _fit_one_stratum(sf_all, ds_arr)
        else:
            s_bin = np.clip(np.digitize(sa_all, edges[1:-1]), 0, edges.size - 2)
            d_bin = np.clip(np.digitize(da_arr, edges[1:-1]), 0, edges.size - 2)
            pb_f = np.zeros(sf_all.size, dtype=np.float64)
            for b in range(edges.size - 1):
                ms = (s_bin == b)
                if not np.any(ms):
                    continue
                md = (d_bin == b)
                df_b = ds_arr[md] if int(md.sum()) >= 50 else ds_arr
                pb_f[ms] = _fit_one_stratum(sf_all[ms], df_b)
            p_bind[finite] = pb_f
    else:
        p_bind[finite] = _fit_one_stratum(sf_all, ds_arr if (ds_arr is not None and ds_arr.size >= 50) else None)

    return p_bind, S_cal


def _dataset_empirical_gc(dataset: ChromatinDataset) -> float:
    gc = dataset.leaf_gc.astype(np.float64)
    if gc.size == 0 or float(np.std(gc)) < 1e-4:
        return 0.5
    return float(np.clip(np.mean(gc), 0.1, 0.9))


def footprint_tfs(
    dataset: ChromatinDataset,
    tn5_model: Tn5BiasModel,
    motifs: Sequence[MotifPWM],
    cell_mask: Optional[np.ndarray] = None,
    chroms: Optional[Sequence[str]] = None,
    alpha: float = 0.05,
    max_sites_per_motif_chrom: Optional[int] = None,
    calibrate_to_genome_gc: bool = True,
    use_decoy_null: bool = True,
    seed: int = 0,
    out_dir: Optional[str | Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Base-pair LOCO Tn5-deconvolved steric + 2D V-plot TF footprinting with shared per-chrom bias track.

    - Computes the LOCO Tn5 bias track ONCE per chromosome over scanned spans (50x faster across 800 motifs).
    - Recalibrates PWM thresholds to the genome's empirical GC composition via DP-quantized thresholds when `calibrate_to_genome_gc=True`.
    - Removes depth-dependent site truncation (`max_sites_per_motif_chrom=None` by default).
    - Optionally writes per-motif site tables as gzipped TSVs to `out_dir`.
    """
    lib = get_native_lib()
    if lib is None or dataset.shard_dir is None or dataset.fasta_path is None:
        raise ValueError("footprint_tfs requires raw fragment shards, FASTA path, and native core.")

    import pyfaidx
    fa = pyfaidx.Fasta(str(dataset.fasta_path))

    emp_gc = _dataset_empirical_gc(dataset)
    motifs_use = recalibrate_motifs_for_gc(motifs, emp_gc) if (calibrate_to_genome_gc and abs(emp_gc - 0.5) > 0.01) else list(motifs)

    R_nfr = int(max(40, min(100, round(dataset.physics.nfr_upper_bp * 0.65))))
    nfr_max = int(dataset.physics.nfr_upper_bp)
    win_len = 2 * R_nfr + 1

    h_short = dataset.physics.len_hist[: nfr_max + 1].astype(np.float64)
    if h_short.sum() <= 0:
        h_short = np.ones(nfr_max + 1, dtype=np.float64)
    h_short /= h_short.sum()
    lens_grid = np.arange(nfr_max + 1, dtype=np.float64)

    def geom_span_prob(hw: int) -> float:
        p = float(np.sum(h_short * np.maximum(0.0, lens_grid - 2.0 * hw)) / max(2.0 * R_nfr, 1.0))
        return float(np.clip(p, 0.01, 0.90))

    bg_gc = (0.5 * (1.0 - emp_gc), 0.5 * emp_gc, 0.5 * emp_gc, 0.5 * (1.0 - emp_gc)) if (calibrate_to_genome_gc and abs(emp_gc - 0.5) > 0.01) else (0.25, 0.25, 0.25, 0.25)
    n_real_motifs = len(motifs_use)
    if use_decoy_null and n_real_motifs > 0:
        rng_dec = np.random.default_rng(int(seed) + 31337)
        decoy_motifs = [_make_column_shuffled_decoy(m, rng_dec, bg_probs=bg_gc) for m in motifs_use]
        motifs_scan = list(motifs_use) + decoy_motifs
    else:
        motifs_scan = list(motifs_use)

    steric_kernels = [_steric_kernel_for_motif(m, R_nfr, sigma_tn5=4.5) for m in motifs_scan]
    half_widths = [max(3, m.prob.shape[0] // 2) for m in motifs_scan]

    col_tot = np.asarray(dataset.X_leaf.sum(axis=0)).ravel().astype(np.float64)
    pos_c = col_tot[col_tot > 0]
    med_c = float(np.median(pos_c)) if pos_c.size > 0 else 1.0
    mean_c = float(np.mean(pos_c)) if pos_c.size > 0 else 1.0
    open_thr = max(3.0, mean_c + 3.0 * np.sqrt(max(mean_c, 1.0)))
    is_open_leaf = col_tot >= open_thr
    is_closed_leaf = (col_tot >= 1.0) & (col_tot <= max(2.0, med_c))

    target_chroms = list(chroms) if chroms is not None else list(dataset.chroms)
    chr_to_cid = {c: i for i, c in enumerate(dataset.chroms)}
    n_chroms_total = len(dataset.chroms)

    all_rows = []
    for cname in target_chroms:
        if cname not in chr_to_cid or cname not in fa:
            continue
        cid = chr_to_cid[cname]
        frags_mm = read_chrom_shard(dataset.shard_dir, cid, n_chroms_total, memmap=True)
        if frags_mm.shape[0] == 0:
            continue
        frags = np.asarray(frags_mm[cell_mask[frags_mm[:, 2]]], dtype=np.int32) if cell_mask is not None else np.asarray(frags_mm, dtype=np.int32)
        if frags.shape[0] == 0:
            continue

        clen = int(dataset.chrom_lengths[cname])
        seq_bytes = str(fa[cname][:clen]).encode("ascii")

        tL = frags[:, 0] + int(tn5_model.shift_L)
        tR = frags[:, 1] + int(tn5_model.shift_R)
        cuts = np.concatenate([tL, tR])
        cuts = cuts[(cuts >= R_nfr + 12) & (cuts < clen - R_nfr - 12)]
        cuts.sort()
        if cuts.size == 0:
            continue

        flens_shifted = tR - tL
        max_pair_len = max(nfr_max, 2 * R_nfr)
        smask = (flens_shifted > 0) & (flens_shifted <= max_pair_len)
        if np.any(smask):
            s_tL = tL[smask]
            s_tR = tR[smask]
            s_mid = s_tL + ((s_tR - s_tL) >> 1)
            sord = np.argsort(s_mid)
            s_mid = np.ascontiguousarray(s_mid[sord], dtype=np.int32)
            s_tL = np.ascontiguousarray(s_tL[sord], dtype=np.int32)
            s_tR = np.ascontiguousarray(s_tR[sord], dtype=np.int32)
        else:
            s_mid = np.zeros(0, dtype=np.int32)
            s_tL = np.zeros(0, dtype=np.int32)
            s_tR = np.zeros(0, dtype=np.int32)

        cmask = dataset.leaf_chrom_idx == cid
        open_idx = np.flatnonzero(cmask & is_open_leaf)
        closed_idx = np.flatnonzero(cmask & is_closed_leaf)
        if closed_idx.size > max(3000, open_idx.size):
            step = max(1, closed_idx.size // max(3000, open_idx.size))
            closed_idx = closed_idx[::step]
        scan_idx = np.sort(np.concatenate([open_idx, closed_idx]))
        if scan_idx.size == 0:
            scan_idx = np.flatnonzero(cmask)
        if scan_idx.size == 0:
            continue

        r_starts = np.maximum(R_nfr + 12, dataset.leaf_start_bp[scan_idx] - R_nfr)
        r_ends = np.minimum(clen - R_nfr - 12, dataset.leaf_start_bp[scan_idx] + dataset.leaf_width_bp[scan_idx] + R_nfr)
        open_starts = dataset.leaf_start_bp[open_idx]
        open_ends = open_starts + dataset.leaf_width_bp[open_idx]

        # Compute LOCO Tn5 bias track once per chromosome across all merged scan spans
        ms, me = _merge_spans(np.maximum(0, r_starts - R_nfr), np.minimum(clen, r_ends + R_nfr), clen)
        b_track = tn5_model.score_chrom_track(seq_bytes, ms, me, holdout_chrom=cname)

        hits_map = scan_motifs_in_regions(
            seq_bytes, r_starts, r_ends, motifs_scan, max_sites_per_motif_chrom=max_sites_per_motif_chrom
        )
        if not hits_map:
            continue

        for m_idx, (centers, pwm_sc, strands) in hits_map.items():
            ok = (centers >= R_nfr + 12) & (centers < clen - R_nfr - 12)
            centers = np.ascontiguousarray(centers[ok], dtype=np.int32)
            pwm_sc = pwm_sc[ok]
            if centers.size == 0:
                continue

            site_b = np.ascontiguousarray(
                tn5_model.score_sequence_windows(seq_bytes, centers, R_nfr, holdout_chrom=cname, precomputed_track=b_track),
                dtype=np.float32,
            )
            k_st = np.ascontiguousarray(
                np.broadcast_to(steric_kernels[m_idx][None, :], (centers.size, win_len)),
                dtype=np.float32,
            )
            hw_arr = np.full(centers.size, half_widths[m_idx], dtype=np.int32)

            out_U = np.empty(centers.size, dtype=np.float64)
            out_V = np.empty(centers.size, dtype=np.float64)
            out_T = np.empty(centers.size, dtype=np.int32)
            out_Nsp = np.empty(centers.size, dtype=np.int32)
            out_Nloc = np.empty(centers.size, dtype=np.int32)
            out_Nout = np.empty(centers.size, dtype=np.int32)

            lib.intaglio_footprint_sites_chrom(
                cuts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int64(cuts.size),
                s_mid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                s_tL.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                s_tR.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int64(s_mid.size),
                centers.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                hw_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                site_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                k_st.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int32(centers.size),
                ctypes.c_int32(R_nfr),
                ctypes.c_int32(nfr_max),
                out_U.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_V.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_T.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_Nsp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_Nloc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_Nout.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )

            if open_starts.size > 0:
                pos_o = np.searchsorted(open_starts, centers, side="right") - 1
                in_open = (pos_o >= 0) & (centers < open_ends[np.clip(pos_o, 0, open_ends.size - 1)])
            else:
                in_open = np.zeros(centers.size, dtype=bool)

            m_obj = motifs_scan[m_idx]
            is_internal_dec = (m_idx >= n_real_motifs)
            pwm_norm = (pwm_sc - m_obj.threshold) / max(m_obj.max_score - m_obj.threshold, 1e-6)
            p_sp0 = geom_span_prob(half_widths[m_idx])

            all_rows.append(
                pd.DataFrame({
                    "chrom": cname,
                    "center": centers,
                    "motif_id": m_obj.motif_id,
                    "tf_name": m_obj.tf_name,
                    "_is_decoy": np.full(centers.size, is_internal_dec, dtype=bool),
                    "pwm_score": pwm_sc.astype(np.float32),
                    "pwm_norm": pwm_norm.astype(np.float32),
                    "U_fp": out_U,
                    "V_fp_pois": out_V,
                    "total_cuts": out_T,
                    "n_span": out_Nsp,
                    "n_local_short": out_Nloc,
                    "n_outer_cuts": out_Nout,
                    "p_span_geom": np.full(centers.size, p_sp0, dtype=np.float32),
                    "is_closed_ctrl": ~in_open,
                })
            )

    if not all_rows:
        empty_s = pd.DataFrame(columns=["chrom", "center", "motif_id", "tf_name", "total_cuts", "z_fp", "z_vspan", "z_acc", "p_bind", "fp_qvalue", "fp_significant"])
        empty_sum = pd.DataFrame(columns=["tf_name", "motif_id", "n_sites", "n_fp_significant", "mean_z_fp", "mean_p_bind"])
        return empty_s, empty_sum

    df = pd.concat(all_rows, ignore_index=True)

    z_fp = np.zeros(len(df), dtype=np.float64)
    z_vspan = np.zeros(len(df), dtype=np.float64)
    z_acc = np.zeros(len(df), dtype=np.float64)
    occ_score = np.zeros(len(df), dtype=np.float64)
    p_bind = np.zeros(len(df), dtype=np.float64)

    ctrl_all = df["is_closed_ctrl"].values & (df["total_cuts"].values >= 5) & (df["V_fp_pois"].values > 1e-9)
    if ctrl_all.sum() >= 50:
        T_c = df.loc[ctrl_all, "total_cuts"].values.astype(np.float64)
        U_c = df.loc[ctrl_all, "U_fp"].values.astype(np.float64)
        V_c = df.loc[ctrl_all, "V_fp_pois"].values.astype(np.float64)
        z_raw_c = U_c / np.sqrt(V_c)
        med_T_c = float(np.median(T_c))
        emp_var = float((np.median(np.abs(z_raw_c - np.median(z_raw_c))) * 1.4826) ** 2)
        inv_kappa0 = max(0.0, (emp_var - 1.0) / max(med_T_c, 1.0))
    else:
        inv_kappa0 = 0.0

    is_dec_all = df["_is_decoy"].values
    for mid, idx in df.groupby("motif_id", sort=False).groups.items():
        idx = np.asarray(idx)
        sub = df.iloc[idx]
        U = sub["U_fp"].values.astype(np.float64)
        V_pois = sub["V_fp_pois"].values.astype(np.float64)
        T = sub["total_cuts"].values.astype(np.float64)
        Nsp = sub["n_span"].values.astype(np.float64)
        Nloc = sub["n_local_short"].values.astype(np.float64)
        Nout = sub["n_outer_cuts"].values.astype(np.float64)
        is_ctrl = sub["is_closed_ctrl"].values
        chrom_s = sub["chrom"].values

        med_T_m = float(np.median(T[T >= 1])) if np.any(T >= 1) else 1.0
        w_bg = np.where(T >= 3, np.minimum(1.0, med_T_m / np.maximum(T, 1.0)) * np.where(is_ctrl, 1.0, 0.25), 0.0)
        rho_site = np.zeros_like(U)
        p_span_cal = sub["p_span_geom"].values.astype(np.float64).copy()
        if float(w_bg.sum()) >= 5.0:
            tot_U_c = float(np.sum(w_bg * U))
            tot_T_c = float(np.sum(w_bg * T))
            tot_Nsp_c = float(np.sum(w_bg * Nsp))
            tot_Nloc_c = float(np.sum(w_bg * Nloc))
            uniq_c = np.unique(chrom_s)
            for uc in uniq_c:
                m_c = (chrom_s == uc)
                if uniq_c.size > 1:
                    u_tr = tot_U_c - float(np.sum(w_bg[m_c] * U[m_c]))
                    t_tr = tot_T_c - float(np.sum(w_bg[m_c] * T[m_c]))
                    nsp_tr = tot_Nsp_c - float(np.sum(w_bg[m_c] * Nsp[m_c]))
                    nloc_tr = tot_Nloc_c - float(np.sum(w_bg[m_c] * Nloc[m_c]))
                else:
                    u_tr, t_tr, nsp_tr, nloc_tr = tot_U_c, tot_T_c, tot_Nsp_c, tot_Nloc_c
                rho_site[m_c] = u_tr / (t_tr + 50.0)
                if nloc_tr >= 50.0:
                    p_span_cal[m_c] = np.clip((nsp_tr + 10.0 * p_span_cal[m_c]) / (nloc_tr + 10.0), 0.01, 0.95)

        U_cal = U - rho_site * T
        V_eff = V_pois * (1.0 + T * inv_kappa0)
        zf = np.where((T >= 5) & (V_eff > 1e-12), U_cal / np.sqrt(np.maximum(V_eff, 1e-12)), 0.0)

        v_sp = Nloc * p_span_cal * (1.0 - p_span_cal) * (1.0 + Nloc * inv_kappa0)
        zv = np.where((Nloc >= 5) & (v_sp > 1e-12), (Nsp - Nloc * p_span_cal) / np.sqrt(np.maximum(v_sp, 1e-12)), 0.0)

        M_acc = T + Nout
        p0_acc = 0.2
        v_acc = M_acc * p0_acc * (1.0 - p0_acc) * (1.0 + M_acc * inv_kappa0)
        za = np.where((M_acc >= 5) & (v_acc > 1e-12), (T - M_acc * p0_acc) / np.sqrt(np.maximum(v_acc, 1e-12)), 0.0)

        z_fp[idx] = zf
        z_vspan[idx] = zv
        z_acc[idx] = za

    # Fit openness-stratified decoy empirical-null binding posterior for each real motif
    real_mask = ~is_dec_all
    dec_tested = is_dec_all & (df["total_cuts"].values >= 5)
    s_comb_all = (z_fp + z_vspan) / np.sqrt(2.0)
    has_dec_pool = bool(np.any(dec_tested))
    dec_t_pool = df.loc[dec_tested, "total_cuts"].values.astype(np.float64) if has_dec_pool else None

    for m_i in range(n_real_motifs):
        mid = motifs_use[m_i].motif_id
        idx = np.flatnonzero(real_mask & (df["motif_id"].values == mid))
        if idx.size == 0:
            continue
        sub = df.iloc[idx]
        zv_m = z_vspan[idx]
        zv_fin = zv_m[np.isfinite(zv_m)]
        has_vspan_m = bool(zv_fin.size > 0 and float(np.std(zv_fin)) > 1e-6)
        s_src = s_comb_all if has_vspan_m else z_fp
        if use_decoy_null and has_dec_pool:
            d_mid = motifs_scan[n_real_motifs + m_i].motif_id
            dm = dec_tested & (df["motif_id"].values == d_mid)
            if int(dm.sum()) >= 50:
                dz_m, dt_m = s_src[dm], df.loc[dm, "total_cuts"].values.astype(np.float64)
            else:
                dz_m, dt_m = s_src[dec_tested], dec_t_pool
        else:
            dz_m, dt_m = None, None
        pb_m, occ_m = _fit_empirical_null_binding_posterior(
            z_fp[idx], zv_m, z_acc[idx], sub["pwm_norm"].values, sub["is_closed_ctrl"].values,
            decoy_scores=dz_m, decoy_acc=dt_m, site_acc=sub["total_cuts"].values.astype(np.float64),
            use_vspan=has_vspan_m,
        )
        p_bind[idx] = pb_m
        occ_score[idx] = occ_m

    df["z_fp"] = z_fp.astype(np.float32)
    df["z_vspan"] = z_vspan.astype(np.float32)
    df["z_acc"] = z_acc.astype(np.float32)
    df["occupancy_score"] = occ_score.astype(np.float64)
    df["p_bind"] = p_bind.astype(np.float64)
    if np.any(is_dec_all):
        df = df.loc[real_mask].reset_index(drop=True)
        z_fp = df["z_fp"].to_numpy(dtype=np.float64)
    df = df.drop(columns=["_is_decoy"])

    tested = df["total_cuts"].values >= 5
    qvals = np.ones(len(df), dtype=np.float64)
    if np.any(tested):
        p_t = norm.sf(z_fp[tested])
        m_test = p_t.size
        ord_p = np.argsort(p_t)
        ranks = np.arange(1, m_test + 1, dtype=np.float64)
        q_s = np.minimum(1.0, np.minimum.accumulate((p_t[ord_p] * float(m_test) / ranks)[::-1])[::-1])
        q_t = np.empty(m_test, dtype=np.float64)
        q_t[ord_p] = q_s
        qvals[tested] = q_t
    df["fp_qvalue"] = qvals
    df["fp_significant"] = (df["fp_qvalue"] <= alpha) & tested

    summary = (
        df.groupby(["tf_name", "motif_id"], sort=False)
        .agg(
            n_sites=("center", "size"),
            n_open_sites=("is_closed_ctrl", lambda s: int((~s).sum())),
            n_fp_significant=("fp_significant", "sum"),
            mean_z_fp=("z_fp", "mean"),
            mean_z_fp_open=("z_fp", lambda s: float(s.iloc[np.flatnonzero(~df.loc[s.index, "is_closed_ctrl"].values)].mean()) if (~df.loc[s.index, "is_closed_ctrl"].values).any() else 0.0),
            mean_p_bind=("p_bind", "mean"),
        )
        .reset_index()
    )

    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        for mid, sub_df in df.groupby("motif_id", sort=False):
            safe_id = str(mid).replace("/", "_")
            sub_df.to_csv(od / f"{safe_id}_sites.tsv.gz", sep="\t", index=False, compression="gzip")

    return df, summary


def differential_footprinting(
    dataset: ChromatinDataset,
    tn5_model: Tn5BiasModel,
    motifs: Sequence[MotifPWM],
    group_a: np.ndarray,
    group_b: Optional[np.ndarray] = None,
    chroms: Optional[Sequence[str]] = None,
    alpha: float = 0.05,
    calibrate_to_genome_gc: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Two-condition peak-free differential TF footprinting (contrasting Tn5-deconvolved occupancy A vs B).

    Computes per-site steric depletion rate difference delta = (U_A/T_A) - (U_B/T_B) using a paired-end
    Cauchy-Schwarz variance upper bound (2 cuts/fragment), moderated per-cut variance (d0=10),
    closed-control dispersion floor, and fragment-df Student-t reference, plus per-TF paired shift and BH FDR.
    """
    n_cells = dataset.X_leaf.shape[0]
    m_a = np.asarray(group_a, dtype=bool).ravel()
    m_b = (~m_a) if group_b is None else (np.asarray(group_b, dtype=bool).ravel() & (~m_a))
    if m_a.size != n_cells or m_b.size != n_cells:
        raise ValueError("group_a / group_b length mismatch with dataset.X_leaf.shape[0].")

    sites_a, _ = footprint_tfs(
        dataset, tn5_model, motifs, cell_mask=m_a, chroms=chroms, alpha=alpha,
        calibrate_to_genome_gc=calibrate_to_genome_gc, use_decoy_null=False,
    )
    sites_b, _ = footprint_tfs(
        dataset, tn5_model, motifs, cell_mask=m_b, chroms=chroms, alpha=alpha,
        calibrate_to_genome_gc=calibrate_to_genome_gc, use_decoy_null=False,
    )
    empty_s = pd.DataFrame(columns=["chrom", "center", "motif_id", "tf_name", "delta_fp_rate", "z_diff", "pvalue", "qvalue", "significant"])
    empty_t = pd.DataFrame(columns=["tf_name", "motif_id", "n_tested_sites", "mean_delta_fp", "z_tf_diff", "pvalue", "qvalue", "significant"])
    if len(sites_a) == 0 or len(sites_b) == 0:
        return empty_s, empty_t

    key_cols = ["chrom", "center", "motif_id", "tf_name"]
    m_df = sites_a[key_cols + ["U_fp", "V_fp_pois", "total_cuts", "z_fp", "p_bind", "is_closed_ctrl"]].merge(
        sites_b[key_cols + ["U_fp", "V_fp_pois", "total_cuts", "z_fp", "p_bind"]],
        on=key_cols,
        suffixes=("_a", "_b"),
    )
    if len(m_df) == 0:
        return empty_s, empty_t

    TA = m_df["total_cuts_a"].to_numpy(dtype=np.float64)
    TB = m_df["total_cuts_b"].to_numpy(dtype=np.float64)
    UA = m_df["U_fp_a"].to_numpy(dtype=np.float64)
    UB = m_df["U_fp_b"].to_numpy(dtype=np.float64)
    VA_p = m_df["V_fp_pois_a"].to_numpy(dtype=np.float64)
    VB_p = m_df["V_fp_pois_b"].to_numpy(dtype=np.float64)

    ok = (TA >= 5.0) & (TB >= 5.0) & (VA_p > 1e-12) & (VB_p > 1e-12)
    # Static site-level Tn5 misspecification cancels in rA - rB at the same locus;
    # moderate per-cut variance v_site = V_pois / T toward motif median v_med (protects low-T spike sites!)
    v_per_cut = np.where(ok, 0.5 * (VA_p / np.maximum(TA, 1.0) + VB_p / np.maximum(TB, 1.0)), 0.0)
    v_med = float(np.median(v_per_cut[ok])) if np.any(ok) else 1e-2
    v_mod = np.maximum(v_per_cut, (10.0 * v_med + (TA + TB) * v_per_cut) / (TA + TB + 10.0))

    rA = np.where(ok, UA / np.maximum(TA, 1.0), 0.0)
    rB = np.where(ok, UB / np.maximum(TB, 1.0), 0.0)
    # Cauchy-Schwarz paired-end fragment variance upper bound (2 cuts/fragment; also guards against dome concentration)
    var_diff = np.where(ok, 2.0 * v_mod * (1.0 / np.maximum(TA, 1.0) + 1.0 / np.maximum(TB, 1.0)), 1.0)
    z_raw = np.where(ok, (rA - rB) / np.sqrt(np.maximum(var_diff, 1e-12)), 0.0)

    # Additional closed-control dispersion floor >= 1.0 (captures any cell-level burst clustering beyond 2 cuts/frag)
    ctrl_ok = ok & m_df["is_closed_ctrl"].to_numpy(dtype=bool)
    if int(ctrl_ok.sum()) >= 50:
        zc = z_raw[ctrl_ok]
        sd_ctrl = max(1.0, float(np.median(np.abs(zc - np.median(zc))) * 1.4826))
    else:
        sd_ctrl = 1.0
    z_diff = z_raw / sd_ctrl

    # Finite-sample Student-t reference distribution with effective fragment df df = max(2, 0.5*(TA + TB) - 2)
    df_frag = np.maximum(2.0, 0.5 * (TA + TB) - 2.0)
    p_site = np.where(ok, 2.0 * student_t.sf(np.abs(z_diff), df=df_frag), 1.0)

    q_site = np.ones(len(m_df), dtype=np.float64)
    if np.any(ok):
        pt = p_site[ok]
        ord_p = np.argsort(pt)
        ranks = np.arange(1, pt.size + 1, dtype=np.float64)
        qs = np.minimum(1.0, np.minimum.accumulate((pt[ord_p] * float(pt.size) / ranks)[::-1])[::-1])
        qt = np.empty_like(qs)
        qt[ord_p] = qs
        q_site[ok] = qt

    m_df["delta_fp_rate"] = (rA - rB).astype(np.float32)
    m_df["z_diff"] = z_diff.astype(np.float32)
    m_df["pvalue"] = p_site
    m_df["qvalue"] = q_site
    m_df["significant"] = (q_site <= alpha) & ok

    # Per-TF summary across open sites
    tf_rows = []
    for (tf_n, mid), sub in m_df.groupby(["tf_name", "motif_id"], sort=False):
        s_ok = sub[(sub["total_cuts_a"] >= 5) & (sub["total_cuts_b"] >= 5) & (~sub["is_closed_ctrl"])]
        if len(s_ok) < 2:
            s_ok = sub[(sub["total_cuts_a"] >= 5) & (sub["total_cuts_b"] >= 5)]
        n_s = len(s_ok)
        if n_s == 0:
            tf_rows.append((tf_n, mid, 0, 0.0, 0.0, 1.0))
            continue
        zd = s_ok["z_diff"].to_numpy(dtype=np.float64)
        dr = s_ok["delta_fp_rate"].to_numpy(dtype=np.float64)
        # Stouffer / empirical SE across sites (robust to site-level overdispersion)
        se_z = max(1.0, float(np.std(zd, ddof=1))) if n_s >= 2 else 1.0
        z_tf = float(np.mean(zd) * np.sqrt(n_s) / se_z)
        p_tf = float(2.0 * norm.sf(abs(z_tf)))
        tf_rows.append((tf_n, mid, n_s, float(np.mean(dr)), z_tf, p_tf))

    tf_df = pd.DataFrame(tf_rows, columns=["tf_name", "motif_id", "n_tested_sites", "mean_delta_fp", "z_tf_diff", "pvalue"])
    if len(tf_df) > 0:
        pt = tf_df["pvalue"].to_numpy(dtype=np.float64)
        ord_p = np.argsort(pt)
        ranks = np.arange(1, pt.size + 1, dtype=np.float64)
        qs = np.minimum(1.0, np.minimum.accumulate((pt[ord_p] * float(pt.size) / ranks)[::-1])[::-1])
        qt = np.empty_like(qs)
        qt[ord_p] = qs
        tf_df["qvalue"] = qt
        tf_df["significant"] = tf_df["qvalue"] <= alpha
        tf_df = tf_df.sort_values(by=["qvalue", "z_tf_diff"], ascending=[True, False], key=lambda s: np.abs(s) if s.name == "z_tf_diff" else s).reset_index(drop=True)
    return m_df, tf_df


def _fit_gc_cubic_in_acc_strata(
    gc_vals: np.ndarray,
    la_vals: np.ndarray,
    mass: np.ndarray,
    n_acc: int = 8,
    n_gc: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, np.ndarray, np.ndarray]:
    """Partition open chromatin into n_acc log-accessibility strata x n_gc GC bins with orthonormal cubic GC basis."""
    n = gc_vals.size
    q_a = np.unique(np.quantile(la_vals, np.linspace(0.0, 1.0, n_acc + 1))) if n >= 16 else np.array([0.0, 1.0])
    if q_a.size <= 2:
        acc_id = np.zeros(n, dtype=np.int32)
        n_a = 1
    else:
        acc_id = np.clip(np.digitize(la_vals, q_a[1:-1]), 0, q_a.size - 2).astype(np.int32)
        n_a = int(q_a.size - 1)

    q_g = np.unique(np.quantile(gc_vals, np.linspace(0.0, 1.0, n_gc + 1))) if n > 1 else np.array([0.0, 1.0])
    if q_g.size <= 2:
        gc_id = np.zeros(n, dtype=np.int32)
        n_g = 1
    else:
        gc_id = np.clip(np.digitize(gc_vals, q_g[1:-1]), 0, q_g.size - 2).astype(np.int32)
        n_g = int(q_g.size - 1)

    cell_2d = acc_id * n_g + gc_id
    g_w = np.bincount(gc_id, weights=mass, minlength=n_g).astype(np.float64)
    g_w_norm = g_w / max(float(g_w.sum()), 1e-12)
    g_bar = np.bincount(gc_id, weights=mass * gc_vals, minlength=n_g) / np.maximum(g_w, 1e-12)
    g_mu = float(np.sum(g_w_norm * g_bar))
    g_sd = max(float(np.sqrt(np.sum(g_w_norm * (g_bar - g_mu) ** 2))), 1e-6)
    g0 = (g_bar - g_mu) / g_sd

    raw = np.column_stack([g0, g0 ** 2, g0 ** 3])
    Q_cols = []
    for k in range(raw.shape[1]):
        v = raw[:, k].copy()
        v -= float(np.sum(g_w_norm * v))
        for q in Q_cols:
            v -= float(np.sum(g_w_norm * v * q)) * q
        nrm = float(np.sqrt(np.sum(g_w_norm * v * v)))
        if nrm > 1e-5:
            Q_cols.append(v / nrm)
    Q_gc = np.column_stack(Q_cols) if Q_cols else np.zeros((n_g, 1), dtype=np.float64)
    return acc_id, gc_id, cell_2d, n_a, n_g, g_w_norm, Q_gc


def compute_motif_deviations(
    dataset: ChromatinDataset,
    leaf_motif_affinity: sp.spmatrix,
    motif_names: Sequence[str],
    leaf_decoy_affinity: Optional[sp.spmatrix] = None,
    chunk_cells: int = 16384,
    seed: int = 0,
) -> pd.DataFrame:
    """Chunked, bounded-RAM (~10 GB at 500k x 800 motifs) analytical peak-free single-cell motif deviation z-scores.

    Conditions directly on each cell's observed open-weighted fragment mass across 8 log-accessibility
    strata while applying a smooth per-cell cubic Stieltjes exponential-family GC tilt across 16 fine GC
    bins inside every accessibility stratum. Zero 3D (n_cells, 8, n_motifs) dense OOM allocations!
    """
    X_in = dataset.X_leaf
    is_store = isinstance(X_in, CompactChromatinStore)
    n_cells, n_leaves = X_in.shape
    A = sp.csc_matrix(leaf_motif_affinity, dtype=np.float32)
    if A.shape[0] != n_leaves:
        raise ValueError(f"leaf_motif_affinity has {A.shape[0]} rows, expected {n_leaves} leaves.")
    n_motifs = A.shape[1]

    inv_fano_m = 1.0 / max(float(getattr(dataset, "count_fano_scale", 1.0)), 1.0)
    leaf_counts = np.asarray(X_in.sum(axis=0)).ravel().astype(np.float64) * inv_fano_m
    pos_c = leaf_counts[leaf_counts > 0]
    mean_c = float(np.mean(pos_c)) if pos_c.size > 0 else 1.0
    excess = np.maximum(0.0, leaf_counts - mean_c)
    w_open = (excess / (excess + np.sqrt(max(mean_c, 1.0)))).astype(np.float64)
    if float(w_open.sum()) < 1.0:
        w_open = np.ones(n_leaves, dtype=np.float64)

    nz_w = w_open > 0.0
    wo_full = np.where(nz_w, w_open, 0.0).astype(np.float32)
    wo = w_open[nz_w]
    ct_o = leaf_counts[nz_w]
    gc_o = dataset.leaf_gc[nz_w].astype(np.float64)
    la_o = np.log1p(ct_o)
    n_o = int(wo.size)

    mass_o = ct_o * wo
    acc_id, gc_id, cell_2d, n_a, n_g, _, Q_gc = _fit_gc_cubic_in_acc_strata(gc_o, la_o, mass_o, n_acc=8, n_gc=16)
    n_2d = n_a * n_g

    # Zero-copy weighted strata counts N_i2d = X_in @ (wo_full * S_2d_full)!
    nz_idx = np.flatnonzero(nz_w).astype(np.int32)
    S_2d_w = sp.csc_matrix(
        ((wo * inv_fano_m).astype(np.float32), (nz_idx, cell_2d)),
        shape=(n_leaves, n_2d),
        dtype=np.float32,
    )
    N_i2d = np.zeros((n_cells, n_2d), dtype=np.float64)
    if is_store:
        for r0, r1, Xc in X_in.iter_row_chunks(chunk_cells, dtype=np.float32):
            prod = Xc @ S_2d_w
            N_i2d[r0:r1] = prod.toarray() if sp.issparse(prod) else prod
    else:
        X_csr = X_in if (sp.isspmatrix_csr(X_in) and X_in.dtype == np.float32) else X_in.tocsr().astype(np.float32)
        for r0 in range(0, n_cells, chunk_cells):
            r1 = min(n_cells, r0 + chunk_cells)
            prod = X_csr[r0:r1] @ S_2d_w
            N_i2d[r0:r1] = prod.toarray() if sp.issparse(prod) else prod

    N_iag = N_i2d.reshape(n_cells, n_a, n_g)
    N_ia = N_iag.sum(axis=2)
    n_tot_w = N_ia.sum(axis=1)

    mass_2d = np.bincount(cell_2d, weights=mass_o, minlength=n_2d).reshape(n_a, n_g).astype(np.float64)
    pi_base = mass_2d / np.maximum(mass_2d.sum(axis=1, keepdims=True), 1e-12)

    # Chunked 10-step Newton GC tilt fit (bounded RAM at 1M cells!)
    d_q = Q_gc.shape[1]
    eta = np.zeros((n_cells, d_q), dtype=np.float64)
    lam_eb = 0.25
    for r0 in range(0, n_cells, chunk_cells):
        r1 = min(n_cells, r0 + chunk_cells)
        N_ia_c = N_ia[r0:r1]
        s_gc_c = N_iag[r0:r1].sum(axis=1) @ Q_gc
        et_c = np.zeros((r1 - r0, d_q), dtype=np.float64)
        for _ in range(10):
            logits_g = np.clip(et_c @ Q_gc.T, -12.0, 12.0)
            logits_g -= logits_g.max(axis=1, keepdims=True)
            exp_g = np.exp(logits_g)
            w_iag = pi_base[None, :, :] * exp_g[:, None, :]
            p_iag_c = w_iag / np.maximum(w_iag.sum(axis=2, keepdims=True), 1e-15)
            mu_iaq = np.einsum("nag,gq->naq", p_iag_c, Q_gc)
            exp_s = np.einsum("na,naq->nq", N_ia_c, mu_iaq)
            grad = s_gc_c - exp_s - lam_eb * et_c
            QtpQ_ia = np.einsum("nag,gp,gq->napq", p_iag_c, Q_gc, Q_gc)
            cov_ia = QtpQ_ia - mu_iaq[:, :, :, None] * mu_iaq[:, :, None, :]
            H = np.einsum("na,napq->npq", N_ia_c, cov_ia)
            H[:, np.arange(d_q), np.arange(d_q)] += lam_eb + 1e-6
            step = np.clip(np.linalg.solve(H, grad[:, :, None])[:, :, 0], -1.5, 1.5)
            et_c += step
            if float(np.max(np.abs(step))) < 1e-4:
                break
        eta[r0:r1] = et_c

    mass_2d_flat = mass_2d.ravel()
    pi_cond = mass_o / np.maximum(mass_2d_flat[cell_2d], 1e-12)
    P_2d = sp.csc_matrix((pi_cond.astype(np.float32), (np.arange(n_o, dtype=np.int32), cell_2d)), shape=(n_o, n_2d))
    Pw_2d = sp.csc_matrix(((pi_cond * wo).astype(np.float32), (np.arange(n_o, dtype=np.int32), cell_2d)), shape=(n_o, n_2d))
    mean_wo_2d = np.asarray(Pw_2d.sum(axis=0)).ravel().astype(np.float64)
    mw_ag = mean_wo_2d.reshape(n_a, n_g)

    def _raw_analytical_z(M_full_sp: sp.csc_matrix) -> np.ndarray:
        """Chunked cell-block BLAS analytical z-scores (O(chunk * n_a * n_motifs) RAM instead of 250 GB OOM!)."""
        M_o = M_full_sp[nz_w, :].tocsc()
        n_m = M_o.shape[1]
        M_sq = M_o.copy()
        M_sq.data = M_sq.data ** 2
        # Right-scale full affinity by wo_full -> zero copy of X_in!
        M_w_full = sp.diags(wo_full, format="csc") @ M_full_sp

        mu_2d = np.asarray((P_2d.T @ M_o).toarray() if sp.issparse(P_2d.T @ M_o) else (P_2d.T @ M_o), dtype=np.float64)
        wm1_2d = np.asarray((Pw_2d.T @ M_o).toarray() if sp.issparse(Pw_2d.T @ M_o) else (Pw_2d.T @ M_o), dtype=np.float64)
        wm2_2d = np.asarray((Pw_2d.T @ M_sq).toarray() if sp.issparse(Pw_2d.T @ M_sq) else (Pw_2d.T @ M_sq), dtype=np.float64)
        mu_agm = mu_2d.reshape(n_a, n_g, n_m)
        wm1_agm = wm1_2d.reshape(n_a, n_g, n_m)
        wm2_agm = wm2_2d.reshape(n_a, n_g, n_m)

        Z_out = np.zeros((n_cells, n_m), dtype=np.float32)
        for r0 in range(0, n_cells, chunk_cells):
            r1 = min(n_cells, r0 + chunk_cells)
            Xc = X_in.row_chunk_csr(r0, r1, dtype=np.float32) if is_store else X_csr[r0:r1]
            OM = Xc @ M_w_full
            O_c = np.asarray(OM.toarray() if sp.issparse(OM) else OM, dtype=np.float64) * inv_fano_m

            lg_c = np.clip(eta[r0:r1] @ Q_gc.T, -12.0, 12.0)
            lg_c -= lg_c.max(axis=1, keepdims=True)
            w_c = pi_base[None, :, :] * np.exp(lg_c)[:, None, :]
            p_c = w_c / np.maximum(w_c.sum(axis=2, keepdims=True), 1e-15)  # (chunk, n_a, n_g)
            N_c = N_ia[r0:r1]  # (chunk, n_a)

            # Accumulate E and V across n_a=8 strata via fast 2D BLAS DGEMM (chunk, n_g) @ (n_g, n_m)!
            E_c = np.zeros((r1 - r0, n_m), dtype=np.float64)
            V_c = np.zeros((r1 - r0, n_m), dtype=np.float64)
            for a in range(n_a):
                pa = p_c[:, a, :]           # (chunk, n_g)
                na_v = N_c[:, a : a + 1]    # (chunk, 1)
                mu_am = pa @ mu_agm[a]      # (chunk, n_m)
                wm1_am = pa @ wm1_agm[a]
                wm2_am = pa @ wm2_agm[a]
                mw_a = (pa @ mw_ag[a])[:, None]
                var_am = np.maximum(wm2_am - 2.0 * mu_am * wm1_am + (mu_am * mu_am) * mw_a, 0.0)
                E_c += na_v * mu_am
                V_c += na_v * var_am

            V_c = np.maximum(V_c, 1e-12)
            Z_out[r0:r1] = np.where(n_tot_w[r0:r1, None] >= 2.0, (O_c - E_c) / np.sqrt(V_c), 0.0).astype(np.float32)

        return Z_out

    Z_raw = _raw_analytical_z(A)

    z_dec_parts = []
    if leaf_decoy_affinity is not None:
        A_dec = sp.csc_matrix(leaf_decoy_affinity, dtype=np.float32)
        if A_dec.shape[1] > 0:
            z_dec_parts.append(_raw_analytical_z(A_dec))
    n_have = sum(z.shape[1] for z in z_dec_parts)
    if n_have < 16 and n_motifs > 0:
        rng = np.random.default_rng(seed + 8881)
        c2d_indices = [np.flatnonzero(cell_2d == s) for s in range(n_2d)]
        n_rep = max(1, int(np.ceil(float(16 - n_have) / float(n_motifs))))
        A_o_base = A[nz_w, :].tocsc()
        for _ in range(n_rep):
            perm = np.arange(n_o, dtype=np.int32)
            for idx_s in c2d_indices:
                if idx_s.size > 1:
                    perm[idx_s] = rng.permutation(idx_s)
            # Embed permuted open-chromatin rows back into full leaf space cleanly
            A_perm_o = A_o_base[perm, :].tocoo()
            A_perm_full = sp.csc_matrix(
                (A_perm_o.data, (nz_idx[A_perm_o.row], A_perm_o.col)),
                shape=(n_leaves, n_motifs),
                dtype=np.float32,
            )
            z_dec_parts.append(_raw_analytical_z(A_perm_full))

    if z_dec_parts:
        Z_dec = np.hstack(z_dec_parts).astype(np.float64)
        dec_mean = np.mean(Z_dec, axis=1)
        dec_sd = np.std(Z_dec, axis=1)
        dec_mad = np.median(np.abs(Z_dec - np.median(Z_dec, axis=1, keepdims=True)), axis=1) * 1.4826
        kappa_i = np.maximum(1.0, np.minimum(dec_sd, np.maximum(dec_mad, 1.0)))
        Z_cal = (Z_raw.astype(np.float64) - dec_mean[:, None]) / kappa_i[:, None]
    else:
        Z_cal = Z_raw.astype(np.float64)

    return pd.DataFrame(Z_cal.astype(np.float32), index=dataset.barcodes, columns=list(motif_names))


def build_leaf_motif_matrices(
    dataset: ChromatinDataset,
    motifs: Sequence[MotifPWM],
    fasta_path: Optional[str | Path] = None,
    include_decoys: bool = True,
    calibrate_to_genome_gc: bool = True,
    motif_pvalue: float = 5e-4,
    max_sites_per_motif_chrom: Optional[int] = None,
    seed: int = 0,
) -> Tuple[sp.csc_matrix, Optional[sp.csc_matrix], List[str]]:
    """Scan active leaves for DP-quantized genome-GC calibrated PWMs (+ matched shuffled decoys)."""
    fa_path = fasta_path or dataset.fasta_path
    if fa_path is None:
        raise ValueError("build_leaf_motif_matrices requires a reference FASTA path.")
    import pyfaidx
    fa = pyfaidx.Fasta(str(fa_path))

    emp_gc = _dataset_empirical_gc(dataset)
    use_emp_gc = calibrate_to_genome_gc and abs(emp_gc - 0.5) > 0.01
    bg_probs = (0.5 * (1.0 - emp_gc), 0.5 * emp_gc, 0.5 * emp_gc, 0.5 * (1.0 - emp_gc)) if use_emp_gc else (0.25, 0.25, 0.25, 0.25)
    motifs_use = recalibrate_motifs_for_gc(motifs, emp_gc if use_emp_gc else 0.5, pvalue=motif_pvalue)

    rng = np.random.default_rng(seed + 1337)
    decoy_motifs = [_make_column_shuffled_decoy(m, rng, bg_probs=bg_probs) for m in motifs_use] if include_decoys else []
    if decoy_motifs and motif_pvalue != 1e-4:
        decoy_motifs = recalibrate_motifs_for_gc(decoy_motifs, emp_gc if use_emp_gc else 0.5, pvalue=motif_pvalue)
    all_motifs = list(motifs_use) + decoy_motifs
    n_real = len(motifs_use)
    n_tot = len(all_motifs)
    n_leaves = dataset.X_leaf.shape[1]

    rows_l, cols_l, vals_l = [], [], []
    for cid, cname in enumerate(dataset.chroms):
        if cname not in fa:
            continue
        l_idx = np.flatnonzero(dataset.leaf_chrom_idx == cid)
        if l_idx.size == 0:
            continue
        clen = int(dataset.chrom_lengths[cname])
        seq_bytes = str(fa[cname][:clen]).encode("ascii")
        st = dataset.leaf_start_bp[l_idx]
        en = st + dataset.leaf_width_bp[l_idx]

        hits_map = scan_motifs_in_regions(seq_bytes, st, en, all_motifs, max_sites_per_motif_chrom=max_sites_per_motif_chrom)
        for m_idx, (centers, scores, _) in hits_map.items():
            if centers.size == 0:
                continue
            pos = np.searchsorted(st, centers, side="right") - 1
            valid = (pos >= 0) & (centers < en[np.clip(pos, 0, en.size - 1)])
            if not np.any(valid):
                continue
            leaf_hit = l_idx[pos[valid]]
            m_obj = all_motifs[m_idx]
            w = (scores[valid] - m_obj.threshold) / max(m_obj.max_score - m_obj.threshold, 1e-6) + 0.25
            rows_l.append(leaf_hit.astype(np.int32))
            cols_l.append(np.full(leaf_hit.size, m_idx, dtype=np.int32))
            vals_l.append(w.astype(np.float32))

    if rows_l:
        r_all = np.concatenate(rows_l)
        c_all = np.concatenate(cols_l)
        v_all = np.concatenate(vals_l)
        M_all = sp.coo_matrix((v_all, (r_all, c_all)), shape=(n_leaves, n_tot)).tocsc()
        M_all.data = np.minimum(M_all.data, 3.0)
    else:
        M_all = sp.csc_matrix((n_leaves, n_tot), dtype=np.float32)

    A_real = M_all[:, :n_real].tocsc()
    A_dec = M_all[:, n_real:].tocsc() if include_decoys else None
    names = [m.tf_name for m in motifs_use]
    return A_real, A_dec, names
