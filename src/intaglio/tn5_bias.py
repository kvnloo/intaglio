"""Exact self-calibrating leave-one-chromosome-out Tn5 cleavage bias & per-cell fragment-GC tilt."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

from ._native import get_native_lib
from .fragments import ChromatinDataset, read_chrom_sequence, read_chrom_shard


_BASE_LUT = np.full(256, -1, dtype=np.int8)
for _c, _v in [(b"A", 0), (b"a", 0), (b"C", 1), (b"c", 1), (b"G", 2), (b"g", 2), (b"T", 3), (b"t", 3)]:
    _BASE_LUT[_c[0]] = _v


def _fit_gamma_poisson_eb_alpha(obs: np.ndarray, exp: np.ndarray, lo: float = 0.25, hi: float = 1000.0) -> float:
    """Continuous 1D Empirical-Bayes Gamma-Poisson marginal-likelihood MLE for shrinkage pseudocount alpha.

    Under obs_k | b_k ~ Poisson(exp_k * b_k), b_k ~ Gamma(alpha, alpha), marginal counts follow
    NegativeBinomial(r=alpha, p=alpha/(alpha + exp_k)); maximizes exact log-marginal likelihood.
    """
    o = np.asarray(obs, dtype=np.float64).ravel()
    e = np.asarray(exp, dtype=np.float64).ravel()
    m = (e > 1e-12) & (o >= 0.0)
    if int(m.sum()) < 4 or float(o[m].sum()) < 10.0:
        return 10.0
    om = o[m]
    em = e[m]

    def neg_mll(log_a: float) -> float:
        a = float(np.exp(log_a))
        ll = np.sum(
            gammaln(om + a) - gammaln(a)
            + a * np.log(a) - (om + a) * np.log(em + a)
        )
        return -float(ll)

    res = minimize_scalar(neg_mll, bounds=(np.log(lo), np.log(hi)), method="bounded")
    return float(np.exp(res.x)) if res.success and np.isfinite(res.x) else 10.0


@dataclass
class Tn5BiasModel:
    """Leave-one-chromosome-out block-conditioned palindromic Tn5 cleavage bias model."""
    k_core: int
    block_bp: int
    chroms: List[str]
    obs_kmer_chr: Dict[str, np.ndarray]     # chrom -> (4^k,)
    bg_kmer_chr: Dict[str, np.ndarray]      # chrom -> (4^k,)
    obs_dinuc_chr: Dict[str, np.ndarray]    # chrom -> (20, 16)
    bg_dinuc_chr: Dict[str, np.ndarray]     # chrom -> (20, 16)
    obs_kmer_tot: np.ndarray                # (4^k,)
    bg_kmer_tot: np.ndarray                 # (4^k,)
    obs_dinuc_tot: np.ndarray               # (20, 16)
    bg_dinuc_tot: np.ndarray                # (20, 16)
    eb_prior_pseudo: float                  # Continuous EB Gamma-Poisson shrinkage for central k-mer
    dinuc_weight: float                     # Continuous CV blend weight for 21-bp flanking dinuc [0, 1]
    shift_L: int                            # Auto-detected left cut shift
    shift_R: int                            # Auto-detected right cut shift
    _loco_cache: Dict[str, Tuple[np.ndarray, np.ndarray]]
    eb_dinuc_pseudo: float = 10.0           # Continuous EB Gamma-Poisson shrinkage for flanking dinucs

    def get_loco_log_tables(self, holdout_chrom: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Return (log_kmer_table [4^k], log_dinuc_table [20, 16]) excluding holdout_chrom."""
        key = holdout_chrom or "__ALL__"
        if key in self._loco_cache:
            return self._loco_cache[key]

        if holdout_chrom is not None and holdout_chrom in self.obs_kmer_chr and len(self.obs_kmer_chr) > 1:
            ok = np.maximum(0.0, self.obs_kmer_tot - self.obs_kmer_chr[holdout_chrom])
            bk = np.maximum(0.0, self.bg_kmer_tot - self.bg_kmer_chr[holdout_chrom])
            od = np.maximum(0.0, self.obs_dinuc_tot - self.obs_dinuc_chr[holdout_chrom])
            bd = np.maximum(0.0, self.bg_dinuc_tot - self.bg_dinuc_chr[holdout_chrom])
        else:
            ok, bk = self.obs_kmer_tot, self.bg_kmer_tot
            od, bd = self.obs_dinuc_tot, self.bg_dinuc_tot

        rate_k = (ok.sum() + 1e-12) / (bk.sum() + 1e-12)
        exp_k = bk * rate_k
        alpha_k = self.eb_prior_pseudo
        log_kmer = np.log((ok + alpha_k) / (exp_k + alpha_k))
        w_bg = bk / (bk.sum() + 1e-12)
        log_kmer -= float(np.sum(w_bg * log_kmer))

        half_k = self.k_core // 2
        rate_d = (od.sum(axis=1, keepdims=True) + 1e-12) / (bd.sum(axis=1, keepdims=True) + 1e-12)
        exp_d = bd * rate_d
        alpha_d = self.eb_dinuc_pseudo
        log_dinuc = np.log((od + alpha_d) / (exp_d + alpha_d))
        c_lo = max(0, 10 - half_k)
        c_hi = min(20, 10 + (self.k_core - half_k) - 1)
        log_dinuc[c_lo:c_hi, :] = 0.0
        wd = bd / (bd.sum(axis=1, keepdims=True) + 1e-12)
        log_dinuc -= np.sum(wd * log_dinuc, axis=1, keepdims=True)
        log_dinuc *= self.dinuc_weight

        res = (log_kmer.astype(np.float32), log_dinuc.astype(np.float32))
        self._loco_cache[key] = res
        return res

    def score_chrom_track(
        self,
        seq_bytes: bytes,
        span_starts: np.ndarray,
        span_ends: np.ndarray,
        holdout_chrom: Optional[str] = None,
    ) -> np.ndarray:
        """Compute leave-one-chr-out Tn5 propensity track b(x) ONCE per chromosome over merged scan spans."""
        log_kmer, log_dinuc = self.get_loco_log_tables(holdout_chrom)
        seq_len = len(seq_bytes)
        track = np.ones(seq_len, dtype=np.float32)
        if seq_len == 0 or len(span_starts) == 0:
            return track

        lib = get_native_lib()
        if lib is not None and hasattr(lib, "intaglio_score_tn5_track_chrom"):
            seq_u8 = np.frombuffer(seq_bytes, dtype=np.uint8)
            ss = np.ascontiguousarray(span_starts, dtype=np.int64)
            se = np.ascontiguousarray(span_ends, dtype=np.int64)
            lk = np.ascontiguousarray(log_kmer, dtype=np.float32)
            ld = np.ascontiguousarray(log_dinuc, dtype=np.float32) if self.dinuc_weight > 0.0 else None
            ld_ptr = ld.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if ld is not None else ctypes.POINTER(ctypes.c_float)()
            lib.intaglio_score_tn5_track_chrom(
                seq_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int64(seq_len),
                ss.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                se.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ctypes.c_int32(ss.size),
                lk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ld_ptr,
                ctypes.c_int32(self.k_core),
                track.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            return track

        # Clean vectorized NumPy fallback
        seq_arr = _BASE_LUT[np.frombuffer(seq_bytes, dtype=np.uint8)]
        half_k = self.k_core // 2
        for s0, e0 in zip(span_starts, span_ends):
            s = max(10, int(s0))
            e = min(seq_len - 10, int(e0))
            if e <= s:
                continue
            L = e - s
            kcode = np.zeros(L, dtype=np.int32)
            valid = np.ones(L, dtype=bool)
            for j in range(self.k_core):
                b = seq_arr[s - half_k + j : e - half_k + j]
                valid &= (b >= 0)
                kcode = (kcode << 2) | np.maximum(b, 0)
            lb = np.where(valid, log_kmer[kcode], 0.0).astype(np.float32)
            if self.dinuc_weight > 0.0:
                for p in range(20):
                    if np.all(log_dinuc[p] == 0.0):
                        continue
                    b0 = seq_arr[s - 10 + p : e - 10 + p]
                    b1 = seq_arr[s - 9 + p : e - 9 + p]
                    vd = (b0 >= 0) & (b1 >= 0)
                    dn = (np.maximum(b0, 0) << 2) | np.maximum(b1, 0)
                    lb += np.where(vd, log_dinuc[p][dn], 0.0)
            track[s:e] = np.exp(np.clip(lb, -6.0, 6.0))
        return track

    def score_sequence_windows(
        self,
        seq_bytes: bytes,
        centers: np.ndarray,
        half_window: int,
        holdout_chrom: Optional[str] = None,
        precomputed_track: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute leave-one-chr-out Tn5 cleavage propensity b(x) over [c - R, c + R] for all sites."""
        win_len = 2 * half_window + 1
        n_sites = len(centers)
        if n_sites == 0:
            return np.ones((0, win_len), dtype=np.float32)

        if precomputed_track is not None:
            seq_len = precomputed_track.size
            offsets = np.arange(-half_window, half_window + 1, dtype=np.int64)
            pos = centers[:, None].astype(np.int64) + offsets[None, :]
            in_b = (pos >= 0) & (pos < seq_len)
            return np.where(in_b, precomputed_track[np.clip(pos, 0, max(seq_len - 1, 0))], 1.0).astype(np.float32)

        log_kmer, log_dinuc = self.get_loco_log_tables(holdout_chrom)
        seq_arr = _BASE_LUT[np.frombuffer(seq_bytes, dtype=np.uint8)]
        seq_len = seq_arr.size
        out = np.ones((n_sites, win_len), dtype=np.float32)

        half_k = self.k_core // 2
        pad = 10
        offsets = np.arange(-half_window - pad, half_window + pad + 1, dtype=np.int64)
        pos = centers[:, None].astype(np.int64) + offsets[None, :]
        in_bounds = (pos >= 0) & (pos < seq_len)
        pos_clip = np.clip(pos, 0, max(seq_len - 1, 0))
        bases = np.where(in_bounds, seq_arr[pos_clip], -1)

        kcode = np.zeros((n_sites, win_len), dtype=np.int32)
        valid_k = np.ones((n_sites, win_len), dtype=bool)
        for j in range(self.k_core):
            col0 = pad - half_k + j
            b = bases[:, col0 : col0 + win_len]
            valid_k &= (b >= 0)
            kcode = (kcode << 2) | np.maximum(b, 0)
        log_b = np.where(valid_k, log_kmer[kcode], 0.0).astype(np.float32)

        if self.dinuc_weight > 0.0:
            for p in range(20):
                if np.all(log_dinuc[p] == 0.0):
                    continue
                b0 = bases[:, p : p + win_len]
                b1 = bases[:, p + 1 : p + 1 + win_len]
                vd = (b0 >= 0) & (b1 >= 0)
                dn = (np.maximum(b0, 0) << 2) | np.maximum(b1, 0)
                log_b += np.where(vd, log_dinuc[p][dn], 0.0)

        np.exp(np.clip(log_b, -6.0, 6.0), out=out)
        return out


def _is_start_sorted(frags_mm: np.ndarray, check_chunk: int = 4_000_000) -> bool:
    """Check whether shard start coordinates are non-decreasing in bounded-memory chunks."""
    n_raw = int(frags_mm.shape[0])
    if n_raw <= 1:
        return True
    prev_last = int(frags_mm[0, 0])
    for pos in range(0, n_raw, check_chunk):
        s_ch = np.asarray(frags_mm[pos : min(n_raw, pos + check_chunk), 0], dtype=np.int32)
        if int(s_ch[0]) < prev_last:
            return False
        if s_ch.size > 1 and not bool(np.all(s_ch[:-1] <= s_ch[1:])):
            return False
        prev_last = int(s_ch[-1])
    return True


def _iter_dedup_shard_chunks(frags_mm: np.ndarray, lib, chunk_rows: int = 4_000_000):
    """Yield copied unique 96-bit (start, end, cell_id) chunks (~137 MB NumPy peak on 40M sorted rows; unsorted >4M-row shards fall back to a full-shard single-pass load)."""
    from .footprinting import _dedup_frags_96bit
    n_raw = int(frags_mm.shape[0])
    if n_raw == 0:
        return
    if n_raw > chunk_rows and not _is_start_sorted(frags_mm, check_chunk=chunk_rows):
        buf = np.array(frags_mm, dtype=np.int32, order="C", copy=True)
        u_view = _dedup_frags_96bit(buf, lib)
        u_copy = u_view.copy()
        del u_view, buf
        yield u_copy
        return
    pos = 0
    while pos < n_raw:
        end = min(n_raw, pos + chunk_rows)
        if end < n_raw:
            s_edge = int(frags_mm[end - 1, 0])
            while end < n_raw and int(frags_mm[end, 0]) == s_edge:
                end += 1
        buf = np.array(frags_mm[pos:end], dtype=np.int32, order="C", copy=True)
        u_view = _dedup_frags_96bit(buf, lib)
        u_copy = u_view.copy()
        del u_view, buf
        yield u_copy
        pos = end


def _dedup_shard_subsample_streaming(
    frags_mm: np.ndarray,
    lib,
    max_keep: int,
    chunk_rows: int = 4_000_000,
) -> Tuple[np.ndarray, int]:
    """Deduplicate and deterministically stride-subsample a shard (~235-251 MB NumPy peak on 10M-40M sorted unique rows, ~126 MB at 8x dup)."""
    n_raw = int(frags_mm.shape[0])
    if n_raw == 0:
        return np.zeros((0, 3), dtype=np.int32), 0
    # Single-pass path for chromosomes <= chunk_rows or unsorted (e.g. name-sorted BAM) shards
    if n_raw <= chunk_rows or not _is_start_sorted(frags_mm, check_chunk=chunk_rows):
        from .footprinting import _dedup_frags_96bit
        buf = np.array(frags_mm, dtype=np.int32, order="C", copy=True)
        u_view = _dedup_frags_96bit(buf, lib)
        n_uniq = int(u_view.shape[0])
        step = max(1, n_uniq // max_keep)
        out = np.ascontiguousarray(u_view[::step], dtype=np.int32).copy()
        del u_view, buf
        return out, n_uniq
    # Pass 1: count total unique rows with zero chunk retention
    n_uniq = 0
    for u_ch in _iter_dedup_shard_chunks(frags_mm, lib, chunk_rows=chunk_rows):
        n_uniq += int(u_ch.shape[0])
    if n_uniq == 0:
        return np.zeros((0, 3), dtype=np.int32), 0
    # Pass 2: exact running-offset striding across start-aligned chunks (identical to full-chrom u[::step])
    step = max(1, n_uniq // max_keep)
    kept = []
    u_off = 0
    for u_ch in _iter_dedup_shard_chunks(frags_mm, lib, chunk_rows=chunk_rows):
        m = int(u_ch.shape[0])
        rem = (step - (u_off % step)) % step
        if rem < m:
            kept.append(np.ascontiguousarray(u_ch[rem::step], dtype=np.int32).copy())
        u_off += m
    out = np.vstack(kept) if len(kept) > 1 else (kept[0] if kept else np.zeros((0, 3), dtype=np.int32))
    return np.ascontiguousarray(out, dtype=np.int32), n_uniq


def _detect_tn5_cut_shifts(
    dataset: ChromatinDataset,
    fa,
    max_shift: int = 6,
    unique: Optional[list] = None,
) -> Tuple[int, int]:
    """Auto-detect arbitrary Tn5 cut-site shift convention (sL, sR) via palindromic KL + reverse-complement symmetry.

    Scans offsets in [-max_shift, +max_shift] independently on left and right fragment ends across up to
    4 chromosomes, finding the exact pair where the 9-bp central Tn5 homodimer motif is centered and
    left-cut base composition matches reverse-complemented right-cut composition.

    ``unique`` may hold the fragments of each chromosome (``start``, ``end``) without their duplicates, in order; else they are read.
    """
    n_chroms = len(dataset.chroms)
    # Accumulate base counts around raw start (L) and raw end (R) at offsets [-15..+15]
    W_ext = 31
    half_ext = 15
    cnt_L = np.zeros((W_ext, 4), dtype=np.float64)
    cnt_R = np.zeros((W_ext, 4), dtype=np.float64)
    n_used_chr = 0

    for cid, cname in enumerate(dataset.chroms):
        if cname not in fa:
            continue
        if unique is None:
            frags = read_chrom_shard(dataset.shard_dir, cid, n_chroms, memmap=True)
            if frags.shape[0] < 200:
                continue
            f_sub_i32, n_uniq_chr = _dedup_shard_subsample_streaming(frags, get_native_lib(), max_keep=50_000)
        else:
            n_uniq_chr = unique[cid].start.size
            step = max(1, n_uniq_chr // 50_000)
            f_sub_i32 = np.stack([unique[cid].start[::step], unique[cid].end[::step]], axis=1)
        if n_uniq_chr < 200:
            continue
        fa_chr = fa[cname]
        clen = min(int(dataset.chrom_lengths[cname]), len(fa_chr))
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
        # Stream FASTA in 16-Mb windows so shift detection stays < 40 MB even on 250-Mb chromosomes!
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
            seq_b = np.frombuffer(str(fa_chr[w0:w1]).encode("ascii"), dtype=np.uint8)
            for c_c, acc in ((cL_c, cnt_L), (cR_c, cnt_R)):
                if c_c.size == 0:
                    continue
                B = _BASE_LUT[seq_b[(c_c - w0)[:, None] + offs[None, :]]]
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
    # Local flanking background from outer edges [-15,-14,+14,+15]
    bg = (cnt_L[[0, 1, -2, -1]].sum(axis=0) + cnt_R[[0, 1, -2, -1]].sum(axis=0) + 1.0)
    bg /= bg.sum()

    # For candidate shift s in [-max_shift, +max_shift], central 9-bp window around cut is [s-4 .. s+4]
    # Find sL maximizing central 9-bp KL on left cuts, and sR maximizing central 9-bp KL + revcomp symmetry!
    kl_L_pos = np.sum(p_L * np.log2(p_L / bg[None, :]), axis=1)
    kl_R_pos = np.sum(p_R * np.log2(p_R / bg[None, :]), axis=1)

    best_score = -1e30
    best_pair = (0, 0)
    for sL in range(-max_shift, max_shift + 1):
        iL0 = half_ext + sL - 4
        iL1 = half_ext + sL + 5
        pL_win = p_L[iL0:iL1]
        kl_l = float(kl_L_pos[iL0:iL1].sum())
        for sR in range(-max_shift, max_shift + 1):
            iR0 = half_ext + sR - 4
            iR1 = half_ext + sR + 5
            pR_win = p_R[iR0:iR1]
            # Reverse complement of right window: reverse position order & complement A<->T (0<->3), C<->G (1<->2)
            pR_rc = pR_win[::-1, [3, 2, 1, 0]]
            kl_r = float(kl_R_pos[iR0:iR1].sum())
            # Jensen-Shannon divergence between pL_win and pR_rc (0 = exact palindrome symmetry!)
            m_mix = 0.5 * (pL_win + pR_rc)
            js_sym = 0.5 * float(np.sum(pL_win * np.log2(pL_win / m_mix) + pR_rc * np.log2(pR_rc / m_mix)))
            # Combined score: high central 9-bp information content minus palindromic asymmetry penalty
            score = 0.5 * (kl_l + kl_r) - js_sym
            if score > best_score:
                best_score = score
                best_pair = (sL, sR)

    # Exact chi2_27 5-sigma null KL guard: (27 + 5*sqrt(54)) / (2 * N_cuts * ln 2) ~= 46 / N_cuts
    n_eff = max(float(cnt_L[half_ext].sum()), float(cnt_R[half_ext].sum()), 1.0)
    kl_null_thr = (27.0 + 5.0 * np.sqrt(54.0)) / (2.0 * n_eff * np.log(2.0))
    max_kl_9 = max(
        float(np.max([kl_L_pos[half_ext + s - 4 : half_ext + s + 5].sum() for s in range(-max_shift, max_shift + 1)])),
        float(np.max([kl_R_pos[half_ext + s - 4 : half_ext + s + 5].sum() for s in range(-max_shift, max_shift + 1)])),
    )
    if max_kl_9 < kl_null_thr:
        return (0, 0)
    return best_pair


def tn5_cut_shifts(dataset: ChromatinDataset, fa, unique: Optional[list] = None) -> Tuple[int, int]:
    """``_detect_tn5_cut_shifts``, once for each set of fragments and genome."""
    asked = str(dataset.shard_dir), str(fa.filename)
    if getattr(dataset, "_cut_shifts", (None,))[0] != asked:
        dataset._cut_shifts = asked, _detect_tn5_cut_shifts(dataset, fa, unique=unique)
    return dataset._cut_shifts[1]


def fit_tn5_bias_model(
    dataset: ChromatinDataset,
    fasta_path: Optional[str | Path] = None,
    k_candidates: Tuple[int, ...] = (7, 9),
    max_frags_per_chrom: int = 5_000_000,
) -> Tn5BiasModel:
    """Fit leave-one-chromosome-out Tn5 bias with all-chrom CV & continuous Gamma-Poisson EB shrinkage."""
    lib = get_native_lib()
    fa_path = fasta_path or dataset.fasta_path
    if lib is None or dataset.shard_dir is None or fa_path is None:
        raise ValueError("fit_tn5_bias_model requires fragment shards, FASTA path, and native core.")

    import pyfaidx
    from .fragments import infer_fragment_physics as _infer_phys_tn5
    fa = pyfaidx.Fasta(str(fa_path))
    n_chroms_all = len(dataset.chroms)
    dedup_len_hist = np.zeros(1024, dtype=np.int64)
    for cid_h, cname_h in enumerate(dataset.chroms):
        if cname_h not in fa:
            continue
        fm_h = read_chrom_shard(dataset.shard_dir, cid_h, n_chroms_all, memmap=True)
        if fm_h.shape[0] == 0:
            continue
        for fu_h in _iter_dedup_shard_chunks(fm_h, lib):
            dedup_len_hist += np.bincount(np.clip(fu_h[:, 1] - fu_h[:, 0], 0, 1023), minlength=1024)[:1024]
    block_bp = int(_infer_phys_tn5(dedup_len_hist).nuc_repeat_bp) if int(dedup_len_hist.sum()) > 0 else int(dataset.physics.nuc_repeat_bp)
    shift_L, shift_R = tn5_cut_shifts(dataset, fa)

    k_max = max(k_candidates)
    n_kmax = 1 << (2 * k_max)
    n_chroms = len(dataset.chroms)
    obs_k_chr: Dict[str, np.ndarray] = {}
    bg_k_chr: Dict[str, np.ndarray] = {}
    obs_d_chr: Dict[str, np.ndarray] = {}
    bg_d_chr: Dict[str, np.ndarray] = {}

    for cid, cname in enumerate(dataset.chroms):
        if cname not in fa:
            continue
        frags_mm = read_chrom_shard(dataset.shard_dir, cid, n_chroms, memmap=True)
        if frags_mm.shape[0] == 0:
            continue
        frags, _ = _dedup_shard_subsample_streaming(frags_mm, lib, max_keep=max_frags_per_chrom)
        clen = int(dataset.chrom_lengths[cname])
        seq_bytes = read_chrom_sequence(fa, cname, clen)
        seq_arr = np.frombuffer(seq_bytes, dtype=np.uint8)

        ok = np.zeros(n_kmax, dtype=np.float64)
        bk = np.zeros(n_kmax, dtype=np.float64)
        od = np.zeros(320, dtype=np.float64)
        bd = np.zeros(320, dtype=np.float64)

        lib.intaglio_count_tn5_bias_chrom(
            frags.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int64(frags.shape[0]),
            seq_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int64(seq_arr.size),
            ctypes.c_int32(block_bp),
            ctypes.c_int32(k_max),
            ctypes.c_int32(shift_L),
            ctypes.c_int32(shift_R),
            ok.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            bk.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            od.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            bd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        obs_k_chr[cname] = ok
        bg_k_chr[cname] = bk
        obs_d_chr[cname] = od.reshape(20, 16)
        bg_d_chr[cname] = bd.reshape(20, 16)

    if not obs_k_chr:
        raise RuntimeError("No chromosomes produced valid Tn5 bias counts.")

    chroms_fit = list(obs_k_chr.keys())
    ok_tot = sum(obs_k_chr.values())
    bk_tot = sum(bg_k_chr.values())
    od_tot = sum(obs_d_chr.values())
    bd_tot = sum(bg_d_chr.values())

    def marginalize_k(arr: np.ndarray, k_hi: int, k_lo: int) -> np.ndarray:
        pad = (k_hi - k_lo) // 2
        return arr.reshape(1 << (2 * pad), 1 << (2 * k_lo), 1 << (2 * pad)).sum(axis=(0, 2))

    # All-chromosome LOCO CV with continuous Gamma-Poisson EB shrinkage (supports odd & even same-parity k)
    best_ll = -1e30
    best_k = k_max
    best_alpha = 10.0
    idx_max = np.arange(1 << (2 * k_max), dtype=np.int32)

    for k_cand in sorted(set(k_candidates)):
        if k_cand == k_max:
            ok_c_map, bk_c_map, ok_t, bk_t = obs_k_chr, bg_k_chr, ok_tot, bk_tot
            core_map = None
        elif k_cand < k_max and (k_max - k_cand) % 2 == 0:
            ok_c_map = {c: marginalize_k(obs_k_chr[c], k_max, k_cand) for c in chroms_fit}
            bk_c_map = {c: marginalize_k(bg_k_chr[c], k_max, k_cand) for c in chroms_fit}
            ok_t = marginalize_k(ok_tot, k_max, k_cand)
            bk_t = marginalize_k(bk_tot, k_max, k_cand)
            pad = (k_max - k_cand) // 2
            core_map = (idx_max >> (2 * pad)) & ((1 << (2 * k_cand)) - 1)
        else:
            continue

        rate_all = (ok_t.sum() + 1e-12) / (bk_t.sum() + 1e-12)
        alpha_eb = _fit_gamma_poisson_eb_alpha(ok_t, bk_t * rate_all)
        ll = 0.0
        for c in chroms_fit:
            if len(chroms_fit) > 1:
                ok_tr = np.maximum(0.0, ok_t - ok_c_map[c])
                bk_tr = np.maximum(0.0, bk_t - bk_c_map[c])
            else:
                ok_tr, bk_tr = ok_t, bk_t
            rate = (ok_tr.sum() + 1e-12) / (bk_tr.sum() + 1e-12)
            b_hat = (ok_tr + alpha_eb) / (bk_tr * rate + alpha_eb)
            b_eval = b_hat[core_map] if core_map is not None else b_hat
            ok_te = obs_k_chr[c]
            bk_te = bg_k_chr[c]
            denom = float(np.sum(bk_te * b_eval)) + 1e-12
            p_te = (bk_te * b_eval) / denom
            m = ok_te > 0
            ll += float(np.sum(ok_te[m] * np.log(np.maximum(p_te[m], 1e-15))))
        if ll > best_ll:
            best_ll = ll
            best_k = k_cand
            best_alpha = alpha_eb

    if best_k < k_max and (k_max - best_k) % 2 == 0:
        obs_k_chr = {c: marginalize_k(obs_k_chr[c], k_max, best_k) for c in chroms_fit}
        bg_k_chr = {c: marginalize_k(bg_k_chr[c], k_max, best_k) for c in chroms_fit}
        ok_tot = marginalize_k(ok_tot, k_max, best_k)
        bk_tot = marginalize_k(bk_tot, k_max, best_k)

    # Continuous Gamma-Poisson EB shrinkage for flanking dinucleotides (zero gap/overlap with k_core)
    hk = best_k // 2
    d_lo = max(0, 10 - hk)
    d_hi = min(20, 10 + (best_k - hk) - 1)
    flank_mask = np.ones(20, dtype=bool)
    flank_mask[d_lo:d_hi] = False
    rate_d_all = (od_tot.sum(axis=1, keepdims=True) + 1e-12) / (bd_tot.sum(axis=1, keepdims=True) + 1e-12)
    alpha_d_eb = _fit_gamma_poisson_eb_alpha(od_tot[flank_mask], (bd_tot * rate_d_all)[flank_mask])

    # Continuous 1D all-chromosome LOCO CV for dinuc_weight in [0, 1]
    ld_tr_by_c = {}
    for c in chroms_fit:
        if len(chroms_fit) > 1:
            od_tr = np.maximum(0.0, od_tot - obs_d_chr[c])
            bd_tr = np.maximum(0.0, bd_tot - bg_d_chr[c])
        else:
            od_tr, bd_tr = od_tot, bd_tot
        rate_d = (od_tr.sum(axis=1, keepdims=True) + 1e-12) / (bd_tr.sum(axis=1, keepdims=True) + 1e-12)
        ld_tr = np.log((od_tr + alpha_d_eb) / (bd_tr * rate_d + alpha_d_eb))
        ld_tr[d_lo:d_hi, :] = 0.0
        ld_tr_by_c[c] = ld_tr

    def neg_dinuc_cv(dw: float) -> float:
        dll = 0.0
        for c in chroms_fit:
            pred_d = bg_d_chr[c] * np.exp(dw * ld_tr_by_c[c])
            pred_d /= np.maximum(pred_d.sum(axis=1, keepdims=True), 1e-12)
            m = obs_d_chr[c] > 0
            dll += float(np.sum(obs_d_chr[c][m] * np.log(np.maximum(pred_d[m], 1e-15))))
        return -dll

    res_dw = minimize_scalar(neg_dinuc_cv, bounds=(0.0, 1.0), method="bounded")
    dinuc_weight = float(np.clip(res_dw.x, 0.0, 1.0)) if res_dw.success and np.isfinite(res_dw.x) else 0.0

    return Tn5BiasModel(
        k_core=best_k,
        block_bp=block_bp,
        chroms=chroms_fit,
        obs_kmer_chr=obs_k_chr,
        bg_kmer_chr=bg_k_chr,
        obs_dinuc_chr=obs_d_chr,
        bg_dinuc_chr=bg_d_chr,
        obs_kmer_tot=ok_tot,
        bg_kmer_tot=bk_tot,
        obs_dinuc_tot=od_tot,
        bg_dinuc_tot=bd_tot,
        eb_prior_pseudo=best_alpha,
        dinuc_weight=dinuc_weight,
        shift_L=shift_L,
        shift_R=shift_R,
        _loco_cache={},
        eb_dinuc_pseudo=alpha_d_eb,
    )


GC_BINS = 16


def _stieltjes_deg2_basis(
    gc: np.ndarray,
    weights: np.ndarray,
    clip_bounds: Optional[Tuple[float, float]] = None,
) -> Tuple[np.ndarray, Tuple[float, ...]]:
    """Construct weight-orthonormal Stieltjes degree-3 polynomials [Q1(g), Q2(g), Q3(g)] with Cov_w(Q) = I_3."""
    g = np.asarray(gc, dtype=np.float64)
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    w_sum = float(w.sum())
    if g.size == 0 or w_sum <= 0.0:
        return np.zeros((g.size, 3), dtype=np.float64), (0.0, 1.0, 0.5, 1.0, 0.25, 0.0, 1.0, 0.125, 0.0, 0.0, 1.0)
    wn = w / w_sum
    if clip_bounds is None:
        pos = g[w > 0]
        if pos.size >= 10:
            g_lo, g_hi = float(np.percentile(pos, 1.0)), float(np.percentile(pos, 99.0))
        else:
            g_lo, g_hi = float(g.min()), float(g.max())
    else:
        g_lo, g_hi = clip_bounds
    gc_c = np.clip(g, g_lo, g_hi)

    mu1 = float(wn @ gc_c)
    r1 = gc_c - mu1
    s1 = float(np.sqrt(max(float(wn @ (r1 * r1)), 1e-12)))
    q1 = r1 / s1 if s1 > 1e-5 else np.zeros_like(r1)

    g2 = gc_c * gc_c
    c20 = float(wn @ g2)
    c21 = float(wn @ (g2 * q1))
    r2 = g2 - c20 - c21 * q1
    s2 = float(np.sqrt(max(float(wn @ (r2 * r2)), 1e-12)))
    q2 = r2 / s2 if s2 > 1e-5 else np.zeros_like(r2)

    g3 = g2 * gc_c
    c30 = float(wn @ g3)
    c31 = float(wn @ (g3 * q1))
    c32 = float(wn @ (g3 * q2))
    r3 = g3 - c30 - c31 * q1 - c32 * q2
    s3 = float(np.sqrt(max(float(wn @ (r3 * r3)), 1e-12)))
    q3 = r3 / s3 if s3 > 1e-5 else np.zeros_like(r3)

    return np.column_stack([q1, q2, q3]), (g_lo, g_hi, mu1, s1, c20, c21, s2, c30, c31, c32, s3)


def _eval_stieltjes_deg2(gc: np.ndarray, params: Tuple[float, ...]) -> np.ndarray:
    """Evaluate frozen Stieltjes degree-3 orthonormal polynomials on any GC array."""
    g_lo, g_hi, mu1, s1, c20, c21, s2, c30, c31, c32, s3 = params
    gc_c = np.clip(np.asarray(gc, dtype=np.float64), g_lo, g_hi)
    q1 = (gc_c - mu1) / s1 if s1 > 1e-5 else np.zeros_like(gc_c)
    g2 = gc_c * gc_c
    q2 = (g2 - c20 - c21 * q1) / s2 if s2 > 1e-5 else np.zeros_like(gc_c)
    q3 = (g2 * gc_c - c30 - c31 * q1 - c32 * q2) / s3 if s3 > 1e-5 else np.zeros_like(gc_c)
    return np.column_stack([q1, q2, q3])


def _build_gc_partition(
    leaf_gc: np.ndarray,
    leaf_mass: np.ndarray,
    n_bins: int = GC_BINS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[float, ...]]:
    """Build strictly-non-negative partition-of-unity GC bins with Stieltjes degree-3 moments."""
    gc = np.asarray(leaf_gc, dtype=np.float64)
    w = np.maximum(np.asarray(leaf_mass, dtype=np.float64), 0.0)
    Q, params = _stieltjes_deg2_basis(gc, w)

    if gc.size == 0 or float(np.std(gc)) < 1e-4 or params[3] <= 1e-5:
        bin_id = np.zeros(gc.size, dtype=np.int32)
        hist_w = np.ones(1, dtype=np.float64)
        return bin_id, hist_w, np.zeros((1, 3), dtype=np.float64), params

    g_lo, g_hi = params[0], params[1]
    gc_c = np.clip(gc, g_lo, g_hi)
    qs = np.unique(np.quantile(gc_c, np.linspace(0.0, 1.0, n_bins + 1)))
    if qs.size <= 2:
        bin_id = np.zeros(gc.size, dtype=np.int32)
        B = 1
    else:
        bin_id = np.clip(np.digitize(gc_c, qs[1:-1]), 0, qs.size - 2).astype(np.int32)
        B = int(qs.size - 1)

    mass_b = np.bincount(bin_id, weights=w, minlength=B).astype(np.float64)
    cnt_b = np.bincount(bin_id, minlength=B).astype(np.float64)
    tot = float(mass_b.sum())
    hist_w = mass_b / tot if tot > 0 else (cnt_b / max(float(cnt_b.sum()), 1.0))

    hist_Q = np.zeros((B, 3), dtype=np.float64)
    for k in range(3):
        num = np.bincount(bin_id, weights=w * Q[:, k], minlength=B)
        num_u = np.bincount(bin_id, weights=Q[:, k], minlength=B)
        hist_Q[:, k] = np.where(mass_b > 0, num / np.maximum(mass_b, 1e-12), num_u / np.maximum(cnt_b, 1.0))

    return bin_id, hist_w, hist_Q, params


def _solve_exp_family_gc_mle(
    cell_mean_Q: np.ndarray,
    n_bg: np.ndarray,
    hist_w: np.ndarray,
    hist_Q: np.ndarray,
    apply_js_shrinkage: bool = True,
    n_newton: int = 10,
) -> np.ndarray:
    """Strictly-convex 3D Newton-Raphson MLE for Stieltjes orthonormal GC tilt eta in R^3."""
    n_cells = cell_mean_Q.shape[0]
    B = hist_w.size
    D = hist_Q.shape[1]
    if n_cells == 0 or B <= 1 or float(hist_w.sum()) <= 0.0:
        return np.zeros((n_cells, D), dtype=np.float64)

    hw = hist_w / float(hist_w.sum())
    mu0 = hw @ hist_Q
    Q0c = hist_Q - mu0[None, :]
    Cov0 = (Q0c.T * hw) @ Q0c
    if float(np.trace(Cov0)) < 1e-5:
        return np.zeros((n_cells, D), dtype=np.float64)
    Cov0_inv = np.linalg.inv(Cov0 + 1e-6 * np.eye(D))

    if apply_js_shrinkage:
        delta0 = cell_mean_Q - mu0[None, :]
        wald_quad = n_bg * np.sum((delta0 @ Cov0_inv) * delta0, axis=1)
        shrink = (n_bg / (n_bg + float(D))) * np.maximum(0.0, 1.0 - float(D) / np.maximum(wald_quad, 1e-12))
    else:
        shrink = np.where(n_bg > 0.0, 1.0, 0.0)

    eta = np.zeros((n_cells, D), dtype=np.float64)
    active = np.flatnonzero(shrink > 1e-6)
    if active.size == 0:
        return eta

    chunk = 8192
    log_hw = np.log(np.maximum(hw, 1e-15))
    eye_d = np.eye(D)
    for s0 in range(0, active.size, chunk):
        idx_c = active[s0 : s0 + chunk]
        target = cell_mean_Q[idx_c]
        reg_s = (0.5 / np.maximum(n_bg[idx_c], 20.0)) if apply_js_shrinkage else np.full(idx_c.size, 1e-8)
        reg = reg_s[:, None, None] * eye_d[None, :, :]
        et = np.zeros((idx_c.size, D), dtype=np.float64)
        for _ in range(n_newton):
            logits = log_hw[None, :] + et @ hist_Q.T
            logits -= logits.max(axis=1, keepdims=True)
            w = np.exp(logits)
            w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-15)
            mu = w @ hist_Q
            grad = target - mu - reg_s[:, None] * et
            EP2 = np.einsum("cb,bi,bj->cij", w, hist_Q, hist_Q)
            H = EP2 - mu[:, :, None] * mu[:, None, :] + reg + 1e-6 * eye_d[None, :, :]
            step = np.linalg.solve(H, grad[:, :, None]).squeeze(-1)
            step_norm = np.linalg.norm(step, axis=1, keepdims=True)
            step = np.where(step_norm > 1.5, step * (1.5 / np.maximum(step_norm, 1e-12)), step)
            et = np.clip(et + step, -3.0, 3.0)
            if float(np.max(np.abs(step))) < 1e-6:
                break
        eta[idx_c] = et * shrink[idx_c, None]

    return eta


def eval_gc_bin_tilts(eta: np.ndarray, hist_Q: np.ndarray) -> np.ndarray:
    """Evaluate strictly-positive exp(eta . Q_b) on partition-of-unity GC bins."""
    log_h = np.asarray(eta, dtype=np.float64) @ np.asarray(hist_Q, dtype=np.float64).T
    log_h -= log_h.max(axis=1, keepdims=True)
    return np.exp(log_h).astype(np.float32)


def fit_cell_gc_tilts(
    dataset: ChromatinDataset,
    use_huber_background: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[float, ...]]:
    """Zero-copy per-cell Empirical-Bayes Stieltjes orthonormal degree-3 GC tilts eta_i in R^3."""
    n_cells = dataset.X_leaf.shape[0]
    gc = dataset.leaf_gc.astype(np.float64)
    inv_fano = 1.0 / max(float(getattr(dataset, "count_fano_scale", 1.0)), 1.0)
    col_tot = np.asarray(dataset.X_leaf.sum(axis=0)).ravel().astype(np.float64) * inv_fano

    if use_huber_background and col_tot.size > 0:
        pos = col_tot[col_tot > 0]
        med = float(np.median(pos)) if pos.size > 0 else 1.0
        bg_leaf_w = np.minimum(col_tot, med) / np.maximum(col_tot, 1.0)
    else:
        bg_leaf_w = np.ones_like(col_tot)

    bg_mass = col_tot * bg_leaf_w
    bin_id, hist_w, hist_Q, st_params = _build_gc_partition(gc, bg_mass, n_bins=GC_BINS)

    if hist_w.size <= 1 or float(bg_mass.sum()) <= 0.0:
        eta = np.zeros((n_cells, 3), dtype=np.float64)
    else:
        Q = _eval_stieltjes_deg2(gc, st_params)
        # Zero-copy weighted projections: X @ (w * Q) instead of X.multiply(w) @ Q!
        w_f = bg_leaf_w.astype(np.float64)
        n_bg = np.asarray(dataset.X_leaf @ w_f).ravel().astype(np.float64) * inv_fano
        cell_Q = np.asarray(dataset.X_leaf @ (w_f[:, None] * Q), dtype=np.float64) * inv_fano
        cell_mean = cell_Q / np.maximum(n_bg[:, None], 1.0)
        eta = _solve_exp_family_gc_mle(cell_mean, n_bg, hist_w, hist_Q, apply_js_shrinkage=True)

    h_bins = eval_gc_bin_tilts(eta, hist_Q)
    return eta.astype(np.float32), h_bins.astype(np.float32), bin_id, hist_Q, st_params
