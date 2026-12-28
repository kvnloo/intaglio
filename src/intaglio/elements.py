"""Accessible elements of one sample."""
from __future__ import annotations

import ctypes
import threading
import warnings
from typing import Optional, Tuple

import os
import numpy as np
import pandas as pd
from scipy.stats import norm

from ._native import get_native_lib
from .fragments import ChromatinDataset
from .openness import BIN_BP, Survey, Track, in_parallel, pointers, window_reach
from .store import CompactChromatinStore
from .tn5_bias import _BASE_LUT, tn5_cut_shifts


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


class _Genome:
    """The sequence of a genome, as ``openness.Survey`` asks for it: from several threads at a time."""

    def __init__(self, path: str):
        import pyfaidx
        self.fasta, self.lock = pyfaidx.Fasta(path, sequence_always_upper=True), threading.Lock()
        self.path, self.plain = path, not path.lower().endswith((".gz", ".bgz", ".bgzf"))

    def read(self, chrom: str, start: int, end: int) -> np.ndarray:
        """The letters from ``start`` to ``end``; N outside the chromosome, or if it is not in the file."""
        letters, size = np.full(end - start, ord("N"), dtype=np.uint8), len(self.fasta[chrom]) if chrom in self.fasta else 0
        low, high = max(start, 0), min(end, size)
        if low < high:
            letters[low - start:high - start] = self._lines(chrom, low, high)
        return letters

    def _lines(self, chrom: str, low: int, high: int) -> np.ndarray:
        """Letters within a chromosome: the lines of the file without their ends if all are equally long, else by pyfaidx, which is slower."""
        if self.plain:
            index = self.fasta.faidx.index[chrom]
            width, step = index.lenc, index.lenb
            if width > 0 and step >= width:
                first, last = low // width, (high - 1) // width + 1
                with open(self.path, "rb") as file:                  # not one for all threads: files on a network are fast only if each is read in order
                    file.seek(index.offset + first * step)
                    raw = np.frombuffer(file.read((last - first) * step), dtype=np.uint8)
                if raw.size < (last - first) * step:                 # the last line of the file may be short
                    raw = np.concatenate([raw, np.zeros((last - first) * step - raw.size, dtype=np.uint8)])
                lines = raw.reshape(-1, step)
                letters = lines[:, :width].reshape(-1)[low - first * width:high - first * width]
                if (lines[:-1, width:] <= ord("\r")).all() and (letters > ord("\r")).all():
                    return letters
        with self.lock:
            return np.frombuffer(str(self.fasta[chrom][low:high]).encode("ascii"), dtype=np.uint8)

    def copies(self, chrom: str, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        """Mean number of times that the k-mers of each place occur within it: 1 in unique sequence, n in n tandem copies.

        k is the length at which a k-mer is not expected to occur twice in the chromosome by chance. ``start`` ascends.
        """
        copies, lib = np.ones(start.size, dtype=np.float64), get_native_lib()
        if chrom not in self.fasta or start.size == 0:
            return copies
        k = max(8, min(31, int(np.ceil(np.log(max(len(self.fasta[chrom]), 16)) / np.log(4.0)))))
        edges = np.concatenate([[0], np.flatnonzero(np.diff(start // 10_000_000)) + 1, [start.size]])          # places near each other are read at once
        for a, b in zip(edges[:-1], edges[1:]):
            letters = self.read(chrom, start[a], end[a:b].max())
            first, last = (start[a:b] - start[a]).astype(np.int64), (end[a:b] - start[a]).astype(np.int64)
            if lib is not None and hasattr(lib, "intaglio_copies_within"):
                lib.intaglio_copies_within(*pointers(letters, first, last, copies[a:b]), b - a, k)
                continue
            for i, base in enumerate(_BASE_LUT[letters[x:y]].astype(np.int64) for x, y in zip(first, last)):
                size = max(base.size - k + 1, 0)
                kmer, known = np.zeros(size, dtype=np.int64), np.ones(size, dtype=bool)
                for step in range(k):
                    at = base[step:step + size]
                    kmer, known = 4 * kmer + at, known & (at >= 0)
                times = np.unique(kmer[known], return_counts=True)[1]
                if times.size:
                    copies[a + i] = (times ** 2).sum() / times.sum()
        return copies


def _open_genome(dataset: ChromatinDataset) -> Optional[_Genome]:
    """The dataset's genome, or None (with a warning if one is named but of no use)."""
    path = getattr(dataset, "fasta_path", None)
    if path is None:
        return None
    unchecked = "places that the enzyme likes to cut and tandem repeats are not told from open ones"
    if not os.path.exists(str(path)):
        warnings.warn(f"dataset.fasta_path ({path}) does not exist on disk; {unchecked}.", RuntimeWarning, stacklevel=3)
        return None
    genome = _Genome(str(path))
    missing = [c for c in dataset.chroms if c not in genome.fasta]
    if len(missing) == len(dataset.chroms):
        genome.fasta.close()
        warnings.warn(f"dataset.fasta_path shares no chromosome names with dataset.chroms; {unchecked}.", RuntimeWarning, stacklevel=3)
        return None
    if missing:
        preview = ", ".join(missing[:5]) + ("..." if len(missing) > 5 else "")
        warnings.warn(
            f"dataset.fasta_path is missing {len(missing)} chromosome(s) present in dataset.chroms ({preview}); {unchecked} there.",
            RuntimeWarning, stacklevel=3)
    return genome


ELEMENT_COLUMNS = ["chrom", "start", "end", "width_bp", "counts", "expected", "fold_enrichment", "score", "z_glr", "qvalue", "significant"]


def _open_places(dataset: ChromatinDataset, cell_mask: Optional[np.ndarray], alpha: float) -> pd.DataFrame:
    """Survey the fragments of the chosen cells (``openness.py``); the last table is kept, since footprinting asks for it again.

    A fragment counts once for each start, end and cell: further copies are PCR duplicates.
    """
    from .footprinting import _dedup_frags_96bit
    from .fragments import read_chrom_shard

    mask = None
    if cell_mask is not None:
        mask = np.asarray(cell_mask, dtype=bool).ravel()
        if mask.size != dataset.X_leaf.shape[0]:
            raise ValueError(f"cell_mask length {mask.size} != n_cells {dataset.X_leaf.shape[0]}.")
    path = str(dataset.fasta_path)
    asked = (str(dataset.shard_dir), path, os.path.exists(path), float(dataset.physics.nfr_upper_bp), alpha, None if mask is None else mask.tobytes())
    if getattr(dataset, "_last_open_places", (None,))[0] == asked:
        return dataset._last_open_places[1].copy()
    reach, lib = window_reach(float(dataset.physics.nfr_upper_bp)), get_native_lib()

    def read(cid: int) -> Track:
        frags = read_chrom_shard(dataset.shard_dir, cid, len(dataset.chroms), memmap=True)
        frags = np.array(frags[:, :3] if mask is None else frags[mask[frags[:, 2]], :3], dtype=np.int32, order="C", copy=True)
        chrom = dataset.chroms[cid]
        return Track.of(chrom, int(dataset.chrom_lengths[chrom]), _dedup_frags_96bit(frags, lib), reach)

    tracks = in_parallel(read, len(dataset.chroms))
    if not any(t.cuts[-1] for t in tracks):
        return pd.DataFrame(columns=ELEMENT_COLUMNS)
    genome = _open_genome(dataset)
    try:
        survey = Survey(tracks, alpha, genome, (0, 0) if genome is None else tn5_cut_shifts(dataset, genome.fasta, None if mask is not None else tracks))
    finally:
        if genome is not None:
            genome.fasta.close()
    p, tracks = survey.places, survey.tracks
    df = pd.DataFrame({"chrom": np.array([t.chrom for t in tracks], dtype=object)[p["track"]], "start": p["first"] * BIN_BP})
    df["end"] = np.minimum(p["end"] * BIN_BP, np.array([t.length_bp for t in tracks])[p["track"]])
    df["width_bp"] = df["end"] - df["start"]
    df["counts"] = 0.0
    for i, own in p.groupby("track"):
        df.loc[own.index, "counts"] = tracks[i].cuts[own["end"]].astype(np.float64) - tracks[i].cuts[own["first"]]
    cuts_per_bin = 2.0 * survey.per_bin / survey.typical          # expected in one bin, for each fragment expected in its window
    df["expected"] = p["expected"] * cuts_per_bin * (p["end"] - p["first"])
    df["fold_enrichment"] = p["count"] / p["expected"]
    df["score"] = df["z_glr"] = np.sqrt(2.0 * p["strength"] / survey.dispersion)
    df["qvalue"], df["significant"] = p["qvalue"], p["qvalue"] <= alpha
    df = df.sort_values(by=["significant", "qvalue", "score", "chrom", "start"], ascending=[False, True, False, True, True]).reset_index(drop=True)
    dataset._last_open_places = asked, df
    del survey, tracks, p
    if lib is not None and hasattr(lib, "intaglio_give_back_memory"):
        lib.intaglio_give_back_memory()                          # the footprints need it in other sizes
    return df.copy()


def call_accessible_elements(
    dataset: ChromatinDataset,
    cell_mask: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    min_width_bp: Optional[int] = None,
    max_width_bp: Optional[int] = None,
) -> pd.DataFrame:
    """Call accessible chromatin elements from a single sample.

    On raw fragments an element is a place that holds more fragments, and shorter ones, than closed DNA of this sample
    shows in such surroundings and of such a sequence (``openness.py``). ``qvalue`` is the false discovery rate,
    ``score`` the evidence in standard deviations. Tile matrices carry no fragments, so there counts decide alone.
    """
    cols_out = ELEMENT_COLUMNS
    if dataset.shard_dir is not None and len(dataset.chroms) > 0:
        df = _open_places(dataset, cell_mask, alpha)
        if min_width_bp is not None:
            df = df[df["width_bp"] >= int(min_width_bp)]
        if max_width_bp is not None:
            df = df[df["width_bp"] <= int(max_width_bp)]
        return df.reset_index(drop=True)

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
        from scipy.ndimage import median_filter as _median_filter
        # 100 kb domain-scale local trimmed background (matches openness.py far reach: tracks CN/euchromatin domains
        # without erasing 6-45 kb super-enhancers or broad accessible domains!)
        win_bg = min(n_grid, max(1, int(round(100_000.0 / base_step))))
        if win_bg % 2 == 0 and win_bg > 1:
            win_bg += 1
        loc_med = _median_filter(g_obs, size=min(win_bg, n_grid), mode="nearest") if n_grid >= 3 else g_obs.copy()
        loc_cut = loc_med + 4.0 * np.sqrt(np.maximum(loc_med, 1.0))
        chr_bg_m = g_obs <= loc_cut
        # Compute local mean with a tight 10 kb kernel over the 100 kb-trimmed background mask (prevents 100 kb boxcar
        # smearing across sharp CN/euchromatin step boundaries while falling back to the 100 kb mean inside broad domains!),
        # and enforce the exact Chen-Rubin Poisson/NB median-mean floor (g_exp >= loc_med)!
        win_10k = min(n_grid, max(3, int(round(10_000.0 / base_step))))
        if win_10k % 2 == 0 and win_10k > 1:
            win_10k += 1
        ker_100 = np.ones(min(win_bg, n_grid), dtype=np.float64)
        ker_10 = np.ones(min(win_10k, n_grid), dtype=np.float64)
        bg_ind = chr_bg_m.astype(np.float64)
        bg_num_100 = np.convolve(g_obs * bg_ind, ker_100, mode="same")
        bg_den_100 = np.convolve(bg_ind, ker_100, mode="same")
        bg_num_10 = np.convolve(g_obs * bg_ind, ker_10, mode="same")
        bg_den_10 = np.convolve(bg_ind, ker_10, mode="same")
        lam_chr = float(g_obs[chr_bg_m].mean()) if np.any(chr_bg_m) else float(np.median(g_obs))
        lam_chr = max(lam_chr, 1e-6)
        g_loc_100 = np.where(bg_den_100 >= 1.0, bg_num_100 / np.maximum(bg_den_100, 1.0), np.maximum(loc_med, lam_chr))
        g_loc = np.where(bg_den_10 >= 4.0, bg_num_10 / np.maximum(bg_den_10, 1.0), g_loc_100)
        g_exp = np.maximum(np.maximum(g_loc, loc_med), 1e-6)
        # Unbiased Pearson moment dispersion estimator: E[(Y - mu)^2 / mu] = 1 for ALL Poisson(mu > 0) with zero discrete
        # quantization bias (unlike median(chi2) / 0.4549 which inflates to ~1.98 on exact Poisson(2.5)!)
        bg_pos = chr_bg_m & (g_exp >= 1.0)
        if int(np.count_nonzero(bg_pos)) >= 20:
            chi2_bg = ((g_obs[bg_pos] - g_exp[bg_pos]) ** 2) / g_exp[bg_pos]
            phi_bg = max(1.0, float(np.mean(chi2_bg)))
        else:
            phi_bg = 1.0
        inv_phi = 1.0 / phi_bg

        C_pois = 1000.0
        pref_A = np.concatenate([[0.0], np.cumsum(g_obs * inv_phi)])
        pref_exp = np.concatenate([[0.0], np.cumsum(g_exp * inv_phi)])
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
                obs_k = obs_a[keep_m] * phi_bg
                exp_k = exp_a[keep_m] * phi_bg
                fe_k = obs_k / np.maximum(exp_k, 1e-6)
                tv_k = tv_a[keep_m]
                gz_k = gz_a[keep_m]
                for idx_k in range(st_a.size):
                    recs.append((cname, int(st_a[idx_k]), int(en_a[idx_k]), int(w_k[idx_k]), float(obs_k[idx_k]), float(exp_k[idx_k]), float(fe_k[idx_k]), float(tv_k[idx_k]), float(gz_k[idx_k])))

        # Pass 2: Residual rescan with Pass-1 bins masked from both obs and exp (recovers broad domains without merging isolated enhancers)
        if np.any(claimed) and not np.all(claimed):
            g_obs_r = np.where(claimed, 0.0, g_obs * inv_phi)
            g_exp_r = np.where(claimed, 0.0, g_exp * inv_phi)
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
                obs_i = float(pA_r[ebi] - pA_r[sbi]) * phi_bg
                exp_i = float(pE_r[ebi] - pE_r[sbi]) * phi_bg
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
