"""Streaming multi-sample fragment ingestion, disk-backed stores, AnnData/BAM readers, and gene activity."""
from __future__ import annotations

import ctypes
import gzip
import os
import re
import shutil
import tempfile
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._native import _single_thread_blas, get_native_lib
from .gene_activity import GeneActivityMatrix, fitted_neighbors
from .store import CompactChromatinStore

SparseLike = Union[sp.csr_matrix, CompactChromatinStore]


@dataclass
class FragmentPhysics:
    """Empirical biophysical scales derived directly from the fragment-length distribution."""
    nfr_mode_bp: float         # Mode of sub-nucleosomal fragment length
    nfr_upper_bp: int          # First local minimum above NFR mode (or median on unimodal naked DNA)
    nuc_repeat_bp: int         # Mono-nucleosome repeat length L_nuc (~168-200 bp)
    leaf_bp: int               # Data-driven leaf lattice width (power-of-2 anchored to NFR scale)
    has_nucleosome_periodicity: bool
    len_hist: np.ndarray       # (1024,) empirical fragment length histogram


@dataclass
class ChromatinDataset:
    """Unified peak-free chromatin representation supporting raw fragments, disk-backed stores, or tile matrices."""
    X_leaf: SparseLike                       # (n_cells, n_active_leaves) CSR or CompactChromatinStore
    barcodes: np.ndarray                     # (n_cells,) cell barcode strings
    chroms: List[str]                        # ordered chromosome names
    chrom_lengths: Dict[str, int]            # chrom -> length in bp
    leaf_chrom_idx: np.ndarray               # (n_active_leaves,) int32 chrom id
    leaf_start_bp: np.ndarray                # (n_active_leaves,) int64 genomic start bp (safe for >2.14 Gb chroms)
    leaf_width_bp: np.ndarray                # (n_active_leaves,) int32 genomic width bp
    leaf_gc: np.ndarray                      # (n_active_leaves,) float32 GC fraction in [0, 1]
    cell_nfrag: np.ndarray                   # (n_cells,) float64 total kept fragments
    cell_collisions: np.ndarray              # (n_cells,) int64 diploid >2-overlap collisions
    cell_gc_moments: Optional[np.ndarray]    # (n_cells, 4) exact fragment-GC Legendre sums [1, P1, P2, P3]
    physics: FragmentPhysics
    shard_dir: Optional[str] = None          # binary per-chrom shards for 1bp footprinting / Tn5 bias
    fasta_path: Optional[str] = None
    sample_labels: Optional[np.ndarray] = None  # (n_cells,) sample/batch labels from multi-sample ingest
    count_fano_scale: float = 1.0  # data-driven baseline Fano factor a0 >= 1.0 from V(mu) = (a0 + a1*mu)*mu
    count_disp_slope: float = 0.0  # data-driven quadratic overdispersion slope a1 >= 0.0 from V(mu) = (a0 + a1*mu)*mu
    _temp_shard_owned: bool = False
    source_col_idx: Optional[np.ndarray] = None  # maps raw input columns -> sorted/filtered X_leaf columns
    source_n_cols: Optional[int] = None
    provenance: Optional[Dict[str, Any]] = None  # optional reactive Merkle stack provenance

    def __post_init__(self) -> None:
        if self._temp_shard_owned and self.shard_dir is not None:
            self._shard_finalizer = weakref.finalize(self, shutil.rmtree, str(self.shard_dir), True)


    def align_query(self, X_raw: Any) -> sp.csr_matrix:
        """Align a raw query matrix from the original pre-sort/pre-filter input feature space to ``X_leaf``.

        Use this when ``from_tile_matrix()`` or ``from_anndata()`` filtered low-count columns or
        lex-sorted features by ``(chrom, start)`` before fitting, so ``emb.transform(ds.align_query(X_raw))``
        never mismatches feature columns.
        """
        X_csr = _coerce_to_csr(X_raw, copy=False)
        if self.source_col_idx is None or self.source_n_cols is None:
            if X_csr.shape[1] != self.X_leaf.shape[1]:
                raise ValueError(f"Expected {self.X_leaf.shape[1]} columns, got {X_csr.shape[1]}.")
            return X_csr
        if X_csr.shape[1] != self.source_n_cols:
            raise ValueError(
                f"Expected {self.source_n_cols} raw input columns (matching original matrix passed to "
                f"from_tile_matrix/from_anndata), got {X_csr.shape[1]}."
            )
        return X_csr[:, self.source_col_idx].tocsr()

    def to_compact_store(self, store_dir: Optional[str | Path] = None, build_csc: bool = True) -> "ChromatinDataset":
        """Convert X_leaf in-place to a disk-backed uint8 + int32 CompactChromatinStore."""
        if not isinstance(self.X_leaf, CompactChromatinStore):
            self.X_leaf = CompactChromatinStore.from_csr(self.X_leaf, store_dir=store_dir, build_csc=build_csc)
        return self


def _release_shard_memmap(arr: Any) -> None:
    """Advise the kernel to retire read-once memmapped shard pages and close the mapping cleanly."""
    if isinstance(arr, np.memmap):
        mm = getattr(arr, "_mmap", None)
        if mm is not None:
            try:
                import mmap as _mmap
                if hasattr(_mmap, "MADV_DONTNEED"):
                    mm.madvise(_mmap.MADV_DONTNEED)
            except Exception:
                pass
            try:
                mm.close()
            except Exception:
                pass


def read_chrom_shard(shard_dir: str | Path, cid: int, n_chroms: int, memmap: bool = True) -> np.ndarray:
    """Read (n_frags, 3) int32 (start, end, cell_id) for chromosome `cid` (handles pooled scaffolds >255)."""
    sdir = Path(shard_dir)
    if n_chroms <= 256 or cid < 255:
        sfile = sdir / f"chr_{cid}.bin"
        if not sfile.exists() or sfile.stat().st_size == 0:
            return np.zeros((0, 3), dtype=np.int32)
        n_i32 = sfile.stat().st_size // 4
        if memmap:
            return np.memmap(sfile, dtype=np.int32, mode="r", shape=(n_i32 // 3, 3))
        return np.fromfile(sfile, dtype=np.int32).reshape(-1, 3)
    pfile = sdir / "chr_pooled.bin"
    if not pfile.exists() or pfile.stat().st_size == 0:
        return np.zeros((0, 3), dtype=np.int32)
    n_i32 = pfile.stat().st_size // 4
    arr = np.memmap(pfile, dtype=np.int32, mode="r", shape=(n_i32 // 4, 4))
    m = arr[:, 3] == cid
    return np.ascontiguousarray(arr[m, :3], dtype=np.int32) if np.any(m) else np.zeros((0, 3), dtype=np.int32)


def _pava_inc_1d(y: np.ndarray) -> Tuple[np.ndarray, int]:
    """Exact O(M) unweighted Pool-Adjacent-Violators non-decreasing Poisson/L2 MLE."""
    vals: List[float] = []
    wts: List[int] = []
    for v in y:
        vals.append(float(v))
        wts.append(1)
        while len(vals) >= 2 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            wts[-2] = w
            vals.pop()
            wts.pop()
    out = np.empty(len(y), dtype=np.float64)
    pos = 0
    for v, w in zip(vals, wts):
        out[pos : pos + w] = v
        pos += w
    return out, len(vals)


def _pava_dec_1d(y: np.ndarray) -> Tuple[np.ndarray, int]:
    """Exact O(M) unweighted Pool-Adjacent-Violators non-increasing Poisson/L2 MLE."""
    f, k = _pava_inc_1d(y[::-1])
    return f[::-1].copy(), k


def _poisson_deviance_1d(y: np.ndarray, mu: np.ndarray) -> float:
    """Exact Poisson deviance 2 * sum(y * log(y / mu) - (y - mu))."""
    mc = np.maximum(mu, 1e-12)
    pos = y > 0.0
    safe_y = np.where(pos, y, 1.0)
    d = np.where(pos, y * np.log(safe_y / mc) - (y - mc), mc)
    return float(2.0 * np.sum(d))


def _fit_unimodal_poisson_pava(
    y: np.ndarray, m_lo: int = 0, m_hi: Optional[int] = None
) -> Tuple[float, np.ndarray, int, int]:
    """Exact unimodal Poisson MLE on y[0..M-1] via mode-indexed increasing/decreasing PAVA."""
    m_len = int(y.size)
    if m_hi is None:
        m_hi = m_len - 1
    best_d = float("inf")
    best_mu = np.full(m_len, float(np.mean(y)) if m_len else 0.0, dtype=np.float64)
    best_p = 1
    best_m = m_lo
    for m in range(m_lo, m_hi + 1):
        fl, pl = _pava_inc_1d(y[: m + 1])
        fr, pr = _pava_dec_1d(y[m:])
        mu = np.empty(m_len, dtype=np.float64)
        mu[:m] = fl[:-1]
        mu[m] = max(fl[-1], fr[0])
        mu[m + 1 :] = fr[1:]
        if m + 1 < m_len:
            fr2, pr2 = _pava_dec_1d(y[m + 1 :])
            if fl[-1] >= fr2[0]:
                mu1 = np.concatenate([fl, fr2])
                d1 = _poisson_deviance_1d(y, mu1)
                p1 = pl + pr2
            else:
                mu1, d1, p1 = mu, _poisson_deviance_1d(y, mu), pl + pr - 1
        else:
            mu1, d1, p1 = fl, _poisson_deviance_1d(y, fl), pl
        if m > 0:
            fl2, pl2 = _pava_inc_1d(y[:m])
            if fr[0] >= fl2[-1]:
                mu2 = np.concatenate([fl2, fr])
                d2 = _poisson_deviance_1d(y, mu2)
                p2 = pl2 + pr
            else:
                mu2, d2, p2 = mu1, d1, p1
        else:
            mu2, d2, p2 = fr, _poisson_deviance_1d(y, fr), pr
        if d2 < d1:
            d1, mu1, p1 = d2, mu2, p2
        if d1 < best_d:
            best_d, best_mu, best_p, best_m = d1, mu1, p1, m
    return best_d, best_mu, best_p, best_m


def _detect_nucleosome_periodicity_pava(len_hist: np.ndarray, bin_bp: int = 10) -> bool:
    """Zero-threshold unimodal-vs-bimodal Poisson PAVA Quasi-BIC nucleosome periodicity test.

    Aggregates fragment lengths on [20, 290) bp at one B-DNA helical turn (10 bp, M=27 bins, below dinucleosome rise)
    to average out the 10.5-bp rotational groove ripple, then compares the exact unimodal
    Poisson MLE (p0 pieces + 1 mode) against a tight upper-bound split-point bimodal NFR+mononucleosome fit
    (p1 pieces + 2 modes + 1 valley) with residual-deviance quasi-Poisson dispersion phi1:
        Quasi-BIC = (D0 - D1) / max(1, D1 / max(1, M - p1)) - max(3, (p1 - p0) + 2) * log(M) > 0.
    """
    h = np.asarray(len_hist, dtype=np.float64)
    if bin_bp <= 0 or h.size < 20 + bin_bp * 5:
        return False
    hi_end = min(290, int(h.size))
    n_bins = (hi_end - 20) // bin_bp
    if n_bins < 5:
        return False
    y = h[20 : 20 + n_bins * bin_bp].reshape(n_bins, bin_bp).sum(axis=1)
    if not np.all(np.isfinite(y)) or float(y.sum()) <= 0.0:
        return False
    nfr_hi = max(1, min(n_bins - 3, (120 - 20) // bin_bp))
    nuc_lo = max(nfr_hi + 1, min(n_bins - 2, (140 - 20) // bin_bp))
    nuc_hi = max(nuc_lo, min(n_bins - 1, (240 - 20) // bin_bp))
    if nuc_lo >= n_bins - 1:
        return False

    d0, _, p0, _ = _fit_unimodal_poisson_pava(y)
    d1 = float("inf")
    p1 = 2
    for v in range(1, min(nuc_hi, n_bins - 1)):
        _, mul, pl, ml = _fit_unimodal_poisson_pava(y[: v + 1], m_lo=0, m_hi=min(nfr_hi, v))
        _, mur, pr, mr_rel = _fit_unimodal_poisson_pava(
            y[v:], m_lo=max(0, nuc_lo - v), m_hi=min(nuc_hi - v, n_bins - 1 - v)
        )
        mr = v + mr_rel
        if not (ml < v < mr):
            continue
        mu = np.empty(n_bins, dtype=np.float64)
        mu[:v] = mul[:-1]
        mu[v] = min(mul[-1], mur[0])
        mu[v + 1 :] = mur[1:]
        d_tot = _poisson_deviance_1d(y, mu)
        if d_tot < d1:
            d1 = d_tot
            p1 = pl + pr - 1
    if not np.isfinite(d1):
        return False
    dd = max(0.0, d0 - d1)
    dk = max(3, (p1 - p0) + 2)
    df_res = max(1, n_bins - p1)
    phi1 = max(1.0, d1 / float(df_res))
    return bool((dd / phi1) - float(dk) * float(np.log(float(n_bins))) > 0.0)


def infer_fragment_physics(len_hist: np.ndarray) -> FragmentPhysics:
    """Derive empirical NFR scale, nucleosome repeat L_nuc, and leaf resolution directly from p(l)."""
    h = np.asarray(len_hist, dtype=np.float64)
    total = h.sum()
    if total <= 0:
        return FragmentPhysics(
            nfr_mode_bp=60.0, nfr_upper_bp=120, nuc_repeat_bp=180,
            leaf_bp=256, has_nucleosome_periodicity=False, len_hist=h,
        )
    ker = np.array([1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1], dtype=np.float64)
    ker /= ker.sum()
    hs = np.convolve(h, ker, mode="same")

    nfr_mode = int(20 + np.argmax(hs[20:121]))
    nuc_peak = int(145 + np.argmax(hs[145:241]))
    valley_lo = min(nfr_mode + 10, 120)
    valley_hi = max(valley_lo + 5, nuc_peak - 5)
    valley = int(valley_lo + np.argmin(hs[valley_lo:valley_hi + 1]))

    has_nuc = _detect_nucleosome_periodicity_pava(h, bin_bp=10)
    if has_nuc:
        nfr_upper = int(np.clip(valley, 80, 155))
        nuc_repeat = int(np.clip(nuc_peak, 150, 220))
    else:
        cdf = np.cumsum(h) / total
        med = int(np.searchsorted(cdf, 0.5))
        nfr_upper = int(np.clip(med, 60, 180))
        nuc_repeat = int(np.clip(max(med, 168), 140, 240))

    target = 2.0 * nfr_upper
    p2 = int(2 ** np.round(np.log2(max(target, 128.0))))
    leaf_bp = int(np.clip(p2, 128, 512))
    return FragmentPhysics(
        nfr_mode_bp=float(nfr_mode),
        nfr_upper_bp=nfr_upper,
        nuc_repeat_bp=nuc_repeat,
        leaf_bp=leaf_bp,
        has_nucleosome_periodicity=has_nuc,
        len_hist=h,
    )


def _compute_leaf_gc_from_seq(seq_bytes: bytes, bin_ids: np.ndarray, leaf_bp: int) -> np.ndarray:
    """Vectorized GC fraction per active leaf bin from chromosome ASCII sequence."""
    arr = np.frombuffer(seq_bytes, dtype=np.uint8)
    is_gc = ((arr == ord("G")) | (arr == ord("g")) | (arr == ord("C")) | (arr == ord("c"))).astype(np.int32)
    pref = np.empty(len(arr) + 1, dtype=np.int32)
    pref[0] = 0
    np.cumsum(is_gc, out=pref[1:])
    starts = np.minimum(bin_ids.astype(np.int64) * leaf_bp, len(arr))
    ends = np.minimum(starts + leaf_bp, len(arr))
    lens = np.maximum(ends - starts, 1)
    return ((pref[ends] - pref[starts]) / lens).astype(np.float32)


def _ingest_fragments_python_fallback(
    frag_path: str | Path,
    barcodes: Sequence[str],
    chrom_sizes: Dict[str, int],
    fasta_path: Optional[str | Path],
    shard_dir: Optional[str | Path],
    leaf_bp: Optional[int],
    min_leaf_count: int,
) -> ChromatinDataset:
    """Pure-Python gzip fallback for ingest_fragments when no C++20 compiler/shared library is available."""
    warnings.warn(
        "INTAGLIO native C++20 core unavailable; running pure-Python fragment ingestion fallback.",
        RuntimeWarning,
        stacklevel=3,
    )
    bc_arr = np.asarray(barcodes, dtype=str)
    n_cells = int(bc_arr.size)
    bc_map = {str(b): i for i, b in enumerate(bc_arr)}
    chrom_list = list(chrom_sizes.keys())
    chr_map = {c: i for i, c in enumerate(chrom_list)}
    chr_lens = [int(chrom_sizes[c]) for c in chrom_list]

    len_hist = np.zeros(1024, dtype=np.int64)
    cell_nfrag = np.zeros(n_cells, dtype=np.int64)
    cell_collisions = np.zeros(n_cells, dtype=np.int64)
    per_chr_frags: List[List[Tuple[int, int, int]]] = [[] for _ in chrom_list]

    open_fn = gzip.open if str(frag_path).endswith(".gz") else open
    with open_fn(str(frag_path), "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line or line[0] == "#":
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 4:
                continue
            cid = chr_map.get(parts[0])
            if cid is None:
                continue
            cell = bc_map.get(parts[3])
            if cell is None:
                continue
            s = int(parts[1])
            e = int(parts[2])
            if e <= s or s < 0 or e > chr_lens[cid]:
                continue
            flen = e - s
            if flen < 1024:
                len_hist[flen] += 1
            cell_nfrag[cell] += 1
            per_chr_frags[cid].append((s, e, cell))

    for flist in per_chr_frags:
        if not flist:
            continue
        is_sorted = all(flist[k][0] >= flist[k - 1][0] for k in range(1, len(flist)))
        scan_list = flist if is_sorted else sorted(flist, key=lambda x: (x[0], x[1]))
        last_e1 = np.full(n_cells, -1, dtype=np.int64)
        last_e2 = np.full(n_cells, -1, dtype=np.int64)
        for s, e, cell in scan_list:
            if s < last_e2[cell]:
                cell_collisions[cell] += 1
            if e >= last_e1[cell]:
                last_e2[cell] = last_e1[cell]
                last_e1[cell] = e
            elif e > last_e2[cell]:
                last_e2[cell] = e

    physics = infer_fragment_physics(len_hist)
    if leaf_bp is not None:
        physics.leaf_bp = int(leaf_bp)
    lb = int(physics.leaf_bp)

    if shard_dir is not None:
        os.makedirs(shard_dir, exist_ok=True)
        n_ch = len(chrom_list)
        pooled = []
        for cid, flist in enumerate(per_chr_frags):
            if n_ch <= 256 or cid < 255:
                arr = np.asarray(flist, dtype=np.int32).reshape(-1, 3) if flist else np.zeros((0, 3), dtype=np.int32)
                arr.tofile(os.path.join(str(shard_dir), f"chr_{cid}.bin"))
            elif flist:
                arr = np.asarray(flist, dtype=np.int32).reshape(-1, 3)
                pooled.append(np.column_stack([arr, np.full(arr.shape[0], cid, dtype=np.int32)]))
        if n_ch > 256:
            p_arr = np.vstack(pooled).astype(np.int32) if pooled else np.zeros((0, 4), dtype=np.int32)
            p_arr.tofile(os.path.join(str(shard_dir), "chr_pooled.bin"))

    fa = None
    if fasta_path is not None:
        import pyfaidx
        fa = pyfaidx.Fasta(str(fasta_path))

    csr_blocks, leaf_cids, leaf_starts, leaf_widths, leaf_gcs = [], [], [], [], []
    for cid, cname in enumerate(chrom_list):
        flist = per_chr_frags[cid]
        if not flist:
            continue
        frags = np.asarray(flist, dtype=np.int64).reshape(-1, 3)
        mids = frags[:, 0] + ((frags[:, 1] - frags[:, 0]) >> 1)
        bins = (mids // lb).astype(np.int64)
        cells = frags[:, 2].astype(np.int32)
        n_bins_c = int((chr_lens[cid] + lb - 1) // lb)
        X_c = sp.coo_matrix((np.ones(frags.shape[0], dtype=np.float32), (cells, bins)), shape=(n_cells, n_bins_c)).tocsc()
        col_tot = np.asarray(X_c.sum(axis=0)).ravel()
        keep = np.flatnonzero(col_tot >= min_leaf_count)
        if keep.size == 0:
            continue
        csr_blocks.append(X_c[:, keep].tocsr())
        leaf_cids.append(np.full(keep.size, cid, dtype=np.int32))
        leaf_starts.append((keep.astype(np.int64) * lb).astype(np.int64))
        leaf_widths.append(np.full(keep.size, lb, dtype=np.int32))
        if fa is not None and cname in fa:
            seq_b = read_chrom_sequence(fa, cname, chr_lens[cid])
            leaf_gcs.append(_compute_leaf_gc_from_seq(seq_b, keep, lb))
        else:
            leaf_gcs.append(np.full(keep.size, 0.5, dtype=np.float32))

    if csr_blocks:
        X_leaf = sp.hstack(csr_blocks, format="csr").astype(np.float32)
        l_cid = np.concatenate(leaf_cids)
        l_st = np.concatenate(leaf_starts)
        l_wd = np.concatenate(leaf_widths)
        l_gc = np.concatenate(leaf_gcs)
    else:
        X_leaf = sp.csr_matrix((n_cells, 0), dtype=np.float32)
        l_cid = np.zeros(0, dtype=np.int32)
        l_st = np.zeros(0, dtype=np.int64)
        l_wd = np.zeros(0, dtype=np.int32)
        l_gc = np.zeros(0, dtype=np.float32)

    return ChromatinDataset(
        X_leaf=X_leaf,
        barcodes=bc_arr,
        chroms=chrom_list,
        chrom_lengths={c: int(chrom_sizes[c]) for c in chrom_list},
        leaf_chrom_idx=l_cid,
        leaf_start_bp=l_st,
        leaf_width_bp=l_wd,
        leaf_gc=l_gc,
        cell_nfrag=cell_nfrag.astype(np.float64),
        cell_collisions=cell_collisions,
        cell_gc_moments=None,
        physics=physics,
        shard_dir=str(shard_dir) if shard_dir is not None else None,
        fasta_path=str(fasta_path) if fasta_path is not None else None,
    )


def _build_chrom_csr_streaming(
    frags: np.ndarray,
    n_cells: int,
    n_bins: int,
    actual_leaf_bp: int,
    min_leaf_count: int,
    bin_totals: np.ndarray,
    block_frags: int = 20_000_000,
) -> Tuple[Optional[sp.csr_matrix], np.ndarray]:
    """Build per-chromosome active-leaf CSR in bounded-RAM blocks (never allocates 37 GB on chr1)."""
    active_bins = np.flatnonzero(bin_totals >= min_leaf_count).astype(np.int64)
    if active_bins.size == 0:
        return None, active_bins
    remap = np.full(n_bins, -1, dtype=np.int32)
    remap[active_bins] = np.arange(active_bins.size, dtype=np.int32)
    n_f = frags.shape[0]
    n_act = int(active_bins.size)

    if n_f <= block_frags:
        mids = frags[:, 0].astype(np.int64) + ((frags[:, 1].astype(np.int64) - frags[:, 0].astype(np.int64)) >> 1)
        b_ids = mids // actual_leaf_bp
        valid = (b_ids >= 0) & (b_ids < n_bins)
        cols = np.full(n_f, -1, dtype=np.int32)
        cols[valid] = remap[b_ids[valid]]
        keep = cols >= 0
        if not np.any(keep):
            return None, np.zeros(0, dtype=np.int64)
        mat = sp.coo_matrix(
            (np.ones(int(keep.sum()), dtype=np.float32), (frags[keep, 2], cols[keep])),
            shape=(n_cells, n_act),
        ).tocsr()
        return mat, active_bins

    acc = sp.csr_matrix((n_cells, n_act), dtype=np.float32)
    for f0 in range(0, n_f, block_frags):
        f1 = min(n_f, f0 + block_frags)
        fb = frags[f0:f1]
        mids = fb[:, 0].astype(np.int64) + ((fb[:, 1].astype(np.int64) - fb[:, 0].astype(np.int64)) >> 1)
        b_ids = mids // actual_leaf_bp
        valid = (b_ids >= 0) & (b_ids < n_bins)
        cols = np.full(f1 - f0, -1, dtype=np.int32)
        cols[valid] = remap[b_ids[valid]]
        keep = cols >= 0
        if np.any(keep):
            acc = acc + sp.coo_matrix(
                (np.ones(int(keep.sum()), dtype=np.float32), (fb[keep, 2], cols[keep])),
                shape=(n_cells, n_act),
            ).tocsr()
    return acc, active_bins


_INGEST_ERRORS = {
    -1: "cannot open the file",
    -2: "cannot write the fragment shards",
    -3: "the file is damaged or truncated",
    -4: "cannot write or read back the fragment shards",
    -5: "unordered input needs a shard directory",
}


def ingest_fragments(
    frag_path: str | Path,
    barcodes: Sequence[str],
    chrom_sizes: Dict[str, int],
    fasta_path: Optional[str | Path] = None,
    shard_dir: Optional[str | Path] = None,
    store_dir: Optional[str | Path] = None,
    leaf_bp: Optional[int] = None,
    min_leaf_count: int = 2,
    _bam: Optional[Tuple[Optional[str], int]] = None,
) -> ChromatinDataset:
    """Stream raw fragments.tsv.gz into INTAGLIO's peak-free ChromatinDataset (C++20/OpenMP with Python fallback).

    Set `store_dir` to serialize X_leaf directly into a compact uint8+int32 memory-mapped CompactChromatinStore.
    """
    max_clen = max((int(v) for v in chrom_sizes.values()), default=0)
    if max_clen >= (1 << 31):
        # Guard against silent 32-bit coordinate wrap in int32 binary shards (>2.147 Gb chroms use 64-bit Python path)
        warnings.warn(
            f"Chromosome length {max_clen:,} bp >= 2^31; routing through 64-bit coordinate ingestion path.",
            RuntimeWarning,
            stacklevel=2,
        )
        ds = _ingest_fragments_python_fallback(
            frag_path=frag_path, barcodes=barcodes, chrom_sizes=chrom_sizes,
            fasta_path=fasta_path, shard_dir=None, leaf_bp=leaf_bp, min_leaf_count=min_leaf_count,
        )
        if store_dir is not None:
            ds.to_compact_store(store_dir=store_dir, build_csc=True)
        return ds

    lib = get_native_lib()
    if lib is None:
        ds = _ingest_fragments_python_fallback(
            frag_path=frag_path, barcodes=barcodes, chrom_sizes=chrom_sizes,
            fasta_path=fasta_path, shard_dir=shard_dir, leaf_bp=leaf_bp, min_leaf_count=min_leaf_count,
        )
        if store_dir is not None:
            ds.to_compact_store(store_dir=store_dir, build_csc=True)
        return ds

    bc_arr = np.asarray(barcodes, dtype=str)
    n_cells = len(bc_arr)
    chroms = list(chrom_sizes.keys())
    n_chroms = len(chroms)
    chrom_lens = np.array([chrom_sizes[c] for c in chroms], dtype=np.int64)

    temp_shard_owned = shard_dir is None
    if temp_shard_owned:
        shard_dir = tempfile.mkdtemp(prefix="intaglio_shards_")
    else:
        os.makedirs(shard_dir, exist_ok=True)
    shard_dir_str = str(shard_dir)

    bc_flat = ("\0".join(bc_arr.tolist()) + "\0").encode("utf-8")
    chr_flat = ("\0".join(chroms) + "\0").encode("utf-8")

    provisional_leaf = int(leaf_bp or 256)
    chrom_offsets = np.zeros(n_chroms, dtype=np.int64)
    for c_i in range(1, n_chroms):
        chrom_offsets[c_i] = chrom_offsets[c_i - 1] + (chrom_lens[c_i - 1] + provisional_leaf - 1) // provisional_leaf

    len_hist = np.zeros(1024, dtype=np.int64)
    cell_nfrag = np.zeros(n_cells, dtype=np.int64)
    cell_collisions = np.zeros(n_cells, dtype=np.int64)

    i64p = ctypes.POINTER(ctypes.c_int64)
    sizes_p = chrom_lens.ctypes.data_as(i64p)
    outputs = (
        len_hist.ctypes.data_as(i64p),
        cell_nfrag.ctypes.data_as(i64p),
        cell_collisions.ctypes.data_as(i64p),
        os.fsencode(shard_dir_str),
    )
    if _bam is None:
        n_kept = lib.intaglio_stream_fragments_to_bins(
            os.fsencode(frag_path), bc_flat, n_cells, chr_flat, sizes_p,
            chrom_offsets.ctypes.data_as(i64p), n_chroms, provisional_leaf, *outputs,
        )
    else:
        n_kept = lib.intaglio_stream_bam_to_bins(
            os.fsencode(frag_path), (_bam[0] or "").encode("utf-8"), int(_bam[1]),
            bc_flat, n_cells, chr_flat, sizes_p, n_chroms, *outputs,
        )
    if n_kept < 0:
        if temp_shard_owned:
            shutil.rmtree(shard_dir_str, ignore_errors=True)
        raise RuntimeError(f"Reading {frag_path} failed: {_INGEST_ERRORS.get(int(n_kept), n_kept)}.")

    physics = infer_fragment_physics(len_hist)
    actual_leaf_bp = int(leaf_bp if leaf_bp is not None else physics.leaf_bp)
    physics.leaf_bp = actual_leaf_bp

    fa = None
    if fasta_path is not None:
        import pyfaidx
        fa = pyfaidx.Fasta(str(fasta_path))

    cell_gc_sums = np.zeros((n_cells, 4), dtype=np.float64) if fa is not None else None
    leaf_chrom_list, leaf_start_list, leaf_gc_list, csr_blocks = [], [], [], []

    for cid, cname in enumerate(chroms):
        frags = read_chrom_shard(shard_dir_str, cid, n_chroms, memmap=True)
        try:
            n_f = frags.shape[0]
            if n_f == 0:
                continue
            clen = int(chrom_lens[cid])
            n_bins = int((clen + actual_leaf_bp - 1) // actual_leaf_bp)
            bin_totals = np.zeros(n_bins, dtype=np.int64)

            seq_bytes = None
            seq_ptr = ctypes.POINTER(ctypes.c_uint8)()
            if fa is not None and cname in fa:
                seq_bytes = read_chrom_sequence(fa, cname, clen)
                seq_arr = np.frombuffer(seq_bytes, dtype=np.uint8)
                seq_ptr = seq_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

            gc_ptr = (
                cell_gc_sums.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                if cell_gc_sums is not None
                else ctypes.POINTER(ctypes.c_double)()
            )
            # Process memmapped shard in bounded chunks (<= 20M frags = 240 MB)
            for f0 in range(0, n_f, 20_000_000):
                f1 = min(n_f, f0 + 20_000_000)
                fb = np.ascontiguousarray(frags[f0:f1], dtype=np.int32)
                lib.intaglio_shard_gc_and_bin_counts(
                    fb.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ctypes.c_int64(fb.shape[0]),
                    seq_ptr,
                    ctypes.c_int64(len(seq_bytes) if seq_bytes is not None else 0),
                    ctypes.c_int32(actual_leaf_bp),
                    ctypes.c_int32(n_bins),
                    ctypes.c_int32(n_cells),
                    bin_totals.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    gc_ptr,
                )

            mat_c, active_bins = _build_chrom_csr_streaming(
                frags, n_cells, n_bins, actual_leaf_bp, min_leaf_count, bin_totals
            )
            if mat_c is None or active_bins.size == 0:
                continue
            csr_blocks.append(mat_c)
            leaf_chrom_list.append(np.full(active_bins.size, cid, dtype=np.int32))
            leaf_start_list.append((active_bins.astype(np.int64) * actual_leaf_bp).astype(np.int64))
            if seq_bytes is not None:
                leaf_gc_list.append(_compute_leaf_gc_from_seq(seq_bytes, active_bins, actual_leaf_bp))
            else:
                leaf_gc_list.append(np.full(active_bins.size, 0.5, dtype=np.float32))
        finally:
            _release_shard_memmap(frags)

    if not csr_blocks:
        if temp_shard_owned:
            shutil.rmtree(shard_dir_str, ignore_errors=True)
        raise RuntimeError("No active genomic leaves found after fragment ingestion.")

    X_leaf: SparseLike = sp.hstack(csr_blocks, format="csr")
    if X_leaf.dtype != np.float32:
        X_leaf = X_leaf.astype(np.float32)
    leaf_chrom_idx = np.concatenate(leaf_chrom_list)
    leaf_start_bp = np.concatenate(leaf_start_list)
    leaf_width_bp = np.full(leaf_chrom_idx.size, actual_leaf_bp, dtype=np.int32)
    leaf_gc = np.concatenate(leaf_gc_list)

    ds = ChromatinDataset(
        X_leaf=X_leaf,
        barcodes=bc_arr,
        chroms=chroms,
        chrom_lengths=dict(chrom_sizes),
        leaf_chrom_idx=leaf_chrom_idx,
        leaf_start_bp=leaf_start_bp,
        leaf_width_bp=leaf_width_bp,
        leaf_gc=leaf_gc,
        cell_nfrag=cell_nfrag.astype(np.float64),
        cell_collisions=cell_collisions,
        cell_gc_moments=None,
        physics=physics,
        shard_dir=shard_dir_str,
        fasta_path=str(fasta_path) if fasta_path is not None else None,
        _temp_shard_owned=temp_shard_owned,
    )
    if store_dir is not None:
        ds.to_compact_store(store_dir=store_dir, build_csc=True)
    return ds


def ingest_samples(
    samples: Sequence[Tuple[str, str | Path, Sequence[str]]],
    chrom_sizes: Dict[str, int],
    fasta_path: Optional[str | Path] = None,
    shard_dir: Optional[str | Path] = None,
    store_dir: Optional[str | Path] = None,
    leaf_bp: Optional[int] = None,
    min_leaf_count: int = 2,
    max_workers: int = 4,
) -> ChromatinDataset:
    """Ingest multiple samples [(sample_id, frag_path, barcodes), ...] in parallel with barcode prefixing.

    Handles colliding 10x barcodes across samples seamlessly, aligns leaves onto one unified genome
    coordinate space, merges per-chrom binary shards, and populates `dataset.sample_labels`.
    """
    if not samples:
        raise ValueError("samples must be a non-empty sequence of (sample_id, frag_path, barcodes).")
    if len(samples) == 1:
        sid, fpath, bcs = samples[0]
        ds = ingest_fragments(
            fpath, bcs, chrom_sizes, fasta_path=fasta_path, shard_dir=shard_dir,
            store_dir=store_dir, leaf_bp=leaf_bp, min_leaf_count=min_leaf_count,
        )
        ds.barcodes = np.array([f"{sid}#{b}" for b in ds.barcodes], dtype=str)
        ds.sample_labels = np.array([str(sid)] * ds.barcodes.size, dtype=str)
        return ds

    temp_shard_owned = shard_dir is None
    base_shard = Path(tempfile.mkdtemp(prefix="intaglio_multi_shards_")) if temp_shard_owned else Path(shard_dir)
    base_shard.mkdir(parents=True, exist_ok=True)
    fixed_lb = int(leaf_bp or 256)

    def _one(idx_item):
        i, (sid, fpath, bcs) = idx_item
        s_sub = base_shard / f"_s{i}"
        ds_i = ingest_fragments(
            fpath, bcs, chrom_sizes, fasta_path=fasta_path, shard_dir=s_sub,
            leaf_bp=fixed_lb, min_leaf_count=1,
        )
        return i, str(sid), ds_i, s_sub

    n_w = min(max_workers, len(samples))
    per_sample = [None] * len(samples)
    with _single_thread_blas(), ThreadPoolExecutor(max_workers=n_w) as ex:
        for i, sid, ds_i, s_sub in ex.map(_one, enumerate(samples)):
            per_sample[i] = (sid, ds_i, s_sub)

    chroms = list(chrom_sizes.keys())
    n_chroms = len(chroms)

    # Merge barcodes, sample_labels, cell stats, len_hist, and align leaf columns onto union active keys
    all_bcs, all_samps, all_nfrag, all_coll = [], [], [], []
    len_hist = np.zeros(1024, dtype=np.int64)
    gc_mom_list = []
    has_gc_mom = all(item[1].cell_gc_moments is not None for item in per_sample)

    # Union leaf keys = (cid << 40) | (start_bp // fixed_lb)
    key_sets = []
    for sid, ds_i, _ in per_sample:
        all_bcs.append(np.array([f"{sid}#{b}" for b in ds_i.barcodes], dtype=str))
        all_samps.append(np.array([str(sid)] * ds_i.barcodes.size, dtype=str))
        all_nfrag.append(ds_i.cell_nfrag)
        all_coll.append(ds_i.cell_collisions)
        len_hist += ds_i.physics.len_hist.astype(np.int64)
        if has_gc_mom:
            gc_mom_list.append(ds_i.cell_gc_moments)
        k_i = (ds_i.leaf_chrom_idx.astype(np.int64) << 40) | (ds_i.leaf_start_bp.astype(np.int64) // fixed_lb)
        key_sets.append(k_i)

    union_keys = np.unique(np.concatenate(key_sets))
    n_union = int(union_keys.size)
    union_gc = np.full(n_union, 0.5, dtype=np.float32)

    aligned_blocks = []
    for (sid, ds_i, _), k_i in zip(per_sample, key_sets):
        pos = np.searchsorted(union_keys, k_i)
        union_gc[pos] = ds_i.leaf_gc
        Xi = ds_i.X_leaf.tocsr() if not sp.isspmatrix_csr(ds_i.X_leaf) else ds_i.X_leaf
        new_idx = pos[Xi.indices].astype(np.int32)
        aligned_blocks.append(sp.csr_matrix((Xi.data, new_idx, Xi.indptr), shape=(Xi.shape[0], n_union)))

    X_all = sp.vstack(aligned_blocks, format="csr")
    col_tot = np.asarray(X_all.sum(axis=0)).ravel()
    keep = col_tot >= min_leaf_count
    if not np.any(keep):
        keep = col_tot > 0
    X_all = X_all[:, keep].tocsr()
    kept_keys = union_keys[keep]
    leaf_cids = (kept_keys >> 40).astype(np.int32)
    leaf_starts = ((kept_keys & ((1 << 40) - 1)) * fixed_lb).astype(np.int64)
    leaf_widths = np.full(kept_keys.size, fixed_lb, dtype=np.int32)
    leaf_gc = union_gc[keep]

    # Merge binary shards with offset cell IDs so footprinting/Tn5 works seamlessly across all samples!
    cell_off = 0
    offsets = []
    for _, ds_i, _ in per_sample:
        offsets.append(cell_off)
        cell_off += ds_i.barcodes.size

    n_direct = n_chroms if n_chroms <= 256 else 255
    for cid in range(n_direct):
        out_f = base_shard / f"chr_{cid}.bin"
        with open(out_f, "wb") as fout:
            for (_, _, s_sub), off_c in zip(per_sample, offsets):
                sf = s_sub / f"chr_{cid}.bin"
                if sf.exists() and sf.stat().st_size > 0:
                    arr = np.fromfile(sf, dtype=np.int32).reshape(-1, 3).copy()
                    arr[:, 2] += off_c
                    arr.tofile(fout)
    if n_chroms > 256:
        with open(base_shard / "chr_pooled.bin", "wb") as fout:
            for (_, _, s_sub), off_c in zip(per_sample, offsets):
                sf = s_sub / "chr_pooled.bin"
                if sf.exists() and sf.stat().st_size > 0:
                    arr = np.fromfile(sf, dtype=np.int32).reshape(-1, 4).copy()
                    arr[:, 2] += off_c
                    arr.tofile(fout)
    for _, _, s_sub in per_sample:
        shutil.rmtree(s_sub, ignore_errors=True)

    physics = infer_fragment_physics(len_hist)
    physics.leaf_bp = fixed_lb
    ds_out = ChromatinDataset(
        X_leaf=X_all,
        barcodes=np.concatenate(all_bcs),
        chroms=chroms,
        chrom_lengths=dict(chrom_sizes),
        leaf_chrom_idx=leaf_cids,
        leaf_start_bp=leaf_starts,
        leaf_width_bp=leaf_widths,
        leaf_gc=leaf_gc,
        cell_nfrag=np.concatenate(all_nfrag).astype(np.float64),
        cell_collisions=np.concatenate(all_coll).astype(np.int64),
        cell_gc_moments=np.vstack(gc_mom_list) if has_gc_mom else None,
        physics=physics,
        shard_dir=str(base_shard),
        fasta_path=str(fasta_path) if fasta_path is not None else None,
        sample_labels=np.concatenate(all_samps),
        _temp_shard_owned=temp_shard_owned,
    )
    if store_dir is not None:
        ds_out.to_compact_store(store_dir=store_dir, build_csc=True)
    return ds_out



def _estimate_noise_variance_function(
    X_csr: sp.csr_matrix,
    bio_var_j: Optional[np.ndarray] = None,
    precomputed: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[float, float]:
    """Estimate the empirical count noise variance function V(mu) = (a0 + a1 * mu) * mu in O(nnz).

    Computes Bessel-corrected per-feature residual variance var_j = (N/(N-1)) * sum_i (X_ij - mu_ij)^2
    and effective rate mu_tilde_j = sum_i mu_ij^2 / sum_i mu_ij across active features (nnz_j >= 2).
    Stratifies features into quantile bins of mu_tilde_j, computes the exact unbiased count-weighted
    pooled Fano ratio sum(var_j) / sum(c_j) and weighted rate in each bin (avoiding small-n median
    downward bias on skewed chi-squared ratios), and fits phi(mu) = a0 + a1 * mu (a0 >= 1, a1 >= 0)
    via robust Theil-Sen median pairwise slope.

    Scale-equivariant for overdispersed/paired matrices (a0 > 1; floored at a0 >= 1 for unit/sub-Poisson
    inputs), with zero even-parity branch, zero rank cap, and exact CSR / CompactChromatinStore parity.
    """
    n_cells, n_feat = X_csr.shape
    if n_cells < 4 or n_feat < 4 or X_csr.nnz < 20:
        return 1.0, 0.0
    if precomputed is not None:
        ni, u4 = precomputed
        cj = np.ascontiguousarray(u4[:, 0], dtype=np.float64)
        nnz_j = u4[:, 1].astype(np.int64)
        s_x2 = np.ascontiguousarray(u4[:, 2], dtype=np.float64)
        s_nx = np.ascontiguousarray(u4[:, 3], dtype=np.float64)
        S = float(cj.sum())
        if S <= 0.0:
            return 1.0, 0.0
        pi = cj / S
        s_xmu = pi * s_nx
    else:
        ni = np.asarray(X_csr.sum(axis=1)).ravel().astype(np.float64)
        cj = np.asarray(X_csr.sum(axis=0)).ravel().astype(np.float64)
        S = float(cj.sum())
        if S <= 0.0:
            return 1.0, 0.0
        pi = cj / S
    if precomputed is not None:
        pass
    elif isinstance(X_csr, CompactChromatinStore):
        s_x2 = np.zeros(n_feat, dtype=np.float64)
        s_nx = np.zeros(n_feat, dtype=np.float64)
        nnz_j = np.zeros(n_feat, dtype=np.int64)
        for r0, r1, Xc in X_csr.iter_row_chunks(32768, dtype=np.float32):
            if Xc.nnz == 0:
                continue
            X2c = Xc.copy()
            X2c.data = X2c.data.astype(np.float64) ** 2
            s_x2 += np.asarray(X2c.sum(axis=0)).ravel()
            s_nx += np.asarray(ni[r0:r1] @ Xc).ravel()
            idx_nz = Xc.indices[Xc.data != 0] if float(Xc.data.min()) <= 0.0 else Xc.indices
            nnz_j += np.bincount(idx_nz, minlength=n_feat)
        s_xmu = pi * s_nx
    else:
        s_x2 = np.zeros(n_feat, dtype=np.float64)
        nnz_j = np.zeros(n_feat, dtype=np.int64)
        d_arr = X_csr.data
        i_arr = X_csr.indices
        step_nnz = 1 << 23
        for p0 in range(0, d_arr.size, step_nnz):
            p1 = min(d_arr.size, p0 + step_nnz)
            ds = d_arr[p0:p1]
            is_ = i_arr[p0:p1]
            nz_s = ds != 0
            if not bool(np.all(nz_s)):
                ds = ds[nz_s]
                is_ = is_[nz_s]
            if ds.size > 0:
                df64 = ds.astype(np.float64)
                s_x2 += np.bincount(is_, weights=df64 * df64, minlength=n_feat)
                nnz_j += np.bincount(is_, minlength=n_feat)
        s_xmu = pi * np.asarray(ni @ X_csr).ravel()
    if int(nnz_j.sum()) < 20:
        return 1.0, 0.0
    sum_n2 = float(np.sum(ni * ni))
    bessel = float(n_cells) / max(float(n_cells - 1), 1.0)
    var_j = np.maximum(s_x2 - 2.0 * s_xmu + (pi * pi) * sum_n2, 0.0) * bessel
    if bio_var_j is not None:
        var_j = np.maximum(var_j - np.asarray(bio_var_j, dtype=np.float64) * bessel, 0.0)
    mu_t = pi * (sum_n2 / S)

    ok = (nnz_j >= 2) & (cj > 0.0)
    if int(ok.sum()) < 5:
        return 1.0, 0.0
    x = mu_t[ok]
    vj = var_j[ok]
    c_ok = cj[ok]

    n_bins = min(16, max(1, int(x.size // 40)))
    if n_bins == 1:
        return max(1.0, float(vj.sum() / max(float(c_ok.sum()), 1e-30))), 0.0
    edges = np.unique(np.quantile(x, np.linspace(0.0, 1.0, n_bins + 1)))
    if edges.size < 3:
        return max(1.0, float(vj.sum() / max(float(c_ok.sum()), 1e-30))), 0.0

    def _wmed(vals: np.ndarray, weights: np.ndarray) -> float:
        o = np.argsort(vals, kind="stable")
        v = vals[o]
        w = np.maximum(weights[o], 0.0)
        tot_w = float(w.sum())
        if tot_w <= 0.0:
            return float(np.median(v))
        cw = np.cumsum(w)
        return float(v[min(int(np.searchsorted(cw, 0.5 * tot_w)), v.size - 1)])

    bx_l, by_l, bw_l = [], [], []
    for b in range(edges.size - 1):
        m = (x >= edges[b]) & (x <= edges[b + 1] if b == edges.size - 2 else x < edges[b + 1])
        if int(m.sum()) >= 5:
            c_m = float(np.sum(c_ok[m]))
            if c_m > 0.0:
                bx_l.append(float(np.sum(c_ok[m] * x[m]) / c_m))
                by_l.append(float(np.sum(vj[m]) / c_m))
                bw_l.append(c_m)
    if len(bx_l) == 0:
        return max(1.0, float(vj.sum() / max(float(c_ok.sum()), 1e-30))), 0.0
    bx = np.asarray(bx_l, dtype=np.float64)
    by = np.asarray(by_l, dtype=np.float64)
    bw = np.asarray(bw_l, dtype=np.float64)
    if bx.size < 2 or float(bx.max() - bx.min()) < 1e-9:
        return max(1.0, _wmed(by, bw)), 0.0

    # Lever-arm weighted Theil-Sen median pairwise slope: weight pair (i,j) by |dx_ij| * sqrt(bw_i * bw_j)
    # so clustered tiny-dx bins never amplify noise over full-span rate differences (exact on NB2 & constant-Fano!).
    dx = bx[None, :] - bx[:, None]
    dy = by[None, :] - by[:, None]
    iu, ju = np.triu_indices(bx.size, k=1)
    d_pair = dx[iu, ju]
    valid_p = d_pair > 1e-9
    if np.any(valid_p):
        slopes = dy[iu, ju][valid_p] / d_pair[valid_p]
        pw = d_pair[valid_p] * np.sqrt(bw[iu][valid_p] * bw[ju][valid_p])
        a1 = max(0.0, _wmed(slopes, pw))
    else:
        a1 = 0.0
    a0 = _wmed(by - a1 * bx, bw)
    if a0 < 1.0:
        a0 = 1.0
        a1 = max(0.0, _wmed((by - 1.0) / np.maximum(bx, 1e-12), bx * bw))
    return float(a0), float(a1)


def _coerce_to_csr(X: Any, *, copy: bool = True, chunk_rows: int = 4096) -> sp.csr_matrix:
    """Convert in-memory sparse/dense matrices or backed AnnData/HDF5 datasets to CSR.

    Backed sparse inputs (e.g. AnnData ``CSRDataset``/``CSCDataset``) are materialized into an
    in-memory CSR matrix via ``.to_memory()`` rather than streamed out-of-core. Backed dense
    datasets are read in row chunks directly into CSR and stacked to avoid full dense allocation.
    """
    if hasattr(X, "to_memory") and callable(X.to_memory):
        X = X.to_memory()
    if sp.issparse(X):
        if sp.isspmatrix_csr(X):
            return X.copy() if copy else X
        return sp.csr_matrix(X, copy=copy)
    if not isinstance(X, np.ndarray) and hasattr(X, "__getitem__") and hasattr(X, "shape") and hasattr(X, "dtype"):
        if len(X.shape) == 2:
            n_rows, n_cols = int(X.shape[0]), int(X.shape[1])
            if n_rows == 0:
                return sp.csr_matrix((0, n_cols), dtype=X.dtype)
            step = max(int(chunk_rows), 1)
            blocks = [
                sp.csr_matrix(np.asarray(X[start:min(start + step, n_rows)]))
                for start in range(0, n_rows, step)
            ]
            return blocks[0] if len(blocks) == 1 else sp.vstack(blocks, format="csr")
        X = X[:]
    return sp.csr_matrix(X)


def _try_fast_admit_csr(X: Any) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Fast 1-pass C++20 validation + count-moment admission for canonical float32/int32 CSRs.

    Returns ``(ni, u4, rp64, ji32)`` without mutating ``X`` or copying ``X.data``; returns
    ``None`` for any non-canonical, non-CSR, non-int32/float32, empty, out-of-range (>2^24),
    or invalid input so the standard full-validation path handles it identically.
    """
    if not sp.isspmatrix_csr(X) or X.dtype not in (np.dtype("int32"), np.dtype("float32")):
        return None
    r, j, x = X.indptr, X.indices, X.data
    n, p = X.shape
    if (
        min(n, p) <= 0
        or (n + p > np.iinfo(np.int32).max)
        or r.dtype not in (np.int32, np.int64)
        or j.dtype not in (np.int32, np.int64)
        or any(not (arr.flags.c_contiguous and arr.flags.aligned) for arr in (r, j, x))
        or r.size != n + 1
        or int(r[0]) != 0
        or int(r[-1]) != j.size
        or j.size != x.size
        or bool(np.any(r[1:] < r[:-1]))
    ):
        return None
    lib = get_native_lib()
    if lib is None or not hasattr(lib, "intaglio_aj2_admit_moments") or not hasattr(lib, "intaglio_aj2_admit_assign"):
        return None
    if j.dtype == np.int64:
        if j.size > 0 and (int(j.min()) < 0 or int(j.max()) >= p):
            return None
        j32 = np.ascontiguousarray(j, dtype=np.int32)
    else:
        j32 = j
    r64 = r if r.dtype == np.int64 else np.ascontiguousarray(r, dtype=np.int64)
    u4 = np.empty((p, 4), dtype=np.float64)
    ni = np.empty(n, dtype=np.float64)
    rc = int(lib.intaglio_aj2_admit_moments(
        1 if X.dtype.kind == "f" else 0,
        n, p,
        int(r64.ctypes.data), int(j32.ctypes.data), int(x.ctypes.data),
        int(u4.ctypes.data), int(ni.ctypes.data),
    ))
    if rc != 0:
        return None
    return ni, u4, r64, j32


def from_tile_matrix(
    X: Any,
    chroms_per_feature: Sequence[str],
    starts_per_feature: Sequence[int],
    widths_per_feature: Sequence[int],
    barcodes: Optional[Sequence[str]] = None,
    feature_gc: Optional[np.ndarray] = None,
    sample_labels: Optional[Sequence[str]] = None,
    min_leaf_count: int = 2,
    store_dir: Optional[str | Path] = None,
) -> ChromatinDataset:
    """Wrap any sparse, dense, or backed AnnData/HDF5 cell x tile/region matrix into a ChromatinDataset.

    Backed sparse inputs are materialized into an in-memory CSR matrix via ``.to_memory()``
    rather than streamed out-of-core; backed dense datasets are read in row chunks into CSR.
    """
    fast = _try_fast_admit_csr(X)
    if fast is not None:
        ni_in, u4_in, rp_in64, ji_in32 = fast
        n_cells, n_feat = X.shape
        bc_arr = np.array([f"cell_{i}" for i in range(n_cells)], dtype=str) if barcodes is None else np.asarray(barcodes, dtype=str)
        chr_arr = np.asarray(chroms_per_feature, dtype=str)
        st_arr = np.asarray(starts_per_feature, dtype=np.int64)
        wd_arr = np.asarray(widths_per_feature, dtype=np.int32)
        gc_arr = np.full(n_feat, 0.5, dtype=np.float32) if feature_gc is None else np.asarray(feature_gc, dtype=np.float32)

        count_fano, count_disp_slope = _estimate_noise_variance_function(X, precomputed=(ni_in, u4_in))
        inv_fano = 1.0 / count_fano

        col_tot = u4_in[:, 0]
        keep = col_tot >= min_leaf_count
        if not np.any(keep):
            keep = col_tot > 0

        chr_arr = chr_arr[keep]
        st_arr = st_arr[keep]
        wd_arr = wd_arr[keep]
        gc_arr = gc_arr[keep]

        uniq_chroms = sorted(set(chr_arr.tolist()), key=lambda s: tuple((0, int(p)) if p.isdigit() else (1, p) for p in re.split(r"(\d+)", s)))
        chr_to_id = {c: i for i, c in enumerate(uniq_chroms)}
        cid_arr = np.array([chr_to_id[c] for c in chr_arr], dtype=np.int32)

        order = np.lexsort((wd_arr, st_arr, cid_arr))
        source_col_idx = np.flatnonzero(keep)[order].astype(np.int32)
        lib_ftm = get_native_lib()
        col_remap = np.full(n_feat, -1, dtype=np.int32)
        col_remap[source_col_idx] = np.arange(source_col_idx.size, dtype=np.int32)
        rp_out = np.empty(n_cells + 1, dtype=np.int64)
        lib_ftm.intaglio_aj2_submatrix_count(
            n_cells, 0,
            int(rp_in64.ctypes.data), int(ji_in32.ctypes.data),
            int(col_remap.ctypes.data), int(rp_out.ctypes.data),
        )
        nnz_out = int(rp_out[n_cells])
        ri_out = np.empty(nnz_out, dtype=np.int32)
        rx_out = np.empty(nnz_out, dtype=np.float32)
        ni_kept = np.empty(n_cells, dtype=np.float64)
        rc_asg = int(lib_ftm.intaglio_aj2_admit_assign(
            1 if X.dtype.kind == "f" else 0,
            n_cells, int(source_col_idx.size),
            int(rp_in64.ctypes.data), int(ji_in32.ctypes.data), int(X.data.ctypes.data),
            int(col_remap.ctypes.data), int(rp_out.ctypes.data),
            int(ri_out.ctypes.data), int(rx_out.ctypes.data), int(ni_kept.ctypes.data),
        ))
        if rc_asg == 0:
            if nnz_out <= np.iinfo(np.int32).max:
                X_csr = sp.csr_matrix((rx_out, ri_out, rp_out.astype(np.int32)), shape=(n_cells, source_col_idx.size), copy=False)
            else:
                X_csr = sp.csr_matrix((n_cells, source_col_idx.size), dtype=np.float32)
                X_csr.data = rx_out
                X_csr.indices = ri_out
                X_csr.indptr = rp_out
            X_csr.has_canonical_format = True
            cid_arr = cid_arr[order]
            st_arr = st_arr[order].astype(np.int64)
            wd_arr = wd_arr[order].astype(np.int32)
            gc_arr = gc_arr[order].astype(np.float32)
            chrom_lengths = {}
            for i, c in enumerate(uniq_chroms):
                m = cid_arr == i
                chrom_lengths[c] = int((st_arr[m] + wd_arr[m].astype(np.int64)).max()) if np.any(m) else 0
            cell_nfrag = ni_kept * inv_fano
            med_w = int(np.median(wd_arr)) if wd_arr.size > 0 else 256
            physics = FragmentPhysics(
                nfr_mode_bp=float(min(med_w // 2, 60)),
                nfr_upper_bp=min(med_w, 128),
                nuc_repeat_bp=180,
                leaf_bp=med_w,
                has_nucleosome_periodicity=False,
                len_hist=np.zeros(1024, dtype=np.float64),
            )
            ds = ChromatinDataset(
                X_leaf=X_csr,
                barcodes=bc_arr,
                chroms=uniq_chroms,
                chrom_lengths=chrom_lengths,
                leaf_chrom_idx=cid_arr,
                leaf_start_bp=st_arr,
                leaf_width_bp=wd_arr,
                leaf_gc=gc_arr,
                cell_nfrag=cell_nfrag,
                cell_collisions=np.zeros(n_cells, dtype=np.int64),
                cell_gc_moments=None,
                physics=physics,
                shard_dir=None,
                fasta_path=None,
                sample_labels=np.asarray(sample_labels, dtype=str) if sample_labels is not None else None,
                count_fano_scale=float(count_fano),
                count_disp_slope=float(count_disp_slope),
                source_col_idx=source_col_idx,
                source_n_cols=int(n_feat),
            )
            if store_dir is not None:
                ds.to_compact_store(store_dir=store_dir, build_csc=True)
            return ds

    X_csr = _coerce_to_csr(X, copy=True)
    if X_csr.dtype.kind not in "buif":
        raise ValueError(
            "INTAGLIO requires raw non-negative count (fragment, insertion, or binary 0/1) matrices; "
            f"received non-real dtype {X_csr.dtype}."
        )
    if X_csr.dtype != np.float32:
        X_csr = X_csr.astype(np.float32)
    if not X_csr.has_canonical_format:
        X_csr.sum_duplicates()
        X_csr.sort_indices()
    if X_csr.nnz > 0:
        d_raw = X_csr.data
        has_zero = False
        step_chk = 1 << 22
        for p0 in range(0, d_raw.size, step_chk):
            sl = d_raw[p0 : p0 + step_chk]
            if (not np.all(np.isfinite(sl))) or bool(np.any(sl < 0.0)):
                raise ValueError(
                    "INTAGLIO requires raw non-negative count (fragment, insertion, or binary 0/1) matrices; "
                    "received negative or non-finite values. Pass raw counts instead."
                )
            sl64 = sl.astype(np.float64, copy=False)
            if bool(np.any(np.abs(sl64 - np.rint(sl64)) > 1e-4)):
                raise ValueError(
                    "INTAGLIO requires raw non-negative count (fragment, insertion, or binary 0/1) matrices; "
                    "received non-integer continuous float values (such as log1p-normalized or TF-IDF entries). "
                    "Pass raw integer counts instead."
                )
            if float(sl.min()) == 0.0:
                has_zero = True
        if has_zero:
            X_csr.eliminate_zeros()
    n_cells, n_feat = X_csr.shape
    bc_arr = np.array([f"cell_{i}" for i in range(n_cells)], dtype=str) if barcodes is None else np.asarray(barcodes, dtype=str)

    chr_arr = np.asarray(chroms_per_feature, dtype=str)
    st_arr = np.asarray(starts_per_feature, dtype=np.int64)
    wd_arr = np.asarray(widths_per_feature, dtype=np.int32)
    gc_arr = np.full(n_feat, 0.5, dtype=np.float32) if feature_gc is None else np.asarray(feature_gc, dtype=np.float32)

    count_fano, count_disp_slope = _estimate_noise_variance_function(X_csr)
    inv_fano = 1.0 / count_fano

    col_tot = np.asarray(X_csr.sum(axis=0)).ravel()
    keep = col_tot >= min_leaf_count
    if not np.any(keep):
        keep = col_tot > 0

    chr_arr = chr_arr[keep]
    st_arr = st_arr[keep]
    wd_arr = wd_arr[keep]
    gc_arr = gc_arr[keep]

    uniq_chroms = sorted(set(chr_arr.tolist()), key=lambda s: tuple((0, int(p)) if p.isdigit() else (1, p) for p in re.split(r"(\d+)", s)))
    chr_to_id = {c: i for i, c in enumerate(uniq_chroms)}
    cid_arr = np.array([chr_to_id[c] for c in chr_arr], dtype=np.int32)

    order = np.lexsort((wd_arr, st_arr, cid_arr))
    source_col_idx = np.flatnonzero(keep)[order].astype(np.int32)
    need_filter = not bool(np.all(keep))
    need_reorder = bool(order.size > 1 and not bool(np.all(order[:-1] <= order[1:])))
    if need_filter or need_reorder:
        lib_ftm = get_native_lib()
        if (
            lib_ftm is not None
            and hasattr(lib_ftm, "intaglio_aj2_submatrix_fill")
            and (n_cells + n_feat <= np.iinfo(np.int32).max)
        ):
            rp_in64 = np.ascontiguousarray(X_csr.indptr, dtype=np.int64)
            if X_csr.indices.dtype != np.int32:
                X_csr.indices = X_csr.indices.astype(np.int32, copy=False)
            col_remap = np.full(n_feat, -1, dtype=np.int32)
            col_remap[source_col_idx] = np.arange(source_col_idx.size, dtype=np.int32)
            rp_out = np.empty(n_cells + 1, dtype=np.int64)
            lib_ftm.intaglio_aj2_submatrix_count(
                n_cells, 0,
                int(rp_in64.ctypes.data), int(X_csr.indices.ctypes.data),
                int(col_remap.ctypes.data), int(rp_out.ctypes.data),
            )
            nnz_out = int(rp_out[n_cells])
            ri_out = np.empty(nnz_out, dtype=np.int32)
            rx_out = np.empty(nnz_out, dtype=np.float32)
            lib_ftm.intaglio_aj2_submatrix_fill(
                n_cells, 0,
                int(rp_in64.ctypes.data), int(X_csr.indices.ctypes.data), int(X_csr.data.ctypes.data),
                int(col_remap.ctypes.data), 1 if need_reorder else 0,
                int(rp_out.ctypes.data), int(ri_out.ctypes.data), int(rx_out.ctypes.data),
            )
            del X_csr, rp_in64
            if nnz_out <= np.iinfo(np.int32).max:
                X_csr = sp.csr_matrix((rx_out, ri_out, rp_out.astype(np.int32)), shape=(n_cells, source_col_idx.size), copy=False)
            else:
                X_csr = sp.csr_matrix((n_cells, source_col_idx.size), dtype=np.float32)
                X_csr.data = rx_out
                X_csr.indices = ri_out
                X_csr.indptr = rp_out
            X_csr.has_canonical_format = True
            del col_remap, rp_out, ri_out, rx_out
        else:
            if need_filter:
                X_csr = X_csr[:, keep].tocsr()
            if need_reorder:
                X_csr = X_csr[:, order].tocsr()
    cid_arr = cid_arr[order]
    st_arr = st_arr[order].astype(np.int64)
    wd_arr = wd_arr[order].astype(np.int32)
    gc_arr = gc_arr[order].astype(np.float32)

    chrom_lengths = {}
    for i, c in enumerate(uniq_chroms):
        m = cid_arr == i
        chrom_lengths[c] = int((st_arr[m] + wd_arr[m].astype(np.int64)).max()) if np.any(m) else 0

    cell_nfrag = np.asarray(X_csr.sum(axis=1)).ravel().astype(np.float64) * inv_fano
    cell_gc_moments = None

    med_w = int(np.median(wd_arr)) if wd_arr.size > 0 else 256
    physics = FragmentPhysics(
        nfr_mode_bp=float(min(med_w // 2, 60)),
        nfr_upper_bp=min(med_w, 128),
        nuc_repeat_bp=180,
        leaf_bp=med_w,
        has_nucleosome_periodicity=False,
        len_hist=np.zeros(1024, dtype=np.float64),
    )

    ds = ChromatinDataset(
        X_leaf=X_csr,
        barcodes=bc_arr,
        chroms=uniq_chroms,
        chrom_lengths=chrom_lengths,
        leaf_chrom_idx=cid_arr,
        leaf_start_bp=st_arr,
        leaf_width_bp=wd_arr,
        leaf_gc=gc_arr,
        cell_nfrag=cell_nfrag,
        cell_collisions=np.zeros(n_cells, dtype=np.int64),
        cell_gc_moments=cell_gc_moments,
        physics=physics,
        shard_dir=None,
        fasta_path=None,
        sample_labels=np.asarray(sample_labels, dtype=str) if sample_labels is not None else None,
        count_fano_scale=float(count_fano),
        count_disp_slope=float(count_disp_slope),
        source_col_idx=source_col_idx,
        source_n_cols=int(n_feat),
    )
    if store_dir is not None:
        ds.to_compact_store(store_dir=store_dir, build_csc=True)
    return ds


_REGION_RE = re.compile(r"^([^:]+):(\d+)-(\d+)$")
_DASH_REGION_RE = re.compile(r"^(.+)-(\d+)-(\d+)$")


def from_anndata(
    adata_or_path,
    batch_key: Optional[str] = None,
    gc_key: Optional[str] = None,
    min_leaf_count: int = 2,
    store_dir: Optional[str | Path] = None,
) -> ChromatinDataset:
    """Import a SnapATAC2 / Muon / Scanpy AnnData (or .h5ad path) directly into a ChromatinDataset."""
    if isinstance(adata_or_path, (str, Path)):
        import anndata as ad
        adata = ad.read_h5ad(str(adata_or_path))
    else:
        adata = adata_or_path

    var = adata.var
    if {"chrom", "start", "end"}.issubset(var.columns):
        chroms = var["chrom"].astype(str).tolist()
        starts = var["start"].to_numpy(dtype=np.int64)
        ends = var["end"].to_numpy(dtype=np.int64)
    else:
        chroms, starts_l, ends_l = [], [], []
        for vn in adata.var_names.astype(str):
            m = _REGION_RE.match(vn) or _DASH_REGION_RE.match(vn)
            if not m:
                raise ValueError(f"Cannot parse genomic coordinates from var_name {vn!r}; supply var['chrom','start','end'].")
            chroms.append(m.group(1))
            starts_l.append(int(m.group(2)))
            ends_l.append(int(m.group(3)))
        starts = np.array(starts_l, dtype=np.int64)
        ends = np.array(ends_l, dtype=np.int64)

    widths = np.maximum(ends - starts, 1).astype(np.int32)
    gc = var[gc_key].to_numpy(dtype=np.float32) if (gc_key is not None and gc_key in var.columns) else None
    samps = adata.obs[batch_key].astype(str).to_numpy() if (batch_key is not None and batch_key in adata.obs.columns) else None
    return from_tile_matrix(
        X=adata.X,
        chroms_per_feature=chroms,
        starts_per_feature=starts,
        widths_per_feature=widths,
        barcodes=adata.obs_names.astype(str).tolist(),
        feature_gc=gc,
        sample_labels=samps,
        min_leaf_count=min_leaf_count,
        store_dir=store_dir,
    )


def read_chrom_sequence(fa, chrom: str, length: int) -> bytes:
    """ASCII bases ``[0, length)`` of a chromosome from an open ``pyfaidx.Fasta``.

    Reads uncompressed FASTAs directly from the ``.fai`` line layout (~4x faster than pyfaidx slicing),
    honoring ``sequence_always_upper`` and falling back safely to pyfaidx on bgzipped, irregular-wrap,
    or mismatched ``.fai`` inputs.
    """
    n_req = int(length)
    if n_req <= 0:
        return b""
    if getattr(fa.faidx, "_bgzf", False):
        return str(fa[chrom][:n_req]).encode("ascii")
    try:
        rec = fa.faidx.index[chrom]
        n = min(n_req, int(rec.rlen))
        if n <= 0:
            return b""
        bases, width = int(rec.lenc), int(rec.lenb)
        if bases <= 0 or width < bases:
            return str(fa[chrom][:n_req]).encode("ascii")
        full, rest = divmod(n, bases)
        if rest == 0:
            need_bytes = (full - 1) * width + bases
            raw = np.fromfile(fa.faidx.filename, dtype=np.uint8, count=need_bytes, offset=int(rec.offset))
            if raw.size != need_bytes:
                return str(fa[chrom][:n_req]).encode("ascii")
            out = np.empty(n, dtype=np.uint8)
            if full > 1:
                out[: (full - 1) * bases].reshape(full - 1, bases)[...] = (
                    raw[: (full - 1) * width].reshape(full - 1, width)[:, :bases]
                )
            out[(full - 1) * bases :] = raw[(full - 1) * width :]
        else:
            need_bytes = full * width + rest
            raw = np.fromfile(fa.faidx.filename, dtype=np.uint8, count=need_bytes, offset=int(rec.offset))
            if raw.size != need_bytes:
                return str(fa[chrom][:n_req]).encode("ascii")
            out = np.empty(n, dtype=np.uint8)
            if full > 0:
                out[: full * bases].reshape(full, bases)[...] = raw[: full * width].reshape(full, width)[:, :bases]
            out[full * bases :] = raw[full * width :]
        if np.any((out == 10) | (out == 13)):
            return str(fa[chrom][:n_req]).encode("ascii")
        if getattr(fa.faidx, "sequence_always_upper", False):
            low = (out >= 97) & (out <= 122)
            if np.any(low):
                out[low] -= 32
        return out.tobytes()
    except (OSError, KeyError, ValueError):
        return str(fa[chrom][:n_req]).encode("ascii")


def _is_bam(path: str | Path) -> bool:
    try:
        with gzip.open(path, "rb") as fh:
            return fh.read(4) == b"BAM\x01"
    except (OSError, EOFError):
        return False


def _bam_barcodes(lib, bam_path: str | Path, tag: str, min_mapq: int, chrom_sizes: Dict[str, int]) -> List[str]:
    """Sorted barcodes carried by the BAM's usable fragments."""
    sizes = np.array(list(chrom_sizes.values()), dtype=np.int64)
    with tempfile.TemporaryDirectory(prefix="intaglio_bam_") as td:
        out = os.path.join(td, "barcodes.txt")
        n = lib.intaglio_bam_barcodes(
            os.fsencode(bam_path), tag.encode("utf-8"), int(min_mapq),
            ("\0".join(chrom_sizes) + "\0").encode("utf-8"),
            sizes.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), len(chrom_sizes), os.fsencode(out),
        )
        if n < 0:
            raise RuntimeError(f"Reading {bam_path} failed: {_INGEST_ERRORS.get(int(n), n)}.")
        return Path(out).read_text(encoding="utf-8").splitlines()


def from_bam(
    bam_path: str | Path,
    chrom_sizes: Dict[str, int],
    barcode_tag: Optional[str] = "CB",
    barcodes: Optional[Sequence[str]] = None,
    fasta_path: Optional[str | Path] = None,
    shard_dir: Optional[str | Path] = None,
    store_dir: Optional[str | Path] = None,
    min_mapq: int = 30,
    min_leaf_count: int = 2,
) -> ChromatinDataset:
    """Convert a paired-end ATAC-seq BAM (single-cell via CB tag, or bulk with barcode_tag=None) to ChromatinDataset."""
    if barcode_tag is not None and len(barcode_tag) != 2:
        raise ValueError(f"SAM/BAM barcode_tag must be a 2-character tag or None, got {barcode_tag!r}.")
    cs = dict(chrom_sizes)
    lib = get_native_lib()
    if lib is not None and max(cs.values(), default=0) < (1 << 31) and _is_bam(bam_path):
        if barcodes is None:
            barcodes = ["BULK"] if barcode_tag is None else _bam_barcodes(lib, bam_path, barcode_tag, min_mapq, cs)
        return ingest_fragments(
            bam_path, list(barcodes), cs, fasta_path=fasta_path, shard_dir=shard_dir, store_dir=store_dir,
            min_leaf_count=min_leaf_count, _bam=(barcode_tag, min_mapq),
        )
    try:
        import pysam
    except ImportError as exc:
        raise ImportError("from_bam() requires `pysam` (pip install pysam).") from exc

    tmp_dir = Path(tempfile.mkdtemp(prefix="intaglio_bam_"))
    frag_tmp = tmp_dir / "bam_fragments.tsv.gz"
    bc_set = set(str(b) for b in barcodes) if barcodes is not None else None
    seen_bcs: set[str] = set()
    try:
        with pysam.AlignmentFile(str(bam_path), "rb") as bam, gzip.open(frag_tmp, "wt", compresslevel=1) as out:
            for r in bam.fetch(until_eof=True):
                if not r.is_paired or r.is_unmapped or r.mate_is_unmapped or not r.is_proper_pair or not r.is_read1 or r.next_reference_id != r.reference_id:
                    continue
                if r.is_secondary or r.is_supplementary or r.is_duplicate or r.mapping_quality < min_mapq:
                    continue
                cname = r.reference_name
                if cname not in chrom_sizes:
                    continue
                tlen = r.template_length
                if tlen == 0:
                    continue
                s = r.reference_start if tlen > 0 else r.next_reference_start
                e = s + abs(tlen)
                if s < 0 or e <= s or e > chrom_sizes[cname]:
                    continue
                if barcode_tag is None:
                    bc = "BULK"
                else:
                    if not r.has_tag(barcode_tag):
                        continue
                    bc = str(r.get_tag(barcode_tag))
                if bc_set is not None and bc not in bc_set:
                    continue
                seen_bcs.add(bc)
                out.write(f"{cname}\t{s}\t{e}\t{bc}\t1\n")
        final_bcs = list(barcodes) if barcodes is not None else sorted(seen_bcs)
        return ingest_fragments(
            frag_tmp, final_bcs, chrom_sizes, fasta_path=fasta_path,
            shard_dir=shard_dir, store_dir=store_dir, min_leaf_count=min_leaf_count,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def compute_gene_activity(
    dataset: ChromatinDataset,
    tss_df: pd.DataFrame,
    upstream_bp: int = 2000,
    downstream_bp: int = 500,
    include_gene_body: bool = True,
    decay_bp: float = 5000.0,
    embedding: Optional[Any] = None,
    genes: Optional[Sequence[str]] = None,
) -> Tuple[Union[sp.csr_matrix, GeneActivityMatrix], List[str]]:
    """Compute peak-free gene activity: raw sparse sums, or, given a fitted embedding, pooled single-cell scores.

    Without ``embedding`` this is one sparse multiply X_leaf @ M_gene. With it, those sums are pooled over each cell's
    neighbourhood in the embedding and returned as a ``GeneActivityMatrix`` that computes genes on request. ``genes``
    restricts the result to the named genes, in the order given.

    Aggregates chromatin counts uniformly across the full gene body [gene_start, gene_end]
    plus promoter window [tss - upstream_bp, tss + downstream_bp] (with no exponential decay
    inside the gene body, eliminating sub-1e-6 exponential-decay tails on long genes), weighted by
    unsupervised tile specificity ``log2(1 + sqrt(n_cells / max(df_j, 1))) >= 1.0`` computed
    strictly from ``dataset.X_leaf``. ``decay_bp`` is retained for API compatibility.
    """
    if decay_bp != 5000.0:
        warnings.warn(
            "compute_gene_activity(decay_bp=...) is deprecated and ignored since v0.13.0 "
            "(gene-body exponential decay was removed in favor of uniform body + promoter specificity weighting).",
            DeprecationWarning,
            stacklevel=2,
        )
    n_cells, n_leaves = dataset.X_leaf.shape
    if embedding is not None and embedding.embedding.shape[0] != n_cells:
        raise ValueError(f"embedding has {embedding.embedding.shape[0]} cells, the dataset {n_cells}.")
    if genes is not None:
        want: Dict[str, int] = {}
        for i, g in enumerate(genes):
            want.setdefault(str(g), i)
        place = tss_df["gene_name"].astype(str).map(want)
        missing = sorted(set(want) - set(tss_df["gene_name"].astype(str)))
        if missing:
            raise ValueError(f"{len(missing)} requested genes are not in tss_df: {missing[:5]}")
        tss_df = tss_df.iloc[np.argsort(place.to_numpy(dtype=np.float64), kind="stable")[: int(place.notna().sum())]]
    chr_to_cid = {c: i for i, c in enumerate(dataset.chroms)}
    chr_l = {}
    for cid in range(len(dataset.chroms)):
        lidx = np.flatnonzero(dataset.leaf_chrom_idx == cid)
        if lidx.size > 0:
            st_c = dataset.leaf_start_bp[lidx].astype(np.int64)
            ord_c = np.argsort(st_c, kind="stable")
            lidx = lidx[ord_c]
            st_c = st_c[ord_c]
            en_c = st_c + dataset.leaf_width_bp[lidx].astype(np.int64)
            chr_l[cid] = (lidx, st_c, en_c, np.maximum.accumulate(en_c))

    # Unsupervised tile document frequency (100% from X_leaf, exact parity for disk-backed stores)
    if isinstance(dataset.X_leaf, CompactChromatinStore):
        df_tile = np.zeros(n_leaves, dtype=np.float64)
        for _, _, Xc in dataset.X_leaf.iter_row_chunks(32768, dtype=np.float32):
            df_tile += np.asarray((Xc > 0).sum(axis=0)).ravel().astype(np.float64)
    else:
        df_tile = np.asarray((dataset.X_leaf > 0).sum(axis=0)).ravel().astype(np.float64)
    w_tile = np.log2(1.0 + np.sqrt(max(float(n_cells), 1.0) / np.maximum(df_tile, 1.0))).astype(np.float32)

    has_body = include_gene_body and {"gene_start", "gene_end"}.issubset(tss_df.columns)
    has_strand = "strand" in tss_df.columns
    rows_m, cols_m, vals_m = [], [], []
    gene_names: List[str] = []

    for row in tss_df.itertuples(index=False):
        ch = str(row.chrom)
        if ch not in chr_to_cid or chr_to_cid[ch] not in chr_l:
            continue
        cid = chr_to_cid[ch]
        lidx, st_c, en_c, pmax_e = chr_l[cid]
        tpos = int(row.tss)
        strand = str(getattr(row, "strand", "+")) if has_strand else "+"
        if has_body:
            gs = int(row.gene_start)
            ge = int(row.gene_end)
            w_lo = min(gs, tpos - upstream_bp) if strand == "+" else min(gs, tpos - downstream_bp)
            w_hi = max(ge, tpos + downstream_bp) if strand == "+" else max(ge, tpos + upstream_bp)
        else:
            w_lo = tpos - (upstream_bp if strand == "+" else downstream_bp)
            w_hi = tpos + (downstream_bp if strand == "+" else upstream_bp)

        i0 = int(np.searchsorted(pmax_e, w_lo, side="right"))
        i1 = int(np.searchsorted(st_c, w_hi, side="left"))
        if i1 <= i0:
            continue
        sel = i0 + np.flatnonzero(en_c[i0:i1] > w_lo)
        if sel.size == 0:
            continue
        gid = len(gene_names)
        gene_names.append(str(row.gene_name))
        li = lidx[sel]
        rows_m.append(li.astype(np.int32))
        cols_m.append(np.full(sel.size, gid, dtype=np.int32))
        vals_m.append(w_tile[li])

    if not gene_names:
        G = sp.csr_matrix((n_cells, 0), dtype=np.float32)
        return (G if embedding is None else _pool_gene_activity(G, dataset, embedding)), []

    M_gene = sp.csc_matrix(
        (np.concatenate(vals_m), (np.concatenate(rows_m), np.concatenate(cols_m))),
        shape=(n_leaves, len(gene_names)),
        dtype=np.float32,
    )
    if isinstance(dataset.X_leaf, CompactChromatinStore):
        blocks = [(Xc @ M_gene).tocsr() for _, _, Xc in dataset.X_leaf.iter_row_chunks(32768, dtype=np.float32)]
        G = sp.vstack(blocks, format="csr").astype(np.float32)
    else:
        G = (dataset.X_leaf @ M_gene).tocsr().astype(np.float32)
    return (G if embedding is None else _pool_gene_activity(G, dataset, embedding)), gene_names


def _pool_gene_activity(G: sp.csr_matrix, dataset: ChromatinDataset, embedding: Any) -> GeneActivityMatrix:
    depth = np.asarray(dataset.X_leaf.sum(axis=1)).ravel()
    return GeneActivityMatrix(G, depth, fitted_neighbors(embedding, seen=depth > 0.0))


def from_fragments_fast(
    fragments_path: str | Path,
    barcodes: Sequence[str],
    chrom_sizes: str | Path | Dict[str, int],
    min_leaf_count: int = 2,
    leaf_bp: Optional[int] = None,
    block_target_bytes: int = 1 << 23,
) -> ChromatinDataset:
    """Fast parallel BGZF direct count-only fragment reader for the embedding path.

    Decompresses BGZF blocks in parallel via OpenMP + standard zlib with int64 CSR indptr
    (safe above 2^31-1 nonzeros). Streams compressed BGZF blocks through a bounded 8 MiB
    sliding pread window instead of buffering the full compressed file in RAM; decoded
    retained fragment triplets (~12 bytes each) remain in RAM during binning.
    Deliberately skips fragment shards, GC moments, diploid allelic collision counts
    (``cell_collisions`` and ``doublet_collision_z`` are set to 0), and motif features; use
    ``ingest_fragments()`` / ``from_fragments()`` for doublet scoring, elements, or footprinting.
    """
    import ctypes
    from ._native import get_native_lib
    from .io import load_chrom_sizes

    cs = load_chrom_sizes(chrom_sizes) if isinstance(chrom_sizes, (str, Path)) else {str(k): int(v) for k, v in chrom_sizes.items()}
    lib = get_native_lib()
    if lib is None or not hasattr(lib, "intaglio_bgzf_read_events"):
        return ingest_fragments(
            fragments_path,
            barcodes=barcodes,
            chrom_sizes=cs,
            min_leaf_count=min_leaf_count,
            leaf_bp=leaf_bp,
        )
    chroms = list(cs.keys())
    bc_list = [str(b) for b in barcodes]
    if not bc_list or not chroms:
        raise ValueError("barcodes and chrom_sizes must be non-empty.")
    if any((not x) or ("\0" in x) for x in bc_list) or any((not x) or ("\0" in x) for x in chroms):
        raise ValueError("empty or NUL-containing barcode or chromosome name.")

    # Detect valid plain (non-BGZF) gzip files and fall back cleanly to ingest_fragments();
    # non-gzip files and malformed/truncated BGZF files still raise ValueError.
    with open(fragments_path, "rb") as _fh_hdr:
        _hdr = _fh_hdr.read(18)
    _is_gzip = len(_hdr) >= 10 and _hdr[0] == 0x1F and _hdr[1] == 0x8B and _hdr[2] == 0x08
    _is_bgzf_hdr = False
    if _is_gzip and (_hdr[3] & 0x04) != 0 and len(_hdr) >= 16:
        _xlen = _hdr[10] | (_hdr[11] << 8)
        with open(fragments_path, "rb") as _fh_ex:
            _ex_buf = _fh_ex.read(12 + _xlen)
        _t = 12
        while _t + 4 <= len(_ex_buf):
            _slen = _ex_buf[_t + 2] | (_ex_buf[_t + 3] << 8)
            if _ex_buf[_t] == ord("B") and _ex_buf[_t + 1] == ord("C") and _slen == 2:
                _is_bgzf_hdr = True
                break
            _t += 4 + _slen
    if _is_gzip and not _is_bgzf_hdr:
        try:
            # Verify plain-gzip CRC/EOF integrity before fallback so truncated SRA downloads fail loudly
            with gzip.open(fragments_path, "rb") as _gz_chk:
                while _gz_chk.read(1 << 20):
                    pass
            return ingest_fragments(
                fragments_path,
                barcodes=bc_list,
                chrom_sizes=cs,
                min_leaf_count=min_leaf_count,
                leaf_bp=leaf_bp,
            )
        except Exception as exc:
            raise ValueError(f"failed to read plain-gzip fragments file: {exc}") from exc

    bcs_flat = ("\0".join(bc_list) + "\0").encode("utf-8")
    chroms_flat = ("\0".join(chroms) + "\0").encode("utf-8")
    lens = np.ascontiguousarray([cs[c] for c in chroms], dtype=np.int64)
    hist = np.zeros(1024, dtype=np.int64)
    meta3 = np.zeros(3, dtype=np.int64)
    err = ctypes.create_string_buffer(512)

    handle = lib.intaglio_bgzf_read_events(
        os.fsencode(str(fragments_path)),
        ctypes.c_int32(len(bc_list)),
        ctypes.c_int32(len(chroms)),
        bcs_flat,
        chroms_flat,
        lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ctypes.c_size_t(int(block_target_bytes)),
        hist.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        meta3.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        err,
    )
    if not handle:
        msg = err.value.decode("utf-8", errors="replace")
        if "unavailable" in msg:
            raise RuntimeError(msg)
        raise ValueError(msg)
    try:
        physics = infer_fragment_physics(hist)
        use_leaf_bp = int(leaf_bp) if leaf_bp is not None else int(physics.leaf_bp)
        meta2 = np.zeros(2, dtype=np.int64)
        rc = lib.intaglio_bgzf_bin_events(
            handle,
            ctypes.c_int32(use_leaf_bp),
            ctypes.c_int32(int(min_leaf_count)),
            meta2.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            err,
        )
        if rc != 0:
            raise ValueError(err.value.decode("utf-8", errors="replace"))
        nnz, n_leaves = int(meta2[0]), int(meta2[1])
        n_cells = len(bc_list)
        rp = np.empty(n_cells + 1, dtype=np.int64)
        ri = np.empty(nnz, dtype=np.int32)
        has_f32_cp = hasattr(lib, "intaglio_bgzf_copy_events_f32")
        rx = np.empty(nnz, dtype=np.float32 if has_f32_cp else np.int32)
        l_chrom = np.empty(n_leaves, dtype=np.int32)
        l_start = np.empty(n_leaves, dtype=np.int64)
        cell_depth = np.empty(n_cells, dtype=np.int64)
        if has_f32_cp:
            lib.intaglio_bgzf_copy_events_f32(
                handle,
                rp.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ri.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                rx.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                l_chrom.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                l_start.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                cell_depth.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            )
        else:
            lib.intaglio_bgzf_copy_events(
                handle,
                rp.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ri.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                rx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                l_chrom.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                l_start.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                cell_depth.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            )
    finally:
        lib.intaglio_bgzf_free_events(handle)

    indptr = rp.astype(np.int32) if nnz <= np.iinfo(np.int32).max else rp
    del rp
    rx_f32 = rx if rx.dtype == np.float32 else rx.astype(np.float32)
    del rx
    X_leaf = sp.csr_matrix((rx_f32, ri, indptr), shape=(n_cells, n_leaves), copy=False)
    X_leaf.has_canonical_format = True
    return ChromatinDataset(
        X_leaf=X_leaf,
        barcodes=np.asarray(bc_list, dtype=object),
        chroms=chroms,
        chrom_lengths=cs,
        leaf_chrom_idx=l_chrom,
        leaf_start_bp=l_start,
        leaf_width_bp=np.full(n_leaves, use_leaf_bp, dtype=np.int32),
        leaf_gc=np.full(n_leaves, 0.5, dtype=np.float32),
        cell_nfrag=cell_depth.astype(np.float64),
        cell_collisions=np.zeros(n_cells, dtype=np.int64),
        cell_gc_moments=None,
        physics=physics,
        shard_dir=None,
        fasta_path=None,
    )
