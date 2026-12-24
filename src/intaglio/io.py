"""I/O utilities: JASPAR/MEME PWM parsing with exact DP genome-GC thresholds and universal chrom.sizes."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass
class MotifPWM:
    motif_id: str
    tf_name: str
    prob: np.ndarray        # (W, 4) probabilities [A, C, G, T]
    log_odds: np.ndarray    # (W, 4) log2(prob / bg)
    ic: np.ndarray          # (W,) per-base information content in bits [0, 2]
    max_score: float        # maximum possible PWM log-odds sum
    threshold: float        # DP-quantized scan threshold (p <= 1e-4 where reachable)


def compute_exact_pwm_threshold(
    log_odds: np.ndarray,
    bg_probs: Tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25),
    pvalue: float = 1e-4,
    granularity: float = 0.01,
) -> float:
    """Compute DP-quantized (0.01-bit conservative ceiling) PWM threshold with P_{H0}(score >= t) <= pvalue (or consensus for ultra-short motifs).

    Under arbitrary genome base composition `bg_probs = (pA, pC, pG, pT)`, eliminates both
    Gaussian-approximation p-value errors on short motifs and AT-vs-GC site-density distortion.
    """
    lo = np.asarray(log_odds, dtype=np.float64)
    bg = np.asarray(bg_probs, dtype=np.float64)
    bg = bg / max(float(bg.sum()), 1e-12)
    W = lo.shape[0]
    if W == 0:
        return 0.0

    # Quantize log-odds onto integer grid of spacing `granularity` bits (exact discrete convolution)
    # Conservative ceiling quantization ensures quantized_score >= true_score, so P(true >= thr) <= pvalue
    # whenever the motif consensus itself has null probability <= pvalue (else falls back to consensus).
    q_mat = np.ceil(lo / granularity).astype(np.int64)
    min_per_pos = q_mat.min(axis=1)
    q_shifted = q_mat - min_per_pos[:, None]
    min_sum = int(min_per_pos.sum())
    max_span = int(q_shifted.max(axis=1).sum())

    dp = np.zeros(max_span + 1, dtype=np.float64)
    dp[0] = 1.0
    cur_max = 0
    for j in range(W):
        qs = q_shifted[j]
        step_max = int(qs.max())
        nxt = np.zeros(cur_max + step_max + 1, dtype=np.float64)
        src = dp[: cur_max + 1]
        for b in range(4):
            pb = float(bg[b])
            if pb > 0.0:
                off = int(qs[b])
                nxt[off : off + cur_max + 1] += pb * src
        dp[: cur_max + step_max + 1] = nxt
        cur_max += step_max

    # Exact upper survival function P(score >= s) from right to left
    sf = np.cumsum(dp[::-1])[::-1]
    # Smallest integer bin k whose tail probability <= pvalue
    ok = np.flatnonzero(sf <= pvalue)
    if ok.size > 0:
        k_thr = int(ok[0])
    else:
        # Ultra-short motif where even max score has p > pvalue: require consensus match
        k_thr = max_span
    thresh = (min_sum + k_thr) * granularity
    max_s = float(lo.max(axis=1).sum())
    return float(min(thresh, max_s - 1e-5))


def recalibrate_motifs_for_gc(
    motifs: Sequence[MotifPWM],
    gc_fraction: float,
    pvalue: float = 1e-4,
) -> List[MotifPWM]:
    """Recompute PWM log-odds and exact DP scan thresholds under empirical genome GC fraction."""
    gc = float(np.clip(gc_fraction, 0.05, 0.95))
    bg = (0.5 * (1.0 - gc), 0.5 * gc, 0.5 * gc, 0.5 * (1.0 - gc))
    bg_arr = np.asarray(bg, dtype=np.float64)[None, :]
    out: List[MotifPWM] = []
    for m in motifs:
        P = np.asarray(m.prob, dtype=np.float64)
        lo = np.log2(np.maximum(P, 1e-9) / bg_arr)
        max_s = float(lo.max(axis=1).sum())
        thr = compute_exact_pwm_threshold(lo, bg_probs=bg, pvalue=pvalue)
        out.append(
            MotifPWM(
                motif_id=m.motif_id,
                tf_name=m.tf_name,
                prob=m.prob,
                log_odds=lo.astype(np.float32),
                ic=m.ic,
                max_score=max_s,
                threshold=thr,
            )
        )
    return out


def parse_meme_motifs(
    meme_path: str | Path,
    tf_filter: Optional[set[str]] = None,
    bg_prob: float | Tuple[float, float, float, float] = 0.25,
    pseudocount: float = 0.01,
    pvalue: float = 1e-4,
) -> List[MotifPWM]:
    """Parse JASPAR / MEME format motifs with exact DP score thresholds."""
    if isinstance(bg_prob, (tuple, list, np.ndarray)):
        bg_tuple = tuple(float(x) for x in bg_prob)
    else:
        bg_tuple = (float(bg_prob),) * 4
    bg_arr = np.asarray(bg_tuple, dtype=np.float64)
    bg_arr /= max(float(bg_arr.sum()), 1e-12)
    bg_tuple = (float(bg_arr[0]), float(bg_arr[1]), float(bg_arr[2]), float(bg_arr[3]))

    motifs: List[MotifPWM] = []
    with open(meme_path, "r") as f:
        lines = f.readlines()

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        if line.startswith("MOTIF "):
            parts = line.split()
            mid = parts[1]
            raw_name = parts[2] if len(parts) > 2 else mid
            tf_name = raw_name.split("(")[0].strip()
            i += 1
            while i < n and not lines[i].strip().startswith("letter-probability matrix:"):
                i += 1
            if i >= n:
                break
            hdr = lines[i].strip()
            m_w = re.search(r"w=\s*(\d+)", hdr)
            w = int(m_w.group(1)) if m_w else 0
            i += 1
            rows = []
            while i < n and len(rows) < w:
                s = lines[i].strip()
                if not s:
                    i += 1
                    continue
                vals = [float(x) for x in s.split()[:4]]
                if len(vals) == 4:
                    rows.append(vals)
                i += 1
            if len(rows) == w and w >= 4:
                if tf_filter is not None and tf_name.upper() not in tf_filter and raw_name.upper() not in tf_filter:
                    continue
                P = np.asarray(rows, dtype=np.float64)
                P = (P + pseudocount) / (P.sum(axis=1, keepdims=True) + 4.0 * pseudocount)
                lo = np.log2(P / bg_arr[None, :])
                ic = np.maximum(0.0, 2.0 + np.sum(P * np.log2(P), axis=1))
                max_s = float(lo.max(axis=1).sum())
                thresh = compute_exact_pwm_threshold(lo, bg_probs=bg_tuple, pvalue=pvalue)
                motifs.append(
                    MotifPWM(
                        motif_id=mid,
                        tf_name=tf_name,
                        prob=P.astype(np.float32),
                        log_odds=lo.astype(np.float32),
                        ic=ic.astype(np.float32),
                        max_score=max_s,
                        threshold=float(thresh),
                    )
                )
        else:
            i += 1
    return motifs


_NON_CANONICAL_RE = re.compile(
    r"(?:^chrM$|^chrMT$|^MT$|^M$|^chrEBV$|^EBV$|^NC_012920|^NC_005089|^NC_024511|^NC_001328|_random$|_alt$|_fix$|^chrUn|^Un_|^GL\d|^KI\d|^JH\d|^KZ\d|^NW_)",
    re.IGNORECASE,
)


def load_chrom_sizes(path: str | Path, canonical_only: bool = True) -> Dict[str, int]:
    """Load chrom.sizes supporting UCSC (chr1), Ensembl (1), NCBI (NC_*), fly (2L), worm (I), and plant (Chr1) names."""
    all_out: Dict[str, int] = {}
    canon_out: Dict[str, int] = {}
    with open(path, "r") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split("\t")
            if len(parts) < 2:
                parts = s.split()
            if len(parts) < 2:
                continue
            c, L = parts[0], int(parts[1])
            all_out[c] = L
            if not _NON_CANONICAL_RE.search(c):
                canon_out[c] = L
    if not canonical_only:
        return all_out
    return canon_out if canon_out else all_out


def _parse_gtf_attr(attr: str, key: str) -> Optional[str]:
    m = re.search(rf'(?:^|;\s*){re.escape(key)}\s+"([^"]+)"', attr)
    if m is not None:
        return m.group(1)
    m2 = re.search(rf'(?:^|;\s*){re.escape(key)}=([^;\s]+)', attr)
    return m2.group(1) if m2 is not None else None


def load_tss_table(path: str | Path) -> pd.DataFrame:
    """Load a GENCODE/Ensembl TSS table from either a TSV file or a GTF / GTF.gz annotation.

    Returns a DataFrame with at least ``chrom, tss, gene_start, gene_end, strand, gene_name``
    using 0-based coordinates (``tss = start - 1`` on ``+`` strand, ``end - 1`` on ``-`` strand).
    """
    import gzip

    if not isinstance(path, (str, Path)):
        df = pd.read_csv(path, sep="\t")
        if "tss" not in df.columns or "chrom" not in df.columns:
            raise ValueError("TSS table must contain 'chrom', 'tss', and 'gene_name' columns.")
        return df
    if isinstance(path, str) and path.startswith("file://"):
        from urllib.parse import urlparse
        from urllib.request import url2pathname
        parsed = urlparse(path)
        p = Path(url2pathname(parsed.path))
    else:
        p = Path(path)
    low = p.name.lower()
    is_gtf = low.endswith((".gtf", ".gtf.gz", ".gff", ".gff.gz", ".gff3", ".gff3.gz"))
    if not is_gtf:
        opener = gzip.open if low.endswith(".gz") else open
        with opener(p, "rt", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                if not ln or ln.startswith("#"):
                    continue
                parts = ln.rstrip("\r\n").split("\t")
                if len(parts) == 9 and parts[6] in ("+", "-", ".") and parts[3].isdigit() and parts[4].isdigit():
                    is_gtf = True
                break
    if not is_gtf:
        return pd.read_csv(p, sep="\t")

    opener = gzip.open if low.endswith(".gz") else open
    gene_rows: List[Tuple[str, int, int, int, str, str, str, str]] = []
    tx_bounds: Dict[str, Tuple[str, int, int, str, str, str]] = {}
    with opener(p, "rt", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if not ln or ln.startswith("#"):
                continue
            parts = ln.rstrip("\r\n").split("\t")
            if len(parts) < 9:
                continue
            ftype = parts[2]
            is_gene_feat = (ftype == "gene" or ftype.endswith("_gene") or ftype == "pseudogene")
            if not is_gene_feat and ftype not in ("transcript", "mRNA"):
                continue
            chrom = parts[0]
            try:
                g_start = max(0, int(parts[3]) - 1)
                g_end = int(parts[4])
            except ValueError:
                continue
            strand = parts[6] if parts[6] in ("+", "-") else "+"
            attr = parts[8]
            gid = _parse_gtf_attr(attr, "gene_id") or _parse_gtf_attr(attr, "ID") or ""
            gname = (
                _parse_gtf_attr(attr, "gene_name")
                or _parse_gtf_attr(attr, "gene")
                or _parse_gtf_attr(attr, "Name")
                or gid
            )
            if not gname:
                continue
            gtype = (
                _parse_gtf_attr(attr, "gene_type")
                or _parse_gtf_attr(attr, "gene_biotype")
                or _parse_gtf_attr(attr, "biotype")
                or ""
            )
            if is_gene_feat:
                tss = g_start if strand == "+" else max(0, g_end - 1)
                gene_rows.append((chrom, tss, g_start, g_end, strand, gname, gid, gtype))
            elif not gene_rows:
                # Key strictly by (gid/gname, chrom, strand) so paralogs across chromosomes/strands never merge
                key = (gid or gname, chrom, strand)
                tx_bounds.setdefault(key, []).append((g_start, g_end, gname, gid, gtype))

    if not gene_rows and tx_bounds:
        for (_k, chrom, strand), spans in tx_bounds.items():
            # Split distant disjoint loci (> 1 Mb gap) on the same chromosome into separate gene entries
            spans.sort(key=lambda x: (x[0], x[1]))
            cur_s, cur_e, cur_gn, cur_gid, cur_gt = spans[0]
            for gs, ge, gn, gi, gt in spans[1:]:
                if gs - cur_e > 1_000_000:
                    tss = cur_s if strand == "+" else max(0, cur_e - 1)
                    gene_rows.append((chrom, tss, cur_s, cur_e, strand, cur_gn, cur_gid, cur_gt))
                    cur_s, cur_e, cur_gn, cur_gid, cur_gt = gs, ge, gn, gi, gt
                else:
                    if ge > cur_e:
                        cur_e = ge
            tss = cur_s if strand == "+" else max(0, cur_e - 1)
            gene_rows.append((chrom, tss, cur_s, cur_e, strand, cur_gn, cur_gid, cur_gt))

    cols = ["chrom", "tss", "gene_start", "gene_end", "strand", "gene_name", "gene_id", "gene_type"]
    return pd.DataFrame(gene_rows, columns=cols)
