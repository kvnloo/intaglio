"""Where is chromatin open?

A window around every 64 bp of the genome counts the fragments that have an end in it. Where a run of windows holds more than
chance explains, the best of them is judged: does it hold more than closed DNA would? What closed DNA holds is learned in the
sample itself, in the quarter of all windows that is farthest from any place that stands out:

surroundings   how many fragments a window would hold if it were like the 10 kb, the 100 kb and the genome around it;
sequence       how many more it holds where the enzyme likes to cut;
scatter        how much more counts vary than chance alone makes them: evidence is worth that much less;
lengths        how long the fragments are. Opening takes nucleosomes away, so open places add shorter ones. A fragment is the
               more evidence, the more typical its length is of the places that stand out than of closed DNA.

An open place reaches as far as cuts lie at least twice as densely as in its surroundings. The density is smoothed at all scales
at once, at each as far as the open places of this sample are uneven at that scale.
"""
from __future__ import annotations

import ctypes
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.optimize import minimize_scalar
from scipy.special import betainc, digamma, gammainc, gammaln

from ._native import get_native_lib
from .tn5_bias import _BASE_LUT, _fit_gamma_poisson_eb_alpha

BIN_BP = 64                      # grid of window centres
NEAR_BINS = 10_000 // BIN_BP     # surroundings a window is compared with, beside ten times as much and the genome
BLOCKS = 2 ** np.arange(8)       # sizes in bins at which the density is smoothed: as long as they fit into the surroundings
NUCLEOSOME_CORE_BP = 147         # DNA wrapped around one nucleosome core particle
OCTAVE = 8                       # classes of fragment length in every doubling
CLASSES = 6 * OCTAVE             # from an eighth of a core to eight cores
K = 7                            # bases around a cut that tell how much the enzyme likes the site
PIECE = 1 << 17                  # bins of sequence that are read at a time
THREADS = 4                      # chromosomes at work at the same time
FINE = 1 << 16                   # sums over the sequence are taken in integers, in parts this small, so that their order does not matter


def window_reach(nfr_upper_bp: float) -> int:
    """Bins to either side of a window's centre; the whole window is about two nucleosome-free lengths wide."""
    return max(3, int(round(2.0 * nfr_upper_bp / BIN_BP))) // 2


def length_class(length_bp: np.ndarray) -> np.ndarray:
    """Class of each fragment length, evenly spaced on the scale of ratios."""
    octaves = np.log2(np.maximum(length_bp, 1) / NUCLEOSOME_CORE_BP)
    return np.clip(np.floor(OCTAVE * octaves) + CLASSES // 2, 0, CLASSES - 1).astype(np.uint8)


_CLASS_OF = length_class(np.arange(8 * NUCLEOSOME_CORE_BP + 1))


def _running_sum(counts: np.ndarray) -> np.ndarray:
    total = np.concatenate([[0], np.cumsum(counts, dtype=np.int64)])
    return total.astype(np.min_scalar_type(int(total[-1])))


def _window_sum(total: np.ndarray, reach: int) -> np.ndarray:
    """Sum over the bins within ``reach`` of each bin, given the running sum."""
    size = total.size - 1
    ahead, inner = min(reach + 1, size), max(size - reach, 0)
    held = np.empty(size, dtype=total.dtype)
    held[:inner], held[inner:] = total[ahead:ahead + inner], total[-1]
    held[ahead:] -= total[1:size - ahead + 1]
    return held


def _bins_of_cuts(start: np.ndarray, end: np.ndarray, size: int) -> Tuple[np.ndarray, np.ndarray]:
    """Bins of the first and of the last base of each fragment: the same ones seen from either strand."""
    first = np.clip(start // BIN_BP, 0, size - 1)
    return first, np.clip((end - 1) // BIN_BP, first, size - 1)


def _touching(first: np.ndarray, last: np.ndarray, cuts: np.ndarray, reach: int) -> np.ndarray:
    """Fragments with a cut in the window around each bin, each counted once.

    ``first`` and ``last`` are the bins of a fragment's two cuts, ``cuts`` is the running sum of all cuts. Both
    cuts lie in the windows centred from ``last - reach`` to ``first + reach``; there one of them is taken off.
    """
    size = cuts.size - 1
    twice = last - first <= 2 * reach
    enter = np.bincount(np.maximum(last[twice] - reach, 0), minlength=size + 1)
    leave = np.bincount(np.minimum(first[twice] + reach + 1, size), minlength=size + 1)
    count = _window_sum(cuts, reach).astype(np.int64) - np.cumsum(enter - leave)[:size]
    return count.astype(np.min_scalar_type(int(count.max())))


@dataclass
class Track:
    """The fragments of one chromosome, seen from a window around every bin."""

    chrom: str
    length_bp: int
    reach: int             # bins to either side of a window's centre
    start: np.ndarray      # first base of each fragment, ascending
    end: np.ndarray        # base after its last one
    longest: int           # bases of the longest fragment
    cuts: np.ndarray       # running sum of cuts over the bins
    count: np.ndarray      # fragments with a cut in the window

    @classmethod
    def of(cls, chrom: str, length_bp: int, fragments: np.ndarray, reach: int) -> "Track":
        if np.any(fragments[1:, 0] < fragments[:-1, 0]):
            fragments = fragments[np.argsort(fragments[:, 0], kind="stable")]
        size = max(1, -(-length_bp // BIN_BP))
        first, last = _bins_of_cuts(fragments[:, 0], fragments[:, 1], size)
        cuts = _running_sum(np.bincount(first, minlength=size) + np.bincount(last, minlength=size))
        longest = int((fragments[:, 1] - fragments[:, 0]).max(initial=0))
        return cls(chrom, length_bp, reach, fragments[:, 0].astype(np.int32), fragments[:, 1].astype(np.int32), longest, cuts, _touching(first, last, cuts, reach))

    def cuts_between(self, low: int, high: int, shift: Tuple[int, int]) -> np.ndarray:
        """Cuts in the bases from ``low`` to ``high``, counted from ``low``; they lie ``shift`` bases after the start and after the end of a fragment."""
        starts, ends = (at[slice(*np.searchsorted(self.start, np.array(edges, dtype=self.start.dtype)))] + by for at, by, edges in (
            (self.start, shift[0], (low - shift[0], high - shift[0])), (self.end, shift[1], (low - shift[1] - self.longest, high - shift[1]))))
        return np.concatenate([starts, ends[(ends >= low) & (ends < high)]]) - low

    def lengths(self, row: np.ndarray, rows: int) -> np.ndarray:
        """For each row of a table: how many fragments of each class of length have a cut in its windows.

        ``row`` tells for every bin which row the window around it belongs to, -1 if to none. A fragment counts once in each window.
        """
        table, lib = np.zeros((rows, CLASSES), dtype=np.int64), get_native_lib()
        if lib is not None and hasattr(lib, "intaglio_count_lengths"):
            lib.intaglio_count_lengths(*pointers(self.start, self.end, row, _CLASS_OF, table), self.start.size, row.size, _CLASS_OF.size - 1, CLASSES, self.reach, BIN_BP)
            return table
        first, last = _bins_of_cuts(self.start, self.end, row.size)
        kind = _CLASS_OF[np.clip(self.end - self.start, 0, _CLASS_OF.size - 1)].astype(np.int64)
        row = np.pad(row, self.reach, constant_values=-1).astype(np.int64)
        for step in range(2 * self.reach + 1):
            for cut, new in ((first, True), (last, last + step > first + 2 * self.reach)):
                at = np.where(new, row[cut + step], -1)
                table += np.bincount((at * CLASSES + kind)[at >= 0], minlength=table.size).reshape(table.shape)
        return table


def _strength(count: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Log likelihood that a window gains at the rate it shows instead of the expected one; 0 if it shows less."""
    ratio = np.maximum(count / expected, 1.0)
    return np.maximum(count * np.log(ratio) - expected * (ratio - 1.0), 0.0)


def _benjamini_hochberg(p: np.ndarray, tests: int) -> np.ndarray:
    order = np.argsort(p, kind="stable")
    q = np.empty(p.size)
    q[order] = np.minimum(1.0, np.minimum.accumulate((p[order] * tests / np.arange(1, p.size + 1))[::-1])[::-1])
    return q


def _middle(value: np.ndarray, weight: np.ndarray) -> float:
    """Weighted median over chromosomes: one that is no chromatin (mitochondria, plastids) cannot move it, however deep it is read."""
    order = np.argsort(value, kind="stable")
    return float(value[order][np.searchsorted(np.cumsum(weight[order]), 0.5 * weight.sum())])


def _chance(count: np.ndarray, expected: np.ndarray, dispersion: float) -> np.ndarray:
    """Chance of a count at least this high, if counts vary ``dispersion`` times as much around their expectation as chance alone makes them."""
    return gammainc(count / dispersion, expected / dispersion)


# ---- how much the enzyme likes a sequence -----------------------------------------------------------------------------

def _kmers(sequence: np.ndarray) -> np.ndarray:
    """Number of the k-mer around each base, 4^k if it holds an unknown base. ``sequence`` has K // 2 bases more on either side."""
    size = sequence.size - K + 1
    kmer, unknown = np.zeros(size, dtype=np.int32), np.zeros(size, dtype=bool)
    for step in range(K):
        base = _BASE_LUT[sequence[step:step + size]]
        unknown |= base < 0
        kmer = 4 * kmer + base
    return np.where(unknown, 4 ** K, kmer)


def _count_kmers(sequence: np.ndarray, weight: np.ndarray, cuts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """For each k-mer: how many of these cuts it got, and the sum of the weights of its bases, in the bins of this piece that have a weight.

    ``cuts`` are bases of the piece, ``weight`` is that of every base in a bin.
    """
    lib, size = get_native_lib(), sequence.size - K + 1
    if lib is not None and hasattr(lib, "intaglio_count_kmers"):
        got, due = np.zeros(4 ** K, dtype=np.int64), np.zeros(4 ** K, dtype=np.int64)
        lib.intaglio_count_kmers(*pointers(sequence, weight, cuts, got, due), cuts.size, size, K, BIN_BP)
        return got, due
    kmer, of_base = _kmers(sequence), np.repeat(weight, BIN_BP)[:size]
    cuts = cuts[of_base[cuts] > 0]
    return np.bincount(kmer[cuts], minlength=4 ** K + 1)[:-1], np.bincount(kmer, of_base, 4 ** K + 1)[:-1].astype(np.int64)


def _sum_kmers(sequence: np.ndarray, value: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """For each bin of this piece: the sum of the values of its k-mers, and how many are known."""
    size = sequence.size - K + 1
    lib, bins = get_native_lib(), -(-size // BIN_BP)
    if lib is not None and hasattr(lib, "intaglio_sum_kmers"):
        total, known = np.zeros(bins, dtype=np.int64), np.zeros(bins, dtype=np.int64)
        lib.intaglio_sum_kmers(*pointers(sequence, value, total, known), size, K, BIN_BP)
        return total, known
    kmer, bin_ = _kmers(sequence), np.arange(size) // BIN_BP
    return np.bincount(bin_, np.append(value, 0)[kmer], bins).astype(np.int64), np.bincount(bin_, kmer < 4 ** K, bins).astype(np.int64)


def in_parallel(work: Callable[[int], object], n: int) -> list:
    """``work(i)`` for each i below n; NumPy lets go of the interpreter in long steps, so threads help."""
    with ThreadPoolExecutor(min(THREADS, os.cpu_count() or 1)) as pool:
        return list(pool.map(work, range(n)))


def pointers(*arrays: np.ndarray) -> list:
    return [a.ctypes.data_as(ctypes.POINTER(np.ctypeslib.as_ctypes_type(a.dtype))) for a in arrays]


def _both_strands(of_kmer: np.ndarray) -> np.ndarray:
    """Sum over each k-mer and the one that pairs with it on the other strand."""
    return of_kmer + np.flip(of_kmer.reshape((4,) * K).transpose()).reshape(-1)


# ---- how closed windows scatter ---------------------------------------------------------------------------------------

def _kinds_of_windows(count: np.ndarray, expected: np.ndarray, liked: np.ndarray) -> Tuple[np.ndarray, ...]:
    """The different windows and how often each occurs; expected numbers are rounded to 16th octaves and likings to 128ths."""
    kinds = np.stack([count.astype(np.int64), np.rint(16.0 * np.log2(expected)).astype(np.int64), np.rint(128.0 * liked).astype(np.int64)])
    low = kinds.min(axis=1)
    shape = tuple((kinds.max(axis=1) - low + 1).tolist())
    packed, times = np.unique(np.ravel_multi_index(tuple(kinds - low[:, None]), shape), return_counts=True)
    count, expected, liked = (k + l for k, l in zip(np.unravel_index(packed, shape), low.tolist()))
    return count.astype(np.float64), np.exp2(expected / 16.0), liked / 128.0, times.astype(np.float64)


def _shape_of_scatter(count: np.ndarray, expected: np.ndarray, times: np.ndarray) -> float:
    """Shape of the gamma distribution that the rates of closed windows follow around the expected ones: the higher, the less they scatter.

    Maximum likelihood from the windows that hold at least as many fragments as expected, given that they do. The others hold
    little for reasons of their own, such as sequence that cannot be mapped, and would not tell how much a closed window may hold.
    """
    least = np.maximum(np.ceil(expected), 1.0)
    upper = count >= least
    if not upper.any():
        return np.inf
    count, expected, times, least = count[upper], expected[upper], times[upper], least[upper]

    def unlikely(log_shape: float) -> float:
        shape = math.exp(log_shape)
        share = expected / (expected + shape)
        each = gammaln(count + shape) - gammaln(shape) + shape * np.log1p(-share) + count * np.log(share)
        return -float(times @ (each - np.log(betainc(least, shape, share))))

    return math.exp(minimize_scalar(unlikely, bounds=(math.log(0.25), math.log(1000.0)), method="bounded").x)


def _exponent_of_liking(count: np.ndarray, expected: np.ndarray, liked: np.ndarray, times: np.ndarray) -> float:
    """Closed windows hold ``expected * exp(exponent * liked)`` fragments, up to a factor they all share. This is the exponent (Poisson regression).

    One more fragment, spread as expected, keeps it finite where hardly any are seen.
    """
    if np.ptp(liked) == 0.0:
        return 0.0
    count = count + expected / (times @ expected)
    x, line, step = np.stack([np.ones(count.size), liked]), np.array([np.log((times @ count) / (times @ expected)), 0.0]), np.inf
    while np.max(np.abs(step)) > 1e-6:                           # Newton
        mean = expected * np.exp(line @ x)
        step = np.linalg.solve((x * (times * mean)) @ x.T, x @ (times * (count - mean)))
        step /= max(1.0, np.max(np.abs(step)))
        line = line + step
    return float(line[1])


class Survey:
    """The open places of one sample.

    ``places`` holds one row for each: ``first`` and ``end`` are its bins, ``best`` is its best window, which stands for it.
    ``strength`` is the log likelihood ratio of open to closed there, ``qvalue`` the false discovery rate among all windows of
    the genome (Benjamini-Hochberg). ``dispersion`` tells how many times as much as by chance alone the counts of closed
    windows vary.

    ``genome`` reads the sequence (``read(chrom, start_bp, end_bp)``, letters, N outside the chromosome) and tells how often the
    sequence of a place occurs within it (``copies(chrom, start_bp, end_bp)``): a tandem repeat of n copies in the reference may
    have n times as many in the sample. ``cut_at`` are the bases from the start and from the end of a fragment to the middle
    of the cut that made it.
    """

    def __init__(self, tracks: List[Track], alpha: float, genome=None, cut_at: Tuple[int, int] = (0, 0)):
        self.bins, self.reach, self.alpha = sum(t.count.size for t in tracks), tracks[0].reach, alpha
        self.tracks = [t for t in tracks if t.cuts[-1]]
        bins = np.array([t.count.size for t in self.tracks], dtype=np.float64)
        self.per_bin = _middle(np.array([0.5 * float(t.cuts[-1]) for t in self.tracks]) / bins, bins)          # fragments per bin
        self.typical = _middle(np.array([float(t.count.sum(dtype=np.int64)) for t in self.tracks]) / bins, bins)      # and per window
        self._learn_unevenness()
        # Per-chromosome EB-shrunk typical rate (supports haploid chrX/chrY and aneuploid contigs while shrinking tiny scaffolds to self.typical!)
        seen_from = self.typical / max(self.per_bin, 1e-12)
        prior_frags = 10.0
        self.chr_typical = np.array([
            self.typical * (float(t.count.sum(dtype=np.int64)) / max(seen_from, 1e-12) + prior_frags)
            / (self.typical * float(t.count.size) / max(seen_from, 1e-12) + prior_frags)
            for t in self.tracks
        ], dtype=np.float64)
        self.chr_level = self.chr_typical.copy()
        self.around = in_parallel(lambda i: self._surroundings(self.tracks[i], float(self.chr_typical[i])), len(self.tracks))
        self.liked, self.exponent, self.scale, self.dispersion, self.shape, self.telling = None, 0.0, 1.0, 1.0, np.inf, None
        places, change = self._find(), np.inf
        while change > 0.01:                                         # what is open and what closed DNA holds are learned in turns
            before, last = self.dispersion, change
            self._learn_closed(places, genome, cut_at)
            places, change = self._find(), abs(self.dispersion / before - 1.0)
            if change >= last:
                break
        self.places = self._draw(places)
        if genome is not None:
            self._allow_for_copies(genome)

    # ---- the surroundings ----

    def _learn_unevenness(self) -> None:
        """How evenly fragments lie: between blocks of 100 kb, and between the blocks of 10 kb within each."""
        def blocks(size: int) -> Tuple[List[np.ndarray], List[np.ndarray]]:
            edges = [np.append(np.arange(0, t.count.size, size), t.count.size) for t in self.tracks]
            return [0.5 * np.diff(t.cuts[e].astype(np.int64)) for t, e in zip(self.tracks, edges)], [np.diff(e) for e in edges]

        def evenness(count: List[np.ndarray], expected: List[np.ndarray]) -> float:
            count, expected = np.concatenate(count), np.concatenate(expected)
            order = np.lexsort((expected, count))
            return _fit_gamma_poisson_eb_alpha(count[order], expected[order])

        far, far_bins = blocks(10 * NEAR_BINS)
        near, near_bins = blocks(NEAR_BINS)
        self.even_far = evenness(far, [self.per_bin * k for k in far_bins])
        rate = [self.per_bin * (n + self.even_far) / (self.per_bin * k + self.even_far) for n, k in zip(far, far_bins)]
        self.even_near = evenness(near, [np.repeat(r, 10)[:k.size] * k for r, k in zip(rate, near_bins)])

    def _surroundings(self, track: Track, base_typical: Optional[float] = None) -> np.ndarray:
        """Fragments each window would hold if it were like the windows around it that share no bin with it; NaN if these hold none within 10 kb.

        The rate within 10 kb is drawn towards the rate within 100 kb, and that one towards the chromosome's EB rate,
        each as far as its own count is uncertain.
        """
        total, place = _running_sum(track.count), np.arange(track.count.size + 1)
        own, own_windows = _window_sum(total, 2 * self.reach), _window_sum(place, 2 * self.reach)
        seen_from = self.typical / self.per_bin                      # windows that see a fragment, on average
        rate = np.full(track.count.size, self.typical if base_typical is None else base_typical)
        for reach, even in ((5 * NEAR_BINS, self.even_far), (NEAR_BINS // 2, self.even_near)):
            around, windows = (_window_sum(total, reach) - own) / seen_from, (_window_sum(place, reach) - own_windows) / seen_from
            rate *= (around + even) / (rate * windows + even)
        return np.where(around > 0, rate, np.nan).astype(np.float32)

    def _expected(self, i: int, bins: np.ndarray) -> np.ndarray:
        """Fragments that closed windows would hold there: as many as their surroundings, or the chromosome's EB baseline if that is more, and more where the enzyme likes the sequence better."""
        expected = np.fmax(self.around[i][bins].astype(np.float64), float(self.chr_typical[i]))
        return expected if self.liked is None else expected * self.scale * np.exp(self.exponent * self.liked[i][bins].astype(np.float64))

    # ---- places ----

    def _find(self) -> pd.DataFrame:
        places = pd.concat(in_parallel(lambda i: self._judge(i, self._runs(i)), len(self.tracks)), ignore_index=True)
        return places.assign(qvalue=_benjamini_hochberg(places["chance"].to_numpy(), self.bins))

    def _runs(self, i: int) -> pd.DataFrame:
        """Runs of windows of one chromosome that chance does not explain."""
        chr_typ = float(self.chr_typical[i])
        count, around = self.tracks[i].count, np.fmax(self.around[i], np.float32(chr_typ))
        centre = np.flatnonzero(count > around)
        n, mu = count[centre].astype(np.float64), around[centre].astype(np.float64)
        disp_i = (1.0 + float(self.chr_level[i]) / self.shape) if self.shape < np.inf else self.dispersion
        return self._best_windows(i, centre[_chance(n, mu, disp_i) <= self.alpha])

    def _best_windows(self, i: int, centre: np.ndarray) -> pd.DataFrame:
        """Places made of these bins, and what their best windows hold. The sequence has no say in their edges, only in which window is best."""
        n, mu = self.tracks[i].count[centre].astype(np.float64), self._expected(i, centre)
        first = np.flatnonzero(np.diff(centre, prepend=-2) > 1)
        last = np.append(first[1:], centre.size)[:first.size] - 1
        run = np.repeat(np.arange(first.size), last - first + 1)
        best = np.lexsort((centre, -_strength(n, mu), run))[first]
        return pd.DataFrame({"track": i, "first": centre[first], "end": centre[last] + 1, "best": centre[best], "count": n[best], "expected": mu[best]})

    # ---- their edges ----

    def _draw(self, places: pd.DataFrame) -> pd.DataFrame:
        """The open places again, each now as far as cuts lie at least twice as densely as in its surroundings."""
        own = [p for _, p in places[places["qvalue"] <= self.alpha].groupby("track")]
        if not own:
            return places[:0]
        evenness = in_parallel(lambda k: self._evenness_of_blocks(own, int(BLOCKS[k])), BLOCKS.size - 1)
        stretch = 2 * ((self.reach + 1) // 2) + 1                    # one nucleosome-free length, half a window

        def drawn(k: int) -> pd.DataFrame:
            i, p = own[k]["track"].iloc[0], own[k]
            inside = uniform_filter1d(np.exp(self._density(i, evenness)), stretch, mode="nearest") >= 2.0
            run = np.cumsum(np.diff(inside, prepend=False) & inside) * inside
            open_ = ~_farther(p["first"].to_numpy(), p["end"].to_numpy(), inside.size, 1)
            touched = np.zeros(run.max() + 1, dtype=bool)
            touched[run[open_]] = True
            touched[0] = False
            return self._judge(i, self._best_windows(i, np.flatnonzero(touched[run])))

        places = pd.concat(in_parallel(drawn, len(own)), ignore_index=True)
        return places.assign(qvalue=_benjamini_hochberg(places["chance"].to_numpy(), self.bins))

    def _evenness_of_blocks(self, own: List[pd.DataFrame], half: int) -> float:
        """How evenly blocks of twice ``half`` bins that touch a place divide their fragments between their halves: shape of a symmetric beta distribution (maximum likelihood)."""
        in_halves, in_blocks = [], []
        for p in own:
            cuts = self.tracks[p["track"].iloc[0]].cuts.astype(np.int64)
            at = np.flatnonzero(~_farther(p["first"].to_numpy() - 2 * half + 1, p["end"].to_numpy(), cuts.size - 1, 1))
            at = at[at + 2 * half < cuts.size]
            left, right = cuts[at + half] - cuts[at], cuts[at + 2 * half] - cuts[at + half]
            in_halves.append(_tally(np.concatenate([left, right])))
            in_blocks.append(_tally(left + right))
        (in_half, halves), (in_block, blocks) = (_tally(*(np.concatenate(v) for v in zip(*tallies))) for tallies in (in_halves, in_blocks))
        if not blocks.any():
            return 1.0                                               # any division is as likely
        in_half, in_block = 0.5 * in_half, 0.5 * in_block             # fragments: half as many as cuts

        def unlikely(log_shape: float) -> float:
            a = math.exp(log_shape)
            return math.fsum(blocks * (gammaln(2.0 * a + in_block) - gammaln(2.0 * a))) - math.fsum(halves * (gammaln(a + in_half) - gammaln(a)))

        return math.exp(minimize_scalar(unlikely, bounds=(-10.0, 15.0), method="bounded").x)

    def _density(self, i: int, evenness: List[float]) -> np.ndarray:
        """How dense cuts lie in each bin of a chromosome against its surroundings (log ratio), smoothed at all scales at once.

        The largest blocks that hold a bin say how dense it is on the whole. Then block after block of half the size says how much
        denser that half is than the other one, and is believed as far as blocks of its size are uneven and as it holds fragments.
        Of all the blocks of one size that hold the bin the mean is taken.
        """
        track, largest = self.tracks[i], int(BLOCKS[-1])
        size, cuts = track.count.size, np.pad(track.cuts.astype(np.int64), largest, mode="edge")
        around = np.fmax(self.around[i].astype(np.float64), float(self.chr_typical[i])) * (self.per_bin / self.typical)
        density = (BLOCKS.size - 1) * math.log(2.0) - np.log1p(largest * around)
        for k, block in enumerate(BLOCKS.tolist()):
            def says(fragments: np.ndarray) -> np.ndarray:
                own = digamma(evenness[k] + fragments) if block < largest else np.log1p(fragments)
                return own - digamma(2.0 * evenness[k - 1] + fragments) if block > 1 else own

            held = cuts[block:] - cuts[:-block]
            each = says(0.5 * np.arange(held.max() + 1))[held] if held.max() < held.size else says(0.5 * held)
            total = np.concatenate([[0.0], np.cumsum(each)])
            density += (total[largest + 1:largest + 1 + size] - total[largest + 1 - block:largest + 1 - block + size]) / block
        return density

    # ---- how much a place says ----

    def _judge(self, i: int, places: pd.DataFrame) -> pd.DataFrame:
        """How strongly the fragments of each best window say that it is open, and the chance that a closed one says as much.

        An open window adds r fragments to the expected ones, with lengths of their own. Each fragment then says
        log(1 + r / expected * t), where t tells how much more typical its length is of open places than of closed DNA; r is
        the one that makes the fragments most likely. The chance is that of as many fragments as would say the same if all
        lengths were alike.
        """
        count, expected = places["count"].to_numpy(dtype=np.float64), places["expected"].to_numpy(dtype=np.float64)
        if self.telling is None or places.empty:
            return places.assign(strength=_strength(count, expected), chance=self._chance_if_closed(i, places, count))
        best = places["best"].to_numpy()
        lengths, says = self._lengths_in(i, best)[:-1], self.telling[_half(best)] / expected[:, None]
        added, step = np.zeros(count.size), np.ones(count.size)
        while np.any(step > 1e-6 * (1.0 + added)):               # Newton, from below
            each = says / (1.0 + added[:, None] * says)
            step = np.maximum(((lengths * each).sum(axis=1) - 1.0) / np.maximum((lengths * each * each).sum(axis=1), 1e-300), 0.0)
            added += step
        strength = np.maximum((lengths * np.log1p(added[:, None] * says)).sum(axis=1) - added, 0.0)
        alike, step = expected + np.sqrt(2.0 * expected * strength) + strength, np.ones(count.size)
        while np.any(step > 1e-6 * alike):                       # Newton, from above
            slope = np.log(alike / expected)
            step = np.where(slope > 1e-6, (alike * slope - (alike - expected) - strength) / np.maximum(slope, 1e-6), 0.0)
            alike -= step
        return places.assign(strength=strength, chance=self._chance_if_closed(i, places, alike))

    def _chance_if_closed(self, i: int, places: pd.DataFrame, count: np.ndarray) -> np.ndarray:
        """Chance that a closed window holds as many: there, given its surroundings, or anywhere in the genome, whichever is likelier.

        Closed windows differ by more than chance. The first chance takes that for noise of the count. The second one takes it
        for what it is, rates that follow a Gamma distribution, and so knows how high the highest of them are.
        """
        expected = places["expected"].to_numpy(dtype=np.float64)
        chr_typ = float(self.chr_typical[i])
        chr_lvl = float(self.chr_level[i]) if self.shape < np.inf else self.typical
        disp_i = (1.0 + chr_lvl / self.shape) if self.shape < np.inf else self.dispersion
        chance = _chance(count, expected, disp_i)
        if self.shape < np.inf:
            level = chr_lvl * expected / np.fmax(self.around[i][places["best"].to_numpy()].astype(np.float64), chr_typ)
            chance = np.maximum(chance, betainc(count, self.shape, level / (level + self.shape)))
        return chance

    def _allow_for_copies(self, genome) -> None:
        """Judge the places again that may be open, with n times as many fragments expected where the sequence is a tandem repeat of n copies."""
        own = [p for _, p in self.places[self.places["qvalue"] <= self.alpha].groupby("track")]

        def judged(k: int) -> pd.DataFrame:
            i, p = own[k]["track"].iloc[0], own[k]
            start, end = p["first"].to_numpy() - 2 * self.reach, p["end"].to_numpy() + 2 * self.reach      # and what is right beside it
            start, end = np.maximum(start, 0) * BIN_BP, np.minimum(end * BIN_BP, self.tracks[i].length_bp)
            return self._judge(i, p.assign(expected=p["expected"] * genome.copies(self.tracks[i].chrom, start, end)))

        for p in in_parallel(judged, len(own)):
            self.places.loc[p.index] = p
        self.places["qvalue"] = _benjamini_hochberg(self.places["chance"].to_numpy(), self.bins)

    # ---- closed DNA ----

    def _learn_closed(self, places: pd.DataFrame, genome, cut_at: Tuple[int, int]) -> None:
        """Learn what closed DNA holds from the quarter of all windows that is farthest from any dense place.

        Windows without a fragment in the 10 kb around them are left out: gaps of the assembly. Lengths and sequence are
        learned where no more fragments lie around than in the genome on average, and level and scatter are those of a middle
        chromosome, so that mitochondria and other DNA that is no chromatin have no part in it, however deep they are read.
        """
        dense = places[places["qvalue"] <= self.alpha]
        own = [dense[dense["track"] == i] for i in range(len(self.tracks))]
        centres = [np.arange(self.reach, t.count.size - self.reach, 2 * self.reach + 1) for t in self.tracks]      # these windows share no bins
        centres = [c[~np.isnan(a[c])] for a, c in zip(self.around, centres)]
        distance = np.concatenate([_distance(p["first"].to_numpy(), p["end"].to_numpy(), c) for p, c in zip(own, centres)])
        if distance.size == 0:
            return
        far = max(1, int(min(np.quantile(distance, 0.75, method="lower"), self.bins)))
        away = [_farther(p["first"].to_numpy(), p["end"].to_numpy(), t.count.size, far) for p, t in zip(own, self.tracks)]
        thin = [a & (around <= self.typical) for a, around in zip(away, self.around)]
        plain = [c[a[c]] for c, a in zip(centres, thin)]
        count, around = (np.concatenate([v[c] for v, c in zip(values, plain)]) for values in ([t.count for t in self.tracks], self.around))
        if not count.any():
            return
        if genome is not None:
            if self.liked is None:
                self.liked = self._learn_liking(thin, genome, cut_at)
            liked = np.concatenate([v[c] for v, c in zip(self.liked, plain)])
            count, around, liked, times = _kinds_of_windows(count, around, liked)
            self.exponent = _exponent_of_liking(count, around, liked, times)
            self.scale = float(times.sum() / (times @ np.exp(self.exponent * liked)))
        closed = [(i, c[a[c]]) for i, (c, a) in enumerate(zip(centres, away)) if a[c].any()]
        count, expected = [self.tracks[i].count[c].astype(np.float64) for i, c in closed], [self._expected(i, c) for i, c in closed]
        windows = np.array([c.size for _, c in closed], dtype=np.float64)
        self.level = _middle(np.array([n.sum() for n in count]) / windows, windows)
        held = _middle(np.array([n.sum() / mu.sum() for n, mu in zip(count, expected)]), windows)
        if self.level == 0.0:
            return
        count, expected, _, times = _kinds_of_windows(np.concatenate(count), np.concatenate(expected) * held, np.zeros(int(windows.sum())))
        self.shape = _shape_of_scatter(count, expected, times)
        self.dispersion = 1.0 + self.level / self.shape
        # Per-chromosome EB-shrunk closed level (scales baseline by chr_typical/typical so haploid chrX keeps its
        # true 0.5x closed level even when peak-free autosomes push far -> self.bins and exclude chrX from away!)
        chr_base_lvl = self.level * (self.chr_typical / max(self.typical, 1e-12))
        self.chr_level = chr_base_lvl.copy()
        prior_w_cl = 10.0
        chr_cnt = np.zeros(len(self.tracks), dtype=np.float64)
        chr_win = np.zeros(len(self.tracks), dtype=np.float64)
        for i_c, c_bins in closed:
            chr_cnt[i_c] += float(self.tracks[i_c].count[c_bins].sum(dtype=np.int64))
            chr_win[i_c] += float(c_bins.size)
        has_cl = chr_win > 0.0
        self.chr_level[has_cl] = (chr_cnt[has_cl] + prior_w_cl * chr_base_lvl[has_cl]) / (chr_win[has_cl] + prior_w_cl)
        self._learn_lengths(own, plain)

    def _learn_lengths(self, dense: List[pd.DataFrame], closed: List[np.ndarray]) -> None:
        """Learn how much more typical each class of length is of open places than of closed DNA.

        Closed DNA shows the lengths of the fragments in closed windows. The dense places that stand up to what was learned
        about it show what open places add to them; none has more say than the middle one, and none in its own half of the genome.
        """
        self.telling = None
        dense = pd.concat([self._judge(i, p.assign(expected=self._expected(i, p["best"].to_numpy()))) for i, p in enumerate(dense)])
        dense = dense[_benjamini_hochberg(dense["chance"].to_numpy(), self.bins) <= self.alpha]
        if dense.empty:
            return
        best = [dense.loc[dense["track"] == i, "best"].to_numpy() for i in range(len(self.tracks))]
        tables = in_parallel(lambda i: self._lengths_in(i, best[i], closed[i]), len(self.tracks))
        seen = 0.5 + np.sum([t[-1] for t in tables], axis=0)
        seen /= seen.sum()
        lengths = np.concatenate([t[:-1] for t in tables])
        count, expected, half = dense["count"].to_numpy(), dense["expected"].to_numpy(), _half(dense["best"].to_numpy())
        telling = []
        for own in (0, 1):
            say = (half != own) / np.maximum(1.0, count / np.median(count))
            added = np.array([math.fsum(say * lengths[:, k]) for k in range(CLASSES)]) - math.fsum(say * expected) * seen
            added = np.maximum(added, 0.0) + 0.5 * CLASSES * seen
            telling.append(added / added.sum() / seen)
        self.telling = np.stack(telling)

    def _learn_liking(self, away: List[np.ndarray], genome, cut_at: Tuple[int, int]) -> List[np.ndarray]:
        """How much better the enzyme likes each window than the 10 kb around it: log ratio of the mean rates at which their k-mers are cut.

        The rates are those of the k-mers in closed windows, against what their surroundings let expect; again only windows
        with at most one fragment more than expected are used. It is 0 where half of the bases or more are unknown.
        """
        def count(i: int) -> Tuple[np.ndarray, np.ndarray]:
            t = self.tracks[i]
            got, due = np.zeros(4 ** K, dtype=np.int64), np.zeros(4 ** K, dtype=np.int64)
            for low, high, sequence in _pieces(t, genome):
                around = self.around[i][low:high]
                used = away[i][low:high] & (t.count[low:high] <= 1.0 + np.floor(around))
                weight = np.where(used, np.rint(FINE * around), 0.0).astype(np.int64)
                cuts = t.cuts_between(low * BIN_BP, high * BIN_BP, cut_at)
                for total, part in zip((got, due), _count_kmers(sequence, weight, cuts.astype(np.int32))):
                    total += part
            return got, due

        got, due = (_both_strands(np.sum(each, axis=0)).astype(np.float64) for each in zip(*in_parallel(count, len(self.tracks))))
        due *= got.sum() / max(due.sum(), 1.0)
        prior = _fit_gamma_poisson_eb_alpha(got, due)
        value = np.maximum(np.rint(FINE * (got + prior) / (due + prior)), 1.0).astype(np.int64)

        def liked(i: int) -> np.ndarray:
            better, beside = np.zeros(self.tracks[i].count.size, dtype=np.float32), NEAR_BINS // 2
            for low, high, sequence in _pieces(self.tracks[i], genome, beside):
                total, known = (_running_sum(v) for v in _sum_kmers(sequence, value))
                ratio, place = np.ones(known.size - 1, dtype=np.float32), BIN_BP * np.arange(known.size)
                for reach, up in ((self.reach, True), (beside, False)):
                    bases, rate = _window_sum(known, reach), _window_sum(total, reach).astype(np.float32)
                    ratio[2 * bases.astype(np.int64) <= _window_sum(place, reach)] = np.nan
                    rate /= np.maximum(bases, 1).astype(np.float32)
                    ratio = ratio * rate if up else ratio / rate
                better[low:high] = np.nan_to_num(np.log(ratio[min(low, beside):][:high - low]), nan=0.0)
            return better

        return in_parallel(liked, len(self.tracks))

    def _lengths_in(self, i: int, best: np.ndarray, closed: np.ndarray = np.zeros(0, dtype=np.int64)) -> np.ndarray:
        """How many fragments of each class of length the window around each of these bins holds, and in the last row those of all closed windows together."""
        row = np.full(self.tracks[i].count.size, -1, dtype=np.int32)
        row[best], row[closed] = np.arange(best.size), best.size
        return self.tracks[i].lengths(row, best.size + 1)


def lies_within(places: pd.DataFrame, chrom: np.ndarray, position_bp: np.ndarray) -> np.ndarray:
    """Whether one of the ``places`` (chrom, start, end), which do not overlap, holds each position."""
    held = np.zeros(position_bp.size, dtype=bool)
    for name, own in places.groupby("chrom"):
        own, here = own.sort_values("start"), np.flatnonzero(chrom == name)
        at = np.searchsorted(own["start"], position_bp[here], side="right") - 1
        held[here] = (at >= 0) & (position_bp[here] < own["end"].to_numpy()[at])
    return held


def _tally(count: np.ndarray, times: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """The different counts, in ascending order, and how often each occurs: as often as ``times`` tells, if given, else once for each time it stands there."""
    if count.size and count.max() < 4 * count.size:                  # a table is faster, but a few huge ones would make it long
        table = np.bincount(count, times)
        value = np.flatnonzero(table)
        return value, table[value].astype(np.int64)
    value, which = np.unique(count, return_inverse=True)
    return value, np.bincount(which, times).astype(np.int64)


def _half(bins: np.ndarray) -> np.ndarray:
    """Which half of the genome a bin is in: blocks of 10 kb belong to one and the other in turn."""
    return bins // NEAR_BINS % 2


def _distance(first: np.ndarray, end: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """Bins from each bin to the nearest place, 0 within one; ``first`` ascends and the places do not overlap."""
    if first.size == 0:
        return np.full(bins.size, np.inf)
    after = np.searchsorted(first, bins, side="right")
    behind = np.where(after > 0, np.maximum(bins - end[np.maximum(after - 1, 0)] + 1, 0), np.inf)
    ahead = np.where(after < first.size, first[np.minimum(after, first.size - 1)] - bins, np.inf)
    return np.minimum(behind, ahead)


def _farther(first: np.ndarray, end: np.ndarray, size: int, far: int) -> np.ndarray:
    """Whether each of the ``size`` bins of a chromosome is at least ``far`` bins away from every place."""
    step = np.zeros(size + 1, dtype=np.int32)
    np.add.at(step, np.maximum(first - far + 1, 0), 1)
    np.add.at(step, np.minimum(end + far - 1, size), -1)
    return np.cumsum(step[:-1]) == 0


def _pieces(track: Track, genome, beside: int = 0) -> Iterator[Tuple[int, int, np.ndarray]]:
    """The sequence of a chromosome piece by piece: first bin, bin after the last one, and the letters with K // 2 more on either side.

    The letters of ``beside`` more bins come with each piece, as far as the chromosome reaches. One piece is read ahead while
    another is at work; pieces are read in order, which is what files on a network need.
    """
    size = track.count.size
    edges = [(low, min(low + PIECE, size)) for low in range(0, size, PIECE)]

    def letters(low: int, high: int) -> np.ndarray:
        return genome.read(track.chrom, max(low - beside, 0) * BIN_BP - K // 2, min(high + beside, size) * BIN_BP + K // 2)

    with ThreadPoolExecutor(1) as reader:
        ahead = reader.submit(letters, *edges[0])
        for (low, high), then in zip(edges, edges[1:] + [None]):
            now, ahead = ahead, reader.submit(letters, *then) if then else None
            yield low, high, now.result()
