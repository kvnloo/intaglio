"""Where does chromatin differ between two groups of cells?

A place is seen twice. The fragments of A and B tell its difference directly. And since A and B lie at different spots of the
main axes along which cells of the sample vary, all cells together tell how the place changes on the way from one to the other.
Some places stand still, some move along the axes, some have something of their own. How many of each, and how strongly, is
learned from all places by likelihood. Units are what was sampled independently: donors, or cells if there is one donor.
"""

from __future__ import annotations

import warnings
from functools import cached_property
from typing import Callable, List, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize_scalar
from scipy.special import betainc, betaln, digamma, expit, gammainc, gammaincc, gammaln, log_expit, log_ndtr, ndtri, polygamma, stdtr, xlogy

from ._aj2_core import _make_csr_i64, _mm_f64, _require_lib, _transpose_csr
from ._native import _single_thread_blas, get_native_lib
from .elements import call_accessible_elements
from .footprinting import _dedup_frags_96bit
from .fragments import ChromatinDataset, _estimate_noise_variance_function, _try_fast_admit_csr, read_chrom_shard
from .openness import in_parallel
from .store import CompactChromatinStore

DIFFERENCE_COLUMNS = ["chrom", "start", "end", "width_bp", "log2fc", "counts_a", "counts_b", "lfsr", "qvalue", "significant"]
GRID = 8.0 * np.sinh(np.linspace(-6.5, 6.5, 121)) / np.sinh(6.5)     # log ratios, dense around 0
AROUND = 8.0 * np.sinh(np.linspace(-4.2, 4.2, 37)) / np.sinh(4.2)    # the same, more even
PIECE = 65536                                                        # cells of which the counts are turned to the order of the places at once
BLOCK, SHORT, CLOSE = 16, 0.1, 1e-5                                  # the search for the axes: directions in a step; how much longer
                                                                     # than noise one may be that it misses; how exact those found are
TIMES = 2.0 ** (np.arange(17) / 2.0)                                 # how much more a place can scatter than the law of all places
KNOTS = 8                                                            # of the curve over GC content, at most
WIDTH = 0.25                                                         # spread of differences of about one size, as a share of it


# ---- small tools --------------------------------------------------------------------------------------------------------


def _typical(like: Callable, weight: Callable) -> float:
    """The log ratio at the typical fragment, by the true log ratios and not by those that chance has blurred.

    The law of the true ones over all places is found by maximum likelihood on a grid, the second time around the first result.
    Then each place counts by its fragments at all log ratios that it may have. ``like(x)``: log likelihood of each place if its
    log ratio is x. ``weight(x)``: how many fragments it then has in both groups, as geometric mean, so that it counts as much if
    it is up as if it is down.
    """
    centre = 0.0
    for _ in range(2):
        L, W = (np.column_stack(in_parallel(lambda i: f(centre + AROUND[i]), AROUND.size)) for f in (like, weight))
        mass = (_posterior(L, _shares(L, first=AROUND.size // 2)) * W).sum(0)
        below, above = (np.cumsum(m) - 0.5 * m for m in (mass, mass[::-1]))                          # from either end, so that A and B are treated alike
        centre += 0.5 * float(np.interp(0.5 * mass.sum(), below, AROUND) + np.interp(0.5 * mass.sum(), above, AROUND[::-1]))
    return centre


def _level(k: np.ndarray, h: np.ndarray, weight: np.ndarray, odds: Callable, basis: np.ndarray, calm: np.ndarray, w: Optional[np.ndarray] = None) -> np.ndarray:
    """Where the typical fragment lies: the combination of the columns of ``basis`` (log ratios of the rates) at which as much
    weight is on places with more of A than expected as on places with less.

    A place with counts k and h tells by its chance of fewer than k plus half that of just k. Where nothing differs this is 1/2
    on average however few the counts, which a log ratio of counts is not. ``odds``: expected log odds of the counts at a log
    ratio of the rates, and their slope. The sum of these chances is the slope of a convex function; Newton steps from ``w``, or
    from the least squares of the log ratios, find its zero. ``calm``: slope of what decides where the data say nothing.
    """
    parts = [slice(i, i + 20000) for i in range(0, k.size, 20000)]

    def slopes(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        odds_all, slope_all = odds(basis @ w)

        def of(part: int) -> Tuple[np.ndarray, np.ndarray]:
            a, b, o, slope, v, B = (each[parts[part]] for each in (k, h, odds_all, slope_all, weight, basis))
            x, y, p, in_a, in_b = np.maximum(a, 1e-12), np.maximum(b, 1e-12), expit(o), log_expit(o), log_expit(-o)
            tail = 0.5 * (betainc(x, b + 1.0, p) + betainc(a + 1.0, y, p)) - 0.5
            just = np.exp(x * in_a + (b + 1.0) * in_b - betaln(x, b + 1.0)) + np.exp((a + 1.0) * in_a + y * in_b - betaln(a + 1.0, y))
            return B.T @ (v * tail), (B * (v * 0.5 * slope * just)[:, None]).T @ B
        down, bend = zip(*in_parallel(of, len(parts)))
        return sum(down) + calm @ w, sum(bend) + calm

    plain = (basis * weight[:, None]).T @ basis
    if w is None:
        w = np.linalg.lstsq(plain + calm, basis.T @ (weight * (np.log((k + 0.5) / (h + 0.5)) - odds(np.zeros(k.size))[0])), rcond=1e-12)[0]
    down, bend = slopes(w)
    for _ in range(100):
        step = np.linalg.lstsq(bend + 1e-3 * plain, down, rcond=1e-12)[0]      # damped, for places that show all their cells and tell nothing
        ahead, size = step @ down, 1.0
        if ahead < 1e-8 * weight.sum():                                # what is left to gain
            break
        while True:
            after = slopes(w - size * step)
            if step @ after[0] > -0.5 * ahead or size < 1e-6:              # not far beyond the zero
                break
            size *= 0.5
        w, (down, bend) = w - size * step, after
    return w


def _spline(x: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Natural cubic splines with knots ``at`` (ascending), evaluated at x; the first is a constant."""
    if at.size == 1:
        return np.ones((x.size, 1))
    at, x = (at - at[0]) / (at[-1] - at[0]), (x - at[0]) / (at[-1] - at[0])
    cube = [(np.maximum(x - t, 0.0) ** 3 - np.maximum(x - 1.0, 0.0) ** 3) / (1.0 - t) for t in at[:-1]]
    return np.column_stack([np.ones(x.size), x, *(c - cube[-1] for c in cube[:-1])])


def _curve(x: np.ndarray, top: np.ndarray, bottom: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """The ratio of the sums of ``top`` and of ``bottom`` along x: of groups of places that each hold the same share of ``bottom`` or a
    little more, at most as many as the cube root of the number of places, with straight lines between them. From one group to the
    next it moves as a random walk does, with steps of the size that makes the ratios seen most likely, so where they are noisy, the
    neighbours decide. How noisy a ratio is, its places tell: by how far it moves if one of them is left out. Places with the same x
    stay together, so that their order does not matter."""
    x = np.round(x, 9)                                                 # equal but for the rounding of sums is equal
    order, held, edges, reached = np.argsort(x, kind="stable"), np.maximum(bottom, 0.0), [], 0.0
    if not held.any():
        return lambda new: np.zeros(new.size)
    along, so_far = x[order], np.cumsum(held[order])
    share = so_far[-1] / np.ceil(x.size ** (1.0 / 3.0)) * (1.0 - 1e-9)
    while so_far[-1] - reached >= 2.0 * share:
        edges.append(along[np.searchsorted(so_far, reached + share)])
        reached = so_far[np.searchsorted(along, edges[-1], side="right") - 1]
    group = np.searchsorted(edges, x, side="left")
    total = lambda v: np.bincount(group, v, len(edges) + 1)
    whole, weight = total(bottom), total(held)
    others = whole[group] - bottom                                     # of the group without this place
    tells = (total(others <= 0) == 0) & (whole > 0)
    if not tells.any():                                                # one place holds nearly all
        return lambda new: np.full(new.size, top.sum() / bottom.sum() if bottom.sum() > 0 else 0.0)
    value, at = (total(v) / np.where(tells, w, 1.0) for v, w in ((top, whole), (x * held, weight)))
    noise = total(np.divide(top - value[group] * bottom, others, out=np.zeros(x.size), where=tells[group]) ** 2)
    value, at, noise = value[tells], at[tells], np.maximum(noise, 1e-12 * noise.max() + 1e-300)[tells]
    # Forth along the groups for all sizes of the steps at once, then back for the most likely one.
    step = np.median(noise) / ((at[-1] - at[0]) or 1.0) * 2.0 ** np.arange(-10, 40)
    mean, unsure, like, way = np.full(step.size, value[0]), np.full(step.size, noise[0]), np.zeros(step.size), []
    for i in range(1, at.size):
        ahead = unsure + step * (at[i] - at[i - 1])
        way.append((mean, unsure / ahead))
        off, spread = value[i] - mean, ahead + noise[i]
        like -= 0.5 * (np.log(spread) + off ** 2 / spread)
        mean, unsure = mean + ahead / spread * off, ahead * noise[i] / spread
    best = int(np.argmax(like))
    curve = [mean[best]]
    for mean, back in way[::-1]:
        curve.append(mean[best] + back[best] * (curve[-1] - mean[best]))
    return lambda new: np.interp(new, at, curve[::-1])


def _shares(like: np.ndarray, gain: float = 0.01, first: int = 0) -> np.ndarray:
    """Shares of the kinds (columns) by maximum likelihood, from the log likelihood of each place under each kind.

    An interior point method: it ends when no other shares could gain more than ``gain`` over all places together. One more
    place of kind ``first`` decides where the data say nothing.
    """
    G = np.vstack([np.exp(like - like.max(1, keepdims=True)), np.eye(1, like.shape[1], first)])
    (n, kinds), S = G.shape, np.empty_like(G)
    w, z = np.full(kinds, 1.0 / kinds), np.ones(kinds)                # least of sum(w) - mean(log(G w)); z: its multipliers
    for _ in range(200):
        np.divide(G, (G @ w)[:, None], out=S)
        slope, gap = 1.0 - S.mean(0), w @ z
        if n * max(gap, np.abs(slope - z).max()) < gain:
            break
        aim = 0.1 * gap / kinds
        dw = np.linalg.solve(S.T @ S / n + np.diag(z / w), aim / w - slope)
        dz = aim / w - z - z / w * dw
        w, z = (v + min(1.0, 0.99 / max(np.max(-dv / v), 1e-9)) * dv for v, dv in ((w, dw), (z, dz)))
    return w / w.sum()


def _fair(less: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Log likelihood that is less than the best by ``less`` if the counts scatter as usual. How many times more they do is known
    from few units, so all TIMES count, each as likely as ``times`` says for the place (in rows)."""
    less, usual = np.maximum(less, 0.0), times @ TIMES
    usual = usual if less.ndim == 1 else usual[:, None]
    total = np.zeros_like(less)
    for t, share in zip(TIMES, times.T):
        total += (share if less.ndim == 1 else share[:, None]) * np.sqrt(usual / t) * np.exp(-less * usual / t)
    return np.log(np.maximum(total, 1e-300))


def _posterior(like: np.ndarray, shares: np.ndarray) -> np.ndarray:
    P = np.exp(like - like.max(1, keepdims=True)) * shares
    return P / P.sum(1, keepdims=True)


# ---- the two groups and their units -------------------------------------------------------------------------------------


class Sample:
    """The counts of all cells, in both orders, so that sums over the cells and sums over the places are equally fast. The second
    order is in pieces of cells, so that what a sum takes of each cell of a piece fits into the fast memory of a processor."""

    def __init__(self, counts: sp.csr_matrix):
        self.lib = _require_lib()
        data, places, at = (x.astype(kind, copy=False) for x, kind in ((counts.data, np.float32), (counts.indices, np.int32), (counts.indptr, np.int64)))
        self.by_cell, self.by_place = _make_csr_i64(data, places, at, counts.shape), []
        for start in range(0, counts.shape[0], PIECE):
            cells = slice(start, min(start + PIECE, counts.shape[0]))
            part, ends = slice(at[cells.start], at[cells.stop]), at[cells.start : cells.stop + 1]
            piece = _make_csr_i64(data[part], places[part], ends - ends[0], (cells.stop - cells.start, counts.shape[1]))
            self.by_place.append((cells, _transpose_csr(self.lib, piece)))

    def over_cells(self, weight: np.ndarray) -> np.ndarray:
        """For each place, the sum over the cells of their counts, weighted in each of these ways (columns)."""
        weight = weight.reshape(self.by_cell.shape[0], -1)
        return sum(_mm_f64(self.lib, M, weight[cells]) for cells, M in self.by_place)

    def over_places(self, weight: np.ndarray) -> np.ndarray:
        return _mm_f64(self.lib, self.by_cell, weight.reshape(self.by_cell.shape[1], -1))

    def squares(self, weight: np.ndarray) -> np.ndarray:
        """For each place, the sum over the cells of the squares of their counts, weighted in this way."""
        def of(block: int) -> np.ndarray:
            total = 0.0
            for cells, M in self.by_place:
                at = M.indptr[4096 * block : 4096 * (block + 1) + 1]
                part = slice(at[0], at[-1])
                total = total + sp.csr_matrix((M.data[part].astype(np.float64) ** 2, M.indices[part], at - at[0]), shape=(at.size - 1, M.shape[1])) @ weight[cells]
            return total

        return np.concatenate(in_parallel(of, -(-self.by_cell.shape[1] // 4096)))


class Group:
    """One of the two groups: counts of its units at each place, weighted such that chance moves their sum as it moves a plain sum."""

    def __init__(self, sample: Sample, cells: np.ndarray, depth: np.ndarray, unit: np.ndarray, weight: np.ndarray):
        """cells: its rows of the sample. depth, unit: of each of these. weight: of each unit, 0 for those without cells here."""
        self.sample, self.cells, self.units = sample, cells, np.flatnonzero(weight > 0)
        self.of_unit = np.searchsorted(self.units, unit)
        w, of_cell, depth = weight[self.units] / weight[self.units].sum(), depth, np.bincount(self.of_unit, depth)
        self.weight, self.total = w, 1.0 / np.sum(w ** 2 / depth)
        self.factor, self.depth = w * self.total / depth, w * self.total
        s = [np.sum(w ** i) for i in range(6)]
        self.s2, left = s[2], s[2] - 2.0 * s[3] + s[2] ** 2              # what units that differ by themselves add to the variance of their mean, and to squares around it
        self.left, self.by_unit = max(left, 1e-15), s[2] / max(left, 1e-15)
        # Degrees of freedom of such squares: n - 1 for n units alike, fewer if some weigh more, down to one.
        freedom = left ** 2 / max(s[4] - 4.0 * s[5] + 4.0 * s[2] * s[4] + 2.0 * s[3] ** 2 - 4.0 * s[2] ** 2 * s[3] + s[2] ** 4, 1e-300)
        self.freedom = float(np.clip(freedom, 1.0, max(w.size - 1.0, 1.0)))
        # Squares of the units around the mean of the group; those of the cells around the mean of their unit, and what of them
        # Poisson counts let expect. A cell that is a unit by itself has none.
        share = of_cell / depth[self.of_unit]
        alone = 1.0 - np.bincount(self.of_unit, share ** 2)
        self.count, of_depth, self.within_due = self.sums(np.ones(w.size), self.depth, self.factor * alone)
        squares = sample.squares(self.in_sample(self.factor[self.of_unit] ** 2))
        self.within = np.zeros(squares.size)
        if w.size < cells.size:
            column, each = lambda M: np.asarray(M.sum(0), dtype=np.float64).ravel(), self.each.multiply(self.each)
            self.within = squares - 2.0 * column(self.each.multiply(self.of_units(share * self.factor[self.of_unit]))) + column(sp.diags(1.0 - alone) @ each)
            squares = column(each)
        rate = self.count / self.total
        self.squares = squares - 2.0 * rate * of_depth + rate ** 2 * np.sum(self.depth ** 2)

    def in_sample(self, of_cells: np.ndarray) -> np.ndarray:
        """These values of its cells, and 0 for all others."""
        full = np.zeros(self.sample.by_cell.shape[0])
        full[self.cells] = of_cells
        return full

    def of_units(self, weight: np.ndarray) -> sp.csr_matrix:
        """Counts of its units at each place, each cell times its ``weight``."""
        return (sp.csr_matrix((weight, (self.of_unit, self.cells)), shape=(self.units.size, self.sample.by_cell.shape[0])) @ self.sample.by_cell).tocsr()

    @cached_property
    def each(self) -> sp.csr_matrix:
        return self.of_units(self.factor[self.of_unit])

    def sums(self, *weights: np.ndarray) -> np.ndarray:
        """The sum of ``each`` over the units, weighted in each of these ways."""
        return self.sample.over_cells(np.column_stack([self.in_sample((w * self.factor)[self.of_unit]) for w in weights])).T


def _weights(depth_a: np.ndarray, depth_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Weights of the units after Mantel and Haenszel: a unit with cells in both groups is compared with itself, all others together."""
    both = (depth_a > 0) & (depth_b > 0)
    a, b = depth_a[~both].sum(), depth_b[~both].sum()
    own = np.where(both, depth_a * depth_b / np.maximum(depth_a + depth_b, 1e-300), 0.0)
    rest = a * b / max(a + b, 1e-300)
    return np.where(both, own, depth_a * rest / max(a, 1e-300)), np.where(both, own, depth_b * rest / max(b, 1e-300))


def _overlap(a: Group, b: Group) -> float:
    """1 if A and B come from the same units in the same shares, 0 if they have none in common."""
    _, ia, ib = np.intersect1d(a.units, b.units, return_indices=True)
    return float(a.weight[ia] @ b.weight[ib]) / np.sqrt(a.s2 * b.s2)


class Counting:
    """What the counts of A and B show of their rates. No cell shows more than ``cap``, the largest count in the data. Where that
    binds, as in matrices of 0 and 1, deep cells show less than their share, and counts scatter less than Poisson counts.

    ``cells``: depth of each cell of A and of B, and the factor of its counts.
    """

    def __init__(self, cells: List[Tuple[np.ndarray, np.ndarray]], cap: float):
        depth, weight, second = [], [], []
        for d, w in cells:                                             # cells of similar depth together
            parts = np.array_split(np.argsort(d, kind="stable"), min(d.size, 32))
            depth.append(np.array([d[i].mean() for i in parts]))
            weight.append(np.array([w[i].sum() for i in parts]))
            second.append(np.array([(w[i] ** 2).sum() for i in parts]))
        lowest = 0.5 / sum(w @ d for w, d in zip(weight, depth))
        highest = 50.0 * cap / min(d[d > 0].min() for d in depth) * np.exp(0.5 * GRID[-1])       # where all cells show the cap
        rate = np.geomspace(lowest * np.exp(-0.5 * GRID[-1]), max(highest, 2.0 * lowest), 400)
        self.most = cap * sum(w.sum() for w in weight)
        self.at, self.total = np.linspace(-GRID[-1], GRID[-1], 65), np.linspace(self.fill(0.5), self.fill(self.most), 400)
        self.table, self.bend = np.empty((2, self.at.size, self.total.size))          # by the log ratio of the rates and by the total count
        self.scatter = np.empty((2, *self.table.shape))
        for i, shift in enumerate(self.at):
            x = [d[:, None] * rate * np.exp(s * shift) for d, s in zip(depth, (0.5, -0.5))]
            mean, square = ([self.seen(v, cap, power) for v in x] for power in (1, 2))
            A, B = (np.maximum(w @ m, 1e-300) for w, m in zip(weight, mean))
            total = self.fill(A + B)
            self.table[i] = np.interp(self.total, total, np.log(A / B))
            # If the rates vary among cells, more counts are cut. The same total count then comes from higher rates. For the log ratio of
            # the counts, both together make half the variance of the rates times this.
            lost = [w @ np.exp(xlogy(cap + 1.0, v) - v - gammaln(cap)) for w, v in zip(weight, x)]
            gain = [w @ (v * gammaincc(cap, v)) for w, v in zip(weight, x)]
            higher = sum(lost) / np.maximum(sum(gain), 1e-300)
            self.bend[i] = np.interp(self.total, total, (gain[0] * higher - lost[0]) / A - (gain[1] * higher - lost[1]) / B)
            for g, (w, m, s) in enumerate(zip(second, mean, square)):
                self.scatter[g, i] = np.interp(self.total, total, np.clip(w @ (s - m ** 2) / np.maximum(w @ m, 1e-300), 1e-6, None))

    def fill(self, count: np.ndarray) -> np.ndarray:
        """Total counts on a scale that is even in the logarithm of the rate, from no count to all that the cells can show."""
        return np.log(-np.log1p(-np.clip(count / self.most, 1e-300, 1.0 - 1e-9)))

    @staticmethod
    def seen(x: np.ndarray, cap: float, power: int = 1) -> np.ndarray:
        """Mean, or mean square, of a Poisson count of mean x that is cut at cap."""
        x = np.maximum(x, 1e-300)
        below = x * gammaincc(cap - 1.0, x) if cap > 1.0 else 0.0 * x
        if power == 2:
            below = below + (x ** 2 * gammaincc(cap - 2.0, x) if cap > 2.0 else 0.0 * x)
        return below + cap ** power * gammainc(cap, x)

    def odds(self, count: np.ndarray, shift: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Log ratio of the counts at places with this total count, if the log ratio of the rates is ``shift``; and its slope."""
        value, step = self.look_up(self.table, count, shift)
        return value, np.maximum(step, 0.0) / (self.at[1] - self.at[0])

    def chance(self, count: np.ndarray, shift: np.ndarray) -> np.ndarray:
        """How many times as much as Poisson counts those of A and of B then scatter by chance alone. No count is surer than by one."""
        least = 1.0 / np.maximum(count, 1.0)
        return np.stack([np.maximum(self.look_up(s, count, shift)[0], least) for s in self.scatter])

    def look_up(self, table: np.ndarray, count: np.ndarray, shift: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        i = np.clip((shift - self.at[0]) / (self.at[1] - self.at[0]), 0.0, self.at.size - 1.001)
        j = np.clip((self.fill(count) - self.total[0]) / (self.total[1] - self.total[0]), 0.0, self.total.size - 1.001)
        a, b = i.astype(np.int64), j.astype(np.int64)
        low, high = (table[a + s, b] * (1.0 - j + b) + table[a + s, b + 1] * (j - b) for s in (0, 1))
        return low + (i - a) * (high - low), high - low


def _cap(counts: sp.csr_matrix) -> float:
    """The count at which the data are cut, as matrices of 0 and 1 are at 1: less than half as many counts go beyond it as those that
    reach it let expect. A few may do so all the same. Counts that come in clumps of any size, as cuts in pairs, always keep more
    than half. If the data are not cut, the largest count."""
    depth, total = (np.asarray(counts.sum(axis), dtype=np.float64).ravel() for axis in (1, 0))
    classes = []                                                       # cells of about the same depth, and places of about the same rate
    for x in (depth, total):
        edges = np.unique(np.quantile(x[x > 0], np.linspace(0.0, 1.0, 65)[1:-1]))
        at = np.searchsorted(edges, x, side="right")
        classes.append((at, np.bincount(at, x, edges.size + 1) / np.maximum(np.bincount(at, x > 0, edges.size + 1), 1.0)))
    (of_cell, depths), (of_place, totals) = classes
    levels, groups = 257, depths.size * totals.size                    # nothing is cut higher than this
    blocks = np.unique(np.searchsorted(counts.indptr, np.arange(0, counts.nnz + 4_000_000, 4_000_000)).clip(0, counts.shape[0]))

    def of(block: int) -> np.ndarray:
        first, last = blocks[block], blocks[block + 1]
        part = slice(counts.indptr[first], counts.indptr[last])
        group = np.repeat(of_cell[first:last], np.diff(counts.indptr[first : last + 1])) * totals.size + of_place[counts.indices[part]]
        return np.bincount(np.minimum(counts.data[part], levels - 1).astype(np.int64) * groups + group, minlength=levels * groups)
    many = sum(in_parallel(of, blocks.size - 1)).reshape(levels, groups)
    reach = np.cumsum(many[::-1], axis=0)[::-1]                        # how many counts are at least this large
    mean = np.outer(depths, totals).ravel() / depth.sum()
    for size in range(1, levels - 1):
        at_least = gammainc(size, mean)
        beyond = np.where(at_least > 0, gammainc(size + 1, mean) / np.maximum(at_least, 1e-300), mean / (size + 1))
        if reach[size + 1].sum() < 0.5 * (reach[size] @ beyond):
            return float(size)
    return float(counts.data.max(initial=1.0))


def _depth(of_cells: np.ndarray, of_places: np.ndarray, cap: float) -> np.ndarray:
    """The depth of cells, told by the sums of their counts and of the places. No count exceeds ``cap``, so that deep cells show less
    than their share and the sum of their counts falls short of their depth: that is where the places, each at the rate that
    explains its sum, show the sum of the cell. Where no count comes near the cap, it is just this sum."""
    depth, rate = of_cells.astype(np.float64), of_places / max(of_places.sum(), 1e-300)
    cells, places = depth > 0, rate > 0
    if not cells.any():
        return depth

    def shown(x: np.ndarray, others: np.ndarray) -> np.ndarray:        # the share of x * others that is seen
        parts = np.array_split(np.sort(others), min(others.size, 256))
        size, other = np.array([p.size for p in parts]), np.array([p.mean() for p in parts])
        grid = np.geomspace(x.min(), x.max(), 256)
        return np.interp(np.log(x), np.log(grid), Counting.seen(grid[:, None] * other, cap) @ size / (grid * (size @ other)))

    for _ in range(50):
        rate[places] = of_places[places] / shown(rate[places], depth[cells])
        rate /= rate.sum()
        before, depth[cells] = depth[cells], of_cells[cells] / shown(depth[cells], rate[places])
        if np.abs(np.log(depth[cells] / before)).max() < 1e-4:
            break
    return depth


def _scatter(a: Group, b: Group, rate: np.ndarray, capped: np.ndarray, odds: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """How many times more than Poisson counts those of A and B vary at each place: in all, and by chance alone, as cells of one unit
    do; the variance that is left, by which the units differ, for the logarithms of both rates; how likely each of TIMES is, by
    which the place scatters more than usual; and the degrees of freedom of a difference between the groups.

    What counts is the scatter of the log ratio: what a unit adds to both groups alike does not disturb their comparison. Places of
    the same openness together tell the law; the units at the place then tell whether it scatters more. If A and B are alike, a count
    lies in A at these log ``odds``, and counts vary ``capped`` times as much as Poisson counts by chance.
    """
    _, ia, ib = np.intersect1d(a.units, b.units, return_indices=True)
    alike, seen = _overlap(a, b), rate > 0
    both = lambda f, va, vb: 1.0 / (f ** 2 / va + (1.0 - f) ** 2 / vb + 2.0 * alike * f * (1.0 - f) / np.sqrt(va * vb))
    column = lambda M: np.asarray(M.sum(0), dtype=np.float64).ravel()
    s2, left, total, free = (np.array([[x], [y]]) for x, y in ((a.s2, b.s2), (a.left, b.left), (a.total, b.total), (a.freedom, b.freedom)))
    k, squares, size = np.stack([a.count, b.count]), np.stack([a.squares, b.squares]), total / total.sum()
    c, shared = np.where(k > 0, k, 1.0), np.zeros(rate.size)
    if ia.size:
        A, B, w = a.each[ia], b.each[ib], a.weight[ia]
        shared = column(A.multiply(B)) - (A.T @ w) * b.count - (B.T @ w) * a.count + (w @ w) * a.count * b.count
        left_both = w @ w - 2.0 * np.sum(w ** 3) + (w @ w) ** 2        # what units that differ in both groups alike add to it, as a share of both counts
    # What chance lets expect, for k and for the squares: linear in the counts, so on average it holds however much the units differ.
    tell = [(g.factor, g.factor * (1.0 - 2.0 * g.weight + g.s2)) for g in (a, b)]
    alone = [np.isin(g.units, h.units, invert=True).astype(np.float64) for g, h in ((a, b), (b, a))]          # units in one group only
    of_k, due, of_alone = np.stack([g.sums(*t, v) for g, t, v in zip((a, b), tell, alone)], 1)
    of_k, due = capped * of_k, capped * due
    # At a single place, the counts of a unit with few cells tell little of what to expect of it. Its fragments in both groups tell
    # more, and its depth if it is in one group only.
    likely = [[own * ((v * g.weight) @ u) / max(v @ g.weight, 1e-300) for u in t] for g, t, v, own in zip((a, b), tell, alone, of_alone)]
    if ia.size:
        N = (sp.diags(1.0 / a.factor[ia]) @ A + sp.diags(1.0 / b.factor[ib]) @ B).tocsr()
        unit, level = np.repeat(np.arange(ia.size), np.diff(N.indptr)), k / total + 1e-9 * rate
        parts = [(g.depth[i] / g.factor[i])[unit] * v[N.indices] for (g, i), v in zip(((a, ia), (b, ib)), level)]
        for (g, i), t, part, sums in zip(((a, ia), (b, ib)), tell, parts, likely):
            its = N.data * part / (parts[0] + parts[1]) * g.factor[i][unit]
            for j, u in enumerate(t):
                sums[j] = sums[j] + np.bincount(N.indices, its * u[i][unit], minlength=rate.size)
    chance, due_here = capped * np.where(k > 0, np.stack([v[0] for v in likely]) / c, 1.0), capped * np.stack([v[1] for v in likely])
    tells = due_here > 1e-6 * chance * c                               # one unit alone tells nothing about scatter

    # Places of the same openness together. Those with few counts or none count, too: only those with more would tell of less scatter
    # than there is, as a chance clump of counts makes a place seem open.
    by_chance, by_units, by_both = np.ones(rate.size), np.zeros(rate.size), np.zeros(rate.size)
    if due.any():
        at, per = np.log(np.maximum(rate, 1e-300)), 1.0 / np.maximum(rate, 1e-300)
        of_law = lambda top, bottom: _curve(at[seen], top[seen], bottom[seen])(at)
        # Cells of one unit tell chance; if each unit is one cell, all of them.
        single = max(a.within_due.max(), b.within_due.max()) < 1e-9
        cells = (squares, due) if single else (np.stack([a.within, b.within]), np.stack([a.within_due, b.within_due]) * capped)
        by_chance = of_law(*((size[::-1] ** 2 * per * v).sum(0) for v in cells))
        if single:
            # But what cells differ by grows with openness, and chance is what they scatter at least. That shows only where the other
            # group tells how open a place is: a place with a single count has no clump, whatever chance does.
            told = np.log(np.maximum(k[::-1] / total[::-1], 0.1 * rate[seen].min())).ravel()
            by_chance = np.minimum(by_chance, _curve(told, squares.ravel(), due.ravel())(told).min())
        by_chance = np.maximum(by_chance, 0.05)
        # What units scatter more grows with the square of what is expected. The scatter in A counts by the rate of B, and that in B
        # by the rate of A. So what a unit adds to both alike cancels out where these rates differ, too.
        other = size[::-1] * k[::-1] / total[::-1] * per
        inside = other ** 2 * per
        more = (inside * (squares - by_chance * due)).sum(0) - 2.0 * other[0] * other[1] * per * shared
        by_units = np.maximum(of_law(more, (inside * left * (k ** 2 - by_chance * of_k)).sum(0)), 0.0)
        if ia.size:
            alike_in_both = other[0] * other[1] * per
            by_both = np.maximum(of_law(alike_in_both * shared, alike_in_both * k[0] * k[1] * left_both), 0.0)

    # What the units add grows with the count that is expected if A and B are alike: that at hand, less the one count by which
    # chance makes places seem more open than they are.
    share = np.stack([expit(odds), expit(-odds)])
    if_alike = np.maximum(k.sum(0) - by_chance * chance, 0.0) * share
    law = by_chance * chance + by_units * s2 * if_alike
    freedom, expected, square = 2.0 / (2.0 / free + law / c), np.where(tells, by_chance * due_here / c ** 2 + by_units * left, 0.0), squares / c ** 2
    if ia.size:
        # Units in both groups tell by the difference between them: how much it scatters if A and B are alike, since that decides how
        # far chance moves them apart. If they are not, what a unit adds to both alike is left in it, by the difference of the rates.
        times_open = k / np.maximum(k.sum(0) * share, 1e-300)
        expected, square = expected * times_open ** 2, square * times_open ** 2
        whole = np.maximum(expected.sum(0) + (times_open[0] - times_open[1]) ** 2 * by_both * left_both, 1e-300)
        freedom, tells = both(expected[0] / np.maximum(expected.sum(0), 1e-300), *freedom)[None], tells.any(0)[None]
        expected, square = whole[None], (square.sum(0) - 2.0 * times_open[0] * times_open[1] * shared / (c[0] * c[1]))[None]
    like = np.zeros((rate.size, TIMES.size))
    for t, f, own, usual in zip(tells, freedom, square, expected):
        like -= 0.5 * np.where(t, f, 0.0)[:, None] * (np.log(TIMES) + np.where(t, own / np.maximum(usual, 1e-300), 0.0)[:, None] / TIMES)
    times = _posterior(like, _shares(like))
    # The axes compare cells of one unit. So what a unit in both groups has of its own is in them, too, but not that of others.
    usual = times @ TIMES
    return law * usual, (law - alike * by_units * s2 * if_alike) * usual, alike * by_units * usual * s2, times, float(both(a.s2 / (a.s2 + b.s2), a.freedom, b.freedom))


# ---- what the axes of the sample tell -----------------------------------------------------------------------------------


def _solve(M: np.ndarray) -> np.ndarray:
    return np.linalg.pinv(M, rcond=1e-10, hermitian=True)


def _positive(mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """What is known as ``mean`` with the error ``sd`` and cannot be negative: the mean of a normal law cut at 0."""
    t = mean / sd
    lift = np.exp(-0.5 * t * t - 0.5 * np.log(2.0 * np.pi) - log_ndtr(t))
    return sd * np.where(t > -100.0, t + lift, -1.0 / np.minimum(t, -1.0))          # far below 0 the two terms cancel, and -1 / t is left


class Way(NamedTuple):
    """The way from B to A along independent axes, on each of which chance moves it by 1."""

    e: np.ndarray                                                      # how far A and B seem to lie apart
    noise: np.ndarray                                                  # covariance of what of this does not move the cells
    back: np.ndarray                                                   # from these axes to those of the sample
    moves: np.ndarray                                                  # probability that A and B as such lie apart on the axis
    believe: np.ndarray                                                # if so, how far, over e; and the variance of this distance
    spread: np.ndarray

    def hand(self) -> np.ndarray:
        """How far the units at hand lie apart."""
        return self.e - self.noise @ ((1.0 - self.moves * self.believe) * self.e)

    def places(self, slope: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """What it means for places with these slopes: how far the units at hand lie apart and the variance of that; the probability
        that A and B as such lie apart on the axis that matters most for the place; and in rows for if so and if not, how far
        A and B as such lie apart, over how far the units at hand do, and the variance of the error of this."""
        slope, part = slope @ self.back, self.moves * self.believe
        at_hand, moved = slope @ self.hand(), slope * self.e
        shared = slope @ self.noise
        of_hand = np.maximum(np.sum(shared * slope, 1) - np.sum(shared ** 2 * (1.0 - part), 1), 0.0)
        variance = self.moves * (self.spread + (1.0 - self.moves) * (self.believe * self.e) ** 2)
        rows, most = np.arange(slope.shape[0]), np.abs(moved).argmax(1)
        square, believe, error = at_hand ** 2 + of_hand, np.empty((2, rows.size)), np.empty((2, rows.size))
        for i, (this, its) in enumerate(((self.believe[most], self.spread[most]), (0.0, 0.0))):          # the main axis moves, or not; the others on average
            as_such = moved @ part + moved[rows, most] * (this - part[most])
            both = np.sum(shared * slope * part, 1) + (shared * slope)[rows, most] * (this - part[most])
            alone = slope ** 2 @ variance + slope[rows, most] ** 2 * (its - variance[most])
            believe[i] = (at_hand * as_such + both) / np.maximum(square, 1e-12 * (as_such ** 2 + alone) + 1e-300)
            error[i] = np.maximum(as_such ** 2 + alone - believe[i] ** 2 * square, 0.0)
        return at_hand, of_hand, self.moves[most], believe, error


def _longest(noise: np.ndarray, n: int) -> float:
    """The largest squared singular value that noise alone gives a matrix of n rows whose entries vary by ``noise``, one for each
    column: the edge of the law of Marchenko and Pastur, or (sqrt(n) + sqrt(columns)) ** 2 if all vary by 1."""
    size, many = np.unique(np.round(np.log(noise), 3), return_counts=True)
    size = np.exp(size)
    of = lambda z: n / expit(z) + many @ (size / (1.0 - size / size[-1] * expit(z) * (1.0 - 1e-12))) / size[-1]
    return float(size[-1] * minimize_scalar(of, bounds=(-40.0, 20.0), method="bounded", options={"xatol": 1e-6}).fun)


def _independent(M: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Q and R with M = Q @ R, where Q has orthonormal columns, no more than M has independent ones. Some rows at a time, then what
    is left of them."""
    rows = [slice(i, i + 8192) for i in range(0, M.shape[0], 8192)]
    with _single_thread_blas():
        parts = in_parallel(lambda i: np.linalg.qr(M[rows[i]]), len(rows))
        Q, R = np.linalg.qr(np.vstack([r for _, r in parts]))
        U, size, V = np.linalg.svd(R, full_matrices=False)
        ok = size > 1e-10 * size.max(initial=1e-300)
        turn = np.split(Q @ U[:, ok], np.cumsum([r.shape[0] for _, r in parts])[:-1])
        return np.concatenate(in_parallel(lambda i: parts[i][0] @ turn[i], len(rows))), size[ok, None] * V[ok]


def _long_axes(image_of: Callable[[np.ndarray], np.ndarray], start: np.ndarray, edge: float) -> np.ndarray:
    """Eigenvectors, times the root of their eigenvalues, of the symmetric matrix by which ``image_of`` multiplies: all with
    eigenvalues above ``edge``. The images of a few directions, the images of these, and so on, soon hold them (block Lanczos)."""
    enough = np.arccosh(np.sqrt(start.shape[0] / start.shape[1])) / (2.0 * np.sqrt(SHORT))          # so many steps show every one above (1 + SHORT) * edge
    new, back = _independent(start)
    basis, T, steps = np.empty((start.shape[0], 4 * BLOCK), order="F"), np.zeros((0, 0)), 0
    while True:
        n, last, steps = T.shape[0], T.shape[0] - back.shape[1] if steps else 0, steps + 1
        here = slice(n, n + new.shape[1])
        if here.stop > basis.shape[1]:
            basis = np.concatenate([basis, np.empty_like(basis)], axis=1)
        basis[:, here], T = new, np.pad(T, (0, new.shape[1]))
        if n:
            T[here, last:n], T[last:n, here] = back, back.T
        new = image_of(new)
        T[here, here] = basis[:, here].T @ new
        T[here, here] = 0.5 * (T[here, here] + T[here, here].T)
        for known in (basis[:, last : here.stop], basis[:, : here.stop]):          # all of it lies in the last two blocks, but for rounding
            new = new - known @ (known.T @ new)
        size, way = np.linalg.eigh(T)
        size, way = size[size > edge], way[:, size > edge]
        new, back = _independent(new)
        # How far they are from being eigenvectors. One that is hardly longer than noise hardly counts.
        off = np.linalg.norm(back @ way[n:], axis=0) / size * (1.0 - edge / size)
        if np.abs(back).max(initial=0.0) <= 1e-9 * edge or (steps >= enough and off.max(initial=0.0) < CLOSE):
            return basis[:, : here.stop] @ (way * np.sqrt(size))


class Axes:
    """The main axes along which cells of one group and one donor vary, and how the rate of each place changes along them.

    How A and B differ is left out, since the axes are to judge it: an axis that A and B make themselves would fit every chance
    difference of theirs. The units are such that chance counts move a group as far along each axis.
    """

    def __init__(self, sample: Sample, depth: np.ndarray, alike: np.ndarray, noise: Tuple[float, float], seed: int):
        """alike: number of the group and donor of each cell. noise: if the mean of a count is m, its variance is noise[0] * m + noise[1] * m ** 2."""
        by_group = lambda of_cells: sp.csr_matrix((of_cells, (alike, np.arange(depth.size))))
        self.sample, self.depth, self.alike = sample, depth, by_group(np.ones(depth.size))
        self.per_depth = np.divide(1.0, depth, out=np.zeros_like(depth), where=depth > 0)
        self.rate = sample.over_cells(np.ones(depth.size))[:, 0] / depth.sum()
        seen, times = self.rate > 0, noise[0] + noise[1] * self.rate * (depth @ depth) / depth.sum()
        self.variance = self.rate * times                              # of the rate, per depth of a typical cell
        self.per_count = np.divide(1.0, self.variance, out=np.zeros_like(self.rate), where=seen)
        # What a cell tells grows with its depth, but no further where its counts scatter by more than chance.
        self.worth = depth / (noise[0] * np.mean(1.0 / times[seen]) + noise[1] * np.mean(self.rate[seen] / times[seen]) * depth)
        self.share, self.depths = self.worth * self.per_depth, np.maximum(self.alike @ self.worth, 1e-300)
        self.sums = (by_group(self.share) @ sample.by_cell).tocsr()          # of the rates in each group, each cell by what it tells
        free, n_seen = max(int(np.count_nonzero(depth)) - self.depths.size, 0), np.count_nonzero(seen)
        self.least = (np.sqrt(free) + np.sqrt(n_seen)) ** 2 / self.worth.sum()          # variance of the cells along the longest axis that noise alone makes
        spot = self._found(self.variance.sum() / np.sqrt(max(free, 1) * n_seen), free, seed)
        self.any = spot.shape[1] > 0
        if not self.any:
            return
        # Where each cell lies by its counts, and from this how the places change. But the counts of a place are a part of what
        # places its cells. Without this part, its slope is what it shares with the others.
        ahead = self.even(self._sums(spot))[0]
        spot = self.spots(ahead)
        cells = self.within(spot)
        total, shape = self._sums(cells), (cells * self.worth[:, None]).T @ cells
        itself = sample.squares(self.share / np.maximum(depth, 1.0)) - self.sums.multiply(self.sums).T @ (1.0 / self.depths)
        slope, units = self.even((total - (itself * self.per_count)[:, None] * ahead) @ _solve(shape))
        # Turned to the main axes of the cells; length: their variance along each. Some may turn out no longer than noise.
        length, main = np.linalg.eigh(units.T @ shape @ units / self.worth.sum())
        main, self.length = main[:, length > self.least], length[length > self.least]
        self.slope, self.cells, self.any = slope @ main, cells @ units @ main, self.length.size > 0
        self.spread = _solve(np.diag(self.length)) / self.worth.sum()          # errors of the slopes: this times the variance of the place
        # The slopes with the differences between the groups. Two groups that are alone in the sample may differ along no other axis.
        means = (self.alike @ (spot * self.worth[:, None])) / self.depths[:, None] - self.worth @ spot / self.worth.sum()
        self.slope_with_groups = self.even((total + self.sums.T @ means) @ _solve(shape + (means * self.depths[:, None]).T @ means))[0]

    def _found(self, more: float, free: int, seed: int) -> np.ndarray:
        """Where the cells lie along all axes that are longer than noise alone makes any.

        A place tells of an axis as far as its slope is sure, and that depends on its fragments. So rare places count less, as if
        the variance of every place were larger by ``more``. This is the best weight for the weakest axis that can be seen at all,
        if all rates change by like shares: their relative variance along it times all fragments is sqrt(cells * places).
        """
        root, seen = np.sqrt(self.worth)[:, None], self.variance > 0
        back, tell = np.divide(1.0, root, out=np.zeros_like(root), where=root > 0), np.where(seen, 1.0 / (self.variance + more), 0.0)
        image_of = lambda Y: root * self.within(self.sample.over_places(self._sums(back * Y) * tell[:, None]) * self.per_depth[:, None])
        start = np.empty((self.depth.size, BLOCK))                     # random directions; the order of the cells does not matter
        start[np.lexsort((self.sample.over_places(self.rate)[:, 0], self.depth))] = np.random.default_rng(seed).normal(size=start.shape)
        start = root * self.within(start[:, : max(free, 1)])
        return back * _long_axes(image_of, start, _longest((self.variance * tell)[seen], free))

    def within(self, Y: np.ndarray) -> np.ndarray:
        """Differences from the mean of the cells of the same group and donor."""
        return Y - self.alike.T @ ((self.alike @ (Y * self.worth[:, None])) / self.depths[:, None])

    def even(self, slope: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The same axes in units in which chance counts move a group as far along each; and what turns positions into these."""
        size, way = np.linalg.eigh((slope * self.per_count[:, None]).T @ slope)
        ok = size > 1e-10 * size.max(initial=0.0)
        size, way = np.sqrt(size[ok]), way[:, ok]
        return slope @ (way / size), way * size

    def _sums(self, D: np.ndarray) -> np.ndarray:
        """The sums of the counts over the cells, each times what it tells and its row of D."""
        return self.sample.over_cells(D * self.share[:, None])

    def spots(self, slope: np.ndarray) -> np.ndarray:
        """Where the cells lie on axes in even units: at the spots whose slopes explain their rates best. This is linear in the
        counts, so what is no change of the rates, as less depth, moves nothing."""
        by = slope * self.per_count[:, None]
        return self.sample.over_places(by) * self.per_depth[:, None] - self.rate @ by

    def scatter(self, a: Group, b: Group, freedom: float) -> Tuple[np.ndarray, float]:
        """What the choice of the units gives to the way between A and B, as their scatter tells it: its covariance, and the degrees
        of freedom of that. Donors are few, so the directions in which their cells scatter help."""
        ids, at_places = np.union1d(a.units, b.units), lambda C: np.sum((self.slope @ C) * self.slope, 1)
        at, apart, together = self.spots(self.slope), np.zeros((ids.size, self.slope.shape[1])), 0.0
        within, tells, drawn, n_within = [], [], [], a.cells.size + b.cells.size - a.units.size - b.units.size
        for sign, g in ((1.0, a), (-1.0, b)):
            depth, cells = self.depth[g.cells], at[g.cells]
            of_unit = np.bincount(g.of_unit, depth)
            x = sp.csr_matrix((depth / of_unit[g.of_unit], (g.of_unit, np.arange(depth.size)))) @ cells
            own = (x - g.weight @ x) * (g.weight * np.sqrt(g.by_unit))[:, None]
            apart[np.searchsorted(ids, g.units)] += sign * own         # what moves both alike does not move them apart
            together = together + g.freedom / (a.freedom + b.freedom) * (a.s2 + b.s2) / g.s2 * np.sum(own ** 2, 0)
            cells = cells - x[g.of_unit]
            within.append((cells * depth[:, None]).T @ cells)
            tells.append(depth.sum() - np.sum(np.bincount(g.of_unit, depth ** 2) / of_unit))
            drawn.append(np.sum((g.weight / of_unit) ** 2 * np.bincount(g.of_unit, depth ** 2)))
        apart = apart.T @ apart
        # A small group may lack a rare kind of cells by chance. Then it scatters less than it should, and the units of both groups
        # together tell better. This is so as far as the groups have different units.
        more = np.sqrt(1.0 + (1.0 - _overlap(a, b)) * np.maximum(together / np.maximum(np.diag(apart), 1e-300) - 1.0, 0.0))
        apart = apart * np.outer(more, more)
        if n_within < 2:                                               # the cells are the units
            return apart, freedom
        of_cell = [C / o if o > 0 else sum(within) / max(sum(tells), 1e-300) for C, o in zip(within, tells)]
        cells, draws = (sum(x * C for x, C in zip(share, of_cell)) for share in ((a.s2, b.s2), drawn))
        by_unit, by_cell = at_places(apart), at_places(cells)
        weight = by_cell * self.per_count
        ok = weight > 0
        if not ok.any():
            return apart, freedom
        ratio = np.log(np.maximum(by_unit[ok], 1e-300) / by_cell[ok])
        ratio = ratio - np.average(ratio, weights=weight[ok])
        # The more the places differ in it than chance lets them, the less the cells help. They are as many as they are; and how
        # much the units scatter in all, the units alone tell, in as many directions as the cells scatter.
        more = np.average(ratio ** 2, weights=weight[ok]) - float(polygamma(1, 0.5 * freedom))
        directions = np.trace(cells) ** 2 / np.sum(cells ** 2)
        help_ = 1.0 / (0.5 / _inverse_trigamma(more) + 1.0 / n_within + 1.0 / (freedom * directions))
        known = (freedom * apart + help_ * (self.per_count @ by_unit) / weight.sum() * cells) / (freedom + help_)
        # The cells of a unit are a random draw, so by chance A and B lie apart at least as far as such draws do.
        more = np.sqrt(np.maximum(np.diag(draws) / np.maximum(np.diag(known), 1e-300), 1.0))
        return known * np.outer(more, more), freedom + help_

    def movement(self, way: np.ndarray, chance: np.ndarray, noise: np.ndarray, known: np.ndarray, freedom: float) -> "Way":
        """What the ``way`` from B to A is worth, of which chance gives the covariance ``chance``, known with ``freedom``. In it is
        ``noise``: what does not move the cells, as chance counts and what single places have of their own. ``known``: more such
        noise, whose covariance is known."""
        # In units of chance, and turned only as much as makes it independent between the axes. What few units tell of its
        # correlations is mostly noise, so these are drawn toward none.
        sd, others = np.sqrt(np.maximum(np.diag(chance), 1e-300)), 1.0 - np.eye(way.size)
        related = others * chance / np.outer(sd, sd)
        keep = np.eye(way.size) + others * max(1.0 - np.sum(others * (1.0 - related ** 2) ** 2) / max(freedom * np.sum(related ** 2), 1e-300), 0.0)
        chance, noise = keep * chance + known, keep * noise + known
        sd = np.sqrt(np.maximum(np.diag(chance), 1e-300))
        size, turn = np.linalg.eigh(chance / np.outer(sd, sd))
        size = np.sqrt(np.maximum(size, 1e-6))
        back, to = (turn * size) @ turn.T, (turn / size) @ turn.T / sd
        e, noise, back = to @ way, to @ noise @ to.T, sd[:, None] * back
        # Any number of axes, from none to all, is as likely to move. Then it is as far as makes the squares 1 / u times what chance
        # does, with u evenly spread between 0 and 1. Only as much of an axis as is longer than noise counts.
        share = ((np.arange(50) + 0.5) / 50.0)[:, None] * np.maximum(1.0 - self.least / np.maximum(self.length, 1e-300), 0.0)
        log_u = np.arange(-0.1, -30.0, -0.2)[:, None, None]
        less = np.exp(log_u)
        gain = np.log(np.maximum(share, 1e-300)) + 0.5 * (log_u + (1.0 + freedom) * (np.log1p(e ** 2 / freedom) - np.log1p(e ** 2 * less / freedom)))
        of_axis = np.logaddexp(np.log1p(-share), gain)
        like = of_axis.sum(2, keepdims=True) + log_u
        weight = np.exp(like - like.max())
        weight = weight / weight.sum() * np.exp(gain - of_axis)
        moves = weight.sum((0, 1))
        believe, twice = ((weight * (1.0 - less) ** power).sum((0, 1)) / np.maximum(moves, 1e-300) for power in (1, 2))
        return Way(e, noise, back, moves, believe, believe + e ** 2 * (twice - believe ** 2))

    def word(self, middle: np.ndarray, way: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """What the axes say of each place if A and B lie this ``way`` apart around this ``middle``: (A - B) / (A + B) of its rates; the
        variance of that by the errors of the slopes; and the mean of the two rates, or its error if that is larger."""
        ways, both, middles = (u @ self.spread @ v for u, v in ((way, way), (way, middle), (middle, middle)))
        error = 2.0 * np.sqrt(self.variance * max(middles, 0.0)) + 1e-9 * self.rate.max()
        total = _positive(2.0 * (self.rate + self.slope @ middle), error)
        T = np.clip(self.slope @ way / total, -1.5, 1.5)
        t = np.clip(T, -1.0, 1.0)
        return T, np.maximum(self.variance * (ways - 4.0 * t * both + 4.0 * t ** 2 * middles) / total ** 2, 1e-12), 0.5 * np.hypot(total, error)

    def there(self, way: np.ndarray) -> np.ndarray:
        """How many times its mean rate a place has where the cells lie that tell how places change along this ``way``. As many times
        larger is the variance."""
        tell = self.worth * (self.cells @ (self.spread @ way)) ** 2
        tell /= max(tell.sum(), 1e-300)
        rate = np.asarray(self.sums.T @ ((self.alike @ tell) / self.depths)).ravel() + self.slope @ (tell @ self.cells)
        error = np.sqrt(self.variance * np.sum(tell ** 2 / np.maximum(self.worth, 1e-300)))
        return np.divide(_positive(rate, error + 1e-9 * self.rate.max()), self.rate, out=np.zeros_like(rate), where=self.rate > 0)


def _inverse_trigamma(value: float) -> float:
    if value <= 0:
        return 5e5
    y = 0.5 + 1.0 / value
    for _ in range(50):
        y += polygamma(1, y) * (1.0 - polygamma(1, y) / value) / polygamma(2, y)
    return float(np.clip(y, 5e-4, 5e5))


# ---- both views together ------------------------------------------------------------------------------------------------


def _beta(centre: np.ndarray, spread: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The beta law of a share whose log odds have this centre and variance."""
    r = np.clip(expit(centre), 1e-9, 1.0 - 1e-9)
    first, second = 1.0 / (r * (1.0 - r)), 1.0 / r ** 2 + 1.0 / (1.0 - r) ** 2
    size = np.minimum((first + np.sqrt(first ** 2 + 2.0 * second * spread)) / (2.0 * np.maximum(spread, 1e-12)), 1e9)
    return r * size, (1.0 - r) * size


def _log_ratio(T: np.ndarray) -> np.ndarray:
    return 2.0 * np.arctanh(np.clip(T, -0.999, 0.999))


def _straying(k: np.ndarray, h: np.ndarray, o: np.ndarray, T: np.ndarray, noise: np.ndarray, still: float, rate: np.ndarray) -> np.ndarray:
    """How far places of about the same openness stray from what the axes say, by what they have of their own: the variance of the
    log ratio. The counts tell it: by how much their squares around the word of the axes are larger than chance and the ``noise``
    of the word let expect."""
    T = np.clip(T, -0.999, 0.999)
    p, n = expit(o + _log_ratio(T) - still), k + h
    info = n * p * (1.0 - p)
    due = info * (1.0 + info * (2.0 * noise / (1.0 - T ** 2)) ** 2)
    weight, at = (info / due) ** 2, np.log(rate)
    return np.maximum(_curve(at, weight * ((k - n * p) ** 2 - due), weight * info ** 2)(at), 0.0)


def _kinds(k, h, o, k_here, h_here, o_here, less, times, T, noise, own, still, scales, sizes) -> Tuple[np.ndarray, Tuple[np.ndarray, ...], Tuple[np.ndarray, ...]]:
    """Log likelihood of both views for each kind of place: still; along the axes, by scale; moved by the axes but not in the counts,
    by scale; with something of its own instead, by size.

    ``k``, ``h``: counts over all their scatter, for what holds beyond these units. ``k_here``, ``h_here``: over chance alone, which has
    the share ``less`` in it, for what these units show; the axes come from the same units, so they share what these have of their own.

    Then for the places along the axes: how many fragments in A and in B would tell of these units as much as both views together;
    and the log ratio that the axes give, and its variance. For the last kind, by size: what the place has of its own, and the
    chance that it is up less that it is down.
    """
    step = np.gradient(GRID)
    noise = np.maximum(noise, 0.25 * np.interp(_log_ratio(T) - still, GRID, step) * (1.0 - np.minimum(T ** 2, 1.0)))          # the grid tells no finer than half a step
    prior = np.exp(-0.5 * (GRID / scales[:, None]) ** 2) * step
    prior = (prior / prior.sum(1, keepdims=True)).T
    axes = -0.5 * ((T[:, None] - np.tanh(0.5 * (GRID + still))) / noise[:, None]) ** 2
    top = axes.max(1, keepdims=True)
    G = np.exp(axes - top)
    e = G @ prior + 1e-300
    m = (G * GRID) @ prior / e
    v = np.maximum((G * GRID ** 2) @ prior / e - m * m, 0.0)
    moves, rests = np.log(e) + top, (-0.5 * ((T - np.tanh(0.5 * still)) / noise) ** 2)[:, None]
    k, h, o, k_here, h_here, o_here, less, own = (x[:, None] for x in (k, h, o, k_here, h_here, o_here, less, own))

    def counts(k, h, centre, spread):                                  # their log likelihood, and the beta law that they lead to
        x, y = _beta(centre, spread)
        best = xlogy(k, k / (k + h)) + xlogy(h, h / (k + h))
        return _fair(best - betaln(x + k, y + h) + betaln(x, y), times), x + k, y + h

    none = _fair(xlogy(k, k / (k + h)) + xlogy(h, h / (k + h)) - k * log_expit(o) - h * log_expit(-o), times)
    follows, *follow = counts(k_here, h_here, o_here + m, v + own)
    (up, *of_up), (down, *of_down) = (counts(k, h, o + way * sizes, (WIDTH * sizes) ** 2) for way in (1.0, -1.0))
    is_up = expit(up - down)
    alone = is_up * (digamma(of_up[0]) - digamma(of_up[1])) + (1.0 - is_up) * (digamma(of_down[0]) - digamma(of_down[1])) - o
    like = np.hstack([rests + none, moves + follows - 0.5 * np.log(less), moves + none, rests + np.logaddexp(up, down) - np.log(2.0)])
    return like, (*follow, m, v), (alone, 2.0 * is_up - 1.0)


def _judge(P, times, o, own, units, follow, alone, chance, believe, variance, freedom) -> Tuple[np.ndarray, np.ndarray]:
    """Log ratio of each place, and the probability that its sign is right less that it is wrong.

    First what the units at hand show, with the log odds ``o`` if nothing differs. Other units would differ from them: by the
    variances ``units`` of the logarithms of both rates; and in how far A and B lie apart on the axes. ``chance``: the
    probability that A and B as such do so on the axis that matters most for the place. In rows for if so and if not, ``believe``:
    how far they do at the place, over how far the units at hand do; ``variance``: of (A - B) / (A + B) by the error of this.
    What a place has beside the axes, by the variance ``own``, is a difference in any case.
    """
    ratio, sign = ((P[:, P.shape[1] - alone[0].shape[1] :] * x).sum(1) for x in alone)
    for j, (x, y, m, v) in enumerate(zip(*(u.T for u in follow))):     # as sure as x fragments in A and y in B make it
        beside = own / (v + own + 1e-300)                              # this share of what the counts add to the word of the axes is the place's own
        found, more = np.log(x / y) - o - m, digamma(x) - digamma(y) - o - m
        for b, unsure, weight in zip(believe, variance, (chance, 1.0 - chance)):
            keep = b * (1.0 - beside) + beside
            told, rest = b * m + keep * found, 0.5 * (1.0 - b) ** 2 * beside * v
            size, up = np.abs(told), told > 0
            in_a, in_b = (keep ** 2 / n + rest + unit for n, unit in zip((x, y), units))
            high, low = (1.0 / np.maximum(u, 1e-9) for u in (np.where(up, in_a, in_b), np.where(up, in_b, in_a)))
            wrong = np.clip(betainc(high, low, expit(np.log(high / low) - size)), 1e-300, 0.5 - 1e-9)
            seen = ndtri(wrong) ** -2.0                                # squared error over squared size, by both views and by what units differ in at the place
            moving = unsure / np.maximum(np.tanh(0.5 * size), 1e-12) ** 2         # and by how they lie on the axes
            error, sure = seen + moving, 4.0 + 2.0 / np.maximum(times @ TIMES ** 2 / (times @ TIMES) ** 2 - 1.0, 2e-6)
            freed = np.clip(error ** 2 / (seen ** 2 / sure + moving ** 2 / freedom), 1.0, 1e8)
            ratio += weight * P[:, 1 + j] * (b * m + keep * more)
            sign += weight * P[:, 1 + j] * np.sign(told) * (1.0 - 2.0 * stdtr(freed, -1.0 / np.sqrt(error)))
    return ratio, sign * np.sign(ratio)


def compare(counts: sp.csr_matrix, in_a: np.ndarray, in_b: np.ndarray, unit: np.ndarray, gc: np.ndarray, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Log ratio of A over B at each place (column), and the chance that there is none or that it has the other sign.

    unit: number of the donor of each cell in A and B, or of the cell itself. gc: GC content of the places. seed: of the random
    directions from which the search for the axes starts.
    """
    rows, n_units, cap = [np.flatnonzero(in_a), np.flatnonzero(in_b)], int(unit.max()) + 1, _cap(counts)
    if counts.data.max(initial=0.0) > cap:
        counts = sp.csr_matrix((np.minimum(counts.data, cap), counts.indices, counts.indptr), shape=counts.shape)
    sample = Sample(counts)
    depth, (of_all, of_both) = sample.over_places(np.ones(counts.shape[1]))[:, 0], sample.over_cells(np.column_stack([np.ones(in_a.size), in_a | in_b])).T
    for cells, of_places in ((in_a | in_b, of_both), (~(in_a | in_b), of_all - of_both)):
        depth[cells] = _depth(depth[cells], of_places, cap)
    weights = _weights(*(np.bincount(unit[c], depth[c], n_units) for c in rows))
    rows = [c[w[unit[c]] > 0] for c, w in zip(rows, weights)]          # without donors that have nothing to be compared with
    a, b = (Group(sample, c, depth[c], unit[c], w) for c, w in zip(rows, weights))
    count = a.count + b.count
    use = np.flatnonzero(count > 0)
    ratio, doubt = np.zeros(count.size), np.ones(count.size)
    if use.size == 0:
        return ratio, doubt

    factor = [np.zeros(n_units), np.zeros(n_units)]
    for f, g in zip(factor, (a, b)):
        f[g.units] = g.factor
    counting = Counting([(depth[c], f[unit[c]]) for c, f in zip(rows, factor)], cap)
    rate = of_all / depth.sum()
    scatter = lambda shift: _scatter(a, b, rate, counting.chance(count, shift), counting.odds(count, shift)[0])
    phi, by_chance, by_units, times, free = scatter(np.zeros(count.size))
    k, h, lean = a.count / phi[0], b.count / phi[1], np.log(phi[0] / phi[1])

    def level(basis: np.ndarray, known: np.ndarray, start: Optional[np.ndarray] = None) -> np.ndarray:      # so that the typical fragment lies at a place that does not differ
        def odds(shift: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            o, slope = counting.odds(count[use], known[use] + shift)
            return o - lean[use], slope
        return _level(k[use], h[use], count[use], odds, basis[use], calm, start)

    curve = _spline(gc, np.unique(np.quantile(gc[use], np.linspace(0.0, 1.0, min(KNOTS, int(np.ceil(use.size ** (1.0 / 3.0))))))))
    calm = np.atleast_2d(np.cov(curve[use], rowvar=False, bias=True)) * count[use].mean()          # as one more place that shows no such curve
    w = level(curve, np.zeros(count.size))                             # what follows GC content smoothly is technical ...
    phi, by_chance, by_units, times, free = scatter(curve @ w)
    k, h, lean = a.count / phi[0], b.count / phi[1], np.log(phi[0] / phi[1])
    moments = _try_fast_admit_csr(counts)
    alike = np.where(in_a, 1, np.where(in_b, 2, 0)) + 3 * (unit if n_units < depth.size else 0)
    axes = Axes(sample, depth, np.unique(alike, return_inverse=True)[1], _estimate_noise_variance_function(counts, precomputed=moments and moments[:2]), seed)
    T, noise, still = np.zeros(count.size), np.full(count.size, 1e3), 0.0
    chance, believe, variance, freedom = np.zeros(count.size), np.zeros((2, count.size)), np.zeros((2, count.size)), 1.0
    if axes.any:
        apart, freedom = axes.scatter(a, b, free)
        # The rates of like cells vary, and how much is not known. Where counts are cut and one group is deeper, this moves the groups apart
        # on the axes, though no cell lies elsewhere. So it is noise, by a variance of the rates of about 1, or less, that places of about
        # the same openness share.
        openness = np.log2(np.maximum(count, 1.0))
        near = np.maximum(1.0 - np.abs(openness[:, None] - np.arange(openness.max() + 1.0)), 0.0)
        bent = 0.5 * counting.look_up(counting.bend, count, np.zeros(count.size))[0] * count / count.sum()
        cut = (bent[:, None] * near).T @ (axes.slope * axes.per_count[:, None])
        cut = cut.T @ cut
        trust, say, say_groups = None, axes.slope * axes.per_count[:, None], axes.slope_with_groups * axes.per_count[:, None]
        for i in range(20):                                            # ... unless A and B lie apart on the axes even so
            by, more = counting.odds(count, curve @ w)                 # such a bias moves the cells on the axes, too: take the rates without it
            more = more[:, None] * curve
            rates = [g.count * np.exp(sign * by) for g, sign in ((a, -0.5), (b, 0.5))]
            rates = [r / r.sum() for r in rates]
            x = [(r - axes.rate) @ say for r in rates]
            # What the axes leave unexplained is chance counts, and what places have of their own. The units scatter by it, too, so not less.
            beside = say * (rates[0] - rates[1] - axes.slope @ (x[0] - x[1]))[:, None]
            beside = beside.T @ beside
            least = np.sqrt(np.maximum(np.diag(beside) / np.maximum(np.diag(apart), 1e-300), 1.0))
            way = axes.movement(x[0] - x[1], apart * np.outer(least, least), beside, cut, freedom)
            hand, groups = way.back @ way.hand(), way.back @ (way.moves * way.believe * way.e)
            T, noise, mean = axes.word(0.5 * (x[0] + x[1]), hand)
            # The curve gives way to what the axes know of the difference between A and B, as far as this can be trusted.
            trust = float(np.clip(hand @ groups / max(hand @ hand, 1e-300), 0.0, 1.0)) if trust is None else trust
            moved = axes.slope_with_groups @ (say_groups.T @ sum(0.5 * r[:, None] * (more - r @ more) for r in rates)) / mean[:, None]
            known = _log_ratio(axes.slope_with_groups @ (say_groups.T @ (rates[0] - rates[1])) / (2.0 * mean))
            better = level(curve - trust * moved, trust * (known + moved @ w), w)
            if i == 19 or np.abs(curve @ (better - w)).max() < 1e-3:   # keep w, to which T and the rest belong
                break
            w = better
        at_hand, of_hand, chance, believe, variance = way.places(axes.slope)
        variance, noise = variance / (4.0 * mean ** 2), np.sqrt(noise * axes.there(hand) + of_hand / (4.0 * mean ** 2))          # of T
    # The typical fragment lies at a place that does not differ.
    shift, best = curve @ w, xlogy(k, k / np.maximum(k + h, 1e-300)) + xlogy(h, h / np.maximum(k + h, 1e-300))
    odds = lambda x: counting.odds(count[use], shift[use] + x)[0]

    def by_counts(x: float) -> np.ndarray:
        at = odds(x) - lean[use]
        return _fair(best[use] - k[use] * log_expit(at) - h[use] * log_expit(-at), times[use])

    def fragments(x: float) -> np.ndarray:
        at = odds(x)
        return count[use] * np.exp(0.5 * (log_expit(at) + log_expit(-at)))

    o = counting.odds(count, shift + _typical(by_counts, fragments))[0] - lean
    own, here = np.zeros(count.size), (a.count / by_chance[0], b.count / by_chance[1], o + lean - np.log(by_chance[0] / by_chance[1]))
    less = (k * by_chance[1] / phi[1] + h * by_chance[0] / phi[0]) / np.maximum(k + h, 1e-300)
    if axes.any:
        still = _typical(lambda x: -0.5 * ((T[use] - np.tanh(0.5 * x)) / noise[use]) ** 2, fragments)
        own[use] = _straying(*(v[use] for v in (*here, T, noise)), still, rate[use])
    r = expit(o[use])
    finest = min(np.floor(-0.5 * np.log2(np.max((k + h)[use] * r * (1.0 - r)))), 1.0)          # what the best place could tell
    sizes = 2.0 ** np.arange(finest - 1.0, 3.5, 0.5)
    scales = 2.0 ** np.arange(finest, 2.0) if axes.any else np.zeros(0)          # without axes, no place follows them
    parts = np.array_split(use, use.size // 20000 + 1)
    with _single_thread_blas():
        seen = in_parallel(lambda i: _kinds(*(v[parts[i]] for v in (k, h, o, *here, less, times, T, noise, own)), still, scales, sizes), len(parts))
    shares = _shares(np.concatenate([s[0] for s in seen]))

    def judged(i):
        j, (like, follow, alone) = parts[i], seen[i]
        return _judge(_posterior(like, shares), times[j], here[2][j], own[j], by_units[:, j], follow, alone, chance[j], believe[:, j], variance[:, j], freedom)

    for j, (value, sign) in zip(parts, in_parallel(judged, len(parts))):
        ratio[j], doubt[j] = value, np.clip(1.0 - sign, 0.0, 1.0)
    return ratio, doubt


# ---- the table for the user ---------------------------------------------------------------------------------------------


def _fragments_in(dataset: ChromatinDataset, where: pd.DataFrame) -> sp.csr_matrix:
    """How many fragments of each cell (row) have a cut in each of these places (columns).

    Of fragments with the same start, end and cell one counts: the others are PCR duplicates.
    """
    chrom, start, end = (where[c].to_numpy() for c in ("chrom", "start", "end"))
    n_cells, lib = dataset.X_leaf.shape[0], get_native_lib()
    columns = [np.flatnonzero(chrom == name) for name in dataset.chroms] + [np.flatnonzero(~np.isin(chrom, dataset.chroms))]

    def of_chromosome(cid: int) -> sp.csr_matrix:
        own = columns[cid]
        counts = sp.csr_matrix((n_cells, own.size), dtype=np.float32)
        if cid == len(dataset.chroms) or own.size == 0:
            return counts
        fragments = np.array(read_chrom_shard(dataset.shard_dir, cid, len(dataset.chroms))[:, :3], dtype=np.int32, order="C", copy=True)
        fragments = _dedup_frags_96bit(fragments, lib)
        left, right, cell = fragments[:, 0], fragments[:, 1] - 1, fragments[:, 2]
        holding = _holding(start[own], end[own])
        for cut in (left, right):
            place, of = holding(cut)
            if cut is right:                                           # its left cut may lie in the same place
                new = left[of] < start[own][place]
                place, of = place[new], of[new]
            counts = counts + sp.csr_matrix((np.ones(of.size, dtype=np.float32), (cell[of], place)), shape=counts.shape)
        return counts

    counts = sp.hstack(in_parallel(of_chromosome, len(columns)), format="csr")
    counts.indices = np.concatenate(columns).astype(counts.indices.dtype)[counts.indices]          # back into the order of the places
    counts.has_sorted_indices = False
    return counts


def _holding(start: np.ndarray, end: np.ndarray) -> Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """For positions: the numbers of all intervals that hold them, and which position each of these belongs to."""
    edges = np.unique(np.concatenate([start, end]))                    # between two edges, all bases lie in the same intervals
    first = np.searchsorted(edges, start)
    size = np.searchsorted(edges, end) - first
    holds = sp.csr_matrix((np.ones(size.sum(), dtype=np.int8), (_ranges(first, size), np.repeat(np.arange(start.size), size))), shape=(edges.size, start.size))
    many = np.diff(holds.indptr)

    def holding(position: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        at = np.searchsorted(edges, position, side="right") - 1
        at, ok = np.maximum(at, 0), np.flatnonzero((at >= 0) & (many[at] > 0))
        return holds.indices[_ranges(holds.indptr[at[ok]], many[at[ok]])], np.repeat(ok, many[at[ok]])

    return holding


def _ranges(first: np.ndarray, size: np.ndarray) -> np.ndarray:
    """first[0], first[0] + 1, ... (size[0] numbers), then the same for first[1], and so on."""
    return np.repeat(first - np.cumsum(size) + size, size) + np.arange(size.sum())


def _places(dataset: ChromatinDataset, elements: Optional[pd.DataFrame]) -> Tuple[sp.csr_matrix, pd.DataFrame, np.ndarray]:
    """Counts of the cells at each place, where the places are, and their GC content.

    If places are given, the others that do not touch them follow, without a row in the table: they tell what is usual.
    """
    X, names = dataset.X_leaf, np.asarray(dataset.chroms, dtype=object)
    chrom, start, width, gc = dataset.leaf_chrom_idx, dataset.leaf_start_bp, dataset.leaf_width_bp, dataset.leaf_gc.astype(np.float64)
    if dataset.shard_dir is None:                                      # a matrix: its columns are the places
        if elements is None:
            return X.tocsr().astype(np.float32, copy=False), pd.DataFrame({"chrom": names[chrom], "start": start, "end": start + width}), gc
        where = _in_order(elements, names)
        M = _leaves_in(dataset, where)
        columns = pd.DataFrame({"chrom": names[chrom], "start": start, "end": start + width})
        rest = np.flatnonzero((np.diff(M.indptr) == 0) & ~_touch(columns, where))
        M = sp.hstack([M, sp.csr_matrix((np.ones(rest.size, dtype=np.float32), (rest, np.arange(rest.size))), shape=(X.shape[1], rest.size))], format="csr")
        counts = sp.vstack([part @ M for _, _, part in X.iter_row_chunks()], format="csr") if isinstance(X, CompactChromatinStore) else (X.tocsr() @ M).tocsr()
    else:
        rest = call_accessible_elements(dataset)
        rest = where = _in_order(rest[rest["significant"]], names)
        if elements is not None:
            where = _in_order(elements, names)
            rest = rest[~_touch(rest, where)]
            rest = pd.concat([where, rest], ignore_index=True)
        M, counts = _leaves_in(dataset, rest), _fragments_in(dataset, rest)
    total = np.asarray(M.T @ width).ravel()
    return counts.astype(np.float32, copy=False), where, np.where(total > 0, np.asarray(M.T @ (gc * width)).ravel() / np.maximum(total, 1), 0.5)


def _in_order(elements: pd.DataFrame, names: np.ndarray) -> pd.DataFrame:
    """chrom, start and end of the places, in the order of the chromosomes ``names``; those on others come last."""
    where = pd.DataFrame({"chrom": elements["chrom"].astype(str).to_numpy(dtype=object), "start": elements["start"].to_numpy(np.int64), "end": elements["end"].to_numpy(np.int64)})
    if (where["end"] <= where["start"]).any():
        raise ValueError("elements must end after they start.")
    rank = where["chrom"].map({name: c for c, name in enumerate(names)}).fillna(names.size).to_numpy(np.int64)
    return where.iloc[np.lexsort((where["start"].to_numpy(), rank))].reset_index(drop=True)


def _touch(these: pd.DataFrame, those: pd.DataFrame) -> np.ndarray:
    """Which of these places share a base with any of those? Both in order."""
    touch = np.zeros(len(these), dtype=bool)
    for name, own in these.groupby("chrom", sort=False).indices.items():
        other = those[those["chrom"] == name]
        if len(other):
            before = np.searchsorted(other["start"].to_numpy(), these["end"].to_numpy()[own])          # how many of those start before this one ends
            reach = np.concatenate([[-1], np.maximum.accumulate(other["end"].to_numpy())])
            touch[own] = reach[before] > these["start"].to_numpy()[own]
    return touch


def _leaves_in(dataset: ChromatinDataset, where: pd.DataFrame) -> sp.csr_matrix:
    """Leaves (rows) x places: a leaf belongs to the places that hold its middle; a place that holds no middle takes the leaves at its own."""
    start, end = dataset.leaf_start_bp, dataset.leaf_start_bp + dataset.leaf_width_bp
    leaf, place = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.int64)]
    for c, name in enumerate(dataset.chroms):
        own, leaves = np.flatnonzero((where["chrom"] == name).to_numpy()), np.flatnonzero(dataset.leaf_chrom_idx == c)
        if own.size == 0 or leaves.size == 0:
            continue
        s, e = where["start"].to_numpy()[own], where["end"].to_numpy()[own]
        hit, of = _holding(s, e)((start[leaves] + end[leaves]) // 2)
        narrow = np.setdiff1d(np.arange(own.size), hit)
        at, small = _holding(start[leaves], end[leaves])((s[narrow] + e[narrow]) // 2)
        leaf += [leaves[of], leaves[at]]
        place += [own[hit], own[narrow[small]]]
    leaf, place = np.concatenate(leaf), np.concatenate(place)
    return sp.csr_matrix((np.ones(leaf.size, dtype=np.float32), (leaf, place)), shape=(start.size, len(where)))


def differential_accessibility(
    dataset: ChromatinDataset,
    group_a: np.ndarray,
    group_b: Optional[np.ndarray] = None,
    donor_labels: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    *,
    elements: Optional[pd.DataFrame] = None,
    seed: int = 0,
    **former: object,
) -> pd.DataFrame:
    """Places whose accessibility differs between two groups of cells.

    Parameters
    ----------
    group_a, group_b : masks over the cells. ``group_b=None``: all cells that are not in A. A cell in both belongs to A.
    donor_labels : donor of each cell. With it, donors are what varies by chance: differences hold for donors like these. Needs
        two donors in each group. If some are in both groups, those in A only are used if there are others in B only, and the
        other way round. Without it, differences hold for the cells of this sample.
    elements : places to test (``chrom``, ``start``, ``end``), as few as you like. None: the open places of all cells together
        (``call_accessible_elements``), or the columns of a matrix that came without fragments. Those that do not touch the
        given ones are counted, too, since they tell what is usual, but not reported.
    seed : of the random directions from which the search for the main axes of the cells starts. It hardly changes the result.
    former : ``n_mirrors``, ``min_width_bp`` and ``max_width_bp`` of earlier versions; they have no effect.

    Returns
    -------
    One row per place: first the significant ones, the largest difference first. ``counts_a``, ``counts_b``: of all cells of the
    group. ``log2fc``: A over B against the place of the typical fragment, drawn toward what the place can show. ``lfsr``: a
    bound on the chance that the place does not differ or differs the other way, in which the other way counts twice.
    ``qvalue``: mean ``lfsr`` of this row and all surer ones, so ``qvalue <= alpha`` (``significant``) keeps the expected share
    of false calls below ``alpha``.
    """
    if unknown := set(former) - {"n_mirrors", "min_width_bp", "max_width_bp"}:
        raise TypeError(f"differential_accessibility() has no argument {sorted(unknown)[0]!r}.")
    if former:
        warnings.warn("n_mirrors, min_width_bp and max_width_bp have no effect since v0.16.0: places are given, not searched for.", FutureWarning, stacklevel=2)
    n_cells = dataset.X_leaf.shape[0]
    in_a = np.asarray(group_a, dtype=bool).ravel()
    in_b = ~in_a if group_b is None else np.asarray(group_b, dtype=bool).ravel()
    if in_a.size != n_cells or in_b.size != n_cells:
        raise ValueError(f"group_a and group_b must have one entry for each of the {n_cells} cells.")
    in_b = in_b & ~in_a
    unit = np.arange(n_cells)
    if donor_labels is not None:
        labels = np.asarray(donor_labels).ravel()
        if labels.size != n_cells:
            raise ValueError(f"donor_labels must have one entry for each of the {n_cells} cells.")
        if missing := np.count_nonzero(pd.isna(labels) & (in_a | in_b)):
            raise ValueError(f"donor_labels are missing for {missing} of the cells in A and B.")
        unit = np.unique(labels.astype(str), return_inverse=True)[1]
    counts, table, gc = _places(dataset, elements)
    counts.sum_duplicates()
    covered = np.asarray(counts.sum(1)).ravel() > 0
    a, b = in_a & covered, in_b & covered
    if len(table) == 0 or min(a.sum(), b.sum()) < 2:
        return pd.DataFrame(columns=DIFFERENCE_COLUMNS)
    if donor_labels is not None:
        n_donors = [np.unique(unit[c]).size for c in (a, b)]
        if min(n_donors) < 2:
            raise ValueError(f"donor_labels need at least two donors in each group, found {n_donors[0]} in A and {n_donors[1]} in B.")
    ratio, doubt = compare(counts, a, b, unit, gc, seed)

    ratio, doubt = ratio[: len(table)], np.round(doubt[: len(table)], 12)          # the given places, if there are others; equal places are equally sure
    in_order = np.sort(doubt)
    q = (np.cumsum(in_order) / np.arange(1, doubt.size + 1))[np.searchsorted(in_order, doubt, side="right") - 1]          # the mean over all that are at least as sure
    table["width_bp"], table["log2fc"] = table["end"] - table["start"], ratio / np.log(2.0)
    for name, cells in (("counts_a", a), ("counts_b", b)):
        table[name] = np.asarray(cells.astype(np.float64) @ counts).ravel()[: len(table)]
    table["lfsr"], table["qvalue"], table["significant"] = doubt, q, q <= alpha
    return table.loc[np.lexsort((-np.abs(ratio), q > alpha)), DIFFERENCE_COLUMNS].reset_index(drop=True)
