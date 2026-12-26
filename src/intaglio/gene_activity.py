"""Single-cell gene activity pooled along the neighbour graph of a fitted embedding, computed on request."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import numpy as np
import scipy.sparse as sp

N_NEIGHBORS = 15  # neighbours per cell: the default of fit_embedding()
N_STEPS = 4  # steps along the graph
_CELL_TILE, _WALK_TILE, _GENE_TILE = 4096, 256, 128  # work units: they set speed and memory, never a value


class _Pool:
    """Graph, depths and noise weights shared by every view of one matrix."""

    def __init__(self, counts: sp.spmatrix, depth: np.ndarray, knn: np.ndarray) -> None:
        self.n = int(counts.shape[0])
        self.Y = sp.csc_matrix(counts, dtype=np.float32)
        self.N = np.asarray(depth, dtype=np.float64).ravel()
        self.seen = self.N > 0.0
        self.n_seen = max(int(self.seen.sum()), 1)
        self.scale = float(self.N.sum()) / self.n_seen
        self.starts = range(0, self.n, _CELL_TILE)
        self.workers = int(os.environ.get("OMP_NUM_THREADS", "0") or 0) or os.cpu_count() or 1
        self.P = None
        if knn.shape[1] == 0:  # the model found no axis: all cells share one state
            return
        r, c = np.repeat(np.arange(self.n), knn.shape[1]), knn.ravel()
        keep = self.seen[r] & self.seen[c]  # cells without counts link nothing
        A = sp.csr_matrix((np.ones(int(keep.sum()), dtype=np.float32), (r[keep], c[keep])), shape=(self.n, self.n))
        A = (A + A.T + sp.identity(self.n, dtype=np.float32, format="csr")).tocsr()
        degree = np.asarray(A.sum(axis=1), dtype=np.float64).ravel()
        A.data /= np.repeat(degree, np.diff(A.indptr)).astype(np.float32)
        with ThreadPoolExecutor(self.workers) as ex:
            self.P = [A[a : a + _CELL_TILE] for a in self.starts]
            t = self.N[:, None]
            for _ in range(N_STEPS):
                t = self._step(ex, t)
            self.t = np.where(self.seen, t[:, 0], 1.0)
            self.w = self._noise_weights(ex, A, degree)

    def _step(self, ex: ThreadPoolExecutor, V: np.ndarray) -> np.ndarray:
        out = np.empty_like(V)

        def one(a: int) -> None:
            out[a : a + _CELL_TILE] = self.P[a // _CELL_TILE] @ V

        list(ex.map(one, self.starts))
        return out

    def _noise_weights(self, ex: ThreadPoolExecutor, A: sp.csr_matrix, degree: np.ndarray) -> np.ndarray:
        """Weight of each cell's squared residual in the counting noise of the pooled values.

        With U = P^4 / t, the noise of the pooled values is the mean over the cells i of sum_j U_ij^2 var_j, so cell j
        weighs c_j = sum_i U_ij^2. The walk is reversible (P^4_ij d_i = P^4_ji d_j), which gives c_j from row j alone.
        A cell's residual contains its own noise, reduced by its weight h in its own neighbourhood, and the noise of
        the others in it; ``f`` is the expected square of the residual in units of the cell's own noise.
        """
        N, t = self.N, self.t
        v = 1.0 / (degree * t) ** 2
        w = np.zeros(self.n)
        size = max(_WALK_TILE, self.n >> 12)  # at most 4,096 units: the work stays linear in the number of cells

        def one(a: int) -> None:
            R = A[a : a + size]
            for _ in range(N_STEPS - 1):
                R = R @ A
            i = slice(a, a + R.shape[0])
            h = R.diagonal(a) * N[i] / t[i]
            R.data *= R.data
            f = (1.0 - h) ** 2 + N[i] * (R @ N) / t[i] ** 2 - h * h
            c = degree[i] ** 2 * (R @ v)
            w[i] = np.divide(c, f, out=np.zeros(len(c)), where=self.seen[i] & (f > 0.0))

        list(ex.map(one, range(0, self.n, size)))
        return w / self.n_seen

    def columns(self, j: np.ndarray, reliability_only: bool = False) -> np.ndarray:
        """All cells x genes ``j`` (or only the reliability of each gene)."""
        if self.n == 0 or len(j) == 0:
            return np.zeros(len(j), dtype=np.float64) if reliability_only else np.empty((self.n, len(j)), dtype=np.float32)
        Y = self.Y[:, j].toarray(order="C")
        rate = Y[self.seen].sum(axis=0, dtype=np.float64) / max(float(self.N[self.seen].sum()), 1.0)
        if self.P is None:
            if reliability_only:
                return np.zeros(len(j))
            return np.broadcast_to((rate * self.scale).astype(np.float32), (self.n, len(j)))
        N, t, w = (v.astype(np.float32)[:, None] for v in (self.N, self.t, self.w))
        with ThreadPoolExecutor(self.workers) as ex:
            p = Y
            for _ in range(N_STEPS):
                p = self._step(ex, p)

            def pooled(a: int) -> np.ndarray:
                b = a + _CELL_TILE
                p[a:b] /= t[a:b]
                return (p[a:b] * self.seen[a:b, None]).sum(axis=0, dtype=np.float64)

            mean = sum(ex.map(pooled, self.starts)) / self.n_seen
            m = mean.astype(np.float32)

            def spread(a: int):
                b = a + _CELL_TILE
                d = (p[a:b] - m) * self.seen[a:b, None]
                e = Y[a:b] - N[a:b] * p[a:b]
                return np.sum(d * d, axis=0, dtype=np.float64), np.sum(w[a:b] * e * e, axis=0, dtype=np.float64)

            parts = list(ex.map(spread, self.starts))
            var, noise = sum(q[0] for q in parts) / self.n_seen, sum(q[1] for q in parts)
            r = np.maximum(0.0, 1.0 - np.divide(noise, var, out=np.ones_like(var), where=var > 0.0))
            if reliability_only:
                return r
            r32, s = r.astype(np.float32), np.float32(self.scale)

            def shrink(a: int) -> None:
                b = a + _CELL_TILE
                p[a:b] = (m + r32 * (p[a:b] - m)) * s

            list(ex.map(shrink, self.starts))
        p[~self.seen] = m * s
        return p


class GeneActivityMatrix:
    """Cells x genes activity, computed on request; indexes and converts like a SciPy sparse matrix.

    A value is the pooled counts of a cell's neighbourhood (four steps along the 15-nearest-neighbour graph of the
    fitted embedding) over its pooled depth, given at the mean depth of the dataset. Each gene's pattern over the
    cells is scaled by the share of its variance that is not counting noise, so a gene without biological variation
    comes out flat, and so does everything when the embedding found no structure.

    Only the graph and the raw sums stay in memory. Ask for the genes you need, ``A[:, j]`` or ``A[:, mask]``, or
    for all of them with ``A.toarray()``; a request for a few cells costs as much as one for every cell.
    ``ndarray @ A`` streams in gene blocks via ``__rmatmul__``, whereas ``scipy.sparse.spmatrix @ A`` densifies via
    ``toarray()``. Neighbouring cells share counts: use the counts themselves, not these scores, to test for differences.
    """

    ndim = 2
    dtype = np.dtype(np.float32)
    __array_priority__ = 1000.0  # let ``ndarray @ A`` reach __rmatmul__

    def __init__(self, counts: sp.spmatrix, depth: np.ndarray, knn: np.ndarray) -> None:
        self._pool = _Pool(counts, depth, knn)
        self._i: Optional[np.ndarray] = None  # None: every cell
        self._j = np.arange(counts.shape[1])

    @property
    def shape(self):
        return (self._pool.n if self._i is None else len(self._i), len(self._j))

    def __len__(self) -> int:
        return self.shape[0]

    def __repr__(self) -> str:
        return f"<GeneActivityMatrix {self.shape[0]} cells x {self.shape[1]} genes, float32, computed on request>"

    def __getitem__(self, key):
        rows, cols = key if isinstance(key, tuple) else (key, slice(None))
        i, j = np.arange(self.shape[0])[rows], np.arange(self.shape[1])[cols]
        if np.ndim(i) == 0 and np.ndim(j) == 0:
            return float(self[[i]][:, [j]].toarray()[0, 0])
        if max(np.ndim(i), np.ndim(j)) > 1 or not (isinstance(rows, slice) or isinstance(cols, slice) or 0 in (np.ndim(i), np.ndim(j))):
            raise IndexError("select cells and genes in two steps: A[cells][:, genes]")
        view = object.__new__(type(self))
        view._pool = self._pool
        i = np.atleast_1d(i)
        whole = isinstance(rows, slice) and rows == slice(None)
        view._i = self._i if whole else (i if self._i is None else self._i[i])
        view._j = self._j[np.atleast_1d(j)]
        return view

    def _blocks(self):
        for a in range(0, len(self._j), _GENE_TILE):
            B = self._pool.columns(self._j[a : a + _GENE_TILE])
            yield a, a + B.shape[1], (B if self._i is None else B[self._i])

    def toarray(self, order: Optional[str] = None, out: Optional[np.ndarray] = None) -> np.ndarray:
        """Dense float32 array; pass ``out`` (for example a ``numpy.memmap``) to fill your own."""
        out = np.empty(self.shape, dtype=np.float32, order=order or "C") if out is None else out
        if out.shape != self.shape:
            raise ValueError(f"out has shape {out.shape}, expected {self.shape}.")
        for a, b, B in self._blocks():
            out[:, a:b] = B
        return out

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        A = self.toarray()
        return A if dtype is None else A.astype(dtype, copy=False)

    def tocsr(self) -> sp.csr_matrix:
        return sp.csr_matrix(self.toarray())

    def tocsc(self) -> sp.csc_matrix:
        return sp.csc_matrix(self.toarray())

    @property
    def reliability(self) -> np.ndarray:
        """Share of each gene's variance over the cells that is not counting noise (0: the gene comes out flat)."""
        return np.concatenate(
            [self._pool.columns(self._j[a : a + _GENE_TILE], True) for a in range(0, len(self._j), _GENE_TILE)] or [np.zeros(0)]
        )

    def sum(self, axis: Optional[int] = None, dtype=None, out=None):  # NumPy passes dtype and out
        if axis not in (None, 0, 1, -1, -2):
            raise ValueError(f"Unsupported axis {axis}")
        by_cell = axis in (1, -1)
        S = np.zeros((self.shape[0], 1) if by_cell else (1, self.shape[1]))
        for a, b, B in self._blocks():
            if by_cell:
                S[:, 0] += B.sum(axis=1, dtype=np.float64)
            else:
                S[0, a:b] = B.sum(axis=0, dtype=np.float64)
        return _reduced(S.sum() if axis is None else S, dtype, out)

    def mean(self, axis: Optional[int] = None, dtype=None, out=None):
        n, g = self.shape
        return _reduced(self.sum(axis) / max(n * g if axis is None else n if axis in (0, -2) else g, 1), dtype, out)

    def __matmul__(self, other) -> np.ndarray:
        M = other.toarray() if sp.issparse(other) else np.asarray(other)
        if M.shape[0] != self.shape[1]:
            raise ValueError(f"shapes {self.shape} and {M.shape} not aligned")
        out = np.zeros((self.shape[0],) + M.shape[1:], dtype=np.float64)
        for a, b, B in self._blocks():
            out += B @ M[a:b]
        return out

    def __rmatmul__(self, other) -> np.ndarray:
        if np.shape(other)[-1] != self.shape[0]:
            raise ValueError(f"shapes {np.shape(other)} and {self.shape} not aligned")
        parts = [np.asarray(other @ B, dtype=np.float64) for _, _, B in self._blocks()]
        return np.concatenate(parts, axis=-1) if parts else np.zeros(np.shape(other)[:-1] + (0,))


def _reduced(S, dtype, out):
    S = np.asarray(S, dtype=dtype or np.float64)
    if out is not None:
        out[...] = S
        return out
    return S if S.ndim else S[()]


def fitted_neighbors(embedding, seen: Optional[np.ndarray] = None) -> np.ndarray:
    """The 15 nearest neighbours of every cell in a fitted embedding, nearest first.

    When ``seen`` is given and any cell has zero counts, neighbours are searched strictly among seen cells so empty
    cells placed at the embedding origin cannot steal neighbour slots from active cells on the unit sphere.
    """
    n = int(embedding.embedding.shape[0])
    if embedding.embedding.shape[1] == 0:
        return np.zeros((n, 0), dtype=np.int32)
    if seen is not None:
        seen_b = np.asarray(seen, dtype=bool).ravel()
        if not np.all(seen_b):
            idx = np.flatnonzero(seen_b)
            k = min(N_NEIGHBORS, max(int(idx.size) - 1, 0))
            out = np.zeros((n, k), dtype=np.int32)
            if k > 0:
                from .embedding import _find_euclidean_candidates

                out[idx] = idx[_find_euclidean_candidates(embedding.embedding[idx], k)]
            return out
    knn = embedding.knn_indices
    if knn is None or knn.shape[1] < min(N_NEIGHBORS, n - 1):
        from .embedding import _find_euclidean_candidates

        knn = _find_euclidean_candidates(embedding.embedding, N_NEIGHBORS)
    return knn[:, :N_NEIGHBORS]
