// INTAGLIO - Precompiled Zero-CuPy CUDA Driver Kernels (int64_t CSR/CSC pointers, --fmad=false).
using I = int;
using L = long long;
using V = unsigned int;
using U = unsigned long long;

template<class Word>
struct RuntimeCodec {
    using T = Word;
    I bits;
    Word mask;
    __device__ __forceinline__ RuntimeCodec(I b) : bits(b), mask((Word(1) << b) - Word(1)) {}
    __device__ __forceinline__ I index(Word w) const { return I(w & mask); }
    __device__ __forceinline__ V count(Word w) const { return V((w >> bits) & Word(0x00ffffffu)) + 1u; }
    __device__ __forceinline__ Word zip(I i, V c) const {
        return Word(V(i)) | (Word(c - 1u) << bits);
    }
};

static __device__ __forceinline__ float unit_val(V count, double inv_depth) {
    return float(double(count) * inv_depth);
}

static __device__ __forceinline__ float weight_val(V count, double inv_depth, float row_w, float col_w) {
    return unit_val(count, inv_depth) * (row_w * col_w);
}

// ---- Encode & parallel 32-row-bitmap CSC transpose (int64_t pointers) ----
template<class Word>
__device__ void encode_impl(
    I n, I p, I bx, L shift, const L *rp, const I *ix, const float *x, Word *y, I *df, U *bad
) {
    RuntimeCodec<Word> A(bx);
    I k = (L(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (k >= n) return;
    I lane = threadIdx.x % 32;
    for (L q = rp[k] + lane; q < rp[k + 1]; q += 32) {
        L z = q - shift;
        I j = ix[z];
        float v = x[z];
        if (j < 0 || j >= p || (q > rp[k] && ix[z - 1] >= j) || !(v >= 1.f && v <= 16777216.f && floorf(v) == v)) {
            atomicAdd(bad, 1ULL);
            continue;
        }
        Word a = A.zip(j, V(v));
        if (A.index(a) != j || A.count(a) != V(v)) {
            atomicAdd(bad, 1ULL);
            continue;
        }
        y[q] = a;
        atomicAdd(&df[j], 1);
    }
}

template<class Word>
__device__ void mark_impl(I n, I p, I bx, const L *r, const Word *v, V *maps) {
    RuntimeCodec<Word> A(bx);
    I k = (L(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (k >= n) return;
    I lane = threadIdx.x % 32;
    L off = L(k / 32) * p;
    V bit = V(1) << (k % 32);
    for (L q = r[k] + lane; q < r[k + 1]; q += 32) atomicOr(maps + off + A.index(v[q]), bit);
}

extern "C" __global__ void prefix(I blocks, I p, const V *maps, L *positions, L *next) {
    L j = L(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= p) return;
    L h = next[j];
    for (I b = 0; b < blocks; ++b) {
        L k = L(b) * p + j;
        positions[k] = h;
        h += __popc(maps[k]);
    }
    next[j] = h;
}

template<class WordA, class WordB>
__device__ void populate_impl(I n, I p, I bx, I by, I start, const L *r, const WordA *v, const V *maps, const L *positions, WordB *y) {
    RuntimeCodec<WordA> A(bx);
    RuntimeCodec<WordB> B(by);
    I k = (L(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (k >= n) return;
    I lane = threadIdx.x % 32;
    L off = L(k / 32) * p;
    V below = (V(1) << (k % 32)) - 1u;
    for (L q = r[k] + lane; q < r[k + 1]; q += 32) {
        WordA u = v[q];
        L h = off + A.index(u);
        L t = positions[h] + __popc(maps[h] & below);
        y[t] = B.zip(start + k, A.count(u));
    }
}

// ---- Exact sparse column-pair dot products <C[fu], C[fv]> for deterministic Block-QVE ----
template<class WordB>
__device__ void block_pair_dots_impl(
    L n_pairs, I by, const I *pair_u, const I *pair_v,
    const L *cp, const WordB *tape, const double *depth,
    const float *a, const float *b, double *out_dots
) {
    RuntimeCodec<WordB> B(by);
    L tid = L(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= n_pairs) return;
    I fu = pair_u[tid], fv = pair_v[tid];
    L pa = cp[fu], a1 = cp[fu + 1];
    L pb = cp[fv], b1 = cp[fv + 1];
    float bu = b[fu], bv = b[fv];
    double dot = 0.0;
    while (pa < a1 && pb < b1) {
        WordB wa = tape[pa], wb = tape[pb];
        I ia = B.index(wa), ib = B.index(wb);
        if (ia == ib) {
            double xa = double(weight_val(B.count(wa), depth[ia], a[ia], bu));
            double xb = double(weight_val(B.count(wb), depth[ib], a[ib], bv));
            dot += xa * xb;
            ++pa; ++pb;
        } else if (ia < ib) {
            ++pa;
        } else {
            ++pb;
        }
    }
    out_dots[tid] = dot;
}

// ---- SpMM (k=1, k=8) & slab unpack ----
template<class Word, bool Rev, int D>
__device__ void multiply_impl(
    I n, I bits, const L *ptr, const Word *tape, const double *depth,
    const float *a, const float *b, const double *x, double *y
) {
    RuntimeCodec<Word> cd(bits);
    I r = (L(blockDim.x) * blockIdx.x + threadIdx.x) / 32;
    if (r >= n) return;
    I lane = threadIdx.x % 32;
    double u[D] = {};
    for (L k = ptr[r] + lane; k < ptr[r + 1]; k += 32) {
        Word w = tape[k];
        I j = cd.index(w);
        I row = Rev ? j : r;
        I col = Rev ? r : j;
        double q = double(weight_val(cd.count(w), depth[row], a[row], b[col]));
        const double *v = x + L(D) * j;
        #pragma unroll
        for (I s = 0; s < D; ++s) {
            u[s] += q * v[s];
        }
    }
    #pragma unroll
    for (int t = 16; t > 0; t /= 2) {
        #pragma unroll
        for (I s = 0; s < D; ++s) u[s] += __shfl_down_sync(0xffffffff, u[s], t);
    }
    if (!lane) {
        #pragma unroll
        for (I s = 0; s < D; ++s) y[L(D) * r + s] = u[s];
    }
}

template<class Word, bool Rev>
__device__ void unpack_impl(
    I nr, I bits, const L *r, const Word *y, const double *depth,
    const float *a, const float *b, const I *sel, const L *rp, I *jout, float *out
) {
    RuntimeCodec<Word> cd(bits);
    I h = blockIdx.x;
    if (h >= nr) return;
    I i = sel[h];
    L base = rp[h];
    for (L k = r[i] + threadIdx.x; k < r[i + 1]; k += blockDim.x) {
        Word e = y[k];
        I j = cd.index(e);
        I row = Rev ? j : i;
        I col = Rev ? i : j;
        L t = base + (k - r[i]);
        jout[t] = j;
        out[t] = weight_val(cd.count(e), depth[row], a[row], b[col]);
    }
}

struct PosSum {
    double sum, err;
    __device__ __forceinline__ void add(double x) {
        double t = sum + x;
        err += (fabs(sum) >= fabs(x)) ? ((sum - t) + x) : ((x - t) + sum);
        sum = t;
    }
    __device__ __forceinline__ double val() const { return sum + err; }
};

template<class Word, bool Rev>
struct EncodedOps {
    RuntimeCodec<Word> cd;
    const L *r;
    const Word *x;
    const double *rat;
    const float *a, *b;
    __device__ __forceinline__ double load(I i, L k, I &j) const {
        Word y = x[k];
        j = cd.index(y);
        I h = Rev ? j : i;
        I t = Rev ? i : j;
        return double(weight_val(cd.count(y), rat[h], a[h], b[t]));
    }
    __device__ void moments(I n, double *m2, double *m4, double *pairs) const {
        L iz = L(blockIdx.x) * blockDim.x + threadIdx.x;
        if (iz >= n) return;
        I i = I(iz), t = 0, count = 0;
        double z = 0.0, h = 0.0;
        PosSum S{0.0, 0.0}, Bacc{0.0, 0.0};
        for (L k = r[i]; k < r[i + 1]; ++k) {
            double y = load(i, k, t);
            double s = y * y;
            z += s;
            h += s * s;
            if (pairs) {
                Bacc.add(s * S.val());
                S.add(s);
                count += (s > 0.0);
            }
        }
        m2[i] = z;
        m4[i] = h;
        if (pairs) {
            double v = 2.0 * Bacc.val();
            pairs[i] = (isfinite(z + v) && (count >= 2) == (v > 0.0) && (count > 0) == (z > 0.0)) ? v : -1.0;
        }
    }
    __device__ void sums(I n, const double *col, double *u, double *v) const {
        I i = (L(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
        if (i >= n) return;
        I lane = threadIdx.x % 32;
        double z = 0.0, h = 0.0;
        for (L k = r[i] + lane; k < r[i + 1]; k += 32) {
            I t = 0;
            double y = load(i, k, t);
            z += y;
            h += y * y * col[t];
        }
        for (I l = 16; l > 0; l /= 2) {
            z += __shfl_down_sync(0xffffffff, z, l);
            h += __shfl_down_sync(0xffffffff, h, l);
        }
        if (!lane) { u[i] = z; v[i] = h; }
    }
    __device__ void scaled(I n, I w, const double *Y, double *O) const {
        L i = L(blockIdx.x) * blockDim.y + threadIdx.y;
        L t = L(blockIdx.y) * blockDim.x + threadIdx.x;
        if (i >= n || t >= w) return;
        double z = 0.0;
        for (L k = r[i]; k < r[i + 1]; ++k) {
            I j = 0;
            double v = load(I(i), k, j);
            z += v * Y[L(j) * w + t];
        }
        O[i * w + t] = z;
    }
    __device__ void grouped(I n, I w, const I *g, const double *v, double *y) const {
        L iz = L(blockIdx.x) * blockDim.x + threadIdx.x;
        if (iz >= n) return;
        I i = I(iz);
        for (L k = r[i]; k < r[i + 1]; ++k) {
            I j = 0;
            double q = load(i, k, j);
            y[L(i) * w + g[j]] += q * v[j];
        }
    }
};

template<class WordB>
__device__ void opk_load_impl(
    I m, I d, I b, I by, const L *ptr, const WordB *rec, const double *inv, const I *ids, const double *Z,
    double *sum, double *sq, L *nnz, double *W, double *batch
) {
    RuntimeCodec<WordB> B(by);
    I i = (L(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    I q = blockIdx.y * 32 + (threadIdx.x % 32);
    if (i >= m || q >= d) return;
    double a = 0.0, h = 0.0, z = 0.0;
    L p0 = ptr[i], p1 = ptr[i + 1];
    for (L k = p0; k < p1; ++k) {
        WordB w = rec[k];
        I r = B.index(w);
        double v = double(B.count(w)) * inv[r];
        z += v * Z[L(r) * d + q];
        if (!q) {
            a += v;
            h += v * v;
            if (b > 1) batch[L(ids[r]) * m + i] += v;
        }
    }
    W[L(i) * d + q] = z;
    if (!q) {
        sum[i] = a;
        sq[i] = h;
        nnz[i] = p1 - p0;
    }
}

template<class WordA>
__device__ void opk_predict_impl(
    I n, I d, I bx, const L *ptr, const WordA *rec, const double *inv,
    const double *W, const double *mean, const double *scale, const double *Z, double *out
) {
    RuntimeCodec<WordA> A(bx);
    I i = (L(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    I q = blockIdx.y * 32 + (threadIdx.x % 32);
    if (i >= n || q >= d) return;
    double a = 0.0, s = 0.0, r_inv = inv[i];
    for (L k = ptr[i]; k < ptr[i + 1]; ++k) {
        WordA w = rec[k];
        I j = A.index(w);
        double v = double(A.count(w)) * r_inv;
        a += v * W[L(j) * d + q];
        s += v * v * scale[j];
    }
    out[L(i) * d + q] = (a - mean[q]) - s * Z[L(i) * d + q];
}

// ---- Concrete C-linkage instantiations for u4 (V) and u8 (U) ----
#define DECL_WORD_SUITE(SFX, W) \
extern "C" __global__ void encode_##SFX(I n, I p, I bx, L sh, const L *rp, const I *ix, const float *x, W *y, I *df, U *bad) { encode_impl<W>(n, p, bx, sh, rp, ix, x, y, df, bad); } \
extern "C" __global__ void mark_##SFX(I n, I p, I bx, const L *r, const W *v, V *maps) { mark_impl<W>(n, p, bx, r, v, maps); } \
extern "C" __global__ void block_pair_dots_##SFX(L np, I by, const I *pu, const I *pv, const L *cp, const W *tp, const double *dp, const float *a, const float *b, double *o) { block_pair_dots_impl<W>(np, by, pu, pv, cp, tp, dp, a, b, o); } \
extern "C" __global__ void left1_##SFX(I n, I b, const L *p, const W *t, const double *d, const float *a, const float *c, const double *x, double *y) { multiply_impl<W, false, 1>(n, b, p, t, d, a, c, x, y); } \
extern "C" __global__ void right1_##SFX(I n, I b, const L *p, const W *t, const double *d, const float *a, const float *c, const double *x, double *y) { multiply_impl<W, true, 1>(n, b, p, t, d, a, c, x, y); } \
extern "C" __global__ void left8_##SFX(I n, I b, const L *p, const W *t, const double *d, const float *a, const float *c, const double *x, double *y) { multiply_impl<W, false, 8>(n, b, p, t, d, a, c, x, y); } \
extern "C" __global__ void right8_##SFX(I n, I b, const L *p, const W *t, const double *d, const float *a, const float *c, const double *x, double *y) { multiply_impl<W, true, 8>(n, b, p, t, d, a, c, x, y); } \
extern "C" __global__ void extract_A_##SFX(I nr, I b, const L *r, const W *y, const double *d, const float *a, const float *c, const I *sel, const L *rp, I *jo, float *o) { unpack_impl<W, false>(nr, b, r, y, d, a, c, sel, rp, jo, o); } \
extern "C" __global__ void extract_B_##SFX(I nr, I b, const L *r, const W *y, const double *d, const float *a, const float *c, const I *sel, const L *rp, I *jo, float *o) { unpack_impl<W, true>(nr, b, r, y, d, a, c, sel, rp, jo, o); } \
extern "C" __global__ void moments_A_##SFX(I n, I b, const L *r, const W *x, const double *rat, const float *a, const float *c, double *u, double *v, double *w) { EncodedOps<W, false>{RuntimeCodec<W>(b), r, x, rat, a, c}.moments(n, u, v, w); } \
extern "C" __global__ void sums_A_##SFX(I n, I b, const L *r, const W *x, const double *rat, const float *a, const float *c, const double *y, double *u, double *v) { EncodedOps<W, false>{RuntimeCodec<W>(b), r, x, rat, a, c}.sums(n, y, u, v); } \
extern "C" __global__ void scaled_A_##SFX(I n, I b, const L *r, const W *x, const double *rat, const float *a, const float *c, I w, const double *y, double *o) { EncodedOps<W, false>{RuntimeCodec<W>(b), r, x, rat, a, c}.scaled(n, w, y, o); } \
extern "C" __global__ void grouped_A_##SFX(I n, I b, const L *r, const W *x, const double *rat, const float *a, const float *c, I w, const I *g, const double *y, double *o) { EncodedOps<W, false>{RuntimeCodec<W>(b), r, x, rat, a, c}.grouped(n, w, g, y, o); } \
extern "C" __global__ void moments_B_##SFX(I n, I b, const L *r, const W *x, const double *rat, const float *a, const float *c, double *u, double *v, double *w) { EncodedOps<W, true>{RuntimeCodec<W>(b), r, x, rat, a, c}.moments(n, u, v, w); } \
extern "C" __global__ void sums_B_##SFX(I n, I b, const L *r, const W *x, const double *rat, const float *a, const float *c, const double *y, double *u, double *v) { EncodedOps<W, true>{RuntimeCodec<W>(b), r, x, rat, a, c}.sums(n, y, u, v); } \
extern "C" __global__ void scaled_B_##SFX(I n, I b, const L *r, const W *x, const double *rat, const float *a, const float *c, I w, const double *y, double *o) { EncodedOps<W, true>{RuntimeCodec<W>(b), r, x, rat, a, c}.scaled(n, w, y, o); } \
extern "C" __global__ void grouped_B_##SFX(I n, I b, const L *r, const W *x, const double *rat, const float *a, const float *c, I w, const I *g, const double *y, double *o) { EncodedOps<W, true>{RuntimeCodec<W>(b), r, x, rat, a, c}.grouped(n, w, g, y, o); } \
extern "C" __global__ void opk_load_##SFX(I m, I d, I b, I by, const L *ptr, const W *rec, const double *inv, const I *ids, const double *Z, double *sum, double *sq, L *nnz, double *Wout, double *batch) { opk_load_impl<W>(m, d, b, by, ptr, rec, inv, ids, Z, sum, sq, nnz, Wout, batch); } \
extern "C" __global__ void opk_predict_##SFX(I n, I d, I bx, const L *ptr, const W *rec, const double *inv, const double *Wmat, const double *mean, const double *scale, const double *Z, double *out) { opk_predict_impl<W>(n, d, bx, ptr, rec, inv, Wmat, mean, scale, Z, out); }

DECL_WORD_SUITE(u4, V)
DECL_WORD_SUITE(u8, U)

extern "C" __global__ void populate_u4_u4(I n, I p, I bx, I by, I s, const L *r, const V *v, const V *m, const L *pos, V *y) { populate_impl<V, V>(n, p, bx, by, s, r, v, m, pos, y); }
extern "C" __global__ void populate_u4_u8(I n, I p, I bx, I by, I s, const L *r, const V *v, const V *m, const L *pos, U *y) { populate_impl<V, U>(n, p, bx, by, s, r, v, m, pos, y); }
extern "C" __global__ void populate_u8_u4(I n, I p, I bx, I by, I s, const L *r, const U *v, const V *m, const L *pos, V *y) { populate_impl<U, V>(n, p, bx, by, s, r, v, m, pos, y); }
extern "C" __global__ void populate_u8_u8(I n, I p, I bx, I by, I s, const L *r, const U *v, const V *m, const L *pos, U *y) { populate_impl<U, U>(n, p, bx, by, s, r, v, m, pos, y); }
