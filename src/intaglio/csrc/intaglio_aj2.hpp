// INTAGLIO v0.14.7 — Active Spectral Core C++20 Kernels (int64_t CSR indptr, IEEE-754 float64, portable OpenMP/non-OpenMP/Win32).
#pragma once
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace intaglio_aj2_detail {
using I = std::int32_t;
using L = std::int64_t;
using U = std::uint64_t;
inline int aj2_omp_max_threads() {
#ifdef _OPENMP
    return std::max(1, omp_get_max_threads());
#else
    return 1;
#endif
}
inline int aj2_omp_num_threads() {
#ifdef _OPENMP
    return std::max(1, omp_get_num_threads());
#else
    return 1;
#endif
}
inline int aj2_omp_thread_num() {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}
inline int aj2_boundary64(int n, const L *rp, int t, int nt) {
    if (t == 0) return 0;
    if (t == nt) return n;
#ifdef __SIZEOF_INT128__
    const L target = static_cast<L>((static_cast<unsigned __int128>(rp[n]) * static_cast<unsigned __int128>(t)) / static_cast<unsigned __int128>(nt));
#else
    const L target = (rp[n] / nt) * t + ((rp[n] % nt) * t) / nt;
#endif
    return int(std::lower_bound(rp, rp + n + 1, target) - rp);
}
}  // namespace intaglio_aj2_detail


// ---- ajcore.cpp ----
namespace intaglio_aj2_ns_1 {
using namespace intaglio_aj2_detail;
extern "C" void intaglio_aj2_content(I n, const L *off, const I *idx, const float *x,
                       const I *rank, U *result) {
    constexpr U A = 0x9E3779B97F4A7C15ULL, B = 0xBF58476D1CE4E5B9ULL, C = 0x94D049BB133111EBULL;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (I i = 0; i < n; i++) {
        const L first = off[i], last = off[i + 1]; U h = 0;
#ifdef _OPENMP
        #pragma omp simd reduction(+:h)
#endif
        for (L j = first; j < last; j++) {
            U a = U(rank[idx[j]]) * A, b = U(std::nearbyint(double(x[j]) * 1024.)) * B;
            U z = a ^ b; h += (z ^ (z >> 30)) * C;
        }
        h ^= U(last - first) * A; h = (h ^ (h >> 30)) * B; h = (h ^ (h >> 27)) * C; result[i] = h ^ (h >> 31);
    }
}

extern "C" void intaglio_aj2_odds(I p, double z, const double *a, double *out) {
    std::vector<double> tmp(L(2) * aj2_omp_max_threads(), 0.);
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        I t = aj2_omp_thread_num(); double f = 0., df = 0.;
        I nt = aj2_omp_num_threads(); I lo = I(L(p) * t / nt), hi = I(L(p) * (t + 1) / nt);
#ifdef _OPENMP
        #pragma omp simd reduction(+:f,df)
#endif
        for (I i = lo; i < hi; i++) {
            double x = z * a[i], v = x / (1. - x); f += v * v; df += v * v * v;
        }
        tmp[2 * t] = f; tmp[2 * t + 1] = df;
    }
    double f = 0., df = 0.; for (size_t t = 0; t < tmp.size(); t += 2) { f += tmp[t]; df += tmp[t + 1]; }
    out[0] = f; out[1] = df;
}
}  // namespace intaglio_aj2_ns_1


// ---- aulevels.cpp ----
namespace intaglio_aj2_ns_2 {
using namespace intaglio_aj2_detail;
constexpr double eps = std::numeric_limits<double>::epsilon();

extern "C" void intaglio_aj2_poisson(int n, int p, int m, int response, const double *u,
                 const double *v, const double *weights, const double *G, double *out, double *err) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic)
#endif
    for (int i = 0; i < n; i++) {
        double *r = out + L(i) * (response ? p : m); double worst = 0.;
        for (int j = 0; j < p; j++) {
            double x = u[i] * v[j]; double weight = weights[j], total = 0., pred = 0.;
            if (x > m && m * std::log(x / m) + m - x < 2. * std::log(eps)) {
                if (response) r[j] = G[m]; else r[m - 1] += weight;
                continue;
            }
            L mode = L(x);
            double h = mode ? std::exp(mode * std::log(x) - x - std::lgamma(mode + 1.)) : std::exp(-x);
            auto add = [&](L t, double value) {
                total += value;
                if (t) { int k = int(std::min(t, L(m))); if (response) pred += value * G[k]; else r[k - 1] += value * weight; }
            };
            add(mode, h); double z = h;
            for (L k = mode; k > 0;) {
                z *= k / x; --k; add(k, z);
                if (k && z * k / (x - k) < eps * eps * h) break;
            }
            z = h;
            for (L k = mode;;) {
                z *= x / (++k); add(k, z);
                if (z * x / (k + 1. - x) < eps * eps * h) break;
            }
            worst = std::max(worst, std::abs(1. - total));
            if (response) r[j] = pred;
        }
        err[i] = worst;
    }
}

extern "C" void intaglio_aj2_transfer(int n, int levels, int m, int response, const double *t,
                  const double *freq, const double *G, double *out, double *err) {
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        std::vector<double> b(m + 1);
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int i = 0; i < n; i++) {
            double *row = out + L(i) * (response ? levels : m); std::fill(b.begin(), b.end(), 0.); b[0] = 1.;
            double p = t[i], q = 1. - p;
            for (int k = 1; k <= levels; k++) {
                double e = 0.; int mx = std::min(k, m);
                if (k >= m) b[m] += p * b[m - 1];
                for (int l = std::min(m - 1, k); l >= 1; l--) b[l] = p * b[l - 1] + q * b[l];
                b[0] *= q;
                if (response) {
#ifdef _OPENMP
                    #pragma omp simd reduction(+:e)
#endif
                    for (int l = 1; l <= mx; l++) e += b[l] * G[l];
                    row[k - 1] = e;
                } else {
#ifdef _OPENMP
                    #pragma omp simd
#endif
                    for (int l = 1; l <= mx; l++) row[l - 1] += b[l] * freq[k - 1];
                }
            }
            double tot = 0.; for (double h : b) tot += h; err[i] = std::abs(1. - tot);
        }
    }
}
}  // namespace intaglio_aj2_ns_2


// ---- bppair.cpp ----
namespace intaglio_aj2_ns_4 {
using namespace intaglio_aj2_detail;
struct pos {
    double sum = 0., err = 0.;
    void add(double value) {
        const double total = sum + value;
        err += sum >= value ? (sum - total) + value : (value - total) + sum;
        sum = total;
    }
    double get() const { return sum + err; }
};
extern "C" I intaglio_aj2_bp_pairs(I p, const L* ptr, const float* data, double* mass, double* pair) {
    I failure = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(|:failure)
#endif
    for (I j = 0; j < p; j++) {
        pos a, b; double m = 0.; L positive = 0;
        for (L k = ptr[j]; k < ptr[j + 1]; k++) {
            const double y = data[k], u = y * y;
            m += u; b.add(u * a.get()); a.add(u); positive += u > 0.;
        }
        mass[j] = m; pair[j] = 2. * b.get();
        failure |= (positive >= 2) != (pair[j] > 0.) || (positive > 0) != (m > 0.) || !std::isfinite(m + pair[j]);
    }
    return failure;
}
}  // namespace intaglio_aj2_ns_4


// ---- eprimitive.cpp ----
namespace intaglio_aj2_ns_5 {
using namespace intaglio_aj2_detail;

extern "C" I intaglio_aj2_factors(I n, I p, const L *rp, const I *ri, const L *cp, const I *ci, I *out, L *stats) {
    if (L(n) + p > std::numeric_limits<I>::max() || rp[n] != cp[p]) return -1;
    const I N = n + p;
    std::vector<I> index(N, -1), low(N), up(N, -1), visit; visit.reserve(N);
    std::vector<L> next(N);
    I t = 0; L bridges = 0; I components = 0;
    for (I root = 0; root < n; ++root) {
        if (index[root] >= 0) continue;
        ++components; I v = root; index[v] = low[v] = t++; next[v] = rp[v]; visit.push_back(v);
        while (v >= 0) {
            const bool row = v < n; L stop = row ? rp[v + 1] : cp[v - n + 1];
            if (next[v] < stop) {
                const L e = next[v]++; I u = row ? n + ri[e] : ci[e];
                if (row && cp[u - n + 1] - cp[u - n] == 1) { ++bridges; continue; }
                if (u == up[v]) continue;
                if (index[u] < 0) {
                    up[u] = v; index[u] = low[u] = t++; next[u] = row ? cp[u - n] : rp[u];
                    visit.push_back(u); v = u;
                } else low[v] = std::min(low[v], index[u]);
            } else {
                I parent = up[v];
                if (parent >= 0) {
                    low[parent] = std::min(low[parent], low[v]);
                    if (low[v] > index[parent]) { ++bridges; up[v] = -1; }
                }
                v = parent;
            }
        }
    }
    for (I v : visit) low[v] = up[v] < 0 ? v : low[up[v]];
    for (I v = 0; v < n; ++v) out[v] = low[v];
    stats[0] = bridges; stats[1] = t; stats[2] = components;
    return 0;
}

extern "C" void intaglio_aj2_units(I n, const L *rp, float *x) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (I i = 0; i < n; ++i) {
        L a = rp[i], b = rp[i + 1]; double d = 0.;
        for (L k = a; k < b; ++k) d += x[k];
        if (d > 0.) { double s = double(b - a) / d; for (L k = a; k < b; ++k) x[k] = float(s * x[k]); }
    }
}

extern "C" void intaglio_aj2_multiply(I n, I r, const L* ptr, const I* idx, const float *x, const double *a, double *b) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 256)
#endif
    for (I i = 0; i < n; ++i) {
        double *z = b + L(i) * r; std::fill(z, z + r, 0.);
        for (L h = ptr[i]; h < ptr[i + 1]; ++h) {
            const double *v = a + L(idx[h]) * r; double s = x[h];
#ifdef _OPENMP
            #pragma omp simd
#endif
            for (I j = 0; j < r; ++j) z[j] += s * v[j];
        }
    }
}

template<class Ind>
static void many_impl(I n, I p, const L* ptr, const Ind* idx, const float *x,
                      const double *v, const double *w2, double *tmp, double *result) {
    constexpr I r = 64 / sizeof(double);
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        I t = aj2_omp_thread_num(), nt = aj2_omp_num_threads();
        double *y = tmp + L(t) * n * r; std::fill(y, y + L(n) * r, 0.);
        I beg = aj2_boundary64(p, ptr, t, nt), end = aj2_boundary64(p, ptr, t + 1, nt);
        for (I j = beg; j < end; ++j) {
            double s[r] = {};
            for (L k = ptr[j]; k < ptr[j + 1]; ++k) {
                const double *a = v + L(idx[k]) * r; double w = x[k];
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (I q = 0; q < r; ++q) s[q] += w * a[q];
            }
            if (w2 != nullptr) {
                const double wj = w2[j];
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (I q = 0; q < r; ++q) s[q] *= wj;
            }
            for (L k = ptr[j]; k < ptr[j + 1]; ++k) {
                double *z = y + L(idx[k]) * r; double w = x[k];
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (I q = 0; q < r; ++q) z[q] += w * s[q];
            }
        }
#ifdef _OPENMP
        #pragma omp barrier
        #pragma omp for schedule(static)
#endif
        for (L j = 0; j < L(n) * r; ++j) { double u = 0.; for (I k = 0; k < nt; ++k) u += tmp[L(k) * n * r + j]; result[j] = u; }
    }
}

extern "C" void intaglio_aj2_many(I n, I p, I ind_bytes, const L* ptr, const void* idx, const float *x,
                                  const double *v, const double *w2, double *tmp, double *result) {
    if (ind_bytes == 2) many_impl<uint16_t>(n, p, ptr, reinterpret_cast<const uint16_t*>(idx), x, v, w2, tmp, result);
    else many_impl<I>(n, p, ptr, reinterpret_cast<const I*>(idx), x, v, w2, tmp, result);
}

extern "C" I intaglio_aj2_threads() { return aj2_omp_max_threads(); }
}  // namespace intaglio_aj2_ns_5


// ---- gprofile.cpp ----
namespace intaglio_aj2_ns_6 {
using namespace intaglio_aj2_detail;

static double explicit_product(I i, I p, I rank, const L* ptr, const I* idx,
              const float* Y, const double* J, const double* H, const double* x) {
    const double *u = J + L(i) * rank; L k = ptr[i], last = ptr[i + 1]; double sum = 0., c = 0.;
    for (I j = 0; j < p; ++j) {
        const double *h = H + L(j) * rank;
        double f = 0.;
#ifdef _OPENMP
        #pragma omp simd reduction(+:f)
#endif
        for (I q = 0; q < rank; ++q) f += u[q] * h[q];
        double d = (k < last && idx[k] == j ? double(Y[k++]) : 0.) - f;
        double add = d * d * (x ? x[j] : 1.) - c, now = sum + add; c = (now - sum) - add; sum = now;
    }
    return sum;
}

static bool uncertain(double e, double b, double length) {
    constexpr double eps = std::numeric_limits<double>::epsilon();
    double u = length * eps;
    return !(e >= 0.) || (b > 0. && (u * (2. * e + 8. * b) >= std::sqrt(eps) * (1. - u) * e));
}

extern "C" L intaglio_aj2_refresh(I n, I p, I rank, const L *ptr, const I *idx, const float* Y,
                     const double* J, const double* H, const double *diag, double* out) {
    L total = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(+:total)
#endif
    for (I i = 0; i < n; i++) {
        const double *u = J + L(i) * rank; double mixed = 0.;
#ifdef _OPENMP
        #pragma omp simd reduction(+:mixed)
#endif
        for (I q = 0; q < rank; q++) mixed += std::abs(u[q]) * diag[q];
        if (uncertain(out[i], mixed * mixed, double(p) + 2. * rank + 4.)) {
            out[i] = explicit_product(i, p, rank, ptr, idx, Y, J, H, nullptr); total++;
        }
    }
    return total;
}
}  // namespace intaglio_aj2_ns_6


// ---- sparse.cpp ----
namespace intaglio_aj2_ns_7 {
using namespace intaglio_aj2_detail;

extern "C" void intaglio_aj2_m24(int p, const L *cp, const float *cx, double *s2, double *s4) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int j = 0; j < p; ++j) {
        double a = 0, b = 0;
        for (L k = cp[j]; k < cp[j + 1]; ++k) { double v = (double)cx[k] * cx[k]; a += v; b += v * v; }
        s2[j] = a; s4[j] = b;
    }
}

extern "C" void intaglio_aj2_rowweight(int n, const L *rp, const int *ri, float *rx, const float *rw, const float *cw) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        const float v = rw[i];
        for (L k = rp[i]; k < rp[i + 1]; ++k) rx[k] *= v * cw[ri[k]];
    }
}

extern "C" void intaglio_aj2_transpose(int n, int p, const L *rp, const int *ri, const float *rx, L *cp, int *ci, float *cx) {
    if (p <= 0) { if (cp != nullptr) cp[0] = 0; return; }
    if (n <= 0) { std::fill(cp, cp + p + 1, L(0)); return; }
    std::vector<L> scratch(static_cast<size_t>(aj2_omp_max_threads()) * static_cast<size_t>(p), 0);
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        int nt = aj2_omp_num_threads(), t = aj2_omp_thread_num();
        int beg = aj2_boundary64(n, rp, t, nt), end = aj2_boundary64(n, rp, t + 1, nt);
        L *my = &scratch[static_cast<size_t>(t) * static_cast<size_t>(p)];
        for (L a = rp[beg]; a < rp[end]; ++a) my[ri[a]]++;
#ifdef _OPENMP
        #pragma omp barrier
        #pragma omp for schedule(static)
#endif
        for (int j = 0; j < p; ++j) {
            L c = 0;
            for (int h = 0; h < nt; ++h) { L& s = scratch[static_cast<size_t>(h) * static_cast<size_t>(p) + j]; L v = s; s = c; c += v; }
            cp[j + 1] = c;
        }
#ifdef _OPENMP
        #pragma omp single
#endif
        { cp[0] = 0; for (int j = 0; j < p; ++j) cp[j + 1] += cp[j]; }
        for (int j = 0; j < p; ++j) my[j] += cp[j];
        for (int i = beg; i < end; ++i) for (L a = rp[i]; a < rp[i + 1]; ++a) {
            L k = my[ri[a]]++; ci[k] = i; cx[k] = rx[a];
        }
    }
}

extern "C" void intaglio_aj2_rowsums(int n, const L *rp, const int *ri, const float *rx, const double *w2, double *s1, double *s2) {
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        int nt = aj2_omp_num_threads(), t = aj2_omp_thread_num();
        int beg = aj2_boundary64(n, rp, t, nt), end = aj2_boundary64(n, rp, t + 1, nt);
        for (int i = beg; i < end; ++i) {
            double a = 0, b = 0;
#ifdef _OPENMP
            #pragma omp simd reduction(+:a,b)
#endif
            for (L k = rp[i]; k < rp[i + 1]; ++k) { double x = rx[k]; a += x; b += x * x * w2[ri[k]]; }
            s1[i] = a; s2[i] = b;
        }
    }
}

// Single-pass OpenMP column (m_col, q_col) and row (row_sum) statistics over X (eliminates 3 single-threaded Python scans).
extern "C" void intaglio_aj2_col_stats(int n, int p, const L *rp, const int *ri, const float *rx,
                                       double *m_col, double *q_col, double *row_sum) {
    const int max_t = aj2_omp_max_threads();
    std::vector<double> tl_m(static_cast<size_t>(max_t) * static_cast<size_t>(p), 0.0);
    std::vector<double> tl_q(static_cast<size_t>(max_t) * static_cast<size_t>(p), 0.0);
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        const int t = aj2_omp_thread_num(), nt = aj2_omp_num_threads();
        const int beg = aj2_boundary64(n, rp, t, nt), end = aj2_boundary64(n, rp, t + 1, nt);
        double *mm = tl_m.data() + static_cast<size_t>(t) * static_cast<size_t>(p);
        double *qq = tl_q.data() + static_cast<size_t>(t) * static_cast<size_t>(p);
        for (int i = beg; i < end; ++i) {
            double rs = 0.0;
            for (L k = rp[i]; k < rp[i + 1]; ++k) {
                const double x = double(rx[k]);
                const int j = ri[k];
                rs += x;
                mm[j] += x;
                qq[j] += x * x;
            }
            row_sum[i] = rs;
        }
#ifdef _OPENMP
        #pragma omp barrier
        #pragma omp for schedule(static)
#endif
        for (int j = 0; j < p; ++j) {
            double sm = 0.0, sq = 0.0;
            for (int h = 0; h < nt; ++h) {
                sm += tl_m[static_cast<size_t>(h) * static_cast<size_t>(p) + j];
                sq += tl_q[static_cast<size_t>(h) * static_cast<size_t>(p) + j];
            }
            m_col[j] = sm;
            q_col[j] = sq;
        }
    }
}

template<class Ind, class Val>
static void fused1(int n, int p, const L *cp, const Ind *ci, const Val *cx,
                   const double *v, const double *w2, double *tmp, double *out) {
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        const int t = aj2_omp_thread_num(), nt = aj2_omp_num_threads();
        const int lo = aj2_boundary64(p, cp, t, nt), hi = aj2_boundary64(p, cp, t + 1, nt);
        double *z = tmp + L(t) * n; std::fill(z, z + n, 0.);
        for (int j = lo; j < hi; ++j) {
            L a = cp[j], b = cp[j + 1]; double u = 0.;
#ifdef _OPENMP
            #pragma omp simd reduction(+:u)
#endif
            for (L k = a; k < b; ++k) u += double(cx[k]) * v[ci[k]];
            u *= w2[j];
#ifdef _OPENMP
            #pragma omp simd
#endif
            for (L k = a; k < b; ++k) z[ci[k]] += double(cx[k]) * u;
        }
#ifdef _OPENMP
        #pragma omp barrier
        #pragma omp for schedule(static)
#endif
        for (int i = 0; i < n; ++i) {
            double y = 0.; for (int h = 0; h < nt; ++h) y += tmp[L(h) * n + i]; out[i] = y;
        }
    }
}

template<class Ind, class Val>
static void single1(int n, const L *rp, const Ind *ri, const Val *rx, const double *v, double *out) {
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        const int t = aj2_omp_thread_num(), nt = aj2_omp_num_threads();
        const int lo = aj2_boundary64(n, rp, t, nt), hi = aj2_boundary64(n, rp, t + 1, nt);
        for (int i = lo; i < hi; ++i) {
            double a = 0.;
#ifdef _OPENMP
            #pragma omp simd reduction(+:a)
#endif
            for (L k = rp[i]; k < rp[i + 1]; ++k) a += double(rx[k]) * v[ri[k]];
            out[i] = a;
        }
    }
}

extern "C" void intaglio_aj2_compact(int n, int p, int ind, int val, const L *rp, const void *ri, const void *rx,
                                     const double *v, const double *w, double *tmp, double *out) {
#define APPLY(ii,vv) do { if (p) fused1(n, p, rp, (const ii *)ri, (const vv *)rx, v, w, tmp, out); else single1(n, rp, (const ii *)ri, (const vv *)rx, v, out); } while (false)
    if (ind == 2) {
        if (val == 1) APPLY(uint16_t, uint8_t); else if (val == 2) APPLY(uint16_t, uint16_t); else APPLY(uint16_t, float);
    } else {
        if (val == 1) APPLY(int, uint8_t); else if (val == 2) APPLY(int, uint16_t); else APPLY(int, float);
    }
#undef APPLY
}

// Zero-copy L1-striped C^T W C v over ALREADY-SORTED columns of C:
// sptr[(s * p) + j] holds the int64_t offset of the first entry in column j with row >= s * sr.
template<class Ind>
static void build_stripes_t(int n, int p, int sr, const L *cp, const Ind *ci, L *sptr) {
    const int ns = (n + sr - 1) / sr;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int j = 0; j < p; ++j) {
        L cur = cp[j];
        const L end = cp[j + 1];
        sptr[j] = cur;
        for (int s = 1; s < ns; ++s) {
            const int lim = s * sr;
            if (cur < end && int(ci[cur]) < lim) {
                cur = static_cast<L>(std::lower_bound(ci + cur, ci + end, static_cast<Ind>(lim)) - ci);
            }
            sptr[L(s) * p + j] = cur;
        }
        sptr[L(ns) * p + j] = end;
    }
}

extern "C" void intaglio_aj2_build_stripes(int n, int p, int sr, int ind_bytes, const L *cp, const void *ci, L *sptr) {
    if (ind_bytes == 2) build_stripes_t<uint16_t>(n, p, sr, cp, reinterpret_cast<const uint16_t*>(ci), sptr);
    else build_stripes_t<int>(n, p, sr, cp, reinterpret_cast<const int*>(ci), sptr);
}

template<class Ind>
static void compact_striped_t(int n, int p, int sr, int cb, const L *sptr, const Ind *ci, const float *cx,
                              const double *v, const double *w2, double *tmp, double *out) {
    const int ns = (n + sr - 1) / sr;
    const int n_cb = (p + cb - 1) / cb;
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        const int tid = aj2_omp_thread_num(), nt = aj2_omp_num_threads();
        double *z = tmp + L(tid) * n;
        std::fill(z, z + n, 0.0);
        std::vector<double> u_blk(static_cast<size_t>(cb));
#ifdef _OPENMP
        #pragma omp for schedule(static, 1)
#endif
        for (int cb_i = 0; cb_i < n_cb; ++cb_i) {
            const int j0 = cb_i * cb, j1 = std::min(p, j0 + cb);
            const int clen = j1 - j0;
            std::fill(u_blk.begin(), u_blk.begin() + clen, 0.0);
            for (int s = 0; s < ns; ++s) {
                const L *p0 = sptr + L(s) * p + j0;
                const L *p1 = sptr + L(s + 1) * p + j0;
                for (int lj = 0; lj < clen; ++lj) {
                    const L a = p0[lj], b = p1[lj];
                    if (a == b) continue;
                    double acc = 0.0;
#ifdef _OPENMP
                    #pragma omp simd reduction(+:acc)
#endif
                    for (L k = a; k < b; ++k) acc += double(cx[k]) * v[ci[k]];
                    u_blk[lj] += acc;
                }
            }
            for (int lj = 0; lj < clen; ++lj) u_blk[lj] *= w2[j0 + lj];
            for (int s = 0; s < ns; ++s) {
                const L *p0 = sptr + L(s) * p + j0;
                const L *p1 = sptr + L(s + 1) * p + j0;
                for (int lj = 0; lj < clen; ++lj) {
                    const L a = p0[lj], b = p1[lj];
                    if (a == b) continue;
                    const double uj = u_blk[lj];
#ifdef _OPENMP
                    #pragma omp simd
#endif
                    for (L k = a; k < b; ++k) z[ci[k]] += double(cx[k]) * uj;
                }
            }
        }
#ifdef _OPENMP
        #pragma omp barrier
        #pragma omp for schedule(static)
#endif
        for (int i = 0; i < n; ++i) {
            double y = 0.0;
            for (int h = 0; h < nt; ++h) y += tmp[L(h) * n + i];
            out[i] = y;
        }
    }
}

extern "C" void intaglio_aj2_compact_striped(int n, int p, int sr, int cb, int ind_bytes,
                                             const L *sptr, const void *ci, const float *cx,
                                             const double *v, const double *w2, double *tmp, double *out) {
    if (ind_bytes == 2) compact_striped_t<uint16_t>(n, p, sr, cb, sptr, reinterpret_cast<const uint16_t*>(ci), cx, v, w2, tmp, out);
    else compact_striped_t<int>(n, p, sr, cb, sptr, reinterpret_cast<const int*>(ci), cx, v, w2, tmp, out);
}

}  // namespace intaglio_aj2_ns_7


// ---- v0.12.0 Turbo Kernels (int64_t indptr, IEEE-754 float64 Parity, Zero Extra Heap) ----
namespace intaglio_aj2_ns_turbo {
using namespace intaglio_aj2_detail;

extern "C" void intaglio_aj2_row_hashes(int n, const L *rp, const int *ri, const float *rx, uint64_t *out_h) {
    constexpr uint64_t A = 0x9E3779B97F4A7C15ULL, B = 0xBF58476D1CE4E5B9ULL, C = 0x94D049BB133111EBULL;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        uint64_t h = uint64_t(rp[i + 1] - rp[i]) * A;
        for (L k = rp[i]; k < rp[i + 1]; ++k) {
            uint32_t bits = 0;
            std::memcpy(&bits, &rx[k], sizeof(uint32_t));
            uint64_t z = (uint64_t(uint32_t(ri[k])) * B) ^ (uint64_t(bits) * C);
            h ^= (z ^ (z >> 29)) * A;
            h = (h << 13) | (h >> 51);
        }
        out_h[i] = h;
    }
}

extern "C" void intaglio_aj2_opk_pass1(
    int n, int p, int d, int n_b,
    const L *cp, const int *ci, const float *cx,
    const double *inv_d, const int *b_ids, const double *Z_eff,
    double *col_sum_r, double *col_sum_r2, int64_t *col_nnz,
    double *W_buf, double *b_r_sum
) {
    (void)n;
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        int t = aj2_omp_thread_num(), nt = aj2_omp_num_threads();
        int lo = aj2_boundary64(p, cp, t, nt), hi = aj2_boundary64(p, cp, t + 1, nt);
        for (int j = lo; j < hi; ++j) {
            double sr = 0., sr2 = 0.;
            int64_t nz = 0;
            double *wj = W_buf + L(j) * d;
            std::fill(wj, wj + d, 0.);
            if (n_b > 1 && b_r_sum != nullptr) {
                for (int b = 0; b < n_b; ++b) b_r_sum[L(b) * p + j] = 0.;
            }
            for (L k = cp[j]; k < cp[j + 1]; ++k) {
                double xv = double(cx[k]);
                if (xv <= 0.) continue;
                int row = ci[k];
                double r = xv * inv_d[row];
                sr += r;
                sr2 += r * r;
                ++nz;
                const double *zr = Z_eff + L(row) * d;
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (int q = 0; q < d; ++q) wj[q] += r * zr[q];
                if (n_b > 1 && b_r_sum != nullptr) {
                    b_r_sum[L(b_ids[row]) * p + j] += r;
                }
            }
            col_sum_r[j] = sr;
            col_sum_r2[j] = sr2;
            col_nnz[j] = nz;
        }
    }
}

extern "C" void intaglio_aj2_opk_pass2(
    int n, int d,
    const L *rp, const int *ri, const float *rx,
    const double *inv_d, const double *W_buf, const double *w_mean,
    const double *scale_f, const double *Z_eff, double *Z_loo
) {
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        int t = aj2_omp_thread_num(), nt = aj2_omp_num_threads();
        int lo = aj2_boundary64(n, rp, t, nt), hi = aj2_boundary64(n, rp, t + 1, nt);
        std::vector<double> acc(static_cast<size_t>(d));
        for (int i = lo; i < hi; ++i) {
            std::fill(acc.begin(), acc.end(), 0.);
            double sh = 0.;
            double idv = inv_d[i];
            for (L k = rp[i]; k < rp[i + 1]; ++k) {
                double r = double(rx[k]) * idv;
                int col = ri[k];
                sh += (r * r) * scale_f[col];
                const double *wc = W_buf + L(col) * d;
                double *ap = acc.data();
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (int q = 0; q < d; ++q) ap[q] += r * wc[q];
            }
            double *zl = Z_loo + L(i) * d;
            const double *ze = Z_eff + L(i) * d;
            for (int q = 0; q < d; ++q) {
                zl[q] = (acc[q] - w_mean[q]) - sh * ze[q];
            }
        }
    }
}


// Streaming W_buf-free OPK kernels (exact same algebra, zero O(P x D) float64 allocation).
extern "C" void intaglio_aj2_opk_stats(
    int n, int p, int n_b,
    const L *cp, const int *ci, const float *cx,
    const double *inv_d, const int *b_ids,
    double *col_sum_r, double *col_sum_r2, int64_t *col_nnz,
    double *b_r_sum
) {
    (void)n;
    if (p <= 0 || !cp || !col_sum_r || !col_sum_r2 || !col_nnz) return;
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        int t = aj2_omp_thread_num(), nt = aj2_omp_num_threads();
        int lo = aj2_boundary64(p, cp, t, nt), hi = aj2_boundary64(p, cp, t + 1, nt);
        for (int j = lo; j < hi; ++j) {
            double sr = 0., sr2 = 0.;
            int64_t nz = 0;
            if (n_b > 1 && b_r_sum != nullptr) {
                for (int b = 0; b < n_b; ++b) b_r_sum[L(b) * p + j] = 0.;
            }
            for (L k = cp[j]; k < cp[j + 1]; ++k) {
                double xv = double(cx[k]);
                if (xv <= 0.) continue;
                int row = ci[k];
                double r = xv * inv_d[row];
                sr += r;
                sr2 += r * r;
                ++nz;
                if (n_b > 1 && b_r_sum != nullptr) {
                    b_r_sum[L(b_ids[row]) * p + j] += r;
                }
            }
            col_sum_r[j] = sr;
            col_sum_r2[j] = sr2;
            col_nnz[j] = nz;
        }
    }
}

extern "C" int intaglio_aj2_opk_loo_stream(
    int n, int p, int d,
    const L *rp, const int *ri, const float *rx,
    const L *cp, const int *ci, const float *cx,
    const double *inv_d, const double *scale_f, const double *mu_rate,
    const double *Z_eff, double *w_mean, double *Z_loo
) {
    if (n <= 0 || p <= 0 || d <= 0) return 0;
    if (!rp || !cp || !inv_d || !scale_f || !mu_rate || !Z_eff || !w_mean || !Z_loo) return -1;
    std::vector<double> self_h;
    try {
        self_h.assign(static_cast<size_t>(n), 0.0);
    } catch (const std::bad_alloc &) {
        return -1;
    }
    // 1. Exact self-leverage self_h[i] = sum_j r_{ij}^2 * scale_f[j] from CSR
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        int t = aj2_omp_thread_num(), nt = aj2_omp_num_threads();
        int lo = aj2_boundary64(n, rp, t, nt), hi = aj2_boundary64(n, rp, t + 1, nt);
        for (int i = lo; i < hi; ++i) {
            double sh = 0.0;
            double idv = inv_d[i];
            for (L k = rp[i]; k < rp[i + 1]; ++k) {
                double r = double(rx[k]) * idv;
                sh += (r * r) * scale_f[ri[k]];
            }
            self_h[i] = sh;
        }
    }
    // 2. Column-partitioned streaming R @ (diag(scale_f) R^T Z_eff) -> Z_loo, ZERO W_buf, ZERO atomics!
    int err = 0;
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        try {
            int t = aj2_omp_thread_num(), nt = aj2_omp_num_threads();
            int q0 = static_cast<int>((L(d) * t) / nt);
            int q1 = static_cast<int>((L(d) * (t + 1)) / nt);
            int dq = q1 - q0;
            if (dq > 0) {
                // Thread-private contiguous (n x dq) panels eliminate 100% of 64-byte cache-line false sharing
                // across threads while keeping total memory across all threads equal to 1x Z_eff + 1x Z_loo.
                std::vector<double> ze_loc(static_cast<size_t>(n) * static_cast<size_t>(dq));
                std::vector<double> zl_loc(static_cast<size_t>(n) * static_cast<size_t>(dq), 0.0);
                std::vector<double> wj(static_cast<size_t>(dq), 0.0);
                std::vector<double> wm(static_cast<size_t>(dq), 0.0);
                double *ze_p = ze_loc.data();
                double *zl_p = zl_loc.data();
                double *wp = wj.data();
                double *wmp = wm.data();
                for (int i = 0; i < n; ++i) {
                    std::copy_n(Z_eff + L(i) * d + q0, dq, ze_p + L(i) * dq);
                }
                for (int j = 0; j < p; ++j) {
                    double sc = scale_f[j];
                    if (sc == 0.0) continue;
                    L k0 = cp[j], k1 = cp[j + 1];
                    if (k0 >= k1) continue;
                    std::fill(wp, wp + dq, 0.0);
                    for (L k = k0; k < k1; ++k) {
                        double xv = double(cx[k]);
                        if (xv <= 0.0) continue;
                        int row = ci[k];
                        double r = xv * inv_d[row];
                        const double *zr = ze_p + L(row) * dq;
#ifdef _OPENMP
                        #pragma omp simd
#endif
                        for (int q = 0; q < dq; ++q) wp[q] += r * zr[q];
                    }
                    double mr = mu_rate[j];
#ifdef _OPENMP
                    #pragma omp simd
#endif
                    for (int q = 0; q < dq; ++q) {
                        double v = wp[q] * sc;
                        wp[q] = v;
                        wmp[q] += mr * v;
                    }
                    for (L k = k0; k < k1; ++k) {
                        double xv = double(cx[k]);
                        if (xv <= 0.0) continue;
                        int row = ci[k];
                        double r = xv * inv_d[row];
                        double *zl = zl_p + L(row) * dq;
#ifdef _OPENMP
                        #pragma omp simd
#endif
                        for (int q = 0; q < dq; ++q) zl[q] += r * wp[q];
                    }
                }
                for (int q = 0; q < dq; ++q) w_mean[q0 + q] = wmp[q];
                for (int i = 0; i < n; ++i) {
                    double sh = self_h[i];
                    double *dst = Z_loo + L(i) * d + q0;
                    const double *zl = zl_p + L(i) * dq;
                    const double *ze = ze_p + L(i) * dq;
#ifdef _OPENMP
                    #pragma omp simd
#endif
                    for (int q = 0; q < dq; ++q) dst[q] = (zl[q] - wmp[q]) - sh * ze[q];
                }
            }
        } catch (const std::bad_alloc &) {
#ifdef _OPENMP
            #pragma omp atomic write
#endif
            err = -1;
        }
    }
    return err;
}

extern "C" int intaglio_aj2_opk_proj_q16(
    int n, int p, int d,
    const L *cp, const int *ci, const float *cx,
    const double *inv_d, const double *scale_f, const double *mu_rate,
    const double *Z_A, int16_t *W_q16, float *W_scale, double *b_acc
) {
    (void)n;
    if (p <= 0 || d <= 0) return 0;
    if (!cp || !scale_f || !mu_rate || !W_q16 || !W_scale || !b_acc) return -1;
    std::fill(b_acc, b_acc + d, 0.0);
    int max_nt = 1;
#ifdef _OPENMP
    max_nt = std::max(1, omp_get_max_threads());
#endif
    std::vector<double> b_all;
    try {
        b_all.assign(static_cast<size_t>(max_nt) * static_cast<size_t>(d), 0.0);
    } catch (const std::bad_alloc &) {
        return -1;
    }
    int used_nt = 1;
    int err = 0;
#ifdef _OPENMP
    #pragma omp parallel num_threads(max_nt)
#endif
    {
        try {
            int t = aj2_omp_thread_num(), nt = aj2_omp_num_threads();
            if (t == 0) used_nt = nt;
            int lo = aj2_boundary64(p, cp, t, nt), hi = aj2_boundary64(p, cp, t + 1, nt);
            std::vector<double> wj(static_cast<size_t>(d));
            std::vector<float> wf(static_cast<size_t>(d));
            double *wp = wj.data();
            float *fp = wf.data();
            double *bp = b_all.data() + L(t) * d;
            for (int j = lo; j < hi; ++j) {
                int16_t *qrow = W_q16 + L(j) * d;
                double sc = scale_f[j];
                L k0 = cp[j], k1 = cp[j + 1];
                if (sc == 0.0 || k0 >= k1) {
                    std::fill(qrow, qrow + d, int16_t(0));
                    W_scale[j] = 1e-30f;
                    continue;
                }
                std::fill(wp, wp + d, 0.0);
                for (L k = k0; k < k1; ++k) {
                    double xv = double(cx[k]);
                    if (xv <= 0.0) continue;
                    int row = ci[k];
                    double r = xv * inv_d[row];
                    const double *za = Z_A + L(row) * d;
#ifdef _OPENMP
                    #pragma omp simd
#endif
                    for (int q = 0; q < d; ++q) wp[q] += r * za[q];
                }
                float max_abs = 0.0f;
                for (int q = 0; q < d; ++q) {
                    float fv = static_cast<float>(wp[q] * sc);
                    if (!std::isfinite(fv)) fv = 0.0f;
                    fp[q] = fv;
                    float af = std::fabs(fv);
                    if (af > max_abs) max_abs = af;
                }
                double sc_d = double(max_abs) / 32767.0;
                float sc_r = static_cast<float>(sc_d > 1e-30 ? sc_d : 1e-30);
                W_scale[j] = sc_r;
                double mr = mu_rate[j];
                for (int q = 0; q < d; ++q) {
                    float scaled = fp[q] / sc_r;
                    float rounded = std::nearbyintf(scaled);
                    if (rounded > 32767.0f) rounded = 32767.0f;
                    else if (rounded < -32767.0f) rounded = -32767.0f;
                    int16_t qv = static_cast<int16_t>(rounded);
                    qrow[q] = qv;
                    float deq = static_cast<float>(qv) * sc_r;
                    bp[q] += mr * double(deq);
                }
            }
        } catch (const std::bad_alloc &) {
#ifdef _OPENMP
            #pragma omp atomic write
#endif
            err = -1;
        }
    }
    if (err != 0) return err;
    for (int t = 0; t < used_nt; ++t) {
        const double *bp = b_all.data() + L(t) * d;
        for (int q = 0; q < d; ++q) b_acc[q] += bp[q];
    }
    return 0;
}

extern "C" int intaglio_aj2_opk_transform_q16(
    int n, int p, int d,
    const L *rp, const int *ri, const float *rx,
    const int16_t *W_q16, const float *W_scale, const double *b64,
    float *out
) {
    (void)p;
    if (n <= 0 || p <= 0 || d <= 0) return 0;
    if (!rp || !W_q16 || !W_scale || !b64 || !out) return -1;
    int err = 0;
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        try {
            int t = aj2_omp_thread_num(), nt = aj2_omp_num_threads();
            int lo = aj2_boundary64(n, rp, t, nt), hi = aj2_boundary64(n, rp, t + 1, nt);
            std::vector<double> acc(static_cast<size_t>(d));
            double *ap = acc.data();
            for (int i = lo; i < hi; ++i) {
                float *dst = out + L(i) * d;
                double dc = 0.0;
                for (L k = rp[i]; k < rp[i + 1]; ++k) dc += double(rx[k]);
                if (dc < 2.0) {
                    std::fill(dst, dst + d, 0.0f);
                    continue;
                }
                std::fill(ap, ap + d, 0.0);
                for (L k = rp[i]; k < rp[i + 1]; ++k) {
                    double xv = double(rx[k]);
                    if (xv == 0.0) continue;
                    int col = ri[k];
                    if (col < 0 || col >= p) continue;
                    float sc = W_scale[col];
                    const int16_t *qrow = W_q16 + L(col) * d;
#ifdef _OPENMP
                    #pragma omp simd
#endif
                    for (int q = 0; q < d; ++q) {
                        ap[q] += xv * double(static_cast<float>(qrow[q]) * sc);
                    }
                }
                double inv_dc = 1.0 / dc;
                for (int q = 0; q < d; ++q) {
                    dst[q] = static_cast<float>(ap[q] * inv_dc - b64[q]);
                }
            }
        } catch (const std::bad_alloc &) {
#ifdef _OPENMP
            #pragma omp atomic write
#endif
            err = -1;
        }
    }
    return err;
}

extern "C" void intaglio_aj2_submatrix_count(
    int n_out, const int *row_sel,
    const L *rp_in, const int *ri_in, const int *col_remap,
    L *rp_out
) {
    rp_out[0] = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 256)
#endif
    for (int i = 0; i < n_out; ++i) {
        int r = (row_sel != nullptr) ? row_sel[i] : i;
        L cnt = 0;
        for (L k = rp_in[r]; k < rp_in[r + 1]; ++k) {
            if (col_remap[ri_in[k]] >= 0) ++cnt;
        }
        rp_out[i + 1] = cnt;
    }
    for (int i = 0; i < n_out; ++i) rp_out[i + 1] += rp_out[i];
}

extern "C" void intaglio_aj2_submatrix_fill(
    int n_out, const int *row_sel,
    const L *rp_in, const int *ri_in, const float *rx_in,
    const int *col_remap, int need_sort,
    const L *rp_out, int *ri_out, float *rx_out
) {
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        std::vector<std::pair<int, float>> row_buf;
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 256)
#endif
        for (int i = 0; i < n_out; ++i) {
            int r = (row_sel != nullptr) ? row_sel[i] : i;
            L w = rp_out[i];
            L len = rp_out[i + 1] - w;
            if (len == 0) continue;
            if (!need_sort) {
                for (L k = rp_in[r]; k < rp_in[r + 1]; ++k) {
                    int nc = col_remap[ri_in[k]];
                    if (nc >= 0) {
                        ri_out[w] = nc;
                        rx_out[w++] = rx_in[k];
                    }
                }
            } else {
                row_buf.clear();
                row_buf.reserve(static_cast<size_t>(len));
                for (L k = rp_in[r]; k < rp_in[r + 1]; ++k) {
                    int nc = col_remap[ri_in[k]];
                    if (nc >= 0) row_buf.emplace_back(nc, rx_in[k]);
                }
                std::sort(row_buf.begin(), row_buf.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                for (L q = 0; q < len; ++q) {
                    ri_out[w + q] = row_buf[static_cast<size_t>(q)].first;
                    rx_out[w + q] = row_buf[static_cast<size_t>(q)].second;
                }
            }
        }
    }
}

}  // namespace intaglio_aj2_ns_turbo


// ---- v0.14.8 Layer-1 1-pass CSR admission & 2-forest support certificate ----
namespace intaglio_aj2_ns_admit {
using namespace intaglio_aj2_detail;

struct AdmitEntry { int a; float b; };
struct AdmitMark { double sum, nz, xx, nx; };

// For nonnegative integers with row and column totals <= 2^24, float32 values and
// float64 XX / NX moments (<= 2^48 < 2^53) are mathematically exact independent of thread order.
template<class T>
static int admit_moments_impl(int n, int p, const L *ptr, const int *idx, const T *x, double *packed4, double *ni) {
    if (n <= 0 || p <= 0) return 0;
    const int max_t = aj2_omp_max_threads();
    // Cap thread-local [nt, p, 32 B] scratch at ~256 MiB so wide matrices on many-core hosts never OOM.
    const std::size_t row_bytes = static_cast<std::size_t>(p) * sizeof(AdmitMark);
    const std::size_t budget = static_cast<std::size_t>(256) << 20;
    const int nt_cap = std::max(1, std::min(max_t, row_bytes > 0 ? static_cast<int>(budget / row_bytes) : max_t));
    std::vector<AdmitMark> sums;
    try {
        sums.assign(static_cast<std::size_t>(nt_cap) * static_cast<std::size_t>(p), AdmitMark{0.0, 0.0, 0.0, 0.0});
    } catch (const std::bad_alloc &) {
        return -1;
    }
    int bad = 0;
    constexpr double cap = static_cast<double>(1u << std::numeric_limits<float>::digits);  // 2^24
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt_cap) reduction(|:bad)
#endif
    {
        const int tid = aj2_omp_thread_num();
        const int nact = aj2_omp_num_threads();
        AdmitMark *a = sums.data() + static_cast<std::size_t>(tid) * static_cast<std::size_t>(p);
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int i = 0; i < n; ++i) {
            double d = 0.0;
            bool valid = true;
            int prev = -1;
            const L k0 = ptr[i], k1 = ptr[i + 1];
            for (L k = k0; k < k1; ++k) {
                const double v = static_cast<double>(x[k]);
                const int j = idx[k];
                valid &= (j > prev && j < p && v > 0.0 && v <= cap && v == std::floor(v));
                prev = j;
                d += v;
            }
            if (!valid || d > cap) {
                bad |= 1;
                continue;
            }
            ni[i] = d;
            for (L k = k0; k < k1; ++k) {
                const double v = static_cast<double>(x[k]);
                AdmitMark &b = a[idx[k]];
                b.sum += v;
                b.nz += 1.0;
                b.xx += v * v;
                b.nx += v * d;
            }
        }
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int j = 0; j < p; ++j) {
            AdmitMark acc{0.0, 0.0, 0.0, 0.0};
            for (int r = 0; r < nact; ++r) {
                const AdmitMark b = sums[static_cast<std::size_t>(r) * static_cast<std::size_t>(p) + static_cast<std::size_t>(j)];
                acc.sum += b.sum;
                acc.nz += b.nz;
                acc.xx += b.xx;
                acc.nx += b.nx;
            }
            if (acc.sum > cap) bad |= 1;
            double *dst = packed4 + static_cast<std::size_t>(j) * 4;
            dst[0] = acc.sum;
            dst[1] = acc.nz;
            dst[2] = acc.xx;
            dst[3] = acc.nx;
        }
    }
    return bad;
}

template<class T>
static int admit_assign_impl(
    int n, int p_out, const L *ptr, const int *idx, const T *x,
    const int *col_map, const L *out_ptr, int *oi, float *ov, double *ni_kept
) {
    if (n <= 0) return 0;
    if (p_out <= 0) {
        if (ni_kept != nullptr) std::fill(ni_kept, ni_kept + n, 0.0);
        return 0;
    }
    int bad = 0;
#ifdef _OPENMP
    #pragma omp parallel reduction(|:bad)
#endif
    {
        std::vector<AdmitEntry> a, b;
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int i = 0; i < n; ++i) {
            if (bad) continue;
            try {
                L k = out_ptr[i];
                const L len = out_ptr[i + 1] - k;
                int prev = -1;
                bool sorted = true;
                double row_sum = 0.0;
                a.clear();
                a.reserve(static_cast<std::size_t>(len));
                for (L q = ptr[i]; q < ptr[i + 1]; ++q) {
                    const int j = col_map[idx[q]];
                    if (j < 0) continue;
                    const float fv = static_cast<float>(x[q]);
                    sorted &= (j > prev);
                    a.push_back(AdmitEntry{j, fv});
                    prev = j;
                    row_sum += static_cast<double>(fv);
                }
                if (ni_kept != nullptr) ni_kept[i] = row_sum;
                if (!sorted && len > 1) {
                    b.resize(static_cast<std::size_t>(len));
                    const unsigned mask_hi = static_cast<unsigned>(p_out - 1);
                    for (unsigned shift = 0; (mask_hi >> shift) > 0u; shift += 8u) {
                        int count[256] = {};
                        for (const AdmitEntry &v : a) count[(static_cast<unsigned>(v.a) >> shift) & 255u]++;
                        int sum = 0;
                        for (int &c : count) { int w = c; c = sum; sum += w; }
                        for (const AdmitEntry &v : a) b[count[(static_cast<unsigned>(v.a) >> shift) & 255u]++] = v;
                        a.swap(b);
                        if (shift == 24u) break;
                    }
                }
                for (const AdmitEntry &v : a) {
                    oi[k] = v.a;
                    ov[k] = v.b;
                    ++k;
                }
            } catch (const std::bad_alloc &) {
                bad |= 1;
            }
        }
    }
    return bad;
}

struct ForestDSU {
    std::vector<int> x;
    explicit ForestDSU(int n) : x(static_cast<std::size_t>(n), -1) {}
    int root(int j) {
        int a = x[j];
        if (a < 0) return j;
        while (x[a] >= 0) {
            a = x[a];
            x[j] = a;
        }
        return a;
    }
    bool admit(int &current, int child) {
        if (x[child] == current) return false;
        int b = root(child);
        if (current == b) return false;
        if (x[current] > x[b]) std::swap(current, b);
        x[current] += x[b];
        x[b] = current;
        return true;
    }
};

}  // namespace intaglio_aj2_ns_admit

extern "C" int intaglio_aj2_admit_moments(
    int is_f32, int n, int p, const int64_t *ptr, const int *idx, const void *x, double *packed4, double *ni
) {
    return is_f32
        ? intaglio_aj2_ns_admit::admit_moments_impl(n, p, ptr, idx, static_cast<const float *>(x), packed4, ni)
        : intaglio_aj2_ns_admit::admit_moments_impl(n, p, ptr, idx, static_cast<const int *>(x), packed4, ni);
}

extern "C" int intaglio_aj2_admit_assign(
    int is_f32, int n, int p_out, const int64_t *ptr, const int *idx, const void *x,
    const int *col_map, const int64_t *out_ptr, int *oi, float *ov, double *ni_kept
) {
    return is_f32
        ? intaglio_aj2_ns_admit::admit_assign_impl(n, p_out, ptr, idx, static_cast<const float *>(x), col_map, out_ptr, oi, ov, ni_kept)
        : intaglio_aj2_ns_admit::admit_assign_impl(n, p_out, ptr, idx, static_cast<const int *>(x), col_map, out_ptr, oi, ov, ni_kept);
}

// Two edge-disjoint spanning forests per block preserve every bridge and 2-edge-connected component
// on a fraction of the edges (used by optional GPU backend to avoid materializing host transpose C).
extern "C" int intaglio_aj2_forest_cert(
    int p, int blocks, const int *starts, const int64_t *offsets,
    const int64_t *rp, const int *ri, int *cnt, int *out
) {
    if (p <= 0 || blocks <= 0) return 0;
    int bad = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(|:bad)
#endif
    for (int d = 0; d < blocks; ++d) {
        try {
            const int beg = starts[d], end = starts[d + 1];
            if (beg >= end) continue;
            intaglio_aj2_ns_admit::ForestDSU f(p + (end - beg));
            intaglio_aj2_ns_admit::ForestDSU g(p + (end - beg));
            int64_t k = offsets[d];
            const int64_t k_lim = offsets[d + 1];
            for (int row = beg; row < end; ++row) {
                int a = p + (row - beg), b = a;
                const int64_t q = k;
                for (int64_t h = rp[row]; h < rp[row + 1]; ++h) {
                    const int j = ri[h];
                    if (f.admit(a, j) || g.admit(b, j)) {
                        if (k < k_lim) out[k++] = j;
                        else bad |= 2;
                    }
                }
                cnt[row] = static_cast<int>(k - q);
            }
        } catch (const std::bad_alloc &) {
            bad |= 1;
        }
    }
    return bad;
}
// ---- v0.14.9 Exact Deterministic Residual-Congruence Block Eigenvalues ----
namespace intaglio_aj2_ns_bqve {
using namespace intaglio_aj2_detail;

static void jacobi_sym_eigvals(int k, double *A, double *out) {
    if (k <= 0) return;
    if (k == 1) { out[0] = A[0]; return; }
    if (k == 2) {
        const double tr = A[0] + A[3], df = A[0] - A[3];
        const double rt = std::hypot(df, 2.0 * A[1]);
        out[0] = 0.5 * (tr + rt);
        out[1] = 0.5 * (tr - rt);
        return;
    }
    for (int sweep = 0; sweep < 25; ++sweep) {
        double off = 0.0, diag_sq = 0.0;
        for (int i = 0; i < k; ++i) diag_sq += A[i * k + i] * A[i * k + i];
        for (int p = 0; p < k - 1; ++p)
            for (int q = p + 1; q < k; ++q)
                off += A[p * k + q] * A[p * k + q];
        if (off <= 1e-30 * diag_sq) break;
        for (int p = 0; p < k - 1; ++p) {
            for (int q = p + 1; q < k; ++q) {
                const double apq = A[p * k + q];
                if (std::abs(apq) <= 1e-16 * std::sqrt(std::abs(A[p * k + p] * A[q * k + q]))) continue;
                const double tau = (A[q * k + q] - A[p * k + p]) / (2.0 * apq);
                const double t = (tau >= 0.0) ? (1.0 / (tau + std::hypot(1.0, tau)))
                                              : (-1.0 / (-tau + std::hypot(1.0, tau)));
                const double c = 1.0 / std::hypot(1.0, t);
                const double s = t * c;
                A[p * k + p] -= t * apq;
                A[q * k + q] += t * apq;
                A[p * k + q] = A[q * k + p] = 0.0;
                for (int r = 0; r < k; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = A[r * k + p], arq = A[r * k + q];
                    A[r * k + p] = A[p * k + r] = c * arp - s * arq;
                    A[r * k + q] = A[q * k + r] = s * arp + c * arq;
                }
            }
        }
    }
    for (int i = 0; i < k; ++i) out[i] = A[i * k + i];
}

// Compute exact hollow-congruence residual block covariance eigenvalues on CPU CSC:
//   Sigma[u, u] = atoms[fu]  (exact hollow diagonal, zero double-projection)
//   Sigma[u, v] = d_pair[fu] * d_pair[fv] * (<C[fu], C[fv]> - H[fu].K[fv] - K[fu].H[fv] + HJ[fu].H[fv])
// Blocks with k <= jacobi_cut are solved in-place via cyclic Jacobi; blocks with k > jacobi_cut
// have their exact k x k symmetric matrix written to large_mats + large_off[b] for LAPACK eigvalsh.
extern "C" int intaglio_aj2_block_eigs(
    int n_blocks, int r_dim, int jacobi_cut,
    const I *blk_ptr, const I *feat_idx,
    const L *cp, const I *ci, const float *cx,
    const double *H, const double *K, const double *HJ,
    const double *atoms, const double *d_pair,
    double *out_eigs,
    const L *large_off, double *large_mats
) {
    if (n_blocks <= 0) return 0;
    int err = 0;
    #ifdef _OPENMP
    #pragma omp parallel
    #endif
    {
        try {
            std::vector<double> M_loc;
            #ifdef _OPENMP
            #pragma omp for schedule(dynamic, 64)
            #endif
            for (int b = 0; b < n_blocks; ++b) {
                const int p0 = blk_ptr[b], p1 = blk_ptr[b + 1], k = p1 - p0;
                if (k <= 0) continue;
                if (k == 1) {
                    const double av = atoms[feat_idx[p0]];
                    out_eigs[p0] = (std::isfinite(av) && av > 0.0) ? av : 0.0;
                    continue;
                }
                const bool is_large = (k > jacobi_cut);
                double *M = nullptr;
                if (is_large) {
                    M = large_mats + large_off[b];
                } else {
                    if (int(M_loc.size()) < k * k) M_loc.resize(size_t(k) * size_t(k));
                    M = M_loc.data();
                }
                for (int u = 0; u < k; ++u) {
                    const int fu = feat_idx[p0 + u];
                    const double au = atoms[fu];
                    M[u * k + u] = (std::isfinite(au) && au > 0.0) ? au : 0.0;
                    const double du = d_pair[fu];
                    if (!(du > 0.0) || !std::isfinite(du)) {
                        for (int v = u + 1; v < k; ++v) M[u * k + v] = M[v * k + u] = 0.0;
                        continue;
                    }
                    const L a0 = cp[fu], a1 = cp[fu + 1];
                    const double *Hu = (r_dim > 0) ? (H + L(fu) * r_dim) : nullptr;
                    const double *Ku = (r_dim > 0) ? (K + L(fu) * r_dim) : nullptr;
                    const double *HJu = (r_dim > 0) ? (HJ + L(fu) * r_dim) : nullptr;
                    for (int v = u + 1; v < k; ++v) {
                        const int fv = feat_idx[p0 + v];
                        const double dv = d_pair[fv];
                        if (!(dv > 0.0) || !std::isfinite(dv)) {
                            M[u * k + v] = M[v * k + u] = 0.0;
                            continue;
                        }
                        const L b0 = cp[fv], b1 = cp[fv + 1];
                        double dot = 0.0;
                        L pa = a0, pb = b0;
                        while (pa < a1 && pb < b1) {
                            const I ia = ci[pa], ib = ci[pb];
                            if (ia == ib) { dot += double(cx[pa]) * double(cx[pb]); ++pa; ++pb; }
                            else if (ia < ib) { ++pa; }
                            else { ++pb; }
                        }
                        double lr = 0.0;
                        if (r_dim > 0) {
                            const double *Hv = H + L(fv) * r_dim;
                            const double *Kv = K + L(fv) * r_dim;
                            for (int r = 0; r < r_dim; ++r) {
                                lr += Hu[r] * Kv[r] + Ku[r] * Hv[r] - HJu[r] * Hv[r];
                            }
                        }
                        const double val = du * dv * (dot - lr);
                        M[u * k + v] = M[v * k + u] = std::isfinite(val) ? val : 0.0;
                    }
                }
                if (!is_large) jacobi_sym_eigvals(k, M, out_eigs + p0);
            }
        } catch (const std::bad_alloc &) {
            #ifdef _OPENMP
            #pragma omp atomic write
            #endif
            err = -1;
        }
    }
    return err;
}

// Companion kernel consuming precomputed sparse pair dot products <C[fu], C[fv]> (e.g., from GPU tape).
// pair_off[b] points into pair_dots for block b's k*(k-1)/2 upper-triangle pairs (u < v).
extern "C" int intaglio_aj2_block_eigs_from_dots(
    int n_blocks, int r_dim, int jacobi_cut,
    const I *blk_ptr, const I *feat_idx,
    const L *pair_off, const double *pair_dots,
    const double *H, const double *K, const double *HJ,
    const double *atoms, const double *d_pair,
    double *out_eigs,
    const L *large_off, double *large_mats
) {
    if (n_blocks <= 0) return 0;
    int err = 0;
    #ifdef _OPENMP
    #pragma omp parallel
    #endif
    {
        try {
            std::vector<double> M_loc;
            #ifdef _OPENMP
            #pragma omp for schedule(dynamic, 64)
            #endif
            for (int b = 0; b < n_blocks; ++b) {
                const int p0 = blk_ptr[b], p1 = blk_ptr[b + 1], k = p1 - p0;
                if (k <= 0) continue;
                if (k == 1) {
                    const double av = atoms[feat_idx[p0]];
                    out_eigs[p0] = (std::isfinite(av) && av > 0.0) ? av : 0.0;
                    continue;
                }
                const bool is_large = (k > jacobi_cut);
                double *M = nullptr;
                if (is_large) {
                    M = large_mats + large_off[b];
                } else {
                    if (int(M_loc.size()) < k * k) M_loc.resize(size_t(k) * size_t(k));
                    M = M_loc.data();
                }
                L pd_idx = pair_off[b];
                for (int u = 0; u < k; ++u) {
                    const int fu = feat_idx[p0 + u];
                    const double au = atoms[fu];
                    M[u * k + u] = (std::isfinite(au) && au > 0.0) ? au : 0.0;
                    const double du = d_pair[fu];
                    const double *Hu = (r_dim > 0) ? (H + L(fu) * r_dim) : nullptr;
                    const double *Ku = (r_dim > 0) ? (K + L(fu) * r_dim) : nullptr;
                    const double *HJu = (r_dim > 0) ? (HJ + L(fu) * r_dim) : nullptr;
                    for (int v = u + 1; v < k; ++v) {
                        const double dot = pair_dots[pd_idx++];
                        const int fv = feat_idx[p0 + v];
                        const double dv = d_pair[fv];
                        if (!(du > 0.0) || !(dv > 0.0) || !std::isfinite(du) || !std::isfinite(dv)) {
                            M[u * k + v] = M[v * k + u] = 0.0;
                            continue;
                        }
                        double lr = 0.0;
                        if (r_dim > 0) {
                            const double *Hv = H + L(fv) * r_dim;
                            const double *Kv = K + L(fv) * r_dim;
                            for (int r = 0; r < r_dim; ++r) {
                                lr += Hu[r] * Kv[r] + Ku[r] * Hv[r] - HJu[r] * Hv[r];
                            }
                        }
                        const double val = du * dv * (dot - lr);
                        M[u * k + v] = M[v * k + u] = std::isfinite(val) ? val : 0.0;
                    }
                }
                if (!is_large) jacobi_sym_eigvals(k, M, out_eigs + p0);
            }
        } catch (const std::bad_alloc &) {
            #ifdef _OPENMP
            #pragma omp atomic write
            #endif
            err = -1;
        }
    }
    return err;
}
}  // namespace intaglio_aj2_ns_bqve
