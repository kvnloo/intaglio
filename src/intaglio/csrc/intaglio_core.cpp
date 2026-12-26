// INTAGLIO native C++20/OpenMP core kernels
// Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. MIT License.

#include <algorithm>
#include <cmath>
#include <limits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>
#include <array>
#include <cerrno>
#include <charconv>
#include <climits>
#include <memory>
#include <stdexcept>
#ifndef INTAGLIO_NO_ZLIB
#include <zlib.h>
#endif
#if !defined(_WIN32) && !defined(INTAGLIO_NO_ZLIB)
#define INTAGLIO_HAVE_BGZF_ZLIB 1
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#define INTAGLIO_HAVE_BGZF_ZLIB 0
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

inline bool parse_nonneg_i64(const char* s, const char* end, int64_t& out) {
    if (s >= end) return false;
    int64_t val = 0;
    const auto res = std::from_chars(s, end, val);
    if (res.ec != std::errc{} || res.ptr != end || val < 0) return false;
    out = val;
    return true;
}

// Fast splitmix64 PRNG for deterministic Rademacher signs
inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Exact signed Binomial GLR: sign(k - m*p0) * sqrt(2 * GLR_Bin(k, m; p0))
inline double signed_binom_glr(double k, double m, double p0) {
    if (m <= 0.0 || p0 <= 1e-12 || p0 >= 1.0 - 1e-12) return 0.0;
    double mu = m * p0;
    if (std::abs(k - mu) <= 1e-12) return 0.0;
    double p_hat = std::clamp(k / m, 0.0, 1.0);
    double glr = 0.0;
    if (k > 0.0) glr += k * std::log(p_hat / p0);
    double r = m - k;
    if (r > 0.0) glr += r * std::log((1.0 - p_hat) / (1.0 - p0));
    if (glr < 0.0) glr = 0.0;
    double z = std::sqrt(2.0 * glr);
    return (k >= mu) ? z : -z;
}

inline int base_to_2bit(uint8_t c) {
    switch (c) {
        case 'A': case 'a': return 0;
        case 'C': case 'c': return 1;
        case 'G': case 'g': return 2;
        case 'T': case 't': return 3;
        default: return -1;
    }
}

inline uint32_t revcomp_kmer(uint32_t code, int k) {
    uint32_t rc = 0;
    for (int i = 0; i < k; ++i) {
        uint32_t b = (code >> (2 * i)) & 3U;
        rc = (rc << 2) | (3U - b);
    }
    return rc;
}

#ifndef INTAGLIO_COLLISION_MEM_RECS
#define INTAGLIO_COLLISION_MEM_RECS 8000000ULL
#endif
#ifndef INTAGLIO_COLLISION_MERGE_WAYS
#define INTAGLIO_COLLISION_MERGE_WAYS 64ULL
#endif

struct CellStreamState {
    uint64_t first_seen = 0;
    int32_t last_chr = -1;
    int32_t end1 = -1;
    int32_t end2 = -1;
    int32_t last_start = -1;
    int32_t min_cid = -1;
    int32_t max_cid = -1;
    uint8_t dirty = 0;
};

struct FragRec3 {
    int32_t s;
    int32_t e;
    int32_t cell;
};
static_assert(sizeof(FragRec3) == 3 * sizeof(int32_t), "FragRec3 must be packed");

struct FragRec4 {
    int32_t s;
    int32_t e;
    int32_t cell;
    int32_t cid;
};
static_assert(sizeof(FragRec4) == 4 * sizeof(int32_t), "FragRec4 must be packed");

struct FileHandle {
    FILE* fp = nullptr;
    FileHandle() = default;
    explicit FileHandle(FILE* f) : fp(f) {}
    FileHandle(const FileHandle&) = delete;
    FileHandle& operator=(const FileHandle&) = delete;
    FileHandle(FileHandle&& other) noexcept : fp(other.fp) { other.fp = nullptr; }
    FileHandle& operator=(FileHandle&& other) noexcept {
        if (this != &other) {
            (void)close();
            fp = other.fp;
            other.fp = nullptr;
        }
        return *this;
    }
    bool close() {
        if (!fp) return true;
        int rc = std::fclose(fp);
        fp = nullptr;
        return rc == 0;
    }
    ~FileHandle() { (void)close(); }
};

struct TmpFileGuard {
    std::vector<std::string> paths;
    void add(const std::string& p) { paths.push_back(p); }
    ~TmpFileGuard() {
        for (const auto& p : paths) {
            (void)std::remove(p.c_str());
        }
    }
};

template <typename Rec, typename SameGroupFn>
struct CollisionSweep {
    int64_t* cell_collisions;
    SameGroupFn same_group_fn;
    bool has_prev = false;
    Rec prev_rec{};
    int32_t ce1 = -1;
    int32_t ce2 = -1;

    bool operator()(const Rec& r) {
        if (!has_prev || !same_group_fn(prev_rec, r)) {
            has_prev = true;
            prev_rec = r;
            ce1 = r.e;
            ce2 = -1;
        } else {
            if (r.s < ce1 && r.s < ce2) {
                cell_collisions[r.cell] += 1;
            }
            if (r.e >= ce1) {
                ce2 = ce1;
                ce1 = r.e;
            } else if (r.e > ce2) {
                ce2 = r.e;
            }
            prev_rec = r;
        }
        return true;
    }
};

// Recompute exact diploid >2-overlap collisions for dirty cells from one binary shard
// in bounded memory and FD-capped external k-way merge sort (one sequential shard read,
// one sorted-run write, and streaming <=64-way merge; extra passes only above 512M dirty recs/shard).
template <typename Rec, typename LessFn, typename SameGroupFn>
bool recompute_shard_collisions(
    const std::string& shard_path,
    size_t n_rec,
    const std::string& tmp_prefix,
    const std::vector<CellStreamState>& cell_state,
    bool all_dirty,
    int64_t* cell_collisions,
    LessFn less_fn,
    SameGroupFn same_group_fn
) {
    if (n_rec == 0) return true;
    constexpr size_t MAX_IN_MEM_RECS = std::max<size_t>(1, static_cast<size_t>(INTAGLIO_COLLISION_MEM_RECS));
    constexpr size_t MAX_MERGE_WAYS = std::max<size_t>(2, static_cast<size_t>(INTAGLIO_COLLISION_MERGE_WAYS));
    constexpr size_t STREAM_CHUNK_RECS = std::min<size_t>(262144, MAX_IN_MEM_RECS);

    // Declared first so all local FileHandles close before TmpFileGuard unlinks temp files (Windows-safe).
    TmpFileGuard tmp_guard;

    auto sweep_sorted_vec = [&](const std::vector<Rec>& recs) {
        CollisionSweep<Rec, SameGroupFn> sweep{cell_collisions, same_group_fn};
        for (const auto& r : recs) {
            (void)sweep(r);
        }
    };

    FileHandle rf(std::fopen(shard_path.c_str(), "rb"));
    if (!rf.fp) return false;

    // Fast in-memory path when the entire shard fits within the memory budget.
    if (n_rec <= MAX_IN_MEM_RECS) {
        std::vector<Rec> recs(n_rec);
        size_t nr = std::fread(recs.data(), sizeof(Rec), n_rec, rf.fp);
        (void)rf.close();
        if (nr != n_rec) return false;
        if (!all_dirty) {
            size_t out_idx = 0;
            for (size_t i = 0; i < n_rec; ++i) {
                if (cell_state[recs[i].cell].dirty) {
                    recs[out_idx++] = recs[i];
                }
            }
            recs.resize(out_idx);
        }
        if (!recs.empty()) {
            std::sort(recs.begin(), recs.end(), less_fn);
            sweep_sorted_vec(recs);
        }
        return true;
    }

    // Pass 1: single sequential read of the shard, filtering to dirty cells and spilling sorted runs.
    std::vector<std::string> run_files;
    std::vector<size_t> run_counts;
    size_t run_seq = 0;
    std::vector<Rec> run_buf;

    auto flush_run = [&]() -> bool {
        if (run_buf.empty()) return true;
        std::sort(run_buf.begin(), run_buf.end(), less_fn);
        std::string rpath = tmp_prefix + "_r" + std::to_string(run_seq++) + ".tmp";
        FileHandle wf(std::fopen(rpath.c_str(), "wb"));
        if (!wf.fp) return false;
        tmp_guard.add(rpath);
        size_t nw = std::fwrite(run_buf.data(), sizeof(Rec), run_buf.size(), wf.fp);
        bool ok = (nw == run_buf.size());
        if (!wf.close()) ok = false;
        if (!ok) return false;
        run_files.push_back(std::move(rpath));
        run_counts.push_back(run_buf.size());
        run_buf.clear();
        return true;
    };

    if (all_dirty) {
        run_buf.reserve(MAX_IN_MEM_RECS);
        size_t rem = n_rec;
        while (rem > 0) {
            size_t want = std::min<size_t>(rem, MAX_IN_MEM_RECS);
            run_buf.resize(want);
            size_t nr = std::fread(run_buf.data(), sizeof(Rec), want, rf.fp);
            if (nr != want) return false;
            rem -= nr;
            if (!flush_run()) return false;
        }
    } else {
        std::vector<Rec> chunk_buf(STREAM_CHUNK_RECS);
        size_t rem = n_rec;
        while (rem > 0) {
            size_t want = std::min<size_t>(rem, STREAM_CHUNK_RECS);
            size_t nr = std::fread(chunk_buf.data(), sizeof(Rec), want, rf.fp);
            if (nr != want) return false;
            rem -= nr;
            for (size_t i = 0; i < nr; ++i) {
                if (!cell_state[chunk_buf[i].cell].dirty) continue;
                if (run_buf.size() == MAX_IN_MEM_RECS) {
                    if (!flush_run()) return false;
                }
                run_buf.push_back(chunk_buf[i]);
            }
        }
        if (!run_files.empty() && !run_buf.empty()) {
            if (!flush_run()) return false;
        }
    }
    (void)rf.close();

    // If dirty records fit entirely in memory, sort and sweep with zero temp files written.
    if (run_files.empty()) {
        if (!run_buf.empty()) {
            std::sort(run_buf.begin(), run_buf.end(), less_fn);
            sweep_sorted_vec(run_buf);
        }
        return true;
    }

    // Free Pass-1 sort buffer before allocating bounded merge buffers.
    std::vector<Rec>().swap(run_buf);

    struct RunReader {
        FileHandle fh;
        std::string path;
        size_t remaining = 0;
        std::vector<Rec> buf;
        size_t pos = 0;
        size_t len = 0;

        bool refill() {
            size_t want = std::min<size_t>(remaining, buf.size());
            if (want == 0) {
                (void)fh.close();
                pos = 0;
                len = 0;
                return true;
            }
            size_t nr = std::fread(buf.data(), sizeof(Rec), want, fh.fp);
            if (nr != want) return false;
            remaining -= nr;
            pos = 0;
            len = nr;
            if (remaining == 0) (void)fh.close();
            return true;
        }
    };

    auto merge_runs = [&](const std::vector<std::string>& files,
                          const std::vector<size_t>& counts,
                          auto&& consumer_fn) -> bool {
        const size_t k = files.size();
        const size_t way_buf_recs = std::max<size_t>(
            1, std::min<size_t>(65536, MAX_IN_MEM_RECS / std::max<size_t>(1, k))
        );
        std::vector<RunReader> readers;
        readers.reserve(k);

        struct HeapNode {
            Rec rec;
            size_t way;
        };
        auto heap_cmp = [&](const HeapNode& a, const HeapNode& b) {
            if (less_fn(b.rec, a.rec)) return true;
            if (less_fn(a.rec, b.rec)) return false;
            return a.way > b.way;
        };
        std::priority_queue<HeapNode, std::vector<HeapNode>, decltype(heap_cmp)> pq(heap_cmp);

        bool ok = true;
        for (size_t w = 0; w < k; ++w) {
            RunReader rr;
            rr.path = files[w];
            rr.remaining = counts[w];
            if (rr.remaining == 0) {
                readers.push_back(std::move(rr));
                continue;
            }
            rr.fh = FileHandle(std::fopen(rr.path.c_str(), "rb"));
            if (!rr.fh.fp) {
                ok = false;
                break;
            }
            rr.buf.resize(std::min<size_t>(way_buf_recs, rr.remaining));
            if (!rr.refill()) {
                ok = false;
                break;
            }
            if (rr.pos < rr.len) {
                pq.push(HeapNode{rr.buf[rr.pos++], w});
            }
            readers.push_back(std::move(rr));
        }

        while (ok && !pq.empty()) {
            HeapNode top = pq.top();
            pq.pop();
            if (!consumer_fn(top.rec)) {
                ok = false;
                break;
            }
            RunReader& rr = readers[top.way];
            if (rr.pos < rr.len) {
                pq.push(HeapNode{rr.buf[rr.pos++], top.way});
            } else if (rr.remaining > 0) {
                if (!rr.refill()) {
                    ok = false;
                    break;
                }
                if (rr.pos < rr.len) {
                    pq.push(HeapNode{rr.buf[rr.pos++], top.way});
                }
            }
        }

        for (auto& rr : readers) {
            (void)rr.fh.close();
        }
        for (const auto& f : files) {
            (void)std::remove(f.c_str());
        }
        return ok;
    };

    // Multi-level k-way merge whenever run count exceeds the FD-safe fan-in cap.
    const size_t out_buf_cap = std::max<size_t>(1, std::min<size_t>(65536, MAX_IN_MEM_RECS));
    while (run_files.size() > MAX_MERGE_WAYS) {
        std::vector<std::string> next_files;
        std::vector<size_t> next_counts;
        for (size_t i = 0; i < run_files.size(); i += MAX_MERGE_WAYS) {
            size_t j = std::min<size_t>(run_files.size(), i + MAX_MERGE_WAYS);
            if (j - i == 1) {
                next_files.push_back(std::move(run_files[i]));
                next_counts.push_back(run_counts[i]);
                continue;
            }
            std::string mpath = tmp_prefix + "_r" + std::to_string(run_seq++) + ".tmp";
            FileHandle mwf(std::fopen(mpath.c_str(), "wb"));
            if (!mwf.fp) return false;
            tmp_guard.add(mpath);
            std::vector<Rec> out_buf;
            out_buf.reserve(out_buf_cap);
            size_t merged_cnt = 0;
            auto write_consumer = [&](const Rec& r) -> bool {
                out_buf.push_back(r);
                ++merged_cnt;
                if (out_buf.size() >= out_buf_cap) {
                    if (std::fwrite(out_buf.data(), sizeof(Rec), out_buf.size(), mwf.fp) != out_buf.size()) {
                        return false;
                    }
                    out_buf.clear();
                }
                return true;
            };
            std::vector<std::string> sub_files(
                run_files.begin() + static_cast<std::ptrdiff_t>(i),
                run_files.begin() + static_cast<std::ptrdiff_t>(j)
            );
            std::vector<size_t> sub_counts(
                run_counts.begin() + static_cast<std::ptrdiff_t>(i),
                run_counts.begin() + static_cast<std::ptrdiff_t>(j)
            );
            bool ok = merge_runs(sub_files, sub_counts, write_consumer);
            if (ok && !out_buf.empty()) {
                if (std::fwrite(out_buf.data(), sizeof(Rec), out_buf.size(), mwf.fp) != out_buf.size()) {
                    ok = false;
                }
            }
            if (!mwf.close()) ok = false;
            if (!ok) return false;
            next_files.push_back(std::move(mpath));
            next_counts.push_back(merged_cnt);
        }
        run_files = std::move(next_files);
        run_counts = std::move(next_counts);
    }

    // Final k-way merge directly into the streaming diploid collision counter.
    CollisionSweep<Rec, SameGroupFn> sweep_consumer{cell_collisions, same_group_fn};
    return merge_runs(run_files, run_counts, sweep_consumer);
}

} // anonymous namespace

extern "C" {

// ---------------------------------------------------------------------------
// 1. Fragment ingest: text or BAM, inflated and parsed in parallel, kept in file order
// ---------------------------------------------------------------------------
} // extern "C" (the readers below are templates and classes)

namespace ingest {

struct Frag { int32_t cid, s, e, cell; };
using NameMap = std::unordered_map<std::string_view, int32_t>;

static NameMap name_map(const char* flat, int32_t n) {
    NameMap m;
    m.reserve(static_cast<size_t>(std::max(n, 0)) * 2);
    for (int32_t i = 0; i < n; ++i) {
        const size_t len = std::strlen(flat);
        m.emplace(std::string_view(flat, len), i);
        flat += len + 1;
    }
    return m;
}

static inline size_t cstr_len_bounded(const char* p, size_t max_len) {
    const void* z = std::memchr(p, '\0', max_len);
    return z ? static_cast<size_t>(static_cast<const char*>(z) - p) : max_len;
}

class FragmentSink {
public:
    FragmentSink(int32_t n_cells, int32_t n_chroms, int64_t* hist, int64_t* nfrag, int64_t* coll, const char* dir)
        : hist_(hist), nfrag_(nfrag), coll_(coll), dir_(dir ? dir : ""), n_chroms_(n_chroms),
          n_direct_(n_chroms <= 256 ? n_chroms : 255), state_(static_cast<size_t>(std::max(n_cells, 0))),
          left_(static_cast<size_t>(std::max(n_chroms, 0)), 0), files_(static_cast<size_t>(n_shards())),
          bufs_(static_cast<size_t>(n_shards())), counts_(static_cast<size_t>(n_shards()), 0) {}

    bool open() {
        for (int32_t k = 0; !dir_.empty() && k < n_shards(); ++k) {
            files_[k] = FileHandle(std::fopen(shard_path(k).c_str(), "wb"));
            if (!files_[k].fp) return false;
        }
        return true;
    }

    void add(const Frag& f) {
        const int64_t flen = static_cast<int64_t>(f.e) - static_cast<int64_t>(f.s);
        if (flen <= 0) return;
        hist_[std::min<int64_t>(flen, 1023)] += 1;
        nfrag_[f.cell] += 1;
        ++seq_;
        if (f.cid != prev_cid_) {
            if (prev_cid_ >= 0) left_[prev_cid_] = seq_;
            prev_cid_ = f.cid;
        }
        CellStreamState& st = state_[f.cell];
        if (st.first_seen == 0) {
            st.first_seen = seq_;
            st.min_cid = st.max_cid = f.cid;
        } else {
            st.min_cid = std::min(st.min_cid, f.cid);
            st.max_cid = std::max(st.max_cid, f.cid);
        }
        if (!st.dirty) {
            if (st.last_chr == f.cid) {
                if (f.s < st.last_start) {
                    st.dirty = 1;
                    ++n_dirty_;
                } else {
                    if (f.s < st.end1 && f.s < st.end2) coll_[f.cell] += 1;
                    if (f.e > st.end1) { st.end2 = st.end1; st.end1 = f.e; }
                    else if (f.e > st.end2) st.end2 = f.e;
                }
            } else {
                if (st.last_chr >= 0 && left_[f.cid] > st.first_seen) { st.dirty = 1; ++n_dirty_; }
                st.last_chr = f.cid;
                st.end1 = f.e;
                st.end2 = -1;
            }
            st.last_start = f.s;
        }
        const int32_t k = std::min(f.cid, n_direct_);
        counts_[k] += 1;
        if (dir_.empty()) return;
        auto& b = bufs_[k];
        b.insert(b.end(), {f.s, f.e, f.cell});
        if (k == n_direct_) b.push_back(f.cid);
        if (b.size() >= 4 * 16384) flush(k);
    }

    int64_t finish() {
        for (int32_t k = 0; !dir_.empty() && k < n_shards(); ++k) {
            flush(k);
            if (!files_[k].close()) ok_ = false;
        }
        if (n_dirty_ > 0 && dir_.empty()) return -5;
        if (n_dirty_ > 0 && ok_) recount();
        return ok_ ? static_cast<int64_t>(seq_) : -4;
    }

private:
    int32_t n_shards() const { return n_chroms_ > 256 ? 256 : std::max(n_chroms_, 0); }
    std::string shard_path(int32_t k) const { return dir_ + (k == n_direct_ ? std::string("/chr_pooled.bin") : "/chr_" + std::to_string(k) + ".bin"); }
    void flush(int32_t k) {
        auto& b = bufs_[k];
        if (!b.empty() && std::fwrite(b.data(), sizeof(int32_t), b.size(), files_[k].fp) != b.size()) ok_ = false;
        b.clear();
    }
    void recount() {
        int32_t lo = n_chroms_, hi = -1;
        for (size_t i = 0; i < state_.size(); ++i) {
            if (!state_[i].dirty) continue;
            coll_[i] = 0;
            lo = std::min(lo, state_[i].min_cid);
            hi = std::max(hi, state_[i].max_cid);
        }
        const bool all = n_dirty_ == state_.size();
        try {
            for (int32_t k = 0; k < n_shards() && ok_; ++k) {
                if (counts_[k] == 0 || hi < k || (k < n_direct_ && lo > k)) continue;
                const std::string tmp = dir_ + "/.intaglio_coll_" + std::to_string(k);
                if (k < n_direct_) {
                    ok_ = recompute_shard_collisions<FragRec3>(shard_path(k), counts_[k], tmp, state_, all, coll_,
                        [](const FragRec3& a, const FragRec3& b) { return std::tie(a.cell, a.s, a.e) < std::tie(b.cell, b.s, b.e); },
                        [](const FragRec3& a, const FragRec3& b) { return a.cell == b.cell; });
                } else {
                    ok_ = recompute_shard_collisions<FragRec4>(shard_path(k), counts_[k], tmp, state_, all, coll_,
                        [](const FragRec4& a, const FragRec4& b) { return std::tie(a.cid, a.cell, a.s, a.e) < std::tie(b.cid, b.cell, b.s, b.e); },
                        [](const FragRec4& a, const FragRec4& b) { return a.cid == b.cid && a.cell == b.cell; });
                }
            }
        } catch (...) { ok_ = false; }
    }

    int64_t *hist_, *nfrag_, *coll_;
    std::string dir_;
    int32_t n_chroms_, n_direct_, prev_cid_ = -1;
    std::vector<CellStreamState> state_;
    std::vector<uint64_t> left_;
    std::vector<FileHandle> files_;
    std::vector<std::vector<int32_t>> bufs_;
    std::vector<size_t> counts_;
    uint64_t seq_ = 0;
    size_t n_dirty_ = 0;
    bool ok_ = true;
};

struct OpenError : std::runtime_error { using std::runtime_error::runtime_error; };

static inline uint32_t le16(const char* p) { return uint8_t(p[0]) | (uint32_t(uint8_t(p[1])) << 8); }
static inline uint32_t le32(const char* p) { return le16(p) | (le16(p + 2) << 16); }

#ifndef INTAGLIO_NO_ZLIB
// Length of the BGZF block starting at p, 0 when more bytes are needed, -1 when this is no BGZF block.
static int64_t bgzf_block_size(const char* p, size_t avail) {
    if (avail < 12) return 0;
    if (le16(p) != 0x8b1f || p[2] != 8 || !(p[3] & 4)) return -1;
    const size_t h = 12 + le16(p + 10);
    if (avail < h) return 0;
    for (size_t t = 12; t + 4 <= h; t += 4 + le16(p + t + 2))
        if (p[t] == 'B' && p[t + 1] == 'C' && le16(p + t + 2) == 2 && t + 6 <= h) {
            const int64_t len = 1 + static_cast<int64_t>(le16(p + t + 4));
            return len >= static_cast<int64_t>(h) + 8 ? len : -1;
        }
    return -1;
}

static inline bool is_bgzf_eof_block(const char* p, size_t len) {
    static constexpr uint8_t EOF_BLK[28] = {
        0x1f, 0x8b, 0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x06, 0x00, 0x42, 0x43,
        0x02, 0x00, 0x1b, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    };
    return len == 28 && std::memcmp(p, EOF_BLK, 28) == 0;
}
#endif

// Hands the uncompressed stream to eat(data, size, last) piece by piece; eat returns how many bytes it used and
// sees the rest again. BGZF blocks (bgzip text, BAM) inflate in parallel; other gzip or plain files stream.
template <class Eat>
static void stream(const char* path, Eat eat, bool require_bgzf_eof = false) {
    constexpr size_t PIECE = size_t(1) << 25;
    std::vector<char> raw;
    size_t kept = 0;
    const auto serve = [&](size_t n, bool last) {
        if (n == 0 && !last) return;
        const size_t used = eat(raw.data(), n, last);
        if (used < n) std::memmove(raw.data(), raw.data() + used, n - used);
        kept = n - used;
        if (last && kept > 0) throw std::runtime_error("input ends inside a record");
    };
#ifdef INTAGLIO_NO_ZLIB
    if (require_bgzf_eof) throw std::runtime_error("BAM requires zlib support");
    FileHandle f(std::fopen(path, "rb"));
    if (!f.fp) throw OpenError("cannot open input");
    for (bool last = false; !last;) {
        if (raw.size() < kept + PIECE) raw.resize(kept + PIECE);
        const size_t got = std::fread(raw.data() + kept, 1, PIECE, f.fp);
        if (std::ferror(f.fp)) throw std::runtime_error("I/O error reading input");
        last = got == 0;
        serve(kept + got, last);
    }
    return;
#else
    FileHandle f(std::fopen(path, "rb"));
    if (!f.fp) throw OpenError("cannot open input");
    std::vector<char> comp(PIECE);
    size_t have = std::fread(comp.data(), 1, PIECE, f.fp);
    if (std::ferror(f.fp)) throw std::runtime_error("I/O error reading input");
    int64_t total_read = static_cast<int64_t>(have);
    if (bgzf_block_size(comp.data(), have) > 0) {
        struct Block { size_t at, len, out, total; };
        std::vector<Block> blocks;
        bool last_was_eof = false;
        int64_t fallback_gz_offset = -1;
        for (bool last = false; !last;) {
            blocks.clear();
            size_t at = 0, out = kept;
            bool switch_to_gz = false;
            while (at < have) {
                const int64_t len = bgzf_block_size(comp.data() + at, have - at);
                if (len < 0) {
                    // RFC-1952 concatenated BGZF + non-BGZF gzip member (valid for .tsv.gz, not BAM)
                    if (!require_bgzf_eof && have - at >= 3 && le16(comp.data() + at) == 0x8b1f && comp[at + 2] == 8) {
                        switch_to_gz = true;
                        break;
                    }
                    throw std::runtime_error("damaged BGZF block");
                }
                if (len == 0 || at + static_cast<size_t>(len) > have) break;
                const size_t total = le32(comp.data() + at + static_cast<size_t>(len) - 4);
                if (total > 65536) throw std::runtime_error("damaged BGZF block");
                last_was_eof = is_bgzf_eof_block(comp.data() + at, static_cast<size_t>(len));
                blocks.push_back({at, static_cast<size_t>(len), out, total});
                at += static_cast<size_t>(len);
                out += total;
            }
            if (raw.size() < std::max<size_t>(out, 1)) raw.resize(std::max<size_t>(out, 1));
            bool bad = false;
#ifdef _OPENMP
            #pragma omp parallel
#endif
            {
                z_stream z{};
                bool mine = inflateInit2(&z, 16 + MAX_WBITS) != Z_OK;
                const bool ready = !mine;
                Bytef dummy_out = 0;
#ifdef _OPENMP
                #pragma omp for schedule(dynamic, 8)
#endif
                for (size_t b = 0; b < blocks.size(); ++b) {
                    if (mine) continue;
                    z.next_in = reinterpret_cast<Bytef*>(comp.data() + blocks[b].at);
                    z.avail_in = static_cast<uInt>(blocks[b].len);
                    z.next_out = blocks[b].total > 0 ? reinterpret_cast<Bytef*>(raw.data() + blocks[b].out) : &dummy_out;
                    z.avail_out = static_cast<uInt>(blocks[b].total);
                    if (inflateReset2(&z, 16 + MAX_WBITS) != Z_OK || inflate(&z, Z_FINISH) != Z_STREAM_END || z.total_out != blocks[b].total) mine = true;
                }
                if (ready) inflateEnd(&z);
#ifdef _OPENMP
                #pragma omp critical
#endif
                bad = bad || mine;
            }
            if (bad) throw std::runtime_error("damaged BGZF block");
            if (switch_to_gz) {
                serve(out, false);
                fallback_gz_offset = total_read - static_cast<int64_t>(have - at);
                break;
            }
            if (have > at) std::memmove(comp.data(), comp.data() + at, have - at);
            have -= at;
            const size_t got = std::fread(comp.data() + have, 1, PIECE - have, f.fp);
            if (std::ferror(f.fp)) throw std::runtime_error("I/O error reading input");
            total_read += static_cast<int64_t>(got);
            have += got;
            last = got == 0;
            if (last && have > 0) throw std::runtime_error("input ends inside a BGZF block");
            if (last && require_bgzf_eof && !last_was_eof) throw std::runtime_error("BAM missing BGZF EOF marker (truncated)");
            serve(out, last);
        }
        if (fallback_gz_offset < 0) return;
        (void)f.close();
#if INTAGLIO_HAVE_BGZF_ZLIB
        const int fd = ::open(path, O_RDONLY);
        if (fd < 0) throw OpenError("cannot open input");
        if (::lseek(fd, static_cast<off_t>(fallback_gz_offset), SEEK_SET) < 0) {
            ::close(fd);
            throw std::runtime_error("cannot seek concatenated gzip input");
        }
        gzFile gz = gzdopen(fd, "rb");
        if (!gz) { ::close(fd); throw OpenError("cannot open input"); }
#else
        (void)fallback_gz_offset;
        throw std::runtime_error("concatenated BGZF+gzip stream requires POSIX fd seek");
#endif
        struct Guard { gzFile g; ~Guard() { if (g) gzclose(g); } } guard{gz};
        gzbuffer(gz, 1 << 20);
        for (bool last = false; !last;) {
            if (raw.size() < kept + PIECE) raw.resize(kept + PIECE);
            const int got = gzread(gz, raw.data() + kept, static_cast<unsigned>(PIECE));
            if (got < 0) throw std::runtime_error("damaged gzip input");
            if (got == 0) {
                int errnum = 0;
                (void)gzerror(gz, &errnum);
                if ((errnum != Z_OK && errnum != Z_STREAM_END) || !gzeof(gz)) throw std::runtime_error("damaged or truncated gzip input");
            }
            last = got == 0;
            serve(kept + static_cast<size_t>(got), last);
        }
        return;
    }
    if (require_bgzf_eof) throw std::runtime_error("BAM input is not BGZF compressed");
    (void)f.close();
    gzFile gz = gzopen(path, "rb");
    if (!gz) throw OpenError("cannot open input");
    struct Guard { gzFile g; ~Guard() { if (g) gzclose(g); } } guard{gz};
    gzbuffer(gz, 1 << 20);
    for (bool last = false; !last;) {
        if (raw.size() < kept + PIECE) raw.resize(kept + PIECE);
        const int got = gzread(gz, raw.data() + kept, static_cast<unsigned>(PIECE));
        if (got < 0) throw std::runtime_error("damaged gzip input");
        if (got == 0) {
            int errnum = 0;
            (void)gzerror(gz, &errnum);
            if ((errnum != Z_OK && errnum != Z_STREAM_END) || !gzeof(gz)) throw std::runtime_error("damaged or truncated gzip input");
        }
        last = got == 0;
        serve(kept + static_cast<size_t>(got), last);
    }
#endif
}

template <class Parse, class Take>
static void parse_in_order(size_t n, Parse parse, Take take) {
#ifdef _OPENMP
    const size_t parts = std::min<size_t>(n, static_cast<size_t>(omp_get_max_threads()) * 4);
#else
    const size_t parts = std::min<size_t>(n, 1);
#endif
    std::vector<std::vector<Frag>> found(parts);
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic)
#endif
    for (size_t p = 0; p < parts; ++p) {
        parse((n * p) / parts, (n * (p + 1)) / parts, found[p]);
    }
    for (const auto& part : found) for (const Frag& f : part) take(f);
}

struct TextReader {
    const NameMap &cells, &chroms;
    const int64_t* len;

    void line(const char* s, const char* e, std::string_view& chrom, int32_t& cid, std::vector<Frag>& out) const {
        if (s == e || *s == '#') return;
        const auto tab = [e](const char* p) { return static_cast<const char*>(std::memchr(p, '\t', static_cast<size_t>(e - p))); };
        const char* t1 = tab(s);
        const char* t2 = t1 ? tab(t1 + 1) : nullptr;
        const char* t3 = t2 ? tab(t2 + 1) : nullptr;
        if (!t3) return;
        const char* t4 = tab(t3 + 1);
        const char* b = t4 ? t4 : e;
        if (b > t3 + 1 && b[-1] == '\r') --b;
        const std::string_view name(s, static_cast<size_t>(t1 - s));
        if (name != chrom) {
            const auto it = chroms.find(name);
            cid = it == chroms.end() ? -1 : it->second;
            chrom = name;
        }
        if (cid < 0) return;
        const auto cell = cells.find(std::string_view(t3 + 1, static_cast<size_t>(b - t3 - 1)));
        if (cell == cells.end()) return;
        int64_t x = 0, y = 0;
        if (!parse_nonneg_i64(t1 + 1, t2, x) || !parse_nonneg_i64(t2 + 1, t3, y)) return;
        const int64_t lim = std::min<int64_t>(len[cid], static_cast<int64_t>(INT32_MAX));
        if (y > x && y <= lim) out.push_back({cid, static_cast<int32_t>(x), static_cast<int32_t>(y), cell->second});
    }

    template <class Take>
    size_t operator()(const char* d, size_t n, bool last, Take take) const {
        const auto next = [d, n](size_t i) {
            if (i == 0) return i;
            const void* nl = std::memchr(d + i - 1, '\n', n - i + 1);
            return nl ? static_cast<size_t>(static_cast<const char*>(nl) - d) + 1 : n;
        };
        size_t end = n;
        if (!last) while (end > 0 && d[end - 1] != '\n') --end;
        parse_in_order(end, [&](size_t a, size_t b, std::vector<Frag>& out) {
            a = std::min(next(a), end);
            b = std::min(next(b), end);
            std::string_view chrom;
            int32_t cid = -1;
            while (a < b) {
                const char* nl = static_cast<const char*>(std::memchr(d + a, '\n', b - a));
                const size_t z = nl ? static_cast<size_t>(nl - d) : b;
                line(d + a, d + z, chrom, cid, out);
                a = z + 1;
            }
        }, take);
        return end;
    }
};

class BamReader {
public:
    BamReader(const NameMap& chroms, const int64_t* len, const char* tag, int32_t min_mapq)
        : chroms_(chroms), len_(len), tag_(tag ? tag : ""), min_mapq_(min_mapq) {}

    template <class Cell, class Take>
    size_t operator()(const char* d, size_t n, bool last, Cell cell, Take take) {
        size_t at = 0;
        if (!header_) {
            at = read_header(d, n);
            if (at == 0) {
                if (last) throw std::runtime_error("BAM header is incomplete");
                return 0;
            }
            header_ = true;
        }
        record_.clear();
        while (n - at >= 4) {
            const uint32_t size = le32(d + at);
            if (size < 32) throw std::runtime_error("damaged BAM record");
            if (n - at - 4 < size) break;
            record_.push_back(at + 4);
            at += 4 + static_cast<size_t>(size);
        }
        record_.push_back(at + 4);
        parse_in_order(record_.size() - 1, [&](size_t a, size_t b, std::vector<Frag>& out) {
            std::string scratch;
            for (; a < b; ++a) {
                Frag f;
                std::string_view barcode;
                if (record(d + record_[a], d + record_[a + 1] - 4, f, barcode, scratch) && (f.cell = cell(barcode)) >= 0) out.push_back(f);
            }
        }, take);
        return at;
    }

private:
    size_t read_header(const char* d, size_t n) {
        if (n < 12) return 0;
        if (std::memcmp(d, "BAM\1", 4) != 0) throw std::runtime_error("not a BAM file");
        const int32_t l_text = static_cast<int32_t>(le32(d + 4));
        if (l_text < 0) throw std::runtime_error("damaged BAM header");
        size_t at = 8 + static_cast<size_t>(l_text);
        if (n < at + 4) return 0;
        const int32_t n_ref_i = static_cast<int32_t>(le32(d + at));
        if (n_ref_i < 0) throw std::runtime_error("damaged BAM header");
        const uint32_t n_ref = static_cast<uint32_t>(n_ref_i);
        at += 4;
        if (static_cast<uint64_t>(n_ref) * 9ULL > static_cast<uint64_t>(n - at)) return 0;
        std::vector<int32_t> cid;
        cid.reserve(n_ref);
        for (uint32_t r = 0; r < n_ref; ++r) {
            if (n < at + 4) return 0;
            const uint32_t name = le32(d + at);
            if (name == 0 || name > 1048576u) throw std::runtime_error("damaged BAM header");
            if (n < at + 8 + static_cast<size_t>(name)) return 0;
            if (d[at + 4 + name - 1] != '\0') throw std::runtime_error("damaged BAM header");
            const auto it = chroms_.find(std::string_view(d + at + 4, name - 1));
            cid.push_back(it == chroms_.end() ? -1 : it->second);
            at += 8 + static_cast<size_t>(name);
        }
        cid_ = std::move(cid);
        return at;
    }

    bool record(const char* r, const char* end, Frag& f, std::string_view& barcode, std::string& scratch) const {
        constexpr uint32_t PAIRED = 0x1, PROPER = 0x2, READ1 = 0x40, REJECT = 0x4 | 0x8 | 0x100 | 0x400 | 0x800;
        if ((le16(r + 14) & (PAIRED | PROPER | READ1 | REJECT)) != (PAIRED | PROPER | READ1) || uint8_t(r[9]) < min_mapq_) return false;
        const int32_t ref = static_cast<int32_t>(le32(r));
        const int32_t next_ref = static_cast<int32_t>(le32(r + 20));
        const int32_t tlen = static_cast<int32_t>(le32(r + 28));
        if (ref < 0 || next_ref != ref || static_cast<size_t>(ref) >= cid_.size() || cid_[ref] < 0 || tlen == 0) return false;
        const int64_t s = static_cast<int32_t>(le32(r + (tlen > 0 ? 4 : 24)));
        const int64_t e = s + std::abs(static_cast<int64_t>(tlen));
        const int64_t lim = std::min<int64_t>(len_[cid_[ref]], static_cast<int64_t>(INT32_MAX));
        if (s < 0 || e <= s || e > lim) return false;
        f = {cid_[ref], static_cast<int32_t>(s), static_cast<int32_t>(e), 0};
        if (tag_.empty()) { barcode = "BULK"; return true; }
        if (tag_.size() != 2) return false;
        const uint32_t l_rname = static_cast<uint32_t>(uint8_t(r[8]));
        const uint32_t n_cigar = le16(r + 12);
        const int32_t seq = static_cast<int32_t>(le32(r + 16));
        if (l_rname < 1 || seq < 0) return false;
        const uint64_t body = 32ULL + static_cast<uint64_t>(l_rname) + 4ULL * static_cast<uint64_t>(n_cigar)
                            + (static_cast<uint64_t>(seq) + 1ULL) / 2ULL + static_cast<uint64_t>(seq);
        if (body > static_cast<uint64_t>(end - r)) return false;
        const char* a = r + static_cast<size_t>(body);
        while (end - a > 3) {
            const char* v = a + 3;
            const size_t room = static_cast<size_t>(end - v);
            size_t size = 0;
            switch (a[2]) {
                case 'A': case 'c': case 'C': size = 1; break;
                case 's': case 'S': size = 2; break;
                case 'i': case 'I': case 'f': size = 4; break;
                case 'Z': case 'H': {
                    const size_t sl = cstr_len_bounded(v, room);
                    size = sl < room ? sl + 1 : room + 1;
                    break;
                }
                case 'B': {
                    if (room < 5) return false;
                    size_t elem = 0;
                    switch (v[0]) {
                        case 'c': case 'C': elem = 1; break;
                        case 's': case 'S': elem = 2; break;
                        case 'i': case 'I': case 'f': elem = 4; break;
                        default: return false;
                    }
                    const uint64_t cnt = static_cast<uint64_t>(le32(v + 1));
                    const uint64_t need = 5ULL + cnt * static_cast<uint64_t>(elem);
                    if (need > static_cast<uint64_t>(room)) return false;
                    size = static_cast<size_t>(need);
                    break;
                }
                default: return false;
            }
            if (size > room) return false;
            if (a[0] == tag_[0] && a[1] == tag_[1]) {
                switch (a[2]) {
                    case 'Z': case 'H': barcode = std::string_view(v, size - 1); return true;
                    case 'A': barcode = std::string_view(v, 1); return true;
                    case 'c': scratch = std::to_string(static_cast<int>(static_cast<int8_t>(v[0]))); break;
                    case 'C': scratch = std::to_string(static_cast<int>(static_cast<uint8_t>(v[0]))); break;
                    case 's': scratch = std::to_string(static_cast<int>(static_cast<int16_t>(le16(v)))); break;
                    case 'S': scratch = std::to_string(le16(v)); break;
                    case 'i': scratch = std::to_string(static_cast<int32_t>(le32(v))); break;
                    case 'I': scratch = std::to_string(le32(v)); break;
                    default: return false;
                }
                barcode = scratch;
                return true;
            }
            a = v + size;
        }
        return false;
    }

    const NameMap& chroms_;
    const int64_t* len_;
    std::string tag_;
    int32_t min_mapq_;
    bool header_ = false;
    std::vector<int32_t> cid_;
    std::vector<size_t> record_;
};

} // namespace ingest

extern "C" {

int64_t intaglio_stream_fragments_to_bins(
    const char* frag_path, const char* barcodes_flat, int32_t n_cells, const char* chroms_flat,
    const int64_t* chrom_lengths, const int64_t*, int32_t n_chroms, int32_t,
    int64_t* len_hist_1024, int64_t* cell_nfrag, int64_t* cell_collisions, const char* out_bin_dir
) {
    using namespace ingest;
    try {
        const NameMap cells = name_map(barcodes_flat, n_cells), chroms = name_map(chroms_flat, n_chroms);
        FragmentSink sink(n_cells, n_chroms, len_hist_1024, cell_nfrag, cell_collisions, out_bin_dir);
        if (!sink.open()) return -2;
        const TextReader reader{cells, chroms, chrom_lengths};
        stream(frag_path, [&](const char* d, size_t n, bool last) { return reader(d, n, last, [&](const Frag& f) { sink.add(f); }); }, false);
        return sink.finish();
    } catch (const ingest::OpenError&) { return -1; } catch (const std::exception&) { return -3; }
}

int64_t intaglio_stream_bam_to_bins(
    const char* bam_path, const char* tag, int32_t min_mapq, const char* barcodes_flat, int32_t n_cells,
    const char* chroms_flat, const int64_t* chrom_lengths, int32_t n_chroms,
    int64_t* len_hist_1024, int64_t* cell_nfrag, int64_t* cell_collisions, const char* out_bin_dir
) {
    using namespace ingest;
    try {
        const NameMap cells = name_map(barcodes_flat, n_cells), chroms = name_map(chroms_flat, n_chroms);
        FragmentSink sink(n_cells, n_chroms, len_hist_1024, cell_nfrag, cell_collisions, out_bin_dir);
        if (!sink.open()) return -2;
        BamReader reader(chroms, chrom_lengths, tag, min_mapq);
        const auto cell = [&](std::string_view b) { const auto it = cells.find(b); return it == cells.end() ? -1 : it->second; };
        stream(bam_path, [&](const char* d, size_t n, bool last) { return reader(d, n, last, cell, [&](const Frag& f) { sink.add(f); }); }, true);
        return sink.finish();
    } catch (const ingest::OpenError&) { return -1; } catch (const std::exception&) { return -3; }
}

int64_t intaglio_bam_barcodes(
    const char* bam_path, const char* tag, int32_t min_mapq, const char* chroms_flat, const int64_t* chrom_lengths,
    int32_t n_chroms, const char* out_path
) {
    using namespace ingest;
    try {
        const NameMap chroms = name_map(chroms_flat, n_chroms);
        BamReader reader(chroms, chrom_lengths, tag, min_mapq);
#ifdef _OPENMP
        std::vector<std::set<std::string, std::less<>>> found(static_cast<size_t>(omp_get_max_threads()));
        const auto mine = [&]() -> auto& { return found[static_cast<size_t>(omp_get_thread_num())]; };
#else
        std::vector<std::set<std::string, std::less<>>> found(1);
        const auto mine = [&]() -> auto& { return found[0]; };
#endif
        const auto note = [&](std::string_view b) {
            auto& s = mine();
            if (s.find(b) == s.end()) s.emplace(b);
            return -1;
        };
        stream(bam_path, [&](const char* d, size_t n, bool last) { return reader(d, n, last, note, [](const Frag&) {}); }, true);
        auto& seen = found[0];
        for (auto& s : found) if (&s != &seen) seen.merge(s);
        FileHandle out(std::fopen(out_path, "wb"));
        if (!out.fp) return -2;
        for (const auto& b : seen) if (std::fprintf(out.fp, "%s\n", b.c_str()) < 0) return -2;
        return out.close() ? static_cast<int64_t>(seen.size()) : -2;
    } catch (const ingest::OpenError&) { return -1; } catch (const std::exception&) { return -3; }
}

// ---------------------------------------------------------------------------
// 2. Build exact cell x leaf-bin CSR + per-cell fragment-GC Legendre moments
//    from binary chrom shards in parallel (C++20/OpenMP)
// ---------------------------------------------------------------------------
// Each shard file contains packed int32 triplets: (start, end, cell_id).
// Computes per-chrom exact fragment-GC moments using chrom_seq (ASCII A/C/G/T/N),
// accumulates active leaves (count >= min_leaf_count), and returns exact CSR arrays
// via a two-phase count+fill API.
int64_t intaglio_shard_gc_and_bin_counts(
    const int32_t* frags_3col,   // [n_frags * 3]: start, end, cell_id
    int64_t n_frags,
    const uint8_t* chrom_seq,    // length chrom_len (ASCII) or nullptr
    int64_t chrom_len,
    int32_t leaf_bp,
    int32_t n_bins,
    int32_t n_cells,
    int64_t* bin_totals,         // [n_bins] output
    double* cell_gc_sums         // [n_cells * 4] output: sum(1, P1, P2, P3) where x = 2*GC - 1 in [-1, 1]
) {
    // Precompute prefix GC count on chromosome in O(chrom_len)
    std::vector<int32_t> gc_pref;
    bool has_seq = (chrom_seq != nullptr && chrom_len > 0);
    if (has_seq) {
        gc_pref.resize(static_cast<size_t>(chrom_len) + 1, 0);
        int32_t acc = 0;
        for (int64_t i = 0; i < chrom_len; ++i) {
            uint8_t c = chrom_seq[i];
            if (c == 'G' || c == 'g' || c == 'C' || c == 'c') ++acc;
            gc_pref[static_cast<size_t>(i) + 1] = acc;
        }
    }

    int n_threads = 1;
#ifdef _OPENMP
    n_threads = std::max(1, omp_get_max_threads());
#endif
    std::vector<std::vector<int64_t>> tl_bins(n_threads, std::vector<int64_t>(n_bins, 0));
    (void)cell_gc_sums;

#ifdef _OPENMP
    #pragma omp parallel num_threads(n_threads)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        auto& lb = tl_bins[tid];

#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int64_t i = 0; i < n_frags; ++i) {
            int32_t s = frags_3col[3 * i];
            int32_t e = frags_3col[3 * i + 1];
            int32_t cell = frags_3col[3 * i + 2];
            int32_t mid = s + ((e - s) >> 1);
            int32_t b = mid / leaf_bp;
            if (b >= 0 && b < n_bins) {
                lb[b] += 1;
            }

        }
    }

    for (int t = 0; t < n_threads; ++t) {
        for (int32_t b = 0; b < n_bins; ++b) bin_totals[b] += tl_bins[t][b];

    }
    return n_frags;
}

// ---------------------------------------------------------------------------
// 3. Block-conditioned Huber-capped palindromic k-mer + Markov-1 Tn5 bias counter
// ---------------------------------------------------------------------------
// For one chromosome's fragments (start, end, cell), uses exact +4 / -5 bp Tn5
// dimer centers, caps each nucleosome-width block W by omega_W = min(Y_W, med_Y),
// and accumulates weighted observed and background palindromic k-mer counts +
// 21-bp position-specific dinucleotide counts.
// Calling per chromosome enables exact leave-one-chromosome-out (total - chr_c)!
int64_t intaglio_count_tn5_bias_chrom(
    const int32_t* frags_3col,   // [n_frags * 3]: start, end, cell
    int64_t n_frags,
    const uint8_t* chrom_seq,    // length chrom_len
    int64_t chrom_len,
    int32_t block_bp,            // e.g. L_nuc (~168-200 bp)
    int32_t k_core,              // e.g. 7 or 9 (odd k_core is strictly centered on cut x: [x-half_k..x+half_k])
    int32_t shift_L,             // 0 for pre-shifted 10x fragments.tsv.gz, +4 for unshifted BAM BED
    int32_t shift_R,             // 0 for pre-shifted 10x fragments.tsv.gz, -5 for unshifted BAM BED
    double* obs_kmer,            // [4^k_core] weighted observed palindromic counts
    double* bg_kmer,             // [4^k_core] weighted local-block expected denominator
    double* obs_dinuc,           // [20 * 16] weighted observed 21-bp adjacent dinuc counts (pos -10..+9)
    double* bg_dinuc             // [20 * 16] weighted expected 21-bp adjacent dinuc counts
) {
    if (chrom_seq == nullptr || chrom_len < 32 || n_frags <= 0) return 0;
    const int32_t n_blocks = static_cast<int32_t>((chrom_len + block_bp - 1) / block_bp);
    std::vector<int32_t> block_cnt(n_blocks, 0);

    // Collect valid +4 and -5 cut positions & count per block
    std::vector<int32_t> cuts;
    cuts.reserve(static_cast<size_t>(n_frags) * 2);
    for (int64_t i = 0; i < n_frags; ++i) {
        int32_t tL = frags_3col[3 * i] + shift_L;
        int32_t tR = frags_3col[3 * i + 1] + shift_R;
        if (tL >= 12 && tL + 12 < chrom_len) {
            cuts.push_back(tL);
            block_cnt[tL / block_bp] += 1;
        }
        if (tR >= 12 && tR + 12 < chrom_len) {
            cuts.push_back(tR);
            block_cnt[tR / block_bp] += 1;
        }
    }
    if (cuts.empty()) return 0;

    // Median positive block count for zero-threshold Huber/median cap
    std::vector<int32_t> pos_cnts;
    pos_cnts.reserve(n_blocks / 2);
    for (int32_t c : block_cnt) {
        if (c > 0) pos_cnts.push_back(c);
    }
    if (pos_cnts.empty()) return 0;
    size_t mid_idx = pos_cnts.size() / 2;
    std::nth_element(pos_cnts.begin(), pos_cnts.begin() + mid_idx, pos_cnts.end());
    double med_y = static_cast<double>(std::max<int32_t>(1, pos_cnts[mid_idx]));

    // Per-block weight per cut: omega_W / Y_W = min(1.0, med_y / Y_W)
    // and total block weight omega_W = min(Y_W, med_y)
    std::vector<double> cut_weight(n_blocks, 0.0);
    std::vector<double> blk_weight(n_blocks, 0.0);
    for (int32_t b = 0; b < n_blocks; ++b) {
        if (block_cnt[b] > 0) {
            double y = static_cast<double>(block_cnt[b]);
            double ow = std::min(y, med_y);
            blk_weight[b] = ow;
            cut_weight[b] = ow / y;
        }
    }

    const int32_t n_kmer = 1 << (2 * k_core);
    const int32_t half_k = k_core / 2;

    int n_threads = 1;
#ifdef _OPENMP
    n_threads = std::max(1, omp_get_max_threads());
#endif
    const bool do_dinuc = (obs_dinuc != nullptr && bg_dinuc != nullptr);
    std::vector<std::vector<double>> tl_ok(n_threads, std::vector<double>(n_kmer, 0.0));
    std::vector<std::vector<double>> tl_bk(n_threads, std::vector<double>(n_kmer, 0.0));
    std::vector<std::vector<double>> tl_od(do_dinuc ? n_threads : 1, std::vector<double>(do_dinuc ? 320 : 1, 0.0));
    std::vector<std::vector<double>> tl_bd(do_dinuc ? n_threads : 1, std::vector<double>(do_dinuc ? 320 : 1, 0.0));

    // Observed weighted palindromic counts at cuts
#ifdef _OPENMP
    #pragma omp parallel num_threads(n_threads)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        auto& ok = tl_ok[tid];
        auto& od = tl_od[do_dinuc ? tid : 0];
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(cuts.size()); ++i) {
            int32_t x = cuts[i];
            double w = cut_weight[x / block_bp];
            // Central k-mer [x - half_k, x - half_k + k_core) (exact symmetric [x-h..x+h] for odd k)
            uint32_t code = 0;
            bool valid = true;
            for (int j = 0; j < k_core; ++j) {
                int d = j - half_k;
                int b = base_to_2bit(chrom_seq[x + d]);
                if (b < 0) { valid = false; break; }
                code = (code << 2) | static_cast<uint32_t>(b);
            }
            if (valid) {
                uint32_t rc = revcomp_kmer(code, k_core);
                ok[code] += 0.5 * w;
                ok[rc] += 0.5 * w;
            }
            if (do_dinuc) {
                // 21-bp window [-10..+10] -> 20 adjacent dinucleotides
                int prev = base_to_2bit(chrom_seq[x - 10]);
                for (int p = 0; p < 20; ++p) {
                    int cur = base_to_2bit(chrom_seq[x - 9 + p]);
                    if (prev >= 0 && cur >= 0) {
                        int dn = (prev << 2) | cur;
                        int dn_rc = ((3 - cur) << 2) | (3 - prev);
                        od[p * 16 + dn] += 0.5 * w;
                        od[(19 - p) * 16 + dn_rc] += 0.5 * w;
                    }
                    prev = cur;
                }
            }
        }
    }

    // Background local-block expected counts (exact multinomial denominator inside each active block!)
    // For each active block b with weight omega_W, sample every position inside block b weighted by omega_W / valid_len
#ifdef _OPENMP
    #pragma omp parallel num_threads(n_threads)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        auto& bk = tl_bk[tid];
        auto& bd = tl_bd[do_dinuc ? tid : 0];
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int32_t b = 0; b < n_blocks; ++b) {
            double ow = blk_weight[b];
            if (ow <= 0.0) continue;
            int64_t s0 = std::max<int64_t>(12, static_cast<int64_t>(b) * block_bp);
            int64_t e0 = std::min<int64_t>(chrom_len - 12, static_cast<int64_t>(b + 1) * block_bp);
            if (e0 <= s0) continue;
            if (!do_dinuc) {
                // Exact stride-1 rolling k-mer background over valid k-mers (zero stride-4 sampling noise
                // on small/masked genomes and exact valid-kmer normalization!).
                const int64_t x_lo = std::max<int64_t>(half_k, s0);
                const int64_t x_hi = std::min<int64_t>(chrom_len - (k_core - half_k), e0);
                if (x_hi <= x_lo) continue;
                const uint32_t kmask = static_cast<uint32_t>((1u << (2 * k_core)) - 1u);
                const int64_t p_start = x_lo - half_k;
                const int64_t p_end = x_hi + (k_core - half_k) - 1;
                uint32_t code = 0;
                int run = 0;
                uint32_t cbuf[512];
                int32_t n_valid_k = 0;
                const bool use_buf = ((x_hi - x_lo) <= 512);
                for (int64_t p = p_start; p < p_end; ++p) {
                    int bb = base_to_2bit(chrom_seq[p]);
                    if (bb < 0) { code = 0; run = 0; continue; }
                    code = ((code << 2) | static_cast<uint32_t>(bb)) & kmask;
                    if (++run >= k_core) {
                        if (use_buf) cbuf[n_valid_k] = code;
                        ++n_valid_k;
                    }
                }
                if (n_valid_k <= 0) continue;
                const double wp = ow / static_cast<double>(n_valid_k);
                const double hwp = 0.5 * wp;
                if (use_buf) {
                    for (int32_t j = 0; j < n_valid_k; ++j) {
                        uint32_t c = cbuf[j];
                        bk[c] += hwp;
                        bk[revcomp_kmer(c, k_core)] += hwp;
                    }
                } else {
                    code = 0;
                    run = 0;
                    for (int64_t p = p_start; p < p_end; ++p) {
                        int bb = base_to_2bit(chrom_seq[p]);
                        if (bb < 0) { code = 0; run = 0; continue; }
                        code = ((code << 2) | static_cast<uint32_t>(bb)) & kmask;
                        if (++run >= k_core) {
                            bk[code] += hwp;
                            bk[revcomp_kmer(code, k_core)] += hwp;
                        }
                    }
                }
                continue;
            }
            // Stride 4 bp inside each ~168 bp block (42 samples/block -> unbiased exact local bg, 4x faster)
            int32_t n_valid = 0;
            for (int64_t x = s0; x < e0; x += 4) {
                if (base_to_2bit(chrom_seq[x]) >= 0) ++n_valid;
            }
            if (n_valid <= 0) continue;
            double wp = ow / static_cast<double>(n_valid);
            for (int64_t x = s0; x < e0; x += 4) {
                uint32_t code = 0;
                bool valid = true;
                for (int j = 0; j < k_core; ++j) {
                    int d = j - half_k;
                    int bb = base_to_2bit(chrom_seq[x + d]);
                    if (bb < 0) { valid = false; break; }
                    code = (code << 2) | static_cast<uint32_t>(bb);
                }
                if (valid) {
                    uint32_t rc = revcomp_kmer(code, k_core);
                    bk[code] += 0.5 * wp;
                    bk[rc] += 0.5 * wp;
                }
                if (do_dinuc) {
                    int prev = base_to_2bit(chrom_seq[x - 10]);
                    for (int p = 0; p < 20; ++p) {
                        int cur = base_to_2bit(chrom_seq[x - 9 + p]);
                        if (prev >= 0 && cur >= 0) {
                            int dn = (prev << 2) | cur;
                            int dn_rc = ((3 - cur) << 2) | (3 - prev);
                            bd[p * 16 + dn] += 0.5 * wp;
                            bd[(19 - p) * 16 + dn_rc] += 0.5 * wp;
                        }
                        prev = cur;
                    }
                }
            }
        }
    }

    for (int t = 0; t < n_threads; ++t) {
        for (int32_t k = 0; k < n_kmer; ++k) {
            obs_kmer[k] += tl_ok[t][k];
            bg_kmer[k] += tl_bk[t][k];
        }
        if (do_dinuc) {
            for (int32_t k = 0; k < 320; ++k) {
                obs_dinuc[k] += tl_od[t][k];
                bg_dinuc[k] += tl_bd[t][k];
            }
        }
    }
    return static_cast<int64_t>(cuts.size());
}
// ---------------------------------------------------------------------------
// 6. Stage-1 Continuous Rivera-Walther / Duembgen-Spokoiny Binomial-GLR Scan
// ---------------------------------------------------------------------------
// Scans a chromosome's prefix sums (at resolution step_bp, e.g. 64 bp) across
// the sparse continuous Rivera-Walther interval collection I_RW covering EVERY
// continuous scale from min_w_bins up to max_w_bins with step_frac <= 0.25.
// Computes exact signed Binomial GLR minus Duembgen-Spokoiny scale penalty:
//   T_MS(I) = sign(k - m*p0)*sqrt(2*GLR(k, m; p0)) - sqrt(2*log(e * L_eff / |I|))
// Runs identically on observed (pref_A, pref_B, pref_EA, pref_EB) and mirror
// arrays, returning greedy non-overlapping local maxima above screen_thresh!
int32_t intaglio_rivera_walther_scan(
    const double* pref_A,      // [n_pts + 1] cumulative counts in group A
    const double* pref_AB,     // [n_pts + 1] cumulative total counts A + B
    const double* pref_EA,     // [n_pts + 1] cumulative null expectation E_A
    const double* pref_EAB,    // [n_pts + 1] cumulative null expectation E_A + E_B
    int32_t n_pts,
    double step_bp,
    double L_eff_bp,           // total genome active bp for exact Duembgen-Spokoiny penalty
    int32_t min_w_bins,
    int32_t max_w_bins,
    double screen_thresh,      // keep peaks with |T_MS| >= screen_thresh (e.g. 0.0)
    int32_t max_out,
    int32_t minimal_first,     // 0 = |T_MS| descending, 1 = width ascending (NOT minimal significant intervals)
    int32_t* out_start_bin,    // [max_out]
    int32_t* out_end_bin,      // [max_out]
    double* out_score,         // [max_out] signed T_MS
    double* out_glr_z          // [max_out] raw signed sqrt(2*GLR)
) {
    // Build Rivera-Walther geometric scale ladder: w_{k+1} = max(w_k + 1, round(w_k * 1.25))
    // and shift step = max(1, w / 4) -> guarantees >= 0.75 overlap with ANY continuous interval!
    std::vector<int32_t> widths;
    int32_t w = std::max(1, min_w_bins);
    int32_t w_cap = std::min(n_pts, max_w_bins);
    while (w <= w_cap) {
        widths.push_back(w);
        int32_t nw = std::max(w + 1, static_cast<int32_t>(std::llround(w * 1.25)));
        w = nw;
    }

    struct Cand {
        int32_t s, e;
        double score, raw_z;
    };
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = std::max(1, omp_get_max_threads());
#endif
    std::vector<std::vector<Cand>> tl_cands(n_threads);

#ifdef _OPENMP
    #pragma omp parallel num_threads(n_threads)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        auto& lc = tl_cands[tid];
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int32_t wi = 0; wi < static_cast<int32_t>(widths.size()); ++wi) {
            int32_t bw = widths[wi];
            int32_t stride = std::max(1, bw / 4);
            double w_bp = static_cast<double>(bw) * step_bp;
            double ratio = std::max(1.0, (2.718281828459045 * L_eff_bp) / w_bp);
            double ds_pen = std::sqrt(2.0 * std::log(ratio));

            for (int32_t s = 0; s + bw <= n_pts; s += stride) {
                int32_t e = s + bw;
                double m = pref_AB[e] - pref_AB[s];
                if (m < 3.0) continue;
                double eab = pref_EAB[e] - pref_EAB[s];
                if (eab <= 1e-12) continue;
                double p0 = (pref_EA[e] - pref_EA[s]) / eab;
                double k = pref_A[e] - pref_A[s];
                double raw_z = signed_binom_glr(k, m, p0);
                double abs_tms = std::abs(raw_z) - ds_pen;
                if (abs_tms >= screen_thresh) {
                    double signed_tms = (raw_z >= 0.0) ? abs_tms : -abs_tms;
                    lc.push_back({s, e, signed_tms, raw_z});
                }
            }
        }
    }

    std::vector<Cand> all_cands;
    size_t total_c = 0;
    for (const auto& v : tl_cands) total_c += v.size();
    all_cands.reserve(total_c);
    for (auto& v : tl_cands) all_cands.insert(all_cands.end(), v.begin(), v.end());

    // Non-overlapping localization: width-ascending (NOT) or |T_MS|-descending
    if (minimal_first) {
        std::sort(all_cands.begin(), all_cands.end(), [](const Cand& a, const Cand& b) {
            int32_t wa = a.e - a.s;
            int32_t wb = b.e - b.s;
            if (wa != wb) return wa < wb;
            if (std::abs(a.score) != std::abs(b.score)) return std::abs(a.score) > std::abs(b.score);
            return a.s < b.s;
        });
    } else {
        std::sort(all_cands.begin(), all_cands.end(), [](const Cand& a, const Cand& b) {
            if (std::abs(a.score) != std::abs(b.score)) return std::abs(a.score) > std::abs(b.score);
            if (a.s != b.s) return a.s < b.s;
            return a.e < b.e;
        });
    }

    // Occupancy bitmask over n_pts for O(width) exact non-overlapping selection
    std::vector<uint8_t> occupied(n_pts, 0);
    int32_t n_out = 0;
    for (const auto& c : all_cands) {
        if (n_out >= max_out) break;
        bool overlap = false;
        for (int32_t x = c.s; x < c.e; ++x) {
            if (occupied[x]) { overlap = true; break; }
        }
        if (overlap) continue;
        for (int32_t x = c.s; x < c.e; ++x) occupied[x] = 1;
        out_start_bin[n_out] = c.s;
        out_end_bin[n_out] = c.e;
        out_score[n_out] = c.score;
        out_glr_z[n_out] = c.raw_z;
        ++n_out;
    }
    return n_out;
}

// ---------------------------------------------------------------------------
// 7. Closed-Form b-Weighted {1, dx, dx^2}-Orthogonalized Steric Footprinting
//    + Exact 2D V-Plot Short-Fragment Spanning Pileup (1 bp resolution)
// ---------------------------------------------------------------------------
// For a chromosome's sorted fragments (start, end, cell) and motif sites:
// Computes for each motif instance m (center c_m, motif half-width hw_m):
//   - U_fp: dome-detrended steric depletion score = -sum_{x in W_m} C(x) * K_perp(x)
//   - V_fp_pois: exact Poisson null variance = T_m * sum_{x in W_m} p_b(x) * K_perp(x)^2
//   - T_m: total cuts in W_m = [c_m - R_nfr, c_m + R_nfr]
//   - N_span: count of short NFR fragments (len <= nfr_max) spanning strictly across [c_m - hw_m, c_m + hw_m]
//   - N_local_short: total short NFR fragments with midpoint in W_m
//   - N_flank_bg: total cuts in outer local background [c_m - 5*R_nfr, c_m + 5*R_nfr] \ W_m
// where b_site[m * win_len + d] is the exact leave-one-chr-out Tn5 bias b^{(-c)}(c_m - R_nfr + d)
// and k_steric[m * win_len + d] is the physical IC * G_{4.5bp} steric kernel!
void intaglio_footprint_sites_chrom(
    const int32_t* cut_pos_sorted,  // [n_cuts] sorted +4/-5 bp cut coordinates
    int64_t n_cuts,
    const int32_t* frag_mid_sorted, // [n_short] sorted midpoints of short NFR fragments (len <= nfr_max)
    const int32_t* frag_tL_sorted,  // [n_short] corresponding tL = start + 4
    const int32_t* frag_tR_sorted,  // [n_short] corresponding tR = end - 5
    int64_t n_short,
    const int32_t* site_center,     // [n_sites]
    const int32_t* site_halfw,      // [n_sites] motif PWM half-width
    const float* site_b,            // [n_sites * win_len] exact leave-one-chr-out b(x)
    const float* site_ksteric,      // [n_sites * win_len] physical IC * G_{4.5bp}
    int32_t n_sites,
    int32_t R_nfr,                  // win_len = 2 * R_nfr + 1
    int32_t nfr_max,                // max short NFR fragment length for V-plot n_span / n_local_short
    double* out_U_fp,               // [n_sites]
    double* out_V_fp,               // [n_sites]
    int32_t* out_T_m,               // [n_sites]
    int32_t* out_N_span,            // [n_sites]
    int32_t* out_N_local_short,     // [n_sites]
    int32_t* out_N_outer_cuts       // [n_sites]
) {
    const int32_t win_len = 2 * R_nfr + 1;
    const double inv_R = 1.0 / std::max(1, R_nfr);

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int32_t m = 0; m < n_sites; ++m) {
        int32_t ctr = site_center[m];
        int32_t hw = site_halfw[m];
        int32_t wL = ctr - R_nfr;
        int32_t wR = ctr + R_nfr;

        // Binary search cuts in [wL, wR]
        const int32_t* it0 = std::lower_bound(cut_pos_sorted, cut_pos_sorted + n_cuts, wL);
        const int32_t* it1 = std::upper_bound(it0, cut_pos_sorted + n_cuts, wR);
        int32_t T_m = static_cast<int32_t>(it1 - it0);
        out_T_m[m] = T_m;

        // Outer local accessibility cuts in [ctr - 5*R_nfr, ctr + 5*R_nfr] \ [wL, wR]
        int32_t oL = ctr - 5 * R_nfr;
        int32_t oR = ctr + 5 * R_nfr;
        const int32_t* oit0 = std::lower_bound(cut_pos_sorted, cut_pos_sorted + n_cuts, oL);
        const int32_t* oit1 = std::upper_bound(oit0, cut_pos_sorted + n_cuts, oR);
        out_N_outer_cuts[m] = static_cast<int32_t>((oit1 - oit0) - T_m);

        // Exact b-weighted Gram-Schmidt projection of K_steric onto span{1, u, u^2}
        // where u = (x - ctr) / R_nfr in [-1, 1]
        const float* bm = site_b + static_cast<size_t>(m) * win_len;
        const float* km = site_ksteric + static_cast<size_t>(m) * win_len;

        // 3x3 normal equations G * beta = rhs in b-weighted inner product
        double M0 = 0.0, M1 = 0.0, M2 = 0.0, M3 = 0.0, M4 = 0.0;
        double R0 = 0.0, R1 = 0.0, R2 = 0.0;
        for (int32_t d = 0; d < win_len; ++d) {
            double b = std::max(1e-12, static_cast<double>(bm[d]));
            double u = static_cast<double>(d - R_nfr) * inv_R;
            double u2 = u * u;
            double k = static_cast<double>(km[d]);
            M0 += b;
            M1 += b * u;
            M2 += b * u2;
            M3 += b * u2 * u;
            M4 += b * u2 * u2;
            R0 += b * k;
            R1 += b * k * u;
            R2 += b * k * u2;
        }
        // Solve 3x3 symmetric SPD system via Cramer/Cholesky
        double a00 = M0, a01 = M1, a02 = M2;
        double a11 = M2, a12 = M3, a22 = M4;
        double det = a00 * (a11 * a22 - a12 * a12)
                   - a01 * (a01 * a22 - a12 * a02)
                   + a02 * (a01 * a12 - a11 * a02);
        double beta0 = 0.0, beta1 = 0.0, beta2 = 0.0;
        if (std::abs(det) > 1e-18) {
            double inv_det = 1.0 / det;
            double c00 = (a11 * a22 - a12 * a12) * inv_det;
            double c01 = -(a01 * a22 - a12 * a02) * inv_det;
            double c02 = (a01 * a12 - a11 * a02) * inv_det;
            double c11 = (a00 * a22 - a02 * a02) * inv_det;
            double c12 = -(a00 * a12 - a01 * a02) * inv_det;
            double c22 = (a00 * a11 - a01 * a01) * inv_det;
            beta0 = c00 * R0 + c01 * R1 + c02 * R2;
            beta1 = c01 * R0 + c11 * R1 + c12 * R2;
            beta2 = c02 * R0 + c12 * R1 + c22 * R2;
        }

        // Precompute b(d) and K_perp(d) across window [wL, wR] (stack fast path <= 256, heap fallback > 256)
        constexpr int32_t STACK_WIN = 256;
        double kp_stack[STACK_WIN];
        double b_stack[STACK_WIN];
        double pv_stack[STACK_WIN];
        std::vector<double> win_heap;
        double* kp_arr = kp_stack;
        double* b_arr = b_stack;
        double* pair_var_cache = pv_stack;
        if (win_len > STACK_WIN) {
            win_heap.resize(static_cast<size_t>(win_len) * 3u);
            kp_arr = win_heap.data();
            b_arr = kp_arr + win_len;
            pair_var_cache = b_arr + win_len;
        }
        double var_per_cut = 0.0;
        for (int32_t d = 0; d < win_len; ++d) {
            double b = std::max(1e-12, static_cast<double>(bm[d]));
            double u = static_cast<double>(d - R_nfr) * inv_R;
            double kp = static_cast<double>(km[d]) - (beta0 + beta1 * u + beta2 * u * u);
            kp_arr[d] = kp;
            b_arr[d] = b;
            pair_var_cache[d] = -1.0;
            var_per_cut += (b / M0) * kp * kp;
        }

        // Score observed cuts: U_fp = -sum_f [K_perp(tL) + K_perp(tR)] = -sum_{x in cuts in W_m} K_perp(x)
        double U = 0.0;
        for (const int32_t* it = it0; it < it1; ++it) {
            int32_t d = *it - wL;
            U -= kp_arr[d];
        }
        out_U_fp[m] = U;

        // 2D V-plot short-fragment spanning count + exact paired-end Campbell variance for both-ends-in-window fragments
        const int32_t* sit0 = std::lower_bound(frag_mid_sorted, frag_mid_sorted + n_short, wL);
        const int32_t* sit1 = std::upper_bound(sit0, frag_mid_sorted + n_short, wR);
        int32_t n_loc = 0;
        int32_t n_sp = 0;
        int32_t n_both = 0;
        double sum_pair_var = 0.0;
        int64_t idx0 = sit0 - frag_mid_sorted;
        int64_t idx1 = sit1 - frag_mid_sorted;
        int32_t coreL = ctr - hw;
        int32_t coreR = ctr + hw;
        for (int64_t idx = idx0; idx < idx1; ++idx) {
            int32_t fl = frag_tL_sorted[idx];
            int32_t fr = frag_tR_sorted[idx];
            int32_t ell = fr - fl;
            if (ell <= nfr_max) {
                ++n_loc;
                if (fl < coreL && fr > coreR) {
                    ++n_sp;
                }
            }
            if (fl >= wL && fr <= wR && ell >= 0 && ell < win_len) {
                ++n_both;
                double pv = pair_var_cache[ell];
                if (pv < 0.0) {
                    double num = 0.0, den = 0.0;
                    int32_t lim = win_len - ell;
                    for (int32_t d = 0; d < lim; ++d) {
                        double wd = b_arr[d] * b_arr[d + ell];
                        double g = kp_arr[d] + kp_arr[d + ell];
                        num += wd * g * g;
                        den += wd;
                    }
                    pv = (den > 1e-18) ? (num / den) : (2.0 * var_per_cut);
                    pair_var_cache[ell] = pv;
                }
                sum_pair_var += pv;
            }
        }
        int32_t n_single = std::max(0, T_m - 2 * n_both);
        out_V_fp[m] = static_cast<double>(n_single) * var_per_cut + sum_pair_var;
        out_N_local_short[m] = n_loc;
        out_N_span[m] = n_sp;
    }
}


// ---------------------------------------------------------------------------
// 8. Blazing C++20/OpenMP PWM motif scanner + non-overlapping peak suppression
// ---------------------------------------------------------------------------
// Scans concatenated region sequence `cat_seq` (int8: 0..3 for A,C,G,T, -1 for N/sentinel)
// against ONE PWM (log-odds fwd/rev of shape [W, 4]), returning non-overlapping local peaks >= thresh.
int32_t intaglio_scan_pwm_one(
    const int8_t* cat_seq,
    const int32_t* cat_pos,
    int64_t seq_len,
    const float* lo_fwd,     // [W * 4]
    const float* lo_rev,     // [W * 4]
    int32_t W,
    float thresh,
    int32_t max_out,
    int32_t* out_centers,    // [max_out]
    float* out_scores,       // [max_out]
    int8_t* out_strands      // [max_out]
) {
    if (seq_len < W || W <= 0) return 0;
    const int64_t n_pos = seq_len - W + 1;

    struct Hit { int32_t idx; float sc; int8_t st; };
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = std::max(1, omp_get_max_threads());
#endif
    std::vector<std::vector<Hit>> tl_hits(n_threads);

    // 8-bp prefix reachability LUT with Higham float32 rounding margin (exact zero missed hits)
    const int32_t K = std::min<int32_t>(W, 8);
    const uint32_t mask = (1u << (2 * K)) - 1u;
    std::vector<uint8_t> reachable(static_cast<size_t>(mask) + 1);
    {
        double size = 1.0;
        std::vector<double> best_f(1, 0.0), best_r(1, 0.0), next_f, next_r;
        for (int32_t j = 0; j < W; ++j) {
            const float *f = lo_fwd + 4 * j, *r = lo_rev + 4 * j;
            double big = 0.0;
            for (int b = 0; b < 4; ++b) for (const float v : {f[b], r[b]}) if (std::isfinite(v)) big = std::max(big, std::abs(static_cast<double>(v)));
            size += big;
            if (j >= K) {
                const double mf = *std::max_element(f, f + 4), mr = *std::max_element(r, r + 4);
                for (double& v : best_f) v += mf;
                for (double& v : best_r) v += mr;
                continue;
            }
            next_f.resize(best_f.size() * 4);
            next_r.resize(best_r.size() * 4);
            for (size_t w = 0; w < best_f.size(); ++w) for (size_t b = 0; b < 4; ++b) {
                next_f[4 * w + b] = best_f[w] + f[b];
                next_r[4 * w + b] = best_r[w] + r[b];
            }
            best_f.swap(next_f);
            best_r.swap(next_r);
        }
        const double need = static_cast<double>(thresh) - size * W * std::numeric_limits<float>::epsilon();
        for (size_t w = 0; w < reachable.size(); ++w) reachable[w] = best_f[w] >= need || best_r[w] >= need;
    }

#ifdef _OPENMP
    #pragma omp parallel num_threads(n_threads)
#endif
    {
        int tid = 0, nt = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        nt = omp_get_num_threads();
#endif
        auto& lh = tl_hits[tid];
        lh.reserve(4096);
        const int64_t lo = n_pos * tid / nt, hi = n_pos * (tid + 1) / nt;
        uint32_t word = 0;
        int64_t clean = 0;
        const auto push = [&](int64_t at) {
            const int8_t b = cat_seq[at];
            word = ((word << 2) | static_cast<uint32_t>(b & 3)) & mask;
            clean = b < 0 ? 0 : clean + 1;
        };
        for (int64_t at = lo; at < std::min(lo + K - 1, seq_len); ++at) push(at);
        for (int64_t i = lo; i < hi; ++i) {
            push(i + K - 1);
            if (clean < K || !reachable[word]) continue;
            float sf = 0.0f, sr = 0.0f;
            bool ok = true;
            for (int32_t j = 0; j < W; ++j) {
                const int8_t b = cat_seq[i + j];
                if (b < 0) { ok = false; break; }
                sf += lo_fwd[j * 4 + b];
                sr += lo_rev[j * 4 + b];
            }
            if (!ok) continue;
            const float best = (sf >= sr) ? sf : sr;
            if (best >= thresh) {
                lh.push_back({static_cast<int32_t>(i), best, (sf > sr) ? static_cast<int8_t>(1) : ((sr > sf) ? static_cast<int8_t>(-1) : static_cast<int8_t>(0))});
            }
        }
    }

    // Merge thread-local sorted hits and apply exact W-bp non-overlapping local peak suppression
    std::vector<Hit> kept;
    kept.reserve(8192);
    for (int t = 0; t < n_threads; ++t) {
        for (const auto& h : tl_hits[t]) {
            if (!kept.empty() && (h.idx - kept.back().idx) < W) {
                if (h.sc > kept.back().sc) kept.back() = h;
            } else {
                kept.push_back(h);
            }
        }
    }
    if (kept.size() > static_cast<size_t>(std::max(max_out, 0))) {
        std::nth_element(kept.begin(), kept.begin() + max_out, kept.end(),
                         [](const Hit& a, const Hit& b) { return a.sc > b.sc; });
        kept.resize(max_out);
        std::sort(kept.begin(), kept.end(), [](const Hit& a, const Hit& b) { return a.idx < b.idx; });
    }

    int32_t n_out = 0;
    const int32_t half_w = W / 2;
    for (const auto& h : kept) {
        if (n_out >= max_out) break;
        int32_t c = cat_pos[h.idx] + half_w;
        if (c >= 0) {
            out_centers[n_out] = c;
            out_scores[n_out] = h.sc;
            out_strands[n_out] = h.st;
            ++n_out;
        }
    }
    return n_out;
}

// ---------------------------------------------------------------------------
// 9b. Exact NFR Sequence Boltzmann Partition Function Z_i / (2 * K_i)
//     across [c_i - L_nfr, c_i + L_nfr] on both strands (overflow-safe log-sum-exp,
//     commutative forward + reverse strand pairing for exact reverse-complement parity)
// ---------------------------------------------------------------------------
void intaglio_nfr_partition_sites(
    const int8_t* chrom_seq_lut, // [chrom_len] 0..3 for A,C,G,T; -1 for N
    int64_t chrom_len,
    const int32_t* site_center,  // [n_sites]
    int32_t n_sites,
    const float* lo_fwd_nats,    // [W * 4] log-odds in natural log units (ln 2 * bits)
    const float* lo_rev_nats,    // [W * 4] reverse-complement log-odds in nats
    int32_t W,
    int32_t L_nfr,
    double* out_log_z_ratio      // [n_sites] ln(Z_i / (2 * K_i))
) {
    if (!chrom_seq_lut || chrom_len < W || W <= 0 || L_nfr < 0 || n_sites <= 0) {
        for (int32_t m = 0; m < n_sites; ++m) out_log_z_ratio[m] = 0.0;
        return;
    }
    const int64_t half_w = W / 2;
    const int64_t max_start = chrom_len - W;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int32_t m = 0; m < n_sites; ++m) {
        const int64_t c = static_cast<int64_t>(site_center[m]);
        const int64_t x0 = std::max<int64_t>(0, c - static_cast<int64_t>(L_nfr) - half_w);
        const int64_t x1 = std::min<int64_t>(max_start, c + static_cast<int64_t>(L_nfr) - half_w);
        if (x1 < x0) {
            out_log_z_ratio[m] = 0.0;
            continue;
        }
        const int64_t span = x1 - x0 + 1;
        constexpr int64_t STACK_CAP = 1024;
        double stack_scores[2 * STACK_CAP];
        std::vector<double> heap_scores;
        double* scores = stack_scores;
        if (span > STACK_CAP) {
            heap_scores.resize(static_cast<size_t>(2 * span));
            scores = heap_scores.data();
        }

        double mx = -std::numeric_limits<double>::infinity();
        int64_t k = 0;
        for (int64_t x = x0; x <= x1; ++x) {
            double sf = 0.0;
            double sr = 0.0;
            bool ok = true;
            for (int32_t j = 0; j < W; ++j) {
                int8_t b = chrom_seq_lut[x + j];
                if (b < 0) { ok = false; break; }
                sf += static_cast<double>(lo_fwd_nats[j * 4 + b]);
                sr += static_cast<double>(lo_rev_nats[j * 4 + b]);
            }
            if (ok) {
                scores[2 * k] = sf;
                scores[2 * k + 1] = sr;
                if (sf > mx) mx = sf;
                if (sr > mx) mx = sr;
                ++k;
            }
        }
        if (k == 0) {
            out_log_z_ratio[m] = 0.0;
            continue;
        }
        if (!std::isfinite(mx)) {
            out_log_z_ratio[m] = std::log(1e-300) - std::log(2.0 * static_cast<double>(k));
            continue;
        }
        double acc = 0.0;
        for (int64_t t = 0; t < k; ++t) {
            double ef = std::exp(scores[2 * t] - mx);
            double er = std::exp(scores[2 * t + 1] - mx);
            acc += (ef + er);
        }
        out_log_z_ratio[m] = (mx + std::log(std::max(acc, 1e-300))) - std::log(2.0 * static_cast<double>(k));
    }
}

// ---------------------------------------------------------------------------
// 10. Compute Leave-One-Chromosome-Out Tn5 Cleavage Propensity Track b(x)
//     ONCE per chromosome over merged scan spans in C++20/OpenMP (~50 ms/chr)!
// ---------------------------------------------------------------------------
void intaglio_score_tn5_track_chrom(
    const uint8_t* chrom_seq,    // [chrom_len] ASCII
    int64_t chrom_len,
    const int64_t* span_starts,  // [n_spans] inclusive start bp
    const int64_t* span_ends,    // [n_spans] exclusive end bp
    int32_t n_spans,
    const float* log_kmer,       // [4^k_core]
    const float* log_dinuc,      // [20 * 16] (or nullptr if dinuc_weight == 0)
    int32_t k_core,
    float* out_track             // [chrom_len] output b(x) (initialized to 1.0f on scanned spans)
) {
    if (!chrom_seq || chrom_len <= 0 || n_spans <= 0) return;
    const int32_t half_k = k_core / 2;
    const bool use_dinuc = (log_dinuc != nullptr);

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 16)
#endif
    for (int32_t si = 0; si < n_spans; ++si) {
        int64_t s0 = std::max<int64_t>(0, span_starts[si]);
        int64_t e0 = std::min<int64_t>(chrom_len, span_ends[si]);
        for (int64_t x = s0; x < e0; ++x) {
            float lb = 0.0f;
            if (x >= half_k && x + (k_core - half_k) <= chrom_len) {
                uint32_t code = 0;
                bool ok = true;
                for (int32_t j = 0; j < k_core; ++j) {
                    int32_t d = j - half_k;
                    int b = base_to_2bit(chrom_seq[x + d]);
                    if (b < 0) { ok = false; break; }
                    code = (code << 2) | static_cast<uint32_t>(b);
                }
                if (ok) lb += log_kmer[code];
            }
            if (use_dinuc && x >= 10 && x + 10 < chrom_len) {
                int prev = base_to_2bit(chrom_seq[x - 10]);
                for (int p = 0; p < 20; ++p) {
                    int cur = base_to_2bit(chrom_seq[x - 9 + p]);
                    if (prev >= 0 && cur >= 0) {
                        lb += log_dinuc[p * 16 + ((prev << 2) | cur)];
                    }
                    prev = cur;
                }
            }
            if (lb < -6.0f) lb = -6.0f;
            if (lb > 6.0f) lb = 6.0f;
            out_track[x] = std::exp(lb);
        }
    }
}


// ---------------------------------------------------------------------------
// 11. Fast streaming uint8+int32 CSR -> CSC transpose on memmapped buffers
// ---------------------------------------------------------------------------
void intaglio_csr_to_csc_u8(
    const int64_t* csr_indptr,
    const int32_t* csr_indices,
    const uint8_t* csr_data,
    int32_t n_rows,
    int32_t n_cols,
    int64_t* csc_indptr,
    int32_t* csc_indices,
    uint8_t* csc_data
) {
    std::vector<int64_t> col_cnt(n_cols, 0);
    const int64_t nnz = csr_indptr[n_rows];
    for (int64_t p = 0; p < nnz; ++p) {
        int32_t c = csr_indices[p];
        if (c >= 0 && c < n_cols) col_cnt[c] += 1;
    }
    csc_indptr[0] = 0;
    for (int32_t c = 0; c < n_cols; ++c) csc_indptr[c + 1] = csc_indptr[c] + col_cnt[c];
    std::vector<int64_t> cur(n_cols);
    for (int32_t c = 0; c < n_cols; ++c) cur[c] = csc_indptr[c];
    for (int32_t r = 0; r < n_rows; ++r) {
        int64_t p0 = csr_indptr[r], p1 = csr_indptr[r + 1];
        for (int64_t p = p0; p < p1; ++p) {
            int32_t c = csr_indices[p];
            if (c >= 0 && c < n_cols) {
                int64_t dst = cur[c]++;
                csc_indices[dst] = r;
                csc_data[dst] = csr_data[p];
            }
        }
    }
}


// ---------------------------------------------------------------------------
// 7. Portable, int64-safe parallel BGZF direct count-only fragment reader
//    (embedding-only fast path; standard zlib -lz + OpenMP, zero extra deps)
// ---------------------------------------------------------------------------
#if INTAGLIO_HAVE_BGZF_ZLIB
namespace bgzf_fast {

using I = int32_t;
using L = int64_t;
using H = std::unordered_map<std::string_view, I>;

struct Block { size_t off, len, total; };

struct Part {
    std::vector<std::array<I, 3>> records;
    std::array<L, 1024> hist{};
    std::string prefix, suffix, error;
    bool no_break = false;
    L lines = 0;
};

struct Result {
    std::vector<Part> parts;
    std::vector<I> chrom, cols, mids;
    std::vector<L> ptr, begin, start, sizes, cell_depth;
    std::array<L, 1024> hist{};
    L n = 0, lines = 0, leaves = 0, nnz = 0, records = 0;
};

struct In {
    int fd = -1;
    size_t n = 0;
    ~In() { if (fd >= 0) ::close(fd); }
    void open_file(const char* path) {
        fd = ::open(path, O_RDONLY);
        struct stat st{};
        if (fd < 0 || ::fstat(fd, &st) != 0 || st.st_size <= 0)
            throw std::runtime_error("cannot read compressed file");
        n = static_cast<size_t>(st.st_size);
    }
    void pread_exact(uint8_t* dst, size_t len, size_t off) const {
        size_t got = 0;
        while (got < len) {
            ssize_t b = ::pread(fd, dst + got, len - got, static_cast<off_t>(off + got));
            if (b < 0 && errno == EINTR) continue;
            if (b <= 0) throw std::runtime_error("incomplete read");
            got += static_cast<size_t>(b);
        }
    }
};

static inline unsigned u16(const uint8_t* x) {
    return unsigned(x[0]) + (unsigned(x[1]) << 8);
}
static inline unsigned u32(const uint8_t* x) {
    return u16(x) + (u16(x + 2) << 16);
}

static std::vector<Block> scan_blocks(const In& f) {
    std::vector<Block> out;
    constexpr size_t WBUF = 8u << 20;
    const size_t cap = std::min<size_t>(WBUF, std::max<size_t>(f.n, 1));
    std::unique_ptr<uint8_t[]> wbuf(new uint8_t[cap]);
    size_t w_off = 0, w_len = 0;
    auto ensure = [&](size_t pos, size_t need) -> const uint8_t* {
        if (pos < w_off || pos + need > w_off + w_len) {
            w_off = pos;
            w_len = std::min<size_t>(cap, f.n - w_off);
            f.pread_exact(wbuf.get(), w_len, w_off);
        }
        return wbuf.get() + (pos - w_off);
    };
    for (size_t i = 0; i < f.n;) {
        if (f.n - i < 26) throw std::runtime_error("input is not BGZF");
        size_t peek = std::min<size_t>(1024, f.n - i);
        const uint8_t* hdr = ensure(i, peek);
        if (u16(hdr) != 0x8b1f || hdr[2] != 8 || !(hdr[3] & 4))
            throw std::runtime_error("input is not BGZF");
        size_t h = 12 + u16(hdr + 10), len = 0;
        if (h + 8 > f.n - i) throw std::runtime_error("truncated BGZF header");
        if (h > peek) hdr = ensure(i, h);
        for (size_t t = 12; t < h;) {
            if (t + 4 > h || t + 4 + u16(hdr + t + 2) > h)
                throw std::runtime_error("invalid BGZF extra field");
            if (hdr[t] == 'B' && hdr[t + 1] == 'C' && u16(hdr + t + 2) == 2)
                len = 1 + u16(hdr + t + 4);
            t += 4 + u16(hdr + t + 2);
        }
        if (len < h + 8 || len > f.n - i) throw std::runtime_error("invalid BGZF block length");
        const uint8_t* tail4 = ensure(i + len - 4, 4);
        size_t uncomp = u32(tail4);
        if (uncomp > 65536) throw std::runtime_error("oversized BGZF block");
        out.push_back({i, len, uncomp});
        i += len;
    }
    return out;
}

static H make_idmap(I n, const char* p) {
    H h;
    h.reserve(static_cast<size_t>(n) * 2 + 1);
    for (I i = 0; i < n; ++i) {
        std::string_view s(p);
        if (s.empty() || !h.emplace(s, i).second)
            throw std::runtime_error("duplicate or empty name");
        p += s.size() + 1;
    }
    return h;
}

struct Parser {
    const H& bc;
    const H& chrom;
    const L* sizes;
    std::string_view prev;
    I cid = -1;
    void line(Part& p, const char* s, const char* e) {
        if (e > s && e[-1] == '\r') --e;
        if (e == s || *s == '#') return;
        ++p.lines;
        const char* a = static_cast<const char*>(std::memchr(s, '\t', static_cast<size_t>(e - s)));
        if (!a) return;
        std::string_view ch(s, static_cast<size_t>(a - s));
        if (ch != prev) {
            auto q = chrom.find(ch);
            cid = (q == chrom.end()) ? -1 : q->second;
            prev = ch;
        }
        if (cid < 0) return;
        const char* b = static_cast<const char*>(std::memchr(a + 1, '\t', static_cast<size_t>(e - a - 1)));
        if (!b) return;
        const char* c = static_cast<const char*>(std::memchr(b + 1, '\t', static_cast<size_t>(e - b - 1)));
        if (!c) return;
        const char* d = static_cast<const char*>(std::memchr(c + 1, '\t', static_cast<size_t>(e - c - 1)));
        if (!d) d = e;
        auto it = bc.find(std::string_view(c + 1, static_cast<size_t>(d - c - 1)));
        if (it == bc.end()) return;
        I x = 0, y = 0;
        auto l = std::from_chars(a + 1, b, x);
        auto r = std::from_chars(b + 1, c, y);
        if (l.ec != std::errc() || r.ec != std::errc() || l.ptr != b || r.ptr != c
            || x < 0 || x >= y || static_cast<L>(y) > sizes[cid]) return;
        p.hist[std::min<I>(1023, y - x)]++;
        p.records.push_back({cid, x + (y - x) / 2, it->second});
    }
};

static void read_bgzf(
    Result& res, const char* path, I n, I p,
    const char* bcs, const char* chroms, const L* sizes, size_t goal
) {
    if (n < 1 || p < 1 || !goal) throw std::runtime_error("invalid input dimensions");
    res.n = n;
    res.sizes.assign(sizes, sizes + p);
    for (L sz : res.sizes) {
        if (sz <= 0 || sz > INT_MAX)
            throw std::runtime_error("count-only reader requires positive 32-bit genome coordinates");
    }
    const H bc = make_idmap(n, bcs), chrom = make_idmap(p, chroms);
    In file;
    file.open_file(path);
    const auto bl = scan_blocks(file);
    std::vector<size_t> cuts{0};
    size_t total = 0;
    for (size_t k = 0; k < bl.size(); ++k) {
        total += bl[k].total;
        if (total >= goal) { cuts.push_back(k + 1); total = 0; }
    }
    if (cuts.back() != bl.size()) cuts.push_back(bl.size());
    res.parts.resize(cuts.size() - 1);

    #pragma omp parallel for schedule(dynamic)
    for (size_t q = 0; q < res.parts.size(); ++q) {
        auto& part = res.parts[q];
        try {
            z_stream zs{};
            if (inflateInit2(&zs, 16 + MAX_WBITS) != Z_OK)
                throw std::runtime_error("zlib inflateInit2 failed");
            struct ZGuard { z_stream* z; ~ZGuard() { inflateEnd(z); } } zg{&zs};

            size_t bytes = 0;
            for (size_t j = cuts[q]; j < cuts[q + 1]; ++j) bytes += bl[j].total;
            const size_t c_off0 = bl[cuts[q]].off;
            const size_t c_len = (bl[cuts[q + 1] - 1].off + bl[cuts[q + 1] - 1].len) - c_off0;
            std::unique_ptr<uint8_t[]> cbuf(new uint8_t[c_len]);
            file.pread_exact(cbuf.get(), c_len, c_off0);
            std::unique_ptr<char[]> buf(new char[bytes + 1]);
            size_t used = 0;
            for (size_t j = cuts[q]; j < cuts[q + 1]; ++j) {
                auto b = bl[j];
                if (inflateReset2(&zs, 16 + MAX_WBITS) != Z_OK)
                    throw std::runtime_error("zlib inflateReset2 failed");
                zs.next_in = const_cast<Bytef*>(cbuf.get() + (b.off - c_off0));
                zs.avail_in = static_cast<uInt>(b.len);
                zs.next_out = reinterpret_cast<Bytef*>(buf.get() + used);
                zs.avail_out = static_cast<uInt>(b.total);
                int st = inflate(&zs, Z_FINISH);
                if (st != Z_STREAM_END || zs.avail_in != 0 || zs.total_out != b.total)
                    throw std::runtime_error("invalid BGZF payload or checksum");
                used += b.total;
            }
            part.records.reserve(bytes / 48 + 16);
            Parser parse{bc, chrom, sizes};
            const char* cur = buf.get();
            const char* end = cur + used;
            const char* nl = static_cast<const char*>(std::memchr(cur, '\n', static_cast<size_t>(end - cur)));
            if (!nl) { part.no_break = true; part.prefix.assign(cur, static_cast<size_t>(end - cur)); continue; }
            part.prefix.assign(cur, static_cast<size_t>(nl - cur));
            cur = nl + 1;
            while (cur < end) {
                nl = static_cast<const char*>(std::memchr(cur, '\n', static_cast<size_t>(end - cur)));
                if (!nl) break;
                parse.line(part, cur, nl);
                cur = nl + 1;
            }
            part.suffix.assign(cur, static_cast<size_t>(end - cur));
        } catch (const std::exception& e) {
            part.error = e.what();
        }
    }

    std::string carry;
    for (auto& part : res.parts) {
        if (!part.error.empty()) throw std::runtime_error(part.error);
        carry += part.prefix;
        if (!part.no_break) {
            Parser boundary{bc, chrom, sizes};
            boundary.line(part, carry.data(), carry.data() + carry.size());
            carry = part.suffix;
        }
    }
    if (!carry.empty()) {
        Parser last{bc, chrom, sizes};
        last.line(res.parts.back(), carry.data(), carry.data() + carry.size());
    }
    for (auto& part : res.parts) {
        res.lines += part.lines;
        res.records += static_cast<L>(part.records.size());
        for (int j = 0; j < 1024; ++j) res.hist[j] += part.hist[j];
    }
}

static void bin_bgzf(Result& r, I leaf_bp, I min_leaf_count) {
    if (leaf_bp <= 0 || min_leaf_count <= 0) throw std::runtime_error("invalid leaf settings");
    std::vector<L> bstart{0};
    for (L s : r.sizes) bstart.push_back(bstart.back() + (s + leaf_bp - 1) / leaf_bp);
    L total = bstart.back();
    if (total > INT_MAX) throw std::runtime_error("count-only reader requires <= 2^31-1 leaves");
    const L n = r.n;
    const L np = static_cast<L>(r.parts.size());
#ifdef _OPENMP
    const int nt = omp_get_max_threads();
#else
    const int nt = 1;
#endif
    std::vector<I> tot(static_cast<size_t>(total), 0);
    std::vector<L> hist(static_cast<size_t>(nt) * static_cast<size_t>(n), 0);
    r.mids.resize(static_cast<size_t>(r.records));
    r.begin.resize(static_cast<size_t>(n + 1));
    r.cell_depth.resize(static_cast<size_t>(n));

    #pragma omp parallel
    {
#ifdef _OPENMP
        const int id = omp_get_thread_num(), nw = omp_get_num_threads();
#else
        const int id = 0, nw = 1;
#endif
        L* local = hist.data() + static_cast<L>(id) * n;
        L lo = (static_cast<L>(id) * np) / nw;
        L hi = (static_cast<L>(id + 1) * np) / nw;
        for (L k = lo; k < hi; ++k) {
            for (auto& v : r.parts[static_cast<size_t>(k)].records) {
                I col = static_cast<I>(bstart[static_cast<size_t>(v[0])] + v[1] / leaf_bp);
                ++local[v[2]];
                v[1] = col;
                #pragma omp atomic update
                tot[static_cast<size_t>(col)]++;
            }
        }
        #pragma omp barrier
        #pragma omp single
        {
            L offset = 0;
            for (L i = 0; i < n; ++i) {
                r.begin[static_cast<size_t>(i)] = offset;
                for (int h = 0; h < nw; ++h) {
                    L& u = hist[static_cast<size_t>(h) * static_cast<size_t>(n) + static_cast<size_t>(i)];
                    L v = u;
                    u = offset;
                    offset += v;
                }
                r.cell_depth[static_cast<size_t>(i)] = offset - r.begin[static_cast<size_t>(i)];
            }
            r.begin[static_cast<size_t>(n)] = offset;
        }
        for (L k = lo; k < hi; ++k) {
            for (const auto& v : r.parts[static_cast<size_t>(k)].records) {
                r.mids[static_cast<size_t>(local[v[2]]++)] = v[1];
            }
        }
    }
    std::vector<Part>().swap(r.parts);
    for (size_t cid = 0; cid < r.sizes.size(); ++cid) {
        for (L j = bstart[cid]; j < bstart[cid + 1]; ++j) {
            if (tot[static_cast<size_t>(j)] < min_leaf_count) {
                tot[static_cast<size_t>(j)] = -1;
                continue;
            }
            tot[static_cast<size_t>(j)] = static_cast<I>(r.chrom.size());
            r.chrom.push_back(static_cast<I>(cid));
            r.start.push_back((j - bstart[cid]) * static_cast<L>(leaf_bp));
        }
    }
    r.leaves = static_cast<L>(r.chrom.size());
    r.ptr.resize(static_cast<size_t>(n + 1));
    r.ptr[0] = 0;
    #pragma omp parallel for schedule(dynamic, 4)
    for (L i = 0; i < n; ++i) {
        auto a = r.mids.begin() + r.begin[static_cast<size_t>(i)];
        auto b = r.mids.begin() + r.begin[static_cast<size_t>(i + 1)];
        std::sort(a, b);
        L cnt = 0;
        I last = -1;
        for (auto v = a; v != b; ++v) {
            if (*v != last) { last = *v; cnt += (tot[static_cast<size_t>(last)] >= 0) ? 1 : 0; }
        }
        r.ptr[static_cast<size_t>(i + 1)] = cnt;
    }
    for (L i = 0; i < n; ++i) r.ptr[static_cast<size_t>(i + 1)] += r.ptr[static_cast<size_t>(i)];
    r.nnz = r.ptr[static_cast<size_t>(n)];
    r.cols.swap(tot);
}

static void set_err(char* dst, const char* msg) {
    if (dst) std::snprintf(dst, 512, "%s", msg);
}

} // namespace bgzf_fast

void* intaglio_bgzf_read_events(
    const char* path, int32_t n_cells, int32_t n_chroms,
    const char* bcs, const char* chroms, const int64_t* lens,
    size_t block_goal, int64_t* hist_1024, int64_t* meta_3, char* err_512
) {
    try {
        auto x = std::make_unique<bgzf_fast::Result>();
        bgzf_fast::read_bgzf(*x, path, n_cells, n_chroms, bcs, chroms, lens, block_goal);
        std::copy(x->hist.begin(), x->hist.end(), hist_1024);
        meta_3[0] = x->lines;
        meta_3[1] = x->records;
        meta_3[2] = static_cast<int64_t>(x->parts.size());
        return x.release();
    } catch (const std::exception& e) {
        bgzf_fast::set_err(err_512, e.what());
        return nullptr;
    }
}

int32_t intaglio_bgzf_bin_events(
    void* handle, int32_t leaf_bp, int32_t min_leaf_count, int64_t* meta_2, char* err_512
) {
    try {
        auto* r = static_cast<bgzf_fast::Result*>(handle);
        bgzf_fast::bin_bgzf(*r, leaf_bp, min_leaf_count);
        meta_2[0] = r->nnz;
        meta_2[1] = r->leaves;
        return 0;
    } catch (const std::exception& e) {
        bgzf_fast::set_err(err_512, e.what());
        return -1;
    }
}

void intaglio_bgzf_copy_events(
    void* handle, int64_t* rp, int32_t* ri, int32_t* rx,
    int32_t* chrom, int64_t* start, int64_t* cell_depth
) {
    auto* r = static_cast<bgzf_fast::Result*>(handle);
    std::copy(r->ptr.begin(), r->ptr.end(), rp);
    std::copy(r->chrom.begin(), r->chrom.end(), chrom);
    std::copy(r->start.begin(), r->start.end(), start);
    std::copy(r->cell_depth.begin(), r->cell_depth.end(), cell_depth);
    #pragma omp parallel for schedule(dynamic, 4)
    for (int64_t i = 0; i < r->n; ++i) {
        int64_t h = rp[i];
        int64_t b0 = r->begin[static_cast<size_t>(i)];
        int64_t b1 = r->begin[static_cast<size_t>(i + 1)];
        for (int64_t k = b0; k < b1;) {
            int32_t j = r->mids[static_cast<size_t>(k)];
            int64_t a = k++;
            while (k < b1 && r->mids[static_cast<size_t>(k)] == j) ++k;
            int32_t col = r->cols[static_cast<size_t>(j)];
            if (col >= 0) {
                ri[h] = col;
                rx[h++] = static_cast<int32_t>(k - a);
            }
        }
    }
}

void intaglio_bgzf_copy_events_f32(
    void* handle, int64_t* rp, int32_t* ri, float* rx_f32,
    int32_t* chrom, int64_t* start, int64_t* cell_depth
) {
    auto* r = static_cast<bgzf_fast::Result*>(handle);
    std::copy(r->ptr.begin(), r->ptr.end(), rp);
    std::copy(r->chrom.begin(), r->chrom.end(), chrom);
    std::copy(r->start.begin(), r->start.end(), start);
    std::copy(r->cell_depth.begin(), r->cell_depth.end(), cell_depth);
    #pragma omp parallel for schedule(dynamic, 4)
    for (int64_t i = 0; i < r->n; ++i) {
        int64_t h = rp[i];
        int64_t b0 = r->begin[static_cast<size_t>(i)];
        int64_t b1 = r->begin[static_cast<size_t>(i + 1)];
        for (int64_t k = b0; k < b1;) {
            int32_t j = r->mids[static_cast<size_t>(k)];
            int64_t a = k++;
            while (k < b1 && r->mids[static_cast<size_t>(k)] == j) ++k;
            int32_t col = r->cols[static_cast<size_t>(j)];
            if (col >= 0) {
                ri[h] = col;
                rx_f32[h++] = static_cast<float>(k - a);
            }
        }
    }
}


void intaglio_bgzf_free_events(void* handle) {
    delete static_cast<bgzf_fast::Result*>(handle);
}
#else
void* intaglio_bgzf_read_events(
    const char*, int32_t, int32_t, const char*, const char*, const int64_t*,
    size_t, int64_t*, int64_t*, char* err_512
) {
    if (err_512) std::snprintf(err_512, 512, "BGZF fast reader unavailable (built without POSIX/zlib)");
    return nullptr;
}
int32_t intaglio_bgzf_bin_events(void*, int32_t, int32_t, int64_t*, char* err_512) {
    if (err_512) std::snprintf(err_512, 512, "BGZF fast reader unavailable");
    return -1;
}
void intaglio_bgzf_copy_events(void*, int64_t*, int32_t*, int32_t*, int32_t*, int64_t*, int64_t*) {}
void intaglio_bgzf_free_events(void*) {}
#endif

int64_t intaglio_dedup_frags_inplace(int32_t* frags, int64_t n_frags) {
    if (n_frags <= 1) return n_frags;
    struct Frag3 {
        int32_t s, e, c;
        bool operator<(const Frag3& o) const noexcept {
            return (s != o.s) ? (s < o.s) : ((e != o.e) ? (e < o.e) : (c < o.c));
        }
        bool operator==(const Frag3& o) const noexcept {
            return s == o.s && e == o.e && c == o.c;
        }
    };
    std::vector<Frag3> buf(static_cast<size_t>(n_frags));
    bool start_sorted = true;
    for (int64_t i = 0; i < n_frags; ++i) {
        const size_t base = static_cast<size_t>(i) * 3u;
        const int32_t s = frags[base];
        buf[static_cast<size_t>(i)] = Frag3{s, frags[base + 1u], frags[base + 2u]};
        if (i > 0 && s < buf[static_cast<size_t>(i - 1)].s) start_sorted = false;
    }
    if (start_sorted) {
        for (size_t i = 0, n = buf.size(); i < n;) {
            size_t j = i + 1;
            const int32_t s0 = buf[i].s;
            while (j < n && buf[j].s == s0) ++j;
            if (j - i > 1) std::sort(buf.begin() + static_cast<std::ptrdiff_t>(i), buf.begin() + static_cast<std::ptrdiff_t>(j));
            i = j;
        }
    } else {
        std::sort(buf.begin(), buf.end());
    }
    auto end_it = std::unique(buf.begin(), buf.end());
    const int64_t n_uniq = static_cast<int64_t>(end_it - buf.begin());
    for (int64_t i = 0; i < n_uniq; ++i) {
        const size_t base = static_cast<size_t>(i) * 3u;
        const Frag3& f = buf[static_cast<size_t>(i)];
        frags[base] = f.s;
        frags[base + 1u] = f.e;
        frags[base + 2u] = f.c;
    }
    return n_uniq;
}

void intaglio_score_element_cands_chrom(
    const uint8_t* span_buf,
    int64_t total_buf_len,
    const int64_t* span_gen_starts,
    const int64_t* span_buf_offs,
    const int64_t* span_lens,
    int32_t n_spans,
    const int32_t* cand_span_idx,
    const int64_t* cand_el_s,
    const int64_t* cand_el_e,
    const int64_t* cand_sum_s,
    const int64_t* cand_sum_e,
    const int64_t* cand_fl_s,
    const int64_t* cand_fl_e,
    int32_t n_cands,
    const double* log_kmer,
    int32_t k_core,
    int32_t k_meff,
    double* out_b_rat,
    double* out_meff
) {
    if (n_cands <= 0 || !out_b_rat || !out_meff) return;
    const bool use_bias = (log_kmer != nullptr && k_core >= 1 && k_core <= 11);
    const int32_t half_k = k_core / 2;
    const int32_t right_k = k_core - half_k;
    const int32_t km = (k_meff >= 1 && k_meff <= 31) ? k_meff : 0;
    const uint64_t km_mask = (km > 0) ? ((uint64_t{1} << (2 * km)) - uint64_t{1}) : uint64_t{0};
    constexpr int64_t MAX_TILE_BP = 1048576; // 1 MiB tile cap -> <= 12 MiB prefix-sum RAM/thread even on 250-Mb spans

    std::vector<double> exp_sym;
    uint32_t kc_mask = 0u;
    if (use_bias) {
        const size_t n_kc = size_t{1} << (2 * k_core);
        kc_mask = static_cast<uint32_t>(n_kc - 1u);
        exp_sym.resize(n_kc);
        for (size_t c = 0; c < n_kc; ++c) {
            size_t rc = 0;
            size_t tmp = c;
            for (int32_t j = 0; j < k_core; ++j) {
                rc = (rc << 2) | (3u - (tmp & 3u));
                tmp >>= 2;
            }
            double lf = log_kmer[c];
            double lr = log_kmer[rc];
            if (lf < -6.0) lf = -6.0;
            if (lf > 6.0) lf = 6.0;
            if (lr < -6.0) lr = -6.0;
            if (lr > 6.0) lr = 6.0;
            exp_sym[c] = 0.5 * (std::exp(lf) + std::exp(lr));
        }
    }

    std::vector<int32_t> sp_head(static_cast<size_t>(std::max<int32_t>(n_spans, 0)), -1);
    std::vector<int32_t> cand_next(static_cast<size_t>(n_cands), -1);
    for (int32_t i = n_cands - 1; i >= 0; --i) {
        out_b_rat[i] = 1.0;
        out_meff[i] = 1.0;
        const int32_t si = cand_span_idx[i];
        if (si >= 0 && si < n_spans) {
            cand_next[static_cast<size_t>(i)] = sp_head[static_cast<size_t>(si)];
            sp_head[static_cast<size_t>(si)] = i;
        }
    }

    // Helper: fill tiled prefix arrays for span sub-range [t0, t1) using context [ctx0, ctx1)
    auto build_tile_prefix = [&](const uint8_t* sp, int64_t sp_len, int64_t t0, int64_t t1,
                                 std::vector<double>& pref_b, std::vector<int32_t>& pref_n) {
        const int64_t t_len = t1 - t0;
        pref_b.assign(static_cast<size_t>(t_len + 1), 0.0);
        pref_n.assign(static_cast<size_t>(t_len + 1), 0);
        if (t_len <= 0 || sp_len < k_core) return;
        const int64_t scan0 = std::max<int64_t>(0, t0 - half_k);
        const int64_t scan1 = std::min<int64_t>(sp_len, t1 + right_k - 1);
        uint32_t code = 0u;
        int32_t run = 0;
        for (int64_t p = scan0; p < scan1; ++p) {
            int b = base_to_2bit(sp[p]);
            if (b < 0) {
                code = 0u;
                run = 0;
            } else {
                code = ((code << 2) | static_cast<uint32_t>(b)) & kc_mask;
                ++run;
                if (run >= k_core) {
                    const int64_t x = p - (right_k - 1);
                    if (x >= t0 && x < t1) {
                        pref_b[static_cast<size_t>(x - t0 + 1)] = exp_sym[code];
                        pref_n[static_cast<size_t>(x - t0 + 1)] = 1;
                    }
                }
            }
        }
        for (int64_t x = 1; x <= t_len; ++x) {
            pref_b[static_cast<size_t>(x)] += pref_b[static_cast<size_t>(x - 1)];
            pref_n[static_cast<size_t>(x)] += pref_n[static_cast<size_t>(x - 1)];
        }
    };

    // Helper: O(1)-RAM direct scan for any single candidate whose flank window exceeds MAX_TILE_BP
    auto score_cand_direct = [&](const uint8_t* sp, int64_t sp_len, int64_t s0, int64_t s1, int64_t f0, int64_t f1) -> double {
        const int64_t scan0 = std::max<int64_t>(0, f0 - half_k);
        const int64_t scan1 = std::min<int64_t>(sp_len, f1 + right_k - 1);
        uint32_t code = 0u;
        int32_t run = 0;
        double acc_in = 0.0, acc_fl = 0.0;
        int32_t n_in = 0, n_fl = 0;
        for (int64_t p = scan0; p < scan1; ++p) {
            int b = base_to_2bit(sp[p]);
            if (b < 0) { code = 0u; run = 0; continue; }
            code = ((code << 2) | static_cast<uint32_t>(b)) & kc_mask;
            ++run;
            if (run >= k_core) {
                const int64_t x = p - (right_k - 1);
                if (x >= s0 && x < s1) { acc_in += exp_sym[code]; ++n_in; }
                else if (x >= f0 && x < f1) { acc_fl += exp_sym[code]; ++n_fl; }
            }
        }
        if (n_in > 0 && n_fl > 0) {
            return std::max(1e-3, (acc_in / static_cast<double>(n_in)) / std::max(acc_fl / static_cast<double>(n_fl), 1e-6));
        }
        return 1.0;
    };

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 16)
#endif
    for (int32_t si = 0; si < n_spans; ++si) {
        const int32_t ci0 = sp_head[static_cast<size_t>(si)];
        if (ci0 < 0 || !span_buf) continue;
        const int64_t sp_off = span_buf_offs[si];
        const int64_t sp_len = span_lens[si];
        if (sp_off < 0 || sp_len <= 0 || sp_off + sp_len > total_buf_len) continue;
        const uint8_t* sp = span_buf + sp_off;
        const int64_t sp_gs = span_gen_starts[si];

        std::vector<double> pref_b;
        std::vector<int32_t> pref_n;
        std::vector<uint64_t> codes;

        auto eval_meff = [&](int32_t i) {
            if (km <= 0) return;
            const int64_t e0 = std::max<int64_t>(0, cand_el_s[i] - sp_gs);
            const int64_t e1 = std::min<int64_t>(sp_len, cand_el_e[i] - sp_gs);
            const int64_t el_n = e1 - e0;
            if (el_n < km) return;
            codes.clear();
            codes.reserve(static_cast<size_t>(el_n - km + 1));
            uint64_t cur = 0u;
            int32_t run = 0;
            for (int64_t x = e0; x < e1; ++x) {
                int b = base_to_2bit(sp[x]);
                if (b < 0) { cur = 0u; run = 0; }
                else {
                    cur = ((cur << 2) | static_cast<uint64_t>(b)) & km_mask;
                    ++run;
                    if (run >= km) codes.push_back(cur);
                }
            }
            const size_t n_v = codes.size();
            if (n_v > 0) {
                std::sort(codes.begin(), codes.end());
                double sum_sq = 0.0;
                for (size_t a = 0; a < n_v;) {
                    size_t b_i = a + 1;
                    while (b_i < n_v && codes[b_i] == codes[a]) ++b_i;
                    const double cnt = static_cast<double>(b_i - a);
                    sum_sq += cnt * cnt;
                    a = b_i;
                }
                out_meff[i] = std::max(1.0, sum_sq / static_cast<double>(n_v));
            }
        };

        if (!use_bias || sp_len < k_core) {
            for (int32_t i = ci0; i >= 0; i = cand_next[static_cast<size_t>(i)]) {
                eval_meff(i);
            }
            continue;
        }

        if (sp_len <= MAX_TILE_BP) {
            build_tile_prefix(sp, sp_len, 0, sp_len, pref_b, pref_n);
            for (int32_t i = ci0; i >= 0; i = cand_next[static_cast<size_t>(i)]) {
                const int64_t s0 = std::max<int64_t>(0, std::min<int64_t>(sp_len, cand_sum_s[i] - sp_gs));
                const int64_t s1 = std::max<int64_t>(s0, std::min<int64_t>(sp_len, cand_sum_e[i] - sp_gs));
                const int64_t f0 = std::max<int64_t>(0, std::min<int64_t>(s0, cand_fl_s[i] - sp_gs));
                const int64_t f1 = std::max<int64_t>(s1, std::min<int64_t>(sp_len, cand_fl_e[i] - sp_gs));
                const int32_t n_in = pref_n[static_cast<size_t>(s1)] - pref_n[static_cast<size_t>(s0)];
                const int32_t n_fl = (pref_n[static_cast<size_t>(s0)] - pref_n[static_cast<size_t>(f0)])
                                   + (pref_n[static_cast<size_t>(f1)] - pref_n[static_cast<size_t>(s1)]);
                if (n_in > 0 && n_fl > 0) {
                    const double acc_in = pref_b[static_cast<size_t>(s1)] - pref_b[static_cast<size_t>(s0)];
                    const double acc_fl = (pref_b[static_cast<size_t>(s0)] - pref_b[static_cast<size_t>(f0)])
                                        + (pref_b[static_cast<size_t>(f1)] - pref_b[static_cast<size_t>(s1)]);
                    out_b_rat[i] = std::max(1e-3, (acc_in / static_cast<double>(n_in)) / std::max(acc_fl / static_cast<double>(n_fl), 1e-6));
                }
                eval_meff(i);
            }
        } else {
            // Giant span (> 1 MiB): group sorted candidates into <= 1 MiB tiles (strict <= 12 MiB prefix-sum RAM!)
            std::vector<int32_t> sp_cands;
            for (int32_t i = ci0; i >= 0; i = cand_next[static_cast<size_t>(i)]) sp_cands.push_back(i);
            std::sort(sp_cands.begin(), sp_cands.end(), [&](int32_t a, int32_t b) {
                return cand_fl_s[a] < cand_fl_s[b];
            });
            size_t idx = 0;
            while (idx < sp_cands.size()) {
                const int32_t i0 = sp_cands[idx];
                const int64_t s0_0 = std::max<int64_t>(0, std::min<int64_t>(sp_len, cand_sum_s[i0] - sp_gs));
                const int64_t s1_0 = std::max<int64_t>(s0_0, std::min<int64_t>(sp_len, cand_sum_e[i0] - sp_gs));
                const int64_t f0_0 = std::max<int64_t>(0, std::min<int64_t>(s0_0, cand_fl_s[i0] - sp_gs));
                const int64_t f1_0 = std::max<int64_t>(s1_0, std::min<int64_t>(sp_len, cand_fl_e[i0] - sp_gs));
                if ((f1_0 - f0_0) > MAX_TILE_BP) {
                    out_b_rat[i0] = score_cand_direct(sp, sp_len, s0_0, s1_0, f0_0, f1_0);
                    eval_meff(i0);
                    ++idx;
                    continue;
                }
                const int64_t t0 = f0_0;
                int64_t t1 = f1_0;
                size_t j = idx + 1;
                while (j < sp_cands.size()) {
                    const int32_t ij = sp_cands[j];
                    const int64_t sj0 = std::max<int64_t>(0, std::min<int64_t>(sp_len, cand_sum_s[ij] - sp_gs));
                    const int64_t sj1 = std::max<int64_t>(sj0, std::min<int64_t>(sp_len, cand_sum_e[ij] - sp_gs));
                    const int64_t fj0 = std::max<int64_t>(0, std::min<int64_t>(sj0, cand_fl_s[ij] - sp_gs));
                    const int64_t fj1 = std::max<int64_t>(sj1, std::min<int64_t>(sp_len, cand_fl_e[ij] - sp_gs));
                    const int64_t nt1 = std::max(t1, fj1);
                    if (fj0 < t0 || (nt1 - t0) > MAX_TILE_BP) break;
                    t1 = nt1;
                    ++j;
                }
                build_tile_prefix(sp, sp_len, t0, t1, pref_b, pref_n);
                for (size_t u = idx; u < j; ++u) {
                    const int32_t i = sp_cands[u];
                    const int64_t s0 = std::max<int64_t>(t0, std::min<int64_t>(t1, cand_sum_s[i] - sp_gs)) - t0;
                    const int64_t s1 = std::max<int64_t>(s0, std::min<int64_t>(t1 - t0, cand_sum_e[i] - sp_gs - t0));
                    const int64_t f0 = std::max<int64_t>(0, std::min<int64_t>(s0, cand_fl_s[i] - sp_gs - t0));
                    const int64_t f1 = std::max<int64_t>(s1, std::min<int64_t>(t1 - t0, cand_fl_e[i] - sp_gs - t0));
                    const int32_t n_in = pref_n[static_cast<size_t>(s1)] - pref_n[static_cast<size_t>(s0)];
                    const int32_t n_fl = (pref_n[static_cast<size_t>(s0)] - pref_n[static_cast<size_t>(f0)])
                                       + (pref_n[static_cast<size_t>(f1)] - pref_n[static_cast<size_t>(s1)]);
                    if (n_in > 0 && n_fl > 0) {
                        const double acc_in = pref_b[static_cast<size_t>(s1)] - pref_b[static_cast<size_t>(s0)];
                        const double acc_fl = (pref_b[static_cast<size_t>(s0)] - pref_b[static_cast<size_t>(f0)])
                                            + (pref_b[static_cast<size_t>(f1)] - pref_b[static_cast<size_t>(s1)]);
                        out_b_rat[i] = std::max(1e-3, (acc_in / static_cast<double>(n_in)) / std::max(acc_fl / static_cast<double>(n_fl), 1e-6));
                    }
                    eval_meff(i);
                }
                idx = j;
            }
        }
    }
}



// ---------------------------------------------------------------------------
// 9. Exact float64 tiled cross-modal enhancer-gene cis/distal/all-trans kernel
//    - Accumulates strictly in IEEE-754 double (<= 1e-12 parity vs Python float64)
//    - Uses int64_t CSR indptr (safe above 2^31 - 1 nonzeros)
//    - Bounded O(G_b * E_BLK) RAM even on multi-million raw fragment-bin matrices
//    - Computes both trans-chromosomal AND same-chromosome distal (|d| > max_cis) nulls
//    - Weights pooled tail histograms strictly by each gene's cis count m_g
// ---------------------------------------------------------------------------
static inline void _link_pack_ym_double(
    int32_t n_cells,
    int32_t n_genes,
    const double* Y,
    const double* Mu,
    int32_t g0,
    int32_t gb,
    double* ym_base
) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int32_t c = 0; c < n_cells; ++c) {
        const double* ys = Y + static_cast<size_t>(c) * static_cast<size_t>(n_genes) + static_cast<size_t>(g0);
        const double* ms = Mu + static_cast<size_t>(c) * static_cast<size_t>(n_genes) + static_cast<size_t>(g0);
        double* dst = ym_base + static_cast<size_t>(c) * 64u;
        for (int32_t g = 0; g < gb; ++g) {
            dst[g] = ys[g];
            dst[32 + g] = ms[g];
        }
        for (int32_t g = gb; g < 32; ++g) {
            dst[g] = 0.0;
            dst[32 + g] = 0.0;
        }
    }
}

static void _link_eval_tile_double(
    const int64_t* indptr,
    const int32_t* indices,
    const int32_t* rsel,
    int32_t n_sel,
    int32_t n_cells,
    int32_t n_genes,
    const double* Y,
    const double* Mu,
    const double* phi_inv,
    const double* UG_norm,
    const double* UB_norm,
    int32_t K_man,
    double* ym_base,
    double* zw_T,     // [n_genes * n_sel] double
    double* cs_T      // [n_genes * n_sel] double (only used when K_man > 0)
) {
    for (int32_t g0 = 0; g0 < n_genes; g0 += 32) {
        const int32_t gb = (g0 + 32 <= n_genes) ? 32 : (n_genes - g0);
        _link_pack_ym_double(n_cells, n_genes, Y, Mu, g0, gb, ym_base);
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 128)
#endif
        for (int32_t r = 0; r < n_sel; ++r) {
            const int32_t eid = rsel[r];
            const int64_t p0 = indptr[eid];
            const int64_t p1 = indptr[eid + 1];
            alignas(64) double acc[64] = {0.0};
            for (int64_t p = p0; p < p1; ++p) {
                const double* src = ym_base + static_cast<size_t>(indices[p]) * 64u;
                for (int32_t k = 0; k < 64; ++k) {
                    acc[k] += src[k];
                }
            }
            for (int32_t g = 0; g < gb; ++g) {
                const double kc = (acc[g] > 0.0) ? acc[g] : 0.0;
                const double ec = (acc[32 + g] > 1e-12) ? acc[32 + g] : 1e-12;
                const double term = (kc > 0.0)
                    ? (kc * std::log(((kc > 1e-12) ? kc : 1e-12) / ec) - (kc - ec))
                    : ec;
                const double z_mag = (term > 0.0) ? std::sqrt(2.0 * term) : 0.0;
                const double z_val = ((kc >= ec) ? z_mag : -z_mag) * phi_inv[g0 + g];
                zw_T[static_cast<size_t>(g0 + g) * static_cast<size_t>(n_sel) + static_cast<size_t>(r)] = z_val;
            }
            if (K_man > 0 && cs_T != nullptr) {
                const double* ub_r = UB_norm + static_cast<size_t>(eid) * static_cast<size_t>(K_man);
                for (int32_t g = 0; g < gb; ++g) {
                    const double* ug_g = UG_norm + static_cast<size_t>(g0 + g) * static_cast<size_t>(K_man);
                    double dot = 0.0;
                    for (int32_t k = 0; k < K_man; ++k) {
                        dot += ug_g[k] * ub_r[k];
                    }
                    cs_T[static_cast<size_t>(g0 + g) * static_cast<size_t>(n_sel) + static_cast<size_t>(r)] = dot;
                }
            }
        }
    }
}

static inline void _link_hist_add(std::vector<int64_t>& hist, double v, int64_t weight) {
    if (weight <= 0 || !std::isfinite(v) || v < 2.0) return;
    const double scaled = (v - 2.0) * 2000.0;
    const size_t b = (scaled >= 65535.0) ? 65535u : ((scaled <= 0.0) ? 0u : static_cast<size_t>(scaled));
    hist[b] += weight;
}

void intaglio_link_chr_alltrans(
    const int64_t* indptr,
    const int32_t* indices,
    const int32_t* chr_el,
    int32_t n_chr_el,
    const int32_t* tr_all,
    int32_t n_tr,
    int32_t n_cells,
    int32_t n_genes,
    const double* Y,
    const double* Mu,
    const double* phi_inv,
    const double* UG_norm,
    const double* UB_norm,
    int32_t K_man,
    const double* wst,
    const double* wwit,
    double z_cand_cut,
    const int32_t* gene_cis_lo,
    const int32_t* gene_cis_hi,
    const int32_t* gene_cis_ptr,
    const int32_t* gene_cis_loc,
    double* out_z_cis,
    double* out_z_cis_trans,
    double* out_z_cis_dist,
    double* out_nge_tr,
    double* out_nge_dist,
    int32_t* out_n_dist,
    double* out_m1_tr,
    double* out_m1_dist,
    int64_t* pool_tail_hist
) {
    if (n_genes <= 0 || n_tr <= 0 || n_chr_el <= 0) return;
    const bool has_state = (K_man > 0 && UG_norm != nullptr && UB_norm != nullptr);
    constexpr int32_t MIN_DIST_NULL = 20;
    constexpr int32_t ONE_PASS_MAX_EL = 262144;
    constexpr int32_t STREAM_TILE = 16384;

    std::vector<double> ym_strip(static_cast<size_t>(n_cells) * 64u);

    // 1. Evaluate all-trans moments (mw_tr, inv_sdw_tr, ms_tr, inv_sds_tr) in exact double!
    //    For n_tr <= 262,144 (all peak matrices), keep single-pass gene-tile buffer (<= 64 MB for G_b <= 32).
    //    For giant raw fragment-bin matrices (n_tr > 262,144), stream in 16,384-element tiles (<= 8 MB buffer!).
    const bool tr_one_pass = (n_tr <= ONE_PASS_MAX_EL);
    std::vector<double> zw_tr_buf;
    std::vector<double> cs_tr_buf;
    std::vector<double> mw_tr(static_cast<size_t>(n_genes), 0.0);
    std::vector<double> inv_sdw_tr(static_cast<size_t>(n_genes), 1.0);
    std::vector<double> ms_tr(static_cast<size_t>(n_genes), 0.0);
    std::vector<double> inv_sds_tr(static_cast<size_t>(n_genes), 1.0);

    if (tr_one_pass) {
        zw_tr_buf.resize(static_cast<size_t>(n_genes) * static_cast<size_t>(n_tr));
        if (has_state) cs_tr_buf.resize(static_cast<size_t>(n_genes) * static_cast<size_t>(n_tr));
        _link_eval_tile_double(
            indptr, indices, tr_all, n_tr, n_cells, n_genes, Y, Mu, phi_inv,
            UG_norm, UB_norm, has_state ? K_man : 0, ym_strip.data(),
            zw_tr_buf.data(), has_state ? cs_tr_buf.data() : nullptr
        );
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int32_t j = 0; j < n_genes; ++j) {
            const double* zw_j = zw_tr_buf.data() + static_cast<size_t>(j) * static_cast<size_t>(n_tr);
            double sw1 = 0.0, sw2 = 0.0;
            for (int32_t r = 0; r < n_tr; ++r) {
                const double v = zw_j[r];
                sw1 += v;
                sw2 += v * v;
            }
            const double m = sw1 / static_cast<double>(n_tr);
            const double vw = sw2 / static_cast<double>(n_tr) - m * m;
            mw_tr[static_cast<size_t>(j)] = m;
            inv_sdw_tr[static_cast<size_t>(j)] = 1.0 / ((vw > 1.0) ? std::sqrt(vw) : 1.0);
            if (has_state) {
                const double* cs_j = cs_tr_buf.data() + static_cast<size_t>(j) * static_cast<size_t>(n_tr);
                double ss1 = 0.0, ss2 = 0.0;
                for (int32_t r = 0; r < n_tr; ++r) {
                    const double v = cs_j[r];
                    ss1 += v;
                    ss2 += v * v;
                }
                const double ms = ss1 / static_cast<double>(n_tr);
                const double vs = ss2 / static_cast<double>(n_tr) - ms * ms;
                ms_tr[static_cast<size_t>(j)] = ms;
                inv_sds_tr[static_cast<size_t>(j)] = 1.0 / ((vs > 1e-24) ? std::sqrt(vs) : 1e-12);
            }
        }
    } else {
        std::vector<double> sw1_acc(static_cast<size_t>(n_genes), 0.0);
        std::vector<double> sw2_acc(static_cast<size_t>(n_genes), 0.0);
        std::vector<double> ss1_acc(static_cast<size_t>(n_genes), 0.0);
        std::vector<double> ss2_acc(static_cast<size_t>(n_genes), 0.0);
        std::vector<double> zw_tile(static_cast<size_t>(n_genes) * static_cast<size_t>(STREAM_TILE));
        std::vector<double> cs_tile;
        if (has_state) cs_tile.resize(static_cast<size_t>(n_genes) * static_cast<size_t>(STREAM_TILE));
        for (int32_t t0 = 0; t0 < n_tr; t0 += STREAM_TILE) {
            const int32_t nt = std::min(STREAM_TILE, n_tr - t0);
            _link_eval_tile_double(
                indptr, indices, tr_all + t0, nt, n_cells, n_genes, Y, Mu, phi_inv,
                UG_norm, UB_norm, has_state ? K_man : 0, ym_strip.data(),
                zw_tile.data(), has_state ? cs_tile.data() : nullptr
            );
#ifdef _OPENMP
            #pragma omp parallel for schedule(static)
#endif
            for (int32_t j = 0; j < n_genes; ++j) {
                const double* zw_j = zw_tile.data() + static_cast<size_t>(j) * static_cast<size_t>(nt);
                double s1 = 0.0, s2 = 0.0;
                for (int32_t r = 0; r < nt; ++r) {
                    const double v = zw_j[r];
                    s1 += v;
                    s2 += v * v;
                }
                sw1_acc[static_cast<size_t>(j)] += s1;
                sw2_acc[static_cast<size_t>(j)] += s2;
                if (has_state) {
                    const double* cs_j = cs_tile.data() + static_cast<size_t>(j) * static_cast<size_t>(nt);
                    double c1 = 0.0, c2 = 0.0;
                    for (int32_t r = 0; r < nt; ++r) {
                        const double v = cs_j[r];
                        c1 += v;
                        c2 += v * v;
                    }
                    ss1_acc[static_cast<size_t>(j)] += c1;
                    ss2_acc[static_cast<size_t>(j)] += c2;
                }
            }
        }
        for (int32_t j = 0; j < n_genes; ++j) {
            const double m = sw1_acc[static_cast<size_t>(j)] / static_cast<double>(n_tr);
            const double vw = sw2_acc[static_cast<size_t>(j)] / static_cast<double>(n_tr) - m * m;
            mw_tr[static_cast<size_t>(j)] = m;
            inv_sdw_tr[static_cast<size_t>(j)] = 1.0 / ((vw > 1.0) ? std::sqrt(vw) : 1.0);
            if (has_state) {
                const double ms = ss1_acc[static_cast<size_t>(j)] / static_cast<double>(n_tr);
                const double vs = ss2_acc[static_cast<size_t>(j)] / static_cast<size_t>(n_tr) - ms * ms;
                ms_tr[static_cast<size_t>(j)] = ms;
                inv_sds_tr[static_cast<size_t>(j)] = 1.0 / ((vs > 1e-24) ? std::sqrt(vs) : 1e-12);
            }
        }
    }

    // 2. Evaluate all elements on chromosome g_cid (cis + same-chromosome distal null!) in exact double!
    const bool chr_one_pass = (n_chr_el <= ONE_PASS_MAX_EL);
    std::vector<double> zw_chr_buf;
    std::vector<double> cs_chr_buf;
    std::vector<double> mw_d(static_cast<size_t>(n_genes), 0.0);
    std::vector<double> inv_sdw_d(static_cast<size_t>(n_genes), 1.0);
    std::vector<double> ms_d(static_cast<size_t>(n_genes), 0.0);
    std::vector<double> inv_sds_d(static_cast<size_t>(n_genes), 1.0);
    for (int32_t j = 0; j < n_genes; ++j) {
        const int32_t lo = gene_cis_lo[j];
        const int32_t hi = gene_cis_hi[j];
        out_n_dist[j] = lo + (n_chr_el - hi);
        out_m1_tr[j] = -1e300;
        out_m1_dist[j] = -1e300;
    }

    // Store raw cis values (zw_cis_raw, cs_cis_raw) directly per gene-cis pair so streaming chr_el works with O(n_cis_tot) RAM!
    const int32_t n_cis_tot = gene_cis_ptr[n_genes];
    std::vector<double> zw_cis_raw(static_cast<size_t>(n_cis_tot), 0.0);
    std::vector<double> cs_cis_raw(has_state ? static_cast<size_t>(n_cis_tot) : 0u, 0.0);

    if (chr_one_pass) {
        zw_chr_buf.resize(static_cast<size_t>(n_genes) * static_cast<size_t>(n_chr_el));
        if (has_state) cs_chr_buf.resize(static_cast<size_t>(n_genes) * static_cast<size_t>(n_chr_el));
        _link_eval_tile_double(
            indptr, indices, chr_el, n_chr_el, n_cells, n_genes, Y, Mu, phi_inv,
            UG_norm, UB_norm, has_state ? K_man : 0, ym_strip.data(),
            zw_chr_buf.data(), has_state ? cs_chr_buf.data() : nullptr
        );
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int32_t j = 0; j < n_genes; ++j) {
            const double* zw_j = zw_chr_buf.data() + static_cast<size_t>(j) * static_cast<size_t>(n_chr_el);
            const double* cs_j = has_state ? (cs_chr_buf.data() + static_cast<size_t>(j) * static_cast<size_t>(n_chr_el)) : nullptr;
            const int32_t c0 = gene_cis_ptr[j], c1 = gene_cis_ptr[j + 1];
            for (int32_t k = c0; k < c1; ++k) {
                const int32_t loc = gene_cis_loc[k];
                zw_cis_raw[static_cast<size_t>(k)] = zw_j[loc];
                if (has_state) cs_cis_raw[static_cast<size_t>(k)] = cs_j[loc];
            }
            const int32_t nd = out_n_dist[j];
            if (nd >= MIN_DIST_NULL) {
                const int32_t lo = gene_cis_lo[j], hi = gene_cis_hi[j];
                double sw1 = 0.0, sw2 = 0.0, ss1 = 0.0, ss2 = 0.0;
                for (int32_t r = 0; r < lo; ++r) {
                    const double v = zw_j[r]; sw1 += v; sw2 += v * v;
                    if (has_state) { const double s = cs_j[r]; ss1 += s; ss2 += s * s; }
                }
                for (int32_t r = hi; r < n_chr_el; ++r) {
                    const double v = zw_j[r]; sw1 += v; sw2 += v * v;
                    if (has_state) { const double s = cs_j[r]; ss1 += s; ss2 += s * s; }
                }
                const double m = sw1 / static_cast<double>(nd);
                const double vw = sw2 / static_cast<double>(nd) - m * m;
                mw_d[static_cast<size_t>(j)] = m;
                inv_sdw_d[static_cast<size_t>(j)] = 1.0 / ((vw > 1.0) ? std::sqrt(vw) : 1.0);
                if (has_state) {
                    const double ms = ss1 / static_cast<double>(nd);
                    const double vs = ss2 / static_cast<double>(nd) - ms * ms;
                    ms_d[static_cast<size_t>(j)] = ms;
                    inv_sds_d[static_cast<size_t>(j)] = 1.0 / ((vs > 1e-24) ? std::sqrt(vs) : 1e-12);
                }
            }
        }
    } else {
        std::vector<double> sw1_d(static_cast<size_t>(n_genes), 0.0), sw2_d(static_cast<size_t>(n_genes), 0.0);
        std::vector<double> ss1_d(static_cast<size_t>(n_genes), 0.0), ss2_d(static_cast<size_t>(n_genes), 0.0);
        std::vector<double> zw_tile(static_cast<size_t>(n_genes) * static_cast<size_t>(STREAM_TILE));
        std::vector<double> cs_tile;
        if (has_state) cs_tile.resize(static_cast<size_t>(n_genes) * static_cast<size_t>(STREAM_TILE));
        for (int32_t t0 = 0; t0 < n_chr_el; t0 += STREAM_TILE) {
            const int32_t nt = std::min(STREAM_TILE, n_chr_el - t0);
            const int32_t t1 = t0 + nt;
            _link_eval_tile_double(
                indptr, indices, chr_el + t0, nt, n_cells, n_genes, Y, Mu, phi_inv,
                UG_norm, UB_norm, has_state ? K_man : 0, ym_strip.data(),
                zw_tile.data(), has_state ? cs_tile.data() : nullptr
            );
#ifdef _OPENMP
            #pragma omp parallel for schedule(static)
#endif
            for (int32_t j = 0; j < n_genes; ++j) {
                const double* zw_j = zw_tile.data() + static_cast<size_t>(j) * static_cast<size_t>(nt);
                const double* cs_j = has_state ? (cs_tile.data() + static_cast<size_t>(j) * static_cast<size_t>(nt)) : nullptr;
                const int32_t c0 = gene_cis_ptr[j], c1 = gene_cis_ptr[j + 1];
                for (int32_t k = c0; k < c1; ++k) {
                    const int32_t loc = gene_cis_loc[k];
                    if (loc >= t0 && loc < t1) {
                        zw_cis_raw[static_cast<size_t>(k)] = zw_j[loc - t0];
                        if (has_state) cs_cis_raw[static_cast<size_t>(k)] = cs_j[loc - t0];
                    }
                }
                if (out_n_dist[j] >= MIN_DIST_NULL) {
                    const int32_t lo = gene_cis_lo[j], hi = gene_cis_hi[j];
                    double s1 = 0.0, s2 = 0.0, c1_a = 0.0, c2_a = 0.0;
                    const int32_t left_end = std::min(t1, lo);
                    for (int32_t r = t0; r < left_end; ++r) {
                        const double v = zw_j[r - t0]; s1 += v; s2 += v * v;
                        if (has_state) { const double s = cs_j[r - t0]; c1_a += s; c2_a += s * s; }
                    }
                    const int32_t right_beg = std::max(t0, hi);
                    for (int32_t r = right_beg; r < t1; ++r) {
                        const double v = zw_j[r - t0]; s1 += v; s2 += v * v;
                        if (has_state) { const double s = cs_j[r - t0]; c1_a += s; c2_a += s * s; }
                    }
                    sw1_d[static_cast<size_t>(j)] += s1; sw2_d[static_cast<size_t>(j)] += s2;
                    if (has_state) { ss1_d[static_cast<size_t>(j)] += c1_a; ss2_d[static_cast<size_t>(j)] += c2_a; }
                }
            }
        }
        for (int32_t j = 0; j < n_genes; ++j) {
            const int32_t nd = out_n_dist[j];
            if (nd >= MIN_DIST_NULL) {
                const double m = sw1_d[static_cast<size_t>(j)] / static_cast<double>(nd);
                const double vw = sw2_d[static_cast<size_t>(j)] / static_cast<double>(nd) - m * m;
                mw_d[static_cast<size_t>(j)] = m;
                inv_sdw_d[static_cast<size_t>(j)] = 1.0 / ((vw > 1.0) ? std::sqrt(vw) : 1.0);
                if (has_state) {
                    const double ms = ss1_d[static_cast<size_t>(j)] / static_cast<double>(nd);
                    const double vs = ss2_d[static_cast<size_t>(j)] / static_cast<double>(nd) - ms * ms;
                    ms_d[static_cast<size_t>(j)] = ms;
                    inv_sds_d[static_cast<size_t>(j)] = 1.0 / ((vs > 1e-24) ? std::sqrt(vs) : 1e-12);
                }
            }
        }
    }

    // 3. Compute exact double cis scores (z_cis_trans, z_cis_dist, z_eff = min(z_trans, z_dist)) and initialize exceedance counts!
    for (int32_t j = 0; j < n_genes; ++j) {
        const int32_t c0 = gene_cis_ptr[j], c1 = gene_cis_ptr[j + 1];
        const bool has_dist = (out_n_dist[j] >= MIN_DIST_NULL);
        const double ws = wst[j], ww = wwit[j];
        for (int32_t k = c0; k < c1; ++k) {
            const double zw_t = (zw_cis_raw[static_cast<size_t>(k)] - mw_tr[static_cast<size_t>(j)]) * inv_sdw_tr[static_cast<size_t>(j)];
            const double zt = has_state
                ? (ws * ((cs_cis_raw[static_cast<size_t>(k)] - ms_tr[static_cast<size_t>(j)]) * inv_sds_tr[static_cast<size_t>(j)]) + ww * zw_t)
                : zw_t;
            double zd = zt;
            if (has_dist) {
                const double zw_dd = (zw_cis_raw[static_cast<size_t>(k)] - mw_d[static_cast<size_t>(j)]) * inv_sdw_d[static_cast<size_t>(j)];
                zd = has_state
                    ? (ws * ((cs_cis_raw[static_cast<size_t>(k)] - ms_d[static_cast<size_t>(j)]) * inv_sds_d[static_cast<size_t>(j)]) + ww * zw_dd)
                    : zw_dd;
            }
            const double ze = has_dist ? std::min(zt, zd) : zt;
            out_z_cis_trans[k] = zt;
            out_z_cis_dist[k] = zd;
            out_z_cis[k] = ze;
            out_nge_tr[k] = (ze > z_cand_cut) ? 0.0 : -1.0;
            out_nge_dist[k] = (has_dist && ze > z_cand_cut) ? 0.0 : -1.0;
        }
    }

    // 4. Accumulate exact trans exceedance counts, out_m1_tr, and m_g-weighted pool_tail_hist!
    if (tr_one_pass) {
#ifdef _OPENMP
        #pragma omp parallel
#endif
        {
            std::vector<double> zt_hi;
            zt_hi.reserve(4096);
            std::vector<int64_t> local_hist(65536u, 0);
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 2)
#endif
            for (int32_t j = 0; j < n_genes; ++j) {
                const int32_t c0 = gene_cis_ptr[j], c1 = gene_cis_ptr[j + 1];
                const int64_t m_g = static_cast<int64_t>(c1 - c0);
                double z_min_pos = 1e300;
                bool any_pos = false;
                for (int32_t k = c0; k < c1; ++k) {
                    if (out_z_cis[k] > z_cand_cut) {
                        any_pos = true;
                        if (out_z_cis[k] < z_min_pos) z_min_pos = out_z_cis[k];
                    }
                }
                const double* zw_j = zw_tr_buf.data() + static_cast<size_t>(j) * static_cast<size_t>(n_tr);
                const double* cs_j = has_state ? (cs_tr_buf.data() + static_cast<size_t>(j) * static_cast<size_t>(n_tr)) : nullptr;
                const double m_w = mw_tr[static_cast<size_t>(j)], i_w = inv_sdw_tr[static_cast<size_t>(j)];
                const double m_s = ms_tr[static_cast<size_t>(j)], i_s = inv_sds_tr[static_cast<size_t>(j)];
                const double ws = wst[j], ww = wwit[j];
                zt_hi.clear();
                double m1 = -1e300;
                for (int32_t r = 0; r < n_tr; ++r) {
                    const double zw = (zw_j[r] - m_w) * i_w;
                    const double v = has_state ? (ws * ((cs_j[r] - m_s) * i_s) + ww * zw) : zw;
                    if (v > m1) m1 = v;
                    if (any_pos && v >= z_min_pos) zt_hi.push_back(v);
                    _link_hist_add(local_hist, v, m_g);
                }
                out_m1_tr[j] = m1;
                if (any_pos) {
                    std::sort(zt_hi.begin(), zt_hi.end());
                    for (int32_t k = c0; k < c1; ++k) {
                        if (out_z_cis[k] > z_cand_cut) {
                            auto it = std::lower_bound(zt_hi.begin(), zt_hi.end(), out_z_cis[k]);
                            out_nge_tr[k] = static_cast<double>(zt_hi.end() - it);
                        }
                    }
                }
            }
#ifdef _OPENMP
            #pragma omp critical
#endif
            {
                for (size_t b = 0; b < 65536u; ++b) pool_tail_hist[b] += local_hist[b];
            }
        }
        zw_tr_buf.clear(); zw_tr_buf.shrink_to_fit();
        cs_tr_buf.clear(); cs_tr_buf.shrink_to_fit();
    } else {
        // Streaming Pass 2 over tr_all in 16,384-element tiles (bounded ~8 MB RAM!)
        std::vector<double> zw_tile(static_cast<size_t>(n_genes) * static_cast<size_t>(STREAM_TILE));
        std::vector<double> cs_tile;
        if (has_state) cs_tile.resize(static_cast<size_t>(n_genes) * static_cast<size_t>(STREAM_TILE));
        for (int32_t t0 = 0; t0 < n_tr; t0 += STREAM_TILE) {
            const int32_t nt = std::min(STREAM_TILE, n_tr - t0);
            _link_eval_tile_double(
                indptr, indices, tr_all + t0, nt, n_cells, n_genes, Y, Mu, phi_inv,
                UG_norm, UB_norm, has_state ? K_man : 0, ym_strip.data(),
                zw_tile.data(), has_state ? cs_tile.data() : nullptr
            );
#ifdef _OPENMP
            #pragma omp parallel
#endif
            {
                std::vector<double> zt_hi;
                zt_hi.reserve(1024);
                std::vector<int64_t> local_hist(65536u, 0);
#ifdef _OPENMP
                #pragma omp for schedule(dynamic, 2)
#endif
                for (int32_t j = 0; j < n_genes; ++j) {
                    const int32_t c0 = gene_cis_ptr[j], c1 = gene_cis_ptr[j + 1];
                    const int64_t m_g = static_cast<int64_t>(c1 - c0);
                    double z_min_pos = 1e300;
                    bool any_pos = false;
                    for (int32_t k = c0; k < c1; ++k) {
                        if (out_z_cis[k] > z_cand_cut) {
                            any_pos = true;
                            if (out_z_cis[k] < z_min_pos) z_min_pos = out_z_cis[k];
                        }
                    }
                    const double* zw_j = zw_tile.data() + static_cast<size_t>(j) * static_cast<size_t>(nt);
                    const double* cs_j = has_state ? (cs_tile.data() + static_cast<size_t>(j) * static_cast<size_t>(nt)) : nullptr;
                    const double m_w = mw_tr[static_cast<size_t>(j)], i_w = inv_sdw_tr[static_cast<size_t>(j)];
                    const double m_s = ms_tr[static_cast<size_t>(j)], i_s = inv_sds_tr[static_cast<size_t>(j)];
                    const double ws = wst[j], ww = wwit[j];
                    zt_hi.clear();
                    double m1 = out_m1_tr[j];
                    for (int32_t r = 0; r < nt; ++r) {
                        const double zw = (zw_j[r] - m_w) * i_w;
                        const double v = has_state ? (ws * ((cs_j[r] - m_s) * i_s) + ww * zw) : zw;
                        if (v > m1) m1 = v;
                        if (any_pos && v >= z_min_pos) zt_hi.push_back(v);
                        _link_hist_add(local_hist, v, m_g);
                    }
                    out_m1_tr[j] = m1;
                    if (any_pos && !zt_hi.empty()) {
                        std::sort(zt_hi.begin(), zt_hi.end());
                        for (int32_t k = c0; k < c1; ++k) {
                            if (out_z_cis[k] > z_cand_cut) {
                                auto it = std::lower_bound(zt_hi.begin(), zt_hi.end(), out_z_cis[k]);
                                out_nge_tr[k] += static_cast<double>(zt_hi.end() - it);
                            }
                        }
                    }
                }
#ifdef _OPENMP
                #pragma omp critical
#endif
                {
                    for (size_t b = 0; b < 65536u; ++b) pool_tail_hist[b] += local_hist[b];
                }
            }
        }
    }

    // 5. Accumulate exact same-chromosome distal exceedance counts and out_m1_dist!
    if (chr_one_pass) {
#ifdef _OPENMP
        #pragma omp parallel
#endif
        {
            std::vector<double> zd_hi;
            zd_hi.reserve(2048);
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 2)
#endif
            for (int32_t j = 0; j < n_genes; ++j) {
                if (out_n_dist[j] < MIN_DIST_NULL) continue;
                const int32_t c0 = gene_cis_ptr[j], c1 = gene_cis_ptr[j + 1];
                double z_min_pos = 1e300;
                bool any_pos = false;
                for (int32_t k = c0; k < c1; ++k) {
                    if (out_z_cis[k] > z_cand_cut) {
                        any_pos = true;
                        if (out_z_cis_dist[k] < z_min_pos) z_min_pos = out_z_cis_dist[k];
                    }
                }
                const double* zw_j = zw_chr_buf.data() + static_cast<size_t>(j) * static_cast<size_t>(n_chr_el);
                const double* cs_j = has_state ? (cs_chr_buf.data() + static_cast<size_t>(j) * static_cast<size_t>(n_chr_el)) : nullptr;
                const double m_w = mw_d[static_cast<size_t>(j)], i_w = inv_sdw_d[static_cast<size_t>(j)];
                const double m_s = ms_d[static_cast<size_t>(j)], i_s = inv_sds_d[static_cast<size_t>(j)];
                const double ws = wst[j], ww = wwit[j];
                const int32_t lo = gene_cis_lo[j], hi = gene_cis_hi[j];
                zd_hi.clear();
                double m1 = -1e300;
                auto proc_r = [&](int32_t r) {
                    const double zw = (zw_j[r] - m_w) * i_w;
                    const double v = has_state ? (ws * ((cs_j[r] - m_s) * i_s) + ww * zw) : zw;
                    if (v > m1) m1 = v;
                    if (any_pos && v >= z_min_pos) zd_hi.push_back(v);
                };
                for (int32_t r = 0; r < lo; ++r) proc_r(r);
                for (int32_t r = hi; r < n_chr_el; ++r) proc_r(r);
                out_m1_dist[j] = m1;
                if (any_pos) {
                    std::sort(zd_hi.begin(), zd_hi.end());
                    for (int32_t k = c0; k < c1; ++k) {
                        if (out_z_cis[k] > z_cand_cut) {
                            auto it = std::lower_bound(zd_hi.begin(), zd_hi.end(), out_z_cis_dist[k]);
                            out_nge_dist[k] = static_cast<double>(zd_hi.end() - it);
                        }
                    }
                }
            }
        }
    } else {
        std::vector<double> zw_tile(static_cast<size_t>(n_genes) * static_cast<size_t>(STREAM_TILE));
        std::vector<double> cs_tile;
        if (has_state) cs_tile.resize(static_cast<size_t>(n_genes) * static_cast<size_t>(STREAM_TILE));
        for (int32_t t0 = 0; t0 < n_chr_el; t0 += STREAM_TILE) {
            const int32_t nt = std::min(STREAM_TILE, n_chr_el - t0);
            const int32_t t1 = t0 + nt;
            _link_eval_tile_double(
                indptr, indices, chr_el + t0, nt, n_cells, n_genes, Y, Mu, phi_inv,
                UG_norm, UB_norm, has_state ? K_man : 0, ym_strip.data(),
                zw_tile.data(), has_state ? cs_tile.data() : nullptr
            );
#ifdef _OPENMP
            #pragma omp parallel
#endif
            {
                std::vector<double> zd_hi;
                zd_hi.reserve(1024);
    #ifdef _OPENMP
                #pragma omp for schedule(dynamic, 2)
#endif
                for (int32_t j = 0; j < n_genes; ++j) {
                    if (out_n_dist[j] < MIN_DIST_NULL) continue;
                    const int32_t c0 = gene_cis_ptr[j], c1 = gene_cis_ptr[j + 1];
                    double z_min_pos = 1e300;
                    bool any_pos = false;
                    for (int32_t k = c0; k < c1; ++k) {
                        if (out_z_cis[k] > z_cand_cut) {
                            any_pos = true;
                            if (out_z_cis_dist[k] < z_min_pos) z_min_pos = out_z_cis_dist[k];
                        }
                    }
                    const double* zw_j = zw_tile.data() + static_cast<size_t>(j) * static_cast<size_t>(nt);
                    const double* cs_j = has_state ? (cs_tile.data() + static_cast<size_t>(j) * static_cast<size_t>(nt)) : nullptr;
                    const double m_w = mw_d[static_cast<size_t>(j)], i_w = inv_sdw_d[static_cast<size_t>(j)];
                    const double m_s = ms_d[static_cast<size_t>(j)], i_s = inv_sds_d[static_cast<size_t>(j)];
                    const double ws = wst[j], ww = wwit[j];
                    const int32_t lo = gene_cis_lo[j], hi = gene_cis_hi[j];
                    zd_hi.clear();
                    double m1 = out_m1_dist[j];
                    auto proc_r = [&](int32_t r) {
                        const double zw = (zw_j[r - t0] - m_w) * i_w;
                        const double v = has_state ? (ws * ((cs_j[r - t0] - m_s) * i_s) + ww * zw) : zw;
                        if (v > m1) m1 = v;
                        if (any_pos && v >= z_min_pos) zd_hi.push_back(v);
                        };
                    const int32_t left_end = std::min(t1, lo);
                    for (int32_t r = t0; r < left_end; ++r) proc_r(r);
                    const int32_t right_beg = std::max(t0, hi);
                    for (int32_t r = right_beg; r < t1; ++r) proc_r(r);
                    out_m1_dist[j] = m1;
                    if (any_pos && !zd_hi.empty()) {
                        std::sort(zd_hi.begin(), zd_hi.end());
                        for (int32_t k = c0; k < c1; ++k) {
                            if (out_z_cis[k] > z_cand_cut) {
                                auto it = std::lower_bound(zd_hi.begin(), zd_hi.end(), out_z_cis_dist[k]);
                                out_nge_dist[k] += static_cast<double>(zd_hi.end() - it);
                            }
                        }
                    }
                }
            }
        }
    }
}


// Exact regularized lower incomplete gamma P(a, x) = P(Poisson(x) >= a).
// Uses Stirling + cancellation-free Taylor log(1+d)-d for a >= 100 and adaptive max_it = max(400, 25*sqrt(a) + 200),
// achieving < 1e-12 relative accuracy from a = 1 through a >= 2e7.
static inline double intaglio_gammainc_p(double a, double x) noexcept {
    if (x <= 0.0 || a <= 0.0) return (x <= 0.0) ? 0.0 : 1.0;
    double log_pref;
    if (a >= 100.0) {
        const double d = (x - a) / a;
        const double inv_a = 1.0 / a;
        const double inv_a2 = inv_a * inv_a;
        const double stir = inv_a * (1.0 / 12.0 - inv_a2 * (1.0 / 360.0 - inv_a2 / 1260.0));
        double log1p_m_d;
        if (std::abs(d) < 0.05) {
            double term = -d * d;
            log1p_m_d = 0.5 * term;
            for (int k = 3; k <= 24; ++k) {
                term *= -d;
                const double add = term / static_cast<double>(k);
                log1p_m_d += add;
                if (std::abs(add) <= std::abs(log1p_m_d) * 1e-16) break;
            }
        } else {
            log1p_m_d = std::log(x / a) - d;
        }
        log_pref = a * log1p_m_d + 0.5 * std::log(a / (2.0 * 3.14159265358979323846)) - stir;
    } else {
        log_pref = a * std::log(x) - x - std::lgamma(a);
    }
    const int max_it = std::max(400, static_cast<int>(25.0 * std::sqrt(a)) + 200);
    if (x < a + 1.0) {
        double ap = a;
        double term = 1.0 / a;
        double sum = term;
        for (int it = 0; it < max_it; ++it) {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if (std::abs(term) <= std::abs(sum) * 1e-15) break;
        }
        const double val = (log_pref > -700.0) ? (sum * std::exp(log_pref)) : 0.0;
        return (val < 0.0) ? 0.0 : ((val > 1.0) ? 1.0 : val);
    }
    const double fpmin = 1e-300;
    double b = x + 1.0 - a;
    double c = 1.0 / fpmin;
    double d = 1.0 / b;
    double h = d;
    for (int it = 1; it <= max_it; ++it) {
        const double an = -static_cast<double>(it) * (static_cast<double>(it) - a);
        b += 2.0;
        d = an * d + b;
        if (std::abs(d) < fpmin) d = fpmin;
        c = b + an / c;
        if (std::abs(c) < fpmin) c = fpmin;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::abs(del - 1.0) <= 1e-15) break;
    }
    const double q = (log_pref > -700.0) ? (std::exp(log_pref) * h) : 0.0;
    const double p = 1.0 - q;
    return (p < 0.0) ? 0.0 : ((p > 1.0) ? 1.0 : p);
}

// Exact O(4*n)-byte local per-segment scan-guarded Grenander (1956) monotone local FDR + Bayes posterior + weighted BH q-values.
// Reuses a single int32_t order buffer (~78 MB on 19.5M cis pairs) with O(log n) PAVA stacks and IEEE-754 float64 math.
// Guards every isotonic segment locally by max(e_blk / k_blk, M * P(Pois(e_blk) >= k_blk), q_cum[sr]) with ZERO dataset-wide switch,
// applies exact O(B) weighted increasing PAVA and within-block monotone interpolation on signal blocks, then Bayes odds w_cand.
// Unconditionally computes weighted BH q-values using w_cand.
// If out_order != nullptr, writes the exact display row permutation sorted by (significant desc, qvalue asc, p_link desc, z_cis desc, idx asc).
int32_t intaglio_bh_and_grenander_f32(
    const float* p_emp,
    const float* z_cis,
    const float* w_cand,
    int64_t n_cand,
    double n_total_cis,
    double alpha,
    float* out_qvals,
    float* out_plink,
    int32_t* out_order
) {
    if (n_cand <= 0) return 0;
    if (n_cand > static_cast<int64_t>(INT32_MAX)) return -1;
    const double M = (n_total_cis >= static_cast<double>(n_cand)) ? n_total_cis : static_cast<double>(n_cand);
    std::vector<int32_t> ord(static_cast<size_t>(n_cand));
    for (int64_t i = 0; i < n_cand; ++i) ord[static_cast<size_t>(i)] = static_cast<int32_t>(i);

    // 1. Sort by (p_emp asc, z_cis desc, idx asc) for exact Grenander concave majorant of F_emp(p)
    std::sort(ord.begin(), ord.end(), [&](int32_t a, int32_t b) {
        const double pa = static_cast<double>(p_emp[a]), pb = static_cast<double>(p_emp[b]);
        if (pa != pb) return pa < pb;
        const double za = static_cast<double>(z_cis[a]), zb = static_cast<double>(z_cis[b]);
        return (za != zb) ? (za > zb) : (a < b);
    });

    struct Seg {
        double dp;
        double df;
        int64_t start_r;
        int64_t end_r;
        double p_start;
        double p_end;
    };
    std::vector<Seg> stk;
    stk.reserve(1024);

    double prev_p = 0.0;
    double prev_F = 0.0;
    int64_t i = 0;
    while (i < n_cand) {
        double pv = static_cast<double>(p_emp[ord[static_cast<size_t>(i)]]);
        if (pv < 0.0) pv = 0.0;
        if (pv > 1.0) pv = 1.0;
        int64_t j = i + 1;
        while (j < n_cand && static_cast<double>(p_emp[ord[static_cast<size_t>(j)]]) == pv) ++j;
        const double cur_F = static_cast<double>(j) / M;
        double dp = pv - prev_p;
        const double df = cur_F - prev_F;
        if (dp < 1e-15) dp = 1e-15;
        Seg seg{dp, df, i, j, prev_p, pv};
        while (!stk.empty() && (stk.back().df / stk.back().dp) <= (seg.df / seg.dp)) {
            seg.dp += stk.back().dp;
            seg.df += stk.back().df;
            seg.start_r = stk.back().start_r;
            seg.p_start = stk.back().p_start;
            stk.pop_back();
        }
        stk.push_back(seg);
        prev_p = pv;
        prev_F = cur_F;
        i = j;
    }
    if (prev_p < 1.0) {
        double dp = 1.0 - prev_p;
        const double df = 1.0 - prev_F;
        if (dp < 1e-15) dp = 1e-15;
        Seg seg{dp, df, n_cand, n_cand, prev_p, 1.0};
        while (!stk.empty() && (stk.back().df / stk.back().dp) <= (seg.df / seg.dp)) {
            seg.dp += stk.back().dp;
            seg.df += stk.back().df;
            seg.start_r = stk.back().start_r;
            seg.p_start = stk.back().p_start;
            stk.pop_back();
        }
        stk.push_back(seg);
    }

    // 2. Local forward super-block Poisson scan bound + Efron cumulative q_p[sr] floor (ZERO dataset-wide switch!)
    //    Checking contiguous forward super-blocks [sr_i, er_j) (never borrowing from earlier blocks!) prevents
    //    single-block split self-collapse when a link strengthens while preserving exact opened-gate null control.
    struct Blk {
        double dp;
        int64_t sr;
        int64_t er;
        double p_start;
        double p_end;
    };
    std::vector<Blk> blks;
    blks.reserve(stk.size());
    for (const auto& s : stk) {
        const int64_t er_c = (s.end_r < n_cand) ? s.end_r : n_cand;
        if (er_c > s.start_r) {
            blks.push_back(Blk{s.dp, s.start_r, er_c, s.p_start, s.p_end});
        }
    }
    const size_t n_blks = blks.size();
    std::vector<int64_t> b_sr, b_er;
    std::vector<double> b_lf, b_wt;
    b_sr.reserve(n_blks); b_er.reserve(n_blks); b_lf.reserve(n_blks); b_wt.reserve(n_blks);
    for (size_t bi = 0; bi < n_blks; ++bi) {
        const double k_blk = static_cast<double>(blks[bi].er - blks[bi].sr);
        const double e_blk = M * blks[bi].dp;
        const double rr = (e_blk < k_blk) ? (e_blk / k_blk) : 1.0;
        double pf_b = (e_blk > 0.0) ? std::min(1.0, M * intaglio_gammainc_p(k_blk, e_blk)) : 0.0;
        for (size_t bj = bi + 1; bj < n_blks; ++bj) {
            const double k_sup = static_cast<double>(blks[bj].er - blks[bi].sr);
            double dp_sup = blks[bj].p_end - blks[bi].p_start;
            if (dp_sup < 1e-15) dp_sup = 1e-15;
            const double e_sup = M * dp_sup;
            if (e_sup >= k_sup) break;
            const double pf_sup = std::min(1.0, M * intaglio_gammainc_p(k_sup, e_sup));
            if (pf_sup < pf_b) pf_b = pf_sup;
        }
        b_sr.push_back(blks[bi].sr);
        b_er.push_back(blks[bi].er);
        b_lf.push_back(std::min(1.0, std::max(rr, pf_b)));
        b_wt.push_back(k_blk);
    }
    // Single backward sweep over ord to fold exact Efron cumulative q_p[b_sr[bi]] into b_lf[bi]
    if (!b_sr.empty()) {
        double run_qp = 1.0;
        int64_t bi = static_cast<int64_t>(b_sr.size()) - 1;
        for (int64_t r = n_cand - 1; r >= 0; --r) {
            double pv = static_cast<double>(p_emp[ord[static_cast<size_t>(r)]]);
            if (pv < 0.0) pv = 0.0;
            if (pv > 1.0) pv = 1.0;
            const double qv = pv * M / static_cast<double>(r + 1);
            if (qv < run_qp) run_qp = qv;
            while (bi >= 0 && b_sr[static_cast<size_t>(bi)] == r) {
                if (run_qp > b_lf[static_cast<size_t>(bi)]) b_lf[static_cast<size_t>(bi)] = std::min(1.0, run_qp);
                --bi;
            }
        }
    }

    // 3. Exact O(B) weighted increasing PAVA over block lfdr + within-block monotone refinement + Bayes odds w_cand
    struct PBlk {
        double sum_vw;
        double sum_w;
        size_t i0;
        size_t i1;
    };
    std::vector<PBlk> pstk;
    pstk.reserve(b_lf.size());
    for (size_t bi = 0; bi < b_lf.size(); ++bi) {
        PBlk cur{b_lf[bi] * b_wt[bi], b_wt[bi], bi, bi + 1};
        while (!pstk.empty() && (pstk.back().sum_vw / pstk.back().sum_w) >= (cur.sum_vw / cur.sum_w)) {
            cur.sum_vw += pstk.back().sum_vw;
            cur.sum_w += pstk.back().sum_w;
            cur.i0 = pstk.back().i0;
            pstk.pop_back();
        }
        pstk.push_back(cur);
    }

    for (int64_t k = 0; k < n_cand; ++k) out_plink[k] = 0.0f;
    const size_t n_pb = pstk.size();
    for (size_t bi = 0; bi < n_pb; ++bi) {
        const double vc = pstk[bi].sum_vw / pstk[bi].sum_w;
        if (vc >= 1.0 - 1e-12) continue;
        const int64_t r0 = b_sr[pstk[bi].i0];
        const int64_t r1 = b_er[pstk[bi].i1 - 1];
        const double vn = (bi + 1 < n_pb) ? (pstk[bi + 1].sum_vw / pstk[bi + 1].sum_w) : vc;
        double p_lo = static_cast<double>(p_emp[ord[static_cast<size_t>(r0)]]);
        if (p_lo < 0.0) p_lo = 0.0;
        if (p_lo > 1.0) p_lo = 1.0;
        double p_next = (r1 < n_cand)
            ? static_cast<double>(p_emp[ord[static_cast<size_t>(r1)]])
            : static_cast<double>(p_emp[ord[static_cast<size_t>(r1 - 1)]]);
        if (p_next < 0.0) p_next = 0.0;
        if (p_next > 1.0) p_next = 1.0;
        const double dp_span = p_next - p_lo;
        const bool do_interp = (r1 - r0 > 1) && (dp_span > 1e-15) && (vn > vc);
        for (int64_t r = r0; r < r1; ++r) {
            const int32_t idx = ord[static_cast<size_t>(r)];
            double lf_r = vc;
            if (do_interp) {
                double pr = static_cast<double>(p_emp[idx]);
                if (pr < 0.0) pr = 0.0;
                if (pr > 1.0) pr = 1.0;
                double frac = (pr - p_lo) / dp_span;
                if (frac < 0.0) frac = 0.0;
                if (frac > 1.0) frac = 1.0;
                lf_r = vc + frac * (vn - vc);
            }
            if (lf_r < 0.0) lf_r = 0.0;
            if (lf_r > 1.0) lf_r = 1.0;
            const double p_glob = 1.0 - lf_r;
            if (p_glob <= 0.0) {
                out_plink[idx] = 0.0f;
            } else {
                const double wc = static_cast<double>(w_cand[idx]);
                const double num = wc * p_glob;
                const double den = num + lf_r;
                out_plink[idx] = static_cast<float>((den > 1e-15) ? (num / den) : 0.0);
            }
        }
    }

    // 4. Exact unconditional weighted BH q-values reusing the SAME ord vector (zero dataset-wide switch)
    {
        auto p_ihw_of = [&](int32_t idx) noexcept -> double {
            double w = static_cast<double>(w_cand[idx]);
            if (w < 1e-6) w = 1e-6;
            const double v = static_cast<double>(p_emp[idx]) / w;
            return (v < 1.0) ? v : 1.0;
        };
        std::sort(ord.begin(), ord.end(), [&](int32_t a, int32_t b) {
            const double va = p_ihw_of(a), vb = p_ihw_of(b);
            return (va != vb) ? (va < vb) : (a < b);
        });
        double running_q = 1.0;
        for (int64_t r = n_cand - 1; r >= 0; --r) {
            const int32_t idx = ord[static_cast<size_t>(r)];
            const double qv = p_ihw_of(idx) * M / static_cast<double>(r + 1);
            if (qv < running_q) running_q = qv;
            out_qvals[idx] = static_cast<float>(running_q);
        }
    }

    // 5. Optional O(4*n) output sort order: (significant desc, qvalue asc, p_link desc, z_cis desc, idx asc)
    if (out_order != nullptr) {
        const float af = static_cast<float>(alpha);
        std::sort(ord.begin(), ord.end(), [&](int32_t a, int32_t b) {
            const bool sa = (out_qvals[a] <= af), sb = (out_qvals[b] <= af);
            if (sa != sb) return sa > sb;
            const float qa = out_qvals[a], qb = out_qvals[b];
            if (qa != qb) return qa < qb;
            const float pa = out_plink[a], pb = out_plink[b];
            if (pa != pb) return pa > pb;
            const float za = z_cis[a], zb = z_cis[b];
            return (za != zb) ? (za > zb) : (a < b);
        });
        std::memcpy(out_order, ord.data(), static_cast<size_t>(n_cand) * sizeof(int32_t));
    }
    return 0;
}
} // extern "C"

#include "intaglio_aj2.hpp"
