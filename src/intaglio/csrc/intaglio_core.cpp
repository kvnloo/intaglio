// INTAGLIO native C++20/OpenMP core kernels
// Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. MIT License.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <array>
#include <cerrno>
#include <charconv>
#include <climits>
#include <memory>
#include <stdexcept>
#include <zlib.h>
#if !defined(_WIN32)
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

inline int64_t fast_atoi(const char* s, const char* end) {
    int64_t val = 0;
    while (s < end) {
        unsigned d = static_cast<unsigned>(*s - '0');
        if (d > 9) break;
        val = val * 10 + d;
        ++s;
    }
    return val;
}

// Fast splitmix64 PRNG for deterministic Rademacher signs
inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Fast Binomial(n, 0.5) -> Rademacher sum = 2*B - n
inline int32_t rademacher_sum_fast(int32_t n, uint64_t& state) {
    if (n <= 0) return 0;
    if (n == 1) {
        state = splitmix64(state);
        return (state & 1ULL) ? 1 : -1;
    }
    if (n <= 64) {
        state = splitmix64(state);
        uint64_t mask = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
        int32_t ones = __builtin_popcountll(state & mask);
        return 2 * ones - n;
    }
    // For larger n, sum 64-bit chunks (exact!)
    int32_t ones = 0;
    int32_t rem = n;
    while (rem >= 64) {
        state = splitmix64(state);
        ones += __builtin_popcountll(state);
        rem -= 64;
    }
    if (rem > 0) {
        state = splitmix64(state);
        uint64_t mask = (1ULL << rem) - 1ULL;
        ones += __builtin_popcountll(state & mask);
    }
    return 2 * ones - n;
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
// 1. Streaming C++20/zlib fragment file parser -> leaf CSR + length histogram
//    + diploid allelic collision counts + optional binary fragment dumps
// ---------------------------------------------------------------------------
// Reads fragments.tsv.gz (chrom, start, end, barcode, [dup_count]).
// Filters to known barcodes (passed as NUL-separated flat buffer) and known
// chromosomes (passed as chrom_names + chrom_offsets in leaf bins).
// Outputs:
//   - len_hist[1024]: fragment length histogram (0..1023)
//   - cell_nfrag[n_cells]: total kept fragments per cell
//   - cell_collisions[n_cells]: excess >2-overlap allelic collisions per cell
//   - out_cell, out_leaf, out_len, out_mid (or aggregated CSR triplets via callback/file)
// Returns number of kept fragments, or <0 on error.
int64_t intaglio_stream_fragments_to_bins(
    const char* frag_path,
    const char* barcodes_flat,        // NUL-separated barcodes
    int32_t n_cells,
    const char* chroms_flat,          // NUL-separated allowed chromosomes
    const int64_t* chrom_lengths,     // bp length per chrom
    const int64_t* chrom_leaf_offset, // starting global leaf bin id per chrom
    int32_t n_chroms,
    int32_t leaf_bp,
    int64_t* len_hist_1024,           // [1024]
    int64_t* cell_nfrag,              // [n_cells]
    int64_t* cell_collisions,         // [n_cells]
    const char* out_bin_dir           // if non-empty, writes per-chrom binary shards (int32 start, int32 end, int32 cell_id)
) {
    // Build barcode map
    std::unordered_map<std::string_view, int32_t> bc_map;
    bc_map.reserve(static_cast<size_t>(n_cells) * 2);
    const char* p = barcodes_flat;
    for (int32_t i = 0; i < n_cells; ++i) {
        size_t len = std::strlen(p);
        bc_map.emplace(std::string_view(p, len), i);
        p += len + 1;
    }

    // Build chrom map
    std::unordered_map<std::string_view, int32_t> chr_map;
    chr_map.reserve(static_cast<size_t>(n_chroms) * 2);
    p = chroms_flat;
    for (int32_t i = 0; i < n_chroms; ++i) {
        size_t len = std::strlen(p);
        chr_map.emplace(std::string_view(p, len), i);
        p += len + 1;
    }

    bool write_shards = (out_bin_dir != nullptr && out_bin_dir[0] != '\0');
    const int32_t n_direct = (n_chroms <= 256) ? n_chroms : 255;
    const bool has_pooled = (n_chroms > 256);
    std::vector<FILE*> shard_files(n_direct, nullptr);
    std::vector<std::vector<int32_t>> shard_bufs(n_direct);
    FILE* pooled_file = nullptr;
    std::vector<int32_t> pooled_buf;
    if (write_shards) {
        for (int32_t c = 0; c < n_direct; ++c) {
            std::string fpath = std::string(out_bin_dir) + "/chr_" + std::to_string(c) + ".bin";
            shard_files[c] = std::fopen(fpath.c_str(), "wb");
            if (!shard_files[c]) {
                for (int32_t j = 0; j < c; ++j) { if (shard_files[j]) std::fclose(shard_files[j]); }
                return -2;
            }
            shard_bufs[c].reserve(3 * 16384);
        }
        if (has_pooled) {
            std::string ppath = std::string(out_bin_dir) + "/chr_pooled.bin";
            pooled_file = std::fopen(ppath.c_str(), "wb");
            if (!pooled_file) {
                for (int32_t j = 0; j < n_direct; ++j) { if (shard_files[j]) std::fclose(shard_files[j]); }
                return -2;
            }
            pooled_buf.reserve(4 * 16384);
        }
    }

    // Streaming collision detector with timestamp-based per-cell disorder tracking.
    // Exact in one pass for coordinate-sorted, barcode-sorted, and concatenated multi-sample
    // (disjoint-barcode) inputs; only cells that see a start reversal or revisit a chromosome
    // that was globally departed after that cell's first_seen timestamp are marked dirty.
    uint64_t frag_seq = 0;
    std::vector<uint64_t> chrom_last_leave(static_cast<size_t>(std::max<int32_t>(n_chroms, 0)), 0);
    std::vector<CellStreamState> cell_state(static_cast<size_t>(std::max<int32_t>(n_cells, 0)));
    std::vector<size_t> shard_counts(n_direct, 0);
    size_t pooled_count = 0;
    int32_t prev_cid = -1;
    size_t n_dirty_cells = 0;

    auto record_collision_and_order = [&](int32_t cid_v, int32_t s_v, int32_t e_v, int32_t cell_v) {
        ++frag_seq;
        if (cid_v < n_direct) {
            shard_counts[cid_v] += 1;
        } else {
            pooled_count += 1;
        }
        if (cid_v != prev_cid) {
            if (prev_cid >= 0) chrom_last_leave[prev_cid] = frag_seq;
            prev_cid = cid_v;
        }
        CellStreamState& st = cell_state[cell_v];
        if (st.first_seen == 0) {
            st.first_seen = frag_seq;
            st.min_cid = cid_v;
            st.max_cid = cid_v;
        } else {
            if (cid_v < st.min_cid) st.min_cid = cid_v;
            if (cid_v > st.max_cid) st.max_cid = cid_v;
        }
        if (!st.dirty) {
            if (st.last_chr == cid_v) {
                if (s_v < st.last_start) {
                    st.dirty = 1;
                    ++n_dirty_cells;
                } else {
                    if (s_v < st.end1 && s_v < st.end2) {
                        cell_collisions[cell_v] += 1;
                    }
                    if (e_v > st.end1) {
                        st.end2 = st.end1;
                        st.end1 = e_v;
                    } else if (e_v > st.end2) {
                        st.end2 = e_v;
                    }
                }
            } else {
                if (st.last_chr >= 0 && chrom_last_leave[cid_v] > st.first_seen) {
                    st.dirty = 1;
                    ++n_dirty_cells;
                }
                st.last_chr = cid_v;
                st.end1 = e_v;
                st.end2 = -1;
            }
            st.last_start = s_v;
        }
    };

    gzFile gz = gzopen(frag_path, "rb");
    if (!gz) {
        for (FILE* f : shard_files) { if (f) std::fclose(f); }
            if (pooled_file) std::fclose(pooled_file);
        return -1;
    }
    gzbuffer(gz, 1 << 20); // 1 MB zlib internal buffer

    constexpr size_t BUF_SZ = 8 * 1024 * 1024;
    std::vector<char> buf(BUF_SZ + 1);
    std::string leftover;
    leftover.reserve(4096);

    int64_t total_kept = 0;
    bool write_ok = true;
    std::string cached_chr_str;
    int32_t cached_chr_id = -2;

    while (true) {
        int nread = gzread(gz, buf.data(), static_cast<unsigned>(BUF_SZ));
        if (nread < 0) {
            gzclose(gz);
            for (FILE* f : shard_files) { if (f) std::fclose(f); }
            if (pooled_file) std::fclose(pooled_file);
            return -3;
        }
        if (nread == 0) break;

        const char* cur = buf.data();
        const char* end = cur + nread;

        // Handle leftover line from previous chunk
        if (!leftover.empty()) {
            const char* nl = static_cast<const char*>(std::memchr(cur, '\n', static_cast<size_t>(end - cur)));
            if (!nl) {
                leftover.append(cur, static_cast<size_t>(end - cur));
                continue;
            }
            leftover.append(cur, static_cast<size_t>(nl - cur));
            cur = nl + 1;

            // Parse leftover line
            const char* ls = leftover.data();
            const char* le = ls + leftover.size();
            if (ls < le && *ls != '#') {
                const char* t1 = static_cast<const char*>(std::memchr(ls, '\t', static_cast<size_t>(le - ls)));
                if (t1) {
                    const char* t2 = static_cast<const char*>(std::memchr(t1 + 1, '\t', static_cast<size_t>(le - (t1 + 1))));
                    if (t2) {
                        const char* t3 = static_cast<const char*>(std::memchr(t2 + 1, '\t', static_cast<size_t>(le - (t2 + 1))));
                        if (t3) {
                            const char* t4 = static_cast<const char*>(std::memchr(t3 + 1, '\t', static_cast<size_t>(le - (t3 + 1))));
                            const char* bc_end = t4 ? t4 : le;
                            if (bc_end > t3 + 1 && *(bc_end - 1) == '\r') --bc_end;
                            std::string_view chr_sv(ls, static_cast<size_t>(t1 - ls));
                            int32_t cid = -1;
                            if (chr_sv == cached_chr_str) {
                                cid = cached_chr_id;
                            } else {
                                auto itc = chr_map.find(chr_sv);
                                cid = (itc != chr_map.end()) ? itc->second : -1;
                                cached_chr_str.assign(chr_sv);
                                cached_chr_id = cid;
                            }
                            if (cid >= 0) {
                                std::string_view bc_sv(t3 + 1, static_cast<size_t>(bc_end - (t3 + 1)));
                                auto itb = bc_map.find(bc_sv);
                                if (itb != bc_map.end()) {
                                    int32_t cell = itb->second;
                                    int64_t s = fast_atoi(t1 + 1, t2);
                                    int64_t e = fast_atoi(t2 + 1, t3);
                                    if (e > s && s >= 0 && e <= chrom_lengths[cid]) {
                                        int64_t flen = e - s;
                                        int32_t hbin = static_cast<int32_t>(std::min<int64_t>(flen, 1023));
                                        len_hist_1024[hbin] += 1;
                                        cell_nfrag[cell] += 1;
                                        record_collision_and_order(
                                            cid, static_cast<int32_t>(s), static_cast<int32_t>(e), cell
                                        );
                                        if (write_shards) {
                                            if (cid < n_direct) {
                                                auto& sb = shard_bufs[cid];
                                                sb.push_back(static_cast<int32_t>(s));
                                                sb.push_back(static_cast<int32_t>(e));
                                                sb.push_back(cell);
                                                if (sb.size() >= 3 * 16384) {
                                                    if (std::fwrite(sb.data(), sizeof(int32_t), sb.size(), shard_files[cid]) != sb.size()) write_ok = false;
                                                    sb.clear();
                                                }
                                            } else if (pooled_file) {
                                                pooled_buf.push_back(static_cast<int32_t>(s));
                                                pooled_buf.push_back(static_cast<int32_t>(e));
                                                pooled_buf.push_back(cell);
                                                pooled_buf.push_back(cid);
                                                if (pooled_buf.size() >= 4 * 16384) {
                                                    if (std::fwrite(pooled_buf.data(), sizeof(int32_t), pooled_buf.size(), pooled_file) != pooled_buf.size()) write_ok = false;
                                                    pooled_buf.clear();
                                                }
                                            }
                                        }
                                        ++total_kept;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            leftover.clear();
        }

        // Fast inner loop over full lines in chunk
        while (cur < end) {
            const char* nl = static_cast<const char*>(std::memchr(cur, '\n', static_cast<size_t>(end - cur)));
            if (!nl) {
                leftover.assign(cur, static_cast<size_t>(end - cur));
                break;
            }
            const char* ls = cur;
            const char* le = nl;
            cur = nl + 1;
            if (ls == le || *ls == '#') continue;

            const char* t1 = static_cast<const char*>(std::memchr(ls, '\t', static_cast<size_t>(le - ls)));
            if (!t1) continue;
            const char* t2 = static_cast<const char*>(std::memchr(t1 + 1, '\t', static_cast<size_t>(le - (t1 + 1))));
            if (!t2) continue;
            const char* t3 = static_cast<const char*>(std::memchr(t2 + 1, '\t', static_cast<size_t>(le - (t2 + 1))));
            if (!t3) continue;
            const char* t4 = static_cast<const char*>(std::memchr(t3 + 1, '\t', static_cast<size_t>(le - (t3 + 1))));
            const char* bc_end = t4 ? t4 : le;
            if (bc_end > t3 + 1 && *(bc_end - 1) == '\r') --bc_end;

            std::string_view chr_sv(ls, static_cast<size_t>(t1 - ls));
            int32_t cid = -1;
            if (chr_sv == cached_chr_str) {
                cid = cached_chr_id;
            } else {
                auto itc = chr_map.find(chr_sv);
                cid = (itc != chr_map.end()) ? itc->second : -1;
                cached_chr_str.assign(chr_sv);
                cached_chr_id = cid;
            }
            if (cid < 0) continue;

            std::string_view bc_sv(t3 + 1, static_cast<size_t>(bc_end - (t3 + 1)));
            auto itb = bc_map.find(bc_sv);
            if (itb == bc_map.end()) continue;

            int32_t cell = itb->second;
            int64_t s = fast_atoi(t1 + 1, t2);
            int64_t e = fast_atoi(t2 + 1, t3);
            if (e <= s || s < 0 || e > chrom_lengths[cid]) continue;

            int64_t flen = e - s;
            len_hist_1024[std::min<int64_t>(flen, 1023)] += 1;
            cell_nfrag[cell] += 1;
            record_collision_and_order(cid, static_cast<int32_t>(s), static_cast<int32_t>(e), cell);
            if (write_shards) {
                if (cid < n_direct) {
                    auto& sb = shard_bufs[cid];
                    sb.push_back(static_cast<int32_t>(s));
                    sb.push_back(static_cast<int32_t>(e));
                    sb.push_back(cell);
                    if (sb.size() >= 3 * 16384) {
                        if (std::fwrite(sb.data(), sizeof(int32_t), sb.size(), shard_files[cid]) != sb.size()) write_ok = false;
                        sb.clear();
                    }
                } else if (pooled_file) {
                    pooled_buf.push_back(static_cast<int32_t>(s));
                    pooled_buf.push_back(static_cast<int32_t>(e));
                    pooled_buf.push_back(cell);
                    pooled_buf.push_back(cid);
                    if (pooled_buf.size() >= 4 * 16384) {
                        if (std::fwrite(pooled_buf.data(), sizeof(int32_t), pooled_buf.size(), pooled_file) != pooled_buf.size()) write_ok = false;
                        pooled_buf.clear();
                    }
                }
            }
            ++total_kept;
        }
    }

    gzclose(gz);
    if (!leftover.empty()) {
        const char* ls = leftover.data();
        const char* le = ls + leftover.size();
        if (le > ls && *(le - 1) == '\r') --le;
        if (ls < le && *ls != '#') {
            const char* t1 = static_cast<const char*>(std::memchr(ls, '\t', static_cast<size_t>(le - ls)));
            if (t1) {
                const char* t2 = static_cast<const char*>(std::memchr(t1 + 1, '\t', static_cast<size_t>(le - (t1 + 1))));
                if (t2) {
                    const char* t3 = static_cast<const char*>(std::memchr(t2 + 1, '\t', static_cast<size_t>(le - (t2 + 1))));
                    if (t3) {
                        const char* t4 = static_cast<const char*>(std::memchr(t3 + 1, '\t', static_cast<size_t>(le - (t3 + 1))));
                        const char* bc_end = t4 ? t4 : le;
                        auto cit = chr_map.find(std::string_view(ls, static_cast<size_t>(t1 - ls)));
                        if (cit != chr_map.end()) {
                            int32_t cid = cit->second;
                            auto bit = bc_map.find(std::string_view(t3 + 1, static_cast<size_t>(bc_end - (t3 + 1))));
                            if (bit != bc_map.end()) {
                                int64_t s = fast_atoi(t1 + 1, t2);
                                int64_t e = fast_atoi(t2 + 1, t3);
                                if (e > s && s >= 0 && e <= chrom_lengths[cid]) {
                                    int32_t cell = bit->second;
                                    int64_t flen = e - s;
                                    len_hist_1024[(flen < 1023) ? flen : 1023] += 1;
                                    cell_nfrag[cell] += 1;
                                    record_collision_and_order(
                                        cid, static_cast<int32_t>(s), static_cast<int32_t>(e), cell
                                    );
                                    if (write_shards) {
                                        if (cid < n_direct) {
                                            auto& sb = shard_bufs[cid];
                                            sb.push_back(static_cast<int32_t>(s));
                                            sb.push_back(static_cast<int32_t>(e));
                                            sb.push_back(cell);
                                        } else if (pooled_file) {
                                            pooled_buf.push_back(static_cast<int32_t>(s));
                                            pooled_buf.push_back(static_cast<int32_t>(e));
                                            pooled_buf.push_back(cell);
                                            pooled_buf.push_back(cid);
                                        }
                                    }
                                    ++total_kept;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (write_shards) {
        for (int32_t c = 0; c < n_direct; ++c) {
            if (!shard_bufs[c].empty()) {
                size_t nw = std::fwrite(shard_bufs[c].data(), sizeof(int32_t), shard_bufs[c].size(), shard_files[c]);
                if (nw != shard_bufs[c].size()) write_ok = false;
            }
            if (shard_files[c]) std::fclose(shard_files[c]);
        }
        if (pooled_file) {
            if (!pooled_buf.empty()) {
                size_t nw = std::fwrite(pooled_buf.data(), sizeof(int32_t), pooled_buf.size(), pooled_file);
                if (nw != pooled_buf.size()) write_ok = false;
            }
            std::fclose(pooled_file);
        }
        // If any cell saw out-of-order starts or revisited a chromosome, recompute exact
        // diploid >2-overlap collisions for dirty cells only in bounded memory via external k-way merge.
        if (n_dirty_cells > 0 && write_ok) {
            try {
                int32_t dirty_min_cid = n_chroms;
                int32_t dirty_max_cid = -1;
                for (int32_t i = 0; i < n_cells; ++i) {
                    if (cell_state[i].dirty) {
                        cell_collisions[i] = 0;
                        if (cell_state[i].min_cid >= 0) {
                            dirty_min_cid = std::min(dirty_min_cid, cell_state[i].min_cid);
                            dirty_max_cid = std::max(dirty_max_cid, cell_state[i].max_cid);
                        }
                    }
                }
                const bool all_dirty = (n_dirty_cells == static_cast<size_t>(n_cells));
                auto direct_less = [](const FragRec3& a, const FragRec3& b) {
                    if (a.cell != b.cell) return a.cell < b.cell;
                    if (a.s != b.s) return a.s < b.s;
                    return a.e < b.e;
                };
                auto direct_same_group = [](const FragRec3& a, const FragRec3& b) {
                    return a.cell == b.cell;
                };
                int32_t c_lo = std::max<int32_t>(0, dirty_min_cid);
                int32_t c_hi = std::min<int32_t>(n_direct - 1, dirty_max_cid);
                for (int32_t c = c_lo; c <= c_hi && write_ok; ++c) {
                    size_t n_rec = shard_counts[c];
                    if (n_rec == 0) continue;
                    std::string fpath = std::string(out_bin_dir) + "/chr_" + std::to_string(c) + ".bin";
                    std::string tpref = std::string(out_bin_dir) + "/.intaglio_coll_c" + std::to_string(c);
                    if (!recompute_shard_collisions<FragRec3>(
                            fpath, n_rec, tpref, cell_state, all_dirty,
                            cell_collisions, direct_less, direct_same_group)) {
                        write_ok = false;
                    }
                }
                if (has_pooled && pooled_count > 0 && dirty_max_cid >= n_direct && write_ok) {
                    auto pooled_less = [](const FragRec4& a, const FragRec4& b) {
                        if (a.cid != b.cid) return a.cid < b.cid;
                        if (a.cell != b.cell) return a.cell < b.cell;
                        if (a.s != b.s) return a.s < b.s;
                        return a.e < b.e;
                    };
                    auto pooled_same_group = [](const FragRec4& a, const FragRec4& b) {
                        return a.cid == b.cid && a.cell == b.cell;
                    };
                    std::string ppath = std::string(out_bin_dir) + "/chr_pooled.bin";
                    std::string tpref = std::string(out_bin_dir) + "/.intaglio_coll_pooled";
                    if (!recompute_shard_collisions<FragRec4>(
                            ppath, pooled_count, tpref, cell_state, all_dirty,
                            cell_collisions, pooled_less, pooled_same_group)) {
                        write_ok = false;
                    }
                }
            } catch (...) {
                write_ok = false;
            }
        }
    } else if (n_dirty_cells > 0) {
        return -5;
    }
    return write_ok ? total_kept : -4;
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
    std::vector<std::vector<double>> tl_gc;
    if (has_seq && cell_gc_sums != nullptr) {
        tl_gc.assign(n_threads, std::vector<double>(static_cast<size_t>(n_cells) * 4, 0.0));
    }

#ifdef _OPENMP
    #pragma omp parallel num_threads(n_threads)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        auto& lb = tl_bins[tid];
        double* lgc = (has_seq && cell_gc_sums != nullptr) ? tl_gc[tid].data() : nullptr;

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
            if (lgc != nullptr && cell >= 0 && cell < n_cells) {
                int32_t s0 = std::max<int32_t>(0, s);
                int32_t e0 = std::min<int32_t>(static_cast<int32_t>(chrom_len), e);
                int32_t L = e0 - s0;
                if (L > 0) {
                    double gc = static_cast<double>(gc_pref[e0] - gc_pref[s0]) / static_cast<double>(L);
                    double x = 2.0 * gc - 1.0;
                    double p1 = x;
                    double p2 = 0.5 * (3.0 * x * x - 1.0);
                    double p3 = 0.5 * (5.0 * x * x * x - 3.0 * x);
                    double* dst = lgc + static_cast<size_t>(cell) * 4;
                    dst[0] += 1.0;
                    dst[1] += p1;
                    dst[2] += p2;
                    dst[3] += p3;
                }
            }
        }
    }

    for (int t = 0; t < n_threads; ++t) {
        for (int32_t b = 0; b < n_bins; ++b) bin_totals[b] += tl_bins[t][b];
        if (has_seq && cell_gc_sums != nullptr) {
            const auto& g = tl_gc[t];
            for (size_t k = 0; k < g.size(); ++k) cell_gc_sums[k] += g[k];
        }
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
    std::vector<std::vector<double>> tl_ok(n_threads, std::vector<double>(n_kmer, 0.0));
    std::vector<std::vector<double>> tl_bk(n_threads, std::vector<double>(n_kmer, 0.0));
    std::vector<std::vector<double>> tl_od(n_threads, std::vector<double>(320, 0.0));
    std::vector<std::vector<double>> tl_bd(n_threads, std::vector<double>(320, 0.0));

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
        auto& od = tl_od[tid];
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
        auto& bd = tl_bd[tid];
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int32_t b = 0; b < n_blocks; ++b) {
            double ow = blk_weight[b];
            if (ow <= 0.0) continue;
            int64_t s0 = std::max<int64_t>(12, static_cast<int64_t>(b) * block_bp);
            int64_t e0 = std::min<int64_t>(chrom_len - 12, static_cast<int64_t>(b + 1) * block_bp);
            if (e0 <= s0) continue;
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

    for (int t = 0; t < n_threads; ++t) {
        for (int32_t k = 0; k < n_kmer; ++k) {
            obs_kmer[k] += tl_ok[t][k];
            bg_kmer[k] += tl_bk[t][k];
        }
        for (int32_t k = 0; k < 320; ++k) {
            obs_dinuc[k] += tl_od[t][k];
            bg_dinuc[k] += tl_bd[t][k];
        }
    }
    return static_cast<int64_t>(cuts.size());
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Given leaf-collapsed table Phi [n_leaves, q], cell-specific null shift mu0_V [n_cells, q]
// (computed in O(4*q) via 4-point Gauss-Legendre quadrature!), cell weights omega [n_cells],
// and CSR fragment-midpoint matrix (indptr, indices, data):
// Accumulates leaf gradient W_leaf [n_leaves, q] and cell-null coefficients W_mu0 [n_cells, q]
// such that:
//   C_bio @ V = LeafAdjoint(W_leaf) - sum_i mu0_i * W_mu0[i]
// Mode 0: exact observed hollow U-statistic C_bio @ V
// Mode 1: exact variance-matched Rademacher-Hollow mirror null C_null @ V
void intaglio_hollow_spmm(
    const int64_t* indptr,     // [n_cells + 1]
    const int32_t* indices,    // [nnz]
    const float* data,         // [nnz] fragment midpoint counts X_ij
    int32_t n_cells,
    int32_t n_leaves,
    int32_t q,
    const float* Phi_leaf,     // [n_leaves, q]
    const float* mu0_V,        // [n_cells, q] = <mu_{0,i}, V>
    const float* omega,        // [n_cells] normalized cell weights (sum = 1)
    int32_t mode,              // 0 = observed C_bio, 1 = Rademacher-hollow mirror null C_null
    uint64_t seed,
    float* W_leaf_out,         // [n_leaves, q] output (zeroed inside)
    float* W_mu0_out           // [n_cells, q] output (coeff multiplying -mu_{0,i})
) {
    std::memset(W_leaf_out, 0, sizeof(float) * static_cast<size_t>(n_leaves) * q);

    int n_threads = 1;
#ifdef _OPENMP
    n_threads = std::max(1, omp_get_max_threads());
#endif
    // Thread-local leaf buffers if memory permits (< 1.5 GB total), else atomic
    size_t buf_bytes = static_cast<size_t>(n_leaves) * q * sizeof(float);
    bool use_tl = (buf_bytes * static_cast<size_t>(n_threads) <= 1500ULL * 1024ULL * 1024ULL);
    std::vector<std::vector<float>> tl_wleaf;
    if (use_tl) {
        tl_wleaf.assign(n_threads, std::vector<float>(static_cast<size_t>(n_leaves) * q, 0.0f));
    }

#ifdef _OPENMP
    #pragma omp parallel num_threads(n_threads)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        float* wl = use_tl ? tl_wleaf[tid].data() : W_leaf_out;
        std::vector<double> A(q), B(q);
        std::vector<int32_t> s_vals;

#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int32_t i = 0; i < n_cells; ++i) {
            float wi = omega[i];
            int64_t r0 = indptr[i], r1 = indptr[i + 1];
            float* wm_dst = W_mu0_out + static_cast<size_t>(i) * q;
            if (wi <= 0.0f || r1 <= r0) {
                std::memset(wm_dst, 0, sizeof(float) * q);
                continue;
            }
            double ni = 0.0;
            for (int64_t p = r0; p < r1; ++p) ni += static_cast<double>(data[p]);
            if (ni < 2.0) {
                std::memset(wm_dst, 0, sizeof(float) * q);
                continue;
            }
            const float* m0 = mu0_V + static_cast<size_t>(i) * q;
            std::fill(A.begin(), A.end(), 0.0);
            for (int64_t p = r0; p < r1; ++p) {
                int32_t j = indices[p];
                double xij = static_cast<double>(data[p]);
                const float* pj = Phi_leaf + static_cast<size_t>(j) * q;
                for (int32_t c = 0; c < q; ++c) {
                    A[c] += xij * static_cast<double>(pj[c]);
                }
            }
            for (int32_t c = 0; c < q; ++c) {
                A[c] = A[c] / ni - static_cast<double>(m0[c]);
            }

            double inv_denom = static_cast<double>(wi) / (ni * (ni - 1.0));
            if (mode == 0) {
                // Observed hollow U-statistic:
                //   leaf j: inv_denom * xij * (ni * A - (Phi_j - m0))
                //   -mu0_i coeff: wi * A  (exact algebraic simplification!)
                for (int32_t c = 0; c < q; ++c) {
                    wm_dst[c] = static_cast<float>(static_cast<double>(wi) * A[c]);
                }
                for (int64_t p = r0; p < r1; ++p) {
                    int32_t j = indices[p];
                    double scale = inv_denom * static_cast<double>(data[p]);
                    const float* pj = Phi_leaf + static_cast<size_t>(j) * q;
                    float* dst = wl + static_cast<size_t>(j) * q;
                    for (int32_t c = 0; c < q; ++c) {
                        double qij = static_cast<double>(pj[c]) - static_cast<double>(m0[c]);
                        float val = static_cast<float>(scale * (ni * A[c] - qij));
                        if (use_tl) {
                            dst[c] += val;
                        } else {
#ifdef _OPENMP
                            #pragma omp atomic
#endif
                            dst[c] += val;
                        }
                    }
                }
            } else {
                // Exact variance-matched Rademacher-Hollow mirror null:
                //   s_ij = sum_{m at j} eps_{i,m}, s_bar = sum_j s_ij
                //   B = (1/ni) * sum_j s_ij * (Phi_j - m0)
                //   leaf j: inv_denom * (ni * s_ij * B - xij * (Phi_j - m0))
                //   -mu0_i coeff: inv_denom * (ni * s_bar * B - ni * A)
                int64_t row_nnz = r1 - r0;
                if (static_cast<int64_t>(s_vals.size()) < row_nnz) s_vals.resize(row_nnz);
                uint64_t cell_hash = 0x9e3779b97f4a7c15ULL ^ seed;
                for (int64_t p = r0; p < r1; ++p) {
                    cell_hash ^= splitmix64((static_cast<uint64_t>(indices[p]) << 20) ^ static_cast<uint64_t>(std::llround(data[p])) ^ 0x517cc1b727220a95ULL);
                }
                uint64_t st = splitmix64(cell_hash);
                double s_bar = 0.0;
                std::fill(B.begin(), B.end(), 0.0);
                for (int64_t k = 0; k < row_nnz; ++k) {
                    int64_t p = r0 + k;
                    int32_t cnt = static_cast<int32_t>(std::llround(data[p]));
                    int32_t sij = rademacher_sum_fast(cnt, st);
                    s_vals[k] = sij;
                    s_bar += static_cast<double>(sij);
                    if (sij != 0) {
                        int32_t j = indices[p];
                        double ds = static_cast<double>(sij);
                        const float* pj = Phi_leaf + static_cast<size_t>(j) * q;
                        for (int32_t c = 0; c < q; ++c) {
                            B[c] += ds * (static_cast<double>(pj[c]) - static_cast<double>(m0[c]));
                        }
                    }
                }
                for (int32_t c = 0; c < q; ++c) {
                    B[c] /= ni;
                    wm_dst[c] = static_cast<float>(inv_denom * (ni * s_bar * B[c] - ni * A[c]));
                }
                for (int64_t k = 0; k < row_nnz; ++k) {
                    int64_t p = r0 + k;
                    int32_t j = indices[p];
                    double xij = static_cast<double>(data[p]);
                    double ds = static_cast<double>(s_vals[k]);
                    const float* pj = Phi_leaf + static_cast<size_t>(j) * q;
                    float* dst = wl + static_cast<size_t>(j) * q;
                    for (int32_t c = 0; c < q; ++c) {
                        double qij = static_cast<double>(pj[c]) - static_cast<double>(m0[c]);
                        float val = static_cast<float>(inv_denom * (ni * ds * B[c] - xij * qij));
                        if (use_tl) {
                            dst[c] += val;
                        } else {
#ifdef _OPENMP
                            #pragma omp atomic
#endif
                            dst[c] += val;
                        }
                    }
                }
            }
        }
    }

    if (use_tl) {
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int64_t idx = 0; idx < static_cast<int64_t>(n_leaves) * q; ++idx) {
            float sum = 0.0f;
            for (int t = 0; t < n_threads; ++t) sum += tl_wleaf[t][idx];
            W_leaf_out[idx] = sum;
        }
    }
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

        // Precompute b(d) and K_perp(d) across window [wL, wR] (win_len <= 201)
        constexpr int32_t MAX_WIN = 256;
        double kp_arr[MAX_WIN];
        double b_arr[MAX_WIN];
        double pair_var_cache[MAX_WIN];
        const bool use_stack = (win_len <= MAX_WIN);
        double var_per_cut = 0.0;
        for (int32_t d = 0; d < win_len; ++d) {
            double b = std::max(1e-12, static_cast<double>(bm[d]));
            double u = static_cast<double>(d - R_nfr) * inv_R;
            double kp = static_cast<double>(km[d]) - (beta0 + beta1 * u + beta2 * u * u);
            if (use_stack) {
                kp_arr[d] = kp;
                b_arr[d] = b;
                pair_var_cache[d] = -1.0;
            }
            var_per_cut += (b / M0) * kp * kp;
        }

        // Score observed cuts: U_fp = -sum_f [K_perp(tL) + K_perp(tR)] = -sum_{x in cuts in W_m} K_perp(x)
        double U = 0.0;
        for (const int32_t* it = it0; it < it1; ++it) {
            int32_t d = *it - wL;
            if (use_stack) {
                U -= kp_arr[d];
            } else {
                double u = static_cast<double>(d - R_nfr) * inv_R;
                U -= static_cast<double>(km[d]) - (beta0 + beta1 * u + beta2 * u * u);
            }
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
            if (use_stack && fl >= wL && fr <= wR && ell >= 0 && ell < win_len) {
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

#ifdef _OPENMP
    #pragma omp parallel num_threads(n_threads)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        auto& lh = tl_hits[tid];
        lh.reserve(4096);

#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int64_t i = 0; i < n_pos; ++i) {
            float sf = 0.0f, sr = 0.0f;
            bool ok = true;
            for (int32_t j = 0; j < W; ++j) {
                int8_t b = cat_seq[i + j];
                if (b < 0) { ok = false; break; }
                sf += lo_fwd[j * 4 + b];
                sr += lo_rev[j * 4 + b];
            }
            if (!ok) continue;
            float best = (sf >= sr) ? sf : sr;
            if (best >= thresh) {
                lh.push_back({static_cast<int32_t>(i), best, (sf >= sr) ? static_cast<int8_t>(1) : static_cast<int8_t>(-1)});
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
// 9. Two-Phase Atomic-Free Feature-Parallel Hollow U-Statistic SpMM (mode=0)
//    using CSR (Phase 1: cell-parallel) + CSC twin (Phase 2: feature-parallel)
//    Supports uint8 (data_is_u8=1) OR float32 (data_is_u8=0) counts with ZERO
//    omp atomic contention and ZERO 1.5 GB thread-local feature buffer!
// ---------------------------------------------------------------------------

// Exact O(nnz) same-cell local-band co-occurrence accumulator for paired-end fragment straddling & within-block null:
// Accumulates out_t1[pair_idx] += inv_d[i] * data[p] * data[q] for every pair (j=indices[p], k=indices[q])
// listed in pair_indptr[j]..pair_indptr[j+1] (sorted ascending in pair_k).
void intaglio_local_band_cov(
    const int64_t* indptr,       // [n_cells + 1]
    const int32_t* indices,      // [nnz] sorted ascending within each row
    const float* data,           // [nnz]
    const double* inv_d,         // [n_cells]
    int32_t n_cells,
    int32_t n_leaves,
    const int64_t* pair_indptr,  // [n_leaves + 1]
    const int32_t* pair_k,       // [n_pairs] sorted ascending per j
    int64_t n_pairs,
    double* out_t1               // [n_pairs] accumulated (caller zeroes before streaming chunks)
) {
    if (n_pairs <= 0 || n_cells <= 0 || n_leaves <= 0) return;
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = std::max(1, omp_get_max_threads());
#endif
    bool use_tl = (static_cast<size_t>(n_pairs) * sizeof(double) * static_cast<size_t>(n_threads) <= 256ULL * 1024ULL * 1024ULL);
    std::vector<std::vector<double>> tl_out;
    if (use_tl) {
        tl_out.assign(n_threads, std::vector<double>(static_cast<size_t>(n_pairs), 0.0));
    }
#ifdef _OPENMP
    #pragma omp parallel num_threads(n_threads)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        double* dst = use_tl ? tl_out[tid].data() : out_t1;
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int32_t i = 0; i < n_cells; ++i) {
            double w = inv_d[i];
            if (w <= 0.0) continue;
            int64_t r0 = indptr[i], r1 = indptr[i + 1];
            for (int64_t p = r0; p < r1; ++p) {
                int32_t j = indices[p];
                if (j < 0 || j >= n_leaves) continue;
                int64_t b0 = pair_indptr[j], b1 = pair_indptr[j + 1];
                if (b0 >= b1) continue;
                int32_t k_max = pair_k[b1 - 1];
                double wxp = w * static_cast<double>(data[p]);
                int64_t b = b0;
                for (int64_t q = p + 1; q < r1; ++q) {
                    int32_t k = indices[q];
                    if (k > k_max) break;
                    while (b < b1 && pair_k[b] < k) ++b;
                    if (b < b1 && pair_k[b] == k) {
                        double val = wxp * static_cast<double>(data[q]);
                        if (use_tl) {
                            dst[b] += val;
                        } else {
#ifdef _OPENMP
                            #pragma omp atomic
#endif
                            dst[b] += val;
                        }
                        ++b;
                    }
                    if (b >= b1) break;
                }
            }
        }
    }
    if (use_tl) {
        for (int t = 0; t < n_threads; ++t) {
            const double* src = tl_out[t].data();
            for (int64_t b = 0; b < n_pairs; ++b) out_t1[b] += src[b];
        }
    }
}

// Exact O(nnz) content-hashed sparse Block-Rademacher hollow Wishart matvec (q == 1 Lanczos vector):
//   For each cell i (with content hash cell_hash[i]) and genomic block b = blk_id[j]:
//     sg(i, b) = +-1 from 3-round SplitMix64(cell_hash[i], b, seed) (row-shuffle & chunk invariant!)
//     u_i      = sum_{p in row i} sg(i, blk[j_p]) * (c_scale[j_p] * data[p]) * Phi[j_p]
//     out[j]  += inv_d[i] * sg(i, blk[j]) * (c_scale[j] * data[p]) * u_i
//   Strictly O(nnz), exact symmetric positive-definite Wishart operator, zero extra CSR copy!
static inline double intaglio_br_sign_sm64(uint64_t cell_h, int32_t blk, uint64_t seed_mix) {
    uint64_t z = cell_h ^ (static_cast<uint64_t>(static_cast<uint32_t>(blk)) * 0xBF58476D1CE4E5B9ULL) ^ seed_mix;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return (z & 1ULL) ? -1.0 : 1.0;
}

void intaglio_sparse_br_spmm(
    const int64_t* indptr,       // [n_cells + 1]
    const int32_t* indices,      // [nnz]
    const float* data,           // [nnz]
    const uint64_t* cell_hash,   // [n_cells] content-derived cell hash
    const double* inv_d,         // [n_cells]
    const int32_t* blk_id,       // [n_leaves]
    const double* phi_c,         // [n_leaves] = c_scale[j] * wf[j] * V[j]
    const double* c_scale,       // [n_leaves] = sqrt(var_res_j / s_x2_j)
    int32_t n_cells,
    int32_t n_leaves,
    uint64_t seed,
    double* out_leaf             // [n_leaves] accumulated (caller multiplies by wf and subtracts E_blk @ V)
) {
    if (n_cells <= 0 || n_leaves <= 0) return;
    const uint64_t seed_mix = (seed * 0x9E3779B97F4A7C15ULL) ^ 0xBF58476D1CE4E5B9ULL;
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = std::max(1, omp_get_max_threads());
#endif
    bool use_tl = (static_cast<size_t>(n_leaves) * sizeof(double) * static_cast<size_t>(n_threads) <= 256ULL * 1024ULL * 1024ULL);
    std::vector<std::vector<double>> tl_out;
    if (use_tl) {
        tl_out.assign(n_threads, std::vector<double>(static_cast<size_t>(n_leaves), 0.0));
    }
#ifdef _OPENMP
    #pragma omp parallel num_threads(n_threads)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        double* dst = use_tl ? tl_out[tid].data() : out_leaf;
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int32_t i = 0; i < n_cells; ++i) {
            double w = inv_d[i];
            if (w <= 0.0) continue;
            uint64_t ch = cell_hash[i];
            int64_t r0 = indptr[i], r1 = indptr[i + 1];
            double u = 0.0;
            for (int64_t p = r0; p < r1; ++p) {
                int32_t j = indices[p];
                double sg = intaglio_br_sign_sm64(ch, blk_id[j], seed_mix);
                u += sg * static_cast<double>(data[p]) * phi_c[j];
            }
            double uw = w * u;
            if (uw == 0.0) continue;
            for (int64_t p = r0; p < r1; ++p) {
                int32_t j = indices[p];
                double sg = intaglio_br_sign_sm64(ch, blk_id[j], seed_mix);
                double val = uw * sg * static_cast<double>(data[p]) * c_scale[j];
                if (use_tl) {
                    dst[j] += val;
                } else {
#ifdef _OPENMP
                    #pragma omp atomic
#endif
                    dst[j] += val;
                }
            }
        }
    }
    if (use_tl) {
        for (int t = 0; t < n_threads; ++t) {
            const double* src = tl_out[t].data();
            for (int32_t j = 0; j < n_leaves; ++j) out_leaf[j] += src[j];
        }
    }
}

void intaglio_hollow_spmm_csr_csc(
    const int64_t* csr_indptr,
    const int32_t* csr_indices,
    const void* csr_data,
    const int64_t* csc_indptr,
    const int32_t* csc_indices,
    const void* csc_data,
    int32_t data_is_u8,
    int32_t n_cells,
    int32_t n_leaves,
    int32_t q,
    const float* Phi_leaf,     // [n_leaves, q]
    const float* mu0_V,        // [n_cells, q]
    const float* omega,        // [n_cells]
    float* W_leaf_out,         // [n_leaves, q]
    float* W_mu0_out           // [n_cells, q]
) {
    const uint8_t* r_u8 = static_cast<const uint8_t*>(csr_data);
    const float* r_f32 = static_cast<const float*>(csr_data);
    const uint8_t* c_u8 = static_cast<const uint8_t*>(csc_data);
    const float* c_f32 = static_cast<const float*>(csc_data);

    std::vector<float> cell_inv_d(n_cells, 0.0f);
    std::vector<float> cell_comb(static_cast<size_t>(n_cells) * q, 0.0f);

    // Phase 1: Cell-parallel (zero write contention, zero per-row heap allocations!)
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        std::vector<double> A(q, 0.0);
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int32_t i = 0; i < n_cells; ++i) {
            float wi = omega[i];
            int64_t r0 = csr_indptr[i], r1 = csr_indptr[i + 1];
            float* wm_dst = W_mu0_out + static_cast<size_t>(i) * q;
            float* cb_dst = cell_comb.data() + static_cast<size_t>(i) * q;
            if (wi <= 0.0f || r1 <= r0) {
                std::memset(wm_dst, 0, sizeof(float) * q);
                std::memset(cb_dst, 0, sizeof(float) * q);
                continue;
            }
            double ni = 0.0;
            if (data_is_u8) {
                for (int64_t p = r0; p < r1; ++p) ni += static_cast<double>(r_u8[p]);
            } else {
                for (int64_t p = r0; p < r1; ++p) ni += static_cast<double>(r_f32[p]);
            }
            if (ni < 2.0) {
                std::memset(wm_dst, 0, sizeof(float) * q);
                std::memset(cb_dst, 0, sizeof(float) * q);
                continue;
            }
            const float* m0 = mu0_V + static_cast<size_t>(i) * q;
            std::fill(A.begin(), A.end(), 0.0);
            for (int64_t p = r0; p < r1; ++p) {
                int32_t j = csr_indices[p];
                double xij = data_is_u8 ? static_cast<double>(r_u8[p]) : static_cast<double>(r_f32[p]);
                const float* pj = Phi_leaf + static_cast<size_t>(j) * q;
                for (int32_t c = 0; c < q; ++c) A[c] += xij * static_cast<double>(pj[c]);
            }
            double inv_d = static_cast<double>(wi) / (ni * (ni - 1.0));
            cell_inv_d[i] = static_cast<float>(inv_d);
            for (int32_t c = 0; c < q; ++c) {
                double ac = A[c] / ni - static_cast<double>(m0[c]);
                wm_dst[c] = static_cast<float>(static_cast<double>(wi) * ac);
                cb_dst[c] = static_cast<float>(inv_d * (ni * ac + static_cast<double>(m0[c])));
            }
        }
    }

    // Phase 2: Feature-parallel over CSC twin (ZERO atomics, ZERO per-feature heap allocations!)
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        std::vector<double> acc(q, 0.0);
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int32_t j = 0; j < n_leaves; ++j) {
            int64_t p0 = csc_indptr[j], p1 = csc_indptr[j + 1];
            float* dst = W_leaf_out + static_cast<size_t>(j) * q;
            if (p1 <= p0) {
                std::memset(dst, 0, sizeof(float) * q);
                continue;
            }
            std::fill(acc.begin(), acc.end(), 0.0);
            double col_w = 0.0;
            for (int64_t p = p0; p < p1; ++p) {
                int32_t i = csc_indices[p];
                float id_i = cell_inv_d[i];
                if (id_i <= 0.0f) continue;
                double xij = data_is_u8 ? static_cast<double>(c_u8[p]) : static_cast<double>(c_f32[p]);
                col_w += xij * static_cast<double>(id_i);
                const float* cbi = cell_comb.data() + static_cast<size_t>(i) * q;
                for (int32_t c = 0; c < q; ++c) acc[c] += xij * static_cast<double>(cbi[c]);
            }
            const float* pj = Phi_leaf + static_cast<size_t>(j) * q;
            for (int32_t c = 0; c < q; ++c) {
                dst[c] = static_cast<float>(acc[c] - col_w * static_cast<double>(pj[c]));
            }
        }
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
    std::unique_ptr<uint8_t[]> bytes;
    ~In() { if (fd >= 0) ::close(fd); }
    void read_all(const char* path) {
        fd = ::open(path, O_RDONLY);
        struct stat st{};
        if (fd < 0 || ::fstat(fd, &st) != 0 || st.st_size <= 0)
            throw std::runtime_error("cannot read compressed file");
        n = static_cast<size_t>(st.st_size);
        bytes.reset(new uint8_t[n]);
        int bad = 0;
        constexpr size_t chunk = 1u << 20;
        #pragma omp parallel for schedule(dynamic) reduction(|:bad)
        for (size_t i = 0; i < n; i += chunk) {
            size_t len = std::min(n - i, chunk), got = 0;
            while (got < len) {
                ssize_t b = ::pread(fd, bytes.get() + i + got, len - got, static_cast<off_t>(i + got));
                if (b < 0 && errno == EINTR) continue;
                if (b <= 0) { bad = 1; break; }
                got += static_cast<size_t>(b);
            }
        }
        if (bad) throw std::runtime_error("incomplete read");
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
    for (size_t i = 0; i < f.n;) {
        const uint8_t* b = f.bytes.get() + i;
        if (f.n - i < 26 || u16(b) != 0x8b1f || b[2] != 8 || !(b[3] & 4))
            throw std::runtime_error("input is not BGZF");
        size_t h = 12 + u16(b + 10), len = 0;
        if (h + 8 > f.n - i) throw std::runtime_error("truncated BGZF header");
        for (size_t t = 12; t < h;) {
            if (t + 4 > h || t + 4 + u16(b + t + 2) > h)
                throw std::runtime_error("invalid BGZF extra field");
            if (b[t] == 'B' && b[t + 1] == 'C' && u16(b + t + 2) == 2)
                len = 1 + u16(b + t + 4);
            t += 4 + u16(b + t + 2);
        }
        if (len < h + 8 || len > f.n - i) throw std::runtime_error("invalid BGZF block length");
        size_t uncomp = u32(b + len - 4);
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
    file.read_all(path);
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
            std::unique_ptr<char[]> buf(new char[bytes + 1]);
            size_t used = 0;
            for (size_t j = cuts[q]; j < cuts[q + 1]; ++j) {
                auto b = bl[j];
                if (inflateReset2(&zs, 16 + MAX_WBITS) != Z_OK)
                    throw std::runtime_error("zlib inflateReset2 failed");
                zs.next_in = const_cast<Bytef*>(file.bytes.get() + b.off);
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

} // extern "C"
