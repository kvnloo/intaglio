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
        Seg seg{dp, df, i, j};
        while (!stk.empty() && (stk.back().df / stk.back().dp) <= (seg.df / seg.dp)) {
            seg.dp += stk.back().dp;
            seg.df += stk.back().df;
            seg.start_r = stk.back().start_r;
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
        Seg seg{dp, df, n_cand, n_cand};
        while (!stk.empty() && (stk.back().df / stk.back().dp) <= (seg.df / seg.dp)) {
            seg.dp += stk.back().dp;
            seg.df += stk.back().df;
            seg.start_r = stk.back().start_r;
            stk.pop_back();
        }
        stk.push_back(seg);
    }

    // 2. Local per-segment Poisson scan bound + Efron cumulative q_p[sr] floor (ZERO dataset-wide switch!)
    //    Compute exact Efron cumulative q_p at segment start ranks in one O(n_cand) backward sweep (O(1) extra memory!).
    std::vector<int64_t> b_sr, b_er;
    std::vector<double> b_lf, b_wt;
    b_sr.reserve(stk.size()); b_er.reserve(stk.size()); b_lf.reserve(stk.size()); b_wt.reserve(stk.size());
    for (const auto& s : stk) {
        const int64_t er_c = (s.end_r < n_cand) ? s.end_r : n_cand;
        const int64_t k_cnt = (er_c > s.start_r) ? (er_c - s.start_r) : 0;
        if (k_cnt <= 0) continue;
        const double k_blk = static_cast<double>(k_cnt);
        const double e_blk = M * s.dp;
        const double rr = (e_blk < k_blk) ? (e_blk / k_blk) : 1.0;
        const double pf_b = (e_blk > 0.0) ? std::min(1.0, M * intaglio_gammainc_p(k_blk, e_blk)) : 0.0;
        b_sr.push_back(s.start_r);
        b_er.push_back(er_c);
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


// =============================================================================
// Exact Censored-Poisson Paired-Donor GC Kernels (v0.8.0+ fast path)
// =============================================================================

namespace {

constexpr int K_POLY = 11;
constexpr double POLY_MU_MAX = 0.1;

inline double read_csc_val(const void* data, int64_t idx, int32_t is_f32) noexcept {
    return is_f32 ? static_cast<double>(static_cast<const float*>(data)[idx])
                  : static_cast<const double*>(data)[idx];
}

inline double stable_expit(double x) noexcept {
    if (x >= 0.0) {
        const double z = std::exp(-x);
        return 1.0 / (1.0 + z);
    }
    const double z = std::exp(x);
    return z / (1.0 + z);
}

inline double stable_log1pexp(double x) noexcept {
    if (x > 0.0) return x + std::log1p(std::exp(-x));
    return std::log1p(std::exp(x));
}

inline uint64_t double_bits(double x) noexcept {
    if (x == 0.0) x = 0.0; // canonicalize -0.0
    uint64_t b = 0;
    std::memcpy(&b, &x, sizeof(b));
    return b;
}

struct CapPolyCoeffs {
    int32_t cap_C = 1;
    int k_max = K_POLY;
    double coef[K_POLY + 1]{};
    double lgamma_c1 = 0.0;
    double lgamma_c = 0.0;
    double mu_tiny = 0.0;

    void init(int32_t c_in) noexcept {
        cap_C = c_in < 1 ? 1 : c_in;
        for (int k = 0; k <= K_POLY; ++k) coef[k] = 0.0;
        coef[1] = 1.0;
        if (cap_C >= K_POLY) {
            k_max = 1;
        } else {
            k_max = K_POLY;
            // Exact Taylor series of g_C(mu) = mu + sum_{k=C+1}^inf (-1)^(k-C) * C(k-2, C-1) / k! * mu^k
            // Truncation error at mu <= 0.1 is <= 2^10 / 12! * 0.1^12 < 2.2e-18 (below float64 ULP).
            double fact = 1.0;
            for (int k = 2; k <= K_POLY; ++k) {
                fact *= static_cast<double>(k);
                if (k <= cap_C) continue;
                double binom = 1.0;
                const int n_b = k - 2;
                const int r_b = cap_C - 1;
                const int r_eff = r_b < (n_b - r_b) ? r_b : (n_b - r_b);
                for (int j = 1; j <= r_eff; ++j) {
                    binom = binom * static_cast<double>(n_b - r_eff + j) / static_cast<double>(j);
                }
                const double sgn = ((k - cap_C) & 1) ? -1.0 : 1.0;
                coef[k] = sgn * binom / fact;
            }
        }
        const double cd = static_cast<double>(cap_C);
        lgamma_c1 = std::lgamma(cd + 1.0);
        lgamma_c = std::lgamma(cd);
        // For C >= 3, mu^C / C! < exp(-40) ~= 4.2e-18 => g_C(mu) = mu, dg_C(mu) = 1 to float64 precision.
        mu_tiny = (cap_C >= 3) ? std::exp((-40.0 + lgamma_c1) / cd) : 0.0;
    }
};

inline void censored_poisson_g_dg(
    double mu,
    const CapPolyCoeffs& cp,
    double& g,
    double& dg
) noexcept {
    if (mu <= 0.0) {
        g = 0.0;
        dg = 1.0;
        return;
    }
    if (mu <= POLY_MU_MAX) {
        if (cp.k_max == 1) {
            g = mu;
            dg = 1.0;
            return;
        }
        double gv = 0.0;
        double dgv = 0.0;
        for (int k = cp.k_max; k >= 1; --k) {
            const double ck = cp.coef[k];
            gv = gv * mu + ck;
            dgv = dgv * mu + static_cast<double>(k) * ck;
        }
        g = gv * mu;
        dg = dgv;
        return;
    }
    const int32_t cap_C = cp.cap_C;
    if (cap_C <= 1) {
        dg = std::exp(-mu);
        g = 1.0 - dg;
        return;
    }
    if (cap_C == 2) {
        const double e = std::exp(-mu);
        dg = std::clamp(e * (1.0 + mu), 0.0, 1.0);
        g = std::clamp(2.0 - e * (2.0 + mu), 0.0, 2.0);
        return;
    }
    if (mu <= cp.mu_tiny) {
        g = mu;
        dg = 1.0;
        return;
    }
    const double cd = static_cast<double>(cap_C);
    if (mu < cd) {
        const double log_tc = cd * std::log(mu) - mu - cp.lgamma_c1;
        if (log_tc < -745.0) {
            g = mu;
            dg = 1.0;
            return;
        }
        double t = std::exp(log_tc);
        double p_ge_c = t;
        double exc = 0.0;
        for (int64_t k = static_cast<int64_t>(cap_C) + 1; ; ++k) {
            t *= mu / static_cast<double>(k);
            p_ge_c += t;
            const double d_exc = static_cast<double>(k - cap_C) * t;
            exc += d_exc;
            if (t <= 1e-16 * p_ge_c && d_exc <= 1e-16 * (exc + mu)) break;
        }
        dg = std::clamp(1.0 - p_ge_c, 0.0, 1.0);
        g = std::clamp(mu - exc, 0.0, cd);
        return;
    }
    const double log_tcm1 = static_cast<double>(cap_C - 1) * std::log(mu) - mu - cp.lgamma_c;
    if (log_tcm1 < -745.0) {
        g = cd;
        dg = 0.0;
        return;
    }
    double t = std::exp(log_tcm1);
    double q_cm1 = t;
    double def = t;
    for (int32_t k = cap_C - 2; k >= 0; --k) {
        t *= static_cast<double>(k + 1) / mu;
        q_cm1 += t;
        const double d_def = static_cast<double>(cap_C - k) * t;
        def += d_def;
        if (d_def <= 1e-16 * def && t <= 1e-16 * q_cm1) break;
    }
    dg = std::clamp(q_cm1, 0.0, 1.0);
    g = std::clamp(cd - def, 0.0, cd);
}

struct MomentCtx {
    CapPolyCoeffs cp;
    double c_max = 0.0;
    double inv_c_max = 0.0;
    double MA[K_POLY + 1]{};
    double MB[K_POLY + 1]{};
    std::vector<double> MdA; // n_donors * (K_POLY + 1)
    std::vector<double> MdB; // n_donors * (K_POLY + 1)

    void init(
        const double* c_bin, int32_t n_b, int32_t cap_C,
        const double* wA_tot, const double* wB_tot,
        const double* wdA, const double* wdB, int32_t n_donors
    ) {
        cp.init(cap_C);
        c_max = 0.0;
        for (int32_t b = 0; b < n_b; ++b) {
            if (c_bin[b] > c_max) c_max = c_bin[b];
        }
        inv_c_max = (c_max > 0.0) ? (1.0 / c_max) : 0.0;
        const int km = cp.k_max;
        std::vector<double> cn_pow(static_cast<size_t>(n_b) * static_cast<size_t>(km + 1), 0.0);
        for (int32_t b = 0; b < n_b; ++b) {
            const double cn = c_bin[b] * inv_c_max;
            double p = cn;
            for (int k = 1; k <= km; ++k) {
                cn_pow[static_cast<size_t>(b) * static_cast<size_t>(km + 1) + static_cast<size_t>(k)] = p;
                p *= cn;
            }
        }
        for (int k = 0; k <= K_POLY; ++k) { MA[k] = 0.0; MB[k] = 0.0; }
        for (int k = 1; k <= km; ++k) {
            const double ck = cp.coef[k];
            if (ck == 0.0) continue;
            double sA = 0.0, sB = 0.0;
            for (int32_t b = 0; b < n_b; ++b) {
                const double cpw = cn_pow[static_cast<size_t>(b) * static_cast<size_t>(km + 1) + static_cast<size_t>(k)];
                sA += wA_tot[b] * cpw;
                sB += wB_tot[b] * cpw;
            }
            MA[k] = ck * sA;
            MB[k] = ck * sB;
        }
        MdA.assign(static_cast<size_t>(n_donors) * static_cast<size_t>(K_POLY + 1), 0.0);
        MdB.assign(static_cast<size_t>(n_donors) * static_cast<size_t>(K_POLY + 1), 0.0);
        for (int32_t d = 0; d < n_donors; ++d) {
            const double* rA = wdA + static_cast<size_t>(d) * static_cast<size_t>(n_b);
            const double* rB = wdB + static_cast<size_t>(d) * static_cast<size_t>(n_b);
            double* mA = MdA.data() + static_cast<size_t>(d) * static_cast<size_t>(K_POLY + 1);
            double* mB = MdB.data() + static_cast<size_t>(d) * static_cast<size_t>(K_POLY + 1);
            for (int k = 1; k <= km; ++k) {
                const double ck = cp.coef[k];
                if (ck == 0.0) continue;
                double sA = 0.0, sB = 0.0;
                for (int32_t b = 0; b < n_b; ++b) {
                    const double cpw = cn_pow[static_cast<size_t>(b) * static_cast<size_t>(km + 1) + static_cast<size_t>(k)];
                    sA += rA[b] * cpw;
                    sB += rB[b] * cpw;
                }
                mA[k] = ck * sA;
                mB[k] = ck * sB;
            }
        }
    }
};

// Solve leaf censored-GC equation for non-zero beta.
// Returns true if converged solution lies in the exact moment-polynomial regime (max(tA, tB) <= POLY_MU_MAX),
// filling (tA_out, tB_out, SA_tot_out, SB_tot_out); otherwise returns false and fills (gA, gB, muA, dgA, muB, dgB).
inline bool solve_leaf_censored_gc_fast(
    double l_base,
    double target,
    const double* c_bin,
    int32_t n_b,
    const double* wA_tot,
    const double* wB_tot,
    double hA,
    double hB,
    const MomentCtx& mctx,
    int32_t need_jac,
    double& l_t_out,
    double& tA_out,
    double& tB_out,
    double& SA_tot_out,
    double& SB_tot_out,
    double* gA,
    double* gB,
    double* muA,
    double* dgA,
    double* muB,
    double* dgB
) noexcept {
    const double sA1 = mctx.MA[1];
    const double sB1 = mctx.MB[1];
    const double denom1 = std::max(sA1 * hA + sB1 * hB, 1e-300);
    const double mix_h = (sA1 + sB1 > 0.0) ? std::max(denom1 / (sA1 + sB1), 1e-12) : 1.0;
    double l_t = std::max(l_base / mix_h, 1e-12);
    const double h_max = hA > hB ? hA : hB;
    const double c_max = mctx.c_max;
    const int km = mctx.cp.k_max;

    // Fast path: exact moment polynomial when max(lA, lB) * c_max <= POLY_MU_MAX (95%+ of leaves).
    if (c_max > 0.0 && l_t * h_max * c_max <= POLY_MU_MAX) {
        if (km == 1) {
            // Exact linear regime (cap_C >= 11 and mu <= 0.1): g_C(mu) = mu to float64 precision.
            const double t_lin = std::max(target / denom1, 1e-12 * c_max);
            if (t_lin * h_max <= POLY_MU_MAX) {
                l_t_out = t_lin * mctx.inv_c_max;
                tA_out = t_lin * hA;
                tB_out = t_lin * hB;
                SA_tot_out = sA1 * tA_out;
                SB_tot_out = sB1 * tB_out;
                return true;
            }
        } else {
            double t = l_t * c_max;
            bool stayed_poly = true;
            double sA_tot = 0.0, sB_tot = 0.0;
            for (int it = 0; it < 8; ++it) {
                const double tA = t * hA;
                const double tB = t * hB;
                if (tA > POLY_MU_MAX || tB > POLY_MU_MAX) {
                    stayed_poly = false;
                    l_t = t * mctx.inv_c_max;
                    break;
                }
                double fA = 0.0, fB = 0.0, dA = 0.0, dB = 0.0;
                for (int k = km; k >= 1; --k) {
                    const double mAk = mctx.MA[k];
                    const double mBk = mctx.MB[k];
                    fA = fA * tA + mAk;
                    fB = fB * tB + mBk;
                    dA = dA * tA + static_cast<double>(k) * mAk;
                    dB = dB * tB + static_cast<double>(k) * mBk;
                }
                const double fv = fA * tA + fB * tB - target;
                const double dfv = std::max(dA * hA + dB * hB, 1e-30);
                sA_tot = dA * tA;
                sB_tot = dB * tB;
                const double t_new = std::max(t - fv / dfv, 1e-12 * c_max);
                const double rel = std::abs(t_new - t) / std::max(t, 1e-12 * c_max);
                t = t_new;
                if (rel <= 1e-10) {
                    if (t * h_max <= POLY_MU_MAX) {
                        if (need_jac && rel > 1e-12) {
                            const double tAf = t * hA;
                            const double tBf = t * hB;
                            double dAf = 0.0, dBf = 0.0;
                            for (int k = km; k >= 1; --k) {
                                dAf = dAf * tAf + static_cast<double>(k) * mctx.MA[k];
                                dBf = dBf * tBf + static_cast<double>(k) * mctx.MB[k];
                            }
                            sA_tot = dAf * tAf;
                            sB_tot = dBf * tBf;
                        }
                        l_t_out = t * mctx.inv_c_max;
                        tA_out = t * hA;
                        tB_out = t * hB;
                        SA_tot_out = sA_tot;
                        SB_tot_out = sB_tot;
                        return true;
                    }
                    stayed_poly = false;
                    l_t = t * mctx.inv_c_max;
                    break;
                }
            }
            if (stayed_poly && t * h_max <= POLY_MU_MAX) {
                l_t_out = t * mctx.inv_c_max;
                tA_out = t * hA;
                tB_out = t * hB;
                SA_tot_out = sA_tot;
                SB_tot_out = sB_tot;
                return true;
            }
        }
    }

    // Exact per-bin censored-Poisson Newton fallback (for saturated / high-mu leaves).
    auto eval_ab = [&](double lv, double& f_out, double& df_out) {
        double fv = -target;
        double dfA = 0.0, dfB = 0.0;
        const double lA = lv * hA;
        const double lB = lv * hB;
        for (int32_t b = 0; b < n_b; ++b) {
            const double cb = c_bin[b];
            const double mA = lA * cb;
            const double mB = lB * cb;
            double gAv, dgAv, gBv, dgBv;
            censored_poisson_g_dg(mA, mctx.cp, gAv, dgAv);
            censored_poisson_g_dg(mB, mctx.cp, gBv, dgBv);
            gA[b] = gAv;
            gB[b] = gBv;
            if (need_jac) {
                muA[b] = mA;
                dgA[b] = dgAv;
                muB[b] = mB;
                dgB[b] = dgBv;
            }
            fv += wA_tot[b] * gAv + wB_tot[b] * gBv;
            dfA += wA_tot[b] * (dgAv * cb);
            dfB += wB_tot[b] * (dgBv * cb);
        }
        f_out = fv;
        df_out = std::max(dfA * hA + dfB * hB, 1e-30);
    };

    double f = 0.0, df = 1.0;
    eval_ab(l_t, f, df);
    double l_new = std::max(l_t - f / df, 1e-12);
    const double rel0 = std::abs(l_new - l_t) / std::max(l_t, 1e-12);
    l_t = l_new;
    if (rel0 > 1e-7) {
        double ra = rel0;
        for (int it = 0; it < 6; ++it) {
            eval_ab(l_t, f, df);
            const double l_na = std::max(l_t - f / df, 1e-12);
            ra = std::abs(l_na - l_t) / std::max(l_t, 1e-12);
            l_t = l_na;
            if (ra <= 1e-9) break;
        }
        if (ra > 1e-9 || rel0 > 1e-5) {
            eval_ab(l_t, f, df);
        }
    }
    l_t_out = l_t;
    return false;
}

inline int32_t gather_col_ab(
    int32_t col,
    int32_t n_donors,
    const int64_t* a_indptr, const int32_t* a_indices, const void* a_data, int32_t a_is_f32,
    const int64_t* b_indptr, const int32_t* b_indices, const void* b_data, int32_t b_is_f32,
    uint8_t* seen, int32_t* touched, double* k_buf, double* m_buf
) noexcept {
    int32_t n_touch = 0;
    const int64_t a0 = a_indptr[col], a1 = a_indptr[col + 1];
    for (int64_t p = a0; p < a1; ++p) {
        const int32_t d = a_indices[p];
        if (d < 0 || d >= n_donors) continue;
        const double v = read_csc_val(a_data, p, a_is_f32);
        if (v == 0.0) continue;
        if (!seen[d]) {
            seen[d] = 1;
            touched[n_touch++] = d;
        }
        k_buf[d] += v;
        m_buf[d] += v;
    }
    const int64_t b0 = b_indptr[col], b1 = b_indptr[col + 1];
    for (int64_t p = b0; p < b1; ++p) {
        const int32_t d = b_indices[p];
        if (d < 0 || d >= n_donors) continue;
        const double v = read_csc_val(b_data, p, b_is_f32);
        if (v == 0.0) continue;
        if (!seen[d]) {
            seen[d] = 1;
            touched[n_touch++] = d;
        }
        m_buf[d] += v;
    }
    for (int32_t i = 1; i < n_touch; ++i) {
        const int32_t key = touched[i];
        int32_t j = i - 1;
        while (j >= 0 && touched[j] > key) {
            touched[j + 1] = touched[j];
            --j;
        }
        touched[j + 1] = key;
    }
    return n_touch;
}

inline double solve_1d_armijo_offset_cpp(
    const double* l0_v,
    const double* m_v,
    size_t n_ent,
    double tot_m,
    double tot_k,
    double eps_reg
) noexcept {
    if (tot_m <= 0.0 || n_ent == 0) return 0.0;
    auto eval_nll = [&](double dl) -> double {
        double s = 0.0;
        for (size_t i = 0; i < n_ent; ++i) {
            s += m_v[i] * stable_log1pexp(l0_v[i] + dl);
        }
        return s - tot_k * dl + 0.5 * eps_reg * dl * dl;
    };
    double dl = 0.0;
    double cur = eval_nll(dl);
    for (int it = 0; it < 50; ++it) {
        double mp = 0.0, h = eps_reg;
        for (size_t i = 0; i < n_ent; ++i) {
            const double p = stable_expit(l0_v[i] + dl);
            const double mi = m_v[i];
            mp += mi * p;
            h += mi * p * (1.0 - p);
        }
        const double g = tot_k - mp - eps_reg * dl;
        if (std::abs(g) <= 1e-7 * (1.0 + tot_m)) break;
        const double step = g / h;
        const double dir_d = -g * step;
        if (dir_d >= 0.0) break;
        double a_ls = 1.0;
        bool acc = false;
        for (int ls = 0; ls < 30; ++ls) {
            const double cand = dl + a_ls * step;
            const double c_nll = eval_nll(cand);
            if (c_nll <= cur + 1e-4 * a_ls * dir_d) {
                dl = cand;
                cur = c_nll;
                acc = true;
                break;
            }
            a_ls *= 0.5;
        }
        if (!acc || std::abs(a_ls * step) <= 1e-8 * (1.0 + std::abs(dl))) break;
    }
    return dl;
}

// Build deterministic sorted unique table for double values (exact bit identity).
inline void build_unique_doubles(
    const double* vals,
    int32_t n,
    std::vector<double>& uniq_vals,
    std::vector<int32_t>& u_of_i,
    std::vector<int32_t>* u_mult = nullptr
) {
    u_of_i.resize(static_cast<size_t>(n));
    std::unordered_map<uint64_t, int32_t> seen;
    seen.reserve(std::min<size_t>(static_cast<size_t>(n), 4096));
    std::vector<double> raw_u;
    raw_u.reserve(std::min<size_t>(static_cast<size_t>(n), 4096));
    for (int32_t i = 0; i < n; ++i) {
        const uint64_t b = double_bits(vals[i]);
        auto it = seen.find(b);
        if (it == seen.end()) {
            const int32_t id = static_cast<int32_t>(raw_u.size());
            seen.emplace(b, id);
            raw_u.push_back(vals[i]);
            u_of_i[static_cast<size_t>(i)] = id;
        } else {
            u_of_i[static_cast<size_t>(i)] = it->second;
        }
    }
    const int32_t n_u = static_cast<int32_t>(raw_u.size());
    std::vector<int32_t> order(static_cast<size_t>(n_u));
    for (int32_t u = 0; u < n_u; ++u) order[static_cast<size_t>(u)] = u;
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        return raw_u[static_cast<size_t>(a)] < raw_u[static_cast<size_t>(b)];
    });
    std::vector<int32_t> remap(static_cast<size_t>(n_u));
    uniq_vals.resize(static_cast<size_t>(n_u));
    for (int32_t u = 0; u < n_u; ++u) {
        const int32_t orig = order[static_cast<size_t>(u)];
        uniq_vals[static_cast<size_t>(u)] = raw_u[static_cast<size_t>(orig)];
        remap[static_cast<size_t>(orig)] = u;
    }
    if (u_mult) u_mult->assign(static_cast<size_t>(n_u), 0);
    for (int32_t i = 0; i < n; ++i) {
        const int32_t nu = remap[static_cast<size_t>(u_of_i[static_cast<size_t>(i)])];
        u_of_i[static_cast<size_t>(i)] = nu;
        if (u_mult) (*u_mult)[static_cast<size_t>(nu)] += 1;
    }
}

} // namespace

extern "C" {

void intaglio_precompute_capped_poisson_null(
    const double* target,
    int32_t n_nz,
    const double* w_bin,
    const double* target_bin_sum,
    int32_t n_b,
    int32_t cap_C,
    double* l_cur,
    double* c_cur,
    double* out_g_mat
) {
    if (n_nz <= 0 || n_b <= 0) return;
    CapPolyCoeffs cp;
    cp.init(cap_C);

    // Deduplicate identical (target[i], l_cur[i]) pairs: in scATAC-seq, 65k-2.3M leaves share
    // only ~100-2000 unique target counts, reducing Newton work by 200x-1000x with exact parity.
    std::vector<double> u_tgt;
    std::vector<int32_t> u_of_i;
    std::vector<int32_t> u_mult;
    build_unique_doubles(target, n_nz, u_tgt, u_of_i, &u_mult);
    const int32_t n_u = static_cast<int32_t>(u_tgt.size());

    // Verify l_cur is also constant per unique target (always true for standard init); if not, solve directly.
    std::vector<double> u_lcur(static_cast<size_t>(n_u), -1.0);
    bool can_dedup = (n_u < n_nz);
    if (can_dedup) {
        for (int32_t i = 0; i < n_nz; ++i) {
            const int32_t u = u_of_i[static_cast<size_t>(i)];
            if (u_lcur[static_cast<size_t>(u)] < 0.0) {
                u_lcur[static_cast<size_t>(u)] = l_cur[i];
            } else if (u_lcur[static_cast<size_t>(u)] != l_cur[i]) {
                can_dedup = false;
                break;
            }
        }
    }

    const int32_t n_work = can_dedup ? n_u : n_nz;
    const double* tgt_w = can_dedup ? u_tgt.data() : target;
    double* l_w = can_dedup ? u_lcur.data() : l_cur;
    const int32_t* mult_w = can_dedup ? u_mult.data() : nullptr;

    constexpr int32_t CHUNK = 4096;
    const int32_t n_chunks = (n_work + CHUNK - 1) / CHUNK;
    std::vector<double> l_prev(static_cast<size_t>(n_work));
    std::vector<double> c_prev(static_cast<size_t>(n_b));
    std::vector<double> chunk_fb(static_cast<size_t>(n_chunks) * static_cast<size_t>(n_b));
    std::vector<double> chunk_dfb(static_cast<size_t>(n_chunks) * static_cast<size_t>(n_b));

    for (int outer = 0; outer < 50; ++outer) {
        std::memcpy(l_prev.data(), l_w, static_cast<size_t>(n_work) * sizeof(double));
        std::memcpy(c_prev.data(), c_cur, static_cast<size_t>(n_b) * sizeof(double));

#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(n_work >= CHUNK)
#endif
        for (int32_t i = 0; i < n_work; ++i) {
            double lv = l_w[i];
            const double tgt = tgt_w[i];
            for (int it = 0; it < 8; ++it) {
                double fv = -tgt;
                double dfv = 0.0;
                for (int32_t b = 0; b < n_b; ++b) {
                    double gv, dgv;
                    censored_poisson_g_dg(lv * c_cur[b], cp, gv, dgv);
                    const double wb = w_bin[b];
                    fv += wb * gv;
                    dfv += wb * dgv * c_cur[b];
                }
                const double denom = dfv > 1e-15 ? dfv : 1e-15;
                const double step_l = fv / denom;
                const double l_new = std::max(lv - step_l, 1e-12);
                const double rel = std::abs(step_l) / std::max(l_new, 1e-12);
                lv = l_new;
                if (rel < 1e-10) break;
            }
            l_w[i] = lv;
        }

        for (int it = 0; it < 4; ++it) {
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(n_chunks > 1)
#endif
            for (int32_t ch = 0; ch < n_chunks; ++ch) {
                const int32_t i0 = ch * CHUNK;
                const int32_t i1 = std::min(n_work, i0 + CHUNK);
                double* fb_loc = chunk_fb.data() + static_cast<size_t>(ch) * static_cast<size_t>(n_b);
                double* dfb_loc = chunk_dfb.data() + static_cast<size_t>(ch) * static_cast<size_t>(n_b);
                for (int32_t b = 0; b < n_b; ++b) {
                    fb_loc[b] = 0.0;
                    dfb_loc[b] = 0.0;
                }
                for (int32_t i = i0; i < i1; ++i) {
                    const double lv = l_w[i];
                    const double mw = mult_w ? static_cast<double>(mult_w[i]) : 1.0;
                    for (int32_t b = 0; b < n_b; ++b) {
                        double gv, dgv;
                        censored_poisson_g_dg(lv * c_cur[b], cp, gv, dgv);
                        fb_loc[b] += mw * gv;
                        dfb_loc[b] += mw * dgv * lv;
                    }
                }
            }

            double max_rel_c = 0.0;
            for (int32_t b = 0; b < n_b; ++b) {
                double sum_g = 0.0, sum_dg_l = 0.0;
                for (int32_t ch = 0; ch < n_chunks; ++ch) {
                    sum_g += chunk_fb[static_cast<size_t>(ch) * static_cast<size_t>(n_b) + static_cast<size_t>(b)];
                    sum_dg_l += chunk_dfb[static_cast<size_t>(ch) * static_cast<size_t>(n_b) + static_cast<size_t>(b)];
                }
                const double fb = sum_g - target_bin_sum[b];
                const double dfb = std::max(sum_dg_l, 1e-15);
                const double step_c = fb / dfb;
                const double c_new = std::max(c_cur[b] - step_c, 1e-9);
                const double rel = std::abs(step_c) / std::max(c_new, 1e-9);
                if (rel > max_rel_c) max_rel_c = rel;
                c_cur[b] = c_new;
            }
            if (max_rel_c < 1e-10) break;
        }

        double rel_l = 0.0;
        for (int32_t i = 0; i < n_work; ++i) {
            const double r = std::abs(l_w[i] - l_prev[static_cast<size_t>(i)]) / std::max(l_w[i], 1e-12);
            if (r > rel_l) rel_l = r;
        }
        double rel_c = 0.0;
        for (int32_t b = 0; b < n_b; ++b) {
            const double r = std::abs(c_cur[b] - c_prev[static_cast<size_t>(b)]) / std::max(c_cur[b], 1e-9);
            if (r > rel_c) rel_c = r;
        }
        if (std::max(rel_l, rel_c) < 1e-10) break;
    }

    if (can_dedup) {
        for (int32_t i = 0; i < n_nz; ++i) {
            l_cur[i] = u_lcur[static_cast<size_t>(u_of_i[static_cast<size_t>(i)])];
        }
        if (out_g_mat != nullptr) {
            std::vector<double> g_u(static_cast<size_t>(n_u) * static_cast<size_t>(n_b));
            for (int32_t u = 0; u < n_u; ++u) {
                const double lv = u_lcur[static_cast<size_t>(u)];
                double* row = g_u.data() + static_cast<size_t>(u) * static_cast<size_t>(n_b);
                for (int32_t b = 0; b < n_b; ++b) {
                    double gv, dgv;
                    censored_poisson_g_dg(lv * c_cur[b], cp, gv, dgv);
                    row[b] = gv;
                }
            }
            for (int32_t i = 0; i < n_nz; ++i) {
                const int32_t u = u_of_i[static_cast<size_t>(i)];
                std::memcpy(
                    out_g_mat + static_cast<size_t>(i) * static_cast<size_t>(n_b),
                    g_u.data() + static_cast<size_t>(u) * static_cast<size_t>(n_b),
                    static_cast<size_t>(n_b) * sizeof(double)
                );
            }
        }
    } else if (out_g_mat != nullptr) {
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(n_nz >= CHUNK)
#endif
        for (int32_t i = 0; i < n_nz; ++i) {
            const double lv = l_cur[i];
            double* row = out_g_mat + static_cast<size_t>(i) * static_cast<size_t>(n_b);
            for (int32_t b = 0; b < n_b; ++b) {
                double gv, dgv;
                censored_poisson_g_dg(lv * c_cur[b], cp, gv, dgv);
                row[b] = gv;
            }
        }
    }
}

void intaglio_censored_gc_nll_gh(
    const int64_t* a_indptr, const int32_t* a_indices, const void* a_data, int32_t a_is_f32,
    const int64_t* b_indptr, const int32_t* b_indices, const void* b_data, int32_t b_is_f32,
    const int32_t* nz_idx, int32_t n_nz,
    const double* l_base, const double* target_nz,
    const double* c_bin, int32_t n_b, int32_t cap_C,
    const double* wdA, const double* wdB, const int8_t* act_mask, int32_t n_donors,
    const double* bg_leaf_w, const double* P_leaf, int32_t D,
    const double* beta, int32_t is_zero_beta, int32_t need_gh,
    double* out_nll, double* out_tot_m, double* out_g, double* out_H,
    double* out_l_t
) {
    const int32_t D_cap = D + 1;
    *out_nll = 0.0;
    *out_tot_m = 0.0;
    if (need_gh) {
        std::memset(out_g, 0, static_cast<size_t>(D_cap) * sizeof(double));
        std::memset(out_H, 0, static_cast<size_t>(D_cap) * static_cast<size_t>(D_cap) * sizeof(double));
    }
    if (n_nz <= 0 || n_b <= 0 || n_donors <= 0) return;

    std::vector<double> wA_tot(static_cast<size_t>(n_b), 0.0);
    std::vector<double> wB_tot(static_cast<size_t>(n_b), 0.0);
    for (int32_t d = 0; d < n_donors; ++d) {
        const double* rA = wdA + static_cast<size_t>(d) * static_cast<size_t>(n_b);
        const double* rB = wdB + static_cast<size_t>(d) * static_cast<size_t>(n_b);
        for (int32_t b = 0; b < n_b; ++b) {
            wA_tot[static_cast<size_t>(b)] += rA[b];
            wB_tot[static_cast<size_t>(b)] += rB[b];
        }
    }

    uint8_t seen_stk[64];
    int32_t touch_stk[64];
    double k_stk[64], m_stk[64];
    std::vector<uint8_t> seen_heap;
    std::vector<int32_t> touch_heap;
    std::vector<double> km_heap;
    uint8_t* seen = seen_stk;
    int32_t* touched = touch_stk;
    double *k_buf = k_stk, *m_buf = m_stk;
    if (n_donors > 64) {
        seen_heap.assign(static_cast<size_t>(n_donors), 0);
        touch_heap.resize(static_cast<size_t>(n_donors));
        km_heap.assign(static_cast<size_t>(n_donors) * 2, 0.0);
        seen = seen_heap.data();
        touched = touch_heap.data();
        k_buf = km_heap.data();
        m_buf = k_buf + n_donors;
    } else {
        std::memset(seen_stk, 0, static_cast<size_t>(n_donors));
        std::memset(k_stk, 0, static_cast<size_t>(n_donors) * sizeof(double));
        std::memset(m_stk, 0, static_cast<size_t>(n_donors) * sizeof(double));
    }

    std::vector<double> p_row(static_cast<size_t>(D_cap), 0.0);
    double nll = 0.0;
    double tot_m_bg = 0.0;

    // Fast exact path for beta == 0: deduplicate l_base (~100-2000 unique values vs 65k-2.3M leaves)
    // and precompute per-(unique_l, donor) expectations once in L1/L2 cache!
    if (is_zero_beta) {
        CapPolyCoeffs cp;
        cp.init(cap_C);
        std::vector<double> u_lb;
        std::vector<int32_t> u_of_i;
        build_unique_doubles(l_base, n_nz, u_lb, u_of_i);
        const int32_t n_u = static_cast<int32_t>(u_lb.size());
        const size_t ud_sz = static_cast<size_t>(n_u) * static_cast<size_t>(n_donors);
        std::vector<double> l0_u(ud_sz, 0.0);
        std::vector<double> J_u(need_gh ? ud_sz : 0, 0.0);
        std::vector<double> g_tmp(static_cast<size_t>(n_b));
        std::vector<double> s_tmp(static_cast<size_t>(n_b));

        for (int32_t u = 0; u < n_u; ++u) {
            const double lv = u_lb[static_cast<size_t>(u)];
            double SA_t = 0.0, SB_t = 0.0;
            for (int32_t b = 0; b < n_b; ++b) {
                const double m = lv * c_bin[b];
                double gv, dgv;
                censored_poisson_g_dg(m, cp, gv, dgv);
                g_tmp[static_cast<size_t>(b)] = gv;
                if (need_gh) {
                    const double sv = m * dgv;
                    s_tmp[static_cast<size_t>(b)] = sv;
                    SA_t += sv * wA_tot[static_cast<size_t>(b)];
                    SB_t += sv * wB_tot[static_cast<size_t>(b)];
                }
            }
            const double S_den = std::max(SA_t + SB_t, 1e-15);
            const double fA = SB_t / S_den;
            const double fB = SA_t / S_den;
            for (int32_t d = 0; d < n_donors; ++d) {
                if (!act_mask[d]) continue;
                const double* rA = wdA + static_cast<size_t>(d) * static_cast<size_t>(n_b);
                const double* rB = wdB + static_cast<size_t>(d) * static_cast<size_t>(n_b);
                double eA = 0.0, eB = 0.0, sA = 0.0, sB = 0.0;
                if (need_gh) {
                    for (int32_t b = 0; b < n_b; ++b) {
                        eA += g_tmp[static_cast<size_t>(b)] * rA[b];
                        eB += g_tmp[static_cast<size_t>(b)] * rB[b];
                        sA += s_tmp[static_cast<size_t>(b)] * rA[b];
                        sB += s_tmp[static_cast<size_t>(b)] * rB[b];
                    }
                } else {
                    for (int32_t b = 0; b < n_b; ++b) {
                        eA += g_tmp[static_cast<size_t>(b)] * rA[b];
                        eB += g_tmp[static_cast<size_t>(b)] * rB[b];
                    }
                }
                const size_t idx_ud = static_cast<size_t>(u) * static_cast<size_t>(n_donors) + static_cast<size_t>(d);
                l0_u[idx_ud] = (eA > 0.0 && eB > 0.0)
                    ? std::log(std::max(eA, 1e-300) / std::max(eB, 1e-300))
                    : (eA > 0.0 ? 30.0 : -30.0);
                if (need_gh) {
                    J_u[idx_ud] = (sA / std::max(eA, 1e-15)) * fA + (sB / std::max(eB, 1e-15)) * fB;
                }
            }
        }

        for (int32_t i = 0; i < n_nz; ++i) {
            if (out_l_t != nullptr) out_l_t[i] = l_base[i];
            const int32_t col = nz_idx[i];
            const double w_bg = bg_leaf_w[col];
            if (w_bg <= 0.0) continue;

            const int32_t n_touch = gather_col_ab(
                col, n_donors,
                a_indptr, a_indices, a_data, a_is_f32,
                b_indptr, b_indices, b_data, b_is_f32,
                seen, touched, k_buf, m_buf
            );
            if (n_touch == 0) continue;

            const size_t u_off = static_cast<size_t>(u_of_i[static_cast<size_t>(i)]) * static_cast<size_t>(n_donors);
            double res_leaf = 0.0, w_leaf = 0.0;
            bool any_active = false;
            for (int32_t t = 0; t < n_touch; ++t) {
                const int32_t d = touched[t];
                const double k_d = k_buf[d];
                const double m_d = m_buf[d];
                seen[d] = 0;
                k_buf[d] = 0.0;
                m_buf[d] = 0.0;
                if (!act_mask[d] || m_d == 0.0) continue;
                any_active = true;
                const double M_bg = m_d * w_bg;
                const double K_bg = k_d * w_bg;
                tot_m_bg += M_bg;
                const double l0 = l0_u[u_off + static_cast<size_t>(d)];
                nll += M_bg * stable_log1pexp(l0) - K_bg * l0;
                if (need_gh) {
                    const double p_m = stable_expit(l0);
                    const double J = J_u[u_off + static_cast<size_t>(d)];
                    res_leaf += (K_bg - M_bg * p_m) * J;
                    w_leaf += (M_bg * p_m * (1.0 - p_m)) * (J * J);
                }
            }
            if (need_gh && any_active) {
                const double* P_c = P_leaf + static_cast<size_t>(col) * static_cast<size_t>(D);
                p_row[0] = 1.0;
                for (int32_t p = 0; p < D; ++p) p_row[1 + p] = P_c[p];
                for (int32_t p = 0; p < D_cap; ++p) {
                    const double rp = p_row[p];
                    out_g[p] += rp * res_leaf;
                    const double wrp = w_leaf * rp;
                    double* H_row = out_H + static_cast<size_t>(p) * static_cast<size_t>(D_cap);
                    for (int32_t q = 0; q < D_cap; ++q) H_row[q] += wrp * p_row[q];
                }
            }
        }
        *out_nll = nll;
        *out_tot_m = tot_m_bg;
        return;
    }

    // Non-zero beta path: exact scaled moment polynomial (95%+ leaves, zero exp()) + exact per-bin fallback.
    MomentCtx mctx;
    mctx.init(c_bin, n_b, cap_C, wA_tot.data(), wB_tot.data(), wdA, wdB, n_donors);
    const int km = mctx.cp.k_max;

    double gA_stk[64], gB_stk[64], muA_stk[64], dgA_stk[64], muB_stk[64], dgB_stk[64];
    std::vector<double> b_heap;
    double *gA = gA_stk, *gB = gB_stk, *muA = muA_stk, *dgA = dgA_stk, *muB = muB_stk, *dgB = dgB_stk;
    if (n_b > 64) {
        b_heap.resize(static_cast<size_t>(n_b) * 6);
        gA = b_heap.data(); gB = gA + n_b;
        muA = gB + n_b; dgA = muA + n_b;
        muB = dgA + n_b; dgB = muB + n_b;
    }

    double pA[K_POLY + 1], pB[K_POLY + 1], qA[K_POLY + 1], qB[K_POLY + 1];

    for (int32_t i = 0; i < n_nz; ++i) {
        if (out_l_t != nullptr) out_l_t[i] = -1.0;
        const int32_t col = nz_idx[i];
        const double w_bg = bg_leaf_w[col];
        if (w_bg <= 0.0) continue;

        const int32_t n_touch = gather_col_ab(
            col, n_donors,
            a_indptr, a_indices, a_data, a_is_f32,
            b_indptr, b_indices, b_data, b_is_f32,
            seen, touched, k_buf, m_buf
        );
        if (n_touch == 0) continue;

        bool has_active = false;
        for (int32_t t = 0; t < n_touch; ++t) {
            if (act_mask[touched[t]]) { has_active = true; break; }
        }
        if (!has_active) {
            for (int32_t t = 0; t < n_touch; ++t) {
                const int32_t d = touched[t];
                seen[d] = 0; k_buf[d] = 0.0; m_buf[d] = 0.0;
            }
            continue;
        }

        const double* P_c = P_leaf + static_cast<size_t>(col) * static_cast<size_t>(D);
        double eta = beta[0];
        for (int32_t p = 0; p < D; ++p) eta += P_c[p] * beta[1 + p];
        const double half_e = 0.5 * eta;
        const double hA = std::exp(std::min(half_e, 40.0));
        const double hB = std::exp(std::min(-half_e, 40.0));

        double l_t_val = 0.0, tA = 0.0, tB = 0.0, SA_t = 0.0, SB_t = 0.0;
        const bool is_poly = solve_leaf_censored_gc_fast(
            l_base[i], target_nz[i], c_bin, n_b,
            wA_tot.data(), wB_tot.data(), hA, hB, mctx, need_gh,
            l_t_val, tA, tB, SA_t, SB_t,
            gA, gB, muA, dgA, muB, dgB
        );
        if (out_l_t != nullptr) out_l_t[i] = l_t_val;

        double fA = 0.0, fB = 0.0;
        if (is_poly) {
            double powA = tA, powB = tB;
            for (int k = 1; k <= km; ++k) {
                pA[k] = powA;
                pB[k] = powB;
                if (need_gh) {
                    qA[k] = static_cast<double>(k) * powA;
                    qB[k] = static_cast<double>(k) * powB;
                }
                powA *= tA;
                powB *= tB;
            }
            if (need_gh) {
                const double S_den = std::max(SA_t + SB_t, 1e-15);
                fA = SB_t / S_den;
                fB = SA_t / S_den;
            }
        } else if (need_gh) {
            SA_t = 0.0; SB_t = 0.0;
            for (int32_t b = 0; b < n_b; ++b) {
                SA_t += (muA[b] * dgA[b]) * wA_tot[static_cast<size_t>(b)];
                SB_t += (muB[b] * dgB[b]) * wB_tot[static_cast<size_t>(b)];
            }
            const double S_den = std::max(SA_t + SB_t, 1e-15);
            fA = SB_t / S_den;
            fB = SA_t / S_den;
        }

        double res_leaf = 0.0, w_leaf = 0.0;
        for (int32_t t = 0; t < n_touch; ++t) {
            const int32_t d = touched[t];
            const double k_d = k_buf[d];
            const double m_d = m_buf[d];
            seen[d] = 0;
            k_buf[d] = 0.0;
            m_buf[d] = 0.0;
            if (!act_mask[d] || m_d == 0.0) continue;

            const double M_bg = m_d * w_bg;
            const double K_bg = k_d * w_bg;
            tot_m_bg += M_bg;

            double eA = 0.0, eB = 0.0, sA = 0.0, sB = 0.0;
            if (is_poly) {
                const double* mA = mctx.MdA.data() + static_cast<size_t>(d) * static_cast<size_t>(K_POLY + 1);
                const double* mB = mctx.MdB.data() + static_cast<size_t>(d) * static_cast<size_t>(K_POLY + 1);
                if (!need_gh) {
                    for (int k = 1; k <= km; ++k) {
                        eA += mA[k] * pA[k];
                        eB += mB[k] * pB[k];
                    }
                } else {
                    for (int k = 1; k <= km; ++k) {
                        eA += mA[k] * pA[k];
                        eB += mB[k] * pB[k];
                        sA += mA[k] * qA[k];
                        sB += mB[k] * qB[k];
                    }
                }
            } else {
                const double* rA = wdA + static_cast<size_t>(d) * static_cast<size_t>(n_b);
                const double* rB = wdB + static_cast<size_t>(d) * static_cast<size_t>(n_b);
                if (!need_gh) {
                    for (int32_t b = 0; b < n_b; ++b) {
                        eA += gA[b] * rA[b];
                        eB += gB[b] * rB[b];
                    }
                } else {
                    for (int32_t b = 0; b < n_b; ++b) {
                        eA += gA[b] * rA[b];
                        eB += gB[b] * rB[b];
                        sA += (muA[b] * dgA[b]) * rA[b];
                        sB += (muB[b] * dgB[b]) * rB[b];
                    }
                }
            }
            const double l0 = (eA > 0.0 && eB > 0.0)
                ? std::log(std::max(eA, 1e-300) / std::max(eB, 1e-300))
                : (eA > 0.0 ? 30.0 : -30.0);
            nll += M_bg * stable_log1pexp(l0) - K_bg * l0;
            if (need_gh) {
                const double p_m = stable_expit(l0);
                const double J = (sA / std::max(eA, 1e-15)) * fA + (sB / std::max(eB, 1e-15)) * fB;
                res_leaf += (K_bg - M_bg * p_m) * J;
                w_leaf += (M_bg * p_m * (1.0 - p_m)) * (J * J);
            }
        }

        if (need_gh) {
            p_row[0] = 1.0;
            for (int32_t p = 0; p < D; ++p) p_row[1 + p] = P_c[p];
            for (int32_t p = 0; p < D_cap; ++p) {
                const double rp = p_row[p];
                out_g[p] += rp * res_leaf;
                const double wrp = w_leaf * rp;
                double* H_row = out_H + static_cast<size_t>(p) * static_cast<size_t>(D_cap);
                for (int32_t q = 0; q < D_cap; ++q) H_row[q] += wrp * p_row[q];
            }
        }
    }

    *out_nll = nll;
    *out_tot_m = tot_m_bg;
}

void intaglio_censored_gc_offsets_and_ea(
    const int64_t* a_indptr, const int32_t* a_indices, const void* a_data, int32_t a_is_f32,
    const int64_t* b_indptr, const int32_t* b_indices, const void* b_data, int32_t b_is_f32,
    const int32_t* nz_idx, int32_t n_nz,
    const double* l_base, const double* target_nz,
    const double* c_bin, int32_t n_b, int32_t cap_C,
    const double* wdA, const double* wdB, const int8_t* act_mask, int32_t n_donors,
    const double* P_leaf, int32_t D,
    const double* beta, int32_t is_zero_beta,
    const double* l_warm,
    double* out_delta_d,
    double* out_ea_leaf
) {
    if (n_donors <= 0) return;
    for (int32_t d = 0; d < n_donors; ++d) out_delta_d[d] = 0.0;
    if (n_nz <= 0 || n_b <= 0) return;

    std::vector<double> wA_tot(static_cast<size_t>(n_b), 0.0);
    std::vector<double> wB_tot(static_cast<size_t>(n_b), 0.0);
    for (int32_t d = 0; d < n_donors; ++d) {
        const double* rA = wdA + static_cast<size_t>(d) * static_cast<size_t>(n_b);
        const double* rB = wdB + static_cast<size_t>(d) * static_cast<size_t>(n_b);
        for (int32_t b = 0; b < n_b; ++b) {
            wA_tot[static_cast<size_t>(b)] += rA[b];
            wB_tot[static_cast<size_t>(b)] += rB[b];
        }
    }

    uint8_t seen_stk[64];
    int32_t touch_stk[64];
    double k_stk[64], m_stk[64];
    std::vector<uint8_t> seen_heap;
    std::vector<int32_t> touch_heap;
    std::vector<double> km_heap;
    uint8_t* seen = seen_stk;
    int32_t* touched = touch_stk;
    double *k_buf = k_stk, *m_buf = m_stk;
    if (n_donors > 64) {
        seen_heap.assign(static_cast<size_t>(n_donors), 0);
        touch_heap.resize(static_cast<size_t>(n_donors));
        km_heap.assign(static_cast<size_t>(n_donors) * 2, 0.0);
        seen = seen_heap.data();
        touched = touch_heap.data();
        k_buf = km_heap.data();
        m_buf = k_buf + n_donors;
    } else {
        std::memset(seen_stk, 0, static_cast<size_t>(n_donors));
        std::memset(k_stk, 0, static_cast<size_t>(n_donors) * sizeof(double));
        std::memset(m_stk, 0, static_cast<size_t>(n_donors) * sizeof(double));
    }

    std::vector<std::vector<double>> d_l0(static_cast<size_t>(n_donors));
    std::vector<std::vector<double>> d_m(static_cast<size_t>(n_donors));
    std::vector<std::vector<int32_t>> d_col(static_cast<size_t>(n_donors));
    std::vector<double> d_tot_m(static_cast<size_t>(n_donors), 0.0);
    std::vector<double> d_tot_k(static_cast<size_t>(n_donors), 0.0);

    if (is_zero_beta) {
        CapPolyCoeffs cp;
        cp.init(cap_C);
        std::vector<double> u_lb;
        std::vector<int32_t> u_of_i;
        build_unique_doubles(l_base, n_nz, u_lb, u_of_i);
        const int32_t n_u = static_cast<int32_t>(u_lb.size());
        const size_t ud_sz = static_cast<size_t>(n_u) * static_cast<size_t>(n_donors);
        std::vector<double> l0_u(ud_sz, 0.0);
        std::vector<double> p0_inact_u(ud_sz, 0.5);
        std::vector<double> g_tmp(static_cast<size_t>(n_b));

        for (int32_t u = 0; u < n_u; ++u) {
            const double lv = u_lb[static_cast<size_t>(u)];
            for (int32_t b = 0; b < n_b; ++b) {
                double gv, dgv;
                censored_poisson_g_dg(lv * c_bin[b], cp, gv, dgv);
                g_tmp[static_cast<size_t>(b)] = gv;
            }
            for (int32_t d = 0; d < n_donors; ++d) {
                const double* rA = wdA + static_cast<size_t>(d) * static_cast<size_t>(n_b);
                const double* rB = wdB + static_cast<size_t>(d) * static_cast<size_t>(n_b);
                double eA = 0.0, eB = 0.0;
                for (int32_t b = 0; b < n_b; ++b) {
                    eA += g_tmp[static_cast<size_t>(b)] * rA[b];
                    eB += g_tmp[static_cast<size_t>(b)] * rB[b];
                }
                const size_t idx_ud = static_cast<size_t>(u) * static_cast<size_t>(n_donors) + static_cast<size_t>(d);
                if (act_mask[d]) {
                    l0_u[idx_ud] = (eA > 0.0 && eB > 0.0)
                        ? std::log(std::max(eA, 1e-300) / std::max(eB, 1e-300))
                        : (eA > 0.0 ? 30.0 : -30.0);
                } else {
                    p0_inact_u[idx_ud] = std::clamp(eA / std::max(eA + eB, 1e-15), 1e-12, 1.0 - 1e-12);
                }
            }
        }

        for (int32_t i = 0; i < n_nz; ++i) {
            const int32_t col = nz_idx[i];
            const int32_t n_touch = gather_col_ab(
                col, n_donors,
                a_indptr, a_indices, a_data, a_is_f32,
                b_indptr, b_indices, b_data, b_is_f32,
                seen, touched, k_buf, m_buf
            );
            if (n_touch == 0) continue;
            const size_t u_off = static_cast<size_t>(u_of_i[static_cast<size_t>(i)]) * static_cast<size_t>(n_donors);
            for (int32_t t = 0; t < n_touch; ++t) {
                const int32_t d = touched[t];
                const double k_d = k_buf[d];
                const double m_d = m_buf[d];
                seen[d] = 0; k_buf[d] = 0.0; m_buf[d] = 0.0;
                if (m_d == 0.0) continue;
                const size_t du = static_cast<size_t>(d);
                if (act_mask[d]) {
                    d_l0[du].push_back(l0_u[u_off + du]);
                    d_m[du].push_back(m_d);
                    if (out_ea_leaf != nullptr) d_col[du].push_back(col);
                    d_tot_m[du] += m_d;
                    d_tot_k[du] += k_d;
                } else if (out_ea_leaf != nullptr) {
                    out_ea_leaf[col] += m_d * p0_inact_u[u_off + du];
                }
            }
        }
    } else {
        MomentCtx mctx;
        mctx.init(c_bin, n_b, cap_C, wA_tot.data(), wB_tot.data(), wdA, wdB, n_donors);
        const int km = mctx.cp.k_max;
        const double c_max = mctx.c_max;

        double gA_stk[64], gB_stk[64], muA_stk[64], dgA_stk[64], muB_stk[64], dgB_stk[64];
        std::vector<double> b_heap;
        double *gA = gA_stk, *gB = gB_stk, *muA = muA_stk, *dgA = dgA_stk, *muB = muB_stk, *dgB = dgB_stk;
        if (n_b > 64) {
            b_heap.resize(static_cast<size_t>(n_b) * 6);
            gA = b_heap.data(); gB = gA + n_b;
            muA = gB + n_b; dgA = muA + n_b;
            muB = dgA + n_b; dgB = muB + n_b;
        }
        double pA[K_POLY + 1], pB[K_POLY + 1];

        for (int32_t i = 0; i < n_nz; ++i) {
            const int32_t col = nz_idx[i];
            const int32_t n_touch = gather_col_ab(
                col, n_donors,
                a_indptr, a_indices, a_data, a_is_f32,
                b_indptr, b_indices, b_data, b_is_f32,
                seen, touched, k_buf, m_buf
            );
            if (n_touch == 0) continue;

            double eta = beta[0];
            const double* P_c = P_leaf + static_cast<size_t>(col) * static_cast<size_t>(D);
            for (int32_t p = 0; p < D; ++p) eta += P_c[p] * beta[1 + p];
            const double half_e = 0.5 * eta;
            const double hA = std::exp(std::min(half_e, 40.0));
            const double hB = std::exp(std::min(-half_e, 40.0));

            bool is_poly = false;
            double tA = 0.0, tB = 0.0;
            if (l_warm != nullptr && l_warm[i] > 0.0) {
                // Zero-Newton exact reuse of converged l_t from final beta Newton call.
                const double lv = l_warm[i];
                tA = lv * hA * c_max;
                tB = lv * hB * c_max;
                if (c_max > 0.0 && tA <= POLY_MU_MAX && tB <= POLY_MU_MAX) {
                    is_poly = true;
                } else {
                    const double lA = lv * hA;
                    const double lB = lv * hB;
                    for (int32_t b = 0; b < n_b; ++b) {
                        double gv, dgv;
                        censored_poisson_g_dg(lA * c_bin[b], mctx.cp, gv, dgv);
                        gA[b] = gv;
                        censored_poisson_g_dg(lB * c_bin[b], mctx.cp, gv, dgv);
                        gB[b] = gv;
                    }
                }
            } else {
                double l_out = 0.0, sa = 0.0, sb = 0.0;
                is_poly = solve_leaf_censored_gc_fast(
                    l_base[i], target_nz[i], c_bin, n_b,
                    wA_tot.data(), wB_tot.data(), hA, hB, mctx, 0,
                    l_out, tA, tB, sa, sb,
                    gA, gB, muA, dgA, muB, dgB
                );
            }

            if (is_poly) {
                double powA = tA, powB = tB;
                for (int k = 1; k <= km; ++k) {
                    pA[k] = powA;
                    pB[k] = powB;
                    powA *= tA;
                    powB *= tB;
                }
            }

            for (int32_t t = 0; t < n_touch; ++t) {
                const int32_t d = touched[t];
                const double k_d = k_buf[d];
                const double m_d = m_buf[d];
                seen[d] = 0; k_buf[d] = 0.0; m_buf[d] = 0.0;
                if (m_d == 0.0) continue;

                double eA = 0.0, eB = 0.0;
                if (is_poly) {
                    const double* mA = mctx.MdA.data() + static_cast<size_t>(d) * static_cast<size_t>(K_POLY + 1);
                    const double* mB = mctx.MdB.data() + static_cast<size_t>(d) * static_cast<size_t>(K_POLY + 1);
                    for (int k = 1; k <= km; ++k) {
                        eA += mA[k] * pA[k];
                        eB += mB[k] * pB[k];
                    }
                } else {
                    const double* rA = wdA + static_cast<size_t>(d) * static_cast<size_t>(n_b);
                    const double* rB = wdB + static_cast<size_t>(d) * static_cast<size_t>(n_b);
                    for (int32_t b = 0; b < n_b; ++b) {
                        eA += gA[b] * rA[b];
                        eB += gB[b] * rB[b];
                    }
                }
                const size_t du = static_cast<size_t>(d);
                if (act_mask[d]) {
                    const double l0 = (eA > 0.0 && eB > 0.0)
                        ? std::log(std::max(eA, 1e-300) / std::max(eB, 1e-300))
                        : (eA > 0.0 ? 30.0 : -30.0);
                    d_l0[du].push_back(l0);
                    d_m[du].push_back(m_d);
                    if (out_ea_leaf != nullptr) d_col[du].push_back(col);
                    d_tot_m[du] += m_d;
                    d_tot_k[du] += k_d;
                } else if (out_ea_leaf != nullptr) {
                    const double p0 = std::clamp(eA / std::max(eA + eB, 1e-15), 1e-12, 1.0 - 1e-12);
                    out_ea_leaf[col] += m_d * p0;
                }
            }
        }
    }

    constexpr double eps_reg = 1e-6;
    for (int32_t d = 0; d < n_donors; ++d) {
        if (!act_mask[d]) continue;
        const size_t du = static_cast<size_t>(d);
        const double dl = solve_1d_armijo_offset_cpp(
            d_l0[du].data(), d_m[du].data(), d_l0[du].size(),
            d_tot_m[du], d_tot_k[du], eps_reg
        );
        out_delta_d[d] = dl;
        if (out_ea_leaf != nullptr) {
            const size_t n_ent = d_l0[du].size();
            for (size_t e = 0; e < n_ent; ++e) {
                const double p0 = std::clamp(stable_expit(d_l0[du][e] + dl), 1e-12, 1.0 - 1e-12);
                out_ea_leaf[d_col[du][e]] += d_m[du][e] * p0;
            }
        }
    }
}

void intaglio_censored_gc_eval_subset(
    const int64_t* a_indptr, const int32_t* a_indices, const void* a_data, int32_t a_is_f32,
    const int64_t* b_indptr, const int32_t* b_indices, const void* b_data, int32_t b_is_f32,
    const int32_t* u_chr, int32_t n_u,
    const int32_t* lidx,
    const int32_t* nz_pos_map,
    const double* l_base, const double* target_nz,
    const double* c_bin, int32_t n_b, int32_t cap_C,
    const double* wdA, const double* wdB, const double* delta_d, int32_t n_donors,
    const double* P_leaf, int32_t D,
    const double* beta, int32_t is_zero_beta,
    const double* l_warm,
    double* out_ea_chr_d
) {
    if (n_u <= 0 || n_b <= 0 || n_donors <= 0) return;

    std::vector<double> wA_tot(static_cast<size_t>(n_b), 0.0);
    std::vector<double> wB_tot(static_cast<size_t>(n_b), 0.0);
    std::vector<double> dd_pos(static_cast<size_t>(n_donors), 1.0);
    std::vector<double> dd_neg(static_cast<size_t>(n_donors), 1.0);
    for (int32_t d = 0; d < n_donors; ++d) {
        dd_pos[static_cast<size_t>(d)] = std::exp(std::min(0.5 * delta_d[d], 40.0));
        dd_neg[static_cast<size_t>(d)] = std::exp(std::min(-0.5 * delta_d[d], 40.0));
        const double* rA = wdA + static_cast<size_t>(d) * static_cast<size_t>(n_b);
        const double* rB = wdB + static_cast<size_t>(d) * static_cast<size_t>(n_b);
        for (int32_t b = 0; b < n_b; ++b) {
            wA_tot[static_cast<size_t>(b)] += rA[b];
            wB_tot[static_cast<size_t>(b)] += rB[b];
        }
    }

    MomentCtx mctx;
    mctx.init(c_bin, n_b, cap_C, wA_tot.data(), wB_tot.data(), wdA, wdB, n_donors);
    const int km = mctx.cp.k_max;
    const double c_max = mctx.c_max;

    double gA_stk[64], gB_stk[64], muA_stk[64], dgA_stk[64], muB_stk[64], dgB_stk[64];
    std::vector<double> b_heap;
    double *gA = gA_stk, *gB = gB_stk, *muA = muA_stk, *dgA = dgA_stk, *muB = muB_stk, *dgB = dgB_stk;
    if (n_b > 64) {
        b_heap.resize(static_cast<size_t>(n_b) * 6);
        gA = b_heap.data(); gB = gA + n_b;
        muA = gB + n_b; dgA = muA + n_b;
        muB = dgA + n_b; dgB = muB + n_b;
    }

    uint8_t seen_stk[64];
    int32_t touch_stk[64];
    double k_stk[64], m_stk[64];
    std::vector<uint8_t> seen_heap;
    std::vector<int32_t> touch_heap;
    std::vector<double> km_heap;
    uint8_t* seen = seen_stk;
    int32_t* touched = touch_stk;
    double *k_buf = k_stk, *m_buf = m_stk;
    if (n_donors > 64) {
        seen_heap.assign(static_cast<size_t>(n_donors), 0);
        touch_heap.resize(static_cast<size_t>(n_donors));
        km_heap.assign(static_cast<size_t>(n_donors) * 2, 0.0);
        seen = seen_heap.data();
        touched = touch_heap.data();
        k_buf = km_heap.data();
        m_buf = k_buf + n_donors;
    } else {
        std::memset(seen_stk, 0, static_cast<size_t>(n_donors));
        std::memset(k_stk, 0, static_cast<size_t>(n_donors) * sizeof(double));
        std::memset(m_stk, 0, static_cast<size_t>(n_donors) * sizeof(double));
    }

    double pA[K_POLY + 1], pB[K_POLY + 1];

    for (int32_t iu = 0; iu < n_u; ++iu) {
        const int32_t uc = u_chr[iu];
        const int32_t col = lidx[uc];
        const int32_t n_touch = gather_col_ab(
            col, n_donors,
            a_indptr, a_indices, a_data, a_is_f32,
            b_indptr, b_indices, b_data, b_is_f32,
            seen, touched, k_buf, m_buf
        );
        if (n_touch == 0) continue;

        double* out_row = out_ea_chr_d + static_cast<size_t>(uc) * static_cast<size_t>(n_donors);
        const int32_t loc = nz_pos_map[col];
        if (loc < 0) {
            for (int32_t t = 0; t < n_touch; ++t) {
                const int32_t d = touched[t];
                const double m_d = m_buf[d];
                seen[d] = 0; k_buf[d] = 0.0; m_buf[d] = 0.0;
                out_row[d] = m_d * 0.5;
            }
            continue;
        }

        double hA = 1.0, hB = 1.0;
        if (!is_zero_beta) {
            double eta = beta[0];
            const double* P_c = P_leaf + static_cast<size_t>(col) * static_cast<size_t>(D);
            for (int32_t p = 0; p < D; ++p) eta += P_c[p] * beta[1 + p];
            const double half_e = 0.5 * eta;
            hA = std::exp(std::min(half_e, 40.0));
            hB = std::exp(std::min(-half_e, 40.0));
        }

        bool is_poly = false;
        double tA = 0.0, tB = 0.0;
        if (is_zero_beta || (l_warm != nullptr && l_warm[loc] > 0.0)) {
            const double lv = is_zero_beta ? l_base[loc] : l_warm[loc];
            tA = lv * hA * c_max;
            tB = lv * hB * c_max;
            if (c_max > 0.0 && tA <= POLY_MU_MAX && tB <= POLY_MU_MAX) {
                is_poly = true;
            } else {
                const double lA = lv * hA;
                const double lB = lv * hB;
                for (int32_t b = 0; b < n_b; ++b) {
                    double gv, dgv;
                    censored_poisson_g_dg(lA * c_bin[b], mctx.cp, gv, dgv);
                    gA[b] = gv;
                    if (is_zero_beta) {
                        gB[b] = gv;
                    } else {
                        censored_poisson_g_dg(lB * c_bin[b], mctx.cp, gv, dgv);
                        gB[b] = gv;
                    }
                }
            }
        } else {
            double l_out = 0.0, sa = 0.0, sb = 0.0;
            is_poly = solve_leaf_censored_gc_fast(
                l_base[loc], target_nz[loc], c_bin, n_b,
                wA_tot.data(), wB_tot.data(), hA, hB, mctx, 0,
                l_out, tA, tB, sa, sb,
                gA, gB, muA, dgA, muB, dgB
            );
        }

        if (is_poly) {
            double powA = tA, powB = tB;
            for (int k = 1; k <= km; ++k) {
                pA[k] = powA;
                pB[k] = powB;
                powA *= tA;
                powB *= tB;
            }
        }

        for (int32_t t = 0; t < n_touch; ++t) {
            const int32_t d = touched[t];
            const double m_d = m_buf[d];
            seen[d] = 0; k_buf[d] = 0.0; m_buf[d] = 0.0;
            if (m_d == 0.0) continue;

            double eA = 0.0, eB = 0.0;
            if (is_poly) {
                const double* mA = mctx.MdA.data() + static_cast<size_t>(d) * static_cast<size_t>(K_POLY + 1);
                const double* mB = mctx.MdB.data() + static_cast<size_t>(d) * static_cast<size_t>(K_POLY + 1);
                for (int k = 1; k <= km; ++k) {
                    eA += mA[k] * pA[k];
                    eB += mB[k] * pB[k];
                }
            } else {
                const double* rA = wdA + static_cast<size_t>(d) * static_cast<size_t>(n_b);
                const double* rB = wdB + static_cast<size_t>(d) * static_cast<size_t>(n_b);
                for (int32_t b = 0; b < n_b; ++b) {
                    eA += gA[b] * rA[b];
                    eB += gB[b] * rB[b];
                }
            }
            eA *= dd_pos[static_cast<size_t>(d)];
            eB *= dd_neg[static_cast<size_t>(d)];
            const double p0 = std::clamp(eA / std::max(eA + eB, 1e-15), 1e-12, 1.0 - 1e-12);
            out_row[d] = m_d * p0;
        }
    }
}

} // extern "C"

#include "intaglio_aj2.hpp"
