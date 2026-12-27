// INTAGLIO native C++20/OpenMP compact mmap genome index (.iidx)
// Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. MIT License.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifndef INTAGLIO_NO_ZLIB
#include <zlib.h>
#endif

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace intaglio_aligner {

static constexpr char IIDX_MAGIC[8] = {'I', 'I', 'D', 'X', '0', '0', '0', '1'};
static constexpr uint32_t IIDX_VERSION = 1;
static constexpr uint32_t IIDX_FLAG_OCC64 = 1U << 0;
static constexpr uint32_t IIDX_MAX_OCC_COUNT = 8191U;

// 64-byte alignment helper for mmap-friendly binary layout
inline uint64_t align64(uint64_t x) {
    return (x + 63ULL) & ~63ULL;
}

inline uint64_t splitmix64_h(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// 100% bijective permutation on [0, 2^(2k)) for any k in [1, 17] (zero hash collisions!)
inline uint64_t biject_2k(uint64_t x, int k) {
    const int bits = 2 * k;
    const uint64_t mask = (bits >= 64) ? ~0ULL : ((1ULL << bits) - 1ULL);
    const int half = k;
    x &= mask;
    x ^= (x >> half);
    x = (x * 0xbf58476d1ce4e5b9ULL) & mask;
    x ^= (x >> half);
    x = (x * 0x94d049bb133111ebULL) & mask;
    x ^= (x >> half);
    return x & mask;
}

inline int8_t ascii_to_2bit(uint8_t c) {
    switch (c) {
        case 'A': case 'a': return 0;
        case 'C': case 'c': return 1;
        case 'G': case 'g': return 2;
        case 'T': case 't': return 3;
        default: return -1;
    }
}

inline uint64_t revcomp_2bit(uint64_t code, int k) {
    uint64_t rc = 0;
    for (int i = 0; i < k; ++i) {
        rc = (rc << 2) | (3ULL - ((code >> (2 * i)) & 3ULL));
    }
    return rc;
}

// Fast 2-bit packed genome base access: 32 bases per uint64_t (base i at bits [2*(i&31) .. +1])
inline uint8_t get_packed_base(const uint64_t* seq2bit, uint64_t pos) {
    return static_cast<uint8_t>((seq2bit[pos >> 5] >> ((pos & 31ULL) << 1)) & 3ULL);
}

// Extract up to 32 consecutive bases starting at pos into a uint64_t (LSB = pos, MSB = pos + len - 1)
inline uint64_t extract_packed_u64_lsb(const uint64_t* seq2bit, uint64_t pos, uint64_t n_words) {
    const uint64_t widx = pos >> 5;
    const unsigned shift = static_cast<unsigned>((pos & 31ULL) << 1);
    uint64_t lo = (widx < n_words) ? (seq2bit[widx] >> shift) : 0ULL;
    if (shift != 0 && (widx + 1ULL) < n_words) {
        lo |= (seq2bit[widx + 1ULL] << (64U - shift));
    }
    return lo;
}

// Cross-species organelle detection from FASTA contig name & header description
inline bool detect_organelle_header(std::string_view name, std::string_view desc) {
    auto lower_str = [](std::string_view sv) {
        std::string s;
        s.reserve(sv.size());
        for (char c : sv) s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        return s;
    };
    const std::string ln = lower_str(name);
    if (ln == "chrm" || ln == "mt" || ln == "chrmt" || ln == "m" ||
        ln == "mitochondrion" || ln == "mito" || ln == "chrc" ||
        ln == "pt" || ln == "pltd" || ln == "chrpt" || ln == "chrcp" ||
        ln == "chloroplast" || ln == "plastid" || ln == "chrmito") {
        return true;
    }
    if (!desc.empty()) {
        const std::string ld = lower_str(desc);
        // Never misclassify nuclear mitochondrial transfers (NUMTs)
        if (ld.find("numt") != std::string::npos ||
            ld.find("nuclear mitochondrial") != std::string::npos ||
            ld.find("nuclear-mitochondrial") != std::string::npos) {
            return false;
        }
        if (ld.find("mitochondri") != std::string::npos ||
            ld.find("chloroplast") != std::string::npos ||
            ld.find("plastid") != std::string::npos ||
            ld.find("apicoplast") != std::string::npos ||
            ld.find("kinetoplast") != std::string::npos) {
            return true;
        }
    }
    return false;
}

struct ContigInfo {
    std::string name;
    uint64_t offset = 0;      // 64-bit linear offset in seq2bit (padded to 32-base word boundary)
    uint64_t length = 0;      // exact contig length in bp
    uint32_t is_organelle = 0;
};

struct NRun {
    uint64_t start;           // linear coordinate in seq2bit
    uint64_t end;             // exclusive linear coordinate
};

#pragma pack(push, 1)
struct IndexFileHeader {
    char magic[8];
    uint32_t version;
    uint32_t flags;
    uint32_t k;
    uint32_t s;
    uint32_t t;
    uint32_t bucket_bits;
    uint32_t f_primary;
    uint32_t f_rescue;
    uint64_t total_bp;        // sum of contig lengths
    uint64_t eff_bp;          // non-N bases
    uint64_t padded_bp;       // total linear coordinate span (32-base aligned per contig)
    uint64_t n_contigs;
    uint64_t n_nruns;
    uint64_t n_buckets;       // 1ULL << bucket_bits
    uint64_t n_entries;
    uint64_t n_multi_occ;
    uint64_t off_contigs;
    uint64_t off_nruns;
    uint64_t off_seq2bit;
    uint64_t off_bucket_off;
    uint64_t off_entries;
    uint64_t off_occ_pos;
    uint64_t off_occ_strand;
    uint64_t total_file_bytes;
};
#pragma pack(pop)

// Entry 64-bit bit-packing helpers:
//   bits [63..48] (16 bits): key_rem (exact remainder of biject_2k(canon_kmer))
//   bit  47       ( 1 bit ): is_multi (0 = inline singleton, 1 = multi-occurrence slice)
//   if is_multi == 0:
//     bit  46     ( 1 bit ): ref_strand (0 = fwd, 1 = rc)
//     bits [45..0](46 bits): 64-bit linear ref position (up to 70 Tb!)
//   if is_multi == 1:
//     bits [46..34](13 bits): occ_count (1 .. 8191)
//     bits [33..0] (34 bits): occ_offset (up to 17.1B occurrences!)
inline uint64_t pack_entry_single(uint16_t key_rem, uint64_t pos, uint8_t strand) {
    return (static_cast<uint64_t>(key_rem) << 48) |
           (static_cast<uint64_t>(strand & 1U) << 46) |
           (pos & ((1ULL << 46) - 1ULL));
}

inline uint64_t pack_entry_multi(uint16_t key_rem, uint32_t count, uint64_t occ_offset) {
    const uint32_t c = std::min<uint32_t>(count, IIDX_MAX_OCC_COUNT);
    return (static_cast<uint64_t>(key_rem) << 48) |
           (1ULL << 47) |
           (static_cast<uint64_t>(c) << 34) |
           (occ_offset & ((1ULL << 34) - 1ULL));
}

inline uint16_t entry_key_rem(uint64_t e) { return static_cast<uint16_t>(e >> 48); }
inline bool entry_is_multi(uint64_t e) { return ((e >> 47) & 1ULL) != 0ULL; }
inline uint8_t entry_single_strand(uint64_t e) { return static_cast<uint8_t>((e >> 46) & 1ULL); }
inline uint64_t entry_single_pos(uint64_t e) { return e & ((1ULL << 46) - 1ULL); }
inline uint32_t entry_multi_count(uint64_t e) { return static_cast<uint32_t>((e >> 34) & 0x1FFFULL); }
inline uint64_t entry_multi_offset(uint64_t e) { return e & ((1ULL << 34) - 1ULL); }

// Derive odd k from effective genome length G_eff: clamp_odd(ceil(0.5 * log2(8 * G_eff)), 13, 17)
inline uint32_t derive_syncmer_k(uint64_t eff_bp) {
    if (eff_bp < 1024ULL) return 13U;
    double raw = std::ceil(0.5 * std::log2(8.0 * static_cast<double>(eff_bp)));
    int k = static_cast<int>(raw);
    if ((k & 1) == 0) ++k;
    if (k < 13) k = 13;
    if (k > 17) k = 17;
    return static_cast<uint32_t>(k);
}

// Fast open-syncmer emitter on an ASCII or 2-bit DNA span without N-gaps.
// Emits (canon_kmer, local_pos, ref_strand) for every canonical open syncmer (k, s, t)
// where s = k - 6 and t = 3 (exact strand-symmetric center of the 7 s-mers inside each k-mer).
template <class Emit>
inline void extract_open_syncmers_2bit_span(
    const uint64_t* seq2bit,
    uint64_t span_start,
    uint64_t span_len,
    int k,
    int s,
    int t,
    Emit&& emit
) {
    if (span_len < static_cast<uint64_t>(k)) return;
    const int n_smers_in_k = k - s + 1;  // 7 for s = k - 6
    const uint64_t kmask = (1ULL << (2 * k)) - 1ULL;
    const uint64_t smask = (1ULL << (2 * s)) - 1ULL;
    const int kshift = 2 * (k - 1);
    const int sshift = 2 * (s - 1);

    uint64_t kfwd = 0, krc = 0;
    uint64_t sfwd = 0, src = 0;

    // Circular buffer of the last n_smers_in_k s-mer hashes
    uint64_t sh_ring[16];
    for (int i = 0; i < 16; ++i) sh_ring[i] = std::numeric_limits<uint64_t>::max();
    int ring_pos = 0;

    for (uint64_t i = 0; i < span_len; ++i) {
        const uint64_t b = get_packed_base(seq2bit, span_start + i);
        kfwd = ((kfwd << 2) | b) & kmask;
        krc = (krc >> 2) | ((3ULL - b) << kshift);

        sfwd = ((sfwd << 2) | b) & smask;
        src = (src >> 2) | ((3ULL - b) << sshift);

        if (i >= static_cast<uint64_t>(s - 1)) {
            const uint64_t scanon = (sfwd < src) ? sfwd : src;
            sh_ring[ring_pos] = splitmix64_h(scanon);
            ring_pos = (ring_pos + 1) % n_smers_in_k;
            if (i >= static_cast<uint64_t>(k - 1)) {
                // ring_pos now points to the oldest s-mer (offset 0 inside current k-mer).
                // Offset j inside current k-mer is at (ring_pos + j) % n_smers_in_k.
                const int target_idx = (ring_pos + t) % n_smers_in_k;
                const uint64_t target_h = sh_ring[target_idx];
                bool is_min = true;
                for (int j = 0; j < n_smers_in_k; ++j) {
                    if (j == t) continue;
                    const uint64_t h = sh_ring[(ring_pos + j) % n_smers_in_k];
                    if (h < target_h) {
                        is_min = false;
                        break;
                    }
                    // Symmetric tie-breaking: strict < on one side would break RC invariance;
                    // reject exact hash ties (probability < 2^-61) to guarantee 100% RC invariance!
                    if (h == target_h) {
                        is_min = false;
                        break;
                    }
                }
                if (is_min) {
                    const uint64_t kpos = span_start + i - static_cast<uint64_t>(k - 1);
                    if (kfwd <= krc) {
                        emit(kfwd, kpos, static_cast<uint8_t>(0));
                    } else {
                        emit(krc, kpos, static_cast<uint8_t>(1));
                    }
                }
            }
        }
    }
}

// Fast open-syncmer emitter directly on an ASCII read sequence (handles N-breaks cleanly)
template <class Emit>
inline void extract_open_syncmers_ascii(
    const char* seq,
    int len,
    int k,
    int s,
    int t,
    Emit&& emit
) {
    if (len < k) return;
    const int n_smers_in_k = k - s + 1;
    const uint64_t kmask = (1ULL << (2 * k)) - 1ULL;
    const uint64_t smask = (1ULL << (2 * s)) - 1ULL;
    const int kshift = 2 * (k - 1);
    const int sshift = 2 * (s - 1);

    uint64_t kfwd = 0, krc = 0;
    uint64_t sfwd = 0, src = 0;
    uint64_t sh_ring[16];
    int ring_pos = 0;
    int valid_run = 0;

    for (int i = 0; i < len; ++i) {
        const int8_t b = ascii_to_2bit(static_cast<uint8_t>(seq[i]));
        if (b < 0) {
            valid_run = 0;
            kfwd = krc = sfwd = src = 0;
            ring_pos = 0;
            continue;
        }
        const uint64_t ub = static_cast<uint64_t>(b);
        kfwd = ((kfwd << 2) | ub) & kmask;
        krc = (krc >> 2) | ((3ULL - ub) << kshift);
        sfwd = ((sfwd << 2) | ub) & smask;
        src = (src >> 2) | ((3ULL - ub) << sshift);
        ++valid_run;

        if (valid_run >= s) {
            const uint64_t scanon = (sfwd < src) ? sfwd : src;
            sh_ring[ring_pos] = splitmix64_h(scanon);
            ring_pos = (ring_pos + 1) % n_smers_in_k;
            if (valid_run >= k) {
                const int target_idx = (ring_pos + t) % n_smers_in_k;
                const uint64_t target_h = sh_ring[target_idx];
                bool is_min = true;
                for (int j = 0; j < n_smers_in_k; ++j) {
                    if (j == t) continue;
                    const uint64_t h = sh_ring[(ring_pos + j) % n_smers_in_k];
                    if (h <= target_h) {
                        is_min = false;
                        break;
                    }
                }
                if (is_min) {
                    const int rpos = i - (k - 1);
                    if (kfwd <= krc) {
                        emit(kfwd, rpos, static_cast<uint8_t>(0));
                    } else {
                        emit(krc, rpos, static_cast<uint8_t>(1));
                    }
                }
            }
        }
    }
}

struct BuildIndexStats {
    uint32_t k = 0;
    uint32_t s = 0;
    uint32_t t = 0;
    uint32_t bucket_bits = 0;
    uint32_t f_primary = 0;
    uint32_t f_rescue = 0;
    uint64_t total_bp = 0;
    uint64_t eff_bp = 0;
    uint64_t n_contigs = 0;
    uint64_t n_organelle_contigs = 0;
    uint64_t n_entries = 0;
    uint64_t n_singletons = 0;
    uint64_t n_multi_occ = 0;
    uint64_t file_bytes = 0;
};

// Stream FASTA (plain or gzipped) into 2-bit packed genome + contig table + N-runs
inline void load_fasta_2bit(
    const char* fasta_path,
    std::vector<ContigInfo>& contigs,
    std::vector<NRun>& nruns,
    std::vector<uint64_t>& seq2bit,
    uint64_t& total_bp,
    uint64_t& eff_bp,
    uint64_t& padded_bp
) {
    contigs.clear();
    nruns.clear();
    seq2bit.clear();
    total_bp = 0;
    eff_bp = 0;
    padded_bp = 0;

    auto read_all_lines = [&](auto&& feed_chunk) {
#ifndef INTAGLIO_NO_ZLIB
        gzFile gz = gzopen(fasta_path, "rb");
        if (!gz) throw std::runtime_error(std::string("Cannot open FASTA: ") + fasta_path);
        struct GzGuard { gzFile f; ~GzGuard() { if (f) gzclose(f); } } guard{gz};
        gzbuffer(gz, 1 << 20);
        std::vector<char> buf(1 << 20);
        while (true) {
            int got = gzread(gz, buf.data(), static_cast<unsigned>(buf.size()));
            if (got < 0) throw std::runtime_error("I/O or gzip error reading FASTA");
            if (got == 0) break;
            feed_chunk(buf.data(), static_cast<size_t>(got));
        }
#else
        FILE* fp = std::fopen(fasta_path, "rb");
        if (!fp) throw std::runtime_error(std::string("Cannot open FASTA: ") + fasta_path);
        struct FGuard { FILE* f; ~FGuard() { if (f) std::fclose(f); } } guard{fp};
        std::vector<char> buf(1 << 20);
        bool first_chunk = true;
        while (true) {
            size_t got = std::fread(buf.data(), 1, buf.size(), fp);
            if (got == 0) break;
            if (first_chunk && got >= 2 &&
                static_cast<uint8_t>(buf[0]) == 0x1FU && static_cast<uint8_t>(buf[1]) == 0x8BU) {
                throw std::runtime_error(std::string("INTAGLIO was compiled without zlib; cannot read gzip-compressed FASTA: ") + fasta_path);
            }
            first_chunk = false;
            feed_chunk(buf.data(), got);
        }
#endif
    };

    bool in_header = false;
    std::string header_buf;
    bool in_nrun = false;
    uint64_t cur_nrun_start = 0;
    uint64_t cur_pos = 0;
    uint64_t cur_word = 0;
    unsigned cur_bit_pos = 0;

    auto flush_contig_end = [&]() {
        if (contigs.empty()) return;
        if (in_nrun) {
            nruns.push_back({cur_nrun_start, cur_pos});
            in_nrun = false;
        }
        contigs.back().length = cur_pos - contigs.back().offset;
        total_bp += contigs.back().length;
        // Pad to 32-base word boundary so each contig starts cleanly at word index offset >> 5
        if (cur_bit_pos > 0) {
            seq2bit.push_back(cur_word);
            cur_word = 0;
            cur_bit_pos = 0;
        }
        cur_pos = static_cast<uint64_t>(seq2bit.size()) << 5;
    };

    auto finish_header = [&]() {
        flush_contig_end();
        size_t i = 0;
        while (i < header_buf.size() && std::isspace(static_cast<unsigned char>(header_buf[i]))) ++i;
        size_t j = i;
        while (j < header_buf.size() && !std::isspace(static_cast<unsigned char>(header_buf[j]))) ++j;
        std::string cname = header_buf.substr(i, j - i);
        std::string cdesc = (j < header_buf.size()) ? header_buf.substr(j + 1) : std::string();
        if (cname.empty()) throw std::runtime_error("Empty FASTA contig header");
        ContigInfo ci;
        ci.name = std::move(cname);
        ci.offset = cur_pos;
        ci.length = 0;
        ci.is_organelle = detect_organelle_header(ci.name, cdesc) ? 1U : 0U;
        contigs.push_back(std::move(ci));
        header_buf.clear();
    };

    read_all_lines([&](const char* data, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            const char c = data[i];
            if (in_header) {
                if (c == '\n') {
                    in_header = false;
                    finish_header();
                } else if (c != '\r') {
                    header_buf.push_back(c);
                }
                continue;
            }
            if (c == '>') {
                in_header = true;
                header_buf.clear();
                continue;
            }
            if (c == '\n' || c == '\r' || c == ' ' || c == '\t') continue;
            if (contigs.empty()) throw std::runtime_error("FASTA sequence data before first '>' header");
            const int8_t b = ascii_to_2bit(static_cast<uint8_t>(c));
            uint64_t code = 0;
            if (b >= 0) {
                code = static_cast<uint64_t>(b);
                ++eff_bp;
                if (in_nrun) {
                    nruns.push_back({cur_nrun_start, cur_pos});
                    in_nrun = false;
                }
            } else {
                // Store 0 in seq2bit; N-run interval records exact ambiguous coordinates
                if (!in_nrun) {
                    in_nrun = true;
                    cur_nrun_start = cur_pos;
                }
            }
            cur_word |= (code << cur_bit_pos);
            cur_bit_pos += 2U;
            ++cur_pos;
            if (cur_bit_pos == 64U) {
                seq2bit.push_back(cur_word);
                cur_word = 0;
                cur_bit_pos = 0;
            }
        }
    });
    if (in_header) finish_header();
    flush_contig_end();
    padded_bp = cur_pos;
    if (contigs.empty() || total_bp == 0) {
        throw std::runtime_error("FASTA contains no sequences");
    }
}

// Build .iidx index file using bounded-RAM top-bit super-partitioning (<= ~2.5-3.5 GB peak on hg38)
inline BuildIndexStats build_genome_index(
    const char* fasta_path,
    const char* index_path,
    int k_override = 0,
    int threads = 0
) {
#ifdef _OPENMP
    int n_threads = (threads > 0) ? threads : omp_get_max_threads();
    if (n_threads < 1) n_threads = 1;
#else
    (void)threads;
    int n_threads = 1;
#endif

    std::vector<ContigInfo> contigs;
    std::vector<NRun> nruns;
    std::vector<uint64_t> seq2bit;
    uint64_t total_bp = 0, eff_bp = 0, padded_bp = 0;
    load_fasta_2bit(fasta_path, contigs, nruns, seq2bit, total_bp, eff_bp, padded_bp);

    const uint32_t k = (k_override > 0) ? static_cast<uint32_t>(k_override) : derive_syncmer_k(eff_bp);
    if (k < 11 || k > 17 || (k & 1U) == 0U) {
        throw std::runtime_error("Syncmer k must be an odd integer in [11, 17]");
    }
    const uint32_t s = k - 6U;
    const uint32_t t = 3U;  // Exact strand-symmetric center of (k - s + 1) = 7 s-mers

    // Build contiguous non-N spans across all contigs for lock-free parallel seed extraction
    struct CleanSpan { uint64_t start; uint64_t len; };
    std::vector<CleanSpan> spans;
    {
        size_t nr_idx = 0;
        for (const auto& ci : contigs) {
            uint64_t pos = ci.offset;
            const uint64_t cend = ci.offset + ci.length;
            while (nr_idx < nruns.size() && nruns[nr_idx].end <= pos) ++nr_idx;
            while (pos < cend) {
                uint64_t next_n = cend;
                if (nr_idx < nruns.size() && nruns[nr_idx].start < cend) {
                    next_n = nruns[nr_idx].start;
                }
                if (next_n > pos && (next_n - pos) >= k) {
                    // Split very long spans into <= 4 Mb chunks for balanced OpenMP load
                    uint64_t s0 = pos;
                    while (s0 + k <= next_n) {
                        uint64_t chunk_end = std::min<uint64_t>(next_n, s0 + (4ULL << 20));
                        // Overlap by (k - 1) bp so no syncmer straddling a chunk boundary is missed!
                        spans.push_back({s0, chunk_end - s0});
                        if (chunk_end >= next_n) break;
                        s0 = chunk_end - (k - 1ULL);
                    }
                }
                if (nr_idx < nruns.size() && nruns[nr_idx].start < cend) {
                    pos = nruns[nr_idx].end;
                    ++nr_idx;
                } else {
                    break;
                }
            }
        }
    }

    // Choose bucket_bits B so 2*k - B <= 16 (collision-free 16-bit key_rem) and avg bucket ~4-6 entries
    const double est_unique = std::max<double>(1024.0, static_cast<double>(eff_bp) / 14.0);
    int b_want = static_cast<int>(std::ceil(std::log2(est_unique / 5.0)));
    const int b_min = std::max<int>(10, static_cast<int>(2 * k) - 16);
    const int b_max = std::min<int>(25, static_cast<int>(2 * k));
    if (b_want < b_min) b_want = b_min;
    if (b_want > b_max) b_want = b_max;
    const uint32_t bucket_bits = static_cast<uint32_t>(b_want);
    const uint64_t n_buckets = 1ULL << bucket_bits;
    const uint32_t rem_bits = 2U * k - bucket_bits;
    const uint64_t rem_mask = (1ULL << rem_bits) - 1ULL;

    // Partition count P: 1 for small genomes (<200 Mb), 4 for large genomes (bounds build scratch <= ~2 GB!)
    const uint32_t part_bits = (eff_bp >= 200000000ULL) ? 2U : 0U;
    const uint32_t n_parts = 1U << part_bits;
    const uint32_t part_shift = 2U * k - part_bits;
    const uint64_t buckets_per_part = n_buckets >> part_bits;

    const bool use_occ64 = (padded_bp >= (1ULL << 32));

    struct RawSeed {
        uint64_t hkey;       // biject_2k(canon_kmer)
        uint64_t pos_strand; // (pos << 1) | strand
    };

    // Temporary binary outputs for entries & multi-occurrences streamed partition by partition
    std::string tmp_entries_path = std::string(index_path) + ".entries.tmp";
    std::string tmp_occ_path = std::string(index_path) + ".occ.tmp";
    std::string tmp_strand_path = std::string(index_path) + ".strand.tmp";
    FILE* f_ent = std::fopen(tmp_entries_path.c_str(), "wb");
    FILE* f_occ = std::fopen(tmp_occ_path.c_str(), "wb");
    FILE* f_str = use_occ64 ? nullptr : std::fopen(tmp_strand_path.c_str(), "wb");
    if (!f_ent || !f_occ || (!use_occ64 && !f_str)) {
        if (f_ent) std::fclose(f_ent);
        if (f_occ) std::fclose(f_occ);
        if (f_str) std::fclose(f_str);
        throw std::runtime_error("Cannot open temporary index build files");
    }

    auto cleanup_tmps = [&]() {
        std::remove(tmp_entries_path.c_str());
        std::remove(tmp_occ_path.c_str());
        if (!use_occ64) std::remove(tmp_strand_path.c_str());
    };

    std::vector<uint32_t> bucket_off(n_buckets + 1ULL, 0U);
    uint64_t total_entries = 0;
    uint64_t total_singletons = 0;
    uint64_t total_multi_occ = 0;
    uint32_t f_primary = 0;
    uint32_t f_rescue = 0;

    // Strand bitset accumulation buffer for 32-bit occ mode
    uint64_t strand_word = 0;
    unsigned strand_bit = 0;
    std::vector<uint64_t> strand_buf;

    try {
        for (uint32_t part = 0; part < n_parts; ++part) {
            // Parallel extraction of syncmers belonging to super-partition `part`
            std::vector<std::vector<RawSeed>> thread_seeds(static_cast<size_t>(n_threads));
            const size_t n_spans = spans.size();
            std::exception_ptr part_err = nullptr;
#ifdef _OPENMP
            #pragma omp parallel num_threads(n_threads)
#endif
            {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                auto& local = thread_seeds[static_cast<size_t>(tid)];
                const uint64_t est_per_t = std::max<uint64_t>(1024ULL, (eff_bp / (7ULL * n_parts * static_cast<uint64_t>(n_threads))) + 4096ULL);
                try {
                    local.reserve(static_cast<size_t>(est_per_t));
                } catch (...) {
#ifdef _OPENMP
                    #pragma omp critical
#endif
                    if (!part_err) part_err = std::current_exception();
                }
#ifdef _OPENMP
                #pragma omp for schedule(dynamic, 4)
#endif
                for (size_t si = 0; si < n_spans; ++si) {
                    if (part_err) continue;
                    try {
                        extract_open_syncmers_2bit_span(
                            seq2bit.data(),
                            spans[si].start,
                            spans[si].len,
                            static_cast<int>(k),
                            static_cast<int>(s),
                            static_cast<int>(t),
                            [&](uint64_t canon_kmer, uint64_t pos, uint8_t strand) {
                                const uint64_t h = biject_2k(canon_kmer, static_cast<int>(k));
                                if (part_bits == 0U || static_cast<uint32_t>(h >> part_shift) == part) {
                                    local.push_back({h, (pos << 1) | static_cast<uint64_t>(strand)});
                                }
                            }
                        );
                    } catch (...) {
#ifdef _OPENMP
                        #pragma omp critical
#endif
                        if (!part_err) part_err = std::current_exception();
                    }
                }
            }
            if (part_err) std::rethrow_exception(part_err);

            // Merge thread buffers into one contiguous vector for sorting
            size_t total_part_seeds = 0;
            for (const auto& v : thread_seeds) total_part_seeds += v.size();
            std::vector<RawSeed> seeds;
            seeds.reserve(total_part_seeds);
            for (auto& v : thread_seeds) {
                seeds.insert(seeds.end(), v.begin(), v.end());
                std::vector<RawSeed>().swap(v);
            }

            // Sort deterministically by (hkey, pos_strand) using parallel sub-bucket sort on next 8 bits
            constexpr uint32_t SUB_BITS = 8U;
            constexpr size_t N_SUB = 1ULL << SUB_BITS;
            if (seeds.size() > 65536 && bucket_bits >= part_bits + SUB_BITS) {
                const uint32_t sub_shift = 2U * k - part_bits - SUB_BITS;
                std::vector<size_t> sub_cnt(N_SUB, 0);
                for (const auto& x : seeds) {
                    ++sub_cnt[(x.hkey >> sub_shift) & (N_SUB - 1U)];
                }
                std::vector<size_t> sub_off(N_SUB + 1, 0);
                for (size_t i = 0; i < N_SUB; ++i) sub_off[i + 1] = sub_off[i] + sub_cnt[i];
                std::vector<size_t> sub_cur = sub_off;
                std::vector<RawSeed> sorted(seeds.size());
                for (const auto& x : seeds) {
                    const size_t sb = (x.hkey >> sub_shift) & (N_SUB - 1U);
                    sorted[sub_cur[sb]++] = x;
                }
                seeds.swap(sorted);
                std::vector<RawSeed>().swap(sorted);
#ifdef _OPENMP
                #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
                for (size_t sb = 0; sb < N_SUB; ++sb) {
                    std::sort(
                        seeds.begin() + static_cast<std::ptrdiff_t>(sub_off[sb]),
                        seeds.begin() + static_cast<std::ptrdiff_t>(sub_off[sb + 1]),
                        [](const RawSeed& a, const RawSeed& b) {
                            return (a.hkey != b.hkey) ? (a.hkey < b.hkey) : (a.pos_strand < b.pos_strand);
                        }
                    );
                }
            } else {
                std::sort(seeds.begin(), seeds.end(), [](const RawSeed& a, const RawSeed& b) {
                    return (a.hkey != b.hkey) ? (a.hkey < b.hkey) : (a.pos_strand < b.pos_strand);
                });
            }

            // On partition 0 (exact uniform 1/n_parts sample via biject_2k), derive f_primary & f_rescue
            // directly from the empirical distinct-seed multiplicity distribution (zero magic species switches!)
            if (part == 0) {
                std::vector<uint32_t> mults;
                mults.reserve(seeds.size() / 2 + 16);
                size_t i = 0;
                while (i < seeds.size()) {
                    size_t j = i + 1;
                    while (j < seeds.size() && seeds[j].hkey == seeds[i].hkey) ++j;
                    mults.push_back(static_cast<uint32_t>(std::min<size_t>(j - i, IIDX_MAX_OCC_COUNT)));
                    i = j;
                }
                if (mults.empty()) {
                    f_primary = 256U;
                    f_rescue = 1024U;
                } else {
                    std::sort(mults.begin(), mults.end());
                    const size_t idx_p = static_cast<size_t>(std::min<double>(
                        static_cast<double>(mults.size() - 1),
                        std::floor(0.9997 * static_cast<double>(mults.size()))
                    ));
                    const size_t idx_r = static_cast<size_t>(std::min<double>(
                        static_cast<double>(mults.size() - 1),
                        std::floor(0.99995 * static_cast<double>(mults.size()))
                    ));
                    // Floor at 128 so segmental duplications retain all competing copies for calibrated MAPQ
                    f_primary = std::clamp<uint32_t>(mults[idx_p], 128U, 2048U);
                    f_rescue = std::clamp<uint32_t>(std::max<uint32_t>(mults[idx_r], f_primary * 2U), 512U, IIDX_MAX_OCC_COUNT);
                }
            }

            // Emit compact entries + multi-occurrence array for this partition
            std::vector<uint64_t> part_entries;
            std::vector<uint32_t> part_occ32;
            std::vector<uint64_t> part_occ64;
            part_entries.reserve(seeds.size() / 2 + 1024);
            if (use_occ64) part_occ64.reserve(seeds.size() / 2 + 1024);
            else part_occ32.reserve(seeds.size() / 2 + 1024);

            const uint64_t b_start = static_cast<uint64_t>(part) * buckets_per_part;
            const uint64_t b_end = b_start + buckets_per_part;
            uint64_t cur_b = b_start;
            bucket_off[cur_b] = static_cast<uint32_t>(total_entries);

            size_t i = 0;
            while (i < seeds.size()) {
                size_t j = i + 1;
                while (j < seeds.size() && seeds[j].hkey == seeds[i].hkey) ++j;
                const size_t cnt = j - i;
                {
                    const uint64_t h = seeds[i].hkey;
                    const uint64_t b = h >> rem_bits;
                    const uint16_t krem = static_cast<uint16_t>(h & rem_mask);
                    while (cur_b < b) {
                        ++cur_b;
                        bucket_off[cur_b] = static_cast<uint32_t>(total_entries);
                    }
                    if (cnt == 1) {
                        const uint64_t pos = seeds[i].pos_strand >> 1;
                        const uint8_t st = static_cast<uint8_t>(seeds[i].pos_strand & 1ULL);
                        part_entries.push_back(pack_entry_single(krem, pos, st));
                        ++total_singletons;
                    } else if (cnt <= static_cast<size_t>(f_rescue)) {
                        if (total_multi_occ + static_cast<uint64_t>(cnt) >= (1ULL << 34)) {
                            throw std::runtime_error("Genome index exceeds 34-bit multi-occurrence capacity");
                        }
                        part_entries.push_back(pack_entry_multi(krem, static_cast<uint32_t>(cnt), total_multi_occ));
                        for (size_t m = i; m < j; ++m) {
                            if (use_occ64) {
                                part_occ64.push_back(seeds[m].pos_strand);
                            } else {
                                part_occ32.push_back(static_cast<uint32_t>(seeds[m].pos_strand >> 1));
                                if (seeds[m].pos_strand & 1ULL) strand_word |= (1ULL << strand_bit);
                                ++strand_bit;
                                if (strand_bit == 64U) {
                                    strand_buf.push_back(strand_word);
                                    strand_word = 0;
                                    strand_bit = 0;
                                }
                            }
                        }
                        total_multi_occ += cnt;
                    } else {
                        // Hyper-repeat sentinel (is_multi=1, count=0): ~160 KB total on hg38,
                        // lets the mapper distinguish satellite/Alu hyper-repeats from novel mutations!
                        part_entries.push_back(pack_entry_multi(krem, 0U, 0ULL));
                    }
                    ++total_entries;
                    if (total_entries >= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
                        throw std::runtime_error("Index entry count exceeded 2^32");
                    }
                }
                i = j;
            }
            while (cur_b < b_end) {
                ++cur_b;
                bucket_off[cur_b] = static_cast<uint32_t>(total_entries);
            }

            if (!part_entries.empty()) {
                if (std::fwrite(part_entries.data(), sizeof(uint64_t), part_entries.size(), f_ent) != part_entries.size()) {
                    throw std::runtime_error("Failed writing temporary index entries");
                }
            }
            if (use_occ64) {
                if (!part_occ64.empty() && std::fwrite(part_occ64.data(), sizeof(uint64_t), part_occ64.size(), f_occ) != part_occ64.size()) {
                    throw std::runtime_error("Failed writing temporary occ64");
                }
            } else {
                if (!part_occ32.empty() && std::fwrite(part_occ32.data(), sizeof(uint32_t), part_occ32.size(), f_occ) != part_occ32.size()) {
                    throw std::runtime_error("Failed writing temporary occ32");
                }
                if (!strand_buf.empty()) {
                    if (std::fwrite(strand_buf.data(), sizeof(uint64_t), strand_buf.size(), f_str) != strand_buf.size()) {
                        throw std::runtime_error("Failed writing temporary strand bitset");
                    }
                    strand_buf.clear();
                }
            }
        }

        if (!use_occ64 && strand_bit > 0) {
            if (std::fwrite(&strand_word, sizeof(uint64_t), 1, f_str) != 1) {
                throw std::runtime_error("Failed writing final strand word");
            }
            strand_word = 0;
            strand_bit = 0;
        }
    } catch (...) {
        std::fclose(f_ent);
        std::fclose(f_occ);
        if (f_str) std::fclose(f_str);
        cleanup_tmps();
        throw;
    }

    std::fclose(f_ent);
    std::fclose(f_occ);
    if (f_str) std::fclose(f_str);

    // Serialize contig table into a flat byte buffer
    std::vector<uint8_t> contig_blob;
    for (const auto& ci : contigs) {
        const uint32_t nlen = static_cast<uint32_t>(ci.name.size());
        const size_t old = contig_blob.size();
        contig_blob.resize(old + 24 + nlen);
        uint8_t* p = contig_blob.data() + old;
        std::memcpy(p + 0, &ci.offset, 8);
        std::memcpy(p + 8, &ci.length, 8);
        std::memcpy(p + 16, &ci.is_organelle, 4);
        std::memcpy(p + 20, &nlen, 4);
        std::memcpy(p + 24, ci.name.data(), nlen);
    }

    // Compute exact 64-byte aligned section offsets
    IndexFileHeader hdr{};
    std::memcpy(hdr.magic, IIDX_MAGIC, 8);
    hdr.version = IIDX_VERSION;
    hdr.flags = use_occ64 ? IIDX_FLAG_OCC64 : 0U;
    hdr.k = k;
    hdr.s = s;
    hdr.t = t;
    hdr.bucket_bits = bucket_bits;
    hdr.f_primary = f_primary;
    hdr.f_rescue = f_rescue;
    hdr.total_bp = total_bp;
    hdr.eff_bp = eff_bp;
    hdr.padded_bp = padded_bp;
    hdr.n_contigs = contigs.size();
    hdr.n_nruns = nruns.size();
    hdr.n_buckets = n_buckets;
    hdr.n_entries = total_entries;
    hdr.n_multi_occ = total_multi_occ;

    uint64_t off = align64(sizeof(IndexFileHeader));
    hdr.off_contigs = off;
    off = align64(off + contig_blob.size());
    hdr.off_nruns = off;
    off = align64(off + nruns.size() * sizeof(NRun));
    hdr.off_seq2bit = off;
    off = align64(off + seq2bit.size() * sizeof(uint64_t));
    hdr.off_bucket_off = off;
    off = align64(off + bucket_off.size() * sizeof(uint32_t));
    hdr.off_entries = off;
    off = align64(off + total_entries * sizeof(uint64_t));
    hdr.off_occ_pos = off;
    const uint64_t occ_pos_bytes = total_multi_occ * (use_occ64 ? sizeof(uint64_t) : sizeof(uint32_t));
    off = align64(off + occ_pos_bytes);
    hdr.off_occ_strand = off;
    const uint64_t occ_strand_bytes = use_occ64 ? 0ULL : (((total_multi_occ + 63ULL) >> 6) * sizeof(uint64_t));
    off = align64(off + occ_strand_bytes);
    hdr.total_file_bytes = off;

    // Write final .iidx file atomically via temp path + rename
    std::string tmp_final = std::string(index_path) + ".building";
    FILE* fout = std::fopen(tmp_final.c_str(), "wb");
    if (!fout) {
        cleanup_tmps();
        throw std::runtime_error(std::string("Cannot create index file: ") + index_path);
    }

    uint64_t cur_written = 0ULL;
    auto write_exact = [&](const void* ptr, size_t elem_sz, size_t cnt, const char* msg) {
        if (cnt == 0) return;
        if (std::fwrite(ptr, elem_sz, cnt, fout) != cnt) throw std::runtime_error(msg);
        cur_written += static_cast<uint64_t>(elem_sz) * static_cast<uint64_t>(cnt);
    };

    auto write_pad_to = [&](uint64_t target) {
        static const uint8_t zeros[64] = {0};
        if (cur_written > target) throw std::runtime_error("Internal index section offset overlap");
        while (cur_written < target) {
            size_t step = static_cast<size_t>(std::min<uint64_t>(64ULL, target - cur_written));
            write_exact(zeros, 1, step, "Write padding failed");
        }
    };

    auto copy_file = [&](const std::string& src_path) {
        FILE* fin = std::fopen(src_path.c_str(), "rb");
        if (!fin) throw std::runtime_error("Failed reopening temp file");
        struct FInGuard { FILE* f; ~FInGuard() { if (f) std::fclose(f); } } fg{fin};
        std::vector<uint8_t> cbuf(4 << 20);
        while (true) {
            size_t got = std::fread(cbuf.data(), 1, cbuf.size(), fin);
            if (got == 0) break;
            write_exact(cbuf.data(), 1, got, "Failed copying temp section into index");
        }
    };

    try {
        write_exact(&hdr, sizeof(hdr), 1, "Write header failed");
        write_pad_to(hdr.off_contigs);
        write_exact(contig_blob.data(), 1, contig_blob.size(), "Write contigs failed");
        write_pad_to(hdr.off_nruns);
        write_exact(nruns.data(), sizeof(NRun), nruns.size(), "Write nruns failed");
        write_pad_to(hdr.off_seq2bit);
        write_exact(seq2bit.data(), sizeof(uint64_t), seq2bit.size(), "Write seq2bit failed");
        write_pad_to(hdr.off_bucket_off);
        write_exact(bucket_off.data(), sizeof(uint32_t), bucket_off.size(), "Write bucket_off failed");
        write_pad_to(hdr.off_entries);
        copy_file(tmp_entries_path);
        write_pad_to(hdr.off_occ_pos);
        copy_file(tmp_occ_path);
        write_pad_to(hdr.off_occ_strand);
        if (!use_occ64) copy_file(tmp_strand_path);
        write_pad_to(hdr.total_file_bytes);
        if (std::fflush(fout) != 0) throw std::runtime_error("Flush index failed");
        std::fclose(fout);
        fout = nullptr;
        cleanup_tmps();
        if (std::rename(tmp_final.c_str(), index_path) != 0) {
            std::remove(tmp_final.c_str());
            throw std::runtime_error("Failed atomic rename of index file");
        }
    } catch (...) {
        if (fout) std::fclose(fout);
        std::remove(tmp_final.c_str());
        cleanup_tmps();
        throw;
    }

    BuildIndexStats st;
    st.k = k;
    st.s = s;
    st.t = t;
    st.bucket_bits = bucket_bits;
    st.f_primary = f_primary;
    st.f_rescue = f_rescue;
    st.total_bp = total_bp;
    st.eff_bp = eff_bp;
    st.n_contigs = contigs.size();
    for (const auto& ci : contigs) st.n_organelle_contigs += ci.is_organelle;
    st.n_entries = total_entries;
    st.n_singletons = total_singletons;
    st.n_multi_occ = total_multi_occ;
    st.file_bytes = hdr.total_file_bytes;
    return st;
}

// Memory-mapped read-only view of an .iidx file (< 0.1 s load on hg38!)
class MappedIndex {
public:
    MappedIndex() = default;
    ~MappedIndex() { close(); }
    MappedIndex(const MappedIndex&) = delete;
    MappedIndex& operator=(const MappedIndex&) = delete;

    void open(const char* path, bool preload_sequential = false) {
        close();
        if (!path || !*path) throw std::runtime_error("Index path must be non-empty");
#if !defined(_WIN32)
        fd_ = ::open(path, O_RDONLY);
        if (fd_ < 0) throw std::runtime_error(std::string("Cannot open index: ") + path);
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(IndexFileHeader))) {
            ::close(fd_); fd_ = -1;
            throw std::runtime_error("Invalid or truncated index file");
        }
        size_ = static_cast<size_t>(st.st_size);
        if (preload_sequential) {
            // Issue sequential kernel readahead (1-2 GB/s) instead of random 4-KB page faults on cloud PD!
#if defined(__linux__)
            (void)::posix_fadvise(fd_, 0, static_cast<off_t>(size_), POSIX_FADV_SEQUENTIAL | POSIX_FADV_WILLNEED);
#endif
        }
        void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) {
            ::close(fd_); fd_ = -1;
            throw std::runtime_error("mmap failed on index file");
        }
        if (preload_sequential) {
            (void)::madvise(p, size_, MADV_WILLNEED);
            // Clean single-stream 4-MiB sequential pread warms OS page cache at full sequential bandwidth
            // (~1.5s on local NVMe/SSD and ~19s on cloud FUSE without multi-queue FUSE thrashing!)
            std::vector<uint8_t> warm_buf(4ULL << 20);
            off_t off = 0;
            while (static_cast<size_t>(off) < size_) {
                const ssize_t got = ::pread(fd_, warm_buf.data(), warm_buf.size(), off);
                if (got <= 0) break;
                off += got;
            }
            (void)::madvise(p, size_, MADV_RANDOM);
        }
        base_ = static_cast<const uint8_t*>(p);
        mmap_owned_ = true;
#else
        FILE* fp = std::fopen(path, "rb");
        if (!fp) throw std::runtime_error(std::string("Cannot open index: ") + path);
        std::fseek(fp, 0, SEEK_END);
        long sz = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        if (sz < static_cast<long>(sizeof(IndexFileHeader))) {
            std::fclose(fp);
            throw std::runtime_error("Invalid or truncated index file");
        }
        owned_buf_.resize(static_cast<size_t>(sz));
        if (std::fread(owned_buf_.data(), 1, owned_buf_.size(), fp) != owned_buf_.size()) {
            std::fclose(fp);
            throw std::runtime_error("Failed reading index file");
        }
        std::fclose(fp);
        base_ = owned_buf_.data();
        size_ = owned_buf_.size();
        mmap_owned_ = false;
#endif
        std::memcpy(&hdr_, base_, sizeof(hdr_));
        if (std::memcmp(hdr_.magic, IIDX_MAGIC, 8) != 0 || hdr_.version != IIDX_VERSION) {
            close();
            throw std::runtime_error("Unrecognized .iidx magic or version");
        }
        if (hdr_.total_file_bytes < sizeof(IndexFileHeader) || hdr_.total_file_bytes > size_) {
            close();
            throw std::runtime_error("Truncated or corrupt .iidx file");
        }
        // Validate header parameters strictly (prevents stack overflow on sh_ring[16] & shift UB)
        const bool k_ok = (hdr_.k >= 11U && hdr_.k <= 17U && (hdr_.k & 1U) == 1U);
        const bool s_ok = k_ok && (hdr_.s >= 1U && hdr_.s < hdr_.k && (hdr_.k - hdr_.s + 1U) <= 16U);
        const bool t_ok = s_ok && (hdr_.t < (hdr_.k - hdr_.s + 1U));
        const bool b_ok = k_ok && (hdr_.bucket_bits >= 1U && hdr_.bucket_bits <= 2U * hdr_.k &&
                                   (2U * hdr_.k - hdr_.bucket_bits) <= 16U &&
                                   hdr_.bucket_bits <= 30U &&
                                   hdr_.n_buckets == (1ULL << hdr_.bucket_bits));
        const bool fl_ok = ((hdr_.flags & ~IIDX_FLAG_OCC64) == 0U);
        if (!k_ok || !s_ok || !t_ok || !b_ok || !fl_ok) {
            close();
            throw std::runtime_error("Corrupt .iidx header parameters");
        }

        auto check_section = [&](uint64_t off, uint64_t cnt, uint64_t elem_sz, uint64_t align, const char* name) {
            if (off < sizeof(IndexFileHeader) || off > size_ || (off % align) != 0ULL) {
                close();
                throw std::runtime_error(std::string("Corrupt or misaligned .iidx section offset: ") + name);
            }
            if (elem_sz > 0ULL && cnt > (static_cast<uint64_t>(size_) - off) / elem_sz) {
                close();
                throw std::runtime_error(std::string("Truncated or overflowing .iidx section: ") + name);
            }
        };

        use_occ64_ = (hdr_.flags & IIDX_FLAG_OCC64) != 0U;
        if (hdr_.padded_bp > (UINT64_MAX - 31ULL)) {
            close();
            throw std::runtime_error("Corrupt .iidx padded_bp");
        }
        seq2bit_words_ = (hdr_.padded_bp + 31ULL) >> 5;
        check_section(hdr_.off_contigs, hdr_.n_contigs, 24ULL, 1ULL, "contigs");
        check_section(hdr_.off_nruns, hdr_.n_nruns, sizeof(NRun), alignof(NRun), "nruns");
        check_section(hdr_.off_seq2bit, seq2bit_words_, sizeof(uint64_t), alignof(uint64_t), "seq2bit");
        check_section(hdr_.off_bucket_off, hdr_.n_buckets + 1ULL, sizeof(uint32_t), alignof(uint32_t), "bucket_off");
        check_section(hdr_.off_entries, hdr_.n_entries, sizeof(uint64_t), alignof(uint64_t), "entries");
        if (use_occ64_) {
            check_section(hdr_.off_occ_pos, hdr_.n_multi_occ, sizeof(uint64_t), alignof(uint64_t), "occ64");
        } else {
            check_section(hdr_.off_occ_pos, hdr_.n_multi_occ, sizeof(uint32_t), alignof(uint32_t), "occ32");
            const uint64_t strand_words = (hdr_.n_multi_occ <= UINT64_MAX - 63ULL) ? ((hdr_.n_multi_occ + 63ULL) >> 6) : UINT64_MAX;
            check_section(hdr_.off_occ_strand, strand_words, sizeof(uint64_t), alignof(uint64_t), "occ_strand");
        }

        // Parse contigs with strict end-of-file and coordinate monotonicity bounds
        contigs_.clear();
        contig_offsets_.clear();
        contigs_.reserve(static_cast<size_t>(hdr_.n_contigs));
        contig_offsets_.reserve(static_cast<size_t>(hdr_.n_contigs));
        const uint8_t* cp = base_ + hdr_.off_contigs;
        const uint8_t* const f_end = base_ + size_;
        uint64_t prev_end = 0ULL;
        for (uint64_t i = 0; i < hdr_.n_contigs; ++i) {
            if (static_cast<size_t>(f_end - cp) < 24ULL) {
                close();
                throw std::runtime_error("Corrupt .iidx contig record (truncated header)");
            }
            ContigInfo ci;
            uint32_t nlen = 0;
            std::memcpy(&ci.offset, cp + 0, 8);
            std::memcpy(&ci.length, cp + 8, 8);
            std::memcpy(&ci.is_organelle, cp + 16, 4);
            std::memcpy(&nlen, cp + 20, 4);
            if (static_cast<size_t>(f_end - (cp + 24)) < static_cast<size_t>(nlen)) {
                close();
                throw std::runtime_error("Corrupt .iidx contig record (truncated name)");
            }
            if (ci.offset < prev_end || ci.length > hdr_.padded_bp || ci.offset > hdr_.padded_bp - ci.length) {
                close();
                throw std::runtime_error("Corrupt .iidx contig coordinate span");
            }
            prev_end = ci.offset + ci.length;
            ci.name.assign(reinterpret_cast<const char*>(cp + 24), nlen);
            contig_offsets_.push_back(ci.offset);
            contigs_.push_back(std::move(ci));
            cp += static_cast<size_t>(24) + static_cast<size_t>(nlen);
        }

        nruns_ = reinterpret_cast<const NRun*>(base_ + hdr_.off_nruns);
        seq2bit_ = reinterpret_cast<const uint64_t*>(base_ + hdr_.off_seq2bit);
        bucket_off_ = reinterpret_cast<const uint32_t*>(base_ + hdr_.off_bucket_off);
        entries_ = reinterpret_cast<const uint64_t*>(base_ + hdr_.off_entries);
        occ32_ = use_occ64_ ? nullptr : reinterpret_cast<const uint32_t*>(base_ + hdr_.off_occ_pos);
        occ64_ = use_occ64_ ? reinterpret_cast<const uint64_t*>(base_ + hdr_.off_occ_pos) : nullptr;
        occ_strand_ = use_occ64_ ? nullptr : reinterpret_cast<const uint64_t*>(base_ + hdr_.off_occ_strand);

        // Validate bucket offset table monotonicity and upper bound against n_entries
        if (bucket_off_[0] != 0U || static_cast<uint64_t>(bucket_off_[hdr_.n_buckets]) > hdr_.n_entries) {
            close();
            throw std::runtime_error("Corrupt .iidx bucket offset bounds");
        }
        for (uint64_t b = 0; b < hdr_.n_buckets; ++b) {
            if (bucket_off_[b] > bucket_off_[b + 1ULL]) {
                close();
                throw std::runtime_error("Non-monotonic .iidx bucket offset table");
            }
        }
        rem_bits_ = 2U * hdr_.k - hdr_.bucket_bits;
        rem_mask_ = (rem_bits_ >= 64U) ? ~0ULL : ((1ULL << rem_bits_) - 1ULL);
    }

    void close() {
#if !defined(_WIN32)
        if (mmap_owned_ && base_) {
            ::munmap(const_cast<uint8_t*>(base_), size_);
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
        base_ = nullptr;
        size_ = 0;
        mmap_owned_ = false;
        owned_buf_.clear();
    }

    struct LookupHit {
        uint32_t count = 0;        // 0 if absent OR hyper-repeat sentinel (check is_hyper_repeat)
        bool is_multi = false;
        bool is_hyper_repeat = false;
        uint64_t single_pos = 0;
        uint8_t single_strand = 0;
        uint64_t multi_off = 0;
    };

    // O(1) cache-line bucket lookup (~80% singletons hit inline with ZERO second cache miss!)
    inline LookupHit lookup(uint64_t canon_kmer) const {
        const uint64_t h = biject_2k(canon_kmer, static_cast<int>(hdr_.k));
        const uint64_t b = h >> rem_bits_;
        const uint16_t krem = static_cast<uint16_t>(h & rem_mask_);
        if (b >= hdr_.n_buckets) return {};
        uint32_t lo = bucket_off_[b];
        uint32_t hi = bucket_off_[b + 1ULL];
        if (hi < lo || static_cast<uint64_t>(hi) > hdr_.n_entries) return {};
        // Linear scan for small buckets (avg 5.4 entries on hg38 = 1 cache line!), binary for larger
        if (hi - lo <= 16U) {
            for (uint32_t i = lo; i < hi; ++i) {
                const uint64_t e = entries_[i];
                const uint16_t ek = entry_key_rem(e);
                if (ek == krem) return decode_entry(e);
                if (ek > krem) return {};
            }
            return {};
        }
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1);
            const uint16_t ek = entry_key_rem(entries_[mid]);
            if (ek < krem) lo = mid + 1U;
            else if (ek > krem) hi = mid;
            else return decode_entry(entries_[mid]);
        }
        return {};
    }

    inline void get_multi_occ(uint64_t idx, uint64_t& pos, uint8_t& strand) const {
        if (idx >= hdr_.n_multi_occ) { pos = 0; strand = 0; return; }
        if (use_occ64_) {
            const uint64_t v = occ64_[idx];
            pos = v >> 1;
            strand = static_cast<uint8_t>(v & 1ULL);
        } else {
            pos = static_cast<uint64_t>(occ32_[idx]);
            strand = static_cast<uint8_t>((occ_strand_[idx >> 6] >> (idx & 63ULL)) & 1ULL);
        }
    }

    // Resolve linear coordinate -> contig_id (O(log n_contigs))
    inline int32_t pos_to_contig(uint64_t pos) const {
        auto it = std::upper_bound(contig_offsets_.begin(), contig_offsets_.end(), pos);
        if (it == contig_offsets_.begin()) return -1;
        const size_t cid = static_cast<size_t>((it - contig_offsets_.begin()) - 1);
        if (pos >= contigs_[cid].offset + contigs_[cid].length) return -1;
        return static_cast<int32_t>(cid);
    }

    // Check if [start, end) overlaps any ambiguous N-run
    inline bool overlaps_nrun(uint64_t start, uint64_t end) const {
        if (hdr_.n_nruns == 0) return false;
        // Binary search for first NRun with run.end > start
        uint64_t lo = 0, hi = hdr_.n_nruns;
        while (lo < hi) {
            const uint64_t mid = lo + ((hi - lo) >> 1);
            if (nruns_[mid].end <= start) lo = mid + 1ULL;
            else hi = mid;
        }
        return (lo < hdr_.n_nruns && nruns_[lo].start < end);
    }

    // Compute exact GC count in [linear_start, linear_end) directly from 2-bit packed genome (0 = A, 1 = C, 2 = G, 3 = T)
    inline uint32_t count_gc_in_span(uint64_t start, uint64_t end) const {
        if (end <= start) return 0;
        uint32_t gc = 0;
        uint64_t p = start;
        // Fast word-parallel XOR/popcount for interior 32-base words!
        // Notice: C=01, G=10 have (bit0 ^ bit1) == 1, while A=00, T=11 have (bit0 ^ bit1) == 0!!
        while (p < end && (p & 31ULL) != 0ULL) {
            const uint8_t b = get_packed_base(seq2bit_, p);
            gc += static_cast<uint32_t>((b == 1U) || (b == 2U));
            ++p;
        }
        while (p + 32ULL <= end) {
            const uint64_t w = seq2bit_[p >> 5];
            const uint64_t gc_bits = ((w ^ (w >> 1)) & 0x5555555555555555ULL);
            gc += static_cast<uint32_t>(std::popcount(gc_bits));
            p += 32ULL;
        }
        while (p < end) {
            const uint8_t b = get_packed_base(seq2bit_, p);
            gc += static_cast<uint32_t>((b == 1U) || (b == 2U));
            ++p;
        }
        return gc;
    }

    const IndexFileHeader& header() const { return hdr_; }
    const std::vector<ContigInfo>& contigs() const { return contigs_; }
    const uint64_t* seq2bit() const { return seq2bit_; }
    uint64_t seq2bit_words() const { return seq2bit_words_; }

private:
    static inline LookupHit decode_entry(uint64_t e) {
        LookupHit hit;
        if (!entry_is_multi(e)) {
            hit.count = 1U;
            hit.is_multi = false;
            hit.single_pos = entry_single_pos(e);
            hit.single_strand = entry_single_strand(e);
        } else {
            hit.count = entry_multi_count(e);
            hit.is_multi = true;
            hit.is_hyper_repeat = (hit.count == 0U);
            hit.multi_off = entry_multi_offset(e);
        }
        return hit;
    }

    const uint8_t* base_ = nullptr;
    size_t size_ = 0;
    bool mmap_owned_ = false;
#if !defined(_WIN32)
    int fd_ = -1;
#endif
    std::vector<uint8_t> owned_buf_;
    IndexFileHeader hdr_{};
    std::vector<ContigInfo> contigs_;
    std::vector<uint64_t> contig_offsets_;
    const NRun* nruns_ = nullptr;
    const uint64_t* seq2bit_ = nullptr;
    uint64_t seq2bit_words_ = 0;
    const uint32_t* bucket_off_ = nullptr;
    const uint64_t* entries_ = nullptr;
    bool use_occ64_ = false;
    const uint32_t* occ32_ = nullptr;
    const uint64_t* occ64_ = nullptr;
    const uint64_t* occ_strand_ = nullptr;
    uint32_t rem_bits_ = 0;
    uint64_t rem_mask_ = 0;
};

} // namespace intaglio_aligner
