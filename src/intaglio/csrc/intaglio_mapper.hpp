// INTAGLIO native C++20/OpenMP paired-end ATAC-seq aligner, short-NFR overlap/adapter trimmer,
// bit-parallel Myers semi-global aligner, Bayesian MAPQ, Tn5 +4/-5 shift, deterministic
// coordinate-bucket PCR deduplication, and native parallel BGZF fragments.tsv.gz writer.
// Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. MIT License.
#pragma once

#include "intaglio_index.hpp"
#include "intaglio_barcode.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <array>
#include <atomic>
#include <bit>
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
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef INTAGLIO_NO_ZLIB
#include <zlib.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace intaglio_aligner {

// ============================================================================
// 1. Streaming FASTQ reader (handles plain .fastq, .fastq.gz, and BGZF)
// ============================================================================
struct FastqRecord {
    std::string seq;
    std::string qual;
};

class FastqReader {
public:
    explicit FastqReader(const std::vector<std::string>& paths) : paths_(paths) {}
    ~FastqReader() { close_current(); }
    FastqReader(const FastqReader&) = delete;
    FastqReader& operator=(const FastqReader&) = delete;

    bool next_record(FastqRecord& rec) {
        while (true) {
            if (!is_open_) {
                if (file_idx_ >= paths_.size()) return false;
                open_next();
            }
            if (!read_line(line_hdr_)) {
                close_current();
                continue;
            }
            if (line_hdr_.empty()) continue;
            if (!read_line(rec.seq) || !read_line(line_plus_) || !read_line(rec.qual)) {
                close_current();
                throw std::runtime_error("Truncated FASTQ record");
            }
            return true;
        }
    }

    size_t read_batch(std::vector<FastqRecord>& out, size_t max_records) {
        out.clear();
        if (out.capacity() < max_records) out.reserve(max_records);
        FastqRecord rec;
        while (out.size() < max_records && next_record(rec)) {
            out.push_back(std::move(rec));
        }
        return out.size();
    }

private:
    static constexpr size_t BUF_SIZE = 1 << 20;  // 1 MiB read buffer

    void open_next() {
        const std::string& p = paths_[file_idx_++];
#ifndef INTAGLIO_NO_ZLIB
        gz_ = gzopen(p.c_str(), "rb");
        if (!gz_) throw std::runtime_error(std::string("Cannot open FASTQ: ") + p);
        gzbuffer(gz_, 1 << 20);
#else
        fp_ = std::fopen(p.c_str(), "rb");
        if (!fp_) throw std::runtime_error(std::string("Cannot open FASTQ: ") + p);
        uint8_t magic2[2] = {0, 0};
        const size_t mgot = std::fread(magic2, 1, 2, fp_);
        if (mgot >= 2 && magic2[0] == 0x1FU && magic2[1] == 0x8BU) {
            std::fclose(fp_);
            fp_ = nullptr;
            throw std::runtime_error(std::string("INTAGLIO was compiled without zlib; cannot read gzip-compressed FASTQ: ") + p);
        }
        std::rewind(fp_);
#endif
        buf_.resize(BUF_SIZE);
        buf_pos_ = 0;
        buf_len_ = 0;
        is_open_ = true;
    }

    void close_current() {
        if (!is_open_) return;
#ifndef INTAGLIO_NO_ZLIB
        if (gz_) { gzclose(gz_); gz_ = nullptr; }
#else
        if (fp_) { std::fclose(fp_); fp_ = nullptr; }
#endif
        is_open_ = false;
    }

    bool refill() {
#ifndef INTAGLIO_NO_ZLIB
        int got = gzread(gz_, buf_.data(), static_cast<unsigned>(buf_.size()));
        if (got < 0) throw std::runtime_error("Gzip/IO error reading FASTQ");
        buf_pos_ = 0;
        buf_len_ = static_cast<size_t>(got);
        return got > 0;
#else
        size_t got = std::fread(buf_.data(), 1, buf_.size(), fp_);
        buf_pos_ = 0;
        buf_len_ = got;
        return got > 0;
#endif
    }

    bool read_line(std::string& out) {
        out.clear();
        while (true) {
            if (buf_pos_ >= buf_len_) {
                if (!refill()) return !out.empty();
            }
            const char* start = buf_.data() + buf_pos_;
            const size_t avail = buf_len_ - buf_pos_;
            const void* nl = std::memchr(start, '\n', avail);
            if (nl) {
                const size_t chunk = static_cast<const char*>(nl) - start;
                out.append(start, chunk);
                buf_pos_ += chunk + 1;
                if (!out.empty() && out.back() == '\r') out.pop_back();
                return true;
            }
            out.append(start, avail);
            buf_pos_ = buf_len_;
        }
    }

    std::vector<std::string> paths_;
    size_t file_idx_ = 0;
    bool is_open_ = false;
#ifndef INTAGLIO_NO_ZLIB
    gzFile gz_ = nullptr;
#else
    FILE* fp_ = nullptr;
#endif
    std::vector<char> buf_;
    size_t buf_pos_ = 0;
    size_t buf_len_ = 0;
    std::string line_hdr_;
    std::string line_plus_;
};

// ============================================================================
// 2. Bit-Parallel Short-NFR Dovetail Overlap & Nextera ME Adapter Trimmer
// ============================================================================
static constexpr char NEXTERA_ME[20] = "CTGTCTCTTATACACATCT";

inline char comp_base(char c) {
    switch (c) {
        case 'A': case 'a': return 'T';
        case 'C': case 'c': return 'G';
        case 'G': case 'g': return 'C';
        case 'T': case 't': return 'A';
        default: return 'N';
    }
}

inline int match_nextera_prefix(const char* s, int avail) {
    const int check = std::min(avail, 12);
    if (check < 4) return 0;
    int mm = 0;
    for (int i = 0; i < check; ++i) {
        const char c = static_cast<char>(std::toupper(static_cast<unsigned char>(s[i])));
        if (c != NEXTERA_ME[i]) ++mm;
    }
    const int max_mm = std::max(1, check / 4);
    return (mm <= max_mm) ? 1 : 0;
}

// Find 3' Nextera ME adapter occurrence (>= 10 bp match with <= 1 mismatch)
inline int find_nextera_3p(const char* s, int len) {
    if (len < 22) return len;
    // Quick 6-mer filter on "CTGTCT" allowing 1 mismatch at pos 0..5
    for (int pos = 18; pos <= len - 10; ++pos) {
        const int cmp_len = std::min(14, len - pos);
        int mm = 0;
        for (int j = 0; j < cmp_len; ++j) {
            const char c = static_cast<char>(std::toupper(static_cast<unsigned char>(s[pos + j])));
            if (c != NEXTERA_ME[j]) {
                if (++mm > 1) break;
            }
        }
        if (mm <= 1) return pos;
    }
    return len;
}

// Symmetric short-NFR overlap + Nextera read-through trimmer (< 40 ns/pair).
// Modifies len1 and len2 in-place to the trimmed genomic insert lengths.
// Single shared effective per-base sequencing/divergence rate across dovetail trimming, max_ed, and MAPQ log-odds
static constexpr double ALIGNER_EPS_EFF = 0.04;

inline void trim_short_nfr_pair(const char* r1, int& len1, const char* r2, int& len2) {
    const int min_l = std::min(len1, len2);
    if (min_l < 20) return;

    // Pack R1 and RC(R2) prefix into 2-bit LSB-first words (up to 160 bp fast path)
    // Dovetail overlap of length d means R1[0..d) == rc(R2[0..d)).
    // Check d from min_l - 1 down to 20 (skip d == min_l since full-length has no adapter tail).
    // Fast pre-check: check Nextera prefix or exact 8-bp end match to avoid O(L^2) work on normal long fragments!
    const int max_d = min_l - 1;
    // Notice: if true fragment length is d < min_l, then BOTH:
    //   R1[0..3] == rc(R2[d-4..d)) AND R1[d-4..d) == rc(R2[0..3])!
    // Encoding R2[0..7] RC once lets us filter candidate d in O(L) with a single 16-bit integer compare!
    uint16_t r2_head_rc8 = 0;
    bool r2_head_ok = true;
    for (int i = 0; i < 8; ++i) {
        const int8_t b = ascii_to_2bit(static_cast<uint8_t>(r2[7 - i]));
        if (b < 0) { r2_head_ok = false; break; }
        r2_head_rc8 = static_cast<uint16_t>((r2_head_rc8 << 2) | (3 - b));
    }

    uint16_t r1_head_rc8 = 0;
    bool r1_head_ok = true;
    for (int i = 0; i < 8; ++i) {
        const int8_t b = ascii_to_2bit(static_cast<uint8_t>(r1[7 - i]));
        if (b < 0) { r1_head_ok = false; break; }
        r1_head_rc8 = static_cast<uint16_t>((r1_head_rc8 << 2) | (3 - b));
    }

    // Build rolling 8-mer codes on R1 and R2 to find candidate overlap lengths d in O(L)
    // Derived 1-sigma Binomial(d, ALIGNER_EPS_EFF) mismatch budget
    auto verify_dovetail = [&](int d) -> bool {
        const double mu = static_cast<double>(d) * ALIGNER_EPS_EFF;
        const int max_mm = std::max(1, static_cast<int>(std::floor(mu + std::sqrt(mu * (1.0 - ALIGNER_EPS_EFF)))));
        int mm = 0;
        for (int i = 0; i < d; ++i) {
            const char c1 = static_cast<char>(std::toupper(static_cast<unsigned char>(r1[i])));
            const char c2 = comp_base(r2[d - 1 - i]);
            if (c1 != c2) {
                if (++mm > max_mm) return false;
            }
        }
        const int tail1 = len1 - d;
        const int tail2 = len2 - d;
        const bool ad1 = (tail1 >= 4) && match_nextera_prefix(r1 + d, tail1);
        const bool ad2 = (tail2 >= 4) && match_nextera_prefix(r2 + d, tail2);
        if (ad1 || ad2) return true;
        // Adapter-free exact/1-mm dovetail for synthetic or non-Nextera short fragments
        if (d >= 26 && mm <= 1) return true;
        return false;
    };

    if (r2_head_ok) {
        uint16_t w = 0;
        int run = 0;
        for (int i = 0; i < max_d; ++i) {
            const int8_t b = ascii_to_2bit(static_cast<uint8_t>(r1[i]));
            if (b < 0) { run = 0; w = 0; continue; }
            w = static_cast<uint16_t>((w << 2) | b);
            if (++run >= 8) {
                const int d = i + 1;  // R1[d-8..d) matches rc(R2[0..8))
                if (d >= 20 && d <= max_d && w == r2_head_rc8) {
                    if (verify_dovetail(d)) {
                        len1 = d;
                        len2 = d;
                        return;
                    }
                }
            }
        }
    }
    if (r1_head_ok) {
        uint16_t w = 0;
        int run = 0;
        for (int i = 0; i < max_d; ++i) {
            const int8_t b = ascii_to_2bit(static_cast<uint8_t>(r2[i]));
            if (b < 0) { run = 0; w = 0; continue; }
            w = static_cast<uint16_t>((w << 2) | b);
            if (++run >= 8) {
                const int d = i + 1;  // R2[d-8..d) matches rc(R1[0..8))
                if (d >= 20 && d <= max_d && w == r1_head_rc8) {
                    if (verify_dovetail(d)) {
                        len1 = d;
                        len2 = d;
                        return;
                    }
                }
            }
        }
    }

    // Fallback: independent 3' Nextera ME suffix check on each mate (catches cases with 1 error in the 8-bp head)
    const int t1 = find_nextera_3p(r1, len1);
    const int t2 = find_nextera_3p(r2, len2);
    if (t1 < len1 && t2 < len2 && std::abs(t1 - t2) <= 2) {
        const int d = std::min(t1, t2);
        if (d >= 20 && verify_dovetail(d)) {
            len1 = d;
            len2 = d;
            return;
        }
    }
    if (t1 < len1 && t1 >= 20) len1 = t1;
    if (t2 < len2 && t2 >= 20) len2 = t2;
}

// ============================================================================
// 3. 2-Bit Fast-Path Gapless Verifier & Portable Multi-Word Myers Edit Distance
// ============================================================================
struct PackedQuery {
    static constexpr int MAX_WORDS = 8;  // up to 256 bp fast path
    int len = 0;
    int n_words = 0;
    uint64_t seq2[MAX_WORDS] = {};       // LSB-first 2-bit bases (matches seq2bit!)
    uint64_t nmask[MAX_WORDS] = {};      // 1 at even bit (2*i) where base i is N
    std::string ascii;                   // uppercase A/C/G/T/N
};

inline void pack_query(const char* s, int len, bool rc, PackedQuery& pq) {
    pq.len = len;
    pq.ascii.resize(static_cast<size_t>(len));
    pq.n_words = (len <= PackedQuery::MAX_WORDS * 32) ? ((len + 31) >> 5) : 0;
    for (int w = 0; w < pq.n_words; ++w) { pq.seq2[w] = 0; pq.nmask[w] = 0; }
    static constexpr char BASES[4] = {'A', 'C', 'G', 'T'};
    for (int i = 0; i < len; ++i) {
        const char raw = rc ? s[len - 1 - i] : s[i];
        const int8_t b = ascii_to_2bit(static_cast<uint8_t>(raw));
        if (b < 0) {
            pq.ascii[static_cast<size_t>(i)] = 'N';
            if (pq.n_words > 0) {
                pq.nmask[i >> 5] |= (1ULL << ((i & 31) << 1));
            }
        } else {
            const uint8_t ub = rc ? static_cast<uint8_t>(3 - b) : static_cast<uint8_t>(b);
            pq.ascii[static_cast<size_t>(i)] = BASES[ub];
            if (pq.n_words > 0) {
                pq.seq2[i >> 5] |= (static_cast<uint64_t>(ub) << ((i & 31) << 1));
            }
        }
    }
}

// Ultra-fast gapless mismatch count directly against 2-bit packed genome (~6-12 ns for 50-100 bp!)
inline int count_gapless_mm_2bit(
    const MappedIndex& idx,
    const PackedQuery& pq,
    uint64_t ref_start,
    int max_mm
) {
    if (pq.n_words > 0) {
        const uint64_t* seq2bit = idx.seq2bit();
        const uint64_t n_ref_words = idx.seq2bit_words();
        int mm = 0;
        for (int w = 0; w < pq.n_words; ++w) {
            const int rem = pq.len - (w << 5);
            const uint64_t refw = extract_packed_u64_lsb(seq2bit, ref_start + static_cast<uint64_t>(w << 5), n_ref_words);
            uint64_t diff = pq.seq2[w] ^ refw;
            uint64_t mm_bits = ((diff | (diff >> 1)) & 0x5555555555555555ULL) | pq.nmask[w];
            if (rem < 32) {
                mm_bits &= ((1ULL << (2 * rem)) - 1ULL);
            }
            mm += static_cast<int>(std::popcount(mm_bits));
            if (mm > max_mm) return mm;
        }
        return mm;
    }
    // Fallback for reads > 256 bp
    int mm = 0;
    const uint64_t* seq2bit = idx.seq2bit();
    for (int i = 0; i < pq.len; ++i) {
        const int8_t qb = ascii_to_2bit(static_cast<uint8_t>(pq.ascii[static_cast<size_t>(i)]));
        if (qb < 0 || static_cast<uint8_t>(qb) != get_packed_base(seq2bit, ref_start + static_cast<uint64_t>(i))) {
            if (++mm > max_mm) return mm;
        }
    }
    return mm;
}

// Portable 64-bit single-word & multi-word Myers semi-global edit-distance aligner.
// Finds min edit distance of query Q[0..m-1] aligned semi-globally inside ref[t_start .. t_start+t_len).
// Returns best edit distance and sets best_end_rel (exclusive end offset in [1..t_len]).
struct MyersResult {
    int ed = 999999;
    int start_rel = 0;  // 0-based inclusive start relative to t_start
    int end_rel = 0;    // 0-based exclusive end relative to t_start
};

inline void myers_scan_forward_1w(
    const char* q, int m,
    const uint64_t* seq2bit, uint64_t t_start, int t_len,
    bool reverse_q, bool reverse_t,
    int& best_ed, int& best_end_inclusive
) {
    uint64_t peq[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    for (int i = 0; i < m; ++i) {
        const char ch = reverse_q ? q[m - 1 - i] : q[i];
        const int8_t b = ascii_to_2bit(static_cast<uint8_t>(ch));
        if (b >= 0) peq[static_cast<size_t>(b)] |= (1ULL << i);
    }
    const uint64_t high_bit = 1ULL << (m - 1);
    uint64_t pv = ~0ULL;
    uint64_t mv = 0ULL;
    int score = m;
    best_ed = m;
    best_end_inclusive = m - 1;

    for (int j = 0; j < t_len; ++j) {
        const uint64_t rpos = reverse_t ? (t_start + static_cast<uint64_t>(t_len - 1 - j)) : (t_start + static_cast<uint64_t>(j));
        const uint8_t rb = get_packed_base(seq2bit, rpos);
        const uint64_t eq = peq[rb];
        const uint64_t xv = eq | mv;
        const uint64_t xh = (((eq & pv) + pv) ^ pv) | eq;
        uint64_t ph = mv | ~(xh | pv);
        uint64_t mh = pv & xh;
        if (ph & high_bit) ++score;
        else if (mh & high_bit) --score;
        ph <<= 1;
        mh <<= 1;
        pv = mh | ~(xv | ph);
        mv = ph & xv;
        if (score < best_ed) {
            best_ed = score;
            best_end_inclusive = j;
        }
    }
}

inline void myers_scan_forward_mw(
    const char* q, int m,
    const uint64_t* seq2bit, uint64_t t_start, int t_len,
    bool reverse_q, bool reverse_t,
    int& best_ed, int& best_end_inclusive
) {
    static constexpr int MAX_MW = 16;  // up to 1024 bp reads!
    const int n_w = (m + 63) >> 6;
    if (n_w > MAX_MW) { best_ed = m; best_end_inclusive = m - 1; return; }
    uint64_t peq[4][MAX_MW] = {};
    for (int i = 0; i < m; ++i) {
        const char ch = reverse_q ? q[m - 1 - i] : q[i];
        const int8_t b = ascii_to_2bit(static_cast<uint8_t>(ch));
        if (b >= 0) peq[static_cast<size_t>(b)][i >> 6] |= (1ULL << (i & 63));
    }
    uint64_t pv[MAX_MW], mv[MAX_MW];
    for (int w = 0; w < n_w; ++w) { pv[w] = ~0ULL; mv[w] = 0ULL; }
    const int last_w = n_w - 1;
    const uint64_t high_bit = 1ULL << ((m - 1) & 63);
    int score = m;
    best_ed = m;
    best_end_inclusive = m - 1;

    for (int j = 0; j < t_len; ++j) {
        const uint64_t rpos = reverse_t ? (t_start + static_cast<uint64_t>(t_len - 1 - j)) : (t_start + static_cast<uint64_t>(j));
        const uint8_t rb = get_packed_base(seq2bit, rpos);
        uint64_t ph_in = 0ULL, mh_in = 0ULL;
        uint64_t add_carry = 0ULL;
        for (int w = 0; w < n_w; ++w) {
            const uint64_t eq = peq[rb][w];
            const uint64_t pvw = pv[w];
            const uint64_t mvw = mv[w];
            const uint64_t xv = eq | mvw;
            const uint64_t eq_or_mh = eq | mh_in;
            const uint64_t a = eq_or_mh & pvw;
            const uint64_t sum1 = a + pvw;
            const uint64_t c1 = (sum1 < a) ? 1ULL : 0ULL;
            const uint64_t sum2 = sum1 + add_carry;
            const uint64_t c2 = (sum2 < sum1) ? 1ULL : 0ULL;
            add_carry = c1 | c2;
            const uint64_t xh = (sum2 ^ pvw) | eq_or_mh;
            uint64_t ph = mvw | ~(xh | pvw);
            uint64_t mh = pvw & xh;
            if (w == last_w) {
                if (ph & high_bit) ++score;
                else if (mh & high_bit) --score;
            }
            const uint64_t ph_out = ph >> 63;
            const uint64_t mh_out = mh >> 63;
            ph = (ph << 1) | ph_in;
            mh = (mh << 1) | mh_in;
            pv[w] = mh | ~(xv | ph);
            mv[w] = ph & xv;
            ph_in = ph_out;
            mh_in = mh_out;
        }
        if (score < best_ed) {
            best_ed = score;
            best_end_inclusive = j;
        }
    }
}

inline MyersResult align_semiglobal_myers(
    const MappedIndex& idx,
    const PackedQuery& pq,
    uint64_t contig_start,
    uint64_t contig_end,
    uint64_t approx_start,
    int max_ed
) {
    MyersResult res;
    const int m = pq.len;
    if (m <= 0) return res;

    // 1. Ultra-fast gapless 2-bit XOR/popcount fast path!
    if (approx_start >= contig_start && approx_start + static_cast<uint64_t>(m) <= contig_end &&
        !idx.overlaps_nrun(approx_start, approx_start + static_cast<uint64_t>(m))) {
        const int fast_cap = std::min(max_ed, std::max(2, m / 25));
        const int mm = count_gapless_mm_2bit(idx, pq, approx_start, fast_cap);
        if (mm <= fast_cap) {
            res.ed = mm;
            res.start_rel = 0;
            res.end_rel = m;
            return res;
        }
    }

    // 2. Banded Myers semi-global forward scan
    const int band = std::max(8, std::min(24, max_ed + 4));
    const uint64_t t_start = (approx_start > contig_start + static_cast<uint64_t>(band))
        ? (approx_start - static_cast<uint64_t>(band))
        : contig_start;
    const uint64_t t_end = std::min<uint64_t>(contig_end, approx_start + static_cast<uint64_t>(m + band));
    if (t_end <= t_start || static_cast<int>(t_end - t_start) < std::max(1, m - max_ed)) {
        return res;
    }
    const int t_len = static_cast<int>(t_end - t_start);
    int best_ed = m;
    int best_end_inc = m - 1;
    if (m <= 64) {
        myers_scan_forward_1w(pq.ascii.data(), m, idx.seq2bit(), t_start, t_len, false, false, best_ed, best_end_inc);
    } else {
        myers_scan_forward_mw(pq.ascii.data(), m, idx.seq2bit(), t_start, t_len, false, false, best_ed, best_end_inc);
    }
    if (best_ed > max_ed) {
        res.ed = best_ed;
        return res;
    }

    // Check N-runs inside the winning slice: any N in reference counts as mismatch (avoid aligning into poly-N gap!)
    const uint64_t win_end = t_start + static_cast<uint64_t>(best_end_inc + 1);
    const uint64_t rev_span = std::min<uint64_t>(win_end - contig_start, static_cast<uint64_t>(m + best_ed));
    const uint64_t rev_start = win_end - rev_span;
    if (idx.overlaps_nrun(rev_start, win_end)) {
        // Reject alignments overlapping reference N-gaps (> max_ed Ns or boundary gap)
        return res;
    }

    // 3. Reverse Myers pass from win_end to recover EXACT 5' alignment start coordinate!
    int rev_ed = m;
    int rev_end_inc = m - 1;
    if (best_ed == 0) {
        rev_ed = 0;
        rev_end_inc = m - 1;
    } else if (m <= 64) {
        myers_scan_forward_1w(pq.ascii.data(), m, idx.seq2bit(), rev_start, static_cast<int>(rev_span), true, true, rev_ed, rev_end_inc);
    } else {
        myers_scan_forward_mw(pq.ascii.data(), m, idx.seq2bit(), rev_start, static_cast<int>(rev_span), true, true, rev_ed, rev_end_inc);
    }
    const uint64_t exact_start = win_end - static_cast<uint64_t>(rev_end_inc + 1);

    res.ed = best_ed;
    res.start_rel = static_cast<int>(static_cast<int64_t>(exact_start) - static_cast<int64_t>(approx_start));
    res.end_rel = static_cast<int>(static_cast<int64_t>(win_end) - static_cast<int64_t>(approx_start));
    return res;
}

// ============================================================================
// 4. Per-Mate Seeding, Diagonal Clustering, Local Mate Rescue & Paired MAPQ
// ============================================================================
struct AnchorCluster {
    uint64_t approx_start = 0;
    int32_t contig_id = -1;
    uint8_t strand = 0;  // 0 = read maps +, 1 = read maps - (rc)
    uint16_t votes = 0;
};

struct VerifiedHit {
    int32_t contig_id = -1;
    uint64_t ref_start = 0;  // linear genome 0-based inclusive
    uint64_t ref_end = 0;    // linear genome 0-based exclusive
    uint8_t strand = 0;
    int ed = 999999;
};

struct MateScratch {
    struct RawHit {
        uint64_t diag;  // (strand << 48) | approx_start
    };
    std::vector<RawHit> hits;
    std::vector<AnchorCluster> clusters_fwd;  // sorted by approx_start (strand == 0)
    std::vector<AnchorCluster> clusters_rc;   // sorted by approx_start (strand == 1)
    std::vector<AnchorCluster> top_clusters;  // top voted clusters across both strands for mate rescue
    PackedQuery pq_fwd;
    PackedQuery pq_rc;
    bool pq_fwd_ready = false;
    bool pq_rc_ready = false;
    int n_seeds_extracted = 0;
    int n_hyper_repeats = 0;
    int n_unique_seeds = 0;
    int n_disjoint_uniq_seeds = 0;
    int best_uniq_seed_minq = 40;
    int u_lo = 0;
    int u_hi = 0;
    int n_skipped_high = 0;
};

inline void find_mate_clusters(
    const MappedIndex& idx,
    const char* seq,
    int len,
    MateScratch& sc,
    const char* qual = nullptr,
    int qlen = 0
) {
    sc.hits.clear();
    sc.clusters_fwd.clear();
    sc.clusters_rc.clear();
    sc.top_clusters.clear();
    sc.pq_fwd_ready = false;
    sc.pq_rc_ready = false;
    sc.n_seeds_extracted = 0;
    sc.n_hyper_repeats = 0;
    sc.n_unique_seeds = 0;
    sc.n_disjoint_uniq_seeds = 0;
    sc.best_uniq_seed_minq = 40;
    sc.u_lo = 0;
    sc.u_hi = len;
    sc.n_skipped_high = 0;
    const auto& hdr = idx.header();
    const int k = static_cast<int>(hdr.k);
    if (len < k) return;

    struct SeedQ { uint64_t kmer; int rpos; uint8_t qstrand; MappedIndex::LookupHit hit; };
    SeedQ qseeds[128];
    int n_qs = 0;
    int n_disjoint_primary = 0;
    int last_prim_end = -1;
    int last_uniq_end = -1;
    int best_uq = -1;

    extract_open_syncmers_ascii(seq, len, k, static_cast<int>(hdr.s), static_cast<int>(hdr.t),
        [&](uint64_t ck, int rpos, uint8_t qs) {
            ++sc.n_seeds_extracted;
            if (n_qs >= 128) return;
            auto h = idx.lookup(ck);
            if (h.is_hyper_repeat) {
                ++sc.n_hyper_repeats;
            } else if (h.count > 0) {
                qseeds[n_qs++] = {ck, rpos, qs, h};
                if (h.count == 1U) {
                    ++sc.n_unique_seeds;
                    if (rpos > sc.u_lo) sc.u_lo = rpos;
                    if (rpos + k < sc.u_hi) sc.u_hi = rpos + k;
                    if (rpos >= last_uniq_end) {
                        ++sc.n_disjoint_uniq_seeds;
                        last_uniq_end = rpos + k;
                    }
                    int s_minq = 40;
                    if (qual && qlen >= rpos + k) {
                        s_minq = 60;
                        for (int j = rpos; j < rpos + k; ++j) {
                            int ph = static_cast<int>(static_cast<unsigned char>(qual[j])) - 33;
                            if (ph < 0) ph = 0;
                            if (ph < s_minq) s_minq = ph;
                        }
                    }
                    if (s_minq > best_uq) best_uq = s_minq;
                }
                if (h.count <= hdr.f_primary && rpos >= last_prim_end) {
                    ++n_disjoint_primary;
                    last_prim_end = rpos + k;
                }
            }
        }
    );
    if (best_uq >= 0) sc.best_uniq_seed_minq = best_uq;
    if (n_qs == 0) return;

    // Two-tier empirical multiplicity cap: require >=2 DISJOINT primary syncmers before capping at f_primary,
    // so a 1-SNP paralog inside a multi-copy repeat expands all <= f_rescue consensus competitors cleanly!
    const uint32_t occ_cap = (n_disjoint_primary >= 2) ? hdr.f_primary : hdr.f_rescue;

    for (int i = 0; i < n_qs; ++i) {
        const auto& sq = qseeds[i];
        if (sq.hit.count > occ_cap) {
            ++sc.n_skipped_high;
            continue;
        }
        if (!sq.hit.is_multi) {
            const uint8_t align_strand = sq.qstrand ^ sq.hit.single_strand;
            const uint64_t qoff = (align_strand == 0U)
                ? static_cast<uint64_t>(sq.rpos)
                : static_cast<uint64_t>(len - k - sq.rpos);
            if (sq.hit.single_pos >= qoff) {
                const uint64_t approx = sq.hit.single_pos - qoff;
                sc.hits.push_back({(static_cast<uint64_t>(align_strand) << 48) | approx});
            }
        } else {
            const uint64_t base_off = sq.hit.multi_off;
            for (uint32_t m = 0; m < sq.hit.count; ++m) {
                uint64_t pos = 0;
                uint8_t rst = 0;
                idx.get_multi_occ(base_off + m, pos, rst);
                const uint8_t align_strand = sq.qstrand ^ rst;
                const uint64_t qoff = (align_strand == 0U)
                    ? static_cast<uint64_t>(sq.rpos)
                    : static_cast<uint64_t>(len - k - sq.rpos);
                if (pos >= qoff) {
                    const uint64_t approx = pos - qoff;
                    sc.hits.push_back({(static_cast<uint64_t>(align_strand) << 48) | approx});
                }
            }
        }
    }
    if (sc.hits.empty()) return;

    std::sort(sc.hits.begin(), sc.hits.end(), [](const MateScratch::RawHit& a, const MateScratch::RawHit& b) {
        return a.diag < b.diag;
    });

    // Cluster hits within +-8 bp on the same strand, keeping ALL clusters in sorted coordinate order
    // (ZERO truncation before paired co-location -> sees ALL competing repeat copies up to f_rescue!)
    size_t i = 0;
    while (i < sc.hits.size()) {
        const uint8_t st = static_cast<uint8_t>(sc.hits[i].diag >> 48);
        const uint64_t start0 = sc.hits[i].diag & ((1ULL << 48) - 1ULL);
        uint64_t prev = start0;
        size_t j = i + 1;
        while (j < sc.hits.size()) {
            const uint8_t st2 = static_cast<uint8_t>(sc.hits[j].diag >> 48);
            const uint64_t p2 = sc.hits[j].diag & ((1ULL << 48) - 1ULL);
            if (st2 != st || p2 > prev + 8ULL) break;
            prev = p2;
            ++j;
        }
        const uint64_t med = sc.hits[i + (j - i) / 2].diag & ((1ULL << 48) - 1ULL);
        const int32_t cid = idx.pos_to_contig(med);
        if (cid >= 0) {
            AnchorCluster cl{med, cid, st, static_cast<uint16_t>(std::min<size_t>(j - i, 65535))};
            if (st == 0U) sc.clusters_fwd.push_back(cl);
            else sc.clusters_rc.push_back(cl);
        }
        i = j;
    }

    // Build top-16 list by votes strictly for single-mate rescue fallback (evaluates up to 12 copies)
    sc.top_clusters.reserve(sc.clusters_fwd.size() + sc.clusters_rc.size());
    sc.top_clusters.insert(sc.top_clusters.end(), sc.clusters_fwd.begin(), sc.clusters_fwd.end());
    sc.top_clusters.insert(sc.top_clusters.end(), sc.clusters_rc.begin(), sc.clusters_rc.end());
    if (sc.top_clusters.size() > 16) {
        std::nth_element(sc.top_clusters.begin(), sc.top_clusters.begin() + 16, sc.top_clusters.end(),
            [](const AnchorCluster& a, const AnchorCluster& b) {
                return (a.votes != b.votes) ? (a.votes > b.votes) : (a.approx_start < b.approx_start);
            });
        sc.top_clusters.resize(16);
    }
    std::sort(sc.top_clusters.begin(), sc.top_clusters.end(), [](const AnchorCluster& a, const AnchorCluster& b) {
        return (a.votes != b.votes) ? (a.votes > b.votes) : (a.approx_start < b.approx_start);
    });
}

inline const PackedQuery& get_packed_mate(const char* seq, int len, uint8_t strand, MateScratch& sc) {
    if (strand == 0U) {
        if (!sc.pq_fwd_ready) { pack_query(seq, len, false, sc.pq_fwd); sc.pq_fwd_ready = true; }
        return sc.pq_fwd;
    } else {
        if (!sc.pq_rc_ready) { pack_query(seq, len, true, sc.pq_rc); sc.pq_rc_ready = true; }
        return sc.pq_rc;
    }
}

inline VerifiedHit verify_cluster(
    const MappedIndex& idx,
    const char* seq,
    int len,
    const AnchorCluster& cl,
    int max_ed,
    MateScratch& sc
) {
    VerifiedHit vh;
    const auto& ci = idx.contigs()[static_cast<size_t>(cl.contig_id)];
    const uint64_t cstart = ci.offset;
    const uint64_t cend = ci.offset + ci.length;
    const PackedQuery& pq = get_packed_mate(seq, len, cl.strand, sc);
    auto mr = align_semiglobal_myers(idx, pq, cstart, cend, cl.approx_start, max_ed);
    if (mr.ed <= max_ed) {
        const int64_t rs = static_cast<int64_t>(cl.approx_start) + mr.start_rel;
        const int64_t re = static_cast<int64_t>(cl.approx_start) + mr.end_rel;
        if (rs >= static_cast<int64_t>(cstart) && re <= static_cast<int64_t>(cend) && re > rs) {
            vh.contig_id = cl.contig_id;
            vh.ref_start = static_cast<uint64_t>(rs);
            vh.ref_end = static_cast<uint64_t>(re);
            vh.strand = cl.strand;
            vh.ed = mr.ed;
        }
    }
    return vh;
}

// Local seed-free 11-mer mate rescue inside a <= 2 kb window on the same contig!
inline VerifiedHit rescue_mate_in_window(
    const MappedIndex& idx,
    const char* seq,
    int len,
    uint8_t target_strand,
    int32_t contig_id,
    uint64_t win_start,
    uint64_t win_end,
    int max_ed,
    MateScratch& sc
) {
    VerifiedHit best;
    if (win_end <= win_start || static_cast<int>(win_end - win_start) < std::max(16, len - max_ed)) return best;
    const PackedQuery& pq = get_packed_mate(seq, len, target_strand, sc);
    const auto& ci = idx.contigs()[static_cast<size_t>(contig_id)];

    // Extract up to 6 evenly-spaced 11-mers from pq.ascii
    constexpr int RK = 11;
    if (len < RK) return best;
    uint32_t q_codes[6];
    int q_offs[6];
    int n_q = 0;
    const int step = std::max(4, (len - RK) / 5);
    for (int pos = 0; pos <= len - RK && n_q < 6; pos += step) {
        uint32_t code = 0;
        bool ok = true;
        for (int j = 0; j < RK; ++j) {
            const int8_t b = ascii_to_2bit(static_cast<uint8_t>(pq.ascii[static_cast<size_t>(pos + j)]));
            if (b < 0) { ok = false; break; }
            code = (code << 2) | static_cast<uint32_t>(b);
        }
        if (ok) {
            q_codes[n_q] = code;
            q_offs[n_q] = pos;
            ++n_q;
        }
    }
    if (n_q == 0) return best;

    // Scan the local <= 2 kb window with a rolling 11-mer and verify matching diagonals
    const uint32_t rmask = (1U << (2 * RK)) - 1U;
    uint32_t rw = 0;
    uint64_t cand_diags[16];
    int n_cands = 0;
    const uint64_t* seq2bit = idx.seq2bit();
    for (uint64_t p = win_start; p < win_end; ++p) {
        rw = ((rw << 2) | static_cast<uint32_t>(get_packed_base(seq2bit, p))) & rmask;
        if (p - win_start >= static_cast<uint64_t>(RK - 1)) {
            const uint64_t kpos = p - static_cast<uint64_t>(RK - 1);
            for (int qi = 0; qi < n_q; ++qi) {
                if (rw == q_codes[qi] && kpos >= static_cast<uint64_t>(q_offs[qi])) {
                    const uint64_t approx = kpos - static_cast<uint64_t>(q_offs[qi]);
                    if (approx >= ci.offset && approx + static_cast<uint64_t>(len) <= ci.offset + ci.length + static_cast<uint64_t>(max_ed)) {
                        bool dup = false;
                        for (int c = 0; c < n_cands; ++c) {
                            if (approx + 8ULL >= cand_diags[c] && cand_diags[c] + 8ULL >= approx) { dup = true; break; }
                        }
                        if (!dup && n_cands < 16) cand_diags[n_cands++] = approx;
                    }
                }
            }
        }
    }

    for (int c = 0; c < n_cands; ++c) {
        AnchorCluster cl{cand_diags[c], contig_id, target_strand, 1};
        auto vh = verify_cluster(idx, seq, len, cl, max_ed, sc);
        if (vh.contig_id >= 0 && vh.ed < best.ed) {
            best = vh;
            if (best.ed == 0) break;
        }
    }
    return best;
}

struct PairAlignResult {
    bool mapped = false;
    int32_t contig_id = -1;
    uint64_t frag_start = 0;  // contig-relative 0-based inclusive (post-Tn5 shift if enabled)
    uint64_t frag_end = 0;    // contig-relative 0-based exclusive
    int mapq = 0;
    int total_ed = 999999;
};

inline PairAlignResult align_read_pair(
    const MappedIndex& idx,
    const char* r1_seq, int r1_len,
    const char* r2_seq, int r2_len,
    int max_insert,
    int min_mapq,
    bool tn5_shift,
    MateScratch& sc1,
    MateScratch& sc2,
    const char* r1_qual = nullptr, int r1_qlen = 0,
    const char* r2_qual = nullptr, int r2_qlen = 0
) {
    PairAlignResult out;
    // 1. Symmetric short-NFR overlap & Nextera read-through adapter trimming
    int l1 = r1_len, l2 = r2_len;
    trim_short_nfr_pair(r1_seq, l1, r2_seq, l2);
    if (l1 < 18 || l2 < 18) return out;

    // Effective per-base error/divergence rate eps_eff = 0.04 (also derives LAMBDA = ln(3*(1-eps)/eps) = ln(72))
    auto derived_max_ed = [](int len) -> int {
        const double mu = static_cast<double>(len) * ALIGNER_EPS_EFF;
        return std::max(2, static_cast<int>(std::floor(mu + 2.0 * std::sqrt(mu * (1.0 - ALIGNER_EPS_EFF)))));
    };
    const int max_ed1 = derived_max_ed(l1);
    const int max_ed2 = derived_max_ed(l2);

    // 2. Seed & cluster both mates (ALL clusters retained + unique-seed Phred quality tracked!)
    find_mate_clusters(idx, r1_seq, l1, sc1, r1_qual, r1_qlen);
    find_mate_clusters(idx, r2_seq, l2, sc2, r2_qual, r2_qlen);
    if (sc1.top_clusters.empty() && sc2.top_clusters.empty()) return out;

    struct CandPair {
        int32_t contig_id;
        uint64_t t_start;   // linear genome 0-based inclusive
        uint64_t t_end;     // linear genome 0-based exclusive
        int ed;
        int from_rescue;    // 0: concordant pair, 1: R1-anchored rescue, 2: R2-anchored rescue
    };
    CandPair pairs[64];
    int n_pairs = 0;

    auto add_pair = [&](int32_t cid, uint64_t ts, uint64_t te, int ed, int from_r) -> bool {
        if (te <= ts || (te - ts) > static_cast<uint64_t>(max_insert)) return false;
        // Merge duplicate evaluations of the same genomic locus (within +-50 bp)
        for (int i = 0; i < n_pairs; ++i) {
            if (pairs[i].contig_id == cid &&
                ts + 50ULL >= pairs[i].t_start && pairs[i].t_start + 50ULL >= ts) {
                const bool became_exact = (ed == 0 && pairs[i].ed > 0);
                if (ed < pairs[i].ed) {
                    pairs[i].t_start = ts;
                    pairs[i].t_end = te;
                    pairs[i].ed = ed;
                    pairs[i].from_rescue = from_r;
                } else if (ed == pairs[i].ed && from_r == 0) {
                    pairs[i].from_rescue = 0;
                }
                return became_exact;
            }
        }
        if (n_pairs < 64) {
            pairs[n_pairs++] = {cid, ts, te, ed, from_r};
            return true;
        }
        int worst = 0;
        for (int i = 1; i < n_pairs; ++i) if (pairs[i].ed > pairs[worst].ed) worst = i;
        if (ed < pairs[worst].ed) {
            pairs[worst] = {cid, ts, te, ed, from_r};
            return true;
        }
        return false;
    };

    // 3. Exact O(n1 + n2) two-pointer linear co-location merge across ALL clusters (FR and RF symmetrically!)
    struct RawPairCand {
        int32_t contig_id;
        uint16_t votes;
        bool is_fr;  // true: R1+ / R2-, false: R2+ / R1-
        AnchorCluster fwd_cl;
        AnchorCluster rc_cl;
    };
    RawPairCand raw_cands[128];
    int n_raw = 0;
    int n_raw_total = 0;
    const uint64_t ins_pad = static_cast<uint64_t>(max_insert + 32);

    auto sweep_concordant = [&](
        const std::vector<AnchorCluster>& fwd_vec,
        const std::vector<AnchorCluster>& rc_vec,
        int rc_len,
        bool is_fr
    ) {
        size_t j0 = 0;
        const size_t nf = fwd_vec.size();
        const size_t nr = rc_vec.size();
        for (size_t i = 0; i < nf; ++i) {
            const auto& cf = fwd_vec[i];
            const uint64_t min_rc = (cf.approx_start > 16ULL) ? (cf.approx_start - 16ULL) : 0ULL;
            while (j0 < nr && rc_vec[j0].approx_start < min_rc) ++j0;
            for (size_t j = j0; j < nr; ++j) {
                const auto& cr = rc_vec[j];
                const uint64_t approx_e = cr.approx_start + static_cast<uint64_t>(rc_len);
                if (approx_e > cf.approx_start + ins_pad) break;
                if (cr.contig_id != cf.contig_id) continue;
                if (approx_e <= cf.approx_start) continue;
                ++n_raw_total;
                const uint16_t vsum = static_cast<uint16_t>(std::min<int>(65535, static_cast<int>(cf.votes) + static_cast<int>(cr.votes)));
                if (n_raw < 128) {
                    raw_cands[n_raw++] = {cf.contig_id, vsum, is_fr, cf, cr};
                } else {
                    int worst = 0;
                    for (int k = 1; k < n_raw; ++k) if (raw_cands[k].votes < raw_cands[worst].votes) worst = k;
                    if (vsum > raw_cands[worst].votes) raw_cands[worst] = {cf.contig_id, vsum, is_fr, cf, cr};
                }
            }
        }
    };

    sweep_concordant(sc1.clusters_fwd, sc2.clusters_rc, l2, true);
    sweep_concordant(sc2.clusters_fwd, sc1.clusters_rc, l1, false);

    // Sort candidate pairs by seed votes descending (tie-break deterministically by position) and verify top 64
    std::sort(raw_cands, raw_cands + n_raw, [](const RawPairCand& a, const RawPairCand& b) {
        return (a.votes != b.votes) ? (a.votes > b.votes) : (a.fwd_cl.approx_start < b.fwd_cl.approx_start);
    });
    const int eval_limit = std::min(n_raw, 64);
    int exact_ties = 0;
    for (int ci = 0; ci < eval_limit; ++ci) {
        const auto& rc = raw_cands[ci];
        VerifiedHit vf, vr;
        if (rc.is_fr) {
            vf = verify_cluster(idx, r1_seq, l1, rc.fwd_cl, max_ed1, sc1);
            if (vf.contig_id < 0) continue;
            vr = verify_cluster(idx, r2_seq, l2, rc.rc_cl, max_ed2, sc2);
            if (vr.contig_id < 0) continue;
        } else {
            vf = verify_cluster(idx, r2_seq, l2, rc.fwd_cl, max_ed2, sc2);
            if (vf.contig_id < 0) continue;
            vr = verify_cluster(idx, r1_seq, l1, rc.rc_cl, max_ed1, sc1);
            if (vr.contig_id < 0) continue;
        }
        if (vr.ref_end > vf.ref_start && (vr.ref_end - vf.ref_start) <= static_cast<uint64_t>(max_insert)) {
            const int ed = vf.ed + vr.ed;
            const bool new_locus = add_pair(rc.contig_id, vf.ref_start, vr.ref_end, ed, 0);
            if (ed == 0 && new_locus && ++exact_ties >= 2 && min_mapq >= 10) {
                // Already proved >= 2 exact 0-edit genomic loci -> guaranteed MAPQ <= 3 < min_mapq, early exit!
                return out;
            }
        }
    }

    // 4. Symmetric Mate Rescue (up to 6 top anchor clusters per mate) if no exact concordant pair was found
    int best_so_far = 999999;
    for (int i = 0; i < n_pairs; ++i) if (pairs[i].ed < best_so_far) best_so_far = pairs[i].ed;
    int tried1 = 0, tried2 = 0;

    if (n_pairs == 0 || best_so_far > 0) {
        const auto& contigs = idx.contigs();
        static constexpr int RESCUE_CAP = 6;
        for (size_t i = 0; i < sc1.top_clusters.size() && tried1 < RESCUE_CAP; ++i) {
            const auto& c1 = sc1.top_clusters[i];
            auto vh1 = verify_cluster(idx, r1_seq, l1, c1, max_ed1, sc1);
            if (vh1.contig_id < 0) continue;
            ++tried1;
            const auto& ci = contigs[static_cast<size_t>(c1.contig_id)];
            const uint64_t cstart = ci.offset, cend = ci.offset + ci.length;
            uint64_t ws, we;
            if (c1.strand == 0U) {
                ws = vh1.ref_start;
                we = std::min<uint64_t>(cend, vh1.ref_start + static_cast<uint64_t>(max_insert));
            } else {
                ws = (vh1.ref_end > cstart + static_cast<uint64_t>(max_insert))
                    ? (vh1.ref_end - static_cast<uint64_t>(max_insert)) : cstart;
                we = vh1.ref_end;
            }
            auto vh2 = rescue_mate_in_window(idx, r2_seq, l2, c1.strand ^ 1U, c1.contig_id, ws, we, max_ed2, sc2);
            if (vh2.contig_id >= 0) {
                const uint64_t ts = (c1.strand == 0U) ? vh1.ref_start : vh2.ref_start;
                const uint64_t te = (c1.strand == 0U) ? vh2.ref_end : vh1.ref_end;
                const int ed = vh1.ed + vh2.ed;
                const bool nl = add_pair(c1.contig_id, ts, te, ed, 1);
                if (ed == 0 && nl && ++exact_ties >= 2 && min_mapq >= 10) return out;
            }
        }
        for (size_t j = 0; j < sc2.top_clusters.size() && tried2 < RESCUE_CAP; ++j) {
            const auto& c2 = sc2.top_clusters[j];
            auto vh2 = verify_cluster(idx, r2_seq, l2, c2, max_ed2, sc2);
            if (vh2.contig_id < 0) continue;
            ++tried2;
            const auto& ci = contigs[static_cast<size_t>(c2.contig_id)];
            const uint64_t cstart = ci.offset, cend = ci.offset + ci.length;
            uint64_t ws, we;
            if (c2.strand == 0U) {
                ws = vh2.ref_start;
                we = std::min<uint64_t>(cend, vh2.ref_start + static_cast<uint64_t>(max_insert));
            } else {
                ws = (vh2.ref_end > cstart + static_cast<uint64_t>(max_insert))
                    ? (vh2.ref_end - static_cast<uint64_t>(max_insert)) : cstart;
                we = vh2.ref_end;
            }
            auto vh1 = rescue_mate_in_window(idx, r1_seq, l1, c2.strand ^ 1U, c2.contig_id, ws, we, max_ed1, sc1);
            if (vh1.contig_id >= 0) {
                const uint64_t ts = (c2.strand == 0U) ? vh2.ref_start : vh1.ref_start;
                const uint64_t te = (c2.strand == 0U) ? vh1.ref_end : vh2.ref_end;
                const int ed = vh1.ed + vh2.ed;
                const bool nl = add_pair(c2.contig_id, ts, te, ed, 2);
                if (ed == 0 && nl && ++exact_ties >= 2 && min_mapq >= 10) return out;
            }
        }
    }

    if (n_pairs == 0) return out;

    // Hyper-repeat guard for mutated hits where both mates are completely masked by hyper-repeats
    int min_ed_chk = 999999;
    for (int i = 0; i < n_pairs; ++i) if (pairs[i].ed < min_ed_chk) min_ed_chk = pairs[i].ed;
    const bool r1_only_hyper = (sc1.n_hyper_repeats > 0 && sc1.n_seeds_extracted <= sc1.n_hyper_repeats + 1);
    const bool r2_only_hyper = (sc2.n_hyper_repeats > 0 && sc2.n_seeds_extracted <= sc2.n_hyper_repeats + 1);
    if (min_ed_chk > 0 && r1_only_hyper && r2_only_hyper && min_mapq > 0) return out;

    // 5. Select best pair & compute calibrated Bayesian Phred MAPQ with search-completeness posterior
    //    P(wrong | R1, R2) = (M_seen + M_unseen) / (1 + M_seen + M_unseen)
    int best_idx = 0;
    for (int i = 1; i < n_pairs; ++i) {
        if (pairs[i].ed < pairs[best_idx].ed ||
            (pairs[i].ed == pairs[best_idx].ed && pairs[i].t_start < pairs[best_idx].t_start)) {
            best_idx = i;
        }
    }
    const int best_ed = pairs[best_idx].ed;
    const int fr = pairs[best_idx].from_rescue;

    // Smooth continuous Phred-aware per-edit log-odds: combine genomic divergence ALIGNER_EPS_EFF with the
    // anchoring unique seed's Phred sequencing-error probability via exact union probability (zero Q-cutoff cliff!).
    int disc_q_pair = 40;
    if (sc1.n_unique_seeds > 0 && sc2.n_unique_seeds == 0) disc_q_pair = sc1.best_uniq_seed_minq;
    else if (sc2.n_unique_seeds > 0 && sc1.n_unique_seeds == 0) disc_q_pair = sc2.best_uniq_seed_minq;
    else if (sc1.n_unique_seeds > 0 && sc2.n_unique_seeds > 0) disc_q_pair = std::max(sc1.best_uniq_seed_minq, sc2.best_uniq_seed_minq);
    const double p_q_disc = std::min(std::pow(10.0, -0.1 * static_cast<double>(disc_q_pair)), 0.74);
    const double eps_eff_q = std::min(0.74, ALIGNER_EPS_EFF + p_q_disc * (1.0 - ALIGNER_EPS_EFF));
    const double LAMBDA = std::log(3.0 * (1.0 - eps_eff_q) / eps_eff_q);
    double sum_seen = 0.0;
    for (int i = 0; i < n_pairs; ++i) {
        if (i == best_idx) continue;
        const int delta = pairs[i].ed - best_ed;
        if (delta <= 12) sum_seen += std::exp(-LAMBDA * static_cast<double>(delta));
    }

    // Additive Horvitz-Thompson + Laplace search-completeness unseen-locus mass M_unseen:
    //   1) Scales observed competitor Boltzmann mass sum_seen by (eff_unch / K) (zero gap_est constant!)
    //   2) Adds exact Laplace unseen-origin probability eff_unch / (K + 1) whenever best_ed > 0
    double m_unseen = 0.0;
    const int hk1 = sc1.n_hyper_repeats + sc1.n_skipped_high;
    const int hk2 = sc2.n_hyper_repeats + sc2.n_skipped_high;
    const bool both_non_unique = (sc1.n_unique_seeds == 0 && sc2.n_unique_seeds == 0);
    const bool both_repeat_masked = (hk1 > 0 && hk2 > 0);

    auto count_competing_cl = [](const MateScratch& sc) -> int {
        uint16_t mv = 0;
        for (const auto& c : sc.clusters_fwd) if (c.votes > mv) mv = c.votes;
        for (const auto& c : sc.clusters_rc)  if (c.votes > mv) mv = c.votes;
        if (mv == 0) return 0;
        const uint16_t thr = (mv > 1) ? static_cast<uint16_t>(mv - 1) : 1;
        int cnt = 0;
        for (const auto& c : sc.clusters_fwd) if (c.votes >= thr) ++cnt;
        for (const auto& c : sc.clusters_rc)  if (c.votes >= thr) ++cnt;
        return cnt;
    };

    if (fr > 0) {
        const int anc_cl = (fr == 1) ? count_competing_cl(sc1) : count_competing_cl(sc2);
        const int anc_tr = std::max(1, (fr == 1) ? tried1 : tried2);
        const int anc_u  = (fr == 1) ? sc1.n_unique_seeds : sc2.n_unique_seeds;
        const double n_unch = (anc_cl > anc_tr) ? static_cast<double>(anc_cl - anc_tr) : 0.0;
        if (both_non_unique && (both_repeat_masked || n_unch > 0.0)) {
            const double eff_unch = n_unch + (both_repeat_masked ? static_cast<double>(std::min(hk1, hk2)) : 0.0);
            if (sum_seen > 0.0) {
                m_unseen += (eff_unch / static_cast<double>(anc_tr)) * sum_seen;
            }
            if (best_ed > 0) {
                m_unseen += eff_unch / static_cast<double>(anc_tr + 1);
            } else if (both_repeat_masked) {
                m_unseen += (eff_unch / static_cast<double>(anc_tr + 1)) * std::exp(-LAMBDA);
            }
        } else if (anc_u == 0 && best_ed >= 2 && (hk1 + hk2) > 0) {
            // Non-unique anchor mate with >=2 edits and repeat-masked seeds
            m_unseen += static_cast<double>(hk1 + hk2) / static_cast<double>(anc_tr + 1);
        }
    }

    if (n_raw_total > eval_limit && eval_limit > 0) {
        const double n_drop = static_cast<double>(n_raw_total - eval_limit);
        if (sum_seen > 0.0) {
            m_unseen += (n_drop / static_cast<double>(eval_limit)) * sum_seen;
        }
        if (best_ed > 0 && both_non_unique) {
            m_unseen += n_drop / static_cast<double>(eval_limit + 1);
        }
    }

    // Hyper-repeat (> f_rescue / > 8191, e.g. Alu/LINE1) 1-SNP paralog guard (O(k) <= 51 hash lookups, zero new constants!):
    // When mate rescue pairs a hyper-repeat mate with an anchor mate carrying only 1 disjoint unique syncmer cluster
    // alongside hyper-repeats, test whether substituting 1 base inside the narrow unique-seed intersection [u_lo, u_hi)
    // maps ALL anchor syncmers into hyper-repeat / high-copy (> f_primary) consensus repeat space; if so, add smooth
    // Phred-weighted competing-copy mass via the exact same ALIGNER_EPS_EFF + p_q*(1 - ALIGNER_EPS_EFF) law!
    if (fr > 0 && sc1.n_hyper_repeats > 0 && sc2.n_hyper_repeats > 0 &&
        (sc1.n_unique_seeds == 0 || sc2.n_unique_seeds == 0) &&
        (sc1.n_disjoint_uniq_seeds + sc2.n_disjoint_uniq_seeds == 1)) {
        const bool anc_is_1 = (sc1.n_unique_seeds > 0);
        const MateScratch& sc_a = anc_is_1 ? sc1 : sc2;
        const char* a_seq = anc_is_1 ? r1_seq : r2_seq;
        const int a_len = anc_is_1 ? l1 : l2;
        const char* a_qual = anc_is_1 ? r1_qual : r2_qual;
        const int a_qlen = anc_is_1 ? r1_qlen : r2_qlen;
        const auto& hdr_h = idx.header();
        const int kh = static_cast<int>(hdr_h.k);
        const int sh = static_cast<int>(hdr_h.s);
        const int th = static_cast<int>(hdr_h.t);
        if (a_len >= kh && a_len <= 512 && sc_a.u_lo < sc_a.u_hi) {
            char mut_buf[512];
            std::memcpy(mut_buf, a_seq, static_cast<size_t>(a_len));
            static constexpr char BASES[4] = {'A', 'C', 'G', 'T'};
            double max_hyp_mass = 0.0;
            const int p_lo = std::max(0, sc_a.u_lo);
            const int p_hi = std::min(a_len, sc_a.u_hi);
            for (int pos = p_lo; pos < p_hi; ++pos) {
                const char orig_b = mut_buf[pos];
                for (int bi = 0; bi < 4; ++bi) {
                    if (BASES[bi] == orig_b || BASES[bi] == (orig_b & ~32)) continue;
                    mut_buf[pos] = BASES[bi];
                    int n_tot_s = 0, n_rep_s = 0;
                    uint32_t max_c_occ = hdr_h.f_rescue;
                    extract_open_syncmers_ascii(mut_buf, a_len, kh, sh, th,
                        [&](uint64_t ck, int /*rp*/, uint8_t /*qs*/) {
                            ++n_tot_s;
                            auto hh = idx.lookup(ck);
                            if (hh.is_hyper_repeat) {
                                ++n_rep_s;
                            } else if (hh.count > hdr_h.f_primary) {
                                ++n_rep_s;
                                if (hh.count > max_c_occ) max_c_occ = hh.count;
                            }
                        }
                    );
                    if (n_tot_s > 0 && n_rep_s == n_tot_s) {
                        int ph_p = 40;
                        if (a_qual && pos < a_qlen) {
                            ph_p = static_cast<int>(static_cast<unsigned char>(a_qual[pos])) - 33;
                            if (ph_p < 0) ph_p = 0;
                            if (ph_p > 60) ph_p = 60;
                        }
                        const double p_qp = std::min(0.74, std::pow(10.0, -0.1 * static_cast<double>(ph_p)));
                        const double eps_p = std::min(0.74, ALIGNER_EPS_EFF + p_qp * (1.0 - ALIGNER_EPS_EFF));
                        const double lam_p = std::log(3.0 * (1.0 - eps_p) / eps_p);
                        const double cand_m = static_cast<double>(max_c_occ) * std::exp(-lam_p);
                        if (cand_m > max_hyp_mass) max_hyp_mass = cand_m;
                    }
                }
                mut_buf[pos] = orig_b;
            }
            m_unseen += max_hyp_mass;
        }
    }

    const double sum_alt = sum_seen + m_unseen;
    int mapq = 60;
    if (sum_alt > 0.0) {
        const double p_wrong = sum_alt / (1.0 + sum_alt);
        mapq = static_cast<int>(std::lround(-10.0 * std::log10(std::max(1e-12, p_wrong))));
        if (mapq < 0) mapq = 0;
        if (mapq > 60) mapq = 60;
    }
    if (mapq < min_mapq) return out;

    const auto& ci = idx.contigs()[static_cast<size_t>(pairs[best_idx].contig_id)];
    int64_t rel_s = static_cast<int64_t>(pairs[best_idx].t_start - ci.offset);
    int64_t rel_e = static_cast<int64_t>(pairs[best_idx].t_end - ci.offset);
    if (tn5_shift) {
        rel_s += 4;
        rel_e -= 5;
    }
    if (rel_s < 0) rel_s = 0;
    if (rel_e > static_cast<int64_t>(ci.length)) rel_e = static_cast<int64_t>(ci.length);
    if (rel_e <= rel_s) return out;

    out.mapped = true;
    out.contig_id = pairs[best_idx].contig_id;
    out.frag_start = static_cast<uint64_t>(rel_s);
    out.frag_end = static_cast<uint64_t>(rel_e);
    out.mapq = mapq;
    out.total_ed = best_ed;
    return out;
}

// ============================================================================
// 5. Native Parallel BGZF Block Encoder (RFC-1952 + SAMtools BC subfield)
// ============================================================================
#ifndef INTAGLIO_NO_ZLIB
inline void bgzf_compress_block(const uint8_t* src, size_t src_len, std::vector<uint8_t>& out, int level = 3) {
    // BGZF block max uncompressed size is 65280 bytes
    out.resize(src_len + 128 + 26);
    z_stream zs{};
    if (deflateInit2(&zs, level, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY) != Z_OK) {
        throw std::runtime_error("zlib deflateInit2 failed");
    }
    zs.next_in = const_cast<Bytef*>(src);
    zs.avail_in = static_cast<uInt>(src_len);
    zs.next_out = out.data() + 18;
    zs.avail_out = static_cast<uInt>(out.size() - 26);
    const int st = deflate(&zs, Z_FINISH);
    const size_t cdata_len = zs.total_out;
    deflateEnd(&zs);
    if (st != Z_STREAM_END) throw std::runtime_error("zlib deflate failed for BGZF block");

    const size_t total_len = 18 + cdata_len + 8;
    const uint16_t bsize = static_cast<uint16_t>(total_len - 1);
    const uint32_t crc = static_cast<uint32_t>(crc32(0L, src, static_cast<uInt>(src_len)));
    const uint32_t isize = static_cast<uint32_t>(src_len);

    // 18-byte BGZF header
    out[0] = 0x1F; out[1] = 0x8B; out[2] = 0x08; out[3] = 0x04;
    out[4] = 0; out[5] = 0; out[6] = 0; out[7] = 0;
    out[8] = 0; out[9] = 0xFF;
    out[10] = 6; out[11] = 0;  // XLEN = 6
    out[12] = 'B'; out[13] = 'C';
    out[14] = 2; out[15] = 0;  // SLEN = 2
    out[16] = static_cast<uint8_t>(bsize & 0xFFU);
    out[17] = static_cast<uint8_t>((bsize >> 8) & 0xFFU);

    // 8-byte CRC32 + ISIZE footer
    uint8_t* ftr = out.data() + 18 + cdata_len;
    std::memcpy(ftr, &crc, 4);
    std::memcpy(ftr + 4, &isize, 4);
    out.resize(total_len);
}

static constexpr uint8_t BGZF_EOF_BLOCK[28] = {
    0x1f, 0x8b, 0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff,
    0x06, 0x00, 0x42, 0x43, 0x02, 0x00, 0x1b, 0x00, 0x03, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
};
#endif

// ============================================================================
// 6. Full End-to-End Streaming Align + Dedup + Native BGZF + Direct Shard Pipeline
// ============================================================================
struct AlignConfig {
    std::vector<std::string> r1_paths;
    std::vector<std::string> r2_paths;
    std::vector<std::string> cb_paths;       // empty for bulk ATAC
    std::string index_path;
    std::string out_fragments_path;          // optional (.tsv.gz BGZF or plain .tsv)
    std::string direct_shard_dir;            // optional: write per-chrom INTAGLIO binary shards directly!
    std::vector<std::string> whitelist_paths;
    std::vector<std::string> whitelist_names;
    int min_mapq = 30;
    int max_insert = 2000;
    bool tn5_shift = true;
    bool exclude_organelle = false;
    bool strict_barcode_qc = false;
    int threads = 0;
};

struct AlignSummary {
    uint64_t total_pairs = 0;
    uint64_t mapped_pairs = 0;
    uint64_t unique_fragments = 0;
    uint64_t pcr_duplicates = 0;
    uint64_t bc_exact_pairs = 0;
    uint64_t bc_corrected_pairs = 0;
    uint64_t bc_rejected_pairs = 0;
    uint64_t organelle_fragments = 0;
    uint64_t n_unique_barcodes = 0;
    BarcodeChemistry chemistry;
    std::vector<std::string> organelle_contigs;
    std::array<uint64_t, 1024> len_hist{};
    // Direct dataset outputs (populated when direct_shard_dir is non-empty)
    std::vector<std::string> direct_barcodes;
    std::vector<uint64_t> direct_cell_nfrag;
    std::vector<uint64_t> direct_cell_collisions;
    std::vector<double> direct_cell_gc_moments;  // n_cells * 4
};

// Blind stream-role identification when caller provides 2 (bulk), 3 (scATAC), or 4 (SRA I1+R1+CB+R2) unordered FASTQ paths
struct StreamRoles {
    int r1_idx = 0;
    int r2_idx = 1;
    int cb_idx = -1;
    int sample_idx = -1;
    std::string reason;
};

inline StreamRoles detect_stream_roles(
    const MappedIndex& idx,
    const std::vector<std::string>& fastq_paths,
    const std::vector<WhitelistTable>& whitelists
) {
    const int n = static_cast<int>(fastq_paths.size());
    if (n < 2 || n > 4) throw std::runtime_error("detect_stream_roles expects 2, 3, or 4 FASTQ files");

    // Sample first 2000 reads from each stream
    std::vector<std::vector<std::string>> samples(static_cast<size_t>(n));
    std::vector<double> mean_len(static_cast<size_t>(n), 0.0);
    std::vector<double> wl_score(static_cast<size_t>(n), 0.0);
    std::vector<double> map_score(static_cast<size_t>(n), 0.0);

    const auto& hdr = idx.header();
    for (int s = 0; s < n; ++s) {
        FastqReader rdr({fastq_paths[static_cast<size_t>(s)]});
        std::vector<FastqRecord> batch;
        rdr.read_batch(batch, 2000);
        samples[static_cast<size_t>(s)].reserve(batch.size());
        double lsum = 0.0;
        int seed_hits = 0;
        for (const auto& rec : batch) {
            lsum += static_cast<double>(rec.seq.size());
            samples[static_cast<size_t>(s)].push_back(rec.seq);
            bool hit = false;
            extract_open_syncmers_ascii(rec.seq.data(), static_cast<int>(rec.seq.size()),
                static_cast<int>(hdr.k), static_cast<int>(hdr.s), static_cast<int>(hdr.t),
                [&](uint64_t ck, int, uint8_t) {
                    if (!hit && idx.lookup(ck).count > 0) hit = true;
                });
            if (hit) ++seed_hits;
        }
        if (!batch.empty()) {
            mean_len[static_cast<size_t>(s)] = lsum / static_cast<double>(batch.size());
            map_score[static_cast<size_t>(s)] = static_cast<double>(seed_hits) / static_cast<double>(batch.size());
        }
        auto chem = detect_barcode_chemistry(samples[static_cast<size_t>(s)], whitelists);
        wl_score[static_cast<size_t>(s)] = chem.on_wl_1bp_frac;
    }

    if (n == 2) {
        return {0, 1, -1, -1, "2-stream bulk paired-end ATAC"};
    }

    int sample_idx = -1;
    if (n == 4) {
        // 4-stream SRA dump (I1 + R1 + CB + R2): identify the unique short (<12 bp) sample-index stream
        std::vector<int> short_idxs;
        for (int s = 0; s < 4; ++s) {
            if (mean_len[static_cast<size_t>(s)] > 0.0 && mean_len[static_cast<size_t>(s)] < 12.0 &&
                wl_score[static_cast<size_t>(s)] < 0.05 && map_score[static_cast<size_t>(s)] < 0.05) {
                short_idxs.push_back(s);
            }
        }
        if (short_idxs.size() != 1) {
            throw std::runtime_error(
                "Ambiguous 4-stream FASTQ input: expected exactly one short (<12 bp) sample-index stream alongside (R1, R2, CB)"
            );
        }
        sample_idx = short_idxs[0];
    }

    // 3 active streams (scATAC): pick CB as the stream with highest (wl_score - map_score), breaking ties by shorter length
    int cb_idx = -1;
    double best_cb_score = -1e9;
    for (int s = 0; s < n; ++s) {
        if (s == sample_idx) continue;
        // Biological R1/R2 have high genomic syncmer hit rate (~0.5-1.0); CB has either high wl_score or low map_score & short length
        const double sc = 3.0 * wl_score[static_cast<size_t>(s)] - 2.0 * map_score[static_cast<size_t>(s)]
            - 0.005 * mean_len[static_cast<size_t>(s)];
        if (sc > best_cb_score) {
            best_cb_score = sc;
            cb_idx = s;
        }
    }
    int r1_idx = -1, r2_idx = -1;
    for (int s = 0; s < n; ++s) {
        if (s == sample_idx || s == cb_idx) continue;
        if (r1_idx < 0) r1_idx = s;
        else r2_idx = s;
    }
    return {
        r1_idx, r2_idx, cb_idx, sample_idx,
        (n == 4)
            ? "4-stream SRA scATAC blind role detection (skipped <12 bp sample-index stream)"
            : "3-stream scATAC blind role detection (whitelist + genomic syncmer concordance)"
    };
}

// Helper: fast unsigned integer formatting to char buffer
inline char* append_u64(char* p, uint64_t v) {
    char tmp[24];
    int n = 0;
    do {
        tmp[n++] = static_cast<char>('0' + (v % 10ULL));
        v /= 10ULL;
    } while (v > 0ULL);
    while (n > 0) *p++ = tmp[--n];
    return p;
}

inline AlignSummary run_atac_alignment(const AlignConfig& cfg) {
#ifdef _OPENMP
    int n_threads = (cfg.threads > 0) ? cfg.threads : omp_get_max_threads();
    if (n_threads < 1) n_threads = 1;
#else
    int n_threads = 1;
#endif
    if (cfg.r1_paths.empty() || cfg.r1_paths.size() != cfg.r2_paths.size()) {
        throw std::runtime_error("r1_paths and r2_paths must be non-empty and equal length");
    }
    const bool has_cb = !cfg.cb_paths.empty();
    if (has_cb && cfg.cb_paths.size() != cfg.r1_paths.size()) {
        throw std::runtime_error("cb_paths length must match r1_paths length");
    }
    if (cfg.max_insert <= 0) {
        throw std::runtime_error("max_insert must be positive");
    }
    if (cfg.min_mapq < 0) {
        throw std::runtime_error("min_mapq must be non-negative");
    }

    MappedIndex idx;
    idx.open(cfg.index_path.c_str(), /*preload_sequential=*/true);
    const auto& contigs = idx.contigs();
    const uint32_t n_contigs = static_cast<uint32_t>(contigs.size());

    // Load candidate whitelists (if scATAC)
    std::vector<WhitelistTable> whitelists;
    if (has_cb) {
        whitelists.resize(cfg.whitelist_paths.size());
        for (size_t i = 0; i < cfg.whitelist_paths.size(); ++i) {
            const std::string wname = (i < cfg.whitelist_names.size()) ? cfg.whitelist_names[i] : cfg.whitelist_paths[i];
            whitelists[i].load_file(cfg.whitelist_paths[i].c_str(), wname);
        }
    }

    AlignSummary summary;
    summary.len_hist.fill(0);

    // Phase A: Probe first 50,000 CB reads for blind chemistry & multi-layout detection (ZERO FASTQ rewrite!)
    if (has_cb) {
        FastqReader cb_probe(cfg.cb_paths);
        std::vector<FastqRecord> probe_recs;
        cb_probe.read_batch(probe_recs, 50000);
        std::vector<std::string> probe_seqs;
        probe_seqs.reserve(probe_recs.size());
        for (const auto& r : probe_recs) probe_seqs.push_back(r.seq);
        summary.chemistry = detect_barcode_chemistry(probe_seqs, whitelists);
        if (cfg.strict_barcode_qc && summary.chemistry.is_truncated) {
            throw std::runtime_error(
                "Truncated ATAC barcode length (" + std::to_string(summary.chemistry.effective_bc_len) +
                " bp < 12 bp); pools ~10+ nuclei per barcode"
            );
        }
    } else {
        summary.chemistry.kind = ChemistryKind::BULK;
        summary.chemistry.mode_name = "bulk";
        summary.chemistry.whitelist_name = "none";
    }

    const bool use_wl = (summary.chemistry.kind == ChemistryKind::WHITELIST_SINGLE ||
                         summary.chemistry.kind == ChemistryKind::WHITELIST_MULTI);
    const WhitelistTable* active_wl = use_wl ? &whitelists[static_cast<size_t>(summary.chemistry.wl_index)] : nullptr;

    // Global exact-match whitelist counts for deferred Bayesian 1-bp MAP resolution
    std::vector<uint64_t> global_wl_counts(active_wl ? active_wl->size() : 0ULL, 0ULL);

    // Dynamic barcode string interning table for non-whitelist (combinatorial / passthrough / bulk) modes
    std::vector<std::string> nonwl_bcs;
    std::unordered_map<std::string, uint32_t> nonwl_map;
    if (!use_wl && !has_cb) {
        nonwl_bcs.push_back("BULK");
        nonwl_map["BULK"] = 0U;
    }

    // Deferred ambiguous 1-bp barcode candidates (< 0.5% of reads!)
    struct AmbigCand {
        uint8_t n_cands;
        int32_t ids[4];
        uint8_t quals[4];
    };
    std::vector<AmbigCand> ambig_table;

    // Coordinate-ordered 256 buckets across the genome (keeps peak RAM bounded AND sorts in parallel!)
    static constexpr uint32_t N_BUCKETS = 256U;
    const uint64_t total_span = std::max<uint64_t>(1ULL, idx.header().padded_bp);
    auto frag_bucket = [&](uint32_t cid, uint64_t rel_start) -> uint32_t {
        const uint64_t lin = contigs[static_cast<size_t>(cid)].offset + rel_start;
        uint64_t b = (lin * static_cast<uint64_t>(N_BUCKETS)) / total_span;
        if (b >= N_BUCKETS) b = N_BUCKETS - 1U;
        return static_cast<uint32_t>(b);
    };

    struct MappedFrag {
        uint64_t start;
        uint64_t end;
        uint32_t chrom_id;
        uint32_t bc_id;  // bit 31 = 1 -> deferred ambig_idx = bc_id & 0x7FFFFFFFU
    };

    // Spill-to-disk guard for massive >32M-fragment libraries (~768 MB in-memory buffer)
    static constexpr size_t MAX_INMEM_FRAGS = 32ULL << 20;
    std::vector<std::vector<MappedFrag>> buckets(N_BUCKETS);
    std::vector<FILE*> spill_fps(N_BUCKETS, nullptr);
    std::vector<std::string> spill_paths(N_BUCKETS);
    bool spilled = false;
    size_t inmem_frags = 0;

    static std::atomic<uint64_t> spill_nonce{0ULL};
    const uint64_t s_nonce = spill_nonce.fetch_add(1ULL, std::memory_order_relaxed);
    std::string spill_dir_prefix;
    if (!cfg.direct_shard_dir.empty()) {
        spill_dir_prefix = cfg.direct_shard_dir + "/.intaglio_spill";
    } else if (!cfg.out_fragments_path.empty()) {
        spill_dir_prefix = cfg.out_fragments_path + ".intaglio_spill";
    } else {
        const char* env_tmp = std::getenv("TMPDIR");
        std::string tdir = (env_tmp && *env_tmp) ? std::string(env_tmp) : std::string("/tmp");
        spill_dir_prefix = tdir + "/intaglio_spill";
    }
#if !defined(_WIN32)
    const unsigned long s_pid = static_cast<unsigned long>(::getpid());
#else
    const unsigned long s_pid = 0UL;
#endif
    auto spill_base = spill_dir_prefix + "_" + std::to_string(s_pid) + "_" + std::to_string(s_nonce);

    auto flush_all_to_spill = [&]() {
        if (!spilled) {
            spilled = true;
            for (uint32_t b = 0; b < N_BUCKETS; ++b) {
                spill_paths[b] = spill_base + "_" + std::to_string(b) + ".bin";
                spill_fps[b] = std::fopen(spill_paths[b].c_str(), "wb");
                if (!spill_fps[b]) throw std::runtime_error("Cannot open spill bucket file");
            }
        }
        for (uint32_t b = 0; b < N_BUCKETS; ++b) {
            if (!buckets[b].empty()) {
                if (std::fwrite(buckets[b].data(), sizeof(MappedFrag), buckets[b].size(), spill_fps[b]) != buckets[b].size()) {
                    throw std::runtime_error("Failed writing spill bucket");
                }
                buckets[b].clear();
            }
        }
        inmem_frags = 0;
    };

    auto cleanup_spills = [&]() {
        for (uint32_t b = 0; b < N_BUCKETS; ++b) {
            if (spill_fps[b]) { std::fclose(spill_fps[b]); spill_fps[b] = nullptr; }
            if (!spill_paths[b].empty()) std::remove(spill_paths[b].c_str());
        }
    };

    // Phase B: Stream FASTQ batches & align in parallel across OpenMP threads
    FastqReader r1_reader(cfg.r1_paths);
    FastqReader r2_reader(cfg.r2_paths);
    std::unique_ptr<FastqReader> cb_reader = has_cb ? std::make_unique<FastqReader>(cfg.cb_paths) : nullptr;

    static constexpr size_t BATCH_SIZE = 65536;
    std::vector<FastqRecord> b_r1, b_r2, b_cb;

    struct BatchResult {
        bool valid = false;
        uint32_t chrom_id = 0;
        uint64_t start = 0;
        uint64_t end = 0;
        BcExtractResult bc_wl;
        std::string bc_str;
    };
    std::vector<BatchResult> batch_out;
    std::vector<MateScratch> thread_sc1(static_cast<size_t>(n_threads));
    std::vector<MateScratch> thread_sc2(static_cast<size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) {
        thread_sc1[static_cast<size_t>(t)].hits.reserve(4096);
        thread_sc1[static_cast<size_t>(t)].clusters_fwd.reserve(256);
        thread_sc1[static_cast<size_t>(t)].clusters_rc.reserve(256);
        thread_sc1[static_cast<size_t>(t)].top_clusters.reserve(64);
        thread_sc2[static_cast<size_t>(t)].hits.reserve(4096);
        thread_sc2[static_cast<size_t>(t)].clusters_fwd.reserve(256);
        thread_sc2[static_cast<size_t>(t)].clusters_rc.reserve(256);
        thread_sc2[static_cast<size_t>(t)].top_clusters.reserve(64);
    }

    try {
        while (true) {
            size_t n1 = 0, n2 = 0, nc = 0;
            std::exception_ptr io_err = nullptr;
#ifdef _OPENMP
            #pragma omp parallel sections num_threads(std::min(n_threads, 3))
#endif
            {
#ifdef _OPENMP
                #pragma omp section
#endif
                {
                    try { n1 = r1_reader.read_batch(b_r1, BATCH_SIZE); }
                    catch (...) {
#ifdef _OPENMP
                        #pragma omp critical
#endif
                        if (!io_err) io_err = std::current_exception();
                    }
                }
#ifdef _OPENMP
                #pragma omp section
#endif
                {
                    try { n2 = r2_reader.read_batch(b_r2, BATCH_SIZE); }
                    catch (...) {
#ifdef _OPENMP
                        #pragma omp critical
#endif
                        if (!io_err) io_err = std::current_exception();
                    }
                }
#ifdef _OPENMP
                #pragma omp section
#endif
                {
                    if (has_cb) {
                        try { nc = cb_reader->read_batch(b_cb, BATCH_SIZE); }
                        catch (...) {
#ifdef _OPENMP
                            #pragma omp critical
#endif
                            if (!io_err) io_err = std::current_exception();
                        }
                    }
                }
            }
            if (io_err) std::rethrow_exception(io_err);
            if (!has_cb) nc = n1;
            if (n1 == 0 && n2 == 0 && (!has_cb || nc == 0)) break;
            if (n1 != n2 || (has_cb && nc != n1)) {
                throw std::runtime_error("Mismatched read counts across R1, R2, and CB FASTQ files");
            }

            summary.total_pairs += n1;
            batch_out.resize(n1);

            // Mid-stream adaptive multi-layout guard: handles sequentially concatenated multi-layout SRA files
            // (e.g. PRJNA1322323 / SRR35319940 where layout switches from s0_16_rc+GTGTAGAT to AAAAAAAA+s8_24_rc mid-file!).
            bool tried_midstream_redetect = false;
        retry_batch_after_layout_add:
            uint64_t batch_bc_exact = 0;
            uint64_t batch_bc_corr = 0;
            uint64_t batch_bc_rej = 0;

            std::exception_ptr align_err = nullptr;
#ifdef _OPENMP
            #pragma omp parallel num_threads(n_threads) reduction(+:batch_bc_exact,batch_bc_corr,batch_bc_rej)
#endif
            {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                MateScratch& sc1 = thread_sc1[static_cast<size_t>(tid)];
                MateScratch& sc2 = thread_sc2[static_cast<size_t>(tid)];

#ifdef _OPENMP
                #pragma omp for schedule(dynamic, 256)
#endif
                for (size_t i = 0; i < n1; ++i) {
                    if (align_err) continue;
                    try {
                        BatchResult& br = batch_out[i];
                        br.valid = false;

                        // In-flight barcode extraction BEFORE mapping -> skip off-whitelist reads immediately!
                        if (use_wl) {
                            br.bc_wl = extract_whitelist_barcode(
                                b_cb[i].seq.data(), b_cb[i].qual.data(),
                                static_cast<int>(b_cb[i].seq.size()),
                                static_cast<int>(b_cb[i].qual.size()),
                                summary.chemistry, *active_wl
                            );
                            if (br.bc_wl.wl_id == -1) {
                                ++batch_bc_rej;
                                continue;
                            }
                            if (br.bc_wl.is_exact) ++batch_bc_exact;
                            else ++batch_bc_corr;
                        } else if (has_cb) {
                            extract_nonwl_barcode(
                                b_cb[i].seq.data(),
                                static_cast<int>(b_cb[i].seq.size()),
                                summary.chemistry,
                                br.bc_str
                            );
                            if (br.bc_str.empty()) {
                                ++batch_bc_rej;
                                continue;
                            }
                            ++batch_bc_exact;
                        }

                        auto aln = align_read_pair(
                            idx,
                            b_r1[i].seq.data(), static_cast<int>(b_r1[i].seq.size()),
                            b_r2[i].seq.data(), static_cast<int>(b_r2[i].seq.size()),
                            cfg.max_insert,
                            cfg.min_mapq,
                            cfg.tn5_shift,
                            sc1, sc2,
                            b_r1[i].qual.data(), static_cast<int>(b_r1[i].qual.size()),
                            b_r2[i].qual.data(), static_cast<int>(b_r2[i].qual.size())
                        );
                        if (!aln.mapped) continue;
                        if (cfg.exclude_organelle && contigs[static_cast<size_t>(aln.contig_id)].is_organelle) continue;

                        br.valid = true;
                        br.chrom_id = static_cast<uint32_t>(aln.contig_id);
                        br.start = aln.frag_start;
                        br.end = aln.frag_end;
                    } catch (...) {
#ifdef _OPENMP
                        #pragma omp critical
#endif
                        if (!align_err) align_err = std::current_exception();
                    }
                }
            }
            if (align_err) std::rethrow_exception(align_err);

            if (use_wl && !tried_midstream_redetect && summary.chemistry.layouts.size() < 4 &&
                n1 >= 100 && batch_bc_rej * 5ULL >= n1 * 2ULL) {
                tried_midstream_redetect = true;
                std::vector<std::string> probe_b;
                const size_t step = std::max<size_t>(1, n1 / 8000);
                probe_b.reserve(std::min<size_t>(n1, 8000));
                for (size_t i = 0; i < n1; i += step) probe_b.push_back(b_cb[i].seq);
                std::vector<WhitelistTable> single_wl;
                // Probe directly against active_wl across all offsets/strands for any new layout!
                int new_off = -1;
                bool new_rc = false;
                size_t best_new_hits = 0;
                int max_blen = 0;
                for (const auto& s : probe_b) max_blen = std::max<int>(max_blen, static_cast<int>(s.size()));
                const int max_off = std::min(std::max(0, max_blen - active_wl->bc_len), 24);
                for (int off = 0; off <= max_off; ++off) {
                    for (int rci = 0; rci < 2; ++rci) {
                        const bool rc_flag = (rci == 1);
                        bool exists = false;
                        for (const auto& ex : summary.chemistry.layouts) {
                            if (ex.offset == off && ex.is_rc == rc_flag) { exists = true; break; }
                        }
                        if (exists) continue;
                        size_t hits = 0;
                        for (const auto& s : probe_b) {
                            if (static_cast<int>(s.size()) < off + active_wl->bc_len) continue;
                            uint64_t code = 0;
                            int npos = -1;
                            if (encode_dna_2bit_msb(s.data() + off, active_wl->bc_len, rc_flag, code, npos) == 0 &&
                                active_wl->find_exact(code) >= 0) {
                                ++hits;
                            }
                        }
                        if (hits > best_new_hits) {
                            best_new_hits = hits;
                            new_off = off;
                            new_rc = rc_flag;
                        }
                    }
                }
                if (new_off >= 0 && best_new_hits >= 25 &&
                    static_cast<double>(best_new_hits) >= 0.10 * static_cast<double>(probe_b.size())) {
                    BarcodeLayout nlay;
                    nlay.offset = new_off;
                    nlay.length = active_wl->bc_len;
                    nlay.is_rc = new_rc;
                    nlay.exact_frac = static_cast<double>(best_new_hits) / static_cast<double>(probe_b.size());
                    nlay.ham1_frac = nlay.exact_frac;
                    nlay.mode_label = "s" + std::to_string(new_off) + "_" +
                        std::to_string(new_off + active_wl->bc_len) + (new_rc ? "_rc" : "_fwd");
                    std::vector<uint8_t> mask(probe_b.size(), 0);
                    for (size_t pi = 0; pi < probe_b.size(); ++pi) {
                        const auto& s = probe_b[pi];
                        uint64_t code = 0; int npos = -1;
                        if (static_cast<int>(s.size()) >= new_off + active_wl->bc_len &&
                            encode_dna_2bit_msb(s.data() + new_off, active_wl->bc_len, new_rc, code, npos) == 0 &&
                            active_wl->find_exact(code) >= 0) {
                            mask[pi] = 1;
                        }
                    }
                    learn_empirical_flank(probe_b, mask, summary.chemistry.raw_len_mode, nlay);
                    summary.chemistry.layouts.push_back(std::move(nlay));
                    summary.chemistry.kind = ChemistryKind::WHITELIST_MULTI;
                    summary.chemistry.mode_name = "multi_layout:";
                    for (size_t li = 0; li < summary.chemistry.layouts.size(); ++li) {
                        if (li > 0) summary.chemistry.mode_name += "+";
                        summary.chemistry.mode_name += summary.chemistry.layouts[li].mode_label;
                    }
                    goto retry_batch_after_layout_add;
                }
            }

            summary.bc_exact_pairs += batch_bc_exact;
            summary.bc_corrected_pairs += batch_bc_corr;
            summary.bc_rejected_pairs += batch_bc_rej;

            // Scatter batch results deterministically into coordinate buckets
            for (size_t i = 0; i < n1; ++i) {
                const auto& br = batch_out[i];
                if (!br.valid) continue;
                uint32_t bc_id = 0;
                if (use_wl) {
                    if (br.bc_wl.wl_id >= 0) {
                        bc_id = static_cast<uint32_t>(br.bc_wl.wl_id);
                        if (br.bc_wl.is_exact) ++global_wl_counts[bc_id];
                    } else {
                        const uint32_t aidx = static_cast<uint32_t>(ambig_table.size());
                        AmbigCand ac{};
                        ac.n_cands = br.bc_wl.n_cands;
                        for (int j = 0; j < 4; ++j) {
                            ac.ids[j] = br.bc_wl.cand_ids[j];
                            ac.quals[j] = br.bc_wl.cand_quals[j];
                        }
                        ambig_table.push_back(ac);
                        bc_id = 0x80000000U | aidx;
                    }
                } else if (has_cb) {
                    auto it = nonwl_map.find(br.bc_str);
                    if (it == nonwl_map.end()) {
                        bc_id = static_cast<uint32_t>(nonwl_bcs.size());
                        nonwl_map.emplace(br.bc_str, bc_id);
                        nonwl_bcs.push_back(br.bc_str);
                    } else {
                        bc_id = it->second;
                    }
                }
                const uint32_t b = frag_bucket(br.chrom_id, br.start);
                buckets[b].push_back({br.start, br.end, br.chrom_id, bc_id});
                ++inmem_frags;
                ++summary.mapped_pairs;
            }
            if (inmem_frags >= MAX_INMEM_FRAGS) {
                flush_all_to_spill();
            }
        }

        if (spilled) {
            flush_all_to_spill();
            for (uint32_t b = 0; b < N_BUCKETS; ++b) {
                if (spill_fps[b]) { std::fclose(spill_fps[b]); spill_fps[b] = nullptr; }
            }
        }

        // Phase C: Resolve deferred ambiguous 1-bp whitelist barcodes using exact global empirical posterior
        std::vector<int32_t> resolved_ambig(ambig_table.size(), -1);
        for (size_t i = 0; i < ambig_table.size(); ++i) {
            resolved_ambig[i] = resolve_ambiguous_wl_barcode(
                ambig_table[i].ids, ambig_table[i].quals, ambig_table[i].n_cands, global_wl_counts
            );
        }

        // Prepare output fragments file (native BGZF if ends with .gz, else plain TSV)
        const bool write_frags = !cfg.out_fragments_path.empty();
        const bool want_bgzf = write_frags &&
            cfg.out_fragments_path.size() >= 3 &&
            cfg.out_fragments_path.compare(cfg.out_fragments_path.size() - 3, 3, ".gz") == 0;
#ifdef INTAGLIO_NO_ZLIB
        if (want_bgzf) {
            throw std::runtime_error(
                "INTAGLIO was compiled without zlib; cannot write gzip/BGZF .gz output (use plain .tsv or recompile with zlib)"
            );
        }
#endif
        struct OutFileGuard { FILE* f = nullptr; ~OutFileGuard() { if (f) std::fclose(f); } } out_guard;
        if (write_frags) {
            out_guard.f = std::fopen(cfg.out_fragments_path.c_str(), "wb");
            if (!out_guard.f) throw std::runtime_error("Cannot open output fragments file: " + cfg.out_fragments_path);
        }
        FILE* f_out = out_guard.f;

        // Optional direct per-chrom binary shards (for zero-copy from_fastqs() -> ChromatinDataset!)
        const bool write_direct = !cfg.direct_shard_dir.empty();
        // Compact observed barcode id -> dense cell_id [0..n_obs-1]
        // In non-direct mode we still track observed unique barcodes for QC count.
        const size_t max_bc_id = use_wl ? active_wl->size() : nonwl_bcs.size();
        std::vector<uint8_t> bc_seen(max_bc_id, 0);

        // Pre-format whitelist barcode strings only for seen IDs? Decoding 16-mer on the fly takes 5 ns!
        // Process buckets in parallel batches of `n_threads` buckets to keep RAM tiny AND output strictly ordered!
        std::vector<uint64_t> chrom_uniq_counts(n_contigs, 0ULL);

        // For direct shard output, collect compact per-chrom triplets (start, end, raw_bc_id)
        struct DirectTrip { int32_t start; int32_t end; int32_t bc_id; };
        std::vector<std::vector<DirectTrip>> direct_chrom_trips(write_direct ? n_contigs : 0U);

        const uint32_t chunk_b = static_cast<uint32_t>(std::max(1, n_threads));
        for (uint32_t b0 = 0; b0 < N_BUCKETS; b0 += chunk_b) {
            const uint32_t b1 = std::min<uint32_t>(N_BUCKETS, b0 + chunk_b);
            const uint32_t nb = b1 - b0;

            struct BucketOutput {
                std::vector<std::vector<uint8_t>> bgzf_blocks;
                std::string plain_text;
                uint64_t uniq = 0;
                uint64_t dups = 0;
                std::array<uint64_t, 1024> lhist{};
                std::vector<uint64_t> c_counts;
                std::vector<uint32_t> seen_bcs;
                std::vector<std::pair<uint32_t, DirectTrip>> direct_rows;
            };
            std::vector<BucketOutput> outs(nb);
            std::exception_ptr bkt_err = nullptr;

#ifdef _OPENMP
            #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
            for (uint32_t bi = 0; bi < nb; ++bi) {
                if (bkt_err) continue;
                try {
                const uint32_t b = b0 + bi;
                auto& bo = outs[bi];
                bo.lhist.fill(0);
                bo.c_counts.assign(n_contigs, 0ULL);

                std::vector<MappedFrag> frags;
                if (spilled) {
                    FILE* fp = std::fopen(spill_paths[b].c_str(), "rb");
                    if (fp) {
                        std::fseek(fp, 0, SEEK_END);
                        const long sz = std::ftell(fp);
                        std::fseek(fp, 0, SEEK_SET);
                        if (sz > 0) {
                            frags.resize(static_cast<size_t>(sz) / sizeof(MappedFrag));
                            if (std::fread(frags.data(), sizeof(MappedFrag), frags.size(), fp) != frags.size()) {
                                std::fclose(fp);
                                throw std::runtime_error("Failed reading spill bucket");
                            }
                        }
                        std::fclose(fp);
                    }
                } else {
                    frags.swap(buckets[b]);
                }

                // Resolve deferred ambiguous barcodes and filter unresolved
                size_t keep = 0;
                for (size_t i = 0; i < frags.size(); ++i) {
                    auto f = frags[i];
                    if (f.bc_id & 0x80000000U) {
                        const int32_t rid = resolved_ambig[f.bc_id & 0x7FFFFFFFU];
                        if (rid < 0) continue;
                        f.bc_id = static_cast<uint32_t>(rid);
                    }
                    frags[keep++] = f;
                }
                frags.resize(keep);
                if (frags.empty()) continue;

                // Exact deterministic sort by (chrom_id, start, end, canonical barcode order)
                std::sort(frags.begin(), frags.end(), [&](const MappedFrag& a, const MappedFrag& b) {
                    if (a.chrom_id != b.chrom_id) return a.chrom_id < b.chrom_id;
                    if (a.start != b.start) return a.start < b.start;
                    if (a.end != b.end) return a.end < b.end;
                    if (use_wl) return a.bc_id < b.bc_id;
                    return nonwl_bcs[a.bc_id] < nonwl_bcs[b.bc_id];
                });

                // Collapse identical (chrom, start, end, bc) PCR duplicates -> sum col5 count
                std::string text_buf;
                if (write_frags) text_buf.reserve(frags.size() * 36);
                char line_buf[256];
                char bc_tmp[64];

                size_t i = 0;
                while (i < frags.size()) {
                    size_t j = i + 1;
                    while (j < frags.size() &&
                           frags[j].chrom_id == frags[i].chrom_id &&
                           frags[j].start == frags[i].start &&
                           frags[j].end == frags[i].end &&
                           frags[j].bc_id == frags[i].bc_id) {
                        ++j;
                    }
                    const uint64_t cnt = static_cast<uint64_t>(j - i);
                    const auto& f = frags[i];
                    ++bo.uniq;
                    bo.dups += (cnt - 1ULL);
                    ++bo.c_counts[f.chrom_id];
                    bo.seen_bcs.push_back(f.bc_id);

                    const uint64_t flen = (f.end > f.start) ? (f.end - f.start) : 0ULL;
                    if (flen < 1024ULL) ++bo.lhist[static_cast<size_t>(flen)];

                    if (write_direct) {
                        if (f.start > static_cast<uint64_t>(INT32_MAX) || f.end > static_cast<uint64_t>(INT32_MAX)) {
                            throw std::runtime_error("Direct 32-bit shard coordinate exceeds INT32_MAX; use 64-bit fragments path");
                        }
                        bo.direct_rows.push_back({f.chrom_id, {static_cast<int32_t>(f.start), static_cast<int32_t>(f.end), static_cast<int32_t>(f.bc_id)}});
                    }

                    if (write_frags) {
                        const auto& cname = contigs[f.chrom_id].name;
                        const char* bc_ptr = nullptr;
                        size_t bc_len = 0;
                        if (use_wl) {
                            const uint64_t code = active_wl->codes[f.bc_id];
                            static constexpr char BASES[4] = {'A', 'C', 'G', 'T'};
                            const int L = active_wl->bc_len;
                            for (int p = 0; p < L; ++p) {
                                bc_tmp[p] = BASES[(code >> (2 * (L - 1 - p))) & 3ULL];
                            }
                            bc_ptr = bc_tmp;
                            bc_len = static_cast<size_t>(L);
                        } else {
                            bc_ptr = nonwl_bcs[f.bc_id].data();
                            bc_len = nonwl_bcs[f.bc_id].size();
                        }

                        if (cname.size() + bc_len + 48 < sizeof(line_buf)) {
                            char* p = line_buf;
                            std::memcpy(p, cname.data(), cname.size()); p += cname.size();
                            *p++ = '\t';
                            p = append_u64(p, f.start);
                            *p++ = '\t';
                            p = append_u64(p, f.end);
                            *p++ = '\t';
                            std::memcpy(p, bc_ptr, bc_len); p += bc_len;
                            *p++ = '\t';
                            p = append_u64(p, cnt);
                            *p++ = '\n';
                            text_buf.append(line_buf, static_cast<size_t>(p - line_buf));
                        } else {
                            text_buf.append(cname); text_buf.push_back('\t');
                            text_buf.append(std::to_string(f.start)); text_buf.push_back('\t');
                            text_buf.append(std::to_string(f.end)); text_buf.push_back('\t');
                            text_buf.append(bc_ptr, bc_len); text_buf.push_back('\t');
                            text_buf.append(std::to_string(cnt)); text_buf.push_back('\n');
                        }
                    }
                    i = j;
                }

                // Compress this bucket's text into BGZF blocks right inside the parallel region!
                if (write_frags && !text_buf.empty()) {
#ifndef INTAGLIO_NO_ZLIB
                    if (want_bgzf) {
                        static constexpr size_t BGZF_CHUNK = 65280;
                        size_t off = 0;
                        while (off < text_buf.size()) {
                            const size_t take = std::min(BGZF_CHUNK, text_buf.size() - off);
                            std::vector<uint8_t> blk;
                            bgzf_compress_block(
                                reinterpret_cast<const uint8_t*>(text_buf.data() + off),
                                take, blk, 3
                            );
                            bo.bgzf_blocks.push_back(std::move(blk));
                            off += take;
                        }
                    } else {
                        bo.plain_text.swap(text_buf);
                    }
#else
                    bo.plain_text.swap(text_buf);
#endif
                }
                } catch (...) {
#ifdef _OPENMP
                    #pragma omp critical
#endif
                    if (!bkt_err) bkt_err = std::current_exception();
                }
            }
            if (bkt_err) std::rethrow_exception(bkt_err);

            // Write compressed blocks & merge stats in strict deterministic bucket order
            for (uint32_t bi = 0; bi < nb; ++bi) {
                auto& bo = outs[bi];
                summary.unique_fragments += bo.uniq;
                summary.pcr_duplicates += bo.dups;
                for (int k = 0; k < 1024; ++k) summary.len_hist[static_cast<size_t>(k)] += bo.lhist[static_cast<size_t>(k)];
                for (uint32_t c = 0; c < n_contigs; ++c) chrom_uniq_counts[c] += bo.c_counts[c];
                for (uint32_t bid : bo.seen_bcs) {
                    if (bid < bc_seen.size()) bc_seen[bid] = 1;
                }
                if (write_direct) {
                    for (const auto& dr : bo.direct_rows) {
                        direct_chrom_trips[dr.first].push_back(dr.second);
                    }
                }
                if (write_frags) {
#ifndef INTAGLIO_NO_ZLIB
                    if (want_bgzf) {
                        for (const auto& blk : bo.bgzf_blocks) {
                            if (std::fwrite(blk.data(), 1, blk.size(), f_out) != blk.size()) {
                                throw std::runtime_error("Failed writing BGZF block");
                            }
                        }
                    } else if (!bo.plain_text.empty()) {
                        if (std::fwrite(bo.plain_text.data(), 1, bo.plain_text.size(), f_out) != bo.plain_text.size()) {
                            throw std::runtime_error("Failed writing TSV fragments");
                        }
                    }
#else
                    if (!bo.plain_text.empty()) {
                        if (std::fwrite(bo.plain_text.data(), 1, bo.plain_text.size(), f_out) != bo.plain_text.size()) {
                            throw std::runtime_error("Failed writing TSV fragments");
                        }
                    }
#endif
                }
            }
        }

        if (write_frags) {
#ifndef INTAGLIO_NO_ZLIB
            if (want_bgzf) {
                if (std::fwrite(BGZF_EOF_BLOCK, 1, sizeof(BGZF_EOF_BLOCK), f_out) != sizeof(BGZF_EOF_BLOCK)) {
                    throw std::runtime_error("Failed writing BGZF EOF block");
                }
            }
#endif
            if (out_guard.f) { std::fclose(out_guard.f); out_guard.f = nullptr; }
            f_out = nullptr;
        }
        cleanup_spills();

        // Count unique observed barcodes & remap dense cell_ids for direct zero-copy dataset mode
        std::vector<int32_t> raw_to_dense(bc_seen.size(), -1);
        for (size_t i = 0; i < bc_seen.size(); ++i) {
            if (bc_seen[i]) {
                raw_to_dense[i] = static_cast<int32_t>(summary.n_unique_barcodes);
                ++summary.n_unique_barcodes;
                if (write_direct) {
                    summary.direct_barcodes.push_back(
                        use_wl ? active_wl->barcode_string(static_cast<int32_t>(i)) : nonwl_bcs[i]
                    );
                }
            }
        }

        // Write direct INTAGLIO per-chrom binary shards & compute exact cell nfrag / GC moments from mmap seq2bit!
        if (write_direct && summary.n_unique_barcodes > 0) {
            const size_t nc = static_cast<size_t>(summary.n_unique_barcodes);
            summary.direct_cell_nfrag.assign(nc, 0ULL);
            summary.direct_cell_collisions.assign(nc, 0ULL);
            summary.direct_cell_gc_moments.assign(nc * 4ULL, 0.0);

            const bool has_pooled = (n_contigs > 256U);
            struct PoolGuard { FILE* f = nullptr; ~PoolGuard() { if (f) std::fclose(f); } } pool_guard;
            if (has_pooled) {
                std::string ppath = cfg.direct_shard_dir + "/chr_pooled.bin";
                pool_guard.f = std::fopen(ppath.c_str(), "wb");
                if (!pool_guard.f) throw std::runtime_error("Cannot open direct chr_pooled.bin");
            }
            FILE* f_pool = pool_guard.f;
            // Track active 2-most-recent fragment ends per cell on current chrom for exact diploid >2 collision detection
            std::vector<int32_t> active_e1(nc, -1);
            std::vector<int32_t> active_e2(nc, -1);

            for (uint32_t c = 0; c < n_contigs; ++c) {
                auto& trips = direct_chrom_trips[c];
                const uint64_t coff = contigs[c].offset;
                if (!trips.empty()) {
                    std::fill(active_e1.begin(), active_e1.end(), -1);
                    std::fill(active_e2.begin(), active_e2.end(), -1);
                }
                for (auto& tr : trips) {
                    const int32_t cell = raw_to_dense[static_cast<size_t>(tr.bc_id)];
                    tr.bc_id = cell;
                    const size_t cu = static_cast<size_t>(cell);
                    ++summary.direct_cell_nfrag[cu];
                    // Exact diploid >2-overlap collision sweep (trips are sorted by start!)
                    if (active_e1[cu] > tr.start && active_e2[cu] > tr.start) {
                        ++summary.direct_cell_collisions[cu];
                    }
                    if (tr.end >= active_e1[cu]) {
                        active_e2[cu] = active_e1[cu];
                        active_e1[cu] = tr.end;
                    } else if (tr.end > active_e2[cu]) {
                        active_e2[cu] = tr.end;
                    }
                    // Exact fragment GC Legendre moments [1, P1, P2, P3] directly from 2-bit packed genome!
                    const uint64_t flen = static_cast<uint64_t>(std::max<int32_t>(1, tr.end - tr.start));
                    const uint32_t gc_cnt = idx.count_gc_in_span(coff + static_cast<uint64_t>(tr.start), coff + static_cast<uint64_t>(tr.end));
                    const double g = static_cast<double>(gc_cnt) / static_cast<double>(flen);
                    const double x = 2.0 * g - 1.0;
                    double* gm = &summary.direct_cell_gc_moments[cu * 4ULL];
                    gm[0] += 1.0;
                    gm[1] += x;
                    gm[2] += 0.5 * (3.0 * x * x - 1.0);
                    gm[3] += 0.5 * (5.0 * x * x * x - 3.0 * x);
                }
                if (has_pooled && c >= 255U) {
                    // Matches read_chrom_shard: 4 int32s (start, end, cell_id, cid)
                    std::vector<int32_t> quad(trips.size() * 4ULL);
                    for (size_t ti = 0; ti < trips.size(); ++ti) {
                        quad[ti * 4 + 0] = trips[ti].start;
                        quad[ti * 4 + 1] = trips[ti].end;
                        quad[ti * 4 + 2] = trips[ti].bc_id;
                        quad[ti * 4 + 3] = static_cast<int32_t>(c);
                    }
                    if (!quad.empty()) std::fwrite(quad.data(), sizeof(int32_t), quad.size(), f_pool);
                } else {
                    std::string cpath = cfg.direct_shard_dir + "/chr_" + std::to_string(c) + ".bin";
                    FILE* fc = std::fopen(cpath.c_str(), "wb");
                    if (!fc) throw std::runtime_error("Cannot open direct chr shard");
                    if (!trips.empty()) std::fwrite(trips.data(), sizeof(DirectTrip), trips.size(), fc);
                    std::fclose(fc);
                }
            }
            if (pool_guard.f) { std::fclose(pool_guard.f); pool_guard.f = nullptr; }
        }

        // Empirical high-copy organelle detection (catches header-stripped mtDNA/cpDNA too!)
        std::vector<double> auto_dens;
        for (uint32_t c = 0; c < n_contigs; ++c) {
            if (!contigs[c].is_organelle && contigs[c].length >= 1000000ULL && chrom_uniq_counts[c] > 0) {
                auto_dens.push_back(static_cast<double>(chrom_uniq_counts[c]) / static_cast<double>(contigs[c].length));
            }
        }
        double med_dens = 0.0;
        if (!auto_dens.empty()) {
            std::sort(auto_dens.begin(), auto_dens.end());
            med_dens = auto_dens[auto_dens.size() / 2];
        }
        for (uint32_t c = 0; c < n_contigs; ++c) {
            bool is_org = (contigs[c].is_organelle != 0U);
            if (!is_org && med_dens > 0.0 && contigs[c].length >= 10000ULL && contigs[c].length <= 250000ULL) {
                const double dens = static_cast<double>(chrom_uniq_counts[c]) / static_cast<double>(contigs[c].length);
                const double share = static_cast<double>(chrom_uniq_counts[c]) / static_cast<double>(std::max<uint64_t>(1ULL, summary.unique_fragments));
                if (dens > 50.0 * med_dens && share >= 0.01) {
                    is_org = true;
                }
            }
            if (is_org) {
                summary.organelle_contigs.push_back(contigs[c].name);
                summary.organelle_fragments += chrom_uniq_counts[c];
            }
        }
    } catch (...) {
        cleanup_spills();
        throw;
    }

    return summary;
}

} // namespace intaglio_aligner
