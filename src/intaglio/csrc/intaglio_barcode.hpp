// INTAGLIO native C++20/OpenMP blind ATAC barcode chemistry detector,
// per-read multi-layout extractor, Bayesian 1-bp Hamming whitelist corrector,
// and positional-entropy combinatorial linker stripper.
// Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. MIT License.
#pragma once

#include "intaglio_index.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef INTAGLIO_NO_ZLIB
#include <zlib.h>
#endif

namespace intaglio_aligner {

// Encode ASCII DNA of length L <= 32 into 2-bit uint64_t (MSB = pos 0, LSB = pos L-1).
// Returns number of non-ACGT ('N') bases; if n_count == 1, sets n_pos to its index in [0, L-1].
inline int encode_dna_2bit_msb(const char* s, int L, bool rc, uint64_t& out_code, int& n_pos) {
    uint64_t code = 0;
    int n_cnt = 0;
    n_pos = -1;
    for (int i = 0; i < L; ++i) {
        const char ch = rc ? s[L - 1 - i] : s[i];
        const int8_t b = ascii_to_2bit(static_cast<uint8_t>(ch));
        if (b < 0) {
            ++n_cnt;
            n_pos = i;
            code = (code << 2);
        } else {
            const uint64_t ub = rc ? (3ULL - static_cast<uint64_t>(b)) : static_cast<uint64_t>(b);
            code = (code << 2) | ub;
        }
    }
    out_code = code;
    return n_cnt;
}

inline std::string decode_dna_2bit_msb(uint64_t code, int L) {
    static constexpr char BASES[4] = {'A', 'C', 'G', 'T'};
    std::string out(static_cast<size_t>(L), 'A');
    for (int i = 0; i < L; ++i) {
        const unsigned shift = static_cast<unsigned>(2 * (L - 1 - i));
        out[static_cast<size_t>(i)] = BASES[(code >> shift) & 3ULL];
    }
    return out;
}

// Fast open-addressed whitelist table supporting both compact .iwl.gz and plain/gz text files.
class WhitelistTable {
public:
    std::string name;
    int bc_len = 0;
    std::vector<uint64_t> codes;  // wl_id -> 2-bit MSB code

    void clear() {
        name.clear();
        bc_len = 0;
        codes.clear();
        table_keys_.clear();
        table_ids_.clear();
        mask_ = 0;
    }

    bool empty() const { return codes.empty(); }
    size_t size() const { return codes.size(); }

    void load_file(const char* path, std::string wl_name = "") {
        clear();
        if (!path || !*path) throw std::runtime_error("Whitelist path must be non-empty");
        name = wl_name.empty() ? std::string(path) : std::move(wl_name);

        // Read full uncompressed payload (works for plain text, .txt.gz, and compact .iwl.gz)
        std::vector<uint8_t> raw;
#ifndef INTAGLIO_NO_ZLIB
        gzFile gz = gzopen(path, "rb");
        if (!gz) throw std::runtime_error(std::string("Cannot open whitelist: ") + path);
        struct GzGuard { gzFile f; ~GzGuard() { if (f) gzclose(f); } } guard{gz};
        gzbuffer(gz, 1 << 18);
        uint8_t buf[65536];
        while (true) {
            int got = gzread(gz, buf, sizeof(buf));
            if (got < 0) throw std::runtime_error("I/O or gzip error reading whitelist");
            if (got == 0) break;
            raw.insert(raw.end(), buf, buf + got);
        }
#else
        FILE* fp = std::fopen(path, "rb");
        if (!fp) throw std::runtime_error(std::string("Cannot open whitelist: ") + path);
        struct FGuard { FILE* f; ~FGuard() { if (f) std::fclose(f); } } guard{fp};
        uint8_t buf[65536];
        bool first_chunk = true;
        while (true) {
            size_t got = std::fread(buf, 1, sizeof(buf), fp);
            if (got == 0) break;
            if (first_chunk && got >= 2 && buf[0] == 0x1FU && buf[1] == 0x8BU) {
                throw std::runtime_error(std::string("INTAGLIO was compiled without zlib; cannot read gzip-compressed whitelist: ") + path);
            }
            first_chunk = false;
            raw.insert(raw.end(), buf, buf + got);
        }
#endif
        if (raw.size() >= 12 && std::memcmp(raw.data(), "IWL1", 4) == 0) {
            uint32_t klen = 0, n_bc = 0;
            std::memcpy(&klen, raw.data() + 4, 4);
            std::memcpy(&n_bc, raw.data() + 8, 4);
            if (klen == 0 || klen > 32) throw std::runtime_error("Invalid IWL1 barcode length");
            if (static_cast<size_t>(n_bc) > raw.size() - 12U) {
                throw std::runtime_error("Truncated or corrupt IWL1 whitelist header");
            }
            bc_len = static_cast<int>(klen);
            const uint64_t max_code = (klen == 32U) ? ~0ULL : ((1ULL << (2U * klen)) - 1ULL);
            codes.reserve(n_bc);
            size_t pos = 12;
            uint64_t prev = 0;
            for (uint32_t i = 0; i < n_bc; ++i) {
                uint64_t delta = 0;
                unsigned shift = 0;
                bool terminated = false;
                while (pos < raw.size()) {
                    const uint8_t b = raw[pos++];
                    if (shift >= 64U || (shift == 63U && (b & 0x7EU) != 0U)) {
                        throw std::runtime_error("Corrupt IWL1 varint overflow");
                    }
                    delta |= static_cast<uint64_t>(b & 0x7FU) << shift;
                    if ((b & 0x80U) == 0U) { terminated = true; break; }
                    shift += 7U;
                }
                if (!terminated) throw std::runtime_error("Truncated IWL1 varint payload");
                if (delta > max_code - prev) throw std::runtime_error("Corrupt IWL1 barcode code out of range");
                prev += delta;
                codes.push_back(prev);
            }
        } else {
            // Plain text: 1 barcode per line
            size_t pos = 0;
            while (pos < raw.size()) {
                size_t end = pos;
                while (end < raw.size() && raw[end] != '\n' && raw[end] != '\r') ++end;
                size_t len = end - pos;
                while (len > 0 && (raw[pos] == ' ' || raw[pos] == '\t')) { ++pos; --len; }
                while (len > 0 && (raw[pos + len - 1] == ' ' || raw[pos + len - 1] == '\t')) --len;
                if (len > 0 && len <= 32) {
                    if (bc_len == 0) bc_len = static_cast<int>(len);
                    if (static_cast<int>(len) == bc_len) {
                        uint64_t code = 0;
                        int npos = -1;
                        if (encode_dna_2bit_msb(reinterpret_cast<const char*>(raw.data() + pos), bc_len, false, code, npos) == 0) {
                            codes.push_back(code);
                        }
                    }
                }
                pos = end;
                while (pos < raw.size() && (raw[pos] == '\n' || raw[pos] == '\r')) ++pos;
            }
            std::sort(codes.begin(), codes.end());
            codes.erase(std::unique(codes.begin(), codes.end()), codes.end());
        }
        build_hash_table();
    }

    inline int32_t find_exact(uint64_t code) const {
        if (table_ids_.empty()) return -1;
        uint64_t slot = splitmix64_h(code) & mask_;
        while (true) {
            const int32_t id = table_ids_[slot];
            if (id < 0) return -1;
            if (table_keys_[slot] == code) return id;
            slot = (slot + 1ULL) & mask_;
        }
    }

    // Find all 1-bp Hamming whitelist neighbors (or 4-base substitutions at a single N position).
    // Returns number of matching neighbors written to out_ids/out_pos (up to max_out).
    inline int find_hamming1(
        uint64_t code,
        int n_cnt,
        int n_pos,
        int32_t* out_ids,
        uint8_t* out_pos,
        int max_out
    ) const {
        if (table_ids_.empty() || n_cnt > 1) return 0;
        int found = 0;
        if (n_cnt == 1) {
            const unsigned shift = static_cast<unsigned>(2 * (bc_len - 1 - n_pos));
            const uint64_t cleared = code & ~(3ULL << shift);
            for (uint64_t b = 0; b < 4ULL; ++b) {
                const int32_t id = find_exact(cleared | (b << shift));
                if (id >= 0 && found < max_out) {
                    out_ids[found] = id;
                    out_pos[found] = static_cast<uint8_t>(n_pos);
                    ++found;
                }
            }
            return found;
        }
        for (int pos = 0; pos < bc_len; ++pos) {
            const unsigned shift = static_cast<unsigned>(2 * (bc_len - 1 - pos));
            for (uint64_t d = 1ULL; d <= 3ULL; ++d) {
                const uint64_t cand = code ^ (d << shift);
                const int32_t id = find_exact(cand);
                if (id >= 0) {
                    if (found < max_out) {
                        out_ids[found] = id;
                        out_pos[found] = static_cast<uint8_t>(pos);
                    }
                    ++found;
                }
            }
        }
        return std::min(found, max_out);
    }

    std::string barcode_string(int32_t id) const {
        return decode_dna_2bit_msb(codes[static_cast<size_t>(id)], bc_len);
    }

private:
    void build_hash_table() {
        size_t cap = 16;
        while (cap < codes.size() * 2 + 16) cap <<= 1;
        table_keys_.assign(cap, 0ULL);
        table_ids_.assign(cap, -1);
        mask_ = static_cast<uint64_t>(cap - 1);
        for (size_t i = 0; i < codes.size(); ++i) {
            uint64_t slot = splitmix64_h(codes[i]) & mask_;
            while (table_ids_[slot] >= 0) slot = (slot + 1ULL) & mask_;
            table_keys_[slot] = codes[i];
            table_ids_[slot] = static_cast<int32_t>(i);
        }
    }

    std::vector<uint64_t> table_keys_;
    std::vector<int32_t> table_ids_;
    uint64_t mask_ = 0;
};

struct BarcodeLayout {
    int offset = 0;
    int length = 16;
    bool is_rc = false;
    double exact_frac = 0.0;
    double ham1_frac = 0.0;
    // Empirically learned flank consensus around [offset, offset + length) for tie-breaking in multi-layout runs
    int flank_start = 0;
    std::string flank_consensus;
    std::string mode_label;
};

struct VariableSpan {
    int start = 0;
    int end = 0;
};

enum class ChemistryKind : int {
    BULK = 0,
    WHITELIST_SINGLE = 1,
    WHITELIST_MULTI = 2,
    COMBINATORIAL_DELINKED = 3,
    PASSTHROUGH = 4,
};

struct BarcodeChemistry {
    ChemistryKind kind = ChemistryKind::PASSTHROUGH;
    std::string mode_name = "passthrough";
    std::string whitelist_name = "none";
    int wl_index = -1;                 // index into candidate WhitelistTable vector
    int raw_len_mode = 0;
    int effective_bc_len = 0;
    int n_sampled = 0;
    double on_wl_exact_frac = 0.0;
    double on_wl_1bp_frac = 0.0;
    bool is_truncated = false;
    std::vector<BarcodeLayout> layouts;      // active layouts for WHITELIST_SINGLE / WHITELIST_MULTI
    std::vector<VariableSpan> var_spans;     // active variable blocks for COMBINATORIAL_DELINKED
    std::vector<VariableSpan> linker_spans;  // detected constant linkers for diagnostics
    std::vector<double> pos_entropy;         // per-position Shannon entropy (bits)
};

// Learn empirical flank consensus immediately adjacent to [off, off + bc_len) from reads matching layout
inline void learn_empirical_flank(
    const std::vector<std::string>& samples,
    const std::vector<uint8_t>& matched_mask,
    int raw_len_mode,
    BarcodeLayout& lay
) {
    int f_start = 0, f_len = 0;
    if (lay.offset >= 4) {
        f_len = std::min(8, lay.offset);
        f_start = lay.offset - f_len;
    } else if (raw_len_mode - (lay.offset + lay.length) >= 4) {
        f_start = lay.offset + lay.length;
        f_len = std::min(8, raw_len_mode - f_start);
    } else {
        lay.flank_start = 0;
        lay.flank_consensus.clear();
        return;
    }
    std::vector<std::array<int, 4>> cnt(static_cast<size_t>(f_len), {0, 0, 0, 0});
    int n_used = 0;
    for (size_t i = 0; i < samples.size(); ++i) {
        if (!matched_mask[i]) continue;
        const auto& s = samples[i];
        if (static_cast<int>(s.size()) < f_start + f_len) continue;
        for (int p = 0; p < f_len; ++p) {
            const int8_t b = ascii_to_2bit(static_cast<uint8_t>(s[static_cast<size_t>(f_start + p)]));
            if (b >= 0) ++cnt[static_cast<size_t>(p)][static_cast<size_t>(b)];
        }
        ++n_used;
    }
    if (n_used < 20) return;
    static constexpr char BASES[4] = {'A', 'C', 'G', 'T'};
    std::string cons(static_cast<size_t>(f_len), 'N');
    int informative = 0;
    for (int p = 0; p < f_len; ++p) {
        int best_b = 0, best_c = 0, tot = 0;
        for (int b = 0; b < 4; ++b) {
            tot += cnt[static_cast<size_t>(p)][static_cast<size_t>(b)];
            if (cnt[static_cast<size_t>(p)][static_cast<size_t>(b)] > best_c) {
                best_c = cnt[static_cast<size_t>(p)][static_cast<size_t>(b)];
                best_b = b;
            }
        }
        if (tot > 0 && static_cast<double>(best_c) / static_cast<double>(tot) >= 0.45) {
            cons[static_cast<size_t>(p)] = BASES[best_b];
            ++informative;
        }
    }
    if (informative >= 3) {
        lay.flank_start = f_start;
        lay.flank_consensus = std::move(cons);
    }
}

inline int flank_match_score(const char* seq, int seq_len, const BarcodeLayout& lay) {
    if (lay.flank_consensus.empty()) return 0;
    const int flen = static_cast<int>(lay.flank_consensus.size());
    if (seq_len < lay.flank_start + flen) return -10;
    int score = 0;
    for (int i = 0; i < flen; ++i) {
        const char exp_c = lay.flank_consensus[static_cast<size_t>(i)];
        if (exp_c == 'N') continue;
        const char got_c = static_cast<char>(std::toupper(static_cast<unsigned char>(seq[lay.flank_start + i])));
        score += (got_c == exp_c) ? 2 : -1;
    }
    return score;
}

// Blind chemistry auto-detector covering:
//  - Single-layout 10x Multiome / scATAC (any offset, fwd/rc, dark cycles, leading offsets, adapter tails)
//  - Per-read multi-layout 10x runs (e.g. SRR35319940 mixing AAAAAAAA+16bp and 16bp+GTGTAGAT)
//  - Non-10x combinatorial/split-pool barcodes with internal constant linkers (e.g. PRJNA1245282)
//  - Arbitrary custom passthrough barcodes & <12bp truncation flagging
inline BarcodeChemistry detect_barcode_chemistry(
    const std::vector<std::string>& samples,
    const std::vector<WhitelistTable>& whitelists
) {
    BarcodeChemistry chem;
    chem.n_sampled = static_cast<int>(samples.size());
    if (samples.empty()) {
        chem.kind = ChemistryKind::BULK;
        chem.mode_name = "bulk";
        return chem;
    }

    // Modal barcode length
    std::unordered_map<int, int> len_hist;
    int max_len = 0;
    for (const auto& s : samples) {
        const int L = static_cast<int>(s.size());
        ++len_hist[L];
        if (L > max_len) max_len = L;
    }
    int best_len = 0, best_lcnt = -1;
    for (const auto& kv : len_hist) {
        if (kv.second > best_lcnt || (kv.second == best_lcnt && kv.first > best_len)) {
            best_lcnt = kv.second;
            best_len = kv.first;
        }
    }
    chem.raw_len_mode = best_len;

    const double inv_n = 1.0 / static_cast<double>(samples.size());

    // Compute per-position Shannon entropy across reads of modal length
    if (best_len > 0 && best_len <= 128) {
        std::vector<std::array<int, 4>> pos_cnt(static_cast<size_t>(best_len), {0, 0, 0, 0});
        for (const auto& s : samples) {
            if (static_cast<int>(s.size()) != best_len) continue;
            for (int p = 0; p < best_len; ++p) {
                const int8_t b = ascii_to_2bit(static_cast<uint8_t>(s[static_cast<size_t>(p)]));
                if (b >= 0) ++pos_cnt[static_cast<size_t>(p)][static_cast<size_t>(b)];
            }
        }
        chem.pos_entropy.resize(static_cast<size_t>(best_len), 0.0);
        for (int p = 0; p < best_len; ++p) {
            int tot = 0;
            for (int b = 0; b < 4; ++b) tot += pos_cnt[static_cast<size_t>(p)][static_cast<size_t>(b)];
            double H = 0.0;
            if (tot > 0) {
                for (int b = 0; b < 4; ++b) {
                    const double pr = static_cast<double>(pos_cnt[static_cast<size_t>(p)][static_cast<size_t>(b)]) / static_cast<double>(tot);
                    if (pr > 0.0) H -= pr * std::log2(pr);
                }
            }
            chem.pos_entropy[static_cast<size_t>(p)] = H;
        }
    }

    // Phase 1: Score all candidate whitelists x sliding offsets x strand (fwd/rc)
    int win_wl = -1;
    int win_off = -1;
    bool win_rc = false;
    double win_exact = 0.0;

    const size_t scan_n = std::min<size_t>(samples.size(), 8000);
    for (int wi = 0; wi < static_cast<int>(whitelists.size()); ++wi) {
        const auto& wl = whitelists[static_cast<size_t>(wi)];
        if (wl.empty() || max_len < wl.bc_len) continue;
        const int max_off = std::min(max_len - wl.bc_len, 24);
        for (int off = 0; off <= max_off; ++off) {
            int cf = 0, cr = 0;
            for (size_t i = 0; i < scan_n; ++i) {
                const auto& s = samples[i];
                if (static_cast<int>(s.size()) < off + wl.bc_len) continue;
                uint64_t code = 0;
                int npos = -1;
                if (encode_dna_2bit_msb(s.data() + off, wl.bc_len, false, code, npos) == 0) {
                    if (wl.find_exact(code) >= 0) ++cf;
                    const uint64_t rc_code = revcomp_2bit(code, wl.bc_len);
                    if (wl.find_exact(rc_code) >= 0) ++cr;
                }
            }
            const double ff = static_cast<double>(cf) / static_cast<double>(scan_n);
            const double fr = static_cast<double>(cr) / static_cast<double>(scan_n);
            if (ff > win_exact) { win_exact = ff; win_wl = wi; win_off = off; win_rc = false; }
            if (fr > win_exact) { win_exact = fr; win_wl = wi; win_off = off; win_rc = true; }
        }
    }

    // Confirm on full sample & discover any secondary layouts on residual reads (multi-layout runs!)
    if (win_wl >= 0 && win_exact >= 0.08) {
        const auto& wl = whitelists[static_cast<size_t>(win_wl)];
        std::vector<uint8_t> covered(samples.size(), 0);
        std::vector<BarcodeLayout> found_layouts;

        auto make_label = [&](int off, bool rc) {
            if (best_len == wl.bc_len && off == 0) {
                return std::string("exact_") + std::to_string(wl.bc_len) + (rc ? "_rc" : "_fwd");
            }
            return "s" + std::to_string(off) + "_" + std::to_string(off + wl.bc_len) + (rc ? "_rc" : "_fwd");
        };

        // Evaluate primary layout on full sample
        auto add_layout = [&](int off, bool rc) {
            std::vector<uint8_t> this_mask(samples.size(), 0);
            int c_exact = 0, c_h1 = 0;
            int32_t tmp_ids[8];
            uint8_t tmp_pos[8];
            for (size_t i = 0; i < samples.size(); ++i) {
                if (covered[i]) continue;
                const auto& s = samples[i];
                if (static_cast<int>(s.size()) < off + wl.bc_len) continue;
                uint64_t code = 0;
                int npos = -1;
                const int nc = encode_dna_2bit_msb(s.data() + off, wl.bc_len, rc, code, npos);
                if (nc == 0 && wl.find_exact(code) >= 0) {
                    ++c_exact;
                    this_mask[i] = 1;
                    covered[i] = 1;
                } else if (nc <= 1 && wl.find_hamming1(code, nc, npos, tmp_ids, tmp_pos, 4) > 0) {
                    ++c_h1;
                }
            }
            BarcodeLayout lay;
            lay.offset = off;
            lay.length = wl.bc_len;
            lay.is_rc = rc;
            lay.exact_frac = static_cast<double>(c_exact) * inv_n;
            lay.ham1_frac = static_cast<double>(c_exact + c_h1) * inv_n;
            lay.mode_label = make_label(off, rc);
            learn_empirical_flank(samples, this_mask, best_len, lay);
            found_layouts.push_back(std::move(lay));
        };

        add_layout(win_off, win_rc);

        // Scan residual uncovered reads for secondary layouts (e.g., SRR35319940 mixed two-layout files!)
        const int max_off = std::min(max_len - wl.bc_len, 24);
        for (int round = 0; round < 2; ++round) {
            int sec_off = -1;
            bool sec_rc = false;
            int sec_cnt = 0;
            for (int off = 0; off <= max_off; ++off) {
                for (int rci = 0; rci < 2; ++rci) {
                    const bool rc = (rci == 1);
                    bool already = false;
                    for (const auto& ex : found_layouts) {
                        if (ex.offset == off && ex.is_rc == rc) { already = true; break; }
                    }
                    if (already) continue;
                    int cnt = 0;
                    for (size_t i = 0; i < samples.size(); ++i) {
                        if (covered[i]) continue;
                        const auto& s = samples[i];
                        if (static_cast<int>(s.size()) < off + wl.bc_len) continue;
                        uint64_t code = 0;
                        int npos = -1;
                        if (encode_dna_2bit_msb(s.data() + off, wl.bc_len, rc, code, npos) == 0 &&
                            wl.find_exact(code) >= 0) {
                            ++cnt;
                        }
                    }
                    if (cnt > sec_cnt) {
                        sec_cnt = cnt;
                        sec_off = off;
                        sec_rc = rc;
                    }
                }
            }
            // Random 16-mer exact collision rate is 0.017%; >= 5% (>= 50 reads) is > 250x enriched!
            if (sec_cnt >= 50 && (static_cast<double>(sec_cnt) * inv_n) >= 0.05) {
                add_layout(sec_off, sec_rc);
            } else {
                break;
            }
        }

        // Compute total exact and total (exact + 1-bp Hamming) coverage across active layouts
        int tot_exact = 0, tot_1bp = 0;
        int32_t tmp_ids[8];
        uint8_t tmp_pos[8];
        for (size_t i = 0; i < samples.size(); ++i) {
            if (covered[i]) {
                ++tot_exact;
                ++tot_1bp;
                continue;
            }
            const auto& s = samples[i];
            for (const auto& lay : found_layouts) {
                if (static_cast<int>(s.size()) < lay.offset + lay.length) continue;
                uint64_t code = 0;
                int npos = -1;
                const int nc = encode_dna_2bit_msb(s.data() + lay.offset, lay.length, lay.is_rc, code, npos);
                if (nc <= 1 && wl.find_hamming1(code, nc, npos, tmp_ids, tmp_pos, 4) > 0) {
                    ++tot_1bp;
                    break;
                }
            }
        }
        const double exact_frac = static_cast<double>(tot_exact) * inv_n;
        const double ham1_frac = static_cast<double>(tot_1bp) * inv_n;

        // Clear statistical enrichment over 0.017% exact / 0.84% 1-bp null background
        if (exact_frac >= 0.25 || ham1_frac >= 0.35) {
            chem.wl_index = win_wl;
            chem.whitelist_name = wl.name;
            chem.on_wl_exact_frac = exact_frac;
            chem.on_wl_1bp_frac = ham1_frac;
            chem.effective_bc_len = wl.bc_len;
            chem.is_truncated = (wl.bc_len < 12);
            chem.layouts = std::move(found_layouts);
            if (chem.layouts.size() == 1) {
                chem.kind = ChemistryKind::WHITELIST_SINGLE;
                chem.mode_name = chem.layouts[0].mode_label;
            } else {
                chem.kind = ChemistryKind::WHITELIST_MULTI;
                chem.mode_name = "multi_layout:";
                for (size_t j = 0; j < chem.layouts.size(); ++j) {
                    if (j > 0) chem.mode_name += "+";
                    chem.mode_name += chem.layouts[j].mode_label;
                }
            }
            return chem;
        }
    }

    // Phase 2: Non-10x positional-entropy combinatorial linker detection via exact 1D Otsu bimodal split
    //          (retires fixed 0.35/1.25 bit cutoffs; requires >= 1.0 bit cluster separation = 2x alphabet ratio)
    if (best_len >= 20 && chem.pos_entropy.size() == static_cast<size_t>(best_len)) {
        std::vector<double> hs = chem.pos_entropy;
        std::sort(hs.begin(), hs.end());
        double total_h = 0.0;
        for (double v : hs) total_h += v;
        double best_var_b = -1.0, best_thr = -1.0, best_mu0 = 0.0, best_mu1 = 0.0;
        double sum0 = 0.0;
        for (int s = 1; s < best_len; ++s) {
            sum0 += hs[static_cast<size_t>(s - 1)];
            if (hs[static_cast<size_t>(s)] - hs[static_cast<size_t>(s - 1)] <= 1e-9) continue;
            const double w0 = static_cast<double>(s) / static_cast<double>(best_len);
            const double w1 = 1.0 - w0;
            const double mu0 = sum0 / static_cast<double>(s);
            const double mu1 = (total_h - sum0) / static_cast<double>(best_len - s);
            const double vb = w0 * w1 * (mu1 - mu0) * (mu1 - mu0);
            if (vb > best_var_b) {
                best_var_b = vb;
                best_thr = 0.5 * (hs[static_cast<size_t>(s - 1)] + hs[static_cast<size_t>(s)]);
                best_mu0 = mu0;
                best_mu1 = mu1;
            }
        }
        // Bimodal linker/barcode split iff high-entropy cluster exceeds low-entropy cluster by >= 1.0 bit (half of 2-bit DNA)
        if (best_thr > 0.0 && (best_mu1 - best_mu0) >= 1.0) {
            std::vector<VariableSpan> linkers;
            int i = 0;
            while (i < best_len) {
                if (chem.pos_entropy[static_cast<size_t>(i)] < best_thr) {
                    int j = i + 1;
                    while (j < best_len && chem.pos_entropy[static_cast<size_t>(j)] < best_thr) ++j;
                    if (j - i >= 4) {
                        linkers.push_back({i, j});
                    }
                    i = j;
                } else {
                    ++i;
                }
            }
            if (!linkers.empty()) {
                std::vector<VariableSpan> vars;
                int cur = 0;
                int var_bp = 0;
                for (const auto& lk : linkers) {
                    if (lk.start > cur) {
                        vars.push_back({cur, lk.start});
                        var_bp += (lk.start - cur);
                    }
                    cur = lk.end;
                }
                if (cur < best_len) {
                    vars.push_back({cur, best_len});
                    var_bp += (best_len - cur);
                }
                if (var_bp >= 12) {
                    chem.kind = ChemistryKind::COMBINATORIAL_DELINKED;
                    chem.mode_name = "combinatorial_delinked";
                    chem.effective_bc_len = var_bp;
                    chem.var_spans = std::move(vars);
                    chem.linker_spans = std::move(linkers);
                    chem.is_truncated = false;
                    return chem;
                }
            }
        }
    }

    // Phase 3: Clean passthrough (with truncation guard for < 12 bp barcodes like PRJNA1259014)
    chem.kind = ChemistryKind::PASSTHROUGH;
    chem.mode_name = "passthrough";
    chem.effective_bc_len = best_len;
    chem.is_truncated = (best_len > 0 && best_len < 12);
    return chem;
}

// Per-read whitelist extraction result (single-pass streaming with deferred Bayesian MAP for >=2 1-bp ties)
struct BcExtractResult {
    int32_t wl_id = -1;            // >= 0 if resolved (exact or unique 1-bp), -1 if rejected, -2 if ambiguous 1-bp
    bool is_exact = false;
    uint8_t n_cands = 0;
    int32_t cand_ids[4] = {-1, -1, -1, -1};
    uint8_t cand_quals[4] = {0, 0, 0, 0};
};

// Extract canonical barcode from one read in-flight (zero FASTQ rewrite!).
// Works identically for WHITELIST_SINGLE and WHITELIST_MULTI (per-read layout selection!).
inline BcExtractResult extract_whitelist_barcode(
    const char* seq,
    const char* qual,
    int seq_len,
    int qual_len,
    const BarcodeChemistry& chem,
    const WhitelistTable& wl
) {
    BcExtractResult res;
    const size_t n_lay = chem.layouts.size();
    if (n_lay == 0) return res;

    // Fast path: single layout
    if (n_lay == 1) {
        const auto& lay = chem.layouts[0];
        if (seq_len < lay.offset + lay.length) return res;
        uint64_t code = 0;
        int npos = -1;
        const int nc = encode_dna_2bit_msb(seq + lay.offset, lay.length, lay.is_rc, code, npos);
        if (nc == 0) {
            const int32_t id = wl.find_exact(code);
            if (id >= 0) {
                res.wl_id = id;
                res.is_exact = true;
                return res;
            }
        }
        if (nc <= 1) {
            int32_t cids[4];
            uint8_t cpos[4];
            const int nh = wl.find_hamming1(code, nc, npos, cids, cpos, 4);
            if (nh == 1) {
                res.wl_id = cids[0];
                res.is_exact = false;
                return res;
            } else if (nh > 1) {
                res.wl_id = -2;
                res.n_cands = static_cast<uint8_t>(nh);
                for (int j = 0; j < nh; ++j) {
                    res.cand_ids[j] = cids[j];
                    const int orig_pos = lay.offset + (lay.is_rc ? (lay.length - 1 - static_cast<int>(cpos[j])) : static_cast<int>(cpos[j]));
                    int q = (qual && orig_pos >= 0 && orig_pos < qual_len) ? (static_cast<int>(qual[orig_pos]) - 33) : 20;
                    if (q < 2) q = 2;
                    if (q > 41) q = 41;
                    res.cand_quals[j] = static_cast<uint8_t>(q);
                }
                return res;
            }
        }
        return res;
    }

    // Multi-layout path (e.g. SRR35319940): Pass 1 exact match across active layouts
    int best_exact_id = -1;
    int best_exact_fscore = -1000000;
    for (size_t li = 0; li < n_lay; ++li) {
        const auto& lay = chem.layouts[li];
        if (seq_len < lay.offset + lay.length) continue;
        uint64_t code = 0;
        int npos = -1;
        if (encode_dna_2bit_msb(seq + lay.offset, lay.length, lay.is_rc, code, npos) == 0) {
            const int32_t id = wl.find_exact(code);
            if (id >= 0) {
                const int fs = flank_match_score(seq, seq_len, lay);
                if (best_exact_id < 0 || fs > best_exact_fscore) {
                    best_exact_id = id;
                    best_exact_fscore = fs;
                }
            }
        }
    }
    if (best_exact_id >= 0) {
        res.wl_id = best_exact_id;
        res.is_exact = true;
        return res;
    }

    // Pass 2: 1-bp Hamming match across active layouts, choosing highest flank-score layout
    int best_lay = -1;
    int best_fscore = -1000000;
    int best_nh = 0;
    int32_t best_cids[4] = {-1, -1, -1, -1};
    uint8_t best_cpos[4] = {0, 0, 0, 0};
    for (size_t li = 0; li < n_lay; ++li) {
        const auto& lay = chem.layouts[li];
        if (seq_len < lay.offset + lay.length) continue;
        uint64_t code = 0;
        int npos = -1;
        const int nc = encode_dna_2bit_msb(seq + lay.offset, lay.length, lay.is_rc, code, npos);
        if (nc > 1) continue;
        int32_t cids[4];
        uint8_t cpos[4];
        const int nh = wl.find_hamming1(code, nc, npos, cids, cpos, 4);
        if (nh > 0) {
            const int fs = flank_match_score(seq, seq_len, lay);
            if (best_lay < 0 || fs > best_fscore) {
                best_lay = static_cast<int>(li);
                best_fscore = fs;
                best_nh = nh;
                for (int j = 0; j < nh; ++j) { best_cids[j] = cids[j]; best_cpos[j] = cpos[j]; }
            }
        }
    }
    if (best_lay >= 0) {
        const auto& lay = chem.layouts[static_cast<size_t>(best_lay)];
        if (best_nh == 1) {
            res.wl_id = best_cids[0];
            res.is_exact = false;
        } else {
            res.wl_id = -2;
            res.n_cands = static_cast<uint8_t>(best_nh);
            for (int j = 0; j < best_nh; ++j) {
                res.cand_ids[j] = best_cids[j];
                const int orig_pos = lay.offset + (lay.is_rc ? (lay.length - 1 - static_cast<int>(best_cpos[j])) : static_cast<int>(best_cpos[j]));
                int q = (qual && orig_pos >= 0 && orig_pos < qual_len) ? (static_cast<int>(qual[orig_pos]) - 33) : 20;
                if (q < 2) q = 2;
                if (q > 41) q = 41;
                res.cand_quals[j] = static_cast<uint8_t>(q);
            }
        }
    }
    return res;
}

// Extract string barcode for COMBINATORIAL_DELINKED or PASSTHROUGH modes
inline void extract_nonwl_barcode(
    const char* seq,
    int seq_len,
    const BarcodeChemistry& chem,
    std::string& out
) {
    out.clear();
    if (chem.kind == ChemistryKind::COMBINATORIAL_DELINKED && !chem.var_spans.empty()) {
        out.reserve(static_cast<size_t>(chem.effective_bc_len));
        for (const auto& sp : chem.var_spans) {
            if (sp.end <= seq_len) {
                for (int p = sp.start; p < sp.end; ++p) {
                    out.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(seq[p]))));
                }
            } else {
                // Fallback if read shorter than expected modal length
                out.assign(seq, static_cast<size_t>(seq_len));
                for (char& c : out) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
                return;
            }
        }
        return;
    }
    out.assign(seq, static_cast<size_t>(seq_len));
    for (char& c : out) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
}

// Resolve deferred ambiguous 1-bp Hamming barcode via exact global empirical posterior (>= 0.90)
inline int32_t resolve_ambiguous_wl_barcode(
    const int32_t* cand_ids,
    const uint8_t* cand_quals,
    int n_cands,
    const std::vector<uint64_t>& global_wl_counts
) {
    if (n_cands <= 0) return -1;
    double best_w = -1.0;
    double sum_w = 0.0;
    int32_t best_id = -1;
    for (int i = 0; i < n_cands; ++i) {
        const int32_t cid = cand_ids[i];
        if (cid < 0 || static_cast<size_t>(cid) >= global_wl_counts.size()) continue;
        const double prior = static_cast<double>(global_wl_counts[static_cast<size_t>(cid)]) + 0.1;
        const double err_p = std::pow(10.0, -0.1 * static_cast<double>(cand_quals[i]));
        const double w = prior * err_p;
        sum_w += w;
        if (w > best_w) {
            best_w = w;
            best_id = cid;
        }
    }
    if (best_id >= 0 && sum_w > 0.0 && (best_w / sum_w) >= 0.90) {
        return best_id;
    }
    return -1;
}

} // namespace intaglio_aligner
