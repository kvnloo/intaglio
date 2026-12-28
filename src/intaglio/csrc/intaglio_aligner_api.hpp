// INTAGLIO native C++20/OpenMP ATAC aligner C ABI bridge
// Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. MIT License.
#pragma once

#include "intaglio_index.hpp"
#include "intaglio_barcode.hpp"
#include "intaglio_mapper.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace intaglio_aligner {

inline std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                    out += buf;
                } else {
                    out.push_back(c);
                }
        }
    }
    return out;
}

inline char* dup_cstr(const std::string& s) {
    char* p = static_cast<char*>(std::malloc(s.size() + 1));
    if (!p) return nullptr;
    std::memcpy(p, s.data(), s.size() + 1);
    return p;
}

inline std::vector<std::string> split_nul_list(const char* flat, int32_t count) {
    std::vector<std::string> out;
    if (!flat || count <= 0) return out;
    out.reserve(static_cast<size_t>(count));
    const char* p = flat;
    for (int32_t i = 0; i < count; ++i) {
        const size_t n = std::strlen(p);
        out.emplace_back(p, n);
        p += n + 1;
    }
    return out;
}

inline std::string chemistry_to_json(const BarcodeChemistry& chem) {
    std::ostringstream os;
    os << "{"
       << "\"kind\":" << static_cast<int>(chem.kind) << ","
       << "\"mode\":\"" << json_escape(chem.mode_name) << "\","
       << "\"whitelist_name\":\"" << json_escape(chem.whitelist_name) << "\","
       << "\"raw_len_mode\":" << chem.raw_len_mode << ","
       << "\"effective_bc_len\":" << chem.effective_bc_len << ","
       << "\"n_sampled\":" << chem.n_sampled << ","
       << "\"on_wl_exact_frac\":" << chem.on_wl_exact_frac << ","
       << "\"on_wl_1bp_frac\":" << chem.on_wl_1bp_frac << ","
       << "\"is_truncated\":" << (chem.is_truncated ? "true" : "false") << ","
       << "\"layouts\":[";
    for (size_t i = 0; i < chem.layouts.size(); ++i) {
        if (i > 0) os << ",";
        const auto& l = chem.layouts[i];
        os << "{\"mode\":\"" << json_escape(l.mode_label) << "\","
           << "\"offset\":" << l.offset << ","
           << "\"length\":" << l.length << ","
           << "\"is_rc\":" << (l.is_rc ? "true" : "false") << ","
           << "\"exact_frac\":" << l.exact_frac << ","
           << "\"ham1_frac\":" << l.ham1_frac << ","
           << "\"flank_start\":" << l.flank_start << ","
           << "\"flank_consensus\":\"" << json_escape(l.flank_consensus) << "\"}";
    }
    os << "],\"var_spans\":[";
    for (size_t i = 0; i < chem.var_spans.size(); ++i) {
        if (i > 0) os << ",";
        os << "[" << chem.var_spans[i].start << "," << chem.var_spans[i].end << "]";
    }
    os << "],\"linker_spans\":[";
    for (size_t i = 0; i < chem.linker_spans.size(); ++i) {
        if (i > 0) os << ",";
        os << "[" << chem.linker_spans[i].start << "," << chem.linker_spans[i].end << "]";
    }
    os << "]}";
    return os.str();
}

} // namespace intaglio_aligner

extern "C" {

void intaglio_aligner_free_str(char* p) {
    std::free(p);
}

char* intaglio_aligner_build_index(
    const char* fasta_path,
    const char* index_path,
    int32_t k_override,
    int32_t threads,
    char* err_512
) {
    try {
        if (!fasta_path || !*fasta_path || !index_path || !*index_path) {
            throw std::runtime_error("fasta_path and index_path must be non-empty");
        }
        auto st = intaglio_aligner::build_genome_index(fasta_path, index_path, k_override, threads);
        std::ostringstream os;
        os << "{"
           << "\"k\":" << st.k << ","
           << "\"s\":" << st.s << ","
           << "\"t\":" << st.t << ","
           << "\"bucket_bits\":" << st.bucket_bits << ","
           << "\"f_primary\":" << st.f_primary << ","
           << "\"f_rescue\":" << st.f_rescue << ","
           << "\"total_bp\":" << st.total_bp << ","
           << "\"eff_bp\":" << st.eff_bp << ","
           << "\"n_contigs\":" << st.n_contigs << ","
           << "\"n_organelle_contigs\":" << st.n_organelle_contigs << ","
           << "\"n_entries\":" << st.n_entries << ","
           << "\"n_singletons\":" << st.n_singletons << ","
           << "\"n_multi_occ\":" << st.n_multi_occ << ","
           << "\"file_bytes\":" << st.file_bytes
           << "}";
        return intaglio_aligner::dup_cstr(os.str());
    } catch (const std::exception& ex) {
        if (err_512) std::snprintf(err_512, 512, "%s", ex.what());
        return nullptr;
    } catch (...) {
        if (err_512) std::snprintf(err_512, 512, "Unknown native aligner error");
        return nullptr;
    }
}

char* intaglio_aligner_inspect_index(const char* index_path, char* err_512) {
    try {
        intaglio_aligner::MappedIndex idx;
        idx.open(index_path);
        const auto& h = idx.header();
        const auto& cs = idx.contigs();
        std::ostringstream os;
        os << "{"
           << "\"k\":" << h.k << ",\"s\":" << h.s << ",\"t\":" << h.t << ","
           << "\"bucket_bits\":" << h.bucket_bits << ","
           << "\"f_primary\":" << h.f_primary << ",\"f_rescue\":" << h.f_rescue << ","
           << "\"total_bp\":" << h.total_bp << ",\"eff_bp\":" << h.eff_bp << ","
           << "\"n_contigs\":" << h.n_contigs << ",\"n_entries\":" << h.n_entries << ","
           << "\"n_multi_occ\":" << h.n_multi_occ << ",\"file_bytes\":" << h.total_file_bytes << ","
           << "\"contigs\":[";
        for (size_t i = 0; i < cs.size(); ++i) {
            if (i > 0) os << ",";
            os << "{\"name\":\"" << intaglio_aligner::json_escape(cs[i].name) << "\","
               << "\"length\":" << cs[i].length << ","
               << "\"is_organelle\":" << (cs[i].is_organelle ? "true" : "false") << "}";
        }
        os << "]}";
        return intaglio_aligner::dup_cstr(os.str());
    } catch (const std::exception& ex) {
        if (err_512) std::snprintf(err_512, 512, "%s", ex.what());
        return nullptr;
    } catch (...) {
        if (err_512) std::snprintf(err_512, 512, "Unknown native aligner error");
        return nullptr;
    }
}

char* intaglio_aligner_detect_roles(
    const char* index_path,
    const char* fastqs_flat,
    int32_t n_fastqs,
    const char* wl_paths_flat,
    const char* wl_names_flat,
    int32_t n_wls,
    char* err_512
) {
    try {
        intaglio_aligner::MappedIndex idx;
        idx.open(index_path);
        auto fqs = intaglio_aligner::split_nul_list(fastqs_flat, n_fastqs);
        auto wpaths = intaglio_aligner::split_nul_list(wl_paths_flat, n_wls);
        auto wnames = intaglio_aligner::split_nul_list(wl_names_flat, n_wls);
        std::vector<intaglio_aligner::WhitelistTable> wls(wpaths.size());
        for (size_t i = 0; i < wpaths.size(); ++i) {
            wls[i].load_file(wpaths[i].c_str(), i < wnames.size() ? wnames[i] : wpaths[i]);
        }
        auto roles = intaglio_aligner::detect_stream_roles(idx, fqs, wls);
        std::ostringstream os;
        os << "{\"r1_idx\":" << roles.r1_idx
           << ",\"r2_idx\":" << roles.r2_idx
           << ",\"cb_idx\":" << roles.cb_idx
           << ",\"sample_idx\":" << roles.sample_idx
           << ",\"reason\":\"" << intaglio_aligner::json_escape(roles.reason) << "\"}";
        return intaglio_aligner::dup_cstr(os.str());
    } catch (const std::exception& ex) {
        if (err_512) std::snprintf(err_512, 512, "%s", ex.what());
        return nullptr;
    } catch (...) {
        if (err_512) std::snprintf(err_512, 512, "Unknown native aligner error");
        return nullptr;
    }
}

char* intaglio_aligner_detect_chemistry(
    const char* cb_paths_flat,
    int32_t n_cb,
    const char* wl_paths_flat,
    const char* wl_names_flat,
    int32_t n_wls,
    int32_t max_sample,
    char* err_512
) {
    try {
        auto cbs = intaglio_aligner::split_nul_list(cb_paths_flat, n_cb);
        auto wpaths = intaglio_aligner::split_nul_list(wl_paths_flat, n_wls);
        auto wnames = intaglio_aligner::split_nul_list(wl_names_flat, n_wls);
        std::vector<intaglio_aligner::WhitelistTable> wls(wpaths.size());
        for (size_t i = 0; i < wpaths.size(); ++i) {
            wls[i].load_file(wpaths[i].c_str(), i < wnames.size() ? wnames[i] : wpaths[i]);
        }
        intaglio_aligner::FastqReader rdr(cbs);
        std::vector<intaglio_aligner::FastqRecord> recs;
        rdr.read_batch(recs, static_cast<size_t>(std::max<int32_t>(100, max_sample)));
        std::vector<std::string> seqs;
        seqs.reserve(recs.size());
        for (const auto& r : recs) seqs.push_back(r.seq);
        auto chem = intaglio_aligner::detect_barcode_chemistry(seqs, wls);
        return intaglio_aligner::dup_cstr(intaglio_aligner::chemistry_to_json(chem));
    } catch (const std::exception& ex) {
        if (err_512) std::snprintf(err_512, 512, "%s", ex.what());
        return nullptr;
    } catch (...) {
        if (err_512) std::snprintf(err_512, 512, "Unknown native aligner error");
        return nullptr;
    }
}

// Compute leaf GC fractions directly from .iidx 2-bit genome (zero FASTA re-read for from_fastqs()!)
int32_t intaglio_aligner_leaf_gc(
    const char* index_path,
    int32_t cid,
    const int64_t* bin_ids,
    int64_t n_bins,
    int32_t leaf_bp,
    float* out_gc,
    char* err_512
) {
    try {
        if (!index_path || !*index_path || leaf_bp <= 0 || n_bins < 0 || (n_bins > 0 && (!bin_ids || !out_gc))) {
            throw std::runtime_error("Invalid arguments for leaf_gc");
        }
        intaglio_aligner::MappedIndex idx;
        idx.open(index_path);
        const auto& cs = idx.contigs();
        if (cid < 0 || static_cast<size_t>(cid) >= cs.size()) {
            throw std::runtime_error("Invalid contig id for leaf_gc");
        }
        const uint64_t coff = cs[static_cast<size_t>(cid)].offset;
        const uint64_t clen = cs[static_cast<size_t>(cid)].length;
        const uint64_t lbp = static_cast<uint64_t>(leaf_bp);
        const uint64_t max_bins = (clen == 0ULL) ? 0ULL : ((clen - 1ULL) / lbp + 1ULL);
        for (int64_t i = 0; i < n_bins; ++i) {
            if (bin_ids[i] < 0 || static_cast<uint64_t>(bin_ids[i]) >= max_bins) {
                out_gc[i] = 0.5f;
                continue;
            }
            const uint64_t s = static_cast<uint64_t>(bin_ids[i]) * lbp;
            const uint64_t e = std::min<uint64_t>(clen, s + static_cast<uint64_t>(leaf_bp));
            if (e <= s) {
                out_gc[i] = 0.5f;
            } else {
                const uint32_t gc = idx.count_gc_in_span(coff + s, coff + e);
                out_gc[i] = static_cast<float>(static_cast<double>(gc) / static_cast<double>(e - s));
            }
        }
        return 0;
    } catch (const std::exception& ex) {
        if (err_512) std::snprintf(err_512, 512, "%s", ex.what());
        return -1;
    } catch (...) {
        if (err_512) std::snprintf(err_512, 512, "Unknown native aligner error");
        return -1;
    }
}

char* intaglio_aligner_run(
    const char* index_path,
    const char* r1_flat,
    int32_t n_r1,
    const char* r2_flat,
    int32_t n_r2,
    const char* cb_flat,
    int32_t n_cb,
    const char* out_fragments_path,
    const char* direct_shard_dir,
    const char* wl_paths_flat,
    const char* wl_names_flat,
    int32_t n_wls,
    int32_t min_mapq,
    int32_t max_insert,
    int32_t tn5_shift,
    int32_t exclude_organelle,
    int32_t strict_barcode_qc,
    int32_t threads,
    int64_t* out_len_hist_1024,
    char* err_512
) {
    try {
        if (!index_path || !*index_path) throw std::runtime_error("index_path must be non-empty");
        intaglio_aligner::AlignConfig cfg;
        cfg.index_path = index_path;
        cfg.r1_paths = intaglio_aligner::split_nul_list(r1_flat, n_r1);
        cfg.r2_paths = intaglio_aligner::split_nul_list(r2_flat, n_r2);
        cfg.cb_paths = intaglio_aligner::split_nul_list(cb_flat, n_cb);
        cfg.out_fragments_path = out_fragments_path ? out_fragments_path : "";
        cfg.direct_shard_dir = direct_shard_dir ? direct_shard_dir : "";
        cfg.whitelist_paths = intaglio_aligner::split_nul_list(wl_paths_flat, n_wls);
        cfg.whitelist_names = intaglio_aligner::split_nul_list(wl_names_flat, n_wls);
        cfg.min_mapq = min_mapq;
        cfg.max_insert = max_insert;
        cfg.tn5_shift = (tn5_shift != 0);
        cfg.exclude_organelle = (exclude_organelle != 0);
        cfg.strict_barcode_qc = (strict_barcode_qc != 0);
        cfg.threads = threads;

        auto sum = intaglio_aligner::run_atac_alignment(cfg);
        if (out_len_hist_1024) {
            for (int i = 0; i < 1024; ++i) out_len_hist_1024[i] = static_cast<int64_t>(sum.len_hist[static_cast<size_t>(i)]);
        }

        // In direct mode, write compact metadata arrays into direct_shard_dir for zero-copy Python load
        if (!cfg.direct_shard_dir.empty()) {
            const std::string bc_path = cfg.direct_shard_dir + "/direct_barcodes.txt";
            FILE* fbc = std::fopen(bc_path.c_str(), "wb");
            if (!fbc) throw std::runtime_error("Cannot write direct_barcodes.txt");
            for (const auto& bc : sum.direct_barcodes) {
                std::fwrite(bc.data(), 1, bc.size(), fbc);
                std::fputc('\n', fbc);
            }
            std::fclose(fbc);

            auto write_bin = [&](const std::string& name, const void* ptr, size_t nbytes) {
                FILE* fp = std::fopen((cfg.direct_shard_dir + "/" + name).c_str(), "wb");
                if (!fp) throw std::runtime_error("Cannot write " + name);
                if (nbytes > 0) std::fwrite(ptr, 1, nbytes, fp);
                std::fclose(fp);
            };
            write_bin("direct_cell_nfrag.bin", sum.direct_cell_nfrag.data(), sum.direct_cell_nfrag.size() * sizeof(uint64_t));
            write_bin("direct_cell_collisions.bin", sum.direct_cell_collisions.data(), sum.direct_cell_collisions.size() * sizeof(uint64_t));
            write_bin("direct_cell_gc_moments.bin", sum.direct_cell_gc_moments.data(), sum.direct_cell_gc_moments.size() * sizeof(double));
        }

        std::ostringstream os;
        os << "{"
           << "\"total_pairs\":" << sum.total_pairs << ","
           << "\"mapped_pairs\":" << sum.mapped_pairs << ","
           << "\"unique_fragments\":" << sum.unique_fragments << ","
           << "\"pcr_duplicates\":" << sum.pcr_duplicates << ","
           << "\"bc_exact_pairs\":" << sum.bc_exact_pairs << ","
           << "\"bc_corrected_pairs\":" << sum.bc_corrected_pairs << ","
           << "\"bc_rejected_pairs\":" << sum.bc_rejected_pairs << ","
           << "\"organelle_fragments\":" << sum.organelle_fragments << ","
           << "\"organelle_fraction\":" << (static_cast<double>(sum.organelle_fragments) / static_cast<double>(std::max<uint64_t>(1ULL, sum.unique_fragments))) << ","
           << "\"n_unique_barcodes\":" << sum.n_unique_barcodes << ","
           << "\"mapping_rate\":" << (static_cast<double>(sum.mapped_pairs) / static_cast<double>(std::max<uint64_t>(1ULL, sum.total_pairs))) << ","
           << "\"dup_rate\":" << (static_cast<double>(sum.pcr_duplicates) / static_cast<double>(std::max<uint64_t>(1ULL, sum.mapped_pairs))) << ","
           << "\"organelle_contigs\":[";
        for (size_t i = 0; i < sum.organelle_contigs.size(); ++i) {
            if (i > 0) os << ",";
            os << "\"" << intaglio_aligner::json_escape(sum.organelle_contigs[i]) << "\"";
        }
        os << "],\"chemistry\":" << intaglio_aligner::chemistry_to_json(sum.chemistry) << "}";
        return intaglio_aligner::dup_cstr(os.str());
    } catch (const std::exception& ex) {
        if (err_512) std::snprintf(err_512, 512, "%s", ex.what());
        return nullptr;
    } catch (...) {
        if (err_512) std::snprintf(err_512, 512, "Unknown native aligner error");
        return nullptr;
    }
}

} // extern "C"
