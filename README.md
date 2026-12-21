# INTAGLIO v0.6.1

[![Paper (v0.1.0 preprint)](https://img.shields.io/badge/Paper-v0.1.0_PDF-b31b1b.svg)](paper/INTAGLIO.pdf)

https://github.com/user-attachments/assets/49beee65-f606-451d-a81a-c7f1ca1f0741

*Explainer film (4:30, 1080p60) — recorded on v0.4.0. Full 1080p60 master MP4 is attached to the [v0.4.0 release](https://github.com/openevidence/intaglio/releases/tag/v0.4.0).*

**Zero-tuning, peak-free single-cell ATAC-seq and Multiome chromatin accessibility, Tn5-deconvolved transcription factor footprinting, and cis-regulatory linking.**

INTAGLIO (`intaglio-atac`) combines peak-free element calling, chromatin embedding, footprinting, and motif scoring into one inhomogeneous Poisson point-process model (an alternative to MACS2/3, Signac/ArchR/SnapATAC2, and chromVAR — on embedding purity, replacing SnapATAC2 holds on the internal table below, not on the independent 13-dataset set; see Known issues and Independent Open Benchmark).

It works directly on raw Tn5 fragment files, `.h5ad`, paired-end BAMs, or sparse, dense, and disk-backed AnnData fragment-, insertion-, and overdispersed count matrices, with zero tuning knobs.

![INTAGLIO embedding and 10x depth invariance](figures/fig1_embedding_depth_invariance.png)


## What's new in v0.6.1

- **Lower DA peak RAM without losing bit-exact parity (-8.03 GB on PBMC 10k):** Replaces the 24-chromosome `X_csc_ab` copy in `differential_accessibility()` with one zero-CSC batched streaming pass per contrast plus a `min(4)` concurrency cap, cutting PBMC 10k peak RAM from 18.73 GB to 10.70 GB (59.85 s, 11.6x faster than v0.5.0) and PBMC 3k from 4.07 GB to 2.96 GB (11.52 vs. 9.20 s).
- **Tighter footprinting calibration (`T_m >= 1` closed controls):** Includes low-coverage (1–4 cuts) closed-chromatin motif sites when estimating per-motif centering `rho_m` (zero new constants), cutting K562 `chr1–22` vs. `chr19–22` `|Δz_fp|` 4.94x (1.71 -> 0.35) and `|Δp_bind|` 2.79x (0.62 -> 0.22) lifting open-tier K562/GM12878 calls & ChIP precision at 0 / 44,622 naked-DNA calls.
- **Zero-copy CSR pass-through guards:** Skips redundant full-matrix copies when `X_csr[0:n_cells]`, `keep.all()`, or already-sorted columns match the whole input across `embedding.py`, `footprinting.py`, and `fragments.py` (0.0 change to all outputs).

| Benchmark | v0.6.0 | v0.6.1 | Notes |
|---|---:|---:|---|
| PBMC 10k raw DA peak RAM (8.28M leaves) | 18730.87 MB | **10698.65 MB** | -8.03 GB (59.85 s, bit-exact 1,847) |
| PBMC 3k raw DA peak RAM (2.38M leaves) | 4070.65 MB | **2955.27 MB** | -1.12 GB (11.52 s, bit-exact 5,722) |
| K562 CTCF chr1–22 vs. chr19–22 max delta z_fp | 1.7136 | **0.3466** | 4.94x tighter (same Tn5 model) |
| K562 CTCF chr1–22 vs. chr19–22 max delta p_bind | 0.6230 | **0.2236** | 2.79x tighter (same Tn5 model) |
| K562 open-tier `fp_significant` (23 TFs) | 928 | **1064** | +4.1 pp ChIP precision (59.6%) |
| K562 open-tier `p_bind >= 0.5` (23 TFs) | 323 | **382** | +6.0 pp ChIP precision (60.5%) |
| GM12878 open-tier `fp_significant` (22 TFs) | 22279 | **24275** | +0.5 pp ChIP precision (53.7%) |
| GM12878 open-tier `p_bind >= 0.5` (22 TFs) | 12541 | **13718** | +0.8 pp ChIP precision (59.9%) |
| Real hg38 naked DNA `fp_significant` (22 TFs) | 0 | **0** | 0 / 44,622 sites (`p_bind >= 0.5`: 0) |

## What's new in v0.6.0

- **Compact O(P x K) residualized `transform()` (+5 to +27 pp unseen Q->R purity):** Fits a zero-constant Gauss–Markov inverse-variance projection over all features (`nnz >= 2`) via analytical leave-one-out alignment, keeping `fit_embedding()` bit-identical to v0.5.0 with 0.0 query-batch/singleton drift and exact `save()`/`load()` parity.
- **Query alignment helper `ds.align_query(X_raw)`:** Preserves the exact column filter and `(chrom, start)` sort applied by `from_tile_matrix()` / `from_anndata()` so unsorted peak matrices align cleanly before `transform()`.
- **8.9x–14.1x bit-exact `differential_accessibility()` speedup:** Column-sliced CSC variance scanning plus parallel mirror contrasts cut PBMC 3k raw DA (2.38M leaves) from 83.22 s to 9.39 s (8.86x, 5,722 calls) and PBMC 10k raw DA (8.28M leaves) from 694.81 s to 49.26 s (14.11x, 1,847 calls, 19.01 GB peak RAM), with 0 / 16 capped-DA nulls.
- **Median-depth `link_genes()` & portable parallel BGZF reader:** Median-depth `log1p` conditional Poisson GLR (zero 1e4 constant, duplicate-symbol summing, per-gene seeded trans draws) lifts PBMC 3k from 0 to 23 links (0.0 TSS/gene-shuffle flip) and BMMC s1d1 from 74 to 131, with 0 trans/shuffle FPs; `from_fragments_fast()` reads BGZF 5.0x–5.2x faster.

| Benchmark | v0.5.0 | v0.6.0 | Notes |
|---|---:|---:|---|
| Chen 1k `transform()` 1x Q->R purity (mix) | 0.5938 | **0.8660** | mix 0.14 -> 0.85 (1.77 MB map) |
| Chen 1k `transform()` 10x Q->R purity (mix) | 0.4664 | **0.6778** | mix 0.16 -> 0.66 (+21.1 pp) |
| Buenrostro `transform()` 1x Q->R purity (mix) | 0.6254 | **0.7035** | mix 0.73 -> 0.87 (+7.8 pp) |
| PBMC 3k peaks `transform()` 10x Q->R purity | 0.4101 | **0.5774** | mix 0.36 -> 0.86 (+16.7 pp) |
| PBMC 3k raw `transform()` 1x Q->R purity | 0.5159 | **0.6527** | 2.38M leaves (+13.7 pp) |
| BMMC unseen Site 4 `transform()` Q->R purity | 0.6657 | **0.7164** | cross-site (+5.1 pp, 7.92 MB) |
| PBMC 3k raw DA wall (2.38M leaves) | 83.22 s | **9.39 s** | 8.86x faster (bit-exact 5,722) |
| PBMC 10k raw DA wall (8.28M leaves) | 694.81 s | **49.26 s** | 14.11x faster (19.01 GB peak) |
| PBMC 3k BGZF ingest wall (5-rep med) | 14.16 s | **2.84 s** | 4.98x faster (0 / 26.9M diff) |
| PBMC 10k BGZF ingest wall (5-rep med) | 102.47 s | **19.71 s** | 5.20x faster (0 / 199.4M diff) |
| PBMC 3k Multiome `link_genes()` (q <= 0.05) | 0 | **23** | 0.0 TSS/gene-shuf; 0 trans FPs |
| BMMC s1d1 Multiome `link_genes()` (q <= 0.05) | 74 | **131** | 0.0 TSS/gene-shuf; 0 trans FPs |

## Known issues (0.6.1)

- **Out-of-sample `transform(X_ref)` vs. `emb.embedding`:** Because v0.6.0 `transform()` uses LOO-calibrated projection over all features to remove overfitting, re-projecting fitted training cells differs from `emb.embedding` (Chen 1k max |Δ| 0.84, PBMC 3k 0.31; use `emb.embedding` for fitted reference cells and `transform()` for unseen queries, where query drift is 0.0).
- **Seed-to-seed, linking seeds & GPU float32 variance:** Across 5 CPU seeds, embedding flip is 0.0028 (Arabidopsis), 0.0951 (Buenrostro), and 0.1157 (Chen 1k); `link_genes()` 5-seed flip is 0.180 (PBMC 3k, 21–25 links) and 0.127 (BMMC s1d1, down from 0.244). On T4 CUDA, 3 Buenrostro repeats give identical rank (36) and purity (0.7300) with max |ΔZ| <= 6.7e-6.
- **Footprinting scores, open constants & v0.7.0 ceilings:** `p_bind` is the binding posterior while `occupancy_score` equals `z_fp`. Five open non-flat constants remain (doublet 3.0 + 4 element constants; 6 with nucleosome gate). Conservative Chen rank (2, 3), 69%–80% peak drop, 1,000-bp straddling, and 69/576 hot-column raw Poisson draws are queued for v0.7.0.
- **Memory & linking count tradeoffs:** Zero-CSC batched DA lowers PBMC 10k peak RAM to 10.70 GB (59.85 vs. 36.51 s; still 11.6x faster than v0.5.0) and PBMC 3k to 2.96 GB (11.52 vs. 9.20 s). `from_fragments_fast()` buffers BGZF + triplets (7.23 GB) with `cell_collisions = 0`. PBMC 10k `link_genes()` calls 526 links (vs. 581 in v0.5.0) with 0 shuffle FPs.

## What's new in v0.5.0

- **Local-background element calling (4W/0L vs. MACS3):** On fragment shards, `call_accessible_elements()` deduplicates exact 96-bit `(start, end, cell_id)` stacks, projects cuts onto 64-bp sub-bins with an NFR-derived window, uses unmasked 10 kb / 100 kb / global background with paired-end upper-bound dispersion `f_pair`, and controls FDR via Benjamini–Yekutieli.
- **Panel-invariant, zero-cap TF footprinting:** `footprint_tfs()` calibrates per-motif closed-chromatin centering `rho_m` and true per-motif BY `fp_qvalue` (`max |Δ| = 0.0000` for 1-TF vs. 22-TF across all 6 columns), and combines local NFR enrichment `z_nfr` with Sellke–Bayarri–Berger steric calibration in `p_bind` (0 / 42,048 real naked-DNA calls).
- **CPU embedding speedup & backed/dense AnnData support:** CholeskyQR2 with automatic QR fallback and subspace matvec reuse accelerate CPU embeddings 1.09×–2.14× across all 12 open benchmarks with identical rank and 15-NN purity (coordinate differences <= 7.2e-6), alongside backed AnnData (`backed='r'`) and dense `ndarray` support (#7).

| Benchmark | v0.4.4 | v0.5.0 | Reference |
|---|---:|---:|---:|
| PBMC 3k elements (bp-F1) | 0.5591 | **0.6607** | 0.6010 (MACS3) |
| PBMC 10k elements (bp-F1) | 0.3661 | **0.6835** | 0.6480 (MACS3) |
| K562 bulk elements (bp-F1) | 0.5573 | **0.6469** | 0.5835 (MACS3) |
| GM12878 bulk elements (bp-F1) | 0.6735 | **0.8267** | 0.7715 (MACS3) |
| Real hg38 naked DNA elements (chr19–22) | 260 | **195** | 2,999 (MACS3) |
| K562 chr1–22 `p_bind` macro-AUROC (19 TFs) | 0.5760 | **0.7114** | 0.7052 (TOBIAS) |
| K562 chr1–22 `acc+PWM+p_bind` (19 TFs) | 0.7057 | **0.7487** | 0.7219 (`acc+PWM`) |
| GM12878 chr1–22 `p_bind` macro-AUROC (18 TFs) | 0.5965 | **0.7275** | 0.7472 (TOBIAS) |
| GM12878 chr1–22 `acc+PWM+p_bind` (18 TFs) | 0.7097 | **0.7561** | 0.7168 (`acc+PWM`) |
| Buenrostro 2018 embedding wall (5-rep med) | 28.41 s | **21.27 s** | 1.34× faster |
| PBMC 3k raw embedding wall (5-rep med) | 103.56 s | **78.06 s** | 1.33× faster |
| Cusanovich 45k embedding wall | 666.28 s | **550.12 s** | 1.21× faster |

- **Footprinting ranking, call counts & nulls:** Within peaks, `p_bind` combines local NFR enrichment (alone ~0.711 on K562) with steric depletion (CTCF 0.8057 / 0.8249). On chr1–22, BY calibration trades call count for higher ChIP precision: K562 `fp_significant` 4,135 (60.2%) -> 1,828 (69.0%), GM12878 40,012 (48.2%) -> 25,824 (53.3%), with 0 / 42,048 naked-DNA calls.

## What's new in v0.4.0

- **Tighter accessible elements:** PBMC 10k coverage of hg38 falls from 30.82% to 12.21% (median width 512 bp), lifting F1 against 10x Cell Ranger ARC peaks from 0.217 to 0.397.
- **9-bp Tn5 parity and decoy-calibrated footprints:** standalone `p_bind` AUROC on 19 immune TFs rises from 0.4958 to 0.5383.
- **More enhancer–gene links at controlled FDR:** significant PBMC 3k links rise from 4 to 27, at 0.0433 mean realized FDR across 30 planted-link seeds.
- **Cleaner noise floor:** spurious heavy-tailed noise dimensions fall from 12/66 and 48/66 to 0/66 and 0/66.

Full release notes are in [CHANGELOG.md](CHANGELOG.md).

## Installation

INTAGLIO installs on CPU with no GPU dependency. It compiles its C++20/OpenMP core on first import when `g++`/`clang++` and `zlib` are available, and falls back to serial C++20 or pure NumPy otherwise.

```bash
pip install intaglio-atac
# Optional GPU acceleration:
pip install "intaglio-atac[gpu]"
# Optional FASTA / AnnData / CPU ANN / BAM / GRN extras:
pip install "intaglio-atac[fasta,anndata,ann,grn]"
```

## Quick start

```python
import intaglio

# 1. Stream raw 10x fragments (or use ingest_samples / from_anndata / from_bam)
model = intaglio.Intaglio(device="auto")
ds = model.ingest(
    frag_path="atac_fragments.tsv.gz",
    barcodes=barcodes,
    chrom_sizes="hg38.chrom.sizes",
    fasta_path="hg38.fa",
    store_dir="pbmc_store",  # optional: disk-backed lossless CompactChromatinStore
)

# 2. Depth- and GC-invariant embedding with automatic rank, plus zero-drift projection
emb = model.fit_embedding()             # pass batch_labels=... for opt-in batch centering
Z = emb.embedding                       # (n_cells, K*)
Z_new = emb.transform(X_unseen_leaves)  # zero-drift online projection
emb.save("pbmc_intaglio_model")

# 3. Gene activity, one-sample accessible elements, and multi-scale DA
gene_act, gene_names = model.gene_activity(tss_df)
elements_df = model.call_elements(alpha=0.05)
da = model.differential_accessibility(
    group_a=(cell_types == "pDC"),
    donor_labels=donors,   # optional: paired within-donor and case-control designs
    alpha=0.05,
)

# 4. Tn5-deconvolved footprinting, differential footprinting, and motif deviations
tn5 = model.fit_tn5_bias()
motifs = intaglio.parse_meme_motifs("JASPAR2024_CORE_vertebrates.meme")
sites_df, tf_summary = model.footprint(motifs)
diff_sites, diff_tfs = model.differential_footprinting(motifs, group_a=(cell_types == "B_Naive"))

A_real, A_dec, motif_names = intaglio.build_leaf_motif_matrices(ds, motifs, fasta_path="hg38.fa")
motif_z = intaglio.compute_motif_deviations(ds, A_real, motif_names, leaf_decoy_affinity=A_dec)

# 5. Enhancer-to-gene links and Noisy-OR prior export for nomos
links_df = model.link_genes(tss_df, rna_counts=X_rna, rna_gene_names=gene_names)
prior_df = model.to_nomos_prior(links_df, sites_df)
```


## Independent Open Benchmark (v0.4.3, Audited)

On 13 brand-new open scATAC/Multiome datasets (5 organisms, 5 technologies; 15-NN label purity, tie tolerance 0.005, 95% bootstrap CI, 3,600 s CPU limit) plus ENCODE bulk ATAC-seq, real Bioconductor `chromVAR 1.30.1`, and 8 null controls:

- **15-NN purity vs. SnapATAC2 2.10.0 (v0.4.0 baseline):** Across 13 open sets (50k/250k setting), 1W/3T/7L on the 11 completed (mean −3.5 pp; 1W/2T/8L vs. 500k features). On raw 10x Multiome, INTAGLIO wins PBMC 3k (0.7161 vs. 0.6960; 51.8 s vs. 72.3 s) and trails slightly on PBMC 10k (0.7004 vs. 0.7077; 191.2 s vs. 439.3 s).
- **15-NN purity vs. TF-IDF + LSI and PeakVI:** Beats TF-IDF + LSI on **8W/0T/5L** (all 13). Beats PeakVI (`scvi-tools 1.5.3`) on **7W/1T/1L** (9 paired incl. `BMMC 69k` timeout, mean +8.3 pp; **7W/1T/0L**, mean +19.2 pp on the 8 completed, 95% CI +10.3 to +29.0 pp).
- **Diagnostic — halving insertion-count matrices (`ceil(X / 2)`):**

| Dataset | % Even nnz | Default K* / Purity (s) | `ceil(X/2)` K* / Purity (s) | SnapATAC2 Purity |
|---|---:|---|---|---:|
| `bmmc_s1d1` | 85.3% | 1,158 / 0.6125 (134.1 s) | 12 / 0.8202 (6.6 s) | 0.8463 |
| `arabidopsis_root_dorrity` | 94.8% | 1,026 / 0.6045 (137.0 s) | 34 / 0.7113 (8.0 s) | 0.7374 |
| `drosophila_embryo_sciatac` | 82.2% | 2,856 / 0.7996 (1,482.5 s) | 95 / 0.8671 (67.7 s) | 0.8718 |
| `cusanovich2018_mouse_atlas` | 90.7% | TIMEOUT (>3,600 s) | 340 / 0.8475 (926.1 s) | 0.8339 |
| `buenrostro2018` | 14.6% | 85 / 0.7158 (29.1 s) | 23 / 0.7424 (8.3 s) | 0.7519 |

- **Motif deviations vs. Bioconductor `chromVAR 1.30.1` (13 immune TFs, per-cell RNA > 0 masks; JASPAR2024 vs. JASPAR2020):** INTAGLIO leads on `pbmc_unsorted_3k` (0.7413 vs. 0.7190, +2.23 pp) and `dev_pbmc10k` (0.7524 vs. 0.7488, +0.36 pp).
- **10× depth stress (unseen 10x Multiome):** Beats SnapATAC2 2.10.0 on both (`pbmc_unsorted_3k` purity 0.5045 / mixing 0.703 vs. 0.4898 / 0.646; `pbmc_10k_chromx` purity 0.6508 / mixing 0.794 vs. 0.6309 / 0.685 — note SnapATAC2 2.10.0 achieves 0.65–0.69 here, higher than the 0.14 in the internal table below).
- **Significant elements vs. MACS3 3.0.3 (0W/0T/4L, `significant == True`, q <= 0.05):** Trails on `pbmc_unsorted_3k` (F1 0.559 vs. 0.601; 2.63% vs. 1.26% cov), `pbmc_10k_chromx` (0.366 vs. 0.648; 11.02% vs. 2.26% cov), ENCODE K562 IDR (0.558 vs. 0.583), and GM12878 IDR (0.674 vs. 0.772).
- **ENCODE TF footprinting (v0.4.0 baseline vs. TOBIAS 0.17.5 & HINT-ATAC 1.0.2):** On K562 (8.1M) and GM12878 (22.8M), v0.4.0 trailed TOBIAS on `p_bind` (0.5665 vs. 0.7129; 0.5900 vs. 0.7512) and `acc+PWM+p_bind` (0.6621 / 0.6782); v0.5.0 lifts both to 0.7114 / 0.7275 and 0.7487 / 0.7561 (see top table).
- **Null calibration (incl. real naked DNA):** K* = 0 and 0 false DA calls across Nulls 3–6, role-swap, and 60k + 4-batch nulls; Null 7 has 4 / 2,147,306 noise-chr DA hits (0.61%). On real hg38 naked DNA (`GSE92674`/`SRR5123141`), 0 / 38,061 significant footprints in v0.4.0 (0 / 42,048 on both `fp_significant` and `p_bind >= 0.5` in v0.5.0).

---

## Benchmarks — Internal Panel (v0.4.0)

### Chromatin embedding and 10× depth invariance

All five public 10x Genomics Multiome atlases were run on 100% of nuclei against labels derived only from paired RNA. Three human atlases were held out untouched during development. Purity is 15-NN label purity.

| Atlas (nuclei) | Split | INTAGLIO K\* | INTAGLIO | SnapATAC2 | SnapATAC2 (drop 1) | TF-IDF + LSI (drop 1) | INTAGLIO rare | SnapATAC2 rare | LSI rare |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Human PBMC 10k (11,898) | Benchmark | 29 / 32 | **0.889** | 0.883 | 0.884 | 0.861 | **0.362** | 0.354 | 0.291 |
| Human PBMC 10k, 10× depth stress | Benchmark | 10 | **0.849** | 0.837 | 0.837 | 0.832 | **0.313** | 0.275 | 0.253 |
| Mouse Brain E18 (4,878) | Benchmark | 31 | **0.841** | 0.829 | 0.839 | 0.789 | **0.695** | 0.653 | 0.528 |
| Human PBMC 3k (2,711) | Held-out | 12 | 0.885 | 0.883 | **0.888** | 0.841 | 0.971 | **0.987** | 0.838 |
| Adult Human Brain 3k (3,233) | Held-out | 14 | **0.687** | 0.664 | 0.665 | 0.614 | **0.704** | 0.631 | 0.349 |
| Human Lymph Node 14k (14,645) | Held-out | 21 | 0.563 | **0.568** | 0.562 | 0.541 | **0.738** | 0.571 | 0.216 |

K\* for PBMC 10k is shown for v0.2.0 / v0.3.0. On this internal PBMC 10k panel, when half of nuclei are thinned to 10% of their fragments, INTAGLIO keeps a shallow-to-deep mixing ratio of 1.06 (ideal 1.00), against 0.14 for SnapATAC2 and 0.12 for TF-IDF + LSI (on unseen 10x Multiome datasets in the independent benchmark above, INTAGLIO scores 0.703–0.794 vs. 0.646–0.685 for SnapATAC2 2.10.0).

### Motifs, rare-cell DA and footprinting

![INTAGLIO peak-free DA, motif deviations, footprinting and null calibration](figures/fig2_peakfree_da_footprinting_motifs.png)

| Task (PBMC 10k) | INTAGLIO | Comparator |
|---|---|---|
| Motif deviations, 13 immune TFs (mean AUROC) | **0.880–0.882**, ahead on 10 of 13, 1 tie | chromVAR-style on 10x peaks: 0.839 |
| Rare pDCs (0.46%, 55 cells) | 3,676 gained elements, 35.5% outside MACS3 peaks | Shuffled-label null: 0 false discoveries |
| Rare plasma cells (0.78%, 93 cells) | 5,305 gained elements, 36.0% outside MACS3 peaks | Shuffled-label null: 0 false discoveries |
| ENCODE3 ChIP-seq binding, 19 TFs genome-wide (v0.3.0 AUROC) | `p_bind` + accessibility + PWM: 0.695 | Accessibility + PWM: 0.713; accessibility: 0.677; PWM: 0.584 |

Rare-cell hits land on canonical markers (`LILRA4`, `CLEC4C`, `IL3RA`, `MZB1`, `XBP1`, `JCHAIN`, `TNFRSF17`). On footprinting, accessibility + PWM alone still beats adding `p_bind`; see Limitations.

<details><summary>Per-TF motif AUROC (INTAGLIO vs chromVAR-style)</summary>

| TF | INTAGLIO | chromVAR-style |
|---|---:|---:|
| SPI1 | **0.970** | 0.962 |
| TCF4 | **0.942** | 0.908 |
| TBX21 | **0.975** | 0.933 |
| EOMES | **0.973** | 0.931 |
| TCF7 | **0.948** | 0.891 |
| LEF1 | **0.898** | 0.821 |
| IRF4 | **0.875** | 0.862 |
| EBF1 | **0.870** | 0.743 |
| RUNX3 | **0.846** | 0.716 |
| GATA3 | **0.794** | 0.745 |
| CEBPB | 0.981–0.982 | 0.982 |
| IRF8 | 0.859 | **0.860** |
| PAX5 | 0.515 | **0.547** |

The comparator is a textbook Python chromVAR-style implementation (`n_bg = 50` GC- and accessibility-matched background peaks on 10x Cell Ranger ARC peaks), not the Bioconductor package.

</details>

### Null calibration

- **Embedding:** 0/444 spurious dimensions on pure noise (N = 200 to 20,000 cells, P = 3,000 to 60,000 tiles), and 0/10 on pure-batch nulls.
- **Element calling:** 0 false calls on uniform Poisson nulls (λ = 0.5 to 100 counts per leaf), with 10/10 exact-width recovery of planted 768-bp peaks.
- **Differential footprinting:** 0/13 false TFs across 3 random 50/50 null splits of PBMC 10k.
- **Differential accessibility:** 17/240 (7.1%) shuffled-label global nulls at α = 0.05, or 10/240 (4.2%) with `n_mirrors = 99`.
- **Enhancer–gene links:** 0/16 Multiome and 0/10 cell-permuted PBMC 3k pure nulls.
- **Footprints:** 0.0% false footprints on naked-DNA 30× Tn5-bias nulls.

### Scale

![INTAGLIO 1,000,000-cell scaling and architecture](figures/fig3_million_cell_scaling_architecture.png)

| Workload | Problem size | Wall time | Peak memory |
|---|---|---:|---:|
| `CompactChromatinStore` C++20 CSR+CSC build | 500,000 cells × 50,000 leaves (100M nnz) | 3.02 s | 5.00 B/nnz (500 MB CSR) |
| Chunked BLAS `compute_motif_deviations` | 500,000 cells × 800 motifs | 116.9 s | 9.89 GB RSS |
| Sparse `compute_gene_activity` | 100,000 cells × 20,000 genes | 0.53 s | 7.35M sparse nnz |
| Shared-track `footprint_tfs` (PBMC 10k chr22) | 200 JASPAR motifs (733,166 sites) | 5.96 s | 1 bias track per chromosome |
| 1M-cell streaming embedding (v0.2.0, synthetic, H100) | 1,000,000 cells × 200,000 tiles (566M nnz) | 199.1 s | 2.40 GB VRAM / 27.6 GB RSS |
| Zero-drift `transform()` (v0.2.0–v0.6.0) | 1,000,000-cell frozen model | 31.8 µs/cell | 0.0 query-batch drift (v0.6.0 LOO differs on train rows) |

## How it works

1. **Tn5 and GC physics:** detects the cut-site convention, fits a leave-one-chromosome-out 9-bp k-mer and dinucleotide Tn5 bias model with Empirical-Bayes shrinkage, and fits per-cell fragment-GC tilts.
2. **Depth- and GC-invariant embedding:** estimates biological covariance on enhancer tiles with hollow U-statistics, picks the rank against a mirror-null spectral edge, and projects new cells with zero drift.
3. **Peak-free DA and element calling:** a continuous multi-scale Binomial likelihood-ratio scan with donor-aware dispersion, permutation FDR, and a one-sample mode against a trimmed Poisson background.
4. **Footprints and regulatory links:** Tn5-deconvolved footprints, two-condition differential footprinting, peak-free motif deviations, and cis-links exported as TF × gene priors for [`nomos-grn`](https://pypi.org/project/nomos-grn/).

## Limitations

- Element calls are broader than MACS3 or 10x narrow peaks (12.21% vs 3.94% of hg38), and narrowest-first claiming can fragment uniform broad domains.
- Standalone `p_bind` is weak on sparse scATAC: on chr19–22, accessibility + PWM (0.6473) still beats adding `p_bind` (0.6354).
- `batch_labels` removes additive batch offsets only; don't enable it across compositionally distinct conditions such as tumor vs normal.
- `transform(X_new)` on tile matrices expects columns in the exact leaf order of `dataset.X_leaf`.
- The 1M-cell timing used a synthetic replicated matrix; real 1M-cell atlases need the disk-backed store (~48 GB on disk).

<details><summary>Full limitations</summary>

- **One-sample element calling (v0.4.0 history):** PBMC 10k coverage fell from 30.82% to 12.21% in v0.4.0 (F1 0.397 vs. Cell Ranger ARC peaks) and was replaced in v0.5.0 by unmasked 10 kb / 100 kb local background (2.14% coverage, F1 0.6835). Use two-sample `differential_accessibility()` for broad marks.
- **Tile-matrix and AnnData column order:** `from_tile_matrix()` and `from_anndata()` drop low-count tiles (`min_leaf_count`) and sort columns into genomic `(chrom, start)` order; pass `X_new` in the exact leaf order of `dataset.X_leaf`.
- **Standalone `p_bind` on sparse scATAC:** On 12× enhancer domes, steric filtering separates bound from unbound motifs (AUROC >= 0.95) with 0.0% naked-DNA false footprints. On sparse PBMC 10k chr19–22, `p_bind` AUROC is 0.5383 (`acc+PWM+p_bind` 0.6354 vs. `acc+PWM` 0.6473); true per-base footprinting needs deeper pseudobulk (~100M+ fragments).
- **Batch centering scope:** `batch_labels` centers each batch's marginal accessibility and GC tilt for additive offsets, but does not remove multiplicative per-locus distortions and can over-correct real composition differences, so it is opt-in. Dense `B_gc` scales as `(n_features × n_batches × 16)`, so it suits tens of batches rather than hundreds of donors.
- **Heavy-tailed noise:** the diploid-censored saturation null gives 0/66 spurious axes at σ = 1.0, 1.5 and 2.0 (v0.3.0: 12/66 at σ = 1.5, 48/66 at σ = 2.0). Extreme overdispersion beyond the diploid repeat cap can still produce spurious axes.
- **Motif comparator and GC skew:** the comparator is a Python chromVAR-style implementation, not the R package. Under extreme 16× GC skew, residual motif-group shifts fall from >1.1 (v0.1.0) to ~0.3 z; on a two-group ×3 promoter-class contrast, z std is 1.43 (3.3–4.5 in v0.1.0).
- **Enhancer–gene links on multi-lineage atlases:** whole PBMC 3k (12,561 expressed genes) gives 27 links in 18 genes at q ≤ 0.05, with 0.0433 realized FDR (1.000 recall) over 30 planted seeds and 0.0518 over 20 6-lineage seeds. Passing `embedding=...` keeps only within-state links (8 links in 5 genes) and discards lineage-only enhancers.
- **1M-cell benchmark:** 199.1 s and 2.40 GB VRAM were measured on a synthetic replicated 8-type matrix (566.25M nonzeros, `compute_knn=False`); real 1M-cell atlases with ~10B fragments (~9.5B nonzeros) need the disk-backed `CompactChromatinStore` (~48 GB) and proportional time.

</details>

<details><summary>Fixed internal constants</summary>

INTAGLIO has no dataset-specific tuning knobs (no `n_features`, `n_comps`, drop-dim-1, MACS bandwidth or q-value, `n_bg`, or ±250 kb cis cutoff). The remaining fixed constants:

| Constant | Value | Role |
|---|---|---|
| Tn5 steric kernel and shift guard | 4.5 bp; chi-square(27) 5σ KL guard | Half-width of the 9-bp Tn5 homodimer; unbiased cuts keep `(0, 0)` |
| Tn5 Gamma–Poisson EB bounds | `alpha in [0.25, 1000]` | Marginal-likelihood bounds for k-mer and dinucleotide shrinkage |
| Empirical noise variance & straddling | 16 rate bins (`nnz_j >= 2`), Bessel Fano, Theil–Sen slope; 1,000-bp straddling (> 3 SE); `min(1, Var/Mean)` & `max(var_res, col_w_clip)` | Estimates V(μ) = (a₀ + a₁ μ) μ, local straddling, and rank-1 compositional deflation |
| Robust repeat ceiling and saturation null | `max(2, ceil(20 * mean_trimmed + 45 * a1 * mu_q90))` (`20 * mu_q90` trim); observed ceiling `min(repeat_cap, x_max_obs)`; 64 × 64 Sinkhorn + rank ≤ 4 SVD | Caps satellite repeats below 10% contamination while preserving NB2 tails and censored-Poisson saturation null |
| Embedding GC partition | 16 quantiles, degree 3 | Orthonormal cubic basis over empirical GC bins |
| Motif-deviation quadrature | 8 log-accessibility strata × 16 GC bins, degree 3 | Per-cell conditioning (`lam_eb = 0.25`, logits ±12, step ±1.5, decoy target ≥ 16, chunk 16,384 cells) |
| Block-Rademacher null, TW margin and solver tolerances | 4 random-phase draws (`blk_w = max(4000, 4*med_w)`); `1 + sqrt(2) * 3.5 * tw_rel(N_eff, P)` (Johnstone 2001); `tol_lanczos = clip(0.25*tw_rel, 2e-4, 2e-3)` | Distribution-free hollow Wishart edge with uncapped rank (`max_rank = None`) |
| DA mirrors, widths and capped-count expectation | `n_mirrors = max(20, ceil(1 / alpha) - 1)`; `max_width_bp = None`; 32 depth bins, self-stopping Newton (`tol = 1e-10`), `P(Pois(mu_top) > C) > 1e-3` trigger | Mirror count scales with α; exact censored-Poisson expectation in cell, paired-donor, and nested-donor designs |
| One-sample element background | Fragment path: 64-bp sub-bins, 96-bit dedup, `2*nfr_upper` window, unmasked 10/100 kb + global bg, `f_pair`, BY FDR; tile fallback: `mu+4*sqrt(mu)` trim, `C_pois=1000` | Peak-free element calling with BY FDR control |
| Differential footprinting variance | Paired-end factor 2.0; `d0 = 10`; `df = max(2, 0.5*(TA+TB) - 2)` | Two-cuts-per-fragment bound, dispersion floor and fragment-df Student-t |
| Footprinting centering and `p_bind` | Closed-chromatin `rho_m` (`T_m >= 1`, >=30 controls, median-T weights, 50 pseudo-count), tested `T_m >= 5`, per-motif BY `fp_qvalue`, Sellke–Bayarri–Berger `B(q)` | Strictly per-motif calibration; zero cross-motif pooling |
| Nucleosome periodicity | > 1.15× both valleys; z ≥ 5.0 | Two-sided Poisson prominence test |
| Linking null, sandwich and lfdr | `n_trans_per_gene = 5000`; 12 distance bins; −2·SE excess shrink; `eps = 0.01`; 256-point KDE (`bw >= 0.25`, ≥ 100 candidates / ≥ 200 tested per bin); `to_nomos_prior(min_p_link = 0.50)` | Poisson sandwich variance with distance-weighted BH and empirical `p_link = 1 - f_0(z) / f_d(z)` |
| Genome-GC PWM thresholds | 0.01-bit DP ceiling; `p = 1e-4` (`footprint_tfs`); `motif_pvalue = 5e-4` (`build_leaf_motif_matrices`) | `5e-4` was chosen empirically on PBMC 10k (`1e-4`: 0.866, `2.5e-4`: 0.874, `5e-4`: 0.880) |
| Gene-activity decay | 2000 bp upstream; 500 bp downstream; 5000 bp decay | Promoter plus distance-weighted gene body |

</details>

## Citation

```bibtex
@software{tarashansky2026intaglio,
  author  = {Tarashansky, Alexander},
  title   = {INTAGLIO: Zero-tuning, peak-free single-cell ATAC-seq chromatin accessibility, Tn5-deconvolved TF footprinting, and cis-regulatory linking},
  year    = {2026},
  version = {0.6.1},
  url     = {https://github.com/openevidence/intaglio},
  license = {MIT}
}
```

See also [`CITATION.cff`](CITATION.cff).

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [`LICENSE`](LICENSE).
