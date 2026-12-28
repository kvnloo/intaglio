# INTAGLIO v0.16.0

[![Paper (v0.1.0 preprint)](https://img.shields.io/badge/Paper-v0.1.0_PDF-b31b1b.svg)](paper/INTAGLIO.pdf)

https://github.com/user-attachments/assets/49beee65-f606-451d-a81a-c7f1ca1f0741

*Explainer film (4:30, 1080p60) — recorded on v0.4.0. Full 1080p60 master MP4 is attached to the [v0.4.0 release](https://github.com/openevidence/intaglio/releases/tag/v0.4.0).*

**Zero-tuning, peak-free single-cell ATAC-seq and Multiome chromatin accessibility, Tn5-deconvolved transcription factor footprinting, and cis-regulatory linking.**

INTAGLIO (`intaglio-atac`) combines peak-free element calling, chromatin embedding, footprinting, and motif scoring into one inhomogeneous Poisson point-process model (a unified alternative to MACS2/3, Signac/ArchR/SnapATAC2, and chromVAR; see Open Benchmark and Known issues for per-dataset accuracy and memory tradeoffs).

It works directly on raw Tn5 fragment files, `.h5ad`, paired-end BAMs, or sparse, dense, and disk-backed AnnData fragment-, insertion-, and overdispersed count matrices, with zero tuning knobs.

![INTAGLIO embedding and 10x depth thinning](figures/fig1_embedding_depth_invariance.png)

*Figure 1 plate recorded on the v0.3–v0.4 legacy core (29 dimensions); see the v0.7.0 table and Known issues below for current paired metrics.*


## What's new in v0.16.0

**INTAGLIO now finds far more of the places that differ between two groups of cells, and it rarely gets their direction wrong.** `differential_accessibility()` looks at each place in two ways. It compares the fragments of both groups. It also learns from all cells of the sample how places change together, and so how the place should change on the way from one group to the other. With 25 cells of each type in a blood sample, it finds 78% of the places that differ, and SnapATAC2 finds 10%.

![Share of the differing places that each method finds in a blood sample, in three bone marrow donors, and in four samples that were set aside](figures/fig5_places_that_differ_found.png)

| Share of the differing places that is found | rank-sum test | SnapATAC2 | edgeR | DESeq2 | v0.15.5 | v0.16.0 |
|---|---:|---:|---:|---:|---:|---:|
| One blood sample, 25 cells of each type | 2% | 10% | – | – | 15% | **78%** |
| One blood sample, 100 cells of each type | 56% | 57% | – | – | 28% | **97%** |
| One blood sample, 400 cells of each type | 72% | 71% | – | – | 28% | **100%** |
| Three bone marrow donors, 10 cells per donor and type | – | – | 0% | 0% | 5% | **28%** |
| Three bone marrow donors, 30 cells per donor and type | – | – | 1% | 0% | 12% | **41%** |
| Three bone marrow donors, 100 cells per donor and type | – | – | 20% | 10% | 19% | **52%** |
| Three bone marrow donors, all their cells | – | – | 54% | 40% | 22% | **68%** |
| Thale cress, 100 cells of each type | 37% | 51% | – | – | 51% | **98%** |
| Zebrafish, 100 cells of each type | 7% | 14% | – | – | 37% | **80%** |
| Fruit fly, 100 cells of each type | 4% | 7% | – | – | **57%** | 14% |
| Mouse tissues, 100 cells of each type | 9% | 16% | – | – | **44%** | 38% |

- **How we know what differs.** We split the cells of each type. The methods saw one part. The other cells showed which places differ: at least twofold, and by at least 4.5 standard errors. In the bone marrow, other donors showed it.
- **Four samples were set aside.** We made no choice in the method by the results in thale cress, zebrafish, fruit fly and the mouse tissues. Some weak results there made us look for the causes. We did that in the other samples.
- **A caveat about v0.15.5.** In the fly and the mouse tissues it finds more of these places. But 30% and 20% of its directions are wrong there. In v0.16.0, 0.1% and 0.3% are wrong.

![Share of the calls with a wrong direction, and false calls in tests in which nothing differs](figures/fig6_places_that_differ_false.png)

**What is better**

- **Few wrong directions.** Many calls can be judged by the other cells. In one sample, 0.19% of them have the wrong direction (61% in v0.15.5). With three donors it is 0.43% (65%), and in the four samples that were set aside 0.22% (20%). The mouse tissues have the highest share of the four, 0.23%. SnapATAC2 has 0.21% in these four samples, but it makes only 27% as many calls.
- **Few false calls.** In 95 tests, both groups were cells of the same type from one sample. 92 of them give no call, and the other three give 1, 2 and 3. In 240 tests with several donors, 230 give no call. In 405 more tests the sample held only two groups of the same type, often with unequal depth or a GC bias: 403 give no call, and none gives more than one.
- **Counts of 0 and 1 work, too.** Some matrices only tell whether a cell has a fragment at a place. We cut our counts to 0 and 1 and left only a quarter of the fragments in one group. In 88 such tests both groups were cells of one type from one sample, and none of them gives a call (48 do with SnapATAC2, 3 in v0.15.5). Between cell types, it still finds 95% of the places that differ (SnapATAC2 19%).
- **About as many false calls as promised.** In 23 tests we changed a tenth of the places in real cells by a known factor. 5.3% of the calls are false, close to the 5% that we asked for (12% with SnapATAC2).
- **Marker genes come out right.** We compared six cell types of the bone marrow with all other cells. Of 60 marker genes, 57 are called more open in their own cell type, and none is called less open. In v0.15.5 it was 45 and 14.
- **RNA agrees.** We compared six pairs of blood cell types with 100 cells of each. On average, 1,179 genes change in the same direction in their RNA and at their promoter, and 184 in the opposite one. In v0.15.5 it was 889 and 570.
- **Large samples take less time.** In PBMC 10k, one cell type is compared with all others in 22 s (100 s in v0.15.5), and in PBMC 3k in 7 s (15 s). The first comparison also lists the open places, which adds 21 s and 14 s. Peak memory falls from 12.1 to 7.6 GB, and from 4.0 to 3.0 GB.
- **Chance in the computation hardly matters.** Another order of the cells or places and swapped groups changed no call in 27 comparisons. In 36 comparisons with another seed, at most 0.06% of the calls changed.

**What changes for you**

- **The places are given.** The function tests the open places of all cells together, which it finds with `call_elements()`. If a matrix came without fragments, it tests the columns. Pass `elements=` to test places of your own, as few as you like, or wide windows for broad domains.
- **There are other columns.** `score` and `z_sandwich` are gone. `lfsr` is new: it is an upper bound for the chance that the place does not differ, or differs in the other direction. `qvalue` is the mean `lfsr` of a place and all places that are surer.
- **Small differences count, too.** In a large sample, almost every place differs a little. When one cell type of PBMC 10k is compared with all others, 95% of the places are significant. The largest differences come first in the table, and `log2fc` tells how large they are.
- **No embedding is needed.** The function finds the main axes of the cells by itself, from how cells of the same group and donor differ.
- **Donor labels must be complete.** Cells without a label are now an error. Each group needs at least two donors.
- **Three arguments have no effect any more:** `n_mirrors`, `min_width_bp` and `max_width_bp`. They give a warning.

**Where it is weak**

- **A few cells of a mixed tissue.** We compared whole mouse tissues with 25 cells of each. Only 88% of the directions held in the other cells, and it should be 95%. With 100 cells of each it was 95%.
- **Differences between laboratories.** Do not put all donors of one laboratory into the same group. In one such test with 30 cells per donor, 3,694 places were called that differ between the laboratories. edgeR called one. With counts of 0 and 1 and a quarter of the fragments left in one group, it was 10,815.
- **Counts of 0 and 1 in very deep cells.** If counts are cut to 1 and most places are open in most cells, donors of unequal depth seem to differ at the common places. Then few places are called.
- **A million cells take time.** One comparison then takes 7 minutes on 30 processors and 64 GB of memory.
- **Places that are open only in a rare cell type.** They can be missing from the list, because they are not open in the sample as a whole. For 38 of the 11,000 cells in PBMC 10k, 1,535 of their 32,620 open places are not tested.

## What's new in v0.15.5

**First-principles aligner cliff retirement (4 open constants retired, 19 to 15), native 4-stream SRA support, and comprehensive statistical hardening across all 6 core modules (doublet detection, enhancer-gene linking, count-censoring detection, element calling, motif deviations & TF footprinting, differential accessibility, and inductive transform).**

- **Four aligner constants retired on first principles:** Replaces `gap_est = 2.0` (and magic multipliers) in `intaglio_mapper.hpp` with exact additive Horvitz-Thompson plus Laplace unseen-origin posterior mass (`M_unseen`), derives `max_ed` and dovetail mismatch tolerance as the exact 2-sigma and 1-sigma Binomial upper tails of the single shared effective divergence rate (0.04), and replaces the combinatorial linker entropy cutoff in `intaglio_barcode.hpp` with exact 1D Otsu bimodal entropy splitting (rescuing a missed second 5-bp linker `[[10, 15], [25, 30]]` on real *Drosophila* `SRR32948874` and lifting 1M-pair fragments from 832,583 to 840,466).
- **Smooth Phred-aware repeat-paralog & hyper-repeat MAPQ hardening:** Requires at least 2 disjoint primary syncmers before capping seed multiplicity at `f_primary`, adds an O(k) 1-SNP hyper-repeat neighbor check for `> f_rescue` / `> 8,191`-copy Alu/LINE1 families, and combines genomic divergence with the unique seed's Phred error rate via smooth union probability, cutting repeat-paralog misplacement at MAPQ >= 30 and MAPQ == 60 from 960/1,500 (64.0%) to 0/1,500 (0.0%) smoothly across Q = 2..40 while improving BOTH precision and F1 over v0.15.4 across every `hg38` read length.
- **Native 4-stream SRA auto-detection:** `detect_stream_roles()`, `align_fastqs()`, and `from_fastqs()` accept raw 4-file `fasterq-dump --split-files --include-technical` dumps (`I1 + R1 + CB + R2`), automatically identifying and skipping the unique short (< 12 bp) sample-index stream while rejecting genuinely ambiguous 4-genomic inputs.
- **Cross-module first-principles statistical hardening:**
  - **Doublet collision scoring (`embedding.py`):** Unified streaming spherical-prototype Slivnyak-Mecke Poisson line-process expected singlet triple-overlap model across all dataset sizes and both CSR and `CompactChromatinStore`, calibrated with a single unified singlet-bulk trimmed Poisson MLE geometry scale across all depths and sparsities (0.7% compact & 0.0% 8x-depth singlet FPR vs 100.0% in v0.15.4; 100% diploid 2-vs-4 heterotypic & homotypic doublet recall, AUROC 1.000; exact 0.0 `CompactChromatinStore` parity).
  - **Enhancer-gene linking (`linking.py`, `intaglio_core.cpp`):** Exact zero-mean bounded local non-null proportion `pi_1(d)` (`1 - 2*p_emp`, pure-null median ~0.0000), tempered Roeder-Wasserman weights, alpha-derived cumulative BH prefix admissibility (zero hardcoded 0.5 cliff), coherent `significant = (qvalue <= alpha) & (p_link > 0)`, and exact per-gene positive-tail PIT-GPD calibration removing cross-gene histogram deflation (200 kb distal recall 600/600 [100.0%], null proximal FP 0/158 [0.0%], AUROC(-q) 1.000, sparse bursty pure-null 0 FPs).
  - **Unified count-censoring detection (`_aj2_core.py`, `differential.py`):** Single shared column-wise Poisson missing-mass censoring detector with adjacent-step truncation and pile-up checks across all integer caps (including `cap = 100+` and `150+` `chrM` tiles), keeping real uncut diploid raw-fragment atlases like 2.38M-leaf PBMC 3k uncensored (`17.6 s`, `2.72 GB` peak RAM, exact `5,722` calls) while holding 0 false dims and 0 unmutated nuclear DA FPs across capped nulls.
  - **Element calling (`differential.py`, `openness.py`):** Tile-path 10-kb local mean over a 100-kb trimmed background mask with Chen-Rubin median-mean floor and unbiased Pearson moment dispersion (0% 2-chr CN and NB FPs, <=0.4 mean boundary-edge FPs on sharp 1-chr step domains vs 95–99% in v0.15.4, 100% recall on 2–45 kb broad domains) and fragment-path single-pass per-chromosome EB-shrunk closed baseline (haploid `chrX` recall 50/50 [100%] alongside 50/50 diploid `chr1` and bit-identical 1,012 ENCODE K562 `chr22` elements).
  - **Motif deviations, TF footprinting, DA & inductive `transform()` (`footprinting.py`, `differential.py`, `embedding.py`):** Scale-invariant per-chromosome 1D Otsu closed-mode + relative Fano excess motif weights with chunked streaming `sum_x2` (0.4% `chrM`, 5% count rare, and 55%-open binary 0/1 rare AUROC 1.0000), `cell_mask`-aware sorted/merged `open_places` scanning (30/30 [100%] rare enhancers scanned) and position-indexed `differential_footprinting`, `paired_donor` Kish effective-donor (`d_eff >= 1.5`) + Bell-McCaffrey CR2 leverage adjustment and binary GC-depth offset (0 FPs across sparse background and 1-read Donor-1 perturbations; 100% true 6-donor recall), and deduplicated unit-sphere `IntaglioEmbedding.transform()` `batch_labels` centering (L2 norm 1.0000).
- **Verified byte-exact benchmarks on v0.15.5 (16 CPU threads, local SSD, `min_mapq=30`, `hg38` 100k decoy null = 0):**

| Benchmark (measured on v0.15.5) | INTAGLIO v0.15.4 | **INTAGLIO v0.15.5** | `chromap 0.3.2-r518` |
|---|---:|---:|---:|
| **`hg38` 50 bp 1M** Exact F1 (Short-NFR / Variant) | 0.93131 (0.77007 / 0.82943) | **0.93345 (0.78502 / 0.85181)** | 0.92607 (0.64201 / 0.80884) |
| **`hg38` 50 bp 1M** Exact Precision (Err %) / Wall / RSS | 0.99926 (0.0740%) / 4.14 s / 3.55 GiB | **0.99931 (0.0690%) / 4.36 s / 3.55 GiB** | 0.99976 (0.0241%) / 20.43 s / 18.35 GiB |
| **`hg38` 50 bp symerr+2%indel 250k** Exact F1 / Wall | 0.91365 / 2.44 s | **0.92229 / 2.53 s** (7.23x faster) | 0.90951 / 18.27 s |
| **`hg38` 35 bp 250k** Exact F1 (Short-NFR) / Wall | 0.91723 (0.70231) / 1.94 s | **0.91813 (0.72741) / 1.98 s** (8.85x faster) | 0.89292 (0.47681) / 17.54 s |
| **`hg38` 100 bp 250k** Exact F1 (Err %) / Wall | 0.94194 (0.0247%) / 2.59 s | **0.94926 (0.0226%) / 2.67 s** (6.95x faster) | 0.93074 (0.0023%) / 18.54 s |
| **Real mouse `SRR37114132` (4.0M pairs)** Frags / Wall / RSS | 3,123,958 / 33.05 s / 3.40 GiB | **3,162,644 / 33.07 s / 3.40 GiB** (5.69x less RAM) | 3,097,706 / 37.92 s / 19.36 GiB |
| **Real mouse `SRR37114132`** Tool-only Peak FRiP / Soft-masked % | 35.99% / 36.69% | **34.24% / 42.37%** (1.74x cleaner than chromap-only) | 32.10% / 73.70% |
| **Real *Drosophila* `SRR32948874` (1M pairs)** Linkers / Frags | `[[10, 15]]` / 832,583 | **`[[10, 15], [25, 30]]` / 840,466** (+7,883 frags) | — |

- *(Additional multi-species real-SRA receipts previously measured on v0.15.4 vs `chromap 0.3.2-r518`: human mixed 2-layout `SRR35319940` 3.66x faster / 5.26x less RAM / 41.69% vs 37.44% FRiP, human NovaSeq Multiome `SRR37462512` 2.71x faster / 5.24x less RAM / 20.22% vs 14.31% FRiP, and rhesus macaque `SRR23940660` 3.24x faster / 5.17x less RAM / 41.65% vs 36.82% FRiP.)*

## What's new in v0.15.4

**First-principles search-completeness Bayesian MAPQ calibration (6.1x to 12.0x fewer misplaced fragments, calibrated Phred-30 error strictly below 0.10%) and reactive Merkle stack provenance (`src/intaglio/_provenance.py`).** Updates the native aligner's posterior error model to `P(wrong | R1, R2) = (M_seen + M_unseen) / (1 + M_seen + M_unseen)` with derived per-edit log-odds (lambda = ln(72) = 4.2767 at effective divergence rate 0.04, eliminating the MAPQ 50..60 plateau), Laplace-pass-rate search-completeness mass `M_unseen` for truncated rescue and repeat-masked candidates, deeper candidate verification (64 concordant / 6 rescue anchors with exact-tie early exit), and path-independent under 50 ms Merkle provenance dictionaries attached to `align_fastqs()` and `from_fastqs()` without modifying 5-column BED `fragments.tsv.gz` output.

| Paired Google Spot CPU benchmark (16 threads, local SSD, default min_mapq=30) | INTAGLIO v0.15.3 | INTAGLIO v0.15.4 | chromap 0.3.2-r518 | Delta / Win |
|---|---:|---:|---:|---|
| hg38 50 bp 1M exact precision | 0.99559 | **0.99926** | 0.99976 | 6.11x fewer FPs (3,949 to 646; error 0.0740% < 0.10% Phred-30) |
| hg38 50 bp 1M exact F1 | 0.94108 | **0.93131** | 0.92607 | Beats chromap by +0.52 pp (short-NFR +12.81 pp, variant +2.06 pp) |
| hg38 50 bp 1M wall time (s) | 3.90 | **4.14** | 20.84 | 5.03x faster than chromap (5.17x less RAM) |
| hg38 35 bp 250k exact precision | 0.99409 | **0.99847** | 0.99894 | 3.95x fewer FPs (1,289 to 326); F1 0.91723 vs chromap 0.89292 (9.18x faster) |
| hg38 100 bp 250k exact precision | 0.99711 | **0.99975** | 0.99998 | 12.04x fewer FPs (662 to 55; error 0.0247%); F1 0.94194 vs chromap 0.93074 (7.07x faster) |
| Real SRA SRR37114132 (4.0M pairs) peak FRiP of tool-only frags (%) | — | **35.99** | 18.88 | 1.91x higher open-peak FRiP & 2.27x lower repeat fraction (36.69% vs 83.41%) |
| Real SRA SRR37114132 (4.0M pairs) peak RSS (GiB) | 3.410 | **3.401** | 19.353 | 5.69x less RAM (+26,252 net unique frags over chromap; dropped 76,066 frags that were 93.65% repeats) |

- **Smooth Phred calibration, null purity & exact downstream parity:** On hg38 50 bp 1M, misplaced rate decreases monotonically across every threshold (min_mapq 10: 0.2368%, 20: 0.0909%, 30: 0.0740%, 40: 0.0622%, 50: 0.0619%, 60: 0.0601%), with 0 fragments on 100,000 random hg38 decoy pairs, bit-exact 1 vs 4 thread and read-order shuffle SHA-256 invariance (0.999828 R1/R2 swap Jaccard), exact 0.0 downstream bit parity with v0.15.3 across Buenrostro, PBMC 3k, gene activity, and K562 chr22, and 0 false calls across all 5 null classes.

## What's new in v0.15.3

**Native C++20/OpenMP FASTQ-to-Fragments scATAC, Multiome, and bulk ATAC aligner replacing `chromap` (`build_index`, `inspect_index`, `detect_stream_roles`, `detect_chemistry`, `align_fastqs`, `from_fastqs`).** Uses a compact memory-mapped strand-symmetric open-syncmer genome index (`.iidx`, inline singletons + 2-bit packed reference + automatic cross-species mitochondrial/organelle tagging), in-flight blind stream-role and barcode chemistry detection with bundled lossless 10x whitelists (`atac_737K-arc-v1` and `737K-cratac-v1`, 18.3 KB total, handling spacers, adapter tails, per-read mixed multi-layouts, and combinatorial linkers with zero FASTQ rewriting), bit-parallel short-NFR overlap trimming, Myers semi-global alignment, exact Tn5 +4/-5 shifting, deterministic parallel PCR deduplication, native parallel BGZF `fragments.tsv.gz` output, and zero-copy `from_fastqs()` streaming straight into a `ChromatinDataset`.

| Head-to-head Google Spot CPU benchmark (16 threads, local SSD) | chromap 0.3.2-r518 | INTAGLIO v0.15.3 | Delta / Ratio |
|---|---:|---:|---|
| Full hg38 index build time (s) | 189.6 | **48.2** | 3.93x faster |
| Full hg38 index size (GiB) | 11.691 | **3.348** | 3.49x smaller |
| Full hg38 index build peak RSS (GiB) | 26.09 | **4.28** | 6.09x less RAM |
| hg38 50 bp 1M exact F1 | 0.9455 | **0.9472** | +0.17 pp (recall 0.9032 vs 0.8969, precision 0.9956 vs 0.9996, variant recall 0.8945 vs 0.8799) |
| hg38 50 bp 1M wall time (s) | 20.78 | **4.19** | 4.96x faster |
| hg38 50 bp 1M peak RSS (GiB) | 18.96 | **3.58** | 5.30x less RAM |
| hg38 35 bp 250k exact F1 | 0.9035 | **0.9331** | +2.95 pp (8.66x faster) |
| hg38 100 bp 250k exact F1 | 0.9480 | **0.9583** | +1.03 pp (6.97x faster) |
| Real SRA SRR37114132 (4.0M pairs) wall time (s) | 40.57 | **28.11** | 1.44x faster (zero wrapper; +101,953 unique fragments) |
| Real SRA SRR37114132 (4.0M pairs) peak RSS (GiB) | 19.29 | **3.41** | 5.66x less RAM (zero-copy from_fastqs 33.65 s, 3.39 GiB) |

- **Null calibration, invariance & exact downstream parity:** Returns 0 fragments on 100,000 random hg38 decoy pairs, bit-exact SHA-256 invariance across 1 vs 4 threads and read-order shuffles (both whitelist and passthrough modes; 0.999007 R1/R2 swap Jaccard across 20,000 hg38 pairs), exact 64-bit coordinate fidelity past 2^31 and 2^32 bp single contigs, exact 0.0 bit parity with v0.15.2 across Buenrostro, PBMC 3k, gene activity, and bulk K562 chr22, and 0 false calls across all 5 null classes; also validates binary `.iidx`/`.iwl` headers strictly, refreshes `_ThreadpoolController()` dynamically in `_single_thread_blas()`, adds a concise read-only `IntaglioEmbedding.__repr__()` / `opk_W` view, and remaps shard cell indices when `from_fastqs(min_frags_per_cell > 1)` filters cells.

## What's new in v0.15.2

**2.6x to 6.0x lower peak RAM on dense 256-bp raw-tile genomes and ultra-high-rank atlases at exact 0.0 embedding bit parity.** Streams large block eigensolves (`k_b > 32`) inside `_deterministic_block_qve_edge()` and `block_eigs_gpu()` in bounded 64 MiB chunks, replaces the monolithic `O(P x D)` `float64` OPK buffer with streaming `W_buf`-free C++20/OpenMP kernels (`Z_A = Z_eff @ A_mat` projection directly into compact per-row symmetric `int16`), stores `IntaglioEmbedding` OPK weights compactly in `int16` (preserving full backward compatibility for `emb.opk_W` and legacy `.npz` files), streams `save(opk_precision="int8")` and `compute_same_state_log_bf_knn()` in bounded row chunks, executes `transform()` directly on compact `int16` weights without allocating a `float64` weight copy, and advises the OS (`MADV_DONTNEED`) to retire read-once chromosome shard memmaps.

| Paired Google Spot CPU benchmark (3-run mean, fresh OS subprocesses, 8 threads) | v0.15.1 | v0.15.2 | Delta / Parity |
|---|---:|---:|---|
| PBMC 10k dense 256-bp peak RSS (MB) | 27292.6 | **10331.3** | -16961.4 MB (2.64x lower RAM; exact 0.0 Z diff) |
| PBMC 3k dense 256-bp peak RSS (MB) | 8877.2 | **3299.1** | -5578.1 MB (2.69x lower RAM; exact 0.0 Z diff) |
| PBMC 3k dense 256-bp end-to-end wall (s) | 58.15 | **57.03** | -1.11 s faster |
| High-rank OPK stress (1M x 1,200) OPK peak RSS (MB) | 18082.8 | **3020.0** | 5.99x lower OPK RAM (save int8 total 3960.6 MB, 4.57x lower) |
| High-rank OPK stress (1M x 1,200) OPK wall (s) | 75.78 | **9.69** | 7.82x faster OPK |
| High-rank OPK stress (1M x 1,200) transform wall (s) | 1.577 | **0.081** | 19.5x faster transform |
| Buenrostro peak RSS (MB) | 1152.0 | **939.1** | -212.9 MB lower RAM (exact 0.0 Z diff) |
| BMMC 69k end-to-end CPU wall (s) | 54.74 | **54.72** | -0.02 s (exact 0.0 Z & transform diff) |
| Cusanovich 45k end-to-end CPU wall (s) | 187.43 | **187.17** | -0.26 s (exact 0.0 Z & transform diff) |

- **Exact 0.0 parity & lifecycle hardening:** Matches v0.15.1 bit-for-bit on `fit_embedding()` (`max |dZ|` = 0.0 across PBMC 10k, PBMC 3k, Buenrostro, BMMC 69k CPU & L4 GPU, and Cusanovich 45k), bulk K562 elements (0.0), and gene activity (0.0); keeps 0 false calls across all 5 null classes on both CPU and zero-CuPy NVIDIA L4 GPU; adds deterministic `base.pk.close()` cleanup in `_fit_component`, PID fork guard in `_CudaDriver.free()`, and 64-bit `(end[i] - 1)` widening in `intaglio_count_lengths` (14 open constants unchanged).

## What's new in v0.15.1

**Zero-dependency NVIDIA GPU acceleration out of the box.** `pip install intaglio-atac` now runs on NVIDIA GPUs directly via Python `ctypes` against `libcuda.so.1` (Linux) or `nvcuda.dll` (Windows) using a bundled 464 KiB precompiled multi-architecture `--fmad=false` fatbin (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_100`, `sm_120`, plus `compute_75` PTX forward compatibility). No `cupy-cuda12x` install, no NVRTC compilation delay, non-destructive context pushing (`cuCtxPushCurrent_v2` / `cuCtxPopCurrent_v2`) so existing PyTorch or JAX contexts stay untouched, and clean recovery across external context teardown or primary-context resets.

| Like-for-like NVIDIA L4 GPU benchmark (3-run mean, fresh OS subprocesses) | v0.15.0 (CuPy + NVRTC) | v0.15.1 (ctypes fatbin) | Delta / Parity |
|---|---:|---:|---|
| BMMC 69k cold GPU init + load (s) | 1.432 | **0.217** | 6.60x faster cold start |
| BMMC 69k cold end-to-end L4 wall (s) | 27.08 | **24.79** | -2.29 s faster (warm 25.65 -> 24.57 s; exact 0.0 bit diff) |
| BMMC 69k L4 host RSS (MB) | 7161.2 | **6441.7** | -719.5 MB lower host RAM |
| BMMC 69k L4 peak VRAM (MB) | 2482.0 | **2120.0** | -362.0 MB lower VRAM (0.0 MB leaked vs 2.0 MB) |
| BMMC 69k L4 total Host + VRAM (MB) | 9643.2 | **8561.7** | -1,081.5 MB (-1.08 GB) lower total memory |
| Cusanovich 45k cold GPU init + load (s) | 1.508 | **0.223** | 6.76x faster cold start |
| Cusanovich 45k cold end-to-end L4 wall (s) | 101.64 | **95.53** | -6.11 s faster (warm 100.13 -> 95.31 s; exact 0.0 bit diff) |
| Cusanovich 45k L4 host RSS (MB) | 12863.7 | **12093.4** | -770.3 MB lower host RAM |
| Cusanovich 45k L4 peak VRAM (MB) | 5196.0 | **4902.0** | -294.0 MB lower VRAM (0.0 MB leaked vs 2.0 MB) |
| Cusanovich 45k L4 total Host + VRAM (MB) | 18059.7 | **16995.4** | -1,064.3 MB (-1.06 GB) lower total memory |

- **Exact 0.0 bit parity & zero regressions:** Matches v0.15.0 bit-for-bit on GPU (`max |dZ| = 0.0`, `max |dW| = 0.0`, repeat bit diff 0.0, CPU-vs-GPU 15-NN Jaccard 1.000000) and CPU (Buenrostro, PBMC 3k, gene activity, K562 elements), keeps 0 false calls across all 5 null classes on both CPU and L4 GPU, preserves caller CUDA contexts intact across teardown/reset, frees 100% of VRAM on partial-init OOM, and widens `intaglio_count_lengths` fragment-length subtraction to 64-bit integer arithmetic.

## What's new in v0.15.0

**INTAGLIO now finds much more of the open chromatin in samples with few reads.** `call_elements()` compares every place in the genome with the closed DNA of the same sample. A place is called open if closed DNA would not explain how many fragments it holds and how short they are.

![Agreement with ENCODE's peaks in 12 mouse tissues with 10%, 25% and all of the reads, and the number of places called in DNA without chromatin](figures/fig4_open_chromatin_by_depth.png)

| Agreement with ENCODE's peaks (F1 in base pairs) | MACS3 3.0.3 | v0.14.9 | v0.15.0 |
|---|---:|---:|---:|
| 12 mouse tissues, 10% of the reads | 0.274 | 0.317 | **0.567** |
| 12 mouse tissues, 25% of the reads | 0.483 | 0.548 | **0.676** |
| 12 mouse tissues, all reads | 0.679 | 0.741 | **0.745** |
| K562, 5% of the reads | 0.043 | 0.060 | **0.344** |
| K562, 10% of the reads | 0.165 | 0.189 | **0.483** |
| K562, 25% of the reads | 0.361 | 0.420 | **0.623** |
| K562, all reads | 0.617 | 0.704 | **0.737** |
| GM12878, 5% of the reads | 0.287 | 0.278 | **0.541** |
| GM12878, 10% of the reads | 0.433 | 0.444 | **0.651** |
| GM12878, 25% of the reads | 0.616 | 0.649 | **0.759** |
| GM12878, all reads | 0.760 | 0.818 | **0.839** |

- Each value is the mean over ENCODE's strict, default and ranked peak lists. In the mouse tissues, these three lists agree with each other at 0.73 to 0.78.
- The 12 mouse tissues were not used while the method was developed; K562 and GM12878 were. 10% of the reads are 2.9 million read pairs per tissue on average.
- With all reads, v0.15.0 is better than v0.14.9 in 7 of the 12 tissues.

**What is better**

- **More places.** With 10% of the reads, 44% of ENCODE's peaks hold the middle of a called place (28% in v0.14.9, 32% with MACS3).
- **They show in a second replicate, too.** At this depth, 14,607 of 14,720 places per tissue hold more cuts than their surroundings in the second replicate as well (9,002 of 9,010 in v0.14.9, 10,127 of 10,780 with MACS3).
- **Fewer false places.** In human DNA without chromatin, 64 places are called (203 in v0.14.9, 11,302 with MACS3). In four simulated samples whose counts scatter far more than chance and where nothing is open, 4 places are called instead of 8,859.
- **Fewer false footprints.** In DNA without chromatin, those with q <= 0.05 fall from 185 to 39. The 26 with a probability of binding (`p_bind`) of 0.5 or more stay, since they lie in the false places.
- **Calling is as fast as before, or faster.** It takes 9 s on K562 (15 s in v0.14.9), 12 s on PBMC 3k (14 s) and 20 s on PBMC 10k (20 s). Peak memory changes by -0.2 to +0.3 GB.

**What changes for you**

- **Other calls.** Functions, arguments and columns stay the same, but the list of places differs. With all reads it is longer: 49,653 places instead of 36,367 in K562, 119,498 instead of 90,134 in PBMC 10k.
- **Wider places with few reads.** With 10% of the reads they are 1,135 bp wide on average (679 in v0.14.9), and 83% of their base pairs lie in a peak (98%). About half of the gain in F1 comes from the width: with every place drawn 600 bp wide, F1 is 0.406 (0.284 in v0.14.9, 0.307 with MACS3).
- **Narrower places in the PBMC samples:** 508 bp on average in PBMC 3k (657 in v0.14.9) and 445 bp in PBMC 10k (699). 10x Genomics draws its peaks about 850 bp wide.
- **Agreement with the lists of 10x Genomics:** F1 goes from 0.651 to 0.662 (3k) and from 0.662 to 0.629 (10k). With all places drawn 860 bp wide, it goes from 0.770 to 0.766 and from 0.764 to 0.773.
- **Footprints only in called places.** Elsewhere `p_bind` is at most `alpha` and the q-value is 1, so a site in an open place that was missed is not called either. In GM12878 this removes 2% of the footprints with q <= 0.05. Agreement with ChIP-seq stays the same.
- **A shallow sample without chromatin gives a few more false places:** 15 instead of 8 with 20% of the reads, 6 instead of 2 with 5%.
- **Comparing footprints between two groups of cells takes longer:** 65 s instead of 46 s for 22 factors on PBMC 3k, because each group gets its own list of open places.

## What's new in v0.14.9

- **Deterministic 2-grid Residual-Congruence Block-QVE spectral edge (`src/intaglio/_aj2_core.py`, `src/intaglio/csrc/intaglio_aj2.hpp`, `src/intaglio/_cuda_backend.py`, `src/intaglio/csrc/intaglio_cuda.cu`):** Replaces the 4-draw random-sign Lanczos null edge and its empirical Tracy-Widom padding with an exact deterministic 2-sided heterogeneous-variance Quadratic Vector Equation (QVE) solved over exact local cis block residual-congruence eigenvalues across two half-shifted Bayes-odds genomic grids (using scale-invariant C++20/OpenMP cyclic Jacobi for blocks up to 32 features and exact LAPACK `eigvalsh` above, with zero block-subdivision cap, probability-weighted design-residual row leverage measures, and full scale invariance across 1e-200 to 1e+200). Eliminates seed-driven rank flips completely (5-seed 15-NN Jaccard 1.000000 across Arabidopsis, Buenrostro, Chen, and PBMC 3k, with exact cross-CPU parity under `AVX512F` disabled), eliminates 25/25 high-batch-count multi-batch null false-call runs and 4 false dimensions on boundary-straddling 16x cis-block nulls, and retires two fixed constants (`n_signed_draws = 4` and `tw_pad = 3.5`).
- **2.90x faster BMMC 69k CPU & 2.02x faster BMMC 69k L4 GPU with lower host RAM:** Deleting the 4 signed Lanczos solves and their `v_draw` buffer cuts end-to-end BMMC 69k CPU wall time from 163.29 s to 56.40 s (-852.5 MB host RSS) and NVIDIA L4 GPU wall time from 67.74 s to 33.61 s (-30.5 MB host RSS, 2.47 GB peak VRAM, 0.0 MB pool retained after return). On Cusanovich 45k, the exact local block edge recovers 147 vs 97 biological tissue dimensions, lifting 15-NN purity from 0.8363 to 0.8408 (+0.45 pp), macro purity from 0.8245 to 0.8293 (+0.48 pp), and 10x depth mixing from 0.1966 to 0.2214 (+2.48 pp) while cutting CPU peak RSS by 1,441.1 MB (with +42.7 s CPU / +29.7 s L4 GPU wall from the 50 additional retained Lanczos eigenvectors; 5.19 GB peak VRAM).
- **Hardened GPU backend & `embedding.backend` provenance (`src/intaglio/embedding.py`, `src/intaglio/_cuda_backend.py`, `src/intaglio/csrc/intaglio_cuda.cu`):** Exposes `IntaglioEmbedding.backend` (`"cpu"` or `"cuda"`, preserved across `save()`/`load()`), enforces pure 7-bit ASCII CUDA kernel source (safe under `LC_ALL=C` containers), adds thread-safe per-device NVRTC module caching, partial-init GPU cleanup on OOM, NaN-safe refresh gating, strict `device="cuda"` validation even on empty matrices, and GPU `pair_mass` finite/non-negative checks, while preserving exact 0.0 bulk calling/footprinting parity and 0 false calls across all 5 null classes on both CPU and L4 GPU.

| Paired benchmark (3-run mean, fresh OS subprocesses) | v0.14.8 | v0.14.9 | Change |
|---|---:|---:|---|
| BMMC 69k end-to-end CPU wall (s) | 163.29 | 56.40 | 2.90x faster (-106.9 s on CPU) |
| BMMC 69k end-to-end CPU RSS (MB) | 6365.4 | 5512.9 | -852.5 MB lower host RAM |
| BMMC 69k end-to-end NVIDIA L4 wall (s) | 67.74 | 33.61 | 2.02x faster (2.47 GB peak VRAM, Jaccard 1.000000) |
| BMMC 69k end-to-end NVIDIA L4 host RSS (MB) | 5367.5 | 5337.0 | -30.5 MB lower host RAM (0.0 MB VRAM after return) |
| Cusanovich 45k end-to-end CPU RSS (MB) | 12224.0 | 10782.9 | -1,441.1 MB lower CPU RAM |
| Cusanovich 45k 15-NN purity | 0.8363 | 0.8408 | +0.45 pp (+0.48 pp macro, +2.48 pp depth mixing; 147 vs 97 dims) |
| Cusanovich 45k end-to-end NVIDIA L4 wall (s) | 77.16 | 106.83 | +29.7 s for 50 extra retained biological dims (5.19 GB VRAM, Jaccard 1.000000) |
| Arabidopsis 5-seed 15-NN Jaccard | 0.9715 | 1.0000 | 0 rank flips across seeds (27 == 27) |
| Multi-batch structureless null false-call runs (25 tests) | 25 | 0 | 100% false-call elimination via design-residual row weights |
| Boundary-straddling 16x cis-block null rank | 4 | 0 | 100% false-dimension elimination |

## What's new in v0.14.8

- **Single-pass C++20/OpenMP CSR admission (`src/intaglio/csrc/intaglio_aj2.hpp`, `fragments.py`):** Validates canonical integer-count CSR matrices and computes exact row/column count moments in one C++20 pass (`intaglio_aj2_admit_moments` + `intaglio_aj2_admit_assign`, zero caller mutation, portable baseline flags, capped scratch memory, full 64-bit `indptr`), cutting `from_tile_matrix()` wall time 8.6x on BMMC 69k (6.07 -> 0.70 s, -1934 MB admission RAM) and 3.6x on Cusanovich 45k (9.21 -> 2.54 s, -3593 MB admission RAM) with bit-exact 0.0 CPU drift.
- **Optional CUDA GPU acceleration (`device="auto"|"cpu"|"cuda"`, `src/intaglio/_cuda_backend.py`, `src/intaglio/csrc/intaglio_cuda.cu`):** Fulfills `device` on `Intaglio` and `fit_embedding()` with an optional CuPy/NVRTC bit-packed 64-bit-pointer GPU tape (`--fmad=false`) plugged directly beneath INTAGLIO's unchanged conditional spectral eigensolver and OPK projection (originally via `cupy-cuda12x` in v0.14.8; replaced in v0.15.1 by the bundled zero-dependency `ctypes` CUDA Driver fatbin so plain `pip install intaglio-atac` runs on NVIDIA GPUs out of the box). On a single NVIDIA L4 GPU, cuts end-to-end `from_tile_matrix() + fit_embedding()` wall 4.03x on BMMC 69k (284.44 -> 70.61 s, -1817 MB host RAM) and 4.48x on Cusanovich 45k (353.30 -> 78.80 s, -3858 MB host RAM) at 1.000000 15-NN Jaccard parity, 0.0 fixed-GPU repeat bit difference, and 0.0 MB retained CuPy pool memory after return.
- **Zero new open constants & full null calibration on CPU and GPU:** Preserves 16 open audited constants unchanged, 0 false calls across all 5 null classes on both CPU and NVIDIA L4 GPU (including 2,000, 16,000, and 70,000-cell structureless nulls), silent CPU fallback under `device="auto"` when CuPy, a GPU, VRAM, or the 2^24 count envelope is unavailable, and explicit `RuntimeError` when `device="cuda"` cannot run on GPU.

| Paired benchmark (3-run mean, fresh OS subprocesses) | v0.14.7 | v0.14.8 | Change |
|---|---:|---:|---|
| BMMC 69k tile-matrix admission CPU wall (s) | 6.07 | 0.70 | 8.62x faster (exact 0.0 CPU drift) |
| BMMC 69k tile-matrix admission RSS (MB) | 6064.8 | 4130.8 | -1934.0 MB lower admission RAM |
| Cusanovich 45k tile-matrix admission CPU wall (s) | 9.21 | 2.54 | 3.63x faster (exact 0.0 CPU drift) |
| Cusanovich 45k tile-matrix admission RSS (MB) | 11149.4 | 7556.4 | -3593.0 MB lower admission RAM |
| BMMC 69k end-to-end NVIDIA L4 wall (s) | 284.44 | 70.61 | 4.03x faster vs v0.14.7 CPU (Jaccard 1.000000) |
| BMMC 69k end-to-end NVIDIA L4 host RSS (MB) | 6489.8 | 4672.5 | -1817.4 MB (-28.0% lower host RAM) |
| Cusanovich 45k end-to-end NVIDIA L4 wall (s) | 353.30 | 78.80 | 4.48x faster vs v0.14.7 CPU (Jaccard 1.000000) |
| Cusanovich 45k end-to-end NVIDIA L4 host RSS (MB) | 12344.0 | 8486.2 | -3857.8 MB (-31.3% lower host RAM) |
| 70,000-cell structureless null rank (CPU & L4 GPU) | 0 | 0 | exact 0 spurious dimensions |

## What's new in v0.14.7

- **End-to-end `int64` CSR `indptr` breaks the 2^31 - 1 nonzero ceiling (`src/intaglio/csrc/intaglio_aj2.hpp`, `_aj2_core.py`, `embedding.py`, `fragments.py`):** Upgrades all 19 spectral C++20 kernels and Python callers from 32-bit to 64-bit CSR row/column pointers (`int64_t`) while retaining compact 32-bit row/column indices (halving index RAM versus 64-bit indices above 2.15B nonzeros). Verified live under ASan+UBSan at virtual offsets past 2.20B nonzeros.
- **Zero-copy L1-striped SpMM & shared `_Collision` buffers (1.12x faster on BMMC 69k, -860 MB RAM on Cusanovich 45k):** Exploits the already-sorted column slices of CSR/CSC matrices to sweep 4,096-row L1-resident stripes with zero data duplication when `n > 65,536` (exercised by BMMC 69k, where per-thread vectors spill L2), fuses `m_col`/`q_col`/`row_sum` into one OpenMP pass (`intaglio_aj2_col_stats`), and shares `_Collision` scratch buffers across all 4 random-phase draws (cutting peak RAM on Cusanovich 45k, which has 45,033 cells and runs the unstriped path).
- **Zero accuracy drift, bit-exact determinism & portable baseline C++20:** Preserves exact 1.000000 15-NN Jaccard parity (`max |dZ| <= 1.6e-14` on BMMC 69k, 0.0 on Cusanovich 45k), 0.0 fixed-thread repeat bit difference via deterministic OpenMP static scheduling, 0 false calls across all 5 null classes (including 70,000-cell structureless nulls exercising the `n > 65,536` L1-striped path), 16 open audited constants unchanged, `#ifdef _OPENMP` guards across all of `intaglio_aj2.hpp`, `#ifndef INTAGLIO_NO_ZLIB` cleanup, and BAM header `n_ref` OOM guard.

| Paired benchmark (3-run mean, 8 threads) | v0.14.6 | v0.14.7 | Change |
|---|---:|---:|---|
| BMMC 69k CPU embedding wall (s) | 124.43 | 111.01 | 1.12x faster (-13.4 s; Jaccard 1.000000, repeat diff 0.0) |
| BMMC 69k peak RSS (MB) | 8246.2 | 8262.8 | +16.6 MB (+0.20% for 16.8 MB stripe index) |
| Cusanovich 45k CPU embedding wall (s) | 132.84 | 131.88 | parity (1.007x; unstriped path, max dZ 0.0) |
| Cusanovich 45k peak RSS (MB) | 16596.9 | 15736.8 | -860.1 MB (-5.18% lower RAM) |
| 70,000-cell structureless null rank (L1-striped path) | 0 | 0 | exact 0 spurious dimensions (n > 65,536) |
| Bulk, scATAC, & gene activity parity | 0.0 | 0.0 | exact parity (15-NN Jaccard 1.000000) |

## What's new in v0.14.6

- **Parallel C++20/OpenMP BGZF, BAM, and fragment text ingest (`src/intaglio/csrc/intaglio_core.cpp`, `src/intaglio/fragments.py`):** Inflates BGZF blocks and parses paired-end BAM records and fragment TSV files in parallel while preserving exact file order and bit-identical coordinate and length-histogram parity against `pysam`. Hardened against malformed BAM headers and records, discordant inter-chromosomal mate coordinates, non-2-character barcode tags, negative or overflowing text coordinates, empty 28-byte BGZF files, block-truncated BAMs, and RFC-1952 concatenated BGZF+gzip streams.
- **Faster PWM scanning, direct `.fai` FASTA reading, and vectorized element scoring (`src/intaglio/csrc/intaglio_core.cpp`, `src/intaglio/differential.py`):** Adds an 8-bp prefix reachability lookup table with a Higham float32 rounding bound inside `intaglio_scan_pwm_one`, reads uncompressed FASTAs straight from their `.fai` line layout (honoring `sequence_always_upper`, UTF-8 contigs, and exact-multiple EOF lines without trailing newlines), and vectorizes `norm.isf` in `call_accessible_elements`.
- **Zero call differences & zero new open constants:** Cuts end-to-end bulk wall time 1.64x on K562 (117.1 -> 71.6 s; BAM ingest 2.67x faster) and 1.98x on GM12878 (184.7 -> 93.1 s; BAM ingest 3.90x faster), and cuts PBMC 10k ingest 2.43x (115.6 -> 47.6 s), with exact 0.0 difference on all element calls, TF footprints, scATAC embeddings, and gene activity matrices (16 open audited constants unchanged).

| Paired benchmark (3-run mean, 8 threads) | v0.14.5 | v0.14.6 | Change |
|---|---:|---:|---|
| GM12878 BAM ingest wall (s) | 107.93 | 27.70 | 3.90x faster |
| GM12878 end-to-end bulk wall (s) | 184.65 | 93.11 | 1.98x faster (0.0 call diff) |
| K562 BAM ingest wall (s) | 47.79 | 17.93 | 2.67x faster |
| K562 end-to-end bulk wall (s) | 117.08 | 71.55 | 1.64x faster (0.0 call diff) |
| PBMC 3k ingest + elements wall (s) | 58.07 | 38.59 | 1.50x faster (-209 MB peak RSS) |
| PBMC 10k fragment ingest wall (s) | 115.62 | 47.59 | 2.43x faster (+34 MB peak RSS) |
| PBMC 10k ingest + elements wall (s) | 162.23 | 85.69 | 1.89x faster (0.0 call diff) |
| SRR5123141 879-motif pipeline wall (s) | 32.65 | 26.14 | 1.25x faster (0.0 call diff) |
| Bulk elements, footprinting, & scATAC parity | 0.0 | 0.0 | exact 0.0 diff vs v0.14.5 |

## What's new in v0.14.5

- **Neighborhood-pooled single-cell gene activity (`src/intaglio/gene_activity.py`, new):** After `fit_embedding()`, `Intaglio.gene_activity()` (and `compute_gene_activity(..., embedding=emb)`) pools each cell's gene counts and depth four steps along the 15-nearest-neighbour graph of the fitted embedding, then scales each gene's pattern by the share of its variance that is not counting noise (measured algebraically from each cell's residual against its reversible-walk neighbourhood, with no Poisson count assumption).
- **Large accuracy & null-calibration wins:** Across 12 held-out multiome BMMC samples, macro label transfer from paired RNA rises 0.416 -> 0.597 (+18.1 pp, +17.1 pp over MAGIC 3.0.0 exact 0.426), marker AUROC rises 0.599 -> 0.853 (+25.4 pp, +6.6 pp over MAGIC 0.788), depth-free FOSCTTM drops 0.215 -> 0.081, and null-gene false strength drops 31.9x (0.333 -> 0.0105, 18.3x lower than MAGIC 0.192). On the two paired datasets scored against ArchR 1.0.3 (same cells, genes, and null genes), pooled activity beats ArchR's own route by +5.7 pp macro on PBMC 3k (0.692 vs 0.636; 23.6x lower false strength) and +15.5 pp on BMMC s3d6 (0.686 vs 0.531; marker AUROC 0.853 vs 0.861; 11.3x lower false strength).
- **Lazy `GeneActivityMatrix`, exact parity & tradeoffs:** Returns a lazy `GeneActivityMatrix` (`A[:, j]`, `A[cells]`, `toarray()`, `tocsr()`, `sum()`, `mean()`, `@`, plus `genes=[...]`) without holding a dense matrix in RAM, while keeping raw sparse sums unchanged without an embedding and exact 0.0 parity on bulk elements, TF footprinting, and scATAC embeddings. Pooling adds modest setup cost on small libraries (PBMC 3k 500-gene query 0.146 -> 0.384 s), retains sharp separation on rare 10-cell populations (marker AUROC 0.9985), and adds 1 new open audited constant (`N_STEPS = 4`, 15 -> 16 open entries); differential tests and gene-gene correlations belong on raw sums (`compute_gene_activity(ds, tss_df)`).

| Paired benchmark (12 untouched BMMC + PBMC 3k/10k) | v0.14.3 | v0.14.5 | Change |
|---|---:|---:|---|
| BMMC 12-sample macro label transfer | 0.41649 | 0.59740 | +18.09 pp (+17.14 pp vs MAGIC 3.0.0) |
| BMMC 12-sample cell-type accuracy | 0.64847 | 0.77732 | +12.89 pp (12 of 12 samples) |
| BMMC 12-sample marker AUROC | 0.59923 | 0.85328 | +25.41 pp (+6.56 pp vs MAGIC 3.0.0) |
| BMMC 12-sample depth-free FOSCTTM | 0.21522 | 0.08067 | 2.67x lower (vs MAGIC 0.13252) |
| BMMC 12-sample paired RNA gene correlation | 0.04117 | 0.12506 | 3.04x higher (vs MAGIC 0.10557) |
| BMMC 12-sample null false strength (abs log2) | 0.33332 | 0.01046 | 31.9x lower (18.3x below MAGIC) |
| PBMC 3k macro label transfer | 0.6141 | 0.6939 | +7.98 pp (+5.65 pp vs ArchR 1.0.3 on 2040 genes) |
| PBMC 3k marker AUROC | 0.6622 | 0.8823 | +22.01 pp (false strength 1.482 -> 0.0327) |
| PBMC 10k macro label transfer | 0.5686 | 0.7472 | +17.86 pp (marker AUROC 0.6830 -> 0.8572) |
| Bulk elements, footprinting, & scATAC parity | 0.0 | 0.0 | exact 0.0 diff vs v0.14.3 |

## What's new in v0.14.3

- **Retires 3 hand-set nucleosome periodicity thresholds (1.15x, z = 5.0, 0.05x):** `infer_fragment_physics()` compares an exact unimodal Poisson PAVA fit against a tight upper-bound bimodal fit on 10-bp bins over [20, 290) bp via Quasi-BIC, cutting 500-seed unimodal FPs 100 -> 0 and lifting 150-seed weak-ATAC recall 67 -> 138, with identical fragment-length physics on all 5 real libraries.
- **Harmonic-mean `R_nfr` (`4*mu*(L-mu)/L`) trade:** On 12-seed uneven nulls (SD 28 bp, ~3,480 sites), 130 bp fell 116 -> 30 (holds across fixtures: 1,194 -> 479 over 60 seeds), 165 bp rose 8 -> 58, two-peak stayed 16 -> 16, and 210 bp moved 57 -> 26 (spread-dependent: 185 -> 22 at SD 20 vs 213 -> 340 at SD 45; 137 -> 202 over 60 seeds).
- **Synthetic planted recall trades:** On 20-seed planted sets (2,000 sites), `p_bind >= 0.5` rose at 165 bp (1,996 -> 2,000) and fell at 100 bp (1,976 -> 1,920), 130 bp 40k (1,914 -> 1,877), and const 150 bp (1,297 -> 0); `fp_significant` fell at 100 bp (1,999 -> 1,987), 130 bp 40k (1,987 -> 1,982), 150 bp 40k (1,942 -> 1,927), and 210 bp 40k (1,951 -> 1,912).
- **Real-library physics & open constants (15 net):** Real-ATAC fragment physics are identical (inferred `R_nfr` parity; real-ATAC footprinting was not rerun) and 1x 879-JASPAR naked DNA stayed 0 / 1. Retiring the 3 periodicity thresholds (1 grouped entry) and tracking the 290 bp bound alongside #13 (`R_nfr` mult 4), #14, and #15 keeps 15 open entries.
- **Hard-masked FASTA & canonical-pair EB `alpha`:** Merging reverse-complement k-mers into total canonical cut weights and scaling background to observed weights lifts 9-bp hard-masked `eb_prior_pseudo` 2.856 -> 499.998, K562 0.66095 -> 0.66102, and recall on 3 of 4 atlases (PBMC 3k unchanged at 0.47658).

| Benchmark (8-thread single run) | v0.14.2 | v0.14.3 | Change |
|---|---:|---:|---|
| 500-seed unimodal nucleosome periodicity null FPs | 100 | 0 | 100 -> 0 (0.00%) |
| 150-seed shallow weak-ATAC periodicity recall | 67 | 138 | 2.06x recall |
| 9-bp hard-masked unbiased FASTA `eb_prior_pseudo` | 2.856 | 499.998 | flat canonical prior |
| Uneven open-chromatin 130 bp null (`p_bind >= 0.5`) | 116 | 30 | -74.1% (12 seeds, SD 28; holds at 60 seeds) |
| Uneven open-chromatin 210 bp null (`p_bind >= 0.5`) | 57 | 26 | -54.4% (12 seeds, SD 28; spread-dependent) |
| Uneven open-chromatin 165 bp null (`p_bind >= 0.5`) | 8 | 58 | +50 (12 seeds, SD 28; trade) |
| Planted recall 165 bp / 130 bp 40k / const 150 bp | 1996 / 1914 / 1297 | 2000 / 1877 / 0 | +4 / -37 / -1297 (trade) |
| K562 elements `bp-F1` (22 chroms) | 0.66095 | 0.66102 | +0.007 pp (`>=70%`-GC CpG +1) |
| Blind HepG2 elements `bp-F1` (22 chroms) | 0.80970 | 0.80970 | exact parity (recall +0.004 pp) |
| GM12878 elements `bp-F1` (22 chroms) | 0.84468 | 0.84463 | -0.005 pp (recall +0.005 pp) |
| PBMC 3k elements `bp-F1` (22 chroms) | 0.61433 | 0.61432 | -0.001 pp (recall 0.47658) |
| chr19-22 naked DNA elements (`SRR5123141`) | 36 | 36 | exact parity (planted 286 of 300) |

## What's new in v0.14.2

- **Retires open constant #16 (`eb_pseudo = 10` -> Gamma-Poisson EB MLE, `differential.py`):** Replaces hardcoded `eb_pseudo = 10` in element Tn5 bias with INTAGLIO's Gamma-Poisson MLE (`_fit_gamma_poisson_eb_alpha`; `10.0` fallback on tiny counts, 0 new constants), cutting `chr19–22` `SRR5123141` naked elements 40 -> 36 (-10%) and lifting K562, HepG2, and PBMC 3k bp-F1.
- **Strictly bounded `<=1 MiB` tiled C++20 prefix sums (`intaglio_core.cpp`, `differential.py`):** Caps merged candidate spans at 1 Mb and tiles giant spans inside `intaglio_score_element_cands_chrom` (`<=12 MiB`/thread), slashing dense 32-Mb compact-genome Peak RSS 752.8 -> 431.4 MB (-321 MB) and forced 120-Mb single-span RAM delta +1,373.6 -> +1.4 MB (981x less RAM, 445x faster).
- **UTF-8 `.fai` reading, docs & tradeoffs:** Reads `.fai` as UTF-8 so non-ASCII contig names work (an on-disk malformed `.fai` still raises in `pyfaidx`, while `_FastFastaReader`'s second parser catches `(OSError, ValueError, UnicodeDecodeError)`), clarifies up to 799,999 strided rows/chrom, and retires #16 (16 -> 15). Tradeoffs: GM12878 bp-F1 -0.004 pp, container RSS +18–27 MB, PBMC 3k +0.13 s.

| Paired element, RAM & constant-retirement benchmark (8-thread, one run per version) | v0.14.1 | v0.14.2 | Delta vs v0.14.1 | Reference / Notes |
|---|---:|---:|---:|---|
| `chr19–22` `SRR5123141` naked elements (calls / wall s) | 40 / 5.124 | **36 / 4.868** | **-10.0%** (one run) | 50%/30% 3 / 1; planted 286 -> 286 of 300 (bg FPs 79 -> 76) |
| K562 elements (22 chroms: bp-F1 / >=70%-GC CpG / wall s) | 0.66073 / 9539 / 38.753 | **0.66095 / 9556 / 34.896** | **+0.02 pp / +17** (one run) | Beats v0.13.1 (0.66092); chr19 ZNF 434 == 434 |
| Blind HepG2 elements (22 chroms: bp-F1 / wall s / overlaps) | 0.80964 / 40.324 / 0 | **0.80970 / 38.744 / 0** | **+0.01 pp / 0 ov** (one run) | PBMC 3k bp-F1 0.61429 -> 0.61433; GM12878 0.84468 |
| Dense 32-Mb compact genome Peak RSS (MB / wall s) | 752.75 / 1.740 | **431.43 / 1.509** | **-321.3 MB** (one run) | Peaks every 4 kb; `n_sig` 0 == 0 |
| Forced 120-Mb single merged span C++ RAM delta (MB / wall s) | 1373.55 / 0.890 | **1.40 / 0.002** | **981x less / 445x** | 12-seed strong biased synthetic null: 0 == 0 |

## What's new in v0.14.1

- **1.33x–1.53x faster FASTA element calling (`differential.py`, `intaglio_core.cpp`):** Reuses Pass-1 floor-strided background slices, skips dinucleotide counts when `dinuc_weight=0`, precomputes a 128 KB `exp_sym[4^7]` LUT with `O(span_len)` prefix sums, and batches FASTA spans in <=16-Mb reads (`os.pread` / Windows `seek+read`, LF/CRLF/corrupt-`.fai` fallback).
- **Exact parity across all 243,930 called elements & all 5 null classes:** Matches v0.14.0 interval-for-interval across K562 (36,341), GM12878 (82,531), blind HepG2 (68,671), PBMC 3k (56,347), and `chr19–22` `SRR5123141` (40; 30%/50%-thinned 1/3; planted 123/63) with max `expected` diff <=3.34e-10 and no null class regression relative to v0.14.0.
- **Memory tradeoffs & audit polish:** Caching up to 799,999 floor-strided rows/chrom adds +107.8 MB 5-atlas RSS (1,629 -> 1,737 MB) and +28.4 MB on isolated 240-Mb chr1 (599 -> 628 MB; wall 2.03 -> 1.48 s). Warns on partial missing FASTA contigs, updates open audited constants to 16 (#14 `k` mult, #15 `7-mer`, #16 `eb_pseudo=10`), and fixes `score`/`z_glr` docs.

| Interleaved 3-rep paired element benchmark (8-thread) | v0.14.0 | v0.14.1 | Speedup / Parity | Reference / Notes |
|---|---:|---:|---:|---|
| K562 elements (22 chroms: wall s / bp-F1 / calls) | 48.018 / 0.66073 / 36341 | **33.740 / 0.66073 / 36341** | **1.42x faster / 0 diff** | 3 reps: 45.3–50.5 -> 32.8–35.4 s; max exp diff 6.8e-11 |
| GM12878 elements (22 chroms: wall s / bp-F1 / calls) | 45.779 / 0.84472 / 82531 | **31.390 / 0.84472 / 82531** | **1.46x faster / 0 diff** | 3 reps: 41.5–51.0 -> 30.0–32.5 s; max exp diff 2.5e-10 |
| Blind HepG2 elements (22 chroms: wall s / bp-F1 / calls) | 54.095 / 0.80964 / 68671 | **37.104 / 0.80964 / 68671** | **1.46x faster / 0 diff** | 3 reps: 51.7–57.6 -> 35.6–39.1 s; max exp diff 1.6e-10 |
| PBMC 3k elements (22 chroms: wall s / bp-F1 / calls) | 45.489 / 0.61429 / 56347 | **29.770 / 0.61429 / 56347** | **1.53x faster / 0 diff** | 3 reps: 42.0–49.8 -> 28.7–30.6 s; max exp diff 3.3e-10 |
| `chr19–22` `SRR5123141` naked elements (wall s / calls) | 6.420 / 40 | **4.834 / 40** | **1.33x faster / 0 diff** | 50%/30%-thinned 3 / 1; container RSS 1629 -> 1737 MB |

## What's new in v0.14.0

- **Pure multiplicative TF binding prior (`footprinting.py`):** Replaces `alpha * ((1 - alpha) + P(occ))` with exact multiplicative `alpha * P(occ)` (0 new constants, 0 extra wall/RAM), lifting AUROC and AUPRC on all three ENCODE lines while cutting 5x deep naked-DNA `p_bind >= 0.5` FPs 2.06x (185 -> 90; 4.28x < v0.12.0; `fp_significant` unchanged at 13,331).
- **ENCODE footprinting gains & call-count tradeoff:** Raises GM12878 AUPRC +0.30 pp (0.58287 -> 0.58588, AUROC 0.77697, precision 67.77% -> 68.88%), blind HepG2 AUPRC +0.15 pp (0.64198 -> 0.64345, AUROC 0.79171, precision 79.96% -> 80.72%), and K562 AUROC/AUPRC (0.75246 / 0.73843); tighter prior lowers `p_bind >= 0.5` calls (K562 436 -> 338 true calls, vs. 379 in v0.12.0).
- **Sequence-aware element background (`differential.py`, `intaglio_core.cpp`, `tn5_bias.py`):** With a FASTA, scales element background by background-only LOCO 7-mer Tn5 bias (`b_in / b_fl`, 10 kb flank; 16-Mb chunked streaming adds 0.0 MB on 240-Mb chr1) times linear (`p = 1`) `M_eff` at `k = clip(ceil(log4(L_chrom)), 8, 31)`, scored in C++20 on merged slices (+8.7 MB container RSS).
- **4.88x fewer naked-DNA elements at 100% K562 planted recovery:** Cuts `chr19–22` `SRR5123141` elements 4.88x (195 -> 40; 50%/30% 3 / 1; 3%–10% = 0), keeps 300/300 real K562 planted peaks (bg FPs 240 -> 80), lifts blind HepG2 bp-F1 (0.80930 -> 0.80964), and keeps 98.7% of v0.13.1's >=70%-GC CpG (3854/3903) and 98.6% chr19 ZNF (208/211) with 0 overlaps.
- **Open constants (13 -> 16), tradeoffs & invariances:** Tracks `k` mult (#14: 0.5x/1x/2x -> 8/40/81 `chr19–22` calls), `7-mer` (#15), & `eb_pseudo=10` (#16). FASTA scoring adds 22-chrom wall time (16.0–23.1 -> 41.2–48.8 s; 0 overhead with `fasta_path=None`), trims GM12878 (-0.26 pp) and PBMC 3k (-0.34 pp) bp-F1, warns on missing/mismatched FASTA, and matches Python to 4.4e-16 (`M_eff` 0.0).

| Paired footprinting & sequence-aware element benchmark (8-thread) | v0.13.1 | v0.14.0 | Delta vs v0.13.1 | Reference / Notes |
|---|---:|---:|---:|---|
| GM12878 TF footprinting (19 TFs: AUROC / AUPRC / prec) | 0.77587 / 0.58287 / 0.6777 | **0.77697 / 0.58588 / 0.6888** | **+0.11 / +0.30 / +1.11 pp** | True calls 7311 -> 6473; wall 169.9 -> 167.5 s |
| Blind HepG2 TF footprinting (24 TFs: AUROC / AUPRC / prec) | 0.79155 / 0.64198 / 0.7996 | **0.79171 / 0.64345 / 0.8072** | **+0.02 / +0.15 / +0.76 pp** | True calls 3207 -> 2718; wall 190.8 -> 183.3 s |
| K562 TF footprinting (19 TFs: AUROC / AUPRC / prec) | 0.75239 / 0.73803 / 0.8685 | **0.75246 / 0.73843 / 0.8601** | **+0.01 / +0.04 / -0.84 pp** | True calls 436 -> 338 (vs. 379 v0.12); wall 94.3 -> 94.1 s |
| Deep 5x naked DNA `SRR5123141` (`p_bind >= 0.5` / `fp_sig`) | 185 / 13331 | **90 / 13331** | **2.06x fewer / 0** | 4.28x < v0.12 (385); 1x naked 0 / 1; 8x PCR 0 / 0 |
| Deep uneven `hump_165` / `hump_210` (6 seeds `p_bind >= 0.5`) | 150 / 0 | **136 / 0** | **-9.3% / 0** | `fp_significant`: 200 -> 200 (`hump_165`), 0 -> 0 (`hump_210`) |
| `chr19–22` naked DNA `SRR5123141` elements (100% / 50% / 30%) | 195 / 30 / 7 | **40 / 3 / 1** | **4.88x / 10.0x / 7.0x** | 3%–10% = 0; `SRR5123141 + 300` planted: 300/300 (bg 240 -> 80) |
| Blind HepG2 elements (22 chroms: bp-F1 / bp-prec / overlaps) | 0.80930 / 0.80548 / 0 | **0.80964 / 0.81396 / 0** | **+0.03 / +0.85 pp / 0** | Wall 23.10 -> 48.80 s; container RSS 3424 -> 3433 MB |
| K562 elements (22 chroms: bp-F1 / bp-rec / overlaps) | 0.66092 / 0.55214 / 0 | **0.66073 / 0.55282 / 0** | **-0.02 / +0.07 pp / 0** | 98.7% of v0.13.1 >=70%-GC CpG; 98.6% chr19 ZNF |
| GM12878 elements (22 chroms: bp-F1 / bp-prec / overlaps) | 0.84728 / 0.85323 / 0 | **0.84472 / 0.85518 / 0** | **-0.26 / +0.20 pp / 0** | Wall 20.98 -> 41.79 s; PBMC 3k bp-F1 0.61768 -> 0.61429 |

## What's new in v0.13.1

- **Semicircle chord bound on `R_nfr` (`footprinting.py`):** Bounds `R_nfr` by the semicircle chord diameter `2*sqrt(mu_short*(nfr_max - mu_short))` (with physical steric-kernel floor `max_mot_hw + ceil(3.5 * 4.5) + 1`), reducing long-fragment uneven open-chromatin false footprints with no dataset-specific rule or tuning knob.
- **Long-fragment null & planted gains (12 seeds each):** Cuts `single_hump_165` uneven null calls 17.9x (287 -> 16, 8.26% -> 0.47%), `single_hump_210` to 1 (197 -> 1 on these 12 seeds; 4x to 96x across other seeds), and `single_hump_130` 25% (449 -> 338); on deep planted `single_hump_165` TFs, raises precision +17.10 pp (64.49% -> 81.59%, 592 -> 594 TPs, 326 -> 134 FPs).
- **Unchanged uneven nulls, ENCODE & naked-DNA parity:** Ordinary ATAC (66/3,424, 1.93%) and two-peak (204/3,485, 5.85%) uneven nulls stay unchanged; real ENCODE K562 (19 TFs, 0.75239 AUROC), GM12878 (19 TFs, 0.77587), blind HepG2 (24 TFs, 0.79155), 879-JASPAR naked DNA (0 `p_bind >= 0.5`, 1 `fp_significant`), and 8x PCR-dup naked DNA (0 / 0) match to 0.00000.
- **Open constants (12 -> 13) & tradeoffs:** The chord factor `2` is tracked as open #13 (0.5x/2x shifts null calls; 2x matches v0.13.0). Lower-depth planted recall shifts 372 -> 327/398 at 210 bp (null 248 -> 0) and 348 -> 249/400 at 150 bp (null 241 -> 0); HepG2 wall 189.3 -> 199.7 s, K562 RSS 2,899 -> 2,957 MB.
- **Constant-length edge behavior & polish:** Constant-length 60–120 bp libraries hit the steric floor (trading lower recall, e.g. 295 -> 199 / 299 at 100 bp, for fewer null FPs and losing cross-motif panel invariance when `r_chord -> 0`). Adds exact `win_len` kernel slicing, `DeprecationWarning` on non-default `decay_bp`, posterior pinning tests, 19/19/24 TF labels, and docstring fixes.

| Paired footprinting & long-fragment null benchmark (8-thread) | v0.13.0 | v0.13.1 | Delta vs v0.13.0 | Reference / Notes |
|---|---:|---:|---:|---|
| Long-fragment `single_hump_165` uneven null (12 seeds: FPs / fp_sig) | 287 / 408 | **16 / 36** | **17.9x / 11.3x fewer** | 0.47% FPR (vs. 8.26% in v0.13.0); chord multiplier open #13 |
| Long-fragment `single_hump_210` uneven null (12 seeds: FPs / fp_sig) | 197 / 284 | **1 / 8** | **197x / 35.5x fewer** | 0.03% FPR on these 12 seeds (4x–96x across other seeds) |
| Long-fragment `single_hump_130` uneven null (12 seeds: FPs / fp_sig) | 449 / 595 | **338 / 523** | **-24.7% / -12.1%** | 9.71% FPR (vs. 12.79% in v0.13.0); ordinary 66, two-peak 204 |
| Planted `single_hump_165` TFs (12 seeds: TPs / FPs / precision) | 592 / 326 / 0.6449 | **594 / 134 / 0.8159** | **+2 TPs / -192 FPs / +17.10 pp** | Deep 600 bound sites; lower-depth 210-bp TP 372 -> 327, FP 248 -> 0 |
| K562 TF footprinting (19 TFs: AUROC / AUPRC / true calls) | 0.75239 / 0.73803 / 436 | **0.75239 / 0.73803 / 436** | **0.00000 / 0.00000 / 0** | Exact parity; wall 96.09 -> 94.48 s, RSS 2899 -> 2957 MB |
| GM12878 TF footprinting (19 TFs: AUROC / AUPRC / true calls) | 0.77587 / 0.58287 / 7311 | **0.77587 / 0.58287 / 7311** | **0.00000 / 0.00000 / 0** | Exact parity; wall 174.29 -> 168.29 s, RSS 3053 -> 3034 MB |
| Blind HepG2 TF footprinting (24 TFs: AUROC / AUPRC / true calls) | 0.79155 / 0.64198 / 3207 | **0.79155 / 0.64198 / 3207** | **0.00000 / 0.00000 / 0** | Exact parity; wall 189.31 -> 199.75 s, RSS 3138.6 -> 3136.8 MB |
| Naked DNA `SRR5123141` (1x 879-JASPAR / 8x PCR-dup `p_bind >= 0.5`) | 0 / 0 | **0 / 0** | **0 / 0** | `fp_significant`: 1 -> 1 (1x), 0 -> 0 (8x); Motif-RC 0 flips |

## What's new in v0.13.0

- **Rebuilt peak-free `compute_gene_activity()` (0 entries below 1e-6, no new empirically tuned cliffs):** Drops exponential decay inside gene bodies that suppressed long genes and created 4.0%–6.1% entries below 1e-6, weighting uniform gene-body plus promoter tiles by cohort tile specificity log2(1 + sqrt(n_cells / df_j)) (0.5x/2x exponent sweep moves PBMC 3k cell Pearson by +/-0.002).
- **Multiome accuracy & API behavior:** Beats v0.12.0 on 28/28 metrics across four human 10x Multiome datasets (PBMC 3k raw FOSCTTM 0.2452 -> 0.1347, Top-1% 4.93% -> 16.07%) and beats naive gene_body + 2 kb on 21/28 (4/4 FOSCTTM, 4/4 Top-1%, 4/4 cell Pearson, 7/7 raw 256-bp). `decay_bp` is ignored, promoter-only tiles carry the same cohort weight, and `CompactChromatinStore` matches 0.0.
- **Gene-activity edge cases:** On the minus-strand-corrected naive gene_body + 2 kb baseline, naive edges out v0.13.0 on 7/28 secondary metrics by 0.0006–0.0157 (PBMC 3k peaks AUROC/top-20; BMMC cluster Spearman/AUROC; PBMC 10k pb-Spearman/cluster Spearman/AUROC).
- **Compact `save()` / `load()` (1.8x–3.6x smaller, 2.1x–3.6x faster):** Default per-row `int16` storage cuts PBMC 10k raw `.npz` size from 1,308.76 MB to 723.39 MB (51.78 -> 25.21 s) with 0.0 round-trip (1.0000 Jaccard) for v0.13.0 models; `opk_precision="int8"` reaches 362.54 MB (15.07 s, 0.9995 Jaccard). Use `opk_precision="float32"` for v0.12.0 readers.
- **Five constant retirements (18 -> 12 open audited constants):** Replaces `open_slope=2.0` with pi/sqrt(3), `pi_offset=0.5` with (1 - alpha) + P(occ), `R_nfr` with mu_short + sd_short (from the ingest-time fragment histogram), `is_closed_leaf` with med + sqrt(med), and `boundary_pad=1` with midpoint-clamped positive-excess shoulders (elements + naked Peak RSS drops 3,368 -> 3,341 MB).
- **Footprinting & element gains:** Lifts blind HepG2 (+0.27 pp AUROC, +20.7% true calls), K562, and GM12878, raises 4/4 real element bp-F1 (+0.32 to +1.99 pp, exact 0 overlapping intervals), and cuts 879-JASPAR naked DNA `fp_significant` 4 -> 1 (0 `p_bind >= 0.5`).
- **Measured minor tradeoffs:** 0.5x/2x scaling of the 1-sigma `R_nfr`/closed multipliers shifts K562 chr22 calls by 0%–11.5% (0 to 3 calls on a 26-call baseline; 0% for `R_nfr` at 0.5x); higher recall brings small precision dips (-0.08 to -0.79 pp) and modest single-run timing/RSS differences (+0.3–4.0 s on PBMC 10k GA / HepG2 / naked879 / K562 elements; +1–51 MB Peak RSS).
- **Hardened Tn5 bias & BLAS thread hygiene:** Runs 4M-row streaming 96-bit dedup before subsampling and `block_bp` (falling back safely on unsorted/name-sorted shards; <= 235 MB NumPy peak on 40M unique rows, <= 126 MB at 8x dup), applies the 200-fragment cut-shift guard to deduplicated counts, and clears `threadpoolctl` 3.8 controlling-thread ownership across overlapping and sequential callers.

| Paired Multiome, save(), footprinting & element benchmark (8-thread) | v0.12.0 | v0.13.0 | Delta vs v0.12.0 | Reference / Notes |
|---|---:|---:|---:|---|
| PBMC 3k raw 256-bp gene activity (FOSCTTM / Top-1% / Pearson) | 0.2452 / 0.0493 / 0.0654 | **0.1347 / 0.1607 / 0.1409** | **-0.1105 / +0.1114 / +0.0755** | Beats naive body+2kb (0.1447 / 0.1300 / 0.1316); 0% below 1e-6 |
| PBMC 3k peaks gene activity (FOSCTTM / Pearson / pb-Spearman) | 0.2638 / 0.0500 / 0.3430 | **0.1961 / 0.0978 / 0.4529** | **-0.0677 / +0.0478 / +0.1099** | Beats naive body+2kb (0.2005 / 0.0927 / 0.4490); perm diff 0.0 |
| BMMC s1d1 gene activity (FOSCTTM / Pearson / pb-Spearman) | 0.2113 / 0.0384 / 0.3035 | **0.1465 / 0.0710 / 0.4176** | **-0.0648 / +0.0326 / +0.1141** | Beats naive body+2kb (0.1503 / 0.0672 / 0.4128); top-20 19.38% |
| PBMC 10k gene activity (FOSCTTM / Pearson / top-20 overlap) | 0.2008 / 0.0874 / 0.1000 | **0.1414 / 0.1299 / 0.2250** | **-0.0594 / +0.0425 / +0.1250** | Beats naive body+2kb (0.1474 / 0.1284 / 0.1938); AUROC 0.9029 |
| PBMC 10k raw BGZF `save()` default `int16` (size MB / wall s) | 1308.76 / 51.784 | **723.39 / 25.206** | **1.81x smaller / 2.05x faster** | Round-trip 0.0 (1.0 Jaccard); `int8` 362.54 MB (15.070 s, 0.9995) |
| Buenrostro `save()` default `int16` (size MB / wall s) | 82.05 / 3.699 | **45.61 / 1.638** | **1.80x smaller / 2.26x faster** | Round-trip 0.0 (1.0 Jaccard); `int8` 23.24 MB (1.038 s); pur 0.77506 |
| Blind HepG2 TF footprinting (24 TFs; AUROC / decile / true calls) | 0.78883 / 0.77611 / 2658 | **0.79155 / 0.77948 / 3207** | **+0.27 pp / +0.34 pp / +20.7%** | Precision 79.01% -> 79.96%; exact v0.12.0 Tn5 parity |
| K562 / GM12878 TF footprinting AUROC (19 / 19 TFs, in-IDR) | 0.75056 / 0.77334 | **0.75239 / 0.77587** | **+0.18 pp / +0.25 pp** | True calls +15.0% / +20.0%; K562 faster (106.2 -> 95.6 s) |
| Element calling bp-F1 (GM12878 / HepG2 / K562 / PBMC 3k) | 0.82735 / 0.79385 / 0.64853 / 0.61445 | **0.84728 / 0.80930 / 0.66092 / 0.61768** | **+1.99 / +1.55 / +1.24 / +0.32 pp** | Exact 0 overlapping intervals; container Peak RSS 3368 -> 3341 MB |
| Naked DNA `SRR5123141` (`1x` 879-JASPAR `p_bind>=0.5` / `fp_sig`) | 0 / 4 | **0 / 1** | **-75% false `fp_sig`** | `8x` PCR-dup 23-TF: 0 / 0; naked elements 195 -> 195 |

## What's new in v0.12.0

- **Turbo C++20/OpenMP embedding engine (1.86x lower total wall time across 13 open atlases, exact 1.000000 15-NN Jaccard):** Speeds up every dataset (1.02x to 2.12x each; summed ingest rises 26.34 -> 28.69 s inside those totals) while cutting Peak RSS 35%–47% on the five largest atlases and 1%–33% on the rest (0 new statistical constants; 18 open audited constants unchanged).
- **Large-atlas speed & memory breakthroughs:** Cusanovich 45k drops 380.7 -> 179.2 s (2.12x faster) and 28.89 -> 16.75 GB Peak RSS (-12.14 GB, -42.0%); BMMC 69k drops 124.7 -> 78.6 s (1.59x) and 15.59 -> 8.31 GB (-7.28 GB, -46.7%).
- **Mid-size atlas gains:** Drosophila 23k drops 44.6 -> 31.1 s and 8.17 -> 4.82 GB (-41.1%); PBMC 10k peaks drops 34.4 -> 19.1 s and 6.37 -> 3.83 GB (-39.9%); Zebrafish 23k drops 27.4 -> 16.4 s and 3.51 -> 2.29 GB (-34.8%).
- **Bounded 8 MiB streaming BGZF ingest:** `from_fragments_fast()` streams compressed BGZF blocks through a sliding 8 MiB pread window (handling RFC 1952 extra fields > 1,024 bytes; decoded fragments stay in RAM during binning), cutting PBMC 10k raw BGZF Peak RSS 12.26 -> 11.12 GB (-1.14 GB) and total wall time 209.0 -> 157.2 s with 0.0 `Z` drift.
- **96-bit `(start, end, cell_id)` PCR dedup in footprinting & Tn5 bias:** Deduplicates fragment stacks across all platforms (C++20 + NumPy fallback), cutting 8x PCR-dup real naked DNA (`SRR5123141`, 23 TFs) from 1,557 / 19,491 to 0 / 0 calls and 1x 879-JASPAR naked `fp_sig` from 19 to 4 (0.00000 AUROC/call change on K562, GM12878, HepG2).
- **Zero-overhead thread-safe BLAS guard:** Caps BLAS to 1 thread via `threadpoolctl` inside threaded `differential_accessibility()` mirrors (with automatic `_BLAS_LOCK` fallback when `threadpoolctl` is absent), preserving full parallel paired-donor speed (55k raw: 1.57 vs. 1.59 s; 12k binary: 1.89 vs. 1.92 s; 0.0 1T vs. 8T score diff on Buenrostro, <= 2.1e-14 on synthetic GC contrasts).
- **PCR duplicate calibration scope & minor tradeoffs:** `fit_tn5_bias_model()` and `footprint_tfs()` deduplicate fragments on the fly, while `X_leaf` tile openness priors reflect ingest-time counts (heavy unmarked PCR duplicates err conservatively with 0 FPs; deduplicate upstream before `ingest_fragments()` for full recall).
- **Honest minor tradeoffs:** K562/HepG2/naked879 footprinting run faster, while GM12878 wall time ticks +0.34 s (+1.1%) and K562/HepG2 Peak RSS ticks +13/+27 MB (+0.5%/+0.8%).

| Paired embedding, BGZF & footprinting benchmark (same-container 8-thread) | v0.11.0 | v0.12.0 | Delta vs v0.11.0 | Quality / Parity |
|---|---:|---:|---:|---:|
| 13-atlas total embedding wall time (mean 15-NN purity) | 634.17 s (0.84184) | 341.11 s / 0.84184 | 1.86x faster | Min 15-NN Jaccard 1.000000 |
| Cusanovich 45k wall time / Peak RSS | 380.7 s / 28,894 MB | 179.2 s / 16,750 MB | 2.12x / -12.14 GB | `Z` max diff 0.0 |
| BMMC 69k wall time / Peak RSS (`batch_ilisi_norm`) | 124.7 s / 15,592 MB | 78.6 s / 8,311 MB | 1.59x / -7.28 GB | `Z` diff 0.0; iLISI 0.13692 |
| Drosophila 23k wall time / Peak RSS | 44.6 s / 8,174 MB | 31.1 s / 4,816 MB | 1.43x / -3.36 GB | `Z` max diff 0.0 |
| PBMC 10k raw BGZF (195M nnz) total time / Peak RSS | 209.0 s / 12,261 MB | 157.2 s / 11,124 MB | -51.8 s / -1.14 GB | `Z` diff 0.0; pur15 0.70052 |
| 8x PCR-dup real naked DNA (23 TFs) `p_bind>=0.5` / `fp_sig` | 1,557 / 19,491 | 0 / 0 | Eliminated 100% | Exact 0 false calls |
| 1x 879-JASPAR naked DNA `p_bind>=0.5` / `fp_sig` | 0 / 19 | 0 / 4 | -79% `fp_sig` | 0 `p_bind>=0.5` |
| Bulk TF footprinting (23 K562 / 22 GM12878 / 35 HepG2) AUROC | 0.7678 / 0.7853 / 0.7943 | 0.7678 / 0.7853 / 0.7943 | 0.0000 (exact) | HepG2 elem F1 0.62122 |

## What's new in v0.11.0

- **Forward contiguous super-block scan bound in cis-linking (0 new constants):** Evaluates the Grenander scan bound over contiguous forward super-blocks `[sr_i, er_j)` without borrowing from earlier blocks, greatly reducing single-block strong-p self-collapse (eliminating the M=20,000 collapse: 0.9804 stays 0.9804 as `p_0` drops 6.5e-8 -> 1.0e-8, vs. 0.9804 -> 0.0000 in v0.10.0).
- **Split-tail & interpolation caveats:** The forward super-block bound greatly reduces single-block strong-p self-collapse; edge cases where an adjacent tail split pulls down a link via within-block interpolation, or where an unchanged neighbor drops when a stronger link detaches ahead of it, can still occur (inherited from v0.10.0).
- **Higher cis-linking accuracy across all 3 multiome atlases:** Lifts BMMC eQTL AUPRC 0.4105 -> 0.4246 (+1.41 pp; PIP>=0.9 +1.47 pp), BMMC CRISPRi 0.3122 -> 0.3202 (+0.81 pp, +5.05 pp over ABC), PBMC 3k eQTL 0.3913 -> 0.3938, PBMC 10k eQTL 0.3997 -> 0.4024 and CRISPRi 0.2535 -> 0.2567, and planted `p_link>=0.5` recall (+31 on PBMC 3k, +21 on BMMC).
- **Embedding-free PBMC 3k milestone:** PBMC 3k `embedding=False` CRISPRi AUPRC rises 0.2319 -> 0.2336, edging past ABC (0.2335) alongside eQTL 0.3104 -> 0.3152 (+0.49 pp).
- **690x lower multi-scaffold linking memory (3,166 MB -> 4.6 MB at 10,000 scaffolds):** Replaces dense `(n_chroms, 13,818)` LOCO distance-prior histograms with 1D global totals plus per-chromosome sparse negative counts and contiguous positive spans, matching v0.10.0 on dense inputs while cutting peak RAM on 10,000-scaffold genomes from 3,165.8 MB to 4.6 MB.
- **Retired `w_abs` (19 -> 18 open audited constants):** Drops `w_abs = 1/(1+n_closed)` in favor of pure `z_open = min(z_rel, z_abs)`, keeping equal AUROC to 5 decimals and equal call counts across K562 (23-TF panel, 0.7678), GM12878 (22-TF panel, 0.7853; AUPRC 0.44851 -> 0.44852), blind HepG2 (35-TF panel, 0.7943), and 879-JASPAR naked DNA (0 calls).
- **Cross-ISA & order determinism:** Sorts `brentq` controls (`xtol=1e-15`), sums `_motif_kl_nats` via `math.fsum` (0.0 Motif-RC KL and row-shuffle diff), upgrades non-embedding `argsort` calls to `kind="stable"`, and adds a Darwin `.dylib` loader test.
- **Honest null & opened-gate tradeoffs:** All real multiome linking nulls (depth-shuffled, CN clone, 5x depth, rotated chromosomes) stay at exact 0 calls, and 24-seed end-to-end `chr1` opened-gate API runs (K=6, 20) match v0.10.0 (1 / 4 noise `p_link>=0.5` FPs).
- **Dense-signal kernel tradeoffs:** On the spike/mixed M=200k kernel fixture (K=30..1,800), mean noise FPs shift from 0.00–0.05 to 0.05–0.25 (max 1, <= 0.26% FDR) while TP recovery rises 2x–4.4x.
- **Broad weak-signal kernel calibration:** Under broad weak signals (M=200k, 20 seeds, p in 1e-8..1e-3, unit weights), mean false/true calls move 0.8/44.0 -> 3.6/62.1 (K=100, exp 3.6), 11.3/370.9 -> 33.6/424.6 (K=500, exp 37.4), and 86.8/1,666.6 -> 134.0/1,737.0 (K=1,800, exp 141.9), staying at or below calibrated `p_link` expectation.
- **Planted & `p_link>=0.5` precision tradeoffs:** PBMC 3k planted `fp_pl05` moves 0 -> 1 (at +31 TPs), and PBMC 3k/BMMC `p_link>=0.5` eQTL precision shifts -0.31 / -0.09 pp (`no_emb`: -2.90 / -1.18 pp at +21% evaluable eQTL calls / +24% all `p_link>=0.5` calls on PBMC 3k, +6.5% on BMMC).

| Paired linking, scaling & footprinting benchmark (same-container 8-thread) | v0.10.0 | v0.11.0 | Delta vs v0.10.0 | Notes |
|---|---:|---:|---:|---:|
| BMMC s1d1 eQTL `p_link` AUPRC (PIP>=0.5 / >=0.9) | 0.4105 / 0.4183 | 0.4246 / 0.4330 | +1.41 / +1.47 pp | 2.14x ABC (0.1985) |
| BMMC s1d1 CRISPRi `p_link` AUPRC / planted-400 `tp_pl05` | 0.3122 / 373 | 0.3202 / 394 | +0.81 pp / +21 | +5.05 pp > ABC (`fp_pl05`=0) |
| PBMC 3k eQTL / CRISPRi `p_link` AUPRC (`tp_pl05`) | 0.3913 / 0.2524 / 280 | 0.3938 / 0.2534 / 311 | +0.25 / +0.10 pp (+31) | `no_emb` CRISPRi 0.2336 > ABC |
| PBMC 10k eQTL / CRISPRi `p_link` AUPRC (PIP>=0.9) | 0.3997 / 0.2535 / 0.4256 | 0.4024 / 0.2567 / 0.4285 | +0.27 / +0.32 pp | +4.44 pp > ABC; 8% faster (single run) |
| Strong-`p` single-block split `p_link[0]` (M=20k, p0=1e-8) | 0.0000 | 0.9804 | Eliminated M=20k collapse | Exact C++/Python parity |
| 10,000-scaffold linking traced peak RAM | 3,165.8 MB | 4.6 MB | 690x lower | Sparse LOCO histograms |
| Bulk TF footprinting (23 K562 / 22 GM12878 / 35 HepG2) AUROC | 0.7678 / 0.7853 / 0.7943 | 0.7678 / 0.7853 / 0.7943 | 0.0000 (equal 5 dec.) | `w_abs` retired (19 -> 18) |
| Hostile nulls (naked 879 `pb>=0.5`, rot/shuf/CN linking, RC) | 0 / 0 / 0 | 0 / 0 / 0 | Exact 0 everywhere | `row_shuf` exact 0.0 |

## What's new in v0.10.0

- **Decoupled chromatin openness + 1D-DP NFR Boltzmann footprinting (+5.0 to +7.5 pp in-peak AUROC):** Replaces v0.9.0's fixed analytic `expit(z_nfr - z_alpha)` openness gate with closed-chromatin-calibrated `P(open)`, a C++20 NFR Boltzmann partition centered at its 1D-DP mean-field i.i.d.-base focal baseline, and a continuous Noisy-OR steric posterior (`p_bind <= alpha` when `q >= 1/e`).
- **Blind HepG2 headline (35 TFs, HepG2-filtered ENCODE3 ChIP, ENCSR042AWH):** Standalone `p_bind` lifts in-IDR macro AUROC from 0.7185 to 0.7936 (+7.51 pp, 35/35 TFs won) and AUPRC from 0.6246 to 0.6987 (+7.41 pp), beating live TOBIAS 0.17.5 (0.7461 AUROC, 28/35 TFs won) in 36.0 s vs. 3,853.8 s. Pure chromatin (`no_seq`) alone hits 0.7674 (+2.13 pp over TOBIAS).
- **K562 (22 TFs) & GM12878 (21 TFs) gains:** In-peak `p_bind` AUROC rises from 0.7084 to 0.7679 on K562 (+5.95 pp; TOBIAS 0.7151; `no_seq` 0.7320) and 0.7329 to 0.7824 on GM12878 (+4.95 pp; TOBIAS 0.7329; `no_seq` 0.7617), with within-PWM-decile AUROC rising +4.5 to +5.7 pp across all three cell lines.
- **Sparse 10x Multiome PBMC 3k/10k gains:** In-peak AUROC rises +5.4/+5.9 pp vs. GM12878 IDR ChIP (0.7386 -> 0.7921; 0.7489 -> 0.8080) and +3.5/+3.7 pp vs. non-K562 GM12878-only ChIP (0.6140 -> 0.6493; 0.6113 -> 0.6479).
- **Use `p_bind` alone (not legacy `acc+PWM+p_bind`):** Because `p_bind` now integrates accessibility and sequence directly, legacy equal-weight `acc+PWM+p_bind` drops -1.36 / -0.89 / -1.57 pp (HepG2 0.7421 -> 0.7286, K562 0.7350 -> 0.7261, GM12878 0.7362 -> 0.7205), while standalone `p_bind` beats the old composite by +5.15 / +3.28 / +4.61 pp.
- **Zero-call hostile nulls & invariance:** On all 879 JASPAR motifs over real hg38 naked DNA (1.80M sites), `p_bind >= 0.5` drops from 2 to 0 (`fp_significant` 20 -> 19). 10x-thinned naked DNA, 30x 4-mer GC waves, mixed-cell-size x depth-ramp, +/-50 bp jitter, 12x/60x domes, and `chr1` partial-null noise chroms all give 0 false calls; Motif-RC gives 0 call flips (max |Δ `p_bind`| <= 1e-15).
- **Honest precision & per-TF tradeoffs:** At `p_bind >= 0.5`, true ChIP calls rise +307 / +15 / +505 on HepG2 / K562 / GM12878 with precision shifting slightly (82.50% -> 82.19%, 60.73% -> 59.09%, 60.33% -> 60.02%). Losing TFs vs. v0.9.0: K562 `SP1` (-8.5 pp; `no_seq` 0.8296), `NFE2` (-6.1 pp); GM12878 `SP1` (-2.9 pp), `IRF4` (-1.1 pp), `BATF` (-0.7 pp); HepG2 35/35 won.
- **Runtime, RAM & store-backed parity:** Wall time shifts +9.6% / +15.4% / +10.3% (32.9 -> 36.0 s HepG2, 15.1 -> 17.5 s K562, 21.3 -> 23.5 s GM12878) and peak RAM rises +6.0% to +8.5%. The new masked subset background (`col_tot_sub`) streams through `iter_row_chunks()` so disk-backed `store_dir` datasets maintain exact parity with in-memory arrays.
- **Open constants (14 -> 19):** Five footprinting constants are tracked openly (`open_slope=2.0`, `pi_offset=0.5`, `kl_mult=2.0`, unit `occ_temp=1.0`, and closed-control transition weight `w_abs=1/(1+n_closed)`), bringing tracked open audited constants from 14 to 19.

| ENCODE & multiome TF footprinting benchmark (same-container 8-thread) | v0.9.0 | v0.10.0 | Delta vs v0.9.0 | Reference (paired) |
|---|---:|---:|---:|---:|
| Blind HepG2 in-IDR `p_bind` AUROC / AUPRC (35 TFs) | 0.7185 / 0.6246 | 0.7936 / 0.6987 | +7.51 / +7.41 pp (35/35) | 0.7461 TOBIAS (`no_seq` 0.7674) |
| Blind HepG2 all-sites `p_bind` AUROC / within-PWM-decile AUROC | 0.7410 / 0.7218 | 0.8842 / 0.7784 | +14.32 / +5.66 pp | 0.7426 TOBIAS within-decile |
| K562 in-IDR `p_bind` AUROC / AUPRC (22 TFs) | 0.7084 / 0.5036 | 0.7679 / 0.5854 | +5.95 / +8.18 pp (20/22) | 0.7151 TOBIAS (`no_seq` 0.7320) |
| K562 top-10% in-IDR prec / within-PWM-decile AUROC | 56.5% / 0.6975 | 66.2% / 0.7429 | +9.6 / +4.54 pp | 56.0% / 0.7111 TOBIAS |
| GM12878 in-IDR `p_bind` AUROC / AUPRC (21 TFs) | 0.7329 / 0.4398 | 0.7824 / 0.4724 | +4.95 / +3.25 pp (18/21) | 0.7329 TOBIAS (`no_seq` 0.7617) |
| GM12878 top-10% in-IDR prec / within-PWM-decile AUROC | 49.6% / 0.7180 | 52.7% / 0.7627 | +3.1 / +4.47 pp | 46.4% / 0.7228 TOBIAS |
| PBMC 3k / 10k scATAC in-peak AUROC (GM12878 IDR ChIP) | 0.7386 / 0.7489 | 0.7921 / 0.8080 | +5.35 / +5.91 pp | +3.5 / +3.7 pp non-K562 ChIP |
| Naked DNA 879-JASPAR (1.80M sites) `p_bind>=0.5` / `fp_sig` | 2 / 20 | 0 / 19 | Exact 0 `p_bind>=0.5` | 0 across jitter, wave, domes |

## What's new in v0.9.0

- **Log-distance Fisher LOCO PAVA cis-linking (+7.5 to +13.4 pp eQTL and +4.1 to +7.8 pp CRISPRi AUPRC):** Replaces discrete 12 x 4 distance/openness bins, the `z > 1.0` candidate floor, and fixed 50/50 state/within weighting with continuous 1,000-bin-per-log-unit Fisher LOCO isotonic regression, data-driven James–Stein trans-SNR weights, and local per-segment scan-guarded Grenander local FDR (`p_link`).
- **Beats ABC on wet-lab CRISPRi across all 3 atlases (default embedding):** `p_link` AUPRC rises to 0.2524 on PBMC 3k (+1.9 pp over ABC 0.2335), 0.3122 on BMMC (+4.2 pp over 0.2698), and 0.2535 on PBMC 10k (+4.1 pp over 0.2123). Without an embedding, BMMC hits 0.3246 (+5.5 pp over ABC) and PBMC 3k hits 0.2319 (vs. ABC 0.2335); distance-only still leads overall AUPRC (0.391–0.441 CRISPRi; 0.597–0.645 eQTL).
- **Retires 7 linking constants (21 -> 14 open sensitive constants repo-wide) with zero null regressions:** Retires `_Z_CAND_CUT`, fixed 50/50 weights, `min_gene_count = 5` (replaced by `nnz > p_depth`, where `p_depth` is the depth-basis rank, 5 on typical multi-cell datasets), and all four prior-bin thresholds.
- **Null calibration (closed & opened gate):** Yields 0 false BH and 0 false `p_link >= 0.5` calls across all depth-shuffled, copy-number clone, 5x depth, binary 0/1, rotated-chromosome, and equal/near-equal-depth nulls, plus 0 false `p_link >= 0.5` and 1 false BH noise-chromosome call when 6 strong links are planted on `chr1` (60/60 TP across 10 seeds; 0 `p_link >= 0.5` and 2 BH in v0.8.0).
- **Honest recall & BH tradeoffs:** The new distance prior and state/within weights reduce PBMC 3k BH 5% calls (34 -> 8, 1/1 evaluable eQTL) while expanding `p_link >= 0.5` calls 2.42x (3,809 -> 9,210), and reduce `embedding=False` BH calls on PBMC 3k (20 -> 15) and BMMC (27 -> 11).
- **Precision tradeoffs at higher recall:** Expanding `p_link >= 0.5` calls lowers eQTL precision slightly on PBMC 3k (82.4% -> 77.9% at 2.42x total calls), BMMC (78.7% -> 74.2% at 1.67x total calls), and PBMC 10k (67.6% -> 67.3% at 1.51x total calls), while BMMC >=10 kb BH precision moves 2/2 -> 3/4 (75%).
- **Planted-400 false calls:** False BH calls edge from 4 -> 5 (PBMC 3k) and 11 -> 12 (BMMC), while false `p_link >= 0.5` calls drop to 0 on all four planted settings (PBMC 3k 1 -> 0; BMMC 0 -> 0).
- **Runtime & memory tradeoffs:** Retaining all `z > 0` candidates adds linking wall time (PBMC 3k 38.5 -> 51.7 s, BMMC 38.6 -> 55.8 s, PBMC 10k 182.0 -> 231.7 s; 2.31M raw bins 592 -> 718 s and 2.85 -> 4.13 GiB peak RAM, expanding raw-bin `p_link >= 0.5` calls 2.79x to 42,700).
- **Packaging & robustness polish:** `load_tss_table()` accepts `file://` URIs; `doublet_posterior` handles `NaN` and `+/-inf` scores cleanly without poisoning finite cells; C++20 incomplete gamma matches exact references to `< 1e-12` through `a = 2e7`; focal `4 Mb` tumor amplicons remain bounded and disclosed under Known issues.

| Human multiome cis-linking benchmark (same-container 8-thread) | v0.8.0 | v0.9.0 | Delta vs v0.8.0 | vs ABC |
|---|---:|---:|---:|---:|
| PBMC 3k eQTL `p_link` AUPRC (PIP >= 0.5 / >= 0.9) | 0.2576 / 0.2619 | 0.3913 / 0.3933 | +13.37 / +13.14 pp (1.52x) | 2.22x ABC (0.1762) |
| PBMC 3k CRISPRi `p_link` AUPRC / within-distance eQTL AUROC | 0.1739 / 0.5898 | 0.2524 / 0.6279 | +7.85 / +3.80 pp | +1.89 pp > ABC (0.2335) |
| BMMC s1d1 eQTL `p_link` AUPRC (PIP >= 0.5 / >= 0.9) | 0.3354 / 0.3453 | 0.4105 / 0.4183 | +7.52 / +7.30 pp (1.22x) | 2.07x ABC (0.1985) |
| BMMC s1d1 BH 5% links / CRISPRi `p_link` AUPRC | 252 / 0.2708 | 329 / 0.3122 | +31% / +4.13 pp | +4.24 pp > ABC (0.2698) |
| PBMC 10k eQTL `p_link` AUPRC (PIP >= 0.5 / >= 0.9) | 0.3013 / 0.3254 | 0.3997 / 0.4256 | +9.85 / +10.02 pp (1.33x) | 2.48x ABC (0.1610) |
| PBMC 10k BH 5% links / >=10 kb eQTL prec / CRISPRi AUPRC | 1428 / 76.7% / 0.1913 | 1793 / 77.8% / 0.2535 | +26% / +1.1 pp / +6.22 pp | +4.12 pp > ABC (0.2123) |
| PBMC 3k / BMMC `embedding=False` eQTL AUPRC | 0.2134 / 0.2925 | 0.3104 / 0.3808 | +9.69 / +8.82 pp | 1.76x / 1.92x ABC |
| Hostile linking nulls (depth, CN, 5x, bin01, rot, eq-depth) | 0 BH / 0 pl05 | 0 BH / 0 pl05 | Exact zero everywhere | — |

## What's new in v0.8.0

- **Deterministic, copy-number-safe cis-regulatory linking:** Combines manifold-state and within-state Poisson deviance (50/50) against all-trans and same-chromosome distal (>1 Mb) nulls in float64 C++20 tiles, with m_g-weighted pooling, plain prior odds, and Grenander local FDR. Versus v0.7.1 (`emb`): 2.19x–2.27x eQTL and 1.60x–2.53x CRISPRi AUPRC, 2.6x–4.8x faster (16 threads).
- **Default-to-default API change (`v0.7.1` defaulted to `embedding=None`; `v0.8.0` defaults to `self.embedding_model`, pass `embedding=False` to disable):** Default-to-default lifts eQTL AUPRC 1.40x (PBMC 3k: 0.1845 -> 0.2576) and 1.32x (BMMC: 0.2550 -> 0.3354), CRISPRi 1.26x / 1.05x, and BMMC BH links 4.06x (62 -> 252), while PBMC 3k BH links move 44 -> 34 (-23%).
- **Bounded RAM, zero-cliff doublets, paired-DA, and SRA ergonomics:** Cuts 2.31M-bin raw linking peak RAM to 2.84 GB (vs. 3.45 GB), replaces doublet shift 3.0 with Normal–Half-Normal EB, fixes Stage-2 paired-DA Jensen bias, adds multi-chrom safe `.gtf.gz` TSS loading and plain-gzip fallback, and fixes C++ `MAX_WIN = 256` Campbell variance.
- **Comparators and planted recall:** Distance-only leads overall AUPRC; INTAGLIO lifts within-distance eQTL AUROC (+6.3 to +7.9 pp) and recovers 325/400 (263 at `p_link>=0.5`) PBMC 3k and 401/402 (372 at `p_link>=0.5`) BMMC planted links (vs. 398/400, 402/402). `embedding=False` lifts AUPRC (0.1845->0.2134; 0.2550->0.2925) with fewer BH links (44->20; 62->27).

| Multiome Linking (paired same-container) | v0.7.1 (emb) | v0.8.0 (default) | Distance / ABC | Notes (all RAM in binary GiB) |
|---|---:|---:|---:|---|
| PBMC 3k eQTL p_link AUPRC (PIP>=0.5) | 0.1170 | **0.2576** | 0.6232 / 0.1762 | 2.20x vs emb (1.40x vs v0.7.1 default 0.1845); 41.3 vs 119.2 s (1.44 vs 2.79 GB) |
| PBMC 3k BH 5% links (n_sig) | 9 | **34** | — | 3.78x vs emb (0.77x vs default 44); 1/1 eQTL; 3,809 `p_link>=0.5` (82.4% prec) |
| PBMC 3k within-distance AUROC | 0.5166 | **0.5898** | — | +7.33 pp within-distance eQTL (+3.88 pp vs default 0.5511) |
| PBMC 3k CRISPRi p_link AUPRC | 0.0783 | **0.1739** | 0.3925 / 0.2335 | 2.22x vs emb (1.26x vs default 0.1386); `z` AUROC 0.531 -> 0.605 |
| BMMC s1d1 eQTL p_link AUPRC (PIP>=0.5) | 0.1479 | **0.3354** | 0.6447 / 0.1985 | 2.27x vs emb (1.32x vs default 0.2550); 35.5 vs 92.0 s (1.78 vs 2.71 GB) |
| BMMC s1d1 BH 5% links (n_sig) | 82 | **252** | base 5.3% | 3.07x vs emb (4.06x vs default 62); 8/9 (88.9%, vs 1/1) eQTL; 2/2 >=10 kb |
| BMMC s1d1 within-distance AUROC | 0.5209 | **0.5997** | — | +7.88 pp within-distance eQTL (+2.71 pp vs default 0.5726) |
| BMMC s1d1 CRISPRi p_link AUPRC | 0.1071 | **0.2708** | 0.4411 / 0.2698 | 2.53x vs emb (1.05x vs default 0.2581, beats ABC); `z` AUROC 0.547 -> 0.641 |
| PBMC 10k eQTL p_link AUPRC (PIP>=0.5) | 0.1379 | **0.3013** | 0.5971 / 0.1610 | 2.19x vs emb (PIP>=0.9: 0.3254); 177.5 vs 854.3 s (4.81x faster, 6.46 GB) |
| PBMC 10k BH 5% links (n_sig) | 325 | **1428** | base 3.9% | 4.39x links; eQTL prec 86.4% -> 78.9% (19/22 -> 60/76); >=10 kb 83.3% -> 76.7% |
| PBMC 10k within-distance AUROC | 0.5358 | **0.5987** | — | +6.28 pp within-distance eQTL ranking |
| PBMC 10k CRISPRi p_link AUPRC | 0.1194 | **0.1913** | 0.3908 / 0.2123 | 1.60x vs emb (`z` AUROC 0.561 -> 0.625) |
| PBMC 3k raw 2.31M-bin linking peak RAM (GB) | 3.45 | **2.84** | — | -631 MB lower RAM (507.1 vs 47.4 s: scores all 2.31M trans bins) |
| Linking null p_link >= 0.5 FPs (12 shuf + 10 CN clones) | 62 | **0** | — | 0 BH and 0 `p_link>=0.5` across 12 shuf, 10 CN clones, 5x, bin, rot |
| Paired-DA het-GC null (10 seeds, 100v10 / 10v100) | 11 / 372 | **0 / 0** | — | Mild-GC 99->5/160; 3.6k bin 19->0/20; real bin+tilt 523->0; doublet 36->0 |

## What's new in v0.7.1

- **Zero-math-change streaming `transform()` builder (-43.1% PBMC 10k and -32.4% PBMC 3k peak RAM):** Streams `_fit_compact_opk_transform()` in-place in 2,048-cell / 262k-feature blocks, cutting peak `VmHWM` on PBMC 10k raw (21.90 -> 12.45 GB, -9.45 GB), PBMC 3k raw (4.40 -> 2.98 GB, -1.43 GB), and Buenrostro (2.09 -> 1.46 GB, -624 MB) with bit-exact embeddings across all 14 datasets.
- **Stronger regression tests and disclosures:** Adds a dedicated 51st test covering 2,000-singleton disjoint blocks, 5-permutation exact-tie invariance, and zero-drift streaming `transform()`, and clarifies weakly bridged unrelated-group purity and 1-count near-duplicate behavior below.

| Benchmark (paired same-container) | v0.7.0 | v0.7.1 | Notes |
|---|---:|---:|---|
| 13-dataset open mean purity (`BMMC+` primary) | 0.8429 | **0.8429** | Bit-exact (0.0 max abs diff across all 14 sets) |
| PBMC 10k raw peak RAM (`VmHWM`, GB) | 21.90 | **12.45** | -9.45 GB (-43.1%; 1.48 GB below v0.6.1) |
| PBMC 3k raw peak RAM (`VmHWM`, GB) | 4.40 | **2.98** | -1.43 GB (-32.4%; matches v0.6.1) |
| Buenrostro peak RAM (`VmHWM`, GB) | 2.09 | **1.46** | -0.62 GB (-29.9%; 0.34 GB below v0.6.1) |
| BMMC 69k (`batch_labels` primary) purity / RAM | 0.8337 / 17.41 GB | **0.8337 / 17.41 GB** | 174.3 vs. 189.8 s (iLISI 0.1140) |
| Mouse atlas 45k purity / RAM | 0.8365 / 32.37 GB | **0.8365 / 32.37 GB** | Bit-exact (388 vs. 358 s, ~6.7% avg slower) |
| BMMC unseen Site 4 `transform()` Q->R purity | 0.7885 | **0.7885** | Max abs diff 1.2e-10 |

## Known issues (0.14.3)

- **Native C++20 requirement and size ceiling:** `fit_embedding()` requires the bundled C++20 extension (prebuilt Linux/macOS wheels or C++20 compiler from source; no pure-Python fallback for `fit_embedding()` and no Windows wheel). Since v0.14.7, `fit_embedding()` uses `int64` CSR `indptr` (breaking the 2^31 - 1 nonzero ceiling while keeping `int32` column/row indices capping rows + columns at 2^31 - 1); `CompactChromatinStore` still materializes CSR in host RAM during `fit_embedding()`.
- **Weakly bridged unrelated groups:** On the simple 2-group test, 0, 1, and 2 stray reads give 1.0000 purity, but adding 500 unrelated contiguous-region cells bridged by >=2 stray reads into Chen 1k drops Chen 1k purity (0.985 -> 0.412 on 120 bins; ~0.692 on wider bins vs. ~0.909 in v0.6.1).
- **Near-duplicates and thinning asymmetry:** Exact copies are removed cleanly (0/56), while 1-count edited 10% near-duplicates leak about 80.2 false dimensions (vs. 0.6 in v0.6.1). On Buenrostro 3x / 10x thinning, pooled mixing (0.5021 / 0.5318) and linear AUROC (0.5028 / 0.5140) improve, while directed mixing is asymmetric (0.425/0.570 at 3x; 0.294/0.642 at 10x; block-norm 0.537 / 0.590).
- **Accuracy, memory, seed, and linking tradeoffs:** Mouse purity 0.8365 vs. 0.8519 (32.37 vs. 31.20 GB), Fly ARI 0.132 vs. 0.144, Arabidopsis 5-seed flip 0.0092 vs. 0.0023; default `link_genes()` recovers 349/400 BH and 311/400 `p_link>=0.5` PBMC 3k planted links and 402/402 BH and 394/402 `p_link>=0.5` on BMMC (v0.9.0 `embedding=False`: 397/400 BH and 370/400 `p_link>=0.5` on PBMC 3k; 378/402 on BMMC).
- **Synthetic batch and stress trades:** On v0.6.1 fixtures, ordinary batch mixing is 0.353 vs. 0.463 (opposite-GC rises 0.0004 -> 0.207) and pure-GC imbalanced types give rank 0 (vs. 0.993); unscaled NB2 repeats give 4/5 FPs, and 11/32 extreme 1 Mb contig rare cases keep 4 axes.
- **Uneven nulls & TF panels:** Uneven nulls reached 9.7% (130 bp) and 5.9% (two-peak) on the v0.13.1 set, vs 0.86% (130 bp), 1.67% (165 bp), 0.75% (210 bp, spread-dependent), and 0.46% (two-peak, unchanged 16->16) on this distinct 12-seed set; ENCODE scores 19/19/24 TFs.
- **Execution, replay, and constants:** `fit_embedding()` defaults to `device="auto"` (using NVIDIA GPUs automatically via the bundled zero-dependency `ctypes` driver backend when available, or falling back cleanly to multi-threaded CPU), `transform(X_ref)` differs from `emb.embedding` (median cosine ~0.75 on raw PBMC 3k; 0.0 query drift), and 20 open entries remain tracked openly.
- **Short tandem repeats & deep naked `fp_significant`:** `M_eff` suppresses peaks on >=100 bp `(GGAA)_n` repeats (0/16 vs 16/16 in v0.13.1; real K562 planted recovery is 300/300 at full proper-pair depth, 286/300 on half-depth forward-R1 chr19–22). Until v0.14.9, 5x deep naked DNA gave 13,331 `fp_significant` sites; since v0.15.0 sites are called only in open places.
- **Focal tumor amplicons:** On narrow focal 4 Mb tumor amplicons where one subclone spans >1 Mb without distal contrast, copy-number-correlated cis pairs can stay elevated because only trans and >1 Mb distal chromatin serve as null controls.

## What's new in v0.7.0

- **Rebuilt conditional spectral embedding core (+2.92 pp 13-set open mean purity, 1.13x–3.39x faster):** Replaces the legacy hollow-SpMM / repeat-cap stack with a single count-eligible conditional hollow Wishart core (`_aj2_core.py` + `intaglio_aj2.hpp`), lifting 13-dataset open mean purity from 0.8137 to 0.8429 while cutting 583 net lines in `src/` (11,464 -> 10,881).
- **Stronger unseen `transform()` (11 wins, 2 ties) and batch integration:** On the unit-sphere embedding (`D = 2*K*`), streaming `O(P x D)` `transform()` delivers 11 wins and 2 ties across 13 arms (Chen 1k 1x 0.7898 -> 0.8791, PBMC 3k peaks 1x 0.6054 -> 0.6878, Buenrostro 1x 0.6878 -> 0.7386, BMMC unseen Site 4 0.7501 -> 0.7885); raw batch-intercept lifts BMMC+ to 0.8337 (iLISI 0.1140).
- **Tighter stability and 30-seed / shallow-hg38 null control:** Cuts 5-seed flip 26.7x on Buenrostro (0.1054 -> 0.0039) and 6.5x on PBMC 3k peaks (0.0558 -> 0.0085), gives 0.000000 shuffle and `m=2` flip, and passes 0/30 real PBMC 3k shuffles, 0/100 SD=1.0 hot-col, 0/30 each on 2–5-hop (0/20 at 4k), 0/60 shallow uniform hg38, 0/12 >=95.7%-dense, and 0/56 exact copies.

| Benchmark | v0.6.1 | v0.7.0 | Notes |
|---|---:|---:|---|
| 13-dataset open mean purity (`BMMC+` primary) | 0.8137 | **0.8429** | +2.92 pp across 13 open datasets |
| Buenrostro hematopoiesis 15-NN purity | 0.7302 | **0.7740** | +4.39 pp (7.87 vs. 20.32 s, 2.58x) |
| Chen 250 / Chen 1,000 15-NN purity | 0.4846 / 0.8817 | **0.5562 / 0.9852** | +7.17 / +10.35 pp (3.1x–3.3x faster) |
| Arabidopsis root 15-NN purity | 0.7036 | **0.7795** | +7.59 pp (4.99 vs. 14.24 s, 2.85x) |
| Zebrafish embryo 15-NN purity | 0.8401 | **0.9044** | +6.44 pp (36.54 vs. 54.48 s, 1.49x) |
| BMMC 69k (`batch_labels` primary) purity | 0.8101 | **0.8337** | iLISI 0.0425 -> 0.1140 (229 vs. 278 s) |
| BMMC 69k plain (no batch) purity | 0.8023 | **0.8448** | +4.25 pp (iLISI 0.1183 -> 0.0769) |
| Mouse atlas 45k 15-NN purity | 0.8519 | **0.8365** | -1.53 pp trade (357 vs. 698 s, 1.95x) |
| PBMC 3k raw fragments 15-NN purity | 0.7173 | **0.7224** | +0.51 pp (20.34 vs. 42.57 s, 2.09x) |
| PBMC 10k raw fragments 15-NN purity | 0.6986 | **0.6985** | -0.01 pp (200 vs. 232 s, 1.16x) |
| Chen 1k `transform()` 1x Q->R purity | 0.7898 | **0.8791** | +8.93 pp (2.18 MB map) |
| PBMC 3k peaks `transform()` 1x Q->R purity | 0.6054 | **0.6878** | +8.24 pp (7.78 MB map) |
| BMMC unseen Site 4 `transform()` Q->R purity | 0.7501 | **0.7885** | +3.83 pp (37.28 MB map) |
| Buenrostro 3x / 10x thinning purity | 0.7251 / 0.6700 | **0.7608 / 0.7358** | raw AUROC 0.503 / 0.514 (see Known issues) |
| Real PBMC 3k fragment-shuffle null (30 draws) | 0 | **0** | 0/30 real shuf; 0/30 each on 2–5-hop nulls |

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

INTAGLIO installs on CPU with no GPU dependency. Prebuilt Linux and macOS wheels bundle the native C++20/OpenMP library required by `fit_embedding()`, and source installs compile it automatically when `g++`/`clang++` and `zlib` are available.

```bash
pip install intaglio-atac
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

# 2. Conditional spectral embedding with automatic rank, plus zero-drift projection
emb = model.fit_embedding()             # pass batch_labels=... for opt-in batch centering
Z = emb.embedding                       # (n_cells, 2*K*)
Z_new = emb.transform(X_unseen_leaves)  # zero-drift online projection
emb.save("pbmc_intaglio_model")

# 3. Gene activity, open places of the sample, and places that differ between two groups of cells
gene_act, gene_names = model.gene_activity(tss_df)          # pooled over each cell's neighbourhood, computed on request
ms4a1 = gene_act[:, gene_names.index("MS4A1")].toarray()    # one gene for every cell; gene_act.toarray() gives them all
raw_act, _ = intaglio.compute_gene_activity(ds, tss_df)     # raw sparse sums: use these to test for differences
elements_df = model.call_elements(alpha=0.05)
da = model.differential_accessibility(
    group_a=(cell_types == "pDC"),
    donor_labels=donors,   # optional: the differences then hold for donors like these, not only for this sample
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

### Chromatin embedding and 10× depth thinning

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

### Motifs and binding

![AUROC of motif deviations for 13 immune factors beside a chromVAR-style score, and of predicted binding against ChIP-seq for 19 factors](figures/fig2_motifs_and_binding.png)

| Task | INTAGLIO | Comparator |
|---|---|---|
| PBMC 10k, motif deviations, 13 immune TFs (mean AUROC) | **0.880–0.882**, ahead on 10 of 13, 1 tie | chromVAR-style on 10x peaks: 0.839 |
| ENCODE3 ChIP-seq binding, 19 TFs genome-wide (v0.3.0 AUROC) | `p_bind` + accessibility + PWM: 0.695 | Accessibility + PWM: 0.713; accessibility: 0.677; PWM: 0.584 |

On the v0.3.0 sparse scATAC chr19–22 all-site setup, accessibility + PWM beat adding legacy `p_bind` (no like-for-like PBMC re-evaluation exists for that composite; on the separate v0.10.0+ in-peak GM12878 IDR ChIP benchmark, standalone `p_bind` scores 0.7921–0.8080 on PBMC 3k/10k and beats TOBIAS on K562, GM12878, and blind HepG2).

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
- **Places that differ between two groups of cells:** no false call in 60 tests on counts that were drawn at random with the real depth of every cell, none in 45 tests on samples without structure (2,000 to 70,000 cells), and none in 88 tests on real cells with counts cut to 0 and 1 and a quarter of the fragments left in one group. The section on v0.16.0 shows more tests on real cells.
- **Enhancer–gene links:** 0/16 Multiome and 0/10 cell-permuted PBMC 3k pure nulls.
- **Footprints:** 0.0% false footprints on naked-DNA 30× Tn5-bias nulls.

### Scale

![INTAGLIO 1,000,000-cell scaling and architecture](figures/fig3_million_cell_scaling_architecture.png)

| Workload | Problem size | Wall time | Peak memory |
|---|---|---:|---:|
| `CompactChromatinStore` C++20 CSR+CSC build | 500,000 cells × 50,000 leaves (100M nnz) | 3.02 s | 5.00 B/nnz (500 MB CSR) |
| Chunked BLAS `compute_motif_deviations` | 500,000 cells × 800 motifs | 116.9 s | 9.89 GB RSS |
| Sparse `compute_gene_activity` | 100,000 cells × 20,000 genes | 0.53 s | 7.35M sparse nnz |
| Pooled `gene_activity` (v0.14.5) | 69,249 cells × 11,321 genes | 10.1 s to set up, then 0.04 s per gene or 13.5 s for all | Dense output 3.1 GB (11.9 GB peak); 1,038,735 cells × 1,000 genes: 59.2 s setup, 0.18 s per gene, 13.1 GB peak |
| Shared-track `footprint_tfs` (PBMC 10k chr22) | 200 JASPAR motifs (733,166 sites) | 5.96 s | 1 bias track per chromosome |
| 1M-cell streaming embedding (v0.2.0, synthetic, H100) | 1,000,000 cells × 200,000 tiles (566M nnz) | 199.1 s | 2.40 GB VRAM / 27.6 GB RSS |
| Zero-drift `transform()` (v0.2.0–v0.6.0) | 1,000,000-cell frozen model | 31.8 µs/cell | 0.0 query-batch drift (v0.6.0 LOO differs on train rows) |

## How it works

1. **Tn5 and GC physics:** detects the cut-site convention, fits a leave-one-chromosome-out 9-bp k-mer and dinucleotide Tn5 bias model with Empirical-Bayes shrinkage, and fits per-cell fragment-GC tilts.
2. **Conditional spectral embedding:** deduplicates exact copies via Rasch collision probability, removes censoring and GC nuisance structure, selects rank against a genomic-horizon signed hollow Wishart edge, and projects queries via streaming `O(P x D)` `transform()`.
3. **Places that differ between two groups of cells:** each place is looked at in two ways, and both are weighed by likelihood.
   - The fragments of both groups are compared, at the same depth and without what follows GC content smoothly.
   - Cells of the same group and donor differ, too. The main axes of these differences show which places change together. Where the two groups lie on these axes tells how each place should differ.
   - Some places stay the same, some follow the axes, and some change in their own way. How many there are of each kind, and how strongly they change, is learned from all places.
   - Chance is what varies between donors, or between cells if there is one donor. It is at least what a random draw of the cells gives. Where counts are cut to 0 and 1, it also includes how the cut can shift groups of unequal depth.
4. **Open places of one sample:** a window around every 64 bp is compared with closed DNA, which is learned from the quarter of all windows farthest from any place that stands out.
   - Four things are learned there: how many fragments to expect from the surroundings, where the enzyme likes to cut, how widely counts scatter, and how long fragments are.
   - A place reaches as far as cuts lie at least twice as densely as around it. The false discovery rate counts every window of the genome.
   - Tile matrices hold no fragments; there a multi-scale scan over a trimmed background is used.
5. **Gene activity:** raw sums over promoter and gene body or, after `fit_embedding()`, scores pooled four steps along the 15-nearest-neighbour graph, with each gene's pattern scaled by the share of its variance that is not counting noise. A gene without biological variation comes out flat, and so does every gene when the embedding finds no structure.
6. **Footprints and regulatory links:** Tn5-deconvolved footprints in open places, two-condition differential footprinting, peak-free motif deviations, and cis-links exported as TF × gene priors for [`nomos-grn`](https://pypi.org/project/nomos-grn/).

## Limitations

- Repeats of which the reference genome holds too few copies can be called open. In human DNA without chromatin, 42 of the 64 false places lie in ENCODE's blacklist; remove these regions where they matter.
- Legacy v0.4.0 standalone `p_bind` was weak on the sparse scATAC chr19–22 all-site setup (0.5383; accessibility + PWM 0.6473 vs. adding `p_bind` 0.6354; on the separate v0.10.0+ in-peak GM12878 IDR ChIP setup, standalone `p_bind` scores 0.7921 on PBMC 3k and 0.8080 on PBMC 10k).
- After `fit_embedding()`, `gene_activity()` returns scores in which neighbouring cells share counts. Use them to view markers and to name cells, not to test for differences or to correlate genes; `compute_gene_activity(ds, tss_df)` returns the raw sums for that. In a cell type sequenced ten times shallower than the rest, strong contrasts come out 7% to 15% smaller.
- `differential_accessibility()` calls differences between laboratories, too, if all donors of one laboratory are in the same group. With only about 25 cells of a mixed tissue in each group, more directions are wrong than it promises. From counts of 0 and 1 it finds little if most places are open in most cells. A comparison among a million cells takes 7 minutes.
- `batch_labels` removes additive batch offsets only; don't enable it across compositionally distinct conditions such as tumor vs normal.
- `transform(X_new)` on tile matrices expects columns in the exact leaf order of `dataset.X_leaf`.
- The v0.4.0 1M-cell timing used the legacy streaming core; since v0.14.7 `fit_embedding()` uses `int64` CSR `indptr` (removing the 2^31 - 1 nonzero cap; rows + columns remain capped at 2^31 - 1) while still materializing `CompactChromatinStore` to CSR in host RAM.

<details><summary>Full limitations</summary>

- **Open places of one sample:** `call_elements()` compares each place with the 10 kb around it, so it finds places up to a few kilobases wide. For broad domains that differ between two groups of cells, pass wide windows as `elements` to `differential_accessibility()`.
- **Tile-matrix and AnnData column order:** `from_tile_matrix()` and `from_anndata()` drop low-count tiles (`min_leaf_count`) and sort columns into genomic `(chrom, start)` order; pass `X_new` in the exact leaf order of `dataset.X_leaf`.
- **Standalone `p_bind` on sparse scATAC:** On 12× enhancer domes, steric filtering reaches AUROC >= 0.95 with 0.0% naked-DNA FPs. On the legacy v0.4.0 sparse PBMC 10k chr19–22 all-site setup, `p_bind` scored 0.5383 (`acc+PWM+p_bind` 0.6354 vs. `acc+PWM` 0.6473); on the different v0.10.0+ in-peak GM12878 IDR ChIP setup, standalone `p_bind` scores 0.8080 (true per-base steric cuts still benefit from deeper pseudobulk).
- **Motif comparator and GC skew:** the comparator is a Python chromVAR-style implementation, not the R package. Under extreme 16× GC skew, residual motif-group shifts fall from >1.1 (v0.1.0) to ~0.3 z; on a two-group ×3 promoter-class contrast, z std is 1.43 (3.3–4.5 in v0.1.0).
- **Enhancer–gene links on multi-lineage atlases:** Since v0.8.0, `Intaglio.link_genes()` defaults to `embedding=self.embedding_model` when fitted, combining cell-state manifold correlation and within-state conditional Poisson deviance with data-driven cis-over-trans SNR weights; pass `embedding=False` for raw unconditioned linking (v0.11.0 PBMC 3k planted within-state recall with embedding: 349/400 BH and 311/400 `p_link>=0.5`; v0.9.0 `embedding=False`: 397/400 BH and 370/400 `p_link>=0.5`).
- **1M-cell benchmark:** 199.1 s and 2.40 GB VRAM were measured on a synthetic replicated 8-type matrix (566.25M nonzeros, `compute_knn=False`); since v0.14.7 `fit_embedding()` supports >2^31 nonzeros via `int64` CSR `indptr` (rows + columns capped at 2^31 - 1) while still loading `CompactChromatinStore` into host CSR RAM.

</details>

<details><summary>Fixed internal constants</summary>

INTAGLIO has no dataset-specific tuning knobs (no `n_features`, `n_comps`, drop-dim-1, MACS bandwidth or q-value, `n_bg`, or ±250 kb cis cutoff). The remaining fixed constants:

| Constant | Value | Role |
|---|---|---|
| Tn5 steric kernel and shift guard | 4.5 bp; chi-square(27) 5σ KL guard | Half-width of the 9-bp Tn5 homodimer; unbiased cuts keep `(0, 0)` |
| Tn5 Gamma–Poisson EB bounds | `alpha in [0.25, 1000]` | Marginal-likelihood bounds for k-mer and dinucleotide shrinkage |
| Exact-copy Rasch gate & censoring survival | `log P(X_i | nnz_i) < -2 ln(N)` lazy Rasch gate; per-margin vacancy `(h+d)/(p+1)`, DOF `n_zeros > n+p`, top-128 Poisson extreme check `E_above < ln(np)` | Eliminates exact copies and count censoring without collapsing homogeneous types or saturated Poisson |
| Spectral GC projection & depth prior | Empirical GC bins (`round(g * mean_w)`) with depth-slope interaction; within-batch log-depth prior amplitude `1.0 * (E/(E+noise))/t` | Removes non-parametric GC bias and guides depth-confounded power without fitting depth as a signal |
| Motif-deviation quadrature | 8 log-accessibility strata × 16 GC bins, degree 3 | Per-cell conditioning (`lam_eb = 0.25`, logits ±12, step ±1.5, decoy target ≥ 16, chunk 16,384 cells) |
| Genomic-horizon Block-QVE & Lanczos | Deterministic 2-grid Residual-Congruence Block-QVE (`H_bp = max(32768, 32*w)`, two half-shifted Bayes-odds grids `0.0 / 0.5`, Jacobi `<= 32` + LAPACK above); dense `eigvalsh` for `n <= 256`, `min_steps = 24` + 2-step convergence | Uncapped rank (`max_rank = None`), polar `D = 2*K*` unit-sphere readout (`2.0 * sqrt(k_eff)`); `n_signed_draws` and `tw_pad` retired in v0.14.9 |
| Differences between two groups of cells | 8 knots for the curve over GC content; log ratios up to 8; scales of differences up to 2, each twice the one before; as many groups of places for the laws of scatter as the cube root of their number; chance on the axes at least once what a random draw of the cells gives; for counts of 0 and 1, a variance of up to about 1 for the rates of like cells | Other values, as half and twice, move the number of places found by at most 3.8% in all but one of 12 comparisons. The other one has the least evidence, ten cells per donor of two similar cell types; there it moves by −78% to +102%. Five numbers are tracked openly |
| One-sample element calling | Fragments: windows every 64 bp, two nucleosome-free lengths wide; surroundings of 10 kb, 100 kb and the genome; closed DNA from the farthest quarter of all windows; 7-mers; 8 length classes per doubling; density smoothed over blocks of 64 bp to 8 kb; edges at twice the density of the surroundings. Tile matrices: `mu + 4*sqrt(mu)` trim, `C_pois = 1000` | Five of them matter, tracked openly. Change of the mean F1 of 12 tests in points: surroundings of 5 kb −5.6, of 20 kb −0.3; least expected number at half the genome's mean −1.2, at twice −2.5; edges at 1.5 times the density +0.1, at 2.5 times −2.5, at 3 times −5.8; density not averaged over a nucleosome-free length −1.1. Words half or twice as long for counting repeats give 21 or 117 instead of 64 false places in human DNA without chromatin |
| Differential footprinting variance | Paired-end factor 2.0; `d0 = 10`; `df = max(2, 0.5*(TA+TB) - 2)` | Two-cuts-per-fragment bound, dispersion floor and fragment-df Student-t |
| Footprinting centering and `p_bind` | Closed-chromatin `rho_m` (`T_m >= 1`, >=30 controls, median-T weights, 50 pseudo-count), tested `T_m >= 5`, per-motif BY `fp_qvalue`, SBB `B(q)`, decoupled `P(open)` (`pi/sqrt(3)` normal-logistic scale, `z_open=min(z_rel, z_abs)`), 1D-DP mean-field NFR Boltzmann `P(occ)` (`occ_temp=1.0`, `kl_mult=2.0`, `jeffreys=0.5`), pure multiplicative Noisy-OR prior `alpha * P(occ)` | Strictly per-motif calibration; zero cross-motif pooling; `p_bind <= alpha` when `q >= 1/e` |
| Nucleosome periodicity | 10-bp B-DNA helical-pitch bins on `[20, 290)` bp (`M=27`; `290 bp` upper bound sensitive); exact unimodal vs tight upper-bound bimodal PAVA Quasi-BIC (`dk=max(3, p1-p0+2)`, `phi1=max(1, D1/(M-p1))`) | Retires `1.15x`, `z=5.0`, `0.05x`; `290 bp` dinucleosome ceiling tracked openly |
| Linking null, GLR and lfdr | Deterministic all-trans + same-chr distal (>1 Mb, beat-max p_dist=0); smooth James-Stein state/within SNR weights (2,000-element trans-SNR probe); m_g-weighted pool; 1,000-bin-per-log-unit log(d) LOCO Fisher PAVA with James-Stein shrinkage; local forward contiguous super-block scan-guarded Grenander `p_link` with distance-weighted empirical-Bayes posterior | Zero random sampling, zero KDE bandwidth, 1,000-bin-per-log-unit log-distance grid, copy-number clone safe |
| Genome-GC PWM thresholds | 0.01-bit DP ceiling; `p = 1e-4` (`footprint_tfs`); `motif_pvalue = 5e-4` (`build_leaf_motif_matrices`) | `5e-4` was chosen empirically on PBMC 10k (`1e-4`: 0.866, `2.5e-4`: 0.874, `5e-4`: 0.880) |
| Gene-activity window & specificity | 2000 bp upstream; 500 bp downstream; uniform body; `log2(1+sqrt(N/df))` | Full gene body plus promoter weighted by unsupervised tile specificity (0 denormals) |
| Gene-activity neighbourhood | 15 nearest neighbours; 4 steps | Pools counts over similar cells. Tracked openly: doubling either one costs about 2 points of label transfer from RNA, halving either one costs about 1 point of marker AUROC |
| Fragment-length physics & multi-sample leaf | 11-tap smooth; NFR 20–120 bp (clip 80–155), nuc 145–240 bp (clip 150–220); 10-bp PAVA Quasi-BIC nuc test; leaf 128–512 (fixed 256 multi-sample) | Data-derived fragment geometry and default tile width |
| Footprinting window, open/closed leaves & affinity | Empirical `R_nfr = min(nfr_max, mu_short + sd_short, 4*mu_short*(nfr_max-mu_short)/nfr_max)` (open `#13`, multiplier `4` sensitive; steric floor); open leaves >=3 cuts & >3 sigma; closed `<= med + sqrt(med)`; motif affinity `+0.25` offset, cap `3.0` | Data-derived site geometry (`#13` tracked openly), open/closed partition, and motif affinity |
| Linking cis window & prefilters | `max_cis_bp = 1,000,000` (1 Mb); active leaves `2 <= nnz <= N - 2`; retains all positive cis pairs `z > 0` with exact lower DOF gene filtering `nnz > p_depth` (`r_var >= 1e-12` removes constant genes) (FDR divides by all tested pairs) | Cis search radius and zero-median-cliff filtering |

</details>

## Citation

```bibtex
@software{tarashansky2026intaglio,
  author  = {Tarashansky, Alexander},
  title   = {INTAGLIO: Zero-tuning, peak-free single-cell ATAC-seq chromatin accessibility, Tn5-deconvolved TF footprinting, and cis-regulatory linking},
  year    = {2026},
  version = {0.15.5},
  url     = {https://github.com/openevidence/intaglio},
  license = {MIT}
}
```

See also [`CITATION.cff`](CITATION.cff).

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [`LICENSE`](LICENSE).
