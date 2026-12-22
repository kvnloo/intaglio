# Changelog

## v0.7.1 — 2026-12-22

### Changed
- **Zero-math-change streaming `_fit_compact_opk_transform()` (`src/intaglio/embedding.py`):** Replaced full-chunk `float64` CSR copies and redundant `(P x D)` `float64` projection intermediates with 2,048-cell in-place scaling and 262k-feature chunked `float32` streaming. Cuts peak `VmHWM` on PBMC 10k raw by `-9.45 GB` (`21.90 -> 12.45 GB`, `-43.1%`, now `1.48 GB` below `v0.6.1`), PBMC 3k raw by `-1.43 GB` (`4.40 -> 2.98 GB`, `-32.4%`), and Buenrostro by `-624 MB` (`2.09 -> 1.46 GB`, `-29.9%`), with `0.0` bit-exact `emb.embedding` parity across all 14 open datasets and `<= 3.7e-9` `transform()` parity across all 13 arms.
- **Stronger regression tests & documentation clarity:** Added standalone `test_v071_singleton_2k_tie_and_streaming_opk_parity` (`51 passed, 1 skipped`) covering 2,000-singleton disjoint blocks, 5-permutation exact-tie invariance, and zero-drift streaming `transform()`. Clarified weakly bridged unrelated-group purity (`Chen 1k + 500 unrelated + >=2 stray reads`) and 1-count near-duplicate behavior (`~80.2` vs. `0.6` false dimensions; exact copies removed cleanly) in `README.md` and `CHANGELOG.md`. Added `Xc64.sum_duplicates()` inside `_fit_compact_opk_transform()` for uncanonical duplicate-entry `float64` matrices and noted Mouse 45k ~6.7% 16-core wall-time overhead (`358 -> 388 s`; zero slowdown at 500k–1M cells) plus `transform(X_ref) != emb.embedding` (zero query drift).
- **Community hardening (PR #12, thanks `@kvnloo`):** Hardens `_ptr` C-contiguity checks, aligns `sigma_bio` under multi-component `max_rank`, and rejects complex-valued matrices in `from_tile_matrix()` and `transform()`.

## v0.7.0 — 2026-12-21

### Changed
- **Rebuilt conditional spectral embedding core (`src/intaglio/_aj2_core.py` + `src/intaglio/csrc/intaglio_aj2.hpp`):** Replaced the legacy hollow-SpMM, repeat-cap, and CUDA embedding paths with a single count-eligible conditional hollow Wishart core (`-583` net lines in `src/` vs. `v0.6.1`: `11,464 -> 10,881`, `+2,563 / -3,146`). Runs on multi-threaded C++20/OpenMP CPU (accepting `device="auto"|"cpu"|"cuda"` cleanly), removes unused `[gpu]`/`[cuda]` extras, eliminates explicit stored zeros on input, bundles `intaglio_aj2.hpp` in both sdist and wheels, and compiles cleanly with `-ffp-contract=off`, `-D_WIN32`, and without OpenMP.
- **Exact Rasch-gated deduplication, bipartite MDL components & crash hardening:** Uses lazy `O(nnz)` exact `(batch, indices, data)` deduplication gated by exact depth-conditioned Rasch collision probability `log P(X_i | nnz_i) < -2 ln(N)` (`0/56` exact-copy FPs, `12/12` deep `tightcommon`, `8/8` binary rare, `32/32` scatter rare, `0/12` `>=95.7%`-dense `root_epi` with `0` merges). Emits orthogonal unit-sphere coordinates for `>= 2` fitted support blocks passing an exact cross-incidence Poisson KL-deviance MDL test (achieving 1.0000 purity on 0, 1, and 2 stray reads in the simple 2-group test; weakly bridged unrelated groups such as Chen 1k + 500 unrelated cells + >=2 stray reads drop Chen 1k purity 0.985 -> 0.412 on 120 bins / ~0.692 on wider bins vs. ~0.909 in v0.6.1) (`1.0000` purity on 2/3/5 disjoint types; `0/30` on isolated trios; `0/30` on 1–3 paired cuts; zero extra RAM on connected atlases), guards isolated 2–3-cell pairs/trios against `ZeroDivisionError`, preserves exact unit norms under all multi-component `max_rank` settings, aligns `sigma_bio`/`all_eigenvalues` lengths with `k_star`, and fixes legacy `v0.6.1` `.npz` `k_star` loading.
- **32-kb genomic-horizon edge-step signed block null & raw batch-intercept alignment:** Uses exact inter-site edge steps `max(0.5*(p_i+p_{i+1}), d_bp/H_bp)` capped at `H_bp = max(32768, 32 * median_width)` (`max(32768, 32 * q999_flen)` on fragments), giving `0/30` FPs on each of 2-, 3-, 4-, and 5-hop paired-cut nulls (`v0.6.1`: `4/30`, `30/30`, `30/30`, `30/30`), `0/20` on 4,000-cell 5-hop (`v0.6.1`: `20/20`), `0/10` on high-occupancy 5-hop, `0/60` on shallow uniform `hg38` paired-cut nulls (`200/500bp`, `200/256bp`, `50/500bp`), `0/30` on real PBMC 3k paired-cut fragment shuffles, `0/100` on tightest SD=1.0 hot-column draws, and `3/3` on 1 Mb `pi=0.3` contiguous domains (`v0.6.1`: `0/3`). Raw batch-intercept restoration lifts `BMMC+` purity to `0.8337` (`iLISI 0.0425 -> 0.1140`).
- **Paired benchmark summary (`v0.6.1` -> `v0.7.0`, 16-core runs):** 13-dataset open mean purity `0.8137 -> 0.8429` (`+2.92 pp`), faster on `14/14` datasets (`1.13x–3.39x`), `11` wins and `2` ties across `13` `transform()` arms (`Chen 1k 1x 0.7898 -> 0.8791`, `PBMC 3k peaks 1x 0.6054 -> 0.6878`, `Buenrostro 1x 0.6878 -> 0.7386`, `BMMC unseen Site 4 0.7501 -> 0.7885`), 5-seed flip cut `26.7x` on Buenrostro (`0.1054 -> 0.0039`) and `6.5x` on PBMC 3k peaks (`0.0558 -> 0.0085`), exact `0.000000` shuffle and `m=2` repeated-eigenspace flip.
- **Disclosed tradeoffs & limits:** `fit_embedding()` requires the compiled C++20 library (no pure-Python fallback) and caps inputs at `2^31 - 1` nonzeros (materializing `CompactChromatinStore` to CSR in RAM). Mouse purity `0.8519 -> 0.8365` (`1.95x` faster), Fly ARI `0.144 -> 0.132` (`3.39x` faster), fit RAM rises on PBMC 10k (`13.93 -> 21.97 GB`), PBMC 3k (`2.98 -> 4.38 GB`), Mouse (`31.20 -> 32.37 GB`), Buenrostro (`1.81 -> 2.11 GB`), and Zebrafish (`3.72 -> 3.83 GB`) while dropping on BMMC (`19.27 -> 17.40 GB`), Fly (`9.45 -> 9.07 GB`), and Arabidopsis (`2.03 -> 1.96 GB`). Arabidopsis 5-seed flip `0.0023 -> 0.0092`, PBMC 3k `link_genes(..., embedding=emb)` `18 -> 7` links (`0` FPs), directed thinning asymmetry (`0.425/0.570` at 3x; `0.294/0.642` at 10x) & block-norm AUROC (`0.537 / 0.590`), 1-count edited 10% near-duplicates (`80.2` vs. `0.6` ranks), unscaled constant-500 repeats on depth-varying NB2 (`4/5` vs. `0/5` FPs), published ordinary-batch synthetic mixing (`0.353` vs. `0.463`, while opposite-GC improves `0.0004 -> 0.207`), pure-GC-only imbalanced-batch extremes (`rank=0` vs. `0.993`), and `11/32` extreme `pi=0.6–0.85` 1 Mb contiguous rare cases (`v0.6.1`: `0/32`). Deprecated `use_decoy_null` kwarg on `footprint_tfs()` retained as a backward-compatible no-op.

## v0.6.1 (2026-12-21)

### Changed
- **Lower-RAM zero-CSC batched `differential_accessibility()` (`src/intaglio/differential.py`):** Removes the 24-chromosome `X_csc_ab` allocation and batches all chromosome candidate intervals per contrast into one streaming `X_csr_ref @ M_iv` pass (`chunk_sz = 4096`) with a `min(4)` concurrency cap (`INFRA/TILE`) to prevent OpenMP oversubscription. Cuts 8-thread PBMC 10k raw DA peak RAM from `18.73 GB -> 10.70 GB` (`-8.03 GB`; wall `36.51 -> 59.85 s`, still `11.6x` faster than v0.5.0's `694.81 s`) and PBMC 3k from `4.07 GB -> 2.96 GB` (`-1.12 GB`; wall `9.20 -> 11.52 s`), with bit-exact `n_sig` (`5,722` / `1,847`) and `sum_z` (`6646.15427` / `-7023.641135`) and `0 / 16` capped-DA depth-null false calls.
- **Full closed-chromatin footprinting centering (`src/intaglio/footprinting.py`):** Relaxes closed-chromatin control selection for per-motif centering `rho_m` from `T_m >= 5.0` to `T_m >= 1.0` (zero new constants), cutting K562 CTCF `chr1–22` vs. `chr19–22` max `|Δz_fp|` from `1.714 -> 0.347` (`4.94x` tighter) and max `|Δp_bind|` from `0.623 -> 0.224` (`2.79x` tighter) while raising both call counts and ChIP precision on K562 (`fp_significant` `928 -> 1,064`, precision `55.5% -> 59.6%`; `p_bind >= 0.5` `323 -> 382`, precision `54.5% -> 60.5%`) and GM12878 (`fp_significant` `22,279 -> 24,275`, precision `53.2% -> 53.7%`; `p_bind >= 0.5` `12,541 -> 13,718`, precision `59.1% -> 59.9%`) (open-tier ENCODE calibration; `chr1–22` vs. `chr19–22` `fp_significant` flips move `11 -> 38 / 3,965` sites from BY site-count scaling while `z_fp` tightens `4.94x`) at `0 / 44,622` real hg38 naked-DNA calls.
- **Zero-copy CSR pass-through guards (`src/intaglio/embedding.py`, `src/intaglio/footprinting.py`, `src/intaglio/fragments.py`):** Avoids redundant full-matrix copies when a row chunk spans all `n_cells`, all columns are kept, or column order is already sorted (`0.0` numerical change).
- **Docs polish (`README.md`):** Updated two stale constants-table rows to match the shipped 64-bp fragment element caller and Sellke–Bayarri–Berger footprinting calibration.

## v0.6.0 (2026-12-21)

### Added
- **Compact `O(P x K)` residualized `transform()` (`src/intaglio/embedding.py`):** Streaming, zero-constant Gauss–Markov inverse-variance projection over all features (`nnz >= 2`) calibrated via analytical leave-one-out alignment onto untouched `fit_embedding()` coordinates (`0.00e+00` change to `emb.embedding`), lifting matched-column unseen `Q->R` purity by `+5.1` to `+27.2 pp` across Chen 1k, Buenrostro, PBMC 3k peaks, PBMC 3k raw (2.38M leaves), and BMMC unseen Site 4 at `1x / 5x / 10x` depth, with `0.0` query-batch/singleton drift and exact `save()`/`load()` parity (legacy `.npz` fallback preserved). Because `transform()` is leave-one-out calibrated to prevent in-sample overfitting, re-projecting fitted training rows differs from `emb.embedding` (`max |Δ| = 0.84` on Chen 1k, `0.31` on PBMC 3k peaks; use `emb.embedding` for fitted reference cells).
- **Query alignment helper (`ChromatinDataset.align_query` in `src/intaglio/fragments.py`):** Records `source_col_idx` and `source_n_cols` from `from_tile_matrix()` / `from_anndata()` so unsorted peak matrices align cleanly before `transform()`.
- **Portable parallel BGZF fast reader (`from_fragments_fast()` in `src/intaglio/fragments.py` & `csrc/intaglio_core.cpp`):** OpenMP + standard `zlib` (`-lz`) direct count-only fragment reader with `int64` CSR `indptr` and cross-platform `#if !defined(_WIN32)` compile guard; reads PBMC 3k `4.98x` faster (`14.16 s -> 2.84 s`, peak `1.18 -> 1.37 GB`) and PBMC 10k `5.20x` faster (`102.47 s -> 19.71 s`, peak `6.10 -> 7.23 GB`) with `0` CSR or metadata mismatches (leaves `cell_collisions = 0` and keeps `ingest_fragments()` unchanged for doublets/shards/GC/elements/footprinting).

### Changed
- **Deep `differential_accessibility()` speedup (`src/intaglio/differential.py`):** Pre-builds `X_csc_ab` once (cell design only) for active-leaf column slicing and runs the 20 read-only mirror contrasts in parallel via `ThreadPoolExecutor`, cutting PBMC 3k raw DA (2.38M leaves) from `83.22 s -> 9.39 s` (`8.86x`, bit-exact `5,722` calls, peak `2.96 -> 4.19 GB`) and PBMC 10k raw DA (8.28M leaves, paired 8-thread) from `694.81 s -> 49.26 s` (`14.11x`, bit-exact `1,847` calls & `sum_z = -7023.641135`, peak `6.14 -> 19.01 GB`) with `0 / 16` capped-DA depth-null false calls.
- **Median-depth-normalized cis-regulatory linking (`src/intaglio/linking.py`):** Replaces raw-count FWL sandwich with median-depth `log1p` conditional Poisson GLR on binary element openness (no `1e4` constant) plus unclamped quasi-Poisson overdispersion, duplicate RNA gene-symbol summing, canonical gene sorting + per-gene `blake2b` trans-null seeding (`0.0` TSS-row and `0.0` gene-column shuffle flip), lifting PBMC 3k Multiome from `0 -> 23` links (5-seed range `21–25`, flip `0.180`) and BMMC s1d1 from `74 -> 131` (5-seed flip `0.244 -> 0.127`; `526` on PBMC 10k vs. `581` at tighter median distance `14.3` vs. `17.2 kb`), with `0` cyclic trans-null and `0` depth-stratified shuffle false calls across all three datasets.
- **Docs & metadata polish:** Trimmed all README lines to <= 400 characters, documented `occupancy_score = z_fp` alongside `p_bind`, bumped `CITATION.cff` to `0.6.0` (`2026-12-21`), and noted 5 open non-flat constants (doublet shift `3.0` + 4 element constants; 6 with nucleosome periodicity gate).

## v0.5.0 — 2026-12-21

- **Local-background accessible element calling (`call_accessible_elements`):** On raw fragment shards, deduplicates exact 96-bit `(start, end, cell_id)` PCR stacks, projects Tn5 endpoints onto 64-bp sub-bins with an NFR-derived symmetric window (`~2 * nfr_upper_bp`), evaluates Poisson upper tails scaled by paired-end upper-bound dispersion `f_pair = 1 + P(flen <= w_bp)` from `dataset.physics.len_hist` against an unmasked `max(10 kb, 100 kb, global)` local background, and controls genome-wide FDR via Benjamini–Yekutieli. Beats MACS3 across all four open datasets (`PBMC 3k` 0.5591 -> 0.6607 vs. 0.6010; `PBMC 10k` 0.3661 -> 0.6835 vs. 0.6480; `K562` 0.5573 -> 0.6469 vs. 0.5835; `GM12878` 0.6735 -> 0.8267 vs. 0.7715) while reducing real hg38 naked-DNA false calls (`chr19–22`) from 260 to 195 (vs. 2,999 for MACS3), with 0 fragment-order shuffle differences. Four non-flat constants (64-bp sub-bin, 1-bin boundary pad, 10 kb local background, 2× NFR window multiplier) remain open for derivation in v0.6.0.
- **Panel-invariant, zero-cap TF footprinting (`footprint_tfs`):** Uses exact paired-end Campbell variance `V_frag` with strictly closed-chromatin median-T-weighted per-motif centering `rho_m` (never pooled across motifs -> `max |Δ| = 0.0000` for 1-TF vs. 22-TF across all 6 columns), true per-motif Benjamini–Yekutieli `fp_qvalue`, exact `(2R+1)/(10R+1)` local NFR geometry, and zero-cap multiplicative Bayes posterior `p_bind = P(open | z_nfr) * P(steric | open, fp_qvalue)` via Sellke–Bayarri–Berger (2001) calibration `B(q) = min(1, -e * q * ln(q))`. Lifts full `chr1–22` `K562` `p_bind` macro-AUROC from 0.5760 to 0.7114 (beating TOBIAS 0.7052; `acc+PWM+p_bind` 0.7487; CTCF 0.8057; `fp_significant` 4,135 at 60.2% -> 1,828 at 69.0% ChIP precision; `p_bind >= 0.5` 8,274 at 86.6% -> 662 at 65.9%) and `GM12878` from 0.5965 to 0.7275 (`acc+PWM+p_bind` 0.7561 beating TOBIAS 0.7472; CTCF 0.8249; `fp_significant` 40,012 at 48.2% -> 25,824 at 53.3%; `p_bind >= 0.5` 13,329 at 84.8% -> 14,304 at 58.6%), with 0 / 42,048 `fp_significant` and 0 / 42,048 `p_bind >= 0.5` calls on real hg38 naked DNA.
- **CPU embedding speedup & backed/dense AnnData support:** Adds CholeskyQR2 (with automatic finite and `LinAlgError` fallback to `np.linalg.qr`) and subspace iteration `H @ Q` matvec reuse in `_solve_hollow_spectrum`, accelerating CPU embeddings 1.09×–2.14× across all 12 open benchmarks (Buenrostro 28.41 -> 21.27 s, PBMC 3k raw 103.56 -> 78.06 s (5-rep median), Cusanovich 45k 666.28 -> 550.12 s) with identical rank and 15-NN purity (coordinate differences <= 7.2e-6). Includes dense `ndarray` and backed AnnData (`backed='r'`) ingestion and `transform()` support (#7, @kvnloo).

## v0.4.4 — 2026-12-20

- **Unified Block-Rademacher hollow Wishart null & compositional calibration:** Added an empirical count variance function V(mu) = (a0 + a1*mu)*mu, exact closed-form rank-1 positive compositional heteroskedasticity deflation on both CPU and CUDA paths, exact Johnstone (2001) two-sample hollow-Wishart Tracy-Widom scaling using effective sample size n_eff, expected-variance Pass-2 cell weighting (eliminating Pass-2 noise self-amplification), a robust q90 dispersion-aware repeat ceiling with exact CompactChromatinStore parity, smooth sub-Poisson dispersion damping `min(1, Var/Mean)` with observed-ceiling Poisson variance restoration, and a unified O(nnz) C++20/OpenMP random-phase genomic Block-Rademacher hollow Wishart null (`intaglio_sparse_br_spmm`, 4-kb/4-tile blocks). Eliminates v0.4.3 insertion-count and overdispersed rank explosions and >1,800 s timeouts on Drosophila 23k (0.8677 in 146.0 s), BMMC 69k (0.8101 in 272.4 s), and Cusanovich 45k (0.8517 in 675.8 s), while achieving K*=0 across all 32 structureless nulls through 60,000 cells (including 5% depth-proportional repeat contamination via clipped-entry Poisson variance restoration).
- **Capped-count differential accessibility & non-integer input validation:** `differential_accessibility()` applies the exact censored-Poisson saturation expectation g_C(mu) for active integer caps across cell, paired-donor, and nested-donor designs (exact gammaincc(C-1, mu) expectation and self-stopping tol=1e-10 Newton solver; Buenrostro depth nulls drop from 115/115 cell, 58/58 paired-donor, and 102/102 nested-donor on binary 0/1 and 26/26, 30/30, 19/19 on cap-2 to 0/0 across cap = 1..4 in both orders). `from_tile_matrix()` raises a clear `ValueError` on non-integer continuous float matrices while accepting integer-valued float arrays.
- **Exact row+column shuffle invariance:** Canonical natural genomic chromosome ordering and content-hashed per-cell Rademacher streams give 0.0000 15-NN flip rate under simultaneous row+column permutation on Buenrostro 2018 and Arabidopsis.

## v0.4.2 — 2026-12-18

- Kept `>8M` unsorted collision recomputation linear-I/O and bounded-RAM via per-cell disorder tracking and FD-capped external k-way merge with RAII temp-file cleanup (#5, @birnayt).

## v0.4.1 — 2026-12-18

- Fixed per-batch GC tilt double-counting and pooled saturation residual under `batch_labels` (#2, @birnayt).
- Stratified paired-donor DA Stage-1 scan, block-Schur IRLS GC tilt, and `log2fc` by donor while retaining per-donor `delta_d` offsets (#3, @birnayt).
- Made diploid collision detection order-invariant on unsorted fragment files in both C++20 and pure-Python fallback (#4, @birnayt).

## v0.4.0 — 2026-12-17

Exact nulls, sharper localization and Tn5 parity.

### Tn5 parity and decoy-calibrated footprinting

- Default `k_core` candidates move from `(6, 8)` to odd, centered `(7, 9)`, matching the 9-bp Tn5 homodimer and the dinucleotide mask with no gap or overlap.
- Held-out chr22 log-likelihood per cut on PBMC 10k rises from 1.0776 (k = 8) to 1.1746 (k = 9), +0.0970 nats per cut (`alpha_k` 1.30 → 0.70).
- `intaglio_footprint_sites_chrom` computes the exact paired-end Campbell variance `V_frag`, and `p_bind` is calibrated against openness-stratified column-shuffled decoy motifs (`use_decoy_null=True`, up to 10 strata; falls back to `N(0, 1 + bw^2)` below 50 decoys).
- On PBMC 10k chr19–22 across 19 ENCODE3 immune TFs (7.2 s with decoys), standalone `p_bind` AUROC rises from 0.4958 to 0.5383 (+4.25 pp; 0.5269 → 0.5470 at `total_cuts >= 50`), and the `acc + PWM + p_bind` rank-sum from 0.6116 to 0.6354.
- Unweighted `acc + PWM` alone remains 0.6473 (14/19 TFs lower when `p_bind` is added at equal weight on sparse scATAC).
- On the 5-TF held-out decoy check (CTCF, SPI1, RUNX3, IRF4, ELF1; chr19–22), decoy `p_bind ≥ 0.5` stays ≤ 0.9% across all 7 openness quantiles (max 0.87%, 0.0% in the top 1% most-open sites).

### Narrowest-over-threshold element calling

- `call_accessible_elements()` orders candidates by width ascending, merges strictly adjacent homogeneous intervals with the exact Poisson–Binomial split identity (never bridging background gaps), uses a 10-kb non-outlier background, and rescans residuals with Pass-1 bins masked.
- On PBMC 10k, coverage falls from 30.82% of hg38 (140,160 calls, median 2,560 bp, 71.1% of covered bases in ≥ 10 kb regions) to 12.21% unique coverage (12.24% summed; 451,538 calls, median 512 bp, 1.0% in ≥ 10 kb regions; 14.4 s).
- Against 10x Cell Ranger ARC peaks (3.94% of hg38), base-pair precision rises from 0.122 to 0.262 (2.15×) and F1 from 0.217 to 0.397 (1.83×); recall moves from 0.957 to 0.812.
- Keeps 0/5 false calls across uniform Poisson nulls (λ = 0.5..100), recovers 3/3 exact 512-bp enhancers inside 15 kb, and 10/10 exact 768-bp peaks.
- PBMC 3k coverage falls from 11.26% to 3.19% (≥ 10 kb share 58.6% → 0.4%).
- `_pooled_permutation_qvalues()` adds a Westfall–Young global-null top-hit floor `(1 + sum_m 1[max_m >= s_o[0]]) / (M + 1)` whenever `1 / (M + 1) <= alpha`.

### Enhancer–gene linking

- `link_enhancers_to_genes()` projects out an orthonormal basis spanning `[1, cell_scale_gc]` (plus an optional `embedding` for within-state linking) and uses the exact sparse heteroskedastic Poisson sandwich variance `V_hat = (r_g_perp^2)^T X_e`.
- `p_link` becomes a conservative (`pi_0 = 1`), monotone, distance-stratified empirical local FDR `1 - f_0(z) / f_d(z)`; `to_nomos_prior` defaults to `min_p_link = 0.50`.
- On whole PBMC 3k (12,561 expressed genes), links at q ≤ 0.05 rise from 4 (3 genes) to 27 (18 genes, including `CD8A`/`CD8B`, `IL7R`, `NKG7`, `BCL11B`, `JUN`, `CD79A`, `RUNX3`, `IRAK3`, `RGCC`, `PRDM2`, `NDFIP1`); within-state `embedding` conditioning gives 8 links in 5 genes.
- Realized FDR is 0.0433 at 1.000 recall over 30 planted-link seeds and 0.0518 at 1.000 recall over 20 6-lineage seeds (`[0, 0, 0, 1, 0]` across 5 cell-permuted PBMC 3k nulls).

### Saturation null, effective sample size and streaming

- A rank ≤ 4 Fisher-Rao-weighted residual basis (Sinkhorn on a 64 × 64 log-quantile grid, O(1) in N and P, saved for zero-drift `transform()`) models `E[min(Poisson(d_i r_j), c)] - n_i pi_j` when heavy-tailed rates approach `repeat_cap`.
- Spurious heavy-tailed noise dimensions fall from 12/66 (σ = 1.5) and 48/66 (σ = 2.0) to 0/66 and 0/66 (0/198 across σ = 1.0, 1.5, 2.0).
- Real-atlas purity is preserved: PBMC 10k 0.8890 vs 0.8891 (rare 0.3598 vs 0.3619, save/load drift 7e-09); 10× stress 0.8543 (rare 0.3213, mixing 1.076); Mouse Brain E18 K\* = 34 vs 35, 0.8408 (rare 0.7014); PBMC 3k 0.8866; held-out Adult Human Brain 3k 0.6873.
- `_tw_rel` uses effective sample size `N_eff = 1 / sum(omega_i^2)`; a zero-cost Lanczos shift `sigma_s = max(0, -lambda_min)` stabilizes indefinite hollow subspace iteration; `CompactChromatinStore.from_row_chunks()` removes full-matrix `sp.vstack` materialization in `embedding.py`.

## v0.3.0 — 2026-12-17

Production scale and canonical statistics.

### Storage and kernels

- Lossless disk-backed `CompactChromatinStore` (5.0 B/nnz for `uint8` + `int32` CSR+CSC) picks the smallest lossless count dtype (`uint8` ≤ 255, `uint16` ≤ 65535, else `float32`; never clipping or rounding), with a C++20 CSR→CSC transpose (3.02 s on 100M nonzeros) and memory-mapped chunk streaming.
- Two-phase CSR+CSC hollow SpMM (`intaglio_hollow_spmm_csr_csc`) removes `omp atomic` contention, lifts the 16-thread ceiling, caches `int32` indices once, and sizes GPU residency from `torch.cuda.mem_get_info()`.

### Memory and runtime

- `compute_motif_deviations`: chunked 2D BLAS runs 500,000 cells × 800 motifs in 116.9 s at 9.89 GB peak RSS (vs 150–350 GB OOM in v0.2.0).
- `compute_gene_activity` and ATAC-only linking: one sparse multiply `X @ M_tss` runs 100,000 cells × 20,000 genes in 0.53 s (vs multi-hour column slicing and 80–240 GB dense OOM).
- `compute_same_state_log_bf_knn`: batched exact GPU top-k with CUDA, `PyNNDescent` on CPU above 20,000 cells (replacing O(N²) brute force).
- `footprint_tfs`: a shared per-chromosome Tn5 bias track scores 200 JASPAR motifs (733,166 sites) on chr22 in 5.96 s, with optional per-motif `.tsv.gz` export.

### Completeness and portability

- Parallel multi-sample `ingest_samples()` with `sample#barcode` prefixes, `from_anndata()` (`.h5ad`, SnapATAC2, Muon), `from_bam()` (single-cell `CB` tag or bulk paired-end), sparse `compute_gene_activity()`, one-sample `call_accessible_elements()` (0 false calls on uniform Poisson nulls), and two-condition `differential_footprinting()`.
- Opt-in `(batch × GC_bin)` centering in `fit_embedding(..., batch_labels=...)`, with zero-drift `transform()` and `save()`/`load()` parity.
- Chromosome naming support for UCSC, Ensembl, NCBI, *Drosophila*, *C. elegans* and plant genomes; >256-scaffold pooled shards; `int64` coordinates; an OpenMP-free macOS fallback; and the aligned `Intaglio()` quick-start API.

### Statistics

- Conservative 0.01-bit DP PWM thresholds under empirical genome GC (`pvalue = 1e-4` for footprinting, `motif_pvalue = 5e-4` for motif deviations) remove AT-vs-GC motif density distortion, putting 10/13 TFs ahead of chromVAR-style scoring with 1 tie (mean AUROC 0.880–0.882 vs 0.839; `TCF4` 0.942, `SPI1` 0.970, `RUNX3` 0.846).
- `tw_rel(N, P)`-tied solver tolerances and an uncapped self-stopping rank (`max_rank = None`; PBMC 10k K\* = 32, 0.889 15-NN purity).
- α-derived permutation mirrors (`n_mirrors = max(20, ceil(1 / alpha) - 1)`) and uncapped broad-domain DA (`max_width_bp = None`, detecting >65 kb domains).
- Leave-one-chromosome-out cross-fitted, distance-weighted BH linking with continuous `p_link = 1 - qvalue`.
- All-chromosome cross-validated Gamma–Poisson EB shrinkage for k-mer and dinucleotide Tn5 bias tables, plus palindromic cut-shift detection.

## v0.2.0 — 2026-12-16

- 8-stratum cubic-GC peak-free motif deviations move +4.66 pp ahead of chromVAR-style scoring (0.885 vs 0.839 across 13 PBMC TFs; `GATA3` 0.432 → 0.802, `TCF4` 0.705 → 0.928).
- A 2D hollow edge removes large-N noise skew (0/444 spurious dimensions across N = 200..20k).
- Enhancer–gene linking null floor fixed (1% → 75% planted recall at nominal 0.05 FDR, 0/129 nulls), plus uniform-noise periodicity.
- Precompiled Linux/macOS wheels with a bit-exact compiler-free Python fallback; plates re-rendered with MERIDIAN.

## v0.1.0 — 2026-12-16

- First release: zero-tuning peak-free scATAC accessibility and TF footprinting (C++20/OpenMP, optional CUDA).
- 10× depth mixing 1.07 vs SnapATAC2 0.14–0.20; recovers 36% of rare pDC and plasma-cell enhancers missed by bulk MACS3 at 0 shuffled false positives; ENCODE3 ChIP-seq footprinting 0.696; streams 1M cells (566M nonzeros) in 199 s at 2.40 GB VRAM.
