"""High-level unified INTAGLIO API for peak-free single-cell ATAC & Multiome analysis."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .aligner import from_fastqs as _from_fastqs
from .differential import call_accessible_elements, differential_accessibility
from .embedding import IntaglioEmbedding, fit_embedding
from .footprinting import (
    build_leaf_motif_matrices,
    compute_motif_deviations,
    differential_footprinting,
    footprint_tfs,
)
from .fragments import (
    ChromatinDataset,
    compute_gene_activity,
    from_anndata,
    from_bam,
    from_tile_matrix,
    ingest_fragments,
    ingest_samples,
)
from .gene_activity import GeneActivityMatrix
from .io import MotifPWM, load_chrom_sizes, load_tss_table, parse_meme_motifs
from .linking import link_enhancers_to_genes, to_nomos_prior
from .tn5_bias import Tn5BiasModel, fit_tn5_bias_model


class Intaglio:
    """Unified, zero-tuning, peak-free single-cell ATAC-seq & Multiome engine."""

    def __init__(self, device: str = "auto", seed: int = 0) -> None:
        self.device = device
        self.seed = seed
        self.dataset: Optional[ChromatinDataset] = None
        self.tn5_model: Optional[Tn5BiasModel] = None
        self.embedding_model: Optional[IntaglioEmbedding] = None

    def ingest(
        self,
        frag_path: str | Path,
        barcodes: Sequence[str],
        chrom_sizes: Dict[str, int] | str | Path,
        fasta_path: Optional[str | Path] = None,
        shard_dir: Optional[str | Path] = None,
        store_dir: Optional[str | Path] = None,
        leaf_bp: Optional[int] = None,
        min_leaf_count: int = 2,
    ) -> ChromatinDataset:
        """Stream raw fragments.tsv.gz into a ChromatinDataset (accepts chrom_sizes dict or file path)."""
        cs = load_chrom_sizes(chrom_sizes) if isinstance(chrom_sizes, (str, Path)) else chrom_sizes
        self.embedding_model = None
        self.dataset = ingest_fragments(
            frag_path=frag_path,
            barcodes=barcodes,
            chrom_sizes=cs,
            fasta_path=fasta_path,
            shard_dir=shard_dir,
            store_dir=store_dir,
            leaf_bp=leaf_bp,
            min_leaf_count=min_leaf_count,
        )
        return self.dataset

    def ingest_samples(
        self,
        samples: Sequence[Tuple[str, str | Path, Sequence[str]]],
        chrom_sizes: Dict[str, int] | str | Path,
        fasta_path: Optional[str | Path] = None,
        shard_dir: Optional[str | Path] = None,
        store_dir: Optional[str | Path] = None,
        leaf_bp: Optional[int] = None,
        min_leaf_count: int = 2,
        max_workers: int = 4,
    ) -> ChromatinDataset:
        """Ingest multiple samples [(sample_id, frag_path, barcodes), ...] in parallel with barcode prefixing."""
        cs = load_chrom_sizes(chrom_sizes) if isinstance(chrom_sizes, (str, Path)) else chrom_sizes
        self.embedding_model = None
        self.dataset = ingest_samples(
            samples=samples,
            chrom_sizes=cs,
            fasta_path=fasta_path,
            shard_dir=shard_dir,
            store_dir=store_dir,
            leaf_bp=leaf_bp,
            min_leaf_count=min_leaf_count,
            max_workers=max_workers,
        )
        return self.dataset

    def from_anndata(
        self,
        adata_or_path,
        batch_key: Optional[str] = None,
        gc_key: Optional[str] = None,
        min_leaf_count: int = 2,
        store_dir: Optional[str | Path] = None,
    ) -> ChromatinDataset:
        """Import a SnapATAC2 / Muon / Scanpy AnnData (or .h5ad path) directly."""
        self.embedding_model = None
        self.dataset = from_anndata(
            adata_or_path=adata_or_path,
            batch_key=batch_key,
            gc_key=gc_key,
            min_leaf_count=min_leaf_count,
            store_dir=store_dir,
        )
        return self.dataset

    def from_fastqs(
        self,
        r1: Union[str, Path, Sequence[Union[str, Path]]],
        r2: Optional[Union[str, Path, Sequence[Union[str, Path]]]] = None,
        index_path: Union[str, Path] = "",
        *,
        cb: Optional[Union[str, Path, Sequence[Union[str, Path]]]] = None,
        out_fragments: Optional[Union[str, Path]] = None,
        fasta_path: Optional[Union[str, Path]] = None,
        shard_dir: Optional[Union[str, Path]] = None,
        store_dir: Optional[Union[str, Path]] = None,
        leaf_bp: Optional[int] = None,
        min_leaf_count: int = 2,
        min_frags_per_cell: int = 1,
        whitelist: Optional[Union[str, Path, Sequence[Union[str, Path]]]] = "auto",
        min_mapq: int = 30,
        max_insert: int = 2000,
        tn5_shift: bool = True,
        exclude_organelle: bool = True,
        strict_barcode_qc: bool = False,
        threads: int = 0,
    ) -> ChromatinDataset:
        """Align raw scATAC/Multiome/bulk FASTQs directly into a ChromatinDataset with zero intermediate disk round-trip."""
        self.embedding_model = None
        self.dataset = _from_fastqs(
            r1=r1,
            r2=r2,
            index_path=index_path,
            cb=cb,
            out_fragments=out_fragments,
            fasta_path=fasta_path,
            shard_dir=shard_dir,
            store_dir=store_dir,
            leaf_bp=leaf_bp,
            min_leaf_count=min_leaf_count,
            min_frags_per_cell=min_frags_per_cell,
            whitelist=whitelist,
            min_mapq=min_mapq,
            max_insert=max_insert,
            tn5_shift=tn5_shift,
            exclude_organelle=exclude_organelle,
            strict_barcode_qc=strict_barcode_qc,
            threads=threads,
        )
        return self.dataset

    def from_bam(
        self,
        bam_path: str | Path,
        chrom_sizes: Dict[str, int] | str | Path,
        barcode_tag: Optional[str] = "CB",
        barcodes: Optional[Sequence[str]] = None,
        fasta_path: Optional[str | Path] = None,
        shard_dir: Optional[str | Path] = None,
        store_dir: Optional[str | Path] = None,
    ) -> ChromatinDataset:
        """Import a single-cell (CB tag) or deep bulk (barcode_tag=None) paired-end ATAC BAM."""
        cs = load_chrom_sizes(chrom_sizes) if isinstance(chrom_sizes, (str, Path)) else chrom_sizes
        self.embedding_model = None
        self.dataset = from_bam(
            bam_path=bam_path,
            chrom_sizes=cs,
            barcode_tag=barcode_tag,
            barcodes=barcodes,
            fasta_path=fasta_path,
            shard_dir=shard_dir,
            store_dir=store_dir,
        )
        return self.dataset

    def fit_tn5_bias(self, fasta_path: Optional[str | Path] = None) -> Tn5BiasModel:
        """Fit leave-one-chromosome-out Tn5 cleavage bias model on the ingested dataset."""
        if self.dataset is None:
            raise RuntimeError("Call ingest() / ingest_samples() before fit_tn5_bias().")
        self.tn5_model = fit_tn5_bias_model(self.dataset, fasta_path=fasta_path)
        return self.tn5_model

    def fit_embedding(
        self,
        max_rank: Optional[int] = None,
        n_neighbors: int = 15,
        compute_knn: bool = True,
        batch_labels: Optional[Sequence[str]] = None,
    ) -> IntaglioEmbedding:
        """Fit depth- and GC-invariant peak-free chromatin embedding (pass batch_labels for marginal batch centering)."""
        if self.dataset is None:
            raise RuntimeError("Call ingest(), ingest_samples(), or from_anndata() before fit_embedding().")
        bl = batch_labels
        self.embedding_model = fit_embedding(
            self.dataset,
            max_rank=max_rank,
            n_neighbors=n_neighbors,
            compute_knn=compute_knn,
            batch_labels=bl,
            device=self.device,
            seed=self.seed,
        )
        return self.embedding_model

    def fit_fragments(
        self,
        frag_path: str | Path,
        barcodes: Sequence[str],
        chrom_sizes: Dict[str, int] | str | Path,
        fasta_path: Optional[str | Path] = None,
        shard_dir: Optional[str | Path] = None,
        store_dir: Optional[str | Path] = None,
        max_rank: Optional[int] = None,
        n_neighbors: int = 15,
        fit_tn5: bool = True,
    ) -> IntaglioEmbedding:
        """Convenience one-call pipeline: ingest fragments, fit Tn5 bias, and compute embedding."""
        self.ingest(
            frag_path=frag_path,
            barcodes=barcodes,
            chrom_sizes=chrom_sizes,
            fasta_path=fasta_path,
            shard_dir=shard_dir,
            store_dir=store_dir,
        )
        if fit_tn5 and fasta_path is not None:
            self.fit_tn5_bias(fasta_path=fasta_path)
        return self.fit_embedding(max_rank=max_rank, n_neighbors=n_neighbors)

    def fit_tile_matrix(
        self,
        X: sp.spmatrix,
        chroms: Sequence[str],
        starts: Sequence[int],
        widths: Sequence[int],
        barcodes: Optional[Sequence[str]] = None,
        feature_gc: Optional[np.ndarray] = None,
        batch_labels: Optional[Sequence[str]] = None,
        max_rank: Optional[int] = None,
        n_neighbors: int = 15,
    ) -> IntaglioEmbedding:
        """Fit INTAGLIO directly on any sparse cell x tile/region matrix."""
        self.embedding_model = None
        self.dataset = from_tile_matrix(
            X=X,
            chroms_per_feature=chroms,
            starts_per_feature=starts,
            widths_per_feature=widths,
            barcodes=barcodes,
            feature_gc=feature_gc,
            sample_labels=batch_labels,
        )
        return self.fit_embedding(max_rank=max_rank, n_neighbors=n_neighbors, batch_labels=batch_labels)

    def transform(self, X_new: sp.spmatrix, batch_labels: Optional[Sequence[str]] = None) -> np.ndarray:
        """Zero-drift online projection of unseen cells."""
        if self.embedding_model is None:
            raise RuntimeError("Call fit_embedding() / fit_fragments() / fit_tile_matrix() before transform().")
        return self.embedding_model.transform(X_new, batch_labels=batch_labels)

    def differential_accessibility(
        self,
        group_a: np.ndarray,
        group_b: Optional[np.ndarray] = None,
        donor_labels: Optional[np.ndarray] = None,
        alpha: float = 0.05,
        n_mirrors: Optional[int] = None,
        max_width_bp: Optional[int] = None,
    ) -> pd.DataFrame:
        """Multi-scale continuous peak-free differential accessibility."""
        if self.dataset is None:
            raise RuntimeError("Load or ingest a dataset first.")
        return differential_accessibility(
            self.dataset,
            group_a=group_a,
            group_b=group_b,
            donor_labels=donor_labels,
            alpha=alpha,
            n_mirrors=n_mirrors,
            max_width_bp=max_width_bp,
            seed=self.seed,
        )

    def call_elements(
        self,
        cell_mask: Optional[np.ndarray] = None,
        alpha: float = 0.05,
    ) -> pd.DataFrame:
        """Accessible elements of one sample, each judged against the closed DNA of the same sample (``call_accessible_elements``)."""
        if self.dataset is None:
            raise RuntimeError("Load or ingest a dataset first.")
        return call_accessible_elements(self.dataset, cell_mask=cell_mask, alpha=alpha)

    def gene_activity(
        self,
        tss_df: pd.DataFrame,
        upstream_bp: int = 2000,
        downstream_bp: int = 500,
        include_gene_body: bool = True,
        genes: Optional[Sequence[str]] = None,
    ) -> Tuple[Union[GeneActivityMatrix, sp.csr_matrix], List[str]]:
        """Compute peak-free gene activity (all genes of ``tss_df``, or only ``genes``).

        After ``fit_embedding()`` the scores are pooled over each cell's neighbourhood in the embedding, and genes without
        biological variation come out flat: a ``GeneActivityMatrix`` that computes genes on request (``A[:, j]``,
        ``A.toarray()``). Before it, the raw sparse sums, as from ``compute_gene_activity(dataset, tss_df)``.
        """
        if self.dataset is None:
            raise RuntimeError("Load or ingest a dataset first.")
        return compute_gene_activity(
            self.dataset,
            tss_df=tss_df,
            upstream_bp=upstream_bp,
            downstream_bp=downstream_bp,
            include_gene_body=include_gene_body,
            embedding=self.embedding_model,
            genes=genes,
        )

    def footprint_tfs(
        self,
        motifs: Sequence[MotifPWM],
        cell_mask: Optional[np.ndarray] = None,
        chroms: Optional[Sequence[str]] = None,
        alpha: float = 0.05,
        out_dir: Optional[str | Path] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """LOCO Tn5-deconvolved steric + 2D V-plot TF footprinting."""
        if self.dataset is None or self.tn5_model is None:
            raise RuntimeError("Requires ingest(..., fasta_path=...) and fit_tn5_bias() first.")
        return footprint_tfs(
            self.dataset,
            self.tn5_model,
            motifs=motifs,
            cell_mask=cell_mask,
            chroms=chroms,
            alpha=alpha,
            out_dir=out_dir,
        )

    # Alias matching Quick Start API
    footprint = footprint_tfs

    def differential_footprinting(
        self,
        motifs: Sequence[MotifPWM],
        group_a: np.ndarray,
        group_b: Optional[np.ndarray] = None,
        chroms: Optional[Sequence[str]] = None,
        alpha: float = 0.05,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Two-condition differential TF footprinting."""
        if self.dataset is None or self.tn5_model is None:
            raise RuntimeError("Requires ingest(..., fasta_path=...) and fit_tn5_bias() first.")
        return differential_footprinting(
            self.dataset,
            self.tn5_model,
            motifs=motifs,
            group_a=group_a,
            group_b=group_b,
            chroms=chroms,
            alpha=alpha,
        )

    def motif_deviations(
        self,
        motifs: Sequence[MotifPWM],
        leaf_motif_affinity: Optional[sp.spmatrix] = None,
        leaf_decoy_affinity: Optional[sp.spmatrix] = None,
    ) -> pd.DataFrame:
        """Chunked analytical peak-free single-cell motif deviation z-scores."""
        if self.dataset is None:
            raise RuntimeError("Load or ingest a dataset first.")
        if leaf_motif_affinity is None:
            leaf_motif_affinity, leaf_decoy_affinity, names = build_leaf_motif_matrices(
                self.dataset, motifs=motifs, seed=self.seed
            )
        else:
            names = [m.tf_name for m in motifs]
        return compute_motif_deviations(
            self.dataset,
            leaf_motif_affinity=leaf_motif_affinity,
            motif_names=names,
            leaf_decoy_affinity=leaf_decoy_affinity,
            seed=self.seed,
        )

    def link_genes(
        self,
        tss_df: pd.DataFrame,
        rna_counts: Optional[sp.spmatrix] = None,
        rna_gene_names: Optional[Sequence[str]] = None,
        rna_barcodes: Optional[Sequence[str]] = None,
        elements_df: Optional[pd.DataFrame] = None,
        embedding: Optional[object] = None,
        alpha: float = 0.05,
    ) -> pd.DataFrame:
        """Deterministic cross-modal cis-regulatory enhancer-to-gene linking.

        When ``embedding=None`` (default) and ``self.embedding_model`` has been
        fitted, conditions on ``self.embedding_model`` using data-driven
        James-Stein cis-over-trans SNR weighting of cell-state manifold
        correlation and within-state conditional Poisson deviance calibrated
        against both all-trans and same-chromosome distal (>1 Mb) nulls. Pass ``embedding=False`` to run
        standalone linking without the fitted embedding.
        """
        if self.dataset is None:
            raise RuntimeError("Load or ingest a dataset first.")
        return link_enhancers_to_genes(
            self.dataset,
            tss_df=tss_df,
            rna_counts=rna_counts,
            rna_gene_names=rna_gene_names,
            rna_barcodes=rna_barcodes,
            elements_df=elements_df,
            embedding=(self.embedding_model if embedding is None else (None if embedding is False else embedding)),
            alpha=alpha,
            seed=self.seed,
        )

    @staticmethod
    def to_nomos_prior(
        links_df: pd.DataFrame,
        footprint_sites_df: pd.DataFrame,
        tfs: Optional[Sequence[str]] = None,
        genes: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        """Export calibrated non-negative TF x Gene prior matrix for `nomos.infer_grn(..., prior=df)`."""
        return to_nomos_prior(links_df, footprint_sites_df, tfs=tfs, genes=genes)
