"""Native C++20/OpenMP FASTQ-to-Fragments scATAC, Multiome & Bulk ATAC aligner inside INTAGLIO."""
from __future__ import annotations

import ctypes
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.sparse as sp

from ._native import get_native_lib
from ._provenance import build_alignment_provenance
from .fragments import (
    ChromatinDataset,
    _build_chrom_csr_streaming,
    _release_shard_memmap,
    infer_fragment_physics,
    read_chrom_shard,
)

PathLike = Union[str, Path]


def _default_whitelists() -> List[Tuple[str, str]]:
    """Return bundled compact 10x ATAC whitelists (arc + cratac)."""
    data_dir = Path(__file__).resolve().parent / "data"
    out: List[Tuple[str, str]] = []
    for name in ("atac_737K-arc-v1", "737K-cratac-v1"):
        p = data_dir / f"{name}.iwl.gz"
        if p.exists():
            out.append((name, str(p)))
    return out


def _resolve_whitelists(whitelist: Optional[Union[str, Path, Sequence[PathLike]]]) -> Tuple[List[str], List[str]]:
    if whitelist is None or whitelist == "none":
        return [], []
    if whitelist == "auto":
        pairs = _default_whitelists()
        return [p for _, p in pairs], [n for n, _ in pairs]
    if isinstance(whitelist, (str, Path)):
        p = Path(whitelist)
        return [str(p)], [p.stem.replace(".iwl", "").replace(".txt", "")]
    paths, names = [], []
    for item in whitelist:
        p = Path(item)
        paths.append(str(p))
        names.append(p.stem.replace(".iwl", "").replace(".txt", ""))
    return paths, names


def _pack_nul(items: Sequence[str]) -> bytes:
    if not items:
        return b""
    return ("\0".join(str(x) for x in items) + "\0").encode("utf-8")


def _normalize_paths(x: Optional[Union[PathLike, Sequence[PathLike]]]) -> List[str]:
    if x is None:
        return []
    if isinstance(x, (str, Path)):
        return [str(x)]
    return [str(p) for p in x]


def _consume_json_ptr(lib: ctypes.CDLL, ptr: Any, err: ctypes.Array) -> Dict[str, Any]:
    if not ptr:
        msg = err.value.decode("utf-8", errors="replace") or "Native INTAGLIO aligner error"
        raise RuntimeError(msg)
    try:
        raw = ctypes.cast(ptr, ctypes.c_char_p).value
        if raw is None:
            raise RuntimeError("Native INTAGLIO aligner returned empty JSON")
        return json.loads(raw.decode("utf-8"))
    finally:
        lib.intaglio_aligner_free_str(ptr)


def _require_aligner_lib() -> ctypes.CDLL:
    lib = get_native_lib()
    if lib is None or not hasattr(lib, "intaglio_aligner_build_index"):
        raise RuntimeError(
            "INTAGLIO native C++20 aligner library is unavailable; ensure a C++20 compiler (g++/clang++) and zlib are installed."
        )
    return lib


def build_index(
    fasta_path: PathLike,
    index_path: PathLike,
    *,
    k: Optional[int] = None,
    threads: int = 0,
) -> Dict[str, Any]:
    """Build a compact, memory-mapped C++20/OpenMP syncmer genome index (`.iidx`) from a FASTA/FASTA.gz file.

    Automatically derives odd syncmer length `k` from effective genome size (`k=13/15/17`),
    strand-symmetric open syncmer parameters `(k, s=k-6, t=3)`, two-tier empirical multiplicity
    cutoffs (`f_primary`, `f_rescue`), and cross-species organelle/mitochondrial contig flags.
    """
    lib = _require_aligner_lib()
    Path(index_path).parent.mkdir(parents=True, exist_ok=True)
    err = ctypes.create_string_buffer(512)
    ptr = lib.intaglio_aligner_build_index(
        os.fsencode(str(fasta_path)),
        os.fsencode(str(index_path)),
        ctypes.c_int32(0 if k is None else int(k)),
        ctypes.c_int32(int(threads)),
        err,
    )
    return _consume_json_ptr(lib, ptr, err)


def inspect_index(index_path: PathLike) -> Dict[str, Any]:
    """Inspect metadata, contigs, and organelle flags of an `.iidx` genome index in <10 ms via mmap."""
    lib = _require_aligner_lib()
    err = ctypes.create_string_buffer(512)
    ptr = lib.intaglio_aligner_inspect_index(os.fsencode(str(index_path)), err)
    return _consume_json_ptr(lib, ptr, err)


def detect_stream_roles(
    fastqs: Sequence[PathLike],
    index_path: PathLike,
    *,
    whitelist: Optional[Union[str, Path, Sequence[PathLike]]] = "auto",
) -> Dict[str, Any]:
    """Blindly identify `(r1, r2, cb)` stream roles from 2 (bulk), 3 (scATAC), or 4 (SRA I1+R1+CB+R2) unordered FASTQ files."""
    lib = _require_aligner_lib()
    fq_list = _normalize_paths(fastqs)
    if len(fq_list) not in (2, 3, 4):
        raise ValueError(
            f"detect_stream_roles expects 2 (bulk), 3 (scATAC), or 4 (SRA I1+R1+CB+R2) FASTQ files; got {len(fq_list)}."
        )
    wl_paths, wl_names = _resolve_whitelists(whitelist)
    err = ctypes.create_string_buffer(512)
    ptr = lib.intaglio_aligner_detect_roles(
        os.fsencode(str(index_path)),
        _pack_nul(fq_list),
        ctypes.c_int32(len(fq_list)),
        _pack_nul(wl_paths),
        _pack_nul(wl_names),
        ctypes.c_int32(len(wl_paths)),
        err,
    )
    try:
        res = _consume_json_ptr(lib, ptr, err)
    except RuntimeError as exc:
        if "Ambiguous 4-stream" in str(exc):
            raise ValueError(str(exc)) from exc
        raise
    res["r1"] = fq_list[res["r1_idx"]]
    res["r2"] = fq_list[res["r2_idx"]]
    res["cb"] = fq_list[res["cb_idx"]] if res["cb_idx"] >= 0 else None
    res["sample_index"] = fq_list[res["sample_idx"]] if res.get("sample_idx", -1) >= 0 else None
    return res


def detect_chemistry(
    cb_paths: Union[PathLike, Sequence[PathLike]],
    *,
    whitelist: Optional[Union[str, Path, Sequence[PathLike]]] = "auto",
    max_sample: int = 50_000,
) -> Dict[str, Any]:
    """Blindly detect scATAC/Multiome barcode layout(s), orientation, spacers, adapters, or combinatorial linkers."""
    lib = _require_aligner_lib()
    cbs = _normalize_paths(cb_paths)
    wl_paths, wl_names = _resolve_whitelists(whitelist)
    err = ctypes.create_string_buffer(512)
    ptr = lib.intaglio_aligner_detect_chemistry(
        _pack_nul(cbs),
        ctypes.c_int32(len(cbs)),
        _pack_nul(wl_paths),
        _pack_nul(wl_names),
        ctypes.c_int32(len(wl_paths)),
        ctypes.c_int32(int(max_sample)),
        err,
    )
    return _consume_json_ptr(lib, ptr, err)


def _resolve_fastq_inputs(
    r1: Union[PathLike, Sequence[PathLike]],
    r2: Optional[Union[PathLike, Sequence[PathLike]]],
    cb: Optional[Union[PathLike, Sequence[PathLike]]],
    index_path: PathLike,
    whitelist: Optional[Union[str, Path, Sequence[PathLike]]],
) -> Tuple[List[str], List[str], List[str], Optional[Dict[str, Any]]]:
    role_info: Optional[Dict[str, Any]] = None
    if r2 is None:
        # Unordered list of 2 (bulk), 3 (scATAC), or 4 (SRA I1+R1+CB+R2) FASTQ files -> blind stream-role detection!
        fqs = _normalize_paths(r1)
        if len(fqs) not in (2, 3, 4):
            raise ValueError(
                f"When r2=None, r1 must be a list of 2 (bulk), 3 (scATAC), or 4 (SRA I1+R1+CB+R2) FASTQ files; got {len(fqs)}."
            )
        role_info = detect_stream_roles(fqs, index_path, whitelist=whitelist)
        r1_list = [role_info["r1"]]
        r2_list = [role_info["r2"]]
        cb_list = [role_info["cb"]] if role_info["cb"] is not None else []
        return r1_list, r2_list, cb_list, role_info
    r1_list = _normalize_paths(r1)
    r2_list = _normalize_paths(r2)
    cb_list = _normalize_paths(cb)
    if not r1_list or len(r1_list) != len(r2_list):
        raise ValueError(
            f"r1 and r2 must be non-empty and have equal lane counts; got len(r1)={len(r1_list)}, len(r2)={len(r2_list)}."
        )
    if cb_list and len(cb_list) != len(r1_list):
        raise ValueError(
            f"cb must be empty or match r1 lane count; got len(cb)={len(cb_list)}, len(r1)={len(r1_list)}."
        )
    return r1_list, r2_list, cb_list, None


def align_fastqs(
    r1: Union[PathLike, Sequence[PathLike]],
    r2: Optional[Union[PathLike, Sequence[PathLike]]] = None,
    index_path: PathLike = "",
    *,
    cb: Optional[Union[PathLike, Sequence[PathLike]]] = None,
    out_fragments: Optional[PathLike] = None,
    whitelist: Optional[Union[str, Path, Sequence[PathLike]]] = "auto",
    min_mapq: int = 30,
    max_insert: int = 2000,
    tn5_shift: bool = True,
    exclude_organelle: bool = False,
    strict_barcode_qc: bool = False,
    threads: int = 0,
) -> Dict[str, Any]:
    """Align paired-end scATAC, 10x Multiome, combinatorial ATAC, or bulk ATAC FASTQs directly to `fragments.tsv.gz`.

    Drop-in native replacement for `chromap` + barcode preprocessing wrappers:
    - Blindly detects read roles (when `r2=None` and `r1=[f1, f2, (f3), (f4)]`), 10x spacers/adapters/orientations,
      mixed multi-layout runs, and combinatorial linkers in-flight with ZERO FASTQ rewriting.
    - Performs single-pass Bayesian 1-bp Hamming whitelist correction, bit-parallel short-NFR overlap/Nextera
      trimming, Myers semi-global alignment, symmetric mate rescue, exact Tn5 `+4/-5` shift, deterministic
      parallel PCR deduplication, and native parallel BGZF `fragments.tsv.gz` writing.
    """
    if not index_path:
        raise ValueError("index_path is required.")
    if int(min_mapq) < 0:
        raise ValueError(f"min_mapq must be >= 0; got {min_mapq}.")
    if int(max_insert) <= 0:
        raise ValueError(f"max_insert must be > 0; got {max_insert}.")
    if int(threads) < 0:
        raise ValueError(f"threads must be >= 0; got {threads}.")
    lib = _require_aligner_lib()
    r1_list, r2_list, cb_list, role_info = _resolve_fastq_inputs(r1, r2, cb, index_path, whitelist)
    wl_paths, wl_names = _resolve_whitelists(whitelist)
    if out_fragments is not None:
        Path(out_fragments).parent.mkdir(parents=True, exist_ok=True)

    len_hist = np.zeros(1024, dtype=np.int64)
    err = ctypes.create_string_buffer(512)
    ptr = lib.intaglio_aligner_run(
        os.fsencode(str(index_path)),
        _pack_nul(r1_list),
        ctypes.c_int32(len(r1_list)),
        _pack_nul(r2_list),
        ctypes.c_int32(len(r2_list)),
        _pack_nul(cb_list),
        ctypes.c_int32(len(cb_list)),
        os.fsencode(str(out_fragments)) if out_fragments is not None else b"",
        b"",
        _pack_nul(wl_paths),
        _pack_nul(wl_names),
        ctypes.c_int32(len(wl_paths)),
        ctypes.c_int32(int(min_mapq)),
        ctypes.c_int32(int(max_insert)),
        ctypes.c_int32(1 if tn5_shift else 0),
        ctypes.c_int32(1 if exclude_organelle else 0),
        ctypes.c_int32(1 if strict_barcode_qc else 0),
        ctypes.c_int32(int(threads)),
        len_hist.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        err,
    )
    from . import __version__ as _tool_version
    meta = _consume_json_ptr(lib, ptr, err)
    meta["len_hist"] = len_hist
    meta["provenance"] = build_alignment_provenance(
        tool_version=_tool_version,
        index_path=index_path,
        r1_paths=r1_list,
        r2_paths=r2_list,
        cb_paths=cb_list,
        meta=meta,
        len_hist=len_hist,
        min_mapq=min_mapq,
        max_insert=max_insert,
        tn5_shift=tn5_shift,
        exclude_organelle=exclude_organelle,
        strict_barcode_qc=strict_barcode_qc,
    )
    if out_fragments is not None:
        meta["out_fragments"] = str(out_fragments)
    if role_info is not None:
        meta["stream_roles"] = role_info
    return meta


def from_fastqs(
    r1: Union[PathLike, Sequence[PathLike]],
    r2: Optional[Union[PathLike, Sequence[PathLike]]] = None,
    index_path: PathLike = "",
    *,
    cb: Optional[Union[PathLike, Sequence[PathLike]]] = None,
    out_fragments: Optional[PathLike] = None,
    fasta_path: Optional[PathLike] = None,
    shard_dir: Optional[PathLike] = None,
    store_dir: Optional[PathLike] = None,
    leaf_bp: Optional[int] = None,
    min_leaf_count: int = 2,
    min_frags_per_cell: int = 1,
    whitelist: Optional[Union[str, Path, Sequence[PathLike]]] = "auto",
    min_mapq: int = 30,
    max_insert: int = 2000,
    tn5_shift: bool = True,
    exclude_organelle: bool = True,
    strict_barcode_qc: bool = False,
    threads: int = 0,
) -> ChromatinDataset:
    """Zero-copy direct streaming from raw FASTQs into a full-fidelity INTAGLIO `ChromatinDataset`.

    Streams paired-end FASTQs directly into INTAGLIO binary shards, leaf CSR matrix, fragment length
    physics, diploid collision counts, and exact fragment/leaf GC computed from the `.iidx` 2-bit
    genome with ZERO intermediate `fragments.tsv.gz` disk round-trip (unless `out_fragments` is also given).
    """
    if not index_path:
        raise ValueError("index_path is required.")
    if int(min_mapq) < 0:
        raise ValueError(f"min_mapq must be >= 0; got {min_mapq}.")
    if int(max_insert) <= 0:
        raise ValueError(f"max_insert must be > 0; got {max_insert}.")
    if int(threads) < 0:
        raise ValueError(f"threads must be >= 0; got {threads}.")
    lib = _require_aligner_lib()
    r1_list, r2_list, cb_list, role_info = _resolve_fastq_inputs(r1, r2, cb, index_path, whitelist)
    wl_paths, wl_names = _resolve_whitelists(whitelist)
    if out_fragments is not None:
        Path(out_fragments).parent.mkdir(parents=True, exist_ok=True)

    temp_shard_owned = shard_dir is None
    if shard_dir is None:
        shard_dir_str = tempfile.mkdtemp(prefix="intaglio_fq_shards_")
    else:
        shard_dir_str = str(shard_dir)
        Path(shard_dir_str).mkdir(parents=True, exist_ok=True)

    idx_info = inspect_index(index_path)
    chroms = [c["name"] for c in idx_info["contigs"]]
    chrom_lengths = {c["name"]: int(c["length"]) for c in idx_info["contigs"]}
    n_chroms = len(chroms)

    # Giant single-contig genomes (>= 2^31 bp) route cleanly through 64-bit fragment ingestion
    if max(chrom_lengths.values(), default=0) >= (1 << 31):
        from .fragments import ingest_fragments as _ingest_fragments
        tmp_frag_path: Optional[Path] = None
        try:
            frag_target = Path(out_fragments) if out_fragments is not None else (Path(shard_dir_str) / "_tmp_64bit_frags.tsv")
            if out_fragments is None:
                tmp_frag_path = frag_target
            meta64 = align_fastqs(
                r1=r1_list, r2=r2_list, index_path=index_path, cb=cb_list or None,
                out_fragments=frag_target, whitelist=whitelist, min_mapq=min_mapq,
                max_insert=max_insert, tn5_shift=tn5_shift,
                exclude_organelle=exclude_organelle, strict_barcode_qc=strict_barcode_qc,
                threads=threads,
            )
            if role_info is not None:
                meta64["stream_roles"] = role_info
            if int(meta64.get("unique_fragments", 0)) == 0:
                raise RuntimeError("No fragments mapped to reference genome.")
            import gzip as _gzip
            bc_counts: Dict[str, int] = {}
            _op = _gzip.open if str(frag_target).endswith(".gz") else open
            with _op(frag_target, "rt", encoding="utf-8") as _fh:
                for _ln in _fh:
                    _ps = _ln.rstrip("\n").split("\t")
                    if len(_ps) >= 4:
                        bc_counts[_ps[3]] = bc_counts.get(_ps[3], 0) + 1
            kept_bcs = [b for b, c in sorted(bc_counts.items()) if c >= int(min_frags_per_cell)]
            if not kept_bcs:
                raise RuntimeError(f"No barcodes passed min_frags_per_cell={min_frags_per_cell}.")
            ds64 = _ingest_fragments(
                frag_path=frag_target,
                barcodes=kept_bcs,
                chrom_sizes=chrom_lengths,
                fasta_path=fasta_path,
                shard_dir=shard_dir_str,
                store_dir=store_dir,
                leaf_bp=leaf_bp,
                min_leaf_count=min_leaf_count,
            )
            if temp_shard_owned and getattr(ds64, "shard_dir", None) != shard_dir_str:
                shutil.rmtree(shard_dir_str, ignore_errors=True)
            else:
                ds64._temp_shard_owned = temp_shard_owned
            ds64.align_meta = meta64  # type: ignore[attr-defined]
            ds64.provenance = meta64.get("provenance")
            return ds64
        except Exception:
            if temp_shard_owned:
                shutil.rmtree(shard_dir_str, ignore_errors=True)
            raise
        finally:
            if tmp_frag_path is not None:
                tmp_frag_path.unlink(missing_ok=True)

    len_hist = np.zeros(1024, dtype=np.int64)
    err = ctypes.create_string_buffer(512)
    try:
        ptr = lib.intaglio_aligner_run(
            os.fsencode(str(index_path)),
            _pack_nul(r1_list),
            ctypes.c_int32(len(r1_list)),
            _pack_nul(r2_list),
            ctypes.c_int32(len(r2_list)),
            _pack_nul(cb_list),
            ctypes.c_int32(len(cb_list)),
            os.fsencode(str(out_fragments)) if out_fragments is not None else b"",
            os.fsencode(shard_dir_str),
            _pack_nul(wl_paths),
            _pack_nul(wl_names),
            ctypes.c_int32(len(wl_paths)),
            ctypes.c_int32(int(min_mapq)),
            ctypes.c_int32(int(max_insert)),
            ctypes.c_int32(1 if tn5_shift else 0),
            ctypes.c_int32(1 if exclude_organelle else 0),
            ctypes.c_int32(1 if strict_barcode_qc else 0),
            ctypes.c_int32(int(threads)),
            len_hist.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            err,
        )
        meta = _consume_json_ptr(lib, ptr, err)
        if role_info is not None:
            meta["stream_roles"] = role_info

        sdir = Path(shard_dir_str)
        bc_text = (sdir / "direct_barcodes.txt").read_text(encoding="utf-8")
        barcodes = [line for line in bc_text.splitlines() if line]
        n_cells = len(barcodes)
        if n_cells == 0 or int(meta.get("unique_fragments", 0)) == 0:
            raise RuntimeError("No fragments mapped to reference genome.")

        cell_nfrag = np.fromfile(sdir / "direct_cell_nfrag.bin", dtype=np.uint64).astype(np.float64)
        cell_collisions = np.fromfile(sdir / "direct_cell_collisions.bin", dtype=np.uint64).astype(np.int64)
        cell_gc_moments = np.fromfile(sdir / "direct_cell_gc_moments.bin", dtype=np.float64).reshape(n_cells, 4)

        # Clean up small sidecar transfer files inside shard_dir
        for fn in ("direct_barcodes.txt", "direct_cell_nfrag.bin", "direct_cell_collisions.bin", "direct_cell_gc_moments.bin"):
            (sdir / fn).unlink(missing_ok=True)

        bc_arr = np.asarray(barcodes, dtype=object)
        if min_frags_per_cell > 1:
            keep = cell_nfrag >= float(min_frags_per_cell)
            if not np.any(keep):
                raise RuntimeError(f"No barcodes passed min_frags_per_cell={min_frags_per_cell}.")
            if not np.all(keep):
                old_to_new = np.full(n_cells, -1, dtype=np.int32)
                n_kept = int(np.sum(keep))
                old_to_new[keep] = np.arange(n_kept, dtype=np.int32)
                # Remap & filter binary shards in-place so shard cell_idx stays 100% consistent with ds.barcodes
                has_pooled = n_chroms > 256
                direct_limit = 255 if has_pooled else n_chroms
                for cid in range(direct_limit):
                    cp = sdir / f"chr_{cid}.bin"
                    if cp.exists() and cp.stat().st_size > 0:
                        raw_a = np.fromfile(cp, dtype=np.int32).reshape(-1, 3)
                        mapped = old_to_new[raw_a[:, 2]]
                        sel = mapped >= 0
                        raw_a = raw_a[sel].copy() if not np.all(sel) else raw_a.copy()
                        raw_a[:, 2] = mapped[sel] if not np.all(sel) else mapped
                        raw_a.tofile(cp)
                if has_pooled:
                    pp = sdir / "chr_pooled.bin"
                    if pp.exists() and pp.stat().st_size > 0:
                        raw_p = np.fromfile(pp, dtype=np.int32).reshape(-1, 4)
                        mapped = old_to_new[raw_p[:, 2]]
                        sel = mapped >= 0
                        raw_p = raw_p[sel].copy()
                        raw_p[:, 2] = mapped[sel]
                        raw_p.tofile(pp)
                bc_arr = bc_arr[keep]
                cell_nfrag = cell_nfrag[keep]
                cell_collisions = cell_collisions[keep]
                cell_gc_moments = cell_gc_moments[keep]
                n_cells = n_kept

        physics = infer_fragment_physics(len_hist)
        actual_leaf_bp = int(leaf_bp if leaf_bp is not None else physics.leaf_bp)
        physics.leaf_bp = actual_leaf_bp

        leaf_chrom_list, leaf_start_list, leaf_gc_list, csr_blocks = [], [], [], []
        for cid, cname in enumerate(chroms):
            frags = read_chrom_shard(shard_dir_str, cid, n_chroms, memmap=True)
            if frags.shape[0] == 0:
                _release_shard_memmap(frags)
                continue
            try:
                clen = chrom_lengths[cname]
                n_bins = int((clen + actual_leaf_bp - 1) // actual_leaf_bp)
                bin_totals = np.zeros(n_bins, dtype=np.int64)
                # Vectorized cut-site bin counts matching INTAGLIO's midpoint/cut binning
                mids = ((frags[:, 0].astype(np.int64) + frags[:, 1].astype(np.int64)) >> 1) // actual_leaf_bp
                np.clip(mids, 0, n_bins - 1, out=mids)
                np.add.at(bin_totals, mids, 1)

                mat_c, active_bins = _build_chrom_csr_streaming(
                    frags, n_cells, n_bins, actual_leaf_bp, min_leaf_count, bin_totals
                )
            finally:
                _release_shard_memmap(frags)
            if mat_c is None or active_bins.size == 0:
                continue
            csr_blocks.append(mat_c)
            leaf_chrom_list.append(np.full(active_bins.size, cid, dtype=np.int32))
            leaf_start_list.append((active_bins.astype(np.int64) * actual_leaf_bp).astype(np.int64))

            # Exact leaf GC directly from .iidx 2-bit genome (zero FASTA re-read!)
            ab64 = np.ascontiguousarray(active_bins, dtype=np.int64)
            lgc = np.empty(ab64.size, dtype=np.float32)
            rc = lib.intaglio_aligner_leaf_gc(
                os.fsencode(str(index_path)),
                ctypes.c_int32(cid),
                ab64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ctypes.c_int64(ab64.size),
                ctypes.c_int32(actual_leaf_bp),
                lgc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                err,
            )
            if rc != 0:
                raise RuntimeError(err.value.decode("utf-8", errors="replace"))
            leaf_gc_list.append(lgc)

        if not csr_blocks:
            raise RuntimeError("No active genomic leaves found after FASTQ alignment.")

        X_leaf = sp.hstack(csr_blocks, format="csr")
        if X_leaf.dtype != np.float32:
            X_leaf = X_leaf.astype(np.float32)
        leaf_chrom_idx = np.concatenate(leaf_chrom_list)
        leaf_start_bp = np.concatenate(leaf_start_list)
        leaf_width_bp = np.full(leaf_chrom_idx.size, actual_leaf_bp, dtype=np.int32)
        leaf_gc = np.concatenate(leaf_gc_list)

        ds = ChromatinDataset(
            X_leaf=X_leaf,
            barcodes=bc_arr,
            chroms=chroms,
            chrom_lengths=chrom_lengths,
            leaf_chrom_idx=leaf_chrom_idx,
            leaf_start_bp=leaf_start_bp,
            leaf_width_bp=leaf_width_bp,
            leaf_gc=leaf_gc,
            cell_nfrag=cell_nfrag,
            cell_collisions=cell_collisions,
            cell_gc_moments=cell_gc_moments,
            physics=physics,
            shard_dir=shard_dir_str,
            fasta_path=str(fasta_path) if fasta_path is not None else None,
            _temp_shard_owned=temp_shard_owned,
        )
        from . import __version__ as _tool_version
        meta["provenance"] = build_alignment_provenance(
            tool_version=_tool_version,
            index_path=index_path,
            r1_paths=r1_list,
            r2_paths=r2_list,
            cb_paths=cb_list,
            meta=meta,
            len_hist=len_hist,
            min_mapq=min_mapq,
            max_insert=max_insert,
            tn5_shift=tn5_shift,
            exclude_organelle=exclude_organelle,
            strict_barcode_qc=strict_barcode_qc,
        )
        ds.align_meta = meta  # type: ignore[attr-defined]
        ds.provenance = meta["provenance"]
        if store_dir is not None:
            ds.to_compact_store(store_dir=store_dir, build_csc=True)
        return ds
    except Exception:
        if temp_shard_owned:
            shutil.rmtree(shard_dir_str, ignore_errors=True)
        raise
