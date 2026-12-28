"""Lightweight (<50 ms) reactive Merkle stack provenance for INTAGLIO alignment and dataset runs.

Produces a JSON-safe, path-independent provenance dictionary without touching BED/TSV fragment
files (preserving 100% tabix / Signac / SnapATAC2 compatibility).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np

PathLike = Union[str, os.PathLike[str]]
_SAMPLE_BYTES = 65536


def _canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _fast_file_fingerprint(path: PathLike) -> Dict[str, Any]:
    """Path/directory-move-invariant O(1) file fingerprint: (size_bytes, head64k_sha256, tail64k_sha256)."""
    p = Path(path)
    sz = p.stat().st_size
    with open(p, "rb") as fh:
        head = fh.read(_SAMPLE_BYTES)
        if sz > _SAMPLE_BYTES:
            fh.seek(max(0, sz - _SAMPLE_BYTES))
            tail = fh.read(_SAMPLE_BYTES)
        else:
            tail = head
    return {
        "size_bytes": int(sz),
        "head64k_sha256": hashlib.sha256(head).hexdigest(),
        "tail64k_sha256": hashlib.sha256(tail).hexdigest(),
    }


def _fast_index_sha256(index_path: PathLike) -> str:
    """Hash the O(1) `(size_bytes, head64k_sha256, tail64k_sha256)` `.iidx` fingerprint (not full-file sha256sum)."""
    return _canonical_sha256(_fast_file_fingerprint(index_path))


def build_alignment_provenance(
    *,
    tool_version: str,
    index_path: PathLike,
    r1_paths: Sequence[PathLike],
    r2_paths: Sequence[PathLike],
    cb_paths: Sequence[PathLike],
    meta: Dict[str, Any],
    len_hist: Optional[np.ndarray] = None,
    min_mapq: int = 30,
    max_insert: int = 2000,
    tn5_shift: bool = True,
    exclude_organelle: bool = True,
    strict_barcode_qc: bool = False,
) -> Dict[str, Any]:
    """Compute a deterministic, directory-move-invariant Merkle provenance dict in <50 ms.

    Note: ``index_sha256`` hashes the O(1) ``(size_bytes, head64k_sha256, tail64k_sha256)``
    fingerprint of the ``.iidx`` file (distinct from a full-file ``sha256sum``) so provenance
    stays sub-millisecond even on multi-gigabyte mammalian indices.
    """
    fq_fps: List[Dict[str, Any]] = []
    for role, paths in (("r1", r1_paths), ("r2", r2_paths), ("cb", cb_paths)):
        for p in paths:
            fp = _fast_file_fingerprint(p)
            fp["role"] = role
            fq_fps.append(fp)

    chem = meta.get("chemistry") or {}
    chem_spec = {
        "mode": str(chem.get("mode", "")),
        "whitelist_name": str(chem.get("whitelist_name", "")),
        "bc_len": int(chem.get("bc_len", 0)),
        "layouts": chem.get("layouts", []),
        "min_mapq": int(min_mapq),
        "max_insert": int(max_insert),
        "tn5_shift": bool(tn5_shift),
        "exclude_organelle": bool(exclude_organelle),
        "strict_barcode_qc": bool(strict_barcode_qc),
    }

    hist_arr = np.asarray(len_hist if len_hist is not None else meta.get("len_hist", ()), dtype=np.int64)
    out_summary = {
        "total_pairs": int(meta.get("total_pairs", 0)),
        "mapped_pairs": int(meta.get("mapped_pairs", 0)),
        "unique_fragments": int(meta.get("unique_fragments", 0)),
        "pcr_duplicates": int(meta.get("pcr_duplicates", 0)),
        "n_cells_observed": int(meta.get("n_cells_observed", meta.get("n_unique_barcodes", 0))),
        "organelle_contigs": sorted(str(c) for c in (meta.get("organelle_contigs") or [])),
        "len_hist_sha256": hashlib.sha256(np.ascontiguousarray(hist_arr, dtype="<i8").tobytes()).hexdigest(),
    }

    body: Dict[str, Any] = {
        "schema_version": "1",
        "tool_version": str(tool_version),
        "index_sha256": _fast_index_sha256(index_path),
        "chemistry_spec_sha256": _canonical_sha256(chem_spec),
        "input_fastqs_fingerprint": fq_fps,
        "output_summary_sha256": _canonical_sha256(out_summary),
    }
    body["provenance_sha256"] = _canonical_sha256(body)
    return body
