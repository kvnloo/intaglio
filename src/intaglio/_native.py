"""Native C++20/OpenMP library bindings for INTAGLIO with automatic compilation and pure-Python fallback."""
from __future__ import annotations

import ctypes
import contextlib
import threading

# Thread-pool safety guard: serialize concurrent Python-thread dense BLAS entries with
# _BLAS_LOCK and a 1-thread BLAS scope to prevent shared BLAS thread-pool contention and
# non-determinism across thread counts even when threadpoolctl is not installed.
_BLAS_LOCK = threading.RLock()
_BLAS_SINGLE_THREAD_DEPTH = 0
_BLAS_SAVED_THREADS = None
try:
    from threadpoolctl import ThreadpoolController as _ThreadpoolController  # type: ignore
    _BLAS_CONTROLLER = _ThreadpoolController()
    _HAVE_THREADPOOLCTL = True
except Exception:
    _BLAS_CONTROLLER = None
    _HAVE_THREADPOOLCTL = False


@contextlib.contextmanager
def _single_thread_blas():
    """Reference-counted single-thread BLAS scope across concurrent Python threads.

    Uses ``ThreadpoolController`` with ``clear_controlling_thread(force=True)`` for
    ``threadpoolctl`` 3.6–3.8 pthreads OpenBLAS compatibility. Caveats shared with
    save-and-restore limiters: if external code exits its own ``threadpool_limits(1)``
    while an INTAGLIO scope remains open in another thread, BLAS stays at 1 thread;
    with OpenMP-backed OpenBLAS builds, thread limits are per-thread.
    """
    global _BLAS_SINGLE_THREAD_DEPTH, _BLAS_SAVED_THREADS, _BLAS_CONTROLLER
    if not _HAVE_THREADPOOLCTL or _BLAS_CONTROLLER is None:
        yield
        return
    with _BLAS_LOCK:
        if _BLAS_SINGLE_THREAD_DEPTH == 0:
            _BLAS_CONTROLLER = _ThreadpoolController()
            saved = []
            for lib_c in _BLAS_CONTROLLER.lib_controllers:
                if getattr(lib_c, "user_api", None) == "blas":
                    saved.append((lib_c, lib_c.get_num_threads()))
                    if hasattr(lib_c, "clear_controlling_thread"):
                        lib_c.clear_controlling_thread(force=True)
                    lib_c.set_num_threads(1)
            _BLAS_SAVED_THREADS = saved
        _BLAS_SINGLE_THREAD_DEPTH += 1
    try:
        yield
    finally:
        with _BLAS_LOCK:
            _BLAS_SINGLE_THREAD_DEPTH -= 1
            if _BLAS_SINGLE_THREAD_DEPTH == 0 and _BLAS_SAVED_THREADS is not None:
                saved = _BLAS_SAVED_THREADS
                _BLAS_SAVED_THREADS = None
                for lib_c, orig_n in saved:
                    try:
                        if hasattr(lib_c, "clear_controlling_thread"):
                            lib_c.clear_controlling_thread(force=True)
                        lib_c.set_num_threads(orig_n)
                        if hasattr(lib_c, "clear_controlling_thread"):
                            lib_c.clear_controlling_thread(force=True)
                    except Exception:
                        pass


@contextlib.contextmanager
def _blas_lock_if_needed():
    if _HAVE_THREADPOOLCTL and _BLAS_SINGLE_THREAD_DEPTH > 0:
        yield
        return
    with _BLAS_LOCK:
        yield

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

_LIB: Optional[ctypes.CDLL] = None
_TRIED: bool = False


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_i8_p = ctypes.POINTER(ctypes.c_int8)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_f64_p = ctypes.POINTER(ctypes.c_double)

    lib.intaglio_stream_fragments_to_bins.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32,
        ctypes.c_char_p, c_i64_p, c_i64_p, ctypes.c_int32, ctypes.c_int32,
        c_i64_p, c_i64_p, c_i64_p, ctypes.c_char_p,
    ]
    lib.intaglio_stream_fragments_to_bins.restype = ctypes.c_int64
    lib.intaglio_stream_bam_to_bins.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int32,
        ctypes.c_char_p, c_i64_p, ctypes.c_int32, c_i64_p, c_i64_p, c_i64_p, ctypes.c_char_p,
    ]
    lib.intaglio_stream_bam_to_bins.restype = ctypes.c_int64
    lib.intaglio_bam_barcodes.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_char_p, c_i64_p, ctypes.c_int32, ctypes.c_char_p,
    ]
    lib.intaglio_bam_barcodes.restype = ctypes.c_int64

    lib.intaglio_shard_gc_and_bin_counts.argtypes = [
        c_i32_p, ctypes.c_int64, c_u8_p, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_i64_p, c_f64_p,
    ]
    lib.intaglio_shard_gc_and_bin_counts.restype = ctypes.c_int64

    if hasattr(lib, "intaglio_count_kmers"):
        lib.intaglio_count_kmers.argtypes = [c_u8_p, c_i64_p, c_i32_p, c_i64_p, c_i64_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32]
        lib.intaglio_count_kmers.restype = None
        lib.intaglio_sum_kmers.argtypes = [c_u8_p, c_i64_p, c_i64_p, c_i64_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32]
        lib.intaglio_sum_kmers.restype = None
        lib.intaglio_count_lengths.argtypes = [c_i32_p, c_i32_p, c_i32_p, c_u8_p, c_i64_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        lib.intaglio_count_lengths.restype = None

    lib.intaglio_count_tn5_bias_chrom.argtypes = [
        c_i32_p, ctypes.c_int64, c_u8_p, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
    ]
    lib.intaglio_count_tn5_bias_chrom.restype = ctypes.c_int64

    if hasattr(lib, "intaglio_score_tn5_track_chrom"):
        lib.intaglio_score_tn5_track_chrom.argtypes = [
            c_u8_p, ctypes.c_int64,
            c_i64_p, c_i64_p, ctypes.c_int32,
            c_f32_p, c_f32_p, ctypes.c_int32,
            c_f32_p,
        ]
        lib.intaglio_score_tn5_track_chrom.restype = None

    if hasattr(lib, "intaglio_csr_to_csc_u8"):
        lib.intaglio_csr_to_csc_u8.argtypes = [
            c_i64_p, c_i32_p, c_u8_p,
            ctypes.c_int32, ctypes.c_int32,
            c_i64_p, c_i32_p, c_u8_p,
        ]
        lib.intaglio_csr_to_csc_u8.restype = None
        if hasattr(lib, "intaglio_bgzf_read_events"):
            lib.intaglio_bgzf_read_events.argtypes = [
                ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32,
                ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int64),
                ctypes.c_size_t, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
                ctypes.c_char_p,
            ]
            lib.intaglio_bgzf_read_events.restype = ctypes.c_void_p
            lib.intaglio_bgzf_bin_events.argtypes = [
                ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int64), ctypes.c_char_p,
            ]
            lib.intaglio_bgzf_bin_events.restype = ctypes.c_int32
            lib.intaglio_bgzf_copy_events.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
            ]
            lib.intaglio_bgzf_copy_events.restype = None
            if hasattr(lib, "intaglio_bgzf_copy_events_f32"):
                lib.intaglio_bgzf_copy_events_f32.argtypes = [
                    ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
                ]
                lib.intaglio_bgzf_copy_events_f32.restype = None
            lib.intaglio_bgzf_free_events.argtypes = [ctypes.c_void_p]
            lib.intaglio_bgzf_free_events.restype = None

    if hasattr(lib, "intaglio_dedup_frags_inplace"):
        lib.intaglio_dedup_frags_inplace.argtypes = [c_i32_p, ctypes.c_int64]
        lib.intaglio_dedup_frags_inplace.restype = ctypes.c_int64

    if hasattr(lib, "intaglio_give_back_memory"):
        lib.intaglio_give_back_memory.argtypes, lib.intaglio_give_back_memory.restype = [], None
    if hasattr(lib, "intaglio_copies_within"):
        lib.intaglio_copies_within.argtypes = [c_u8_p, c_i64_p, c_i64_p, c_f64_p, ctypes.c_int64, ctypes.c_int32]
        lib.intaglio_copies_within.restype = None

    lib.intaglio_rivera_walther_scan.argtypes = [
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        ctypes.c_int32, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_int32,
        ctypes.c_int32,
        c_i32_p, c_i32_p, c_f64_p, c_f64_p,
    ]
    lib.intaglio_rivera_walther_scan.restype = ctypes.c_int32

    lib.intaglio_footprint_sites_chrom.argtypes = [
        c_i32_p, ctypes.c_int64,
        c_i32_p, c_i32_p, c_i32_p, ctypes.c_int64,
        c_i32_p, c_i32_p, c_f32_p, c_f32_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_f64_p, c_f64_p, c_i32_p, c_i32_p, c_i32_p, c_i32_p,
    ]
    lib.intaglio_footprint_sites_chrom.restype = None

    lib.intaglio_scan_pwm_one.argtypes = [
        c_i8_p, c_i32_p, ctypes.c_int64,
        c_f32_p, c_f32_p, ctypes.c_int32, ctypes.c_float, ctypes.c_int32,
        c_i32_p, c_f32_p, c_i8_p,
    ]
    lib.intaglio_scan_pwm_one.restype = ctypes.c_int32

    if hasattr(lib, "intaglio_nfr_partition_sites"):
        lib.intaglio_nfr_partition_sites.argtypes = [
            c_i8_p, ctypes.c_int64,
            c_i32_p, ctypes.c_int32,
            c_f32_p, c_f32_p, ctypes.c_int32, ctypes.c_int32,
            c_f64_p,
        ]
        lib.intaglio_nfr_partition_sites.restype = None

    if hasattr(lib, "intaglio_link_chr_alltrans"):
        lib.intaglio_link_chr_alltrans.argtypes = [
            c_i64_p, c_i32_p,
            c_i32_p, ctypes.c_int32,
            c_i32_p, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32,
            c_f64_p, c_f64_p, c_f64_p,
            c_f64_p, c_f64_p, ctypes.c_int32,
            c_f64_p, c_f64_p, ctypes.c_double,
            c_i32_p, c_i32_p, c_i32_p, c_i32_p,
            c_f64_p, c_f64_p, c_f64_p,
            c_f64_p, c_f64_p, c_i32_p,
            c_f64_p, c_f64_p, c_i64_p,
        ]
        lib.intaglio_link_chr_alltrans.restype = None

    if hasattr(lib, "intaglio_bh_and_grenander_f32"):
        lib.intaglio_bh_and_grenander_f32.argtypes = [
            c_f32_p, c_f32_p, c_f32_p,
            ctypes.c_int64, ctypes.c_double, ctypes.c_double,
            c_f32_p, c_f32_p, c_i32_p,
        ]
        lib.intaglio_bh_and_grenander_f32.restype = ctypes.c_int32

    if hasattr(lib, "intaglio_aligner_build_index"):
        c_vp = ctypes.c_void_p
        c_cp = ctypes.c_char_p
        c_i32 = ctypes.c_int32
        c_i64 = ctypes.c_int64
        lib.intaglio_aligner_free_str.argtypes = [c_vp]
        lib.intaglio_aligner_free_str.restype = None
        lib.intaglio_aligner_build_index.argtypes = [c_cp, c_cp, c_i32, c_i32, c_cp]
        lib.intaglio_aligner_build_index.restype = c_vp
        lib.intaglio_aligner_inspect_index.argtypes = [c_cp, c_cp]
        lib.intaglio_aligner_inspect_index.restype = c_vp
        lib.intaglio_aligner_detect_roles.argtypes = [c_cp, c_cp, c_i32, c_cp, c_cp, c_i32, c_cp]
        lib.intaglio_aligner_detect_roles.restype = c_vp
        lib.intaglio_aligner_detect_chemistry.argtypes = [c_cp, c_i32, c_cp, c_cp, c_i32, c_i32, c_cp]
        lib.intaglio_aligner_detect_chemistry.restype = c_vp
        lib.intaglio_aligner_leaf_gc.argtypes = [c_cp, c_i32, c_i64_p, c_i64, c_i32, c_f32_p, c_cp]
        lib.intaglio_aligner_leaf_gc.restype = c_i32
        lib.intaglio_aligner_run.argtypes = [
            c_cp, c_cp, c_i32, c_cp, c_i32, c_cp, c_i32, c_cp, c_cp,
            c_cp, c_cp, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
            c_i64_p, c_cp,
        ]
        lib.intaglio_aligner_run.restype = c_vp

    if hasattr(lib, "intaglio_aj2_block_eigs"):
        vp = ctypes.c_void_p
        ci = ctypes.c_int32
        cl = ctypes.c_int64
        cd = ctypes.c_double
        _aj2_map = [
            ("intaglio_aj2_content", [ci, vp, vp, vp, vp, vp], None),
            ("intaglio_aj2_odds", [ci, cd, vp, vp], None),
            ("intaglio_aj2_poisson", [ci, ci, ci, ci, vp, vp, vp, vp, vp, vp], None),
            ("intaglio_aj2_transfer", [ci, ci, ci, ci, vp, vp, vp, vp, vp], None),
            ("intaglio_aj2_block_eigs", [ci, ci, ci, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp], ci),
            ("intaglio_aj2_block_eigs_from_dots", [ci, ci, ci, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp], ci),
            ("intaglio_aj2_bp_pairs", [ci, vp, vp, vp, vp], ci),
            ("intaglio_aj2_factors", [ci, ci, vp, vp, vp, vp, vp, vp], ci),
            ("intaglio_aj2_units", [ci, vp, vp], None),
            ("intaglio_aj2_multiply", [ci, ci, vp, vp, vp, vp, vp], None),
            ("intaglio_aj2_many", [ci, ci, ci, vp, vp, vp, vp, vp, vp, vp], None),
            ("intaglio_aj2_threads", [], ci),
            ("intaglio_aj2_refresh", [ci, ci, ci, vp, vp, vp, vp, vp, vp, vp], cl),
            ("intaglio_aj2_m24", [ci, vp, vp, vp, vp], None),
            ("intaglio_aj2_rowweight", [ci, vp, vp, vp, vp, vp], None),
            ("intaglio_aj2_transpose", [ci, ci, vp, vp, vp, vp, vp, vp], None),
            ("intaglio_aj2_rowsums", [ci, vp, vp, vp, vp, vp, vp], None),
            ("intaglio_aj2_col_stats", [ci, ci, vp, vp, vp, vp, vp, vp], None),
            ("intaglio_aj2_compact", [ci, ci, ci, ci, vp, vp, vp, vp, vp, vp, vp], None),
            ("intaglio_aj2_build_stripes", [ci, ci, ci, ci, vp, vp, vp], None),
            ("intaglio_aj2_compact_striped", [ci, ci, ci, ci, ci, vp, vp, vp, vp, vp, vp, vp], None),
            ("intaglio_aj2_admit_moments", [ci, ci, ci, vp, vp, vp, vp, vp], ci),
            ("intaglio_aj2_admit_assign", [ci, ci, ci, vp, vp, vp, vp, vp, vp, vp, vp], ci),
            ("intaglio_aj2_forest_cert", [ci, ci, vp, vp, vp, vp, vp, vp], ci),
            ("intaglio_aj2_row_hashes", [ci, vp, vp, vp, vp], None),
            ("intaglio_aj2_opk_pass1", [ci, ci, ci, ci, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp], None),
            ("intaglio_aj2_opk_pass2", [ci, ci, vp, vp, vp, vp, vp, vp, vp, vp, vp], None),
            ("intaglio_aj2_opk_stats", [ci, ci, ci, vp, vp, vp, vp, vp, vp, vp, vp, vp], None),
            ("intaglio_aj2_opk_loo_stream", [ci, ci, ci, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp], ci),
            ("intaglio_aj2_opk_proj_q16", [ci, ci, ci, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp], ci),
            ("intaglio_aj2_opk_transform_q16", [ci, ci, ci, vp, vp, vp, vp, vp, vp, vp], ci),
            ("intaglio_aj2_submatrix_count", [ci, vp, vp, vp, vp, vp], None),
            ("intaglio_aj2_submatrix_fill", [ci, vp, vp, vp, vp, vp, ci, vp, vp, vp], None),
        ]
        for fname, argt, rest in _aj2_map:
            fn = getattr(lib, fname)
            fn.argtypes = argt
            fn.restype = rest


def _try_load(path: Path) -> Optional[ctypes.CDLL]:
    if not path.exists():
        return None
    try:
        lib = ctypes.CDLL(str(path))
        _configure_signatures(lib)
        return lib
    except OSError:
        return None


def get_native_lib(compile_if_missing: bool = True) -> Optional[ctypes.CDLL]:
    """Load libintaglio_core.{so,dylib}, compiling on demand into a user cache directory if absent."""
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    here = Path(__file__).resolve().parent
    for fname in ("libintaglio_core.so", "libintaglio_core.dylib"):
        lib = _try_load(here / fname)
        if lib is not None:
            _LIB = lib
            return _LIB
    cpp_path = here / "csrc" / "intaglio_core.cpp"
    hpp_path = here / "csrc" / "intaglio_aj2.hpp"
    if compile_if_missing and cpp_path.exists():
        import platform as _plat
        cxx_probe = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or ""
        cxx_ver = ""
        if cxx_probe:
            try:
                cxx_ver = subprocess.check_output([cxx_probe, "--version"], text=True, stderr=subprocess.STDOUT)[:200]
            except Exception:
                cxx_ver = cxx_probe
        h_obj = hashlib.sha256()
        h_obj.update(cpp_path.read_bytes())
        for hdr_p in sorted((here / "csrc").glob("*.hpp")):
            h_obj.update(hdr_p.name.encode("utf-8"))
            h_obj.update(hdr_p.read_bytes())
        h_obj.update(f"{_plat.machine()}|{_plat.system()}|{sys.implementation.cache_tag}|{cxx_ver}".encode("utf-8", errors="ignore"))
        src_hash = h_obj.hexdigest()[:16]
        import warnings
        uid = os.getuid() if hasattr(os, "getuid") else 0
        default_cache = Path.home() / ".cache" / "intaglio"
        cache_dir = Path(os.environ.get("INTAGLIO_CACHE_DIR", default_cache))
        cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(cache_dir, 0o700)
        except OSError:
            pass
        safe_cache = True
        if hasattr(os, "getuid"):
            st = os.stat(cache_dir)
            if st.st_uid != uid or (st.st_mode & 0o022):
                safe_cache = False
        ext = ".dylib" if (sys.platform == "darwin" or _plat.system() == "Darwin") else ".so"
        cached_so = cache_dir / f"libintaglio_core_{src_hash}{ext}"
        lib = _try_load(cached_so) if safe_cache else None
        if lib is None and safe_cache:
            cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
            if cxx:
                tmp_so = cache_dir / f".libintaglio_core_{src_hash}_{os.getpid()}{ext}"
                # Try OpenMP first; on macOS Apple Clang (no built-in -fopenmp), cleanly fall back to serial C++20
                inc_dir = str(here / "csrc")
                flag_sets = [
                    ["-O3", "-ffp-contract=off", "-std=c++20", "-fopenmp", "-shared", "-fPIC", f"-I{inc_dir}"],
                    ["-O3", "-std=c++20", "-fopenmp", "-shared", "-fPIC", f"-I{inc_dir}"],
                    ["-O3", "-ffp-contract=off", "-std=c++20", "-shared", "-fPIC", f"-I{inc_dir}"],
                    ["-O3", "-std=c++20", "-shared", "-fPIC", f"-I{inc_dir}"],
                ]
                built = False
                last_rc = 1
                for flags in flag_sets:
                    cmd = [cxx, *flags, str(cpp_path), "-lz", "-o", str(tmp_so)]
                    res = subprocess.run(cmd, capture_output=True)
                    last_rc = res.returncode
                    if res.returncode == 0:
                        os.replace(tmp_so, cached_so)
                        lib = _try_load(cached_so)
                        built = (lib is not None)
                        if built:
                            break
                if not built:
                    if tmp_so.exists():
                        tmp_so.unlink(missing_ok=True)
                    warnings.warn(
                        f"INTAGLIO native C++20 build failed ({cxx}, exit {last_rc}); non-embedding modules will use pure-Python fallbacks; fit_embedding() requires the compiled C++20 core.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            else:
                warnings.warn(
                    "No C++20 compiler (g++/clang++) found on PATH; INTAGLIO non-embedding modules will use pure-Python fallbacks; fit_embedding() requires the compiled C++20 core.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        _LIB = lib
    return _LIB
