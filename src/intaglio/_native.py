"""Native C++20/OpenMP library bindings for INTAGLIO with automatic compilation and pure-Python fallback."""
from __future__ import annotations

import ctypes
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

    lib.intaglio_shard_gc_and_bin_counts.argtypes = [
        c_i32_p, ctypes.c_int64, c_u8_p, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_i64_p, c_f64_p,
    ]
    lib.intaglio_shard_gc_and_bin_counts.restype = ctypes.c_int64

    lib.intaglio_count_tn5_bias_chrom.argtypes = [
        c_i32_p, ctypes.c_int64, c_u8_p, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
    ]
    lib.intaglio_count_tn5_bias_chrom.restype = ctypes.c_int64

    lib.intaglio_hollow_spmm.argtypes = [
        c_i64_p, c_i32_p, c_f32_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_f32_p, c_f32_p, c_f32_p,
        ctypes.c_int32, ctypes.c_uint64,
        c_f32_p, c_f32_p,
    ]
    lib.intaglio_hollow_spmm.restype = None

    if hasattr(lib, "intaglio_local_band_cov"):
        lib.intaglio_local_band_cov.argtypes = [
            c_i64_p, c_i32_p, c_f32_p, c_f64_p,
            ctypes.c_int32, ctypes.c_int32,
            c_i64_p, c_i32_p, ctypes.c_int64,
            c_f64_p,
        ]
        lib.intaglio_local_band_cov.restype = None

    if hasattr(lib, "intaglio_sparse_br_spmm"):
        lib.intaglio_sparse_br_spmm.argtypes = [
            c_i64_p, c_i32_p, c_f32_p,
            ctypes.POINTER(ctypes.c_uint64),
            c_f64_p, c_i32_p, c_f64_p, c_f64_p,
            ctypes.c_int32, ctypes.c_int32,
            ctypes.c_uint64, c_f64_p,
        ]
        lib.intaglio_sparse_br_spmm.restype = None

    if hasattr(lib, "intaglio_hollow_spmm_csr_csc"):
        lib.intaglio_hollow_spmm_csr_csc.argtypes = [
            c_i64_p, c_i32_p, ctypes.c_void_p,
            c_i64_p, c_i32_p, ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            c_f32_p, c_f32_p, c_f32_p,
            c_f32_p, c_f32_p,
        ]
        lib.intaglio_hollow_spmm_csr_csc.restype = None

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
            lib.intaglio_bgzf_free_events.argtypes = [ctypes.c_void_p]
            lib.intaglio_bgzf_free_events.restype = None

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
    if compile_if_missing and cpp_path.exists():
        src_hash = hashlib.sha256(cpp_path.read_bytes()).hexdigest()[:16]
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
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        cached_so = cache_dir / f"libintaglio_core_{src_hash}{ext}"
        lib = _try_load(cached_so) if safe_cache else None
        if lib is None and safe_cache:
            cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
            if cxx:
                tmp_so = cache_dir / f".libintaglio_core_{src_hash}_{os.getpid()}{ext}"
                # Try OpenMP first; on macOS Apple Clang (no built-in -fopenmp), cleanly fall back to serial C++20
                flag_sets = [
                    ["-O3", "-std=c++20", "-fopenmp", "-shared", "-fPIC"],
                    ["-O3", "-std=c++20", "-shared", "-fPIC"],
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
                        f"INTAGLIO native C++20 build failed ({cxx}, exit {last_rc}); falling back to pure Python/NumPy.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            else:
                warnings.warn(
                    "No C++20 compiler (g++/clang++) found on PATH; INTAGLIO falling back to pure Python/NumPy.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        _LIB = lib
    return _LIB
