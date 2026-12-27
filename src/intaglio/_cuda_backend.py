"""Optional zero-dependency CUDA GPU acceleration backend for INTAGLIO's conditional spectral core.

Calls NVIDIA's ``libcuda.so.1`` (Linux) / ``nvcuda.dll`` (Windows) Driver API directly via
Python ``ctypes`` and loads the bundled precompiled multi-architecture ``--fmad=false`` fatbin
(``csrc/intaglio_cuda.fatbin.gz``, covering ``sm_75/80/86/89/90/100/120`` plus ``compute_75``
PTX forward compatibility). Requires zero external Python GPU packages (no CuPy, no PyTorch,
no NVRTC) and preserves any caller-active CUDA context via ``cuCtxPushCurrent_v2`` /
``cuCtxPopCurrent_v2``.
"""
from __future__ import annotations

import atexit
from contextlib import ExitStack, contextmanager
import ctypes as ct
import gzip
import math
import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

_CUDA_SOURCE_CACHE: Optional[str] = None
_FATBIN_CACHE: Optional[bytes] = None
_MODULE_CACHE: Dict[Tuple[int, int, int, int], Tuple[ct.c_void_p, Dict[str, ct.c_void_p]]] = {}
_CACHE_LOCK = threading.RLock()
_DRIVER: Optional["_CudaDriver"] = None
_DRIVER_PID = -1
_VALID_DEVICES = ("auto", "cpu", "cuda")


def validate_device(device: str) -> str:
    if not isinstance(device, str) or device not in _VALID_DEVICES:
        raise ValueError(f"Unsupported device {device!r}; expected one of {_VALID_DEVICES}.")
    return device


def _cuda_source() -> str:
    """Return the bundled pure-ASCII CUDA kernel source text."""
    global _CUDA_SOURCE_CACHE
    with _CACHE_LOCK:
        if _CUDA_SOURCE_CACHE is None:
            cu_path = Path(__file__).with_name("csrc") / "intaglio_cuda.cu"
            _CUDA_SOURCE_CACHE = cu_path.read_text(encoding="ascii")
        return _CUDA_SOURCE_CACHE


def _fatbin_bytes() -> bytes:
    """Decompress and cache the bundled multi-architecture CUDA fatbin."""
    global _FATBIN_CACHE
    with _CACHE_LOCK:
        if _FATBIN_CACHE is None:
            fb_path = Path(__file__).with_name("csrc") / "intaglio_cuda.fatbin.gz"
            raw = gzip.decompress(fb_path.read_bytes())
            if len(raw) < 16 or raw[:4] != b"\x50\xed\x55\xba":
                raise RuntimeError("Bundled CUDA fatbin header is invalid.")
            _FATBIN_CACHE = raw
        return _FATBIN_CACHE


class _CudaDriver:
    """Minimal ctypes binding to NVIDIA's CUDA Driver API (libcuda.so.1 / nvcuda.dll)."""

    _SIGNATURES: Tuple[Tuple[str, List[Any]], ...] = (
        ("cuInit", [ct.c_uint]),
        ("cuDeviceGetCount", [ct.POINTER(ct.c_int)]),
        ("cuDeviceGet", [ct.POINTER(ct.c_int), ct.c_int]),
        ("cuDevicePrimaryCtxRetain", [ct.POINTER(ct.c_void_p), ct.c_int]),
        ("cuDevicePrimaryCtxGetState", [ct.c_int, ct.POINTER(ct.c_uint), ct.POINTER(ct.c_int)]),
        ("cuDevicePrimaryCtxRelease_v2", [ct.c_int]),
        ("cuCtxGetCurrent", [ct.POINTER(ct.c_void_p)]),
        ("cuCtxPushCurrent_v2", [ct.c_void_p]),
        ("cuCtxPopCurrent_v2", [ct.POINTER(ct.c_void_p)]),
        ("cuCtxGetDevice", [ct.POINTER(ct.c_int)]),
        ("cuCtxSynchronize", []),
        ("cuMemGetInfo_v2", [ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t)]),
        ("cuMemAlloc_v2", [ct.POINTER(ct.c_uint64), ct.c_size_t]),
        ("cuMemFree_v2", [ct.c_uint64]),
        ("cuMemcpyHtoD_v2", [ct.c_uint64, ct.c_void_p, ct.c_size_t]),
        ("cuMemcpyDtoH_v2", [ct.c_void_p, ct.c_uint64, ct.c_size_t]),
        ("cuMemcpyDtoD_v2", [ct.c_uint64, ct.c_uint64, ct.c_size_t]),
        ("cuMemsetD8_v2", [ct.c_uint64, ct.c_ubyte, ct.c_size_t]),
        ("cuModuleLoadData", [ct.POINTER(ct.c_void_p), ct.c_void_p]),
        ("cuModuleUnload", [ct.c_void_p]),
        ("cuModuleGetFunction", [ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_char_p]),
        (
            "cuLaunchKernel",
            [
                ct.c_void_p,
                ct.c_uint, ct.c_uint, ct.c_uint,
                ct.c_uint, ct.c_uint, ct.c_uint,
                ct.c_uint, ct.c_void_p,
                ct.POINTER(ct.c_void_p), ct.c_void_p,
            ],
        ),
        ("cuGetErrorName", [ct.c_int, ct.POINTER(ct.c_char_p)]),
        ("cuGetErrorString", [ct.c_int, ct.POINTER(ct.c_char_p)]),
    )

    def __init__(self) -> None:
        if sys.platform == "win32":
            lib = ct.WinDLL("nvcuda.dll")
        else:
            lib = None
            for name in ("libcuda.so.1", "libcuda.so"):
                try:
                    lib = ct.CDLL(name)
                    break
                except OSError:
                    continue
            if lib is None:
                raise OSError("NVIDIA CUDA driver library (libcuda.so.1) not found.")
        self.lib = lib
        for nm, argtypes in self._SIGNATURES:
            fn = getattr(lib, nm)
            fn.argtypes = argtypes
            fn.restype = ct.c_int
            setattr(self, nm, fn)
        # Optional CUDA 12.0+ unique context identifier (gracefully 0 on CUDA 11 drivers)
        fn_cid = getattr(lib, "cuCtxGetId", None)
        if fn_cid is not None:
            fn_cid.argtypes = [ct.c_void_p, ct.POINTER(ct.c_uint64)]
            fn_cid.restype = ct.c_int
        self.cuCtxGetId = fn_cid
        self.check(self.cuInit(0), "cuInit")
        self._pid: int = os.getpid()
        self._retained: Dict[int, ct.c_void_p] = {}
        self._alloc_bytes: Dict[int, int] = {}
        self.cur_vram_bytes: int = 0
        self.peak_vram_bytes: int = 0

    def check(self, rc: int, where: str = "") -> None:
        if rc != 0:
            en = ct.c_char_p()
            es = ct.c_char_p()
            self.cuGetErrorName(rc, ct.byref(en))
            self.cuGetErrorString(rc, ct.byref(es))
            nm = en.value.decode("ascii", "replace") if en.value else str(rc)
            msg = es.value.decode("ascii", "replace") if es.value else ""
            raise RuntimeError(f"CUDA driver error in {where}: {nm} ({rc}) {msg}")

    def device_count(self) -> int:
        cnt = ct.c_int(0)
        self.check(self.cuDeviceGetCount(ct.byref(cnt)), "cuDeviceGetCount")
        return int(cnt.value)

    def ctx_id(self, ctx_ptr: int) -> int:
        """Return CUDA 12.0+ monotonically unique context ID, or 0 if unavailable."""
        if self.cuCtxGetId is None or not ctx_ptr:
            return 0
        cid = ct.c_uint64(0)
        if self.cuCtxGetId(ct.c_void_p(ctx_ptr), ct.byref(cid)) == 0:
            return int(cid.value)
        return 0

    def _is_primary_active(self, dev_id: int) -> bool:
        dev = ct.c_int(0)
        if self.cuDeviceGet(ct.byref(dev), dev_id) != 0:
            return False
        flags = ct.c_uint(0)
        active = ct.c_int(0)
        return self.cuDevicePrimaryCtxGetState(dev, ct.byref(flags), ct.byref(active)) == 0 and active.value != 0

    def _get_or_retain_primary(self, dev_id: int) -> ct.c_void_p:
        with _CACHE_LOCK:
            pctx = self._retained.get(dev_id)
            if pctx is not None:
                if self._is_primary_active(dev_id):
                    return pctx
                # Primary context was reset externally (e.g. cuDevicePrimaryCtxReset_v2 / cudaDeviceReset);
                # evict stale retained handle and any cached modules before re-retaining cleanly.
                dead_ptr = int(pctx.value or 0)
                self._retained.pop(dev_id, None)
                pid = os.getpid()
                for k in [k for k in list(_MODULE_CACHE) if k[0] == pid and k[1] == dev_id and k[2] == dead_ptr]:
                    _MODULE_CACHE.pop(k, None)
            dev = ct.c_int(0)
            self.check(self.cuDeviceGet(ct.byref(dev), dev_id), "cuDeviceGet")
            ctx = ct.c_void_p()
            self.check(self.cuDevicePrimaryCtxRetain(ct.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
            self._retained[dev_id] = ctx
            return ctx

    @contextmanager
    def ctx_scope(self, dev_id: int = 0, target_ctx: Optional[int] = None) -> Iterator[Tuple[int, int]]:
        """Non-destructively activate a CUDA context, preserving any caller-active context."""
        cur = ct.c_void_p()
        self.check(self.cuCtxGetCurrent(ct.byref(cur)), "cuCtxGetCurrent")
        cur_val = int(cur.value or 0)
        if target_ctx is not None:
            if cur_val == target_ctx:
                cur_dev = ct.c_int(dev_id)
                self.cuCtxGetDevice(ct.byref(cur_dev))
                yield int(cur_dev.value), cur_val
                return
            self.check(self.cuCtxPushCurrent_v2(ct.c_void_p(target_ctx)), "cuCtxPushCurrent_v2")
            try:
                cur_dev = ct.c_int(dev_id)
                self.cuCtxGetDevice(ct.byref(cur_dev))
                yield int(cur_dev.value), target_ctx
            finally:
                popped = ct.c_void_p()
                self.cuCtxPopCurrent_v2(ct.byref(popped))
            return
        if cur_val:
            cur_dev = ct.c_int(0)
            if self.cuCtxGetDevice(ct.byref(cur_dev)) == 0:
                yield int(cur_dev.value), cur_val
                return
        pctx = self._get_or_retain_primary(dev_id)
        self.check(self.cuCtxPushCurrent_v2(pctx), "cuCtxPushCurrent_v2")
        try:
            yield dev_id, int(pctx.value or 0)
        finally:
            popped = ct.c_void_p()
            self.cuCtxPopCurrent_v2(ct.byref(popped))

    def release_retained(self) -> None:
        """Unload modules on INTAGLIO-retained active primary contexts and release them on shutdown.

        Never touches foreign caller-owned ``CUcontext`` pointers (which may already have been
        destroyed before interpreter ``atexit``) and no-ops in forked child processes.
        """
        if os.getpid() != self._pid:
            return
        with _CACHE_LOCK:
            pid = self._pid
            retained_items = list(self._retained.items())
            active_retained_ptrs = {
                (int(dev_id), int(pctx.value or 0))
                for dev_id, pctx in retained_items
                if pctx.value and self._is_primary_active(dev_id)
            }
            for key in [k for k in list(_MODULE_CACHE) if k[0] == pid]:
                mod, _ = _MODULE_CACHE.pop(key)
                if (key[1], key[2]) in active_retained_ptrs:
                    try:
                        with self.ctx_scope(key[1], target_ctx=key[2]):
                            self.cuModuleUnload(mod)
                    except Exception:
                        pass
            for dev_id, _ in retained_items:
                self._retained.pop(dev_id, None)
                try:
                    if self._is_primary_active(dev_id):
                        dev = ct.c_int(0)
                        if self.cuDeviceGet(ct.byref(dev), dev_id) == 0:
                            self.cuDevicePrimaryCtxRelease_v2(dev)
                except Exception:
                    pass

    def mem_info(self, target_ctx: Optional[int] = None) -> Tuple[int, int]:
        with self.ctx_scope(0, target_ctx=target_ctx):
            free_b, tot_b = ct.c_size_t(0), ct.c_size_t(0)
            self.check(self.cuMemGetInfo_v2(ct.byref(free_b), ct.byref(tot_b)), "cuMemGetInfo_v2")
            return int(free_b.value), int(tot_b.value)

    def alloc(self, nbytes: int, target_ctx: Optional[int] = None) -> int:
        if nbytes <= 0:
            return 0
        with self.ctx_scope(0, target_ctx=target_ctx):
            ptr = ct.c_uint64(0)
            self.check(self.cuMemAlloc_v2(ct.byref(ptr), nbytes), f"cuMemAlloc_v2({nbytes})")
            p_int = int(ptr.value)
            with _CACHE_LOCK:
                self._alloc_bytes[p_int] = int(nbytes)
                self.cur_vram_bytes += int(nbytes)
                if self.cur_vram_bytes > self.peak_vram_bytes:
                    self.peak_vram_bytes = self.cur_vram_bytes
            return p_int

    def free(self, ptr: int, target_ctx: Optional[int] = None) -> None:
        if not ptr or os.getpid() != self._pid:
            return
        with _CACHE_LOCK:
            nb = self._alloc_bytes.pop(int(ptr), 0)
            self.cur_vram_bytes = max(0, self.cur_vram_bytes - nb)
        try:
            with self.ctx_scope(0, target_ctx=target_ctx):
                self.cuMemFree_v2(ptr)
        except Exception:
            pass

    def htod(self, dst: int, arr: np.ndarray, target_ctx: Optional[int] = None) -> None:
        if arr.nbytes:
            with self.ctx_scope(0, target_ctx=target_ctx):
                self.check(self.cuMemcpyHtoD_v2(dst, arr.ctypes.data, arr.nbytes), "cuMemcpyHtoD_v2")

    def dtoh(self, dst_arr: np.ndarray, src: int, target_ctx: Optional[int] = None) -> None:
        if dst_arr.nbytes:
            with self.ctx_scope(0, target_ctx=target_ctx):
                self.check(self.cuMemcpyDtoH_v2(dst_arr.ctypes.data, src, dst_arr.nbytes), "cuMemcpyDtoH_v2")

    def dtod(self, dst: int, src: int, nbytes: int, target_ctx: Optional[int] = None) -> None:
        if nbytes:
            with self.ctx_scope(0, target_ctx=target_ctx):
                self.check(self.cuMemcpyDtoD_v2(dst, src, nbytes), "cuMemcpyDtoD_v2")

    def memset0(self, dst: int, nbytes: int, target_ctx: Optional[int] = None) -> None:
        if nbytes:
            with self.ctx_scope(0, target_ctx=target_ctx):
                self.check(self.cuMemsetD8_v2(dst, 0, nbytes), "cuMemsetD8_v2")

    def synchronize(self, target_ctx: Optional[int] = None) -> None:
        with self.ctx_scope(0, target_ctx=target_ctx):
            self.check(self.cuCtxSynchronize(), "cuCtxSynchronize")

    def launch(
        self,
        fn: ct.c_void_p,
        grid: Tuple[int, ...],
        block: Tuple[int, ...],
        args: Tuple[Any, ...],
        target_ctx: Optional[int] = None,
    ) -> None:
        gx = int(grid[0])
        gy = int(grid[1]) if len(grid) > 1 else 1
        gz = int(grid[2]) if len(grid) > 2 else 1
        bx = int(block[0])
        by = int(block[1]) if len(block) > 1 else 1
        bz = int(block[2]) if len(block) > 2 else 1
        cvals: List[Any] = []
        for a in args:
            if isinstance(a, _DevBuf):
                cvals.append(ct.c_uint64(a.ptr))
            elif isinstance(a, np.int32):
                cvals.append(ct.c_int32(int(a)))
            elif isinstance(a, np.int64):
                cvals.append(ct.c_int64(int(a)))
            elif isinstance(a, np.uint64):
                cvals.append(ct.c_uint64(int(a)))
            elif isinstance(a, int):
                cvals.append(ct.c_int32(a))
            else:
                raise TypeError(f"Unsupported CUDA kernel argument type: {type(a)}")
        ptrs = (ct.c_void_p * len(cvals))(*[ct.cast(ct.byref(v), ct.c_void_p) for v in cvals])
        with self.ctx_scope(0, target_ctx=target_ctx):
            self.check(self.cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, 0, None, ptrs, None), "cuLaunchKernel")


class _DevBuf:
    """RAII device buffer with immediate explicit ``cuMemFree_v2`` and context binding."""

    __slots__ = ("drv", "ctx_ptr", "ptr", "nbytes", "shape", "dtype", "_owned")

    def __init__(
        self,
        drv: _CudaDriver,
        ctx_ptr: int,
        ptr: int,
        nbytes: int,
        shape: Tuple[int, ...],
        dtype: np.dtype,
        owned: bool = True,
    ) -> None:
        self.drv = drv
        self.ctx_ptr = int(ctx_ptr)
        self.ptr = int(ptr)
        self.nbytes = int(nbytes)
        self.shape = shape
        self.dtype = np.dtype(dtype)
        self._owned = owned

    @classmethod
    def empty(cls, drv: _CudaDriver, ctx_ptr: int, shape: Any, dtype: Any) -> "_DevBuf":
        shp = (int(shape),) if isinstance(shape, (int, np.integer)) else tuple(int(s) for s in shape)
        dt = np.dtype(dtype)
        nb = int(math.prod(shp)) * dt.itemsize if shp else dt.itemsize
        return cls(drv, ctx_ptr, drv.alloc(nb, target_ctx=ctx_ptr), nb, shp, dt, owned=True)

    @classmethod
    def zeros(cls, drv: _CudaDriver, ctx_ptr: int, shape: Any, dtype: Any) -> "_DevBuf":
        b = cls.empty(drv, ctx_ptr, shape, dtype)
        try:
            b.drv.memset0(b.ptr, b.nbytes, target_ctx=ctx_ptr)
        except Exception:
            b.free()
            raise
        return b

    @classmethod
    def from_host(cls, drv: _CudaDriver, ctx_ptr: int, arr: np.ndarray) -> "_DevBuf":
        a = np.ascontiguousarray(arr)
        b = cls.empty(drv, ctx_ptr, a.shape, a.dtype)
        try:
            b.drv.htod(b.ptr, a, target_ctx=ctx_ptr)
        except Exception:
            b.free()
            raise
        return b

    def view_offset(self, elem_offset: int, new_shape: Tuple[int, ...]) -> "_DevBuf":
        off_bytes = int(elem_offset) * self.dtype.itemsize
        nb = int(math.prod(new_shape)) * self.dtype.itemsize
        return _DevBuf(self.drv, self.ctx_ptr, self.ptr + off_bytes if self.ptr else 0, nb, new_shape, self.dtype, owned=False)

    def copy(self) -> "_DevBuf":
        out = _DevBuf.empty(self.drv, self.ctx_ptr, self.shape, self.dtype)
        try:
            self.drv.dtod(out.ptr, self.ptr, self.nbytes, target_ctx=self.ctx_ptr)
        except Exception:
            out.free()
            raise
        return out

    def zero_prefix(self, n_elems: int) -> None:
        self.drv.memset0(self.ptr, int(n_elems) * self.dtype.itemsize, target_ctx=self.ctx_ptr)

    def get(self, shape: Optional[Tuple[int, ...]] = None) -> np.ndarray:
        shp = self.shape if shape is None else shape
        out = np.empty(shp, dtype=self.dtype)
        if out.nbytes:
            self.drv.dtoh(out, self.ptr, target_ctx=self.ctx_ptr)
        return out

    def free(self) -> None:
        if self._owned and self.ptr:
            p = self.ptr
            self.ptr = 0
            self.drv.free(p, target_ctx=self.ctx_ptr)

    def __del__(self) -> None:
        self.free()


def _get_cuda_driver() -> Optional[_CudaDriver]:
    """Load NVIDIA's CUDA driver library if an NVIDIA GPU is present; return None otherwise."""
    global _DRIVER, _DRIVER_PID
    pid = os.getpid()
    with _CACHE_LOCK:
        if _DRIVER is not None and _DRIVER_PID == pid:
            return _DRIVER
        try:
            drv = _CudaDriver()
            if drv.device_count() <= 0:
                return None
            _DRIVER = drv
            _DRIVER_PID = pid
            atexit.register(drv.release_retained)
            return drv
        except Exception:
            return None


# Backward-compatible internal alias for earlier unit tests.
def _import_cupy() -> Optional[_CudaDriver]:
    return _get_cuda_driver()


def _get_module(drv: _CudaDriver, dev_id: int, ctx_ptr: int) -> Tuple[ct.c_void_p, Dict[str, ct.c_void_p]]:
    pid = os.getpid()
    cid = drv.ctx_id(ctx_ptr) if isinstance(drv, _CudaDriver) else 0
    key = (pid, int(dev_id), int(ctx_ptr), int(cid))
    raw = _fatbin_bytes()
    with _CACHE_LOCK:
        hit = _MODULE_CACHE.get(key)
        if hit is not None:
            if isinstance(drv, _CudaDriver):
                probe = ct.c_void_p()
                try:
                    with drv.ctx_scope(dev_id, target_ctx=ctx_ptr):
                        if drv.cuModuleGetFunction(ct.byref(probe), hit[0], b"prefix") == 0:
                            return hit
                except Exception:
                    pass
                _MODULE_CACHE.pop(key, None)
            else:
                return hit
        buf = ct.create_string_buffer(raw, len(raw))
        mod = ct.c_void_p()
        with drv.ctx_scope(dev_id, target_ctx=ctx_ptr):
            drv.check(drv.cuModuleLoadData(ct.byref(mod), ct.cast(buf, ct.c_void_p)), "cuModuleLoadData")
        res: Tuple[ct.c_void_p, Dict[str, ct.c_void_p]] = (mod, {})
        _MODULE_CACHE[key] = res
        return res


def _word_layout(dim: int, max_count: int) -> Tuple[int, np.dtype]:
    if not (1 <= dim <= (1 << 31) - 1 and 1 <= max_count <= (1 << 24)):
        raise ValueError("Input exceeds bit-packed GPU tape envelope.")
    bits = int(dim - 1).bit_length()
    c_bits = int(max_count - 1).bit_length()
    return bits, np.dtype("u4" if (bits + c_bits) <= 32 else "u8")


def _row_segments(indptr: np.ndarray, window: int = 1 << 23):
    k = 0
    n = int(indptr.size) - 1
    while k < n:
        end = max(k + 1, int(np.searchsorted(indptr, int(indptr[k]) + window, side="right") - 1))
        yield k, end
        k = end


class CudaPackedTape:
    """Bit-packed CSR + CSC incidence tape resident in CUDA VRAM (int64 pointers, zero CuPy)."""

    def __init__(self, drv: _CudaDriver, lib: Any, X: sp.csr_matrix, max_count: int) -> None:
        from ._aj2_core import _csr_ptrs, _ptr

        self.drv = drv
        self.lib = lib
        self.n, self.p = X.shape
        self.nz = int(X.nnz)
        self.max_count = int(max_count)
        self._closed = False
        self.A = self.B = self.dev_r = self.dev_c = self.dev_d = self.row_w = self.col_w = None
        self.dev_id = 0
        self.ctx_ptr = 0
        try:
            self.bx, self.dx = _word_layout(self.p, self.max_count)
            self.by, self.dy = _word_layout(self.n, self.max_count)
            self.sx = "u4" if self.dx.itemsize == 4 else "u8"
            self.sy = "u4" if self.dy.itemsize == 4 else "u8"

            with drv.ctx_scope(0) as (dev_id, ctx_ptr):
                self.dev_id = dev_id
                self.ctx_ptr = ctx_ptr
                self.mod, self._funcs = _get_module(drv, dev_id, ctx_ptr)

                self.M = np.empty(self.p, dtype=np.float64)
                self.M2 = np.empty(self.p, dtype=np.float64)
                self.N = np.empty(self.n, dtype=np.float64)
                lib.intaglio_aj2_col_stats(self.n, self.p, *_csr_ptrs(X), *_ptr(self.M, self.M2, self.N))
                self.rp = np.ascontiguousarray(X.indptr, dtype=np.int64)
                ratio = np.divide(np.diff(self.rp), self.N, out=np.zeros(self.n, dtype=np.float64), where=self.N > 0.0)
                self.dev_r = _DevBuf.from_host(drv, ctx_ptr, self.rp)
                self.dev_d = _DevBuf.from_host(drv, ctx_ptr, ratio)
                self.A = _DevBuf.empty(drv, ctx_ptr, self.nz, self.dx)
                self.B = _DevBuf.empty(drv, ctx_ptr, self.nz, self.dy)

                with ExitStack() as enc_stack:
                    df = _DevBuf.zeros(drv, ctx_ptr, self.p, np.int32)
                    enc_stack.callback(df.free)
                    bad = _DevBuf.zeros(drv, ctx_ptr, 1, np.uint64)
                    enc_stack.callback(bad.free)
                    enc = self.fn(f"encode_{self.sx}")
                    for s0, s1 in _row_segments(self.rp):
                        p0, p1 = int(self.rp[s0]), int(self.rp[s1])
                        if p1 > p0:
                            with ExitStack() as seg_stack:
                                d_ix = _DevBuf.from_host(drv, ctx_ptr, np.ascontiguousarray(X.indices[p0:p1], dtype=np.int32))
                                seg_stack.callback(d_ix.free)
                                d_da = _DevBuf.from_host(drv, ctx_ptr, np.ascontiguousarray(X.data[p0:p1], dtype=np.float32))
                                seg_stack.callback(d_da.free)
                                self._run_warp(
                                    enc, s1 - s0,
                                    np.int32(self.p), np.int32(self.bx), np.int64(p0),
                                    self.dev_r.view_offset(s0, (self.n + 1 - s0,)),
                                    d_ix, d_da, self.A, df, bad,
                                )
                                drv.synchronize(target_ctx=ctx_ptr)
                    if int(bad.get()[0]) != 0:
                        raise ValueError("Invalid CSR entry encountered during CUDA tape encoding.")
                    self.cp_host = np.r_[0, np.cumsum(df.get(), dtype=np.int64)]

                self.dev_c = _DevBuf.from_host(drv, ctx_ptr, self.cp_host)
                span_blocks = max(1, min((self.n + 31) // 32, (64 << 20) // max(1, self.p * 12)))
                with ExitStack() as pop_stack:
                    next_pos = self.dev_c.view_offset(0, (self.p,)).copy()
                    pop_stack.callback(next_pos.free)
                    maps = _DevBuf.empty(drv, ctx_ptr, span_blocks * self.p, np.uint32)
                    pop_stack.callback(maps.free)
                    pos = _DevBuf.empty(drv, ctx_ptr, span_blocks * self.p, np.int64)
                    pop_stack.callback(pos.free)
                    fn_mark = self.fn(f"mark_{self.sx}")
                    fn_prefix = self.fn("prefix")
                    fn_pop = self.fn(f"populate_{self.sx}_{self.sy}")
                    step_rows = 32 * span_blocks
                    for s0 in range(0, self.n, step_rows):
                        m = min(step_rows, self.n - s0)
                        blks = (m + 31) // 32
                        maps.zero_prefix(blks * self.p)
                        r_sub = self.dev_r.view_offset(s0, (self.n + 1 - s0,))
                        self._run_warp(fn_mark, m, np.int32(self.p), np.int32(self.bx), r_sub, self.A, maps)
                        drv.launch(
                            fn_prefix, ((self.p + 127) // 128,), (128,),
                            (np.int32(blks), np.int32(self.p), maps, pos, next_pos),
                            target_ctx=ctx_ptr,
                        )
                        self._run_warp(
                            fn_pop, m, np.int32(self.p), np.int32(self.bx), np.int32(self.by),
                            np.int32(s0), r_sub, self.A, maps, pos, self.B,
                        )
                    drv.synchronize(target_ctx=ctx_ptr)

                self.row_w = _DevBuf.from_host(drv, ctx_ptr, np.ones(self.n, dtype=np.float32))
                self.col_w = _DevBuf.from_host(drv, ctx_ptr, np.ones(self.p, dtype=np.float32))
        except Exception:
            self.close()
            raise

    def fn(self, name: str) -> ct.c_void_p:
        with _CACHE_LOCK:
            f = self._funcs.get(name)
            if f is None:
                f = ct.c_void_p()
                with self.drv.ctx_scope(self.dev_id, target_ctx=self.ctx_ptr):
                    self.drv.check(
                        self.drv.cuModuleGetFunction(ct.byref(f), self.mod, name.encode("ascii")),
                        f"cuModuleGetFunction({name})",
                    )
                self._funcs[name] = f
            return f

    def _run_warp(self, fn: ct.c_void_p, n: int, *args: Any) -> None:
        if n > 0:
            self.drv.launch(fn, ((n + 3) // 4,), (128,), (np.int32(n), *args), target_ctx=self.ctx_ptr)

    def _run_scalar(self, fn: ct.c_void_p, n: int, *args: Any) -> None:
        if n > 0:
            self.drv.launch(fn, ((n + 127) // 128,), (128,), (np.int32(n), *args), target_ctx=self.ctx_ptr)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for attr in ("A", "B", "dev_r", "dev_c", "dev_d", "row_w", "col_w"):
            buf = getattr(self, attr, None)
            if buf is not None:
                buf.free()
                setattr(self, attr, None)

    def set_weights(self, r: np.ndarray, c: np.ndarray) -> None:
        rw_new = _DevBuf.from_host(self.drv, self.ctx_ptr, np.ascontiguousarray(r, dtype=np.float32))
        try:
            cw_new = _DevBuf.from_host(self.drv, self.ctx_ptr, np.ascontiguousarray(c, dtype=np.float32))
        except Exception:
            rw_new.free()
            raise
        if self.row_w is not None:
            self.row_w.free()
        if self.col_w is not None:
            self.col_w.free()
        self.row_w, self.col_w = rw_new, cw_new

    def spmm_step(self, rev: bool, k: int, x_dev: _DevBuf, y_dev: _DevBuf) -> None:
        sfx = self.sy if rev else self.sx
        bits = self.by if rev else self.bx
        fn = self.fn(("right" if rev else "left") + f"{k}_{sfx}")
        n_out = self.p if rev else self.n
        ptr = self.dev_c if rev else self.dev_r
        tape = self.B if rev else self.A
        self._run_warp(fn, n_out, np.int32(bits), ptr, tape, self.dev_d, self.row_w, self.col_w, x_dev, y_dev)

    def extract_rows(self, rev: bool, sel: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sel32 = np.ascontiguousarray(sel, dtype=np.int32)
        indptr = self.cp_host if rev else self.rp
        rp_out = np.r_[0, np.cumsum(indptr[sel32 + 1] - indptr[sel32], dtype=np.int64)]
        tot = int(rp_out[-1])
        if sel32.size == 0 or tot == 0:
            return rp_out, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        with ExitStack() as stack:
            ri_dev = _DevBuf.empty(self.drv, self.ctx_ptr, tot, np.int32)
            stack.callback(ri_dev.free)
            rx_dev = _DevBuf.empty(self.drv, self.ctx_ptr, tot, np.float32)
            stack.callback(rx_dev.free)
            d_sel = _DevBuf.from_host(self.drv, self.ctx_ptr, sel32)
            stack.callback(d_sel.free)
            d_rp = _DevBuf.from_host(self.drv, self.ctx_ptr, rp_out)
            stack.callback(d_rp.free)
            sfx = self.sy if rev else self.sx
            bits = self.by if rev else self.bx
            fn = self.fn(f"extract_{'B' if rev else 'A'}_{sfx}")
            self.drv.launch(
                fn, (int(sel32.size),), (256,),
                (
                    np.int32(sel32.size), np.int32(bits),
                    self.dev_c if rev else self.dev_r,
                    self.B if rev else self.A,
                    self.dev_d, self.row_w, self.col_w,
                    d_sel, d_rp, ri_dev, rx_dev,
                ),
                target_ctx=self.ctx_ptr,
            )
            return rp_out, ri_dev.get(), rx_dev.get()


class CudaMatrixView:
    """Drop-in CSR/CSC matrix view backed by a ``CudaPackedTape`` (rev=False -> Y, rev=True -> C)."""

    def __init__(self, tape: CudaPackedTape, rev: bool) -> None:
        self.tape = tape
        self.rev = rev
        self.shape = (tape.p, tape.n) if rev else (tape.n, tape.p)
        self.nnz = tape.nz
        self.indptr = tape.cp_host if rev else tape.rp
        self.sfx = tape.sy if rev else tape.sx
        self.bits = tape.by if rev else tape.bx
        self.tag = ("_B_" if rev else "_A_") + self.sfx

    def _args(self):
        return (
            np.int32(self.bits),
            self.tape.dev_c if self.rev else self.tape.dev_r,
            self.tape.B if self.rev else self.tape.A,
            self.tape.dev_d, self.tape.row_w, self.tape.col_w,
        )

    def set_weights(self, r: np.ndarray, c: np.ndarray) -> None:
        if self.rev:
            self.tape.set_weights(c, r)
        else:
            self.tape.set_weights(r, c)

    def measures(self, pairs: bool = False) -> Tuple[np.ndarray, ...]:
        drv, ctx_ptr = self.tape.drv, self.tape.ctx_ptr
        n = self.shape[0]
        with ExitStack() as stack:
            m2 = _DevBuf.empty(drv, ctx_ptr, n, np.float64)
            stack.callback(m2.free)
            m4 = _DevBuf.empty(drv, ctx_ptr, n, np.float64)
            stack.callback(m4.free)
            pr = None
            if pairs:
                pr = _DevBuf.empty(drv, ctx_ptr, n, np.float64)
                stack.callback(pr.free)
            self.tape._run_scalar(
                self.tape.fn("moments" + self.tag), n, *self._args(), m2, m4, pr if pairs else np.uint64(0)
            )
            return (m2.get(), m4.get(), pr.get()) if pairs else (m2.get(), m4.get())

    def m24(self) -> Tuple[np.ndarray, np.ndarray]:
        m2, m4 = self.measures(pairs=False)
        return m2, m4

    def rowsums(self, w2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        drv, ctx_ptr = self.tape.drv, self.tape.ctx_ptr
        n = self.shape[0]
        with ExitStack() as stack:
            dw = _DevBuf.from_host(drv, ctx_ptr, np.ascontiguousarray(w2, dtype=np.float64))
            stack.callback(dw.free)
            u = _DevBuf.empty(drv, ctx_ptr, n, np.float64)
            stack.callback(u.free)
            v = _DevBuf.empty(drv, ctx_ptr, n, np.float64)
            stack.callback(v.free)
            self.tape._run_warp(self.tape.fn("sums" + self.tag), n, *self._args(), dw, u, v)
            return u.get(), v.get()

    def mm_f64(self, R: np.ndarray) -> np.ndarray:
        drv, ctx_ptr = self.tape.drv, self.tape.ctx_ptr
        Rc = np.ascontiguousarray(R, dtype=np.float64)
        n, _ = self.shape
        w = int(Rc.shape[1])
        if w == 0:
            return np.empty((n, 0), dtype=np.float64)
        with ExitStack() as stack:
            dR = _DevBuf.from_host(drv, ctx_ptr, Rc)
            stack.callback(dR.free)
            out = _DevBuf.empty(drv, ctx_ptr, (n, w), np.float64)
            stack.callback(out.free)
            drv.launch(
                self.tape.fn("scaled" + self.tag),
                ((n + 7) // 8, (w + 15) // 16), (16, 8),
                (np.int32(n), *self._args(), np.int32(w), dR, out),
                target_ctx=ctx_ptr,
            )
            return out.get()

    def __matmul__(self, other: Any) -> Any:
        if not sp.isspmatrix_csr(other):
            return self.mm_f64(np.asarray(other, dtype=np.float64))
        K = other
        if not (K.has_canonical_format and K.indptr.size == self.shape[1] + 1 and np.array_equal(K.indptr, np.arange(self.shape[1] + 1))):
            return sp.csr_matrix(self.mm_f64(K.toarray()))
        drv, ctx_ptr = self.tape.drv, self.tape.ctx_ptr
        n = self.shape[0]
        d = int(K.shape[1])
        with ExitStack() as stack:
            dg = _DevBuf.from_host(drv, ctx_ptr, np.ascontiguousarray(K.indices, dtype=np.int32))
            stack.callback(dg.free)
            dv = _DevBuf.from_host(drv, ctx_ptr, np.ascontiguousarray(K.data, dtype=np.float64))
            stack.callback(dv.free)
            out = _DevBuf.zeros(drv, ctx_ptr, (n, d), np.float64)
            stack.callback(out.free)
            self.tape._run_scalar(self.tape.fn("grouped" + self.tag), n, *self._args(), np.int32(d), dg, dv, out)
            return sp.csr_matrix(out.get())

    def refresh(self, lib: Any, J: np.ndarray, H: np.ndarray, diag: np.ndarray, y: np.ndarray) -> None:
        from ._aj2_core import _ptr

        n, p = self.shape
        r = int(J.shape[1])
        eps = float(np.finfo(np.float64).eps)
        u = eps * (float(p) + 2.0 * r + 4.0)
        g = (np.abs(J) @ diag) / (1.0 - eps * (2.0 * r + 4.0))
        ix = np.flatnonzero((~(y >= 0.0)) | ((g > 0.0) & (u * (2.0 * y + 8.0 * g * g) >= math.sqrt(eps) * (1.0 - u) * y)))
        if ix.size == 0:
            return
        lens = self.indptr[ix + 1] - self.indptr[ix]
        prefix = np.r_[0, np.cumsum(lens, dtype=np.int64)]
        k = 0
        while k < ix.size:
            end = max(k + 1, int(np.searchsorted(prefix, prefix[k] + (1 << 23), side="right") - 1))
            part = ix[k:end]
            rp_s, ri_s, rx_s = self.tape.extract_rows(self.rev, part)
            Jc = np.ascontiguousarray(J[part], dtype=np.float64)
            yp = np.ascontiguousarray(y[part], dtype=np.float64)
            lib.intaglio_aj2_refresh(int(part.size), p, r, *_ptr(rp_s, ri_s, rx_s, Jc, H, diag, yp))
            y[part] = yp
            k = end


class CudaCollision:
    """Drop-in GPU SpMM operator for ``_SpectralBase.pk`` (exact same ``one_col`` / ``dot`` contract)."""

    WIDTH = 8

    def __init__(self, tape: CudaPackedTape) -> None:
        self.tape = tape
        self.n = tape.n
        self.p = tape.p
        self.drv = tape.drv
        self.ctx_ptr = tape.ctx_ptr
        self._x = self._h = self._y = None
        try:
            self._x = _DevBuf.empty(self.drv, self.ctx_ptr, (self.n, self.WIDTH), np.float64)
            self._h = _DevBuf.empty(self.drv, self.ctx_ptr, (self.p, self.WIDTH), np.float64)
            self._y = _DevBuf.empty(self.drv, self.ctx_ptr, (self.n, self.WIDTH), np.float64)
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        for attr in ("_x", "_h", "_y"):
            b = getattr(self, attr, None)
            if b is not None:
                b.free()
                setattr(self, attr, None)

    def _run(self, X: np.ndarray, k: int) -> np.ndarray:
        Xc = np.ascontiguousarray(X, dtype=np.float64)
        xv = self._x.view_offset(0, (self.n, k))
        hv = self._h.view_offset(0, (self.p, k))
        yv = self._y.view_offset(0, (self.n, k))
        self.drv.htod(xv.ptr, Xc, target_ctx=self.ctx_ptr)
        self.tape.spmm_step(True, k, xv, hv)
        self.tape.spmm_step(False, k, hv, yv)
        return yv.get((self.n, k))

    def one_col(self, x: np.ndarray) -> np.ndarray:
        return self._run(x[:, None], 1)[:, 0]

    def dot(self, V: np.ndarray) -> np.ndarray:
        if V.shape[1] == 0:
            return V.copy()
        if V.shape[1] == 1:
            return self._run(V, 1)
        out = np.empty_like(V, dtype=np.float64)
        for j in range(0, V.shape[1], self.WIDTH):
            a = V[:, j : j + self.WIDTH]
            k = int(a.shape[1])
            if k == 1:
                out[:, j : j + 1] = self._run(a, 1)
            else:
                pad = a if k == self.WIDTH else np.pad(a, ((0, 0), (0, self.WIDTH - k)))
                out[:, j : j + k] = self._run(pad, self.WIDTH)[:, :k]
        return out

    def __del__(self) -> None:
        self.close()


def estimate_tape_vram_bytes(n: int, p: int, nnz: int, max_count: int) -> int:
    _, dx = _word_layout(max(p, 1), max(max_count, 1))
    _, dy = _word_layout(max(n, 1), max(max_count, 1))
    tape_bytes = (dx.itemsize + dy.itemsize) * nnz
    ptr_bytes = 8 * (n + p + 2) + 12 * (n + p)
    work_bytes = 8 * 8 * (n + p) + (1 << 23) * 16 + (256 << 20)
    return int(tape_bytes + ptr_bytes + work_bytes)


def try_create_cuda_tape(lib: Any, X: sp.csr_matrix, require: bool = False) -> Optional[CudaPackedTape]:
    """Create a ``CudaPackedTape`` if NVIDIA driver + GPU + envelope + VRAM allow; raise if ``require=True``."""
    drv = _import_cupy()
    if drv is None:
        if require:
            raise RuntimeError(
                "device='cuda' requested, but an NVIDIA CUDA GPU / driver (libcuda.so.1 / nvcuda.dll) "
                "is not available. Pass device='cpu' or device='auto'."
            )
        return None
    n, p = X.shape
    if n < 3 or p < 2 or X.nnz == 0:
        return None
    if n + p > np.iinfo(np.int32).max:
        if require:
            raise RuntimeError("device='cuda' requires n + p <= 2^31 - 1.")
        return None
    max_count = int(X.data.max())
    if max_count < 1 or max_count > (1 << 24):
        if require:
            raise RuntimeError(f"device='cuda' requires positive integer counts <= 2^24 (got max={max_count}).")
        return None
    need = estimate_tape_vram_bytes(n, p, int(X.nnz), max_count)
    try:
        free_vram, _ = drv.mem_info()
    except Exception as exc:
        if require:
            raise RuntimeError(f"device='cuda' failed to query CUDA memory: {exc}") from exc
        return None
    if int(free_vram) < need:
        if require:
            raise RuntimeError(
                f"Insufficient GPU VRAM for device='cuda': need ~{need / (1 << 30):.2f} GiB, "
                f"only {int(free_vram) / (1 << 30):.2f} GiB free."
            )
        return None
    try:
        return CudaPackedTape(drv, lib, X, max_count)
    except Exception as exc:
        if require:
            raise RuntimeError(f"Failed to initialize CUDA tape: {exc}") from exc
        return None


def support_factors_forest(lib: Any, X: sp.csr_matrix) -> List[np.ndarray]:
    """Exact 2-edge-connected components via parallel 2-forest certificate (avoids host transpose C)."""
    from ._aj2_core import _make_csr_i64, _ptr, _support_factors, _transpose_csr

    n, p = X.shape
    if n == 0 or p == 0 or X.nnz == 0:
        return []
    r = X.indptr
    j = X.indices
    t = max(1, int(lib.intaglio_aj2_threads()))
    starts = np.r_[0, np.searchsorted(r, int(X.nnz) * np.arange(1, t, dtype=np.int64) // t), n].astype(np.int32)
    num = np.minimum(np.diff(r[starts]).astype(np.int64), 2 * (np.diff(starts).astype(np.int64) + p))
    offs = np.r_[0, np.cumsum(num, dtype=np.int64)]
    cnt = np.empty(n + 1, dtype=np.int32)
    cnt[0] = 0
    buf = np.empty(int(offs[-1]), dtype=np.int32)
    rc = int(lib.intaglio_aj2_forest_cert(p, t, *_ptr(starts, offs, r, j, cnt[1:], buf)))
    if rc != 0:
        return _support_factors(lib, X, _transpose_csr(lib, X))
    rp_s = np.cumsum(cnt, dtype=np.int64)
    ri_s = np.empty(int(rp_s[-1]), dtype=np.int32)
    for b0, e0, o0 in zip(starts[:-1], starts[1:], offs):
        c0, d0 = int(rp_s[b0]), int(rp_s[e0])
        if d0 > c0:
            ri_s[c0:d0] = buf[int(o0) : int(o0) + (d0 - c0)]
    Y_s = _make_csr_i64(np.ones(ri_s.size, dtype=np.float32), ri_s, rp_s, (n, p))
    C_s = _transpose_csr(lib, Y_s)
    return _support_factors(lib, Y_s, C_s)


def block_eigs_gpu(
    lib: Any,
    tape: CudaPackedTape,
    blk_ptr: np.ndarray,
    feat_idx: np.ndarray,
    counts: np.ndarray,
    H_c: np.ndarray,
    K_c: np.ndarray,
    HJ_c: np.ndarray,
    atoms_c: np.ndarray,
    d_pair: np.ndarray,
    jacobi_cut: int = 32,
) -> np.ndarray:
    """Compute exact residual-congruence block eigenvalues from GPU CSC tape without host transpose."""
    from ._aj2_core import _ptr

    drv, ctx_ptr = tape.drv, tape.ctx_ptr
    n_blks = int(counts.size)
    f = int(feat_idx.size)
    out_eigs = np.empty(f, dtype=np.float64)
    if n_blks == 0 or f == 0:
        return out_eigs

    c64 = counts.astype(np.int64)
    n_pairs_blk = (c64 * (c64 - 1)) // 2
    pair_off = np.r_[0, np.cumsum(n_pairs_blk, dtype=np.int64)]
    tot_pairs = int(pair_off[-1])
    pair_dots = np.empty(max(1, tot_pairs), dtype=np.float64)

    if tot_pairs > 0:
        fn_dots = tape.fn(f"block_pair_dots_{tape.sy}")
        chunk_pairs = 2_000_000
        b0 = 0
        while b0 < n_blks:
            if n_pairs_blk[b0] == 0:
                b0 += 1
                continue
            b1 = int(np.searchsorted(pair_off, int(pair_off[b0]) + chunk_pairs, side="right") - 1)
            b1 = max(b0 + 1, min(n_blks, b1))
            m_pairs = int(pair_off[b1] - pair_off[b0])
            if m_pairs > 0:
                pu = np.empty(m_pairs, dtype=np.int32)
                pv = np.empty(m_pairs, dtype=np.int32)
                pos = 0
                for b in range(b0, b1):
                    k = int(counts[b])
                    if k < 2:
                        continue
                    p0 = int(blk_ptr[b])
                    iu, iv = np.triu_indices(k, k=1)
                    sz = int(iu.size)
                    pu[pos : pos + sz] = feat_idx[p0 + iu]
                    pv[pos : pos + sz] = feat_idx[p0 + iv]
                    pos += sz
                with ExitStack() as stack:
                    d_u = _DevBuf.from_host(drv, ctx_ptr, pu)
                    stack.callback(d_u.free)
                    d_v = _DevBuf.from_host(drv, ctx_ptr, pv)
                    stack.callback(d_v.free)
                    d_out = _DevBuf.empty(drv, ctx_ptr, m_pairs, np.float64)
                    stack.callback(d_out.free)
                    drv.launch(
                        fn_dots, ((m_pairs + 127) // 128,), (128,),
                        (
                            np.int64(m_pairs), np.int32(tape.by),
                            d_u, d_v, tape.dev_c, tape.B, tape.dev_d, tape.row_w, tape.col_w, d_out,
                        ),
                        target_ctx=ctx_ptr,
                    )
                    pair_dots[int(pair_off[b0]) : int(pair_off[b1])] = d_out.get()
            b0 = b1

    max_large_elems = 8 * 1024 * 1024  # 64 MiB of float64
    l_sz = np.where(c64 > jacobi_cut, c64 * c64, 0)
    l_cum = np.r_[0, np.cumsum(l_sz, dtype=np.int64)]
    b0 = 0
    while b0 < n_blks:
        b1 = int(np.searchsorted(l_cum, int(l_cum[b0]) + max_large_elems, side="right") - 1)
        b1 = max(b0 + 1, min(n_blks, b1))
        c_sub = counts[b0:b1]
        large_sub = np.flatnonzero(c_sub > jacobi_cut)
        n_sub = b1 - b0
        large_off = np.zeros(n_sub, dtype=np.int64)
        tot_large = 0
        for li in large_sub:
            large_off[li] = tot_large
            kb = int(c_sub[li])
            tot_large += kb * kb
        large_mats = np.empty(max(1, tot_large), dtype=np.float64)
        blk_sub = blk_ptr[b0 : b1 + 1]
        po_sub = pair_off[b0:b1]
        rc = int(lib.intaglio_aj2_block_eigs_from_dots(
            n_sub, int(H_c.shape[1]), jacobi_cut,
            *_ptr(blk_sub, feat_idx, po_sub, pair_dots, H_c, K_c, HJ_c, atoms_c, d_pair, out_eigs, large_off, large_mats),
        ))
        if rc != 0:
            raise RuntimeError(f"intaglio_aj2_block_eigs_from_dots failed with code {rc}.")
        for li in large_sub:
            kb = int(c_sub[li])
            o0 = int(large_off[li])
            p0 = int(blk_sub[li])
            M = large_mats[o0 : o0 + kb * kb].reshape(kb, kb)
            out_eigs[p0 : p0 + kb] = la.eigvalsh(M)
        b0 = b1
    return out_eigs


def opk_pass1_gpu(
    tape: CudaPackedTape,
    full_n: int,
    active_idx: Optional[np.ndarray],
    D: int,
    n_b: int,
    inv_d: np.ndarray,
    b_ids: np.ndarray,
    Z_eff: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Run exact int64-pointer OPK Pass 1 on GPU using the resident ``CudaPackedTape``."""
    drv, ctx_ptr = tape.drv, tape.ctx_ptr
    p = tape.p
    if active_idx is not None:
        inv_use = np.ascontiguousarray(inv_d[active_idx], dtype=np.float64)
        b_use = np.ascontiguousarray(b_ids[active_idx], dtype=np.int32) if n_b > 1 else np.zeros(1, dtype=np.int32)
        z_use = np.ascontiguousarray(Z_eff[active_idx], dtype=np.float64)
    else:
        inv_use = np.ascontiguousarray(inv_d, dtype=np.float64)
        b_use = np.ascontiguousarray(b_ids, dtype=np.int32) if n_b > 1 else np.zeros(1, dtype=np.int32)
        z_use = np.ascontiguousarray(Z_eff, dtype=np.float64)

    with ExitStack() as stack:
        d_inv = _DevBuf.from_host(drv, ctx_ptr, inv_use)
        stack.callback(d_inv.free)
        d_b = _DevBuf.from_host(drv, ctx_ptr, b_use)
        stack.callback(d_b.free)
        d_z = _DevBuf.from_host(drv, ctx_ptr, z_use)
        stack.callback(d_z.free)
        d_sum = _DevBuf.empty(drv, ctx_ptr, p, np.float64)
        stack.callback(d_sum.free)
        d_sq = _DevBuf.empty(drv, ctx_ptr, p, np.float64)
        stack.callback(d_sq.free)
        d_nnz = _DevBuf.empty(drv, ctx_ptr, p, np.int64)
        stack.callback(d_nnz.free)
        d_W = _DevBuf.empty(drv, ctx_ptr, (p, D), np.float64)
        stack.callback(d_W.free)
        d_batch = _DevBuf.zeros(drv, ctx_ptr, (n_b, p), np.float64) if n_b > 1 else _DevBuf.empty(drv, ctx_ptr, 0, np.float64)
        stack.callback(d_batch.free)
        drv.launch(
            tape.fn(f"opk_load_{tape.sy}"),
            ((p + 3) // 4, (D + 31) // 32), (128,),
            (
                np.int32(p), np.int32(D), np.int32(n_b), np.int32(tape.by),
                tape.dev_c, tape.B, d_inv, d_b, d_z, d_sum, d_sq, d_nnz, d_W, d_batch,
            ),
            target_ctx=ctx_ptr,
        )
        return d_sum.get(), d_sq.get(), d_nnz.get(), d_W.get(), (d_batch.get() if n_b > 1 else None)


def opk_pass2_gpu(
    tape: CudaPackedTape,
    full_indptr: np.ndarray,
    D: int,
    inv_d: np.ndarray,
    W_buf: np.ndarray,
    w_mean: np.ndarray,
    scale_f: np.ndarray,
    Z_eff: np.ndarray,
) -> np.ndarray:
    """Run exact int64-pointer OPK Pass 2 on GPU using the resident ``CudaPackedTape``."""
    drv, ctx_ptr = tape.drv, tape.ctx_ptr
    n_full = int(full_indptr.size) - 1
    own_ptr = n_full != tape.n
    with ExitStack() as stack:
        if own_ptr:
            dev_ptr = _DevBuf.from_host(drv, ctx_ptr, np.ascontiguousarray(full_indptr, dtype=np.int64))
            stack.callback(dev_ptr.free)
        else:
            dev_ptr = tape.dev_r
        d_inv = _DevBuf.from_host(drv, ctx_ptr, np.ascontiguousarray(inv_d, dtype=np.float64))
        stack.callback(d_inv.free)
        d_W = _DevBuf.from_host(drv, ctx_ptr, np.ascontiguousarray(W_buf, dtype=np.float64))
        stack.callback(d_W.free)
        d_m = _DevBuf.from_host(drv, ctx_ptr, np.ascontiguousarray(w_mean, dtype=np.float64))
        stack.callback(d_m.free)
        d_s = _DevBuf.from_host(drv, ctx_ptr, np.ascontiguousarray(scale_f, dtype=np.float64))
        stack.callback(d_s.free)
        d_z = _DevBuf.from_host(drv, ctx_ptr, np.ascontiguousarray(Z_eff, dtype=np.float64))
        stack.callback(d_z.free)
        d_out = _DevBuf.empty(drv, ctx_ptr, (n_full, D), np.float64)
        stack.callback(d_out.free)
        drv.launch(
            tape.fn(f"opk_predict_{tape.sx}"),
            ((n_full + 3) // 4, (D + 31) // 32), (128,),
            (
                np.int32(n_full), np.int32(D), np.int32(tape.bx),
                dev_ptr, tape.A, d_inv, d_W, d_m, d_s, d_z, d_out,
            ),
            target_ctx=ctx_ptr,
        )
        return d_out.get()
