"""FP32 CPU reference via the system Accelerate SparseMultiply API on macOS.

Compilation happens at import, outside matrix preparation. The plan borrows
canonical CSR indices and values. Rebuild it if the sparse matrix changes.
"""
import ctypes as ct
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np


def _load():
    if sys.platform != "darwin":
        raise ImportError("Apple Accelerate requires macOS")
    source = Path(__file__).resolve().with_name("apple_sparse.cpp")
    build = source.parent.parent / "build"
    build.mkdir(exist_ok=True)
    target = build / ("apple_sparse_" + platform.machine() + ".dylib")
    if not target.exists() or target.stat().st_mtime_ns < source.stat().st_mtime_ns:
        tmp = target.with_suffix(f".{os.getpid()}.dylib")
        try:
            subprocess.run(["/usr/bin/clang++", "-std=c++17", "-O3", "-dynamiclib",
                            str(source), "-framework", "Accelerate", "-o", str(tmp)],
                           check=True)
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    fn = ct.CDLL(str(target)).apple_spmm
    fn.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 5
    fn.restype = None
    return fn


_multiply = _load()


def prepare(A, k):
    """Prepare an m×n FP32 CSR matrix for repeated use on n×k row-major blocks."""
    if (getattr(A, "format", None) != "csr" or A.dtype != np.float32
            or A.indices.dtype != np.int32 or A.indptr.dtype != np.int32
            or not A.has_canonical_format):
        raise TypeError("Expected canonical float32 CSR with int32 indices")
    m, n = A.shape
    if (not isinstance(k, (int, np.integer)) or min(m, n, k) < 1
            or max(m, n, k) > np.iinfo(np.int32).max):
        raise ValueError("Expected positive int32 dimensions")
    k = int(k)
    offsets = np.ascontiguousarray(A.indptr, dtype=np.int64)
    indices = np.ascontiguousarray(A.indices)
    values = np.ascontiguousarray(A.data)
    # Keep strong references alive even if the caller drops A.
    arrays = offsets, indices, values
    pointers = tuple(arr.ctypes.data for arr in arrays)

    def apply(B):
        if (not isinstance(B, np.ndarray) or B.shape != (n, k)
                or B.dtype != np.float32 or not B.flags.c_contiguous):
            raise ValueError(f"Expected row-major float32 array of shape {(n, k)}")
        if not arrays[2].size:
            return np.zeros((m, k), np.float32)
        C = np.empty((m, k), np.float32)
        _multiply(m, n, k, *pointers, B.ctypes.data, C.ctypes.data)
        return C

    return apply
