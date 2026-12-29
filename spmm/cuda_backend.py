"""NVIDIA backend. Importable without CuPy, never silently executes on CPU.

Use a single CUDA device and stream for the lifetime of a CUDA instance. All
plans accept row-major GPU arrays of shape (n, k) and return fresh buffers.
Preparation includes format creation, H2D of A, descriptors and workspace.
"""
from __future__ import annotations

import ctypes as ct
import weakref
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

_I32 = np.iinfo(np.int32).max
_SEGMENT = 128
_NAMES = ("csr", "csr4", "bsr", "sell", "split_part", "split_finish", "ge_crc", "warp_row")
_V3_NAMES = ("tile", "stripe")
_V4_NAMES = ("balance", "compact", "balance_merge")
# R5. Wide-column and union kernels exist for 64 and 128 columns only. The
# host wrapper rejects other widths instead of relabelling a fallback.
_R5_WIDTHS = (64, 128)
_R5_NAMES = tuple(f"wide_{k}_{s}_{w}" for k in _R5_WIDTHS for s in (8, 16, 32) for w in (4, 8)) \
    + tuple(f"vec_{k}_{w}" for k in _R5_WIDTHS for w in (4, 8)) \
    + tuple(f"union{r}_{k}_{w}" for r in (2, 4) for k in _R5_WIDTHS for w in (4, 8))
# Launch configuration compared on all twelve calibration inputs (development
# search, never on test data) and locked before the formal run: cooperative
# segment length and warps per block. Values are geometric-mean call times
# relative to the best fixed path of each input, 12 inputs per width.
#   wide 8,4  1.060 / 1.015   wide 16,4  1.057 / 1.011   wide 32,4  1.076 / 1.011
#   wide 8,8  1.063 / 1.018   wide 16,8  1.063 / 1.011   wide 32,8  1.085 / 1.013
#   (64 columns / 128 columns). vec 4 warps 1.015 / 1.007, 8 warps 1.016 / 1.007.
#   union4 4 warps 1.079 / 1.024, 8 warps 1.077 / 1.035.
R5_WIDE = dict(segment=16, warps=4)
R5_VEC_WARPS, R5_UNION_WARPS = 4, 4
# R5b. First-column-order variants: the key kernel, the two row kernels and
# the locked wide configuration. Rows are visited in stable first-column order
# and every output row keeps its index.
_R5B_NAMES = ("first_column", "permute_rows", "tile_sorted", "compact_sorted") + tuple(
    f"wide_sorted_{k}_{R5_WIDE['segment']}_{R5_WIDE['warps']}" for k in _R5_WIDTHS)
# R6. The formal widths, the two new all-width paths and the sorted twin of
# the vectorized wide kernel. tail_cta is locked to one (limit, warps) pair
# after the development sweep on the calibration inputs; every swept variant
# stays compiled so that the comparison can be repeated. merge4 uses S lanes
# per four-row group and V consecutive floats per lane; the sliced wide
# variants (V=1, one warp per 32 columns) are the development comparison.
_R6_WIDTHS = (1, 4, 16, 32, 64, 128)
# Locked after the calibration sweep (scripts/round6_tail_sweep.py): of the six
# (limit, warps) pairs, 256 by eight warps had the lowest geometric mean of
# call time relative to the fastest old direct path over 40 inputs x 6 widths.
R6_TAIL = dict(limit=256, warps=8)
R6_TAIL_BLOCKS = 192   # grid-stride CTAs for the long rows
R6_MERGE4_WARPS = 4
_R6_TAIL_NAMES = tuple(f"tail_cta_{limit}_{warps}" for limit in (128, 256, 512) for warps in (4, 8))
_R6_MERGE4 = {1: (1, 1), 4: (4, 1), 16: (16, 1), 32: (32, 1), 64: (32, 2), 128: (32, 4)}
_R6_NAMES = ("tail_queue",) + _R6_TAIL_NAMES + tuple(
    f"merge4_{k}_{s}_{v}_{R6_MERGE4_WARPS}" for k, (s, v) in _R6_MERGE4.items()) + (
    "merge4_64_32_1_4", "merge4_128_32_1_4", "vec_sorted_64_4", "vec_sorted_128_4")
# R7 (docs/round7/protocol.md, section 3). The formal widths and the four new
# paths: stream7 and split_tail7 at every formal width, wide7 and bucket7 at
# 64 and 128 columns. The locked parameters are the outcome of the calibration
# sweep of 2026-12-29 (scripts/round7_tune.py, docs/round7/development_4060.md
# section 9): every swept variant stays compiled so that the comparison can be
# repeated.
_R7_WIDTHS = (1, 4, 16, 32, 64, 128)
# stream7: K/V adjacent lanes own one row and V columns each. One, two or four
# columns per lane are the development comparison; four warps per block is
# the locked block size, eight the comparison. The sweep kept one column per
# lane up to 32 columns and two at 64, and moved 128 from four to two columns.
R7_STREAM_COLS = {1: (1,), 4: (1, 2), 16: (1, 2, 4), 32: (1, 2, 4), 64: (1, 2, 4), 128: (1, 2, 4)}
R7_STREAM_V = {1: 1, 4: 1, 16: 1, 32: 1, 64: 2, 128: 2}
R7_STREAM_WARPS = 4
# split_tail7: rows of at most 256 entries keep the Compact mapping, rows of
# 257..limit entries one CTA, longer rows are cut into segments of at most
# `segment` entries with private partials and a fixed-order second kernel.
# Protocol initial values; the sweep compares 1024/4096 by 256/512.
R7_SPLIT = dict(limit=4096, segment=512, warps=8)
R7_SPLIT_BLOCKS = 192     # grid-stride CTAs over (task, column tile) items
R7_SPLIT_ROWS = 256       # rows per block of the device-side task build
# wide7 and bucket7: one team of K/(32V) warps per row, each warp on a disjoint
# block of 32V columns. The sweep locked two columns per lane at both widths
# (one warp per row at 64, two at 128); four warps per block, eight the comparison.
R7_WIDE_COLS = {64: (1, 2), 128: (1, 2, 4)}
R7_WIDE_V = {64: 2, 128: 2}
R7_W7_WARPS = 4
# bucket7: a stable sort of every window of `window` rows into the five length
# classes empty, 1-8, 9-32, 33-256, more than 256. Only a row-number map.
R7_BUCKET_WINDOWS = (128, 512)
R7_BUCKET_WINDOW = 512
_R7_STREAM_NAMES = tuple(f"stream7_{k}_{v}_{R7_STREAM_WARPS}" for k in _R7_WIDTHS for v in R7_STREAM_COLS[k]) + (
    "stream7_16_1_8", "stream7_32_1_8", "stream7_64_2_8", "stream7_128_2_8", "stream7_128_4_8")
_R7_WIDE_NAMES = tuple(f"{p}_{k}_{v}_{R7_W7_WARPS}" for p in ("wide7", "bucket7") for k in _R5_WIDTHS
                       for v in R7_WIDE_COLS[k]) + (
    "wide7_64_1_8", "wide7_64_2_8", "wide7_128_2_8", "bucket7_64_1_8", "bucket7_64_2_8", "bucket7_128_2_8")
_R7_SPLIT_NAMES = ("split7_count", "split7_offsets", "split7_build") + tuple(
    f"split7_main_{limit}_{segment}_{R7_SPLIT['warps']}" for limit in (1024, 4096) for segment in (256, 512)
) + tuple(f"split7_reduce_{segment}" for segment in (256, 512))
_R7_MAP_NAMES = tuple(f"bucket7_map_{w}" for w in R7_BUCKET_WINDOWS)
_R7_NAMES = _R7_STREAM_NAMES + _R7_WIDE_NAMES + _R7_SPLIT_NAMES + _R7_MAP_NAMES
_SOURCE = Path(__file__).with_name("cuda_kernels.cu")


def _require(size, limit):
    if size > limit:
        raise MemoryError(f"CUDA plan needs up to {size:,} bytes, budget {limit:,}")


def _packet_offsets(a):
    """128-byte aligned CSR sections. Return offsets and total in 32-bit words."""
    indices = (a.indptr.size + 31) & ~31
    values = indices + ((a.nnz + 31) & ~31)
    return indices, values, values + a.nnz


def _pack_into(buf, a, indices, values):
    # Integer view keeps FP32 bit patterns intact. Clear the alignment gaps.
    buf[:a.indptr.size] = a.indptr
    buf[a.indptr.size:indices] = 0
    buf[indices:indices+a.nnz] = a.indices
    buf[indices+a.nnz:values] = 0
    buf[values:] = a.data.view(np.int32)


def _unpack(buf, a, indices, values):
    return buf[:a.indptr.size], buf[indices:indices+a.nnz], buf[values:].view(np.float32)


def _upload_packet(cp, a, layout):
    """One host staging allocation and one transfer per fresh plan."""
    indices, values, words = layout
    host = np.frombuffer(cp.cuda.alloc_pinned_memory(4*words), dtype=np.int32, count=words)
    _pack_into(host, a, indices, values)
    # Never mutate the private staging array after enqueue. CuPy 14.2 holds
    # it until the copy event completes, even when a plan is dropped early.
    # https://github.com/cupy/cupy/blob/v14.2.0/cupy/_core/core.pyx#L3077-L3102
    # The plan uses this same stream. The benchmark synchronizes at the end
    # of preparation, so the full transfer remains in the measured interval.
    device = cp.asarray(host, order="C", blocking=False)
    return _unpack(device, a, indices, values)


def _balance_packet(cp, a, k, layout, budget):
    """Append segment and long-row pairs to a single V3 CSR upload.

    One row of length d>128 contributes ceil(d/128) <= 2d/129 segments.
    S segments and H long rows require 8*(S+H) bytes of descriptors,
    at most 124 bytes of alignment and 4*S*k bytes of FP32 workspace.
    No descriptor or partial sum is allocated per ordinary short row.
    """
    indices, values, words = layout
    rows = np.flatnonzero(np.diff(a.indptr) > _SEGMENT).astype(np.int32)
    if not rows.size:
        data = _upload_packet(cp, a, layout)
        # The no-segment branch still takes valid pointer arguments.
        return data, data[1], None, data[2], 0, 0
    lengths = a.indptr[rows+1] - a.indptr[rows]
    counts = (lengths-1)//_SEGMENT+1
    segments = int(counts.sum(dtype=np.int64))
    desc = (words+31) & ~31
    tail = desc+2*segments
    total = tail+2*rows.size
    _require(4*(total+segments*k), budget)

    host = np.frombuffer(cp.cuda.alloc_pinned_memory(4*total), dtype=np.int32, count=total)
    _pack_into(host[:words], a, indices, values)
    host[words:desc] = 0
    table = host[desc:tail].reshape(-1, 2)
    long_rows = host[tail:].reshape(-1, 2)
    first = counts.cumsum(dtype=np.int32) - counts
    long_rows[:, 0] = rows
    long_rows[:, 1] = first
    owner = np.repeat(np.arange(rows.size, dtype=np.int32), counts)
    local = np.arange(segments, dtype=np.int32) - first[owner]
    table[:, 0] = a.indptr[rows[owner]] + local*_SEGMENT
    # Avoid signed overflow at the last segment of a near-int32-limit CSR.
    table[:, 1] = np.minimum(table[:, 0].astype(np.int64)+_SEGMENT, a.indptr[rows[owner]+1])
    parts = cp.empty((segments, k), dtype=cp.float32)
    device = cp.asarray(host, order="C", blocking=False)
    data = _unpack(device[:words], a, indices, values)
    return data, device[desc:tail], device[tail:], parts, segments, rows.size


def _sell(a, budget):
    m = a.shape[0]
    lengths = np.diff(a.indptr)
    widths = np.maximum.reduceat(lengths, np.arange(0, m, 32)).astype(np.int64)
    ptr = np.r_[np.int64(0), (32 * widths).cumsum()]
    size = int(ptr[-1])
    if size > _I32:
        raise MemoryError("SELL32 offsets exceed int32")
    _require(4*ptr.size + 8*size, budget)
    idx, val = np.zeros(size, np.int32), np.zeros(size, np.float32)
    # Keep transient index arrays bounded even for large, padded slices.
    for start in range(0, a.nnz, 1 << 19):
        p = np.arange(start, min(start + (1 << 19), a.nnz), dtype=np.int64)
        row = np.searchsorted(a.indptr, p, side="right") - 1
        addr = ptr[row//32] + 32*(p - a.indptr[row]) + row%32
        idx[addr], val[addr] = a.indices[p], a.data[p]
    return ptr.astype(np.int32), idx, val


def _bsr(a, budget):
    m, n = a.shape
    # An upper bound, so extremely sparse block layouts are rejected before
    # creating potentially very large FP32 block arrays on either CPU or GPU.
    max_blocks = min(a.nnz, ((m+3)//4) * ((n+3)//4))
    _require(68*max_blocks + 4*((m+3)//4+1), budget)
    ptr = np.pad(a.indptr, (0, -m % 4), mode="edge")
    padded = csr_matrix((a.data, a.indices, ptr), shape=(m+(-m % 4), n+(-n % 4)))
    blocks = padded.tobsr(blocksize=(4, 4))
    return (blocks.indptr.astype(np.int32, copy=False),
            blocks.indices.astype(np.int32, copy=False), blocks.data)


def _split(a, k, budget):
    lengths = np.diff(a.indptr).astype(np.int64)
    count = np.maximum(1, (lengths + _SEGMENT - 1)//_SEGMENT)
    total = int(count.sum())
    if total > _I32:
        raise MemoryError("split task offsets exceed int32")
    long_rows = np.flatnonzero(count > 1).astype(np.int32)
    reduce_ptr = np.r_[np.int32(0), count[long_rows].cumsum(dtype=np.int32)]
    partial_count = int(reduce_ptr[-1])
    _require(8*a.nnz + 4*(2*total + 2*long_rows.size + 2 + partial_count*k), budget)
    dest = np.repeat(np.arange(count.size, dtype=np.int32), count)
    begin = count.cumsum() - count
    starts = np.empty(total+1, np.int32)
    starts[:-1] = a.indptr[dest] + _SEGMENT*(np.arange(total) - begin[dest])
    starts[-1] = a.nnz
    dest[count[dest] > 1] = -1 - np.arange(partial_count, dtype=np.int32)
    return starts, dest, reduce_ptr, long_rows


# Call the public NVIDIA Generic C API directly. This keeps row-major SpMM
# descriptors and workspace across calls and avoids hidden layout conversion.
# Symbol and enum definitions: CUDA Toolkit 12.x/13.x, cusparse.h.
_P, _I, _L = ct.c_void_p, ct.c_int, ct.c_int64
_F32, _INDEX_32I, _ROW_MAJOR, _CSR_ALG2 = 0, 2, 2, 6


def _checked(status, fn, args):
    if status:
        raise RuntimeError(f"{fn.__name__} failed (cuSPARSE status {status})")
    return status


class _CuSparse:
    def __init__(self, cp):
        # Ask CuPy to load its matching library first (also handles pip wheels).
        _ = cp.cuda.Device().cusparse_handle
        major = cp.cuda.runtime.runtimeGetVersion() // 1000
        names = (f"libcusparse.so.{major}", "libcusparse.so.12", "libcusparse.so")
        for name in dict.fromkeys(names):
            try:
                self.lib = ct.CDLL(name)
                break
            except OSError:
                continue
        else:
            raise RuntimeError("Cannot load libcusparse.so. Use Linux and a matching CUDA Toolkit.")
        sig = {
            "Create": [_P], "Destroy": [_P], "GetVersion": [_P, _P], "SetStream": [_P, _P],
            "CreateCsr": [_P, _L, _L, _L, _P, _P, _P, _I, _I, _I, _I],
            "DestroySpMat": [_P],
            "CreateDnMat": [_P, _L, _L, _L, _P, _I, _I],
            "CreateDnVec": [_P, _L, _P, _I],
            "DestroyDnMat": [_P], "DestroyDnVec": [_P],
            "DnMatSetValues": [_P, _P], "DnVecSetValues": [_P, _P],
            "SpMM": [_P, _I, _I, _P, _P, _P, _P, _P, _I, _I, _P],
            "SpMV": [_P, _I, _P, _P, _P, _P, _P, _I, _I, _P],
        }
        for op in ("SpMM", "SpMV"):
            sig[op + "_bufferSize"] = sig[op]
        for name, types in sig.items():
            fn = getattr(self.lib, "cusparse" + name)
            fn.argtypes, fn.restype, fn.errcheck = types, _I, _checked
            setattr(self, name, fn)
        self.h = _P()
        self.Create(ct.byref(self.h))
        weakref.finalize(self, self.Destroy, self.h)
        version = _I()
        self.GetVersion(self.h, ct.byref(version))
        self.version = version.value
        self.SetStream(self.h, cp.cuda.get_current_stream().ptr)


class _LibraryPlan:
    """Reuse descriptors and scratch space without sharing output buffers."""

    def __init__(self, cp, lib, sparse, m, n, k, method, budget):
        self.cp, self.lib, self.sparse = cp, lib, sparse
        self.m, self.n, self.k = m, n, k
        self.mv = method == "spmv"
        a, x, y = _P(), _P(), _P()
        ptr, col, val = sparse
        lib.CreateCsr(ct.byref(a), m, n, val.size, ptr.data.ptr, col.data.ptr, val.data.ptr,
                      _INDEX_32I, _INDEX_32I, 0, _F32)
        weakref.finalize(self, lib.DestroySpMat, a)
        # Real temporary buffers for the workspace query. Every call sets both
        # descriptors to the current input and a newly allocated output.
        samples = []
        for desc, rows in ((x, n), (y, m)):
            sample = cp.empty((rows, 1 if self.mv else k), dtype=cp.float32)
            samples.append(sample)
            if self.mv:
                lib.CreateDnVec(ct.byref(desc), rows, sample.data.ptr, _F32)
                weakref.finalize(self, lib.DestroyDnVec, desc)
            else:
                lib.CreateDnMat(ct.byref(desc), rows, k, k, sample.data.ptr, _F32, _ROW_MAJOR)
                weakref.finalize(self, lib.DestroyDnMat, desc)
        self.x, self.y = x, y
        self.alpha, self.beta = ct.c_float(1), ct.c_float(0)
        alg = _CSR_ALG2 if method == "cusparse2" else 0
        ops = (0,) if self.mv else (0, 0)  # NON_TRANSPOSE
        self.args = (lib.h, *ops, ct.byref(self.alpha), a, x, ct.byref(self.beta), y, _F32, alg)
        size = ct.c_size_t()
        query = lib.SpMV_bufferSize if self.mv else lib.SpMM_bufferSize
        query(*self.args, ct.byref(size))
        _require(size.value, budget)
        self.workspace = cp.empty(max(size.value, 1), dtype=cp.uint8)

    def __call__(self, b):
        cp, lib = self.cp, self.lib
        workspace = self.workspace.data.ptr
        if not self.mv:
            c = cp.empty((self.m, self.k), dtype=cp.float32)
            lib.DnMatSetValues(self.x, b.data.ptr)
            lib.DnMatSetValues(self.y, c.data.ptr)
            lib.SpMM(*self.args, workspace)
            return c
        # Column-by-column SpMV includes packing and restoring row-major output.
        bt = cp.ascontiguousarray(b.T)
        ct_out = cp.empty((self.k, self.m), dtype=cp.float32)
        for j in range(self.k):
            lib.DnVecSetValues(self.x, bt.data.ptr + j*self.n*4)
            lib.DnVecSetValues(self.y, ct_out.data.ptr + j*self.m*4)
            lib.SpMV(*self.args, workspace)
        return cp.ascontiguousarray(ct_out.T)


class CUDA:
    name = "cuda"
    library = "cusparse"
    methods = ("csr", "split", "bsr", "sell", "cusparse", "spmv", "csr4", "cusparse2", "ge_crc")
    # New protocols opt in explicitly. Keep the original nine-way grid intact.
    extra_methods = ("warp_row",)
    v3_methods = _V3_NAMES + ("packed_csr", "packed_csr4")
    packed_library = ("packed_cusparse",)
    v4_methods = ("balance", "compact")
    # R5. Direct paths upload the three CSR arrays without a host packet.
    # Union paths build the row-group format on the host in a pinned buffer.
    r5_direct = ("direct_tile", "direct_compact", "direct_wide", "direct_vec")
    r5_packed = ("packed_wide",)
    r5_union = ("union4", "union2")
    r5_wide_only = ("direct_wide", "packed_wide", "direct_vec", "union4", "union2", "sorted_wide")
    # R5b. Direct paths whose kernel visits the rows in first-column order.
    r5_sorted = ("sorted_tile", "sorted_compact", "sorted_wide")
    # R6. sorted_vec is wide only; tail_cta and merge4 upload the CSR directly
    # and prepare their own device-side state.
    r6_wide_only = ("sorted_vec",)
    r6_kernels = ("tail_cta", "merge4")
    # R7. stream7 and split_tail7 at every formal width, wide7 and bucket7 at
    # 64 and 128 columns. The development controls (three pageable transfers
    # into one allocation, the Compact kernel on the stream7 upload, and the
    # single-CTA split) are reachable for the calibration sweep only and are
    # not in any candidate pool of round7_design.
    r7_full = ("stream7", "split_tail7")
    r7_wide = ("wide7", "bucket7")
    r7_dev = ("stream7_pinned", "stream7_compact", "split7_single")
    # Calibration sweep only (scripts/round7_tune.py): a dict with any of
    # stream_v, stream_warps, split=(limit, segment), wide_v, wide_warps and
    # window. None in every formal measurement; recorded in metadata().
    r7_override = None
    # Set only by the R5 transfer diagnostics ("static" or "query"); None keeps
    # the production budget basis of every path.
    budget_override = None

    def __init__(self):
        try:
            import cupy as cp
        except ImportError as exc:
            raise RuntimeError("CUDA requires CuPy for the installed CUDA version") from exc
        if cp.cuda.runtime.is_hip or not cp.cuda.runtime.getDeviceCount():
            raise RuntimeError("A CUDA-capable NVIDIA GPU is required")
        self.xp = cp
        self.device_id = cp.cuda.Device().id
        self.stream = cp.cuda.get_current_stream()
        properties = cp.cuda.runtime.getDeviceProperties(self.device_id)
        self._packed_limit = int(properties["totalGlobalMem"]) * 85 // 100
        self.lib = _CuSparse(cp)
        self.module = cp.RawModule(code=_SOURCE.read_text(encoding="utf-8"), options=("--std=c++17",))
        self.kernel = {name: self.module.get_function(name)
                       for name in _NAMES + _V3_NAMES + _V4_NAMES + _R5_NAMES + _R5B_NAMES + _R6_NAMES
                       + _R7_NAMES}

    def metadata(self):
        cp = self.xp
        props = cp.cuda.runtime.getDeviceProperties(self.device_id)
        name = props["name"]
        return dict(device=name.decode() if isinstance(name, bytes) else str(name),
                    compute_capability=str(cp.cuda.Device().compute_capability),
                    device_id=self.device_id, gpu_bytes=int(props["totalGlobalMem"]),
                    cupy=cp.__version__, driver=cp.cuda.runtime.driverGetVersion(),
                    cuda_runtime=cp.cuda.runtime.runtimeGetVersion(), cusparse=self.lib.version,
                    cusparse_lib=self.lib.lib._name,
                    ge_crc="Independent CRC only, GE-SpMM Algorithm 2, arXiv:2007.03179. No CWM.",
                    cusparse_calls={"cusparse": "cusparseSpMM DEFAULT",
                                    "cusparse2": "cusparseSpMM CSR_ALG2",
                                    "spmv": "column loop cusparseSpMV DEFAULT incl. layout"},
                    dtype="float32", layout="C", split_max_nnz=_SEGMENT,
                    r5=dict(wide_segment=R5_WIDE["segment"], wide_warps=R5_WIDE["warps"],
                            vec_warps=R5_VEC_WARPS, union_warps=R5_UNION_WARPS,
                            wide_widths=list(_R5_WIDTHS), union_record_bytes=20,
                            direct="three cp.asarray uploads, memGetInfo budget",
                            union="pinned record buffer, one memcpyAsync, memGetInfo budget"),
                    r6=dict(widths=list(_R6_WIDTHS), tail_limit=R6_TAIL["limit"],
                            tail_warps=R6_TAIL["warps"], tail_blocks=R6_TAIL_BLOCKS,
                            tail="three cp.asarray uploads, device queue of rows longer than the limit, "
                                 "one launch: Compact mapping for short rows, CTA per long row and 32 columns",
                            merge4=dict(warps=R6_MERGE4_WARPS, lanes_per_group={k: s for k, (s, v) in _R6_MERGE4.items()},
                                        floats_per_lane={k: v for k, (s, v) in _R6_MERGE4.items()},
                                        layout="cursor merge of four adjacent rows on the original CSR, no format"),
                            sorted_vec="wide_rows COOP=false SORTED=true, first-column order as sorted_wide"),
                    r7=dict(widths=list(_R7_WIDTHS),
                            stream7=dict(columns_per_lane={k: v for k, v in R7_STREAM_V.items()}, warps=R7_STREAM_WARPS,
                                         widths=list(_R7_WIDTHS),
                                         upload="three asynchronous copies of the pageable CSR arrays into one "
                                                "allocation, the arrays as sub-views at their original offsets; the "
                                                "host arrays stay valid until the stream completes (control "
                                                "stream7_pinned: one pinned staging buffer, one copy)",
                                         mapping="K/V adjacent lanes per row, every lane walks all entries, "
                                                 "scalar branch of the same kernel for unaligned B or C"),
                            split_tail7=dict(limit=R7_SPLIT["limit"], segment=R7_SPLIT["segment"], warps=R7_SPLIT["warps"],
                                             task_blocks=R7_SPLIT_BLOCKS, rows_per_scan_block=R7_SPLIT_ROWS,
                                             launches_per_call=2,
                                             build="split7_count, split7_offsets, split7_build on the device: per-row "
                                                   "task counts, block-local prefix, prefix of block totals, descriptors",
                                             tasks="rows<=256 Compact mapping; 256<len<=limit one CTA; len>limit segments of "
                                                   "at most `segment` entries with private partials, second kernel sums a "
                                                   "row's segments in segment order, nothing atomic",
                                             bounds="ultra segments <= ceil(nnz/segment)+floor(nnz/(limit+1)), medium rows "
                                                    "<= floor(nnz/257), partials 4*32*tiles per ultra segment",
                                             controls="split7_single: the same thresholds, every long row in one CTA"),
                            wide7=dict(columns_per_lane={k: v for k, v in R7_WIDE_V.items()}, warps_per_block=R7_W7_WARPS,
                                       widths=list(_R5_WIDTHS),
                                       mapping="K/(32V) warps per row in natural order, each warp on a disjoint block "
                                               "of 32V columns, slices of 32 entries, warp-uniform CSR reads"),
                            bucket7=dict(window=R7_BUCKET_WINDOW, windows=list(R7_BUCKET_WINDOWS),
                                         classes=[0, "1-8", "9-32", "33-256", ">256"],
                                         build="bucket7_map: stable counting sort of every window, row-number map only",
                                         arithmetic="wide7 over the map; every output row keeps its index"),
                            development_controls=list(self.r7_dev), override=self.r7_override))

    def sync(self):
        self.xp.cuda.get_current_stream().synchronize()

    def array(self, x):
        return self.xp.asarray(x, dtype=self.xp.float32, order="C")

    def host(self, y):
        return self.xp.asnumpy(y)

    def event_ms(self, fn, reps):
        if reps < 1:
            raise ValueError("reps must be positive")
        cuda = self.xp.cuda
        start, end = cuda.Event(), cuda.Event()
        start.record()
        for _ in range(reps):
            fn()
        end.record()
        end.synchronize()
        return cuda.get_elapsed_time(start, end)/reps

    def prepare(self, A, k, method):
        cp = self.xp
        if cp.cuda.Device().id != self.device_id or cp.cuda.get_current_stream().ptr != self.stream.ptr:
            raise RuntimeError("Prepare the plan on the original CUDA device and stream")
        m, n = A.shape
        packed = (method in self.v3_methods or method in self.packed_library
                  or method in self.v4_methods or method in self.r5_packed)
        staged = method in self.r5_union  # row-group format built in pinned memory
        direct = (method in self.methods or method in self.extra_methods
                  or method in self.r5_direct or staged or method in self.r5_sorted
                  or method in self.r6_kernels or method in self.r6_wide_only
                  or method in self.r7_full or method in self.r7_wide or method in self.r7_dev)
        if not packed and not direct:
            raise ValueError(f"Unknown CUDA method: {method}")
        if not isinstance(k, (int, np.integer)) or min(m, n, k) <= 0:
            raise ValueError("Expected positive dimensions and integer width")
        k = int(k)
        if (method in self.r5_wide_only or method in self.r6_wide_only or method in self.r7_wide) and k not in _R5_WIDTHS:
            # A scalar or packet fallback must never be reported as a wide kernel.
            raise ValueError(f"{method} supports only 64 and 128 columns, got {k}")
        if method in ("stream7", "stream7_pinned") and k not in _R7_WIDTHS:
            # stream7 is compiled per formal width; no other kernel stands in.
            raise ValueError(f"{method} supports only {_R7_WIDTHS} columns, got {k}")
        if method == "merge4" and k not in _R6_MERGE4:
            raise ValueError(f"merge4 supports only {tuple(_R6_MERGE4)} columns, got {k}")
        if max(m, n, k, A.nnz) > _I32:
            raise ValueError("CUDA sparse dimensions/nnz exceed int32")
        if A.format != "csr" or A.dtype != np.float32 or A.indptr.dtype != np.int32 \
                or A.indices.dtype != np.int32 or not A.has_canonical_format:
            raise ValueError("Expected canonical CSR FP32 with int32 indices and offsets")
        # Production basis: packet paths use a static ceiling, with no memGetInfo
        # round trip on every plan, independent of *current* free memory. The
        # CuPy allocator still enforces actual availability. The R5 transfer
        # diagnostics may put either kind on the other basis.
        query = (not packed) if self.budget_override is None else self.budget_override == "query"
        if not query:
            budget = self._packed_limit - 4*m*k
        else:
            free, _ = cp.cuda.runtime.memGetInfo()
            available = int(free) + int(cp.get_default_memory_pool().free_bytes())
            # Leave room for a fresh output and, for SpMV, layout conversion.
            extra = 4*m*k + (4*(m+n)*k if method == "spmv" else 0)
            budget = int(.85 * available) - extra
        _require(0, budget)
        if A.nnz == 0:
            run = lambda b: cp.zeros((m, k), dtype=cp.float32)
        elif packed or staged:
            try:
                # Both kinds use a pinned staging buffer that the allocator may deny.
                run = (self._prepare_packed(A, k, method, budget) if packed
                       else self._prepare_union(A, k, method, budget))
            except cp.cuda.memory.OutOfMemoryError as exc:
                raise MemoryError("CUDA allocation failed for packed CSR") from exc
            except cp.cuda.runtime.CUDARuntimeError as exc:
                if exc.status != 2:  # cudaErrorMemoryAllocation (e.g. pinned staging)
                    raise
                raise MemoryError("CUDA staging allocation failed for packed CSR") from exc
        elif method in ("cusparse", "cusparse2", "spmv"):
            resident = 4*(m+1) + 8*A.nnz
            _require(resident, budget)
            sparse = tuple(cp.asarray(t, order="C") for t in (A.indptr, A.indices, A.data))
            run = _LibraryPlan(cp, self.lib, sparse, m, n, k, method, budget - resident)
        elif method in self.r5_direct or method in self.r5_sorted or method in self.r6_wide_only:
            run = self._prepare_direct(A, k, method, budget)
        elif method in self.r6_kernels:
            run = self._prepare_r6(A, k, method, budget)
        elif method in self.r7_full or method in self.r7_wide or method in self.r7_dev:
            run = self._prepare_r7(A, k, method, budget)
        else:
            run = self._prepare_kernel(A, k, method, budget)

        def apply(b):
            if not isinstance(b, cp.ndarray) or b.shape != (n, k) or b.dtype != cp.float32 \
                    or not b.flags.c_contiguous:
                raise ValueError(f"Expected contiguous GPU float32 array with shape {(n,k)}")
            if b.device.id != self.device_id or cp.cuda.Device().id != self.device_id \
                    or cp.cuda.get_current_stream().ptr != self.stream.ptr:
                raise RuntimeError("CUDA plans are bound to their original device and stream")
            return run(b)
        return apply

    def _prepare_packed(self, a, k, method, budget):
        cp = self.xp
        m, n = a.shape
        layout = _packet_offsets(a)
        resident = 4*layout[-1]
        # _LibraryPlan also allocates an input for its workspace query.
        extra = 4*n*k if method in self.packed_library else 0
        _require(resident + extra, budget)
        if method in self.v4_methods:
            launch = self._v4_launch(method, a, k, layout, budget)
        else:
            data = _upload_packet(cp, a, layout)
            if method in self.packed_library:
                return _LibraryPlan(cp, self.lib, data, m, n, k, "cusparse",
                                    budget - resident - extra)
            if method in self.r5_packed:
                # Packet upload, then the wide kernel. Named as its direct twin.
                launch = self._v5_launch(method.removeprefix("packed_"), data, m, k)
            else:
                launch = self._v3_launch(method, data, m, k)
        shape = (m, k)
        empty, dtype = cp.empty, cp.float32

        def run(b):
            c = empty(shape, dtype=dtype)
            launch(b, c)
            return c
        return run

    def _prepare_direct(self, a, k, method, budget):
        """R5. Three separate CSR uploads and no host packet. The kernel, grid,
        block and output allocation are those of the packet variant."""
        cp = self.xp
        m = a.shape[0]
        _require(4*(m+1) + 8*a.nnz, budget)
        if method in self.r6_wide_only:
            # R6. First-column keys, the row order and the sorted offsets.
            _require(4*(m+1) + 8*a.nnz + 12*m + 4, budget)
        # Keep the pageable sources alive until the staging copy has read them.
        sources = (a.indptr, a.indices, a.data)
        data = tuple(cp.asarray(x, order="C") for x in sources)
        if method == "direct_tile":
            launch = self._v3_launch("tile", data, m, k)
        elif method == "direct_compact":
            launch = self._compact_launch(data, m, k)
        elif method in self.r5_sorted or method in self.r6_wide_only:
            launch = self._sorted_launch(method.removeprefix("sorted_"), data, m, k)
        else:
            launch = self._v5_launch(method.removeprefix("direct_"), data, m, k)
        shape = (m, k)

        def run(b, _sources=sources):
            c = cp.empty(shape, dtype=cp.float32)
            launch(b, c)
            return c
        return run

    def _prepare_r6(self, a, k, method, budget):
        """R6. tail_cta and merge4: three direct CSR uploads, then only
        device-side preparation. No host pass reads the row structure."""
        cp = self.xp
        m = a.shape[0]
        if method not in self.r6_kernels:
            raise ValueError(method)
        capacity = 0
        if method == "tail_cta":
            limit = R6_TAIL["limit"]
            # No more than nnz/(limit+1) rows can exceed the limit.
            capacity = min(m, a.nnz//(limit+1))
        _require(4*(m+1) + 8*a.nnz + 4*capacity + 4, budget)
        sources = (a.indptr, a.indices, a.data)
        data = tuple(cp.asarray(x, order="C") for x in sources)
        launch = (self._tail_launch(data, m, k, capacity, budget) if method == "tail_cta"
                  else self._merge4_launch(data, m, k))
        shape = (m, k)

        def run(b, _sources=sources):
            c = cp.empty(shape, dtype=cp.float32)
            launch(b, c)
            return c
        return run

    def _tail_launch(self, data, m, k, capacity, budget):
        """R6 tail_cta. The queue of long rows is built once per plan on the
        device: a zeroed counter and one grid-stride compaction. Every call is
        a single launch; its leading blocks loop over (long row, column tile)
        items and exit at once when the queue is shorter than the bound, the
        remaining blocks are the Compact mapping of the short rows."""
        cp = self.xp
        limit, warps = R6_TAIL["limit"], R6_TAIL["warps"]
        queue = cp.empty(max(capacity, 1), dtype=cp.int32)
        count = cp.zeros(1, dtype=cp.int32)
        if capacity:
            threads = 256
            blocks = min((m+threads-1)//threads, 1024)
            self.kernel["tail_queue"]((blocks,), (threads,),
                                      (data[0], queue, count, np.int32(m), np.int32(limit)))
        threads = 32*warps
        tasks = m if k == 1 else ((m+1)//2)*((k+3)//4)
        short_blocks = (tasks+threads-1)//threads
        tiles = (k+31)//32
        long_blocks = min(capacity*tiles, R6_TAIL_BLOCKS)
        if short_blocks + long_blocks > _I32:
            raise OverflowError("CUDA launch grid exceeds the x dimension limit")
        fn = self.kernel[f"tail_cta_{limit}_{warps}"]
        M, K = np.int32(m), np.int32(k)
        short, long_ = np.int32(short_blocks), np.int32(long_blocks)

        def launch(b, c):
            fn((short_blocks+long_blocks,), (threads,),
               (*data, b, c, queue, count, M, K, short, long_))
        return launch

    def _merge4_launch(self, data, m, k):
        """R6 merge4. One sub-warp per four adjacent rows; wide groups are
        sliced across warps only in the development variants."""
        s, v = _R6_MERGE4[k]
        warps = R6_MERGE4_WARPS
        fn = self.kernel[f"merge4_{k}_{s}_{v}_{warps}"]
        groups = (m+3)//4
        needed = ((groups + 32//s - 1)//(32//s))*(k//(s*v))
        blocks = (needed + warps - 1)//warps
        if blocks > _I32:
            raise OverflowError("CUDA launch grid exceeds the x dimension limit")
        M = np.int32(m)

        def launch(b, c):
            fn((blocks,), (32*warps,), (*data, b, c, M))
        return launch

    def _prepare_r7(self, a, k, method, budget):
        """R7. stream7, split_tail7, wide7 and bucket7 over the original CSR.
        stream7 brings its own upload; the others upload the three arrays
        directly and build any state on the device. No host pass reads the
        structure and no other kernel is called in place of the named one."""
        cp = self.xp
        m = a.shape[0]
        if method.startswith("stream7"):
            return self._stream_launch(a, k, method, budget)
        csr = 4*(m+1) + 8*a.nnz
        _require(csr + (4*m if method == "bucket7" else 0), budget)
        sources = (a.indptr, a.indices, a.data)
        data = tuple(cp.asarray(x, order="C") for x in sources)
        if method == "wide7":
            launch = self._wide7_launch("wide7", data, m, k)
        elif method == "bucket7":
            launch = self._wide7_launch("bucket7", data, m, k, self._bucket_order(data[0], m))
        else:
            # The task state is checked on top of the uploaded CSR, so the
            # budget bounds the whole resident set of the path.
            launch = self._split_launch(data, m, k, budget - csr, method != "split7_single")
        shape = (m, k)

        def run(b, _sources=sources):
            c = cp.empty(shape, dtype=cp.float32)
            launch(b, c)
            return c
        return run

    def _stream_launch(self, a, k, method, budget):
        """R7 stream7. One allocation holds the three CSR arrays as sub-views
        at their original offsets. The protocol path (stream7) transfers the
        three pageable arrays with three asynchronous copies and keeps the
        host arrays valid until the stream completes. The calibration sweep
        (development record, section 9) found the pinned staging buffer slower
        on this machine; it stays as the development control stream7_pinned,
        whose plan keeps the staging buffer alive until the stream has consumed
        it. stream7_compact runs the Compact kernel on the stream7 upload (the
        mapping control)."""
        cp = self.xp
        m, z = a.shape[0], a.nnz
        words = m + 1 + 2*z
        _require(4*words, budget)
        sources = (a.indptr, a.indices, a.data)
        if method != "stream7_pinned":
            buf = cp.empty(words, dtype=cp.int32)
            offset = buf.data.ptr
            for x, size in ((a.indptr, m+1), (a.indices, z), (a.data, z)):
                cp.cuda.runtime.memcpyAsync(offset, x.ctypes.data, 4*size,
                                            cp.cuda.runtime.memcpyHostToDevice, self.stream.ptr)
                offset += 4*size
            host = None
        else:
            host = np.frombuffer(cp.cuda.alloc_pinned_memory(4*words), dtype=np.int32, count=words)
            host[:m+1] = a.indptr
            host[m+1:m+1+z] = a.indices
            host[m+1+z:] = a.data.view(np.int32)
            buf = cp.asarray(host, order="C", blocking=False)
        data = (buf[:m+1], buf[m+1:m+1+z], buf[m+1+z:].view(cp.float32))
        launch = (self._compact_launch(data, m, k) if method == "stream7_compact"
                  else self._stream_kernel(data, m, k))
        shape = (m, k)

        def run(b, _host=host, _sources=sources):
            c = cp.empty(shape, dtype=cp.float32)
            launch(b, c)
            return c
        return run

    def _stream_kernel(self, data, m, k):
        """Locked stream7 launch shape: L = K/V lanes per row, four warps."""
        over = self.r7_override or {}
        v = over.get('stream_v', R7_STREAM_V)[k]
        warps = over.get('stream_warps', R7_STREAM_WARPS)
        fn = self.kernel[f"stream7_{k}_{v}_{warps}"]
        threads = 32*warps
        blocks = (m*(k//v) + threads - 1)//threads
        if blocks > _I32:
            raise OverflowError("CUDA launch grid exceeds the x dimension limit")
        M = np.int32(m)

        def launch(b, c):
            fn((blocks,), (threads,), (*data, b, c, M))
        return launch

    def _wide7_launch(self, name, data, m, k, order=None):
        """wide7 (natural order) or bucket7 (the row-number map of the window
        sort). Same arithmetic; the locked variant has two warps per row."""
        over = self.r7_override or {}
        v = over.get('wide_v', R7_WIDE_V)[k]
        warps = over.get('wide_warps', R7_W7_WARPS)
        team = k//(32*v)
        fn = self.kernel[f"{name}_{k}_{v}_{warps}"]
        blocks = (m*team + warps - 1)//warps
        if blocks > _I32:
            raise OverflowError("CUDA launch grid exceeds the x dimension limit")
        M = np.int32(m)

        def launch(b, c, _order=order):
            if _order is None:
                fn((blocks,), (32*warps,), (*data, b, c, M))
            else:
                fn((blocks,), (32*warps,), (*data, b, c, M, _order))
        return launch

    def _bucket_order(self, ptr, m):
        """bucket7: the stable window sort of the row numbers on the device."""
        window = (self.r7_override or {}).get('window', R7_BUCKET_WINDOW)
        order = self.xp.empty(m, dtype=self.xp.int32)
        self.kernel[f"bucket7_map_{window}"](((m+window-1)//window,), (window,), (ptr, order, np.int32(m)))
        return order

    def _split_launch(self, data, m, k, budget, split=True):
        """R7 split_tail7. The task list is built on the device in three
        kernels: per-row task counts with their block-local prefix, the prefix
        of the block totals and the descriptors. Every call is two launches:
        the main kernel (tasks, then the short rows with the Compact mapping)
        and the reduction of the ultra rows, which exits at once when there is
        none. split=False is the single-CTA control: every long row is one
        whole-row task and no partial is written."""
        cp = self.xp
        limit, segment = (self.r7_override or {}).get('split', (R7_SPLIT["limit"], R7_SPLIT["segment"]))
        warps = R7_SPLIT["warps"]
        ptr, idx, val = data
        z = int(idx.size)
        ultra = (z + segment - 1)//segment + z//(limit + 1)   # bound of ultra segments
        medium = z//257                                        # bound of medium rows
        tiles = (k + 31)//32
        scan_blocks = (m + R7_SPLIT_ROWS - 1)//R7_SPLIT_ROWS
        # Two count arrays and two prefix arrays of m words, the block totals,
        # the descriptors (four words per task), the partials of every ultra
        # segment (32 floats per column tile) and the two totals.
        _require(16*m + 8*scan_blocks + 16*(ultra + medium) + 128*max(ultra, 1)*tiles + 8, budget)
        ucnt, mcnt, useg, mseg = (cp.empty(m, dtype=cp.int32) for _ in range(4))
        tu, tm = cp.empty(scan_blocks, dtype=cp.int32), cp.empty(scan_blocks, dtype=cp.int32)
        desc = cp.empty(4*(ultra + medium), dtype=cp.int32)
        partial = cp.empty(32*max(ultra, 1)*tiles, dtype=cp.float32)
        total = cp.empty(2, dtype=cp.int32)
        if scan_blocks > _I32:
            raise OverflowError("CUDA launch grid exceeds the x dimension limit")
        # split7_count is one CTA per 256 rows without a stride loop: every
        # block must be launched or the rows beyond the grid stay uncounted
        # (an input of 524,288 rows exposed a cap of 1024 blocks in the smoke).
        # split7_build strides over the rows from a bounded grid.
        flag = np.int32(1 if split else 0)
        rows, lim, seg = np.int32(m), np.int32(limit), np.int32(segment)
        self.kernel["split7_count"]((scan_blocks,), (R7_SPLIT_ROWS,),
                                    (ptr, ucnt, mcnt, useg, mseg, tu, tm, rows, lim, seg, flag))
        self.kernel["split7_offsets"]((1,), (R7_SPLIT_ROWS,), (tu, tm, np.int32(scan_blocks)))
        self.kernel["split7_build"]((min(scan_blocks, 1024),), (R7_SPLIT_ROWS,),
                                    (ptr, ucnt, mcnt, useg, mseg, tu, tm, desc, total, rows, lim, seg, flag))
        del ucnt, mcnt, useg, mseg, tu, tm
        threads = 32*warps
        tasks = m if k == 1 else ((m+1)//2)*((k+3)//4)
        short_blocks = (tasks + threads - 1)//threads
        task_blocks = min((ultra + medium)*tiles, R7_SPLIT_BLOCKS)
        reduce_blocks = min(max((ultra*tiles + 7)//8, 1), 64)
        if max(short_blocks + task_blocks, reduce_blocks) > _I32:
            raise OverflowError("CUDA launch grid exceeds the x dimension limit")
        fn = self.kernel[f"split7_main_{limit}_{segment}_{warps}"]
        reduce = self.kernel[f"split7_reduce_{segment}"]
        M, K = np.int32(m), np.int32(k)
        short, task = np.int32(short_blocks), np.int32(task_blocks)

        def launch(b, c, _data=data, _desc=desc, _total=total, _partial=partial):
            fn((short_blocks+task_blocks,), (threads,),
               (*_data, b, c, _desc, _total, _partial, M, K, short, task))
            reduce((reduce_blocks,), (256,), (_data[0], _desc, _total, _partial, c, K))
        return launch

    def _sorted_arrays(self, data, m):
        """R5b. The CSR arrays in stable first-column order, and the original
        index of every sorted row. The permutation runs on the device."""
        cp = self.xp
        ptr, idx, val = data
        first = cp.empty(m, dtype=cp.int32)
        self.kernel["first_column"](((m+255)//256,), (256,), (ptr, idx, first, np.int32(m)))
        order = cp.argsort(first, kind="stable").astype(cp.int32)
        del first
        sptr = cp.empty(m+1, dtype=cp.int32)
        cp.cumsum(ptr[1:][order] - ptr[:m][order], dtype=cp.int32, out=sptr[1:])
        sptr[0] = 0
        sidx, sval = cp.empty_like(idx), cp.empty_like(val)
        nnz = int(idx.size)
        if nnz:
            self.kernel["permute_rows"](((nnz+255)//256,), (256,),
                                         (ptr, idx, val, sptr, ptr[order], sidx, sval,
                                          np.int32(m), np.int32(nnz)))
        return (sptr, sidx, sval), order

    def _sorted_launch(self, name, data, m, k):
        """R5b. Kernel, grid and block of the natural-order twin. The CSR arrays
        are stored in first-column order; each output row keeps its index."""
        if name == "wide":
            if k not in _R5_WIDTHS:
                raise ValueError(f"sorted_wide supports only 64 and 128 columns, got {k}")
            warps = R5_WIDE["warps"]
            fn = self.kernel[f"wide_sorted_{k}_{R5_WIDE['segment']}_{R5_WIDE['warps']}"]
            blocks, block = (m + warps - 1)//warps, (32*warps,)
        elif name == "vec":
            # R6. The vectorized mapping of direct_vec on the sorted arrays.
            if k not in _R5_WIDTHS:
                raise ValueError(f"sorted_vec supports only 64 and 128 columns, got {k}")
            warps = R5_VEC_WARPS
            fn = self.kernel[f"vec_sorted_{k}_{warps}"]
            blocks, block = (m + warps - 1)//warps, (32*warps,)
        elif name == "tile":
            fn, blocks, block = self.kernel["tile_sorted"], (m*k + 255)//256, (256,)
        elif name == "compact":
            tasks = ((m+1)//2)*((k+3)//4)
            fn, blocks, block = self.kernel["compact_sorted"], (tasks+127)//128, (128,)
        else:
            raise ValueError(name)
        if blocks > _I32:
            raise OverflowError("CUDA launch grid exceeds the x dimension limit")
        arrays, order = self._sorted_arrays(data, m)
        M, K = np.int32(m), np.int32(k)

        def launch(b, c, _arrays=arrays, _order=order):
            if name in ("wide", "vec"):
                fn((blocks,), block, (*_arrays, b, c, M, _order))
            else:
                fn((blocks,), block, (*_arrays, b, c, M, K, _order))
        return launch

    def _prepare_union(self, a, k, method, budget):
        """R5. R adjacent rows share one sorted column list. One pinned record
        buffer is sized for the worst case (no shared column), filled in place
        by a native loop, and only its used prefix is transferred."""
        from .cpu_backend import native
        cp = self.xp
        m = a.shape[0]
        if k not in _R5_WIDTHS:
            raise ValueError(f"{method} supports only 64 and 128 columns, got {k}")
        r = 4 if method == "union4" else 2
        groups = (m + r - 1)//r
        head = ((groups + 1) + 3) & ~3   # float words of the records stay 16-byte aligned
        words = head + 5*a.nnz
        _require(4*words, budget)
        host = np.frombuffer(cp.cuda.alloc_pinned_memory(4*words), dtype=np.int32, count=words)
        count = int(native().union_pack(m, r, a.indptr.ctypes.data, a.indices.ctypes.data,
                                        a.data.ctypes.data, host.ctypes.data,
                                        host[head:].ctypes.data))
        if count > a.nnz or (count == 0) != (a.nnz == 0):
            raise RuntimeError("invalid union size")
        used = head + 5*count
        device = cp.empty(used, dtype=cp.int32)
        # The plan owns the staging buffer; the stream orders copy before kernel.
        cp.cuda.runtime.memcpyAsync(device.data.ptr, host.ctypes.data, 4*used,
                                    cp.cuda.runtime.memcpyHostToDevice, self.stream.ptr)
        uptr, cols = device[:groups+1], device[head:]
        weights = device[head+1:].view(cp.float32)
        warps = R5_UNION_WARPS
        blocks = (groups + warps - 1)//warps
        if blocks > _I32:
            raise OverflowError("CUDA launch grid exceeds the x dimension limit")
        fn = self.kernel[f"union{r}_{k}_{warps}"]
        M, G = np.int32(m), np.int32(groups)

        def run(b, _staging=host):
            c = cp.empty((m, k), dtype=cp.float32)
            fn((blocks,), (32*warps,), (uptr, cols, weights, b, c, G, M))
            return c
        return run

    def _v5_launch(self, name, data, m, k):
        """Wide-column CSR kernels: one warp per row, locked launch shape."""
        if k not in _R5_WIDTHS:
            raise ValueError(f"{name} supports only 64 and 128 columns, got {k}")
        if name == "wide":
            warps = R5_WIDE["warps"]
            fn = self.kernel[f"wide_{k}_{R5_WIDE['segment']}_{warps}"]
        elif name == "vec":
            warps = R5_VEC_WARPS
            fn = self.kernel[f"vec_{k}_{warps}"]
        else:
            raise ValueError(name)
        blocks = (m + warps - 1)//warps
        if blocks > _I32:
            raise OverflowError("CUDA launch grid exceeds the x dimension limit")
        M = np.int32(m)

        def launch(b, c):
            fn((blocks,), (32*warps,), (*data, b, c, M))
        return launch

    def _compact_launch(self, data, m, k):
        """Shared by packet and direct Compact: same kernel, grid and block."""
        tasks = ((m+1)//2)*((k+3)//4)
        blocks = (tasks+127)//128
        if blocks > _I32:
            raise OverflowError("CUDA launch grid exceeds the x dimension limit")
        fn, grid = self.kernel["compact"], (blocks,)
        M, K = np.int32(m), np.int32(k)
        def launch(b, c):
            fn(grid, (128,), (*data, b, c, M, K))
        return launch

    def _v4_launch(self, method, a, k, layout, budget):
        """Groups of four warps, with signed int32 x-grid bounds."""
        m = a.shape[0]
        M, K = np.int32(m), np.int32(k)
        block = (128,)
        if method == "compact":
            return self._compact_launch(_upload_packet(self.xp, a, layout), m, k)

        if method != "balance":
            raise ValueError(method)
        short_width = 32 if k in (64, 128) else k
        short_blocks = (m*short_width+127)//128
        if short_blocks > _I32:
            raise OverflowError("CUDA launch grid exceeds the x dimension limit")
        data, table, rows, parts, segments, count = _balance_packet(self.xp, a, k, layout, budget)
        tiles = (k+31)//32
        head = (segments*tiles+3)//4
        finish = (count*tiles+3)//4
        if max(short_blocks+head, finish) > _I32:
            raise OverflowError("CUDA launch grid exceeds the x dimension limit")
        fn, merge = self.kernel["balance"], self.kernel["balance_merge"]
        grid, last = (short_blocks+head,), (finish,)
        S, H, R = np.int32(segments), np.int32(head), np.int32(count)
        def launch(b, c):
            fn(grid, block, (*data, b, c, M, K, table, parts, S, H))
            if count:
                merge(last, block, (rows, parts, c, R, S, K))
        return launch

    def _v3_launch(self, method, data, m, k):
        """Bind CSR and launch geometry once. Inputs and outputs stay dynamic."""
        if method not in self.v3_methods:
            raise ValueError(method)
        name = method.removeprefix("packed_")
        if name == "stripe":
            threads = 128
            blocks = ((m+3)//4)*((k+15)//16)
        else:
            threads = 256
            tasks = m*k if name == "csr" else m*((k+3)//4)
            blocks = (tasks+threads-1)//threads
        if blocks > _I32:
            raise OverflowError("CUDA launch grid exceeds the x dimension limit")
        grid, block = (blocks,), (threads,)
        ptr, idx, val = data
        fn, M, K = self.kernel[name], np.int32(m), np.int32(k)

        def launch(b, c):
            fn(grid, block, (ptr, idx, val, b, c, M, K))
        return launch

    def _prepare_kernel(self, a, k, method, budget):
        cp = self.xp
        m, n = a.shape
        M, N, K = map(np.int32, (m, n, k))

        def upload(*args):
            return tuple(cp.asarray(x, order="C") for x in args)

        def launch(name, tasks, args):
            if (tasks+255)//256 > _I32:
                raise OverflowError("CUDA launch grid exceeds the x dimension limit")
            self.kernel[name](((tasks+255)//256,), (256,), args)

        if method == "split":
            starts, dest, ptr, rows = _split(a, k, budget)
            data = upload(starts, dest, a.indices, a.data)
            reduce = upload(ptr, rows)
            parts = cp.empty((int(ptr[-1]), k), dtype=cp.float32)
            tasks, count = dest.size, rows.size

            def run(b):
                c = cp.empty((m, k), dtype=cp.float32)
                launch("split_part", tasks*k, (*data, b, c, parts, np.int32(tasks), K))
                if count:
                    launch("split_finish", count*k, (*reduce, parts, c, np.int32(count), K))
                return c
            return run

        if method == "bsr":
            data = upload(*_bsr(a, budget))
            tasks, dims = ((m+3)//4)*k, (M, N, K)
        elif method == "sell":
            data = upload(*_sell(a, budget))
            tasks, dims = m*k, (M, K)
        elif method in ("csr", "csr4", "ge_crc", "warp_row"):
            _require(4*(m+1) + 8*a.nnz, budget)
            data = upload(a.indptr, a.indices, a.data)
            if method in ("ge_crc", "warp_row"):
                tasks = m*((k+31)//32)*32  # every partial tile needs a full warp
            else:
                tasks = m*k if method == "csr" else m*((k+3)//4)
            dims = (M, K)
        else:
            raise ValueError(method)

        def run(b):
            c = cp.empty((m, k), dtype=cp.float32)
            launch(method, tasks, (*data, b, c, *dims))
            return c
        return run
