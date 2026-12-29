"""R7 coverage. stream7, split_tail7, wide7 and bucket7 on host emulators and
on CUDA.

The host shim runs every CTA with real threads, warp and block barriers and
lane-exchange shuffles, so the kernel bodies of cuda_kernels.cu are the code
under test on both sides. Timing and CUDA compilation need the GPU run.
"""
import ctypes as ct
import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.sparse import csr_matrix

from spmm.cuda_backend import (_R7_NAMES, _R7_WIDTHS, _SOURCE, CUDA, R7_BUCKET_WINDOW, R7_SPLIT, R7_SPLIT_BLOCKS,
                               R7_SPLIT_ROWS, R7_STREAM_COLS, R7_STREAM_V, R7_STREAM_WARPS, R7_W7_WARPS,
                               R7_WIDE_COLS, R7_WIDE_V, _R7_WIDTHS)
from spmm.experiment import check
if __package__:
    from .test_cuda_v3 import check_outputs
    from .test_cuda_v5 import mixed, mock_xp
else:
    from test_cuda_v3 import check_outputs
    from test_cuda_v5 import mixed, mock_xp


STREAM_ORDER = [f"stream7_{k}_{v}_{R7_STREAM_WARPS}" for k in _R7_WIDTHS for v in R7_STREAM_COLS[k]] + [
    "stream7_16_1_8", "stream7_32_1_8", "stream7_64_2_8", "stream7_128_2_8", "stream7_128_4_8"]
_EIGHT = ((64, 1), (64, 2), (128, 2))
WIDE_ORDER = [f"wide7_{k}_{v}_{w}" for k in (64, 128) for v in R7_WIDE_COLS[k]
              for w in (R7_W7_WARPS, 8) if w == R7_W7_WARPS or (k, v) in _EIGHT]
BUCKET_ORDER = [name.replace('wide7', 'bucket7') for name in WIDE_ORDER]
BUILD = ('split7_count', 'split7_offsets', 'split7_build')
MAPS = ('bucket7_map_128', 'bucket7_map_512')
MAIN_ORDER = [f"split7_main_{l}_{s}_{R7_SPLIT['warps']}" for l in (1024, 4096) for s in (256, 512)]
REDUCE_ORDER = [f"split7_reduce_{s}" for s in (256, 512)]
WIDTHS = (1, 4, 16, 32, 64, 128)
OTHER = (2, 3, 5, 8, 12, 24, 33, 48, 100, 256)
ALL_WIDTHS = (1, 2, 3, 4, 5, 8, 12, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 100, 128, 129)

HOST = r"""
#include <algorithm>
#include <cassert>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#define __global__
#define __device__
#define __forceinline__ inline
#define __restrict__
#define __shared__ static
#define SPMM_V4_EMULATOR
#define SPMM_R5_EMULATOR
#define SPMM_R6_EMULATOR
#define SPMM_R7_EMULATOR
struct alignas(16) float4 { float x, y, z, w; };
struct Dim { unsigned x; };
static thread_local Dim blockIdx, blockDim, threadIdx, gridDim;
static inline int min(int a, int b) { return a < b ? a : b; }
struct Barrier {
    std::mutex mutex;
    std::condition_variable cv;
    int count = 0, generation = 0;
    void wait(int lanes) {
        std::unique_lock<std::mutex> lock(mutex);
        const int before = generation;
        if (++count == lanes) {
            count = 0;
            ++generation;
            cv.notify_all();
        } else {
            cv.wait(lock, [&] { return generation != before; });
        }
    }
};
static Barrier warp_barrier[32], cta_barrier;
static int cta_threads;
static void __syncwarp() { warp_barrier[threadIdx.x/32].wait(32); }
static void __syncthreads() { cta_barrier.wait(cta_threads); }
template<class T> T __shfl_sync(unsigned mask, T v, int src) {
    assert(mask == 0xffffffffu && src >= 0 && src < 32);
    static T values[1024];
    const unsigned t = threadIdx.x;
    values[t] = v;
    __syncwarp();
    const T result = values[(t & ~31u) + unsigned(src)];
    __syncwarp();
    return result;
}
template<class T> T __shfl_down_sync(unsigned mask, T v, unsigned offset) {
    assert(mask == 0xffffffffu && offset > 0 && offset < 32);
    static T values[1024];
    const unsigned t = threadIdx.x, lane = t % 32;
    values[t] = v;
    __syncwarp();
    const T result = values[t - lane + (lane + offset < 32 ? lane + offset : lane)];
    __syncwarp();
    return result;
}
static unsigned __match_any_sync(unsigned mask, unsigned v) {
    assert(mask == 0xffffffffu);
    static unsigned values[1024];
    const unsigned t = threadIdx.x, lane = t % 32;
    values[t] = v;
    __syncwarp();
    unsigned same = 0;
    for (unsigned l = 0; l < 32; ++l)
        if (values[t - lane + l] == v) same |= 1u << l;
    __syncwarp();
    return same;
}
static int __popc(unsigned v) { return __builtin_popcount(v); }
static unsigned __lanemask_lt() { return (1u << (threadIdx.x % 32)) - 1u; }
static int atomicAdd(int* p, int v) { return __sync_fetch_and_add(p, v); }
// One CTA at a time, every thread of it concurrently.
template<class Body> static void emulate(unsigned blocks, unsigned threads, Body body) {
    assert(threads <= 1024);
    cta_threads = int(threads);
    for (unsigned blk = 0; blk < blocks; ++blk) {
        std::thread workers[1024];
        for (unsigned t = 0; t < threads; ++t)
            workers[t] = std::thread([=] {
                gridDim.x = blocks; blockDim.x = threads; threadIdx.x = t; blockIdx.x = blk;
                body();
            });
        for (unsigned t = 0; t < threads; ++t) workers[t].join();
    }
}
"""
DRIVE = r"""
typedef void (*StreamFn)(const int*, const int*, const float*, const float*, float*, int);
static const StreamFn STREAM[] = {__STREAM__};
extern "C" void drive_stream(int idx, unsigned blocks, unsigned threads, const int* ptr, const int* cols,
                             const float* val, const float* b, float* c, int m) {
    emulate(blocks, threads, [&] { STREAM[idx](ptr, cols, val, b, c, m); });
}
typedef void (*WideFn)(const int*, const int*, const float*, const float*, float*, int);
static const WideFn WIDE[] = {__WIDE__};
extern "C" void drive_wide(int idx, unsigned blocks, unsigned threads, const int* ptr, const int* cols,
                           const float* val, const float* b, float* c, int m) {
    emulate(blocks, threads, [&] { WIDE[idx](ptr, cols, val, b, c, m); });
}
typedef void (*BucketFn)(const int*, const int*, const float*, const float*, float*, int, const int*);
static const BucketFn BUCKET[] = {__BUCKET__};
extern "C" void drive_bucket(int idx, unsigned blocks, unsigned threads, const int* ptr, const int* cols,
                             const float* val, const float* b, float* c, int m, const int* order) {
    emulate(blocks, threads, [&] { BUCKET[idx](ptr, cols, val, b, c, m, order); });
}
extern "C" void drive_map(int window, unsigned blocks, unsigned threads, const int* ptr, int* order, int m) {
    if (window == 128) emulate(blocks, threads, [&] { bucket7_map_128(ptr, order, m); });
    else emulate(blocks, threads, [&] { bucket7_map_512(ptr, order, m); });
}
extern "C" void drive_count(unsigned blocks, unsigned threads, const int* ptr, int* ucnt, int* mcnt,
                            int* useg, int* mseg, int* bu, int* bm, int m, int limit, int seg, int split) {
    emulate(blocks, threads, [&] { split7_count(ptr, ucnt, mcnt, useg, mseg, bu, bm, m, limit, seg, split); });
}
extern "C" void drive_offsets(unsigned threads, int* bu, int* bm, int nb) {
    emulate(1, threads, [&] { split7_offsets(bu, bm, nb); });
}
extern "C" void drive_build(unsigned blocks, unsigned threads, const int* ptr, const int* ucnt,
                            const int* mcnt, const int* useg, const int* mseg, const int* bu, const int* bm,
                            int* desc, int* total, int m, int limit, int seg, int split) {
    emulate(blocks, threads, [&] { split7_build(ptr, ucnt, mcnt, useg, mseg, bu, bm, desc, total, m, limit, seg, split); });
}
typedef void (*MainFn)(const int*, const int*, const float*, const float*, float*, const int*, const int*,
                       float*, int, int, int, int);
static const MainFn MAIN[] = {__MAIN__};
extern "C" void drive_main(int idx, unsigned blocks, unsigned threads, const int* ptr, const int* cols,
                           const float* val, const float* b, float* c, const int* desc, const int* total,
                           float* partial, int m, int k, int short_blocks, int task_blocks) {
    emulate(blocks, threads, [&] { MAIN[idx](ptr, cols, val, b, c, desc, total, partial, m, k, short_blocks, task_blocks); });
}
typedef void (*ReduceFn)(const int*, const int*, const int*, const float*, float*, int);
static const ReduceFn REDUCE[] = {__REDUCE__};
extern "C" void drive_reduce(int idx, unsigned blocks, unsigned threads, const int* ptr, const int* desc,
                             const int* total, const float* partial, float* c, int k) {
    emulate(blocks, threads, [&] { REDUCE[idx](ptr, desc, total, partial, c, k); });
}
"""


def names(order):
    return ','.join(order)


DRIVE = DRIVE.replace('__STREAM__', names(STREAM_ORDER)).replace('__WIDE__', names(WIDE_ORDER)) \
             .replace('__BUCKET__', names(BUCKET_ORDER)).replace('__MAIN__', names(MAIN_ORDER)) \
             .replace('__REDUCE__', names(REDUCE_ORDER))


def kernels(directory):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    src, so = path/'r7.cpp', path/'r7.so'
    src.write_text(HOST + '\n' + _SOURCE.read_text() + DRIVE)
    subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-shared', '-fPIC',
                    '-fno-strict-aliasing', '-O2', '-pthread', str(src), '-o', str(so)], check=True)
    lib = ct.CDLL(str(so))
    pointers = [ct.c_void_p]*5
    lib.drive_stream.restype = None
    lib.drive_stream.argtypes = [ct.c_int]*3 + pointers + [ct.c_int]
    lib.drive_wide.restype = None
    lib.drive_wide.argtypes = [ct.c_int]*3 + pointers + [ct.c_int]
    lib.drive_bucket.restype = None
    lib.drive_bucket.argtypes = [ct.c_int]*3 + pointers + [ct.c_int, ct.c_void_p]
    lib.drive_map.restype = None
    lib.drive_map.argtypes = [ct.c_int, ct.c_uint] + [ct.c_void_p]*3 + [ct.c_int]
    lib.drive_count.restype = None
    lib.drive_count.argtypes = [ct.c_uint]*2 + [ct.c_void_p]*7 + [ct.c_int]*4
    lib.drive_offsets.restype = None
    lib.drive_offsets.argtypes = [ct.c_uint, ct.c_void_p, ct.c_void_p, ct.c_int]
    lib.drive_build.restype = None
    lib.drive_build.argtypes = [ct.c_uint]*2 + [ct.c_void_p]*9 + [ct.c_int]*4
    lib.drive_main.restype = None
    lib.drive_main.argtypes = [ct.c_int]*3 + pointers + [ct.c_void_p]*3 + [ct.c_int]*4
    lib.drive_reduce.restype = None
    lib.drive_reduce.argtypes = [ct.c_int]*3 + [ct.c_void_p]*5 + [ct.c_int]

    def address(x):
        return x.ctypes.data if isinstance(x, np.ndarray) else None

    def stream(name):
        index = STREAM_ORDER.index(name)
        def call(grid, block, args):
            ptr, cols, val, b, c, m = args
            lib.drive_stream(index, grid[0], block[0], *map(address, (ptr, cols, val, b, c)), int(m))
        return call

    def wide(name):
        index = WIDE_ORDER.index(name)
        def call(grid, block, args):
            ptr, cols, val, b, c, m = args
            lib.drive_wide(index, grid[0], block[0], *map(address, (ptr, cols, val, b, c)), int(m))
        return call

    def bucket(name):
        index = BUCKET_ORDER.index(name)
        def call(grid, block, args):
            ptr, cols, val, b, c, m, order = args
            lib.drive_bucket(index, grid[0], block[0], *map(address, (ptr, cols, val, b, c)), int(m),
                             order.ctypes.data)
        return call

    def mapping(grid, block, args):
        ptr, order, m = args
        lib.drive_map(block[0], grid[0], block[0], *map(address, (ptr, order)), int(m))

    def count(grid, block, args):
        ptr, ucnt, mcnt, useg, mseg, bu, bm, m, limit, seg, split = args
        lib.drive_count(grid[0], block[0], *map(address, (ptr, ucnt, mcnt, useg, mseg, bu, bm)),
                        int(m), int(limit), int(seg), int(split))

    def offsets(grid, block, args):
        bu, bm, nb = args
        lib.drive_offsets(block[0], *map(address, (bu, bm)), int(nb))

    def build(grid, block, args):
        ptr, ucnt, mcnt, useg, mseg, bu, bm, desc, total, m, limit, seg, split = args
        lib.drive_build(grid[0], block[0], *map(address, (ptr, ucnt, mcnt, useg, mseg, bu, bm, desc, total)),
                        int(m), int(limit), int(seg), int(split))

    def main(name):
        index = MAIN_ORDER.index(name)
        def call(grid, block, args):
            ptr, cols, val, b, c, desc, total, partial, m, k, short, task = args
            lib.drive_main(index, grid[0], block[0], *map(address, (ptr, cols, val, b, c, desc, total, partial)),
                           int(m), int(k), int(short), int(task))
        return call

    def reduce(name):
        index = REDUCE_ORDER.index(name)
        def call(grid, block, args):
            ptr, desc, total, partial, c, k = args
            lib.drive_reduce(index, grid[0], block[0], *map(address, (ptr, desc, total, partial, c)), int(k))
        return call
    return ({name: stream(name) for name in STREAM_ORDER} | {name: wide(name) for name in WIDE_ORDER}
            | {name: bucket(name) for name in BUCKET_ORDER} | {f'bucket7_map_{w}': mapping for w in (128, 512)}
            | dict(split7_count=count, split7_offsets=offsets, split7_build=build)
            | {name: main(name) for name in MAIN_ORDER} | {name: reduce(name) for name in REDUCE_ORDER})


def backend_on(kernels_):
    gpu = CUDA.__new__(CUDA)
    xp = mock_xp()
    xp.zeros = np.zeros
    # The stream7 upload path needs the pinned allocator and the async copy of
    # the v5 mock as well as a stream handle.
    xp.cuda.Device=lambda: SimpleNamespace(id=0)
    xp.cuda.get_current_stream=lambda: gpu.stream
    gpu.xp = xp
    gpu.stream = SimpleNamespace(ptr=0)
    gpu.device_id = 0
    gpu.kernel = kernels_
    gpu.array, gpu.host = np.asarray, np.asarray
    return gpu


def shared(m, n=200, period=2):
    """m rows in groups of four: every group shares its columns, or alternates."""
    base = np.array([1, 5, 9])
    rows = [base + 40*(i % period) for i in range(m)]
    lengths = [len(r) for r in rows]
    return csr_matrix((np.ones(sum(lengths)), np.concatenate(rows), np.r_[0, np.cumsum(lengths)]),
                      shape=(m, n), dtype='f')


def lengths_case(lengths, cols=3000, seed=701, sign=False):
    """Sorted unique columns per row; with sign, alternating +1/-1 and a final +1."""
    rng = np.random.default_rng(seed)
    cols = max(cols, int(max(lengths)) + 1000)
    parts = [np.sort(rng.choice(cols, int(d), replace=False)) for d in lengths]
    ptr = np.r_[0, np.cumsum(lengths)].astype(np.int32)
    idx = np.concatenate(parts).astype(np.int32) if parts else np.zeros(0, np.int32)
    if sign:
        data = np.ones(len(idx), np.float32)
        start = 0
        for d in lengths:
            block = np.ones(int(d), np.float32)
            block[:d//2*2:2] = 1.
            block[1:d//2*2:2] = -1.
            if d:
                block[-1] = 1.
            data[start:start+d] = block
            start += d
    else:
        data = rng.uniform(-1, 1, len(idx)).astype(np.float32)
    return csr_matrix((data, idx, ptr), shape=(len(lengths), cols))


def cases():
    """Boundary lengths of split_tail7: 255/256/257, L-1/L/L+1 for both limits,
    non-multiples of both segments, one ultra row, empty rows, odd row count."""
    yield mixed()
    yield mixed(300)[:9]
    yield mixed(600)[7:]
    yield csr_matrix((3, 40), dtype='f')
    yield csr_matrix((1, 5), dtype='f')
    yield lengths_case([255, 256, 257, 0, 1023, 1024, 1025, 511, 512, 513, 4095, 4096, 4097, 1, 0])
    yield lengths_case([0, 0, 0, 32768, 0], sign=True)
    yield lengths_case([8193], sign=True)
    yield lengths_case([1025, 1025, 257, 769, 0, 4097, 65536 + 1, 7], seed=702)
    yield lengths_case([1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7])
    for m in (1, 2, 3, 5, 8, 9, 33, 129):
        yield shared(m)
    rng = np.random.default_rng(703)
    for m in (1, 5, 17, 64):
        ls = rng.integers(0, 9, m)
        cols = np.concatenate([np.sort(rng.choice(300, int(d), replace=False)) for d in ls])
        a = csr_matrix((rng.uniform(-1, 1, len(cols)).astype('f'), cols, np.r_[0, np.cumsum(ls)]),
                       shape=(m, 300))
        a.sort_indices()
        yield a


def reference(a, b):
    return a.astype('d') @ b.astype('d'), abs(a.astype('d')) @ abs(b)


def prepare(gpu, method):
    return lambda a, k: gpu._prepare_r7(a, k, method, 1 << 28)


def split_state(gpu, a, k, limit, seg, split=1):
    """The device-side task build, step by step, through the emulated kernels."""
    m = a.shape[0]
    blocks = (m + R7_SPLIT_ROWS - 1)//R7_SPLIT_ROWS
    kernel = gpu.kernel
    ucnt, mcnt, useg, mseg = (np.zeros(m, np.int32) for _ in range(4))
    bu, bm = np.zeros(blocks, np.int32), np.zeros(blocks, np.int32)
    kernel['split7_count']((blocks,), (R7_SPLIT_ROWS,),
                           (a.indptr, ucnt, mcnt, useg, mseg, bu, bm, np.int32(m), np.int32(limit),
                            np.int32(seg), np.int32(split)))
    kernel['split7_offsets']((1,), (R7_SPLIT_ROWS,), (bu, bm, np.int32(blocks)))
    z = a.nnz
    ultra = (z + seg - 1)//seg + z//(limit + 1)
    desc = np.full(4*(ultra + z//257), -7, np.int32)
    total = np.zeros(2, np.int32)
    kernel['split7_build']((min(blocks, 1024),), (R7_SPLIT_ROWS,),
                           (a.indptr, ucnt, mcnt, useg, mseg, bu, bm, desc, total, np.int32(m),
                            np.int32(limit), np.int32(seg), np.int32(split)))
    return ucnt, mcnt, useg, bu, bm, desc, total


def expected_tasks(a, limit, seg, split=True):
    """Independent host description of the task list."""
    lengths = np.diff(a.indptr)
    desc = []
    for r, length in enumerate(lengths):
        if length > limit:
            first = len(desc)
            if split:
                for start in range(a.indptr[r], a.indptr[r+1], seg):
                    desc.append((r, start, min(start + seg, int(a.indptr[r+1])), first))
            else:
                desc.append((r, int(a.indptr[r]), int(a.indptr[r+1]), -1))
    ultra = len(desc)
    for r, length in enumerate(lengths):
        if 256 < length <= limit:
            desc.append((r, int(a.indptr[r]), int(a.indptr[r+1]), -1))
    return desc, ultra


# The emulator runs every CTA with real threads and takes about half an hour;
# SPMM_R7_HOST=0 skips it for a quick re-check of the rest of the suite. The
# formal campaign never sets it.
@unittest.skipIf(os.environ.get('SPMM_R7_HOST') == '0', 'host emulator suite skipped by SPMM_R7_HOST=0')
class TestSeventhHost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.holder = tempfile.TemporaryDirectory()
        cls.gpu = backend_on(kernels(Path(cls.holder.name)/'r7'))

    @classmethod
    def tearDownClass(cls):
        cls.holder.cleanup()

    def test_kernel_names(self):
        self.assertEqual(STREAM_ORDER, [f'stream7_{k}_{v}_{R7_STREAM_WARPS}' for k in _R7_WIDTHS
                                        for v in R7_STREAM_COLS[k]]
                         + ['stream7_16_1_8', 'stream7_32_1_8', 'stream7_64_2_8', 'stream7_128_2_8', 'stream7_128_4_8'])
        # Locked by the calibration sweep (development record, section 9).
        self.assertEqual(R7_STREAM_V, {1: 1, 4: 1, 16: 1, 32: 1, 64: 2, 128: 2})
        self.assertEqual(R7_WIDE_V, {64: 2, 128: 2})
        self.assertEqual(len(set(WIDE_ORDER)), len(WIDE_ORDER))
        self.assertEqual(set(_R7_NAMES), set(STREAM_ORDER) | set(WIDE_ORDER) | set(BUCKET_ORDER) | set(MAIN_ORDER)
                                            | set(REDUCE_ORDER) | set(BUILD) | set(MAPS))
        self.assertTrue(set(_R7_NAMES) <= set(self.gpu.kernel))

    def test_task_build_matches_the_host_description(self):
        gpu = self.gpu
        for a in (mixed(), lengths_case([255, 256, 257, 1023, 1024, 1025, 511, 512, 513, 4095, 4096, 4097, 1]),
                  lengths_case([0, 0, 0, 32768, 0], sign=True), lengths_case([300, 700, 0, 2049, 1024, 257])):
            m = a.shape[0]
            for limit in (1024, 4096):
                for seg in (256, 512):
                    for split in (1, 0):
                        with self.subTest(shape=a.shape, limit=limit, seg=seg, split=split):
                            ucnt, mcnt, useg, bu, bm, desc, total = split_state(gpu, a, 1, limit, seg, split)
                            wanted, ultra = expected_tasks(a, limit, seg, bool(split))
                            lengths = np.diff(a.indptr)
                            np.testing.assert_array_equal(mcnt, (lengths > 256) & (lengths <= limit))
                            np.testing.assert_array_equal(ucnt, [0 if d <= limit else
                                                                 (int(-(-d//seg)) if split else 1) for d in lengths])
                            # Block-local inclusive prefix plus the block offsets is the global prefix.
                            blocks = (m + R7_SPLIT_ROWS - 1)//R7_SPLIT_ROWS
                            global_ = np.cumsum(ucnt, dtype=np.int64)
                            for b in range(blocks):
                                part = global_[b*R7_SPLIT_ROWS:(b+1)*R7_SPLIT_ROWS]
                                self.assertEqual(int(part[-1]), int(useg[min((b+1)*R7_SPLIT_ROWS, m)-1]) + int(bu[b]))
                            self.assertEqual((int(total[0]), int(total[1])), (len(wanted), ultra))
                            got = desc[:4*len(wanted)].reshape(-1, 4)
                            np.testing.assert_array_equal(got[:, 0], [d[0] for d in wanted])
                            np.testing.assert_array_equal(got[:, 1], [d[1] for d in wanted])
                            np.testing.assert_array_equal(got[:, 2], [d[2] for d in wanted])
                            np.testing.assert_array_equal(got[:, 3], [d[3] for d in wanted])

    def test_bucket_map_is_a_stable_sort_inside_windows(self):
        gpu = self.gpu
        rng = np.random.default_rng(704)
        for m in (1, 7, 128, 129, 511, 512, 513, 1000):
            ls = rng.choice([0, 1, 3, 8, 9, 20, 32, 33, 100, 256, 257, 1000], m)
            a = lengths_case(ls, cols=4000, seed=int(m))
            for window in (128, 512):
                with self.subTest(m=m, window=window):
                    order = np.full(m, -1, np.int32)
                    gpu.kernel[f'bucket7_map_{window}'](((m+window-1)//window,), (window,),
                                                        (a.indptr, order, np.int32(m)))
                    lengths = np.diff(a.indptr)
                    cls = sum((lengths > cut).astype(np.int64) for cut in (0, 8, 32, 256))
                    want = []
                    for start in range(0, m, window):
                        part = np.arange(start, min(start+window, m))
                        want.extend(part[np.argsort(cls[part], kind='stable')])
                    np.testing.assert_array_equal(order, want)

    def test_kernel_bodies(self):
        gpu = self.gpu
        rng = np.random.default_rng(705)
        for a in cases():
            m = a.shape[0]
            for k in WIDTHS:
                b = rng.standard_normal((a.shape[1], k), dtype='f')
                ref, scale = reference(a, b)
                for name in STREAM_ORDER:
                    if int(name.split('_')[1]) != k or name.endswith('_8'):
                        continue
                    with self.subTest(name=name, k=k, shape=a.shape):
                        c = np.full((m, k), np.nan, np.float32)
                        v = int(name.split('_')[2])
                        gpu.kernel[name](((m*(k//v) + 127)//128,), (128,),
                                         (a.indptr, a.indices, a.data, b, c, np.int32(m)))
                        check(c, ref, scale)
                if k in (64, 128):
                    for prefix, order_list in (('wide7', WIDE_ORDER), ('bucket7', BUCKET_ORDER)):
                        order = np.arange(m, dtype=np.int32)
                        if prefix == 'bucket7':
                            order = np.full(m, -1, np.int32)
                            gpu.kernel[f'bucket7_map_{R7_BUCKET_WINDOW}'](((m+R7_BUCKET_WINDOW-1)//R7_BUCKET_WINDOW,),
                                                                           (R7_BUCKET_WINDOW,), (a.indptr, order, np.int32(m)))
                        for name in order_list:
                            if int(name.split('_')[1]) != k:
                                continue
                            with self.subTest(name=name, k=k, shape=a.shape):
                                c = np.full((m, k), np.nan, np.float32)
                                v, warps = int(name.split('_')[2]), int(name.split('_')[3])
                                team = k//(32*v)
                                gpu.kernel[name](((m*team + warps - 1)//warps,), (32*warps,),
                                                 (a.indptr, a.indices, a.data, b, c, np.int32(m), order)
                                                 if prefix == 'bucket7' else
                                                 (a.indptr, a.indices, a.data, b, c, np.int32(m)))
                                check(c, ref, scale)
                for name in MAIN_ORDER:
                    limit, seg = int(name.split('_')[2]), int(name.split('_')[3])
                    with self.subTest(name=name, k=k, shape=a.shape):
                        c = np.full((m, k), np.nan, np.float32)
                        ucnt, mcnt, useg, bu, bm, desc, total = split_state(gpu, a, k, limit, seg)
                        tasks, segments = int(total[0]), int(total[1])
                        tiles = (k+31)//32
                        partial = np.full((max(tasks, 1)*tiles, 32), np.nan, np.float32)
                        threads = 32*R7_SPLIT['warps']
                        short = ((m if k == 1 else ((m+1)//2)*((k+3)//4)) + threads - 1)//threads
                        task = min(tasks*tiles, R7_SPLIT_BLOCKS) or 1
                        gpu.kernel[name]((short+task,), (threads,),
                                         (a.indptr, a.indices, a.data, b, c, desc, total, partial, np.int32(m),
                                          np.int32(k), np.int32(short), np.int32(task)))
                        # Ultra segments (the first total[1] tasks) write private
                        # partials for the columns of their tile; medium rows and
                        # the columns beyond k of a narrow tile stay untouched.
                        used = partial[:segments*tiles, :min(k, 32)]
                        self.assertEqual(np.isnan(used).sum(), 0 if segments else used.size)
                        rest = np.concatenate([partial[segments*tiles:].ravel(),
                                               partial[:segments*tiles, min(k, 32):].ravel()])
                        self.assertTrue(np.isnan(rest).all())
                        gpu.kernel[f'split7_reduce_{seg}']((max((segments*tiles+7)//8, 1),), (256,),
                                                           (a.indptr, desc, total, partial.ravel(), c, np.int32(k)))
                        check(c, ref, scale)

    def test_single_cta_control_writes_every_row_itself(self):
        gpu = self.gpu
        a = lengths_case([0, 5, 257, 1025, 32768, 4097, 1])
        rng = np.random.default_rng(706)
        for k in (1, 4, 32, 128):
            b = rng.standard_normal((a.shape[1], k), dtype='f')
            ref, scale = reference(a, b)
            c = np.full((a.shape[0], k), np.nan, np.float32)
            ucnt, mcnt, useg, bu, bm, desc, total = split_state(gpu, a, k, 4096, 512, split=0)
            tasks = int(total[0])
            self.assertTrue((desc[:4*tasks].reshape(-1, 4)[:, 3] == -1).all())
            partial = np.full((tasks*((k+31)//32), 32), np.nan, np.float32)
            threads = 256
            short = ((a.shape[0] if k == 1 else ((a.shape[0]+1)//2)*((k+3)//4)) + threads - 1)//threads
            task = min(tasks*((k+31)//32), R7_SPLIT_BLOCKS)
            gpu.kernel['split7_main_4096_512_8']((short+task,), (threads,),
                                                 (a.indptr, a.indices, a.data, b, c, desc, total, partial,
                                                  np.int32(a.shape[0]), np.int32(k), np.int32(short), np.int32(task)))
            self.assertTrue(np.isnan(partial).all())
            gpu.kernel['split7_reduce_512']((1,), (256,), (a.indptr, desc, total, partial.ravel(), c, np.int32(k)))
            check(c, ref, scale)

    def test_plans_and_rejected_widths(self):
        gpu = self.gpu
        # Every lane of stream7 walks the whole row and split_tail7 launches
        # one CTA per task in the emulator, so the plan tests use short case
        # lists; test_kernel_bodies covers every kernel body on all cases.
        short = [*list(cases())[:7], shared(5), shared(9)]
        lighter = [*list(cases())[:5], shared(5)]
        check_all(self, gpu, prepare(gpu, 'stream7'), WIDTHS, 'stream7', short)
        check_all(self, gpu, prepare(gpu, 'stream7_pinned'), WIDTHS, 'stream7_pinned', short)
        # stream7_compact runs the R3 compact kernel, which is outside the R7
        # emulator block; TestSeventhDevice covers the mapping control.
        check_all(self, gpu, prepare(gpu, 'split_tail7'), (*WIDTHS, 3), 'split_tail7', lighter)
        check_all(self, gpu, prepare(gpu, 'split7_single'), (*WIDTHS, 3), 'split7_single', lighter)
        check_all(self, gpu, prepare(gpu, 'wide7'), (64, 128), 'wide7')
        check_all(self, gpu, prepare(gpu, 'bucket7'), (64, 128), 'bucket7')
        for k in OTHER:
            for method in ('stream7', 'stream7_pinned'):
                with self.subTest(method=method, k=k), self.assertRaisesRegex(ValueError, r'stream7\S* supports only'):
                    gpu.prepare(mixed(), k, method)
            for method in ('wide7', 'bucket7'):
                with self.subTest(method=method, k=k), self.assertRaisesRegex(ValueError, '64 and 128'):
                    gpu.prepare(mixed(), k, method)
        for method in ('stream7', 'wide7', 'bucket7'):
            with self.subTest(method=method, k=0), self.assertRaises(ValueError):
                gpu.prepare(mixed(), 0, method)
        # A budget below the resident bytes is refused before any upload.
        a = mixed()
        m, z = a.shape[0], a.nnz
        need = dict(stream7=4*(m+1+2*z), stream7_pinned=4*(m+1+2*z), split_tail7=4*(m+1)+8*z + 16*m +
                    4*(4*(((z+511)//512)+z//4097+z//257) + 32*max((z+511)//512+z//4097, 1)*((64+31)//32) + 2 +
                       2*((m+R7_SPLIT_ROWS-1)//R7_SPLIT_ROWS)),
                    wide7=4*(m+1)+8*z, bucket7=4*(m+1)+8*z+4*m)
        for method, size in need.items():
            with self.subTest(method=method), self.assertRaises(MemoryError):
                gpu._prepare_r7(a, 64, method, size-1)
        self.assertEqual(gpu._prepare_r7(a, 64, 'split_tail7', need['split_tail7'])(
            np.zeros((a.shape[1], 64), np.float32)).shape, (m, 64))

    def test_launches_use_only_the_registered_kernels(self):
        """No hidden path: every call of a plan launches exactly its own kernels."""
        gpu = self.gpu
        a = mixed()
        log = []
        real = dict(gpu.kernel)
        def record(name):
            def call(grid, block, args):
                log.append(name)
                real[name](grid, block, args)
            return call
        gpu.kernel = {name: record(name) for name in real}
        for method, k, per_call, in_prep in (
                ('stream7', 32, ['stream7_32_1_4'], []), ('stream7_pinned', 4, ['stream7_4_1_4'], []),
                ('wide7', 128, ['wide7_128_2_4'], []),
                ('bucket7', 64, ['bucket7_64_2_4'], ['bucket7_map_512']),
                ('split_tail7', 16, ['split7_main_4096_512_8', 'split7_reduce_512'],
                 ['split7_count', 'split7_offsets', 'split7_build']),
                ('split7_single', 64, ['split7_main_4096_512_8', 'split7_reduce_512'],
                 ['split7_count', 'split7_offsets', 'split7_build'])):
            with self.subTest(method=method):
                log.clear()
                plan = prepare(gpu, method)(a, k)
                self.assertEqual(log, in_prep)
                log.clear()
                plan(np.zeros((a.shape[1], k), np.float32))
                self.assertEqual(log, per_call)

    def test_wide7_without_a_map_equals_the_same_kernel_through_bucket(self):
        """The bucket kernel on the identity map is the wide kernel."""
        gpu = self.gpu
        a = mixed(300)
        rng = np.random.default_rng(707)
        for k in (64, 128):
            b = gpu.array(rng.standard_normal((a.shape[1], k), dtype='f'))
            c1 = np.empty((a.shape[0], k), np.float32)
            c2 = np.empty((a.shape[0], k), np.float32)
            data = (a.indptr, a.indices, a.data)
            v, warps = R7_WIDE_V[k], R7_W7_WARPS
            blocks = (a.shape[0]*(k//(32*v)) + warps - 1)//warps
            gpu.kernel[f'wide7_{k}_{v}_{warps}']((blocks,), (32*warps,), (*data, b, c1, np.int32(a.shape[0])))
            gpu.kernel[f'bucket7_{k}_{v}_{warps}']((blocks,), (32*warps,),
                                                   (*data, b, c2, np.int32(a.shape[0]), np.arange(a.shape[0], dtype=np.int32)))
            np.testing.assert_array_equal(c1, c2)


def check_all(test, backend, plan, widths, name, case_list=None):
    rng = np.random.default_rng(708)
    xp = backend.xp
    for a in cases() if case_list is None else case_list:
        for k in widths:
            b = backend.array(rng.standard_normal((a.shape[1], k), dtype='f'))
            with test.subTest(name=name, k=k, shape=a.shape):
                check_outputs(plan(a, k), a, b, backend.host)
            if k % 4 == 0 and a.nnz:
                # Contiguous, but the first address is not 16 bytes aligned.
                offset = xp.empty(b.size + 1, dtype='f')[1:].reshape(b.shape)
                offset[:] = b
                address = offset.ctypes.data if isinstance(offset, np.ndarray) else offset.data.ptr
                test.assertNotEqual(address % 16, 0)
                check_outputs(plan(a, k), a, offset, backend.host)


def wide_rows(rows=1024*256+6, per=7, cols=4096):
    """More rows than 1024 scan blocks of 256: every block must be launched."""
    idx=((np.arange(rows)[:,None]*13+np.arange(per)[None,:])%cols).astype(np.int32)
    a=csr_matrix((np.full(rows*per,0.5,np.float32),idx.ravel(),np.arange(0,per*(rows+1),per,dtype=np.int32)),
                 shape=(rows,cols))
    a.sort_indices()
    return a


class TestSeventhDevice(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('SPMM_REQUIRE_CUDA') == '1'
                         or importlib.util.find_spec('cupy'), 'CUDA hardware required')
    @unittest.skipUnless(os.environ.get('SPMM_REQUIRE_CUDA') == '1'
                         or importlib.util.find_spec('cupy'), 'CUDA hardware required')
    def test_split_counts_every_row_beyond_1024_blocks(self):
        """Regression of the smoke fault: 524,288 rows left the rows beyond
        block 1023 uncounted and the task build read uninitialised totals."""
        gpu=CUDA()
        a=wide_rows()
        rng=np.random.default_rng(709)
        for method in ('split_tail7','split7_single'):
            for k in (4,32):
                b=gpu.array(rng.standard_normal((a.shape[1],k),dtype='f'))
                c=gpu.host(gpu.prepare(a,k,method)(b))
                ref,scale=reference(a,gpu.host(b))
                check(c,ref,scale)

    def test_gpu(self):
        gpu = CUDA()
        self.assertTrue(set(_R7_NAMES) <= set(gpu.kernel))
        for method, widths in (('stream7', WIDTHS), ('stream7_pinned', WIDTHS), ('stream7_compact', ALL_WIDTHS),
                               ('split_tail7', ALL_WIDTHS), ('split7_single', ALL_WIDTHS),
                               ('wide7', (64, 128)), ('bucket7', (64, 128))):
            check_all(self, gpu, lambda a, k, m=method: gpu.prepare(a, k, m), widths, method)
        a = mixed()
        for k in OTHER:
            for method in ('stream7', 'stream7_pinned'):
                with self.subTest(method=method, k=k), self.assertRaises(ValueError):
                    gpu.prepare(a, k, method)
            for method in ('wide7', 'bucket7'):
                with self.subTest(method=method, k=k), self.assertRaises(ValueError):
                    gpu.prepare(a, k, method)
        with self.assertRaises(MemoryError):
            gpu._prepare_r7(a, 64, 'stream7', 4*(a.shape[0]+1+2*a.nnz) - 1)
        for method in ('stream7', 'split_tail7', 'wide7', 'bucket7'):
            plan = gpu.prepare(a, 64, method)
            b = gpu.xp.ones((a.shape[1], 64), dtype='f')
            with gpu.xp.cuda.Stream(non_blocking=True), self.assertRaises(RuntimeError):
                plan(b)
        info = gpu.metadata()['r7']
        self.assertEqual(info['split_tail7']['limit'], R7_SPLIT['limit'])
        self.assertEqual(info['stream7']['columns_per_lane'], R7_STREAM_V)
        self.assertEqual(info['bucket7']['window'], R7_BUCKET_WINDOW)


if __name__ == '__main__':
    unittest.main()
