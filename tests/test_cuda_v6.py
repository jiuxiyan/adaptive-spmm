"""R6 coverage. tail_cta, merge4 and sorted_vec on host emulators and on CUDA.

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

from spmm.cuda_backend import (_R6_MERGE4, _R6_NAMES, _R6_TAIL_NAMES, _SOURCE, CUDA, R6_MERGE4_WARPS,
                               R6_TAIL, R6_TAIL_BLOCKS, R5_VEC_WARPS)
from spmm.experiment import check
if __package__:
    from .test_cuda_v3 import check_outputs
    from .test_cuda_v5 import mixed, mock_xp
else:
    from test_cuda_v3 import check_outputs
    from test_cuda_v5 import mixed, mock_xp


TAIL_ORDER = list(_R6_TAIL_NAMES)
MERGE_ORDER = [f"merge4_{k}_{s}_{v}_{R6_MERGE4_WARPS}" for k, (s, v) in _R6_MERGE4.items()] + [
    "merge4_64_32_1_4", "merge4_128_32_1_4"]
VEC_ORDER = [f"vec_sorted_{k}_{R5_VEC_WARPS}" for k in (64, 128)]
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
static Barrier warp_barrier[8], cta_barrier;
static int cta_threads;
static void __syncwarp() { warp_barrier[threadIdx.x/32].wait(32); }
static void __syncthreads() { cta_barrier.wait(cta_threads); }
template<class T> T __shfl_sync(unsigned mask, T v, int src) {
    assert(mask == 0xffffffffu && src >= 0 && src < 32);
    static T values[256];
    const unsigned t = threadIdx.x;
    values[t] = v;
    __syncwarp();
    const T result = values[(t & ~31u) + unsigned(src)];
    __syncwarp();
    return result;
}
template<class T> T __shfl_down_sync(unsigned mask, T v, unsigned offset) {
    assert(mask == 0xffffffffu && offset > 0 && offset < 32);
    static T values[256];
    const unsigned t = threadIdx.x, lane = t % 32;
    values[t] = v;
    __syncwarp();
    const T result = values[t - lane + (lane + offset < 32 ? lane + offset : lane)];
    __syncwarp();
    return result;
}
static int atomicAdd(int* p, int v) { return __sync_fetch_and_add(p, v); }
// One CTA at a time, every thread of it concurrently.
template<class Body> static void emulate(unsigned blocks, unsigned threads, Body body) {
    assert(threads <= 256);
    cta_threads = int(threads);
    for (unsigned blk = 0; blk < blocks; ++blk) {
        std::thread workers[256];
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
typedef void (*TailFn)(const int*, const int*, const float*, const float*, float*, const int*, const int*, int, int, int, int);
static const TailFn TAIL[] = {tail_cta_128_4, tail_cta_128_8, tail_cta_256_4, tail_cta_256_8,
                              tail_cta_512_4, tail_cta_512_8};
extern "C" void drive_tail(int idx, unsigned blocks, unsigned threads, const int* ptr, const int* cols,
                           const float* val, const float* b, float* c, const int* queue, const int* count,
                           int m, int k, int short_blocks, int long_blocks) {
    emulate(blocks, threads, [&] { TAIL[idx](ptr, cols, val, b, c, queue, count, m, k, short_blocks, long_blocks); });
}
extern "C" void drive_queue(unsigned blocks, unsigned threads, const int* ptr, int* queue, int* count,
                            int m, int limit) {
    emulate(blocks, threads, [&] { tail_queue(ptr, queue, count, m, limit); });
}
typedef void (*MergeFn)(const int*, const int*, const float*, const float*, float*, int);
static const MergeFn MERGE[] = {merge4_1_1_1_4, merge4_4_4_1_4, merge4_16_16_1_4, merge4_32_32_1_4,
                                merge4_64_32_2_4, merge4_128_32_4_4, merge4_64_32_1_4, merge4_128_32_1_4};
extern "C" void drive_merge(int idx, unsigned blocks, unsigned threads, const int* ptr, const int* cols,
                            const float* val, const float* b, float* c, int m) {
    emulate(blocks, threads, [&] { MERGE[idx](ptr, cols, val, b, c, m); });
}
typedef void (*VecFn)(const int*, const int*, const float*, const float*, float*, int, const int*);
static const VecFn VEC[] = {vec_sorted_64_4, vec_sorted_128_4};
extern "C" void drive_vec_sorted(int idx, unsigned blocks, unsigned threads, const int* ptr, const int* cols,
                                 const float* val, const float* b, float* c, int m, const int* order) {
    emulate(blocks, threads, [&] { VEC[idx](ptr, cols, val, b, c, m, order); });
}
// The direct vector kernel of R5, for the sorted twin comparison.
typedef void (*VecFn0)(const int*, const int*, const float*, const float*, float*, int);
static const VecFn0 VEC0[] = {vec_64_4, vec_128_4};
extern "C" void drive_vec(int idx, unsigned blocks, unsigned threads, const int* ptr, const int* cols,
                           const float* val, const float* b, float* c, int m) {
    emulate(blocks, threads, [&] { VEC0[idx](ptr, cols, val, b, c, m); });
}
extern "C" void drive_first(unsigned blocks, unsigned threads, const int* ptr, const int* idx,
                            int* first, int m) {
    blockDim.x = threads;
    for (blockIdx.x = 0; blockIdx.x < blocks; ++blockIdx.x)
        for (threadIdx.x = 0; threadIdx.x < threads; ++threadIdx.x) first_column(ptr, idx, first, m);
}
extern "C" void drive_permute(unsigned blocks, unsigned threads, const int* ptr, const int* idx,
                              const float* val, const int* sptr, const int* sstart, int* sidx,
                              float* sval, int m, int nnz) {
    blockDim.x = threads;
    for (blockIdx.x = 0; blockIdx.x < blocks; ++blockIdx.x)
        for (threadIdx.x = 0; threadIdx.x < threads; ++threadIdx.x)
            permute_rows(ptr, idx, val, sptr, sstart, sidx, sval, m, nnz);
}
"""


def kernels(directory):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    src, so = path/'r6.cpp', path/'r6.so'
    src.write_text(HOST + '\n' + _SOURCE.read_text() + DRIVE)
    subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-shared', '-fPIC',
                    '-fno-strict-aliasing', '-O2', '-pthread', str(src), '-o', str(so)], check=True)
    lib = ct.CDLL(str(so))
    pointers = [ct.c_void_p]*5
    lib.drive_tail.restype = None
    lib.drive_tail.argtypes = [ct.c_int]*3 + pointers + [ct.c_void_p]*2 + [ct.c_int]*4
    lib.drive_queue.restype = None
    lib.drive_queue.argtypes = [ct.c_uint]*2 + [ct.c_void_p]*3 + [ct.c_int]*2
    lib.drive_merge.restype = None
    lib.drive_merge.argtypes = [ct.c_int]*3 + pointers + [ct.c_int]
    lib.drive_vec_sorted.restype = None
    lib.drive_vec_sorted.argtypes = [ct.c_int]*3 + pointers + [ct.c_int, ct.c_void_p]
    lib.drive_vec.restype = None
    lib.drive_vec.argtypes = [ct.c_int]*3 + pointers + [ct.c_int]
    lib.drive_first.restype = None
    lib.drive_first.argtypes = [ct.c_uint]*2 + [ct.c_void_p]*3 + [ct.c_int]
    lib.drive_permute.restype = None
    lib.drive_permute.argtypes = [ct.c_uint]*2 + [ct.c_void_p]*7 + [ct.c_int]*2

    def address(x):
        return x.ctypes.data if isinstance(x, np.ndarray) else None

    def tail(name):
        index = TAIL_ORDER.index(name)
        def call(grid, block, args):
            ptr, cols, val, b, c, queue, count, m, k, short, long_ = args
            lib.drive_tail(index, grid[0], block[0], *map(address, (ptr, cols, val, b, c, queue, count)),
                           int(m), int(k), int(short), int(long_))
        return call

    def queue(grid, block, args):
        ptr, out, count, m, limit = args
        lib.drive_queue(grid[0], block[0], *map(address, (ptr, out, count)), int(m), int(limit))

    def merge(name):
        index = MERGE_ORDER.index(name)
        def call(grid, block, args):
            ptr, cols, val, b, c, m = args
            lib.drive_merge(index, grid[0], block[0], *map(address, (ptr, cols, val, b, c)), int(m))
        return call

    def vec(name):
        index = VEC_ORDER.index(name)
        def call(grid, block, args):
            ptr, cols, val, b, c, m, order = args
            lib.drive_vec_sorted(index, grid[0], block[0], *map(address, (ptr, cols, val, b, c)),
                                 int(m), order.ctypes.data)
        return call

    def vec0(name):
        index = int(name.split('_')[1]) // 64 - 1
        def call(grid, block, args):
            ptr, cols, val, b, c, m = args
            lib.drive_vec(index, grid[0], block[0], *map(address, (ptr, cols, val, b, c)), int(m))
        return call

    def first(grid, block, args):
        ptr, idx, out, m = args
        lib.drive_first(grid[0], block[0], *map(address, (ptr, idx, out)), int(m))

    def permute(grid, block, args):
        ptr, idx, val, sptr, sstart, sidx, sval, m, nnz = args
        lib.drive_permute(grid[0], block[0], *map(address, (ptr, idx, val, sptr, sstart, sidx, sval)),
                          int(m), int(nnz))
    return ({name: tail(name) for name in TAIL_ORDER} | {name: merge(name) for name in MERGE_ORDER}
            | {name: vec(name) for name in VEC_ORDER}
            | {f'vec_{k}_{R5_VEC_WARPS}': vec0(f'vec_{k}_{R5_VEC_WARPS}') for k in (64, 128)} | {'tail_queue': queue}
            | {'first_column': first, 'permute_rows': permute})


def backend_on(kernels_):
    gpu = CUDA.__new__(CUDA)
    xp = mock_xp()
    xp.zeros = np.zeros
    # Enough of the device and stream interface for the public prepare() to
    # reach its width checks.
    xp.cuda = SimpleNamespace(Device=lambda: SimpleNamespace(id=0), get_current_stream=lambda: gpu.stream)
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


def cases():
    yield mixed()
    yield mixed(300)[:9]
    yield mixed(600)[7:]
    yield csr_matrix((3, 40), dtype='f')
    yield csr_matrix((1, 5), dtype='f')
    for m in (1, 2, 3, 4, 5, 6, 7, 8, 9, 33):
        yield shared(m)
    rng = np.random.default_rng(601)
    for m in (1, 5, 17, 64):
        lengths = rng.integers(0, 9, m)
        cols = np.concatenate([np.sort(rng.choice(300, int(d), replace=False)) for d in lengths])
        a = csr_matrix((rng.uniform(-1, 1, len(cols)).astype('f'), cols, np.r_[0, np.cumsum(lengths)]),
                       shape=(m, 300))
        a.sort_indices()
        yield a


def reference(a, b):
    return a.astype('d') @ b.astype('d'), abs(a.astype('d')) @ abs(b)


def prepare(gpu, method):
    return lambda a, k: gpu._prepare_r6(a, k, method, 1 << 28) if method in gpu.r6_kernels \
        else gpu._prepare_direct(a, k, method, 1 << 28)


def check_all(test, backend, plan, widths, name):
    rng = np.random.default_rng(602)
    xp = backend.xp
    for a in cases():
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


class TestSixthHost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.holder = tempfile.TemporaryDirectory()
        cls.gpu = backend_on(kernels(Path(cls.holder.name)/'r6'))

    @classmethod
    def tearDownClass(cls):
        cls.holder.cleanup()

    def test_kernel_names(self):
        self.assertEqual(TAIL_ORDER, [f'tail_cta_{l}_{w}' for l in (128, 256, 512) for w in (4, 8)])
        self.assertEqual(len(MERGE_ORDER), 8)
        self.assertEqual(set(_R6_NAMES), set(TAIL_ORDER + MERGE_ORDER + VEC_ORDER) | {'tail_queue'})
        self.assertTrue(set(_R6_NAMES) <= set(self.gpu.kernel))

    def test_queue_holds_exactly_the_long_rows(self):
        gpu, lib = self.gpu, None
        a = mixed(300)
        m = a.shape[0]
        lengths = np.diff(a.indptr)
        for limit in (128, 256, 512):
            capacity = min(m, a.nnz//(limit+1))
            queue = np.full(max(capacity, 1), -1, np.int32)
            count = np.zeros(1, np.int32)
            gpu.kernel['tail_queue']((2,), (5,), (a.indptr, queue, count, np.int32(m), np.int32(limit)))
            wanted = np.flatnonzero(lengths > limit)
            self.assertEqual(int(count[0]), len(wanted))
            self.assertEqual(sorted(queue[:len(wanted)].tolist()), wanted.tolist())
            self.assertTrue((queue[len(wanted):] == -1).all())

    def test_kernel_bodies(self):
        gpu = self.gpu
        rng = np.random.default_rng(603)
        for a in cases():
            m = a.shape[0]
            for k in WIDTHS:
                b = rng.standard_normal((a.shape[1], k), dtype='f')
                ref, scale = reference(a, b)
                for name in TAIL_ORDER:
                    if name.endswith('_8'):
                        continue  # the eight-warp variants run in test_tail_variants
                    with self.subTest(name=name, k=k, shape=a.shape):
                        c = np.full((m, k), np.nan, np.float32)
                        limit = int(name.split('_')[2])
                        capacity = max(min(m, a.nnz//(limit+1)), 1)
                        queue, count = np.zeros(capacity, np.int32), np.zeros(1, np.int32)
                        gpu.kernel['tail_queue']((1,), (7,), (a.indptr, queue, count, np.int32(m), np.int32(limit)))
                        threads = 128
                        tasks = m if k == 1 else ((m+1)//2)*((k+3)//4)
                        short = (tasks+threads-1)//threads
                        long_ = min(capacity*(k//32 or 1), R6_TAIL_BLOCKS)
                        gpu.kernel[name]((short+long_,), (threads,),
                                         (a.indptr, a.indices, a.data, b, c, queue, count, np.int32(m), np.int32(k),
                                          np.int32(short), np.int32(long_)))
                        check(c, ref, scale)
                for name in MERGE_ORDER:
                    if int(name.split('_')[1]) != k:
                        continue  # each kernel is compiled for one width
                    with self.subTest(name=name, k=k, shape=a.shape):
                        c = np.full((m, k), np.nan, np.float32)
                        s, v = int(name.split('_')[2]), int(name.split('_')[3])
                        groups = (m+3)//4
                        warps = ((groups + 32//s - 1)//(32//s))*(k//(s*v))
                        gpu.kernel[name]((warps,), (128,), (a.indptr, a.indices, a.data, b, c, np.int32(m)))
                        check(c, ref, scale)
                if k in (64, 128):
                    first = np.empty(m, np.int32)
                    gpu.kernel['first_column'](((m+255)//256,), (256,), (a.indptr, a.indices, first, np.int32(m)))
                    order = np.argsort(first, kind='stable').astype(np.int32)
                    sptr = np.empty(m+1, np.int32)
                    np.cumsum(np.diff(a.indptr)[order], dtype=np.int32, out=sptr[1:])
                    sptr[0] = 0
                    sidx, sval = np.empty_like(a.indices), np.empty_like(a.data)
                    if a.nnz:
                        gpu.kernel['permute_rows'](((a.nnz+255)//256,), (256,),
                                                   (a.indptr, a.indices, a.data, sptr, a.indptr[order], sidx, sval,
                                                    np.int32(m), np.int32(a.nnz)))
                    for name in VEC_ORDER:
                        if int(name.split('_')[2]) != k:
                            continue
                        with self.subTest(name=name, k=k, shape=a.shape):
                            c = np.full((m, k), np.nan, np.float32)
                            gpu.kernel[name](((m+R5_VEC_WARPS-1)//R5_VEC_WARPS,), (32*R5_VEC_WARPS,),
                                             (sptr, sidx, sval, b, c, np.int32(m), order))
                            check(c, ref, scale)

    def test_tail_variants(self):
        gpu = self.gpu
        rng = np.random.default_rng(604)
        for a in (mixed(), mixed(700)[5:], shared(9), shared(33)):
            m = a.shape[0]
            for k in WIDTHS:
                b = rng.standard_normal((a.shape[1], k), dtype='f')
                ref, scale = reference(a, b)
                for name in TAIL_ORDER:
                    with self.subTest(name=name, k=k, shape=a.shape):
                        c = np.full((m, k), np.nan, np.float32)
                        limit, warps = int(name.split('_')[2]), int(name.split('_')[3])
                        capacity = max(min(m, a.nnz//(limit+1)), 1)
                        queue, count = np.zeros(capacity, np.int32), np.zeros(1, np.int32)
                        gpu.kernel['tail_queue']((1,), (3,), (a.indptr, queue, count, np.int32(m), np.int32(limit)))
                        threads = 32*warps
                        tasks = m if k == 1 else ((m+1)//2)*((k+3)//4)
                        short = (tasks+threads-1)//threads
                        long_ = min(max(capacity*(k//32 or 1), 1), R6_TAIL_BLOCKS)
                        gpu.kernel[name]((short+long_,), (threads,),
                                         (a.indptr, a.indices, a.data, b, c, queue, count, np.int32(m), np.int32(k),
                                          np.int32(short), np.int32(long_)))
                        check(c, ref, scale)

    def test_plans_and_rejected_widths(self):
        gpu = self.gpu
        check_all(self, gpu, prepare(gpu, 'tail_cta'), ALL_WIDTHS, 'tail_cta')
        check_all(self, gpu, prepare(gpu, 'merge4'), WIDTHS, 'merge4')
        check_all(self, gpu, prepare(gpu, 'sorted_vec'), (64, 128), 'sorted_vec')
        for k in OTHER:
            with self.subTest(method='merge4', k=k), self.assertRaisesRegex(ValueError, 'merge4 supports only'):
                gpu.prepare(mixed(), k, 'merge4')
            with self.subTest(method='sorted_vec', k=k), self.assertRaisesRegex(ValueError, '64 and 128'):
                gpu.prepare(mixed(), k, 'sorted_vec')
        # A budget below the CSR plus queue and counter is refused before any upload.
        a = mixed()
        need = 4*(a.shape[0]+1) + 8*a.nnz + 4*min(a.shape[0], a.nnz//(R6_TAIL['limit']+1)) + 4
        for method, size in (('tail_cta', need), ('merge4', 4*(a.shape[0]+1) + 8*a.nnz),
                             ('sorted_vec', 4*(a.shape[0]+1) + 8*a.nnz + 12*a.shape[0] + 4)):
            with self.subTest(method=method), self.assertRaises(MemoryError):
                gpu._prepare_r6(a, 64, method, size-1) if method != 'sorted_vec' \
                    else gpu._prepare_direct(a, 64, method, size-1)
        self.assertEqual(gpu._prepare_r6(a, 64, 'tail_cta', need)(np.zeros((a.shape[1], 64), np.float32)).shape,
                         (a.shape[0], 64))

    def test_sorted_vec_is_direct_vec_in_another_row_order(self):
        gpu = self.gpu
        a = mixed(300)
        rng = np.random.default_rng(605)
        for k in (64, 128):
            b = gpu.array(rng.standard_normal((a.shape[1], k), dtype='f'))
            x = gpu._v5_launch('vec', tuple(gpu.xp.asarray(t, order='C') for t in (a.indptr, a.indices, a.data)),
                               a.shape[0], k)
            c = np.empty((a.shape[0], k), np.float32)
            x(b, c)
            np.testing.assert_array_equal(c, prepare(gpu, 'sorted_vec')(a, k)(b))


class TestSixthDevice(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('SPMM_REQUIRE_CUDA') == '1'
                         or importlib.util.find_spec('cupy'), 'CUDA hardware required')
    def test_gpu(self):
        gpu = CUDA()
        self.assertTrue(set(_R6_NAMES) <= set(gpu.kernel))
        for method, widths in (('tail_cta', ALL_WIDTHS), ('merge4', WIDTHS), ('sorted_vec', (64, 128))):
            check_all(self, gpu, lambda a, k, m=method: gpu.prepare(a, k, m), widths, method)
        a = mixed()
        for k in OTHER:
            with self.subTest(method='merge4', k=k), self.assertRaises(ValueError):
                gpu.prepare(a, k, 'merge4')
            with self.subTest(method='sorted_vec', k=k), self.assertRaises(ValueError):
                gpu.prepare(a, k, 'sorted_vec')
        # A budget one byte below the three CSR uploads is refused before any transfer.
        with self.assertRaises(MemoryError):
            gpu._prepare_r6(a, 64, 'merge4', 4*(a.shape[0]+1) + 8*a.nnz - 1)
        plan = gpu.prepare(a, 64, 'tail_cta')
        b = gpu.xp.ones((a.shape[1], 64), dtype='f')
        with gpu.xp.cuda.Stream(non_blocking=True), self.assertRaises(RuntimeError):
            plan(b)
        info = gpu.metadata()['r6']
        self.assertEqual((info['tail_limit'], info['tail_warps']),
                         (R6_TAIL['limit'], R6_TAIL['warps']))


if __name__ == '__main__':
    unittest.main()
