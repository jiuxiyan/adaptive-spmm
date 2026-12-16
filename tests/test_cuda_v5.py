"""R5 coverage. Wide-row, row-group union and direct-upload plans on host and CUDA."""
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

from spmm.cpu_backend import native
from spmm.cuda_backend import (CUDA, _R5B_NAMES, _R5_NAMES, _SOURCE, R5_UNION_WARPS, R5_VEC_WARPS,
                               R5_WIDE)
from spmm.experiment import check
if __package__:
    from .test_cuda_v3 import check_outputs, host_kernels as legacy_kernels
    from .test_cuda_v4 import kernels as compact_kernels
else:
    from test_cuda_v3 import check_outputs, host_kernels as legacy_kernels
    from test_cuda_v4 import kernels as compact_kernels


DIRECT_WIDTHS = (1, 2, 3, 4, 5, 8, 12, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 128, 129)
REJECTED = (1, 4, 16, 32, 33, 48, 63, 65, 127, 129, 256)
WIDE_ORDER = [f"wide_{k}_{s}_{w}" for k in (64, 128) for s in (8, 16, 32) for w in (4, 8)] \
    + [f"vec_{k}_{w}" for k in (64, 128) for w in (4, 8)]
UNION_ORDER = [f"union{r}_{k}_{w}" for r in (2, 4) for k in (64, 128) for w in (4, 8)]
HOST = r"""
#include <algorithm>
#include <cassert>
#include <cstring>
#include <vector>
#define __global__
#define __device__
#define __forceinline__ inline
#define __restrict__
#define __shared__ static
#define SPMM_R5_EMULATOR
struct alignas(16) float4 { float x, y, z, w; };
struct Dim { unsigned x; };
static thread_local Dim blockIdx, blockDim, threadIdx;
static thread_local int t_index, shuffle_calls;
// Two sequential passes per block stand in for the 32 lanes of each warp. The
// R5 kernels keep control flow warp-uniform around every shuffle, so all lanes
// issue one identical shuffle sequence: pass 0 records every operand, pass 1
// replays the requested source lane. No host threads or barriers are needed;
// pass 0 outputs are overwritten by pass 1.
static int shuffle_pass, block_warps;
static std::vector<unsigned long long> shuffle_log;  // [(call*warps + warp)*32 + lane]
template<class T> T shuffle_fetch(unsigned mask, T v, int src) {
    assert(mask == 0xffffffffu && src >= 0 && src < 32);
    const int warp = t_index / 32, lane = t_index % 32;
    unsigned long long bits = 0;
    std::memcpy(&bits, &v, sizeof(T));
    const size_t slot = (size_t(shuffle_calls) * block_warps + warp) * 32;
    if (shuffle_pass == 0) {
        if (shuffle_log.size() < slot + 32) shuffle_log.resize(slot + 32);
        shuffle_log[slot + lane] = bits;
    }
    T r;
    const unsigned long long out = shuffle_log[slot + src];
    std::memcpy(&r, &out, sizeof(T));
    ++shuffle_calls;
    return r;
}
template<class T> T __shfl_sync(unsigned mask, T v, int src) {
    return shuffle_fetch(mask, v, src);
}
// Only the legacy warp_row kernel compiled in this unit needs the down form.
template<class T> T __shfl_down_sync(unsigned mask, T v, unsigned offset) {
    assert(offset > 0 && offset < 32);
    const int lane = t_index % 32;
    return shuffle_fetch(mask, v, lane + offset < 32 ? lane + int(offset) : lane);
}
static void __syncwarp() {}
static void __syncthreads() {}
template<class Body> static void emulate(unsigned blocks, unsigned threads, Body body) {
    block_warps = int(threads) / 32;
    shuffle_log.clear();
    for (unsigned blk = 0; blk < blocks; ++blk) {
        for (int pass = 0; pass < 2; ++pass) {
            shuffle_pass = pass;
            for (unsigned t = 0; t < threads; ++t) {
                t_index = int(t);
                threadIdx.x = t;
                blockIdx.x = blk;
                blockDim.x = threads;
                shuffle_calls = 0;
                body();
            }
        }
    }
}
"""
DRIVE = r"""
typedef void (*WideFn)(const int*, const int*, const float*, const float*, float*, int);
typedef void (*UnionFn)(const int*, const int*, const float*, const float*, float*, int, int);
static const WideFn WIDE[] = {
    wide_64_8_4, wide_64_8_8, wide_64_16_4, wide_64_16_8, wide_64_32_4, wide_64_32_8,
    wide_128_8_4, wide_128_8_8, wide_128_16_4, wide_128_16_8, wide_128_32_4, wide_128_32_8,
    vec_64_4, vec_64_8, vec_128_4, vec_128_8};
static const UnionFn UNION[] = {
    union2_64_4, union2_64_8, union2_128_4, union2_128_8,
    union4_64_4, union4_64_8, union4_128_4, union4_128_8};
// Blocks are independent and run one after another, two passes each.
extern "C" void drive_wide(int idx, unsigned blocks, unsigned threads, const int* ptr,
                           const int* cols, const float* val, const float* b, float* c, int m) {
    emulate(blocks, threads, [&] { WIDE[idx](ptr, cols, val, b, c, m); });
}
extern "C" void drive_union(int idx, unsigned blocks, unsigned threads, const int* uptr,
                            const int* cols, const float* weights, const float* b, float* c,
                            int groups, int m) {
    emulate(blocks, threads, [&] { UNION[idx](uptr, cols, weights, b, c, groups, m); });
}
// R5b. First-column order: the key, the row copy and the sorted wide twin.
typedef void (*SortedWideFn)(const int*, const int*, const float*, const float*, float*, int, const int*);
static const SortedWideFn WSORT[] = {wide_sorted_64_16_4, wide_sorted_128_16_4};
extern "C" void drive_wide_sorted(int idx, unsigned blocks, unsigned threads, const int* ptr,
                                  const int* cols, const float* val, const float* b, float* c,
                                  int m, const int* order) {
    emulate(blocks, threads, [&] { WSORT[idx](ptr, cols, val, b, c, m, order); });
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

SORTED_ORDER = [f"wide_sorted_{k}_{R5_WIDE['segment']}_{R5_WIDE['warps']}" for k in (64, 128)]


def kernels(directory):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    src, so = path/'wide.cpp', path/'wide.so'
    src.write_text(HOST + '\n' + _SOURCE.read_text() + DRIVE)
    subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-shared', '-fPIC',
                    '-fno-strict-aliasing', '-O2', '-pthread', str(src), '-o', str(so)], check=True)
    lib = ct.CDLL(str(so))
    pointers = [ct.c_void_p]*5
    lib.drive_wide.restype = None
    lib.drive_wide.argtypes = [ct.c_int]*3 + pointers + [ct.c_int]
    lib.drive_union.restype = None
    lib.drive_union.argtypes = [ct.c_int]*3 + pointers + [ct.c_int]*2
    lib.drive_wide_sorted.restype = None
    lib.drive_wide_sorted.argtypes = [ct.c_int]*3 + pointers + [ct.c_int, ct.c_void_p]
    lib.drive_first.restype = None
    lib.drive_first.argtypes = [ct.c_uint]*2 + [ct.c_void_p]*3 + [ct.c_int]
    lib.drive_permute.restype = None
    lib.drive_permute.argtypes = [ct.c_uint]*2 + [ct.c_void_p]*7 + [ct.c_int]*2

    def address(x):
        return x.ctypes.data if isinstance(x, np.ndarray) else None

    def wide(name):
        index = WIDE_ORDER.index(name)
        def call(grid, block, args):
            ptr, cols, val, b, c, m = args
            lib.drive_wide(index, grid[0], block[0], *map(address, (ptr, cols, val, b, c)), int(m))
        return call

    def union(name):
        index = UNION_ORDER.index(name)
        def call(grid, block, args):
            uptr, cols, weights, b, c, groups, m = args
            lib.drive_union(index, grid[0], block[0], *map(address, (uptr, cols, weights, b, c)),
                            int(groups), int(m))
        return call

    def wide_sorted(name):
        index = SORTED_ORDER.index(name)
        def call(grid, block, args):
            ptr, cols, val, b, c, m, order = args
            lib.drive_wide_sorted(index, grid[0], block[0], *map(address, (ptr, cols, val, b, c)),
                                  int(m), order.ctypes.data)
        return call

    def first(grid, block, args):
        ptr, idx, out, m = args
        lib.drive_first(grid[0], block[0], *map(address, (ptr, idx, out)), int(m))

    def permute(grid, block, args):
        ptr, idx, val, sptr, sstart, sidx, sval, m, nnz = args
        lib.drive_permute(grid[0], block[0], *map(address, (ptr, idx, val, sptr, sstart, sidx, sval)),
                          int(m), int(nnz))
    return ({name: wide(name) for name in WIDE_ORDER} | {name: union(name) for name in UNION_ORDER}
            | {name: wide_sorted(name) for name in SORTED_ORDER}
            | {'first_column': first, 'permute_rows': permute})


def mock_xp():
    def upload(host, *, order, blocking=None):
        assert order == 'C'
        return host.copy()

    class Device(np.ndarray):
        # Minimal stand-in for cupy.ndarray.data.ptr used by the async copy.
        @property
        def data(self):
            return SimpleNamespace(ptr=self.ctypes.data)

    def empty(shape, dtype):
        return np.empty(shape, dtype=dtype).view(Device)
    runtime = SimpleNamespace(memcpyAsync=lambda d, s, n, kind, stream: ct.memmove(d, s, n),
                              memcpyHostToDevice=1)
    # The first-column order is built with array operations on the device.
    return SimpleNamespace(cuda=SimpleNamespace(alloc_pinned_memory=bytearray, runtime=runtime),
                           stream=SimpleNamespace(ptr=0), asarray=upload, empty=empty,
                           int32=np.int32, float32=np.float32, argsort=np.argsort,
                           cumsum=np.cumsum, empty_like=np.empty_like)


def mixed(extra=8192):
    # Identical pair, unequal tails, empty rows, 1/127/128/129 items, an
    # 8192-item row, an odd row count and a rectangular column count.
    lengths = [5, 5, 7, 7, 0, 0, 1, 0, 127, 128, 129, 256, 257, 0, extra, 3]
    rng = np.random.default_rng(450)
    n = max(9000, extra + 8)
    ptr = np.r_[0, np.cumsum(lengths)]
    ids = [np.sort(rng.choice(n, d, replace=False)) for d in lengths]
    ids[1] = ids[0]
    ids[15] = ids[0][:3]
    vals = rng.uniform(-.8, .8, ptr[-1]).astype(np.float32)
    return csr_matrix((vals, np.concatenate(ids), ptr), shape=(len(lengths), n))


def reference_union(a, r):
    m = a.shape[0]
    uptr, cols, weights = [0], [], []
    for base in range(0, m, r):
        found = {}
        for i in range(base, min(base + r, m)):
            for col, val in zip(a.indices[a.indptr[i]:a.indptr[i+1]], a.data[a.indptr[i]:a.indptr[i+1]]):
                found.setdefault(int(col), [0.]*r)[i - base] = float(val)
        for col in sorted(found):
            cols.append(col)
            weights.extend(found[col])
        uptr.append(len(cols))
    return np.array(uptr, np.int32), np.array(cols, np.int32), np.array(weights, np.float32)


def backend_on(kernels_):
    gpu = CUDA.__new__(CUDA)
    gpu.xp = mock_xp()
    gpu.stream = SimpleNamespace(ptr=0)
    gpu.kernel = kernels_
    gpu.array, gpu.host = np.asarray, np.asarray
    return gpu


def plan_for(gpu, method, budget=1 << 28):
    return lambda a, k: gpu._prepare_packed(a, k, method, budget) if method in gpu.r5_packed \
        else gpu._prepare_union(a, k, method, budget) if method in gpu.r5_union \
        else gpu._prepare_direct(a, k, method, budget)


def check_all(test, backend, prepare, widths, name):
    # Both real inputs of the benchmark protocol are device-resident arrays.
    xp = backend.xp
    a = mixed()
    rng = np.random.default_rng(451)
    for k in widths:
        b = backend.array(rng.standard_normal((a.shape[1], k), dtype='f'))
        with test.subTest(name=name, k=k):
            check_outputs(prepare(a, k), a, b, backend.host)
        if k % 4 == 0:
            # A contiguous operand whose first address is not 16 bytes aligned.
            offset = xp.empty(b.size + 1, dtype='f')[1:].reshape(b.shape)
            offset[:] = b
            address = offset.ctypes.data if isinstance(offset, np.ndarray) else offset.data.ptr
            test.assertNotEqual(address % 16, 0)
            check_outputs(prepare(a, k), a, offset, backend.host)
    # One row, only empty rows, the tail group and an all-empty matrix.
    for a in (a[:1], a[4:7], a[13:], csr_matrix((3, 40), dtype='f')):
        b = backend.array(rng.standard_normal((a.shape[1], widths[0]), dtype='f'))
        check_outputs(prepare(a, widths[0]), a, b, backend.host)


class TestFifthHost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The direct Tile and Compact plans reuse the V3 and V4 emulators.
        cls.holder = tempfile.TemporaryDirectory()
        folder = Path(cls.holder.name)
        cls.gpu = backend_on(kernels(folder/'wide'))
        cls.gpu.kernel.update(legacy_kernels(folder))
        cls.gpu.kernel.update(compact_kernels(folder))

    @classmethod
    def tearDownClass(cls):
        cls.holder.cleanup()

    def test_kernel_names(self):
        self.assertTrue(set(WIDE_ORDER + UNION_ORDER) <= set(self.gpu.kernel))
        self.assertEqual(_R5_NAMES, tuple(WIDE_ORDER + UNION_ORDER))
        self.assertIn(f"wide_64_{R5_WIDE['segment']}_{R5_WIDE['warps']}", WIDE_ORDER)
        self.assertIn(f"vec_128_{R5_VEC_WARPS}", WIDE_ORDER)
        self.assertIn(f"union4_128_{R5_UNION_WARPS}", UNION_ORDER)

    def test_union_format(self):
        lib = native()
        for a in (mixed(), mixed(200)[:5], csr_matrix((7, 9), dtype='f')):
            for r in (2, 4):
                ptr, cols, weights = reference_union(a, r)
                groups = (a.shape[0] + r - 1)//r
                head = ((groups + 1) + 3) & ~3
                host = np.full(head + 5*a.nnz, -7, np.int32)
                got = lib.union_pack(a.shape[0], r, *map(lambda x: x.ctypes.data,
                                                         (a.indptr, a.indices, a.data)),
                                     host.ctypes.data, host[head:].ctypes.data)
                self.assertEqual(got, len(cols))
                self.assertEqual(lib.union_size(a.shape[0], r, a.indptr.ctypes.data,
                                                a.indices.ctypes.data), got)
                np.testing.assert_array_equal(host[:groups + 1], ptr)
                records = host[head:head + 5*got].reshape(-1, 5)
                np.testing.assert_array_equal(records[:, 0], cols)
                # Four weight words per record; a two-row group leaves the rest zero.
                np.testing.assert_array_equal(records[:, 1:].view(np.float32)[:, :r], weights.reshape(-1, r))
                self.assertFalse(records[:, 1 + r:].any())
                # The unused tail of the worst-case buffer is never written.
                self.assertTrue((host[head + 5*got:] == -7).all())

    def test_union_plan_builds_records(self):
        for method in CUDA.r5_union:
            a = mixed()
            groups = (a.shape[0] + (4 if method == 'union4' else 2) - 1)//(4 if method == 'union4' else 2)
            words = (((groups + 1) + 3) & ~3) + 5*a.nnz
            plan = self.gpu._prepare_union(a, 64, method, 4*words)
            with self.assertRaises(MemoryError):
                self.gpu._prepare_union(a, 64, method, 4*words - 1)
            plan(np.zeros((a.shape[1], 64), dtype='f'))

    def test_kernel_bodies(self):
        rng = np.random.default_rng(452)
        for a in (mixed(), mixed(300)):
            for k in (64, 128):
                b = rng.standard_normal((a.shape[1], k), dtype='f')
                ref = a.astype('d') @ b
                scale = abs(a.astype('d')) @ abs(b)
                for name in _R5_NAMES:
                    if int(name.split('_')[1]) != k:
                        continue  # each kernel is compiled for one width
                    with self.subTest(name=name, k=k):
                        c = np.full((a.shape[0], k), np.nan, np.float32)
                        union, r = name.startswith('union'), int(name[5])
                        warps = int(name.split('_')[-1])
                        if not union:
                            fn = self.gpu.kernel[name]
                            args = (a.indptr, a.indices, a.data, b, c, np.int32(a.shape[0]))
                            tasks = a.shape[0]
                        else:
                            # The kernel reads five-word records: column then four weights.
                            uptr, cols, weights = reference_union(a, r)
                            tasks = len(uptr) - 1
                            records = np.zeros(len(cols), dtype=[('col', '<i4'), ('w', '<f4', (4,))])
                            records['col'] = cols
                            records['w'][:, :r] = weights.reshape(-1, r)
                            flat = records.reshape(-1)
                            fn = self.gpu.kernel[name]
                            args = (uptr, flat['col'], flat['w'], b, c,
                                    np.int32(tasks), np.int32(a.shape[0]))
                        fn(((tasks + warps - 1)//warps,), (32*warps,), args)
                        check(c, ref, scale)

    def test_direct_plans_and_rejected_widths(self):
        gpu = self.gpu
        for method in ('direct_tile', 'direct_compact', 'sorted_tile', 'sorted_compact'):
            check_all(self, gpu, plan_for(gpu, method), DIRECT_WIDTHS, method)
        for method in ('direct_wide', 'packed_wide', 'direct_vec', 'union4', 'union2', 'sorted_wide'):
            check_all(self, gpu, plan_for(gpu, method), (64, 128), method)
        for method in CUDA.r5_wide_only:
            for k in REJECTED:
                with self.subTest(method=method, k=k), self.assertRaisesRegex(ValueError, '64 and 128'):
                    plan_for(gpu, method)(mixed(), k)

    def test_sorted_plans_equal_their_twins(self):
        # First-column order changes the visit order, never a row's own
        # accumulation order: the result is bit-identical to the natural twin.
        gpu = self.gpu
        a = mixed(300)
        rng = np.random.default_rng(453)
        for k in (1, 3, 4, 16, 64, 128):
            b = gpu.array(rng.standard_normal((a.shape[1], k), dtype='f'))
            for twin, method in (('direct_tile', 'sorted_tile'), ('direct_compact', 'sorted_compact'),
                                 ('direct_wide', 'sorted_wide')):
                if twin == 'direct_wide' and k not in (64, 128):
                    continue
                with self.subTest(method=method, k=k):
                    x = plan_for(gpu, twin)(a, k)(b)
                    y = plan_for(gpu, method)(a, k)(b)
                    np.testing.assert_array_equal(x, y)


class TestFifthDevice(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('SPMM_REQUIRE_CUDA') == '1'
                         or importlib.util.find_spec('cupy'), 'CUDA hardware required')
    def test_gpu(self):
        gpu = CUDA()
        self.assertTrue(set(_R5_NAMES) <= set(gpu.kernel) and set(_R5B_NAMES) <= set(gpu.kernel))
        for method in ('direct_tile', 'direct_compact', 'sorted_tile', 'sorted_compact'):
            check_all(self, gpu, lambda a, k, m=method: gpu.prepare(a, k, m), DIRECT_WIDTHS, method)
        for method in ('direct_wide', 'packed_wide', 'direct_vec', 'union4', 'union2', 'sorted_wide'):
            check_all(self, gpu, lambda a, k, m=method: gpu.prepare(a, k, m), (64, 128), method)
        a = mixed()
        for method in CUDA.r5_wide_only:
            for k in REJECTED:
                with self.subTest(method=method, k=k), self.assertRaises(ValueError):
                    gpu.prepare(a, k, method)
            plan = gpu.prepare(a, 64, method)
            b = gpu.xp.ones((a.shape[1], 64), dtype='f')
            with self.assertRaises(ValueError):
                plan(b[:-1])
            with self.assertRaises(ValueError):
                plan(b.astype('d'))
            with gpu.xp.cuda.Stream(non_blocking=True), self.assertRaises(RuntimeError):
                plan(b)
        with self.assertRaises(ValueError):
            gpu.prepare(a, 64, 'direct_unknown')
        for k in DIRECT_WIDTHS:
            for method in ('direct_tile', 'direct_compact'):
                with self.subTest(method=method, k=k), self.assertRaises(ValueError):
                    gpu.prepare(csr_matrix((5, 7), dtype='f'), k, method + 'x')


class TestSignature5(unittest.TestCase):
    def test_matches_signature4_and_reports_union(self):
        from spmm import datasets
        from spmm import dispatch_v3 as d3
        lib = native()
        cases = [a for _, a in (*datasets.calibration(), *d3.extra_calibration())]
        for a in [*cases, mixed(), csr_matrix((7, 9), dtype='f')]:
            old, new = np.empty(3), np.empty(10)
            k_old = lib.signature4(a.shape[0], a.indptr.ctypes.data, a.indices.ctypes.data, old.ctypes.data)
            k_new = lib.signature5(a.shape[0], a.indptr.ctypes.data, a.indices.ctypes.data, new.ctypes.data)
            self.assertEqual(k_old, k_new, a.shape)
            np.testing.assert_array_equal(new[:3], old)
            lengths = np.diff(a.indptr)
            self.assertEqual(new[5], lengths.max())
            self.assertAlmostEqual(new[3], lengths.mean(), places=9)
            if a.nnz:
                # Every sampled item lands in exactly one union column; at most four share one.
                self.assertTrue(1 <= new[7] <= 4)
                _, cols, _ = reference_union(a, 4)
                self.assertEqual(lib.union_size(a.shape[0], 4, a.indptr.ctypes.data, a.indices.ctypes.data),
                                 len(cols))


if __name__ == '__main__':
    unittest.main()
