"""Exercise V3 packet staging, launch mapping and the actual kernel bodies.

The host shim uses independent warp barriers and a 128-thread CTA barrier.
Timing and CUDA compilation are deliberately left to the mandatory GPU run.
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
from spmm.cuda_backend import CUDA, _SOURCE, _packet_offsets, _upload_packet
from spmm.experiment import check


WIDTHS = (1, 2, 3, 4, 5, 8, 12, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 128)


def mixed():
    # First CTA is all short. The next two have 1 and 3 long rows. The
    # last partial CTA must process a long row without any barrier exits.
    lengths = (0, 1, 3, 17, 127, 0, 128, 129, 257, 507, 1, 131, 2311)
    gen = np.random.default_rng(403)
    ptr = np.r_[0, np.cumsum(lengths)]
    cols = np.concatenate([np.sort(gen.choice(2351, n, replace=False)) for n in lengths])
    vals = gen.uniform(-.5, .5, ptr[-1]).astype('f')
    return csr_matrix((vals, cols, ptr), shape=(len(lengths), 2351))


HOST = r"""
#include <cassert>
#include <condition_variable>
#include <mutex>
#include <thread>
#define __global__
#define __device__
#define __shared__ static
#define __forceinline__ inline
#define SPMM_V3_EMULATOR
struct alignas(16) float4 { float x,y,z,w; };
struct Dim { unsigned x; };
static thread_local Dim blockIdx, blockDim, threadIdx;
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
static Barrier warp_barrier[4], cta_barrier;
static void __syncwarp() { warp_barrier[threadIdx.x/32].wait(32); }
static void __syncthreads() { cta_barrier.wait(128); }
static float __shfl_down_sync(unsigned mask, float v, unsigned offset) {
    assert(mask == 0xffffffffu && offset > 0 && offset < 32);
    static float values[128];
    const unsigned t = threadIdx.x;
    values[t] = v;
    __syncwarp();
    const float result = values[t%32 + offset < 32 ? t+offset : t];
    __syncwarp();
    return result;
}
"""
DRIVE = r"""
extern "C" void drive(int fn, unsigned blocks, unsigned threads, const int* ptr,
                      const int* idx, const float* val, const float* b, float* c, int m, int k) {
    if (fn == 1) {
        assert(threads==128);
        std::thread workers[128];
        for (unsigned t=0; t<128; ++t) {
            workers[t] = std::thread([=] {
                blockDim.x = threads;
                threadIdx.x = t;
                for (blockIdx.x=0; blockIdx.x<blocks; ++blockIdx.x) {
                    stripe(ptr,idx,val,b,c,m,k);
                    __syncthreads(); // advance the entire simulated block together
                }
            });
        }
        for (auto& worker : workers) worker.join();
        return;
    }
    assert(threads==256);
    blockDim.x = threads;
    for (blockIdx.x=0; blockIdx.x<blocks; ++blockIdx.x)
        for (threadIdx.x=0; threadIdx.x<threads; ++threadIdx.x) {
            if (fn==0) tile(ptr,idx,val,b,c,m,k);
            if (fn==2) csr(ptr,idx,val,b,c,m,k);
            if (fn==3) csr4(ptr,idx,val,b,c,m,k);
        }
}
// R5b. The first-column-order twin of tile() takes the sorted row order.
extern "C" void drive_sorted(unsigned blocks, unsigned threads, const int* ptr,
                             const int* idx, const float* val, const float* b, float* c,
                             int m, int k, const int* order) {
    assert(threads==256);
    blockDim.x = threads;
    for (blockIdx.x=0; blockIdx.x<blocks; ++blockIdx.x)
        for (threadIdx.x=0; threadIdx.x<threads; ++threadIdx.x)
            tile_sorted(ptr,idx,val,b,c,m,k,order);
}
"""


def host_kernels(directory):
    src, so = Path(directory)/'cta.cpp', Path(directory)/'cta.so'
    src.write_text(HOST + _SOURCE.read_text() + DRIVE)
    subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-shared', '-fPIC',
                    '-fno-strict-aliasing', '-O2', '-pthread', str(src), '-o', str(so)], check=True)
    lib = ct.CDLL(str(so))
    drive = lib.drive
    drive.restype = None
    drive.argtypes = [ct.c_int]*3 + [ct.c_void_p]*5 + [ct.c_int]*2
    sorted_ = lib.drive_sorted
    sorted_.restype = None
    sorted_.argtypes = [ct.c_uint]*2 + [ct.c_void_p]*5 + [ct.c_int]*2 + [ct.c_void_p]

    def wrapper(fn):
        def call(grid, block, args):
            drive(fn, grid[0], block[0], *(int(x.ctypes.data) for x in args[:5]),
                  int(args[5]), int(args[6]))
        return call

    def sorted_call(grid, block, args):
        ptr, idx, val, b, c, m, k, order = args
        sorted_(grid[0], block[0], *(int(x.ctypes.data) for x in (ptr, idx, val, b, c)),
                int(m), int(k), order.ctypes.data)
    out = {name: wrapper(i) for i, name in enumerate(('tile', 'stripe', 'csr', 'csr4'))}
    out['tile_sorted'] = sorted_call
    return out


def mock_xp():
    def upload(host, *, order, blocking):
        assert order == 'C' and blocking is False
        return host.copy()
    return SimpleNamespace(cuda=SimpleNamespace(alloc_pinned_memory=bytearray),
                           asarray=upload, empty=np.empty, float32=np.float32)


def check_outputs(plan, a, b, host):
    # Alternate inputs. Reading the first result only after the next call
    # also checks that the plan does not reuse a live output buffer.
    x = plan(b)
    y = plan(-b)
    B = host(b)
    A = a.astype(np.float64)
    reference, scale = A @ B, abs(A) @ abs(B)
    for result, expected in ((x, reference), (y, -reference)):
        assert result.dtype == np.float32 and result.flags.c_contiguous
        check(host(result), expected, scale)


class TestV3Host(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            cls.backend = CUDA.__new__(CUDA)
            cls.backend.xp = mock_xp()
            cls.backend.kernel = host_kernels(tmp)

    def test_packing_and_budget(self):
        backend = self.backend
        self.assertEqual(CUDA.extra_methods, ('warp_row',))
        self.assertEqual(CUDA.v3_methods, ('tile', 'stripe', 'packed_csr', 'packed_csr4'))
        self.assertEqual(CUDA.packed_library, ('packed_cusparse',))
        for a in (mixed(), csr_matrix((31, 8), dtype='f')):
            indices, values, words = layout = _packet_offsets(a)
            self.assertEqual((indices % 32, values % 32), (0, 0))
            self.assertEqual(words, values + a.nnz)
            ptr, idx, val = _upload_packet(backend.xp, a, layout)
            np.testing.assert_array_equal(ptr, a.indptr)
            np.testing.assert_array_equal(idx, a.indices)
            np.testing.assert_array_equal(val.view('i'), a.data.view('i'))
            for method in CUDA.v3_methods + CUDA.packed_library:
                with self.assertRaises(MemoryError):
                    backend._prepare_packed(a, 32, method, words*4-1)
        with self.assertRaises(OverflowError):
            backend._v3_launch('stripe', (), 1 << 30, 1 << 20)

    def test_kernel_bodies(self):
        a = mixed()
        rng = np.random.default_rng(404)
        for k in WIDTHS:
            b = rng.standard_normal((a.shape[1], k), dtype='f')
            for method in CUDA.v3_methods:
                with self.subTest(method=method, k=k):
                    plan = self.backend._prepare_packed(a, k, method, _packet_offsets(a)[2]*4)
                    check_outputs(plan, a, b, np.asarray)
            # Force a contiguous operand whose first address is not 16B aligned.
            if k % 4 == 0:
                offset = np.empty(b.size+1, dtype='f')[1:].reshape(b.shape)
                offset[:] = b
                self.assertNotEqual(offset.ctypes.data % 16, 0)
                plan = self.backend._prepare_packed(a, k, 'tile', _packet_offsets(a)[2]*4)
                check_outputs(plan, a, offset, np.asarray)


class TestV3Device(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('SPMM_REQUIRE_CUDA') == '1'
                         or importlib.util.find_spec('cupy'), 'no CuPy, hardware test skipped')
    def test_cuda_plans_and_offset_operand(self):
        backend = CUDA()
        cp = backend.xp
        gen = np.random.default_rng(405)
        for a in (mixed(), csr_matrix((7, 2), dtype='f')):
            for k in WIDTHS:
                b = backend.array(gen.standard_normal((a.shape[1], k), dtype='f'))
                for method in CUDA.v3_methods + CUDA.packed_library:
                    with self.subTest(method=method, k=k, nnz=a.nnz):
                        plan = backend.prepare(a, k, method)
                        check_outputs(plan, a, b, backend.host)
                        with self.assertRaises(ValueError):
                            plan(b[:-1])
                        with self.assertRaises(ValueError):
                            plan(b.astype('d'))
                        with cp.cuda.Stream(non_blocking=True), self.assertRaises(RuntimeError):
                            plan(b)
                if k % 4 == 0:
                    offset = cp.empty(b.size+1, dtype='f')[1:].reshape(b.shape)
                    offset[:] = b
                    self.assertNotEqual(offset.data.ptr % 16, 0)
                    plan = backend.prepare(a, k, 'tile')
                    check_outputs(plan, a, offset, backend.host)

        # Drop each plan immediately after launch. Reuse the same source
        # storage, and verify the whole queue only after all plans are gone.
        a = mixed()
        b = cp.ones((a.shape[1], 4), dtype=cp.float32)
        outputs = []
        for i in range(1, 33):
            a.data.fill(i)
            outputs.append(backend.prepare(a, 4, 'tile')(b))
        summed = backend.host(cp.stack(outputs))
        expected = np.arange(1, 33)[:, None, None] * np.diff(a.indptr)[None, :, None]
        np.testing.assert_array_equal(summed, np.broadcast_to(expected, summed.shape))
