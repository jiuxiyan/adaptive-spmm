"""CUDA verification. Set SPMM_REQUIRE_CUDA=1 to require actual device tests.

Offline checks execute the exact kernel bodies in C++ on the CPU. CRC and
warp_row use threads for the 32 lanes of one warp, other tests are serial.
These checks cannot exercise NVRTC, cuSPARSE, inter-warp scheduling or any
GPU hardware. They do not collect performance data.
"""
import ctypes as ct
import importlib.util
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

import numpy as np
from scipy.sparse import csr_matrix
from spmm.cuda_backend import CUDA, _SOURCE, _NAMES


def fixtures():
    rng = np.random.default_rng(811)
    for lengths, n in (([0, 1, 0], 1), ([0, 0, 0], 8), ([127, 128, 129, 0, 256, 257, 0], 273),
                       (rng.integers(0, 15, size=67), 19), ([701], 701)):
        ptr = np.r_[0, np.cumsum(lengths)]
        idx = np.concatenate([np.sort(rng.choice(n, size=d, replace=False)) for d in lengths])
        data = rng.uniform(-1, 1, len(idx)).astype(np.float32)
        a = csr_matrix((data, idx, ptr), shape=(len(lengths), n))
        for k in (1, 3, 4, 8, 17, 32, 65, 128):
            yield a, rng.uniform(-1, 1, (n, k)).astype(np.float32)


def crc_edges():
    # Simultaneous row and column tails. Nine rows also leave a partial block.
    rng = np.random.default_rng(812)
    lengths = (0, 1, 31, 32, 33, 64, 65, 129, 0)
    n = 133
    ptr = np.r_[0, np.cumsum(lengths)]
    idx = np.concatenate([np.sort(rng.choice(n, size=d, replace=False)) for d in lengths])
    values = rng.uniform(-1, 1, len(idx)).astype(np.float32)
    a = csr_matrix((values, idx, ptr), shape=(len(lengths), n))
    for k in (1, 31, 32, 33, 63, 64, 65, 129):
        yield a, rng.uniform(-1, 1, (n, k)).astype(np.float32)


def warp_edges():
    # Nonuniform lengths, a zero row, non-aligned CSR positions, either side
    # of the wide-row split, and a long row in a partial final block.
    rng = np.random.default_rng(813)
    lengths = (0, 1, 2, 3, 7, 8, 15, 16, 31, 32, 33, 127, 128, 129, 257, 1031, 2401)
    n = 2411
    ptr = np.r_[0, np.cumsum(lengths)]
    idx = np.concatenate([np.sort(rng.choice(n, size=d, replace=False)) for d in lengths])
    val = rng.uniform(-.5, .5, len(idx)).astype(np.float32)
    a = csr_matrix((val, idx, ptr), shape=(len(lengths), n))
    for k in (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129):
        yield a, rng.uniform(-1, 1, (n, k)).astype(np.float32)


def check_plan(plan, a, b, host, array):
    # Changing B must not overwrite a previously returned result.
    first = plan(array(b))
    second = plan(array(b + np.float32(.25)))
    for x, y in ((b, first), (b + np.float32(.25), second)):
        actual = host(y)
        assert actual.dtype == np.float32 and actual.flags.c_contiguous
        expected = a.astype(np.float64) @ x.astype(np.float64)
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=3e-5)


def check_warp_edges(prepare, host, array):
    from spmm.experiment import check
    for a, b in warp_edges():
        plan = prepare(a, b.shape[1])
        # Check both fresh result ownership and the two protocol error bounds.
        first = plan(array(b))
        second = plan(array(-b))
        fp64 = a.astype(np.float64)
        ref = fp64 @ b
        scale = abs(fp64) @ abs(b)
        check(host(first), ref, scale)
        check(host(second), -ref, scale)


def host_kernels(directory):
    src = _SOURCE.read_text()
    prelude = """
#include <condition_variable>
#include <cassert>
#include <mutex>
#include <thread>
#define __global__
#define __device__
#define __shared__ static
#define __forceinline__ inline
struct Dim { unsigned x; };
static thread_local Dim blockIdx, blockDim, threadIdx;
// A reusable barrier for the host-only warp tests. Lanes in one warp run
// concurrently, while successive warps use the same workers.
static void __syncwarp() {
    static std::mutex mutex;
    static std::condition_variable cv;
    static int count = 0, generation = 0;
    std::unique_lock<std::mutex> lock(mutex);
    const int before = generation;
    if (++count == 32) {
        count = 0;
        ++generation;
        cv.notify_all();
    } else {
        cv.wait(lock, [&] { return generation != before; });
    }
}
// Emulate a full-mask 32-wide CUDA shuffle. A lane beyond the warp end
// reads its own value. Hold the next write until every lane has read.
static float __shfl_down_sync(unsigned mask, float value, unsigned delta) {
    assert(mask == 0xffffffffu && delta > 0 && delta < 32);
    static float lanes[32];
    const unsigned lane = threadIdx.x & 31;
    lanes[lane] = value;
    __syncwarp();
    const float result = lanes[lane+delta < 32 ? lane+delta : lane];
    __syncwarp();
    return result;
}
"""
    wrappers = {}
    for name in _NAMES:
        signature = re.search(r'__global__ void ' + name + r'\(([^)]+)\)', src).group(1)
        params = signature.split(',')
        args = ','.join(p.split()[-1] for p in params)
        if name in ('ge_crc', 'warp_row'):
            wrappers[name] = f"""
extern "C" void drive_{name}(int blocks, int threads, {signature}) {{
    std::thread workers[32];
    for (unsigned lane=0; lane<32; ++lane) {{
        workers[lane] = std::thread([=] {{
            blockDim.x = threads;
            for(blockIdx.x=0; blockIdx.x<unsigned(blocks); ++blockIdx.x)
                for(threadIdx.x=lane; threadIdx.x<unsigned(threads); threadIdx.x+=32)
                    {name}({args});
        }});
    }}
    for (auto& worker : workers) worker.join();
}}
"""
            continue
        wrappers[name] = f"""
extern "C" void drive_{name}(int blocks, int threads, {signature}) {{
    blockDim.x = threads;
    for(blockIdx.x=0; blockIdx.x<unsigned(blocks); ++blockIdx.x)
        for(threadIdx.x=0; threadIdx.x<unsigned(threads); ++threadIdx.x)
            {name}({args});
}}
"""
    cpp, so = Path(directory)/'serial.cpp', Path(directory)/'serial.so'
    cpp.write_text(prelude + src + ''.join(wrappers.values()))
    subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-shared', '-fPIC', '-O2', '-pthread',
                    str(cpp), '-o', str(so)], check=True)
    lib = ct.CDLL(str(so))

    def wrap(name):
        fn = getattr(lib, 'drive_' + name)
        fn.restype = None

        def call(grid, block, args):
            args = [ct.c_void_p(x.ctypes.data) if isinstance(x, np.ndarray)
                    else ct.c_int(int(x)) for x in args]
            fn(grid[0], block[0], *args)
        return call
    return {name: wrap(name) for name in _NAMES}


class TestCudaKernelLogic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            cls.backend = CUDA.__new__(CUDA)
            cls.backend.xp = np
            cls.backend.kernel = host_kernels(tmp)

    def test_serial_cpp_only(self):
        for a, b in fixtures():
            for name in ('csr', 'csr4', 'split', 'bsr', 'sell'):
                with self.subTest(method=name, shape=a.shape, k=b.shape[1]):
                    plan = self.backend._prepare_kernel(a, b.shape[1], name, 1 << 27)
                    check_plan(plan, a, b, np.asarray, np.asarray)
                    with self.assertRaises(MemoryError):
                        self.backend._prepare_kernel(a, b.shape[1], name, 0)

    def test_crc_host_warp(self):
        for a, b in crc_edges():
            with self.subTest(k=b.shape[1]):
                plan = self.backend._prepare_kernel(a, b.shape[1], 'ge_crc', 1 << 27)
                check_plan(plan, a, b, np.asarray, np.asarray)
                with self.assertRaises(MemoryError):
                    self.backend._prepare_kernel(a, b.shape[1], 'ge_crc', 0)

    def test_warp_row_host_shuffles(self):
        self.assertNotIn('warp_row', CUDA.methods)
        self.assertIn('warp_row', CUDA.extra_methods)

        def prepare(a, k):
            resident = 4*(a.shape[0]+1) + 8*a.nnz
            with self.assertRaises(MemoryError):
                self.backend._prepare_kernel(a, k, 'warp_row', resident-1)
            return self.backend._prepare_kernel(a, k, 'warp_row', resident)

        for a, b in fixtures():
            with self.subTest(shape=a.shape, k=b.shape[1]):
                check_plan(prepare(a, b.shape[1]), a, b, np.asarray, np.asarray)
        check_warp_edges(prepare, np.asarray, np.asarray)


class TestCudaHardware(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('SPMM_REQUIRE_CUDA') == '1'
                         or importlib.util.find_spec('cupy'), 'no CuPy, hardware test skipped')
    def test_device_and_libraries(self):
        backend = CUDA()
        self.assertGreater(backend.metadata()['cusparse'], 0)
        for a, b in fixtures():
            for name in backend.methods + backend.extra_methods:
                with self.subTest(method=name, shape=a.shape, k=b.shape[1]):
                    plan = backend.prepare(a, b.shape[1], name)
                    check_plan(plan, a, b, backend.host, backend.array)
                    with self.assertRaises(ValueError):
                        plan(b)
        for a, b in crc_edges():
            plan = backend.prepare(a, b.shape[1], 'ge_crc')
            check_plan(plan, a, b, backend.host, backend.array)
        check_warp_edges(lambda a, k: backend.prepare(a, k, 'warp_row'), backend.host, backend.array)
        x = backend.array(b)
        plan = backend.prepare(a, b.shape[1], 'csr')
        self.assertGreater(backend.event_ms(lambda: plan(x), 8), 0)


if __name__ == '__main__':
    unittest.main()
