"""R4 coverage. Compile the actual kernels on the host and repeat on CUDA when available."""
import ctypes as ct
import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import numpy as np
from scipy.sparse import csr_matrix

from spmm.cuda_backend import CUDA, _SOURCE, _balance_packet, _packet_offsets
if __package__:
    from .test_cuda_v3 import HOST, mock_xp, check_outputs
else:
    from test_cuda_v3 import HOST, mock_xp, check_outputs


WIDTHS = (1, 2, 3, 4, 5, 8, 12, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 128, 129)
DRIVE = r"""
extern "C" void drive(unsigned fn, unsigned blocks, unsigned threads,
                      const int* ptr, const int* idx, const float* val, const float* b,
                      float* c, int m, int k, const int* table, float* parts,
                      int segments, int head) {
    assert(threads == 128);
    // Only the segment or merge warps have shuffles. Simulate them at full
    // width. The output-only blocks are independent and can run serially.
    unsigned parallel = fn == 2 ? blocks : unsigned(head);
    if (parallel) {
        std::thread workers[128];
        for (unsigned t=0;t<128;++t) {
            workers[t]=std::thread([=] {
                threadIdx.x=t;
                blockDim.x=threads;
                for (blockIdx.x=0;blockIdx.x<parallel;++blockIdx.x) {
                    if (fn==2) balance_merge(table,parts,c,m,segments,k);
                    else balance(ptr,idx,val,b,c,m,k,table,parts,segments,head);
                }
            });
        }
        for (auto& w : workers) w.join();
    }
    blockDim.x=threads;
    for (blockIdx.x=parallel;blockIdx.x<blocks;++blockIdx.x) {
        for (threadIdx.x=0;threadIdx.x<threads;++threadIdx.x) {
            if (fn==0) compact(ptr,idx,val,b,c,m,k);
            else balance(ptr,idx,val,b,c,m,k,table,parts,segments,head);
        }
    }
}
// R5b. The first-column-order twin of compact() takes the sorted row order.
extern "C" void drive_sorted(unsigned blocks, unsigned threads, const int* ptr,
                             const int* idx, const float* val, const float* b, float* c,
                             int m, int k, const int* order) {
    assert(threads == 128);
    blockDim.x = threads;
    for (blockIdx.x=0;blockIdx.x<blocks;++blockIdx.x)
        for (threadIdx.x=0;threadIdx.x<threads;++threadIdx.x)
            compact_sorted(ptr,idx,val,b,c,m,k,order);
}
"""


def kernels(directory):
    path = Path(directory)
    src, so = path/'body.cpp', path/'body.so'
    src.write_text(HOST + '\n#define SPMM_V4_EMULATOR\n' + _SOURCE.read_text() + DRIVE)
    # Keep compact and compact_sorted bitwise comparable: Apple Clang can
    # contract only one of the two host loops to FMA. CUDA flags are unchanged.
    subprocess.run([os.environ.get('CXX','c++'),'-std=c++17','-shared','-fPIC',
                    '-fno-strict-aliasing','-ffp-contract=off','-O2','-pthread',str(src),'-o',str(so)],check=True)
    lib = ct.CDLL(str(so))
    drive = lib.drive
    drive.restype = None
    drive.argtypes = [ct.c_uint]*3 + [ct.c_void_p]*5 + [ct.c_int]*2 + [ct.c_void_p]*2 + [ct.c_int]*2
    sorted_ = lib.drive_sorted
    sorted_.restype = None
    sorted_.argtypes = [ct.c_uint]*2 + [ct.c_void_p]*5 + [ct.c_int]*2 + [ct.c_void_p]

    def launch(fn):
        def call(grid,block,args):
            if fn==2:
                rows,parts,c,count,segments,k = args
                args = (None,None,None,None,c,count,k,rows,parts,segments,0)
            elif fn==0:
                args = (*args,None,None,0,0)
            values=[v.ctypes.data if isinstance(v,np.ndarray) else
                    None if v is None else int(v) for v in args]
            drive(fn,grid[0],block[0],*values)
        return call

    def sorted_call(grid, block, args):
        ptr, idx, val, b, c, m, k, order = args
        sorted_(grid[0], block[0], *(v.ctypes.data for v in (ptr, idx, val, b, c)),
                int(m), int(k), order.ctypes.data)

    out = {name:launch(i) for i,name in enumerate(('compact','balance','balance_merge'))}
    out['compact_sorted'] = sorted_call
    return out


def mixed(extra=573):
    # Aligned pair, equal lengths but different support, asymmetric tails,
    # fully empty pair, the 128 boundary, partial final block, odd row count.
    lengths = [5,5,7,7,0,0,1,0,127,128,129,256,257,0,extra]
    rng = np.random.default_rng(410)
    n = max(641,extra+8)
    ptr = np.r_[0,np.cumsum(lengths)]
    ids = [np.sort(rng.choice(n,d,replace=False)) for d in lengths]
    ids[1]=ids[0]
    vals = rng.uniform(-.8,.8,ptr[-1]).astype(np.float32)
    return csr_matrix((vals,np.concatenate(ids),ptr),shape=(len(lengths),n))


def check_plans(test, backend, prepare, widths):
    a = mixed()
    xp = backend.xp
    rng = np.random.default_rng(412)
    for k in widths:
        b = backend.array(rng.standard_normal((a.shape[1],k),dtype='f'))
        for name in CUDA.v4_methods:
            with test.subTest(name=name,k=k):
                plan=prepare(a,k,name)
                check_outputs(plan,a,b,backend.host)
                if name=='compact' and k%4==0:
                    offset=xp.empty(b.size+1,dtype='f')[1:].reshape(b.shape)
                    offset[:]=b
                    test.assertNotEqual(int(offset.ctypes.data if isinstance(offset,np.ndarray)
                                            else offset.data.ptr)%16,0)
                    check_outputs(plan,a,offset,backend.host)
    for a in (a[:10],a[:1],a[4:6],mixed(8192)):
        b=backend.array(rng.standard_normal((a.shape[1],64),dtype='f'))
        for name in CUDA.v4_methods:
            check_outputs(prepare(a,64,name),a,b,backend.host)


class TestFourthHost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            cls.gpu = CUDA.__new__(CUDA)
            cls.gpu.xp = mock_xp()
            cls.gpu.kernel = kernels(tmp)
            cls.gpu.array = np.asarray
            cls.gpu.host = np.asarray

    def test_packed_segments(self):
        self.assertEqual(CUDA.v4_methods,('balance','compact'))
        a = mixed(8192)
        layout = _packet_offsets(a)
        xp = self.gpu.xp
        k=128
        data, table, rows, parts, s, h = _balance_packet(xp,a,k,layout,1<<28)
        self.assertEqual((s,h),(2+2+3+64,4))
        self.assertEqual(parts.shape,(s,k))
        for got,want in zip(data,(a.indptr,a.indices,a.data)):
            np.testing.assert_array_equal(got,want)
        np.testing.assert_array_equal(rows.reshape(-1,2),[[10,0],[11,2],[12,4],[14,7]])
        expected = [(l,min(l+128,a.indptr[r+1])) for r in rows[::2]
                    for l in range(a.indptr[r],a.indptr[r+1],128)]
        np.testing.assert_array_equal(table.reshape(-1,2),expected)
        exact = 4*(((layout[-1]+31)&~31)+2*(s+h)+k*s)
        self.assertLessEqual(exact-4*layout[-1],
                            (8+4*k)*(2*a.nnz//129)+8*(a.nnz//129)+128)
        with self.assertRaises(MemoryError):
            self.gpu._prepare_packed(a,k,'balance',exact-1)
        self.gpu._prepare_packed(a,k,'balance',exact)
        small=a[:10]
        budget=4*_packet_offsets(small)[-1]
        for method in self.gpu.v4_methods:
            self.gpu._prepare_packed(small,k,method,budget)
            with self.assertRaises(MemoryError):
                self.gpu._prepare_packed(small,k,method,budget-1)

    def test_kernel_bodies(self):
        def plan(a,k,name):
            return self.gpu._prepare_packed(a,k,name,1<<28)
        check_plans(self,self.gpu,plan,WIDTHS)


class TestFourthDevice(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('SPMM_REQUIRE_CUDA')=='1'
                         or importlib.util.find_spec('cupy'), 'CUDA hardware required')
    def test_gpu(self):
        gpu=CUDA()
        check_plans(self,gpu,gpu.prepare,WIDTHS)
        a=mixed()
        for name in gpu.v4_methods:
            plan=gpu.prepare(a,64,name)
            b=gpu.xp.ones((a.shape[1],64),dtype='f')
            with self.assertRaises(ValueError):
                plan(b[:-1])
            with self.assertRaises(ValueError):
                plan(b.astype('d'))
            with gpu.xp.cuda.Stream(non_blocking=True), self.assertRaises(RuntimeError):
                plan(b)


def large_host_check():
    """Opt in from the repository root with python3 -m tests.test_cuda_v4 --large-host.

    Downloads the pinned inputs when needed. Times on this host shim have no
    relation to GPU execution. The grid geometry and numerical checks are real.
    """
    from spmm.experiment import check
    from spmm.large_inputs import NAMES,load
    gpu=CUDA.__new__(CUDA)
    with tempfile.TemporaryDirectory() as t:
        gpu.kernel=kernels(t)
        gpu.xp=mock_xp()
        for name in NAMES:
            a=load(name)
            lengths=np.diff(a.indptr)
            counts=(lengths[lengths>128].astype(np.int64)+127)//128
            h,s=counts.size,int(counts.sum())
            words=_packet_offsets(a)[-1]
            gap=(-words)%32
            extra=4*gap+8*(h+s)+4*128*s if h else 0
            print(name,'rows',a.shape[0],'long_rows',h,'segments',s,'extra_B_at_k128',extra,flush=True)
            x=np.random.default_rng(46).standard_normal((a.shape[1],4),dtype='f')
            fp64=a.astype(np.float64)
            ref,scale=fp64@x,abs(fp64)@abs(x)
            for method in gpu.v4_methods:
                run=gpu._prepare_packed(a,4,method,1<<30)
                rel,component=check(run(x),ref,scale)
                print('host numerical check',name,method,rel,component,flush=True)
                del run
            del a,fp64,x,ref,scale


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--large-host']:
        large_host_check()
    else:
        unittest.main()
