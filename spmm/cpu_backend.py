"""Single-thread FP32 host backend, also used for reference and ablation."""
import ctypes as ct
import os
import platform
from pathlib import Path
import subprocess
import sys
import numpy as np
from scipy import sparse

INT_MAX = 2**31-1
CAP = 384 * 1024**2


def native():
    if hasattr(native, '_lib'):
        return native._lib
    apple = sys.platform == 'darwin'
    source = Path(__file__).with_name('native.cpp')
    folder = source.resolve().parents[1] / "build"
    folder.mkdir(exist_ok=True)
    target = folder / ('native.dylib' if apple else 'native.so')
    if not target.exists() or target.stat().st_mtime_ns < source.stat().st_mtime_ns:
        flags = ['-dynamiclib', '-mcpu=native' if platform.machine() == 'arm64' else '-march=native'] if apple else ['-shared', '-fPIC', '-march=native']
        tmp = target.with_suffix(f'.{os.getpid()}.tmp')
        subprocess.run([os.getenv('CXX','c++'),'-std=c++17','-O3','-ffp-contract=fast',*flags,
                        str(source),'-o',str(tmp)],check=True)
        tmp.replace(target)
    lib = ct.CDLL(str(target))
    for name, ints, ptrs in [('csr',2,5),('reg',2,5),('segment',1,3),('reduce_rows',2,3),
                             ('pack_sell',1,6),('sell',2,5),('bsr',3,5),('features',1,3)]:
        fn = getattr(lib, name)
        fn.argtypes = [ct.c_int]*ints + [ct.c_void_p]*ptrs
        fn.restype = None
    lib.heavy_rows.argtypes=[ct.c_int,ct.c_void_p]
    lib.heavy_rows.restype=ct.c_int
    lib.signature4.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]
    lib.signature4.restype=ct.c_int
    # R5 additions. A missing symbol means a stale build/native.so.
    lib.union_pack.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*5
    lib.union_pack.restype=ct.c_int
    lib.union_size.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
    lib.union_size.restype=ct.c_int
    lib.signature5.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]
    lib.signature5.restype=ct.c_int
    # R5b. Pointer-only statistics of the conservative schedule.
    lib.pointer_stats.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p]
    lib.pointer_stats.restype=None
    lib.probe6.argtypes=[ct.c_int]*3+[ct.c_void_p]*3
    lib.probe6.restype=ct.c_int
    # R7. The single-pass pointer statistics of the V7 DT mode.
    lib.pointer7.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p]
    lib.pointer7.restype=None
    native._lib=lib
    return lib


def canonical(A):
    if np.iscomplexobj(A.data):
        raise TypeError("real matrices only")
    A = sparse.csr_matrix(A, dtype=np.float32, copy=True)
    A.sum_duplicates()
    A.sort_indices()
    A.eliminate_zeros()
    if min(A.shape)<1 or max(*A.shape,A.nnz)>INT_MAX-64 or not np.isfinite(A.data).all():
        raise ValueError('expected positive dimensions, finite data, int32 indices')
    A.check_format(full_check=True)
    A.indptr = np.ascontiguousarray(A.indptr,np.int32)
    A.indices = np.ascontiguousarray(A.indices,np.int32)
    A.data = np.ascontiguousarray(A.data,np.float32)
    return A


def pointers(*arrays):
    return tuple(a.ctypes.data for a in arrays)


def analyze(A):
    v = np.empty(8, np.float64)
    native().features(A.shape[0], *pointers(A.indptr,A.indices,v))
    return dict(zip(('mean','cv','longest','empty','bandwidth','span','density4','sell_ratio'),v.tolist()))


def blocks(A):
    m,n = A.shape
    if A.nnz*68 > CAP:
        raise MemoryError("BSR worst case exceeds workspace budget")
    pad = A
    if m%4 or n%4:
        pad = A.copy()
        pad.resize(((m+3)//4*4,(n+3)//4*4))
    return pad.tobsr(blocksize=(4,4))


def native_plan(A,k,method):
    lib=native()
    m,n=A.shape
    storage=(A.indptr,A.indices,A.data)
    fn=getattr(lib,method if method!='split' else 'reg')
    dims=(m,k)
    if method=='bsr':
        F=blocks(A)
        storage=F.indptr,F.indices,F.data
        dims=(m,n,k)
    elif method=='sell':
        lengths=np.diff(A.indptr)
        slice_lengths=np.maximum.reduceat(lengths,np.arange(0,m,32))
        offsets=np.r_[0,np.cumsum(slice_lengths,dtype=np.int64)*32]
        size=int(offsets[-1])
        if size>INT_MAX or size*8>CAP:
            raise MemoryError('SELL expansion')
        final=(offsets.astype(np.int32),np.zeros(size,np.int32),np.zeros(size,np.float32))
        lib.pack_sell(m,*pointers(*storage,*final))
        storage=final
    elif method=='split':
        count=int(((np.diff(A.indptr).astype(np.int64)+127)//128).sum())
        if 4*count*(k+1)+4*m>CAP:
            raise MemoryError('split workspace')
        seg=np.empty(count+1,np.int32)
        off=np.empty(m+1,np.int32)
        lib.segment(m,*pointers(A.indptr,seg,off))
        tmp=np.empty((count,k),np.float32)
        storage=(seg,A.indices,A.data)
        dest=pointers(off,tmp)
        dims=(count,k)
    ptr=pointers(*storage)

    def multiply(B):
        # Hold all borrowed buffers until after the native call.
        if not storage or B.shape!=(n,k) or B.dtype!=np.float32 or not B.flags.c_contiguous:
            raise ValueError("expected C-contiguous float32 dense operand of the planned shape")
        C=np.empty((m,k),np.float32)
        x,y=pointers(B,C)
        if method=='split':
            assert off.size==m+1 and tmp.shape==(count,k)
            fn(*dims,*ptr,x,dest[1])
            lib.reduce_rows(m,k,*dest,y)
        else:
            fn(*dims,*ptr,x,y)
        return C
    return multiply


class CPU:
    xp=np
    name='cpu'
    library='scipy'
    methods=('csr','reg','split','bsr','sell','scipy','scipy_bsr','spmv')
    def __init__(self):
        native()
        if sys.platform=='darwin':
            from . import apple
            self.apple=apple
            self.methods+=('apple',)

    def prepare(self,A,k,method):
        if method not in self.methods or not isinstance(k,(int,np.integer)) or k<1 or k>=INT_MAX:
            raise ValueError((method,k))
        if A.format!='csr' or A.dtype!=np.float32 or A.indices.dtype!=np.int32 or A.indptr.dtype!=np.int32 or not A.has_canonical_format:
            raise TypeError("use canonical(A)")
        if method=='scipy':
            return lambda B: A@B
        if method=='spmv':
            def columns(B):
                C=np.empty((A.shape[0],k),np.float32)
                for t in range(k):
                    C[:,t]=A@B[:,t]
                return C
            return columns
        if method=='scipy_bsr':
            F=blocks(A)
            if F.shape==A.shape:
                return lambda B: F@B
            def padded(B):
                X=np.pad(B,((0,F.shape[1]-A.shape[1]),(0,0))) if F.shape[1]!=A.shape[1] else B
                return (F@X)[:A.shape[0]]
            return padded
        if method=='apple':
            return self.apple.prepare(A,k)
        return native_plan(A,k,method)

    @staticmethod
    def metadata():
        import scipy
        return dict(system=platform.platform(),cpu=platform.machine(),python=platform.python_version(),
                    numpy=np.__version__,scipy=scipy.__version__,
                    compiler=subprocess.check_output([os.getenv('CXX','c++'),'--version'],text=True).splitlines()[0],
                    blas_threads=os.getenv('VECLIB_MAXIMUM_THREADS'),flags='-O3 -ffp-contract=fast, native')
    @staticmethod
    def sync():
        pass
    @staticmethod
    def host(Y):
        return Y
    @staticmethod
    def array(X):
        return np.ascontiguousarray(X,np.float32)
