"""Full k=128 host check. Compute each FP32 product on CPU and audit every element."""
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    for var in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[var]='1'
    sys.path.insert(0,str(ROOT))
import numpy as np
from spmm.large_inputs import large_inputs
from spmm.experiment import write_rows,digest
from spmm.cpu_backend import CPU
from spmm.dispatch_v4 import features
from spmm.bounded import _check_group, budget


def validate(backend,name,A,k):
    plan=backend.prepare(A,k,'reg')
    ref=A.astype(np.float64)
    absolute=abs(ref)
    gen=np.random.default_rng(42+k)
    m,n=A.shape
    limits=budget(m,n,A.nnz,k)
    stats=features(A)
    lengths=np.diff(A.indptr)
    long=lengths[lengths>128].astype('int64')
    segments=int(((long+127)//128).sum())
    work=4*segments*k+8*(segments+len(long))+(124 if segments else 0)
    for sample in range(2):
        x=gen.standard_normal((n,k),dtype=np.float32)
        y=plan(x)
        rel,comp=_check_group(backend,ref,absolute,x,{'reg':y})['reg']
        del x,y
        yield dict(scope='host_numerical_check_only',matrix=name,rows=m,cols=n,nnz=A.nnz,
                   k=k,sample=sample,rel=rel,component=comp,**stats,
                   estimated_cuda_bytes=limits['gpu_bytes'],estimated_host_extra_bytes=limits['host_bytes'],
                   balance_extra_upper_bytes=work,csr_sha256=digest(A))


if __name__=='__main__':
    out=ROOT/'docs/round3-audit/large_cpu.csv'
    out.parent.mkdir(parents=True,exist_ok=True)
    records=[]
    backend=CPU()
    for name,A in large_inputs():
        records.extend(validate(backend,name,A,128))
        print(name, 'k=128, both inputs passed',max(r['rel'] for r in records[-2:]),flush=True)
        del A
    write_rows(out,records)
    print('No GPU timings. Maximum errors:',*[max(r[k] for r in records) for k in ('rel','component')])
