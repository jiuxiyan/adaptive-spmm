"""One-step check on unmodified public matrices, separate from solve benchmarks."""
import numpy as np
from .public_data import load
from .projection import projection_step
from .experiment import write_rows


def validate(backend,folder,*,method='adaptive',ls_mode=None,output='projection_check.csv'):
    rows=[]
    for name in ('bcsstk17','sherman3','bar'):
        A=load(name)
        d=A.astype('d')
        for q,s in ((1,1),(4,4),(8,16),(16,16),(32,32)):
            rng=np.random.default_rng(1801+s)
            F=d@rng.standard_normal((A.shape[0],s))
            x0=.05*rng.standard_normal(F.shape)
            r0=F-d@x0
            v=(r0[:,:q]/d.diagonal()[:,None]).astype('f')
            w=d@v
            best=np.linalg.lstsq(w,r0,rcond=1e-7)[0]
            reference=x0+np.dot(v.astype('d'),best)
            x,_,rank,choice=projection_step(A,F,x0,v,backend,method,ls_mode=ls_mode)
            r=F-d@x
            ortho=np.linalg.norm(np.dot(w.T,r))/(np.linalg.norm(w)*np.linalg.norm(r0))
            ratio=np.linalg.norm(r)/np.linalg.norm(r0)
            error=np.linalg.norm(x-reference)/np.linalg.norm(reference)
            if not (np.isfinite(error) and error<1e-4 and ortho<1e-5 and ratio<=1+1e-6):
                raise ArithmeticError((name,s,q,rank,error,ortho,ratio))
            rows.append(dict(matrix=name,rhs=s,q=q,chosen=choice,rank=rank,
                        orthogonality=ortho,residual_ratio=ratio,relative_to_fp64=error))
    write_rows(folder/output,rows)
