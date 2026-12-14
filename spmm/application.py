"""Application experiments. Manufactured F, pre-registered method-independent inputs."""
import json
import random
import statistics
import numpy as np
from scipy import sparse
from .cpu_backend import canonical
from .datasets import grid,elastic
from .projection import solve
from .experiment import write_rows,digest


def problems(public=True):
    # A screened upwind PDE and the original four-field stencil.
    yield 'screened_upwind',canonical(grid(84)+2.0*sparse.eye(84**2)),'jacobi'
    yield 'coupled4',elastic(40),'jacobi'
    if public:
        from .public_data import load
        raw=load('bcsstk17')
        d=np.asarray(abs(raw.astype('d')).sum(axis=1)).ravel()
        scaled=sparse.eye(len(d))+.70*sparse.diags(1./d)@raw
        yield 'shifted_bcsstk17',canonical(scaled),'jacobi'
        yield 'sherman3',canonical(load('sherman3')),'ilu'


def loadcase(A,s):
    x=np.random.default_rng(103+s).standard_normal((A.shape[1],s))
    return x,A.astype('d')@x


def run(backend,folder,rounds,public):
    methods=[backend.library,'spmv','csr','reg' if backend.name=='cpu' else 'csr4','adaptive']
    widths=[1,4,16,32]
    tol=1e-5
    inputs=list(problems(public))
    manifest={name:dict(shape=A.shape,nnz=A.nnz,sha256=digest(A),pc=pc) for name,A,pc in inputs}
    meta=dict(backend=backend.name,device=backend.metadata(),rounds=rounds,methods=methods,
              widths=widths,matrices=manifest,tol=tol,maxiter=160,reuse_hint={"jacobi":16,"ilu":1},ilu_params=[1e-9,20],refresh=12,
              seed="103+rhs",order_seed=2012,initial='zero',F='A64 @ Xstar',AV='FP32',LS='FP64')
    (folder/'solve_run.json').write_text(json.dumps(meta,indent=2))
    results=[]; histories={}
    rng=random.Random(2012)
    for name,A,pc in inputs:
        for s in widths:
            print('solve',name,s,flush=True)
            star,F=loadcase(A,s)
            norm=np.linalg.norm(star)
            for method in methods:
                _,run0=solve(A,F,backend,method,pc,tol=tol,reuse_hint=meta["reuse_hint"][pc],trace=True)
                histories[f'{name}_{s}_{method}']=run0.pop('history')
            for trial in range(rounds):
                order=methods.copy()
                rng.shuffle(order)
                for method in order:
                    x,rec=solve(A,F,backend,method,pc,tol=tol,reuse_hint=meta["reuse_hint"][pc])
                    rec.pop('history')
                    rec['residuals']=json.dumps(rec['residuals'])
                    err=float(np.linalg.norm(x-star)/norm)
                    results.append(dict(matrix=name,rhs=s,trial=trial,method=method,
                                        pc=pc,solution_rel=err,**rec))
            write_rows(folder/'solve_raw.csv',results)
            (folder/'solve_trace.json').write_text(json.dumps(histories))
    summarize(folder,results)


def summarize(folder,results):
    groups={}
    for r in results:
        groups.setdefault((r['matrix'],r['rhs'],r['method']),[]).append(r)
    out=[]
    for (name,s,method),runs in sorted(groups.items()):
        rec=dict(matrix=name,rhs=s,method=method,chosen=runs[0]['chosen'],
                 trials=len(runs),success=sum(r['ok'] for r in runs))
        for col in ['total_ms','prepare_ms','av_ms','verify_ms','steps','calls','rank_min']:
            rec[col]=statistics.median(r[col] for r in runs)
        rec['residual']=max(r['residual'] for r in runs)
        rec['solution_rel']=max(r['solution_rel'] for r in runs)
        rec['iqr_ms']=float(np.subtract(*np.percentile([r['total_ms'] for r in runs],[75,25])))
        out.append(rec)
    write_rows(folder/'solve_median.csv',out)
