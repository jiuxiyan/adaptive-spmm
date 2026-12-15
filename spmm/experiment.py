"""Wall-clock plan + actual calls, interleaved independent trials, plus CUDA events."""
import csv
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
from . import datasets,policy
from .cpu_backend import analyze

clock=time.perf_counter_ns
def ms(t):
    return (clock()-t)*1e-6


def digest(A):
    h=hashlib.sha256(str(A.shape).encode())
    for x in (A.indptr,A.indices,A.data):
        h.update(memoryview(x).cast('B'))
    return h.hexdigest()


def write_rows(path,rows):
    with open(path,'w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def check(y,ref,scale):
    # Also check each entry against a componentwise absolute-product scale.
    y=np.asarray(y)
    if y.shape!=ref.shape or not all(np.isfinite(t).all() for t in (y,ref,scale)):
        raise ArithmeticError("invalid result or shape")
    diff=np.abs(y-ref)
    rel=float(np.linalg.norm(diff)/max(np.linalg.norm(ref),1e-30))
    scaled=float(np.max(diff/(1e-6+scale)))
    if rel>2e-5 or scaled>2e-5:
        raise ArithmeticError((rel,scaled))
    return rel,scaled


def run(backend,folder,phase='test',rounds=5,widths=(1,4,16,32,64),counts=(1,8,32),public=True,
        methods=None,inputs=None,event_protocol=None):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    if methods is None:
        methods=list(backend.methods)+['v0']
        if phase!='cal':
            methods+=['adaptive','no_cost','no_width']
    if inputs is None:
        inputs=datasets.calibration() if phase=='cal' else datasets.tests(public)
    adaptive=('adaptive','no_cost','no_width','adaptive_v2','v2_no_warp','width_only',
              'adaptive_v3','width_v3','budget_v3','v3_no_new')
    warm,windows,reps=event_protocol or (0,1,10)
    rows=[]; matrices=[]; events=[]; skips=[]
    rng=random.Random(127)
    meta=dict(backend=backend.name,device=backend.metadata(),methods=methods,rounds=rounds,
              dense_seed="42+k",order_seed=127,widths=widths,counts=counts,precision='FP32',
              timing='sync before + plan then N calls alternating two B buffers + sync',
              phase=phase,public=public)
    if event_protocol:
        meta['event_protocol']=dict(warmup=warm,windows=windows,calls_per_window=reps)
    (folder/f'{phase}_run.json').write_text(json.dumps(meta,indent=2))
    for name,A in inputs:
        m,n=A.shape
        f=analyze(A)
        matrices.append(dict(matrix=name,rows=m,cols=n,nnz=A.nnz,sha256=digest(A),**f))
        print(phase,name,m,n,A.nnz,flush=True)
        for k in widths:
            gen=np.random.default_rng(42+k)
            X=[gen.standard_normal((n,k),dtype=np.float32) for _ in range(2)]
            B=[backend.array(x) for x in X]
            fp64=A.astype('d')
            refs=[fp64@x for x in X]
            scales=[abs(fp64)@abs(x) for x in X]
            valid=[]
            errors={}
            for method in methods:
                try:
                    for count in (counts if method in adaptive else [counts[-1]]):
                        path,plan=policy.prepare(backend,A,k,method,count)
                        for i in range(2):
                            diff=check(backend.host(plan(B[i])),refs[i],scales[i])
                            key=(method,path)
                            errors[key]=tuple(max(a,b) for a,b in zip(diff,errors.get(key,(0,0))))
                        if backend.name=='cuda' and method not in adaptive and method!='v0':
                            for _ in range(warm):
                                plan(B[0])
                            intervals=[backend.event_ms(lambda:plan(B[0]),reps) for _ in range(windows)]
                            event=dict(matrix=name,k=k,method=method,device_ms=float(np.median(intervals)))
                            if event_protocol:
                                event['windows_ms']=json.dumps(intervals)
                            events.append(event)
                        del plan
                    valid.append(method)
                except MemoryError as e:
                    skips.append(dict(matrix=name,k=k,method=method,reason=str(e)))
            for trial in range(rounds):
                jobs=[(method,count) for count in counts for method in valid]
                rng.shuffle(jobs)
                for method,count in jobs:
                    backend.sync()
                    start=clock()
                    choice,plan=policy.prepare(backend,A,k,method,count)
                    backend.sync()
                    middle=clock()
                    for j in range(count):
                        Y=plan(B[j%2])
                    backend.sync()
                    end=clock()
                    if (method,choice) not in errors:
                        # Workspace pressure may have forced a different fallback
                        # after warmup. Verify it separately, outside the timed region.
                        errors[(method,choice)]=tuple(map(max,zip(*(
                            check(backend.host(plan(B[i])),refs[i],scales[i]) for i in (0,1)))))
                    err,scaled=errors[(method,choice)]
                    each_ms=(end-middle)*1e-6/count
                    rows.append(dict(matrix=name,k=k,N=count,trial=trial,method=method,chosen=choice,
                                     prepare_ms=(middle-start)*1e-6,call_ms=each_ms,total_ms=(end-start)*1e-6,
                                     gflops=2*A.nnz*k*1e-6/each_ms,rel=err,component=scaled))
                    del plan,Y
        write_rows(folder/f'{phase}_matrices.csv',matrices)
        write_rows(folder/f'{phase}_raw.csv',rows)
        if events:
            write_rows(folder/f'{phase}_events.csv',events)
        (folder/f'{phase}_skipped.json').write_text(json.dumps(skips,indent=2))
    from .stats import aggregate
    aggregate(folder,phase)
