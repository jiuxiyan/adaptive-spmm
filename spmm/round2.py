"""Round 2 measurements, isolated from the archived round 1 protocol."""
from itertools import chain, product
from pathlib import Path
import json
import random
import time
import numpy as np

from . import application, experiment, policy, datasets, check_projection
from .dispatch_v2 import calibrated
from .holdout import NAMES, holdout
from .projection import solve

ROOT=Path(__file__).resolve().parents[1]
FIRST=ROOT/'benchmarks/rtx4060/RTX4060_20261214T173400Z-418'
ROUNDS=9
DIAG_ROUNDS=3
WIDTHS=(1,4,16,32,64)
RHS=(1,4,16,32)
REUSE=(1,8,32)
EVENTS=(8,3,64)
CAL=('csr','split','bsr','sell','cusparse','spmv','csr4','cusparse2','ge_crc','warp_row')
TEST=CAL+('adaptive','adaptive_v2','v2_no_warp','width_only')
SYSTEMS=('screened_upwind','coupled4','shifted_bcsstk17','sherman3')
SOLVERS=tuple(f'{m}:{ls}' for m,ls in product(('cusparse','csr','csr4','adaptive','adaptive_v2'),('svd','qr')))
ORIGINAL=('upwind','coupled4','zipf',*datasets.PUBLIC)
HINT={'jacobi':16,'ilu':1}


def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


def measure_solvers(backend,folder,inputs,widths,methods,rounds,diagnostic_rounds,profile_parts=False):
    """Cross methods within each trial. Diagnostic sync is never in formal rows.

    profile_parts (R5) adds preconditioner and FP64-update times to the
    diagnostic rounds; formal records and earlier rounds stay unchanged.
    """
    cases=list(inputs)
    spec={name:dict(shape=A.shape,nnz=A.nnz,sha256=experiment.digest(A),pc=pc)
          for name,A,pc in cases}
    meta=dict(backend=backend.name,device=backend.metadata(),rounds=rounds,
              methods=methods,widths=widths,matrices=spec,tol=1e-5,maxiter=160,refresh=12,
              reuse_hint=HINT,ilu_params=[1e-9,20],seed='103+rhs',order_seed=2012,
              diagnostic_rounds=diagnostic_rounds,initial='zero',AV='FP32',LS='FP64')
    if profile_parts:
        meta['diagnostic_parts']=True
    dump(folder/'solve_run.json',meta)
    result=[]; diag=[]
    rng=random.Random(2012)
    for name,A,pc in cases:
        for s in widths:
            print('projection',name,s,flush=True)
            star,F=application.loadcase(A,s)
            norm=np.linalg.norm(star)
            def one(label,diagnose):
                m,ls=label.split(':')
                x,rec=solve(A,F,backend,m,pc,tol=1e-5,reuse_hint=HINT[pc],
                            ls_mode=ls,profile_ls=diagnose,profile_parts=profile_parts)
                rec.pop('history')
                rec['residuals']=json.dumps(rec['residuals'])
                rec['solution_rel']=float(np.linalg.norm(x-star)/norm)
                if not np.isfinite(rec['solution_rel']):
                    raise ValueError('nonfinite solution')
                return rec
            for method in methods:
                one(method,False)
            for profile,count,output in ((False,rounds,result),(True,diagnostic_rounds,diag)):
                for trial in range(count):
                    order=list(methods)
                    rng.shuffle(order)
                    for method in order:
                        rec=one(method,profile)
                        output.append(dict(matrix=name,rhs=s,trial=trial,method=method,pc=pc,**rec))
            experiment.write_rows(folder/'solve_raw.csv',result)
            experiment.write_rows(folder/'solve_diagnostics.csv',diag)
    application.summarize(folder,result)


def run(backend,folder,smoke=False):
    if backend.name!='cuda':
        raise ValueError('This protocol requires an NVIDIA GPU')
    folder.mkdir(parents=True,exist_ok=False)
    widths=(4,64) if smoke else WIDTHS
    trials=3 if smoke else ROUNDS
    counts=(8,) if smoke else REUSE
    ev=(2,1,4) if smoke else EVENTS
    start=time.perf_counter()
    experiment.run(backend,folder,'cal',trials,widths,counts,public=False,methods=CAL,
                   event_protocol=ev)
    policy.load_profile(backend,folder)
    backend.routes=calibrated(folder)
    backend.routes_without_warp=calibrated(folder,allow_warp=False)
    elapsed=time.perf_counter()-start
    dump(folder/'routes.json',dict(calibration_wall_seconds=elapsed,
         routes=backend.routes.manifest(),no_warp=backend.routes_without_warp.manifest()))
    # Freeze the policy before constructing any evaluation input.
    inputs=datasets.tests(False) if smoke else chain(datasets.tests(),holdout())
    experiment.run(backend,folder,'test',trials,widths,counts,public=not smoke,
                   methods=TEST,inputs=inputs,event_protocol=ev)
    measure_solvers(backend,folder,application.problems(not smoke),
                    (4,) if smoke else RHS,SOLVERS,1 if smoke else ROUNDS,1 if smoke else DIAG_ROUNDS)
    if not smoke:
        for mode in ('svd','qr'):
            check_projection.validate(backend,folder,method='adaptive_v2',ls_mode=mode,
                                      output='projection_'+mode+'.csv')
    from .round2_report import summarize
    summarize(folder)
