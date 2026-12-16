"""R5. Untimed rank-deficiency stress of the two least-squares paths.

Three public matrices, sixteen directions and sixteen right-hand sides. The
last direction is a duplicate of the first, or the first plus 1e-5 / 1e-8 times
an independent direction. Directions are built in FP64 and then converted. The
same actual FP64 copy of one FP32 W is used by both paths and by the FP64 SVD
reference with rcond 1e-7.
"""
import numpy as np

from .experiment import write_rows
from .policy import prepare
from .projection import correction
from .public_data import load
from .round2 import HINT

MATRICES=('bcsstk17','sherman3','bar')
CASES=('duplicate_last','near_1e-5','near_1e-8')
MODES=('guarded','svd')
Q,S=16,16
RCOND=1e-7
COLUMNS=('matrix construction mode chosen rank rank_reference sigma_ratio fallbacks residual_ratio '
         'reference_ratio projection_error orthogonality').split()


def directions(rng,rows,construction):
    """Sixteen FP64 directions; the last one depends on the construction."""
    v=rng.standard_normal((rows,Q))
    other=rng.standard_normal(rows)
    if construction=='duplicate_last':
        v[:,Q-1]=v[:,0]
    elif construction=='near_1e-5':
        v[:,Q-1]=v[:,0]+1e-5*other
    else:
        v[:,Q-1]=v[:,0]+1e-8*other
    return v


def _norm(x):
    return float(np.linalg.norm(x))


def run(backend,folder,method='adaptive_v5'):
    rows=[]
    for name in MATRICES:
        A=load(name)
        d=A.astype('d')
        rng=np.random.default_rng(1801+S)
        x0=.05*rng.standard_normal((A.shape[1],S))
        r0=d@rng.standard_normal((A.shape[0],S))-d@x0
        # One plan for every construction; the multiply is not under test here.
        choice,apply=prepare(backend,A,Q,method,HINT['jacobi'])
        for case in CASES:
            V=directions(rng,A.shape[1],case).astype('f')
            W=apply(backend.array(V))
            W64=backend.host(W).astype('d')
            V64=V.astype('d')
            Y,_,rank_ref,sigma=np.linalg.lstsq(W64,r0,rcond=RCOND)
            x_ref=x0+V64@Y
            r_ref=r0-W64@Y
            for mode in MODES:
                stats=dict(ls_mode=mode,ls_fallbacks=0,rank_last=0)
                x,r,rank=correction(backend.xp,backend.xp.asarray(x0),backend.xp.asarray(r0),
                                    backend.xp.asarray(V),W,mode,stats=stats)
                xh,rh=backend.host(x),backend.host(r).astype('d')
                rows.append(dict(matrix=name,construction=case,mode=mode,chosen=choice,rank=int(rank),
                                 rank_reference=int(rank_ref),sigma_ratio=float(sigma[-1]/sigma[0]),
                                 fallbacks=int(stats['ls_fallbacks']),residual_ratio=_norm(rh)/_norm(r0),
                                 reference_ratio=_norm(r_ref)/_norm(r0),
                                 projection_error=_norm(xh-x_ref)/max(_norm(x_ref),1e-300),
                                 orthogonality=_norm(W64.T@rh)/(_norm(W64)*_norm(r0))))
            del W,W64
        print('rank stress',name,flush=True)
    write_rows(folder/'rank_stress.csv',rows)
    return rows
