"""Reproduce the solver pilot before the common preconditioner was frozen."""
import os
for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import numpy as np
from . import projection
from .application import loadcase,problems
from .experiment import write_rows
from .policy import load_profile
from .cpu_backend import CPU


def main():
    cpu=CPU()
    folder=Path('results/cpu')
    load_profile(cpu,folder)
    name,A,pc=list(problems(True))[-1]
    runs=[]
    for tol,fill in [(1e-3,6),(1e-5,10),(1e-7,15),(1e-9,20)]:
        for s in (1,4,16,32):
            star,F=loadcase(A,s)
            x,r=projection.solve(A,F,cpu,'adaptive',pc,ilu_params=(tol,fill))
            r.pop('history')
            r['solution_rel']=float(np.linalg.norm(x-star)/np.linalg.norm(star))
            print(tol,fill,s,r['ok'],r['steps'],r['residual'],r['solution_rel'],r['total_ms'],flush=True)
            runs.append(dict(matrix=name,method='adaptive',drop_tol=tol,fill=fill,rhs=s,**r))
    write_rows(folder/'solver_pilot.csv',runs)


if __name__=='__main__':
    main()
