import os
for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from pathlib import Path
from spmm.cpu_backend import CPU,native
from spmm import experiment


def main():
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['cal','test','solve','all'])
    p.add_argument('--backend',choices=['cpu','cuda'],required=True)
    p.add_argument('--out',type=Path)
    p.add_argument('--no-public',action='store_true')
    p.add_argument('--trials',type=int,default=5)
    args=p.parse_args()
    if args.trials<1:
        p.error('trials must be positive')
    folder=args.out or Path('results')/args.backend
    folder.mkdir(parents=True,exist_ok=True)
    native()
    if args.backend=='cpu':
        backend=CPU()
    else:
        from spmm.cuda_backend import CUDA
        backend=CUDA()
    if args.task in ('cal','all'):
        experiment.run(backend,folder,'cal',args.trials,counts=(1,8),public=False)
    if args.task!='cal':
        from spmm.policy import load_profile
        load_profile(backend,folder)
    if args.task in ('test','all'):
        experiment.run(backend,folder,'test',args.trials,public=not args.no_public)
        from spmm.stats import comparisons
        comparisons(folder)
    if args.task in ('solve','all'):
        from spmm.application import run
        run(backend,folder,args.trials,not args.no_public)
        if not args.no_public:
            from spmm.check_projection import validate
            validate(backend,folder)
    if args.task=='all':
        from report import build
        build(folder)


if __name__=='__main__':
    main()
