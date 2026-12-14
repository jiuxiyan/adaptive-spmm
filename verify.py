"""Audit the measurements from raw files, independently of summary generation."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import statistics
import math
from spmm.stats import read


def invariant(value,msg):
    if not value:
        raise ValueError(msg)


def check_phase(folder,phase):
    meta=json.loads((folder/f'{phase}_run.json').read_text())
    mats={r['matrix']:r for r in read(folder/f'{phase}_matrices.csv')}
    skipped=json.loads((folder/f'{phase}_skipped.json').read_text())
    missing={(x['matrix'],x['k'],x['method']) for x in skipped}
    raw=read(folder/f'{phase}_raw.csv')
    med=read(folder/f'{phase}_median.csv')
    batches=defaultdict(dict)
    for r in raw:
        mat,k,N,method=r['matrix'],int(r['k']),int(r['N']),r['method']
        key=(mat,k,N,method)
        trial=int(r['trial'])
        invariant(trial not in batches[key],'duplicate trial')
        prep,each,total,flops,rel,comp=map(float,[r[x] for x in ('prepare_ms','call_ms','total_ms','gflops','rel','component')])
        invariant(min(prep,each,total)>=0 and math.isclose(prep+each*N,total,rel_tol=1e-10),'time accounting')
        invariant(math.isclose(flops*each,2*int(mats[mat]['nnz'])*k*1e-6,rel_tol=1e-9),'GFLOP/s mismatch')
        invariant(0<=rel<=2e-5 and 0<=comp<=2e-5,'reference mismatch')
        batches[key][trial]=total
    expected={(mat,k,n,method) for mat in mats for k in meta['widths'] for n in meta['counts']
              for method in meta['methods'] if (mat,k,method) not in missing}
    invariant(set(batches)==expected and len(batches)==len(med),'incomplete matrix x width x reuse x method grid')
    for row in med:
        group=batches[row['matrix'],int(row['k']),int(row['N']),row['method']]
        invariant(set(group)==set(range(meta['rounds'])),'incomplete trials')
        invariant(math.isclose(float(row['total_ms']),statistics.median(group.values()),rel_tol=1e-12),'median mismatch')
    print(phase,meta['backend'],len(mats),'inputs,',len(raw),'timings,',len(skipped),'skips, verified')
    return set(x['sha256'] for x in mats.values())


def check_solver(folder):
    rows=read(folder/'solve_raw.csv')
    meta=json.loads((folder/'solve_run.json').read_text())
    keys=set()
    groups=defaultdict(list)
    for r in rows:
        key=(r['matrix'],int(r['rhs']),r['method'],int(r['trial']))
        invariant(key not in keys,'duplicate solve')
        keys.add(key)
        groups[key[:3]].append(r)
        errs=json.loads(r['residuals'])
        invariant(len(errs)==key[1] and all(math.isfinite(x) for x in errs),'missing residuals')
        invariant(max(errs)==float(r['residual']) and (max(errs)<=meta['tol'])==(r['ok']=='True'),'incorrect solve status')
        invariant(int(r['calls'])==int(r['steps']),'AV count mismatch')
        invariant(0<=float(r['av_ms'])+float(r['prepare_ms'])<=float(r['total_ms']),'solver time accounting')
    expected={(mat,s,method,i) for mat in meta['matrices'] for s in meta['widths']
              for method in meta['methods'] for i in range(meta['rounds'])}
    invariant(keys==expected,'missing solver runs')
    summary=read(folder/'solve_median.csv')
    invariant(len(summary)==len(groups),'solve summary coverage')
    for r in summary:
        g=groups[(r['matrix'],int(r['rhs']),r['method'])]
        invariant(len(g)==meta['rounds'] and int(r['success'])==sum(x['ok']=='True' for x in g),'solve success count')
        for k in ('av_ms','prepare_ms','total_ms','steps','calls','verify_ms'):
            invariant(math.isclose(statistics.median(float(x[k]) for x in g),float(r[k]),rel_tol=1e-12),'solve median mismatch')
        for k in ('residual','solution_rel'):
            invariant(max(float(x[k]) for x in g)==float(r[k]),'solve error mismatch')
    print('solve',len(rows),'timings,',sum(r['ok']!='True' for r in rows),'unconverged, verified')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('folder',type=Path,nargs='?',default=Path('results/cpu'))
    cli.add_argument('--operators-only',action='store_true')
    args=cli.parse_args()
    cal=check_phase(args.folder,'cal')
    holdout=check_phase(args.folder,'test')
    invariant(cal.isdisjoint(holdout),'test data in calibration')
    if not args.operators_only:
        check_solver(args.folder)
