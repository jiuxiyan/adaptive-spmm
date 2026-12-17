"""R6 application ablation (protocol 7.4). adaptive_v6 with guarded least
squares, the four configurations of the two application switches, formal
rounds. Additional timing that never enters the main solver table.

Before timing, two untimed checks per system and width: the baseline loop
reproduces the production solve (same steps and final residual), and a mirror
run evaluates every device true residual on the host as well.
"""
import json
import random

import numpy as np

from . import application, projection
from .experiment import write_rows
from .round2 import HINT, dump
from .round6_design import REPEATS
from .stats import read

CONFIGS=(('baseline','host','separate'),('device_residual','device','separate'),
         ('fused_update','host','fused'),('both','device','fused'))
RHS=(4,16,32)
METHOD,LS='adaptive_v6','guarded'


def _solve(A,F,backend,pc,residual,update,**extra):
    x,rec=projection.solve(A,F,backend,METHOD,pc,tol=1e-5,reuse_hint=HINT[pc],ls_mode=LS,
                           residual=residual,update=update,**extra)
    return x,rec


def run(backend,folder,problems,smoke=False):
    """Six systems, three multi-column widths, four configurations, nine rounds."""
    if backend.name!='cuda':
        raise ValueError('the application ablation requires an NVIDIA GPU')
    cases=list(problems)
    rounds=1 if smoke else REPEATS
    widths=(4,) if smoke else RHS
    dump(folder/'application_ablation_run.json',dict(
        backend=backend.name,device=backend.metadata(),systems=[c[0] for c in cases],rhs=list(widths),
        configs=[c[0] for c in CONFIGS],rounds=rounds,method=METHOD+':'+LS,tol=1e-5,maxiter=160,
        refresh=12,reuse_hint=HINT,ilu_params=[1e-9,20],seed='103+rhs',order_seed=4060,formal=False,
        note='Additional timings of the application switches. Not part of the formal solver table. '
             'device_checks and host_fallbacks count the true-residual evaluations of the run.'))
    rows=[];mirrors=[]
    rng=random.Random(4060)
    for name,A,pc in cases:
        for s in widths:
            print('ablation',name,s,flush=True)
            star,F=application.loadcase(A,s)
            norm=np.linalg.norm(star)
            first,ref=_solve(A,F,backend,pc,'host','separate')
            base,rec=_solve(A,F,backend,pc,'host','separate')
            if rec['steps']!=ref['steps'] or abs(rec['residual']-ref['residual'])>1e-9*max(ref['residual'],1e-300) \
                    or np.abs(base-first).max()>1e-9*max(float(np.abs(first).max()),1e-300):
                raise ArithmeticError('the baseline loop differs from the production solve')
            mirror,rec_m=_solve(A,F,backend,pc,'device','fused',mirror=True)
            if not np.isfinite(rec_m['mirror_max_diff']):
                raise ArithmeticError('non-finite mirror difference')
            mirrors.append(dict(matrix=name,rhs=s,steps=rec_m['steps'],reference_steps=ref['steps'],
                                mirror_max_diff=rec_m['mirror_max_diff'],device_checks=rec_m['device_checks'],
                                host_fallbacks=rec_m['host_fallbacks'],
                                solution_rel=float(np.linalg.norm(mirror-first)/norm)))
            for config,residual,update in CONFIGS:
                _solve(A,F,backend,pc,residual,update)
            for trial in range(rounds):
                order=list(CONFIGS)
                rng.shuffle(order)
                for config,residual,update in order:
                    x,rec=_solve(A,F,backend,pc,residual,update)
                    rec.pop('history')
                    rec['residuals']=json.dumps(rec['residuals'])
                    error=rec.pop('residual')
                    rec.pop('fallback_ms',None)
                    rec.pop('mirror_max_diff',None)
                    solution=float(np.linalg.norm(x-star)/norm)
                    if not np.isfinite(solution):
                        raise ValueError('non-finite solution')
                    rows.append(dict(matrix=name,rhs=s,trial=trial,config=config,residual=residual,
                                     update=update,error=error,solution_rel=solution,
                                     device_checks=rec.pop('device_checks',0),
                                     host_fallbacks=rec.pop('host_fallbacks',0),
                                     mirror_max_diff=rec_m['mirror_max_diff'],**rec))
            write_rows(folder/'application_ablation_raw.csv',rows)
            write_rows(folder/'application_ablation_mirror.csv',mirrors)
    summarize(folder)


def summarize(folder):
    """Per configuration: median total over the rounds of every system and
    width, the ratio to the baseline of the same system and width, their
    geometric mean, and the share of units that converged in every round."""
    groups={}
    for r in read(folder/'application_ablation_raw.csv'):
        groups.setdefault((r['matrix'],int(r['rhs']),r['config']),[]).append(r)
    out=[]
    units=sorted({(r['matrix'],int(r['rhs'])) for r in read(folder/'application_ablation_raw.csv')})
    for config,_,_ in CONFIGS:
        ratios=[];ok=0
        for name,rhs in units:
            base=[float(x['total_ms']) for x in groups[name,rhs,'baseline']]
            own=groups[name,rhs,config]
            ratios.append(float(np.median(base))/float(np.median([float(x['total_ms']) for x in own])))
            ok+=all(x['ok']=='True' for x in own)
        out.append(dict(config=config,units=len(units),geomean=float(np.exp(np.mean(np.log(ratios)))),
                        best=float(max(ratios)),worst=float(min(ratios)),all_converged=ok))
    write_rows(folder/'application_ablation.csv',out)
    return out


if __name__=='__main__':
    import argparse
    from pathlib import Path
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    print(summarize(cli.parse_args().folder))
