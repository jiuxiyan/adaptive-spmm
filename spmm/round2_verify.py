"""Checks for the round 2 design. Also used by the public results exporter."""
from itertools import product
from pathlib import Path
import json
import math
from statistics import median
from .dispatch_v2 import calibrated
from . import round2 as protocol
from .stats import read
from verify import check_phase, check_solver, invariant


def projection_audit(folder,modes=('qr','svd')):
    expected={(m,q,s) for m in ('bcsstk17','sherman3','bar')
              for q,s in ((1,1),(4,4),(8,16),(16,16),(32,32))}
    for mode in modes:
        rows=read(folder/f'projection_{mode}.csv')
        keys={(r['matrix'],int(r['q']),int(r['rhs'])) for r in rows}
        invariant(keys==expected and len(rows)==len(keys),'missing or repeated projection')
        for r in rows:
            invariant(0<=float(r['orthogonality'])<1e-5 and 0<=float(r['relative_to_fp64'])<1e-4
                      and 0<=float(r['residual_ratio'])<=1+1e-6, 'invalid projection')


def event_check(folder,phase,names,widths,windows,skipped,methods=protocol.CAL):
    rows=read(folder/f'{phase}_events.csv')
    keys={(r['matrix'],int(r['k']),r['method']) for r in rows}
    expected=set(product(names,widths,methods))-skipped
    invariant(keys==expected and len(rows)==len(keys),'missing or repeated event windows')
    for row in rows:
        times=json.loads(row['windows_ms'])
        invariant(len(times)==windows and all(math.isfinite(x) and x>0 for x in times)
                  and math.isclose(median(times),float(row['device_ms'])),'bad event time')
    return len(rows)


def validate(folder,smoke=False):
    def obj(name):
        return json.loads((folder/name).read_text(encoding='utf8'))
    cal=check_phase(folder,'cal')
    test=check_phase(folder,'test')
    check_solver(folder)
    invariant(cal.isdisjoint(test),'calibration and test overlap')
    meta=obj('test_run.json')
    device=meta['device']
    invariant('4060' in device['device'] and device['cusparse']>0,'wrong device or library')
    steps=3 if smoke else protocol.ROUNDS
    widths=(4,64) if smoke else protocol.WIDTHS
    counts=(8,) if smoke else protocol.REUSE
    event_settings=(2,1,4) if smoke else protocol.EVENTS
    cals=('cal_tiny','cal_random','cal_clumps','cal_hubs')
    tests=protocol.ORIGINAL[:3] if smoke else protocol.ORIGINAL+protocol.NAMES
    skips=0
    summary={}
    differences=[]
    for phase,names,methods in [('cal',cals,protocol.CAL),('test',tests,protocol.TEST)]:
        m=obj(phase+'_run.json')
        invariant(m['backend']=='cuda' and m['device']==device and m['rounds']==steps
                  and tuple(m['methods'])==methods and tuple(m['widths'])==widths
                  and tuple(m['counts'])==counts and m['precision']=='FP32'
                  and m['public']==(phase=='test' and not smoke)
                  and m['event_protocol']==dict(zip(('warmup','windows','calls_per_window'),event_settings)),
                  'incorrect operator protocol')
        spec=read(folder/f'{phase}_matrices.csv')
        ids={x['matrix']:x['sha256'] for x in spec}
        invariant(set(ids)==set(names) and len(spec)==len(set(ids.values()))==len(names),'incorrect inputs')
        if not smoke:
            old=read(protocol.FIRST/f'{phase}_matrices.csv')
            differences.extend(x['matrix'] for x in old if ids.get(x['matrix'])!=x['sha256'])
        skipped={(x['matrix'],x['k'],x['method']) for x in obj(phase+'_skipped.json')}
        skips+=len(skipped)
        event_count=event_check(folder,phase,names,widths,event_settings[1],skipped)
        summary[phase+'_events']=event_count
        summary[phase+'_timings']=len(read(folder/f'{phase}_raw.csv'))
    plans=obj('routes.json')
    for key,warp in [('routes',True),('no_warp',False)]:
        invariant(plans[key]==calibrated(folder,allow_warp=warp).manifest(),
                  'routing table not reproducible from calibration')
    failures=solver_audit(folder,smoke,device,protocol,protocol.FIRST,differences,summary)
    if not smoke:
        projection_audit(folder)
    return dict(counts=summary,input_changes=differences,skips=skips,unconverged=failures,
                gpu=device['device'])


def solver_audit(folder,smoke,device,protocol,reference,differences,summary,extra_systems=None):
    s=json.loads((folder/'solve_run.json').read_text(encoding='utf8'))
    systems=protocol.SYSTEMS[:2] if smoke else protocol.SYSTEMS
    rhs=(4,) if smoke else protocol.RHS
    invariant(s['backend']=='cuda' and s['device']==device and tuple(s['methods'])==protocol.SOLVERS
              and tuple(s['widths'])==rhs and set(s['matrices'])==set(systems)
              and s['rounds']==(1 if smoke else protocol.ROUNDS)
              and s['diagnostic_rounds']==(1 if smoke else protocol.DIAG_ROUNDS)
              and s['tol']==1e-5 and s['refresh']==12 and s['maxiter']==160
              and s['reuse_hint']==protocol.HINT and s['ilu_params']==[1e-9,20],
              'incorrect solver protocol')
    if not smoke:
        prev=json.loads((reference/'solve_run.json').read_text())['matrices']
        if extra_systems:
            prev.update(extra_systems)
        differences.extend('solve/'+k for k,v in s['matrices'].items() if prev.get(k)!=v)
    failures=0
    for file,n in [('solve_raw',s['rounds']),('solve_diagnostics',s['diagnostic_rounds'])]:
        rows=read(folder/(file+'.csv'))
        keys={(r['matrix'],int(r['rhs']),r['method'],int(r['trial'])) for r in rows}
        invariant(len(rows)==len(keys) and keys==set(product(systems,rhs,s['methods'],range(n))),
                  'incomplete solve design')
        for row in rows:
            diag=file=='solve_diagnostics'
            errors=json.loads(row['residuals'])
            invariant(row['method'].split(':')[1]==row['ls_mode'] and ('ls_ms' in row)==diag
                      and 0<=int(row['ls_fallbacks'])<=int(row['steps'])
                      and int(row['steps'])==int(row['calls'])<=s['maxiter']
                      and math.isfinite(float(row['total_ms'])) and float(row['total_ms'])>0
                      and math.isfinite(float(row['solution_rel']))
                      and len(errors)==int(row['rhs']) and all(math.isfinite(x) and x>=0 for x in errors)
                      and max(errors)==float(row['residual']) and row['ok']==str(max(errors)<=s['tol']),
                      'bad solve record')
            if diag:
                accounted=sum(float(row[c]) for c in ('av_ms','verify_ms','ls_ms','prepare_ms'))
                invariant(0<=float(row['ls_ms'])<=accounted<=float(row['total_ms']),'diagnostic time mismatch')
            failures+=row['ok']!='True'
        summary[file]=len(rows)
    return failures


def needs_review(info):
    return bool(info['input_changes'] or info['skips'] or info['unconverged'] or
                info['source_sha256']!=info['source_sha256_end'] or not info['git_head']
                or info['git_head']!=info['git_head_end'] or
                any(info[key] is not False for key in ('git_dirty','git_dirty_end')) or
                not (info['sources_tracked'] and info['sources_tracked_end']))


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    args=cli.parse_args()
    actual=validate(args.folder)
    info=json.loads((args.folder/'provenance.json').read_text(encoding='utf8'))
    invariant(info['protocol']=='round2' and all(info[k]==v for k,v in actual.items()),
              'round 2 provenance mismatch')
    invariant(info['status']==('review' if needs_review(info) else 'verified'),
              'incorrect review status')
    print(info['status'],actual)
