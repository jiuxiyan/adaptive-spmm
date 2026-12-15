"""Check the actual R4 data grid, decision provenance, identities and convergence."""
import argparse
import csv
from itertools import product
import json
import math
from pathlib import Path
import re

from verify import check_phase, check_solver, invariant
from . import dispatch_v4 as d, large_inputs, round4 as p
from .bounded import budget
from .round2_verify import event_check, needs_review, projection_audit, solver_audit
from .stats import read


def _features(r):
    invariant(0<=int(r['excess128'])<=int(r['nnz']) and
              0<=float(r['pair_match'])<=1 and 0<=float(r['narrow_share'])<=1 and
              d.kind_of(r)==r['kind4'],'invalid structural signature')


def _identity(phase,meta,changes):
    if phase=='tune':
        return
    expected={r['matrix']:r['sha256'] for r in read(p.THIRD/f'{phase}_matrices.csv')}
    if phase=='test':
        expected.update(large_inputs.DIGESTS)
        for name,shape in large_inputs.SPECS.items():
            invariant(tuple(int(meta[name][k]) for k in ('rows','cols','nnz'))==shape,
                      'incorrect large input shape')
    invariant(set(meta)==set(expected),'wrong matrix inventory')
    changes.extend(m for m,h in expected.items() if meta[m]['sha256']!=h)


def _memory(folder,phase,meta,widths):
    samples=read(folder/f'{phase}_memory.csv')
    keys=set(product(meta,widths))
    for r in samples:
        name,k=r['matrix'],int(r['k'])
        invariant((name,k) in keys,'unexpected or repeated memory sample')
        keys.remove((name,k))
        f=meta[name]
        sizes=budget(int(f['rows']),int(f['cols']),int(f['nnz']),k)
        invariant(sizes['host_bytes']==int(r['model_host_extra'])
                  and sizes['gpu_bytes']==int(r['model_device'])
                  and int(r['process_rss_peak'])>=0
                  and 0<=int(r['pool_reserved_end'])<=int(r['device_total'])
                  and 0<=int(r['device_free_end'])<=int(r['device_total']),
                  'incorrect memory accounting')
    invariant(not keys,'missing end-of-width samples')


def _choice(method,row,k,n,v3,tables):
    if method in tables:
        return tables[method].entry(row,k,n,method)
    if method in ('adaptive_v3','width_v3'):
        return v3.entry(row,k,n,method)
    return method


def _solve(folder,smoke,device,changes,counts,v3,tables):
    check_solver(folder)
    extra={p.BIG_SYSTEM:dict(shape=[200704,200704],nnz=1001728,sha256=p.BIG_SHA,pc='jacobi')}
    failures=solver_audit(folder,smoke,device,p,p.THIRD,changes,counts,extra)
    run=json.loads((folder/'solve_run.json').read_text())
    invariant(run['initial']=='zero' and run['AV']=='FP32' and run['LS']=='FP64'
              and run['seed']=='103+rhs' and run['order_seed']==2012,'changed solver inputs')
    for name,spec in run['matrices'].items():
        f=run['features'][name]
        _features(f)
        invariant(spec['nnz']==f['nnz'] and spec['shape'][0]==f['rows'],'solver features mismatch')
    for name in ('solve_raw','solve_diagnostics'):
        for r in read(folder/(name+'.csv')):
            m=r['matrix']
            pc=run['matrices'][m]['pc']
            method=r['method'].split(':')[0]
            expected=_choice(method,run['features'][m],int(r['rhs']),p.HINT[pc],v3,tables)
            invariant(pc==r['pc'] and r['chosen']==expected and
                      0<=int(r['rank_min'])<=int(r['rank_last'])<=int(r['rhs'])
                      and all(0<=float(r[x])<math.inf for x in
                              ('av_ms','prepare_ms','verify_ms','solution_rel'))
                      and (r['ls_mode']!='svd' or int(r['ls_fallbacks'])==0),
                      'solver path, rank or time inconsistent')
    if not smoke:
        projection_audit(folder,p.LS)
        counts['projection_checks']=sum(len(read(folder/f'projection_{x}.csv')) for x in p.LS)
    return failures


def validate(folder,smoke=False):
    folder=Path(folder)
    def obj(name):
        return json.loads((folder/name).read_text(encoding='utf8'))
    device=obj('test_run.json')['device']
    invariant('4060' in device['device'] and device['cusparse']>0,'expected a 4060 with cuSPARSE')
    widths,reuses,trials,events=p.settings(smoke)
    counts,changes,seen={},[],set()
    skips=0
    for phase,names,methods in p.design(smoke):
        spec=obj(phase+'_run.json')
        invariant(spec['phase']==phase and spec['backend']=='cuda' and spec['device']==device
                  and spec['rounds']==trials and tuple(spec['methods'])==methods
                  and tuple(spec['widths'])==widths and tuple(spec['counts'])==reuses
                  and spec['public']==(phase=='test' and not smoke) and spec['precision']=='FP32'
                  and spec['dense_seed']=='42+k' and spec['order_seed']==127
                  and spec['event_protocol']==dict(zip(('warmup','windows','calls_per_window'),events)),
                  'incorrect R4 benchmark protocol')
        inputs=read(folder/f'{phase}_matrices.csv')
        meta={r['matrix']:r for r in inputs}
        invariant(len(inputs)==len(names) and set(meta)==set(names),'matrix set mismatch')
        for r in inputs:
            _features(r)
        if not smoke:
            _identity(phase,meta,changes)
        _memory(folder,phase,meta,widths)
        records=obj(phase+'_skipped.json')
        omitted={(x['matrix'],x['k'],x['method']) for x in records}
        invariant(len(records)==len(omitted) and omitted<=set(product(names,widths,methods))
                  and all(r.get('reason') for r in records),'unexplained or invalid skip')
        skips+=len(omitted)
        digests=check_phase(folder,phase)
        invariant(len(digests)==len(names) and digests.isdisjoint(seen)
                  and all(re.fullmatch('[0-9a-f]{64}',x) for x in digests),
                  'duplicate or shared input fingerprint')
        seen.update(digests)
        fixed=p.FIXED if phase=='test' else p.POOL
        counts[phase+'_events']=event_check(folder,phase,names,widths,events[1],
                                             {k for k in omitted if k[2] in fixed},fixed)
        if phase=='test':
            v3,tables,manifest=p.plans(folder)
            frozen=obj('routes.json')
            invariant(all(frozen[key]==choices for key,choices in manifest.items()) and
                      0<frozen['calibration_wall_seconds']<math.inf and
                      set(v3.width)==set(tables['adaptive_v4'].width)==set(widths),
                      'cannot reconstruct V3/V4 decisions from calibration')
        with (folder/f'{phase}_raw.csv').open(encoding='utf8',newline='') as src:
            count=0
            paths={}
            errors={}
            for r in csv.DictReader(src):
                k,n=int(r['k']),int(r['N'])
                method,m=r['method'],r['matrix']
                key=(m,k,n,method)
                if key not in paths:
                    paths[key]=_choice(method,meta[m],k,n,v3,tables) if phase=='test' else method
                invariant(paths[key]==r['chosen'] and paths[key] in fixed and
                          all(0<float(r[f])<math.inf for f in ('prepare_ms','call_ms','total_ms')),
                          'invalid label, time or frozen route')
                err=(float(r['rel']),float(r['component']))
                invariant(errors.setdefault((m,k,r['chosen']),err)==err,'error coverage mismatch')
                count+=1
            counts[phase+'_timings']=count
        med=read(folder/f'{phase}_median.csv')
        invariant({(r['matrix'],int(r['k']),int(r['N']),r['method']) for r in med}==paths.keys(),
                  'incomplete median grid')
        for r in med:
            invariant(r['chosen']==paths[r['matrix'],int(r['k']),int(r['N']),r['method']]
                      and int(r['trials'])==trials,'wrong median route or sample size')
    failures=_solve(folder,smoke,device,changes,counts,v3,tables)
    selection=read(folder/'selection.csv')
    invariant(len(selection)==len(meta)*len(widths)*len(reuses) and
              {(x['matrix'],int(x['k']),int(x['N'])) for x in selection}==set(product(meta,widths,reuses)),
              'selection report does not cover planned operator grid')
    for row in selection:
        key=row['matrix'],int(row['k']),int(row['N'])
        for field,method in [('width','width_v4'),('v4','adaptive_v4'),('budget','budget_v4')]:
            invariant(row[field]==paths.get(key+(method,),''),'selection summary mismatch')
    return dict(counts=counts,input_changes=changes,skips=skips,unconverged=failures,gpu=device['device'])


def check_export(folder):
    result=validate(folder)
    info=json.loads((folder/'provenance.json').read_text())
    invariant(info['protocol']=='round4' and all(info[k]==v for k,v in result.items())
              and re.fullmatch('[0-9a-f]{64}',info['source_sha256'])
              and (not info['git_head'] or re.fullmatch('[0-9a-f]{40}',info['git_head'])),
              'R4 provenance mismatch')
    invariant(info['status']==('review' if needs_review(info) else 'verified'),
              'incorrect R4 status')
    return info['status'],result


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    print(*check_export(cli.parse_args().folder))
