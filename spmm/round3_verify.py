"""Check R3 evidence, including frozen policies, trial identities and operator routes."""
from itertools import product
from pathlib import Path
import argparse
import json
import math
import re
from verify import check_phase, check_solver, invariant
from . import dispatch_v2, dispatch_v3 as d, holdout3, resident, round3 as p
from .round2_verify import event_check, solver_audit, projection_audit, needs_review
from .stats import read


def v2_entry(table, features, k, n):
    base=dispatch_v2.default(k)
    if n<8 or int(features['nnz'])<6000:
        return base
    paths=table.table.get((k,d.horizon(n)))
    if not paths:
        return base
    _,regular,hubs,clumps=paths
    if float(features['longest'])>=256 and float(features['cv'])>=1.5:
        return hubs
    if (regular!=clumps or regular=='sell') and float(features['density4'])>=.74 and (k==1 or k%4==0):
        return clumps
    return base if regular=='sell' and float(features['sell_ratio'])>1.15 else regular


def routes_check(folder,meta,plans):
    v2, v3, restricted = p.tables(folder)
    invariant(plans['v2']==v2.manifest() and plans['v3']==v3.manifest()
              and plans['no_new']==restricted.manifest()
              and 0 < plans['calibration_wall_seconds'] < math.inf,
              'cannot rebuild frozen tables from calibration data')
    for r in read(folder/'test_raw.csv'):
        m,k,n = r['method'],int(r['k']),int(r['N'])
        if m in d.MODES:
            table = restricted if m=='v3_no_new' else v3
            expected = table.entry(meta[r['matrix']],k,n,m)
        elif m=='width_only':
            expected = dispatch_v2.default(k)
        elif m=='adaptive_v2':
            expected = v2_entry(v2,meta[r['matrix']],k,n)
        else:
            expected = m
        invariant(r['chosen']==expected, 'recorded kernel differs from frozen route')
    return v2,v3


def validate(folder, smoke=False):
    folder=Path(folder)
    def obj(file):
        return json.loads((folder/file).read_text(encoding='utf8'))
    device=obj('test_run.json')['device']
    invariant('4060' in device['device'] and device['cusparse']>0, 'expected RTX 4060 and cuSPARSE')
    widths,counts,trials,events = ((4,64),(8,),3,(2,1,4)) if smoke else (p.WIDTHS,p.REUSE,p.ROUNDS,p.EVENTS)
    cases = p.LEGACY[:3] if smoke else p.TEST_NAMES
    extra = d.EXTRA[:2] if smoke else d.EXTRA
    changes,seen,summary = [], set(), {}
    skips = 0
    for phase,names,methods,fixed in [('cal',dispatch_v2.FAMILIES,p.CAL,p.CAL),
                                       ('train',extra,p.TRAIN,p.TRAIN),
                                       ('test',cases,p.TEST,p.FIXED)]:
        fingerprints = check_phase(folder,phase)
        invariant(seen.isdisjoint(fingerprints), 'calibration/test contamination')
        seen.update(fingerprints)
        run = obj(phase+'_run.json')
        invariant(run['phase']==phase and run['backend']=='cuda' and run['device']==device
                  and run['rounds']==trials and tuple(run['methods'])==methods
                  and tuple(run['widths'])==widths and tuple(run['counts'])==counts
                  and run['public']==(phase=='test' and not smoke) and run['precision']=='FP32'
                  and run['dense_seed']=='42+k' and run['order_seed']==127
                  and run['event_protocol']==dict(zip(('warmup','windows','calls_per_window'),events)),
                  'operator protocol changed')
        spec = read(folder/(phase+'_matrices.csv'))
        meta = {r['matrix']:r for r in spec}
        invariant(set(meta)==set(names) and len(names)==len(spec)==len(fingerprints)
                  and all(re.fullmatch('[0-9a-f]{64}',h) for h in fingerprints),
                  'incomplete input set or repeated fingerprint')
        if not smoke and phase!='train':
            known = {r['matrix']:r['sha256'] for r in read(p.SECOND/(phase+'_matrices.csv'))}
            if phase=='test':
                known.update(holdout3.DIGESTS)
            changes.extend(name for name,sha in known.items() if meta[name]['sha256']!=sha)
        records = obj(phase+'_skipped.json')
        omitted = {(x['matrix'],x['k'],x['method']) for x in records}
        invariant(len(records)==len(omitted) and omitted<=set(product(names,widths,methods)),
                  'duplicate or invalid skip')
        skips += len(omitted)
        summary[phase+'_events'] = event_check(folder,phase,names,widths,events[1],
                                               {x for x in omitted if x[-1] in fixed},fixed)
        raw=read(folder/(phase+'_raw.csv'))
        invariant(all(0 < float(r['call_ms']) < math.inf and 0 < float(r['total_ms']) < math.inf
                      and (r['method'] not in fixed or r['chosen']==r['method']) for r in raw),
                  'invalid timing or mislabeled fixed method')
        summary[phase+'_timings']=len(raw)
        del raw
    v2,v3=routes_check(folder,meta,obj('routes.json'))
    check_solver(folder)
    failures=solver_audit(folder,smoke,device,p,p.SECOND,changes,summary)
    info=obj('solve_run.json')
    invariant(info['initial']=='zero' and info['AV']=='FP32' and info['LS']=='FP64'
              and info['seed']=='103+rhs' and info['order_seed']==2012, 'solver configuration changed')
    for file in ('solve_raw.csv','solve_diagnostics.csv'):
        for row in read(folder/file):
            method = row['method'].split(':')[0]
            width = int(row['rhs'])
            invariant(0<=int(row['rank_min'])<=int(row['rank_last'])<=width
                      and row['pc']==info['matrices'][row['matrix']]['pc']
                      and all(0<=float(row[x])<math.inf for x in
                              ('prepare_ms','verify_ms','av_ms','solution_rel'))
                      and (row['ls_mode']!='svd' or int(row['ls_fallbacks'])==0),
                      'incorrect solver rank, timing or metadata')
            f=info['features'][row['matrix']]
            spec=info['matrices'][row['matrix']]
            invariant(f['nnz']==spec['nnz'] and f['rows']==spec['shape'][0], 'solver input mismatch')
            n=p.HINT[row['pc']]
            choices={'width_v3':v3.width[width], 'adaptive_v3':v3.entry(f,width,n,mode='adaptive_v3'),
                     'cusparse':'cusparse', 'adaptive_v2':v2_entry(v2,f,width,n)}
            invariant(row['chosen']==choices[method], 'incorrect solve kernel')
    if not smoke:
        projection_audit(folder,p.LS)
        summary['projection_checks']=sum(len(read(folder/f'projection_{ls}.csv')) for ls in p.LS)
    summary.update(resident.validate(folder,cases,widths,smoke))
    skips += summary['resident_skips']
    return dict(counts=summary, input_changes=changes, skips=skips, unconverged=failures,
                gpu=device['device'])


def check_export(folder):
    result=validate(folder)
    info=json.loads((folder/'provenance.json').read_text(encoding='utf8'))
    invariant(info['protocol']=='round3' and all(info[k]==v for k,v in result.items())
              and re.fullmatch('[0-9a-f]{64}',info['source_sha256'])
              and (not info['git_head'] or re.fullmatch('[0-9a-f]{40}',info['git_head'])),
              'R3 provenance mismatch')
    invariant(info['status']==('review' if needs_review(info) else 'verified'),
              'incorrect R3 completion status')
    return info['status'],result


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    print(*check_export(cli.parse_args().folder))
