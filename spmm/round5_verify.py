"""Check the actual R5 data grid, decision provenance, identities and convergence."""
import argparse
import csv
from itertools import product
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

from verify import check_phase, check_solver, invariant
from . import dispatch_v4 as d4, dispatch_v5 as d5, large_inputs, round5 as p
from . import round5_design as design, round5_diagnostics as td, round5_inputs as r5, round5_stress as stress
from .bounded import budget
from .round2_verify import event_check, needs_review, projection_audit, solver_audit
from .stats import read

NEW='solve5_irregular'


def _features(r):
    nnz=int(r['nnz'])
    invariant(0<=int(r['excess128'])<=nnz and 0<=float(r['pair_match'])<=1 and 0<=float(r['narrow_share'])<=1
              and d4.kind_of(r)==r['kind4'] and int(float(r['s5_longest']))==int(float(r['longest'])),
              'invalid structural signature')
    for group in (2,4):
        reuse,fill=float(r[f'union{group}_reuse']),float(r[f'union{group}_fill'])
        invariant(reuse>=1 and 1<=fill<=group and math.isclose(fill,group/reuse,rel_tol=1e-9)
                  or nnz==0 and reuse==0 and fill==0,'invalid union format record')
    invariant(1<=float(r['overlap'])<=4 and 0<=int(r['sampled_items'])<=128*4*32
              and 1<=int(r['sampled_groups'])<=128 and float(r['scan_ms'])>=0 and float(r['heavy_ms'])>=0,
              'invalid sampling record')
    # R5b pointer-only statistics of the conservative schedules.
    invariant(all(0<=float(r[x])<=1 for x in ('ptr_excess','ptr_long','ptr_empty')) and float(r['ptr_cv'])>=0
              and float(r['ptr_longest'])==float(r['s5_longest']) and float(r['ptr_mean'])==float(r['s5_mean'])
              and float(r['ptr_ms'])>=0,'invalid pointer statistics')


def _identity(phase,meta,changes):
    """Compare with the public archives and the R5 input lock, by name and fingerprint."""
    lock=read(r5.MANIFEST)
    if phase=='cal':
        expected={r['matrix']:r['sha256'] for r in read(p.THIRD/'cal_matrices.csv')}
    elif phase in ('train','tune'):
        # R4 re-measured these calibration inputs and published their fingerprints.
        expected={r['matrix']:r['sha256'] for r in read(p.FOURTH/f'{phase}_matrices.csv')}
    elif phase=='test':
        expected={r['matrix']:r['sha256'] for r in read(p.THIRD/'test_matrices.csv')}
        expected.update(large_inputs.DIGESTS)
        for name,shape in large_inputs.SPECS.items():
            if name in meta:
                invariant(tuple(int(meta[name][k]) for k in ('rows','cols','nnz'))==shape,
                          'incorrect large input shape')
    else:
        expected={r['matrix']:r['sha256'] for r in lock if r['phase']==phase}
        for row in lock:
            name=row['matrix']
            if row['phase']==phase and name in meta:
                invariant(all(int(float(meta[name][k]))==int(float(row[c])) for k,c in
                              (('rows','rows'),('cols','cols'),('nnz','nnz'),('s5_longest','longest'))),
                          'incorrect locked input shape: '+name)
    invariant(set(expected)>=set(meta),'wrong matrix inventory')
    changes.extend(m for m in meta if meta[m]['sha256']!=expected[m])


def _memory(folder,tag,meta,widths):
    samples=read(folder/f'{tag}_memory.csv')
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


def _choice(method,row,k,n,tables):
    """The frozen decision of a schedule for one exported feature record."""
    if method in tables:
        return tables[method].entry(row,k,n,method)
    return method


def stress_audit(folder):
    """Hard requirement: a duplicated direction is rank deficient and guarded
    falls back. Near-dependent groups are judged against the same-threshold
    FP64 reference; a disagreement or numerical outlier is counted, not hidden."""
    rows=read(folder/'rank_stress.csv')
    keys={(r['matrix'],r['construction'],r['mode']) for r in rows}
    invariant(keys==set(product(stress.MATRICES,stress.CASES,stress.MODES)) and len(rows)==len(keys),
              'incomplete or repeated rank stress design')
    anomalies=0
    for r in rows:
        rank,ref=int(r['rank']),int(r['rank_reference'])
        values=[float(r[x]) for x in ('sigma_ratio','residual_ratio','reference_ratio',
                                      'projection_error','orthogonality')]
        invariant(all(math.isfinite(x) and x>=0 for x in values) and 1<=rank<=stress.Q and 1<=ref<=stress.Q,
                  'invalid rank stress record')
        if r['mode']=='svd':
            invariant(int(r['fallbacks'])==0,'SVD path must not report a fallback')
        if r['construction']=='duplicate_last':
            invariant(ref==stress.Q-1 and rank==stress.Q-1 and
                      (r['mode']!='guarded' or int(r['fallbacks'])>=1),
                      'duplicate direction not reported as rank deficient')
        anomalies+=int(rank!=ref or float(r['projection_error'])>=1e-4
                       or float(r['orthogonality'])>=1e-5
                       or float(r['residual_ratio'])>float(r['reference_ratio'])+1e-6)
    return anomalies


def transfer_audit(folder,smoke,device):
    spec=json.loads((folder/'transfer_run.json').read_text())
    names=spec['matrices']
    invariant(spec['backend']=='cuda' and spec['device']==device and not spec['formal']
              and tuple(names)==(td.PILOT[2:3] if smoke else td.NAMES)
              and tuple(spec['widths'])==((16,) if smoke else td.WIDTHS)
              and tuple(spec['counts'])==((1,) if smoke else td.COUNTS)
              and spec['rounds']==(1 if smoke else td.ROUNDS), 'incorrect transfer diagnostic protocol')
    rows=read(folder/'transfer_diagnostics.csv')
    wanted=set(product(names,spec['widths'],spec['counts'],spec['kernels'],spec['uploads'],range(spec['rounds'])))
    keys={(r['matrix'],int(r['k']),int(r['N']),r['kernel'],r['upload'],int(r['trial'])) for r in rows}
    invariant(keys==wanted and len(rows)==len(keys),'incomplete or repeated transfer diagnostics')
    skipped=json.loads((folder/'transfer_skipped.json').read_text())
    invariant(sorted((x['matrix'],x['k'],x['N'],x['method']) for x in skipped)==
              sorted((r['matrix'],int(r['k']),int(r['N']),r['method']) for r in rows if r['reason']),
              'transfer skips not recorded')
    for r in rows:
        invariant(r['method']==td.PATHS[r['kernel'],r['upload']]
                  and r['budget']==('query' if r['upload']=='direct' else 'static')
                  and r['equal_budget']==('static' if r['upload']=='direct' else 'query'),
                  'wrong diagnostic path or budget basis')
        if r['reason']:
            continue
        times=[float(r[f]) for f in ('prepare_ms','call_ms','total_ms')]
        invariant(all(0<x<math.inf for x in times) and
                  math.isclose(times[2],times[0]+int(r['N'])*times[1],rel_tol=1e-10),
                  'diagnostic time accounting')
        parts=[float(r[f]) for f in ('alloc_ms','pack_ms','enqueue_ms','wait_ms')]
        invariant(all(x>=0 for x in parts) and
                  math.isclose(sum(parts),float(r['replay_ms']),rel_tol=1e-9,abs_tol=1e-9),
                  'segmented replay does not add up')
        invariant(all(float(r[f])>=0 for f in ('transfer_ms','resident_ms','query_ms','scan_ms','select_ms')),
                  'invalid diagnostic segment')
    expected=dict(large_inputs.DIGESTS)
    expected.update({r['matrix']:r['sha256'] for r in read(r5.MANIFEST) if r['phase']=='fit5'})
    got={r['matrix']:r['sha256'] for r in read(folder/'transfer_matrices.csv')}
    invariant(list(got)==list(names) and got=={n:expected[n] for n in names},
              'transfer diagnostic inputs differ from the locked inputs')
    return len(rows)


def validate(folder,smoke=False,identity=None):
    folder=Path(folder)
    identity=not smoke if identity is None else identity
    def obj(name):
        return json.loads((folder/name).read_text(encoding='utf8'))
    device=obj('test_base_run.json')['device']
    invariant('4060' in device['device'] and device['cusparse']>0,'expected a 4060 with cuSPARSE')
    tables,info=p.plans(folder)
    all_widths=sorted(p.SMOKE['widths']['base']+p.SMOKE['widths']['wide'] if smoke
                      else design.WIDTHS['base']+design.WIDTHS['wide'])
    counts,changes,skips={ },[],0
    owner={}
    choices={}
    for phase,block in p.rectangles(smoke):
        tag=phase+'_'+block
        widths,reuses,trials,events=p.settings(smoke,block)
        methods=design.phase_spec(phase,block)['methods']
        spec=obj(tag+'_run.json')
        invariant(spec['phase']==tag and spec['backend']=='cuda' and spec['device']==device
                  and spec['rounds']==trials and tuple(spec['methods'])==methods
                  and tuple(spec['widths'])==widths and tuple(spec['counts'])==reuses
                  and spec['public']==(phase in design.TEST and not smoke) and spec['precision']=='FP32'
                  and spec['dense_seed']=='42+k' and spec['order_seed']==127
                  and spec['event_protocol']==dict(zip(('warmup','windows','calls_per_window'),events)),
                  'incorrect R5 benchmark protocol')
        expected=p.names(phase,smoke)
        inputs=read(folder/f'{tag}_matrices.csv')
        meta={r['matrix']:r for r in inputs}
        invariant(len(inputs)==len(expected) and set(meta)==set(expected),'matrix set mismatch')
        for r in inputs:
            _features(r)
        if identity:
            _identity(phase,meta,changes)
        _memory(folder,tag,meta,widths)
        records=obj(tag+'_skipped.json')
        omitted={(x['matrix'],x['k'],x['method']) for x in records}
        invariant(len(records)==len(omitted) and omitted<=set(product(expected,widths,methods))
                  and all(x.get('reason') for x in records),'unexplained or invalid skip')
        skips+=len(omitted)
        digests=check_phase(folder,tag)
        invariant(len(digests)==len(expected) and all(re.fullmatch('[0-9a-f]{64}',x) for x in digests),
                  'wrong number of input fingerprints')
        # The two width blocks repeat an input of the same phase; nothing else repeats.
        for x in digests:
            invariant(owner.setdefault(x,phase)==phase,'duplicate or shared input fingerprint')
        fixed=[m for m in methods if m not in design.SCHEDULES]
        counts[tag+'_events']=event_check(folder,tag,expected,widths,events[1],
                                          {k for k in omitted if k[2] in fixed},fixed)
        if phase in design.TEST and block=='base':
            frozen=obj('routes.json')
            rebuilt=d5.manifest(tables,info)
            invariant(all(frozen[key]==value for key,value in rebuilt.items())
                      and frozen['sha256']==d5.digest({k:v for k,v in frozen.items() if k!='sha256'})
                      and 0<frozen['calibration_wall_seconds']<math.inf
                      and set(tables['adaptive_v5'].width)==set(all_widths)
                      and set(tables['adaptive_v4'].width)==set(all_widths),
                      'cannot reconstruct V4/V5 decisions from calibration')
        with (folder/f'{tag}_raw.csv').open(encoding='utf8',newline='') as src:
            count=0
            paths={}
            errors={}
            for r in csv.DictReader(src):
                k,n=int(r['k']),int(r['N'])
                method,m=r['method'],r['matrix']
                key=(m,k,n,method)
                if key not in paths:
                    paths[key]=_choice(method,meta[m],k,n,tables) if method in design.SCHEDULES else method
                invariant(paths[key]==r['chosen'] and paths[key] in fixed
                          and all(0<float(r[f])<math.inf for f in ('prepare_ms','call_ms','total_ms')),
                          'invalid label, time or frozen route')
                err=(float(r['rel']),float(r['component']))
                invariant(errors.setdefault((m,k,r['chosen']),err)==err,'error coverage mismatch')
                count+=1
            counts[tag+'_timings']=count
        med=read(folder/f'{tag}_median.csv')
        invariant({(r['matrix'],int(r['k']),int(r['N']),r['method']) for r in med}==paths.keys(),
                  'incomplete median grid')
        for r in med:
            invariant(r['chosen']==paths[r['matrix'],int(r['k']),int(r['N']),r['method']]
                      and int(r['trials'])==trials,'wrong median route or sample size')
        if phase in design.TEST:
            choices.update(paths)
    meta={r['matrix']:dict(r,phase=phase) for phase in design.TEST
          for r in read(folder/f'{phase}_base_matrices.csv')}
    failures=_solve(folder,smoke,device,changes,counts,tables)
    counts['rank_stress_anomalies']=stress_audit(folder)
    counts['transfer_diagnostics']=transfer_audit(folder,smoke,device)
    selection=read(folder/'selection.csv')
    reuses=p.SMOKE['counts'] if smoke else design.REUSE
    invariant(len(selection)==len(meta)*len(all_widths)*len(reuses) and
              {(x['matrix'],int(x['k']),int(x['N'])) for x in selection}==set(product(meta,all_widths,reuses)),
              'selection report does not cover planned operator grid')
    for row in selection:
        key=row['matrix'],int(row['k']),int(row['N'])
        for method in design.SCHEDULES:
            invariant(row[method]==choices.get(key+(method,),''),'selection summary mismatch: '+method)
        for mode in ('adaptive_v5','v5_initial','v5_oldprior','simple_v5','v5_conservative','v5_knn','v5_trees'):
            invariant(row[mode+'_replay']==_choice(mode,meta[row['matrix']],key[1],key[2],tables),
                      'selection replay differs from the frozen table')
    return dict(counts=counts,input_changes=changes,skips=skips,unconverged=failures,gpu=device['device'])


def _solve(folder,smoke,device,changes,counts,tables):
    check_solver(folder)
    extra={p.BIG_SYSTEM:dict(shape=[200704,200704],nnz=1001728,sha256=p.BIG_SHA,pc='jacobi')}
    for row in read(r5.MANIFEST):
        if row['phase']=='solve5':
            extra[NEW]=dict(shape=[int(row['rows']),int(row['cols'])],nnz=int(row['nnz']),
                            sha256=row['sha256'],pc='jacobi')
    failures=solver_audit(folder,smoke,device,p,p.FOURTH,changes,counts,extra)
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
            expected=_choice(method,run['features'][m],int(r['rhs']),p.HINT[pc],tables)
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


def check_export(folder):
    result=validate(folder)
    info=json.loads((folder/'provenance.json').read_text())
    invariant(info['protocol']=='round5' and all(info[k]==v for k,v in result.items())
              and re.fullmatch('[0-9a-f]{64}',info['source_sha256'])
              and (not info['git_head'] or re.fullmatch('[0-9a-f]{40}',info['git_head'])),
              'R5 provenance mismatch')
    invariant(info['status']==('review' if needs_review(info) else 'verified'),
              'incorrect R5 status')
    return info['status'],result


# ---- Negative acceptance tests -------------------------------------------
# Each corruption must make validate() reject a temporary copy. The original
# archive is never modified.

def _rewrite(path,rows,change):
    with path.open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(change(r) for r in rows)


def _delete_trial(root):
    path=root/'test_base_raw.csv'
    lines=path.read_text(encoding='utf8').splitlines(True)
    path.write_text(''.join(lines[:1]+lines[2:]),encoding='utf8')


def _duplicate_record(root):
    path=root/'test_base_raw.csv'
    lines=path.read_text(encoding='utf8').splitlines(True)
    path.write_text(''.join(lines+[lines[1]]),encoding='utf8')


def _modify_chosen(root):
    path=root/'test_base_raw.csv'
    rows=read(path)
    row=next(r for r in rows if r['method'] in design.SCHEDULES)
    other=next(m for m in design.BASE if m!=row['chosen'])
    _rewrite(path,rows,lambda r:dict(r,chosen=other) if r is row else r)


def _modify_fingerprint(root):
    path=root/'test_base_matrices.csv'
    rows=read(path)
    _rewrite(path,rows,lambda r:dict(r,sha256='0'*64) if r is rows[0] else r)


def _replace_table(root):
    path=root/'routes.json'
    data=json.loads(path.read_text())
    table=data['v5']['v5_initial']
    plans=table['widths'][next(iter(table['widths']))]['plans']
    cell=next(x for x in plans if x['final']!=x['budget'])
    cell['final']=cell['budget']
    path.write_text(json.dumps(data,indent=1),encoding='utf8')


def _replace_model(root):
    # Move the uncertainty weight of one frozen conservative family.
    path=root/'routes.json'
    data=json.loads(path.read_text())
    model=data['v5']['v5_knn']
    model['kappa']=model['kappa']+0.5
    path.write_text(json.dumps(data,indent=1),encoding='utf8')


def _mix_holdout(root):
    # Rename one calibration matrix to a hold-out name in records and inventory.
    name,target=p.names('cal',True)[0],p.names('hold5',True)[0]
    for suffix in ('_matrices.csv','_raw.csv','_events.csv','_median.csv','_memory.csv'):
        path=root/('cal_base'+suffix)
        path.write_text(path.read_text(encoding='utf8').replace(name,target),encoding='utf8')


def _fake_events(root):
    path=root/'test_base_events.csv'
    rows=read(path)
    row=rows[0]
    windows=json.loads(row['windows_ms'])
    _rewrite(path,rows,lambda r:dict(r,windows_ms=json.dumps([2*w for w in windows])) if r is row else r)


def _confuse_formal(root):
    # Rows of the separate, synchronized diagnostic rounds enter the formal file.
    path=root/'solve_raw.csv'
    fieldnames=list(read(path)[0])
    diag=[{k:v for k,v in r.items() if k in fieldnames} for r in read(root/'solve_diagnostics.csv')]
    with path.open('a',encoding='utf8',newline='') as f:
        csv.DictWriter(f,fieldnames=fieldnames,lineterminator='\n').writerows(diag)


def _rank_full(root):
    path=root/'rank_stress.csv'
    rows=read(path)
    def change(r):
        return dict(r,rank=str(stress.Q),fallbacks='0') if r['construction']=='duplicate_last' else r
    _rewrite(path,rows,change)


CORRUPTIONS=(('delete_trial',_delete_trial),('duplicate_record',_duplicate_record),
             ('modify_chosen',_modify_chosen),('modify_fingerprint',_modify_fingerprint),
             ('replace_frozen_table',_replace_table),('replace_frozen_model',_replace_model),
             ('mix_holdout_data',_mix_holdout),
             ('fake_event_windows',_fake_events),('confuse_formal_and_diagnostics',_confuse_formal),
             ('rank_deficient_as_full',_rank_full))


def acceptance(folder):
    """Every corruption below must be rejected, or at least reported, on a
    temporary copy of a smoke run."""
    validate(folder,True)
    rejected=[]
    for name,spoil in CORRUPTIONS:
        with tempfile.TemporaryDirectory() as tmp:
            copy=Path(tmp)/'copy'
            shutil.copytree(folder,copy)
            spoil(copy)
            try:
                result=validate(copy,True,identity=True)
            except (ValueError,ArithmeticError):
                rejected.append(name)
            else:
                # Validation may also pass and report the damage instead: a
                # changed fingerprint is listed in input_changes and makes the
                # campaign a review case. Only a silent pass is a miss.
                invariant(result['input_changes'],'corrupted archive accepted: '+name)
                rejected.append(name)
    return rejected


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    print(*check_export(cli.parse_args().folder))
