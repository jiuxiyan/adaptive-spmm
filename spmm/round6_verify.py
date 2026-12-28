"""Check the actual R6 data grid, decision provenance, identities and convergence."""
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
from . import dispatch_v4 as d4, dispatch_v5 as d5, dispatch_v6 as d6, large_inputs, round6 as p
from . import round6_design as design, round6_inputs as r6, round5_stress as stress
from .round5_verify import stress_audit
from .bounded import budget
from .round2_verify import event_check, needs_review, projection_audit, solver_audit
from .stats import read

# Only this pre-fix table may use the historical nested calibration replay.
# _frozen still reconstructs all entries and checks the full content digest.
R6_ORIGINAL_TABLE='22c8d98b4a7b02bf14241a1532d83d1c9ae29754bdd0595698bff98930f7fd47'
NEW='solve5_irregular'
ABLATION=('baseline','device_residual','fused_update','both')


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
    invariant(all(0<=float(r[x])<=1 for x in ('ptr_excess','ptr_long','ptr_empty')) and float(r['ptr_cv'])>=0
              and float(r['ptr_longest'])==float(r['s5_longest']) and float(r['ptr_mean'])==float(r['s5_mean'])
              and float(r['ptr_ms'])>=0,'invalid pointer statistics')
    # R6: the bounded column probe, the ultra-long share and the decision costs.
    items,groups,overlap=int(r['probe_sampled_items']),int(r['probe_sampled_groups']),float(r['probe_overlap'])
    invariant(0<=items<=128*4*32 and 1<=groups<=128 and 0<=int(r['probe_sampled_rows'])<=128*4
              and 0<=int(r['probe_sampled_empty'])<=int(r['probe_sampled_rows'])
              and int(r['probe_sampled_union'])<=items and (1<=overlap<=4 if items else overlap==0)
              and all(float(r[x])>=0 for x in ('probe_local_span','probe_first_col_span','probe_sampled_mean',
                                               'probe_sampled_cv'))
              and int(r['probe_sampled_longest'])<=float(r['ptr_longest'])+1
              and 0<=float(r['ultra_nnz'])<=1,'invalid R6 probe record')
    invariant(all(float(r[f'dec_{m.lower()}_ms'])>=0 and float(r[f'dec_{m.lower()}_first_ms'])>=0
                  for m in d6.MODES),'invalid decision cost record')


def _identity(phase,meta,changes):
    """Compare with the R6 input lock, by name and fingerprint."""
    expected=design.identities()
    for name,shape in large_inputs.SPECS.items():
        if name in meta:
            invariant(tuple(int(meta[name][k]) for k in ('rows','cols','nnz'))==shape,'incorrect large input shape')
    for row in read(r6.MANIFEST):
        name=row['matrix']
        if row['phase']==phase and name in meta:
            invariant(all(int(float(meta[name][k]))==int(float(row[c])) for k,c in
                          (('rows','rows'),('cols','cols'),('nnz','nnz'),('ptr_longest','longest'))),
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
        invariant(sizes['host_bytes']==int(r['model_host_extra']) and sizes['gpu_bytes']==int(r['model_device'])
                  and int(r['process_rss_peak'])>=0 and 0<=int(r['pool_reserved_end'])<=int(r['device_total'])
                  and 0<=int(r['device_free_end'])<=int(r['device_total']),'incorrect memory accounting')
    invariant(not keys,'missing end-of-width samples')


def _choice(method,row,k,n,tables):
    """The frozen decision of a schedule for one exported feature record."""
    if method in tables:
        return tables[method].entry(row,k,n,method)
    return method


def _same_rebuild(actual,expected):
    """Allow last-place NumPy differences when re-fitting the pinned WSL run.

    The file digest remains exact. Names, routes, groups, structured keys and
    integer settings still have to match, as do all replayed decisions.
    """
    if isinstance(actual,float) and isinstance(expected,float):
        return math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-13)
    if isinstance(actual,dict) and isinstance(expected,dict):
        return actual.keys()==expected.keys() and all(
            _same_rebuild(actual[k],v) for k,v in expected.items())
    if isinstance(actual,list) and isinstance(expected,list):
        return len(actual)==len(expected) and all(
            _same_rebuild(a,b) for a,b in zip(actual,expected))
    return type(actual) is type(expected) and actual==expected


def _frozen(folder,tables,info,all_widths):
    """The frozen routes are exactly what this run's calibration rebuilds."""
    frozen=json.loads((folder/'routes.json').read_text())
    rebuilt=p.plain(dict(calibration_wall_seconds=frozen['calibration_wall_seconds'],**d6.manifest(tables,info),
                         gates={s:info[s]['gate'] for s in d6.VARIANTS},
                         parameters={s:info[s]['best'] for s in d6.VARIANTS},
                         nested_parameters=info.get('nested_parameters'),fallback=frozen['fallback'],
                         fit_seconds=frozen.get('fit_seconds'),nested_seconds=frozen.get('nested_seconds')))
    skip={'kernels','upload','kernels_r6','sha256'}
    stored={k:v for k,v in frozen.items() if k not in skip}
    invariant(frozen['sha256']==d5.digest({k:v for k,v in frozen.items() if k!='sha256'})
              and (_same_rebuild(stored,rebuilt) if frozen['sha256']==R6_ORIGINAL_TABLE else stored==rebuilt)
              and set(tables['adaptive_v6'].width)==set(all_widths) and set(tables['width_v5'].width)==set(all_widths),
              'cannot reconstruct V6/V5 decisions from calibration')


def ablation_audit(folder,smoke):
    """The 2x2 application ablation: every system, three multi-column widths,
    four configurations and the formal rounds; untimed mirrors agree with the
    host true residual."""
    run=json.loads((folder/'application_ablation_run.json').read_text())
    systems=design.SYSTEMS[:2] if smoke else design.SYSTEMS
    rhs=(4,) if smoke else (4,16,32)
    rounds=1 if smoke else p.ROUNDS
    invariant(run['backend']=='cuda' and tuple(run['systems'])==systems and tuple(run['rhs'])==rhs
              and tuple(run['configs'])==ABLATION and run['rounds']==rounds and run['method']=='adaptive_v6:guarded',
              'incorrect application ablation protocol')
    rows=read(folder/'application_ablation_raw.csv')
    keys={(r['matrix'],int(r['rhs']),r['config'],int(r['trial'])) for r in rows}
    invariant(keys==set(product(systems,rhs,ABLATION,range(rounds))) and len(rows)==len(keys),
              'incomplete or repeated application ablation')
    for r in rows:
        invariant((r['config']=='baseline')==(r['residual']=='host' and r['update']=='separate')
                  and all(0<float(r[x])<math.inf for x in ('total_ms','error')) and r['ok'] in ('True','False')
                  and int(r['device_checks'])>=0 and int(r['host_fallbacks'])<=int(r['device_checks'])
                  and float(r['mirror_max_diff'])<1e-9,'invalid application ablation record')
    return len(rows)


def validate(folder,smoke=False,identity=None):
    folder=Path(folder)
    identity=not smoke if identity is None else identity
    def obj(name):
        return json.loads((folder/name).read_text(encoding='utf8'))
    device=obj('test_base_run.json')['device']
    invariant('4060' in device['device'] and device['cusparse']>0,'expected a 4060 with cuSPARSE')
    if not smoke and obj('routes.json').get('sha256')==R6_ORIGINAL_TABLE:
        tables,info=d6.tables(folder,_archive=True)
    else:
        tables,info=p.plans(folder,smoke)
    all_widths=sorted(p.SMOKE['widths']['base']+p.SMOKE['widths']['wide'] if smoke
                      else design.WIDTHS['base']+design.WIDTHS['wide'])
    counts,changes,skips={},[],0
    owner={}
    meta={}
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
                  'incorrect R6 benchmark protocol')
        expected=p.names(phase,smoke)
        inputs=read(folder/f'{tag}_matrices.csv')
        table={r['matrix']:r for r in inputs}
        invariant(len(inputs)==len(expected) and set(table)==set(expected),'matrix set mismatch')
        for r in inputs:
            _features(r)
        if identity:
            _identity(phase,table,changes)
        _memory(folder,tag,table,widths)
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
            _frozen(folder,tables,info,all_widths)
        paths={}
        with (folder/f'{tag}_raw.csv').open(encoding='utf8',newline='') as src:
            count=0
            errors={}
            for r in csv.DictReader(src):
                k,n=int(r['k']),int(r['N'])
                method,m=r['method'],r['matrix']
                key=(m,k,n,method)
                if key not in paths:
                    paths[key]=_choice(method,table[m],k,n,tables) if method in design.SCHEDULES else method
                invariant(paths[key]==r['chosen'] and paths[key] in fixed
                          and all(0<float(r[f])<math.inf for f in ('prepare_ms','call_ms','total_ms'))
                          and 0<=int(r['trial'])<trials,'invalid label, time or frozen route')
                err=(float(r['rel']),float(r['component']))
                invariant(errors.setdefault((m,k,r['chosen']),err)==err,'error coverage mismatch')
                count+=1
            counts[tag+'_timings']=count
        # The repeated and the forced-probe schedules never leave the formal route.
        for (m,k,n,method),path in paths.items():
            if method in ('v6_repeat','v6_always_probe'):
                invariant(path==paths[m,k,n,'adaptive_v6'],'repeated schedule left the frozen route')
        med=read(folder/f'{tag}_median.csv')
        invariant({(r['matrix'],int(r['k']),int(r['N']),r['method']) for r in med}==paths.keys()
                  and all(int(r['trials'])==trials for r in med),'incomplete median grid')
        for r in med:
            invariant(r['chosen']==paths[r['matrix'],int(r['k']),int(r['N']),r['method']],'wrong median route')
        if phase in design.TEST:
            meta.update({m:dict(r,phase=phase) for m,r in table.items()})
    reuses=p.SMOKE['counts'] if smoke else design.COUNTS
    selection=read(folder/'selection.csv')
    wanted=set(product(meta,all_widths,reuses,design.SCHEDULES))
    invariant({(x['matrix'],int(x['k']),int(x['N']),x['method']) for x in selection}==wanted
              and len(selection)==len(wanted),'selection replay does not cover the evaluation grid')
    for row in selection:
        trace={}
        key=row['matrix'],int(row['k']),int(row['N'])
        method=row['method']
        choice=(tables[d6.SHARED[method]].entry(meta[row['matrix']],key[1],key[2],method,trace)
                if method in tables else method)
        invariant(row['chosen']==choice and row['replay']==choice and row['equal']=='1'
                  and row['mode']==trace.get('mode','') and int(row['paid'])==int(trace.get('mode','D0')!='D0'),
                  'selection replay differs from the frozen table')
    online=read(folder/'online_check.csv')
    invariant(all(r['online']==r['replay'] for r in online) and online
              and {(r['matrix'],int(r['k']),int(r['N'])) for r in online}==
              set(product([n for phase in p.CAL for n in p.names(phase,smoke)],all_widths,reuses)),
              'online calibration check incomplete or inconsistent')
    failures=_solve(folder,smoke,device,changes,counts,tables)
    counts['rank_stress_anomalies']=stress_audit(folder)
    counts['application_ablation']=ablation_audit(folder,smoke)
    return dict(counts=counts,input_changes=changes,skips=skips,unconverged=failures,gpu=device['device'])


def _solve(folder,smoke,device,changes,counts,tables):
    check_solver(folder)
    failures=solver_audit(folder,smoke,device,p,r6.HIST,changes,counts)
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
            invariant(pc==r['pc'] and r['chosen']==expected
                      and 0<=int(r['rank_min'])<=int(r['rank_last'])<=int(r['rhs'])
                      and all(0<=float(r[x])<math.inf for x in ('av_ms','prepare_ms','verify_ms','solution_rel'))
                      and (r['ls_mode']!='svd' or int(r['ls_fallbacks'])==0),
                      'solver path, rank or time inconsistent')
    if not smoke:
        projection_audit(folder,p.LS)
        counts['projection_checks']=sum(len(read(folder/f'projection_{x}.csv')) for x in p.LS)
    return failures


def check_export(folder):
    result=validate(folder)
    info=json.loads((folder/'provenance.json').read_text())
    invariant(info['protocol']=='round6' and all(info[k]==v for k,v in result.items())
              and re.fullmatch('[0-9a-f]{64}',info['source_sha256'])
              and (not info['git_head'] or re.fullmatch('[0-9a-f]{40}',info['git_head'])),
              'R6 provenance mismatch')
    invariant(info['status']==('review' if needs_review(info) else 'verified'),'incorrect R6 status')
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
    row=next(r for r in rows if r['method']=='adaptive_v6')
    other=next(m for m in design.candidates(int(row['k'])) if m!=row['chosen'])
    _rewrite(path,rows,lambda r:dict(r,chosen=other) if (r['matrix'],r['k'],r['N'],r['method'])==
             (row['matrix'],row['k'],row['N'],row['method']) else r)


def _modify_fingerprint(root):
    path=root/'test_base_matrices.csv'
    rows=read(path)
    _rewrite(path,rows,lambda r:dict(r,sha256='0'*64) if r is rows[0] else r)


def _drop_n16(root):
    """One reuse count of one group loses every trial."""
    path=root/'test_base_raw.csv'
    rows=read(path)
    row=next(r for r in rows if r['N']=='8' and r['method'] not in design.SCHEDULES)
    _rewrite(path,rows,lambda r:dict(r,N='16') if (r['matrix'],r['k'],r['method'])==
             (row['matrix'],row['k'],row['method']) and r['N']=='8' else r)


def _group_leak(root):
    """Rename one calibration matrix to a hold-out name in records and inventory."""
    name,target=p.names('cal',True)[0],p.names('hold6',True)[0]
    for suffix in ('_matrices.csv','_raw.csv','_events.csv','_median.csv','_memory.csv'):
        path=root/('cal_base'+suffix)
        path.write_text(path.read_text(encoding='utf8').replace(name,target),encoding='utf8')


def _digest_tamper(root):
    path=root/'routes.json'
    data=json.loads(path.read_text())
    data['sha256']='0'*64
    path.write_text(json.dumps(data,indent=1),encoding='utf8')


def _replace_table(root):
    path=root/'routes.json'
    data=json.loads(path.read_text())
    cells=data['adaptive_v6']['cells']
    if cells:
        cell=cells[sorted(cells)[0]]
        cell['value'][0][0]+=0.5
    else:
        widths=data['width_v6']['widths']
        k=sorted(widths)[0]
        widths[k]['width']=next(m for m in widths[k]['enabled'] if m!=widths[k]['width'])
    path.write_text(json.dumps(data,indent=1),encoding='utf8')


def _replace_mode(root):
    path=root/'routes.json'
    data=json.loads(path.read_text())
    gates=data['gates']['adaptive_v6']
    key=sorted(gates)[0]
    gates[key]='D0' if gates[key]!='D0' else 'DP'
    path.write_text(json.dumps(data,indent=1),encoding='utf8')


def _negative_time(root):
    path=root/'test_base_raw.csv'
    rows=read(path)
    _rewrite(path,rows,lambda r:dict(r,total_ms='-1') if r is rows[0] else r)


def _route_outside_pool(root):
    path=root/'test_base_raw.csv'
    rows=read(path)
    _rewrite(path,rows,lambda r:dict(r,chosen='spmv') if r['method']=='width_v6' else r)


def _repeat_diverges(root):
    """v6_repeat must follow the formal route of adaptive_v6 in every cell."""
    path=root/'test_base_raw.csv'
    rows=read(path)
    row=next(r for r in rows if r['method']=='v6_repeat')
    other=next(m for m in design.candidates(int(row['k'])) if m!=row['chosen'])
    _rewrite(path,rows,lambda r:dict(r,chosen=other) if (r['matrix'],r['k'],r['N'],r['method'])==
             (row['matrix'],row['k'],row['N'],row['method']) else r)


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


def _residual_failure(root):
    path=root/'test_base_raw.csv'
    rows=read(path)
    _rewrite(path,rows,lambda r:dict(r,rel='1e-3') if r is rows[0] else r)


def _replay_mismatch(root):
    path=root/'selection.csv'
    rows=read(path)
    row=next(r for r in rows if r['method']=='adaptive_v6')
    other=next(m for m in design.candidates(int(row['k'])) if m!=row['replay'])
    _rewrite(path,rows,lambda r:dict(r,replay=other) if r is row else r)


def _fake_decision(root):
    """A paid scan that the frozen gate never ordered."""
    path=root/'selection.csv'
    rows=read(path)
    row=next((r for r in rows if r['mode']=='D0'),rows[0])
    _rewrite(path,rows,lambda r:dict(r,mode='DP',paid='1') if r is row else r)


def _online_mismatch(root):
    path=root/'online_check.csv'
    rows=read(path)
    row=rows[0]
    other=next(m for m in design.candidates(int(row['k'])) if m!=row['online'])
    _rewrite(path,rows,lambda r:dict(r,online=other) if r is row else r)


def _rank_full(root):
    path=root/'rank_stress.csv'
    rows=read(path)
    def change(r):
        return dict(r,rank=str(stress.Q),fallbacks='0') if r['construction']=='duplicate_last' else r
    _rewrite(path,rows,change)


def _ablation_mirror(root):
    path=root/'application_ablation_raw.csv'
    rows=read(path)
    _rewrite(path,rows,lambda r:dict(r,mirror_max_diff='1e-6') if r is rows[0] else r)


def _wrong_provenance(root):
    # The export check must refuse a bundle that calls itself another round.
    path=root/'provenance.json'
    data=json.loads(path.read_text())
    data['protocol']='round5'
    path.write_text(json.dumps(data,indent=1),encoding='utf8')


CORRUPTIONS=(('delete_trial',_delete_trial),('duplicate_record',_duplicate_record),
             ('modify_chosen',_modify_chosen),('modify_fingerprint',_modify_fingerprint),
             ('drop_measured_n16',_drop_n16),('group_leak',_group_leak),('digest_tamper',_digest_tamper),
             ('replace_frozen_table',_replace_table),('replace_frozen_mode',_replace_mode),
             ('negative_time',_negative_time),('route_outside_pool',_route_outside_pool),
             ('repeat_diverges',_repeat_diverges),('fake_event_windows',_fake_events),
             ('confuse_formal_and_diagnostics',_confuse_formal),('residual_failure',_residual_failure),
             ('replay_mismatch',_replay_mismatch),('fake_decision',_fake_decision),
             ('online_mismatch',_online_mismatch),('rank_deficient_as_full',_rank_full),
             ('ablation_mirror',_ablation_mirror))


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
                # A changed fingerprint is listed in input_changes and makes the
                # campaign a review case. Only a silent pass is a miss.
                invariant(result['input_changes'],'corrupted archive accepted: '+name)
                rejected.append(name)
    with tempfile.TemporaryDirectory() as tmp:
        copy=Path(tmp)/'copy'
        shutil.copytree(folder,copy)
        info=json.loads((folder/'provenance.json').read_text()) if (folder/'provenance.json').exists() else None
        if info is not None:
            _wrong_provenance(copy)
            try:
                check_export(copy)
            except (ValueError,ArithmeticError):
                rejected.append('wrong_export')
            else:
                raise ValueError('corrupted export accepted')
    return rejected


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    print(*check_export(cli.parse_args().folder))
