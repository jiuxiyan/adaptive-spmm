"""Check the actual R7 data grid, decision provenance, identities, the frozen
metadata and routes, the stress block, the clocks and the complete solve."""
import argparse
import csv
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

from verify import check_phase, invariant
from . import dispatch_v4 as d4, dispatch_v5 as d5, dispatch_v6 as d6, dispatch_v7 as d7, large_inputs
from . import round7 as p, round7_calibration as cal, round7_design as design, round7_inputs as xl
from . import round7_score as score, round7_solver as solver, round5_stress as stress
from .round5_verify import stress_audit
from .bounded import budget
from .round2_verify import event_check, needs_review, projection_audit
from .experiment import digest
from .stats import read

STATUSES=('ok','oom','nonconverged','invalid','skipped','error')
STEMS={'formal':'solve_raw','diagnostic':'solve_diagnostics','ablation':'solve_ablation'}
MOMENTS=('start','middle','after_operators','end')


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
    # R7: the single-pass pointer statistics must repeat the R6 pointer pass,
    # and every one of the five modes has a measured complete decision.
    invariant(all(0<=float(r[f'v7_ptr_{x}'])<=1 for x in ('excess','long','empty','ultra'))
              and float(r['v7_ptr_cv'])>=0 and float(r['v7_ptr_longest'])==float(r['longest'])
              and float(r['v7_ptr_mean'])==float(r['ptr_mean']) and float(r['v7_ptr_cv'])==float(r['ptr_cv'])
              and float(r['v7_ptr_ultra'])==float(r['ultra_nnz']) and float(r['v7_ptr_long'])==float(r['ptr_long'])
              and float(r['v7_ptr_empty'])==float(r['ptr_empty']) and float(r['v7_ptr_excess'])==float(r['ptr_excess']),
              'invalid R7 pointer record')
    for m in d7.MODES:
        first,median,p90=(float(r[f'v7_dec_{m.lower()}{s}']) for s in ('_first_ms','_ms','_p90_ms'))
        invariant(first>0 and 0<median<=p90 and math.isfinite(first+median+p90),f'invalid R7 decision cost ({m})')


def _identity(phase,meta,changes):
    """Compare with the R7 input lock, by name and fingerprint."""
    expected=design.identities()
    for row in json.loads(xl.MANIFEST.read_text(encoding='utf8')):
        name=row['matrix']
        if name in meta:
            invariant(all(int(float(meta[name][k]))==int(float(row[c])) for k,c in
                          (('rows','rows'),('cols','cols'),('nnz','nnz')))
                      and meta[name]['sha256']==row['sha256'],'incorrect locked public7 input: '+name)
    for name,shape in large_inputs.SPECS.items():
        if name in meta:
            invariant(tuple(int(meta[name][k]) for k in ('rows','cols','nnz'))==tuple(shape),'incorrect large input shape')
    invariant(set(expected)>=set(meta),'wrong matrix inventory')
    changes.extend(sorted(m for m in meta if meta[m]['sha256']!=expected.get(m)))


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
    """Allow last-place NumPy differences when re-fitting the calibration on
    another build. The file digest remains exact. Names, routes, groups,
    structured keys and integer settings still have to match, as do all
    replayed decisions."""
    if isinstance(actual,bool) or isinstance(expected,bool):
        return actual is expected
    if isinstance(actual,float) and isinstance(expected,float):
        return math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-13)
    if isinstance(actual,dict) and isinstance(expected,dict):
        return actual.keys()==expected.keys() and all(
            _same_rebuild(actual[k],v) for k,v in expected.items())
    if isinstance(actual,list) and isinstance(expected,list):
        return len(actual)==len(expected) and all(
            _same_rebuild(a,b) for a,b in zip(actual,expected))
    return type(actual) is type(expected) and actual==expected


def plans(folder,smoke=False,replay=True):
    """Rebuild every schedule from this run's calibration rectangles and the
    frozen metadata exactly as the runner did, then apply the recorded cost
    refit. The rebuilt adaptive table is what every solver record must have
    used. replay also repeats the nested leave-one-unit-out estimate and the
    offline control; the report leaves them out, the verifier does not."""
    folder=Path(folder)
    frozen=json.loads((folder/'metadata7.json').read_text(encoding='utf8'))
    if not smoke:
        invariant(frozen==score.calibration(folder),'metadata freeze differs from the calibration rows')
        records=cal.records(folder)
    else:
        records=p.smoke_records(folder)
    tables={method:score.Metadata(frozen) for method in design.FEATURES}
    groups=None if not smoke else d7.units(sorted(records[sorted(records)[0]]))
    trained,info=d7.tables(records,groups=groups,replay=replay,v6=True,strict=not smoke)
    tables.update(trained)
    if not smoke and replay:
        control,cinfo=cal.fit(records)
        info['control']=dict(schedule='corrected V6 mechanism on the R7 pool, offline diagnostic only',
                             parameters=cinfo['search']['best'],nested=d6.summary(cinfo['nested']),
                             nested_rows=len(cinfo['nested']))
    routes=json.loads((folder/'routes.json').read_text(encoding='utf8'))
    if routes['cost_refit']:
        costs=dict(tables[d7.V].costs)
        for refit in routes['cost_refit']:
            for key,v in refit['before'].items():
                s,mode=key.split(',')
                costs[int(s),mode]=v['online_ms']
        tables[d7.V].recost(costs)
    return tables,info,frozen,records


def _frozen(folder,tables,info,frozen,records,smoke):
    """The frozen routes are exactly what this run's calibration rebuilds, the
    online check agrees with its own rows and any cost refit had its cause."""
    folder=Path(folder)
    routes=json.loads((folder/'routes.json').read_text(encoding='utf8'))
    r7=routes['kernels_r7']
    invariant(r7.get('override') is None and all(r7.get(x) for x in ('stream7','split_tail7','wide7','bucket7')),
              'R7 kernel description missing or a development control was active')
    online=read(folder/'online_check.csv')
    keys={(int(r['scale']),r['mode']) for r in online if r['method']==d7.V}
    deviation={}
    for s,mode in sorted(keys):
        sel=[r for r in online if (int(r['scale']),r['mode'],r['method'])==(s,mode,d7.V)]
        assumed=float(np.median([float(r['assumed_ms']) for r in sel]))
        measured=float(np.median([float(r['online_ms']) for r in sel]))
        deviation[f'{s},{mode}']=dict(cells=len(sel),assumed_ms=assumed,online_ms=measured,
                                      ratio=measured/assumed if assumed>0 else None)
    rebuilt=p.plain(dict(metadata_sha256=sha256((folder/'metadata7.json').read_bytes()).hexdigest(),
                         metadata_selected=frozen['selected'],metadata_ranking=frozen['ranking'],
                         calibration_sha256=frozen.get('raw_sha256'),**d7.manifest(tables,info),
                         gates={s:info[s]['gate'] for s in d7.VARIANTS},costs=p.cost_records(records,tables[d7.V]),
                         online_costs={k:v['online_ms'] for k,v in deviation.items()},
                         cost_refit=routes['cost_refit'],offline_control=info.get('control'),
                         fallback=routes['fallback']))
    skip={'calibration_wall_seconds','freeze_seconds','fit_seconds','nested_seconds','kernels','upload',
          'kernels_r6','kernels_r7','sha256'}
    stored={k:v for k,v in routes.items() if k not in skip}
    widths=p.settings(smoke,'base')[0]+p.settings(smoke,'wide')[0]
    invariant(set(routes)==skip|set(rebuilt)
              and routes['sha256']==d5.digest({k:v for k,v in routes.items() if k!='sha256'})
              and _same_rebuild(stored,rebuilt)
              and all(set(tables[s].width)==set(widths) for s in (d7.V,'adaptive_v6')),
              'cannot reconstruct V7 decisions, costs or gates from calibration')
    invariant(len(routes['cost_refit'])<=1 and all(
        any(v['ratio'] is None or not .75<=v['ratio']<=1.25 for v in refit['before'].values())
        for refit in routes['cost_refit']),'cost refit without a deviation beyond 25 percent')
    check=json.loads((folder/'online_check.json').read_text(encoding='utf8'))
    invariant(_same_rebuild(check['deviation'],deviation) and _same_rebuild(check['refits'],routes['cost_refit'])
              and (not routes['cost_refit'] or _same_rebuild(routes['cost_refit'][0]['after'],deviation)),
              'online check summary differs from its rows')


def clock_verdict(states,limit=.02):
    """Flag every deviation of the monotonic clock beyond two percent."""
    out=[]
    for s in states:
        for key in ('monotonic_over_wall','monotonic_over_host','monotonic_over_event'):
            r=s.get(key)
            if r is not None and abs(r-1)>limit:
                out.append(f"{s['moment']}: {key}={r:.4f}")
    return out


def _stress(folder,precheck,counts):
    """The k=128 block is separate: its rows never enter the regular public7
    files, every refusal is listed with its cause before any allocation, and
    the methods that ran are complete."""
    spec=json.loads((folder/'public7_stress_run.json').read_text(encoding='utf8'))
    methods=design.phase_spec('public7','stress')['methods']
    invariant(spec['widths']==[128] and tuple(spec['methods'])==methods,'incorrect stress protocol')
    skipped=json.loads((folder/'public7_stress_skipped.json').read_text(encoding='utf8'))
    refused={(x['matrix'],x['method']) for x in precheck if x.get('refused')}
    listed={(x['matrix'],x['method']) for x in skipped
            if x['k']==128 and x['reason'].startswith('precheck_insufficient_device_memory')}
    invariant(all(x['reason'].startswith(('precheck_insufficient_device_memory','insufficient_host_memory',
                                           'joint_input_or_reference','numerical_check_failed','allocation_failed'))
                  for x in skipped) and refused==listed,
              'stress block refusals do not match the precheck list')
    invariant({int(r['k']) for r in read(folder/'public7_stress_raw.csv')}<={128}
              and not any(int(r['k'])==128 for stem in ('base','wide') for r in read(folder/f'public7_{stem}_raw.csv')),
              'stress rows in a regular file')
    # Every fixed method of the block that measures a width: the base block
    # at 4, 16 and 32, the wide block at 64, the stress block at 128.
    listed={(x['matrix'],x['k'],x['method']) for x in precheck}
    expected=set()
    for k,block in ((4,'base'),(16,'base'),(32,'base'),(64,'wide'),(128,'stress')):
        expected|=set(product(design.inventory('public7'),(k,),
                              [m for m in design.phase_spec('public7',block)['methods'] if m not in design.SCHEDULES]))
    invariant(len(listed)==len(precheck) and listed>=expected,'incomplete or repeated stress precheck')
    for x in precheck:
        if x['k']==128:
            invariant((x['stress_need']>x['device_free_plus_pool'])==bool(x.get('refused')),
                      'stress refusal does not follow the reduced model')
    peak_file=json.loads((folder/'public7_memory_peak.json').read_text(encoding='utf8'))
    peaks=peak_file['peaks']
    total=int(read(folder/'public7_stress_memory.csv')[0]['device_total'])
    invariant(all(v['samples']>0 and 0<v['device_used_peak']<=total for v in peaks.values())
              and set(peaks)=={'public7_base','public7_wide','public7_stress'},'incomplete memory peaks')
    counts['public7_prechecks']=len(precheck)
    errors=[f"{x['tag']}: {x['error']}" for x in peak_file.get('sampler_errors',[])]
    counts['sampler_errors']=len(errors)
    return len(skipped),errors


def validate(folder,smoke=False,identity=None):
    folder=Path(folder)
    identity=not smoke if identity is None else identity
    def obj(name):
        return json.loads((folder/name).read_text(encoding='utf8'))
    device=obj('test_base_run.json')['device']
    invariant('4060' in device['device'] and device['cusparse']>0 and device.get('r7',{}).get('override') is None,
              'expected a 4060 with cuSPARSE and no development override')
    clocks=obj('clock.json')
    invariant(tuple(s['moment'] for s in clocks['states'])==MOMENTS
              and clocks['deviations']==clock_verdict(clocks['states']),'incomplete or inconsistent clock protocol')
    tables,info,frozen,records=plans(folder,smoke)
    all_widths=sorted(p.settings(smoke,'base')[0]+p.settings(smoke,'wide')[0])
    # The online calibration check covers the cal grid; the loop variable
    # ends on the public7 stress rectangle and its N = 1, 8, 32.
    cal_counts=tuple(p.settings(smoke,'base')[1])
    counts,changes,skips,numeric,stress_skips,sampler_errors={},[],0,0,0,[]
    owner={}
    meta={}
    for phase,block in p.rectangles(smoke):
        if not p.names(phase,smoke):
            continue
        tag=phase+'_'+block
        widths,reuses,trials,events=p.settings(smoke,block,phase)
        methods=design.phase_spec(phase,block)['methods']
        spec=obj(tag+'_run.json')
        invariant(spec['phase']==tag and spec['backend']=='cuda' and spec['device']==device
                  and spec['rounds']==trials and tuple(spec['methods'])==methods
                  and tuple(spec['widths'])==widths and tuple(spec['counts'])==reuses
                  and spec['public']==(phase in design.TEST and not smoke) and spec['precision']=='FP32'
                  and spec['dense_seed']=='42+k' and spec['order_seed']==127
                  and spec['event_protocol']==dict(zip(('warmup','windows','calls_per_window'),events)),
                  'incorrect R7 benchmark protocol')
        expected=p.names(phase,smoke)
        inputs=read(folder/f'{tag}_matrices.csv')
        table={r['matrix']:r for r in inputs}
        invariant(len(inputs)==len(expected) and set(table)==set(expected),'matrix set mismatch')
        for r in inputs:
            _features(r)
        if identity:
            _identity(phase,table,changes)
        _memory(folder,tag,table,widths)
        skipped=obj(tag+'_skipped.json')
        omitted={(x['matrix'],x['k'],x['method']) for x in skipped}
        invariant(len(skipped)==len(omitted) and omitted<=set(product(expected,widths,methods))
                  and all(x.get('reason') for x in skipped),'unexplained or invalid skip')
        for x in skipped:
            if x['reason']=='numerical_check_failed':
                numeric+=1
                invariant(float(x.get('rel','nan'))>2e-5 or float(x.get('component','nan'))>2e-5,
                          'numerical failure within the limits')
        if block!='stress':
            skips+=len(omitted)
        digests=check_phase(folder,tag)
        invariant(len(digests)==len(expected) and all(re.fullmatch('[0-9a-f]{64}',x) for x in digests),
                  'wrong number of input fingerprints')
        # The width blocks repeat an input of the same phase; nothing else repeats.
        for x in digests:
            invariant(owner.setdefault(x,phase)==phase,'duplicate or shared input fingerprint')
        fixed=[m for m in methods if m not in design.SCHEDULES]
        counts[tag+'_events']=event_check(folder,tag,expected,widths,events[1],
                                          {k for k in omitted if k[2] in fixed},fixed)
        if phase in design.TEST and block=='base':
            _frozen(folder,tables,info,frozen,records,smoke)
        paths={}
        with (folder/f'{tag}_raw.csv').open(encoding='utf8',newline='') as src:
            count=0
            errors={}
            for r in csv.DictReader(src):
                k,n=int(r['k']),int(r['N'])
                method,m=r['method'],r['matrix']
                invariant(k in widths and n in reuses and m in expected,'record outside the rectangle')
                key=(m,k,n,method)
                if key not in paths:
                    paths[key]=_choice(method,table[m],k,n,tables)
                invariant(paths[key]==r['chosen'] and (method in design.SCHEDULES or paths[key]==method)
                          and all(0<float(r[f])<math.inf for f in ('prepare_ms','call_ms','total_ms'))
                          and 0<=int(r['trial'])<trials,'invalid label, time, width or frozen route')
                err=(float(r['rel']),float(r['component']))
                invariant(errors.setdefault((m,k,r['chosen']),err)==err,'error coverage mismatch')
                count+=1
            counts[tag+'_timings']=count
        # The repeated and the forced-probe schedules never leave the formal route.
        for (m,k,n,method),path in paths.items():
            if method in d7.PAID:
                invariant(path==paths[m,k,n,d7.PAID[method]],'repeated schedule left the frozen route')
        med=read(folder/f'{tag}_median.csv')
        invariant({(r['matrix'],int(r['k']),int(r['N']),r['method']) for r in med}==paths.keys()
                  and all(int(r['trials'])==trials for r in med),'incomplete median grid')
        for r in med:
            invariant(r['chosen']==paths[r['matrix'],int(r['k']),int(r['N']),r['method']],'wrong median route')
        if phase in design.TEST:
            meta.update({m:dict(r,phase=phase) for m,r in table.items()})
    if not smoke:
        stress_skips,sampler_errors=_stress(folder,json.loads((folder/'public7_precheck.json').read_text(encoding='utf8')),counts)
    selection=read(folder/'selection.csv')
    wanted=set()
    for phase,block in p.rectangles(smoke):
        # public7 has its own widths and counts and no N=16; the stress block
        # is not part of the selection replay. A schedule skipped at one
        # (matrix, width) has no record: its skip is listed and makes the run
        # a review case, the replay must cover everything else.
        if phase not in design.TEST or block=='stress' or not p.names(phase,smoke):
            continue
        spec=design.phase_spec(phase,block)
        grid=(spec['widths'],spec['counts']) if not smoke else p.settings(True,block)[:2]
        skipped={(x['matrix'],x['k'],x['method']) for x in obj(f'{phase}_{block}_skipped.json')}
        for matrix,k in product(p.names(phase,smoke),grid[0]):
            for method in design.SCHEDULES:
                if (matrix,k,method) not in skipped:
                    wanted|=set(product((matrix,),(k,),grid[1],(method,)))
    invariant({(x['matrix'],int(x['k']),int(x['N']),x['method']) for x in selection}==wanted
              and len(selection)==len(wanted),'selection replay does not cover the evaluation grid')
    for row in selection:
        trace=json.loads(row['trace'])
        key=row['matrix'],int(row['k']),int(row['N'])
        method=row['method']
        choice=_choice(method,meta[row['matrix']],key[1],key[2],tables)
        mode=trace.get('mode','D0')
        invariant(row['chosen']==choice and row['replay']==choice and row['equal']=='1' and row['mode']==mode
                  and int(row['paid'])==int(mode not in ('D0','DB')) and int(row['switched'])==int(trace.get('switched',False))
                  and row['default']==trace.get('default',choice) and row['final']==trace.get('final',choice),
                  'selection replay differs from the frozen table')
    online=read(folder/'online_check.csv')
    invariant(online and all(r['online']==r['replay'] for r in online)
              and {(r['matrix'],int(r['k']),int(r['N']),r['method']) for r in online}==
              set(product([n for phase in p.CAL for n in p.names(phase,smoke)],all_widths,cal_counts,(d7.V,'v7_always_probe'))),
              'online calibration check incomplete or inconsistent')
    flagged=p.jitter_flags(p.evaluation_trials(folder,smoke),smoke)
    note=json.loads((folder/'diagnostic27.json').read_text(encoding='utf8')) if (folder/'diagnostic27.json').exists() else None
    planned=set()
    counts['diagnostic27_timings']=0
    if note:
        invariant(note['forced']==smoke,'the forced diagnostic belongs to a smoke run only')
        for x in note['blocks']:
            tag=x['block']
            phase,block=tag[len('diagnostic27_'):].rsplit('_',1)
            spec=obj(tag+'_run.json')
            widths,reuses,_,_=p.settings(smoke,block,phase)
            invariant(tag.startswith('diagnostic27_') and x['rounds']==27 and spec['rounds']==27
                      and spec['backend']=='cuda' and spec['device']==device and not spec['public']
                      and set(spec['widths'])<=set(widths) and set(spec['counts'])<=set(reuses)
                      and set(spec['methods'])<=set(design.phase_spec(phase,block)['methods']),
                      'incorrect 27-round diagnostic protocol')
            check_phase(folder,tag)
            names=[r['matrix'] for r in read(folder/f'{tag}_matrices.csv')]
            invariant(set(names)<=set(p.names(phase,smoke)),'27-round diagnostic on an input outside the phase')
            for name in names:
                for k in spec['widths']:
                    for n in spec['counts']:
                        for m in spec['methods']:
                            planned.add((name,int(k),int(n),m,phase,block))
            counts['diagnostic27_timings']+=len(read(folder/f'{tag}_raw.csv'))
    invariant((planned!=set())==(note is not None) and (smoke or flagged<=planned),
              '27-round diagnostic missing for a flagged cell')
    failures=_solve(folder,smoke,device,changes,counts,tables,frozen['selected'],identity)
    counts['rank_stress_anomalies']=stress_audit(folder)
    if not smoke:
        projection_audit(folder,p.LS)
        counts['projection_checks']=sum(len(read(folder/f'projection_{x}.csv')) for x in p.LS)
    return dict(counts=counts,input_changes=changes,skips=skips,stress_skips=stress_skips,numerical_failures=numeric,
                unconverged=failures,gpu=device['device'],clock_deviations=clocks['deviations'],
                clocksource=[s['clocksource'] for s in clocks['states']],sampler_errors=sampler_errors)


def _solve(folder,smoke,device,changes,counts,tables,fixed,identity):
    run=json.loads((folder/'solve_run.json').read_text(encoding='utf8'))
    systems=[n for n,_,_ in p.solver_systems(smoke)]
    invariant(run['backend']=='cuda' and run['device']==device and run['global_fixed']==fixed
              and tuple(run['backends'])==solver.BACKENDS and tuple(run['profiles'])==solver.PROFILES
              and tuple(run['ablations'])==solver.ABLATIONS and run['tol']==solver.TOL and run['refresh']==12
              and run['maxiter']==160 and run['reuse_hint']==solver.HINT and run['ilu_params']==[1e-9,20]
              and run['seed']=='103+rhs' and run['initial']=='zero' and run['AV']=='FP32' and run['LS']=='FP64'
              and run['smoke']==smoke and run['rhs']==([4] if smoke else list(p.RHS))
              and run['device_rows']==solver.DEVICE_ROWS
              and run['table_sha256']==d5.digest(p.plain(tables[d7.V].manifest()))
              and run['routes_sha256']==sha256((folder/'routes.json').read_bytes()).hexdigest()
              and run['rounds']==(dict(formal=1,diagnostic=1,ablation=1) if smoke else dict(solver.ROUNDS)),
              'incorrect solver protocol')
    invariant(run['systems']==systems and set(run['matrices'])==set(systems),'solver systems changed')
    for name,spec in run['matrices'].items():
        f=run['features'][name]
        _features(f)
        invariant(spec['nnz']==f['nnz'] and spec['shape'][0]==f['rows'] and spec['shape'][1]==f['cols'],
                  'solver features mismatch')
    if identity:
        for name,A,pc in p.solver_systems(smoke):
            invariant(run['matrices'][name]['pc']==pc,'solver preconditioner changed')
            if run['matrices'][name]['sha256']!=digest(A):
                changes.append('solve/'+name)
    rows={stem:read(folder/f'{stem}.csv') for stem in STEMS.values()}
    mirror={(r['matrix'],int(r['rhs']),r['backend'],r['profile']):r for r in read(folder/'solve_mirror.csv')}
    memory={(r['matrix'],int(r['rhs'])):r for r in read(folder/'solve_memory.csv')}
    invariant(set(memory)==set(product(systems,run['rhs'])),'incomplete solver memory precheck')
    failed=0
    for stage,stem in STEMS.items():
        keys=set()
        wanted=set()
        for name in systems:
            for rhs in run['rhs']:
                for trial,label,profile in p.trials(name,rhs,stage,smoke):
                    wanted.add((name,rhs,label,profile,trial))
        for r in rows[stem]:
            key=(r['matrix'],int(r['rhs']),r['backend'],r['profile'],int(r['trial']))
            invariant(r['stage']==stage and key not in keys,'mixed stages or duplicate solver record')
            keys.add(key)
            spec=run['matrices'][r['matrix']]
            rhs=int(r['rhs'])
            invariant(r['status'] in STATUSES and r['pc']==spec['pc'] and r['input_sha256']==spec['sha256']
                      and r['table_sha256']==run['table_sha256'],'solver provenance inconsistent')
            if r['status']!='ok':
                invariant(bool(r.get('reason')),'failed solver record without a reason')
                failed+=1
                continue
            errors=json.loads(r['residuals'])
            invariant(len(errors)==rhs and all(math.isfinite(x) and 0<=x<=solver.TOL for x in errors)
                      and max(errors)==float(r['residual']) and r['check_ok'] in ('True','true')
                      and 0<=float(r['check_rel'])<=1e-9 and math.isfinite(float(r['solution_rel']))
                      and float(r['solution_rel'])>=0 and int(r['steps'])==int(r['calls'])<=160
                      and 0<=int(r['rank_min'])<=int(r['rank_last'])<=rhs
                      and 0<float(r['prepare_ms'])<math.inf and 0<=float(r['av_ms'])<math.inf
                      and float(r['prepare_ms'])+float(r['av_ms'])<=float(r['total_ms'])+1e-6
                      and 0<=float(r['verify_ms'])<math.inf and 0<float(r['total_ms'])<math.inf
                      and int(r['solution_copies'])>=int(int(r['steps'])>0)
                      and 0<=int(r['ls_fallbacks'])<=int(r['steps']) and r['ls_mode']=='guarded' and r['reason']=='',
                      'solver residual, rank, timing or copy count inconsistent')
            opts=solver.options(r['profile'],spec['shape'][0],r['pc'],stage)
            invariant(r['reuse_hint']==str(opts['reuse_hint']) and r['chosen']==_choice(
                fixed if r['backend']=='global_fixed' else r['backend'],run['features'][r['matrix']],rhs,
                opts['reuse_hint'],tables),'solver path differs from the frozen route')
            if opts['residual']=='device':
                m=mirror.get(key[:4])
                invariant(m is not None and m['ok'] in ('True','true') and 0<=float(m['mirror_max_diff'])<1e-9
                          and r['mirror_ok'] in ('True','true') and float(r['mirror_max_diff'])==float(m['mirror_max_diff'])
                          and (int(r['steps'])==0 or int(r['device_checks'])>=1)
                          and 0<=int(r['host_fallbacks'])<=int(r['device_checks']) and float(r['fallback_ms'])>=0,
                          'missing or failed device residual mirror')
            else:
                invariant(r['mirror_max_diff']=='' and r['mirror_ok']=='' and int(r['device_checks'])==0
                          and int(r['host_fallbacks'])==0,'host residual configuration with a device mirror')
            if stage=='diagnostic':
                invariant(all(math.isfinite(float(r[c])) and float(r[c])>=0 for c in ('ls_ms','pc_ms','update_ms')),
                          'diagnostic solver record without its parts')
            else:
                invariant(r['ls_ms']=='' and r['pc_ms']=='' and r['update_ms']=='',
                          'diagnostic parts in a formal or ablation record')
            mem=memory[r['matrix'],rhs]
            invariant(mem['feasible'] in ('True','true')
                      and int(mem['need_estimate'])<=int(mem['device_free'])+int(mem['pool_free']),
                      'solver ran although the precheck found insufficient memory')
        invariant(keys==wanted,f'incomplete {stage} solver design')
        counts[stem]=len(rows[stem])
    failures=[r for name in STEMS.values() for r in rows[name] if r['status']!='ok']
    listed=[r for r in read(folder/'solve_failures.csv')]
    invariant(len(failures)==failed and sorted(json.dumps(r,sort_keys=True) for r in failures)==
              sorted(json.dumps(r,sort_keys=True) for r in listed),
              'failure list does not match the raw solver records')
    return failed


def review(info):
    """Review unless every input matched the lock, no regular cell was skipped,
    every solve converged, the source state was clean and the monotonic clock
    stayed within two percent of the wall, host and event clocks, and the
    device memory peak sampler of every public7 rectangle ran throughout."""
    return bool(needs_review(info) or info['clock_deviations'] or info['stress_skips'] or info.get('sampler_errors'))


def check_export(folder,smoke=False):
    result=validate(folder,smoke)
    info=json.loads((Path(folder)/'provenance.json').read_text(encoding='utf8'))
    invariant(info['protocol']=='round7' and all(info.get(k)==v for k,v in result.items())
              and re.fullmatch('[0-9a-f]{64}',info['source_sha256'])
              and (not info['git_head'] or re.fullmatch('[0-9a-f]{40}',info['git_head'])),
              'R7 provenance mismatch')
    invariant(info['status']==('review' if review(info) else 'verified'),'incorrect R7 status')
    path=folder/'acceptance.json'
    if path.exists():
        acc=json.loads(path.read_text(encoding='utf8'))
        tested=set(acc['smoke']['rejected'])|set(acc['smoke']['not_applicable'])|set(acc['smoke']['accepted'])
        formal=set(acc['formal']['rejected'])|set(acc['formal']['not_applicable'])|set(acc['formal']['accepted'])
        invariant(not acc['smoke']['accepted'] and not acc['formal']['accepted']
                  and {n for n,_ in CORRUPTIONS}<=tested|formal and set(EXPORT_CLASSES)<=tested,
                  'acceptance record incomplete or a corruption was accepted')
    return info['status'],result


# ---- Negative acceptance tests -------------------------------------------
# Each corruption must make validate() reject a temporary copy. The original
# archive is never modified.

def _rewrite(path,rows,change):
    with path.open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(change(r) for r in rows)


def _pick(rows,predicate):
    row=next((r for r in rows if predicate(r)),None)
    if row is None:
        raise ValueError('nothing of that kind to corrupt')
    return row


def _other(row):
    return next(m for m in design.candidates(int(row['k'])) if m!=row['chosen'])


def _delete_trial(root):
    path=root/'test_base_raw.csv'
    lines=path.read_text(encoding='utf8').splitlines(True)
    path.write_text(''.join(lines[:1]+lines[2:]),encoding='utf8')


def _duplicate_record(root):
    path=root/'test_base_raw.csv'
    lines=path.read_text(encoding='utf8').splitlines(True)
    path.write_text(''.join(lines+[lines[1]]),encoding='utf8')


def _drop_n16(root):
    """Every trial of one group loses the reuse count N=16."""
    path=root/'test_base_raw.csv'
    rows=read(path)
    row=_pick(rows,lambda r:r['N']=='16' and r['method'] not in design.SCHEDULES)
    _rewrite(path,rows,lambda r:dict(r,N='8') if (r['matrix'],r['k'],r['method'])==
             (row['matrix'],row['k'],row['method']) and r['N']=='16' else r)


def _drop_control(root):
    """One fixed control (cuSPARSE) loses every trial of one width of one matrix."""
    path=root/'test_base_raw.csv'
    rows=read(path)
    row=_pick(rows,lambda r:r['method']=='cusparse')
    victim=(row['matrix'],row['k'])
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(r for r in rows if not ((r['matrix'],row['k'])==victim and r['method']=='cusparse'))


def _group_leak(root):
    """Rename one calibration matrix to a hold-out name in records and inventory."""
    name,target=p.names('cal',True)[0],p.names('hold7',True)[0]
    for suffix in ('_matrices.csv','_raw.csv','_events.csv','_median.csv','_memory.csv'):
        path=root/('cal_base'+suffix)
        path.write_text(path.read_text(encoding='utf8').replace(name,target),encoding='utf8')


def _modify_fingerprint(root):
    path=root/'test_base_matrices.csv'
    rows=read(path)
    _rewrite(path,rows,lambda r:dict(r,sha256='0'*64) if r is rows[0] else r)


def _training_reads_holdout(root):
    """A fold of the nested replay reports a unit that the lock does not know."""
    path=root/'routes.json'
    data=json.loads(path.read_text())
    rows=read(root/'calibration_nested_parameters.csv')
    rows[0]['unit']='zzz_leak'
    _rewrite(root/'calibration_nested_parameters.csv',rows,lambda r:r)
    data['nested_parameters']=[dict(r) for r in rows]
    data['sha256']=d5.digest({k:v for k,v in data.items() if k!='sha256'})
    path.write_text(json.dumps(data,indent=1),encoding='utf8')


def _unfrozen(root):
    (root/'metadata7.json').unlink()


def _digest_tamper(root):
    path=root/'routes.json'
    data=json.loads(path.read_text())
    data['sha256']='0'*64
    path.write_text(json.dumps(data,indent=1),encoding='utf8')


def _replace_table(root):
    """A cell of the frozen adaptive table takes another path."""
    path=root/'routes.json'
    data=json.loads(path.read_text())
    cells=data[d7.V]['cells']
    cell=cells[sorted(cells)[0]]
    cell['default']=next(m for m in design.candidates(int(sorted(cells)[0].split(',')[1])) if m!=cell['default'])
    data['sha256']=d5.digest({k:v for k,v in data.items() if k!='sha256'})
    path.write_text(json.dumps(data,indent=1),encoding='utf8')


def _illegal_width(root):
    path=root/'test_base_raw.csv'
    rows=read(path)
    _rewrite(path,rows,lambda r:dict(r,k='8') if r is rows[0] else r)


def _implicit_kernel(root):
    """A fixed library path reported as having run another kernel."""
    path=root/'test_base_raw.csv'
    rows=read(path)
    row=_pick(rows,lambda r:r['method']=='cusparse')
    _rewrite(path,rows,lambda r:dict(r,chosen='tile') if r is row else r)


def _repeat_diverges(root):
    """v7_repeat must follow the formal route of adaptive_v7 in every cell."""
    path=root/'test_base_raw.csv'
    rows=read(path)
    row=_pick(rows,lambda r:r['method']=='v7_repeat')
    _rewrite(path,rows,lambda r:dict(r,chosen=_other(r)) if (r['matrix'],r['k'],r['N'],r['method'])==
             (row['matrix'],row['k'],row['N'],row['method']) else r)


def _replay_mismatch(root):
    """A selection record whose replay column differs from the online route."""
    path=root/'selection.csv'
    rows=read(path)
    row=_pick(rows,lambda r:r['method']==d7.V)
    _rewrite(path,rows,lambda r:dict(r,replay=_other(r)) if r is row else r)


def _fake_decision(root):
    """A paid scan that the frozen gate never ordered."""
    path=root/'selection.csv'
    rows=read(path)
    row=_pick(rows,lambda r:r['mode']=='D0')
    _rewrite(path,rows,lambda r:dict(r,mode='DP',paid='1') if r is row else r)


def _online_mismatch(root):
    """An online calibration decision that the frozen table does not replay."""
    path=root/'online_check.csv'
    rows=read(path)
    row=_pick(rows,lambda r:r['method']==d7.V)
    other=next(m for m in design.candidates(int(row['k'])) if m!=row['online'])
    _rewrite(path,rows,lambda r:dict(r,online=other) if r is row else r)


def _fake_events(root):
    path=root/'test_base_events.csv'
    rows=read(path)
    row=rows[0]
    windows=json.loads(row['windows_ms'])
    _rewrite(path,rows,lambda r:dict(r,windows_ms=json.dumps([2*w for w in windows])) if r is row else r)


def _non_finite(root):
    path=root/'test_base_raw.csv'
    rows=read(path)
    _rewrite(path,rows,lambda r:dict(r,total_ms='nan') if r is rows[0] else r)


def _numerical_failure(root):
    path=root/'test_base_raw.csv'
    rows=read(path)
    _rewrite(path,rows,lambda r:dict(r,rel='1e-3') if r is rows[0] else r)


def _stress_in_main(root):
    """Rows of the separate k=128 block enter a regular public7 file."""
    src=read(root/'public7_stress_raw.csv')
    with (root/'public7_wide_raw.csv').open('a',encoding='utf8',newline='') as f:
        csv.DictWriter(f,fieldnames=list(src[0]),lineterminator='\n').writerows(src)


def _stress_unlisted(root):
    """A stress refusal that the precheck never recorded."""
    path=root/'public7_stress_skipped.json'
    data=json.loads(path.read_text())
    data.append(dict(matrix=design.inventory('public7')[0],k=128,method='tile',
                     reason='precheck_insufficient_device_memory: need 1, available 0'))
    path.write_text(json.dumps(data,indent=1),encoding='utf8')


def _confuse_formal(root):
    # Rows of the separate diagnostic rounds enter the formal file.
    path=root/'solve_raw.csv'
    fieldnames=list(read(path)[0])
    diag=[{k:v for k,v in r.items() if k in fieldnames} for r in read(root/'solve_diagnostics.csv')]
    with path.open('a',encoding='utf8',newline='') as f:
        csv.DictWriter(f,fieldnames=fieldnames,lineterminator='\n').writerows(diag)


def _missing_solution_copy(root):
    """A converged solve that never transferred the solution to the host."""
    path=root/'solve_raw.csv'
    rows=read(path)
    row=_pick(rows,lambda r:r['status']=='ok' and int(r['steps'])>0)
    _rewrite(path,rows,lambda r:dict(r,solution_copies='0') if r is row else r)


def _residual_failure(root):
    """A record that claims convergence above the tolerance."""
    path=root/'solve_raw.csv'
    rows=read(path)
    row=_pick(rows,lambda r:r['status']=='ok')
    rhs=int(row['rhs'])
    _rewrite(path,rows,lambda r:dict(r,residuals=json.dumps([2e-5]*rhs),residual='2e-5') if r is row else r)


def _residual_unchecked(root):
    """A record whose independent host check disagrees with the reported residual."""
    path=root/'solve_raw.csv'
    rows=read(path)
    row=_pick(rows,lambda r:r['status']=='ok')
    _rewrite(path,rows,lambda r:dict(r,check_rel='1e-3') if r is row else r)


def _mirror_missing(root):
    """The mirror of a device-residual configuration disappears."""
    path=root/'solve_mirror.csv'
    rows=read(path)
    target=_pick(read(root/'solve_raw.csv'),lambda r:r['status']=='ok' and r['mirror_ok'] in ('True','true'))
    keep=[r for r in rows if (r['matrix'],int(r['rhs']),r['backend'],r['profile'])!=
          (target['matrix'],int(target['rhs']),target['backend'],target['profile'])]
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(keep)


def _rank_full(root):
    path=root/'rank_stress.csv'
    rows=read(path)
    def change(r):
        return dict(r,rank=str(stress.Q),fallbacks='0') if r['construction']=='duplicate_last' else r
    _rewrite(path,rows,change)


def _wrong_provenance(root):
    # The export check must refuse a bundle that calls itself another round.
    path=root/'provenance.json'
    data=json.loads(path.read_text())
    data['protocol']='round6'
    path.write_text(json.dumps(data,indent=1),encoding='utf8')


def _false_verified(root):
    """A bundle that calls itself verified although a clock deviated."""
    path=root/'provenance.json'
    data=json.loads(path.read_text())
    data['status']='verified'
    data['clock_deviations']=['start: monotonic_over_wall=1.0500']
    path.write_text(json.dumps(data,indent=1),encoding='utf8')


CORRUPTIONS=(('delete_trial',_delete_trial),('duplicate_record',_duplicate_record),('drop_measured_n16',_drop_n16),
             ('drop_control',_drop_control),('group_leak',_group_leak),('modify_fingerprint',_modify_fingerprint),
             ('training_reads_holdout',_training_reads_holdout),('unfrozen',_unfrozen),('digest_tamper',_digest_tamper),
             ('replace_frozen_table',_replace_table),('illegal_width',_illegal_width),('implicit_kernel',_implicit_kernel),
             ('repeat_diverges',_repeat_diverges),('replay_mismatch',_replay_mismatch),('fake_decision',_fake_decision),
             ('online_mismatch',_online_mismatch),('fake_event_windows',_fake_events),('non_finite_time',_non_finite),
             ('numerical_limit',_numerical_failure),('stress_in_main',_stress_in_main),('stress_unlisted',_stress_unlisted),
             ('confuse_formal_and_diagnostics',_confuse_formal),('missing_solution_copy',_missing_solution_copy),
             ('residual_failure',_residual_failure),('residual_unchecked',_residual_unchecked),
             ('mirror_missing',_mirror_missing),('rank_deficient_as_full',_rank_full))


# Corruptions a smoke archive cannot contain: N=16, the stress block and the
# device-residual mirror (small systems keep the host residual). The campaign
# repeats them on the formal archive.
FORMAL_ONLY=('drop_measured_n16','stress_in_main','stress_unlisted','mirror_missing')
EXPORT_CLASSES=('unverified_export','false_verified')


def acceptance(folder,smoke=True,only=None):
    """Every corruption must be rejected on a temporary copy of a completed
    archive. A corruption that needs a file this archive does not have (the
    stress block of a smoke run) is reported as not applicable, never as
    passed: the campaign repeats those on the formal archive. The export
    check must refuse a wrong protocol and a false verified. Returns the
    lists rejected, not_applicable and accepted; the last must be empty."""
    folder=Path(folder)
    clean=validate(folder,smoke)
    invariant(not clean['input_changes'],'the inputs must match the lock before copies are corrupted')
    out=dict(rejected=[],not_applicable=[],accepted=[])
    for name,spoil in (*CORRUPTIONS,('unverified_export',_wrong_provenance),('false_verified',_false_verified)):
        if only and name not in only:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            copy=Path(tmp)/'copy'
            shutil.copytree(folder,copy)
            if name in EXPORT_CLASSES:
                if not (copy/'provenance.json').exists():
                    synthetic=dict(clean,protocol='round7',source_sha256='0'*64,source_sha256_end='0'*64,
                                   git_head='',git_head_end='',git_dirty=False,git_dirty_end=False,
                                   sources_tracked=True,sources_tracked_end=True)
                    synthetic['status']='review' if review(synthetic) else 'verified'
                    (copy/'provenance.json').write_text(json.dumps(synthetic),encoding='utf8')
                spoil(copy)
                try:
                    check_export(copy,smoke)
                except (ValueError,ArithmeticError):
                    out['rejected'].append(name)
                else:
                    out['accepted'].append(name)
                continue
            try:
                spoil(copy)
            except (ValueError,FileNotFoundError,IndexError,StopIteration):
                out['not_applicable'].append(name)   # nothing of that kind in this archive
                continue
            try:
                result=validate(copy,smoke,identity=True)
            except Exception:
                out['rejected'].append(name)
            else:
                if result['input_changes']:
                    # A changed fingerprint is listed and makes the archive a
                    # review case: it can never be exported as verified.
                    out['rejected'].append(name)
                else:
                    out['accepted'].append(name)
    return out


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--smoke',action='store_true')
    args=cli.parse_args()
    print(*check_export(args.folder,args.smoke))
