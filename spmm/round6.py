"""R6: tail_cta, merge4 and the sorted vector twin, the gated V6 schedules, then
the projection solve.

Every rectangle (phase, width block) is one bounded.run. The ten calibration
rectangles are measured first; the V5 controls and every V6 schedule are
rebuilt from this run's own records and frozen in routes.json before any test
or hold-out input is constructed. All selection records of the evaluation are
replayed afterwards from the frozen tables; nothing is logged inside a timed
job.
"""
from itertools import islice
import json
import time

import numpy as np

from . import bounded, check_projection, dispatch_v5 as d5, dispatch_v6 as d6, probe_v6
from . import round2, round5, round5_stress
from . import round6_design as design, round6_inputs as new, round6_public as public
from .cpu_backend import analyze
from .experiment import write_rows
from .stats import read

ROUNDS,DIAG_ROUNDS,EVENTS=design.REPEATS,3,design.EVENTS
RHS,SYSTEMS,LS,SOLVERS,BACKENDS=design.RHS,design.SYSTEMS,design.LS,design.SOLVERS,design.BACKENDS
BLOCKS=('base','wide')
CAL=tuple(design.CAL)
TEST=tuple(design.TEST)
SMOKE=dict(rounds=3,counts=(8,),events=(2,1,4),widths={'base':(4,32),'wide':(64,128)},
           keep=dict(round5.SMOKE['keep'],fit6=2,hold6=1,public6=1))
HINT=round2.HINT
SELECTION='matrix k N method chosen replay equal mode default final paid decision_ms predicted_default_ms leaf candidate'.split()


def rectangles(smoke):
    return [(phase,block) for phase in (*CAL,*TEST) for block in BLOCKS]


def names(phase,smoke):
    """Expected input inventory of a phase, without generating any matrix."""
    if phase in ('fit6','hold6'):
        full=tuple(design.inventory(phase))
    elif phase=='public6':
        full=design.PUBLIC
    else:
        full=round5.names(phase,False)
    keep=SMOKE['keep'].get(phase)
    return full[:keep] if smoke and keep else full


def settings(smoke,block):
    if smoke:
        return SMOKE['widths'][block],SMOKE['counts'],SMOKE['rounds'],SMOKE['events']
    return design.WIDTHS[block],design.COUNTS,ROUNDS,EVENTS


def inputs(phase,smoke):
    if phase=='fit6':
        source=lambda:new.calibration(names('fit6',smoke))
    elif phase=='hold6':
        source=new.holdout
    elif phase=='public6':
        source=public.inputs
    else:
        return round5.inputs(phase,smoke)
    keep=SMOKE['keep'].get(phase)
    return islice(source(),keep) if smoke and keep else source()


def plain(obj):
    """JSON-safe copy: numpy values and tuple keys as a JSON file gives them
    back (every key a string), so that a digest of the copy is a digest of
    the file."""
    def walk(o):
        if isinstance(o,dict):
            return {k if isinstance(k,(str,int,float,bool,type(None))) else str(k):walk(v) for k,v in o.items()}
        if isinstance(o,(list,tuple)):
            return [walk(v) for v in o]
        if isinstance(o,np.integer):
            return int(o)
        if isinstance(o,np.floating):
            return float(o)
        if isinstance(o,np.ndarray):
            return o.tolist()
        return o
    return json.loads(json.dumps(walk(obj),allow_nan=False))


def calibration(backend,folder,smoke=False):
    """The ten calibration rectangles, with machine-state samples between them."""
    start=time.perf_counter()
    samples=[]
    round2.dump(folder/'design.json',dict(
        planned=design.plan(),smoke=smoke,rounds=ROUNDS if not smoke else SMOKE['rounds'],
        rectangles=[dict(phase=phase,block=block,names=list(names(phase,smoke)),
                         widths=list(settings(smoke,block)[0]),counts=list(settings(smoke,block)[1]))
                    for phase,block in rectangles(smoke)]))
    for phase,block in rectangles(smoke):
        if phase in TEST:
            continue
        tag=phase+'_'+block
        round5.gpu_state(backend,tag,'start',start,samples)
        _rectangle(backend,folder,phase,block,smoke)
        round5.gpu_state(backend,tag,'end',start,samples)
        round2.dump(folder/'gpu_state.json',samples)
    return time.perf_counter()-start


def _rectangle(backend,folder,phase,block,smoke):
    spec=design.phase_spec(phase,block)
    widths,counts,rounds,events=settings(smoke,block)
    bounded.run(backend,folder,spec['phase'],rounds,widths,counts,phase in TEST and not smoke,
                spec['methods'],inputs(phase,smoke),events,adaptive=spec['adaptive'],extra_features=d6.extra)


def plans(folder,smoke=False,replay=True):
    """Every V6 schedule and the V5 controls, from this run's calibration only."""
    return d6.tables(folder,smoke=smoke,replay=replay)


def route_manifest(backend,tables,info,seconds):
    """Frozen routes: every schedule's table, costs, thresholds, training units,
    the mode of every cell, the nested replay and the kernel register use."""
    out=plain(dict(calibration_wall_seconds=seconds,**d6.manifest(tables,info),
                    gates={s:info[s]['gate'] for s in d6.VARIANTS},
                    parameters={s:info[s]['best'] for s in d6.VARIANTS},
                    nested_parameters=info.get('nested_parameters'),
                    fit_seconds=info.get('fit_seconds'),nested_seconds=info.get('nested_seconds'),
                    kernels=round5.kernel_info(backend),upload=backend.metadata().get('r5'),
                    kernels_r6=backend.metadata().get('r6'),
                    fallback='widths without a table, including q=8 of the one-step check, use tile'))
    out['sha256']=d5.digest(out)
    return out


def online_check(backend,folder,tables,smoke=False):
    """Every calibration input decides online once per cell with the frozen
    table, inside a timer, and must equal the independent replay of its record.
    The online time is compared with the cost the gate assumed."""
    model=tables['adaptive_v6']
    widths=sorted(SMOKE['widths']['base']+SMOKE['widths']['wide'] if smoke
                  else design.WIDTHS['base']+design.WIDTHS['wide'])
    counts=SMOKE['counts'] if smoke else design.COUNTS
    meta={}
    for phase in CAL:
        meta.update({r['matrix']:r for r in read(folder/f'{phase}_base_matrices.csv')})
    rows=[]
    for phase in CAL:
        for name,a in inputs(phase,False):
            if smoke and name not in names(phase,True):
                continue
            row=meta[name]
            for k in widths:
                for n in counts:
                    trace={}
                    tick=time.perf_counter()
                    choice=model.select(a,k,n,'adaptive_v6',trace)
                    ms=(time.perf_counter()-tick)*1e3
                    replay=model.entry(row,k,n,'adaptive_v6')
                    rows.append(dict(matrix=name,k=k,N=n,mode=trace['mode'],online=choice,replay=replay,
                                     online_ms=ms,assumed_ms=trace['decision_ms'],default=trace.get('default',''),
                                     switched=int(trace.get('switched',False))))
    write_rows(folder/'online_check.csv',rows)
    wrong=[r for r in rows if r['online']!=r['replay']]
    if wrong:
        raise ValueError(f'online decision differs from its replay on {len(wrong)} calibration cells')
    out={}
    for mode in d6.MODES:
        sel=[r for r in rows if r['mode']==mode]
        if sel:
            out[mode]=dict(cells=len(sel),online_ms=float(np.median([r['online_ms'] for r in sel])),
                           online_p90_ms=float(np.quantile([r['online_ms'] for r in sel],.9)),
                           assumed_ms=float(np.median([r['assumed_ms'] for r in sel])))
    return out


def replay(folder,tables,smoke=False):
    """Every adaptive record of the evaluation, replayed from the frozen tables
    and the exported features. A mismatch with the online choice is an error:
    the timed jobs logged nothing, so this is the only selection record."""
    rows=[]
    for phase,block in rectangles(smoke):
        if phase in CAL:
            continue
        meta={r['matrix']:r for r in read(folder/f'{phase}_{block}_matrices.csv')}
        seen=set()
        for r in read(folder/f'{phase}_{block}_raw.csv'):
            method=r['method']
            if method not in design.SCHEDULES:
                continue
            key=(r['matrix'],int(r['k']),int(r['N']),method)
            if key in seen:
                continue
            seen.add(key)
            trace={}
            choice=tables[d6.SHARED[method]].entry(meta[r['matrix']],int(r['k']),int(r['N']),method,trace)
            if choice!=r['chosen']:
                raise ValueError(f'online choice {r["chosen"]} differs from replay {choice}: {key}')
            rows.append(dict(matrix=r['matrix'],k=key[1],N=key[2],method=method,chosen=choice,replay=choice,
                             equal=1,mode=trace.get('mode',''),default=trace.get('default',trace.get('budget','')),
                             final=trace.get('final',choice),paid=int(trace.get('mode','D0')!='D0'),
                             decision_ms=trace.get('decision_ms',np.nan),
                             predicted_default_ms=trace.get('predicted_default_ms',np.nan),
                             leaf=trace.get('leaf',''),candidate=trace.get('candidate',''),
                             trace=json.dumps(plain(trace),sort_keys=True)))
    write_rows(folder/'selection.csv',rows)
    return rows


def solvers(backend,folder,smoke=False):
    """The projection solve on the six systems: formal rounds, diagnostic
    rounds, the two ablations, the rank stress and the projection checks."""
    problems=list(round5.systems(smoke))
    round2.measure_solvers(backend,folder,problems,(4,) if smoke else RHS,SOLVERS,
                           1 if smoke else ROUNDS,1 if smoke else DIAG_ROUNDS,profile_parts=True)
    spec=json.loads((folder/'solve_run.json').read_text())
    spec['features']={name:dict(nnz=A.nnz,rows=A.shape[0],cols=A.shape[1],**analyze(A),**d6.extra(A))
                      for name,A,pc in problems}
    round2.dump(folder/'solve_run.json',plain(spec))
    round5_stress.run(backend,folder,method='adaptive_v6')
    from .round6_ablation import run as ablation
    ablation(backend,folder,problems,smoke)
    if not smoke:
        for mode in LS:
            check_projection.validate(backend,folder,method='adaptive_v6',ls_mode=mode,
                                      output='projection_'+mode+'.csv')


def run(backend,folder,smoke=False,report=True):
    """One complete measurement: calibration, frozen tables, online check,
    evaluation, replay and solvers, then the report built from the files."""
    if backend.name!='cuda':
        raise ValueError('R6 requires an NVIDIA GPU')
    probe_v6.warmup()
    folder.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    samples=[]
    seconds=calibration(backend,folder,smoke)
    if not smoke:
        # Freeze the experiment-wide reference and metadata-only controls
        # before evaluation. Do not change routes.json or the timed grid.
        from .round6_baselines import freeze
        from .round6_score import calibration_plan
        path=folder/'design.json'
        spec=json.loads(path.read_text(encoding='utf8'))
        spec['global_fixed_calibration']=freeze(calibration_plan(folder))
        round2.dump(path,spec)
    tables,info=plans(folder,smoke)
    backend.v6_tables=tables
    backend.v5_tables={m:tables[m] for m in d6.V5}
    # Frozen before any test or hold-out input exists in this process.
    round2.dump(folder/'routes.json',route_manifest(backend,tables,info,seconds))
    if not smoke:
        write_rows(folder/'calibration_nested.csv',info['nested'])
    round2.dump(folder/'online_check.json',dict(
        summary=online_check(backend,folder,tables,smoke),
        note='Truly online decisions on calibration inputs with the frozen table, one timer per cell.'))
    for phase,block in rectangles(smoke):
        if phase in CAL:
            continue
        tag=phase+'_'+block
        round5.gpu_state(backend,tag,'start',start,samples)
        _rectangle(backend,folder,phase,block,smoke)
        round5.gpu_state(backend,tag,'end',start,samples)
        round2.dump(folder/'gpu_state.json',samples)
    replay(folder,tables,smoke)
    round5.gpu_state(backend,'solve','start',start,samples)
    solvers(backend,folder,smoke)
    round5.gpu_state(backend,'solve','end',start,samples)
    round2.dump(folder/'gpu_state.json',samples)
    if report:
        from .round6_report import summarize
        summarize(folder,smoke)
