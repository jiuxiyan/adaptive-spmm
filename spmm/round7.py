"""R7: four new CUDA paths, the V7 schedules, the 3M-row inputs and the complete
projection solve.

Every rectangle (phase, width block) is one bounded.run. The twelve calibration
rectangles are measured first. metadata7.json is frozen by round7_score.freeze
before any evaluation file exists, every V7 schedule is trained on this run's
own records, the online calibration check runs with the frozen selector and
routes.json is written before any evaluation input is constructed. All
selection records of the evaluation are replayed afterwards from the frozen
tables; nothing is logged inside a timed job.

Clock protocol (docs/round7/protocol.md, section 5): the WSL clocksource, the
monotonic clock against the host-synchronized wall clock and against CUDA
events are recorded at the start, the middle and the end of a run.
"""
import csv
from hashlib import sha256
from itertools import islice
import json
import subprocess
import threading
import time

import numpy as np

from . import application, bounded, check_projection, dispatch_v5 as d5, dispatch_v6 as d6
from . import dispatch_v7 as d7, probe_v6, round2, round5, round5_stress
from . import round7_calibration as cal, round7_design as design, round7_inputs as xl
from . import round7_score as score, round7_solver as solver
from .cpu_backend import analyze
from .experiment import digest, write_rows
from .stats import read

ROUNDS,EVENTS=design.REPEATS,design.EVENTS
CAL=tuple(design.CAL)
TEST=tuple(design.TEST)
RHS=design.prev.RHS
LS=design.prev.LS
HINT=round2.HINT
STAGES=('formal','diagnostic','ablation')
SMOKE=dict(rounds=3,counts=(8,),events=(2,1,4),widths={'base':(4,32),'wide':(64,128)},
           keep=dict(round5.SMOKE['keep'],fit6=2,hold6=1,public6=1,fit7=2,hold7=1,public7=0))
ONLINE=('matrix k N method mode online replay online_ms assumed_ms default switched scale paid').split()
SELECTION=('matrix k N method chosen replay equal mode default final paid switched decision_ms online_cost_ms '
           'predicted_default_ms candidate leaf leaf_units informed_level signals fallback trace').split()
SOLVE=('matrix rhs stage trial backend profile status pc chosen reuse_hint steps calls rank_min rank_last ls_mode '
       'ls_fallbacks device_checks host_fallbacks fallback_ms prepare_ms av_ms verify_ms total_ms residuals residual '
       'solution_rel check_rel check_ok solution_copies paths thresholds input_sha256 table_sha256 mirror_max_diff '
       'mirror_ok free_before free_after reason pc_ms ls_ms update_ms').split()
MIRROR=('matrix rhs backend profile steps reference_steps device_checks host_fallbacks mirror_max_diff ok '
        'solution_rel').split()
MEMORY='matrix rhs rows need_estimate device_free pool_free host_available feasible'.split()
CLOCK_SOURCE='/sys/devices/system/clocksource/clocksource0/current_clocksource'


def write(path,rows,fields):
    """CSV with a fixed header, also when there is no row at all."""
    with open(path,'w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(fields),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def rectangles(smoke):
    out=[(phase,block) for phase in (*CAL,*TEST) for block in ('base','wide')]
    if not smoke:
        out.append(('public7','stress'))
    return out


def names(phase,smoke):
    """Expected input inventory of a phase, without generating any matrix."""
    full=tuple(design.inventory(phase))
    keep=SMOKE['keep'].get(phase) if smoke else None
    return full[:keep] if keep is not None else full


def settings(smoke,block,phase='cal'):
    """Widths, counts, rounds and events of one rectangle. public7 has its
    own registered grid (4, 16, 32 and 64 columns, N = 1, 8, 32; the k = 128
    stress block), every other phase the grid of the cal block of its kind."""
    if smoke:
        return SMOKE['widths'][block],SMOKE['counts'],SMOKE['rounds'],SMOKE['events']
    spec=design.phase_spec('public7' if (phase=='public7' or block=='stress') else 'cal',block)
    return tuple(spec['widths']),tuple(spec['counts']),ROUNDS,EVENTS


def inputs(phase,smoke):
    """A fresh iterator per rectangle; one matrix resident at a time."""
    if phase=='fit7':
        source=design.synth.inputs
    elif phase=='hold7':
        source=design.synth.inputs
    elif phase=='public7':
        source=xl.inputs
    else:
        from . import round6
        source=lambda:round6.inputs(phase,False)
    stream=(source('fit7') if phase=='fit7' else source('hold7') if phase=='hold7' else source())
    keep=SMOKE['keep'].get(phase) if smoke else None
    return islice(stream,keep) if keep is not None else stream


def plain(obj):
    """JSON-safe copy: numpy values and tuple keys as a JSON file gives them
    back (every key a string), so that a digest of the copy is a digest of the
    file."""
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


# ---- clocks ---------------------------------------------------------------------

def _host_time():
    """Independent host wall clock through the interop bridge, when available."""
    try:
        text=subprocess.run(['powershell.exe','-NoProfile','-Command',
                             '[DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()'],
                            capture_output=True,text=True,timeout=60).stdout.strip()
        return int(text)/1e3,'powershell.exe UtcNow'
    except (OSError,ValueError,subprocess.SubprocessError):
        return None,'host clock unavailable'


def read_clocksource():
    try:
        with open(CLOCK_SOURCE) as f:
            return f.read().strip()
    except OSError:
        return 'unavailable'


def clock_state(backend,moment,seconds=5.):
    """Clocksource, the monotonic clock against the wall clock over a short
    sleep and against the host clock, and one copy loop measured by CUDA
    events and by the monotonic clock."""
    state=dict(moment=moment,clocksource=read_clocksource())
    t0,w0=time.perf_counter(),time.time()
    h0,note=_host_time()
    time.sleep(seconds)
    t1,w1=time.perf_counter(),time.time()
    h1,_=_host_time()
    state.update(sleep_monotonic_s=t1-t0,sleep_wall_s=w1-w0,host_clock=note)
    if w1>w0:
        state['monotonic_over_wall']=(t1-t0)/(w1-w0)
    if h0 and h1 and h1>h0:
        state['monotonic_over_host']=(t1-t0)/(h1-h0)
    try:
        cp=backend.xp
        src=cp.ones(32*1024*1024,dtype=cp.float32)
        dst=cp.empty_like(src)
        loop=lambda: [cp.copyto(dst,src) for _ in range(40)]
        backend.sync()
        event=float(np.median([backend.event_ms(loop,1) for _ in range(5)]))
        tick=time.perf_counter()
        for _ in range(5):
            loop()
        backend.sync()
        host=(time.perf_counter()-tick)*1e3/5
        state.update(event_ms=event,monotonic_ms=host,monotonic_over_event=host/event)
        del src,dst
    except Exception as exc:  # diagnostic only
        state['event_error']=str(exc)[:200]
    return state


def clock_verdict(states,limit=.02):
    """Flag every deviation of the monotonic clock beyond two percent."""
    out=[]
    for s in states:
        for key in ('monotonic_over_wall','monotonic_over_host','monotonic_over_event'):
            r=s.get(key)
            if r is not None and abs(r-1)>limit:
                out.append(f"{s['moment']}: {key}={r:.4f}")
    return out


# ---- memory ---------------------------------------------------------------------

class PeakSampler:
    """Polls used device memory every 50 ms while the public7 rectangles run.
    The end-of-width snapshots of bounded.run are not peaks."""
    def __init__(self,backend,period=.05):
        self.backend,self.period=backend,period
        self.samples=[]
        self.error=None
        self.stop=threading.Event()
        self.thread=None
    def _loop(self,tag):
        cp=self.backend.xp
        try:
            with cp.cuda.Device(self.backend.device_id):
                while not self.stop.is_set():
                    free,total=cp.cuda.runtime.memGetInfo()
                    self.samples.append(dict(tag=tag,wall=time.time(),device_used=total-free,device_total=total))
                    self.stop.wait(self.period)
        except Exception as exc:   # recorded with the peaks, never silent
            self.error=f'{type(exc).__name__}: {str(exc)[:160]}'
    def start(self,tag):
        self.stop.clear()
        self.thread=threading.Thread(target=self._loop,args=(tag,),daemon=True)
        self.thread.start()
    def halt(self):
        self.stop.set()
        if self.thread:
            self.thread.join()
            self.thread=None
    def peaks(self):
        out={}
        for s in self.samples:
            p=out.setdefault(s['tag'],dict(device_used_peak=0,samples=0))
            p['device_used_peak']=max(p['device_used_peak'],s['device_used'])
            p['samples']+=1
        return out


def stress_need(rows,nnz,k,method=''):
    """Device bytes of the reduced stress model of docs/round7/large.md: the
    CSR, two B and one output (one validation output at a time), plus what the
    path itself adds on top of it as cuda_backend.prepare accounts for it:
    the pack/unpack pair of the column-loop SpMV path, and the extra B and
    the packed copy of the CSR of packed_cusparse."""
    b,c=4*rows*k,4*rows*k
    extra={'spmv':b+c,'packed_cusparse':b+12*nnz}.get(method,0)
    return 4*(rows+1)+8*nnz+2*b+c+extra


def memory_precheck(backend,phase,block,records,sampler):
    """public7 only. Before every width: host memory available, free device
    memory and the regular model. Per method at k=128 the reduced model
    against free memory plus the pool; a method whose reduced need does not
    fit is refused before any allocation and listed here, never in the main
    skipped files of the regular widths."""
    if phase!='public7':
        return None
    cp=backend.xp
    def free_bytes():
        backend.sync()
        free,total=cp.cuda.runtime.memGetInfo()
        return int(free)+int(cp.get_default_memory_pool().free_bytes()),int(total)
    def precheck(name,a,k,method):
        rows,z=a.shape[0],a.nnz
        avail,total=free_bytes()
        host=bounded._available()
        row=dict(matrix=name,block=f'{phase}_{block}',rows=rows,nnz=z,k=k,method=method,device_free_plus_pool=avail,
                 device_total=total,host_available=host,model_device=bounded.budget(rows,a.shape[1],z,k)['gpu_bytes'],
                 host_need=bounded.host_need(rows,a.shape[1],z,k))
        if k==128:
            need=stress_need(rows,z,k,method)
            row.update(stress_need=need)
            if need>avail:
                row['refused']=True
                records.append(row)
                return f'precheck_insufficient_device_memory: need {need}, available {avail}'
        records.append(row)
        return None
    return precheck


# ---- calibration, freeze, routes -------------------------------------------------

def _rectangle(backend,folder,phase,block,smoke,precheck=None):
    spec=design.phase_spec(phase,block)
    widths,counts,rounds,events=settings(smoke,block,phase)
    if not smoke:
        assert (widths,counts)==(tuple(spec['widths']),tuple(spec['counts'])),(phase,block)
    bounded.run(backend,folder,spec['phase'],rounds,widths,counts,phase in TEST and not smoke,spec['methods'],
                inputs(phase,smoke),events,adaptive=spec['adaptive'],extra_features=d7.extra,
                precheck=precheck,strict_numerics=False)


def calibration(backend,folder,smoke=False):
    """The twelve calibration rectangles, with machine-state samples between them."""
    start=time.perf_counter()
    samples=[]
    round2.dump(folder/'design.json',dict(
        planned=design.plan(),smoke=smoke,rounds=ROUNDS if not smoke else SMOKE['rounds'],
        rectangles=[dict(phase=phase,block=block,names=list(names(phase,smoke)),
                         widths=list(settings(smoke,block,phase)[0]),counts=list(settings(smoke,block,phase)[1]))
                    for phase,block in rectangles(smoke)]))
    for phase,block in rectangles(smoke):
        if phase in TEST or not names(phase,smoke):
            continue
        tag=phase+'_'+block
        round5.gpu_state(backend,tag,'start',start,samples)
        _rectangle(backend,folder,phase,block,smoke)
        round5.gpu_state(backend,tag,'end',start,samples)
        round2.dump(folder/'gpu_state.json',samples)
    return time.perf_counter()-start


def smoke_metadata(folder):
    """The metadata rules of a development smoke run on a subset, by the same
    argmin as round7_score.fit on the smoke widths and counts. Never a formal
    freeze and never a formal result."""
    from itertools import product
    cells={}
    present=[]
    for phase in CAL:
        if not names(phase,True):
            continue
        for block in ('base','wide'):
            spec=design.phase_spec(phase,block)
            meta={r['matrix']:r for r in read(folder/f'{spec["phase"]}_matrices.csv')}
            present+=list(meta)
            groups={}
            for r in read(folder/f'{spec["phase"]}_raw.csv'):
                if r['method'] in design.SCHEDULES or r['method']!=r['chosen']:
                    continue
                groups.setdefault((r['matrix'],int(r['k']),int(r['N']),r['method']),[]).append(float(r['total_ms']))
            for (name,k,n,method),times in groups.items():
                cells.setdefault((name,k,n),(int(meta[name]['rows']),{}))[1][method]=float(np.median(times))
    # The same unit partition of the subset as the trained tables.
    units={m:i for i,g in enumerate(d7.units(sorted(set(present)))) for m in g}
    widths=sorted({k for _,k,_ in cells})
    # A reuse count the smoke did not measure takes the nearest measured one,
    # exactly as d5._total does for the model's default paths.
    counts=sorted({n for _,_,n in cells})
    for (name,k,n),value in list(cells.items()):
        for other in design.COUNTS:
            if (name,k,other) not in cells and min(counts,key=lambda c:abs(c-other))==n:
                cells[name,k,other]=value
    counts=list(design.COUNTS)
    ranking={}
    for (_,k,n),(rows,times) in cells.items():
        if n in design.PRIMARY_N:
            for m,t in times.items():
                if m in design.FIXED:
                    ranking.setdefault(m,[]).append(np.log(t))
    gms={m:float(np.exp(np.mean(v))) for m,v in ranking.items()}
    rules=[]
    for method,fields in design.FEATURES.items():
        bins={}
        for (name,k,n),(rows,times) in cells.items():
            if 'k' not in fields and k==1 or 'N' not in fields and n==16:
                continue
            bins.setdefault(score.key(method,rows,k,n),[]).append((units[name],times))
        domain={'scale':range(3),'k':widths,'N':counts}
        for idx in product(*(domain[f] for f in fields)):
            group=bins.get(idx,[])
            count=len({u for u,_ in group})
            fallback='scale' in fields and count<d6.MIN_UNITS
            if fallback:
                # The same fallback as round7_score.fit: a class with too few
                # independent units is served by every calibration matrix.
                group=[v for b,g in bins.items() if b[1:]==idx[1:] for v in g]
            if not group:
                continue
            pool=design.candidates(dict(zip(fields,idx)).get('k',4),method)
            logs={}
            for _,times in group:
                for m in pool:
                    if m in times:
                        logs.setdefault(m,[]).append(np.log(times[m]))
            path=min((m for m in pool if m in logs),key=lambda m:(np.mean(logs[m]),pool.index(m)))
            rules.append(dict(method=method,key=list(idx),path=path,units=count,fallback=fallback))
    return dict(selected=min(gms,key=gms.get),ranking=[dict(path=m,gm_ms=gms[m]) for m in sorted(gms,key=gms.get)],
                calibration_cells=len(cells),rules=rules,smoke=True)


def smoke_records(folder):
    """Calibration records of a smoke run without the locked inventory; every
    missing path of the formal pool is filled with a slow placeholder so that
    the tables can be built on a subset."""
    rec=d6.records(folder,strict=False,protocol=design)
    for k,cases in rec.items():
        for case in cases.values():
            for m in design.candidates(k):
                case['events'].setdefault(m,1.)
                case['times'].setdefault(m,{n:[(1e3,1.)]*case['trials'] for n in case['counts']})
            case['missing']={}
    return rec


def freeze(backend,folder,smoke=False,seconds=0.):
    """Freeze the fixed reference and the seven metadata tables on the formal
    calibration (round7_score.freeze, once, before any evaluation file), then
    train every schedule on this run's own records."""
    start=time.perf_counter()
    if not smoke:
        frozen=score.freeze(folder)
        records=cal.records(folder)
    else:
        frozen=smoke_metadata(folder)
        round2.dump(folder/'metadata7.json',frozen)
        records=smoke_records(folder)
    rules=score.Metadata(frozen)
    tables={method:rules for method in design.FEATURES}
    info={}
    if not smoke:
        control,cinfo=cal.fit(records)
        info['control']=dict(schedule='corrected V6 mechanism on the R7 pool, offline diagnostic only',
                             parameters=cinfo['search']['best'],nested=d6.summary(cinfo['nested']),
                             nested_rows=len(cinfo['nested']))
        info['control_rows']=cinfo['nested']
    groups=None if not smoke else d7.units(sorted(records[sorted(records)[0]]))
    trained,tinfo=d7.tables(records,groups=groups,replay=True,v6=True,strict=not smoke)
    info.update(tinfo)
    tables.update(trained)
    assert set(tables)==set(design.SCHEDULES),set(design.SCHEDULES)^set(tables)
    # The adaptive default of every calibration cell is the metadata rule.
    model=tables[d7.V]
    for name,rec in records[model.base.k[0]].items():
        row=rec['row'];s=d6.scale(int(row['rows']))
        for k in model.base.k:
            for n in range(len(design.COUNTS)):
                # A class with fewer than MIN_UNITS units uses the rule's own
                # fallback: the best path over every calibration matrix.
                trained=model.base.default.get((s,k,n),model.base.budget[k][n])
                assert rules.entry(row,k,design.COUNTS[n],'scale_budget_v7')==trained,(name,k,n)
    backend.v6_tables=tables
    return dict(frozen=frozen,fixed=frozen['selected'],tables=tables,records=records,info=info,seconds=seconds,
                freeze_seconds=time.perf_counter()-start,smoke=smoke,folder=folder)


def cost_records(records,model):
    """Measured decision cost of every row class and mode on the calibration:
    first call, median and P90 of the eleven-call routine."""
    rows=records[model.base.k[0]]
    out={}
    for s in set(model.base.scale.values()):
        names=[x for x in model.base.names if model.base.scale[x]==s]
        for m in d7.MODES:
            out[f'{s},{m}']=dict(units=len(names),**{
                key:float(np.exp(np.mean([np.log(float(rows[x]['row'][f'v7_dec_{m.lower()}{suffix}']))
                                           for x in names if float(rows[x]['row'][f'v7_dec_{m.lower()}{suffix}'])>0])))
                for key,suffix in (('first_ms','_first_ms'),('median_ms','_ms'),('p90_ms','_p90_ms'))})
    return out


def route_manifest(backend,folder,state,online):
    """Frozen routes: every schedule's table, costs, thresholds, training units,
    the nested replay, the kernel register use and the digests."""
    tables,info,frozen=state['tables'],state['info'],state['frozen']
    out=plain(dict(calibration_wall_seconds=state['seconds'],freeze_seconds=state['freeze_seconds'],
                   fit_seconds=info.get('fit_seconds'),nested_seconds=info.get('nested_seconds'),
                   metadata_sha256=sha256((folder/'metadata7.json').read_bytes()).hexdigest(),
                   metadata_selected=frozen['selected'],metadata_ranking=frozen['ranking'],
                   calibration_sha256=frozen.get('raw_sha256'),
                   **d7.manifest(tables,info),
                   gates={s:info[s]['gate'] for s in d7.VARIANTS},
                   costs=cost_records(state['records'],tables[d7.V]),
                   online_costs={f'{s},{m}':v for (s,m),v in online['costs'].items()},
                   cost_refit=online['refits'],
                   offline_control=info.get('control'),
                   kernels=round5.kernel_info(backend),upload=backend.metadata().get('r5'),
                   kernels_r6=backend.metadata().get('r6'),kernels_r7=backend.metadata().get('r7'),
                   fallback='widths without a table, including q=8 of the one-step check, use tile'))
    out['sha256']=d5.digest(out)
    return out


def online_check(backend,folder,tables,smoke=False):
    """Every calibration input decides online once per cell with the frozen
    table, inside a timer, and must equal the independent replay of its record.
    The online time is compared with the cost the gate assumed; a deviation of
    more than 25 percent for a row class and mode re-estimates every charged
    cost from these measurements and repeats the check once."""
    model=tables[d7.V]
    widths=sorted(SMOKE['widths']['base']+SMOKE['widths']['wide'] if smoke
                  else design.WIDTHS['base']+design.WIDTHS['wide'])
    counts=SMOKE['counts'] if smoke else design.COUNTS
    meta={}
    for phase in CAL:
        if names(phase,smoke):
            meta.update({r['matrix']:r for r in read(folder/f'{phase}_base_matrices.csv')})
    rows=[]
    def measure():
        rows=[]
        for phase in CAL:
            if not names(phase,smoke):
                continue
            for name,a in inputs(phase,smoke):
                row=meta[name]
                for k in widths:
                    for n in counts:
                        for method in (d7.V,'v7_always_probe'):
                            trace={}
                            tick=time.perf_counter()
                            choice=model.select(a,k,n,method,trace)
                            ms=(time.perf_counter()-tick)*1e3
                            replay=model.entry(row,k,n,d7.V)
                            rows.append(dict(matrix=name,k=k,N=n,method=method,mode=trace['mode'],online=choice,
                                             replay=replay,online_ms=ms,assumed_ms=trace['decision_ms'],
                                             default=trace.get('default',''),switched=int(trace.get('switched',False)),
                                             scale=d6.scale(a.shape[0]),paid=int(trace['mode'] not in ('D0','DB'))))
        return rows
    def deviation():
        out={}
        for key in sorted({(r['scale'],r['mode']) for r in rows if r['method']==d7.V}):
            sel=[r for r in rows if (r['scale'],r['mode'],r['method'])==(*key,d7.V)]
            assumed=float(np.median([r['assumed_ms'] for r in sel]))
            online=float(np.median([r['online_ms'] for r in sel]))
            out[f'{key[0]},{key[1]}']=dict(cells=len(sel),assumed_ms=assumed,online_ms=online,
                                           ratio=online/assumed if assumed>0 else None)
        return out
    rows=measure()
    wrong=[r for r in rows if r['online']!=r['replay']]
    if wrong:
        raise ValueError(f'online decision differs from its replay on {len(wrong)} calibration cells')
    dev=deviation()
    refits=[]
    if any(v['ratio'] is None or not .75<=v['ratio']<=1.25 for v in dev.values()):
        costs=dict(model.costs)
        for key,v in dev.items():
            s,mode=key.split(',')
            costs[int(s),mode]=v['online_ms']
        model.recost(costs)
        rows=measure()
        wrong=[r for r in rows if r['online']!=r['replay']]
        if wrong:
            raise ValueError(f'online decision differs from its replay on {len(wrong)} calibration cells after the refit')
        refits.append(dict(reason='online decision cost deviates more than 25 percent from the estimate',
                           before=dev,after=deviation()))
        dev=deviation()
    write(folder/'online_check.csv',rows,ONLINE)
    costs={key:float(np.median([r['online_ms'] for r in rows if r['method']==d7.V and (r['scale'],r['mode'])==key]))
           for key in {(r['scale'],r['mode']) for r in rows if r['method']==d7.V}}
    summary={}
    for mode in d7.MODES:
        sel=[r for r in rows if r['mode']==mode and r['method']==d7.V]
        if sel:
            summary[mode]=dict(cells=len(sel),online_ms=float(np.median([r['online_ms'] for r in sel])),
                               online_p90_ms=float(np.quantile([r['online_ms'] for r in sel],.9)),
                               assumed_ms=float(np.median([r['assumed_ms'] for r in sel])))
    forced=[r for r in rows if r['method']=='v7_always_probe']
    summary['always_probe']=dict(cells=len(forced),online_ms=float(np.median([r['online_ms'] for r in forced])),
                                 online_p90_ms=float(np.quantile([r['online_ms'] for r in forced],.9))) if forced else {}
    return dict(summary=summary,deviation=dev,refits=refits,costs=costs,rows=len(rows))


def evaluation(backend,folder,smoke=False,start=None,samples=None):
    """The evaluation rectangles, then the separate k=128 stress block of the
    public7 inputs with the per-method precheck and the peak sampler."""
    start=time.perf_counter() if start is None else start
    samples=[] if samples is None else samples
    prechecks=[]
    peaks={}
    sampler_errors=[]
    for phase,block in rectangles(smoke):
        if phase in CAL or not names(phase,smoke):
            continue
        tag=phase+'_'+block
        round5.gpu_state(backend,tag,'start',start,samples)
        sampler=PeakSampler(backend)
        if phase=='public7':
            sampler.start(tag)
        _rectangle(backend,folder,phase,block,smoke,
                   precheck=memory_precheck(backend,phase,block,prechecks,sampler))
        if phase=='public7':
            sampler.halt()
            peaks.update(sampler.peaks())
            if sampler.error:
                sampler_errors.append(dict(tag=tag,error=sampler.error))
        round5.gpu_state(backend,tag,'end',start,samples)
        round2.dump(folder/'gpu_state.json',samples)
    round2.dump(folder/'public7_precheck.json',prechecks)
    round2.dump(folder/'public7_memory_peak.json',dict(peaks=peaks,sampler_errors=sampler_errors,
                                                       method='device used = total - free, polled every 50 ms during the rectangle'))
    return samples


def replay(folder,tables,smoke=False,costs=None):
    """Every adaptive record of the evaluation, replayed from the frozen tables
    and the exported features: mode, default and final path, the signals read,
    the leaf and its units, the fallback and the predicted cost, next to the
    online cost measured on the calibration inputs of the same class and mode.
    A mismatch with the online choice is an error: the timed jobs logged
    nothing, so this is the only selection record."""
    costs=costs or {}
    rows=[]
    for phase,block in rectangles(smoke):
        # The stress block's routes are checked against the frozen table by
        # the verifier from its raw rows; it stays out of selection.csv.
        if phase in CAL or block=='stress':
            continue
        path=folder/f'{phase}_{block}_raw.csv'
        if not path.exists():
            continue
        meta={r['matrix']:r for r in read(folder/f'{phase}_{block}_matrices.csv')}
        seen=set()
        for r in read(path):
            method=r['method']
            if method not in design.SCHEDULES:
                continue
            key=(r['matrix'],int(r['k']),int(r['N']),method)
            if key in seen:
                continue
            seen.add(key)
            trace={}
            choice=tables[d7.SHARED[method]].entry(meta[r['matrix']],key[1],key[2],method,trace)
            if choice!=r['chosen']:
                raise ValueError(f'online choice {r["chosen"]} differs from replay {choice}: {key}')
            row=meta[r['matrix']]
            mode=trace.get('mode','D0')
            scale=d6.scale(int(row['rows']))
            rows.append(dict(matrix=key[0],k=key[1],N=key[2],method=method,chosen=choice,replay=choice,equal=1,
                             mode=mode,default=trace.get('default',choice),final=trace.get('final',choice),
                             paid=int(mode not in ('D0','DB')),switched=int(trace.get('switched',False)),
                             decision_ms=trace.get('decision_ms',np.nan),
                             online_cost_ms=costs.get((scale,mode),np.nan) if method==d7.V else np.nan,
                             predicted_default_ms=trace.get('predicted_default_ms',np.nan),
                             candidate=trace.get('candidate',''),leaf=trace.get('leaf',''),
                             leaf_units=trace.get('leaf_units',''),informed_level=trace.get('informed_level',''),
                             signals=json.dumps(plain(trace.get('signals',{})),sort_keys=True),
                             fallback=trace.get('fallback',''),
                             trace=json.dumps(plain(trace),sort_keys=True)))
    write(folder/'selection.csv',rows,SELECTION)
    return rows


# ---- jitter -----------------------------------------------------------------------

def jitter_flags(groups,smoke):
    """Cells of the primary scope whose trials spread beyond 15 percent (IQR
    over median) for adaptive_v7 or cuSPARSE, or whose repeated schedule
    differs from the formal one by more than 10 percent (protocol 5)."""
    flagged=set()
    for key,times in groups.items():
        matrix,k,n,method,phase,block=key
        if method not in (d7.V,'cusparse') or design.prev.scope(k,n)!='primary' or len(times)<4:
            continue
        q25,q75=np.percentile(times,[25,75])
        if (q75-q25)/np.median(times)>0.15:
            flagged.add(key)
    for key,times in groups.items():
        if key[3]=='v7_repeat':
            base=groups.get(key[:3]+(d7.V,)+key[4:])
            if base and abs(np.log(np.median(times)/np.median(base)))>np.log(1.1):
                flagged.add(key)
    return flagged


def evaluation_trials(folder,smoke):
    """Trial totals of every evaluation record keyed by cell and rectangle."""
    groups={}
    for phase,block in rectangles(smoke):
        # The stress block has its own jitter record and never triggers the
        # 27-round diagnostic of the main cells.
        if phase in CAL or block=='stress':
            continue
        path=folder/f'{phase}_{block}_raw.csv'
        if not path.exists():
            continue
        for r in read(path):
            groups.setdefault((r['matrix'],int(r['k']),int(r['N']),r['method'],phase,block),[]).append(float(r['total_ms']))
    return groups


def diagnostic27(backend,folder,smoke,flags,force=False):
    """The 27-round diagnostic of protocol 5 on the inputs of the flagged
    cells: the same widths, counts and methods, stored under diagnostic27_*
    and never merged into the main nine rounds. force runs it on one cell of
    the smoke archive so that the path is exercised."""
    if force and not flags:
        first=next((k for k in sorted(evaluation_trials(folder,smoke)) if k[3]==d7.V),None)
        flags={first} if first else set()
    plan={}
    for matrix,k,n,method,phase,block in sorted(flags):
        spec=plan.setdefault((phase,block),dict(names=set(),widths=set(),counts=set(),cells=[],flagged=set()))
        spec['names'].add(matrix);spec['widths'].add(k);spec['counts'].add(n);spec['flagged'].add(method)
        spec['cells'].append(f'{matrix} {k}/{n} {method}')
    done=[]
    for (phase,block),spec in sorted(plan.items()):
        widths,counts,rounds,events=settings(smoke,block,phase)
        # Every method of the rectangle: a schedule may only select a path
        # that the same block benchmarks.
        methods=list(design.phase_spec(phase,block)['methods'])
        adaptive=[m for m in methods if m in design.SCHEDULES]
        source=((name,a) for name,a in inputs(phase,smoke) if name in spec['names'])
        bounded.run(backend,folder,f'diagnostic27_{phase}_{block}',27,sorted(spec['widths']),sorted(spec['counts']),
                    False,methods,source,events,adaptive=adaptive,extra_features=d7.extra,strict_numerics=False)
        done.append(dict(block=f'diagnostic27_{phase}_{block}',cells=spec['cells'],rounds=27,
                         flagged=sorted(spec['flagged'])))
    round2.dump(folder/'diagnostic27.json',dict(
        forced=bool(force),blocks=done,
        note='27 rounds on the inputs of every flagged cell; diagnostic only, never merged into the nine main rounds'))
    return done


# ---- solver -----------------------------------------------------------------------

def solver_systems(smoke):
    if smoke:
        yield from round5.systems(True)
    else:
        yield from solver.systems()


def _solve_bytes(rows,rhs):
    """Dense FP64 and FP32 working set of one solve: F, R and X in FP64, the
    device copy of F, A64 on the device, the FP32 directions V and W, the
    fused pair [X;R] and [V;-W] when used, and two SVD work arrays."""
    return 8*rows*rhs*8+2*8*rows*rhs


def trials(name,rhs,stage,smoke):
    """The pre-registered shuffled order; one round of it in a smoke run."""
    order=len(solver.BACKENDS)*len(solver.PROFILES) if stage!='ablation' else len(solver.ABLATIONS)
    return list(islice(solver.trials(name,rhs,stage),order if smoke else solver.ROUNDS[stage]*order))


def solvers(backend,folder,tables,smoke=False,fixed='tail_cta',start=None,samples=None):
    """The complete projection solve (docs/round7/solver.md): formal rounds,
    diagnostic rounds, the four single-change ablations, the untimed mirror
    check of every device profile, an independent host residual of every
    returned solution, then the one-step and rank checks.

    status: ok, oom, nonconverged, invalid (the host residual disagrees with
    the reported one, a non-finite solution or a failed mirror), skipped (the
    precheck) or error (any other exception). Failed jobs keep their reason
    and never a fabricated time."""
    from itertools import product
    from . import projection
    start=time.perf_counter() if start is None else start
    samples=[] if samples is None else samples
    cp=backend.xp
    rhs_list=(4,) if smoke else RHS
    rounds=dict(formal=1,diagnostic=1,ablation=1) if smoke else dict(solver.ROUNDS)
    routes_sha=sha256((folder/'routes.json').read_bytes()).hexdigest()
    table_sha=d5.digest(plain(tables[d7.V].manifest()))
    meta=dict(backend=backend.name,device=backend.metadata(),rounds=rounds,rhs=list(rhs_list),
              backends=solver.BACKENDS,profiles=solver.PROFILES,ablations=solver.ABLATIONS,systems=[],
              matrices={},features={},tol=solver.TOL,refresh=12,maxiter=160,reuse_hint=solver.HINT,
              ilu_params=[1e-9,20],seed='103+rhs',order_seed='r7/4060/<matrix>/<rhs>/<stage>',initial='zero',
              AV='FP32',LS='FP64',device_rows=solver.DEVICE_ROWS,global_fixed=fixed,smoke=smoke,
              routes_sha256=routes_sha,table_sha256=table_sha,
              mirror='max |device-host| / max(max|F|,1e-300) < 1e-9 on every device true residual',
              check='host FP64 residual of every returned solution must agree with the reported one')
    round2.dump(folder/'solve_run.json',meta)
    outputs={'formal':[],'diagnostic':[],'ablation':[]}
    stems={'formal':'solve_raw','diagnostic':'solve_diagnostics','ablation':'solve_ablation'}
    mirrors,memory=[],[]
    faults=(ArithmeticError,FloatingPointError,np.linalg.LinAlgError,RuntimeError,ValueError)
    for name,A,pc in solver_systems(smoke):
        meta['systems'].append(name)
        meta['matrices'][name]=dict(shape=list(A.shape),nnz=A.nnz,sha256=digest(A),pc=pc)
        meta['features'][name]=dict(nnz=A.nnz,rows=A.shape[0],cols=A.shape[1],**analyze(A),**d7.extra(A))
        input_sha=meta['matrices'][name]['sha256']
        A64=A.astype(np.float64)
        for rhs in rhs_list:
            print('projection',name,rhs,flush=True)
            star,F=application.loadcase(A,rhs)
            norm=float(np.linalg.norm(star))
            denom=np.linalg.norm(F,axis=0)
            denom[denom==0]=1.
            backend.sync()
            free,_=cp.cuda.runtime.memGetInfo()
            pool=int(cp.get_default_memory_pool().free_bytes())
            need=_solve_bytes(A.shape[0],rhs)
            feasible=need<=free+pool
            memory.append(dict(matrix=name,rhs=rhs,rows=A.shape[0],need_estimate=need,device_free=free,
                               pool_free=pool,host_available=bounded._available(),feasible=bool(feasible)))
            blocked,reason={},{}
            if not feasible:
                blocked={key:'skipped' for key in product(solver.BACKENDS,solver.PROFILES+solver.ABLATIONS)}
                reason={key:'precheck_insufficient_device_memory' for key in blocked}

            def attempt(method,opts):
                """One solve, retried once after the pools are released."""
                try:
                    return projection.solve(A,F,backend,method,pc,**opts)
                except MemoryError:
                    bounded._trim(backend)
                    return projection.solve(A,F,backend,method,pc,**opts)

            # Untimed warm-up of every configuration and the mirror of the device profiles.
            if feasible:
                for label in solver.BACKENDS:
                    method=fixed if label=='global_fixed' else label
                    for profile in solver.PROFILES+solver.ABLATIONS:
                        if profile in solver.ABLATIONS and rhs==1:
                            continue
                        key=(label,profile)
                        opts=solver.options(profile,A.shape[0],pc,'ablation' if profile in solver.ABLATIONS else 'formal')
                        try:
                            x,rec=attempt(method,opts)
                        except MemoryError:
                            blocked[key],reason[key]='oom','allocation failed in the warm-up, twice'
                            continue
                        except faults as exc:
                            blocked[key],reason[key]='error',f'{type(exc).__name__}: {str(exc)[:120]}'
                            continue
                        if opts['residual']=='device':
                            try:
                                _,mirror=attempt(method,{**opts,'mirror':True})
                            except MemoryError:
                                blocked[key],reason[key]='oom','allocation failed in the mirror run, twice'
                                continue
                            except faults as exc:
                                blocked[key],reason[key]='error',f'mirror {type(exc).__name__}: {str(exc)[:120]}'
                                continue
                            diff=float(mirror['mirror_max_diff'])
                            good=bool(np.isfinite(diff) and diff<1e-9)
                            mirrors.append(dict(matrix=name,rhs=rhs,backend=label,profile=profile,
                                                steps=mirror['steps'],reference_steps=rec['steps'],
                                                device_checks=mirror['device_checks'],
                                                host_fallbacks=mirror['host_fallbacks'],mirror_max_diff=diff,
                                                ok=good,solution_rel=float(np.linalg.norm(x-star)/norm)))
                            if not good:
                                blocked[key],reason[key]='invalid','device true residual differs from the host mirror'
            mirror_of={(m['backend'],m['profile']):m['mirror_max_diff'] for m in mirrors
                       if m['matrix']==name and m['rhs']==rhs}
            mirror_ok={(m['backend'],m['profile']):m['ok'] for m in mirrors
                       if m['matrix']==name and m['rhs']==rhs}
            thresholds=json.dumps(dict(tol=solver.TOL,refresh=12,maxiter=160,rcond=1e-7))
            for stage in STAGES:
                for trial,label,profile in trials(name,rhs,stage,smoke):
                    key=(label,profile)
                    row=dict(matrix=name,rhs=rhs,stage=stage,trial=trial,backend=label,profile=profile,pc=pc,
                             input_sha256=input_sha,table_sha256=table_sha)
                    if key in blocked:
                        outputs[stage].append({**row,'status':blocked[key],'reason':reason[key]})
                        continue
                    method=fixed if label=='global_fixed' else label
                    opts=solver.options(profile,A.shape[0],pc,stage)
                    free_before=int(cp.cuda.runtime.memGetInfo()[0])
                    try:
                        x,rec=attempt(method,opts)
                    except MemoryError:
                        outputs[stage].append({**row,'status':'oom','reason':'allocation failed twice',
                                               'free_before':free_before})
                        continue
                    except faults as exc:
                        outputs[stage].append({**row,'status':'error','reason':f'{type(exc).__name__}: {str(exc)[:120]}',
                                               'free_before':free_before})
                        continue
                    free_after=int(cp.cuda.runtime.memGetInfo()[0])
                    # Independent host residual of the returned solution.
                    res=np.linalg.norm(F-A64@x,axis=0)/denom
                    check_rel=float(np.max(np.abs(res-np.array(rec['residuals']))))
                    solution_rel=float(np.linalg.norm(x-star)/norm)
                    check_ok=bool(np.isfinite(check_rel) and res.max()<=solver.TOL and check_rel<=1e-9
                                  and np.isfinite(solution_rel))
                    status='invalid' if not check_ok else 'ok' if rec['ok'] else 'nonconverged'
                    outputs[stage].append({**row,'status':status,'chosen':rec['chosen'],
                                           'reuse_hint':opts['reuse_hint'],'steps':rec['steps'],'calls':rec['calls'],
                                           'rank_min':rec['rank_min'],'rank_last':rec['rank_last'],
                                           'ls_mode':rec['ls_mode'],'ls_fallbacks':rec['ls_fallbacks'],
                                           'device_checks':rec.get('device_checks',0),
                                           'host_fallbacks':rec.get('host_fallbacks',0),
                                           'fallback_ms':rec.get('fallback_ms',0.),'prepare_ms':rec['prepare_ms'],
                                           'av_ms':rec['av_ms'],'verify_ms':rec['verify_ms'],'total_ms':rec['total_ms'],
                                           'residuals':json.dumps(rec['residuals']),'residual':rec['residual'],
                                           'solution_rel':solution_rel,'check_rel':check_rel,'check_ok':check_ok,
                                           'solution_copies':rec.get('solution_copies',''),
                                           'paths':json.dumps(dict(prepare=rec['chosen'],fixed=fixed)),
                                           'thresholds':thresholds,
                                           'mirror_max_diff':mirror_of.get(key,''),'mirror_ok':mirror_ok.get(key,''),
                                           'free_before':free_before,'free_after':free_after,'reason':'',
                                           'pc_ms':rec.get('pc_ms',''),'ls_ms':rec.get('ls_ms',''),
                                           'update_ms':rec.get('update_ms','')})
            for stage in STAGES:
                write(folder/f'{stems[stage]}.csv',outputs[stage],SOLVE)
            write(folder/'solve_mirror.csv',mirrors,MIRROR)
            write(folder/'solve_memory.csv',memory,MEMORY)
    failures=[r for stage in STAGES for r in outputs[stage] if r['status']!='ok']
    write(folder/'solve_failures.csv',failures,SOLVE)
    round2.dump(folder/'solve_run.json',plain(meta))
    round5_stress.run(backend,folder,method=d7.V)
    if not smoke:
        for mode in LS:
            check_projection.validate(backend,folder,method=d7.V,ls_mode=mode,output=f'projection_{mode}.csv')
    round5.gpu_state(backend,'solve','end',start,samples)
    round2.dump(folder/'gpu_state.json',samples)
    return meta


def run(backend,folder,smoke=False,report=True):
    """One complete measurement: calibration, frozen metadata and routes, the
    online calibration check, evaluation with the stress block, replay, the
    solve, then the report built from the files."""
    if backend.name!='cuda':
        raise ValueError('R7 requires an NVIDIA GPU')
    if getattr(backend,'r7_override',None) is not None:
        raise ValueError('a measurement cannot run with a sweep override')
    probe_v6.warmup()
    folder.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    samples=[]
    clocks=[clock_state(backend,'start')]
    seconds=calibration(backend,folder,smoke)
    clocks.append(clock_state(backend,'middle'))
    state=freeze(backend,folder,smoke,seconds)
    online=online_check(backend,folder,state['tables'],smoke)
    round2.dump(folder/'routes.json',route_manifest(backend,folder,state,online))
    round2.dump(folder/'online_check.json',dict(
        summary=online['summary'],deviation=online['deviation'],refits=online['refits'],
        note='Truly online decisions on calibration inputs with the frozen table, one timer per cell.'))
    write_rows(folder/'calibration_nested.csv',state['info']['nested'])
    write_rows(folder/'calibration_nested_parameters.csv',state['info']['nested_parameters'])
    write_rows(folder/'v6_control_nested.csv',state['info']['v6_nested'])
    if not smoke:
        write_rows(folder/'offline_control_nested.csv',state['info']['control_rows'])
    evaluation(backend,folder,smoke,start,samples)
    clocks.append(clock_state(backend,'after_operators'))
    replay(folder,state['tables'],smoke,online['costs'])
    flags=jitter_flags(evaluation_trials(folder,smoke),smoke)
    if flags or smoke:
        diagnostic27(backend,folder,smoke,flags,force=smoke)
    solvers(backend,folder,state['tables'],smoke,fixed=state['fixed'],start=start,samples=samples)
    clocks.append(clock_state(backend,'end'))
    verdict=clock_verdict(clocks)
    round2.dump(folder/'clock.json',dict(states=clocks,deviations=verdict,
                                         note='monotonic clock over wall, host and CUDA event clocks at four '
                                              'moments; a deviation beyond two percent flags absolute times'))
    if report:
        from .round7_report import summarize
        summarize(folder,smoke)
    return dict(seconds=time.perf_counter()-start,clock_deviations=verdict)


def summarize(folder,smoke=False,tables=None):
    from .round7_report import summarize as report
    return report(folder,smoke,tables)


if __name__=='__main__':
    import argparse
    from pathlib import Path
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--report',action='store_true')
    args=cli.parse_args()
    summarize(args.folder)
