"""R5: upload path, input structure and wide columns, then the projection solve.

Every rectangle (phase, width block) is one bounded.run. Calibration blocks are
measured first; V4 and V5 tables are rebuilt from this run's own records and
frozen in routes.json before any test or hold-out input is constructed.
"""
from itertools import chain, islice
import json
import subprocess
import time

import numpy as np
from scipy import sparse

from . import application, bounded, check_projection, datasets, dispatch_v3 as d3, dispatch_v4 as d4
from . import dispatch_v5 as d5, large_inputs, round2, round3, round4, round5_design as design
from . import round5_diagnostics, round5_inputs as r5, round5_stress
from .cpu_backend import analyze, canonical

ROUNDS,DIAG_ROUNDS,EVENTS=design.REPEATS,3,design.EVENTS
REUSE,RHS,HINT=design.REUSE,design.RHS,round2.HINT
SYSTEMS,BACKENDS,LS,SOLVERS=design.SYSTEMS,design.BACKENDS,design.LS,design.SOLVERS
BLOCKS=('base','wide')
CAL=tuple(design.CAL)
TEST=tuple(design.TEST)
SMOKE=dict(rounds=3,counts=(8,),events=(2,1,4),widths={'base':(4,32),'wide':(64,128)},
           keep={'train':2,'tune':2,'fit5':2,'test':3,'hold5':1})
BIG_SYSTEM='screened_upwind_448'
BIG_SHA=round4.BIG_SHA
# Earlier public archives used only to check that this run measured the same inputs.
THIRD,FOURTH=round4.THIRD,r5.HIST


def rectangles(smoke):
    return [(phase,block) for phase in (*CAL,*TEST) for block in BLOCKS]


def names(phase,smoke):
    """Expected input inventory of a phase, without generating any matrix."""
    full={'cal':d3.FAMILIES,'train':d3.EXTRA,'tune':d4.FIT,'fit5':tuple(s.name for s in r5.FIT),
          'hold5':tuple(s.name for s in r5.HOLD),'test':round4.TEST_NAMES}[phase]
    keep=SMOKE['keep'].get(phase)
    return full[:keep] if smoke and keep else full


def settings(smoke,block):
    if smoke:
        return SMOKE['widths'][block],SMOKE['counts'],SMOKE['rounds'],SMOKE['events']
    return design.WIDTHS[block],REUSE,ROUNDS,EVENTS


def inputs(phase,smoke):
    if phase=='cal':
        return datasets.calibration()
    if phase=='test':
        if smoke:
            return islice(round3.inputs(True),SMOKE['keep']['test'])
        return chain(round3.inputs(False),large_inputs.large_inputs())
    source={'train':d3.extra_calibration,'tune':d4.extra_inputs,'fit5':r5.calibration,'hold5':r5.holdout}[phase]
    return islice(source(),SMOKE['keep'][phase]) if smoke else source()


def systems(smoke):
    yield from application.problems(not smoke)
    if not smoke:
        yield BIG_SYSTEM,canonical(datasets.grid(448)+2*sparse.eye(448**2)),'jacobi'
        yield r5.SOLVE.name,r5.solver()[1],'jacobi'


def plans(folder):
    """V4 and V5 tables rebuilt from this run's calibration rectangles only."""
    # Re-executing or verifying R5 must reproduce its original frozen rules.
    # Use dispatch_v5.baseline_models for the matched comparisons in R6.
    return d5.tables(folder,archived=True)


def kernel_info(backend):
    """Register and local-memory use of every compiled kernel of this build.
    Hardware counters are unavailable here: Nsight Compute is not installed."""
    out={}
    for name in sorted(backend.kernel):
        try:
            a=backend.kernel[name].attributes
            out[name]=dict(num_regs=a.get('num_regs'),local_size_bytes=a.get('local_size_bytes'),
                           shared_size_bytes=a.get('shared_size_bytes'))
        except (AttributeError,TypeError,RuntimeError):
            out[name]=dict(num_regs=None,local_size_bytes=None,shared_size_bytes=None)
    return dict(kernels=out,counters='unavailable: Nsight Compute (ncu) is not installed in this WSL2 environment; '
                'register count and local memory come from cuFuncGetAttribute')


def route_manifest(backend,tables,info,seconds):
    out=dict(calibration_wall_seconds=seconds,**d5.manifest(tables,info),
             kernels=kernel_info(backend),upload=backend.metadata()['r5'],
             fallback='widths without a table, including q=8 of the one-step check, use tile')
    out['sha256']=d5.digest(out)
    return out


_STATE_MIB=64   # device-copy probe: 64 MiB float32, read and written once per call


def gpu_state(backend,tag,moment,start,samples):
    """Discrete machine-state samples between blocks, outside every timed
    region: reported clocks, temperature, power, throttle reasons and the
    bandwidth of one device-to-device copy. Development runs of this round saw
    the same kernel differ by 25-35 % between sessions with identical reported
    clocks, so these samples describe, and do not certify, the state."""
    sample=dict(rectangle=tag,moment=moment,wall_seconds=time.perf_counter()-start)
    query='clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw,power.limit,clocks_throttle_reasons.active'
    try:
        text=subprocess.run(['nvidia-smi',f'--query-gpu={query}','--format=csv,noheader,nounits'],
                            capture_output=True,text=True,timeout=30).stdout.strip()
        # WSL keeps the units and reports the power limit as [N/A]; read each
        # field on its own so one unavailable value drops nothing else.
        fields=[x.strip() for x in text.split(',')]
        if len(fields)!=6:
            raise ValueError(f'unexpected nvidia-smi output: {text[:80]}')
        for name,value in zip(('sm_mhz','memory_mhz','temperature_c','power_w','power_limit_w'),fields):
            first=value.split()[0] if value.split() else ''
            sample[name]=float(first) if first.replace('.','',1).isdigit() else None
        sample['throttle_reasons']=fields[5]
    except (OSError,ValueError,IndexError,subprocess.SubprocessError) as exc:
        sample['query_error']=str(exc)[:200]
    try:
        cp=backend.xp
        src=cp.ones(_STATE_MIB*1024*1024,dtype=cp.float32)
        dst=cp.empty_like(src)
        cp.copyto(dst,src)
        backend.sync()
        ms=float(np.median([backend.event_ms(lambda:cp.copyto(dst,src),1) for _ in range(5)]))
        sample['copy_gib_s']=2*src.nbytes/(ms*1e-3)/2**30
        del src,dst
    except Exception as exc:  # the probe is diagnostic only
        sample['probe_error']=str(exc)[:200]
    samples.append(sample)


def _rectangle(backend,folder,phase,block,smoke):
    spec=design.phase_spec(phase,block)
    widths,counts,rounds,events=settings(smoke,block)
    bounded.run(backend,folder,spec['phase'],rounds,widths,counts,phase in TEST and not smoke,
                spec['methods'],inputs(phase,smoke),events,adaptive=spec['adaptive'],
                extra_features=d5.features)


def run(backend,folder,smoke=False):
    if backend.name!='cuda':
        raise ValueError('R5 requires an NVIDIA GPU')
    folder.mkdir(parents=True,exist_ok=False)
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
        gpu_state(backend,tag,'start',start,samples)
        _rectangle(backend,folder,phase,block,smoke)
        gpu_state(backend,tag,'end',start,samples)
        round2.dump(folder/'gpu_state.json',samples)
    seconds=time.perf_counter()-start
    tables,info=plans(folder)
    backend.v5_tables=tables
    # The same-field V4 table, rebuilt from this run, keeps its original hook.
    backend.v4_tables={m:tables['adaptive_v4'] for m in ('adaptive_v4','width_v4')}
    # Frozen before any test or hold-out input exists in this process.
    round2.dump(folder/'routes.json',route_manifest(backend,tables,info,seconds))
    for phase,block in rectangles(smoke):
        if phase in CAL:
            continue
        tag=phase+'_'+block
        gpu_state(backend,tag,'start',start,samples)
        _rectangle(backend,folder,phase,block,smoke)
        gpu_state(backend,tag,'end',start,samples)
        round2.dump(folder/'gpu_state.json',samples)
    problems=list(systems(smoke))
    round2.measure_solvers(backend,folder,problems,(4,) if smoke else RHS,SOLVERS,
                           1 if smoke else ROUNDS,1 if smoke else DIAG_ROUNDS,profile_parts=True)
    spec=json.loads((folder/'solve_run.json').read_text())
    spec['features']={name:dict(nnz=A.nnz,rows=A.shape[0],**analyze(A),**d5.features(A))
                      for name,A,pc in problems}
    round2.dump(folder/'solve_run.json',spec)
    gpu_state(backend,'solve','end',start,samples)
    round5_stress.run(backend,folder)
    round5_diagnostics.run(backend,folder,smoke,backend.v5_tables)
    gpu_state(backend,'diagnostics','end',start,samples)
    round2.dump(folder/'gpu_state.json',samples)
    if not smoke:
        for mode in LS:
            check_projection.validate(backend,folder,method='adaptive_v5',ls_mode=mode,
                                      output='projection_'+mode+'.csv')
    from .round5_report import summarize
    summarize(folder,smoke)
