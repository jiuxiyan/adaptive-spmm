"""R5 deliverable A. Segmented upload diagnostics for the same kernel under the
direct and the packet upload. Independent of the formal benchmark: three rounds,
never merged into a main table.

CPU segments (allocation, host packing, enqueue, wait) partition the wall time
of one replayed preparation and never overlap each other. The transfer time is
a CUDA-event interval on the device timeline and overlaps host packing, so it
must not be added to the CPU segments.
"""
from itertools import product
import json
import random
from statistics import median

import numpy as np

from . import bounded, large_inputs
from .dispatch_v5 import scan
from .experiment import clock, digest, ms, write_rows
from .round5_inputs import calibration

PILOT=('fit5_local512','fit5_scatter1m','fit5_pair256','fit5_extreme768')
NAMES=large_inputs.NAMES+PILOT
KERNELS=('csr4','tile','compact')
UPLOADS=('direct','packed')
PATHS={('csr4','direct'):'csr4',('csr4','packed'):'packed_csr4',
       ('tile','direct'):'direct_tile',('tile','packed'):'tile',
       ('compact','direct'):'direct_compact',('compact','packed'):'compact'}
WIDTHS,COUNTS,ROUNDS=(16,128),(1,32),3
V5=('budget','local','blended','predicted_blend','samples','kind','bucket',
    'candidate','predicted_gain','log_time_width','overhead_ms','switched','gated')
COLUMNS=tuple(('matrix k N trial kernel upload method budget prepare_ms call_ms total_ms query_ms '
               'alloc_ms pack_ms enqueue_ms wait_ms replay_ms transfer_ms equal_prepare_ms equal_budget '
               'resident_ms scan_ms select select_ms budget_bytes reason').split())+tuple('v5_'+x for x in V5)
H2D=1


def _inputs(names):
    old=set(large_inputs.NAMES)
    yield from ((n,a) for n,a in large_inputs.large_inputs() if n in names)
    yield from calibration(names=[n for n in names if n not in old])


def _trim(backend):
    backend.sync()
    backend.xp.get_default_memory_pool().free_all_blocks()
    backend.xp.get_default_pinned_memory_pool().free_all_blocks()


def _timed(fn,*args):
    tick=clock()
    fn(*args)
    return ms(tick)


def _query(backend):
    """The production budget check of a direct plan: one runtime query."""
    cp=backend.xp
    tick=clock()
    free,_=cp.cuda.runtime.memGetInfo()
    available=int(free)+int(cp.get_default_memory_pool().free_bytes())
    return ms(tick),available


def _direct(backend,a):
    """Replay of the three staged uploads of a direct plan, one timer per step.

    This is what cp.asarray does for a pageable array: a pooled pinned block,
    a host copy, then an asynchronous transfer on the plan's stream.
    """
    cp=backend.xp
    out=dict(alloc_ms=0.,pack_ms=0.,enqueue_ms=0.)
    keep=[]
    first,last=cp.cuda.Event(),cp.cuda.Event()
    first.record()
    for x in (a.indptr,a.indices,a.data):
        tick=clock()
        mem=cp.cuda.alloc_pinned_memory(x.nbytes)
        host=np.frombuffer(mem,dtype=x.dtype,count=x.size).reshape(x.shape)
        out['alloc_ms']+=ms(tick)
        tick=clock()
        np.copyto(host,x)
        out['pack_ms']+=ms(tick)
        device=cp.empty(x.shape,dtype=x.dtype)
        tick=clock()
        cp.cuda.runtime.memcpyAsync(device.data.ptr,mem.ptr,x.nbytes,H2D,backend.stream.ptr)
        out['enqueue_ms']+=ms(tick)
        keep.append((device,mem,host))
    last.record()
    tick=clock()
    backend.sync()
    out['wait_ms']=ms(tick)
    out['transfer_ms']=float(cp.cuda.get_elapsed_time(first,last))
    return out,keep


def _packed(backend,a):
    """The production packet steps: one pinned block, three host copies, one transfer."""
    from .cuda_backend import _packet_offsets,_pack_into
    cp=backend.xp
    indices,values,words=_packet_offsets(a)
    out={}
    tick=clock()
    mem=cp.cuda.alloc_pinned_memory(4*words)
    out['alloc_ms']=ms(tick)
    host=np.frombuffer(mem,dtype=np.int32,count=words)
    tick=clock()
    _pack_into(host,a,indices,values)
    out['pack_ms']=ms(tick)
    first,last=cp.cuda.Event(),cp.cuda.Event()
    tick=clock()
    first.record()
    device=cp.asarray(host,order='C',blocking=False)
    last.record()
    out['enqueue_ms']=ms(tick)
    tick=clock()
    backend.sync()
    out['wait_ms']=ms(tick)
    out['transfer_ms']=float(cp.cuda.get_elapsed_time(first,last))
    return out,[(device,mem,host)]


def _blank(row):
    for key in COLUMNS:
        row.setdefault(key,'')
    return row


def _task(backend,a,k,count,method,upload,buffers,table):
    """One diagnostic job: the production plan, the other budget basis, a segmented
    replay, the resident call rate and the V5 decision on this input."""
    backend.budget_override=None
    out=dict(method=method,upload=upload,budget='query' if upload=='direct' else 'static')
    try:
        backend.sync()
        tick=clock()
        plan=backend.prepare(a,k,method)
        backend.sync()
        out['prepare_ms']=ms(tick)
        tick=clock()
        for j in range(count):
            y=plan(buffers[j%2])
        backend.sync()
        out['call_ms']=ms(tick)/count
        del plan,y
    except MemoryError as exc:
        return _blank(dict(out,reason='allocation_failed: '+str(exc)[:120]))
    out['total_ms']=out['prepare_ms']+count*out['call_ms']
    out['equal_budget']='static' if upload=='direct' else 'query'
    backend.budget_override=out['equal_budget']
    try:
        backend.sync()
        tick=clock()
        plan=backend.prepare(a,k,method)
        backend.sync()
        out['equal_prepare_ms']=ms(tick)
        del plan
    except MemoryError:
        out['equal_prepare_ms']=float('nan')
    backend.budget_override=None
    out['query_ms'],available=_query(backend)
    out['budget_bytes']=int(.85*available)-4*a.shape[0]*k
    segments,keep=(_direct if upload=='direct' else _packed)(backend,a)
    del keep
    out.update(segments)
    out['replay_ms']=sum(segments[x] for x in ('alloc_ms','pack_ms','enqueue_ms','wait_ms'))
    plan=backend.prepare(a,k,method)
    for _ in range(8):
        plan(buffers[0])
    out['resident_ms']=float(median(backend.event_ms(lambda:plan(buffers[0]),16) for _ in range(3)))
    del plan
    trace={}
    tick=clock()
    out['select']=table.select(a,k,count,'adaptive_v5',trace)
    out['select_ms']=ms(tick)
    for key in V5:
        out['v5_'+key]=trace.get(key,'')
    return _blank(out)


def run(backend,folder,smoke=False,tables=None):
    """Three diagnostic rounds for eleven inputs. Nothing here is a formal score."""
    if backend.name!='cuda':
        raise ValueError('R5 diagnostics require an NVIDIA GPU')
    if tables is None:
        raise ValueError('the frozen V5 table is required for the selection columns')
    table=tables['adaptive_v5']
    names=PILOT[2:3] if smoke else NAMES
    rounds,widths,counts=(1,(16,),(1,)) if smoke else (ROUNDS,WIDTHS,COUNTS)
    folder.mkdir(parents=True,exist_ok=True)
    meta=dict(backend=backend.name,device=backend.metadata(),matrices=list(names),rounds=rounds,
              widths=list(widths),counts=list(counts),kernels=list(KERNELS),uploads=list(UPLOADS),
              paths=[PATHS[k,u] for k in KERNELS for u in UPLOADS],precision='FP32',formal=False,
              boundary=('alloc_ms/pack_ms/enqueue_ms/wait_ms are CPU wall-clock segments of one replayed '
                        'prepare and do not overlap. transfer_ms is a CUDA-event interval that overlaps '
                        'host packing. resident_ms warms 8 calls and takes 3 windows of 16 calls.'),
              budget=('production: direct paths query memGetInfo, packet paths use a static ceiling. '
                      'equal_prepare_ms repeats the same plan on the other basis.'))
    (folder/'transfer_run.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    rows=[];matrices=[]
    rng=random.Random(4060)
    for name,a in _inputs(names):
        matrices.append(dict(matrix=name,rows=a.shape[0],cols=a.shape[1],nnz=a.nnz,sha256=digest(a)))
        print('transfer',name,*a.shape,a.nnz,flush=True)
        scan_ms=median(_timed(scan,a) for _ in range(3))
        for k in widths:
            x=np.random.default_rng(42+k).standard_normal((a.shape[1],k),dtype=np.float32)
            buffers=[]
            for _ in range(2):
                buffers.append(bounded._upload(backend,x))
                backend.sync()
            del x
            # Warm the pinned pool like the benchmark does before its timed jobs;
            # otherwise the first plan of each width would pay a cold page lock.
            for kernel,upload in product(KERNELS,UPLOADS):
                backend.prepare(a,k,PATHS[kernel,upload])
                backend.sync()
            for trial in range(rounds):
                jobs=list(product(counts,KERNELS,UPLOADS))
                rng.shuffle(jobs)
                for count,kernel,upload in jobs:
                    row=_task(backend,a,k,count,PATHS[kernel,upload],upload,buffers,table)
                    row.update(matrix=name,k=k,N=count,trial=trial,kernel=kernel,scan_ms=scan_ms)
                    rows.append(row)
            del buffers
            _trim(backend)
        del a
        write_rows(folder/'transfer_diagnostics.csv',rows)
        write_rows(folder/'transfer_matrices.csv',matrices)
    (folder/'transfer_skipped.json').write_text(json.dumps(
        [dict(matrix=r['matrix'],k=r['k'],N=r['N'],method=r['method'],reason=r['reason'])
         for r in rows if r['reason']],indent=2),encoding='utf8')
    extra={key for r in rows for key in r}-set(COLUMNS)
    if extra:
        raise ValueError('unexpected diagnostic fields '+str(sorted(extra)))
