"""Round 4 SpMM timings and full, column-blocked FP64 validation.

Dense input generation, FP64 references, pool cleanup, and CUDA events are
outside the timed jobs. A measured plan still uploads a fresh CSR. Every job
alternates the same two resident B buffers, allocates a new result on each
call, and synchronizes before planning, after planning and after all N calls.
"""
import csv
import json
import math
from pathlib import Path
import random

import numpy as np

from . import policy
from .cpu_backend import analyze
from .experiment import clock, digest, write_rows
from .stats import aggregate


_MIB = 1024**2
_BLOCK = 96 * _MIB       # per FP64 dense array in the CPU reference
_UPLOAD = 32 * _MIB      # per B staging chunk
_OUTPUTS = 2048 * _MIB   # GPU outputs retained together during validation
_RAW = 'matrix k N trial method chosen prepare_ms call_ms total_ms gflops rel component'
_EVENTS = 'matrix k method device_ms windows_ms'
_MEDIAN = 'matrix k N method chosen trials total_ms prepare_ms call_ms gflops rel component iqr_ms'


def _trim(backend):
    """Called only between widths or after an allocation failure."""
    backend.sync()
    if backend.name == 'cuda' and backend.xp is not np:
        backend.xp.get_default_memory_pool().free_all_blocks()
        backend.xp.get_default_pinned_memory_pool().free_all_blocks()


def _memory_call(func, *args):
    # Do not leak a partial output or a traceback retaining device arrays.
    # Restrict recoverable errors to allocator failures, never bad math or
    # kernel launch errors. Return None only for unavailable memory.
    try:
        return func(*args)
    except MemoryError:
        return None
    except RuntimeError as exc:
        if ((type(exc).__name__ == 'CUDARuntimeError' and getattr(exc, 'status', None) == 2)
                or str(exc).endswith('failed (cuSPARSE status 2)')):
            return None
        raise


def _columns(m, n, k):
    return min(k, max(1, _BLOCK // (8 * max(m, n))))


def budget(m, n, nnz, k):
    """Working-set estimates, bytes. Allocator fragmentation/workspace vary.

    Host is incremental after canonical A is loaded, on a CUDA backend.
    Device includes two inputs, two outputs (or a validation batch) and an
    extra pair for the SpMV pack/unpack. Estimates do not include the CUDA
    context, retained memory pools, or method-specific sparse workspaces.
    """
    b, c = 4*n*k, 4*m*k
    csr = 4*(m+1)+8*nnz
    slab = 8*max(m,n)*_columns(m,n,k)
    host = b + 2*(4*(m+1)+12*nnz) + 5*slab + 2*csr + _UPLOAD
    device = 2*b + max(2*c, (_OUTPUTS//c)*c) + b + c + csr
    return dict(host_bytes=host, gpu_bytes=device)


def host_need(m, n, nnz, k):
    """Host bytes of one validation of _measure after the change of 2026-12-29
    (development record, section 7 item 19): the generator holds B only while
    it is uploaded and released column blocks come back from the device one
    at a time; the FP64 reference keeps a64 and |a64| while the methods run,
    and the pinned staging pool holds one path's blocks at a time. budget()
    stays the archived model of the end-of-width snapshot."""
    b = 4*n*k
    csr = 8*nnz + 4*(m+1)
    a64 = 12*nnz + 4*(m+1)
    slab = 8*max(m,n)*_columns(m,n,k)
    pinned = 12*nnz + 4*m*_columns(m,n,k) + _UPLOAD
    return max(b + csr + _UPLOAD, 2*a64 + csr + 5*slab + pinned)


def _snapshot(backend, name, a, k):
    """End-of-width sample outside all timings, before releasing the pools."""
    reserved=free=total=0
    if backend.name=='cuda' and backend.xp is not np:
        backend.sync()
        free,total=map(int,backend.xp.cuda.runtime.memGetInfo())
        reserved=int(backend.xp.get_default_memory_pool().total_bytes())
    # Linux reports ru_maxrss in KiB. This process-wide peak excludes GPU RAM.
    import sys
    if sys.platform.startswith('linux') or sys.platform=='darwin':
        import resource
        peak=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform!='darwin':
            peak*=1024
    else:
        peak=0
    sizes=budget(*a.shape,a.nnz,k)
    return dict(matrix=name,k=k,model_host_extra=sizes['host_bytes'],
                model_device=sizes['gpu_bytes'],device_free_end=free,
                device_total=total,pool_reserved_end=reserved,process_rss_peak=peak)


def _available():
    # In WSL2, MemAvailable accounts for reclaimable file cache.
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                return int(line.split()[1])*1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _upload(backend, x):
    if x.nbytes <= _UPLOAD or backend.xp is np:
        return backend.array(x)
    # A whole-B cp.asarray would allocate a pinned staging buffer of up to
    # a GiB. Fence each small chunk so the staging pool can reuse its block.
    b = backend.xp.empty(x.shape, dtype=backend.xp.float32)
    step = max(1, _UPLOAD//(4*x.shape[1]))
    for start in range(0, len(x), step):
        b[start:start+step] = backend.array(x[start:start+step])
        backend.sync()
    return b


def _check_group(backend, a64, abs64, x, outputs, strict=True, device_x=None, bad=None):
    """Same two global error measures as experiment.check, without sampling.

    strict raises on the first failing path (R4-R6). Otherwise a failing path
    is left out of the result and, when `bad` is a dict, recorded there with
    its two measured errors so the caller lists it as skipped; the thresholds
    do not change (R7 large inputs). x is the dense input on the host, or only
    its shape (n, k) when device_x (the same values on the device) is given:
    every column block is then copied back once."""
    m, n = a64.shape
    k = x[1] if device_x is not None else x.shape[1]
    for y in outputs.values():
        if y.shape != (m,k) or y.dtype != np.float32:
            raise ArithmeticError('invalid output dimensions or dtype')
    squares = dict.fromkeys(outputs, 0.)
    maxima = dict.fromkeys(outputs, 0.)
    norm2 = 0.
    width = _columns(m,n,k)
    for lo in range(0,k,width):
        hi = min(k, lo+width)
        block = backend.host(backend.xp.ascontiguousarray(device_x[:,lo:hi])) if device_x is not None else x[:,lo:hi]
        # Own the FP64 slice before taking absolute values in place.
        z = np.array(block, dtype=np.float64, order='C', copy=True)
        del block
        reference = a64 @ z
        np.abs(z, out=z)
        scale = abs64 @ z
        del z
        scale += 1.e-6
        if not np.isfinite(reference).all() or not np.isfinite(scale).all():
            raise ArithmeticError('non-finite FP64 reference')
        norm2 += float(np.einsum('ij,ij->', reference, reference))
        for path,y in outputs.items():
            part = backend.host(y[:,lo:hi])
            diff = np.subtract(part, reference, dtype=np.float64)
            del part
            if not np.isfinite(diff).all():
                if strict:
                    raise ArithmeticError(f'non-finite result for {path}')
                maxima[path] = math.inf
                continue
            squares[path] += float(np.einsum('ij,ij->', diff, diff))
            np.abs(diff, out=diff)
            diff /= scale
            maxima[path] = max(maxima[path],float(diff.max()))
            del diff
        del reference, scale
    result = {}
    for path in outputs:
        rel = math.sqrt(squares[path])/max(math.sqrt(norm2),1.e-30)
        if not 0 <= rel <= 2.e-5 or not 0 <= maxima[path] <= 2.e-5:
            if strict:
                raise ArithmeticError((path,rel,maxima[path]))
            if bad is not None:
                bad[path] = rel, maxima[path]
        else:
            result[path] = rel, maxima[path]
    return result


def _output(backend, a, k, method, reuse, b):
    path,plan = policy.prepare(backend,a,k,method,reuse)
    if path != method:
        raise ValueError(f'fixed method {method} unexpectedly selected {path}')
    result = plan(b)
    backend.sync()
    if result is None:
        raise ArithmeticError('missing result')
    return result


def _validate(backend, a, fixed, k, reuse, failures, numerics, strict=True):
    """Two real inputs, generated and uploaded one at a time; the host copy
    of B is released once it is on the device and every column block of the
    reference is copied back once (3M-row inputs, R7). References are shared
    within groups and the staging pools are released after every group, so
    the pinned blocks of the paths never add to the FP64 reference."""
    gen = np.random.default_rng(42+k)
    m,n = a.shape
    buffers = []
    for _ in range(2):
        x = gen.standard_normal((n,k),dtype=np.float32)
        buffers.append(_upload(backend,x))
        backend.sync()
        del x
    a64 = a.astype(np.float64)
    abs64 = abs(a64)
    limit = _OUTPUTS if backend.name=='cuda' else 128*_MIB
    group_size = max(1,limit//(4*m*k))
    errors = {}
    for b in buffers:
        outputs = {}

        def flush():
            if outputs:
                bad = {}
                checked = _check_group(backend,a64,abs64,(n,k),outputs,strict,device_x=b,bad=bad)
                for path, pair in checked.items():
                    if path in failures:
                        continue
                    errors[path] = tuple(map(max,errors.get(path,(0.,0.)),pair))
                for path, pair in bad.items():
                    failures[path] = 'numerical_check_failed'
                    numerics[path] = pair
                    errors.pop(path,None)
                outputs.clear()
            if backend.name=='cuda' and backend.xp is not np:
                _trim(backend)

        for method in fixed:
            if method in failures:
                continue
            # Retry alone before recording OOM: keeping the other methods'
            # results alive is a validation optimization, not a requirement.
            y = _memory_call(_output,backend,a,k,method,reuse,b)
            if y is None:
                flush()
                _trim(backend)
                y = _memory_call(_output,backend,a,k,method,reuse,b)
            if y is None:
                failures[method] = 'allocation_failed_in_validation'
                errors.pop(method,None)
                continue
            outputs[method] = y
            del y
            if len(outputs) >= group_size:
                flush()
        flush()
    return buffers, errors


def _event(backend, a, k, method, reuse, b, protocol):
    warm,windows,reps = protocol
    choice, plan = policy.prepare(backend,a,k,method,reuse)
    if choice != method:
        raise ValueError('fixed method switched during event warmup')
    for _ in range(warm):
        plan(b)
    intervals = [backend.event_ms(lambda:plan(b),reps) for _ in range(windows)]
    return dict(device_ms=float(np.median(intervals)),windows_ms=json.dumps(intervals))


def _timed(backend,a,k,method,count,buffers):
    backend.sync()
    start = clock()
    choice,plan = policy.prepare(backend,a,k,method,count)
    backend.sync()
    middle = clock()
    # A new result on every call; the previous one is dropped first, so one
    # output block serves the N calls. Two cached outputs of the 3M-row inputs
    # at 128 columns pushed the pool past the device memory and WDDM paged it:
    # every call of the stress block then took 5 to 30 times longer (first
    # formal run, development record section 7 item 25).
    for j in range(count):
        plan(buffers[j%2])
    backend.sync()
    end = clock()
    del plan
    return choice,(middle-start)*1e-6,(end-middle)*1e-6/count,(end-start)*1e-6


def _measure(backend,name,a,k,methods,adaptive,counts,rounds,protocol,rng,precheck=None,strict=True):
    failures, events, rows, numerics = {}, [], [], {}
    fixed = [m for m in methods if m not in adaptive]
    available = _available()
    estimate = host_need(*a.shape,a.nnz,k)
    if precheck is not None:
        # Per-method feasibility decided before any allocation (R7 k=128), also
        # when the host model alone refuses the whole width: the precheck list
        # must still name every (input, width, method).
        for method in fixed:
            reason = precheck(name,a,k,method)
            if reason:
                failures[method] = reason
    if backend.name == 'cuda' and available is not None and estimate > available:
        missing = dict.fromkeys(methods,'insufficient_host_memory_for_fp64_check')
        missing.update(failures)
        return [],[],missing
    buffers, errors = _validate(backend,a,fixed,k,counts[-1],failures,numerics,strict)
    if backend.name == 'cuda':
        # Validation released the staging pools: one untimed construction per
        # fixed path puts its upload blocks back, so that no timed plan pays
        # for pinning memory (R7, 3M-row inputs).
        for method in fixed:
            if method in failures:
                continue
            trial = _memory_call(policy.prepare,backend,a,k,method,counts[-1])
            if trial is None:
                failures[method] = 'allocation_failed_in_plan'
                _trim(backend)
            else:
                backend.sync()
                del trial
    # All plans, including the selectable schedules, have at least one
    # untimed construction before interleaved trials. Selection itself is
    # recomputed and charged for every timed job.
    for method in methods:
        if method in adaptive:
            for count in counts:
                trial = _memory_call(policy.prepare,backend,a,k,method,count)
                if trial is None:
                    failures[method] = 'allocation_failed_in_plan'
                    _trim(backend)
                    break
                path,plan = trial
                if path not in fixed:
                    raise ValueError(f'{method} selected a non-benchmarked path {path}')
                backend.sync()
                del trial, plan
                if path not in errors:
                    failures[method] = 'selected_fixed_path_not_validated'
                    break
    if backend.name == 'cuda':
        for method in fixed:
            if method in failures:
                continue
            event = _memory_call(_event,backend,a,k,method,counts[-1],buffers[0],protocol)
            if event is None:
                failures[method] = 'allocation_failed_in_event'
                _trim(backend)
            else:
                events.append(dict(matrix=name,k=k,method=method,**event))

    # Every policy returns the exact operator prepared by a fixed candidate.
    # Validate both B's once per unique path; never time a selected path whose
    # numerical checks were omitted. Trial-wise allocation failures invalidate
    # that entire (matrix,k,method) grid including events and earlier trials.
    for trial in range(rounds):
        jobs = [(method,n) for n in counts for method in methods if method not in failures]
        rng.shuffle(jobs)
        for method,n in jobs:
            if method in failures:
                continue
            result = _memory_call(_timed,backend,a,k,method,n,buffers)
            if result is None:
                failures[method] = 'allocation_failed_in_timing'
                _trim(backend)
                continue
            choice,prep,call,total = result
            if choice not in fixed:
                raise ValueError(f'{method} selected a non-benchmarked path {choice}')
            if choice not in errors:
                failures[method] = 'selected_fixed_path_not_validated'
                continue
            rel,component = errors[choice]
            rows.append(dict(matrix=name,k=k,N=n,trial=trial,method=method,chosen=choice,
                             prepare_ms=prep,call_ms=call,total_ms=total,
                             gflops=2*a.nnz*k*1.e-6/call,rel=rel,component=component))
    return ([r for r in rows if r['method'] not in failures],
            [r for r in events if r['method'] not in failures], failures, numerics)


def _writer(stream,columns):
    writer = csv.DictWriter(stream, fieldnames=columns.split(), lineterminator='\n')
    writer.writeheader()
    return writer


def run(backend,folder,phase,rounds,widths,counts,public,methods,inputs,event_protocol,
        adaptive,extra_features=None,precheck=None,strict_numerics=True):
    """Accept one canonical CSR at a time, including a distinct large-input phase.

    precheck(name, a, k, method) may refuse a fixed method before any
    allocation and must return the reason (R7 stress block). With
    strict_numerics=False a
    path that fails the FP64 reference is recorded as skipped with its two
    measured errors instead of aborting the rectangle; the limits stay."""
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    warm,windows,reps = event_protocol
    if min(rounds,*counts,*widths,windows,reps)<1 or warm<0:
        raise ValueError('invalid benchmark sizes')
    rng = random.Random(127)
    meta = dict(backend=backend.name,device=backend.metadata(),methods=methods,rounds=rounds,
                dense_seed='42+k',order_seed=127,widths=widths,counts=counts,precision='FP32',
                timing='sync before + plan then N calls alternating two B buffers + sync',
                phase=phase,public=public,
                event_protocol=dict(warmup=warm,windows=windows,calls_per_window=reps))
    (folder/f'{phase}_run.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    matrices,skips,observed = [],[],set()
    memory=[]
    nrows = 0
    with (folder/f'{phase}_raw.csv').open('w',encoding='utf8',newline='') as raw, \
         (folder/f'{phase}_events.csv').open('w',encoding='utf8',newline='') as events:
        rw,ew = _writer(raw,_RAW),_writer(events,_EVENTS)
        for name,a in inputs:
            if name in observed:
                raise ValueError(f'duplicate matrix name {name}')
            observed.add(name)
            features = analyze(a)
            if extra_features is not None:
                features.update(extra_features(a))
            matrices.append(dict(matrix=name,rows=a.shape[0],cols=a.shape[1],
                                 nnz=a.nnz,sha256=digest(a),**features))
            print(phase,name,*a.shape,a.nnz,flush=True)
            for k in widths:
                result = _memory_call(_measure,backend,name,a,k,methods,adaptive,
                                      counts,rounds,event_protocol,rng,precheck,strict_numerics)
                memory.append(_snapshot(backend,name,a,k))
                _trim(backend)
                if result is None:
                    result = [],[],dict.fromkeys(methods,'joint_input_or_reference_memory_limit'),{}
                records,evs,missing,numerics = result
                nrows += len(records)
                rw.writerows(records)
                ew.writerows(evs)
                skips.extend(dict(matrix=name,k=k,method=m,reason=reason,
                                  **({'rel':numerics[m][0],'component':numerics[m][1]} if m in numerics else {}))
                             for m,reason in missing.items())
            raw.flush()
            events.flush()
            write_rows(folder/f'{phase}_matrices.csv',matrices)
            write_rows(folder/f'{phase}_memory.csv',memory)
            (folder/f'{phase}_skipped.json').write_text(json.dumps(skips,indent=2),encoding='utf8')
            del a
    if not matrices:
        raise ValueError('no inputs for phase')
    if nrows:
        aggregate(folder,phase)
    else:
        with (folder/f'{phase}_median.csv').open('w',encoding='utf8',newline='') as f:
            _writer(f,_MEDIAN)
