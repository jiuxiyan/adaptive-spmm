"""Fixed-address CUDA Graph diagnostic. Never used to fit the dispatcher.

Time one stream's replay of a chain of SpMM calls with CUDA events. Shared
A/B/C are already resident. No per-call Python submit or allocation is timed.
Graph replay and its scheduling, cache and library effects remain. This is
neither a cold plan time nor a standalone kernel duration. See
https://docs.cupy.dev/en/stable/reference/generated/cupy.cuda.Stream.html
https://docs.nvidia.com/cuda/cusparse/index.html#cusparsespmm
"""
import csv
from itertools import product
import json
import math
from pathlib import Path
import random

import numpy as np

from .cuda_backend import CUDA, _LibraryPlan
from .experiment import check, digest
from .stats import read

METHODS = ('cusparse', 'cusparse2', 'csr', 'csr4', 'tile', 'stripe', 'warp_row')
FIELDS = ('matrix', 'k', 'method', 'trial', 'device_ms', 'rel', 'component',
          'calls_per_graph', 'replays', 'window_ms')
FILES = ('resident.csv', 'resident_skipped.json')
# Trials, SpMM calls per captured graph, graph launches per timed window.
# A single cuSPARSE call may translate into multiple nodes in a CUDA graph.
FULL = (7, 16, 4)
SMOKE = (2, 2, 2)


def _bind(gpu, method, data, b, c):
    """Bind descriptors or kernel args once. Closures retain device resources."""
    m, k = c.shape
    n = b.shape[0]
    if method in ('cusparse', 'cusparse2'):
        lib = gpu.lib
        free, _ = gpu.xp.cuda.runtime.memGetInfo()
        available = free + gpu.xp.get_default_memory_pool().free_bytes()
        plan = _LibraryPlan(gpu.xp, lib, data, m, n, k, method, int(.85 * available))
        lib.DnMatSetValues(plan.x, b.data.ptr)
        lib.DnMatSetValues(plan.y, c.data.ptr)
        return lambda: lib.SpMM(*plan.args, plan.workspace.data.ptr)
    if method in ('tile', 'stripe'):
        launch = gpu._v3_launch(method, data, m, k)
        return lambda: launch(b, c)
    tasks = {'csr': m*k, 'csr4': m*((k+3)//4), 'warp_row': m*((k+31)//32)*32}
    grid = ((tasks[method] + 255)//256,)
    args = (*data, b, c, np.int32(m), np.int32(k))
    return lambda: gpu.kernel[method](grid, (256,), args)


def _capture(stream, launch, calls):
    stream.begin_capture()
    try:
        for _ in range(calls):
            launch()
    finally:
        # A failed library call can invalidate the capture. Always end it
        # before doing anything else on the stream, even on that failure path.
        graph = stream.end_capture()
    return graph


def _case(gpu, name, a, data, k, protocol, rng, skipped):
    trials, calls, replays = protocol
    cp, stream = gpu.xp, gpu.stream
    x = np.random.default_rng(42+k).standard_normal((a.shape[1], k), dtype=np.float32)
    fp64 = a.astype(np.float64)
    ref, scale = fp64 @ x, abs(fp64) @ abs(x)
    b = gpu.array(x)
    c = cp.empty((a.shape[0], k), dtype=cp.float32)
    plans = {}
    for method in METHODS:
        meta = dict(matrix=name, k=k, method=method)
        if not hasattr(stream, 'begin_capture') or not hasattr(stream, 'end_capture'):
            skipped.append(dict(meta, reason='capture_api_unavailable'))
            continue
        try:
            submit = _bind(gpu, method, data, b, c)
        except MemoryError:
            skipped.append(dict(meta, reason='workspace_limit'))
            continue
        # First launch resolves lazy symbols / JIT outside stream capture.
        c.fill(-12345.)
        submit()
        check(gpu.host(c), ref, scale)
        gpu.sync()
        try:
            graph = _capture(stream, submit, calls)
        except RuntimeError as exc:
            # Only capture limitations are optional. Numerical, kernel-launch
            # and replay failures outside the capture region remain fatal.
            print('graph capture failed', name, k, method, repr(exc), flush=True)
            skipped.append(dict(meta, reason='capture_failed'))
            continue
        # An empty or disconnected graph must never pass on stale output.
        c.fill(12345.)
        for _ in range(2):
            graph.launch(stream=stream)
        rel, component = check(gpu.host(c), ref, scale)
        # Keep submit alive for descriptor, scalar and workspace lifetimes.
        plans[method] = graph, submit, dict(meta, rel=rel, component=component)
    start, end = cp.cuda.Event(), cp.cuda.Event()
    for trial in range(trials):
        order = list(plans)
        rng.shuffle(order)
        for method in order:
            graph, _, meta = plans[method]
            start.record(stream)
            for _ in range(replays):
                graph.launch(stream=stream)
            end.record(stream)
            end.synchronize()
            window = cp.cuda.get_elapsed_time(start, end)
            yield dict(meta, trial=trial, calls_per_graph=calls, replays=replays,
                       window_ms=window, device_ms=window/(calls * replays))


def measure(folder, inputs, widths, smoke=False):
    """Run once after ordinary timings. The caller supplies canonical CSR inputs."""
    import cupy as cp
    folder = Path(folder)
    rng = random.Random(40603)
    protocol = SMOKE if smoke else FULL
    skipped = []
    # Reconstructed generators must produce the exact inputs of this run.
    spec = folder/'test_matrices.csv'
    fingerprints = {r['matrix']: r['sha256'] for r in read(spec)} if spec.exists() else None
    # The cuSPARSE handle is bound to this non-blocking stream at construction.
    with cp.cuda.Stream(non_blocking=True), (folder/FILES[0]).open(
            'w', newline='', encoding='utf8') as file:
        gpu = CUDA()
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator='\n')
        writer.writeheader()
        for name, a in inputs:
            if fingerprints is not None and fingerprints.get(name) != digest(a):
                raise ValueError('CUDA graph matrix differs from operator measurement')
            print('resident', name, flush=True)
            data = tuple(cp.asarray(x, order='C') for x in (a.indptr, a.indices, a.data))
            for k in widths:
                writer.writerows(_case(gpu, name, a, data, k, protocol, rng, skipped))
            file.flush()
    (folder/FILES[1]).write_text(json.dumps(skipped, indent=2)+'\n', encoding='utf8')


def validate(folder, names, widths, smoke=False):
    """Require a full set of trials or one explicit skip for every expected case."""
    folder = Path(folder)
    trials, calls, replays = SMOKE if smoke else FULL
    expected = set(product(names, widths, METHODS))
    skipped = json.loads((folder/FILES[1]).read_text(encoding='utf8'))
    for row in skipped:
        key = (row['matrix'], row['k'], row['method'])
        if key not in expected or row['reason'] not in (
                'capture_failed', 'capture_api_unavailable', 'workspace_limit'):
            raise ValueError('unexpected or repeated CUDA graph skip')
        expected.remove(key)
    pending = {(m, k, method, t) for m, k, method in expected for t in range(trials)}
    with (folder/FILES[0]).open(encoding='utf8', newline='') as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError('unexpected CUDA graph header')
        rows = list(reader)
    for r in rows:
        key = (r['matrix'], int(r['k']), r['method'], int(r['trial']))
        if key not in pending:
            raise ValueError('unexpected or repeated CUDA graph measurement')
        pending.remove(key)
        ms, window = float(r['device_ms']), float(r['window_ms'])
        if not (int(r['calls_per_graph']) == calls and int(r['replays']) == replays
                and math.isfinite(ms) and 0 < ms and math.isclose(ms*calls*replays, window)
                and 0 <= float(r['rel']) <= 2e-5 and 0 <= float(r['component']) <= 2e-5):
            raise ValueError('incorrect CUDA graph timing or error')
    if pending:
        raise ValueError('incomplete CUDA graph measurements')
    return dict(resident_timings=len(rows), resident_skips=len(skipped))
