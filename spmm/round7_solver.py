"""R7 paired solver contract. No measurements, GPU access or downloads by default."""
import argparse
import csv
import json
import math
import random
from itertools import product
from pathlib import Path
from statistics import median

from .round6_design import SYSTEMS as REGRESSION, RHS, REPEATS

ROOT = Path(__file__).resolve().parents[1]
R6 = ROOT / 'benchmarks/rtx4060/RTX4060_R6_20261217T230425Z-2251'
NEW = ('shift7_web-Stanford', 'shift7_roadNet-PA')
LOCK = {
    NEW[0]: (281903, 2594400, 'c671ffe2e00cd17ea0838552b835c13c91a34655e5db6ca58a2a371d049b2b91'),
    NEW[1]: (1088092, 4171888, '104d93b81f1a39879ee0c046c92f0a693ab1825c51de7cf1c1281c892f7bafba'),
}
SYSTEMS = REGRESSION + NEW
BACKENDS = ('cusparse', 'tail_cta', 'global_fixed', 'scale_v7', 'adaptive_v6', 'adaptive_v7')
PROFILES = ('host', 'optimized')
ABLATIONS = ('device_only', 'gram_only', 'inplace_only', 'fused_only')
ROUNDS = {'formal': REPEATS, 'diagnostic': 3, 'ablation': REPEATS}
TOL = 1.e-5
DEVICE_ROWS = 196608
HINT = {'jacobi': 16, 'ilu': 1}


def shifted(graph):
    """A = I - (1/2) diag(max(1, degree))^-1 B. B has no self-loops."""
    import numpy as np
    from scipy import sparse
    from .cpu_backend import canonical
    if graph.shape[0] != graph.shape[1]:
        raise ValueError('expected square adjacency')
    b = graph.astype(np.float64, copy=True)
    b.setdiag(0)
    b.eliminate_zeros()
    d = np.asarray(abs(b).sum(axis=1)).ravel()
    return canonical(sparse.eye(len(d)) - sparse.diags(.5 / np.maximum(1., d)) @ b)


def systems():
    """Verify sources and R6 regressions. Keep only one new system in memory."""
    from . import round5, round6_public, large_inputs
    from .experiment import digest
    expected = json.loads((R6 / 'solve_run.json').read_text())['matrices']
    seen = []
    for name, a, pc in round5.systems(False):
        if expected.get(name) != dict(shape=list(a.shape), nnz=a.nnz, sha256=digest(a), pc=pc):
            raise ValueError('R6 system changed: ' + name)
        seen.append(name)
        yield name, a, pc
    if tuple(seen) != REGRESSION:
        raise ValueError('R6 system inventory changed')
    name, web = next(round6_public.inputs())
    if name != 'web-Stanford':
        raise ValueError('web-Stanford missing from R6 lock')
    for name in NEW:
        a = shifted(web if name == NEW[0] else large_inputs.load('roadNet-PA'))
        if (a.shape[0], a.nnz, digest(a)) != LOCK[name]:
            raise ValueError('derived canonical CSR mismatch: ' + name)
        yield name, a, 'jacobi'
        del a


def options(profile, rows, pc, stage):
    """Exact keyword arguments for projection.solve. No unmeasured planning."""
    if stage not in ROUNDS or profile not in (ABLATIONS if stage == 'ablation' else PROFILES):
        raise ValueError('unexpected solver profile or stage')
    device = profile == 'device_only' or (profile == 'optimized' and rows >= DEVICE_ROWS)
    update = ('inplace' if profile in ('optimized', 'inplace_only') else
              'fused' if profile == 'fused_only' else 'separate')
    return dict(ls_mode='guarded', tol=TOL, refresh=12, maxiter=160, reuse_hint=HINT[pc],
                ilu_params=(1.e-9, 20.), residual='device' if device else 'host',
                update=update, reuse_gram=profile in ('optimized', 'gram_only'),
                profile_ls=stage == 'diagnostic', profile_parts=stage == 'diagnostic', report_copies=True)


def trials(matrix, rhs, stage):
    """Return (trial, backend label, profile), crossed and shuffled within trial."""
    if matrix not in SYSTEMS or rhs not in RHS or stage not in ROUNDS:
        raise ValueError('unknown solver cell')
    if stage == 'ablation' and rhs == 1:
        return
    order = (list(product(BACKENDS, PROFILES)) if stage != 'ablation' else
             [('adaptive_v7', p) for p in ABLATIONS])
    rng = random.Random(f'r7/4060/{matrix}/{rhs}/{stage}')
    for trial in range(ROUNDS[stage]):
        rng.shuffle(order)
        for backend, profile in order:
            yield trial, backend, profile


def plan():
    """Validate derived input provenance from committed metadata without networking."""
    from . import large_inputs, round6_public
    with round6_public.MANIFEST.open(encoding='utf8', newline='') as f:
        web = next(csv.DictReader(f))
    if web['matrix'] != 'web-Stanford' or web['url'] != round6_public.SOURCES['web-Stanford'][0]:
        raise ValueError('unexpected R6 source')
    source = {NEW[0]: dict(rows=int(web['rows']), url=web['url'], source_sha256=web['source_sha256'],
                           csr_sha256=web['sha256']),
              NEW[1]: dict(rows=large_inputs.SPECS['roadNet-PA'][0],
                           url=large_inputs.SOURCES['roadNet-PA'][0],
                           source_sha256=large_inputs.SOURCES['roadNet-PA'][1],
                           csr_sha256=large_inputs.DIGESTS['roadNet-PA'])}
    for name, spec in source.items():
        spec['derived_sha256'] = LOCK[name][2]
        spec['derived_nnz'] = LOCK[name][1]
        with (R6 / ('public6_base_matrices.csv' if name == NEW[0] else 'test_base_matrices.csv')).open(
                encoding='utf8', newline='') as f:
            rows = [r for r in csv.DictReader(f) if r['matrix'] == name[len('shift7_'):]]
        if len(rows) != 1 or rows[0]['sha256'] != spec['csr_sha256'] or int(rows[0]['rows']) != spec['rows']:
            raise ValueError('unexpected R6 CSR lock: ' + name)
    counts = {stage: sum(1 for m, k in product(SYSTEMS, RHS) for _ in trials(m, k, stage))
              for stage in ROUNDS}
    return dict(status='planned_only', systems=SYSTEMS, derived_from=source, rhs=RHS,
                backends=BACKENDS, profiles=PROFILES, ablations=ABLATIONS,
                rounds=ROUNDS, counts=counts, primary_cells=len(SYSTEMS) * (len(RHS) - 1))


def compare(rows, left, right, *, systems=SYSTEMS, rhs=(4, 16, 32), metric='total_ms'):
    """Score one formal pair. A failure flags incomplete coverage and stays visible.

    Rows require (matrix,rhs,trial,backend,profile,stage,status). Failed jobs use
    status=oom/nonconverged/... and no fabricated timings. Validate all other
    campaigns, solver provenance and traces separately before publication.
    """
    from .round6_score import paired
    if left == right or any(x not in product(BACKENDS, PROFILES) for x in (left, right)):
        raise ValueError('expected two distinct (backend, profile) pairs')
    if metric not in ('total_ms', 'av_ms', 'prepare_av_ms'):
        raise ValueError('unsupported solver metric')
    cells = list(product(systems, rhs))
    if not cells or len(set(cells)) != len(cells):
        raise ValueError('empty or duplicate solver cells')
    seen = {}
    for r in rows:
        method = (r['backend'], r['profile'])
        cell = (r['matrix'], int(r['rhs']))
        if method not in (left, right) or cell not in cells:
            continue
        trial = int(r['trial'])
        key = cell, method, trial
        if r['stage'] != 'formal' or trial not in range(REPEATS) or key in seen:
            raise ValueError('mixed stages, duplicate or out-of-range trial')
        if r['status'] != 'ok':
            if r['status'] not in ('oom', 'nonconverged', 'invalid', 'skipped', 'error'):
                raise ValueError('unrecognized solver status')
            seen[key] = None
            continue
        errors = r['residuals']
        if isinstance(errors, str):
            errors = json.loads(errors)
        if len(errors) != cell[1] or not all(0 <= float(e) <= TOL for e in errors):
            raise ValueError('invalid true residual')
        total, av, prep = (float(r[k]) for k in ('total_ms', 'av_ms', 'prepare_ms'))
        if not (0 < prep < total < math.inf and 0 < av <= total - prep + 1e-6):
            raise ValueError('invalid solver timing')
        seen[key] = {'total_ms': total, 'av_ms': av, 'prepare_av_ms': prep + av}[metric]
    a, b, labels, failures = [], [], [], []
    for cell in cells:
        times = [[seen.get((cell, m, i)) for i in range(REPEATS)] for m in (left, right)]
        if any(None in t for t in times):
            failures.append(cell)
            continue
        a.append(median(times[0]))
        b.append(median(times[1]))
        labels.append(cell[0])
    return dict(expected=len(cells), failures=failures, complete=not failures,
                observed=paired(a, b, labels) if labels else None)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check-inputs', action='store_true', help='load canonical systems and print hashes')
    args = cli.parse_args()
    info = plan()
    if args.check_inputs:
        from .experiment import digest
        info['input_check'] = {n: dict(rows=a.shape[0], nnz=a.nnz, pc=p, sha256=digest(a))
                               for n, a, p in systems()}
    print(json.dumps(info, indent=2))
