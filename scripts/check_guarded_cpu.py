"""Numerical comparison only. This code never reports CPU time as GPU data."""
import csv
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    for key in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'
    sys.path.insert(0, str(ROOT))

import numpy as np
from scipy import sparse
from spmm.application import problems, loadcase
from spmm.check_projection import validate
from spmm.cpu_backend import CPU, canonical
from spmm.datasets import grid
from spmm.experiment import digest, write_rows
from spmm.projection import solve

THIRD = ROOT / 'benchmarks/rtx4060/RTX4060_R3_20261215T101134Z-421'
OUTPUT = ROOT / 'docs/round3-audit/guarded_cpu.csv'
LARGE = 'screened_upwind_448'
LARGE_SHA = '7f1a38d86972956a2b1aa5c59986c4f588786db9eccd8d99b0d4789a9989edb7'


def systems():
    yield from problems(True)
    yield LARGE, canonical(grid(448) + 2*sparse.eye(448**2)), 'jacobi'


def compare(backend, spec, name, A, pc, rhs):
    star, F = loadcase(A, rhs)
    a64 = A.astype('d')
    denom = np.linalg.norm(F, axis=0)
    row = dict(scope='cpu_numerical_only', matrix=name, rows=A.shape[0], nnz=A.nnz,
               sha256=digest(A), rhs=rhs, pc=pc, seed=103+rhs, av='reg_fp32', ls='fp64')
    for mode in ('guarded', 'hybrid', 'svd'):
        x, info = solve(A, F, backend, 'reg', pc, ls_mode=mode, tol=spec['tol'],
                        maxiter=spec['maxiter'], refresh=spec['refresh'],
                        ilu_params=spec['ilu_params'], reuse_hint=spec['reuse_hint'][pc])
        errors = np.linalg.norm(F - a64@x, axis=0) / denom
        np.testing.assert_allclose(errors, info['residuals'], atol=1e-14, rtol=1e-12)
        for key in ('steps', 'calls', 'rank_min', 'rank_last', 'ls_fallbacks'):
            row[mode+'_'+key] = info[key]
        row[mode+'_true_residual_max'] = float(errors.max())
        row[mode+'_solution_rel'] = float(np.linalg.norm(x-star)/np.linalg.norm(star))
        row[mode+'_ok'] = bool(info['ok'] and errors.max() <= spec['tol'])
        if mode == 'guarded':
            guarded = x
        else:
            row['guarded_vs_'+mode+'_rel'] = float(np.linalg.norm(x-guarded)/np.linalg.norm(x))
        del x
    row['steps_match'] = len({row[m+'_'+k] for m in ('guarded','hybrid','svd')
                              for k in ('steps','calls')}) == 1
    row['ranks_match'] = all(row['guarded_'+k] == row['hybrid_'+k] == row['svd_'+k]
                             for k in ('rank_min','rank_last'))
    return row


def check(backend):
    spec = json.loads((THIRD/'solve_run.json').read_text(encoding='utf8'))
    for name, A, pc in systems():
        matrix = spec['matrices'].get(name, {}) if name != LARGE else dict(sha256=LARGE_SHA, pc='jacobi')
        if digest(A) != matrix.get('sha256') or pc != matrix.get('pc'):
            raise ValueError(f'Input or preconditioner changed for {name}')
        for rhs in spec['widths']:
            print('CPU numerical check', name, rhs, flush=True)
            yield compare(backend, spec, name, A, pc, rhs)


def main():
    backend = CPU()
    rows = list(check(backend))
    failed = [(r['matrix'], r['rhs']) for r in rows if not (
        r['guarded_ok'] and r['hybrid_ok'] and r['svd_ok'] and r['steps_match'] and r['ranks_match']
        and max(r['guarded_vs_svd_rel'], r['guarded_vs_hybrid_rel']) <= 1.e-5)]
    if failed or len(rows) != 20:
        raise SystemExit(f'CPU numerical review required for {failed}, {len(rows)}/20 cases')
    with TemporaryDirectory() as tmp:
        validate(backend, Path(tmp), method='reg', ls_mode='guarded')
        with (Path(tmp)/'projection_check.csv').open(encoding='utf8', newline='') as f:
            steps = list(csv.DictReader(f))
        if len(steps) != 15:
            raise SystemExit('Expected 15 projection cases')
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    write_rows(OUTPUT, rows)
    print('CPU-only projection checks 15/15 passed. No GPU measurements.')
    for key in ('orthogonality','relative_to_fp64','residual_ratio'):
        print('Max', key, max(float(r[key]) for r in steps))
    for cohort, subset in [('previous',rows[:16]),(LARGE,rows[16:])]:
        print(cohort, len(subset), 'solves, steps', sum(r['guarded_steps'] for r in subset),
              'fallbacks', sum(r['guarded_ls_fallbacks'] for r in subset))
        for key in ('guarded_true_residual_max','guarded_solution_rel','guarded_vs_svd_rel',
                    'guarded_vs_hybrid_rel'):
            print('Max', key, max(r[key] for r in subset))


if __name__ == '__main__':
    main()
