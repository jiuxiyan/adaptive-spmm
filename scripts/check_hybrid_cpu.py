"""Reproduce CPU-only numerical checks for the hybrid projection step.

Run from the repository with python3 scripts/check_hybrid_cpu.py. Use the
round 2 solver inputs and stopping rules. All paths use the same host FP32 AV.
GPU transfers and performance must be evaluated separately on the 4060.
"""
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
from spmm.application import problems, loadcase
from spmm.check_projection import validate
from spmm.cpu_backend import CPU
from spmm.experiment import digest, write_rows
from spmm.projection import solve

R2 = ROOT / 'benchmarks/rtx4060/RTX4060_R2_20261215T032522Z-418'
OUTPUT = ROOT / 'docs/round2-audit/hybrid_cpu.csv'


def check(cpu):
    spec = json.loads((R2 / 'solve_run.json').read_text(encoding='utf8'))
    for name, A, pc in problems(True):
        case = spec['matrices'][name]
        if digest(A) != case['sha256'] or pc != case['pc']:
            raise ValueError(f'Input or preconditioner changed for {name}')
        a64 = A.astype(np.float64)
        for rhs in spec['widths']:
            star, F = loadcase(A, rhs)
            denom = np.linalg.norm(F, axis=0)
            denom[denom == 0] = 1.
            row = dict(scope='cpu_numerical_only', matrix=name, rhs=rhs, pc=pc,
                       av='reg_fp32', ls='fp64', seed=103+rhs)
            solutions = {}
            for mode in ('svd', 'qr', 'hybrid'):
                x, info = solve(A, F, cpu, 'reg', pc, ls_mode=mode, tol=spec['tol'],
                                maxiter=spec['maxiter'], refresh=spec['refresh'],
                                ilu_params=spec['ilu_params'], reuse_hint=spec['reuse_hint'][pc])
                solutions[mode] = x
                errors = np.linalg.norm(F - a64 @ x, axis=0) / denom
                np.testing.assert_allclose(errors, info['residuals'], atol=1e-14, rtol=1e-12)
                for key in ('steps', 'calls', 'rank_min', 'rank_last', 'ls_fallbacks'):
                    row[f'{mode}_{key}'] = info[key]
                row[f'{mode}_true_residual_max'] = float(errors.max())
                row[f'{mode}_solution_rel'] = float(np.linalg.norm(x-star) / np.linalg.norm(star))
                row[f'{mode}_ok'] = bool(info['ok'] and errors.max() <= spec['tol'])
            for mode in ('svd', 'qr'):
                ref = solutions[mode]
                row[f'hybrid_vs_{mode}_rel'] = float(
                    np.linalg.norm(ref - solutions['hybrid']) / np.linalg.norm(ref))
            row['steps_match'] = (row['svd_steps'] == row['qr_steps'] == row['hybrid_steps']
                                  == row['svd_calls'] == row['qr_calls'] == row['hybrid_calls'])
            row['ranks_match'] = all(row['svd_'+k] == row['qr_'+k] == row['hybrid_'+k]
                                     for k in ('rank_min', 'rank_last'))
            yield row


if __name__ == '__main__':
    backend = CPU()
    records = list(check(backend))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    write_rows(OUTPUT, records)
    failed = [(r['matrix'], r['rhs']) for r in records if not (
        r['svd_ok'] and r['qr_ok'] and r['hybrid_ok'] and r['steps_match'] and r['ranks_match']
        and max(r['hybrid_vs_qr_rel'], r['hybrid_vs_svd_rel']) <= 1e-5)]
    if failed or len(records) != 16:
        raise SystemExit(f'CPU numerical review required for {failed}, {len(records)}/16 cases')
    print('CPU numerical solves 16/16 passed. No GPU timing data.')
    print('Max hybrid true residual', max(r['hybrid_true_residual_max'] for r in records))
    print('Max hybrid/SVD solution difference', max(r['hybrid_vs_svd_rel'] for r in records))
    print('Max hybrid/QR solution difference', max(r['hybrid_vs_qr_rel'] for r in records))
    print('Total hybrid fallbacks', sum(r['hybrid_ls_fallbacks'] for r in records))
    with TemporaryDirectory() as folder:
        validate(backend, Path(folder), method='reg', ls_mode='hybrid')
        with (Path(folder) / 'projection_check.csv').open(encoding='utf8', newline='') as f:
            steps = list(csv.DictReader(f))
        if len(steps) != 15:
            raise SystemExit(f'Expected 15 projection cases, got {len(steps)}')
    print('CPU one-step projection checks 15/15 passed.')
    for field in ('orthogonality', 'relative_to_fp64', 'residual_ratio'):
        print('Max', field, max(float(r[field]) for r in steps))
