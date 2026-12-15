"""CPU numerical check only. No GPU or speed claims and no timing columns.

Use the same 16 input problems as round one. Both least-squares implementations
share the FP32 CPU reg kernel. Independently recompute every FP64 residual.
Run from the repository with python3 scripts/check_qr_cpu.py.
"""
import csv
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    for key in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'
    sys.path.insert(0, str(ROOT))

import numpy as np
from spmm.application import problems, loadcase
from spmm.cpu_backend import CPU
from spmm.experiment import digest
from spmm.projection import solve

ROUND1 = ROOT / 'benchmarks/rtx4060/RTX4060_20261214T173400Z-418/solve_run.json'
OUTPUT = ROOT / 'docs/round1-audit/qr_numerical.csv'


def check():
    protocol = json.loads(ROUND1.read_text(encoding='utf8'))
    cpu = CPU()
    for name, a, pc in problems(True):
        expected = protocol['matrices'][name]
        if digest(a) != expected['sha256'] or pc != expected['pc']:
            raise ValueError(f'Input or preconditioner changed for {name}')
        a64 = a.astype(np.float64)
        for s in protocol['widths']:
            star, f = loadcase(a, s)
            denom = np.linalg.norm(f, axis=0)
            denom[denom == 0] = 1.
            row = dict(scope='cpu_numerical_only', matrix=name, rhs=s, pc=pc,
                       av='reg_fp32', ls='fp64', seed=103+s)
            solutions = {}
            for mode in ('svd', 'qr'):
                x, info = solve(a, f, cpu, 'reg', pc, tol=protocol['tol'],
                                maxiter=protocol['maxiter'], refresh=protocol['refresh'],
                                ilu_params=protocol['ilu_params'],
                                reuse_hint=protocol['reuse_hint'][pc], ls_mode=mode)
                solutions[mode] = x
                errors = np.linalg.norm(f-a64@x, axis=0) / denom
                np.testing.assert_allclose(errors, info['residuals'], atol=1e-14, rtol=1e-12)
                for key in ('steps', 'calls', 'rank_min', 'rank_last', 'ls_fallbacks'):
                    row[f'{mode}_{key}'] = info[key]
                row[f'{mode}_true_residual_max'] = float(np.max(errors))
                row[f'{mode}_solution_rel'] = float(np.linalg.norm(x-star) / np.linalg.norm(star))
                row[f'{mode}_ok'] = bool(info['ok'] and np.all(errors <= protocol['tol']))
            x, y = solutions['svd'], solutions['qr']
            row['qr_vs_svd_rel'] = float(np.linalg.norm(y-x) / np.linalg.norm(x))
            row['steps_match'] = row['svd_steps'] == row['qr_steps']
            row['ranks_match'] = all(row['svd_'+k] == row['qr_'+k] for k in ('rank_min', 'rank_last'))
            yield row


if __name__ == '__main__':
    rows = list(check())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    failures = [(r['matrix'], r['rhs']) for r in rows if not (
        r['svd_ok'] and r['qr_ok'] and r['steps_match'] and r['ranks_match']
        and r['qr_vs_svd_rel'] <= 1e-5)]
    if failures or len(rows) != 16:
        raise SystemExit(f'CPU numerical review required for {failures}, {len(rows)}/16 cases')
    print('CPU numerical check, 16/16 passed. No timings collected for comparison.')
    print('Max QR true residual', max(r['qr_true_residual_max'] for r in rows))
    print('Max QR/SVD relative solution difference', max(r['qr_vs_svd_rel'] for r in rows))
    print('Total QR fallbacks', sum(r['qr_ls_fallbacks'] for r in rows))
