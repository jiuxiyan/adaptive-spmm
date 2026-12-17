"""Development sweep that locked the tail_cta parameters (R6, calibration inputs only).

For every calibration input and formal width, the call time of the six
(limit, warps) variants is compared with the fastest old direct path. The rule
was fixed before the run: the variant with the lowest geometric mean of
tail / old-best over all 240 units is locked; a unit slower than 3x counts as
3x. Call-only CUDA events after eight warm calls, three windows of sixteen
calls, the minimum of two shuffled rounds. Not a formal result.

Usage: python3 scripts/round6_tail_sweep.py OUT.csv
"""
import csv
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import random
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spmm import datasets, dispatch_v3 as d3, dispatch_v4 as d4  # noqa: E402
from spmm import round5_inputs as r5, round6_inputs as r6  # noqa: E402
from spmm.cuda_backend import CUDA, R6_TAIL  # noqa: E402

VARIANTS = [(limit, warps) for limit in (128, 256, 512) for warps in (4, 8)]
OLD = ('compact', 'balance', 'stripe', 'csr4', 'direct_vec', 'direct_wide')
WIDTHS = (1, 4, 16, 32, 64, 128)


def matrices():
    """The 40 calibration inputs, in phase order, each once."""
    seen = set()
    for source in (datasets.calibration, d3.extra_calibration, d4.extra_inputs, r5.calibration, r6.calibration):
        for name, a in source():
            if name not in seen:
                seen.add(name)
                yield name, a


def main(out):
    gpu = CUDA()
    rng = np.random.default_rng(11)
    rows = []
    names = [name for name, _ in matrices()]
    print('calibration inputs', len(names), flush=True)
    for name, a in matrices():
        lengths = np.diff(a.indptr)
        for k in WIDTHS:
            b = gpu.array(rng.standard_normal((a.shape[1], k), dtype='f'))
            plans = {}
            for method in OLD:
                if method.startswith('direct_') and k not in (64, 128):
                    continue
                plans[method] = gpu.prepare(a, k, method)
            for limit, warps in VARIANTS:
                R6_TAIL['limit'], R6_TAIL['warps'] = limit, warps
                plans[f'tail_{limit}_{warps}'] = gpu.prepare(a, k, 'tail_cta')
            R6_TAIL['limit'], R6_TAIL['warps'] = 128, 4
            best = {}
            for _ in range(2):
                order = list(plans)
                rng.shuffle(order)
                for method in order:
                    ms = float(np.median([gpu.event_ms(lambda: plans[method](b), 16) for _ in range(3)]))
                    best[method] = min(best.get(method, np.inf), ms)
            old = {m: v for m, v in best.items() if not m.startswith('tail_')}
            fastest = min(old, key=old.get)
            row = dict(name=name, k=k, rows=int(a.shape[0]), nnz=int(a.nnz), longest=int(lengths.max()),
                       over128=int((lengths > 128).sum()), over512=int((lengths > 512).sum()),
                       long_nnz=int(lengths[lengths > 128].sum()), best_old=fastest,
                       **{m: best[m]*1e3 for m in best})
            rows.append(row)
            print(f'{name:22s} k={k:3d} old={fastest:11s} {old[fastest]*1e3:8.1f}us '
                  + ' '.join(f'{m[5:]}:{best[m]*1e3:7.1f}' for m in best if m.startswith('tail_')), flush=True)
            del b, plans
    with open(out, 'w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for limit, warps in VARIANTS:
        key = f'tail_{limit}_{warps}'
        ratios = [min(row[key]/row[row['best_old']], 3.) for row in rows]
        narrow = [min(row[key]/row[row['best_old']], 3.) for row in rows if row['k'] <= 32]
        print(key, dict(all=round(float(np.exp(np.mean(np.log(ratios)))), 4),
                        narrow=round(float(np.exp(np.mean(np.log(narrow)))), 4),
                        wins=sum(row[key] < row[row['best_old']] for row in rows)))


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
