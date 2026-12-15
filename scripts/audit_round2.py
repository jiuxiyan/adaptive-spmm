"""Measure room for improvement on the frozen second-round RTX 4060 results.

Read raw CSVs only. Never export these hindsight choices to a runtime policy.
Run from any directory with Python + NumPy. All timings are milliseconds.
"""
import csv
from hashlib import sha256
import io
from itertools import product
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'benchmarks/rtx4060/RTX4060_R2_20261215T032522Z-418'
OUTPUT = ROOT / 'docs/round2-audit'
HASHES = {
    'test_raw': '213fb01ba4abfa9d2e62bdf13bb21615b56b853189b39f73de4adc0a47196169',
    'test_events': '4ce1c138b0f412c3796884a7b7061f775e3fd9933c9523d94a15e3d6a2669974',
    'solve_raw': 'd6cc5566890c4da795b8b3c15abf2742acc08d87174aa54008789062fb385df6',
    'solve_diagnostics': '0281ff7cc7220b3612f7b6198fe16f7ef47dcb1b38086a085f9647d2c9f71638',
}
FIXED = ('csr', 'csr4', 'warp_row', 'split', 'bsr', 'sell',
         'ge_crc', 'cusparse', 'cusparse2', 'spmv')
METHODS = FIXED + ('width_only', 'adaptive_v2', 'adaptive', 'v2_no_warp')
NEW = {'stencil19', 'cube8', 'rect_mixed', 'bcsstk18', 'bcsstk16', 'lastfm_asia'}
SYNTHETIC = {'stencil19', 'cube8', 'rect_mixed', 'upwind', 'coupled4', 'zipf'}


def raw(name):
    data = (SOURCE / (name + '.csv')).read_bytes().replace(b'\r\n', b'\n')
    if sha256(data).hexdigest() != HASHES[name]:
        raise ValueError('Expected the exact round 2 archive for ' + name)
    return csv.DictReader(io.StringIO(data.decode('utf-8')))


def save(name, rows):
    with (OUTPUT / (name + '.csv')).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k: f'{v:.6f}' if isinstance(v, (float, np.floating)) else v
                        for k, v in row.items()})


def gm(x, axis=None):
    return np.exp(np.mean(np.log(x), axis=axis))


def inputs():
    # Independent entry points for contiguous device windows and interleaved trials.
    windows = {}
    for r in raw('test_events'):
        key = (r['matrix'], int(r['k']), r['method'])
        t = json.loads(r['windows_ms'])
        if key in windows or len(t) != 3 or min(t) <= 0 or np.median(t) != float(r['device_ms']):
            raise ValueError(key)
        windows[key] = t

    matrices = sorted({key[0] for key in windows})
    widths = (1, 4, 16, 32, 64)
    if len(matrices) != 20 or set(windows) != set(product(matrices, widths, FIXED)):
        raise ValueError('Incomplete CUDA event measurements')
    ekeys = list(product(matrices, widths))
    events = np.array([[windows[m, k, method] for method in FIXED] for m, k in ekeys])
    keys = list(product(matrices, widths, (1, 8, 32)))
    index = {key: i for i, key in enumerate(keys)}
    times = np.full((len(keys), len(METHODS), 9, 3), np.nan)
    for r in raw('test_raw'):
        key = (r['matrix'], int(r['k']), int(r['N']))
        j, t = METHODS.index(r['method']), int(r['trial'])
        dest = times[index[key], j, t]
        if not 0 <= t < 9 or np.isfinite(dest[0]):
            raise ValueError('Repeated or invalid trial')
        dest[:] = [float(r[name]) for name in ('total_ms', 'prepare_ms', 'call_ms')]
        if not np.isclose(dest[0], dest[1]+dest[2]*key[2], rtol=1e-10):
            raise ValueError('Timing mismatch')
    if not (np.isfinite(times).all() and (times > 0).all()):
        raise ValueError('Missing or nonpositive timings')
    return ekeys, events, keys, times


def scopes(keys):
    names = np.array([key[0] for key in keys])
    widths = np.array([key[1] for key in keys])
    multi = widths > 1
    new = np.isin(names, sorted(NEW))
    synthetic = np.isin(names, sorted(SYNTHETIC))
    yield 'single', ~multi
    yield 'multi', multi
    for s, pick in [('legacy', ~new), ('new', new), ('public', ~synthetic), ('synthetic', synthetic)]:
        yield s, multi & pick
    for s, pick in [('legacy', ~new), ('new', new)]:
        yield s+'_public', multi & pick & ~synthetic
        yield s+'_synthetic', multi & pick & synthetic
    for k in (4, 16, 32, 64):
        yield f'k{k}', widths == k
    if len(keys[0]) == 3:
        for n in (1, 8, 32):
            yield f'N{n}', multi & np.array([key[2] == n for key in keys])


def fixed(ekeys, events, keys, times):
    rows = []
    for metric, groups, samples in [('event', ekeys, events), ('call', keys, times[..., 2]),
                                    ('total', keys, times[..., 0])]:
        for scope, idx in scopes(groups):
            data = np.median(samples[idx], axis=-1)
            names = np.array([k[0] for k, use in zip(groups, idx) if use])
            unique, count = np.unique(names, return_counts=True)
            if np.ptp(count):
                raise ValueError('Unbalanced matrix weights')
            # Resample complete matrices, retaining all their widths and reuse counts.
            draw = np.random.default_rng(4060).integers(len(unique), size=(20000, len(unique)))
            for method in FIXED:
                target = data[:, FIXED.index(method)]
                ratio = data[:, FIXED.index('cusparse')] / target
                logs = np.array([np.mean(np.log(ratio[names == m])) for m in unique])
                lo, hi = np.percentile(np.exp(logs[draw].mean(axis=1)), [2.5, 97.5])
                rows.append(dict(scope=scope, metric=metric, method=method, cases=len(ratio),
                                 wins=sum(ratio > 1), at_least_1_5x=sum(ratio >= 1.5),
                                 at_least_2x=sum(ratio >= 2),
                                 vs_cusparse=gm(ratio), low=lo, high=hi,
                                 vs_alg2=gm(data[:, FIXED.index('cusparse2')] / target)))
    save('fixed', rows)


def choose(keys, train):
    """Learn the best constant, width-only, and per-case decisions on identical trials."""
    widths = np.array([k[1] for k in keys])
    fixed = np.empty(len(keys), int)
    width = np.empty(len(keys), int)
    for idx in (widths == 1, widths > 1):
        fixed[idx] = gm(train[idx], axis=0).argmin()
    for k in np.unique(widths):
        width[widths == k] = gm(train[widths == k], axis=0).argmin()
    return fixed, width, train.argmin(axis=1)


def scheduling(keys, times):
    total, prep = times[..., 0], times[..., 1]
    rows, summary = [], []
    trials = np.arange(total.shape[-1])
    ii = np.arange(len(keys))
    # The last pass intentionally reuses all trials to quantify selection optimism.
    for fold in (0, 1, 2, 'same'):
        test = trials % 3 == fold if fold != 'same' else np.ones(len(trials), bool)
        train = ~test if fold != 'same' else test
        costs = np.median(total[:, :len(FIXED), train], axis=-1)
        held = np.median(total[:, :, test], axis=-1)
        const, width, best = choose(keys, costs)
        fastest = held[ii, best]
        w = held[:, METHODS.index('width_only')]
        lib = held[:, METHODS.index('cusparse')]
        v2 = held[:, METHODS.index('adaptive_v2')]
        for i, (m, k, n) in enumerate(keys):
            rows.append(dict(fold=fold, matrix=m, k=k, N=n, fixed=FIXED[const[i]],
                             width=FIXED[width[i]], per_case=FIXED[best[i]],
                             fixed_ms=held[i, const[i]], width_ms=held[i, width[i]],
                             per_case_ms=fastest[i], width_only_ms=w[i], v2_ms=v2[i],
                             cusparse_ms=lib[i]))
        for scope, idx in scopes(keys):
            values = dict(over_fixed=held[ii, const]/fastest, over_best_width=held[ii, width]/fastest,
                          over_width_only=w/fastest, over_v2=v2/fastest, over_cusparse=lib/fastest)
            summary.append(dict(scope=scope, fold=fold, cases=idx.sum(),
                                **{key: gm(val[idx]) for key, val in values.items()}))

    for scope, idx in scopes(keys):
        parts = [r for r in summary if r['scope'] == scope and r['fold'] in (0, 1, 2)]
        summary.append(dict(scope=scope, fold='cross', cases=idx.sum(),
                            **{key: gm([r[key] for r in parts]) for key in values}))
    save('selection', summary)
    save('decisions', rows)

    # Derive sensitivity from the entire measured grid, independent of fold order.
    medians = np.median(total, axis=-1)
    lib, w, v2 = (medians[:, METHODS.index(m)]
                  for m in ('cusparse', 'width_only', 'adaptive_v2'))
    ceilings = []
    csr_setup = np.median(prep[:, METHODS.index('csr')], axis=-1)
    for scope, idx in scopes(keys):
        ceilings.append(dict(scope=scope, cases=idx.sum(),
                             zero_calls_vs_cusparse=gm(lib[idx] / csr_setup[idx]),
                             zero_calls_vs_width_only=gm(w[idx] / csr_setup[idx]),
                             zero_calls_vs_v2=gm(v2[idx] / csr_setup[idx]),
                             csr_setup_pct=np.median(100 * prep[idx, 0] / total[idx, 0]),
                             v2_vs_width_only=gm(w[idx] / v2[idx]),
                             v2_vs_cusparse=gm(lib[idx] / v2[idx])))
    save('preparation', ceilings)
    # Counterfactual only. Preserve within-trial co-variation of preparation and calls.
    multi = np.array([k[1] > 1 for k in keys])
    p = prep[multi, METHODS.index('csr')]
    calls = total[multi, METHODS.index('csr')] - p
    sensitivity = []
    targets = [('cusparse', lib[multi], 1.5), ('cusparse', lib[multi], 2.),
               ('width_only', w[multi], 2.)]
    for base, ref, goal in targets:
        for scale in (1., .75, .5):
            def speed(factor):
                return gm(ref / np.median(scale*p + calls/factor, axis=1))
            ceiling = speed(np.inf)
            result = dict(baseline=base, target=goal, csr_setup_factor=scale,
                          free_call_ceiling=ceiling)
            if ceiling <= goal:
                sensitivity.append(dict(**result, status='unattainable_at_this_setup',
                                        required_csr_call_speedup='', check_speedup=''))
                continue
            lo, hi = .001, 100.
            if not speed(lo) < goal < speed(hi):
                raise ValueError('No break-even point within the search interval')
            for _ in range(60):
                mid = .5*(lo+hi)
                if speed(mid) < goal:
                    lo = mid
                else:
                    hi = mid
            sensitivity.append(dict(**result, status='finite',
                                    required_csr_call_speedup=hi, check_speedup=speed(hi)))
    save('sensitivity', sensitivity)


def solvers():
    rows = []
    def records(name):
        data = {}
        for r in raw(name):
            key = (r['matrix'], int(r['rhs']), r['method'], int(r['trial']))
            if r['ok'] != 'True' or float(r['residual']) > 1e-5 or key in data:
                raise ValueError('Invalid projection result')
            data[key] = r
        return data

    main, diag = records('solve_raw'), records('solve_diagnostics')
    for system, s in sorted({k[:2] for k in main}):
        for ls in ('svd', 'qr'):
            def sample(group, path, metric, n=9):
                return np.array([float(group[system, s, path+':'+ls, i][metric]) for i in range(n)])
            def measured(path, metric):
                return sample(main, path, metric)
            def ls_share(path):
                return np.median(100 * sample(diag, path, 'ls_ms', 3) /
                                 sample(diag, path, 'total_ms', 3))
            base, active = 'cusparse', 'adaptive_v2'
            t, p, a = [measured(base, m) for m in ('total_ms', 'prepare_ms', 'av_ms')]
            tv, pv, av = [measured(active, m) for m in ('total_ms', 'prepare_ms', 'av_ms')]
            if np.any(measured(base, 'steps') != measured(active, 'steps')) or np.any(t <= p+a):
                raise ValueError('Cannot estimate an isolated AV effect')
            rows.append(dict(matrix=system, rhs=s, ls=ls,
                             av_speedup=np.median(a)/np.median(av),
                             plan_av_speedup=np.median(p+a)/np.median(pv+av),
                             solve_speedup=np.median(t)/np.median(tv),
                             zero_av=np.median(t)/np.median(t-a),
                             zero_plan_av=np.median(t)/np.median(t-p-a),
                             swap_plan_av=np.median(t)/np.median(t-p-a+pv+av),
                             diag_ls_pct_base=ls_share(base), diag_ls_pct_v2=ls_share(active)))
    save('projection', rows)
    summary = []
    for ls in ('svd', 'qr'):
        group = [r for r in rows if r['ls'] == ls and r['rhs'] > 1]
        metrics = ('av_speedup', 'plan_av_speedup', 'solve_speedup',
                   'zero_av', 'zero_plan_av', 'swap_plan_av')
        summary.append(dict(ls=ls, cases=len(group),
                            **{k: gm([r[k] for r in group]) for k in metrics}))
    save('projection_summary', summary)


if __name__ == '__main__':
    OUTPUT.mkdir(parents=True, exist_ok=True)
    ekeys, events, keys, times = inputs()
    fixed(ekeys, events, keys, times)
    scheduling(keys, times)
    solvers()
