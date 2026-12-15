"""Recompute first-round paired and matrix-cluster summaries from raw CUDA trials."""
import csv
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = 'RTX4060_20261214T173400Z-418'
SOURCE = ROOT / 'benchmarks/rtx4060' / RUN_ID
OUTPUT = ROOT / 'docs/round1-audit'
SEED = 4060
RESAMPLES = 20000
TRIALS = 5


def load(phase):
    cfg = json.loads((SOURCE / f'{phase}_run.json').read_text())
    if cfg['backend'] != 'cuda' or cfg['rounds'] != TRIALS:
        raise ValueError('Unexpected backend or repetitions')
    fields = ('total_ms', 'prepare_ms', 'av_ms' if phase == 'solve' else 'call_ms')
    expected = {}
    groups = {}
    paths = {}
    with (SOURCE / f'{phase}_raw.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            key = (r['matrix'], int(r.get('k', r.get('rhs'))), int(r.get('N', 0)))
            method, trial = r['method'], int(r['trial'])
            row_id = (key, method)
            values = np.array([float(r[k]) for k in fields])
            if not np.all(np.isfinite(values)) or np.min(values) <= 0:
                raise ValueError(f'Invalid time for {row_id}')
            slot = groups.setdefault(row_id, np.full((TRIALS, 3), np.nan))
            if not 0 <= trial < TRIALS or not np.isnan(slot[trial, 0]):
                raise ValueError(f'Invalid or duplicate trial for {row_id}')
            slot[trial] = values
            if paths.setdefault(row_id, r['chosen']) != r['chosen']:
                raise ValueError(f'Changing selection in {row_id}')
            if phase == 'solve':
                res = json.loads(r['residuals'])
                if (r['ok'] != 'True' or not np.all(np.isfinite(res)) or len(res) != key[1]
                        or max(res) > cfg['tol'] or sum(values[1:]) >= values[0]):
                    raise ValueError(f'Invalid solve for {row_id}')
                if expected.setdefault(key, r['steps']) != r['steps']:
                    raise ValueError(f'Unequal iteration counts in {key}')
            elif not np.isclose(values[0], values[1] + key[2] * values[2], rtol=1e-10):
                raise ValueError(f'Time accounting mismatch for {row_id}')

    if phase == 'test':
        with (SOURCE / 'test_matrices.csv').open(newline='') as f:
            names = [r['matrix'] for r in csv.DictReader(f)]
    else:
        names = cfg['matrices']
    keys = sorted(itertools.product(names, cfg['widths'], cfg.get('counts', [0])))
    if set(groups) != set(itertools.product(keys, cfg['methods'])):
        raise ValueError(f'Unbalanced design in {phase}')
    times = {m: np.stack([groups[k, m] for k in keys]) for m in cfg['methods']}
    if any(not np.all(np.isfinite(x)) for x in times.values()):
        raise ValueError('Missing trial')
    return keys, times, paths


def compare(section, method, keys, base, active):
    """Rows are cases, columns are trials paired by trial number, times in ms."""
    med = np.median(base, axis=1) / np.median(active, axis=1)
    paired = base / active
    trial_gm = np.exp(np.log(paired).mean(axis=0))
    # Each matrix contributes all its widths and reuse counts on every draw.
    names = np.array([k[0] for k in keys])
    weights = Counter(names)
    if len(set(weights.values())) > 1:
        raise ValueError('Different numbers of cases per matrix')
    by_matrix = np.array([np.log(med[names == x]).mean() for x in sorted(weights)])
    interval = ['', '']
    if len(by_matrix) > 1:
        draws = np.random.default_rng(SEED).integers(len(by_matrix), size=(RESAMPLES, len(by_matrix)))
        estimates = np.exp(by_matrix[draws].mean(axis=1))
        interval = np.percentile(estimates, [2.5, 97.5])
    return dict(scope=section, baseline=method, matrices=len(by_matrix), cases=len(med),
                wins=int((med > 1).sum()), losses=int((med < 1).sum()),
                ties=int((med == 1).sum()), speedup=np.exp(np.log(med).mean()),
                ci_low=interval[0], ci_high=interval[1],
                paired_median_gm=np.exp(np.log(np.median(paired, axis=1)).mean()),
                wins_5_of_5=int(np.all(paired > 1, axis=1).sum()),
                losses_5_of_5=int(np.all(paired < 1, axis=1).sum()),
                **{f'round_{i}': gm for i, gm in enumerate(trial_gm)})


def operators():
    keys, times, paths = load('test')
    groups = {
        'all': lambda key: True,
        'single': lambda key: key[1] == 1,
        'multi': lambda key: key[1] > 1,
        'public_multi': lambda key: key[1] > 1 and key[0] not in ('upwind', 'zipf', 'coupled4'),
        **{f'multi_N{n}': (lambda key, n=n: key[1] > 1 and key[2] == n) for n in (1, 8, 32)}
    }
    for section, include in groups.items():
        ids = [i for i, key in enumerate(keys) if include(key)]
        cases = [keys[i] for i in ids]
        for method, values in times.items():
            if method == 'adaptive':
                continue
            row = compare(section, method, cases, values[ids, :, 0], times['adaptive'][ids, :, 0])
            row['changed_path'] = sum(paths[k, method] != paths[k, 'adaptive'] for k in cases)
            yield row


def solvers():
    keys, times, _ = load('solve')
    names = ['multi'] + sorted({key[0] for key in keys})
    for name in names:
        ids = [i for i, (m, s, _) in enumerate(keys) if s > 1 and (name == 'multi' or m == name)]
        cases = [keys[i] for i in ids]
        for baseline in ('cusparse', 'csr', 'csr4', 'spmv'):
            if name != 'multi' and baseline != 'cusparse':
                continue
            b, a = (times[m][ids] for m in (baseline, 'adaptive'))
            for part, indexes in [('total', [0]), ('av', [2]), ('plan', [1]),
                                  ('plan_and_av', [1, 2])]:
                x, y = (arr[:, :, indexes].sum(axis=2) for arr in (b, a))
                yield dict(part=part, **compare(name, baseline, cases, x, y))


def ceilings():
    keys, times, _ = load('solve')
    for idx, (name, s, _) in enumerate(keys):
        if s == 1:
            continue
        t, p, av = times['cusparse'][idx].T
        t2, p2, av2 = times['adaptive'][idx].T
        # Subtract and substitute within each trial before aggregating.
        yield dict(matrix=name, rhs=s, baseline_ms=np.median(t), adaptive_ms=np.median(t2),
                   measured=np.median(t)/np.median(t2),
                   av_pct=100*np.median(av/t), plan_av_pct=100*np.median((p+av)/t),
                   zero_av=np.median(t)/np.median(t-av),
                   zero_plan_av=np.median(t)/np.median(t-p-av),
                   replace_plan_av=np.median(t)/np.median(t-p-av+p2+av2))


def write(name, data):
    rows = list(data)
    with (OUTPUT / name).open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f'{v:.6f}' if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


if __name__ == '__main__':
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write('operators.csv', operators())
    write('solvers.csv', solvers())
    write('av_bounds.csv', ceilings())
