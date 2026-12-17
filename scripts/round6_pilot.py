"""RTX 4060, six fit6 inputs only. Fixed-path timings and offline diagnostics."""
import argparse
import datetime
from itertools import product
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'
    sys.path.insert(0, str(ROOT))

from scripts.round5_pilot import revision
from spmm import bounded, probe_v6
from spmm.experiment import clock, ms, write_rows
from spmm.round6_inputs import FIT, MANIFEST, calibration
from spmm.stats import read


NAMES = tuple(s.name for s in FIT[:6])
METHODS = ('direct_compact', 'direct_wide', 'direct_vec', 'sorted_wide',
           'balance', 'csr4', 'cusparse')
WIDTHS, COUNTS, ROUNDS = (64, 128), (1, 8, 16, 32), 3
EVENTS = (8, 3, 16)
PROBES = 11


def inventory():
    rows = [r for r in read(MANIFEST) if r['phase'] == 'fit6' and r['matrix'] in NAMES]
    if (len(rows) != 6 or tuple(r['matrix'] for r in rows) != NAMES
            or len({r['sha256'] for r in rows}) != 6):
        raise ValueError('Unexpected fit6 pilot inventory')
    return {r['matrix']: r for r in rows}


def plan():
    groups = len(inventory()) * len(WIDTHS) * len(COUNTS)
    return dict(pilot_only=True, phase='fit6', names=NAMES, methods=METHODS,
                widths=WIDTHS, counts=COUNTS, rounds=ROUNDS, event_protocol=EVENTS,
                expected_timings=groups*len(METHODS)*ROUNDS, expected_groups=groups,
                expected_events=len(NAMES)*len(WIDTHS)*len(METHODS))


def measure_probe(a):
    """bounded.run calls this outside its GPU trials. Charge separately per job in replay."""
    samples = []
    for i in range(PROBES + 1):
        start = clock()
        features = probe_v6.probe(a)
        elapsed = ms(start)
        if i == 0:
            reference, first = features, elapsed
        else:
            if features != reference:
                raise ValueError('Non-deterministic feature probe')
            samples.append(elapsed)
    return dict(**reference, probe_first_ms=first, probe_ms=median(samples),
                probe_samples_ms=json.dumps(samples))


def _check_samples(values, size, middle):
    return (isinstance(values, list) and len(values) == size
            and all(type(t) in (int, float) and 0 < t < math.inf for t in values)
            and math.isclose(median(values), float(middle), rel_tol=1e-10))


def check_inputs(matrices):
    expected = inventory()
    if len(matrices) != len(expected) or {r['matrix'] for r in matrices} != set(expected):
        raise ValueError('Incomplete pilot inventory')
    for r in matrices:
        name = r['matrix']
        if any(str(r[key]) != expected[name][key] for key in ('rows', 'cols', 'nnz', 'sha256')):
            raise ValueError(f'Pilot data differ from locked fit6 input {name}')
        items, union = int(r['sampled_items']), int(r['sampled_union'])
        if (not 0 < float(r['probe_first_ms']) < math.inf
                or not _check_samples(json.loads(r['probe_samples_ms']), PROBES, r['probe_ms'])
                or int(r['sampled_groups']) != 128 or int(r['sampled_rows']) != 512
                or not 0 < int(r['sampled_longest']) <= float(r['longest']) == int(expected[name]['longest'])
                or not 0 < union <= items <= min(4*union, 512*32)
                or not math.isclose(float(r['overlap']), items/union, rel_tol=1e-12)
                or not all(0 <= float(r[f]) < int(r['cols']) for f in ('local_span', 'first_col_span'))):
            raise ValueError(f'Invalid pilot probe for {name}')
    return {r['matrix']: r for r in matrices}


def check_grid(raw, events):
    wanted = set(product(NAMES, WIDTHS, COUNTS, METHODS, range(ROUNDS)))
    samples = {}
    for r in raw:
        key = r['matrix'], int(r['k']), int(r['N']), r['method'], int(r['trial'])
        if key not in wanted or r['chosen'] != r['method']:
            raise ValueError(f'Unexpected trial or route {key}')
        wanted.remove(key)
        p, c, t = (float(r[f]) for f in ('prepare_ms', 'call_ms', 'total_ms'))
        if (not all(0 < x < math.inf for x in (p, c, t))
                or not math.isclose(t, p+key[2]*c, rel_tol=1e-10, abs_tol=1e-12)
                or not all(0 <= float(r[f]) <= 2e-5 for f in ('rel', 'component'))):
            raise ValueError(f'Invalid timing or numerical check {key}')
        samples.setdefault(key[:-1], []).append(t)
    if wanted:
        raise ValueError(f'Missing {len(wanted)} pilot trials')
    wanted = set(product(NAMES, WIDTHS, METHODS))
    for r in events:
        key = r['matrix'], int(r['k']), r['method']
        if key not in wanted or not _check_samples(json.loads(r['windows_ms']), EVENTS[1], r['device_ms']):
            raise ValueError(f'Unexpected or invalid event {key}')
        wanted.remove(key)
    if wanted:
        raise ValueError(f'Missing {len(wanted)} pilot events')
    return {key: median(ts) for key, ts in samples.items()}


def compare(totals, features):
    rows = []
    for name, k, n in product(NAMES, WIDTHS, COUNTS):
        f = features[name]
        t = {m: totals[name, k, n, m] for m in METHODS}
        # This is a diagnostic hypothesis, never an online or trained policy.
        chosen = 'sorted_wide' if int(f['sampled_items']) == int(f['sampled_union']) else 'direct_compact'
        estimate = t[chosen] + float(f['probe_ms'])
        rows.append(dict(matrix=name, k=k, N=n, overlap=f['overlap'], probe_ms=f['probe_ms'],
                         **{m+'_ms': x for m, x in t.items()},
                         wide_over_sorted=t['direct_wide']/t['sorted_wide'],
                         compact_over_sorted=t['direct_compact']/t['sorted_wide'],
                         vector_over_wide=t['direct_vec']/t['direct_wide'],
                         replay_choice=chosen, replay_estimate_ms=estimate,
                         sorted_over_replay=t['sorted_wide']/estimate,
                         compact_over_replay=t['direct_compact']/estimate))
    return rows


def audit(folder):
    if json.loads((folder/'pilot_skipped.json').read_text()) != []:
        raise ValueError('Pilot skips recorded. See pilot_skipped.json')
    features = check_inputs(read(folder/'pilot_matrices.csv'))
    raw, events = read(folder/'pilot_raw.csv'), read(folder/'pilot_events.csv')
    rows = compare(check_grid(raw, events), features)
    write_rows(folder/'probe_comparison.csv', rows)
    lines = ['# 第六轮宽列预实验', '',
             '本次只测 fit6 的六张校准矩阵。固定路径使用含准备总时间的三轮中位数。'
             '不能合并进九轮正式实验。', '',
             '排序比为自然 Wide 或直传 Compact 时间除以排序 Wide 时间，大于 1 表示排序更快。'
             '每张矩阵覆盖两种列宽与四档调用次数。最长行项数按抽样与全矩阵分别列出，'
             '可检查稀有长行漏采。全量统计只作事后核对。', '',
             '探索性回放在抽样四行组内未发现重复列时选择排序 Wide，其余选择直传 Compact。'
             '回放估时为所选固定路径的总时间加一次探针时间。探针在主计时外单独测量，'
             '首次开销另存，其余 11 次取中位数。回放不含在线分支等额外费用，不能作为 V6 实测。', '',
             '| 校准矩阵 | 最长行 抽样 / 全量 | 抽样重叠比 | 探针 ms | 排序胜直传 Compact | 自然 Wide ÷ 排序 | 直传 Compact ÷ 排序 | 全排序 ÷ 回放估时 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in NAMES:
        group = [r for r in rows if r['matrix'] == name]
        ratios = [math.exp(sum(math.log(r[f]) for r in group)/len(group))
                  for f in ('wide_over_sorted', 'compact_over_sorted', 'sorted_over_replay')]
        wins = sum(r['compact_over_sorted'] > 1 for r in group)
        lines.append(f"| {name} | {features[name]['sampled_longest']} / {float(features[name]['longest']):.0f} | "
                     f"{float(features[name]['overlap']):.4f} | "
                     f"{float(features[name]['probe_ms']):.6f} | {wins}/{len(group)} | "
                     + ' | '.join(f'{x:.3f}×' for x in ratios)+' |')
    lines.extend(['', '比值按组合等权取几何平均。逐组中位数与回放见 probe_comparison.csv。'
                  '矩阵特征、首次和重复探针耗时见 pilot_matrices.csv。'])
    (folder/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf8')
    return dict(timings=len(raw), events=len(events), groups=len(rows), skips=0)


def run(folder):
    from spmm.cuda_backend import CUDA
    state = dict(plan(), status='incomplete', run_id=folder.name)

    def save():
        tmp = folder/'status.tmp'
        tmp.write_text(json.dumps(state, indent=2), encoding='utf8')
        tmp.replace(folder/'status.json')

    save()
    state['git'] = revision()
    backend = CUDA()
    state['device'] = backend.metadata()
    save()
    if backend.name != 'cuda' or not re.search(r'\bRTX 4060(?: Laptop)?(?: GPU)?$', state['device']['device']):
        raise RuntimeError('This pilot requires an RTX 4060')
    probe_v6.warmup()
    bounded.run(backend, folder, 'pilot', ROUNDS, WIDTHS, COUNTS, False, METHODS,
                calibration(names=NAMES), EVENTS, adaptive=(), extra_features=measure_probe)
    state['git_end'] = revision()
    save()
    if state['git'] != state['git_end'] or state['device'] != backend.metadata():
        raise RuntimeError('Git state or device changed during pilot')
    state.update(audit(folder))
    state['status'] = 'pilot_checked'
    save()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--dry-run', action='store_true', help='Print the grid without running CUDA')
    if cli.parse_args().dry_run:
        print(json.dumps(dict(plan(), status='planned_only'), indent=2))
    else:
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        target = ROOT/'results'/f'R6_PILOT_{stamp}-{os.getpid()}'
        target.mkdir(parents=True)
        print('第六轮独立校准预实验。输出目录', target, flush=True)
        run(target)
        print('校验通过。请查看', target/'summary.md')
