"""Run a calibration-only RTX 4060 diagnostic. Never train, publish or score R5."""
import datetime
from itertools import product
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'
    sys.path.insert(0, str(ROOT))

from spmm import bounded
from spmm.experiment import write_rows
from spmm.round5_inputs import MANIFEST, calibration
from spmm.stats import read

NAMES = ('fit5_local512', 'fit5_scatter1m', 'fit5_pair256', 'fit5_extreme768')
METHODS = ('csr4', 'packed_csr4', 'tile', 'compact', 'balance', 'cusparse', 'packed_cusparse')
WIDTHS, COUNTS, ROUNDS = (16, 64, 128), (1, 32), 3
EVENTS = (8, 3, 16)
TIMES = ('prepare_ms', 'call_ms', 'total_ms')


def revision():
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()
    return dict(head=git('rev-parse', 'HEAD'), dirty=bool(git('status', '--porcelain')))


def check_grid(raw, events):
    """Require each trial and warm window for the exact fixed-path grid."""
    wanted = set(product(NAMES, WIDTHS, COUNTS, METHODS, range(ROUNDS)))
    samples = {}
    for r in raw:
        key = r['matrix'], int(r['k']), int(r['N']), r['method'], int(r['trial'])
        if key not in wanted or r['chosen'] != r['method']:
            raise ValueError(f'Unexpected or duplicate pilot trial or route {key}')
        wanted.remove(key)
        times = [float(r[f]) for f in TIMES]
        if not all(0 < x < math.inf for x in times) or not math.isclose(
                times[2], times[0] + key[2] * times[1], rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f'Invalid pilot timings {key}')
        if not all(0 <= float(r[f]) <= 2e-5 for f in ('rel', 'component')):
            raise ValueError(f'Invalid pilot numerical error {key}')
        samples.setdefault(key[:-1], []).append(times)
    if wanted:
        raise ValueError(f'Missing {len(wanted)} pilot trials')

    wanted = set(product(NAMES, WIDTHS, METHODS))
    for r in events:
        key = r['matrix'], int(r['k']), r['method']
        windows = json.loads(r['windows_ms'])
        if (key not in wanted or not isinstance(windows, list) or len(windows) != EVENTS[1]
                or not all(0 < x < math.inf for x in windows)
                or not math.isclose(median(windows), float(r['device_ms']), rel_tol=1e-10)):
            raise ValueError(f'Invalid or duplicate pilot event {key}')
        wanted.remove(key)
    if wanted:
        raise ValueError(f'Missing {len(wanted)} pilot events')

    rows = []
    for name, k, n in product(NAMES, WIDTHS, COUNTS):
        row = dict(matrix=name, k=k, N=n)
        for j, field in enumerate(TIMES):
            direct, packed = (median(t[j] for t in samples[name, k, n, method])
                              for method in ('csr4', 'packed_csr4'))
            row['csr4_' + field] = direct
            row['packed_csr4_' + field] = packed
            row['packed_over_direct_' + field[:-3]] = packed / direct
        rows.append(row)
    return rows


def audit(folder):
    if json.loads((folder/'pilot_skipped.json').read_text()) != []:
        raise ValueError('Pilot skips recorded. See pilot_skipped.json')
    matrices = read(folder/'pilot_matrices.csv')
    expected = {r['matrix']: r['sha256'] for r in read(MANIFEST)
                if r['phase'] == 'fit5' and r['matrix'] in NAMES}
    if (len(matrices) != len(NAMES) or set(expected) != set(NAMES)
            or {r['matrix']: r['sha256'] for r in matrices} != expected):
        raise ValueError('Invalid pilot calibration matrix inventory')
    raw = read(folder/'pilot_raw.csv')
    events = read(folder/'pilot_events.csv')
    rows = check_grid(raw, events)
    write_rows(folder/'csr4_comparison.csv', rows)
    lines = ['# 第五轮上传预实验', '',
             '仅用独立校准矩阵，每组 3 轮。不可作为正式第五轮成绩。', '',
             '各列为 packed_csr4 耗时中位数除以 csr4 耗时中位数。大于 1 表示直接路径更快。'
             '两条路径还包含不同的预算查询，不能把差值全部算作复制开销。'
             '各分项毫秒数见 csr4_comparison.csv。', '',
             '| 输入 | 列数 | 调用次数 | 准备比 | 单次调用比 | 总时间比 |',
             '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        ratios = ' | '.join(f"{r['packed_over_direct_' + f[:-3]]:.3f}" for f in TIMES)
        lines.append(f"| {r['matrix']} | {r['k']} | {r['N']} | {ratios} |")
    (folder/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf8')
    return dict(timings=len(raw), events=len(events), skips=0)


def run(folder):
    state = dict(status='incomplete', pilot_only=True, run_id=folder.name)

    def save():
        tmp = folder/'status.tmp'
        tmp.write_text(json.dumps(state, indent=2)+'\n', encoding='utf8')
        tmp.replace(folder/'status.json')

    save()
    from spmm.cuda_backend import CUDA

    state['git'] = revision()
    save()
    backend = CUDA()
    state['device'] = backend.metadata()
    save()
    if backend.name != 'cuda' or not re.search(
            r'\bRTX 4060(?: Laptop)?(?: GPU)?$', state['device']['device']):
        raise RuntimeError('This pilot requires an RTX 4060')
    bounded.run(backend, folder, 'pilot', ROUNDS, WIDTHS, COUNTS, False, METHODS,
                calibration(names=NAMES), EVENTS, adaptive=())
    state['git_end'] = revision()
    save()
    if state['git'] != state['git_end'] or backend.metadata() != state['device']:
        raise RuntimeError('Git state or device changed during pilot')
    state.update(audit(folder))
    state['status'] = 'pilot_checked'
    save()


if __name__ == '__main__':
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    target = ROOT/'results'/f'R5_PILOT_{stamp}-{os.getpid()}'
    target.mkdir(parents=True)
    print('校准预实验，不能作为正式成绩。输出目录', target, flush=True)
    run(target)
    print('校验通过。请查看', target/'summary.md')
