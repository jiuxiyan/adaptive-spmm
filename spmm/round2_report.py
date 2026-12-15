"""Compare concurrent round-2 methods without mixing diagnostics into solver times."""
import csv
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import median

import numpy as np

from .datasets import PUBLIC
from .holdout import NAMES, SOURCES


def _read(path, solver=False, modes=('svd','qr')):
    groups = defaultdict(lambda: defaultdict(dict))
    with path.open(encoding='utf8', newline='') as f:
        for r in csv.DictReader(f):
            name = r['method']
            key = ((r['matrix'], int(r['rhs'])) if solver else
                   (r['matrix'], int(r['k']), int(r['N'])))
            trial = int(r['trial'])
            if trial in groups[key][name]:
                raise ValueError(f'Duplicate trial in {path.name}: {key}, {name}, {trial}')
            if solver:
                if ':' not in name or name.split(':')[-1] not in modes:
                    raise ValueError(f'Unknown solver {name}')
                r['valid'] = (r['ok'].lower() in ('true', '1') and
                              0 <= float(r.get('residual') or 0) <= 1e-5)
                r['av_ms'] = float(r['av_ms'])
                r['plan_av_ms'] = float(r['prepare_ms']) + r['av_ms']
            groups[key][name][trial] = r
    return groups


@lru_cache(maxsize=24)
def _draw(n):
    # Group weights for 20,000 resamples with replacement of whole matrices.
    return np.random.default_rng(4060).multinomial(n, [1. / n] * n, size=20000)


def _estimate(data):
    if not data:
        return '', '', ''
    sums = defaultdict(float)
    counts = Counter()
    for name, ratio in data:
        sums[name] += np.log(ratio)
        counts[name] += 1
    gm = np.exp(sum(sums.values()) / len(data))
    names = sorted(sums)
    if len(names) == 1:
        return gm, '', ''
    weights = _draw(len(names))
    total = (weights * [sums[x] for x in names]).sum(axis=1)
    size = (weights * [counts[x] for x in names]).sum(axis=1)
    return gm, *np.percentile(np.exp(total / size), (2.5, 97.5))


def _pair(groups, keys, scope, base, candidate, metric, rounds):
    ratios, paired = [], []
    missing = failures = changed = 0
    for key in keys:
        x = groups[key].get(base, {})
        y = groups[key].get(candidate, {})
        if not x or x.keys() != y.keys() or len(x) != rounds:
            missing += 1
            continue
        if not all(r.get('valid', True) for group in (x, y) for r in group.values()):
            failures += 1
            continue
        # Use exactly the same trial numbers for the two methods in a case.
        xv, yv = ([float(g[t][metric]) for t in sorted(x)] for g in (x, y))
        if not all(np.isfinite(v) and v > 0 for v in xv + yv):
            missing += 1
            continue
        ratios.append((key[0], median(xv) / median(yv)))
        paired.append(median(a / b for a, b in zip(xv, yv)))
        changed += any(x[t].get('steps') != y[t].get('steps') for t in x)
    gm, lo, hi = _estimate(ratios)
    return dict(scope=scope, baseline=base, candidate=candidate, metric=metric,
                eligible=len(keys), matched=len(ratios), missing=missing, failed=failures,
                matrices=len({m for m, _ in ratios}), step_changes=changed,
                wins=sum(v > 1 for _, v in ratios), wins_5pct=sum(v > 1.05 for _, v in ratios),
                losses_5pct=sum(v < 1/1.05 for _, v in ratios),
                speedup=gm, ci_low=lo, ci_high=hi,
                paired_median_gm=np.exp(np.log(paired).mean()) if paired else '')


def _operators(data, methods, rounds):
    # Matrix names outside the original corpus are included in all/multi even
    # in a custom smoke test. Public subsets require an explicit source entry.
    public = set(PUBLIC) | set(SOURCES)
    new = set(NAMES)
    scopes = defaultdict(list)
    for key in sorted(data):
        matrix, k, n = key
        scopes['all'].append(key)
        scopes[f'k{k}'].append(key)
        if k == 1:
            continue
        family = 'holdout' if matrix in new else 'legacy'
        for scope in ('multi', family, f'multi_N{n}', f'{family}_N{n}'):
            scopes[scope].append(key)
        if matrix in public:
            scopes['public'].append(key)
            scopes[family+'_public'].append(key)
    for scope, keys in sorted(scopes.items()):
        for base in sorted(methods - {'adaptive_v2'}):
            yield _pair(data, keys, scope, base, 'adaptive_v2', 'total_ms', rounds)


def _solvers(main, diagnostic, backends, repeats, diag_repeats):
    scopes = defaultdict(list)
    for key in sorted(main):
        scopes['all'].append(key)
        if key[1] > 1:
            scopes['multi'].append(key)
            scopes['system_'+key[0]].append(key)
    pairs = [(m+':svd', m+':qr') for m in sorted(backends)]
    pairs.extend((m+':'+ls, 'adaptive_v2:'+ls) for ls in ('svd', 'qr')
                 for m in sorted(backends - {'adaptive_v2'}))
    for scope, keys in scopes.items():
        for base, candidate in pairs:
            for metric in ('total_ms', 'av_ms', 'plan_av_ms'):
                yield _pair(main, keys, scope, base, candidate, metric, repeats)
            if base.split(':')[0] == candidate.split(':')[0]:
                yield _pair(diagnostic, keys, scope, base, candidate, 'ls_ms', diag_repeats)


def _write(path, rows):
    with path.open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f'{v:.6f}' if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def _format(row, interval=False):
    if not row or not row['matched']:
        return '—'
    value = f"{row['speedup']:.3f}×"
    if interval and row['ci_low'] != '':
        value += f" [{row['ci_low']:.3f}, {row['ci_high']:.3f}]"
    return value


def _coverage(r):
    return f"{r['matched']}/{r['eligible']}" if r else '—'


def _rounds(groups):
    return max((len(g) for methods in groups.values() for g in methods.values()), default=0)


def summarize(folder):
    """Build paired CSV and Markdown results for a single device and run."""
    folder = Path(folder)
    meta = json.loads((folder/'test_run.json').read_text(encoding='utf8'))
    backend, device = meta['backend'], meta['device']
    if backend not in ('cpu', 'cuda'):
        raise ValueError('Unknown benchmark backend')
    if backend == 'cuda':
        platform = f"CUDA · {device['device']}"
    else:
        platform = f"CPU · {device.get('system', '本机')}。仅用于流程验证，不计为 GPU 结果。"
    test = _read(folder/'test_raw.csv')
    solve = _read(folder/'solve_raw.csv', True)
    path = folder/'solve_diagnostics.csv'
    diag = _read(path, True) if path.exists() else {}
    rounds = meta.get('rounds', _rounds(test))
    methods = {m for case in test.values() for m in case} | set(meta.get('methods', []))
    backends = {m.split(':')[0] for case in solve.values() for m in case}
    ops = list(_operators(test, methods, rounds))
    # The smoke protocol has three operator rounds but only one solver round.
    solve_rounds, diag_rounds = _rounds(solve), _rounds(diag)
    sol = list(_solvers(solve, diag, backends, solve_rounds, diag_rounds))
    if not ops or not sol:
        raise ValueError('Both operator and solver comparisons are required')
    _write(folder/'round2_operators.csv', ops)
    _write(folder/'round2_solvers.csv', sol)
    op = {(r['scope'],r['baseline']):r for r in ops}
    sv = {(r['baseline'],r['candidate'],r['metric']):r for r in sol if r['scope']=='multi'}
    plan = Counter(r['chosen'] for key, case in test.items() if key[1]>1
                   for r in case.get('adaptive_v2', {}).values())
    if meta.get('public') is False:
        platform += '　合成输入试跑，仅检查流程。'
    text = ['# 第二轮 SpMM 与斜投影复测', '', platform, '',
            f'算子 {rounds} 轮，求解 {solve_rounds} 轮，独立诊断 {diag_rounds} 轮。只比较双方试验编号一致且记录完整的组。加速比为对照中位耗时除以候选中位耗时，跨组取等权几何平均。大于 1 表示候选更快。', '',
            '## 多列 SpMM 的总时间', '',
            '候选为 adaptive_v2。总时间包括计划准备和 N 次调用。分母为本次有记录的多列组合数，公开列包含新旧两批公开输入。', '',
            '| 对照 | 匹配/总计 | 更快组数 | 全部及 95% 区间 | 首轮输入 | 新输入及 95% 区间 | 公开输入 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    priority = ('adaptive','width_only','v2_no_warp','cusparse','cusparse2','csr','csr4',
                'warp_row','ge_crc','split','bsr','sell','spmv')
    order = [m for m in priority if m in methods] + sorted(methods-set(priority)-{'adaptive_v2'})
    for base in order:
        r = op.get(('multi', base))
        if r:
            old, new, public = (op.get((s, base)) for s in ('legacy', 'holdout', 'public'))
            text.append(f"| {base} | {_coverage(r)} | {r['wins']} | {_format(r,True)} | "
                        f"{_format(old)} | {_format(new,True)} | {_format(public)} |")
    text += ['', '按复用次数比较多列任务。', '',
             '| 对照 | N=1 | N=8 | N=32 |', '|---|---:|---:|---:|']
    for base in order[:8]:
        text.append('| '+base+' | '+' | '.join(_format(op.get((f'multi_N{n}',base)))
                                               for n in (1,8,32))+' |')
    text += ['', 'V2 实际路径按多列计时记录统计（含重复轮次）为 '
             + '、'.join(f'{k} {v} 次' for k,v in sorted(plan.items()))+'。', '',
             '## 多右端项求解', '']
    runs = [r for key, case in solve.items() if key[1]>1 for g in case.values() for r in g.values()]
    text += [f"正式多右端项求解 {sum(r['valid'] for r in runs)}/{len(runs)} 次达到收敛判据。任一轮未收敛时，该对照组合整组排除。", '',
             '### 固定 SpMM，比较 QR 与 SVD', '',
             '以下为 SVD 耗时除以 QR 耗时。最小二乘分项只取额外同步的独立诊断轮，未混入正式计时。', '',
             '| 后端 | 正式匹配/总计 | 完整求解及 95% 区间 | 步数变化组数 | 诊断匹配/总计 | 最小二乘诊断 |',
             '|---|---:|---:|---:|---:|---:|']
    for m in sorted(backends):
        total, ls = (sv.get((m+':svd',m+':qr',k)) for k in ('total_ms','ls_ms'))
        if total:
            text.append(f"| {m} | {_coverage(total)} | {_format(total,True)} | "
                        f"{total['step_changes']} | {_coverage(ls)} | {_format(ls)} |")
    text += ['', '### 保持 QR，比较 V2 与各 SpMM 后端', '',
             '同一轮先相加乘法计划准备时间和 AV 耗时，再跨轮取中位数。', '',
             '| 对照 | 完整匹配/总计 | AV | 计划与 AV | 完整求解及 95% 区间 |',
             '|---|---:|---:|---:|---:|']
    for m in sorted(backends-{'adaptive_v2'}):
        total, av, plan_av = (sv.get((m+':qr','adaptive_v2:qr',k))
                              for k in ('total_ms','av_ms','plan_av_ms'))
        if total:
            text.append(f'| {m} | {_coverage(total)} | {_format(av)} | {_format(plan_av)} | {_format(total,True)} |')
    text += ['', '## 统计范围', '',
             '区间采用固定种子 4060，按整个矩阵或系统有放回重采样 20,000 次。只反映本批输入构成的敏感度，未涵盖重复计时噪声。系统数少时应谨慎解读，单一输入不报区间。破折号表示无可比较的完整组。', '',
             '逐对照的匹配、缺失、失败、同轮配对速度比及分组统计见 [算子表](round2_operators.csv) 和 [求解表](round2_solvers.csv)。ls_ms 只代表独立诊断，其他指标来自正式计时。', '']
    (folder/'summary.md').write_text('\n'.join(text), encoding='utf8')
