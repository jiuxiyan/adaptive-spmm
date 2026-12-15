"""R4 paired results. Planned grids, including skipped cases, define denominators."""
from collections import Counter, defaultdict
import csv
from itertools import product
import json
from pathlib import Path
from statistics import geometric_mean, median

from .large_inputs import NAMES, SOURCES
from .round2_report import _coverage, _estimate, _format, _pair, _read, _write
from .round3_report import PUBLIC as PRIOR_PUBLIC, KERNEL_GOAL, SCHEDULER_GOAL, goal
from .stats import read

PUBLIC = PRIOR_PUBLIC | set(SOURCES)
V4, WIDTH, BUDGET = 'adaptive_v4', 'width_v4', 'budget_v4'
LIBRARY = ('cusparse', 'packed_cusparse', 'cusparse2')
LARGE_SYSTEM = 'screened_upwind_448'


def _scopes(matrices, widths, counts=None):
    """Disjoint primary cohorts plus overlapping source, structure and size cuts."""
    scopes = defaultdict(list)
    for a in sorted(matrices, key=lambda x:x['matrix']):
        name = a['matrix']
        public = 'public' if name in PUBLIC else 'synthetic'
        tail = float(a['longest']) >= 256 and float(a['cv']) >= 1.5
        for k, n in product(widths, counts if counts is not None else (None,)):
            key = (name,k,n) if n is not None else (name,k)
            if k == 1:
                scopes['single'].append(key)
                continue
            cohort = ('large' if name in NAMES else 'legacy_128' if k==128 else 'legacy')
            for s in ('multi', cohort, public, cohort+'_'+public, f'k{k}',
                      'tail' if tail else 'non_tail'):
                scopes[s].append(key)
            if cohort == 'large':
                scopes['matrix_'+name].append(key)
            if a.get('kind4'):
                scopes['kind_'+a['kind4']].append(key)
            if n is not None:
                scopes[f'N{n}'].append(key)
                if cohort == 'large':
                    scopes[f'large_N{n}'].append(key)
    return scopes


def _valid_trials(group, rounds):
    return (group.keys()==set(range(rounds)) and
            all(0 < float(v['total_ms']) < float('inf') for v in group.values()))


def _selection(cases, key, rounds, pool):
    """One row per planned case. Missing fixed runs suppress only hindsight metrics."""
    valid = {m:g for m,g in cases.items() if _valid_trials(g,rounds)}
    def route(m):
        return '+'.join(sorted({r['chosen'] for r in valid.get(m,{}).values()}))
    def cost(m, ids=range(rounds)):
        return median(float(valid[m][t]['total_ms']) for t in ids)
    pair = WIDTH in valid and V4 in valid
    missing = [m for m in pool if m not in valid]
    record = dict(matrix=key[0], k=key[1], N=key[2], v4=route(V4), width=route(WIDTH),
                  budget=route(BUDGET), changed=int(route(V4)!=route(WIDTH)) if pair else '',
                  complete=int(pair and not missing), missing_pool='+'.join(missing),
                  width_ms=cost(WIDTH) if WIDTH in valid else '', v4_ms=cost(V4) if V4 in valid else '',
                  width_over_v4=cost(WIDTH)/cost(V4) if pair else '',
                  budget_over_v4=cost(BUDGET)/cost(V4) if V4 in valid and BUDGET in valid else '',
                  hindsight_kernel='', width_over_hindsight='', v4_over_hindsight='',
                  crossfit_kernels='', width_over_crossfit='')
    if not record['complete']:
        return record
    best = min(pool, key=cost)
    record.update(hindsight_kernel=best, width_over_hindsight=cost(WIDTH)/cost(best),
                  v4_over_hindsight=cost(V4)/cost(best))
    if rounds >= 3:
        selected, ratios = [], []
        for fold in range(3):
            fit = [t for t in range(rounds) if t%3 != fold]
            held = [t for t in range(rounds) if t%3 == fold]
            candidate = min(pool, key=lambda m:cost(m,fit))
            selected.append(candidate)
            ratios.append(cost(WIDTH,held)/cost(candidate,held))
        record.update(crossfit_kernels='+'.join(selected), width_over_crossfit=geometric_mean(ratios))
    return record


def _operators(folder, info, matrices, pool):
    # Keep just the timing fields and routing label, especially on 5 GiB WSL.
    data = defaultdict(lambda:defaultdict(dict))
    with (folder/'test_raw.csv').open(encoding='utf8',newline='') as src:
        for row in csv.DictReader(src):
            key = row['matrix'],int(row['k']),int(row['N'])
            g = data[key][row['method']]
            t = int(row['trial'])
            if t in g or not 0 <= t < info['rounds']:
                raise ValueError('invalid or repeated operator trial')
            g[t] = {k:row[k] for k in ('chosen','total_ms','prepare_ms','call_ms')}
    scopes = _scopes(matrices,info['widths'],info['counts'])
    selections = [_selection(data[key],key,info['rounds'],pool)
                  for name in ('multi','single') for key in scopes.get(name,())]
    for row in selections:
        if row['k']>1 and row['changed']!='':
            scopes['switched' if row['changed'] else 'same'].append((row['matrix'],row['k'],row['N']))
    methods = set(info['methods'])
    pairs = [(m,V4) for m in sorted(methods-{V4})]
    pairs += list(product(LIBRARY, ('tile','stripe','compact','balance')))
    pairs += [('cusparse','packed_cusparse'), ('tile','compact'), ('stripe','balance'),
              ('split','balance'), ('width_v3','adaptive_v3'), (WIDTH,BUDGET),
              ('cusparse','adaptive_v3'), ('cusparse','v4_custom')]
    results = []
    for scope,keys in scopes.items():
        for base,cand in pairs:
            if base not in methods or cand not in methods:
                continue
            if scope in ('same','switched') and (base,cand)!=(WIDTH,V4):
                continue
            for field in ('total_ms','call_ms','prepare_ms'):
                results.append(_pair(data,keys,scope,base,cand,field,info['rounds']))
    return results,selections


def _events(folder,info,matrices,fixed):
    data = defaultdict(lambda:defaultdict(dict))
    for row in read(folder/'test_events.csv'):
        g = data[row['matrix'],int(row['k'])][row['method']]
        if g:
            raise ValueError('repeated event record')
        g[0]=row
    for scope,keys in _scopes(matrices,info['widths']).items():
        for base,candidate in product(LIBRARY,fixed):
            if candidate!=base:
                yield dict(protocol='event', **_pair(data,keys,scope,base,candidate,'device_ms',1))


def _solve(folder):
    info = json.loads((folder/'solve_run.json').read_text(encoding='utf8'))
    modes = ('svd','hybrid','guarded')
    raw = _read(folder/'solve_raw.csv',True,modes)
    diag = _read(folder/'solve_diagnostics.csv',True,modes)
    methods = set(info['methods'])
    backends = sorted({m.split(':')[0] for m in methods})
    scopes = defaultdict(list)
    for name,s in product(sorted(info['matrices']),info['widths']):
        if s == 1:
            scopes['single'].append((name,s))
            continue
        for scope in ('multi','large' if name==LARGE_SYSTEM else 'legacy','system_'+name,f'rhs{s}'):
            scopes[scope].append((name,s))
    pairs = [(m+':'+mode,V4+':'+mode) for m in backends if m!=V4 for mode in modes]
    pairs += [(m+':'+mode,m+':guarded') for m in backends for mode in ('svd','hybrid')]
    pairs += [('cusparse:svd',V4+':guarded'),('adaptive_v3:hybrid',V4+':guarded')]
    results = []
    for scope,keys in scopes.items():
        for base,cand in pairs:
            if base not in methods or cand not in methods:
                continue
            for field in ('total_ms','av_ms','plan_av_ms'):
                results.append(_pair(raw,keys,scope,base,cand,field,info['rounds']))
            results.append(_pair(diag,keys,scope,base,cand,'ls_ms',info['diagnostic_rounds']))
    rows = [(name,m,r) for (name,s),case in raw.items() if s>1
            for m,group in case.items() for r in group.values()]
    n = len(scopes['multi'])*len(methods)*info['rounds']
    notes = [f"正式多右端项求解计划 {n} 次，记录 {len(rows)} 次，"
             f"{sum(r['valid'] for _,_,r in rows)} 次收敛。"]
    if rows:
        notes.append(f"最大逐列真残差 {max(float(r['residual']) for _,_,r in rows):.5g}，"
                     f"最大相对解误差 {max(float(r['solution_rel']) for _,_,r in rows):.5g}。")
    guarded = [r for _,m,r in rows if m.endswith(':guarded')]
    notes.append(f"guarded 路径的 {sum(int(r['steps']) for r in guarded)} 步中，"
                 f"{sum(int(r['ls_fallbacks']) for r in guarded)} 步触发回退。")
    return results,''.join(notes)


def _index(rows):
    return {(r['scope'],r['baseline'],r['candidate'],r['metric']):r for r in rows}


def _ratio(rows, field):
    data = [(x['matrix'],x[field]) for x in rows if x[field]!='']
    gm,lo,hi = _estimate(data)
    return _format(dict(matched=len(data),speedup=gm,ci_low=lo,ci_high=hi),True)


def _selection_notes(records):
    rows = [r for r in records if r['k']>1]
    counts = Counter(r['v4'] for r in rows if r['v4'])
    same_pool = [r for r in rows if r['changed']!='']
    complete = [r for r in rows if r['complete']]
    labels = '、'.join(f'{name} {n} 组' for name,n in sorted(counts.items())) or '无完整记录'
    return [f"多列完整 V4 选核记录共 {sum(counts.values())}/{len(rows)} 组，其中选择库路径 "
            f"{sum(counts[m] for m in LIBRARY)} 组。按组计数，每组重复轮次只计一次。{labels}。", '',
            f"列宽策略和 V4 均完整的 {len(same_pool)} 组中，"
            f"{sum(r['changed'] for r in same_pool)} 组更换了计算核，"
            f"{sum(r['width_over_v4']>=2 for r in same_pool)} 组实测达到 2×。", '',
            f"下列比较仅用所有候选均有记录的 {len(complete)}/{len(rows)} 组，统一以 width_v4 为对照。",
            '', '| 选择方式 | 加速比及 95% 区间 |', '|---|---:|',
            f"| 在线 V4 | {_ratio(complete,'width_over_v4')} |",
            f"| 同批计时中逐组取最快中位数 | {_ratio(complete,'width_over_hindsight')} |",
            f"| 按轮次三折留出评估 | {_ratio(complete,'width_over_crossfit')} |", '',
            '后两行是事后诊断。每折按试验编号模 3 留出一组轮次，用其余轮次选核，'
            '在留出的轮次计分，再对三折速度比取几何平均。矩阵仍相同，且未计试选开销。']


def summarize(folder):
    """Generate the four CSV files and Chinese summary for one R4 campaign."""
    from .round4 import FIXED, POOL
    _report(Path(folder), FIXED, POOL)


def _report(folder, fixed, pool):
    info = json.loads((folder/'test_run.json').read_text(encoding='utf8'))
    matrices = read(folder/'test_matrices.csv')
    operators,selection = _operators(folder,info,matrices,pool)
    events = list(_events(folder,info,matrices,fixed))
    solvers,solvenote = _solve(folder)
    for name,rows in [('round4_operators',operators),('round4_device',events),
                      ('round4_solvers',solvers),('selection',selection)]:
        _write(folder/(name+'.csv'),rows)
    op,dev,sol = map(_index,(operators,events,solvers))
    def get(b,c=V4,scope='multi',metric='total_ms'):
        return op.get((scope,b,c,metric))
    formal = info['backend']=='cuda' and info['public']
    platform = (info['device']['device'] if formal else
                '试跑或 CPU 流程验证，结果不用于判断 GPU 目标。')
    large = sum(x['matrix'] in NAMES for x in matrices)
    multi = sum(x['k']>1 for x in selection)
    text = ['# 第四轮 SpMM 与多右端项斜投影', '', platform, '',
            f"本轮计划测试 {len(matrices)} 个矩阵，新增大矩阵 {large} 个。"
            f"多列 {multi} 组，单列 {len(selection)-multi} 组，各 {info['rounds']} 轮。", '',
            '加速比为对照耗时除以候选耗时。每组先取各方法的中位耗时再相除，跨组取等权几何平均。'
            '主指标包含准备、上传与 N 次调用，单列单独统计。', '',
            '## 多列目标', '',
            '| 候选 | 对照 | 目标 | 匹配组数 | 胜 | 加速比及 95% 区间 | 判断 |',
            '|---|---|---:|---:|---:|---:|---|']
    targets = [('cusparse',m,KERNEL_GOAL) for m in ('compact','balance','tile','stripe')]
    targets += [(WIDTH,V4,SCHEDULER_GOAL),('cusparse',V4,2.)]
    for base,cand,target in targets:
        r = get(base,cand)
        verdict = goal(r,target) if formal else '试跑'
        text.append(f"| {cand} | {base} | {target:g}× | {_coverage(r)} | {r['wins'] if r else '—'} | "
                    f"{_format(r,True)} | {verdict} |")
    text += ['', '自研核分别固定使用。调度贡献只看同一候选池下 V4 对 width_v4 的结果。'
             'V4 允许选库，整体对库提速还包括核实现与传输收益。', '',
             '## 加入大矩阵后的变化', '',
             '| 范围 | 调度匹配 | V4 对 width_v4 及区间 | V4 对 cuSPARSE | V4 对 V3 | V4 对 budget_v4 |',
             '|---|---:|---:|---:|---:|---:|']
    for s,label in [('legacy','原输入，列宽 4–64'),('legacy_128','原输入，列宽 128'),
                    ('large','新增大矩阵'),('large_public','新增公开'),('large_synthetic','新增合成'),
                    ('public','全部公开'),('synthetic','全部合成'),('tail','长尾'),('non_tail','其余'),
                    ('N1','复用 1 次'),('N8','复用 8 次'),('N32','复用 32 次'),
                    ('switched','更换计算核'),('same','相同计算核'),('single','单列')]:
        r=get(WIDTH,scope=s)
        if r:
            extra = ' | '.join(_format(get(b,scope=s)) for b in ('cusparse','adaptive_v3',BUDGET))
            text.append(f"| {label} | {_coverage(r)} | {_format(r,True)} | {extra} |")
    text += ['', '长尾组的最长行至少 256 项且行长变异系数至少 1.5。'
             '缺失或跳过保留在分母，调度匹配按 V4 和 width_v4 统计，其他对照覆盖见算子表。', '']
    if large:
        text += ['### 新增矩阵逐例结果', '',
                 '| 输入 | 行数 | 非零数 | 调度匹配 | 换核组数 | V4 对 width_v4 | V4 对默认库 | V4 对打包版库 |',
                 '|---|---:|---:|---:|---:|---:|---:|---:|']
        changed = Counter(r['matrix'] for r in selection if r['k']>1 and r['changed']==1)
        for a in sorted(matrices,key=lambda x:int(x['rows'])):
            name=a['matrix']
            if name in NAMES:
                w,lib,packed = [get(b,scope='matrix_'+name) for b in (WIDTH,'cusparse','packed_cusparse')]
                text.append(f"| {name} | {int(a['rows']):,} | {int(a['nnz']):,} | {_coverage(w)} | "
                            f"{changed[name]} | {_format(w)} | {_format(lib)} | {_format(packed)} |")
        text.append('')
    text += ['## 对齐传输与调用成本', '',
             '| 固定候选 | 对默认库 | 对打包版库 | 调用段对默认库 | 热调用事件对默认库 | 事件匹配 |',
             '|---|---:|---:|---:|---:|---:|']
    for m in ('compact','balance','tile','stripe'):
        e = dev.get(('multi','cusparse',m,'device_ms'))
        text.append(f"| {m} | {_format(get('cusparse',m))} | {_format(get('packed_cusparse',m))} | "
                    f"{_format(get('cusparse',m,metric='call_ms'))} | {_format(e)} | {_coverage(e)} |")
    text += ['', '热调用事件按矩阵和列宽计组，每组取窗口中位数，仍含分配和主机提交间隙。', '',
             f"同池仅加复用信息时，budget_v4 对 width_v4 为 {_format(get(WIDTH,BUDGET),True)}。"
             f"V4 对禁用库路径的 v4_custom 为 {_format(get('v4_custom'),True)}，"
             f"对移除两个新核的 v4_no_new 为 {_format(get('v4_no_new'),True)}。", '',
             '## 同池选核空间', '', *_selection_notes(selection), '',
             '## 多右端项求解', '', solvenote, '',
             '| 对照 → 候选 | 完整求解匹配 | AV | 准备与 AV | 独立最小二乘诊断 | 完整求解及区间 | 步数变化组数 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for a,b in [('cusparse:svd',V4+':guarded'),('adaptive_v3:hybrid',V4+':guarded'),
                ('cusparse:svd',V4+':svd'),('cusparse:hybrid',V4+':hybrid'),
                ('cusparse:guarded',V4+':guarded'),('width_v4:guarded',V4+':guarded'),
                ('cusparse:hybrid','cusparse:guarded'),(V4+':hybrid',V4+':guarded'),
                (V4+':svd',V4+':guarded')]:
        total = sol.get(('multi',a,b,'total_ms'))
        if total:
            cells=' | '.join(_format(sol['multi',a,b,m],m=='total_ms')
                             for m in ('av_ms','plan_av_ms','ls_ms','total_ms'))
            text.append(f"| {a} → {b} | {_coverage(total)} | {cells} | {total['step_changes']} |")
    text += ['', '固定最小二乘路径时比较乘法，固定乘法时比较最小二乘。两个环节同时变化仅反映组合收益。'
             '计划准备与 AV 在同轮相加后取中位数。额外同步的诊断轮不进入完整时间。', '',
             '| 求解系统 | 匹配 | V4 对默认库，均用 guarded | guarded 对 hybrid，均用 V4 | 组合对默认库与 SVD |',
             '|---|---:|---:|---:|---:|']
    for s,label in [('legacy','原系统'),('large',LARGE_SYSTEM)]:
        a = sol.get((s,'cusparse:guarded',V4+':guarded','total_ms'))
        if a:
            b = sol.get((s,V4+':hybrid',V4+':guarded','total_ms'))
            c = sol.get((s,'cusparse:svd',V4+':guarded','total_ms'))
            text.append(f'| {label} | {_coverage(a)} | {_format(a)} | {_format(b)} | {_format(c)} |')
    text += ['', '最后一张表的匹配数对应固定 guarded 的比较。任一轮未收敛会使相应的整组对照退出速度比统计。'
             '各对照的缺失、未收敛与入选数均在 CSV 保留。95% 区间以整矩阵或系统为单位重采样 20,000 次，'
             '种子 4060。区间反映输入构成敏感度，不涵盖计时噪声。单个矩阵或系统不报区间。', '',
             '[算子与消融](round4_operators.csv) · [热调用事件](round4_device.csv) · '
             '[逐组选核](selection.csv) · [求解分解](round4_solvers.csv)', '']
    (folder/'summary.md').write_text('\n'.join(text),encoding='utf8')
