"""Predeclared R3 comparisons. All measurements are read from raw CSV files."""
import json
from collections import defaultdict, Counter
from itertools import product
from pathlib import Path

from . import datasets, holdout, holdout3, resident, round3 as p
from .round2_report import _pair, _read, _write, _format, _coverage
from .stats import read
from .selection_audit import audit

PUBLIC = set(datasets.PUBLIC) | set(holdout.SOURCES) | set(holdout3.SOURCES)
KERNEL_GOAL, SCHEDULER_GOAL = 1.5, 2.
CANDIDATE = 'adaptive_v3'


def _scopes(keys, device=False):
    groups=defaultdict(list)
    for key in keys:
        name,k = key[:2]
        if k==1:
            groups['single'].append(key)
            continue
        cohort='new' if name in holdout3.NAMES else 'previous'
        groups['multi'].append(key)
        groups[cohort].append(key)
        public='public' if name in PUBLIC else 'synthetic'
        groups[public].append(key)
        groups[cohort+'_'+public].append(key)
        groups[f'k{k}'].append(key)
        if not device:
            groups[f'N{key[2]}'].append(key)
    return groups


def _ops(folder,meta,names):
    raw = _read(folder/'test_raw.csv')
    grid = product(names,meta['widths'],meta['counts'])
    pairs = [(m,CANDIDATE) for m in p.TEST if m!=CANDIDATE]
    pairs += list(product(('cusparse','packed_cusparse','cusparse2'),
                          ('tile','stripe','csr','csr4','packed_csr','packed_csr4','warp_row')))
    pairs += [('csr','packed_csr'),('csr4','packed_csr4'),('cusparse','packed_cusparse'),
              ('packed_csr4','tile'), ('packed_csr','stripe'), ('width_v3','budget_v3')]
    for scope,keys in _scopes(grid).items():
        for base,cand in pairs:
            for metric in ('total_ms','call_ms','prepare_ms'):
                yield _pair(raw,keys,scope,base,cand,metric,meta['rounds'])


def _devices(folder,meta,names):
    for label,filename,trials in [('event','test_events.csv',1),
                                    ('graph','resident.csv',(resident.FULL if meta['public'] else resident.SMOKE)[0])]:
        groups=defaultdict(lambda:defaultdict(dict))
        for r in read(folder/filename):
            groups[r['matrix'],int(r['k'])][r['method']][int(r.get('trial',0))]=r
        scopes=_scopes(product(names,meta['widths']),True)
        for scope,keys in scopes.items():
            for base,cand in product(('cusparse','cusparse2'),('csr','csr4','warp_row','tile','stripe')):
                yield dict(protocol=label,**_pair(groups,keys,scope,base,cand,'device_ms',trials))


def _solvers(folder):
    info=json.loads((folder/'solve_run.json').read_text())
    raw=_read(folder/'solve_raw.csv',True,p.LS)
    diag=_read(folder/'solve_diagnostics.csv',True,p.LS)
    scopes=defaultdict(list)
    for name,s in sorted(raw):
        scopes['single' if s==1 else 'multi'].append((name,s))
        if s>1:
            scopes['system_'+name].append((name,s))
            scopes[f'rhs{s}'].append((name,s))
    pairs=[(m+':'+ls, CANDIDATE+':'+ls) for m in p.BACKENDS if m!=CANDIDATE for ls in p.LS]
    pairs+=[(m+':'+ls,m+':hybrid') for m in p.BACKENDS for ls in ('svd','qr')]
    pairs+=[('cusparse:svd','adaptive_v3:hybrid'),('adaptive_v2:svd','adaptive_v3:hybrid')]
    for scope,keys in scopes.items():
        for base,candidate in pairs:
            for metric in ('total_ms','av_ms','plan_av_ms'):
                yield _pair(raw,keys,scope,base,candidate,metric,info['rounds'])
            yield _pair(diag,keys,scope,base,candidate,'ls_ms',info['diagnostic_rounds'])


def goal(row,target):
    if not row or row['matched']!=row['eligible'] or not row['matched']:
        return '覆盖不足'
    if row['speedup']<target:
        return '未达到'
    if row['ci_low']=='' or row['ci_low']<target:
        return '点估计达到'
    return '点估计与区间下限均达到'


def summarize(folder):
    folder=Path(folder)
    meta=json.loads((folder/'test_run.json').read_text())
    names=[r['matrix'] for r in read(folder/'test_matrices.csv')]
    ops=list(_ops(folder,meta,names))
    sv=list(_solvers(folder))
    dv=list(_devices(folder,meta,names))
    for name,rows in [('operators',ops),('solvers',sv),('device',dv)]:
        _write(folder/f'round3_{name}.csv',rows)
    operator={(r['scope'],r['baseline'],r['candidate'],r['metric']):r for r in ops}
    def op(base,cand=CANDIDATE,scope='multi',metric='total_ms'):
        return operator.get((scope,base,cand,metric))
    device={(r['protocol'],r['candidate']):r for r in dv
            if r['scope']=='multi' and r['baseline']=='cusparse'}
    sol={(r['baseline'],r['candidate'],r['metric']):r for r in sv if r['scope']=='multi'}
    raw=read(folder/'solve_raw.csv')
    smoke=not meta['public']
    lines=['# 第三轮 GPU SpMM 与斜投影', '',
           '**只用于试跑，不作达标判断。**' if smoke else meta['device']['device'], '',
           '加速比为对照耗时除以候选耗时，大于 1 表示候选更快。主表仅含多列，含计划、上传与实际 N 次调用。按组取各方法中位数，再对速度比取等权几何平均。', '',
           '## 目标与实测', '',
           '| 目标 | 候选与对照（前者为候选） | 匹配 | 含准备加速及 95% 区间 | 判断 |',
           '|---|---|---:|---:|---|']
    for title,c,b,t in [('自研核 1.5×','tile','cusparse',KERNEL_GOAL),
                        ('自研核 1.5×','stripe','cusparse',KERNEL_GOAL),
                        ('调度贡献 2×',CANDIDATE,'width_v3',SCHEDULER_GOAL),
                        ('相对原列宽规则 2×',CANDIDATE,'width_only',SCHEDULER_GOAL),
                        ('整体对库 2×',CANDIDATE,'cusparse',SCHEDULER_GOAL)]:
        r=op(b,c)
        verdict='试跑' if smoke else goal(r,t)
        lines.append(f'| {title} | {c} 对 {b} | {_coverage(r)} | {_format(r,True)} | {verdict} |')
    lines += ['', 'width_v3 与 V3 享有相同的候选核、上传流程和校准记录。它只按列数选核，budget_v3 再加入复用次数。width_only 延续旧实现，包含工程差异。对库的总收益不能归为调度贡献。', '',
              '## 固定方案相对默认 cuSPARSE', '',
              '| 候选 | 含准备 | 含准备对打包版库 | 调用段 | 热调用事件 | 常驻图回放及区间 | 图匹配 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for m in ('csr','csr4','warp_row','tile','stripe'):
        graph=device.get(('graph',m))
        lines.append(f"| {m} | {_format(op('cusparse',m))} | {_format(op('packed_cusparse',m))} | {_format(op('cusparse',m,metric='call_ms'))} | "
                     f"{_format(device.get(('event',m)))} | {_format(graph,True)} | {_coverage(graph)} |")
    lines += ['', '打包版库与新核共用一次上传，其他列对照原默认库。热调用事件仍含分配和主机发射间隙。图回放固定 A、B、C 地址，含图执行和缓存影响。两者都不能替代含准备总时间。', '',
              '## 自适应方法的多列对照', '',
              '| 对照 | 匹配 | 胜 | 全部及区间 | 原输入 | 新输入及区间 | 公开 | N=1 | N=8 | N=32 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m in ('width_v3','budget_v3','v3_no_new','width_only','adaptive_v2',*p.FIXED):
        r=op(m)
        if r:
            values=' | '.join(_format(op(m,scope=scope),scope in ('multi','new'))
                              for scope in ('multi','previous','new','public','N1','N8','N32'))
            lines.append(f"| {m} | {_coverage(r)} | {r['wins']} | {values} |")
    counts=Counter(r['chosen'] for r in read(folder/'test_raw.csv')
                   if r['method']==CANDIDATE and int(r['k'])>1)
    lines+=['','实际路由按重复轮次计为 '+ '、'.join(f'{k} {v} 次' for k,v in sorted(counts.items()))+'。','',
            '## 选核还剩多少提升空间','',*audit(folder,meta),'',
            '## 多右端项斜投影','',
            '| 对照 | 候选 | 匹配 | AV | 计划与 AV | 最小二乘诊断 | 完整求解及区间 | 步数变化组数 |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for a,b in [('cusparse:svd','adaptive_v3:hybrid'),('adaptive_v2:svd','adaptive_v3:hybrid'),
                ('cusparse:svd','adaptive_v3:svd'),('cusparse:qr','adaptive_v3:qr'),
                ('cusparse:hybrid','adaptive_v3:hybrid'),('width_v3:hybrid','adaptive_v3:hybrid'),
                ('cusparse:svd','cusparse:hybrid'),('adaptive_v3:svd','adaptive_v3:hybrid'),
                ('adaptive_v3:qr','adaptive_v3:hybrid')]:
        total=sol.get((a,b,'total_ms'))
        if total:
            cells=' | '.join(_format(sol[a,b,m],m=='total_ms')
                             for m in ('av_ms','plan_av_ms','ls_ms','total_ms'))
            lines.append(f"| {a} | {b} | {_coverage(total)} | {cells} | {total['step_changes']} |")
    g=[x for x in raw if int(x['rhs'])>1]
    lines+=['',f"多右端项正式记录中 {sum(r['ok']=='True' for r in g)}/{len(g)} 次收敛，"
            f"最大逐列真残差 {max(float(r['residual']) for r in g):.4g}，"
            f"最大相对解误差 {max(float(r['solution_rel']) for r in g):.4g}，"
            f"最小二乘回退 {sum(int(r['ls_fallbacks']) for r in g)} 次。", '',
            '固定最小二乘方式比较乘法，固定乘法比较最小二乘。两项同时变化的对照仅描述组合收益。准备与 AV 在同轮相加。诊断含额外同步，未计入正式结果。任一轮未收敛则该组不参与对应速度比。', '',
            '区间按整个矩阵或系统有放回重采样 20,000 次，种子 4060。只反映输入构成，不覆盖计时噪声，四个求解系统的外推能力有限。破折号表示无有效组。', '',
            '[算子和消融](round3_operators.csv) · [热调用和常驻图](round3_device.csv) · [求解分解](round3_solvers.csv) · [校准决策](routes.json)', '']
    (folder/'summary.md').write_text('\n'.join(lines),encoding='utf8')
