"""R5 paired results. Planned grids, including skipped cases, define denominators.

Every ratio divides the median total time of a baseline by that of a candidate
inside one (matrix, k, N) group, then takes an equal-weight geometric mean.
Intervals resample whole matrices (systems for solves) 20,000 times, seed 4060.
"""
from collections import Counter, defaultdict
import csv
from itertools import product
import json
from pathlib import Path
from statistics import geometric_mean, median

import numpy as np

from . import round5 as p, round5_design as design, schedule_v5 as sched
from .dispatch_v5 import LARGE_ROWS
from .large_inputs import NAMES as LARGE, SOURCES
from .round2_report import _estimate, _read, _write
from .round3_report import PUBLIC as PRIOR_PUBLIC, goal
from .stats import read

PUBLIC=PRIOR_PUBLIC|set(SOURCES)
V5,W5,B5,A4='adaptive_v5','width_v5','budget_v5','adaptive_v4'
LIB='cusparse'
SCHEDULES=design.SCHEDULES
FIXED_SELF=('csr','csr4','warp_row','packed_csr','packed_csr4','tile','stripe','balance','compact',
            'split','ge_crc','direct_tile','direct_compact','direct_wide','packed_wide','union4',
            'direct_vec','union2','sorted_tile','sorted_compact','sorted_wide')
UPLOADS=(('packed_csr4','csr4'),('tile','direct_tile'),('compact','direct_compact'),
         ('packed_wide','direct_wide'))
ABLATIONS=('v5_no_transfer','v5_no_wide','v5_custom','v5_oldprior')
SAME_KERNEL=UPLOADS+(('union4','union2'),('tile','compact'),('balance','compact'),
             ('split','balance'),('cusparse','packed_cusparse'),('cusparse','cusparse2'),('cusparse','spmv'),
             ('tile','sorted_tile'),('compact','sorted_compact'),('direct_wide','sorted_wide'))
TRACE=('budget','local','blended','predicted_blend','samples','kind','bucket')
MODEL_TRACE=('candidate','predicted_gain','log_time_width','overhead_ms','switched','gated')
REPLAY=('adaptive_v5','v5_initial','v5_oldprior','v5_conservative','v5_knn','v5_trees')
NEW_SCHEDULES=('v5_initial','v5_conservative','v5_knn','v5_trees')
LABELS={'v5_initial':'原计划 V5 规则','v5_conservative':'V5.1 保守收益','v5_knn':'V5.2 相似矩阵',
        'v5_trees':'V5.3 学习型预测'}


def scopes(meta,widths,counts):
    """Disjoint primary cohorts plus overlapping source, structure and size cuts."""
    out=defaultdict(list)
    for name,a in sorted(meta.items()):
        public='public' if name in PUBLIC else 'synthetic'
        tail=float(a['s5_longest'])>=256 and float(a['s5_cv'])>=1.5
        phase=a['phase']
        for k,n in product(widths,counts):
            key=(name,k,n)
            if k==1:
                out['single'].append(key)
                out['single_'+phase].append(key)
                continue
            cohort='old' if phase=='test' else 'hold5'
            wide=k in design.WIDTHS['wide']
            for tag in ('multi',cohort,public,'wide' if wide else 'base_multi',
                        'tail' if tail else 'other',f'k{k}',f'N{n}',
                        cohort+'_wide' if wide else cohort+'_base'):
                out[tag].append(key)
            if name in LARGE:
                out['large7'].append(key)
                if not tail:
                    out['large7_other'].append(key)
            if int(a['rows'])>=1000000:
                out['million'].append(key)
            if a.get('kind4'):
                out['kind_'+a['kind4']].append(key)
            out['matrix_'+name].append(key)
    return out


def pair(groups,keys,scope,base,candidate,metric,rounds,protocol='wall'):
    """Paired ratios with the R5 statistics. Identical trial numbers on both sides."""
    ratios=[];paired=[];detail=[]
    missing=failures=changed=0
    for key in keys:
        x=groups[key].get(base,{})
        y=groups[key].get(candidate,{})
        if not x or x.keys()!=y.keys() or x.keys()!=set(range(rounds)):
            missing+=1
            continue
        if not all(r.get('valid',True) for group in (x,y) for r in group.values()):
            failures+=1
            continue
        if not all(metric in r for group in (x,y) for r in group.values()):
            missing+=1
            continue
        xv,yv=([float(g[t][metric]) for t in sorted(x)] for g in (x,y))
        if not all(np.isfinite(v) and v>0 for v in xv+yv):
            missing+=1
            continue
        mx,my=median(xv),median(yv)
        ratios.append((key[0],mx/my))
        paired.append(median(a/b for a,b in zip(xv,yv)))
        detail.append((key,mx,my,mx/my,sum(a>b for a,b in zip(xv,yv))))
        changed+=any(x[t].get('steps')!=y[t].get('steps') for t in x)
    gm,lo,hi=_estimate(ratios)
    values=[d[3] for d in detail]
    return dict(scope=scope,baseline=base,candidate=candidate,metric=metric,protocol=protocol,
                eligible=len(keys),matched=len(ratios),missing=missing,failed=failures,
                matrices=len({m for m,_ in ratios}),step_changes=changed,
                speedup=gm,ci_low=lo,ci_high=hi,
                paired_median_gm=float(np.exp(np.log(paired).mean())) if paired else '',
                wins=sum(v>1 for v in values),wins_5pct=sum(v>1.05 for v in values),
                losses_5pct=sum(v<1/1.05 for v in values),reach_1_5=sum(v>=1.5 for v in values),
                reach_2=sum(v>=2 for v in values),
                sum_ratio=sum(d[1] for d in detail)/sum(d[2] for d in detail) if detail else '',
                saved_ms=sum(d[1]-d[2] for d in detail) if detail else '',
                median_ratio=median(values) if values else '',
                iqr_ratio=float(np.subtract(*np.percentile(values,[75,25]))) if values else '',
                worst=min(values) if values else '',best=max(values) if values else '',
                majority_7of9=sum(d[4]>=7 for d in detail) if rounds==9 else '',
                worst_case=min(detail,key=lambda d:d[3])[0][0] if detail else '')


def _load(folder):
    """Timings of the evaluation rectangles, keyed by (matrix, k, N)."""
    data=defaultdict(lambda:defaultdict(dict))
    meta={}
    rounds=None
    for phase in design.TEST:
        for block in ('base','wide'):
            info=json.loads((folder/f'{phase}_{block}_run.json').read_text())
            if rounds is not None and rounds!=info['rounds']:
                raise ValueError('inconsistent operator trial counts')
            rounds=info['rounds']
            for a in read(folder/f'{phase}_{block}_matrices.csv'):
                meta[a['matrix']]=dict(a,phase=phase)
            with (folder/f'{phase}_{block}_raw.csv').open(encoding='utf8',newline='') as src:
                for row in csv.DictReader(src):
                    key=row['matrix'],int(row['k']),int(row['N'])
                    trial=int(row['trial'])
                    g=data[key][row['method']]
                    if trial in g or not 0<=trial<rounds:
                        raise ValueError('invalid or repeated operator trial')
                    g[trial]={k:row[k] for k in ('chosen','total_ms','prepare_ms','call_ms')}
    return data,meta,rounds


def _routes(case,method,rounds):
    g=case.get(method,{})
    if g.keys()!=set(range(rounds)):
        return ''
    return '+'.join(sorted({r['chosen'] for r in g.values()}))


def _scan_needed(table,k,n):
    """Whether the schedule extracts features at this width and horizon."""
    return table.needs_scan(k,n) if isinstance(table,sched.Model) else table.scan[k][n]


def _cost(case,method,rounds,ids=None):
    if not method:
        return None
    ids=range(rounds) if ids is None else ids
    g=case.get(method,{})
    if g.keys()!=set(range(rounds)):
        return None
    return median(float(g[t]['total_ms']) for t in ids)


def _oracle(case,k,rounds):
    """Compare eligible fixed paths. Both numerator and denominator use held trials."""
    pools={'old':design.V4,'ext':design.candidates(k)}
    refs={'lib':LIB,'width':W5,'v5':V5}
    times={m:_cost(case,m,rounds) for m in (*pools['ext'],*refs.values())}
    row={'lib_ms':times[LIB] if times[LIB] is not None else ''}
    for label,pool in pools.items():
        eligible=[m for m in pool if times[m] is not None]
        pick=min(eligible,key=times.get) if eligible else ''
        row['best_'+label]=pick
        row['crossfit_'+label]=''
        for prefix,ref in refs.items():
            row[f'{prefix}_over_best_{label}']=times[ref]/times[pick] if pick and times[ref] else ''
            row[f'{prefix}_over_crossfit_{label}']=''
    row['best_old_over_best_ext']=''
    row['complete_pool']=all(times[m] is not None for m in pools['ext'])
    if not row['complete_pool']:
        return row
    row['best_old_over_best_ext']=times[row['best_old']]/times[row['best_ext']]
    if rounds>=3:
        for label,pool in pools.items():
            chosen=[]
            ratios=defaultdict(list)
            for fold in range(3):
                fit=[t for t in range(rounds) if t%3!=fold]
                held=[t for t in range(rounds) if t%3==fold]
                pick=min(pool,key=lambda m:_cost(case,m,rounds,fit))
                chosen.append(pick)
                cost=_cost(case,pick,rounds,held)
                for prefix,ref in refs.items():
                    if times[ref] is not None:
                        ratios[prefix].append(_cost(case,ref,rounds,held)/cost)
            row['crossfit_'+label]='+'.join(chosen)
            for prefix,values in ratios.items():
                row[f'{prefix}_over_crossfit_{label}']=geometric_mean(values)
    return row


def selection(data,meta,rounds,tables,keys):
    """One row per planned evaluation group: actual routes, frozen-table replay,
    the post-hoc best of both pools and the three-fold check."""
    rows=[]
    for key in keys:
        name,k,n=key
        case=data[key]
        row=dict(matrix=name,phase=meta[name]['phase'],k=k,N=n,rows=int(meta[name]['rows']),
                 nnz=int(meta[name]['nnz']),kind4=meta[name].get('kind4',''),scan_ms=meta[name].get('scan_ms',''))
        for m in SCHEDULES:
            row[m]=_routes(case,m,rounds)
            cost=_cost(case,m,rounds)
            row[m+'_ms']=cost if cost is not None else ''
        for mode in REPLAY:
            trace={}
            row[mode+'_replay']=tables[mode].entry(meta[name],k,n,mode,trace)
            for field in (MODEL_TRACE if isinstance(tables[mode],sched.Model) else TRACE):
                row[mode+'_'+field]=trace.get(field,'')
        trace={}
        tables['simple_v5'].entry(meta[name],k,n,'simple_v5',trace)
        row['simple_v5_replay']=trace.get('final','')
        row['scan_needed']=_scan_needed(tables[V5],k,n)
        row['initial_scan_needed']=_scan_needed(tables['v5_initial'],k,n)
        row.update(_oracle(case,k,rounds))
        rows.append(row)
    return rows


def _space(rows):
    """Candidate-space check on common complete groups, same reference numerator."""
    out=[]
    for scope,subset in (('multi',[r for r in rows if r['k']>1]),
                         ('wide',[r for r in rows if r['k'] in design.WIDTHS['wide']]),
                         ('base_multi',[r for r in rows if 1<r['k']<64])):
        for field,label in (('best','同一样本逐组最快'),('crossfit','试验编号模 3 三折留出')):
            refs=('lib','width','v5')
            fields=[f'{ref}_over_{field}_{pool}' for ref in refs for pool in ('old','ext')]
            common=[r for r in subset if r['complete_pool'] and all(r[f]!='' for f in fields)]
            if not common:
                continue
            values=[(r['matrix'],r[f'lib_over_{field}_ext']/r[f'lib_over_{field}_old']) for r in common]
            gm,lo,hi=_estimate(values)
            result=dict(scope=scope,check=label,protocol=field,eligible=len(subset),common_groups=len(common),
                        extended_over_old=gm,ci_low=lo,ci_high=hi,
                        improved_5pct=sum(v>1.05 for _,v in values),worse_5pct=sum(v<1/1.05 for _,v in values))
            for ref in refs:
                speed,low,high=_estimate([(r['matrix'],r[f'{ref}_over_{field}_ext']) for r in common])
                result[ref+'_over_selected_ext']=speed
                result[ref+'_ci_low']=low
                result[ref+'_ci_high']=high
            out.append(result)
    return out


def _events(folder,plan):
    """Warm-call CUDA-event comparisons, one observation per (matrix, k)."""
    events=defaultdict(lambda:defaultdict(dict))
    for phase in design.TEST:
        for block in ('base','wide'):
            path=folder/f'{phase}_{block}_events.csv'
            if path.exists():
                for r in read(path):
                    g=events[r['matrix'],int(r['k'])][r['method']]
                    if g:
                        raise ValueError('repeated event record')
                    g[0]=r
    out=[]
    for scope,tags in plan.items():
        if scope.startswith('single'):
            continue
        keys=sorted({(name,k) for name,k,_ in tags})
        for base,cand in product(('cusparse','packed_cusparse'),FIXED_SELF+('cusparse2','spmv')):
            r=pair(events,keys,scope,base,cand,'device_ms',1,'event')
            if r['matched']:
                out.append(r)
    return out


def _transfer(folder):
    path=folder/'transfer_diagnostics.csv'
    if not path.exists():
        return []
    spec=json.loads((folder/'transfer_run.json').read_text())
    count=max(spec['counts'])
    rounds=spec['rounds']
    groups=defaultdict(list)
    for r in read(path):
        if not r['reason']:
            groups[r['matrix'],int(r['k']),r['kernel'],r['upload'],int(r['N'])].append(r)
    out=[]
    for m,k,kernel in sorted({key[:3] for key in groups}):
        one={u:groups.get((m,k,kernel,u,1),[]) for u in ('direct','packed')}
        many={u:groups.get((m,k,kernel,u,count),[]) for u in ('direct','packed')}
        if any(len(g)!=rounds or {int(r['trial']) for r in g}!=set(range(rounds))
               for g in (*one.values(),*many.values())):
            continue
        med=lambda rs,f:median(float(r[f]) for r in rs)
        observed={n:med(g['packed'],'total_ms')/med(g['direct'],'total_ms')
                  for n,g in ((1,one),(count,many))}
        pd,pp=med(one['direct'],'prepare_ms'),med(one['packed'],'prepare_ms')
        cd,cp=med(many['direct'],'call_ms'),med(many['packed'],'call_ms')
        if cd>cp and pp>pd:
            kind,critical='direct_below_crossover',(pp-pd)/(cd-cp)
        elif pp>=pd and cp>=cd:
            kind,critical='direct_dominates',''
        elif pd>=pp and cd>=cp:
            kind,critical='packed_dominates',''
        else:
            kind,critical='crossover',''
        out.append(dict(matrix=m,k=k,kernel=kernel,direct=one['direct'][0]['method'],
                        packed=one['packed'][0]['method'],max_reuse=count,
                        direct_prepare_ms=pd,packed_prepare_ms=pp,prepare_ratio=pp/pd,
                        direct_call_ms=cd,packed_call_ms=cp,call_ratio=cp/cd,
                        critical_reuse=critical,model_relation=kind,
                        first_total_ratio=observed[1],last_total_ratio=observed[count],
                        direct_faster_at='+'.join(str(n) for n,v in observed.items() if v>1) or 'none',
                        model_direct_faster_at='+'.join(str(n) for n in sorted({int(x['N']) for x in one['direct']+many['direct']})
                                                 if pp+n*cp>pd+n*cd) or 'none',
                        direct_static_prepare_ms=med(one['direct'],'equal_prepare_ms'),
                        packed_query_prepare_ms=med(one['packed'],'equal_prepare_ms'),
                        query_ms=med(one['direct'],'query_ms'),select_ms=med(one['direct'],'select_ms'),
                        direct_alloc_pack_enqueue_wait_ms=' / '.join(f"{med(one['direct'],f):.3f}" for f in ('alloc_ms','pack_ms','enqueue_ms','wait_ms')),
                        packed_alloc_pack_enqueue_wait_ms=' / '.join(f"{med(one['packed'],f):.3f}" for f in ('alloc_ms','pack_ms','enqueue_ms','wait_ms')),
                        direct_transfer_event_ms=med(one['direct'],'transfer_ms'),
                        packed_transfer_event_ms=med(one['packed'],'transfer_ms'),
                        direct_replay_ms=med(one['direct'],'replay_ms'),packed_replay_ms=med(one['packed'],'replay_ms'),
                        direct_resident_ms=med(many['direct'],'resident_ms'),packed_resident_ms=med(many['packed'],'resident_ms')))
    return out


def _solve_index(rows):
    """Do not infer measurement source from the trial count, even on smoke runs."""
    index={}
    for row in rows:
        key=tuple(row[f] for f in ('source','trials','scope','baseline','candidate','metric'))
        if key in index:
            raise ValueError(f'duplicate solver summary: {key}')
        index[key]=row
    return index


def _solve(folder):
    info=json.loads((folder/'solve_run.json').read_text(encoding='utf8'))
    raw=_read(folder/'solve_raw.csv',True,design.LS)
    diag=_read(folder/'solve_diagnostics.csv',True,design.LS)
    methods=set(info['methods'])
    scopes=defaultdict(list)
    for name,s in product(sorted(info['matrices']),info['widths']):
        if s==1:
            scopes['single'].append((name,s))
            continue
        family='irregular' if name=='solve5_irregular' else 'big' if name==p.BIG_SYSTEM else 'legacy'
        for tag in ('multi',family,f'rhs{s}','system_'+name):
            scopes[tag].append((name,s))
    pairs=[(c+':'+m,b+':'+m) for c,b in product(('cusparse',A4,W5,V5),('cusparse',A4,W5,V5))
           for m in design.LS if c!=b]
    pairs=[(a,b) for a,b in pairs if a.startswith('cusparse') or b.startswith('cusparse')]
    pairs+=[(b+':'+m,b+':guarded') for b in ('cusparse',A4,W5,V5) for m in ('svd','hybrid')]
    pairs+=[('cusparse:svd',b+':guarded') for b in (A4,W5,V5)]
    pairs+=[(b+':guarded',V5+':guarded') for b in (A4,W5)]
    results=[]
    for scope,keys in scopes.items():
        for base,cand in pairs:
            for source,data,n,metrics in (
                    ('raw',raw,info['rounds'],('total_ms','av_ms','plan_av_ms')),
                    ('diagnostics',diag,info['diagnostic_rounds'],
                     ('ls_ms','verify_ms','prepare_ms','av_ms','pc_ms','update_ms'))):
                for field in metrics:
                    results.append(dict(pair(data,keys,scope,base,cand,field,n),source=source,trials=n))
    _solve_index(results)
    rows=[(name,s,m,r) for (name,s),case in raw.items() for m,g in case.items() for r in g.values()]
    formal=[x for x in rows if x[1]>1]
    notes=[f"正式求解共 {len(rows)} 次，其中 {sum(r['valid'] for *_,r in rows)} 次收敛。"
           f"多右端项正式求解计划 {len(scopes['multi'])*len(methods)*info['rounds']} 次，记录 {len(formal)} 次，"
           f"{sum(r['valid'] for *_,r in formal)} 次收敛。"]
    if formal:
        notes.append(f"最大逐列真残差 {max(float(r['residual']) for *_,r in formal):.3g}，"
                     f"最大相对解误差 {max(float(r['solution_rel']) for *_,r in formal):.3g}。")
        guarded=[r for _,_,m,r in formal if m.endswith(':guarded')]
        notes.append(f"guarded 路径 {sum(int(r['steps']) for r in guarded)} 步中 "
                     f"{sum(int(r['ls_fallbacks']) for r in guarded)} 步回退。")
    failures=sorted({(name,s,m) for name,s,m,r in rows if not r['valid']})
    timing=[]
    for b in ('cusparse',A4,W5,V5):
        part=[r for (name,s),case in diag.items() if s>1 for m,g in case.items()
              if m==b+':guarded' for r in g.values()]
        if part and 'pc_ms' in part[0]:
            steps=sum(int(r['steps']) for r in part)
            timing.append(dict(backend=b,records=len(part),steps=steps,
                               total_ms=median(float(r['total_ms']) for r in part),
                               prepare_ms=median(float(r['prepare_ms']) for r in part),
                               av_ms=median(float(r['av_ms']) for r in part),
                               av_per_step_ms=sum(float(r['av_ms']) for r in part)/steps,
                               pc_per_step_ms=sum(float(r['pc_ms']) for r in part)/steps,
                               update_per_step_ms=sum(float(r['update_ms']) for r in part)/steps,
                               ls_per_step_ms=sum(float(r['ls_ms']) for r in part)/steps,
                               verify_ms=median(float(r['verify_ms']) for r in part)))
    return results,''.join(notes),failures,timing


def _formats(folder):
    out=[]
    for phase in design.TEST:
        path=folder/f'{phase}_base_matrices.csv'
        if not path.exists():
            continue
        for a in read(path):
            nnz,rows=int(a['nnz']),int(a['rows'])
            for r in (4,2):
                reuse=float(a[f'union{r}_reuse'])
                u=nnz/reuse if reuse else 0
                head=((rows+r-1)//r+1+3)&~3
                out.append(dict(matrix=a['matrix'],phase=phase,rows=rows,nnz=nnz,group=r,
                                union_items=u,reuse_nnz_over_u=reuse,fill_ratio=r*u/nnz if nnz else 0.,
                                sampled_items_per_union=float(a['overlap']),
                                format_bytes=4*head+20*u,
                                csr_bytes=4*(rows+1)+8*nnz))
    return out


def _format(row,interval=False):
    if not row or not row['matched']:
        return '—'
    digits=4 if abs(row['speedup']-1)<.001 else 3
    value=f"{row['speedup']:.{digits}f}×"
    if interval and row['ci_low']!='':
        value+=f" [{row['ci_low']:.3f}, {row['ci_high']:.3f}]"
    return value


def _cover(row):
    return f"{row['matched']}/{row['eligible']}" if row else '—'


def _ci(gm,lo,hi):
    """A ratio with its interval when more than one input contributes."""
    if gm=='':
        return '—'
    return f"{gm:.3f}×"+(f" [{lo:.3f}, {hi:.3f}]" if lo!='' else '')


def _upload_rows(data,meta,rounds,keys):
    """Only supported widths enter the denominator. Keep the paired total wall clocks."""
    rows=[]
    for packed,direct in UPLOADS:
        available=[key for key in keys if key[1]>1 and
                   (direct!='direct_wide' or key[1] in design.WIDTHS['wide'])]
        for size,large in [('all',None),('large',True),('small',False)]:
            part=[key for key in available if large is None or (int(meta[key[0]]['rows'])>=LARGE_ROWS)==large]
            for n in (None,1,32):
                group=[key for key in part if n is None or key[2]==n]
                scope='upload_'+size+('' if n is None else f'_N{n}')
                if group:
                    rows.append(pair(data,group,scope,packed,direct,'total_ms',rounds))
                    if n is None:
                        rows.append(pair(data,group,scope,packed,direct,'prepare_ms',rounds))
    return rows


def _upload_text(ops,transfer):
    text=['大矩阵至少 196,608 行。打包耗时 ÷ 直传耗时，大于 1 表示直传更快。'
          '匹配数只统计双方有完整计时的组合，胜场另列。','',
          '| 直传方法 | 范围 | 准备比 | 总时间比 | 匹配 / 应测 | 直传胜场 | N=1 总时间比（胜/匹配） | N=32 总时间比（胜/匹配） |',
          '|---|---|---:|---:|---:|---:|---:|---:|']
    def cell(r):
        return f"{_format(r)}（{r['wins']}/{r['matched']}）" if r and r['matched'] else '—'
    for packed,direct in UPLOADS:
        for label,size in [('全部','all'),('大矩阵','large'),('中小矩阵','small')]:
            scope='upload_'+size
            r=ops.get((scope,packed,direct,'total_ms'))
            if not r:
                continue
            prep=ops[scope,packed,direct,'prepare_ms']
            first,last=(ops.get((scope+suffix,packed,direct,'total_ms')) for suffix in ('_N1','_N32'))
            text.append(f"| {direct} | {label} | {_format(prep)} | {_format(r)} | {_cover(r)} | "
                        f"{r['wins']} | {cell(first)} | {cell(last)} |")
    ends=[r for r in transfer if r['max_reuse']==32]
    if ends:
        first=sum(r['first_total_ratio']>1 for r in ends)
        last=sum(r['last_total_ratio']>1 for r in ends)
        lost=sum(r['first_total_ratio']>1 and r['last_total_ratio']<1 for r in ends)
        text+=['',f'独立上传诊断按每组实测总时间中位数比较。直传在 N=1 胜 {first}/{len(ends)}，'
               f'N=32 胜 {last}/{len(ends)}，首用胜而 32 次负 {lost} 组。'
               '模型交点仅由准备与单次调用估算，不参与胜负统计。']
    return text


def _space_text(space):
    text=['| 候选空间检查 | 共同 / 应测 | 旧池 ÷ 扩展池 | 默认库 ÷ 扩展池 | 仅列宽 ÷ 扩展池 | 冻结 V5 ÷ 扩展池 |',
          '|---|---:|---:|---:|---:|---:|']
    for r in space:
        ratios=' | '.join(_ci(r[x+'_over_selected_ext'],r[x+'_ci_low'],r[x+'_ci_high'])
                          for x in ('lib','width','v5'))
        text.append(f"| {r['scope']}，{r['check']} | {r['common_groups']}/{r['eligible']} | "
                    f"{_ci(r['extended_over_old'],r['ci_low'],r['ci_high'])} | {ratios} |")
    text+=['','三折按试验编号模 3 留出，用其余轮次选核，分子与分母均在同一留出折上取中位时间。'
            '这些是同一输入的事后诊断，不含在线探索成本。']
    return text


def _schedule_text(ops):
    text=['| 方法 | 仅列宽耗时 ÷ 方法耗时 | 方法耗时 ÷ 冻结 V5 耗时 |',
          '|---|---:|---:|']
    for model in (V5,*NEW_SCHEDULES):
        score=_format(ops.get(('multi',W5,model,'total_ms')),True)
        relative=_format(ops.get(('multi',model,V5,'total_ms')),True)
        text.append(f"| {model} | {score} | {relative} |")
    text+=['','左侧比值大于 1 表示该方法快于仅列宽，右侧比值大于 1 表示冻结 V5 快于该方法。'
           '以下消融以原规则 v5_initial 为对照。去除直传时也去除了排序路径，'
           '无法从该对照单独归因于某个核或冻结模型的特征。','',
           '| 原规则消融 | 初版耗时 ÷ 消融耗时 |','|---|---:|']
    for ab in ABLATIONS:
        text.append(f"| {ab} | {_format(ops.get(('multi','v5_initial',ab,'total_ms')),True)} |")
    return text


def summarize(folder,smoke=False):
    """Generate the CSV evidence and the Chinese summary of one R5 campaign."""
    folder=Path(folder)
    data,meta,rounds=_load(folder)
    tables,_=p.plans(folder)
    widths=sorted({k for _,k,_ in data})
    counts=sorted({n for _,_,n in data})
    plan=scopes(meta,widths,counts)
    keys=sorted({key for tags in plan.values() for key in tags})
    sel=selection(data,meta,rounds,tables,keys)
    fixed={m for case in data.values() for m in case}
    primary=[(W5,V5),(B5,V5),(A4,V5),('simple_v5',V5),(LIB,V5),(LIB,W5),('width_v4',A4),(LIB,A4)]
    for ab in (*NEW_SCHEDULES,*ABLATIONS):
        primary+=[(ab,V5),(W5,ab)]
    primary+=[('v5_initial',ab) for ab in ABLATIONS]
    pairs=primary+[(LIB,m) for m in FIXED_SELF]+[('packed_cusparse',m) for m in FIXED_SELF]+list(SAME_KERNEL)
    pairs+=[(m,V5) for m in ('balance','compact','direct_tile','direct_compact','csr4','tile')]
    ops=[]
    for scope,tags in plan.items():
        for base,cand in pairs:
            if base in fixed and cand in fixed and base!=cand:
                for field in ('total_ms','prepare_ms','call_ms'):
                    ops.append(pair(data,tags,scope,base,cand,field,rounds))
    ops.extend(_upload_rows(data,meta,rounds,plan['multi']))
    dev=_events(folder,plan)
    solve,solvenote,failures,timing=_solve(folder)
    transfer=_transfer(folder)
    space=_space(sel)
    for name,rows in [('round5_operators',ops),('round5_device',dev),('round5_solvers',solve),
                      ('selection',sel),('transfer_summary',transfer),('candidate_space',space),
                      ('round5_formats',_formats(folder)),('solve_timing',timing)]:
        if rows:
            _write(folder/(name+'.csv'),rows)
    routes=json.loads((folder/'routes.json').read_text())
    _text(folder,plan,ops,dev,solve,sel,transfer,space,meta,rounds,widths,counts,routes,solvenote,failures,timing,smoke)


def _text(folder,plan,ops,dev,solve,sel,transfer,space,meta,rounds,widths,counts,routes,solvenote,failures,timing,smoke):
    op={(r['scope'],r['baseline'],r['candidate'],r['metric']):r for r in ops}
    sv=_solve_index(solve)
    solve_rounds=json.loads((folder/'solve_run.json').read_text())['rounds']
    device=json.loads((folder/'test_base_run.json').read_text())['device']['device']
    formal=not smoke
    multi=[r for r in sel if r['k']>1]
    skips={}
    for phase in (*design.TEST,*design.CAL):
        for block in ('base','wide'):
            path=folder/f'{phase}_{block}_skipped.json'
            if path.exists():
                count=len(json.loads(path.read_text()))
                if count:
                    skips[phase+'_'+block]=count
    def get(b,c,scope='multi',metric='total_ms'):
        return op.get((scope,b,c,metric))
    def verdict(r,target):
        return goal(r,target) if formal else '试跑'
    def picks(schedule,rows=None):
        count=Counter(r[schedule] for r in (multi if rows is None else rows) if r[schedule])
        return '、'.join(f'{k} {v}' for k,v in count.most_common()) or '无完整记录'
    def split(base):
        """base over V5, separately for groups that keep and that switch the path."""
        out=[]
        rows=[r for r in multi if r[base+'_ms']!='' and r[V5+'_ms']!='']
        for label,part in (('路径相同',[r for r in rows if r[base]==r[V5]]),
                           ('换路径',[r for r in rows if r[base]!=r[V5]])):
            if part:
                gm,lo,hi=_estimate([(r['matrix'],r[base+'_ms']/r[V5+'_ms']) for r in part])
                out.append(f"{label} {len(part)} 组 {_ci(gm,lo,hi)}")
        return '；'.join(out) or '—'
    text=['# 第五轮 SpMM 与多右端项斜投影','',device if formal else '流程试跑，结果不用于判断 GPU 目标。','',
          f"算子 {rounds} 轮。评估输入 {len(meta)} 个，多列 {len(multi)} 组，单列 {len(sel)-len(multi)} 组；"
          f"列宽 {widths}，复用 {counts}。",'',
          '加速比为对照耗时除以候选耗时：每组先取各方法的中位耗时再相除，跨组等权几何平均。'
          '主指标包含准备、上传与 N 次调用。95% 区间按整矩阵（求解按系统）重采样 20,000 次，种子 4060。','',
          '## 1　固定自研核对默认 cuSPARSE（目标 1.5×）','',
          '| 固定核 | 全部多列 | 原测试集 | 留出集 | 基本列宽 | 宽列 64、128 | 单列 | 对上传对齐库 | 达 1.5× / 2×（多列） |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    seen={(r['baseline'],r['candidate']) for r in ops}
    for m in FIXED_SELF:
        if (LIB,m) not in seen:
            continue
        cells=[_format(get(LIB,m,s),s=='multi') for s in ('multi','old','hold5','base_multi','wide','single')]
        r=get(LIB,m)
        text.append(f"| {m} | "+' | '.join(cells)+f" | {_format(get('packed_cusparse',m))} | {r['reach_1_5']} / {r['reach_2']}（{r['matched']}） |")
    text+=['','区间只给全部多列范围。上传对齐库指同一 cuSPARSE 调用配打包上传（packed_cusparse）。'
           '宽列专用核只在 64、128 列有记录，不代表全宽结果。','',
           '## 2　V5 调度（对同池列宽策略目标 2×）','',
           '| 对照 | 全部多列及区间 | 原测试集 | 留出集 | 基本列宽 | 宽列 | 单列 | 判断 |',
           '|---|---:|---:|---:|---:|---:|---:|---|']
    for b,label,target in ((W5,'仅列宽 width_v5',2.),(B5,'列宽加复用 budget_v5',None),(A4,'同场 V4',None),
                           ('simple_v5','简单三分支',None),(LIB,'默认 cuSPARSE',2.)):
        r=get(b,V5)
        cells=[_format(get(b,V5,s)) for s in ('old','hold5','base_multi','wide','single')]
        text.append(f"| {label} | {_format(r,True)} | "+' | '.join(cells)+f" | {verdict(r,target) if target else ''} |")
    r=get(W5,V5)
    if r and r['matched']:
        text+=['',f"多列匹配 {r['matched']} 组：胜 {r['wins']}，超过 1.05× {r['wins_5pct']}，低于 1/1.05 {r['losses_5pct']}，"
               f"达到 1.5× {r['reach_1_5']}，达到 2× {r['reach_2']}；同轮至少 7/9 次更快 "
               f"{r['majority_7of9'] if r['majority_7of9']!='' else '—'} 组；"
               f"中位总时间之和的比值 {r['sum_ratio']:.3f}×，合计节省 {r['saved_ms']:.0f} ms。"]
    text+=['',f"V5 多列入选路径：{picks(V5)}。",f"width_v5：{picks(W5)}。",f"budget_v5：{picks(B5)}。",
           f"adaptive_v4：{picks(A4)}；simple_v5：{picks('simple_v5')}。"]
    family=routes.get('schedule',{}).get('family','')
    text+=['',f"adaptive_v5 冻结为 {family or '未记录'}：根据校准数据的嵌套整矩阵留一得分和保守优先规则选择，"
           "正式测试集和留出集未参与。sorted_* 为第一阶段审计后补充的首列序路径，v5_initial 保留原计划规则。",'',
           '| 对照对 V5 | 路径拆分 |','|---|---|']
    for b in (W5,B5,A4,'simple_v5'):
        text.append(f"| {b} | {split(b)} |")
    text+=['','## 3　消融与候选空间','',*_schedule_text(op),'',
           '| 调度方法 | 多列入选路径 |','|---|---|']
    for method in (*NEW_SCHEDULES,*ABLATIONS):
        text.append(f"| {method} | {picks(method)} |")
    nested=routes.get('schedule',{})
    if nested.get('family'):
        text+=['','| 调度族 | 校准嵌套留一：全部组几何平均 | 多列组 | 对数均值减一个标准误 | 冻结参数 |',
               '|---|---:|---:|---:|---|']
        for f in sched.FAMILIES:
            e=nested.get(f,{})
            if e.get('all'):
                text.append(f"| {f}（{LABELS[f]}） | {e['all']['geomean']:.3f}× | {e['multi']['geomean']:.3f}× | "
                            f"{nested['lcb'][f]:+.4f} | {e['parameters']} |")
        text+=['',f"校准留一是含特征提取与预测开销估计的离线重放。嵌套外层留出 {len(nested['nested_parameters'][sched.FAMILIES[0]])} 个单元（同种子配对矩阵同时留出）。"]
    lib=sum(r[V5]==('packed_cusparse') for r in multi)
    custom=sum(r['v5_custom']=='packed_cusparse' for r in multi)
    text+=['',f"完整 V5 在 {len(multi)} 个多列组中选库 {lib} 次，原规则消融 v5_custom 为 {custom} 次。"
           f"同场 V4 对同池列宽 width_v4 为 {_format(get('width_v4',A4),True)}（第四轮为 1.048×）。"
           "V4 按原 20 个校准输入和原 10 条路径从本次两个列宽分块的计时重建。",'',
           *_space_text(space),'','## 4　直接上传与首用退化','',*_upload_text(op,transfer)]
    query=[r['query_ms'] for r in transfer if r['query_ms']!='']
    equal=[(r['direct_prepare_ms'],r['direct_static_prepare_ms']) for r in transfer
           if r['direct_static_prepare_ms']!='' and r['direct_static_prepare_ms']==r['direct_static_prepare_ms']]
    if query and equal:
        text.append(f"直接路径的预算查询耗时中位数 {median(query):.3f} ms；同一路径改用静态预算后，"
                    f"准备时间中位数由 {median(x for x,_ in equal):.3f} ms 变为 {median(y for _,y in equal):.3f} ms"
                    f"（{len(equal)} 组）。分段为 CPU 墙钟的分配、主机打包、提交和等待，传输为事件区间，与打包重叠，不能相加。")
    text+=['','## 5　多右端项求解','',solvenote,'',
           f'下表统一使用 solve_raw.csv 每组 {solve_rounds} 轮正式计时。诊断分时独立汇总。','',
           '| 对照 → 候选 | 范围 | 完整匹配 | AV | 计划加 AV | 完整求解及区间 | 步数变化组 |',
           '|---|---|---:|---:|---:|---:|---:|']
    comparisons=(('cusparse:svd',V5+':guarded'),('cusparse:guarded',V5+':guarded'),('cusparse:svd',A4+':guarded'),
                 ('width_v5:guarded',V5+':guarded'),('adaptive_v4:guarded',V5+':guarded'),
                 (V5+':svd',V5+':guarded'),(V5+':hybrid',V5+':guarded'),('cusparse:svd','cusparse:guarded'))
    for scope,label in (('multi','多右端项'),('single','单右端项'),('legacy','原四个系统'),('big','20 万行系统'),
                        ('irregular','新增非规则系统')):
        for a,b in comparisons:
            if scope not in ('multi','single') and (a,b) not in (('cusparse:svd',V5+':guarded'),('cusparse:guarded',V5+':guarded')):
                continue
            r=sv.get(('raw',solve_rounds,scope,a,b,'total_ms'))
            if r:
                cells=' | '.join(_format(sv['raw',solve_rounds,scope,a,b,m],m=='total_ms') for m in ('av_ms','plan_av_ms','total_ms'))
                text.append(f"| {a} → {b} | {label} | {_cover(r)} | {cells} | {r['step_changes']} |")
    text+=['',f"未收敛或残差超限的求解记录：{len(failures)} 个（矩阵, 右端数, 方法），"
           "对应组合已退出速度比统计。分时与残差见 round5_solvers.csv、solve_timing.csv 和 solve_diagnostics.csv。"]
    if timing:
        text+=['','| 后端（guarded，多右端项诊断轮） | 记录 | 完整时间中位数 | 预条件/步 | FP64 更新/步 | 最小二乘/步 | 残差复核 |',
               '|---|---:|---:|---:|---:|---:|---:|']
        for r in timing:
            text.append(f"| {r['backend']} | {r['records']} | {r['total_ms']:.1f} ms | {r['pc_per_step_ms']:.3f} ms | "
                        f"{r['update_per_step_ms']:.3f} ms | {r['ls_per_step_ms']:.3f} ms | {r['verify_ms']:.1f} ms |")
        text+=['','诊断轮含额外同步，只用于分解，不与正式时间混用。']
    text+=['','## 6　重点复核、退化与跳过','',
           '| 输入 | 列宽 | 复用 | V5 路径 | V5 对 width_v5 | V5 对默认库 | 同场 V4 对 width_v5 |',
           '|---|---:|---:|---|---:|---:|---:|']
    watch=[(n,k,n_) for n in ('block256k','poisson1m','fanout8192') for k,n_ in ((16,1),(32,32),(64,32))]
    watch+=[(n,128,n_) for n in sorted(meta) if int(meta[n]['rows'])>=LARGE_ROWS for n_ in counts]
    index={(r['matrix'],r['k'],r['N']):r for r in sel}
    for name,k,n in watch:
        r=index.get((name,k,n))
        if not r or r[V5+'_ms']=='':
            continue
        def ratio(a,b):
            return f"{a/b:.3f}×" if a and b else '—'
        v4=ratio(r['width_v4_ms'],r['adaptive_v4_ms']) if r['adaptive_v4_ms']!='' else '—'
        text.append(f"| {name} | {k} | {n} | {r[V5]} | {ratio(r[W5+'_ms'],r[V5+'_ms'])} | "
                    f"{ratio(r['lib_ms'],r[V5+'_ms'])} | {v4} |")
    stress=read(folder/'rank_stress.csv') if (folder/'rank_stress.csv').exists() else []
    odd=[r for r in stress if int(r['rank'])!=int(r['rank_reference']) or float(r['projection_error'])>=1e-4
         or float(r['orthogonality'])>=1e-5]
    duplicates=sum(r['construction']=='duplicate_last' and int(r['rank'])!=15 for r in stress)
    steps=sum(len(read(folder/('projection_'+x+'.csv'))) for x in p.LS
              if (folder/('projection_'+x+'.csv')).exists())
    text+=['',f"秩压力测试 {len(stress)} 项，其中秩判定与同阈值 FP64 参考不一致或数值超阈值的 {len(odd)} 项，"
           f"重复方向被标为满秩的 {duplicates} 项；单步投影校验 {steps} 项。",'',
           f"各阶段跳过的（矩阵, 列宽, 方法）数：{skips or '无'}。"]
    regress=sorted((r for r in ops if r['metric']=='total_ms' and r['speedup']!='' and r['speedup']<1
                    and (r['candidate']==V5 or r['baseline']==V5)),key=lambda r:r['speedup'])
    if regress:
        text+=['','| 范围 | 对照 → 候选 | 加速比 | 退化超 5% 组数 | 最慢输入 |','|---|---|---:|---:|---|']
        for r in regress[:12]:
            text.append(f"| {r['scope']} | {r['baseline']} → {r['candidate']} | {r['speedup']:.3f}× | {r['losses_5pct']} | {r['worst_case']} |")
        text+=['',f"共 {len(regress)} 个（范围 × 对照）组合的点估计低于 1，全部见 round5_operators.csv。"]
    r=get(W5,V5)
    if r and r['saved_ms']!='' and r['matched'] and r['saved_ms']>0:
        per=r['saved_ms']/r['matched']
        text+=['',f"校准阶段墙钟 {routes['calibration_wall_seconds']:.0f} s（routes.json）。摊销示例：按多列组平均节省 "
               f"{per:.2f} ms 计，需要约 {max(1,int(routes['calibration_wall_seconds']*1000/max(per,1e-9))):,} 个这样的组"
               f"才能抵消一次校准。"]
    state=json.loads((folder/'gpu_state.json').read_text()) if (folder/'gpu_state.json').exists() else []
    copies=[r['copy_gib_s'] for r in state if 'copy_gib_s' in r]
    if copies:
        text+=['','### 机器状态采样','',
               '| 矩形 | 时刻 | SM 时钟 MHz | 显存时钟 MHz | 温度 °C | 功耗 / 上限 W | 节流原因 | 设备拷贝 GiB/s |',
               '|---|---|---:|---:|---:|---|---|---:|']
        for r in state:
            copy=f"{r['copy_gib_s']:.1f}" if 'copy_gib_s' in r else '—'
            text.append(f"| {r['rectangle']} | {r['moment']} | {r.get('sm_mhz') or '—'} | {r.get('memory_mhz') or '—'} | "
                        f"{r.get('temperature_c') or '—'} | {r.get('power_w') or '—'} / {r.get('power_limit_w') or '—'} | "
                        f"{r.get('throttle_reasons') or '—'} | {copy} |")
        text+=['',f"采样在各矩形前后和求解、诊断结束时的计时之外进行，nvidia-smi 字段为瞬时读数；设备拷贝带宽为 64 MiB "
               f"单次拷贝 5 次的中位数（读加写），本轮范围 {min(copies):.1f}–{max(copies):.1f} GiB/s。开发阶段的校准重测出现过"
               "同一计算核在两次会话间相差 25–35% 而时钟、温度读数不变的情况，因此这些采样只描述运行环境，不用于修正任何计时。"]
    text+=['',f"冻结表 SHA-256 {routes['sha256']}。",'',
           '[算子与消融](round5_operators.csv) · [热调用事件](round5_device.csv) · [逐组选核](selection.csv) · '
           '[求解分解](round5_solvers.csv) · [上传诊断](transfer_summary.csv) · [候选空间](candidate_space.csv) · '
           '[并集格式](round5_formats.csv) · [秩压力](rank_stress.csv)','']
    (folder/'summary.md').write_text('\n'.join(text),encoding='utf8')
