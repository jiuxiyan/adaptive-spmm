"""R7 evidence tables and the Chinese summary of one campaign.

The fixed reference G7, the endpoints and the headroom come from
round7_score. No policy is tuned here. The tables come from the raw and
median records of the run, from the frozen tables replayed on the exported
features, and from round7_solver.compare for the complete solve. The k=128
stress block and the 27-round jitter diagnostic are listed separately and
never enter a main table.
"""
from collections import defaultdict
import csv
import json
from math import log
from pathlib import Path

import numpy as np

from . import dispatch_v6 as d6, dispatch_v7 as d7
from . import round7 as p, round7_calibration as cal, round7_design as design, round7_score as score
from . import round7_solver as solver
from .round6_score import paired as _paired
from .experiment import write_rows
from .stats import read

C,W,V='cusparse','width_v7','adaptive_v7'
OLD_V6='adaptive_v6'
NEW=('stream7','split_tail7','wide7','bucket7')
METRICS=(('full','total_ms'),('av','av_ms'),('prepare_av','prepare_av_ms'))
TRIGGER=(V,'v7_no_new','v7_no_tail','v7_no_locality','v7_no_library')
LARGE=('screened_upwind_448','solve5_irregular',*solver.NEW)
# Protocol 4.3: the cells to read one by one after the freeze.
CHECKS=(('zipf',16,32),('zipf',32,32),('com-youtube',4,8),('com-youtube',64,32),('com-youtube',128,32),
        ('hold5_overlap',128,32),('hold6_scatter_shared',128,32),('block256k',128,32),('web-Google-in',128,32),
        ('local_dg',64,32))


def _table(rows):
    """Every row of one table gets the same columns."""
    keys=list(dict.fromkeys(k for r in rows for k in r))
    return [{**{k:'' for k in keys},**r} for r in rows]


def _gm(values):
    return float(np.exp(np.log(values).mean()))


def _trials(folder,smoke):
    """Trial totals of every evaluation record, in trial order."""
    rounds=p.ROUNDS if not smoke else p.SMOKE['rounds']
    out={}
    for phase,block in p.rectangles(smoke):
        # The k=128 stress block is a separate list (stress), never a main table.
        if phase not in p.TEST or block=='stress':
            continue
        path=folder/f'{phase}_{block}_raw.csv'
        if not path.exists():
            continue
        with path.open(encoding='utf8',newline='') as f:
            for r in csv.DictReader(f):
                cell=out.setdefault((r['matrix'],int(r['k']),int(r['N']),r['method']),[None]*rounds)
                if int(r['trial'])<rounds:
                    cell[int(r['trial'])]=float(r['total_ms'])
    return out


def _detail(trials,cells,base,cand):
    """Facts from the trials of the kept cells: cells won in at least seven of
    nine rounds, the relative spread of both sides, the best and the worst
    cell, the largest loss and the largest gain in milliseconds."""
    x=np.array([[v if v is not None else np.nan for v in trials[matrix,k,n,base]] for matrix,k,n in cells])
    y=np.array([[v if v is not None else np.nan for v in trials[matrix,k,n,cand]] for matrix,k,n in cells])
    rounds=x.shape[1]
    mx=np.nanmedian(x,axis=1);my=np.nanmedian(y,axis=1)
    spread=lambda v:float(np.nanmedian((np.nanpercentile(v,75,axis=1)-np.nanpercentile(v,25,axis=1))/np.nanmedian(v,axis=1)))
    ratio=np.log(mx/my);gain=my-mx
    best=int(np.nanargmax(ratio));worst=int(np.nanargmin(ratio))
    label=lambda i:f'{cells[i][0]} {cells[i][1]}/{cells[i][2]}'
    return dict(wins_7of9=int(((y<x).sum(1)>=np.ceil(7*rounds/9)).sum()),spread_baseline=spread(x),
                spread_candidate=spread(y),best=float(np.exp(ratio[best])),best_cell=label(best),
                worst=float(np.exp(ratio[worst])),worst_cell=label(worst),
                max_loss_ms=float(max(gain.max(),0.)),max_loss_cell=label(int(np.argmax(gain))),
                max_gain_ms=float(max(-gain.min(),0.)),max_gain_cell=label(int(np.argmin(gain))))


def _load(folder,smoke):
    meta={};values={}
    for phase,block in p.rectangles(smoke):
        if phase in p.CAL or block=='stress':
            continue
        tag=f'{phase}_{block}'
        if not (folder/f'{tag}_median.csv').exists():
            continue
        meta.update({r['matrix']:dict(r,phase=phase) for r in read(folder/f'{tag}_matrices.csv')})
        for r in read(folder/f'{tag}_median.csv'):
            values[r['matrix'],int(r['k']),int(r['N']),r['method']]=r
    return meta,values


def _tail(r):
    return float(r['ptr_longest'])>=256 and float(r['ptr_cv'])>=1.5


def _tags(meta,matrix,k,n):
    """Stratify the primary workload; keep the other two scopes separate."""
    scope=design.prev.scope(k,n)
    if scope!='primary':
        return [scope]
    r=meta[matrix]
    cohort='regression' if r['phase'] in design.REGRESSION else r['phase']
    tags=[scope,cohort,f'k={k}',f'N={n}','source='+r['phase'],f"scale={d6.scale(int(r['rows']))}",
          'tail' if _tail(r) else 'no_tail','overlap' if float(r['probe_overlap'])>=1.25 else 'no_overlap',
          'ultra' if float(r['ultra_nnz'])>0 else 'no_ultra',
          'million_rows' if int(r['rows'])>=1000000 else 'under_million']
    # The two R6 large-matrix strata (protocol 4.3): they overlap, never summed.
    if int(r['rows'])>=196608 and k>=64 and n==32:
        tags.append('large_wide_reuse')
    if _tail(r) and k>=64 and n==32:
        tags.append('tail_wide')
    return tags


def operators(folder,smoke,fixed=None,test_best=None):
    """Every schedule against its references on all cells, by scope and by
    stratum, with the unit bootstrap of round7_score and the trial facts of
    _detail, plus the two largest gains removed from the primary cells."""
    if not smoke and fixed is None:
        refs=score.score(folder)
        fixed,test_best=refs['fixed'],refs['posthoc']
    meta,values=_load(folder,smoke)
    trials=_trials(folder,smoke)
    units={m:i for i,g in enumerate(design.test_units()) for m in g if m in meta}
    cells=defaultdict(list)
    for matrix,k,n,m in values:
        if m==W:
            for tag in _tags(meta,matrix,k,n):
                cells[tag].append((matrix,k,n))
    def paired(tag,base,cand,drop=0):
        keep=[];a=[];b=[];lab=[]
        for cell in cells[tag]:
            matrix,k,n=cell
            x=values.get((matrix,k,n,base));y=values.get((matrix,k,n,cand))
            if x and y and (matrix,k,n,base) in trials and (matrix,k,n,cand) in trials:
                keep.append(cell)
                a.append(float(x['total_ms']));b.append(float(y['total_ms']));lab.append(units[matrix])
        if drop and len(a)>drop:
            # Drop the cells with the largest gain, ties by name.
            order=sorted(range(len(a)),key=lambda i:(np.log(a[i]/b[i]),keep[i][0]),reverse=True)[drop:]
            keep=[keep[i] for i in order];a=[a[i] for i in order];b=[b[i] for i in order];lab=[lab[i] for i in order]
        if not a:
            return None
        return dict(**_paired(a,b,lab),**_detail(trials,keep,base,cand))
    pairs=[(C,m) for m in design.FIXED]
    pairs+=[(W,V),(C,V),(C,W),(W,'scale_budget_v7'),('scale_budget_v7',V),('scale_v7',V),('scale_v7','scale_budget_v7'),
            (OLD_V6,V)]
    pairs+=[(m,V) for m in design.SCHEDULES if m not in (V,OLD_V6)]
    pairs+=[(W,m) for m in design.SCHEDULES if m not in (W,OLD_V6)]
    if fixed:
        pairs+=[(fixed,m) for m in (*design.FEATURES,V,OLD_V6)]
    if test_best:
        pairs.append((test_best,V))
    rows=[]
    for tag in sorted(cells):
        for base,cand in dict.fromkeys(pairs):
            row=paired(tag,base,cand)
            if row:
                rows.append(dict(scope=tag,baseline=base,candidate=cand,**row))
    for base in ((fixed,W,C,'scale_budget_v7') if fixed else (W,C,'scale_budget_v7')):
        row=paired('primary',base,V,drop=2)
        if row:
            rows.append(dict(scope='primary_without_two_largest_gains',baseline=base,candidate=V,**row))
    return rows


def decisions(folder,smoke):
    """Decision cost of each mode from the online calibration check; the paid
    and switched shares of every fitted schedule; the four switch classes
    against width_v7, scale_v7 and the three-factor default (protocol 4.2
    item 6, denominators kept apart); the fallback levels; tail visibility
    against independent CSR labels (protocol 4.3)."""
    rows=[]
    online=read(folder/'online_check.csv')
    for mode in (*d7.MODES,'always_probe'):
        sel=[r for r in online if r['mode']==mode and r['method']==V] if mode!='always_probe' else \
            [r for r in online if r['method']=='v7_always_probe']
        if sel:
            ms=[float(r['online_ms']) for r in sel]
            rows.append(dict(kind='cost',label=mode,k='',N='',cells=len(sel),paid='',switched='',
                             online_ms=float(np.median(ms)),online_p90_ms=float(np.quantile(ms,.9)),
                             assumed_ms=float(np.median([float(r['assumed_ms']) for r in sel]))))
    selection=read(folder/'selection.csv')
    for method in TRIGGER:
        sel=[r for r in selection if r['method']==method]
        if not sel:
            continue
        for k in sorted({int(r['k']) for r in sel}):
            for n in sorted({int(r['N']) for r in sel}):
                part=[r for r in sel if int(r['k'])==k and int(r['N'])==n]
                rows.append(dict(kind='share',label=method,k=k,N=n,cells=len(part),
                                 paid=float(np.mean([r['paid']=='1' for r in part])),
                                 switched=float(np.mean([r['final']!=r['default'] for r in part])),
                                 online_ms=float(np.median([float(r['decision_ms']) for r in part])),
                                 online_p90_ms=float(np.quantile([float(r['decision_ms']) for r in part],.9)),
                                 assumed_ms=''))
        # Unpaid and on the reference path, paid and on it, unpaid and off it, paid and off it.
        for reference,method_ref in (('width',W),('scale_default','scale_budget_v7'),('scale_width','scale_v7')):
            ref={(r['matrix'],int(r['k']),int(r['N'])):r['chosen'] for r in selection if r['method']==method_ref}
            count=[0,0,0,0]
            for r in sel:
                key=(r['matrix'],int(r['k']),int(r['N']))
                if key in ref:
                    count[2*int(r['paid']=='1')+int(r['final']!=ref[key])]+=1
            rows.append(dict(kind='classes',label=method,reference=reference,k='',N='',cells=sum(count),
                             unpaid_same=count[0],unpaid_switched=count[1],paid_same=count[2],paid_switched=count[3]))
        for level in sorted({r['informed_level'] for r in sel},key=lambda x:(x=='',x)):
            part=[r for r in sel if r['informed_level']==level]
            rows.append(dict(kind='level',label=method,k='',N='',cells=len(part),informed_level=level,
                             paid=sum(r['paid']=='1' for r in part),switched=sum(r['final']!=r['default'] for r in part)))
        for reason in sorted({r['fallback'] for r in sel}):
            part=[r for r in sel if r['fallback']==reason]
            rows.append(dict(kind='fallback',label=method,k='',N='',cells=len(part),fallback=reason or 'none',
                             paid=sum(r['paid']=='1' for r in part),switched=sum(r['final']!=r['default'] for r in part)))
    meta,_=_load(folder,smoke)
    for method in TRIGGER:
        rows.extend(tail_visibility(meta,selection,method))
    return rows


def tail_visibility(meta,selection,method):
    """Diagnostic visibility, not a claim that the policy classified a tail.

    Truth is the full CSR label (longest row >= 256 and CV >= 1.5). DP only
    sees the sampled-long flag (>= 128), DT and DPT the exact pointer pass;
    D0 and DB read no structure and abstain. Trigger and detection shares use
    all tail cells as denominator, including the unread ones."""
    out=[]
    for scope in ('primary','reuse16','single'):
        counts=dict(tp=0,fp=0,tn=0,fn=0,unread_tail=0,unread_other=0)
        for r in selection:
            if r['method']!=method or design.prev.scope(int(r['k']),int(r['N']))!=scope:
                continue
            a=meta[r['matrix']]
            truth=_tail(a)
            mode=r['mode']
            if mode in ('D0','DB'):
                counts['unread_tail' if truth else 'unread_other']+=1
                continue
            if mode not in ('DT','DPT','DP'):
                raise ValueError('unknown decision mode')
            signal=(float(a['probe_sampled_longest'])>=d6.LONG if mode=='DP' else truth)
            counts[('tp' if truth else 'fp') if signal else ('fn' if truth else 'tn')]+=1
        if sum(counts.values()):
            positives=counts['tp']+counts['fn']+counts['unread_tail']
            read=counts['tp']+counts['fn']
            out.append(dict(kind='tail_visibility',label=method,scope=scope,cells=sum(counts.values()),
                            tail_cells=positives,**counts,
                            trigger_share=(counts['tp']+counts['fp'])/max(read+counts['tn']+counts['fp'],1),
                            detection_share=counts['tp']/positives if positives else '',
                            read_detection=counts['tp']/read if read else ''))
    return out


def replay_attribution(folder,smoke):
    """Selection opportunity, selection loss and the real online difference
    (protocol 4.2 item 6). Replay uses the independent median time of the
    path the frozen table chose; the online difference includes the decision
    cost and measurement noise and is not a pure scan cost. The free ideal
    min(T_V7, T_G7) is a post-hoc diagnostic only."""
    meta,values=_load(folder,smoke)
    fixed=json.loads((folder/'metadata7.json').read_text(encoding='utf8'))['selected']
    selection=read(folder/'selection.csv')
    cells=[]
    for r in selection:
        if r['method']!=V:
            continue
        matrix,k,n=r['matrix'],int(r['k']),int(r['N'])
        get=lambda m:float(values[matrix,k,n,m]['total_ms']) if (matrix,k,n,m) in values else None
        fixed_times={m:get(m) for m in design.candidates(k) if get(m)}
        online=get(V)
        if not fixed_times or online is None:
            continue
        best=min(fixed_times,key=fixed_times.get)
        pick=lambda name:fixed_times.get(name)
        g7=pick(fixed)
        cells.append(dict(scope=design.prev.scope(k,n),phase=meta[matrix]['phase'],matrix=matrix,k=k,N=n,
                          mode=r['mode'],paid=r['paid']=='1',online_ms=online,default_ms=pick(r['default']),
                          final_ms=pick(r['final']),g7_ms=g7,best_fixed=best,best_ms=fixed_times[best],
                          cusparse_ms=get(C),loss_vs_g7_ms=online-g7 if g7 else None))
    rows=[]
    for scope in ('primary','reuse16','single','regression','unseen','all'):
        sel=[c for c in cells if scope=='all' or c['scope']==scope or
             (scope=='regression' and c['phase'] in design.REGRESSION) or (scope=='unseen' and c['phase'] not in design.REGRESSION)]
        if not sel:
            continue
        have=lambda key:[c for c in sel if c[key] is not None]
        d_f=have('default_ms');f=have('final_ms');g=have('g7_ms')
        rows.append(dict(scope=scope,cells=len(sel),paid_cells=sum(c['paid'] for c in sel),
                         switched_cells=sum(1 for c in sel if c['final_ms'] is not None
                                            and c['default_ms'] is not None and c['final_ms']!=c['default_ms']),
                         default_over_final=_gm([c['default_ms']/c['final_ms'] for c in f if c['default_ms'] is not None]) if f else '',
                         final_over_online=_gm([c['final_ms']/c['online_ms'] for c in f]) if f else '',
                         default_over_best=_gm([c['default_ms']/c['best_ms'] for c in d_f]) if d_f else '',
                         online_over_best=_gm([c['online_ms']/c['best_ms'] for c in sel]),
                         online_over_g7=_gm([c['online_ms']/c['g7_ms'] for c in g]) if g else '',
                         ideal_over_online=_gm([min(c['g7_ms'],c['online_ms'])/c['online_ms'] for c in g]) if g else '',
                         sum_online_ms=sum(c['online_ms'] for c in sel),
                         sum_g7_ms=sum(c['g7_ms'] for c in g),
                         sum_saved_vs_g7_ms=sum(c['g7_ms']-c['online_ms'] for c in g),
                         worst_loss_vs_g7_ms=min((c['online_ms']-c['g7_ms'] for c in g),default=0.),
                         worst_loss_cell=max(g,key=lambda c:c['online_ms']-c['g7_ms'])['matrix']+' '+str(max(g,key=lambda c:c['online_ms']-c['g7_ms'])['k']) if g else ''))
    return cells,rows


def public7(folder):
    """Every cell of the two 3M-row inputs: the libraries and the schedules
    next to the frozen fixed path and the same-sample best fixed path, with
    the online decision. The k=128 stress block is separate (stress)."""
    meta,values=_load(folder,False)
    fixed=json.loads((folder/'metadata7.json').read_text(encoding='utf8'))['selected']
    selection={(r['matrix'],int(r['k']),int(r['N'])):r for r in read(folder/'selection.csv') if r['method']==V}
    rows=[]
    for name in design.XL:
        for m,k,n in sorted({key[:3] for key in values}):
            if m!=name:
                continue
            get=lambda method:float(values[m,k,n,method]['total_ms']) if (m,k,n,method) in values else None
            pool={x:get(x) for x in design.candidates(k) if get(x)}
            best=min(pool,key=pool.get)
            r=selection.get((m,k,n),{})
            rows.append(dict(matrix=m,k=k,N=n,cusparse_ms=get(C),g7=fixed,g7_ms=get(fixed),tail_cta_ms=get('tail_cta'),
                             scale_v7_ms=get('scale_v7'),scale_budget_v7_ms=get('scale_budget_v7'),
                             adaptive_v6_ms=get(OLD_V6),adaptive_v7_ms=get(V),v7_mode=r.get('mode',''),v7_path=r.get('final',''),
                             best_fixed=best,best_fixed_ms=pool[best],
                             v7_over_cusparse=get(C)/get(V) if get(C) and get(V) else '',
                             v7_over_g7=get(fixed)/get(V) if get(fixed) and get(V) else ''))
    return rows


def stress(folder):
    """The separate k=128 block: medians of every method that ran and every
    refusal recorded before any allocation."""
    rows=[]
    path=folder/'public7_stress_median.csv'
    if path.exists():
        for r in read(path):
            rows.append(dict(kind='measured',matrix=r['matrix'],N=int(r['N']),method=r['method'],k=128,
                             total_ms=float(r['total_ms']),prepare_ms=float(r['prepare_ms']),
                             chosen=r['chosen'],trials=int(r['trials']),reason=''))
    pre=json.loads((folder/'public7_precheck.json').read_text(encoding='utf8'))
    for x in pre:
        if x.get('refused'):
            rows.append(dict(kind='refused',matrix=x['matrix'],N='',method=x['method'],k=128,total_ms='',prepare_ms='',
                             chosen='',trials='',
                             reason=f"precheck: need {x['stress_need']}, available {x['device_free_plus_pool']}"))
    return rows


def _solve_pairs():
    """The formal pairs of docs/round7/solver.md, section 1."""
    return ((('cusparse','host'),(V,'optimized')),
            (('cusparse','host'),(V,'host')),
            (('cusparse','optimized'),(V,'optimized')),
            ((V,'host'),(V,'optimized')),
            ((OLD_V6,'host'),(V,'optimized')),
            (('tail_cta','host'),(V,'optimized')),
            (('scale_v7','host'),(V,'optimized')),
            (('cusparse','host'),(OLD_V6,'host')),
            ((V,'host'),('cusparse','host')))


def solvers(folder,smoke):
    """With the algorithm fixed, the formal pairs on three boundaries: AV
    only, prepare plus AV of the same round, and the complete solve. Units
    are systems x widths where every trial of both converged
    (round7_solver.compare); the smoke run pairs its single round."""
    rows=read(folder/'solve_raw.csv')
    if smoke:
        return _solve_smoke(rows)
    out=[]
    scopes=(('all_24',solver.SYSTEMS,(4,16,32)),('old_18',solver.REGRESSION,(4,16,32)),
            ('new_6',solver.NEW,(4,16,32)),('large_12',LARGE,(4,16,32)),('single_8',solver.SYSTEMS,(1,)))
    for scope,systems,rhs in scopes:
        for left,right in _solve_pairs():
            if scope!='all_24' and (left,right) not in ((( 'cusparse','host'),(V,'optimized')),((V,'host'),(V,'optimized'))):
                continue
            for metric,field in METRICS:
                r=solver.compare(rows,left,right,systems=systems,rhs=rhs,metric=field)
                out.append(dict(scope=scope,baseline='+'.join(left),candidate='+'.join(right),metric=metric,
                                expected=r['expected'],complete=r['complete'],failures='|'.join(
                                    f'{m}:{n}' for m,n in r['failures']),**(r['observed'] or dict(matched=0,units=0,
                    speedup='',lower='',upper='',wins=0,above_105=0,loss5=0,ge13=0,ge15=0,ge20=0,sum_ratio='',saved_ms=''))))
    return out


def _medians(runs):
    """Per-trial medians of the three solver boundaries of one configuration."""
    return dict(full=float(np.median([float(x['total_ms']) for x in runs])),
                av=float(np.median([float(x['av_ms']) for x in runs])),
                prepare_av=float(np.median([float(x['prepare_ms'])+float(x['av_ms']) for x in runs])))


def _solve_smoke(rows):
    groups=defaultdict(list)
    for r in rows:
        if r['status']=='ok':
            groups[r['matrix'],int(r['rhs']),r['backend'],r['profile']].append(r)
    med={key:_medians(runs) for key,runs in groups.items()}
    out=[]
    for left,right in _solve_pairs():
        for metric,_ in METRICS:
            a=[];b=[];lab=[]
            for (name,rhs,backend,profile),v in sorted(med.items()):
                if (backend,profile)==right and (name,rhs,*left) in med:
                    a.append(med[name,rhs,*left][metric]);b.append(v[metric]);lab.append(name)
            if a:
                out.append(dict(scope='smoke',baseline='+'.join(left),candidate='+'.join(right),metric=metric,
                                expected='',complete='',failures='',**_paired(a,b,lab)))
    return out


def ablations(folder):
    """The four single-change ablations against the formal host profile of the
    same system and width (cross-stage diagnostic), and the drift between the
    formal and the diagnostic rounds of the same configuration."""
    groups=defaultdict(list)
    for stem in ('solve_raw','solve_diagnostics','solve_ablation'):
        path=folder/f'{stem}.csv'
        if not path.exists():
            continue
        for r in read(path):
            if r['status']=='ok' and r['backend']==V:
                groups[stem,r['matrix'],int(r['rhs']),r['profile']].append(r)
    med={key:_medians(runs) for key,runs in groups.items()}
    rows=[]
    def add(label,left,right,rhs=(4,16,32)):
        for metric,_ in METRICS:
            a=[];b=[];lab=[];missing=[]
            for name in solver.SYSTEMS:
                for n in rhs:
                    # groups are keyed (file, matrix, width, profile)
                    x=med.get((left[0],name,n,left[1]));y=med.get((right[0],name,n,right[1]))
                    if x and y:
                        a.append(x[metric]);b.append(y[metric]);lab.append(name)
                    else:
                        missing.append(f'{name}:{n}')
            if a:
                rows.append(dict(comparison=label,metric=metric,expected=len(solver.SYSTEMS)*len(rhs),
                                 complete=not missing,failures='|'.join(missing),**_paired(a,b,lab)))
    for profile in solver.ABLATIONS:
        add(f'host_vs_{profile}',('solve_raw','host'),('solve_ablation',profile))
    add('formal_vs_diagnostic_host',('solve_raw','host'),('solve_diagnostics','host'))
    add('formal_vs_diagnostic_optimized',('solve_raw','optimized'),('solve_diagnostics','optimized'))
    return rows


def triggers(folder,tables):
    """The adaptive decision of every system and width: whether features were
    read, whether the path changed, and whether it differs from width_v7."""
    run=json.loads((folder/'solve_run.json').read_text(encoding='utf8'))
    model=tables[V]
    rows=[]
    for name,f in run['features'].items():
        pc=run['matrices'][name]['pc']
        for rhs in run['rhs']:
            trace={}
            final=model.entry(f,rhs,p.HINT[pc],V,trace)
            width=tables[W].entry(f,rhs,p.HINT[pc],W)
            rows.append(dict(matrix=name,rhs=rhs,pc=pc,mode=trace['mode'],default=trace['default'],final=final,
                             width=width,paid=int(trace['mode'] not in ('D0','DB')),switched=int(final!=trace['default']),
                             vs_width=int(final!=width)))
    return rows


def minimum_check(folder,tables,smoke):
    """The cells of protocol 4.3: path, paid scan, default and final path,
    prepare and total time of adaptive_v7 against its references."""
    meta,values=_load(folder,smoke)
    fixed=json.loads((folder/'metadata7.json').read_text(encoding='utf8'))['selected']
    rows=[]
    for name,k,n in CHECKS:
        if (name,k,n,W) not in values:
            continue
        trace={}
        final=tables[V].entry(meta[name],k,n,V,trace)
        row=dict(matrix=name,k=k,N=n,mode=trace['mode'],paid=int(trace['mode'] not in ('D0','DB')),default=trace['default'],
                 final=final,decision_ms=trace['decision_ms'])
        for m in (V,W,'scale_budget_v7','scale_v7',OLD_V6,C,fixed):
            r=values.get((name,k,n,m))
            row[m+'_prepare_ms']=float(r['prepare_ms']) if r else ''
            row[m+'_total_ms']=float(r['total_ms']) if r else ''
        rows.append(row)
    return rows


def device(folder):
    state=json.loads((folder/'gpu_state.json').read_text(encoding='utf8'))
    return [dict(r) for r in state]


def kernels(status):
    """Register, local and shared memory of every R7 kernel and of the R6
    reference kernels (cuFuncGetAttribute; hardware counters unavailable)."""
    out=[]
    table=status['kernels'].get('kernels',status['kernels'])
    for name,info in sorted(table.items()):
        if name.startswith(('stream7','split7','wide7','bucket7','tail_cta','merge4','compact','sorted_vec','direct_vec')):
            out.append(dict(kernel=name,**info))
    return out


def _pools(k):
    """The R6 pool, each single addition, the full pool and each leave-one-out."""
    old=tuple(design.prev.candidates(k))
    full=tuple(design.candidates(k))
    return ([('old',old)]+[('plus_'+m,tuple(dict.fromkeys(old+(m,)))) for m in NEW if m in full]
            +[('full',full)]+[('without_'+m,tuple(x for x in full if x!=m)) for m in NEW if m in full])


def candidate_space(records):
    """Calibration three-fold candidate space of every pool. For each matrix
    the best path of the pool is chosen on six trials and scored on the three
    held trials of each fold, against the pool's own width path on the same
    trials; the same-sample oracle is listed next to it. The gain is the best
    path of the R6 pool, chosen the same way, over the best path of this pool."""
    out=[]
    for k in sorted(records):
        names=sorted(records[k])
        width={};valid={}
        for label,pool in _pools(k):
            base=d6.Base(records,pool)
            valid[label]=tuple(m for m in base.valid[k])
            width[label]=base.width[k]
        old=valid['old']
        for label,paths in valid.items():
            for n in design.COUNTS:
                T={m:np.array([[q+n*c for q,c in records[k][x]['times'][m][n]] for x in names])
                   for m in set(paths)|set(old)}
                med={m:np.median(t,axis=1) for m,t in T.items()}
                w=width[label]
                exact=np.min([med[m] for m in paths],axis=0)/med[w]
                gain=np.min([med[m] for m in old],axis=0)/np.min([med[m] for m in paths],axis=0)
                folds=[];gains=[]
                for fold in range(3):
                    held=np.arange(T[w].shape[1])%3==fold
                    fit={m:np.median(t[:,~held],axis=1) for m,t in T.items()}
                    test={m:np.median(t[:,held],axis=1) for m,t in T.items()}
                    pick=np.argmin(np.array([fit[m] for m in paths]),axis=0)
                    pick_old=np.argmin(np.array([fit[m] for m in old]),axis=0)
                    own=np.array([test[paths[i]][r] for r,i in enumerate(pick)])
                    prev=np.array([test[old[i]][r] for r,i in enumerate(pick_old)])
                    folds.append(own/test[w]);gains.append(prev/own)
                out.append(dict(k=k,N=n,pool=label,paths=len(paths),width=w,same_sample=_gm(exact),
                                crossfit=_gm(np.array(folds)),gain_same_sample=_gm(gains),
                                gain_crossfit=_gm(np.array(gains))))
    return out


def new_paths(records,smoke=False):
    """Calibration value of each new path (protocol 3.1), on the same trials.
    Per cell (matrix, k, N) the old pool is the R6 pool. Listed per path,
    column block and count: cells where it beats the old pool's fastest path
    by more than 5 percent and the milliseconds that would save, how often it
    is the fastest of the full pool or within 5 percent of that, its worst
    regression, and whether choosing it on six trials of each fold keeps the
    advantage on the three held trials."""
    counts=p.SMOKE['counts'] if smoke else design.COUNTS
    cells=[]
    for k in sorted(records):
        names=sorted(records[k])
        old=tuple(design.prev.candidates(k))
        full=tuple(design.candidates(k))
        for n in counts:
            T={m:np.array([[q+n*c for q,c in records[k][x]['times'][m][n]] for x in names]) for m in set(full)|set(old)}
            med={m:np.median(t,axis=1) for m,t in T.items()}
            prev=np.min([med[m] for m in old],axis=0);best=np.min([med[m] for m in full],axis=0)
            for i,x in enumerate(names):
                for m in NEW:
                    if m not in full or m not in med:
                        continue
                    win=med[m][i]<prev[i]/1.05;picked=kept=0
                    if win:
                        for fold in range(3):
                            held=np.arange(T[m].shape[1])%3==fold
                            fit={c:np.median(t[i,~held]) for c,t in T.items()}
                            test={c:np.median(t[i,held]) for c,t in T.items()}
                            if min(full,key=fit.get)==m:
                                picked+=1
                                held_ok=test[m]<=test[min(old,key=fit.get)]
                                kept+=int(held_ok)
                    cells.append(dict(path=m,k=k,N=n,matrix=x,win5=int(win),fastest=int(med[m][i]<=best[i]),
                                      near=int(med[m][i]<=1.05*best[i]),saved_ms=float(max(prev[i]-med[m][i],0.)),
                                      ratio=float(med[m][i]/prev[i]),fold_picks=picked,fold_kept=kept))
    rows=[]
    for m in NEW:
        for scope,ks in (('all',set(records)),('narrow',set(design.WIDTHS['base'])),('wide',set(design.WIDTHS['wide']))):
            for n in (*counts,'all'):
                sel=[c for c in cells if c['path']==m and c['k'] in ks and (n=='all' or c['N']==n)]
                if not sel:
                    continue
                worst=max(sel,key=lambda c:c['ratio'])
                rows.append(dict(path=m,scope=scope,N=n,cells=len(sel),wins5=sum(c['win5'] for c in sel),
                                 saved_ms=sum(c['saved_ms'] for c in sel),fastest=sum(c['fastest'] for c in sel),
                                 near_optimal=sum(c['near'] for c in sel),worst_ratio=worst['ratio'],
                                 worst_cell=f"{worst['matrix']} {worst['k']}/{worst['N']}",
                                 fold_picks=sum(c['fold_picks'] for c in sel),
                                 fold_kept=sum(c['fold_kept'] for c in sel),
                                 inputs='|'.join(sorted({c['matrix'] for c in sel if c['win5']}))))
    return rows


def masked(records,tables,smoke=False):
    """Offline sensitivity of the frozen schedules (protocol 4.2): the same
    cells and the same trees decide with one feature family left unused. The
    time is the measured calibration time of the chosen path, with and
    without the decision cost the complete model assumed. Not an online
    timing, and not a refit."""
    counts=p.SMOKE['counts'] if smoke else design.COUNTS
    rows=[]
    families=(('without_DP_features','DP'),('without_DT_features','DT'),('without_mean_bin','DB'),('without_features','DPT'))
    for method in TRIGGER[:1]:
        model=tables[method]
        for label,family in families:
            plain=[];net=[];cells=switched=0
            for k in model.width:
                for name in sorted(records[k]):
                    x=records[k][name]
                    for n in counts:
                        trace={}
                        full=model.entry(x['row'],k,n,method,trace)
                        hide=tuple(i for i,f in enumerate(model.features.get(trace.get('mode'),()))
                                   if f in d7.FEATURES[family])
                        if trace.get('mode') in ('D0','DB') or not hide:
                            continue
                        other=model.entry(x['row'],k,n,method,{},mask=hide)
                        time=lambda c:float(np.median([q+n*call for q,call in x['times'][c][n]]))
                        tf,to=time(full),time(other)
                        cells+=1;switched+=other!=full
                        plain.append(to/tf);net.append(to/(tf+trace['decision_ms']))
            if cells:
                rows.append(dict(schedule=method,mask=label,cells=cells,switched=switched,
                                 time_ratio=_gm(plain),net_ratio=_gm(net)))
    return rows


def timing(folder):
    """Where the time of a solve goes (solver.md, diagnostic rounds only,
    multi-column systems that converged). pc/ls/update are measured with
    extra synchronization and overlap with prepare/av/verify: they are
    never added to them."""
    groups=defaultdict(list)
    path=folder/'solve_diagnostics.csv'
    if not path.exists():
        return []
    for r in read(path):
        if int(r['rhs'])>1 and r['status']=='ok':
            groups[r['backend'],r['profile']].append(r)
    rows=[]
    for (backend,profile),runs in sorted(groups.items()):
        steps=sum(int(x['steps']) for x in runs)
        total=sum(float(x['total_ms']) for x in runs)
        part=lambda f:sum(float(x[f]) for x in runs)
        rest=total-part('prepare_ms')-part('av_ms')-part('verify_ms')
        rows.append(dict(backend=backend,profile=profile,records=len(runs),steps=steps,
                         total_ms=float(np.median([float(x['total_ms']) for x in runs])),
                         av_per_step_ms=part('av_ms')/steps if steps else 0.,pc_per_step_ms=part('pc_ms')/steps if steps else 0.,
                         ls_per_step_ms=part('ls_ms')/steps if steps else 0.,update_per_step_ms=part('update_ms')/steps if steps else 0.,
                         verify_per_record_ms=part('verify_ms')/len(runs),
                         device_checks=sum(int(x['device_checks']) for x in runs),
                         host_fallbacks=sum(int(x['host_fallbacks']) for x in runs),
                         fallback_ms=part('fallback_ms'),
                         prepare_share=part('prepare_ms')/total,av_share=part('av_ms')/total,verify_share=part('verify_ms')/total,
                         unclassified_share=rest/total,
                         pc_of_total=part('pc_ms')/total,ls_of_total=part('ls_ms')/total,update_of_total=part('update_ms')/total))
    return rows


def jitter(folder,smoke):
    """Spread of the trials (IQR over median) of adaptive_v7, cuSPARSE and
    the repeated schedule in the primary cells, the difference between the
    repeated schedule and the formal one, and the 27-round diagnostic where a
    cell exceeded 15 percent or 10 percent (protocol 5)."""
    groups=defaultdict(list)
    for phase,block in p.rectangles(smoke):
        if phase in p.CAL or block=='stress':
            continue
        path=folder/f'{phase}_{block}_raw.csv'
        if not path.exists():
            continue
        for r in read(path):
            groups[r['matrix'],int(r['k']),int(r['N']),r['method'],phase,block].append(float(r['total_ms']))
    flagged=p.jitter_flags(groups,smoke)
    rows=[]
    def spread(times):
        q25,q75=np.percentile(times,[25,75])
        return float((q75-q25)/np.median(times))
    diag={}
    for path in sorted(folder.glob('diagnostic27_*_median.csv')):
        for r in read(path):
            diag[r['matrix'],int(r['k']),int(r['N']),r['method']]=float(r['total_ms'])
    for key,times in sorted(groups.items()):
        matrix,k,n,method,phase,block=key
        if method not in (V,C,'v7_repeat') or design.prev.scope(k,n)!='primary':
            continue
        row=dict(matrix=matrix,k=k,N=n,method=method,phase=phase,cells=len(times),iqr_over_median=spread(times),
                 median_ms=float(np.median(times)),flagged=int(key in flagged),rounds=len(times),
                 diagnostic27_ms=diag.get((matrix,k,n,method),''),block=block)
        if method=='v7_repeat':
            base=groups.get((matrix,k,n,V,phase,block))
            row['repeat_over_formal']=float(np.median(times)/np.median(base)) if base else ''
        rows.append(row)
    return rows


def clocks(folder):
    state=json.loads((folder/'clock.json').read_text(encoding='utf8'))
    return [dict(moment=s['moment'],clocksource=s['clocksource'],
                 monotonic_over_wall=s.get('monotonic_over_wall',''),monotonic_over_host=s.get('monotonic_over_host',''),
                 monotonic_over_event=s.get('monotonic_over_event',''),event_ms=s.get('event_ms',''),
                 monotonic_ms=s.get('monotonic_ms',''),host_clock=s.get('host_clock','')) for s in state['states']]


def failures(folder,smoke):
    """Every skip of the regular rectangles and of the stress block, every
    numerical failure and every failed solve, with its reason."""
    rows=[]
    for phase,block in p.rectangles(smoke):
        path=folder/f'{phase}_{block}_skipped.json'
        if path.exists():
            for x in json.loads(path.read_text(encoding='utf8')):
                rows.append(dict(kind='skip',block=f'{phase}_{block}',matrix=x['matrix'],k=x['k'],rhs='',method=x['method'],
                                 status='skipped',reason=x['reason'],rel=x.get('rel',''),component=x.get('component','')))
    path=folder/'public7_memory_peak.json'
    if path.exists():
        for x in json.loads(path.read_text(encoding='utf8')).get('sampler_errors',[]):
            rows.append(dict(kind='sampler',block=x['tag'],matrix='',k='',rhs='',method='',status='error',
                             reason=x['error'],rel='',component=''))
    for stem in ('solve_raw','solve_diagnostics','solve_ablation'):
        path=folder/f'{stem}.csv'
        if not path.exists():
            continue
        for r in read(path):
            if r['status']!='ok':
                rows.append(dict(kind='solve',block=stem,matrix=r['matrix'],k='',rhs=r['rhs'],
                                 method=f"{r['backend']}+{r['profile']}",status=r['status'],reason=r['reason'],
                                 rel='',component=''))
    return rows


def amortization(ops,status,fixed):
    """Building the tables against what they save (protocol 5): calibration
    and fitting time, and the net saving of adaptive_v7 over the primary
    cells, with the number of such workloads that repays the tables."""
    cal=status['calibration_wall_seconds'];fit=status.get('fit_seconds') or 0.
    rows=[dict(item='calibration',seconds=cal,saved_ms='',workloads_to_amortize=''),
          dict(item='fit',seconds=fit,saved_ms='',workloads_to_amortize=''),
          dict(item='nested_replay',seconds=status.get('nested_seconds') or '',saved_ms='',workloads_to_amortize='')]
    for r in ops:
        if r['scope']=='primary' and r['candidate']==V and r['baseline'] in (fixed,W,C,'scale_budget_v7'):
            rows.append(dict(item=f'{V} over {r["baseline"]}',seconds='',saved_ms=r['saved_ms'],
                             workloads_to_amortize=(cal+fit)*1000/r['saved_ms'] if r['saved_ms']>0 else ''))
    return rows


def failed_list(folder):
    rows=[]
    for stem in ('solve_raw','solve_diagnostics','solve_ablation'):
        path=folder/f'{stem}.csv'
        if path.exists():
            rows+=read(path)
    return sorted({(r['matrix'],r['rhs'],r['backend'],r['profile']) for r in rows if r['status']!='ok'})


def summarize(folder,smoke=False,tables=None):
    folder=Path(folder)
    endpoints=None;error=None
    if not smoke:
        try:
            endpoints=score.score(folder)
        except Exception as exc:
            error=f'{type(exc).__name__}: {str(exc)[:200]}'
    frozen=json.loads((folder/'metadata7.json').read_text(encoding='utf8'))
    fixed=endpoints['fixed'] if endpoints else frozen['selected']
    test_best=endpoints['posthoc'] if endpoints else None
    if tables is None:
        from .round7_verify import plans
        tables,_,_,_=plans(folder,smoke,replay=False)
    status=json.loads((folder/'routes.json').read_text(encoding='utf8'))
    ops=_table(operators(folder,smoke,fixed,test_best))
    write_rows(folder/'round7_operators.csv',ops)
    write_rows(folder/'decision_costs.csv',_table(decisions(folder,smoke)))
    write_rows(folder/'round7_device.csv',device(folder))
    solve=_table(solvers(folder,smoke))
    write_rows(folder/'round7_solvers.csv',solve or [dict(scope='',baseline='',candidate='',metric='')])
    abl=_table(ablations(folder))
    write_rows(folder/'solver_ablation.csv',abl or [dict(comparison='',metric='')])
    write_rows(folder/'solve_triggers.csv',triggers(folder,tables))
    check=_table(minimum_check(folder,tables,smoke))
    write_rows(folder/'minimum_check.csv',check or [dict(matrix='',k='',N='')])
    parts=_table(timing(folder))
    write_rows(folder/'solve_timing.csv',parts or [dict(backend='',profile='')])
    records=p.smoke_records(folder) if smoke else cal.records(folder)
    paths=new_paths(records,smoke)
    write_rows(folder/'new_paths.csv',paths)
    hide=masked(records,tables,smoke)
    write_rows(folder/'feature_masking.csv',hide or [dict(schedule='',mask='',cells='',switched='',time_ratio='',net_ratio='')])
    cells,attr=replay_attribution(folder,smoke)
    write_rows(folder/'replay_attribution.csv',attr or [dict(scope='')])
    write_rows(folder/'replay_cells.csv',cells)
    amort=amortization(ops,status,fixed)
    write_rows(folder/'amortization.csv',amort)
    write_rows(folder/'clock_check.csv',clocks(folder))
    kres=kernels(status)
    write_rows(folder/'kernel_resources.csv',kres)
    write_rows(folder/'jitter.csv',_table(jitter(folder,smoke)))
    fails=failures(folder,smoke)
    write_rows(folder/'failures.csv',fails or [dict(kind='',block='',matrix='',k='',rhs='',method='',status='',reason='',
                                                   rel='',component='')])
    if not smoke:
        cells7=public7(folder)
        write_rows(folder/'public7_cells.csv',cells7 or [dict(matrix='',k='',N='')])
        write_rows(folder/'stress_cells.csv',_table(stress(folder)) or [dict(kind='',matrix='',N='',method='',k='',total_ms='',
                                                                   prepare_ms='',chosen='',trials='',reason='')])
        # The endpoint cells of the formal score carry their own verdict.
        endpoint_rows=[dict(scope=label,**{k:v for k,v in c.items() if k not in ('scope','verdict')},
                            goal=design.TARGETS[label] if label in design.TARGETS else '',
                            verdict=c.get('verdict','')) for label,part in endpoints['groups'].items()
                       for name,c in part.items() if isinstance(c,dict) and 'speedup' in c] if endpoints else []
        write_rows(folder/'round7_endpoints.csv',endpoint_rows or [dict(scope='')])
        write_rows(folder/'headroom.csv',[dict(scope=label,**part['headroom']) for label,part in endpoints['groups'].items()]
                  if endpoints else [dict(scope='')])
        write_rows(folder/'candidate_space.csv',candidate_space(records))
    _text(folder,ops,endpoints,solve,failed_list(folder),smoke,fixed,error,dict(
        new_paths=paths,masking=hide,timing=parts,amortization=amort,kernels=kres,checks=check,abl=abl,attr=attr))


def _text(folder,ops,endpoints,solve,failed,smoke,fixed,error,extra):
    """summary.md: the numbers of the report questions, without judgement."""
    status=json.loads((folder/'routes.json').read_text(encoding='utf8'))
    paths,hide,parts,amort,attr,kres,checks,abl=(extra[k] for k in
                                                 ('new_paths','masking','timing','amortization','attr','kernels','checks','abl'))
    g=lambda v:'-' if v in ('',None) else f'{float(v):.4f}'
    ms=lambda v:'-' if v in ('',None) else f'{float(v):.3f}'
    lines=['# 第七轮 RTX 4060 实验摘要' + ('（小规模冒烟，不是正式结果）' if smoke else ''),'']
    fit=status.get('fit_seconds')
    model=status[V]
    lines+=['## 调度器', '',
            f"- 参数：lam={model['lam']}，kappa={model['kappa']}，tau={model['tau']}，费用基准={model['cost_basis']}",
            '- 读取特征的单元（规模档、k、复用档索引 → 模式，索引 0、1、2、3 对应 N=1、8、16、32）：'
            +', '.join(f'{k}→{v}' for k,v in sorted(status['gates'][V].items()) if v!='D0'),
            f"- 外层整组留一回放（校准）：{json.dumps(status.get('nested'),ensure_ascii=False)}",
            f"- 同场 V6 对照参数：{json.dumps(status.get('parameters',{}).get(OLD_V6),ensure_ascii=False)}",
            f"- 用时：校准 {status['calibration_wall_seconds']:.0f} s，建表 "+('-' if fit is None else f'{fit:.0f} s')
            +(f"，留一回放 {status['nested_seconds']:.0f} s" if status.get('nested_seconds') is not None else ''),
            f"- 在线费用核对：{'预测费用与在线中位数偏差超过 25%，已按校准实测重拟合一次' if status['cost_refit'] else '预测费用与在线中位数偏差均在 25% 以内，未重拟合'}",
            f"- 冻结：metadata7.json 摘要 {status['metadata_sha256'][:16]}…，G7 = {status['metadata_selected']}",'']
    if error:
        lines+=['## 三个目标', '', f'主分无法按预注册定义计算：{error}。缺失清单见 failures.csv；状态为 review。','']
    if endpoints:
        primary=endpoints['groups']['primary']
        lines+=['## 三个目标（主复用档 N=1、8、32，多列）','',
                f"调度主对照为 G7 = {fixed}。在 48 个校准矩阵的 720 组主任务中，按九轮中位总时间的几何平均选出一个全宽自研核，所有评估组共用。"
                '评估前写入了 metadata7.json。','',
                '| 指标 | 目标 | 对照 → 候选 | 加速比 | 95% 区间 | 下限判定 |','|---|---:|---|---:|---:|---|']
        for label in design.TARGETS:
            c=primary[label]
            lines.append(f"| {label} | {design.TARGETS[label]:.1f}× | {c['baseline']} → {c['candidate']} | {c['speedup']:.3f} | "
                         f"[{c['lower']:.3f}, {c['upper']:.3f}] | {c['verdict']} |")
        lines+=['',f"主表覆盖 {primary['fixed_vs_default']['matched']} 组。在评估集上事后选择的全局最优固定自研核为 {endpoints['posthoc']}，"
                f"V7 相对它为 {primary['vs_posthoc']['speedup']:.3f}×，仅作敏感性分析。",'',
                '### 两种强查表净收益（对照 ÷ adaptive_v7，在线含决策开销）','',
                '| 对照 | 加速比 | 95% 区间 | 组数 | 胜场 | 累计净省 ms |','|---|---:|---|---:|---:|---:|']
        for name,label in (('vs_scale_width','scale_v7'),('vs_scale_width_reuse','scale_budget_v7')):
            c=primary[name]
            lines.append(f"| {label} | {c['speedup']:.3f} | [{c['lower']:.3f}, {c['upper']:.3f}] | {c['matched']} | {c['wins']} | {c['saved_ms']:.3f} |")
        lines+=['','### 调度消融（主表范围，在线实测）','',
                '| 策略 | G7 ÷ 策略 | 95% 区间 | 胜场 / 组数 | ≥1.3× 组数 | 默认库 ÷ 策略 |','|---|---:|---|---:|---:|---:|']
        by={(r['baseline'],r['candidate']):r for r in ops if r['scope']=='primary'}
        for m in design.SCHEDULES:
            a=by.get((fixed,m));b=by.get((C,m))
            if a:
                tail=f"{b['speedup']:.3f}" if b else '-'
                lines.append(f"| {m} | {a['speedup']:.3f} | [{a['lower']:.3f}, {a['upper']:.3f}] | {a['wins']} / {a['matched']} | {a['ge13']} | {tail} |")
        lines.append('')
    rounds=p.SMOKE['rounds'] if smoke else p.ROUNDS
    lines+=['## 分层加速比（对照 ÷ 候选，几何平均）','',
            '按来源、规模、结构、列宽和复用次数划分主组合。单列归入 single，多列复用 16 次归入 reuse16。'
            'large_wide_reuse 与 tail_wide 两个旧大矩阵层有交集，不合计。','',
            f'| 范围 | 对照 → 候选 | 加速比 | 下限 | 上限 | 组数 | 至少 {int(np.ceil(.7*rounds))}/{rounds} 轮获胜组 | 最差组 | 最大损失 ms |',
            '|---|---|---:|---:|---:|---:|---:|---|---:|']
    key={(W,V),(C,V),(C,W),(W,'scale_budget_v7'),('scale_budget_v7',V),('scale_v7',V),(V,'v7_repeat'),(V,'v7_always_probe'),
         (OLD_V6,V),(fixed,V),(C,fixed),(W,fixed)}
    scopes=('primary','reuse16','single','regression','unseen','fit7','hold7','public7','large_wide_reuse','tail_wide',
            'primary_without_two_largest_gains')
    for r in ops:
        pair=(r['baseline'],r['candidate'])
        if (r['scope'] in scopes and (pair in key or r['scope']=='primary' and r['candidate']==V)) \
                or (r['baseline'] in (fixed,W,C,'scale_budget_v7') and r['candidate']==V):
            lines.append(f"| {r['scope']} | {r['baseline']} → {r['candidate']} | {r['speedup']:.3f} | {r['lower']:.3f} | "
                         f"{r['upper']:.3f} | {r['matched']} | {r['wins_7of9']} | {r['worst']:.3f}（{r['worst_cell']}） | "
                         f"{r['max_loss_ms']:.3f} |")
    lines+=['','## 四条新核在校准集上的价值（同轮同样本，相对 R6 池最快路径）','',
            '| 路径 | 范围 | N | 组数 | 快 5% 以上 | 可省 ms | 全池最快 | 接近最优 | 最差比 | 三折被选 / 保持 | 获益输入 |',
            '|---|---|---|---:|---:|---:|---:|---:|---:|---|---|']
    for r in paths:
        if r['N']=='all' or r['scope']=='all':
            lines.append(f"| {r['path']} | {r['scope']} | {r['N']} | {r['cells']} | {r['wins5']} | {r['saved_ms']:.3f} | "
                         f"{r['fastest']} | {r['near_optimal']} | {r['worst_ratio']:.3f} | {r['fold_picks']} / {r['fold_kept']} | "
                         f"{r['inputs'][:90]} |")
    if hide:
        lines+=['','## 特征屏蔽（离线，冻结模型不重训，仅统计读取特征的单元）','',
                '| 策略 | 屏蔽 | 单元 | 换路 | 时间比（不含决策费） | 时间比（完整策略含决策费） |','|---|---|---:|---:|---:|---:|']
        for r in hide:
            lines.append(f"| {r['schedule']} | {r['mask']} | {r['cells']} | {r['switched']} | {r['time_ratio']:.4f} | {r['net_ratio']:.4f} |")
    if attr:
        lines+=['','## 回放归因（独立固定路径中位时间回放；在线差额含决策费与噪声，不当作纯扫描费）','',
                '| 范围 | 组数 | 付费组 | 换路组 | 默认 ÷ 最终路回放 | 回放 ÷ 在线 | 默认 ÷ 同样本最优 | 在线 ÷ 最优 | 在线 ÷ G7 | 理想回退 ÷ 在线 | 累计在线 ms | 累计 G7 ms | 累计节省 ms | 最大损失 ms |',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in attr:
            lines.append(f"| {r['scope']} | {r['cells']} | {r['paid_cells']} | {r['switched_cells']} | {g(r['default_over_final'])} | "
                         f"{g(r['final_over_online'])} | {g(r['default_over_best'])} | {g(r['online_over_best'])} | {g(r['online_over_g7'])} | "
                         f"{g(r['ideal_over_online'])} | {r['sum_online_ms']:.1f} | {r['sum_g7_ms']:.1f} | {r['sum_saved_vs_g7_ms']:.1f} | "
                         f"{r['worst_loss_vs_g7_ms']:.3f} |")
    if not smoke and (folder/'public7_cells.csv').exists():
        lines+=['','## 两例约 300 万行公开矩阵（主复用档）','',
                '| 矩阵 | k/N | cuSPARSE ms | G7 ms | tail_cta ms | scale_v7 ms | 三因素默认 ms | adaptive_v6 ms | adaptive_v7 ms | 模式 | 最终路 | V7 ÷ cuSPARSE | V7 ÷ G7 |',
                '|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|']
        for r in read(folder/'public7_cells.csv'):
            if not r['matrix']:
                continue
            two=lambda v:'-' if v in ('',None) else f'{float(v):.3f}'
            lines.append(f"| {r['matrix']} | {r['k']}/{r['N']} | {ms(r['cusparse_ms'])} | {ms(r['g7_ms'])} | {ms(r['tail_cta_ms'])} | "
                         f"{ms(r['scale_v7_ms'])} | {ms(r['scale_budget_v7_ms'])} | {ms(r['adaptive_v6_ms'])} | {ms(r['adaptive_v7_ms'])} | "
                         f"{r['v7_mode']} | {r['v7_path']} | {two(r['v7_over_cusparse'])} | {two(r['v7_over_g7'])} |")
        lines+=['','### 超大矩阵 128 列压力块（独立清单，不计入主表）','',
                '| 类型 | 矩阵 | N | 方法 | 总时间 ms | 原因 |','|---|---|---|---|---:|---|']
        for r in read(folder/'stress_cells.csv'):
            if r['kind']=='measured':
                lines.append(f"| 实测 | {r['matrix']} | {r['N']} | {r['method']} | {float(r['total_ms']):.2f} | |")
        for r in read(folder/'stress_cells.csv'):
            if r['kind']=='refused':
                lines.append(f"| 拒绝 | {r['matrix']} | - | {r['method']} | - | {r['reason']} |")
    lines+=['','## 完整求解（固定算法后的后端比较，正式九轮）','',
            '| 范围 | 对照 → 候选 | 指标 | 加速比 | 95% 区间 | 组数 / 应有 | 完整 |','|---|---|---|---:|---|---:|---|']
    for r in solve:
        if not r['scope']:
            continue
        three=lambda v:'-' if v in ('',None) else f'{float(v):.3f}'
        lines.append(f"| {r['scope']} | {r['baseline']} → {r['candidate']} | {r['metric']} | {three(r['speedup'])} | "
                     f"[{three(r['lower'])}, {three(r['upper'])}] | {r['matched']} / {r['expected']} | {r['complete']} |")
    if abl:
        lines+=['','### 求解消融（adaptive_v7，单项改动 ÷ 同系统同列数的 host 正式九轮，跨阶段诊断）','',
                '| 比较 | 指标 | 加速比 | 95% 区间 | 组数 / 应有 | 完整 |','|---|---|---:|---|---:|---|']
        for r in abl:
            if r['comparison']:
                lines.append(f"| {r['comparison']} | {r['metric']} | {r['speedup']:.3f} | [{r['lower']:.3f}, {r['upper']:.3f}] | "
                             f"{r['matched']} / {r['expected']} | {r['complete']} |")
    if failed:
        lines+=['',f'- 未收敛或失败的系统/宽度/后端/流程组合：{len(failed)}（见 failures.csv）']
    if parts:
        lines+=['','## 求解时间构成（诊断轮，多列）','',
                '| 后端 | 流程 | 记录 | 步数 | 总时间中位数 ms | 预条件/总 | 最小二乘/总 | 更新/总 | 设备复核 | 主机回退 | 回退 ms |',
                '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in parts:
            if r['backend']:
                lines.append(f"| {r['backend']} | {r['profile']} | {r['records']} | {r['steps']} | {r['total_ms']:.3f} | "
                             f"{r['pc_of_total']:.3f} | {r['ls_of_total']:.3f} | {r['update_of_total']:.3f} | {r['device_checks']} | "
                             f"{r['host_fallbacks']} | {r['fallback_ms']:.3f} |")
    lines+=['','## 决策代价','','| 模式 | 单元 | 在线中位数 ms | 90% 分位 ms | 门控假设 ms |','|---|---:|---:|---:|---:|']
    for r in read(folder/'decision_costs.csv'):
        if r['kind']=='cost':
            lines.append(f"| {r['label']} | {r['cells']} | {float(r['online_ms']):.4f} | {float(r['online_p90_ms']):.4f} | {float(r['assumed_ms']):.4f} |")
    lines+=['','## 切换四类（含单列与复用 16 次，相对列宽、三因素默认、规模列宽查表分别统计）','',
            '| 策略 | 参照 | 组数 | 未扫同路 | 未扫换路 | 已扫同路 | 已扫换路 |','|---|---|---:|---:|---:|---:|---:|']
    for r in read(folder/'decision_costs.csv'):
        if r['kind']=='classes':
            lines.append(f"| {r['label']} | {r['reference']} | {r['cells']} | {r['unpaid_same']} | {r['unpaid_switched']} | "
                         f"{r['paid_same']} | {r['paid_switched']} |")
    lines+=['','## 回退层次（决策证据到达的最深链级；-1 为未读取）','','| 策略 | 层次 | 单元 | 付费 | 换路 |','|---|---|---:|---:|---:|']
    for r in read(folder/'decision_costs.csv'):
        if r['kind']=='level':
            lines.append(f"| {r['label']} | {r['informed_level']} | {r['cells']} | {r['paid']} | {r['switched']} |")
    lines+=['','## 主任务长尾信号覆盖','','真值为最长行至少 256 项且行长变异系数至少 1.5。'
            'DP 用抽样最长行至少 128 项作代理信号，DT/DPT 读取精确行指针统计，D0/DB 不读结构。'
            '下表衡量可见信息，不以换核推断检出率。','',
            '| 策略 | 长尾组 | 可见正信号 | 已读无信号 | 长尾未读 | 非长尾误报 | 已读组触发比 | 长尾检出比 | 已读长尾检出比 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in read(folder/'decision_costs.csv'):
        if r['kind']=='tail_visibility' and r['scope']=='primary':
            lines.append(f"| {r['label']} | {r['tail_cells']} | {r['tp']} | {r['fn']} | {r['unread_tail']} | {r['fp']} | "
                         f"{g(r['trigger_share'])} | {g(r['detection_share'])} | {g(r['read_detection'])} |")
    lines+=['','## 最低检查集','',
            f'| 矩阵 | k/N | 付费 | 模式 | 默认路 | 最终路 | adaptive_v7 总时间 ms | width_v7 | scale_v7 | 三因素默认 | adaptive_v6 | cuSPARSE | G7 ({fixed}) |',
            '|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in checks:
        if r['matrix']:
            col=lambda m:'-' if r[m+'_total_ms']=='' else f"{float(r[m+'_total_ms']):.3f}"
            lines.append(f"| {r['matrix']} | {r['k']}/{r['N']} | {r['paid']} | {r['mode']} | {r['default']} | {r['final']} | "
                         f"{col(V)} | {col(W)} | {col('scale_v7')} | {col('scale_budget_v7')} | {col(OLD_V6)} | {col(C)} | {col(fixed)} |")
    clock=json.loads((folder/'clock.json').read_text(encoding='utf8'))
    lines+=['','## 时钟核对（WSL 单调时钟 ÷ 墙钟 / 主机时钟 / 设备事件）','',
            f"偏差超过 2% 的项：{clock['deviations'] if clock['deviations'] else '无'}。偏差只标注绝对时间不确定，不做事后缩放。",'',
            '| 时刻 | 时钟源 | 单调÷墙钟 | 单调÷主机 | 单调÷事件 | 事件 ms | 单调 ms |','|---|---|---:|---:|---:|---:|---:|']
    for r in read(folder/'clock_check.csv'):
        lines.append(f"| {r['moment']} | {r['clocksource']} | {g(r['monotonic_over_wall'])} | {g(r['monotonic_over_host'])} | "
                     f"{g(r['monotonic_over_event'])} | {ms(r['event_ms'])} | {ms(r['monotonic_ms'])} |")
    jit=[r for r in read(folder/'jitter.csv') if r['matrix']]
    flagged=[r for r in jit if r['flagged']=='1']
    lines+=['','## 计时抖动（主任务 IQR ÷ 中位数；重复策略差异）','']
    if jit:
        med=lambda m:float(np.median([float(r['iqr_over_median']) for r in jit if r['method']==m])) if any(r['method']==m for r in jit) else None
        lines+=[f"- adaptive_v7 主任务 {sum(1 for r in jit if r['method']==V)} 组，IQR/中位数 > 15% 的 {sum(1 for r in flagged if r['method']==V)} 组；"
                f"cuSPARSE 同口径 {sum(1 for r in flagged if r['method']==C)} 组；重复策略与正式差 > 10% 的 {sum(1 for r in flagged if r['method']=='v7_repeat')} 组。",
                f"- IQR/中位数的中位数：V7 {g(med(V))}，cuSPARSE {g(med(C))}。"]
    lines+=[f"- 27 轮诊断：{'已执行，见 diagnostic27_* 文件' if list(folder.glob('diagnostic27_*_raw.csv')) else '未触发'}。"]
    peaks=json.loads((folder/'public7_memory_peak.json').read_text(encoding='utf8'))['peaks'] if (folder/'public7_memory_peak.json').exists() else {}
    if peaks:
        lines+=['','## 峰值显存（public7 矩形，每 50 ms 轮询）','','| 矩形 | 峰值已用 MiB | 样本数 |','|---|---:|---:|']
        for tag,v in sorted(peaks.items()):
            lines.append(f"| {tag} | {v['device_used_peak']/2**20:.0f} | {v['samples']} |")
    lines+=['','## 核资源（cuFuncGetAttribute；硬件计数器不可用）','','| 核 | 寄存器 | 局部内存 B | 共享内存 B |','|---|---:|---:|---:|']
    for r in kres:
        lines.append(f"| {r['kernel']} | {r['num_regs']} | {r['local_size_bytes']} | {r['shared_size_bytes']} |")
    lines+=['','## 摊销（校准与建表用时 ÷ 主组合的净节省）','','| 项目 | 秒 | 净节省 ms | 需要的完整评估次数 |','|---|---:|---:|---:|']
    for r in amort:
        s='-' if r['seconds']=='' else f"{float(r['seconds']):.1f}"
        saved='-' if r['saved_ms']=='' else f"{r['saved_ms']:.3f}"
        need='-' if r['workloads_to_amortize']=='' else f"{r['workloads_to_amortize']:.1f}"
        lines.append(f"| {r['item']} | {s} | {saved} | {need} |")
    space_path=folder/'candidate_space.csv'
    if space_path.exists():
        lines+=['','## 校准三折候选空间诊断（每池最优耗时 ÷ 该池列宽路径耗时）','',
                '| 池 | 同样本 | 三折 | 相对 R6 池增益（同样本） | 相对 R6 池增益（三折） |','|---|---:|---:|---:|---:|']
        space=read(space_path)
        for pool in list(dict.fromkeys(r['pool'] for r in space)):
            part=[r for r in space if r['pool']==pool]
            for label,sel in (('全部',part),('窄列',[r for r in part if int(r['k'])<=32]),('宽列',[r for r in part if int(r['k'])>=64])):
                if sel:
                    lines.append(f"| {pool} {label} | {_gm([float(r['same_sample']) for r in sel]):.3f} | "
                                 f"{_gm([float(r['crossfit']) for r in sel]):.3f} | {_gm([float(r['gain_same_sample']) for r in sel]):.3f} | "
                                 f"{_gm([float(r['gain_crossfit']) for r in sel]):.3f} |")
    fails=[r for r in read(folder/'failures.csv') if r['kind']]
    if fails:
        lines+=['','## 未完成项','','| 类型 | 块 | 矩阵 | k | 右端 | 方法 | 状态 | 原因 | 误差 rel / comp |','|---|---|---|---|---|---|---|---|---|']
        for r in fails:
            lines.append(f"| {r['kind']} | {r['block']} | {r['matrix']} | {r['k']} | {r['rhs']} | {r['method']} | "
                         f"{r['status']} | {r['reason']} | {r['rel']} / {r['component']} |")
    (folder/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
