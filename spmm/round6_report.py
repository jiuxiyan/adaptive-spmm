"""R6 evidence tables and the Chinese summary of one campaign.

The global fixed reference and the ablations come from round6_score.
No policy is tuned here. The tables come from the raw and
median records of the run, from the frozen tables replayed on the exported
features, and from round6_score for the primary endpoints.
"""
from collections import defaultdict
import csv
import json
from math import log
from pathlib import Path

import numpy as np

from . import dispatch_v6 as d6
from . import round6 as p
from . import round6_design as design
from . import round6_score as score
from .experiment import write_rows
from .stats import read

C,W,V='cusparse','width_v6','adaptive_v6'
STEPS=('tail_cta','merge4','sorted_vec')
METRICS=('av','prepare_av','full')
TRIGGER=(V,'v6_no_tail','v6_no_overlap','v6_no_sort','v6_no_new')
CHECKS=(('block256k',16,1),('block256k',64,32),('poisson1m',32,32),('poisson1m',64,32),
        ('fanout8192',32,32),('fanout8192',64,32),('web-Google-in',128,32),('hold5_overlap',128,32),
        ('web-NotreDame',64,32))
# Protocol 3.1: the 2x2 column distribution x sharing design, the long-row pairs and the block pairs.
FACTORIAL={'fit6':('fit6_local_disjoint','fit6_local_shared','fit6_scatter_disjoint','fit6_scatter_shared'),
           'hold6':('hold6_local_disjoint','hold6_local_shared','hold6_scatter_disjoint','hold6_scatter_shared')}
PAIRS={'fit6':(('fit6_tail_disjoint','fit6_tail_shared'),('fit6_block_local','fit6_block_scatter')),
       'hold6':(('hold6_hubs_disjoint','hold6_hubs_shared'),('hold6_block_local','hold6_block_scatter'))}


def _table(rows):
    """Every row of one table gets the same columns."""
    keys=list(dict.fromkeys(k for r in rows for k in r))
    return [{**{k:'' for k in keys},**r} for r in rows]


def _trials(folder,smoke):
    """Trial totals of every evaluation record, in trial order."""
    rounds=p.ROUNDS if not smoke else p.SMOKE['rounds']
    out={}
    for phase,block in p.rectangles(smoke):
        if phase not in p.TEST:
            continue
        with (folder/f'{phase}_{block}_raw.csv').open(encoding='utf8',newline='') as f:
            for r in csv.DictReader(f):
                cell=out.setdefault((r['matrix'],int(r['k']),int(r['N']),r['method']),[None]*rounds)
                cell[int(r['trial'])]=float(r['total_ms'])
    return out


def _detail(trials,cells,base,cand):
    """Facts from the trials of the kept cells: cells won in at least seven of
    nine rounds, the relative spread of both sides, the best and the worst
    cell, the largest loss and the largest gain in milliseconds."""
    x=np.array([trials[matrix,k,n,base] for matrix,k,n in cells])
    y=np.array([trials[matrix,k,n,cand] for matrix,k,n in cells])
    mx=np.median(x,axis=1);my=np.median(y,axis=1)
    spread=lambda v:float(np.median((np.percentile(v,75,axis=1)-np.percentile(v,25,axis=1))/np.median(v,axis=1)))
    ratio=np.log(mx/my);gain=my-mx
    best=int(np.argmax(ratio));worst=int(np.argmin(ratio))
    label=lambda i:f'{cells[i][0]} {cells[i][1]}/{cells[i][2]}'
    return dict(wins_7of9=int(((y<x).sum(1)>=np.ceil(7*x.shape[1]/9)).sum()),spread_baseline=spread(x),
                spread_candidate=spread(y),best=float(np.exp(ratio[best])),best_cell=label(best),
                worst=float(np.exp(ratio[worst])),worst_cell=label(worst),
                max_loss_ms=float(max(gain.max(),0.)),max_loss_cell=label(int(np.argmax(gain))),
                max_gain_ms=float(max(-gain.min(),0.)),max_gain_cell=label(int(np.argmin(gain))))


def _pools(k):
    """The old pool (R5 pool and direct_vec, a candidate in both arms), each
    single addition, the full pool and each leave-one-out."""
    old=tuple(design.old.candidates(k))+(('direct_vec',) if k in design.WIDTHS['wide'] else ())
    full=tuple(design.candidates(k))
    return ([('old',old)]+[('plus_'+m,tuple(dict.fromkeys(old+(m,)))) for m in STEPS if m in full]
            +[('full',full)]+[('without_'+m,tuple(x for x in full if x!=m)) for m in STEPS if m in full])


def _gm(values):
    return float(np.exp(np.log(values).mean()))


def candidate_space(records):
    """Calibration three-fold candidate space of every pool. For each matrix
    the best path of the pool is chosen on six trials and scored on the three
    held trials of each fold, against the pool's own width path on the same
    trials; the same-sample oracle is listed next to it. The gain is the best
    path of the old pool, chosen the same way, over the best path of this pool."""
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
                                crossfit=_gm(np.array(folds)),gain_same_sample=_gm(gain),
                                gain_crossfit=_gm(np.array(gains))))
    return out


def _load(folder,smoke):
    meta={};values={}
    for phase,block in p.rectangles(smoke):
        if phase in p.CAL:
            continue
        tag=f'{phase}_{block}'
        meta.update({r['matrix']:dict(r,phase=phase) for r in read(folder/f'{tag}_matrices.csv')})
        for r in read(folder/f'{tag}_median.csv'):
            values[r['matrix'],int(r['k']),int(r['N']),r['method']]=r
    return meta,values


def _tail(r):
    return float(r['ptr_longest'])>=256 and float(r['ptr_cv'])>=1.5


def _tags(meta,matrix,k,n):
    """Only stratify the primary workload. Keep the other two scopes separate."""
    scope=design.scope(k,n)
    if scope!='primary':
        return [scope]
    r=meta[matrix]
    cohort='regression' if r['phase'] in design.REGRESSION else r['phase']
    return [scope,cohort,f'k={k}',f'N={n}','source='+r['phase'],f"scale={d6.scale(int(r['rows']))}",
            'tail' if _tail(r) else 'no_tail','overlap' if float(r['probe_overlap'])>=1.25 else 'no_overlap',
            'million_rows' if int(r['rows'])>=1000000 else 'under_million']


def operators(folder,smoke,fixed=None,test_best=None):
    """Every schedule against its references on all cells, by scope and by
    stratum, with the unit bootstrap of round6_score and the trial facts of
    _detail, plus the two largest gains removed from the primary cells."""
    if not smoke and fixed is None:
        refs=score.score(folder)['fixed']
        fixed,test_best=refs['selected'],refs['test_best']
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
        return dict(**score.paired(a,b,lab),**_detail(trials,keep,base,cand))
    pairs=[(C,m) for m in design.BASE if m not in (C,'packed_cusparse')]
    pairs+=[(W,V),(C,V),(C,W),(W,'scale_budget_v6'),('scale_budget_v6',V),('adaptive_v5',V),('v5_fixed',V)]
    pairs+=[(m,V) for m in design.SCHEDULES if m not in (V,)]
    pairs+=[(W,m) for m in design.SCHEDULES if m not in (W,)]
    if fixed:
        pairs+=[(fixed,m) for m in (*d6.FREE,V)]
    if test_best:
        pairs.append((test_best,V))
    rows=[]
    for tag in sorted(cells):
        for base,cand in dict.fromkeys(pairs):
            row=paired(tag,base,cand)
            if row:
                rows.append(dict(scope=tag,baseline=base,candidate=cand,**row))
    for base in ((fixed,W,C) if fixed else (W,C)):
        row=paired('primary',base,V,drop=2)
        if row:
            rows.append(dict(scope='primary_without_two_largest_gains',baseline=base,candidate=V,**row))
    return rows


def decisions(folder,smoke):
    """Decision cost of each mode from the online calibration check; the paid
    and switched shares of every fitted schedule; the four switch classes
    against width_v6 and against the scale default (protocol 5.3, denominators
    kept apart). Tail visibility is measured against independent CSR labels."""
    rows=[]
    online=read(folder/'online_check.csv')
    for mode in d6.MODES:
        sel=[r for r in online if r['mode']==mode]
        if sel:
            ms=[float(r['online_ms']) for r in sel]
            rows.append(dict(kind='cost',label=mode,k='',N='',cells=len(sel),paid='',
                             switched='',online_ms=float(np.median(ms)),online_p90_ms=float(np.quantile(ms,.9)),
                             assumed_ms=float(np.median([float(r['assumed_ms']) for r in sel]))))
    selection=read(folder/'selection.csv')
    for method in TRIGGER:
        sel=[r for r in selection if r['method']==method]
        if not sel:
            continue
        for r in sel:
            paid=r['paid']=='1';moved=r['final']!=r['default']
            rows.append(dict(kind='class',label=method,k=r['k'],N=r['N'],cells=1,
                             paid=int(paid),switched=int(moved),online_ms=float(r['decision_ms']),
                             online_p90_ms='',assumed_ms=''))
        for k in sorted({int(r['k']) for r in sel}):
            for n in sorted({int(r['N']) for r in sel}):
                part=[r for r in sel if int(r['k'])==k and int(r['N'])==n]
                rows.append(dict(kind='share',label=method,k=k,N=n,cells=len(part),
                                 paid=float(np.mean([r['paid']=='1' for r in part])),
                                 switched=float(np.mean([r['final']!=r['default'] for r in part])),
                                 online_ms=float(np.median([float(r['decision_ms']) for r in part])),
                                 online_p90_ms='',assumed_ms=''))
        # Unpaid and on the reference path, paid and on it, unpaid and off it, paid and off it.
        for reference,method_ref in (('width',W),('scale_default','scale_budget_v6')):
            ref={(r['matrix'],int(r['k']),int(r['N'])):r['chosen'] for r in selection if r['method']==method_ref}
            count=[0,0,0,0]
            for r in sel:
                key=(r['matrix'],int(r['k']),int(r['N']))
                if key in ref:
                    count[2*int(r['paid']=='1')+int(r['final']!=ref[key])]+=1
            rows.append(dict(kind='classes',label=method,reference=reference,k='',N='',cells=sum(count),
                             unpaid_same=count[0],unpaid_switched=count[1],paid_same=count[2],paid_switched=count[3]))
    meta,_=_load(folder,smoke)
    for method in TRIGGER:
        rows.extend(tail_visibility(meta, selection, method))
    return rows


def tail_visibility(meta, selection, method):
    """Diagnostic visibility, not a claim that the policy classified a tail.

    DP supplies the sampled-long flag (>=128), *not* the full CSR label.
    DT/DPT have exact pointer statistics. No-scan cells abstain. Compare
    each against >=256 and CV >=1.5, independently of route and baseline.
    """
    out=[]
    for scope in ('primary','reuse16','single'):
        counts=dict(tp=0,fp=0,tn=0,fn=0,unread_tail=0,unread_other=0)
        for r in selection:
            if r['method']!=method or design.scope(int(r['k']),int(r['N']))!=scope:
                continue
            a=meta[r['matrix']]
            truth=_tail(a)
            mode=r['mode']
            if mode=='D0':
                counts['unread_tail' if truth else 'unread_other']+=1
                continue
            if mode not in ('DT','DPT','DP'):
                raise ValueError('unknown decision mode')
            signal=(float(a['probe_sampled_longest'])>=d6.LONG if mode=='DP' else truth)
            counts[('tp' if truth else 'fp') if signal else ('fn' if truth else 'tn')]+=1
        if sum(counts.values()):
            positives=counts['tp']+counts['fn']+counts['unread_tail']
            out.append(dict(kind='tail_visibility',label=method,scope=scope,cells=sum(counts.values()),
                            tail_cells=positives,**counts,
                            signal_coverage=counts['tp']/positives if positives else ''))
    return out


def solvers(folder):
    """With the algorithm fixed, every backend against adaptive_v6 on three
    boundaries: AV only, prepare plus AV of the same round, and the complete
    solve. Units are systems and widths where every trial of both converged."""
    groups=defaultdict(list)
    for r in read(folder/'solve_raw.csv'):
        groups[r['matrix'],int(r['rhs']),r['method']].append(r)
    med={key:dict(av=float(np.median([float(x['av_ms']) for x in runs])),
                  prepare_av=float(np.median([float(x['prepare_ms'])+float(x['av_ms']) for x in runs])),
                  full=float(np.median([float(x['total_ms']) for x in runs])))
         for key,runs in groups.items() if all(x['ok']=='True' for x in runs)}
    failed=sorted({key for key,runs in groups.items() if not all(x['ok']=='True' for x in runs)})
    rows=[]
    def add(ls,base,cand):
        for metric in METRICS:
            a=[];b=[];lab=[]
            for (name,rhs,method),v in sorted(med.items()):
                x=med.get((name,rhs,f'{base}:{ls}'))
                if method==f'{cand}:{ls}' and x:
                    a.append(x[metric]);b.append(v[metric]);lab.append(name)
            if a:
                rows.append(dict(ls=ls,baseline=base,candidate=cand,metric=metric,
                                 **score.paired(a,b,lab)))
    for ls in design.LS:
        for base in design.BACKENDS:
            if base!=V:
                add(ls,base,V)
    # The least-squares mode with the backend fixed.
    for backend in design.BACKENDS:
        for ls in design.LS:
            for metric in METRICS:
                a=[];b=[];lab=[]
                for (name,rhs,method),v in sorted(med.items()):
                    x=med.get((name,rhs,f'{backend}:svd'))
                    if method==f'{backend}:{ls}' and x:
                        a.append(x[metric]);b.append(v[metric]);lab.append(name)
                if a:
                    rows.append(dict(ls=ls,baseline=f'{backend}:svd',candidate=f'{backend}:{ls}',metric=metric,
                                     **score.paired(a,b,lab)))
    return rows,failed


def triggers(folder,tables):
    """The adaptive decision of every system and width: whether features were
    read, whether the path changed, and whether it differs from width_v6."""
    run=json.loads((folder/'solve_run.json').read_text())
    model=tables[V]
    rows=[]
    for name,f in run['features'].items():
        pc=run['matrices'][name]['pc']
        for rhs in run['widths']:
            trace={}
            final=model.entry(f,rhs,p.HINT[pc],V,trace)
            width=tables[W].entry(f,rhs,p.HINT[pc],W)
            rows.append(dict(matrix=name,rhs=rhs,pc=pc,mode=trace['mode'],default=trace['default'],final=final,
                             width=width,paid=int(trace['mode']!='D0'),switched=int(final!=trace['default']),
                             vs_width=int(final!=width)))
    return rows


def minimum_check(folder,tables,smoke):
    """The nine cells of the task book: path, paid scan, default and final
    path, prepare and total time of adaptive_v6 against its references."""
    meta,values=_load(folder,smoke)
    rows=[]
    for name,k,n in CHECKS:
        if (name,k,n,W) not in values:
            continue
        trace={}
        final=tables[V].entry(meta[name],k,n,V,trace)
        row=dict(matrix=name,k=k,N=n,mode=trace['mode'],paid=int(trace['mode']!='D0'),default=trace['default'],
                 final=final,decision_ms=trace['decision_ms'])
        for m in (V,W,'scale_budget_v6','v5_fixed',C):
            r=values.get((name,k,n,m))
            row[m+'_prepare_ms']=float(r['prepare_ms']) if r else ''
            row[m+'_total_ms']=float(r['total_ms']) if r else ''
        rows.append(row)
    return rows


def device(folder):
    state=json.loads((folder/'gpu_state.json').read_text())
    return [dict(r) for r in state]


def new_paths(records,smoke=False):
    """Calibration value of each new path (protocol 4.1), on the same trials.
    Per cell (matrix, k, N) the old pool is the R5 pool plus direct_vec. Listed
    per path, column block and count: cells where it beats the old pool's
    fastest path by more than 5 percent and the milliseconds that would save,
    how often it is the fastest of the full pool or within 5 percent of that,
    its worst regression, and whether choosing it on six trials of each fold
    keeps the advantage on the three held trials."""
    counts=p.SMOKE['counts'] if smoke else design.COUNTS
    cells=[]
    for k in sorted(records):
        names=sorted(records[k])
        old=tuple(design.old.candidates(k))+(('direct_vec',) if k in design.WIDTHS['wide'] else ())
        full=tuple(design.candidates(k))
        for n in counts:
            T={m:np.array([[q+n*c for q,c in records[k][x]['times'][m][n]] for x in names]) for m in set(full)|set(old)}
            med={m:np.median(t,axis=1) for m,t in T.items()}
            prev=np.min([med[m] for m in old],axis=0);best=np.min([med[m] for m in full],axis=0)
            for i,x in enumerate(names):
                for m in STEPS:
                    if m not in full:
                        continue
                    win=med[m][i]<prev[i]/1.05;picked=kept=0
                    if win:
                        for fold in range(3):
                            held=np.arange(T[m].shape[1])%3==fold
                            fit={c:np.median(t[i,~held]) for c,t in T.items()}
                            test={c:np.median(t[i,held]) for c,t in T.items()}
                            if min(full,key=fit.get)==m:
                                picked+=1
                                kept+=test[m]<=test[min(old,key=fit.get)]
                    cells.append(dict(path=m,k=k,N=n,matrix=x,win5=int(win),fastest=int(med[m][i]<=best[i]),
                                      near=int(med[m][i]<=1.05*best[i]),saved_ms=float(max(prev[i]-med[m][i],0.)),
                                      ratio=float(med[m][i]/prev[i]),fold_picks=picked,fold_kept=kept))
    rows=[]
    for m in STEPS:
        for scope,ks in (('all',set(records)),('narrow',set(design.WIDTHS['base'])),
                         ('wide',set(design.WIDTHS['wide']))):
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
    """Offline sensitivity of the frozen schedules (protocol 5.3): the same
    cells and the same trees decide with one feature family left unused. The
    time is the measured calibration time of the chosen path, with and
    without the decision cost the complete model assumed. Not an online
    timing, and not a refit."""
    counts=p.SMOKE['counts'] if smoke else design.COUNTS
    rows=[]
    for method in TRIGGER[:3]:
        model=tables[method]
        for label,family in (('without_DP_features','DP'),('without_DT_features','DT'),('without_features','DPT')):
            plain=[];net=[];cells=switched=0
            for k in model.width:
                for name in sorted(records[k]):
                    x=records[k][name]
                    for n in counts:
                        trace={}
                        full=model.entry(x['row'],k,n,method,trace)
                        hide=tuple(i for i,f in enumerate(model.features.get(trace.get('mode'),()))
                                   if f in d6.FEATURES[family])
                        if trace.get('mode')=='D0' or not hide:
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
    """Where the time of a solve goes (protocol 7.5). Diagnostic rounds only,
    multi-column systems that converged. Shares are sums over the records:
    preconditioner, least squares, FP64 update, AV and true-residual checks
    are measured; the rest is transfer, initialization and control."""
    groups=defaultdict(list)
    for r in read(folder/'solve_diagnostics.csv'):
        if int(r['rhs'])>1 and r['ok']=='True':
            groups[r['method']].append(r)
    fields=('prepare_ms','av_ms','pc_ms','ls_ms','update_ms','verify_ms')
    rows=[]
    for method,runs in sorted(groups.items()):
        backend,ls=method.split(':')
        steps=sum(int(x['steps']) for x in runs)
        total=sum(float(x['total_ms']) for x in runs)
        part={f:sum(float(x[f]) for x in runs) for f in fields}
        part['unclassified_ms']=total-sum(part.values())
        rows.append(dict(method=method,backend=backend,ls=ls,records=len(runs),steps=steps,
                         total_ms=float(np.median([float(x['total_ms']) for x in runs])),
                         av_per_step_ms=part['av_ms']/steps,pc_per_step_ms=part['pc_ms']/steps,
                         ls_per_step_ms=part['ls_ms']/steps,update_per_step_ms=part['update_ms']/steps,
                         **{f[:-3]+'_share':part[f]/total for f in (*fields,'unclassified_ms')}))
    return rows


def amortization(ops,status,fixed=None):
    """Building the tables against what they save (protocol 6): calibration
    and fitting time, and the net saving of adaptive_v6 over the primary
    cells, with the number of such workloads that repays the tables."""
    cal=status['calibration_wall_seconds'];fit=status.get('fit_seconds') or 0.
    rows=[dict(item='calibration',seconds=cal,saved_ms='',workloads_to_amortize=''),
          dict(item='fit',seconds=fit,saved_ms='',workloads_to_amortize=''),
          dict(item='nested_replay',seconds=status.get('nested_seconds') or '',saved_ms='',workloads_to_amortize='')]
    for r in ops:
        if r['scope']=='primary' and r['candidate']==V and r['baseline'] in (fixed,W,C,'scale_budget_v6'):
            rows.append(dict(item=f'{V} over {r["baseline"]}',seconds='',saved_ms=r['saved_ms'],
                             workloads_to_amortize=(cal+fit)*1000/r['saved_ms'] if r['saved_ms']>0 else ''))
    return rows


def controlled(folder,smoke):
    """Protocol 3.1 on the measured medians. factorial: the four corners and
    the log interaction (shared over disjoint for scattered columns, minus the
    same ratio for local columns) of every path, width and count. pairs: the
    long-row pairs and the block pairs, time of the second matrix over the
    first for every path."""
    factorial=[];pairs=[]
    for phase in ('fit6','hold6'):
        values={}
        for block in p.BLOCKS:
            for r in read(folder/f'{phase}_{block}_median.csv'):
                values[r['matrix'],int(r['k']),int(r['N']),r['method']]=float(r['total_ms'])
        for block in p.BLOCKS:
            widths,counts=p.settings(smoke,block)[:2]
            for k in widths:
                methods=sorted({m for (name,kk,n,m) in values if kk==k})
                for n in counts:
                    for m in methods:
                        corner={name:values.get((name,k,n,m)) for name in FACTORIAL[phase]}
                        if all(v is not None and v>0 for v in corner.values()):
                            ld,ls,sd,ss=(corner[x] for x in FACTORIAL[phase])
                            factorial.append(dict(phase=phase,k=k,N=n,method=m,local_disjoint=ld,local_shared=ls,
                                                  scatter_disjoint=sd,scatter_shared=ss,
                                                  interaction=log(ss/sd)-log(ls/ld)))
                        for first,second in PAIRS[phase]:
                            a,b=values.get((first,k,n,m)),values.get((second,k,n,m))
                            if a is not None and b is not None:
                                pairs.append(dict(phase=phase,first=first,second=second,k=k,N=n,method=m,
                                                  first_ms=a,second_ms=b,ratio=b/a))
    return factorial,pairs


def summarize(folder,smoke=False,tables=None):
    folder=Path(folder)
    endpoints=None if smoke else score.score(folder)
    fixed=endpoints['fixed']['selected'] if endpoints else None
    test_best=endpoints['fixed']['test_best'] if endpoints else None
    if tables is None:
        tables,_=p.plans(folder,smoke,replay=False)
    status=json.loads((folder/'routes.json').read_text())
    ops=_table(operators(folder,smoke,fixed,test_best))
    write_rows(folder/'round6_operators.csv',ops)
    write_rows(folder/'decision_costs.csv',_table(decisions(folder,smoke)))
    write_rows(folder/'round6_device.csv',device(folder))
    solve,failed=solvers(folder)
    if solve:
        write_rows(folder/'round6_solvers.csv',_table(solve))
    write_rows(folder/'solve_triggers.csv',triggers(folder,tables))
    check=minimum_check(folder,tables,smoke)
    write_rows(folder/'minimum_check.csv',check or [dict(matrix='',k='',N='',mode='',paid='',default='',final='',
                                                        decision_ms='')])
    parts=timing(folder)
    write_rows(folder/'solve_timing.csv',parts)
    factorial,pairs=controlled(folder,smoke)
    write_rows(folder/'factorial.csv',factorial or [dict(phase='',k='',N='',method='',local_disjoint='',
                                                        local_shared='',scatter_disjoint='',scatter_shared='',
                                                        interaction='')])
    write_rows(folder/'controlled_pairs.csv',pairs or [dict(phase='',first='',second='',k='',N='',method='',
                                                          first_ms='',second_ms='',ratio='')])
    records=d6.records(folder,strict=not smoke)
    paths=new_paths(records,smoke)
    write_rows(folder/'new_paths.csv',paths)
    hide=masked(records,tables,smoke)
    write_rows(folder/'feature_masking.csv',hide or [dict(schedule='',mask='',cells='',switched='',time_ratio='',
                                                         net_ratio='')])
    amort=amortization(ops,status,fixed)
    write_rows(folder/'amortization.csv',amort)
    if not smoke:
        write_rows(folder/'round6_endpoints.csv',[
            dict(scope=label,**{k:v for k,v in c.items() if k not in ('goal','verdict')},goal=c.get('goal',''),
                 verdict=c.get('verdict','')) for label,part in endpoints['scopes'].items() for c in part['comparisons']])
        write_rows(folder/'candidate_space.csv',candidate_space(records))
    _text(folder,ops,endpoints,solve,failed,smoke,dict(new_paths=paths,masking=hide,timing=parts,
                                                     amortization=amort,factorial=factorial))


def _text(folder,ops,endpoints,solve,failed,smoke,extra):
    """summary.md: the numbers of the four report questions, without judgement."""
    status=json.loads((folder/'routes.json').read_text())
    paths,hide,parts,amort,factorial=(extra[k] for k in ('new_paths','masking','timing','amortization','factorial'))
    lines=['# 第六轮 RTX 4060 实验摘要' + ('（小规模冒烟，不是正式结果）' if smoke else ''),'']
    fit=status.get('fit_seconds')
    lines+=['## 调度器', '',
            f"- 参数：lam={status['adaptive_v6']['lam']}，kappa={status['adaptive_v6']['kappa']}，tau={status['adaptive_v6']['tau']}",
            '- 读取特征的单元（规模档、k、复用档索引 → 模式，索引 0、1、2、3 对应 N=1、8、16、32）：'+', '.join(f'{k}→{v}' for k,v in sorted(status['gates']['adaptive_v6'].items()) if v!='D0'),
            f"- 外层整组留一回放（校准）：{json.dumps(status.get('nested'),ensure_ascii=False)}",
            f"- 用时：校准 {status['calibration_wall_seconds']:.0f} s，建表 "+('-' if fit is None else f'{fit:.0f} s'),'']
    fixed=None
    if endpoints:
        fixed=endpoints['fixed']['selected']
        test_best=endpoints['fixed']['test_best']
        primary=endpoints['scopes']['primary']
        sensitivity=next(r for r in primary['comparisons'] if r['baseline']==test_best and r['candidate']==V)
        space=primary['offline']
        selection=('原归档未提前登记这项比较，本表按新口径回算。'
                   if endpoints['fixed']['status']=='retrospective'
                   else '评估前在 design.json 记录了固定核和消融规则。')
        lines+=['## 三个目标（主复用档 N=1、8、32，多列）','',
                f"调度主对照为 {fixed}。在 40 个校准矩阵的 600 组主任务中，按九轮中位总时间的几何平均选出一个全宽自研核，所有评估组共用。{selection}",'',
                '| 指标 | 目标 | 对照 → 候选 | 加速比 | 95% 区间 | 下限判定 |','|---|---:|---|---:|---|---|']
        for c in endpoints['scopes']['primary']['comparisons']:
            if c.get('goal'):
                lines.append(f"| {c['goal']} | {endpoints['targets'][c['goal']]:.1f}× | "
                             f"{c['baseline']} → {c['candidate']} | {c['speedup']:.3f} | "
                             f"[{c['lower']:.3f}, {c['upper']:.3f}] | {c['verdict']} |")
        lines+=['',f"主表覆盖 {endpoints['scopes']['primary']['expected']} 组。"
                f"在评估集上事后选择的全局最优固定自研核为 {test_best}，"
                f"V6 相对它为 {sensitivity['speedup']:.3f}×，仅作敏感性分析。",'',
                f"相对 {fixed}，同样本逐组最快为 {space['global_fixed_best']:.3f}×，"
                f"三折留出计时为 {space['global_fixed_crossfit']:.3f}×。两者均未计入在线决策开销。",'',
                '## 调度消融（主表范围）','',
                'scale_only 仅看行数档，reuse_only 仅看复用次数，scale_reuse_only 看两者。'
                'width_v6 仅使用列宽，scale_v6 使用规模和列宽，budget_v6 使用列宽和复用次数，'
                'scale_budget_v6 同时使用三项。在线计时包含调度开销，离线回放只取所选固定路径的含准备时间。','']
        for mode,title in (('online','在线实测'),('replay','离线回放')):
            lines+=[f'### {title}','',
                    f'| 策略 | {fixed} ÷ 策略 | 95% 区间 | 胜场 / 组数 | ≥1.3× 组数 | 默认库 ÷ 策略 |',
                    '|---|---:|---|---:|---:|---:|']
            for r in endpoints['ablations']:
                if r['mode']==mode:
                    lines.append(f"| {r['policy']} | {r['speedup']:.3f} | [{r['lower']:.3f}, {r['upper']:.3f}] | "
                                 f"{r['wins']} / {r['matched']} | {r['ge13']} | {r['vs_default']:.3f} |")
            lines.append('')
    rounds=p.SMOKE['rounds'] if smoke else p.ROUNDS
    lines+=['## 分层加速比（对照 ÷ 候选，几何平均）','',
            '按来源、规模、结构、列宽和复用次数划分主组合。单列归入 single，多列复用 16 次归入 reuse16。','',
            f'| 范围 | 对照 → 候选 | 加速比 | 下限 | 上限 | 组数 | 至少 {int(np.ceil(.7*rounds))}/{rounds} 轮获胜组 | 最差组 | 最大损失 ms |',
            '|---|---|---:|---:|---:|---:|---:|---|---:|']
    key={(W,V),(C,V),(C,W),(W,'scale_budget_v6'),('scale_budget_v6',V),(V,'v6_repeat'),(V,'v6_always_probe'),
         ('adaptive_v5',V),('v5_fixed',V),(W,'adaptive_v5'),(W,'v5_fixed'),('simple_v5',V)}
    scopes=('primary','reuse16','single','public6','hold6','regression','primary_without_two_largest_gains')
    for r in ops:
        pair=(r['baseline'],r['candidate'])
        if (r['scope'] in scopes and (pair in key or r['scope']=='primary' and r['candidate']==V)) \
                or (r['baseline'] in (fixed,W,C) and r['candidate']==V):
            lines.append(f"| {r['scope']} | {r['baseline']} → {r['candidate']} | {r['speedup']:.3f} | {r['lower']:.3f} | "
                         f"{r['upper']:.3f} | {r['matched']} | {r['wins_7of9']} | {r['worst']:.3f}（{r['worst_cell']}） | "
                         f"{r['max_loss_ms']:.3f} |")
    lines+=['','## 新核在校准集上的价值（同轮同样本，相对旧池最快路径）','',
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
    lines+=['','## 固定求解算法后的后端比较','','| 最小二乘 | 对照 → adaptive_v6 | 指标 | 加速比 | 组数 |','|---|---|---|---:|---:|']
    for r in solve:
        lines.append(f"| {r['ls']} | {r['baseline']} → {r['candidate']} | {r['metric']} | {r['speedup']:.3f} | {r['units']} |")
    if failed:
        lines+=['',f'- 未收敛的系统/宽度/方法组合：{len(failed)}']
    if parts:
        lines+=['','## 求解时间构成（诊断轮，多列，guarded）','',
                '| 后端 | 记录 | 步数 | 总时间中位数 ms | 预条件 | 最小二乘 | 更新 | AV | 真残差 | 传输与控制 |',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in parts:
            if r['ls']=='guarded':
                lines.append(f"| {r['backend']} | {r['records']} | {r['steps']} | {r['total_ms']:.3f} | {r['pc_share']:.3f} | "
                             f"{r['ls_share']:.3f} | {r['update_share']:.3f} | {r['av_share']:.3f} | {r['verify_share']:.3f} | "
                             f"{r['prepare_share']+r['unclassified_share']:.3f} |")
    path=folder/'application_ablation.csv'
    if path.exists():
        lines+=['','## 应用消融（V6 + guarded，相对两种开关都关闭）','','| 配置 | 几何平均 | 最好 | 最差 | 全部收敛的单元 |','|---|---:|---:|---:|---:|']
        for r in read(path):
            lines.append(f"| {r['config']} | {float(r['geomean']):.3f} | {float(r['best']):.3f} | {float(r['worst']):.3f} | {r['all_converged']}/{r['units']} |")
    lines+=['','## 决策代价','','| 模式 | 单元 | 在线中位数 ms | 90% 分位 ms | 门控假设 ms |','|---|---:|---:|---:|---:|']
    for r in read(folder/'decision_costs.csv'):
        if r['kind']=='cost':
            lines.append(f"| {r['label']} | {r['cells']} | {float(r['online_ms']):.4f} | {float(r['online_p90_ms']):.4f} | {float(r['assumed_ms']):.4f} |")
    lines+=['','## 切换四类（含单列与复用 16 次，相对列宽和规模默认路径分别统计）','',
            '| 策略 | 参照 | 组数 | 未扫同路 | 未扫换路 | 已扫同路 | 已扫换路 |','|---|---|---:|---:|---:|---:|---:|']
    for r in read(folder/'decision_costs.csv'):
        if r['kind']=='classes':
            lines.append(f"| {r['label']} | {r['reference']} | {r['cells']} | {r['unpaid_same']} | {r['unpaid_switched']} | "
                         f"{r['paid_same']} | {r['paid_switched']} |")
    lines+=['','## 主任务长尾信号覆盖','','真值为最长行至少 256 项且行长变异系数至少 1.5。'
            'DP 用抽样最长行至少 128 项作代理信号，DT/DPT 能读取精确行指针统计。D0 未读取结构，单独列示。'
            '下表衡量可见信息，不以换核推断检出率。','',
            '| 策略 | 长尾组 | 可见正信号 | 已读但无信号 | 长尾未读 | 非长尾误报 |',
            '|---|---:|---:|---:|---:|---:|']
    for r in read(folder/'decision_costs.csv'):
        if r['kind']=='tail_visibility' and r['scope']=='primary':
            lines.append(f"| {r['label']} | {r['tail_cells']} | {r['tp']} | {r['fn']} | {r['unread_tail']} | {r['fp']} |")
    lines+=['','## 最低检查集','','| 矩阵 | k/N | 付费 | 模式 | 默认路 | 最终路 | adaptive_v6 总时间 ms | width_v6 | cuSPARSE |',
            '|---|---|---|---|---|---|---:|---:|---:|']
    for r in read(folder/'minimum_check.csv'):
        if not r['matrix']:
            continue
        g=lambda m:'-' if not r[m+'_total_ms'] else f"{float(r[m+'_total_ms']):.3f}"
        lines.append(f"| {r['matrix']} | {r['k']}/{r['N']} | {r['paid']} | {r['mode']} | {r['default']} | {r['final']} | "
                     f"{g(V)} | {g(W)} | {g(C)} |")
    if factorial:
        widths=sorted({r['k'] for r in factorial})
        lines+=['','## 受控 2×2 的对数交互项（N=32；散列共享÷散列不共享，再除以局部共享÷局部不共享）','',
                '| 阶段 | 路径 | '+' | '.join(f'k={k}' for k in widths)+' |','|---|---|'+'---:|'*len(widths)]
        for phase in ('fit6','hold6'):
            for m in sorted({r['method'] for r in factorial if r['phase']==phase}):
                cell={(r['k'],r['N']):r['interaction'] for r in factorial if r['phase']==phase and r['method']==m}
                lines.append(f"| {phase} | {m} | "+' | '.join('-' if (k,32) not in cell else f"{cell[k,32]:+.3f}" for k in widths)+' |')
    lines+=['','## 摊销（校准与建表用时 ÷ 主组合的净节省）','','| 项目 | 秒 | 净节省 ms | 需要的完整评估次数 |',
            '|---|---:|---:|---:|']
    for r in amort:
        s='-' if r['seconds']=='' else f"{float(r['seconds']):.1f}"
        saved='-' if r['saved_ms']=='' else f"{r['saved_ms']:.3f}"
        need='-' if r['workloads_to_amortize']=='' else f"{r['workloads_to_amortize']:.1f}"
        lines.append(f"| {r['item']} | {s} | {saved} | {need} |")
    if not smoke:
        lines+=['','## 校准三折候选空间诊断（含单列与复用 16 次，每池最优耗时 ÷ 该池列宽路径耗时）','',
                '| 池 | 同样本 | 三折 | 相对旧池增益（同样本） | 相对旧池增益（三折） |','|---|---:|---:|---:|---:|']
        space=read(folder/'candidate_space.csv')
        pools=list(dict.fromkeys(r['pool'] for r in space))
        for pool in pools:
            part=[r for r in space if r['pool']==pool]
            for label,sel in (('全部',part),('窄列',[r for r in part if int(r['k'])<=32]),('宽列',[r for r in part if int(r['k'])>=64])):
                if sel:
                    lines.append(f"| {pool} {label} | {_gm([float(r['same_sample']) for r in sel]):.3f} | "
                                 f"{_gm([float(r['crossfit']) for r in sel]):.3f} | {_gm([float(r['gain_same_sample']) for r in sel]):.3f} | "
                                 f"{_gm([float(r['gain_crossfit']) for r in sel]):.3f} |")
    (folder/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
