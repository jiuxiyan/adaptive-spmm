"""R5. Compile width, reuse, scale and structure plans from independent calibration.

A candidate is a complete path (upload, layout, kernel). Every path cost is a
per-matrix median of prepare and call time. Inside one calibration group
(matrix, width, horizon) costs are divided by the geometric mean of the pool
and compared in the log domain, so large inputs do not dominate by absolute
milliseconds. No test or hold-out timing, name or label is read here.
"""
from collections import defaultdict
from math import isclose, isfinite, log
from statistics import fmean, median
import hashlib
import json
from pathlib import Path

import numpy as np

from . import dispatch_v4 as d4
from .cpu_backend import native
from .dispatch_v3 import HORIZONS, horizon
from .round5_design import REUSE as ARCHIVED_COUNTS, candidates
from .stats import read

LARGE_ROWS=196608
SCALES=('mid','large_lo','large_hi')
LAMBDAS=(0,1,3)
MARGINS=(0.,.02,.05)
# Band and scatter twins share a seed and value multiset: hold both out together.
PAIRS=(('fit5_local512','fit5_scatter512'),('fit5_local1m','fit5_scatter1m'))
# R5b. adaptive_v5 is the family chosen on calibration validation (schedule_v5);
# v5_initial keeps the rule of the original plan, and the pool ablations and the
# old prior stay with that rule.
V5=('width_v5','budget_v5','adaptive_v5','simple_v5','v5_initial','v5_conservative','v5_knn','v5_trees',
    'v5_no_transfer','v5_no_wide','v5_custom','v5_oldprior')
FIT_MODES=('v5_initial','v5_no_transfer','v5_no_wide','v5_custom')
SHARED={'width_v5':'v5_initial','budget_v5':'v5_initial','adaptive_v5':'adaptive_v5',
        'simple_v5':'simple_v5',
        'v5_initial':'v5_initial','v5_conservative':'v5_conservative','v5_knn':'v5_knn','v5_trees':'v5_trees',
        'v5_no_transfer':'v5_no_transfer','v5_no_wide':'v5_no_wide','v5_custom':'v5_custom',
        'v5_oldprior':'v5_oldprior'}
MODES=V5+('width_v4','adaptive_v4')
PHASES=('cal','train','tune','fit5')
BLOCKS={'base':(1,4,16,32),'wide':(64,128)}
FEATURES=('excess128','pair_match','narrow_share','kind4','s5_mean','s5_cv','s5_longest',
          'local_span','overlap','sampled_items','sampled_groups','union4_reuse','union4_fill',
          'union2_reuse','union2_fill','scan_ms','heavy_ms',
          'ptr_mean','ptr_cv','ptr_longest','ptr_excess','ptr_long','ptr_empty','ptr_ms')


def csr_bytes(row):
    return 4*(int(row['rows'])+1)+8*int(row['nnz'])


def _signature(A):
    out=np.empty(10,np.float64)
    j=int(native().signature5(A.shape[0],A.indptr.ctypes.data,A.indices.ctypes.data,out.ctypes.data))
    return j,out


def scan(A):
    """Decision-time features: one native pass, fixed sampling, name independent."""
    j,out=_signature(A)
    return dict(kind=d4.KINDS[j],rows=A.shape[0],nnz=int(A.nnz),mean=float(out[3]),cv=float(out[4]),
                longest=float(out[5]),span=float(out[6]),overlap=float(out[7]),groups=int(out[9]))


def pointer(A):
    """R5b. Pointer-only row statistics, no index read: mean, CV, longest,
    share of nnz beyond 128 per row, share of nnz in rows >= 256, empty share."""
    out=np.empty(6,np.float64)
    native().pointer_stats(A.shape[0],A.indptr.ctypes.data,out.ctypes.data)
    return out


def features(A):
    """Persisted record. The decision-scan timing is outside every benchmark."""
    from .experiment import clock,ms
    lib=native()
    times=[];heavy=[];pts=[]
    for _ in range(3):
        start=clock();scan(A);times.append(ms(start))
        start=clock();lib.heavy_rows(A.shape[0],A.indptr.ctypes.data);heavy.append(ms(start))
    for _ in range(5):
        start=clock();p=pointer(A);pts.append(ms(start))
    j,out=_signature(A)
    m,nnz=A.shape[0],int(A.nnz)
    u4=int(lib.union_size(m,4,A.indptr.ctypes.data,A.indices.ctypes.data)) if nnz else 0
    u2=int(lib.union_size(m,2,A.indptr.ctypes.data,A.indices.ctypes.data)) if nnz else 0
    return dict(excess128=int(out[0]),pair_match=float(out[1]),narrow_share=float(out[2]),
                kind4=d4.KINDS[j],s5_mean=float(out[3]),s5_cv=float(out[4]),s5_longest=float(out[5]),
                local_span=float(out[6]),overlap=float(out[7]),sampled_items=int(out[8]),
                sampled_groups=int(out[9]),union4_reuse=nnz/u4 if u4 else 0.,
                union4_fill=4*u4/nnz if nnz else 0.,union2_reuse=nnz/u2 if u2 else 0.,
                union2_fill=2*u2/nnz if nnz else 0.,scan_ms=median(times),heavy_ms=median(heavy),
                ptr_mean=float(p[0]),ptr_cv=float(p[1]),ptr_longest=float(p[2]),ptr_excess=float(p[3]),
                ptr_long=float(p[4]),ptr_empty=float(p[5]),ptr_ms=median(pts))


def bucket(row,split):
    """R4 row boundary, then a split of large inputs by CSR bytes."""
    rows=int(row['rows'])
    if rows<LARGE_ROWS:
        return 'mid'
    return 'large_lo' if csr_bytes(row)<=split else 'large_hi'


def _inventory(phase):
    """Names of the independent calibrators of a phase; never an evaluation input."""
    from . import dispatch_v3 as d3, round5_inputs as r5
    if phase=='fit5':
        return {s.name for s in r5.FIT}
    return set({'cal':d3.FAMILIES,'train':d3.EXTRA,'tune':d4.FIT}[phase])


def units(names):
    """Leave-one-out units: matrices, seeded twins held out together."""
    partner={x:y for x,y in PAIRS}
    partner.update({y:x for x,y in PAIRS})
    seen=set()
    for name in names:
        if name in seen:
            continue
        group=tuple(sorted((name,partner[name]))) if name in partner else (name,)
        seen.update(group)
        yield group


def _reference_hashes(phase):
    """Identifiers only. Never import timings from a historical experiment."""
    from .round5_inputs import HIST, MANIFEST
    if phase=='fit5':
        rows=(r for r in read(MANIFEST) if r['phase']==phase)
    else:
        rows=read(HIST/f'{phase}_matrices.csv')
    return {r['matrix']:r['sha256'] for r in rows}


def calibration(folder,phases=PHASES,blocks=BLOCKS,*,baseline_counts=None):
    """Per-matrix records of this run's calibration rectangles; nothing else."""
    folder=Path(folder)
    records=defaultdict(dict)
    for phase in phases:
        allowed=_inventory(phase)
        for block in blocks:
            spec=json.loads((folder/f'{phase}_{block}_run.json').read_text())
            rows=read(folder/f'{phase}_{block}_matrices.csv')
            meta={r['matrix']:r for r in rows}
            if len(meta)!=len(rows) or not set(meta)<=allowed:
                raise ValueError('unexpected calibration matrix in '+phase)
            counts=tuple(spec['counts']) if baseline_counts is None else baseline_counts
            if baseline_counts is not None:
                if set(meta)!=allowed or {n:r['sha256'] for n,r in meta.items()}!=_reference_hashes(phase):
                    raise ValueError('V5 baseline requires the original calibration inputs: '+phase)
                if (tuple(spec['widths'])!=blocks[block] or spec['rounds']<1
                        or not set(counts)<=set(spec['counts'])):
                    raise ValueError(f'V5 baseline requires measured reuse counts {counts} at all widths')
            skipped={(x['matrix'],x['k'],x['method']):x['reason']
                     for x in json.loads((folder/f'{phase}_{block}_skipped.json').read_text())}
            times=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
            events=defaultdict(dict)
            trials=set()
            for r in read(folder/f'{phase}_{block}_raw.csv'):
                if r['method']!=r['chosen'] or r['matrix'] not in meta:
                    raise ValueError('fixed calibration required')
                name,k,m,n=r['matrix'],int(r['k']),r['method'],int(r['N'])
                if baseline_counts is not None and (n not in counts or m not in candidates(k)):
                    continue
                trial=(name,k,m,n,int(r['trial']))
                if trial in trials or not 0<=trial[-1]<spec['rounds'] or k not in spec['widths'] or n not in counts:
                    raise ValueError('duplicate or out-of-grid calibration trial')
                trials.add(trial)
                rec=(float(r['prepare_ms']),float(r['call_ms']))
                if not all(isfinite(v) and v>0 for v in rec) or not isclose(
                        rec[0]+n*rec[1],float(r['total_ms']),rel_tol=1e-9,abs_tol=1e-12):
                    raise ValueError('nonpositive or invalid measurement')
                times[name,k][m][n].append(rec)
            for r in read(folder/f'{phase}_{block}_events.csv'):
                name,k,m=r['matrix'],int(r['k']),r['method']
                if baseline_counts is not None and m not in candidates(k):
                    continue
                if name not in meta or k not in spec['widths'] or m in events[name,k]:
                    raise ValueError('duplicate or out-of-grid calibration event')
                events[name,k][m]=float(r['device_ms'])
            for name in sorted(meta):
                for k in spec['widths']:
                    per=times[name,k]
                    if baseline_counts is not None:
                        for m in candidates(k):
                            if ((name,k,m) in skipped or any(len(per[m][n])!=spec['rounds'] for n in counts)
                                    or not 0<events[name,k].get(m,0)<float('inf')):
                                raise ValueError(f'incomplete V5 baseline: {name}, k={k}, {m}')
                    records[k][name]=dict(times={m:dict(v) for m,v in per.items()},events=events[name,k],
                                          row=meta[name],trials=spec['rounds'],counts=counts,
                                          missing={(n,kk,m):reason for (n,kk,m),reason in skipped.items()
                                                   if n==name and (baseline_counts is None or m in candidates(k))})
    if not records:
        raise ValueError('no calibration records')
    return {k:dict(v) for k,v in records.items()}


def v4_view(folder,phases=('cal','train','tune'),blocks=BLOCKS):
    """The twenty original calibrators and ten V4 paths of this run, from both
    width blocks, as an in-memory view. The V4 fitter never sees fit5 or a V5 kernel."""
    data=defaultdict(dict)
    for phase in phases:
        allowed=_inventory(phase)
        for block,widths in blocks.items():
            meta={r['matrix']:r for r in read(folder/f'{phase}_{block}_matrices.csv')}
            if not set(meta)<=allowed:
                raise ValueError('unexpected calibration matrix')
            timings=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
            events=defaultdict(dict)
            for r in read(folder/f'{phase}_{block}_raw.csv'):
                if r['method'] in d4.POOL:
                    if r['method']!=r['chosen']:
                        raise ValueError('fixed calibration required')
                    rec=(float(r['prepare_ms']),float(r['call_ms']))
                    if not all(isfinite(v) and v>0 for v in rec):
                        raise ValueError('nonpositive or invalid measurement')
                    timings[r['matrix'],int(r['k'])][r['method']][int(r['N'])].append(rec)
            for r in read(folder/f'{phase}_{block}_events.csv'):
                if r['method'] in d4.POOL:
                    events[r['matrix'],int(r['k'])][r['method']]=float(r['device_ms'])
            for (name,k),times in timings.items():
                r=meta[name]
                data[k][name]=(times,events[name,k],d4.kind_of(r),d4.scale(int(r['rows'])))
    return data


def _total(times,m,n,*,archived=False):
    """Predicted total time from medians. N=16 interpolates the 8 and 32 totals."""
    counts=sorted(times[m])
    if n in times[m]:
        return median(p+n*c for p,c in times[m][n])
    if n==16 and 8 in times[m] and 32 in times[m]:
        lo,hi=_total(times,m,8),_total(times,m,32)
        # Historical R5 assigned N=16 the midpoint (N=20). A measured
        # horizon always wins, and corrected interpolation uses (16-8)/24.
        return .5*(lo+hi) if archived else (2*lo+hi)/3
    return _total(times,m,min(counts,key=lambda c:abs(c-n)))


def _argmin(scores):
    return min(scores,key=scores.get)


def _choice(scores,fallback,margin):
    """R4 rule: switch only when the winner beats the fallback by the margin."""
    if not scores:
        return fallback
    winner=_argmin(scores)
    if fallback not in scores or scores[winner]<scores[fallback]+log(1-margin):
        return winner
    return fallback


def _geomean(values):
    return float(np.exp(fmean(np.log(v) for v in values)))


class Table:
    """Frozen V5 decisions for one candidate pool."""
    def __init__(self,records,pool,lam=0.,margin=0.,legacy=False,*,archived=False):
        self.pool=pool;self.lam=lam;self.margin=margin;self.legacy=legacy
        rows={name:rec['row'] for recs in records.values() for name,rec in recs.items()}
        large=sorted(csr_bytes(r) for r in rows.values() if int(r['rows'])>=LARGE_ROWS)
        self.split=median(large) if large else 0
        self.cost={};self.width={};self.budget={};self.accepted={};self.excluded={};self.stats={};self.scan={}
        for k,recs in sorted(records.items()):
            names=sorted(recs)
            paths=tuple(pool(k) if callable(pool) else pool)
            valid=[];excluded={}
            for m in paths:
                reason=self._missing(k,recs,m)
                if reason:
                    excluded[m]=reason
                else:
                    valid.append(m)
            if not valid:
                raise ValueError(f'no complete calibration candidate for width {k}')
            self.accepted[k]=tuple(valid);self.excluded[k]=excluded
            totals={name:{n:{m:_total(recs[name]['times'],m,n,archived=archived) for m in valid} for n in HORIZONS} for name in names}
            cost={}
            for name in names:
                for n in HORIZONS:
                    g=_geomean(list(totals[name][n].values()))
                    cost[name,n]={m:log(v/g) for m,v in totals[name][n].items()}
            self.cost[k]=cost
            self.width[k]=_argmin({m:fmean(c[m] for c in cost.values()) for m in valid})
            kinds={name:d4.kind_of(recs[name]['row']) for name in names}
            groups={b:[name for name in names if bucket(recs[name]['row'],self.split)==b] for b in SCALES}
            for n in HORIZONS:
                glob={m:fmean(cost[name,n][m] for name in names) for m in valid}
                # R4 semantics guard the budget with the width choice; V5 takes the minimum.
                common=_choice(glob,self.width[k],.02) if legacy else _argmin(glob)
                self.budget[k,n]=common
                scale={b:({m:fmean(cost[name,n][m] for name in groups[b]) for m in valid} if groups[b] else glob)
                       for b in SCALES}
                for b in SCALES:
                    for kind in d4.KINDS:
                        family=[name for name in names if kinds[name]==kind]
                        local=[name for name in groups[b] if kinds[name]==kind]
                        s=len(local)
                        own={m:fmean(cost[name,n][m] for name in local) for m in valid} if s else None
                        if legacy:
                            # R4: same kind, back off across the row boundary, then every input.
                            same=[name for name in family if (int(recs[name]['row']['rows'])>=LARGE_ROWS)==(b!='mid')]
                            near=same or family
                            weight=.94 if kind in ('extreme','tail') else .85
                            blend={m:weight*fmean(cost[name,n][m] for name in near)+(1-weight)*glob[m]
                                   for m in valid} if near else {}
                            edge=.08 if kind=='small' else .03 if kind in ('tail','extreme') else .05
                            final=_choice(blend,common,edge)
                        else:
                            # Same kind and scale, shrunk towards the same-scale prior.
                            w=s/(s+lam) if s else 0.
                            blend={m:(w*own[m]+(1-w)*scale[b][m] if s else scale[b][m]) for m in valid}
                            blended=_argmin(blend)
                            final=blended if blend[common]-blend[blended]>log(1+margin) else common
                        blended=_argmin(blend) if blend else None
                        self.stats[k,n,b,kind]=dict(
                            samples=s,budget=common,local=_argmin(own) if s else None,blended=blended,final=final,
                            predicted_local=float(np.exp(own[common]-own[_argmin(own)])) if s else None,
                            predicted_blend=float(np.exp(blend[common]-blend[blended])) if blend else None)
            self.scan[k]={n:any(self.stats[k,n,b,kind]['final']!=self.budget[k,n]
                                for b in SCALES for kind in d4.KINDS) for n in HORIZONS}

    @staticmethod
    def _missing(k,recs,m):
        """Why a path is not a legal candidate: coverage, trials, events or a skip."""
        for name,rec in sorted(recs.items()):
            if m not in rec['times']:
                return rec['missing'].get((name,k,m),'incomplete_calibration_coverage')
            for n in rec['counts']:
                if len(rec['times'][m].get(n,()))!=rec['trials']:
                    return 'incomplete_trials'
            if m not in rec['events'] or not isfinite(rec['events'][m]) or rec['events'][m]<=0:
                return 'missing_events'
        return None

    def _cell(self,A,k,reuse,mode,trace,row):
        n=horizon(reuse)
        if k not in self.width:
            # Includes q=8 of the independent one-step projection check.
            if trace is not None:
                trace.update(fallback='tile',scan=False)
            return 'tile'
        if mode=='width_v5':
            return self.width[k]
        if mode=='budget_v5':
            return self.budget[k,n]
        scanned=False
        if row is None:
            if not self.scan[k][n]:
                # Every cell of this width and horizon ends on the budget candidate.
                if trace is not None:
                    trace.update(scan=False,skipped=True,budget=self.budget[k,n],final=self.budget[k,n])
                return self.budget[k,n]
            f=scan(A);scanned=True
            kind=f['kind']
            b='mid' if f['rows']<LARGE_ROWS else ('large_lo' if 4*(f['rows']+1)+8*f['nnz']<=self.split else 'large_hi')
        else:
            kind=d4.kind_of(row);b=bucket(row,self.split)
        cell=self.stats[k,n,b,kind]
        if trace is not None:
            trace.update(scan=scanned,kind=kind,bucket=b,**cell)
        return cell['final']

    def select(self,A,k,reuse,mode='adaptive_v5',trace=None):
        """Online decision inside the timed job. Receives A, k, N and frozen numbers."""
        return self._cell(A,k,reuse,mode,trace,None)

    def entry(self,row,k,reuse,mode='adaptive_v5',trace=None):
        """Independent reconstruction from the exported numerical features."""
        return self._cell(None,k,reuse,mode,trace,row)

    def manifest(self):
        out={}
        for k in sorted(self.width):
            out[str(k)]=dict(enabled=list(self.accepted[k]),excluded=self.excluded[k],width=self.width[k],
                             budget={str(n):self.budget[k,n] for n in HORIZONS},
                             scan={str(n):self.scan[k][n] for n in HORIZONS},
                             plans=[dict(reuse=n,bucket=b,kind=kind,**cell)
                                    for (kk,n,b,kind),cell in sorted(self.stats.items()) if kk==k])
        return dict(lam=self.lam,margin=self.margin,legacy=self.legacy,bytes_split=self.split,widths=out)


class Simple:
    """Strong simple rule: long irregular rows to Balance, otherwise large to CSR4."""
    def _rule(self,long,rows,trace):
        choice='balance' if long else 'csr4' if rows>=LARGE_ROWS else 'tile'
        if trace is not None:
            trace.update(long_rows=bool(long),final=choice)
        return choice

    def select(self,A,k,reuse,mode='simple_v5',trace=None):
        long=int(native().heavy_rows(A.shape[0],A.indptr.ctypes.data))
        return self._rule(long,A.shape[0],trace)

    def entry(self,row,k,reuse,mode='simple_v5',trace=None):
        long=float(row['s5_longest'])>=256 and float(row['s5_cv'])>=1.5
        return self._rule(long,int(row['rows']),trace)

    def manifest(self):
        return dict(rule='longest>=256 and cv>=1.5 -> balance; rows>=196608 -> csr4; else tile',
                    scan='native heavy_rows: one pass over the row pointers')


def _loss(records,table,group):
    """Realized normalized totals of a held-out matrix, decision scan included."""
    out=[]
    for name in group:
        values=[]
        for k,recs in records.items():
            if name not in recs or k not in table.width:
                continue
            rec=recs[name]
            for n in rec['counts']:
                choice=table.entry(rec['row'],k,n)
                g=_geomean([_total(rec['times'],m,n) for m in table.accepted[k]])
                values.append((float(rec['row']['scan_ms'])+_total(rec['times'],choice,n))/g)
        if values:
            out.append(_geomean(values))
    return out


def select_parameters(records,pool,*,archived=False):
    """Leave-one-matrix-out choice of prior weight and switch margin. Ties go to
    the simpler rule: the larger margin, then the stronger shrinkage."""
    groups=list(units(sorted({name for recs in records.values() for name in recs})))
    objective={}
    for lam in LAMBDAS:
        for margin in MARGINS:
            per=[]
            for group in groups:
                fold={k:{name:rec for name,rec in recs.items() if name not in group} for k,recs in records.items()}
                per.extend(_loss(records,Table(fold,pool,lam,margin,archived=archived),group))
            objective[lam,margin]=_geomean(per)
    best=min(objective,key=lambda key:(round(objective[key],12),-key[1],-key[0]))
    return best,objective


def baseline_models(folder,*,archived=False):
    """Fit the two matched V5 controls on fresh R6 calibration measurements.

    Keep the 32 original matrices and V5 pool. The historical control ignores
    N=16 rows before fitting and reproduces the original class layout. V5.1
    requires a measured N=16 for every candidate. Return (models, info) for
    each call. Use the archived model set for width_v5 and simple_v5.
    Freeze info and each deployed model's manifest() before evaluation.
    """
    from . import schedule_v5 as sv
    counts=ARCHIVED_COUNTS if archived else HORIZONS
    records=calibration(folder,baseline_counts=counts)
    models,info=sv.build(records,archived=archived)
    # As in tables(), width_v5 uses the full pool and does not depend on
    # the prior or switch margin. Pass mode='width_v5' to Table.select().
    models['width_v5']=Table(records,candidates,archived=archived)
    models['simple_v5']=Simple()
    info.update(revision='R5' if archived else 'V5.1',measured_counts=list(counts),
                class_stride=2 if archived else 4,
                candidates={str(k):list(candidates(k)) for k in sorted(records)})
    return models,info


def tables(folder,*,archived=False):
    """Every schedule of this round from the calibration rectangles of this run."""
    from . import schedule_v5 as sv
    records=calibration(folder)
    out={};parameters={};objective={}
    for schedule in FIT_MODES+('v5_oldprior',):
        pool=lambda k,s=schedule:candidates(k,s)
        if schedule=='v5_oldprior':
            out[schedule]=Table(records,pool,legacy=True,archived=archived)
            continue
        best,obj=select_parameters(records,pool,archived=archived)
        out[schedule]=Table(records,pool,best[0],best[1],archived=archived)
        parameters[schedule]=dict(lam=best[0],margin=best[1])
        objective[schedule]=[dict(lam=lam,margin=margin,objective=obj[lam,margin])
                             for lam in LAMBDAS for margin in MARGINS]
    # Width and budget only depend on the pool, not on the fitted parameters.
    out['width_v5']=out['budget_v5']=out['v5_initial']
    out['simple_v5']=Simple()
    v4=d4.Routes(v4_view(folder),d4.POOL)
    out['width_v4']=out['adaptive_v4']=v4
    # R5b: the three conservative families, fitted on the same calibration
    # records; adaptive_v5 is the one with the best nested leave-one-unit-out bound.
    models,schedule=sv.build(records,archived=archived)
    out.update(models)
    info=dict(parameters=parameters,objective=objective,schedules={s:SHARED[s] for s in V5},schedule=schedule)
    return out,info


def manifest(tables,info):
    """Frozen, hashable description: candidates, exclusions, costs and choices."""
    return dict(parameters=info['parameters'],objective=info['objective'],schedules=info['schedules'],
                schedule=info['schedule'],
                v5={s:tables[s].manifest() for s in V5},v4=tables['adaptive_v4'].manifest())


def digest(obj):
    text=json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()
