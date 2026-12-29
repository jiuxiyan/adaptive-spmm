"""R7. The V7 schedules: metadata defaults, a free refinement and paid structure.

Every schedule of round7_design.SCHEDULES is one object with the R6 contract
(select inside the timed job from A, k, N and frozen numbers; entry replays it
from the exported feature record). The seven metadata tables of
round7_score.FEATURES are round7_score.Metadata over the frozen metadata7.json
and are built by the runner, not here.

adaptive_v7 (protocol 4.2):
  default   the scale_budget_v7 path of the training fold: row class by the
            row count alone, k and the reuse horizon
  DB        free refinement: a depth-two tree on the mean-row-length class
            (<=4, (4,16], >16) of the metadata; no array is read
  DP        the bounded column probe of probe_v6
  DT        one pass over the row pointers (native pointer7): mean, CV, longest
            row, empty share and the nonzero shares of rows over 256 and of
            4096 or more entries
  DPT       both
The mode of every (class, k, N) cell and (lam, kappa, tau, cost basis) are
chosen by an inner leave-one-unit-out replay inside the training fold. The
realized net gain of a decision is log(T_default / (T_choice + C_decision)).
A reading cell holds a depth-two bucket tree; a leaf with fewer than three
independent units takes the value of its parent and shrinks towards it by lam.
A candidate j replaces the default d only if
    T_d - T_j - C_decision - kappa*SE > tau*T_d
with T predicted from the training fold per nonzero. Ties keep the mode that
reads less. nested() repeats the whole search from every outer held-out unit.
No test or hold-out timing, name or label is read here.

Decision costs are the measured complete decision routine of each calibration
input (first, median and P90 of eleven calls), estimated per row class from the
training fold. The runner measures the frozen selector online on the
calibration inputs and compares it with these estimates.
"""
from collections import defaultdict
from math import exp, isclose, isfinite, log
import json
import time

import numpy as np

from . import dispatch_v6 as d6, dispatch_v5 as d5, probe_v6, round7_design as design
from .cpu_backend import native
from .dispatch_v3 import horizon

COUNTS=design.COUNTS
PRIMARY=d6.PRIMARY
SCALES=d6.SCALES
MIN_UNITS=d6.MIN_UNITS
LAMBDAS,KAPPAS,TAUS=d6.LAMBDAS,d6.KAPPAS,d6.TAUS
BASES=('median','p90')          # decision cost charged: median or conservative P90
MODES=('D0','DB','DP','DT','DPT')
READS=dict(D0=0,DB=0,DP=1,DT=1,DPT=2)
LONG,TAIL,ULTRA=d6.LONG,d6.TAIL,d6.ULTRA
MEAN_CUTS=(4.,16.)              # free mean-row-length classes
FEATURES={'DB':('mean_bin',),
          'DP':('overlap','span','first','sampled_long'),
          'DT':('tail','ultra','ultra_nnz','long_nnz','excess','empty','mean','cv')}
FEATURES['DPT']=FEATURES['DP']+FEATURES['DT']
V='adaptive_v7'
VARIANTS={V:{},'v7_no_new':dict(pool=lambda k:design.candidates(k,'v7_no_new')),
          'v7_no_tail':dict(modes=('D0','DB','DP')),
          'v7_no_locality':dict(modes=('D0','DB','DT')),
          'v7_no_library':dict(pool=lambda k:design.candidates(k,'v7_no_library'))}
PAID={'v7_repeat':V,'v7_always_probe':V}
# Every reported schedule is one deployed object; repeated names share it.
SHARED={s:s for s in design.FEATURES}
SHARED.update({s:s for s in VARIANTS},**PAID,adaptive_v6='adaptive_v6')
TREE_FLAGS=('sampled_long','tail','ultra')


def mean_bin(rows,nnz):
    """Free feature: the mean row length class of the metadata."""
    mean=float(nnz)/rows if rows else 0.
    return 0 if mean<=MEAN_CUTS[0] else 1 if mean<=MEAN_CUTS[1] else 2


def pointer7(A):
    """One native pass over the row pointers: mean, CV, longest, nonzero share
    beyond 128 per row, share of rows of 256 or more, empty share, share of
    rows of 4096 or more, and the nonzero count."""
    out=np.empty(8,np.float64)
    native().pointer7(A.shape[0],A.indptr.ctypes.data,out.ctypes.data)
    return out


def vector(A,mode,features=None):
    """Decision-time features of one mode, in features[mode] order."""
    features=FEATURES if features is None else features
    out={}
    if mode=='DB':
        out['mean_bin']=mean_bin(A.shape[0],int(A.nnz))
    if mode in ('DP','DPT'):
        p=probe_v6.probe(A);n=A.shape[1]
        out.update(overlap=p['overlap'],span=p['local_span']/n,first=p['first_col_span']/n,
                   sampled_long=float(p['sampled_longest']>=LONG))
    if mode in ('DT','DPT'):
        s=pointer7(A)
        out.update(tail=float(s[2]>=TAIL[0] and s[1]>=TAIL[1]),ultra=float(s[2]>=ULTRA),
                   ultra_nnz=float(s[6]),long_nnz=float(s[4]),excess=float(s[3]),
                   empty=float(s[5]),mean=float(s[0]),cv=float(s[1]))
    return np.array([out[f] for f in features[mode]],np.float64)


def from_row(row,mode,features=None):
    """The same features rebuilt from the exported record."""
    features=FEATURES if features is None else features
    out={}
    if mode=='DB':
        out['mean_bin']=mean_bin(int(row['rows']),int(row['nnz']))
    if mode in ('DP','DPT'):
        n=int(row['cols'])
        out.update(overlap=float(row['probe_overlap']),span=float(row['probe_local_span'])/n,
                   first=float(row['probe_first_col_span'])/n,
                   sampled_long=float(float(row['probe_sampled_longest'])>=LONG))
    if mode in ('DT','DPT'):
        out.update(tail=float(float(row['v7_ptr_longest'])>=TAIL[0] and float(row['v7_ptr_cv'])>=TAIL[1]),
                   ultra=float(float(row['v7_ptr_longest'])>=ULTRA),ultra_nnz=float(row['v7_ptr_ultra']),
                   long_nnz=float(row['v7_ptr_long']),excess=float(row['v7_ptr_excess']),
                   empty=float(row['v7_ptr_empty']),mean=float(row['v7_ptr_mean']),cv=float(row['v7_ptr_cv']))
    return np.array([out[f] for f in features[mode]],np.float64)


def decision_ms(A,mode,repeats=11):
    """First call, median and P90 of one complete decision: the features of the
    mode are read inside the timer, then the frozen lookup. Before a table
    exists the lookup runs on a representative cell of the same depth and
    candidate count. D0 and DB read no array."""
    def once():
        tick=time.perf_counter_ns()
        x=None if mode in ('D0','DB') else vector(A,mode)
        d6._PROBE.decide(x,int(A.nnz))
        return (time.perf_counter_ns()-tick)*1e-6
    first=once()
    rest=[once() for _ in range(repeats)]
    return first,float(np.median(rest)),float(np.quantile(rest,.9))


def extra(A):
    """Persisted record of one input, outside every timed region: every R6
    field of dispatch_v6.extra, the single-pass pointer statistics and the
    measured complete decision of the five modes under the v7_ prefix."""
    out=d6.extra(A)
    s=pointer7(A)
    out.update(v7_ptr_mean=float(s[0]),v7_ptr_cv=float(s[1]),v7_ptr_longest=float(s[2]),
               v7_ptr_excess=float(s[3]),v7_ptr_long=float(s[4]),v7_ptr_empty=float(s[5]),
               v7_ptr_ultra=float(s[6]))
    for mode in MODES:
        first,median,p90=decision_ms(A,mode)
        out[f'v7_dec_{mode.lower()}_first_ms']=first
        out[f'v7_dec_{mode.lower()}_ms']=median
        out[f'v7_dec_{mode.lower()}_p90_ms']=p90
    return out


def cost_ms(row,mode,basis='median'):
    """Recorded decision cost of a mode for one input."""
    return float(row[f'v7_dec_{mode.lower()}_ms' if basis=='median' else f'v7_dec_{mode.lower()}_p90_ms'])


def _decision_cost(recs,sample,mode,basis='median'):
    return float(np.exp(np.mean([log(cost_ms(recs[x]['row'],mode,basis)) for x in sample])))


def units(names,groups=None):
    """Leave-one-out units of a fold: the locked groups that lie inside names,
    then every other name on its own."""
    groups=design.calibration_units() if groups is None else groups
    names=set(names)
    return tuple(tuple(g) for g in groups if set(g)<=names)+tuple(
        (n,) for n in sorted(names-{n for g in groups if set(g)<=names for n in g}))


class Tree(d6.Tree):
    """The R6 depth-two bucket tree, keeping the unit count of every chain level
    so that a decision can report how deep its evidence reached."""
    def __init__(self,features,X,Y,LU,U):
        super().__init__(features,X,Y,LU,U)
        self.chain_units=[[len(set(self.U[idx])) for idx in ()] for _ in self.leaves]
        for i,chain in enumerate(self.leaves):
            counts=[];seen=set()
            for idx in chain:
                seen|=set(self.U[idx]);counts.append(len(seen))
            self.chain_units[i]=counts


class Cell(d6.Cell):
    """One reading cell. decide() also reports the units behind the leaf, the
    deepest chain level with MIN_UNITS independent units and the signals read."""
    __slots__=('leaf_units','leaf_depth')
    def __init__(self,mode,nodes,value,se,log_unit,cost,kappa,tau,default,index,leaf_units,node=None):
        super().__init__(mode,nodes,value,se,log_unit,cost,kappa,tau,default,index,node)
        self.leaf_units=[[int(v) for v in level] for level in leaf_units]
    def decide(self,x,nnz,mask=()):
        final,t=super().decide(x,nnz,mask)
        leaf=t['leaf']
        counts=self.leaf_units[leaf] if leaf<len(self.leaf_units) else []
        informed=[i for i,c in enumerate(counts) if c>=MIN_UNITS]
        t['leaf_units']=counts[-1] if counts else 0
        t['informed_level']=informed[-1] if informed else -1
        return final,t


def _picks(stats,leaf,nnz,cost,default,*,archive_ms=None):
    """Predict the choice of every (lam, kappa, tau) for one cost value before
    scoring any of them. Same arithmetic as Cell.decide."""
    picks={}
    for lam,(value,se,lu) in stats.items():
        td=nnz*exp(lu[leaf]) if archive_ms is None else archive_ms
        ratio=np.exp(value[leaf])
        gain=td*(1.-ratio)-cost
        for kappa in KAPPAS:
            safe=gain-kappa*td*ratio*se[leaf]
            j=int(np.argmax(safe))
            for tau in TAUS:
                picks[lam,kappa,tau]=j if safe[j]>tau*td else default
    return picks


def search(records,pool,names,*,features=FEATURES,modes=MODES,unit_groups=None,class_costs=True):
    """Inner leave-one-unit-out choice of (lam, kappa, tau, cost basis) and of
    the mode of every cell, inside one training set.

    For every held-out unit the remaining units form a fold with its own
    default paths, one tree per (class, k, N) and mode and decision costs
    predicted from the fold (per row class). The realized log net gain of a
    decision is log(T_default / (T_choice + C_decision)) for both cost bases.
    A cell reads a mode only where its mean over units less one standard error
    beats every mode that reads less; equal scores keep the cheaper mode. The
    objective is that bound over units of the mean over all cells; ties keep
    fewer scans, then the simpler parameters and the median basis."""
    names=tuple(sorted(names))
    groups=d6._partition(names,unit_groups)
    if len(groups)<2:
        raise ValueError('inner search needs at least two independent units')
    features={m:tuple(v) for m,v in features.items()}
    cache={}
    widths=tuple(sorted(records))
    if any(not set(names)<=set(records[k]) for k in widths):
        raise ValueError('every width needs the same calibration matrices')
    rows=records[widths[0]]
    scales={x:d6.scale(int(rows[x]['row']['rows'])) for x in names}
    X={(m,n):from_row(rows[n]['row'],m,features) for m in modes if m!='D0' for n in names}
    keys=[(lam,kappa,tau,basis) for lam in LAMBDAS for kappa in KAPPAS for tau in TAUS for basis in BASES]
    net={key:{} for key in keys};free={}
    cells=[(s,k,n) for k in widths for s in range(len(SCALES)+1) for n in range(len(COUNTS))]
    for group in groups:
        train=[n for n in names if n not in group]
        fold=d6.Base(_subset(records,train),pool,cache,unit_groups=[g for g in groups if g!=group])
        recs=records[fold.k[0]]
        dec={}
        # A held-out unit may be the only one of its row class inside this
        # fold: its costs then come from every training matrix.
        for s in set(scales.values())|set(fold.scale.values()):
            sample=[x for x in train if not class_costs or fold.scale[x]==s] or list(train)
            for m in modes:
                for basis in BASES:
                    dec[s,m,basis]=_decision_cost(recs,sample,m,basis)
        place={n:i for i,n in enumerate(fold.names)}
        for k in fold.k:
            valid=fold.valid[k];names_k=[n for n in fold.names if n in records[k]]
            take=[place[n] for n in names_k]
            cost=fold.cost[k][take];time=fold.time[k][take]
            where={n:i for i,n in enumerate(names_k)}
            def held_time(x,n,m):
                return d6._total(records[k][x],COUNTS[n],m,cache)
            for s in range(len(SCALES)+1):
                members=[n for n in names_k if fold.scale[n]==s]
                if len({fold.unit[n] for n in members})<MIN_UNITS:
                    continue
                idx=[where[n] for n in members]
                held=[x for x in group if x in records[k] and scales[x]==s]
                for n in range(len(COUNTS)):
                    d=fold.default[s,k,n];c=valid.index(d)
                    Y=cost[idx][:,n,:]-cost[idx][:,n,c:c+1]
                    LU=np.log(time[idx][:,n,c]/np.array([fold.nnz[x] for x in members]))
                    for mode in modes:
                        if mode=='D0' or not held:
                            continue
                        tree=Tree(features[mode],np.array([X[mode,x] for x in members]),Y,LU,
                                  [fold.unit[x] for x in members])
                        stats={lam:tree.stats(lam) for lam in LAMBDAS}
                        for x in held:
                            for basis in BASES:
                                picks=_picks(stats,tree.leaf(X[mode,x]),int(rows[x]['row']['nnz']),
                                             dec[s,mode,basis],c)
                                actual=held_time(x,n,d)
                                for (lam,kappa,tau),pick in picks.items():
                                    net[lam,kappa,tau,basis][x,k,n,mode]=log(
                                        actual/(held_time(x,n,valid[pick])+dec[s,mode,basis]))
            for x in group:
                if x not in records[k]:
                    continue
                for n in range(len(COUNTS)):
                    td=held_time(x,n,fold.default.get((scales[x],k,n),fold.budget[k][n]))
                    free[x,k,n]=log(td/(td+dec[scales[x],'D0','median']))
    table={};gates={}
    for key in keys:
        lam,kappa,tau,basis=key
        gate={};scans=0
        for s,k,n in cells:
            score={}
            for mode in modes:
                per=[]
                for group in groups:
                    vals=[free[x,k,n] if mode=='D0' else net[key][x,k,n,mode]
                          for x in group if scales[x]==s and (x,k,n) in free
                          and (mode=='D0' or (x,k,n,mode) in net[key])]
                    if vals:
                        per.append(float(np.mean(vals)))
                if per and len(per)==sum(1 for g in groups if any(scales[x]==s and (x,k,n) in free for x in g)):
                    score[mode]=d6._lcb(per)
            if not score:
                continue
            top=max(score.values())
            gate[s,k,n]=next(m for m in modes if m in score and score[m]>=top-1e-12)
            scans+=READS[gate[s,k,n]]
        per=[]
        for group in groups:
            vals=[]
            for x in group:
                for k in widths:
                    for n in range(len(COUNTS)):
                        if (x,k,n) in free:
                            mode=gate.get((scales[x],k,n),'D0')
                            vals.append(free[x,k,n] if mode=='D0' else net[key][x,k,n,mode])
            if vals:
                per.append(float(np.mean(vals)))
        table[key]=d6._lcb(per);gates[key]=gate
    order=sorted(keys,key=lambda key:(-round(table[key],10),sum(READS[m] for m in gates[key].values()),
                                     key[0],-key[2],-key[1],BASES.index(key[3])))
    best=order[0]
    return dict(best=dict(lam=best[0],kappa=best[1],tau=best[2],basis=best[3]),gate=gates[best],
                objective=[dict(lam=k[0],kappa=k[1],tau=k[2],basis=k[3],lcb=table[k],
                                scans=sum(READS[m] for m in gates[k].values())) for k in order])


class Model:
    """One frozen V7 schedule: the cost table of its training fold, the mode of
    every cell and, where features are read, its tree and costs."""
    def __init__(self,records,pool,found,*,features=FEATURES,modes=MODES,always_probe=False,unit_groups=None):
        self.base=d6.Base(records,pool,unit_groups=unit_groups)
        features={m:tuple(v) for m,v in features.items()}
        best=found['best']
        self.lam=float(best['lam']);self.kappa=float(best['kappa']);self.tau=float(best['tau'])
        self.basis=str(best.get('basis','median'))
        self.features={m:tuple(v) for m,v in features.items()}
        self.modes=tuple(modes);self.always_probe=bool(always_probe)
        self.cells={}
        rows=records[self.base.k[0]]
        self.costs={}
        for s in set(self.base.scale.values())|{-1}:
            sample=[x for x in self.base.names if s==-1 or self.base.scale[x]==s] or list(self.base.names)
            for m in modes:
                self.costs[s,m]=_decision_cost(rows,sample,m,self.basis)
        self.dec={s:self.costs[s,'D0'] for s in set(self.base.scale.values())}
        self.dec[-1]=self.costs[-1,'D0']   # row class without a training member
        for (s,k,n),mode in sorted(found['gate'].items()):
            if mode=='D0':
                continue
            names=[x for x in self.base.names if self.base.scale[x]==s]
            pos={x:i for i,x in enumerate(self.base.names)}
            X=np.array([from_row(rows[x]['row'],mode,features) for x in names])
            d=self.base.default[s,k,n];c=self.base.valid[k].index(d)
            take=[pos[x] for x in names]
            Y=self.base.cost[k][take][:,n,:]-self.base.cost[k][take][:,n,c:c+1]
            LU=np.log(self.base.time[k][take][:,n,c]/np.array([self.base.nnz[x] for x in names]))
            tree=Tree(self.features[mode],X,Y,LU,[self.base.unit[x] for x in names])
            value,se,lu=tree.stats(self.lam)
            cost=self.costs[s,mode]
            self.cells[s,k,n]=Cell(mode,tree.nodes,value,se,lu,cost,self.kappa,self.tau,d,self.base.valid[k],
                                   tree.chain_units,node=tree.inner_stats(self.lam))

    def recost(self,costs):
        """Replace the charged decision costs (after the online calibration
        check) without touching a tree, a gate or a parameter."""
        for (s,k,n),cell in self.cells.items():
            cell.cost=float(costs[s,cell.mode])
        self.dec={s:float(costs[s,'D0']) for s in self.dec}

    def _route(self,rows,nnz,features,k,n,trace,paid,mask=(),force=None):
        """force: the v7_always_probe schedule shares this table and, when it
        is the caller, additionally reads DP, measured and discarded."""
        if trace is None:
            trace={}
        force=self.always_probe if force is None else bool(force)
        if k not in self.base.width:
            trace.update(fallback='tile',mode='D0',final='tile',decision_ms=0.,leaf_units=0,informed_level=-1)
            return 'tile'
        s=d6.scale(rows)
        default=self.base.default.get((s,k,n),self.base.budget[k][n])
        cell=self.cells.get((s,k,n))
        if cell is None:
            if paid and force:
                features('DP')   # measured and discarded
            trace.update(mode='D0',default=default,final=default,switched=False,decision_ms=self.dec.get(s,self.dec[-1]),
                         leaf_units=0,informed_level=-1,fallback='cell_without_tree')
            return default
        if paid and force and cell.mode not in ('DP','DPT'):
            features('DP')       # measured and discarded
        x=features(cell.mode)
        final,t=cell.decide(x,nnz,mask)
        trace.update(mode=cell.mode,default=default,final=final,**t,
                     signals=dict(zip(self.features[cell.mode],map(float,x))))
        return final

    def select(self,A,k,reuse,mode=None,trace=None):
        """Online decision inside the timed job. Receives A, k, N and frozen
        numbers. mode names the calling schedule: v7_always_probe shares this
        table and forces the DP read."""
        return self._route(A.shape[0],int(A.nnz),lambda m:vector(A,m,self.features),k,
                           COUNTS.index(horizon(reuse)),trace,True,force=mode=='v7_always_probe')

    def entry(self,row,k,reuse,mode=None,trace=None,mask=()):
        """Independent reconstruction from the exported numerical features.
        mask holds feature positions the decision must not use (offline only)."""
        return self._route(int(row['rows']),int(row['nnz']),lambda m:from_row(row,m,self.features),k,
                           COUNTS.index(horizon(reuse)),trace,False,mask)

    @property
    def width(self):
        return self.base.width

    def manifest(self):
        out=dict(lam=self.lam,kappa=self.kappa,tau=self.tau,cost_basis=self.basis,always_probe=self.always_probe,
                 features={m:list(v) for m,v in self.features.items()},modes=list(self.modes),
                 decision_ms={f'{s},{m}':v for (s,m),v in sorted(self.costs.items())},
                 base=self.base.manifest(),cells={})
        for (s,k,n),c in sorted(self.cells.items()):
            out['cells'][f'{s},{k},{COUNTS[n]}']=dict(
                mode=c.mode,nodes=[list(x) for x in c.nodes],default=c.default,decision_ms=c.cost,
                value=c.value.tolist(),se=c.se.tolist(),log_unit=c.log_unit.tolist(),leaf_units=c.leaf_units)
        return out


def _subset(records,names):
    return {k:{n:r for n,r in recs.items() if n in names} for k,recs in records.items()}


def nested(records,*,pool=None,features=FEATURES,modes=MODES,unit_groups=None):
    """Outer leave-one-unit-out replay. The modes, trees, decision costs and
    the default paths of every decision come from the training fold only. One
    row per held-out (matrix, k, N): the mode that was read, the realized ratio
    over the fold's default path and over its width path, both with the
    predicted decision cost charged."""
    pool=pool or design.candidates
    names=sorted(records[sorted(records)[0]])
    rows=[];chosen=[]
    groups=d6._partition(names,unit_groups)
    if any(sorted(recs)!=names for recs in records.values()):
        raise ValueError('every width needs the same calibration matrices')
    for group in groups:
        train=[n for n in names if n not in group]
        training=_subset(records,train)
        remaining=[g for g in groups if g!=group]
        found=search(training,pool,train,features=features,modes=modes,unit_groups=remaining)
        model=Model(training,pool,found,features=features,modes=modes,unit_groups=remaining)
        chosen.append(dict(unit='+'.join(group),**found['best'],
                           gate={f'{s},{k},{COUNTS[n]}':m for (s,k,n),m in sorted(found['gate'].items())},
                           objective=found['objective'][0]['lcb']))
        base=model.base
        for x in group:
            row=records[base.k[0]][x]['row']
            for k in base.k:
                if x not in records[k]:
                    continue
                times=records[k][x]['times']
                for n in range(len(COUNTS)):
                    trace={}
                    choice=model.entry(row,k,COUNTS[n],trace=trace)
                    td=d5._total(times,trace['default'],COUNTS[n])
                    tc=d5._total(times,choice,COUNTS[n])
                    rows.append(dict(unit='+'.join(group),matrix=x,k=k,N=COUNTS[n],mode=trace['mode'],
                                     default=trace['default'],choice=choice,decision_ms=trace['decision_ms'],
                                     default_ms=td,choice_ms=tc,width_ms=d5._total(times,base.width[k],COUNTS[n]),
                                     ratio=td/(tc+trace['decision_ms']),
                                     width_ratio=d5._total(times,base.width[k],COUNTS[n])/(tc+trace['decision_ms'])))
    return rows,chosen


def summary(rows):
    """Replay statistics per reuse count: geometric means over cells, share of
    cells that read features or changed path, and the bound over units."""
    out={}
    for label,scope in (('all',lambda r:True),('N1',lambda r:r['N']==1),('N8+',lambda r:r['N']>=8),
                        ('k1',lambda r:r['k']==1),('k4+',lambda r:r['k']>=4)):
        sel=[r for r in rows if scope(r)]
        if not sel:
            continue
        unit=defaultdict(list)
        for r in sel:
            unit[r['unit']].append(log(r['ratio']))
        out[label]=dict(cells=len(sel),geomean=float(np.exp(np.mean([log(r['ratio']) for r in sel]))),
                        vs_width=float(np.exp(np.mean([log(r['width_ratio']) for r in sel]))),
                        paid=float(np.mean([r['mode'] not in ('D0','DB') for r in sel])),
                        switched=float(np.mean([r['choice']!=r['default'] for r in sel])),
                        worst=float(min(r['ratio'] for r in sel)),lcb=d6._lcb([np.mean(v) for v in unit.values()]))
    return out


def v6_control(records,strict=True):
    """The same-field V6 control: the original forty calibration inputs of
    this run, the R6 candidate pool, the corrected dispatch_v6 search and Model
    with their original cost grouping and units. Never an archived timing.
    strict=False accepts any subset of the forty (development smoke only)."""
    old=tuple(n for phase in ('cal','train','tune','fit5','fit6') for n in design.prev.inventory(phase))
    keep={k:{n:r for n,r in recs.items() if n in old} for k,recs in records.items()}
    present={n for v in keep.values() for n in v}
    if strict and any(sorted(v)!=sorted(old) for v in keep.values()) or not present:
        raise ValueError('the V6 control needs exactly the forty original calibration inputs'
                         if strict else 'the V6 control needs at least one original calibration input')
    rec={k:v for k,v in keep.items() if k in d5.BLOCKS['base']+d5.BLOCKS['wide']}
    rec={k:v for k,v in rec.items() if k in (1,4,16,32,64,128)}
    pool=design.prev.candidates
    names=sorted(old) if strict else sorted(present)
    found=d6.search(rec,pool,names,features=d6.FEATURES,modes=d6.MODES)
    model=d6.Model(rec,pool,found,features=d6.FEATURES,modes=d6.MODES)
    return model,found,rec


def tables(records,*,groups=None,replay=True,v6=True,strict=True):
    """Every V7 schedule from the calibration records of this run. The seven
    metadata tables are attached by the runner from the frozen metadata7.json.
    v6 adds the same-field V6 control on the original forty inputs. replay
    runs the outer leave-one-unit-out estimate of the main method and of the
    V6 control on calibration only. strict=False (development smoke) accepts
    any subset of the forty in the control."""
    start=time.perf_counter()
    groups=design.calibration_units() if groups is None else groups
    names=tuple(sorted(records[sorted(records)[0]]))
    out={};info={}
    for schedule,variant in VARIANTS.items():
        pool=variant.get('pool',design.candidates)
        feats=variant.get('features',FEATURES);modes=variant.get('modes',MODES)
        found=search(records,pool,names,features=feats,modes=modes,unit_groups=groups)
        out[schedule]=Model(records,pool,found,features=feats,modes=modes,unit_groups=groups)
        info[schedule]=found
    # Both paid schedules run the frozen adaptive_v7 table: the repeat
    # independently, the forced probe with one additional, discarded DP read
    # (select). A second fitted copy would drift from the table after the
    # online cost refit (development record, section 7 item 24).
    out['v7_repeat']=out[V]
    out['v7_always_probe']=out[V]
    rec6=None
    if v6:
        out['adaptive_v6'],info['adaptive_v6'],rec6=v6_control(records,strict=strict)
    info['fit_seconds']=time.perf_counter()-start
    if replay:
        info['nested'],info['nested_parameters']=nested(records,unit_groups=groups)
        if v6:
            info['v6_nested'],info['v6_nested_parameters']=d6.nested(rec6,pool=design.prev.candidates)
        info['nested_seconds']=time.perf_counter()-start-info['fit_seconds']
    return out,info


def manifest(tables,info):
    """Frozen, hashable description of every deployed schedule."""
    out=dict(schedules={s:SHARED[s] for s in design.SCHEDULES})
    for schedule in (*VARIANTS,'adaptive_v6'):
        if schedule in tables:
            out[schedule]=tables[schedule].manifest()
    out['objective']={s:info[s]['objective'] for s in (*VARIANTS,'adaptive_v6') if s in info}
    out['parameters']={s:info[s]['best'] for s in (*VARIANTS,'adaptive_v6') if s in info}
    out['always_probe']=dict(table=V,forced='DP')
    if 'nested' in info:
        out['nested']=summary(info['nested'])
        out['nested_parameters']=info['nested_parameters']
    if 'v6_nested' in info:
        out['v6_nested']=d6.summary(info['v6_nested'])
        out['v6_nested_parameters']=info['v6_nested_parameters']
    return out
