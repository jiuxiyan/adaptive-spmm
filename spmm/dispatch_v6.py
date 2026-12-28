"""R6. Width, budget, scale and gated feature schedules around width_v6.

One unified cost table serves every schedule. For each calibration group
(matrix, k, N) the cost of a path is the median over trials of
prepare + N*call, normalized by the geometric mean of every legal candidate
of the same group and compared in the log domain.

  width_v6         k only: lowest mean log cost over the primary N 1, 8, 32
  budget_v6        k and N
  scale_v6         row class (below 65536, below 196608, above) and k
  scale_budget_v6  row class, k and N. A class with fewer than three
                   independent units falls back to budget_v6. Reads nothing.
  adaptive_v6      the scale_budget_v6 default, then features only in the
                   (class, k, N) cells where the inner leave-one-unit-out
                   replay of the training fold found them worth their cost.

Feature modes (protocol 5.1). D0 reads metadata only; DP adds the bounded
column probe; DT adds one pass over the row pointers; DPT reads both. The
mode of a cell is fixed before anything is read. A cell that reads features
holds a depth-two bucket tree; a leaf with fewer than three independent
units takes the value of its parent, other leaves shrink towards it by lam.
A candidate j replaces the default d only if the estimated net saving
    g_j = T_d - T_j - C_decision - kappa*SE(g_j)
exceeds tau*T_d. The three times are milliseconds from the raw costs of the
same leaf of the training fold, never the dimensionless log score.

The mode of every cell and (lam, kappa, tau) are chosen by an inner
leave-one-unit-out replay inside the training fold; nested() repeats that
from an outer held-out unit. No test or hold-out timing, name or label is
read here. The private _archive flag reproduces the original, biased R6
calibration only when checking its historical frozen manifest.
"""
from collections import defaultdict
from math import exp, isclose, isfinite, log
import json
from pathlib import Path
import time

import numpy as np

from . import dispatch_v5 as d5
from . import probe_v6
from . import round6_design as design
from .dispatch_v3 import horizon
from .stats import read

COUNTS=design.COUNTS
PRIMARY=tuple(COUNTS.index(n) for n in design.PRIMARY_N)
SCALES=(65536,d5.LARGE_ROWS)
MIN_UNITS=3                    # independent units a class or a leaf needs
LAMBDAS=(1.,3.)
KAPPAS=(0.,1.)
TAUS=(0.,.03)
OVERLAP_CUTS=(1.,1.25,2.)      # items per union column: 1 is no sharing
TERCILES=(1/3,2/3)             # cuts of the other continuous features
MODES=('D0','DP','DT','DPT')
READS=dict(D0=0,DP=1,DT=1,DPT=2)
LONG,TAIL,ULTRA=128,(256,1.5),4096
FEATURES={'DP':('overlap','span','first','sampled_long'),
          'DT':('tail','ultra','ultra_nnz','excess')}
FEATURES['DPT']=FEATURES['DP']+FEATURES['DT']
NO_OVERLAP={m:tuple(f for f in v if f!='overlap') for m,v in FEATURES.items()}
NO_TAIL=('D0','DP')
FLOOR=.03                      # smallest relative uncertainty of a leaf estimate
FREE=('width_v6','budget_v6','scale_v6','scale_budget_v6')
VARIANTS={'adaptive_v6':{},'v6_no_overlap':dict(features=NO_OVERLAP),'v6_no_tail':dict(modes=NO_TAIL),
          'v6_no_new':dict(pool=lambda k:design.candidates(k,'v6_no_new')),
          'v6_no_sort':dict(pool=lambda k:design.candidates(k,'v6_no_sort'))}
V5=dict(width_v5='width_v5',adaptive_v5='adaptive_v5',simple_v5='simple_v5',v5_fixed='v5_fixed')
# Every reported schedule is one deployed table; repeated names share it.
SHARED={s:s for s in FREE+tuple(VARIANTS)}
SHARED.update({s:'width_v6' for s in ('budget_v6','scale_v6','scale_budget_v6')})
SHARED.update(v6_repeat='adaptive_v6',v6_always_probe='adaptive_v6',**V5)


def scale(rows):
    """Row class from the row count alone; no array is read."""
    return int(rows>=SCALES[0])+int(rows>=SCALES[1])


_UNITS=None


def units(names=()):
    """Leave-one-out units: the locked groups that lie inside names, then every
    other name on its own (development and test records)."""
    global _UNITS
    if _UNITS is None:
        _UNITS=design.calibration_units()
    whole=_UNITS
    if not names:
        return whole
    names=set(names)
    # A group counts only when all of its members are present (a formal fold
    # holds out whole groups); a member of a split group is a unit of its own.
    return tuple(g for g in whole if set(g)<=names)+tuple(
        (n,) for n in sorted(names-{n for g in whole if set(g)<=names for n in g}))


def _partition(names,unit_groups):
    """Explicit groups must partition the current fold, without partial units."""
    if unit_groups is None:
        return units(names)
    groups=tuple(tuple(g) for g in unit_groups)
    flat=[x for g in groups for x in g]
    if (not groups or not all(groups) or len(set(flat))!=len(flat)
            or set(flat)!=set(names)):
        raise ValueError('calibration units must partition the fold exactly once')
    return groups


def ultra(A):
    """Share of the nonzeros held by rows of ULTRA or more entries."""
    d=np.diff(A.indptr)
    return float(d[d>=ULTRA].sum())/int(A.nnz) if A.nnz else 0.


def vector(A,mode,features=None):
    """Decision-time features of one mode, in features[mode] order."""
    features=FEATURES if features is None else features
    out={}
    if mode in ('DP','DPT'):
        p=probe_v6.probe(A);n=A.shape[1]
        out.update(overlap=p['overlap'],span=p['local_span']/n,first=p['first_col_span']/n,
                   sampled_long=float(p['sampled_longest']>=LONG))
    if mode in ('DT','DPT'):
        s=d5.pointer(A)
        out.update(tail=float(s[2]>=TAIL[0] and s[1]>=TAIL[1]),ultra=float(s[2]>=ULTRA),
                   ultra_nnz=ultra(A),excess=float(s[3]))
    return np.array([out[f] for f in features[mode]],np.float64)


def from_row(row,mode,features=None):
    """The same features rebuilt from the exported record."""
    features=FEATURES if features is None else features
    out={}
    if mode in ('DP','DPT'):
        n=int(row['cols'])
        out.update(overlap=float(row['probe_overlap']),span=float(row['probe_local_span'])/n,
                   first=float(row['probe_first_col_span'])/n,
                   sampled_long=float(float(row['probe_sampled_longest'])>=LONG))
    if mode in ('DT','DPT'):
        out.update(tail=float(float(row['ptr_longest'])>=TAIL[0] and float(row['ptr_cv'])>=TAIL[1]),
                   ultra=float(float(row['ptr_longest'])>=ULTRA),ultra_nnz=float(row['ultra_nnz']),
                   excess=float(row['ptr_excess']))
    return np.array([out[f] for f in features[mode]],np.float64)


def decision_ms(A,mode,repeats=11):
    """First and median time of one complete decision: the features of the
    mode, then the frozen lookup. The lookup runs on a representative cell of
    the same depth and candidate count because the real table is fitted after
    calibration. Nothing is cached between calls."""
    def once():
        # The features of the mode are read inside the timer, as online.
        tick=time.perf_counter()
        x=None if mode=='D0' else vector(A,mode)
        _PROBE.decide(x,int(A.nnz))
        return (time.perf_counter()-tick)*1e3
    first=once()
    return first,float(np.median([once() for _ in range(repeats)]))


def extra(A):
    """Persisted record of one input, outside every timed region: the R5
    fields, the probe values, the ultra-long share and the decision cost of
    the four modes."""
    out=d5.features(A)
    out.update({'probe_'+k:v for k,v in probe_v6.probe(A).items()})
    out['ultra_nnz']=ultra(A)
    for mode in MODES:
        first,median=decision_ms(A,mode)
        out[f'dec_{mode.lower()}_first_ms']=first
        out[f'dec_{mode.lower()}_ms']=median
    return out


def cost_ms(row,mode):
    """Recorded decision cost of a mode for one input."""
    return float(row[f'dec_{mode.lower()}_ms'])


def _decision_cost(recs,sample,mode):
    return float(np.exp(np.mean([log(cost_ms(recs[x]['row'],mode)) for x in sample])))


def records(folder,*,strict=True,protocol=design):
    """Per-matrix records of the calibration rectangles of this run.

    strict requires the locked inventory and fingerprints of every phase. A
    development smoke run on a subset passes strict=False and gets small
    tables that are never used for a formal result."""
    folder=Path(folder)
    ids=protocol.identities() if strict else {}
    out=defaultdict(dict)
    for phase in protocol.CAL:
        allowed=set(protocol.inventory(phase))
        for block in d5.BLOCKS:
            spec=json.loads((folder/f'{phase}_{block}_run.json').read_text())
            rows=read(folder/f'{phase}_{block}_matrices.csv')
            meta={r['matrix']:r for r in rows}
            if len(meta)!=len(rows) or not set(meta)<=allowed or (strict and set(meta)!=allowed):
                raise ValueError('unexpected calibration matrix in '+phase)
            if strict and {n:r['sha256'] for n,r in meta.items()}!={n:ids[n] for n in allowed}:
                raise ValueError('calibration fingerprint changed in '+phase)
            counts=tuple(spec['counts'])
            if spec['rounds']<1 or strict and (tuple(spec['widths'])!=d5.BLOCKS[block] or not set(COUNTS)<=set(counts)):
                raise ValueError(f'calibration requires all reuse counts at all widths: {phase}_{block}')
            skipped={(x['matrix'],x['k'],x['method']):x['reason']
                     for x in json.loads((folder/f'{phase}_{block}_skipped.json').read_text())}
            times=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
            events=defaultdict(dict)
            trials=set()
            for r in read(folder/f'{phase}_{block}_raw.csv'):
                if r['method']!=r['chosen'] or r['matrix'] not in meta:
                    raise ValueError('fixed calibration required')
                name,k,m,n=r['matrix'],int(r['k']),r['method'],int(r['N'])
                trial=(name,k,m,n,int(r['trial']))
                if trial in trials or not 0<=trial[-1]<spec['rounds'] or k not in spec['widths'] or n not in counts:
                    raise ValueError('duplicate or out-of-grid calibration trial')
                if strict and m not in protocol.candidates(k):
                    raise ValueError('calibration path outside the declared pool')
                trials.add(trial)
                rec=(float(r['prepare_ms']),float(r['call_ms']))
                if not all(isfinite(v) and v>0 for v in rec) or not isclose(
                        rec[0]+n*rec[1],float(r['total_ms']),rel_tol=1e-9,abs_tol=1e-12):
                    raise ValueError('nonpositive or invalid measurement')
                times[name,k][m][n].append(rec)
            for r in read(folder/f'{phase}_{block}_events.csv'):
                name,k,m=r['matrix'],int(r['k']),r['method']
                if name not in meta or k not in spec['widths'] or m in events[name,k]:
                    raise ValueError('duplicate or out-of-grid calibration event')
                events[name,k][m]=float(r['device_ms'])
            for name in sorted(meta):
                for k in spec['widths']:
                    out[k][name]=dict(times={m:dict(v) for m,v in times[name,k].items()},events=events[name,k],
                                      row=meta[name],trials=spec['rounds'],counts=counts,
                                      missing={(n,kk,m):reason for (n,kk,m),reason in skipped.items() if n==name})
    if not out:
        raise ValueError('no calibration records')
    return {k:dict(v) for k,v in sorted(out.items())}


def _subset(records,names):
    return {k:{n:r for n,r in recs.items() if n in names} for k,recs in records.items()}


def _lcb(per_unit):
    """Mean log gain over units minus one standard error of that mean."""
    values=np.array(per_unit,float)
    if len(values)<2:
        return float(values.mean()) if len(values) else 0.
    return float(values.mean()-values.std(ddof=1)/np.sqrt(len(values)))


def _total(rec,n,m,cache):
    """Median total time of one path; shared by every fold of one search."""
    key=(id(rec['times']),n,m)
    if key not in cache:
        cache[key]=d5._total(rec['times'],m,n)
    return cache[key]


class Base:
    """Unified cost table and the four feature-free schedules of one fold."""
    def __init__(self,records,pool,cache=None,*,unit_groups=None):
        self.pool=pool
        cache={} if cache is None else cache
        self.k=tuple(sorted(records))
        self.names=tuple(sorted(records[self.k[0]]))
        if any(sorted(recs)!=list(self.names) for recs in records.values()):
            raise ValueError('every width needs the same calibration matrices')
        group={n:i for i,g in enumerate(_partition(self.names,unit_groups)) for n in g}
        self.unit={n:group[n] for n in self.names}
        self.rows={n:int(records[self.k[0]][n]['row']['rows']) for n in self.names}
        self.nnz={n:int(records[self.k[0]][n]['row']['nnz']) for n in self.names}
        self.scale={n:scale(self.rows[n]) for n in self.names}
        self.valid={};self.cost={};self.time={};self.width={};self.budget={};self.scale_path={};self.default={}
        for k in self.k:
            recs=records[k]
            paths=tuple(pool(k) if callable(pool) else pool)
            valid=[m for m in paths if not d5.Table._missing(k,recs,m)]
            if not valid:
                raise ValueError(f'no complete calibration candidate for width {k}')
            T=np.full((len(self.names),len(COUNTS),len(valid)),np.nan)
            for i,n in enumerate(self.names):
                for c,m in enumerate(valid):
                    T[i,:,c]=[_total(recs[n],h,m,cache) for h in COUNTS]
            if not np.isfinite(T).all() or (T<=0).any():
                raise ValueError(f'nonpositive calibration time at width {k}')
            self.valid[k]=tuple(valid);self.time[k]=T
            self.cost[k]=np.log(T/np.exp(np.log(T).mean(axis=2,keepdims=True)))
            self.width[k]=valid[int(np.argmin(self.cost[k][:,PRIMARY,:].mean(axis=(0,1))))]
            self.budget[k]=tuple(valid[c] for c in np.argmin(self.cost[k].mean(axis=0),axis=1))
            for s in range(len(SCALES)+1):
                idx=[i for i,n in enumerate(self.names) if self.scale[n]==s]
                if len({self.unit[self.names[i]] for i in idx})<MIN_UNITS:
                    continue
                part=self.cost[k][idx]
                self.scale_path[s,k]=valid[int(np.argmin(part[:,PRIMARY,:].mean(axis=(0,1))))]
                for c in range(len(COUNTS)):
                    self.default[s,k,c]=valid[int(np.argmin(part[:,c,:].mean(axis=0)))]

    def path(self,mode,s,k,n):
        """n is the index of the reuse count in COUNTS."""
        if mode=='width_v6':
            return self.width[k]
        if mode=='budget_v6':
            return self.budget[k][n]
        if mode=='scale_v6':
            return self.scale_path.get((s,k),self.width[k])
        if mode=='scale_budget_v6':
            return self.default.get((s,k,n),self.budget[k][n])
        raise ValueError('unknown schedule '+mode)

    def select(self,A,k,reuse,mode,trace=None):
        """Online decision inside the timed job. Reads the shape only."""
        return self.entry(dict(rows=A.shape[0]),k,reuse,mode,trace)

    def entry(self,row,k,reuse,mode,trace=None):
        if trace is None:
            trace={}
        if k not in self.width:
            # Includes q=8 of the independent one-step projection check.
            trace.update(fallback='tile',mode='D0',final='tile',decision_ms=0.)
            return 'tile'
        final=self.path(mode,scale(int(row['rows'])),k,COUNTS.index(horizon(reuse)))
        trace.update(mode='D0',default=final,final=final,switched=False,decision_ms=0.)
        return final

    def manifest(self):
        return dict(names=list(self.names),widths={str(k):dict(
            enabled=list(self.valid[k]),width=self.width[k],budget=dict(zip(map(str,COUNTS),self.budget[k])),
            scale={str(s):self.scale_path[s,k] for (s,kk) in self.scale_path if kk==k},
            default={f'{s},{n}':self.default[s,k,n] for (s,kk,n) in self.default if kk==k}) for k in self.k})


def _split(X,Y,idx,flags,overlap):
    """Best (feature, cut) of one subset by the multi-output squared error."""
    best=None
    for f in range(X.shape[1]):
        col=X[idx,f]
        cuts=(.5,) if f in flags else OVERLAP_CUTS if f==overlap else np.quantile(col,TERCILES)
        for c in cuts:
            mask=col<=c
            nl=int(mask.sum());nr=len(idx)-nl
            if min(nl,nr)<2:
                continue
            sl=Y[idx[mask]].sum(0);sr=Y[idx].sum(0)-sl
            score=float(sl@sl/nl+sr@sr/nr)
            if best is None or score>best[0]+1e-12:
                best=(score,f,c,mask)
    return best


class Tree:
    """Greedy depth-two bucket tree of one cell. Splits depend on the features
    and targets only; leaves keep their subsets so that lam is chosen later."""
    def __init__(self,features,X,Y,LU,U):
        self.features=tuple(features)
        flags={i for i,f in enumerate(self.features) if f in ('sampled_long','tail','ultra')}
        overlap=self.features.index('overlap') if 'overlap' in self.features else None
        self.nodes=[];self.leaves=[];self.Y=Y;self.LU=LU;self.U=np.asarray(U)
        self.inner=[]            # (ancestors, own subset) of every internal node
        def grow(idx,chain,depth):
            found=_split(X,Y,idx,flags,overlap) if depth<2 and len(set(self.U[idx]))>=2*MIN_UNITS else None
            if found is None:
                # A leaf is its own subset behind those of all its ancestors.
                self.leaves.append(tuple(chain)+(idx,))
                return -len(self.leaves)
            _,f,c,mask=found
            here=len(self.nodes);self.nodes.append(None);self.inner.append(tuple(chain)+(idx,))
            left=grow(idx[mask],chain+(idx,),depth+1);right=grow(idx[~mask],chain+(idx,),depth+1)
            self.nodes[here]=(f,c,left,right)
            return here
        grow(np.arange(len(X)),(),0)
        self.root=np.arange(len(X))

    def leaf(self,x):
        if not self.nodes:
            return 0            # a tree without a split is one leaf
        node=0
        while node>=0:
            f,c,left,right=self.nodes[node]
            node=left if x[f]<=c else right
        return -node-1

    def _values(self,chains,lam):
        value=np.empty((len(chains),self.Y.shape[1]));se=np.empty_like(value)
        lu=np.empty(len(chains))
        for i,chain in enumerate(chains):
            v=self.Y[self.root].mean(0);l=float(self.LU[self.root].mean());own=self.root
            for idx in chain:
                if len(set(self.U[idx]))>=MIN_UNITS:
                    w=len(idx)/(len(idx)+lam)
                    v=w*self.Y[idx].mean(0)+(1-w)*v
                    l=w*float(self.LU[idx].mean())+(1-w)*l
                    own=idx
            value[i]=v;lu[i]=l
            spread=self.Y[own].std(0,ddof=1) if len(own)>1 else np.zeros(self.Y.shape[1])
            se[i]=spread/np.sqrt(len(set(self.U[own])))+FLOOR
        return value,se,lu

    def stats(self,lam):
        """Shrunk leaf values [leaf, candidate], their standard error and the
        log time of the default path per nonzero."""
        return self._values(self.leaves,lam)

    def inner_stats(self,lam):
        """The same shrinkage stopped at every internal node, for the offline
        sensitivity analysis that does not use a feature family."""
        return self._values(self.inner,lam)


class Cell:
    """Frozen decision of one (class, k, N) that reads features."""
    __slots__=('mode','nodes','value','se','log_unit','cost','kappa','tau','default','index','nvalue','nse','nlu')

    def __init__(self,mode,nodes,value,se,log_unit,cost,kappa,tau,default,index,node=None):
        self.mode=mode;self.nodes=[tuple(n) for n in nodes];self.value=np.asarray(value)
        self.se=np.asarray(se);self.log_unit=np.asarray(log_unit);self.cost=float(cost)
        self.kappa=float(kappa);self.tau=float(tau);self.default=default;self.index=tuple(index)
        self.nvalue,self.nse,self.nlu=node if node is not None else (None,None,None)

    def _walk(self,x,mask):
        """(index, kind) of where x ends: a leaf, or the internal node whose
        split reads a masked feature (offline sensitivity only)."""
        if not self.nodes:
            return 0,'leaf'        # a tree without a split is one leaf
        node=0
        while node>=0:
            f,c,left,right=self.nodes[node]
            if f in mask and self.nvalue is not None:
                return node,'node'
            node=left if x[f]<=c else right
        return -node-1,'leaf'

    def leaf(self,x):
        index,kind=self._walk(x,())
        return index

    def decide(self,x,nnz,mask=()):
        """Final path and its trace from one feature vector. All estimates are
        milliseconds: T_j = nnz * exp(log_unit + log ratio to the default)."""
        if x is None:
            leaf,kind=0,'leaf'
        else:
            leaf,kind=self._walk(x,mask)
        r,se,lu=((self.value[leaf],self.se[leaf],self.log_unit[leaf]) if kind=='leaf'
                 else (self.nvalue[leaf],self.nse[leaf],self.nlu[leaf]))
        td=nnz*exp(lu)
        gain=td*(1.-np.exp(r))-self.cost
        safe=gain-self.kappa*td*np.exp(r)*se
        j=int(np.argmax(safe))
        final=self.index[j] if safe[j]>self.tau*td else self.default
        return final,dict(leaf=leaf,candidate=self.index[j],predicted_default_ms=td,
                          decision_ms=self.cost,switched=final!=self.default)


def _probe_cell():
    """Representative cell for timing the decision before a table exists:
    the full candidate list of the wide block and a complete depth-two tree."""
    index=tuple(design.candidates(128))
    value=np.zeros((4,len(index)));se=np.full((4,len(index)),FLOOR)
    return Cell('DPT',[(0,.5,-1,1),(1,.5,-2,-3)],value,se,np.zeros(4),0.,0.,0.,index[0],index)


_PROBE=_probe_cell()


class Model:
    """One frozen gated schedule: the cost table of its training fold, the
    mode of every cell and, where features are read, its tree and costs."""
    def __init__(self,records,pool,found,*,features=FEATURES,modes=MODES,always_probe=False,unit_groups=None):
        self.base=Base(records,pool,unit_groups=unit_groups)
        features={m:tuple(v) for m,v in features.items()}
        best=found['best']
        self.lam=float(best['lam']);self.kappa=float(best['kappa']);self.tau=float(best['tau'])
        self.features={m:tuple(v) for m,v in features.items()}
        self.modes=tuple(modes);self.always_probe=bool(always_probe)
        self.cells={}
        rows=records[self.base.k[0]]
        self.dec={m:_decision_cost(rows,self.base.names,m) for m in MODES}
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
            cost=_decision_cost(rows,names,mode)
            self.cells[s,k,n]=Cell(mode,tree.nodes,value,se,lu,cost,self.kappa,self.tau,d,self.base.valid[k],
                                   node=tree.inner_stats(self.lam))

    def _route(self,rows,nnz,features,k,n,trace,paid,mask=()):
        if trace is None:
            trace={}
        if k not in self.base.width:
            trace.update(fallback='tile',mode='D0',final='tile',decision_ms=0.)
            return 'tile'
        s=scale(rows)
        default=self.base.default.get((s,k,n),self.base.budget[k][n])
        cell=self.cells.get((s,k,n))
        if cell is None:
            if paid and self.always_probe:
                features('DP')   # measured and discarded
            trace.update(mode='D0',default=default,final=default,switched=False,decision_ms=self.dec['D0'])
            return default
        if paid and self.always_probe and cell.mode=='DT':
            features('DP')       # measured and discarded
        final,t=cell.decide(features(cell.mode),nnz,mask)
        trace.update(mode=cell.mode,default=default,final=final,**t)
        return final

    def select(self,A,k,reuse,mode=None,trace=None):
        """Online decision inside the timed job. Receives A, k, N and frozen numbers."""
        return self._route(A.shape[0],int(A.nnz),lambda m:vector(A,m,self.features),k,
                           COUNTS.index(horizon(reuse)),trace,True)

    def entry(self,row,k,reuse,mode=None,trace=None,mask=()):
        """Independent reconstruction from the exported numerical features.
        mask holds feature positions the decision must not use (offline only)."""
        return self._route(int(row['rows']),int(row['nnz']),lambda m:from_row(row,m,self.features),k,
                           COUNTS.index(horizon(reuse)),trace,False,mask)

    @property
    def width(self):
        return self.base.width

    def manifest(self):
        out=dict(lam=self.lam,kappa=self.kappa,tau=self.tau,always_probe=self.always_probe,
                 features={m:list(v) for m,v in self.features.items()},modes=list(self.modes),
                 decision_ms=self.dec,base=self.base.manifest(),cells={})
        for (s,k,n),c in sorted(self.cells.items()):
            out['cells'][f'{s},{k},{COUNTS[n]}']=dict(
                mode=c.mode,nodes=[list(x) for x in c.nodes],default=c.default,decision_ms=c.cost,
                value=c.value.tolist(),se=c.se.tolist(),log_unit=c.log_unit.tolist())
        return out


def _picks(stats,leaf,nnz,cost,default,*,archive_ms=None):
    """Predict the choice for every parameter tuple before scoring any of them.

    Match Cell.decide: log-unit time is fitted separately for each lambda.
    Only historical R6 verification passes the measured default here.
    """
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


def search(records,pool,names,*,features=FEATURES,modes=MODES,unit_groups=None,class_costs=False,_archive=False):
    """Inner leave-one-unit-out choice of (lam, kappa, tau) and of the mode of
    every cell, inside one training set.

    For every held-out unit the remaining units form a fold with its own
    width, budget and default paths, one tree per (class, k, N) and mode, and
    decision costs predicted from the fold. The realized log net gain of a
    decision is log(T_default / (T_choice + C_decision)). A cell reads a mode
    only where its mean over units less one standard error beats D0; equal
    scores keep the mode that reads less. The objective is that bound over
    units of the mean over all cells; ties keep fewer scans, then the simpler
    parameters. Set class_costs=True for R7 to match deployed class-local
    scan costs. The default keeps the global R6 estimator for comparisons."""
    names=tuple(sorted(names))
    groups=_partition(names,unit_groups)
    if len(groups)<2:
        raise ValueError('inner search needs at least two independent units')
    features={m:tuple(v) for m,v in features.items()}
    cache={}
    widths=tuple(sorted(records))
    if any(not set(names)<=set(records[k]) for k in widths):
        raise ValueError('every width needs the same calibration matrices')
    rows=records[widths[0]]
    scales={x:scale(int(rows[x]['row']['rows'])) for x in names}
    X={(m,n):from_row(rows[n]['row'],m,features) for m in modes if m!='D0' for n in names}
    keys=[(lam,kappa,tau) for lam in LAMBDAS for kappa in KAPPAS for tau in TAUS]
    net={key:{} for key in keys};free={}
    cells=[(s,k,n) for k in widths for s in range(len(SCALES)+1) for n in range(len(COUNTS))]
    for group in groups:
        train=[n for n in names if n not in group]
        fold=Base(_subset(records,train),pool,cache,unit_groups=[g for g in groups if g!=group])
        recs=records[fold.k[0]]
        d0=_decision_cost(recs,train,'D0')
        dec={}
        for s in set(fold.scale.values()):
            sample=[x for x in train if not class_costs or fold.scale[x]==s]
            for m in modes:
                if m!='D0':
                    dec[s,m]=_decision_cost(recs,sample,m)
        place={n:i for i,n in enumerate(fold.names)}
        for k in fold.k:
            valid=fold.valid[k];names_k=[n for n in fold.names if n in records[k]]
            take=[place[n] for n in names_k]
            cost=fold.cost[k][take];time=fold.time[k][take]
            where={n:i for i,n in enumerate(names_k)}
            # The held-out unit is outside the fold: its own measured totals
            # enter only as the realized outcome of each replayed decision.
            def held_time(x,n,m):
                return _total(records[k][x],COUNTS[n],m,cache)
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
                            picks=_picks(stats,tree.leaf(X[mode,x]),int(rows[x]['row']['nnz']),
                                         dec[s,mode],c,archive_ms=held_time(x,n,d) if _archive else None)
                            actual=held_time(x,n,d)
                            for key,pick in picks.items():
                                net[key][x,k,n,mode]=log(actual/(held_time(x,n,valid[pick])+dec[s,mode]))
            for x in group:
                if x not in records[k]:
                    continue
                for n in range(len(COUNTS)):
                    td=held_time(x,n,fold.default.get((scales[x],k,n),fold.budget[k][n]))
                    free[x,k,n]=log(td/(td+d0))
    table={};gates={}
    for key in keys:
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
                    score[mode]=_lcb(per)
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
        table[key]=_lcb(per);gates[key]=gate
    order=sorted(keys,key=lambda key:(-round(table[key],10),
                                     sum(READS[m] for m in gates[key].values()),key[0],-key[2],-key[1]))
    best=order[0]
    return dict(best=dict(lam=best[0],kappa=best[1],tau=best[2]),gate=gates[best],
                objective=[dict(lam=k[0],kappa=k[1],tau=k[2],lcb=table[k],
                                scans=sum(READS[m] for m in gates[k].values())) for k in order])


def nested(records,*,pool=None,features=FEATURES,modes=MODES,unit_groups=None,class_costs=False,_archive=False):
    """Outer leave-one-unit-out replay. The modes, trees, decision costs and
    the default and width_v6 paths of every decision come from the training
    fold only. One row per held-out (matrix, k, N): the mode that was read,
    the realized ratio over the fold's width_v6 path and over its default,
    both with the predicted decision cost charged."""
    pool=pool or design.candidates
    names=sorted(records[sorted(records)[0]])
    rows=[];chosen=[]
    groups=_partition(names,unit_groups)
    if any(sorted(recs)!=names for recs in records.values()):
        raise ValueError('every width needs the same calibration matrices')
    for group in groups:
        train=[n for n in names if n not in group]
        training=_subset(records,train)
        remaining=[g for g in groups if g!=group]
        found=search(training,pool,train,features=features,modes=modes,unit_groups=remaining,
                     class_costs=class_costs,_archive=_archive)
        model=Model(records if _archive else training,pool,found,features=features,modes=modes,
                    unit_groups=groups if _archive else remaining)
        chosen.append(dict(unit='+'.join(group),**found['best'],
                           gate={f'{s},{k},{COUNTS[n]}':m for (s,k,n),m in sorted(found['gate'].items())}))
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
                    tw=d5._total(times,base.width[k],COUNTS[n])
                    rows.append(dict(unit='+'.join(group),matrix=x,k=k,N=COUNTS[n],mode=trace['mode'],
                                     default=trace['default'],choice=choice,decision_ms=trace['decision_ms'],
                                     width_ms=tw,choice_ms=d5._total(times,choice,COUNTS[n]),
                                     default_ms=d5._total(times,trace['default'],COUNTS[n]),
                                     ratio=tw/(d5._total(times,choice,COUNTS[n])+trace['decision_ms']),
                                     default_ratio=d5._total(times,trace['default'],COUNTS[n])/
                                     (d5._total(times,choice,COUNTS[n])+trace['decision_ms'])))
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
                        default=float(np.exp(np.mean([log(r['default_ratio']) for r in sel]))),
                        paid=float(np.mean([r['mode']!='D0' for r in sel])),
                        switched=float(np.mean([r['choice']!=r['default'] for r in sel])),
                        worst=float(min(r['ratio'] for r in sel)),lcb=_lcb([np.mean(v) for v in unit.values()]))
    return out


def baselines(folder,*,smoke=False):
    """The V5 controls on the 32 original calibrators of this run. The formal
    run requires the complete original inventory; a development smoke run on a
    subset gets relaxed tables that are never used for a formal result."""
    from . import schedule_v5 as sv
    if smoke:
        rec=d5.calibration(folder)
        historical,info=sv.build(rec,archived=True)
        corrected,_=sv.build(rec,archived=False)
        out=dict(width_v5=d5.Table(rec,lambda k:d5.candidates(k),archived=True),adaptive_v5=historical['adaptive_v5'],
                 simple_v5=d5.Simple(),v5_fixed=corrected['adaptive_v5'])
    else:
        historical,info=d5.baseline_models(folder,archived=True)
        corrected,info_new=d5.baseline_models(folder,archived=False)
        out=dict(width_v5=historical['width_v5'],adaptive_v5=historical['adaptive_v5'],
                 simple_v5=historical['simple_v5'],v5_fixed=corrected['adaptive_v5'])
        info=dict(historical=info,corrected=info_new)
    return out,info


def tables(folder,*,smoke=False,replay=True,_archive=False):
    """Every V6 schedule from the calibration rectangles of this run. The nine
    same-pool schedules share one candidate list; the restricted and the V5
    controls are refitted on the same calibration inputs."""
    start=time.perf_counter()
    rec=records(folder,strict=not smoke)
    out={};info={}
    base=Base(rec,design.candidates)
    out.update({s:base for s in FREE})
    for schedule,variant in VARIANTS.items():
        pool=variant.get('pool',design.candidates)
        features=variant.get('features',FEATURES);modes=variant.get('modes',MODES)
        found=search(rec,pool,base.names,features=features,modes=modes,_archive=_archive)
        out[schedule]=Model(rec,pool,found,features=features,modes=modes)
        info[schedule]=found
    out['v6_repeat']=out['adaptive_v6']
    out['v6_always_probe']=Model(rec,design.candidates,info['adaptive_v6'],always_probe=True)
    old,info['v5']=baselines(folder,smoke=smoke)
    out.update(old)
    info['fit_seconds']=time.perf_counter()-start
    if replay and not smoke:
        # Honest estimate on calibration: every unit held out in turn.
        info['nested'],info['nested_parameters']=nested(rec,_archive=_archive)
        info['nested_seconds']=time.perf_counter()-start-info['fit_seconds']
    return out,info


def manifest(tables,info):
    """Frozen, hashable description of every deployed schedule."""
    out=dict(schedules={s:SHARED[s] for s in design.SCHEDULES})
    for schedule in sorted({SHARED[s] for s in design.SCHEDULES}|{'v6_always_probe'}):
        out[schedule]=tables[schedule].manifest()
    out['objective']={s:info[s]['objective'] for s in VARIANTS}
    out['v5']=info['v5']
    if 'nested' in info:
        out['nested']=summary(info['nested'])
    return out


if __name__=='__main__':
    import sys
    found=tables(sys.argv[1],smoke=len(sys.argv)>2)
    for schedule in design.SCHEDULES:
        print(schedule,SHARED[schedule])
    for schedule in VARIANTS:
        gate=found[1][schedule]['gate']
        print(schedule,found[1][schedule]['best'],{m:sum(1 for v in gate.values() if v==m) for m in MODES})
