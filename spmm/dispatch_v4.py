"""R4. Compile width, horizon and structural plans from independent calibration only."""
from collections import defaultdict
from math import log, sqrt, isfinite
from statistics import median, fmean

import numpy as np
from scipy import sparse
from .cpu_backend import canonical, native
from .datasets import random_rows
from .dispatch_v2 import FAMILIES
from .dispatch_v3 import POOL as OLD, DIRECT, PACKED, EXTRA, HORIZONS, horizon
from .stats import read

NEW=('balance','compact')
POOL=OLD+NEW+('packed_cusparse',)
MODES=('width_v4','budget_v4','adaptive_v4','v4_no_new','v4_custom')
KINDS=('small','extreme','tail','pair','local','scatter','wide','regular')
SCALES=('mid','large')
FIT=('tune_hubs','tune_ultra','tune_band','tune_graph','tune_cluster','tune_mixed',
     'tune_fan','tune_wide')
ALLOWED={'cal':FAMILIES, 'train':EXTRA, 'tune':FIT}


def extra_inputs():
    """Independent calibrators. No archive/test bytes, names or measured speeds."""
    n=65536
    lengths=np.full(n,5)
    lengths[::384]=1408
    yield 'tune_hubs',random_rows(lengths,n,431)
    lengths=np.full(n,9)
    lengths[::1024]=12288
    yield 'tune_ultra',random_rows(lengths,n,432)
    order=311296
    yield 'tune_band',canonical(sparse.diags([1.]*5,[-257,-1,0,1,257],
                                              shape=(order,order),format='csr'))
    rng=np.random.default_rng(433)
    yield 'tune_graph',random_rows(rng.integers(0,12,order),order,434)
    base=random_rows(np.full(57344,5),57344,435)
    yield 'tune_cluster',canonical(sparse.kron(base,rng.uniform(.1,2.,(4,4)),format='csr'))
    lengths=rng.integers(1,9,order)
    lengths[::521]=1536
    yield 'tune_mixed',random_rows(lengths,order,436)
    lengths=np.full(order,4)
    lengths[::3072]=10240
    yield 'tune_fan',random_rows(lengths,order,437)
    yield 'tune_wide',random_rows(np.full(32768,54),32768,438)


def features(A):
    out=np.empty(3,np.float64)
    j=native().signature4(A.shape[0],A.indptr.ctypes.data,A.indices.ctypes.data,out.ctypes.data)
    return dict(excess128=int(out[0]),pair_match=float(out[1]),narrow_share=float(out[2]),
                kind4=KINDS[j])


def kind_of(row):
    """Independent reconstruction from the exported numerical features."""
    rows,nnz,maxlen=int(row['rows']),int(row['nnz']),int(float(row['longest']))
    if nnz<65536:
        return 'small'
    if maxlen>=4096:
        return 'extreme'
    if maxlen>=256 and 100*int(row['excess128'])>=nnz:
        return 'tail'
    if float(row['pair_match'])>=.5:
        return 'pair'
    if nnz<=8*rows:
        return 'local' if float(row['narrow_share'])>=.5 else 'scatter'
    return 'wide' if nnz>=28*rows else 'regular'


def scale(m):
    return 'large' if m>=196608 else 'mid'


def fit_costs(raw,events,n,pool):
    """Estimate each candidate from matched trials, combining wall and warm slopes.

    Pool only identical transfer paths. Split-task construction and library
    descriptors have their own measured preparation costs. The barrier term
    is a nonnegative common intercept. At N=16 interpolate between 8 and 32.
    """
    methods=[m for m in pool if m in raw and m in events]
    if not methods:
        return {}
    counts=sorted(set.intersection(*(set(raw[m]) for m in methods)))
    if not counts:
        return {}
    short,long=counts[0],counts[-1]
    def values(m,h):
        return raw[m][h]
    def call(m,h):
        return median(c for p,c in values(m,h))
    slope={m:sqrt(events[m]*call(m,long)) for m in methods}
    sync=max(0.,median(short*(call(m,short)-slope[m]) for m in methods))
    lo=max((a for a in counts if a<=n),default=short)
    hi=min((a for a in counts if a>=n),default=long)
    blend=(n-lo)/(hi-lo) if hi!=lo else 0.
    scores={}
    for group in (DIRECT,PACKED+('compact',),('balance',),('packed_cusparse',)):
        part=[m for m in methods if m in group]
        if not part:
            continue
        prep=median(p for m in part for h in counts for p,c in values(m,h))
        for m in part:
            def total(h):
                return median(p+h*c for p,c in values(m,h))
            observed=total(lo)*(1.-blend)+total(hi)*blend
            estimate=prep+sync+n*slope[m]
            # Blend in the actual total for this horizon to preserve expensive
            # one-shot conversions, not just the warmed invocation rate.
            scores[m]=.5*(log(observed)+log(estimate))
    return scores


def _choice(scores, fallback, margin):
    if not scores:
        return fallback
    winner=min(scores,key=scores.get)
    if fallback not in scores or scores[winner] < scores[fallback]+log(1-margin):
        return winner
    return fallback


class Routes:
    def __init__(self, records, pool):
        self.pool=pool
        self.width={}
        self.budget={}
        self.plans={}
        self.direct={}
        self.accepted={}
        for k,rows in sorted(records.items()):
            costs={(key,n):fit_costs(raw,events,n,pool)
                   for key,(raw,events,kind,size) in rows.items() for n in HORIZONS}
            valid=tuple(m for m in pool if all(m in c for c in costs.values()))
            if not valid:
                raise ValueError(f'no complete calibration candidate for width {k}')
            self.accepted[k]=valid
            wscore={m:fmean(s[m] for (name,n),s in costs.items() if n!=16) for m in valid}
            self.width[k]=min(wscore,key=wscore.get)
            for n in HORIZONS:
                prior={m:fmean(costs[name,n][m] for name in rows) for m in valid}
                common=_choice(prior,self.width[k],.02)
                self.budget[k,n]=common
                for size in SCALES:
                    routes=[]
                    for kind in KINDS:
                        family=[name for name,(_,_,g,b) in rows.items() if g==kind]
                        local=[name for name in family if rows[name][3]==size] or family
                        # Back off across scales before using a global prior.
                        # Preserve selectivity for the rare, very long rows.
                        weight=.94 if kind in ('extreme','tail') else .85
                        target={m:weight*fmean(costs[name,n][m] for name in local)
                                +(1-weight)*prior[m] for m in valid} if local else {}
                        margin=.08 if kind=='small' else .03 if kind in ('tail','extreme') else .05
                        routes.append(_choice(target,common,margin))
                    self.plans[k,n,size]=tuple(routes)
                    self.direct[k,n,size]=routes[1] if len(set(routes[1:]))==1 else None

    def select(self,A,k,reuse,mode='adaptive_v4'):
        n=horizon(reuse)
        if k not in self.width:
            # Includes q=8 in the independent one-step projection test.
            return 'tile'
        if mode=='width_v4':
            return self.width[k]
        if mode=='budget_v4':
            return self.budget[k,n]
        key=(k,n,scale(A.shape[0]))
        if A.nnz<65536:
            return self.plans[key][0]
        known=self.direct[key]
        if known is not None:
            return known
        tag=native().signature4(A.shape[0],A.indptr.ctypes.data,A.indices.ctypes.data,None)
        return self.plans[key][tag]

    def entry(self,row,k,reuse,mode='adaptive_v4'):
        n=horizon(reuse)
        if k not in self.width:
            return 'tile'
        if mode=='width_v4':
            return self.width[k]
        if mode=='budget_v4':
            return self.budget[k,n]
        return self.plans[k,n,scale(int(row['rows']))][KINDS.index(kind_of(row))]

    def manifest(self):
        return [dict(k=k,reuse=n,scale=size,enabled=list(self.accepted[k]),
                     width=self.width[k],budget=self.budget[k,n],**dict(zip(KINDS,choices)))
                for (k,n,size),choices in sorted(self.plans.items())]


def calibration(folder,phases=('cal','train','tune')):
    data=defaultdict(dict)
    for phase in phases:
        if phase not in ALLOWED:
            raise ValueError('evaluation data cannot be used in the fit')
        meta={r['matrix']:r for r in read(folder/f'{phase}_matrices.csv')}
        if not set(meta)<=set(ALLOWED[phase]):
            raise ValueError('unexpected calibration matrix')
        timings=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
        events=defaultdict(dict)
        for r in read(folder/f'{phase}_events.csv'):
            events[r['matrix'],int(r['k'])][r['method']]=float(r['device_ms'])
        for r in read(folder/f'{phase}_raw.csv'):
            if r['method']!=r['chosen'] or r['matrix'] not in meta:
                raise ValueError('fixed calibration required')
            rec=(float(r['prepare_ms']),float(r['call_ms']))
            if not all(isfinite(v) and v>0 for v in rec):
                raise ValueError('nonpositive or invalid measurement')
            timings[r['matrix'],int(r['k'])][r['method']][int(r['N'])].append(rec)
        for (name,k),times in timings.items():
            r=meta[name]
            data[k][name]=(times,events[name,k],kind_of(r),scale(int(r['rows'])))
    return data


def tables(folder):
    raw=calibration(folder)
    shared=Routes(raw,POOL)
    return dict(adaptive_v4=shared,width_v4=shared,budget_v4=shared,
                v4_no_new=Routes(raw,tuple(m for m in POOL if m not in NEW)),
                v4_custom=Routes(raw,tuple(m for m in POOL if m!='packed_cusparse')))
