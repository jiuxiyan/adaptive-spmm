"""R5b. Conservative, similarity-based and learned schedules around width_v5.

Three selectors share one two-level decision. The first level reads the row
count only, which is free: every scale class keeps its own default path, the
candidate with the lowest mean log cost over the training matrices of that
class. The second level pays for features and prediction only in the cells
(scale class, width, horizon) where the inner leave-one-unit-out replay of the
training fold showed the refined decision to beat that default. There each
selector predicts the log time of every candidate relative to the width_v5
path, the uncertainty of that prediction, and the log time of the default
path. A candidate replaces the default only if its conservative estimate is
still faster by the switch margin after feature extraction and prediction are
paid for.

  v5_conservative  class means of pointer-only features, shrunk to the pool
  v5_knn           distance-weighted nearest neighbours, standardized features
  v5_trees         small multi-output ensemble of extremely randomized trees

Every target is relative to the width_v5 path of the same training fold. A
held-out matrix never contributes to its own baseline, default path, gate,
standardization or parameters. No test or hold-out timing, name or label is
read here. Prediction overhead enters the rule as a fixed constant per family,
kept above the cost measured in development.
"""
from collections import defaultdict
from math import exp, log, log1p, log2
import time

import numpy as np

from . import dispatch_v5 as d5
from .dispatch_v3 import HORIZONS, horizon
from .round5_design import REUSE as ARCHIVED_COUNTS, WIDTHS, candidates

FAMILIES=('v5_conservative','v5_knn','v5_trees')
KAPPAS=(.5,1.,1.5,2.)
TAUS=(0.,.02,.05)
GRID={'v5_conservative':tuple(dict(lam=l) for l in (1.,3.)),
      'v5_knn':tuple(dict(neighbours=k) for k in (3,5,7,9)),
      'v5_trees':tuple(dict(depth=d,leaf=l) for d in (2,3) for l in (4,8))}
TREES=32
SEED=2012
FLOOR=.03
PREDICT_MS={'v5_conservative':.003,'v5_knn':.03,'v5_trees':.04}
COUNTS=HORIZONS  # 1, 8, 16 and 32, including the Jacobi reuse hint
FEATURES=('log_rows','log_cols','log_nnz','log_mean','cv','log_longest','excess','empty','long_nnz',
          'log_span','narrow','pair','overlap')
CHEAP=9             # the first nine features read the row pointers only
SCALES=(65536,d5.LARGE_ROWS)   # free scale classes by the row count: small, mid, large
CLASS_MIN=3                    # training matrices a class needs before it gets its own default path
GATE_RISK=log(1.2)              # the conservative family reads the pointers of a scale half whenever
                               # one of its training matrices is more than 20 % slower on the free default
PREFER=.01                      # the conservative family yields only to a clearly better nested bound


def scale(rows):
    """Scale class from the row count alone; no array is read."""
    return int(rows>=SCALES[0])+int(rows>=SCALES[1])


def from_row(row,cheap=False):
    """Feature vector rebuilt from the exported record."""
    m,n,nnz=int(row['rows']),int(row['cols']),int(row['nnz'])
    v=[log(m),log(n),log(max(nnz,1)),log(max(float(row['ptr_mean']),.0625)),float(row['ptr_cv']),
       log(max(float(row['ptr_longest']),1.)),float(row['ptr_excess']),float(row['ptr_empty']),
       float(row['ptr_long'])]
    if not cheap:
        v+=[log1p(float(row['local_span'])),float(row['narrow_share']),float(row['pair_match']),
            float(row['overlap'])]
    return np.array(v,np.float64)


def vector(A,cheap=False):
    """Decision-time features. Cheap: one pass over the row pointers."""
    m,n=A.shape
    p=d5.pointer(A)
    v=[log(m),log(n),log(max(int(A.nnz),1)),log(max(p[0],.0625)),p[1],log(max(p[2],1.)),p[3],p[5],p[4]]
    if not cheap:
        _,out=d5._signature(A)
        v+=[log1p(out[6]),out[2],out[1],out[7]]
    return np.array(v,np.float64)


def feat_ms(row,cheap=False):
    """Recorded cost of the feature extraction a family needs."""
    return float(row['ptr_ms']) if cheap else float(row['scan_ms'])+float(row['ptr_ms'])


# Use the same logarithms as vector() and from_row().  Reconstructing an
# integer via exp(log(n)) can put a boundary value (e.g. 256) in the wrong bin.
_LOG_LARGE, _LOG_LONG, _LOG_DENSE = map(log, (d5.LARGE_ROWS, 256, 28))


def classes(X,rows,*,archived=False):
    """Two size ranges, each containing tail, long, dense and regular rows."""
    if archived:
        # R5 used exp() thresholds and overlapping class IDs. Reproduce the
        # frozen calibration exactly, including the empty slots 6 and 7.
        long=np.exp(X[:,5])>=256
        dense=np.exp(X[:,3])>=28
    else:
        long=X[:,5]>=_LOG_LONG
        dense=X[:,3]>=_LOG_DENSE
    shape=np.where(long & (X[:,4]>=1.5),0,np.where(long,1,np.where(dense,2,3)))
    return (2 if archived else 4)*(np.asarray(rows)>=d5.LARGE_ROWS).astype(int)+shape


def cell_of(x,*,archived=False):
    """Scalar version for runtime and replay. Match the fitted class layout."""
    if archived:
        long,dense,large=exp(x[5])>=256,exp(x[3])>=28,exp(x[0])>=d5.LARGE_ROWS
    else:
        long,dense,large=x[5]>=_LOG_LONG,x[3]>=_LOG_DENSE,x[0]>=_LOG_LARGE
    shape=0 if long and x[4]>=1.5 else 1 if long else 2 if dense else 3
    return (2 if archived else 4)*int(large)+shape


class Fold:
    """Width_v5 path, class default paths and log-time targets of the training
    matrices, per width.

    The width path repeats dispatch_v5.Table: the candidate with the lowest
    mean log cost, each group normalized by the geometric mean of the pool.
    A default path applies the same rule to the training matrices of one free
    scale class. Instances are shared between families and hyperparameters.
    """
    _cache={}

    def __new__(cls,records,names,*,archived=False):
        # The cache keeps the records alive, so an address is never reused for other data.
        key=(id(records),tuple(names),archived)
        if key not in cls._cache:
            cls._cache[key]=(records,super().__new__(cls))
        return cls._cache[key][1]

    def __init__(self,records,names,*,archived=False):
        if hasattr(self,'names'):
            return
        self.names=list(names)
        self.valid={};self.width={};self.T={};self.Y={};self.LT={};self.coarse={}
        k0=sorted(records)[0]
        if any(n not in records[k0] for n in self.names):
            raise ValueError('missing calibration record')
        self.scale={n:scale(int(records[k0][n]['row']['rows'])) for n in self.names}
        for k,recs in sorted(records.items()):
            if not all(n in recs for n in names):
                raise ValueError('missing calibration record')
            valid=[m for m in candidates(k) if not d5.Table._missing(k,{n:recs[n] for n in names},m)]
            T=np.array([[[d5._total(recs[n]['times'],m,h,archived=archived) for h in HORIZONS] for m in valid] for n in names])
            rel=np.log(T/np.exp(np.log(T).mean(axis=1,keepdims=True)))
            b=int(np.argmin(rel.mean(axis=(0,2))))
            self.valid[k]=valid;self.width[k]=valid[b];self.T[k]=T
            self.Y[k]=np.log(T/T[:,b:b+1,:])
            self.LT[k]=np.log(T[:,b,:])
            for s in range(len(SCALES)+1):
                idx=np.flatnonzero([self.scale[n]==s for n in self.names])
                if len(idx)>=CLASS_MIN:
                    self.coarse[(s,k)]=valid[int(np.argmin(rel[idx].mean(axis=(0,2))))]

    def default(self,s,k):
        """Default path of one scale class; width_v5 without enough training matrices."""
        return self.coarse.get((s,k),self.width.get(k))


class Cells:
    """Class means shrunk towards the pool, per width; pointer features only."""
    def __init__(self,X,rows,Y,LT,LF,lam,*,archived=False):
        self.archived=archived
        cls=classes(X,rows,archived=archived);self.stats={}
        for k in Y:
            y,lt=Y[k],LT[k]
            yg,vg,ltg,lfg=y.mean(0),y.var(0),lt.mean(0),LF.mean()
            self.stats[k]={}
            for c in range(8):
                idx=np.flatnonzero(cls==c);s=len(idx);w=s/(s+lam) if s else 0.
                yc=y[idx].mean(0) if s else 0.;vc=y[idx].var(0) if s else 0.
                self.stats[k][c]=dict(
                    yhat=w*yc+(1-w)*yg,sigma=np.sqrt(w*vc+(1-w)*vg+w*(1-w)*(yc-yg)**2)+FLOOR,
                    lt=w*(lt[idx].mean(0) if s else 0.)+(1-w)*ltg,
                    lf=w*(LF[idx].mean() if s else 0.)+(1-w)*lfg,samples=s)

    def __call__(self,x,k):
        cell=self.stats[k][cell_of(x,archived=self.archived)]
        return cell['yhat'],cell['sigma'],cell['lt'],cell['lf']


class Neighbours:
    """Distance-weighted neighbours in standardized feature space.

    Samples are (matrix, width) pairs of one width block, so a query may use a
    training matrix at another width of the block. Features without spread in
    the training fold never count towards the distance.
    """
    def __init__(self,X,ks,Y,LT,LF,neighbours):
        full=np.column_stack((X,np.log2(ks)))
        self.mu=full.mean(0);sd=full.std(0);sd[sd<1e-12]=np.inf;self.sd=sd
        self.Z=(full-self.mu)/sd
        self.Y=np.array(Y);self.LT=np.array(LT);self.LF=np.array(LF);self.K=int(neighbours)

    def __call__(self,x,k):
        z=(np.append(x,log2(k))-self.mu)/self.sd
        dist=np.sqrt(((self.Z-z)**2).sum(1))
        take=np.argsort(dist,kind='stable')[:self.K]
        eps=.1*float(dist[take].mean()) or 1e-9
        w=1./(dist[take]+eps);w/=w.sum()
        yhat=np.tensordot(w,self.Y[take],axes=(0,0))
        sigma=np.sqrt(np.tensordot(w,(self.Y[take]-yhat)**2,axes=(0,0)))+FLOOR
        return yhat,sigma,np.dot(w,self.LT[take]),float(np.dot(w,self.LF[take]))


def _grow(X,Y,depth,leaf,rng):
    """One extremely randomized regression tree, flattened to JSON-friendly lists."""
    feat,thr,left,right,owner,value=[],[],[],[],[],[]
    squares=(Y*Y).sum(0)

    def build(idx,d):
        pos=len(feat)
        feat.append(-1);thr.append(0.);left.append(-1);right.append(-1);owner.append(-1)
        n=len(idx);first=Y[idx].sum(0)
        best=None
        if d<depth and n>=2*leaf:
            for _ in range(3):
                f=int(rng.integers(X.shape[1]));col=X[idx,f]
                lo,hi=float(col.min()),float(col.max())
                if not hi>lo:
                    continue
                t=float(rng.uniform(lo,hi));mask=col<=t
                nl=int(mask.sum());nr=n-nl
                if nl<leaf or nr<leaf:
                    continue
                sl=Y[idx[mask]].sum(0);sr=first-sl
                score=float((squares-sl*sl/nl).sum()+(squares-sr*sr/nr).sum())
                if best is None or score<best[0]:
                    best=(score,f,t,idx[mask],idx[~mask])
        if best is None:
            owner[pos]=len(value);value.append(first/n)
            return pos
        feat[pos]=best[1];thr[pos]=best[2]
        left[pos]=build(best[3],d+1);right[pos]=build(best[4],d+1)
        return pos

    build(np.arange(len(Y)),0)
    return dict(feat=feat,thr=thr,left=left,right=right,owner=owner,value=np.array(value))


class Forest:
    """Ensemble mean and spread over TREES trees. Every leaf holds one value per
    candidate and horizon, the log time of the width path per horizon and the
    log feature time; the spread over trees is the prediction uncertainty."""
    def __init__(self,X,Y,depth,leaf,shape):
        self.depth=int(depth)
        self.candidates,self.horizons=shape
        self.trees=[_grow(X,Y,self.depth,int(leaf),np.random.default_rng(SEED+t)) for t in range(TREES)]

    def __call__(self,x,k=None):
        query=np.append(x,log2(k)) if k is not None else x
        leaves=[]
        for tree in self.trees:
            node=0
            for _ in range(self.depth):
                f=tree['feat'][node]
                if f<0:
                    break
                node=tree['left'][node] if query[f]<=tree['thr'][node] else tree['right'][node]
            leaves.append(tree['value'][tree['owner'][node]])
        leaves=np.array(leaves)
        mean,spread=leaves.mean(0),leaves.std(0)+FLOOR
        size=self.candidates*self.horizons
        return (mean[:size].reshape(self.candidates,self.horizons),spread[:size].reshape(self.candidates,self.horizons),
                mean[size:size+self.horizons],float(mean[-1]))


class Model:
    """One frozen selector: a fitted predictor of one family, the decision
    parameters kappa (uncertainty weight) and tau (switch margin), and the set
    of (scale class, width, horizon) cells in which features are read at all."""
    def __init__(self,records,names,family,kappa,tau,gate=None,*,archived=False,**predictor):
        self.archived=archived
        if family not in FAMILIES:
            raise ValueError('unknown schedule family')
        if set(predictor)!={k for k in GRID[family][0]}:
            raise ValueError('predictor parameters do not match the family')
        self.family=family;self.cheap=family=='v5_conservative'
        self.kappa=float(kappa);self.tau=float(tau)
        self.predictor={k:v for k,v in predictor.items()}
        self.gate=None if gate is None else frozenset((int(s),int(k),int(h)) for s,k,h in gate)
        fold=Fold(records,names,archived=archived)
        self.fold=fold;self.names=list(fold.names)
        k0=sorted(records)[0]
        rows=[records[k0][n]['row'] for n in self.names]
        X=np.array([from_row(r,self.cheap) for r in rows])
        self.X=X
        LF=np.log([feat_ms(r,self.cheap) for r in rows])
        self.index={k:list(fold.valid[k]) for k in fold.valid}
        self.decision={}
        self.model={}
        if family=='v5_conservative':
            self.model['all']=Cells(X,np.array([int(r['rows']) for r in rows]),fold.Y,fold.LT,LF,
                                    self.predictor['lam'],archived=archived)
            return
        for block,available in WIDTHS.items():
            widths=tuple(k for k in available if k in fold.width)
            if not widths:
                continue
            names_k=candidates(widths[-1]);pos={m:i for i,m in enumerate(names_k)}
            Y,LT,Ls,Xk,ks=[],[],[],[],[]
            for k in widths:
                y=np.full((len(self.names),len(names_k),len(HORIZONS)),np.nan)
                for i,m in enumerate(fold.valid[k]):
                    y[:,pos[m],:]=fold.Y[k][:,i,:]
                Y.append(y);LT.append(fold.LT[k]);Ls.append(LF);Xk.append(X);ks.append(np.full(len(X),k))
                self.index[k]=list(names_k)
            Y,LT,Ls=np.concatenate(Y),np.concatenate(LT),np.concatenate(Ls)
            Xk,ks=np.concatenate(Xk),np.concatenate(ks)
            if family=='v5_knn':
                self.model[block]=Neighbours(Xk,ks,Y,LT,Ls,self.predictor['neighbours'])
            else:
                target=np.concatenate((np.nan_to_num(Y.reshape(len(Y),-1)),LT,Ls[:,None]),axis=1)
                self.model[block]=Forest(np.column_stack((Xk,np.log2(ks))),target,
                                         self.predictor['depth'],self.predictor['leaf'],
                                         (len(names_k),len(HORIZONS)))

    def _predict(self,x,k):
        if self.family=='v5_conservative':
            return self.model['all'](x,k)
        return self.model['wide' if k in WIDTHS['wide'] else 'base'](x,k)

    def rule(self,k,h,prediction,kappa,tau,coarse=None,trace=None):
        """One decision from one prediction (arrays indexed [candidate, horizon]):
        the candidate with the lowest conservative log ratio relative to the
        default path replaces it only if that ratio stays below the requirement
        after feature and prediction overhead."""
        if trace is None:
            trace={}
        default=coarse or self.fold.width[k]
        yhat,sigma,LT,LF=prediction
        index=HORIZONS.index(h)
        score=yhat[:,index]+kappa*sigma[:,index]
        score=np.where(np.isnan(score),np.inf,score)
        ci=self.index[k].index(default)
        m=int(np.argmin(score))
        choice=self.index[k][m]
        # The default path enters with its expected time; only the candidate
        # carries the uncertainty penalty, so an uncertain default never makes
        # switching look cheaper.
        expected=float(yhat[ci,index])
        overhead=exp(LF)+PREDICT_MS[self.family]
        room=1-tau-overhead/exp(LT[index]+expected) if np.isfinite(expected) else -np.inf
        final=choice if choice!=default and room>0 and score[m]-expected<log(room) else default
        trace.update(candidate=choice,final=final,predicted_gain=float(expected-score[m]),
                     log_time_width=float(LT[index]+yhat[ci,index]),overhead_ms=overhead,
                     need=float(log(room) if room>0 else -np.inf),switched=final!=self.fold.width[k],gated=False)
        return final

    def level(self,rows,k,n):
        """Scale class, horizon, default path and whether the cell is gated off."""
        h=horizon(n);s=scale(rows)
        return s,h,self.fold.default(s,k),self.gate is not None and (s,k,h) not in self.gate

    def decide(self,x,k,n,kappa=None,tau=None,trace=None):
        """Refined decision from a feature vector, ignoring the gate."""
        kappa=self.kappa if kappa is None else kappa
        return self.rule(k,horizon(n),self._predict(x,k),kappa,self.tau if tau is None else tau,None,trace)

    @property
    def width(self):
        return self.fold.width

    def needs_scan(self,k,n):
        """False when no input reads features at this width and horizon, that
        is when every training scale class is gated off. The online decision
        and its replay share the answer."""
        if k not in self.fold.width:
            return False
        if self.gate is None:
            return True
        h=horizon(n)
        return any((s,k,h) in self.gate for s in {self.fold.scale[x] for x in self.names})

    def _refine(self,x,s,k,h,coarse,trace):
        if self.family=='v5_conservative':
            # The decision depends on the cell and the free scale class only;
            # cache it as a plain lookup.
            key=(cell_of(x,archived=self.archived),s,k,h)
            hit=self.decision.get(key)
            if hit is None:
                hit=(self.rule(k,h,self._predict(x,k),self.kappa,self.tau,coarse,trace),dict(trace))
                self.decision[key]=hit
            trace.update(hit[1])
            return hit[0]
        return self.rule(k,h,self._predict(x,k),self.kappa,self.tau,coarse,trace)

    def _route(self,rows,features,k,n,trace):
        if trace is None:
            trace={}
        if k not in self.fold.width:
            # Includes q=8 of the independent one-step projection check.
            trace.update(fallback='tile',overhead_ms=0.,final='tile')
            return 'tile'
        s,h,coarse,off=self.level(rows,k,n)
        if off:
            # Gated off: the free default path, no feature is read.
            trace.update(final=coarse,switched=coarse!=self.fold.width[k],gated=True,overhead_ms=0.)
            return coarse
        return self._refine(features(),s,k,h,coarse,trace)

    def select(self,A,k,reuse,mode=None,trace=None):
        """Online decision inside the timed job. Receives A, k, N and frozen numbers."""
        return self._route(A.shape[0],lambda:vector(A,self.cheap),k,horizon(reuse),trace)

    def entry(self,row,k,reuse,mode=None,trace=None):
        """Independent reconstruction from the exported numerical features."""
        return self._route(int(row['rows']),lambda:from_row(row,self.cheap),k,horizon(reuse),trace)

    def cost_ms(self):
        """Development diagnostic: median online prediction time per call."""
        tick=time.perf_counter()
        for _ in range(50):
            for k in sorted(self.fold.width):
                self._predict(self.X[0],k)
        return (time.perf_counter()-tick)*1e3/(50*len(self.fold.width))

    def manifest(self):
        out=dict(family=self.family,kappa=self.kappa,tau=self.tau,predict_ms=PREDICT_MS[self.family],
                 predictor={k:(list(v) if isinstance(v,tuple) else v) for k,v in sorted(self.predictor.items())},
                 names=self.names,features=list(FEATURES[:CHEAP] if self.cheap else FEATURES),
                 width={str(k):self.fold.width[k] for k in sorted(self.fold.width)},
                 scale=list(SCALES),default={f'{s},{k}':p for (s,k),p in sorted(self.fold.coarse.items())},
                 gate=[list(t) for t in sorted(self.gate)] if self.gate is not None else 'all')
        if self.family=='v5_conservative':
            out['cells']={str(k):{str(i):dict(samples=c['samples'],yhat=c['yhat'].tolist(),sigma=c['sigma'].tolist(),
                                      log_time=c['lt'].tolist(),log_feature_ms=float(c['lf'])) for i,c in cell.items()}
                                 for k,cell in self.model['all'].stats.items()}
        elif self.family=='v5_knn':
            out['neighbours']={b:dict(K=m.K,mean=m.mu.tolist(),spread=[None if np.isinf(v) else float(v) for v in m.sd],
                                     samples=int(len(m.Y))) for b,m in self.model.items()}
        else:
            out['trees']={b:[dict(feat=t['feat'],thr=t['thr'],left=t['left'],right=t['right'],owner=t['owner'],
                                  value=t['value'].tolist()) for t in m.trees] for b,m in self.model.items()}
        return out


def _key(predictor):
    return tuple(sorted(predictor.items()))


def _lcb(per_unit):
    """Mean log gain over units minus one standard error of that mean."""
    values=np.array(per_unit,float)
    if len(values)<2:
        return float(values.mean()) if len(values) else 0.
    return float(values.mean()-values.std(ddof=1)/np.sqrt(len(values)))


def _tie(key):
    """Ties go to the larger margin, the larger uncertainty weight and the
    smoother predictor."""
    predictor,kappa,tau=key
    p=dict(predictor)
    smooth=p.get('lam',p.get('neighbours',p.get('leaf',0.)))-10*p.get('depth',0)
    return (-tau,-kappa,-smooth)


def search(records,names,family,*,archived=False):
    """Leave-one-unit-out choice of predictor, decision parameters and gate
    inside one training set. The objective is the realized log gain over the
    fold's width_v5 path, feature and prediction overhead included, as a lower
    confidence bound over units. A cell (scale class, width, horizon) reads
    features only where the refined decisions beat the free class default on
    the held-out units of this replay."""
    k0=sorted(records)[0]
    counts=ARCHIVED_COUNTS if archived else COUNTS
    whole=Fold(records,names,archived=archived)
    groups=list(d5.units(sorted(names)))
    scales={n:whole.scale[n] for n in names}
    detail=defaultdict(dict);free={}
    for group in groups:
        train=[n for n in names if n not in group]
        fold=Fold(records,train,archived=archived)
        for predictor in GRID[family]:
            model=Model(records,train,family,0.,0.,archived=archived,**predictor)
            for n in group:
                row=records[k0][n]['row'];x=from_row(row,model.cheap)
                for k in sorted(records):
                    if n not in records[k]:
                        continue
                    times=records[k][n]['times'];default=fold.default(scales[n],k)
                    prediction=model._predict(x,k)
                    for h in counts:
                        free[(n,k,h)]=log(d5._total(times,fold.width[k],h)/d5._total(times,default,h))
                        for kappa in KAPPAS:
                            for tau in TAUS:
                                trace={}
                                choice=model.rule(k,h,prediction,kappa,tau,default,trace)
                                detail[(_key(predictor),kappa,tau)][(n,k,h)]=log(
                                    d5._total(times,fold.width[k],h)/(d5._total(times,choice,h)+trace['overhead_ms']))
    table={};gates={}
    for key,values in detail.items():
        gate=set()
        for s in range(len(SCALES)+1):
            members=[n for n in names if scales[n]==s]
            if members:
                for k in sorted(records):
                    for h in counts:
                        cells=[(n,k,h) for n in members if (n,k,h) in values]
                        worth=bool(cells) and np.mean([values[c]-free[c] for c in cells])>0
                        # The conservative family also reads the pointers when
                        # a training matrix of the same scale half is clearly
                        # slower on the free default than on width_v5: a shape
                        # rare in this class must not stay on a slow path. Its
                        # features cost one pointer pass, so this is cheap; the
                        # learned families pay for the sampled scan.
                        path=whole.default(s,k)
                        risky=family=='v5_conservative' and path!=whole.width[k] and any(
                            log(d5._total(records[k][n]['times'],path,h)/d5._total(records[k][n]['times'],whole.width[k],h))>GATE_RISK
                            for n in names if n in records[k] and (whole.scale[n]==2)==(s==2))
                        if worth or risky:
                            gate.add((s,k,h))
        unit=[]
        for group in groups:
            unit.append(np.mean([values[(n,k,h)] if (scales[n],k,h) in gate else free[(n,k,h)]
                                 for n in group for k in sorted(records) if n in records[k] for h in counts]))
        table[key]=_lcb(unit);gates[key]=gate
    order=sorted(table,key=lambda key:(-round(table[key],10),_tie(key)))
    best=order[0]
    return dict(best=dict(best[0],kappa=best[1],tau=best[2]),gate=gates[best],
                objective=[dict(key[0],kappa=key[1],tau=key[2],lcb=table[key]) for key in order])


def nested(records,control=False,*,archived=False):
    """Outer leave-one-unit-out. Parameters, gates, class defaults, standardization,
    neighbourhoods and the width_v5 baseline of every decision come from the
    training fold only. Returns one row per held-out (matrix, width, horizon)
    and schedule with the realized ratio over the fold's width_v5 path,
    overhead included, and the parameters chosen inside each outer fold.

    control also replays the rule of the original plan with its own nested
    parameter search, plus budget_v5 and simple_v5.
    """
    k0=sorted(records)[0]
    names=sorted(records[k0])
    counts=ARCHIVED_COUNTS if archived else COUNTS
    rows=[];chosen={}
    for group in d5.units(names):
        train=[n for n in names if n not in group]
        fold=Fold(records,train,archived=archived)
        models={}
        for f in FAMILIES:
            found=search(records,train,f,archived=archived)
            models[f]=Model(records,train,f,**found['best'],gate=found['gate'],archived=archived)
            chosen.setdefault(f,[]).append(dict(unit='+'.join(group),**found['best'],gate=[list(t) for t in sorted(found['gate'])]))
        if control:
            sub={k:{n:r for n,r in recs.items() if n in train} for k,recs in records.items()}
            (lam,margin),_=d5.select_parameters(sub,lambda k:candidates(k),archived=archived)
            initial=d5.Table(sub,lambda k:candidates(k),lam,margin,archived=archived)
        simple=d5.Simple()
        for n in group:
            row=records[k0][n]['row']
            for k in sorted(records):
                if n not in records[k]:
                    continue
                times=records[k][n]['times']
                for h in counts:
                    def add(schedule,choice,overhead):
                        tw=d5._total(times,fold.width[k],h)
                        rows.append(dict(unit='+'.join(group),matrix=n,k=k,N=h,schedule=schedule,choice=choice,
                                         width_ms=tw,ratio=tw/(d5._total(times,choice,h)+overhead)))
                    add('width_v5',fold.width[k],0.)
                    if control:
                        add('budget_v5',initial.budget[k,h],0.)
                        add('simple_v5',simple.entry(row,k,h),float(row['heavy_ms']))
                        add('v5_initial',initial.entry(row,k,h),float(row['scan_ms']))
                    for f in FAMILIES:
                        trace={}
                        add(f,models[f].entry(row,k,h,trace=trace),float(trace['overhead_ms']))
                    add('oracle',min(fold.valid[k],key=lambda m:d5._total(times,m,h)),0.)
    return rows,chosen


SCOPES={'all':lambda r:True,'multi':lambda r:r['k']>1,'single':lambda r:r['k']==1}


def report(rows):
    """Speedup statistics of every schedule, for all, multi-column and
    single-column cells: geometric mean, cumulative time ratio, win rate,
    share of regressions beyond 5 %, reach, worst case, selection accuracy,
    loss against the oracle and the share of cells switched off width_v5."""
    schedules=sorted({r['schedule'] for r in rows})
    oracle={(r['matrix'],r['k'],r['N']):r for r in rows if r['schedule']=='oracle'}
    width={(r['matrix'],r['k']):r['choice'] for r in rows if r['schedule']=='width_v5'}
    out={}
    for schedule in schedules:
        out[schedule]={}
        for label,scope in SCOPES.items():
            sel=[r for r in rows if r['schedule']==schedule and scope(r)]
            if not sel:
                continue
            v=np.array([r['ratio'] for r in sel])
            unit=defaultdict(list)
            for r in sel:
                unit[r['unit']].append(log(r['ratio']))
            worst=min(sel,key=lambda r:r['ratio'])
            entry=dict(cells=len(sel),geomean=float(np.exp(np.log(v).mean())),
                       cumulative=float(sum(r['width_ms'] for r in sel)/sum(r['width_ms']/r['ratio'] for r in sel)),
                       wins=float((v>1).mean()),regressions=float((v<1/1.05).mean()),
                       reach15=int((v>=1.5).sum()),reach2=int((v>=2).sum()),
                       worst=float(v.min()),worst_case=f"{worst['matrix']} k={worst['k']} N={worst['N']}",
                       best=float(v.max()),lcb=_lcb([np.mean(x) for x in unit.values()]))
            if schedule!='oracle' and oracle:
                entry['accuracy']=float(np.mean([r['choice']==oracle[r['matrix'],r['k'],r['N']]['choice'] for r in sel]))
                entry['loss_oracle']=float(np.exp(np.mean([log(oracle[r['matrix'],r['k'],r['N']]['ratio']/r['ratio']) for r in sel])))
            if schedule!='width_v5' and width:
                entry['switched']=float(np.mean([r['choice']!=width[r['matrix'],r['k']] for r in sel]))
            out[schedule][label]=entry
    return out


def choose(records,*,archived=False):
    """Family of the formal adaptive_v5: the best nested leave-one-unit-out lower
    confidence bound over all cells, with the parsimony rule PREFER. The
    conservative family reads the row pointers only and decides by lookup; the
    replay charges it its recorded scan time, which the development runs showed
    to be above its real online cost. It therefore yields only to a family
    whose bound is clearly higher. Ties keep the earlier family of FAMILIES."""
    rows,chosen=nested(records,archived=archived)
    per=defaultdict(lambda:defaultdict(list))
    for r in rows:
        per[r['schedule']][r['unit']].append(log(r['ratio']))
    score={f:_lcb([np.mean(v) for v in per[f].values()]) for f in FAMILIES}
    order=sorted(FAMILIES,key=lambda f:(-round(score[f],10),FAMILIES.index(f)))
    first=FAMILIES[0]
    best=order[0]
    if best!=first and score[best]-score[first]<PREFER:
        best=first
    table=report(rows)
    return best,dict(family=best,lcb=score,prefer=PREFER,nested_parameters=chosen,
                     **{f:{label:table[f][label] for label in ('all','multi')} for f in FAMILIES})


def build(records,*,archived=False):
    """Fit the three families on every calibration unit and name the formal adaptive_v5."""
    family,info=choose(records,archived=archived)
    names=sorted(records[sorted(records)[0]])
    out={}
    for f in FAMILIES:
        found=search(records,names,f,archived=archived)
        out[f]=Model(records,names,f,**found['best'],gate=found['gate'],archived=archived)
        info[f]=dict(info[f],parameters=found['best'],objective=found['objective'],
                     gate=[list(t) for t in sorted(found['gate'])])
    out['adaptive_v5']=out[family]
    return out,info
