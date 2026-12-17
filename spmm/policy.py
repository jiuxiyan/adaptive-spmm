"""Costed policies. Plans own a private copy only when requested via Operator."""
from .cpu_backend import analyze

# R5 schedules; the tables live in backend.v5_tables (see dispatch_v5). Kept as
# names here because experiment imports this module first.
V5_MODES=('width_v5','budget_v5','adaptive_v5','simple_v5','v5_initial','v5_conservative','v5_knn','v5_trees',
          'v5_no_transfer','v5_no_wide','v5_custom','v5_oldprior')


def initial(f,k):
    if f['density4']>=.60:
        return 'bsr'
    if f['longest']>=256 and f['cv']>=1:
        return 'split'
    if f['sell_ratio']<=1.15:
        return 'sell'
    return 'csr'


def prepare(backend,A,k,method,reuse):
    tables=getattr(backend,'v6_tables',None)
    if tables is not None and method in tables:
        # R6. Same contract: A, k, N and the frozen table, inside the timed job.
        choice=tables[method].select(A,k,reuse,method)
        return choice,backend.prepare(A,k,choice)
    if method in V5_MODES:
        # R5. Selection sees only A, k, N and the frozen table, inside the timed job.
        choice=backend.v5_tables[method].select(A,k,reuse,method)
        return choice,backend.prepare(A,k,choice)
    if method in ('adaptive_v4','width_v4','budget_v4','v4_no_new','v4_custom'):
        table=backend.v4_tables[method]
        choice=table.select(A,k,reuse,method)
        return choice,backend.prepare(A,k,choice)
    if method in ('adaptive_v3','width_v3','budget_v3','v3_no_new'):
        table = backend.v3_legacy if method=='v3_no_new' else backend.v3
        choice = table.select(A,k,reuse,method)
        # Do not silently relabel a fallback as a measured selected kernel.
        return choice,backend.prepare(A,k,choice)
    if method=='width_only':
        choice='csr4' if k>=64 else 'csr'
        return choice,backend.prepare(A,k,choice)
    if method in ('adaptive_v2','v2_no_warp'):
        table = backend.routes_without_warp if method=='v2_no_warp' else backend.routes
        choice = table.select(A,k,reuse)
        try:
            return choice,backend.prepare(A,k,choice)
        except MemoryError:
            return 'csr',backend.prepare(A,k,'csr')
    if method not in ('v0','adaptive','no_cost','no_width'):
        return method,backend.prepare(A,k,method)
    if method=='v0':
        choice=initial(analyze(A),k)
    else:
        choice=choose(backend,A,k,reuse,method)
    try:
        return choice,backend.prepare(A,k,choice)
    except MemoryError:
        return 'csr',backend.prepare(A,k,'csr')


def load_profile(backend,folder):
    """Learn from calibration only. Never read operator test or solver data."""
    import csv,json
    info=json.loads((folder/'cal_run.json').read_text())
    if info['backend']!=backend.name or info['device']!=backend.metadata():
        raise ValueError('Device/software changed. Run calibration for this backend and device.')
    with (folder/'cal_matrices.csv').open() as f:
        sizes={r['matrix']:int(r['nnz']) for r in csv.DictReader(f)}
    profile={}
    with (folder/'cal_median.csv').open() as f:
        for r in csv.DictReader(f):
            if int(r['N'])==8 and r['method']!='v0':
                profile.setdefault((r['matrix'],int(r['k'])),{})[r['method']]=(
                    float(r['prepare_ms']),float(r['call_ms']))
    backend.profile=profile
    backend.cal_sizes=sizes
    backend.cal_widths=sorted({k for g,k in profile})


def choose(backend,A,k,reuse,mode='adaptive'):
    """Predict cost for a remaining horizon, with an 8% switching margin."""
    if reuse is not None and reuse<=0:
        raise ValueError('reuse must be positive or None')
    horizon=1 if reuse is None else reuse
    cpu=backend.name=='cpu'
    price=mode!='no_cost'
    w=k if mode!='no_width' else 16
    if cpu:
        base='scipy' if w==1 or (w%4!=0 and w>1) else 'reg'
        # Small or short-lived inputs are not worth a feature scan.
        if price and (horizon<3 or A.nnz<6000 or w%4!=0 and w!=1):
            if A.nnz<4000 and horizon==1 and w<=16:
                return 'scipy'
            return base
    else:
        base='csr4' if w>=64 else 'csr'
        if price and horizon==1:
            return base
    # Standalone API without prior calibration remains usable, without
    # importing unrelated timings from a different GPU or CPU.
    if not getattr(backend,'profile',None):
        return base
    f=analyze(A)
    eligible=[base]
    if not cpu:
        eligible.extend(['csr','csr4','cusparse','cusparse2'])
    if f['density4']>=.74 and (w==1 or w%4==0):
        kind='cal_clumps'
        eligible.append('bsr')
    elif f['longest']>=256 and f['cv']>=1.5:
        kind='cal_hubs'
        eligible.append('split')
    elif A.nnz<6000:
        kind='cal_tiny'
    else:
        kind='cal_random'
        if f['sell_ratio']<=1.15:
            eligible.append('sell')
    width=min(backend.cal_widths,key=lambda x:abs(x-w))
    times=backend.profile[kind,width]
    scale=A.nnz/backend.cal_sizes[kind]
    def estimate(candidate):
        prep,call=times[candidate]
        # Fixed wrapper overhead plus data-dependent work. Penalize padded layouts.
        inflation=1.
        if candidate=='bsr':
            inflation=1/max(.01,f['density4'])
        elif candidate=='sell':
            inflation=max(1.,f['sell_ratio'])
        one=call*(.10+.90*scale*inflation)
        return one*horizon+(prep*(.15+.85*scale*inflation) if price else 0)
    if base not in times:
        return base
    best=min((j for j in eligible if j in times),key=estimate)
    return best if estimate(best)<.92*estimate(base) else base


class Operator:
    """Explicit lifetime for a fixed CSR matrix. Unknown horizons stay conservative.

    Call update_values or replace to invalidate cached plans. All plans in this
    instance are private to one operator, bound to one device/stream.
    """
    def __init__(self,backend,A,method='adaptive',reuse=None):
        self.backend=backend
        self.method=method
        self.reuse=reuse
        self.version=0
        self.replace(A)

    def replace(self,A):
        from .cpu_backend import canonical
        self._a=canonical(A)
        self._plans={}
        self.version+=1

    def update_values(self,new):
        import numpy as np
        data=np.array(new,dtype='f',order='C',copy=True)
        if data.shape!=self._a.data.shape or not np.isfinite(data).all():
            raise ValueError("values should follow canonical CSR order")
        self._a.data=data
        self.version+=1
        self._plans.clear()

    def plan(self,k):
        if k not in self._plans:
            self._plans[k]=prepare(self.backend,self._a,k,self.method,self.reuse)
        return self._plans[k]

    def __call__(self,B):
        X=self.backend.array(B)
        if X.ndim!=2 or X.shape[0]!=self._a.shape[1] or X.shape[1]<=0:
            raise ValueError('incompatible dense operand')
        return self.plan(X.shape[1])[1](X)
