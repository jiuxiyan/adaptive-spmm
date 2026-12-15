"""Offline calibration, conservative paired comparisons and lazy CSR feature checks.

Only cal_raw.csv enters the table. No matrix identifiers from evaluation, timing
samples from tests, or zeros for unknown kernel costs are used in dispatch.
"""
import csv
from collections import defaultdict
from statistics import median
from .cpu_backend import native, analyze

CSR_LAYOUT = ('csr', 'csr4', 'warp_row')
FAMILIES = ('cal_tiny','cal_random','cal_hubs','cal_clumps')
MARGIN = .08


def default(k):
    return 'csr4' if k >= 64 else 'csr'


def decide(costs, family, k, reuse, allow_warp):
    """Each entry contains per-trial (setup, mean execution) in ms."""
    base = default(k)
    if reuse <= 1 or family == 'cal_tiny' or base not in costs:
        return base
    routes = ['csr','csr4','cusparse','cusparse2']
    if family == 'cal_hubs':
        routes.append('split')
    if family == 'cal_clumps':
        routes.append('bsr')
    if family == 'cal_random':
        routes.append('sell')
    if allow_warp and (family=='cal_hubs' or k<=16):
        routes.append('warp_row')
    # Methods uploading the exact same indptr, indices, values have one
    # shared setup estimator. Never switch between them on upload noise alone.
    common = median(costs[name][t][0] for name in ('csr','csr4')
                    if name in costs for t in costs[name])
    def total(name,t):
        prep,call=costs[name][t]
        return (common if name in CSR_LAYOUT else prep) + reuse*call
    best,threshold=base,MARGIN
    for name in routes:
        if name==base or name not in costs:
            continue
        # Require a matched sample in every round, not just the best trials.
        trials=costs[base].keys()
        if len(trials)<3 or trials!=costs[name].keys():
            continue
        improvements=[1.-total(name,t)/total(base,t) for t in trials]
        center=median(improvements)
        score=center-median(abs(x-center) for x in improvements)
        if score>threshold:
            best,threshold=name,score
    return best


class Routes:
    """A width/horizon lookup shared across matrices of the same device."""
    def __init__(self, samples, allow_warp=True):
        self.table={}
        widths={k for _,k,_ in samples}
        for k in sorted(widths):
            for n in (8,16,32):
                choices=[]
                for family in FAMILIES:
                    # Prefer throughput measured with the intended batch length.
                    horizons=[h for f,w,h in samples if f==family and w==k and h>1]
                    if not horizons:
                        choices.append(default(k))
                        continue
                    h=min(horizons,key=lambda x:(abs(x-n),x))
                    choices.append(decide(samples[family,k,h],family,k,n,allow_warp))
                self.table[k,n]=tuple(choices)

    def select(self,A,k,reuse):
        if reuse is not None and reuse<=0:
            raise ValueError('reuse must be positive or None')
        # Never amortize a paid conversion over more calls than promised.
        if reuse is None or reuse<8 or A.nnz<6000:
            return default(k)
        row=self.table.get((k,32 if reuse>=32 else 16 if reuse>=16 else 8))
        if row is None:
            return default(k)
        _,regular,hubs,clumps=row
        if regular==clumps==hubs and regular!='sell':
            return regular
        if native().heavy_rows(A.shape[0],A.indptr.ctypes.data):
            return hubs
        # Pay for the block-density and slice scan only when relevant.
        if regular!=clumps or regular=='sell':
            f=analyze(A)
            if f['density4']>=.74 and (k==1 or k%4==0):
                return clumps
            if regular=='sell' and f['sell_ratio']>1.15:
                return default(k)
        return regular

    def manifest(self):
        return [dict(k=k,reuse=n,**dict(zip(FAMILIES,paths)))
                for (k,n),paths in sorted(self.table.items())]


def calibrated(folder,allow_warp=True):
    data=defaultdict(lambda:defaultdict(dict))
    with (folder/'cal_raw.csv').open(encoding='utf8',newline='') as f:
        for r in csv.DictReader(f):
            key=(r['matrix'],int(r['k']),int(r['N']))
            if r['method']!=r['chosen'] or r['matrix'] not in FAMILIES:
                continue
            data[key][r['method']][int(r['trial'])]=(float(r['prepare_ms']),float(r['call_ms']))
    return Routes(data,allow_warp)
