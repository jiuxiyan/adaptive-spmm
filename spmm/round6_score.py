"""Independent R6 primary endpoint and headroom checks on a complete formal grid.

Use python3 -m spmm.round6_score RUN/full. Reads raw data only. The campaign
must separately verify the frozen tables, CUDA provenance, events and solvers.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import round6_design as d

C, W, V = 'cusparse', 'width_v6', 'adaptive_v6'


def check_timing(r):
    p, c, t = (float(r[m]) for m in ('prepare_ms','call_ms','total_ms'))
    n = int(r['N'])
    if (not all(math.isfinite(v) and v > 0 for v in (p,c,t))
            or not math.isclose(t,p+n*c,rel_tol=1e-9,abs_tol=1e-12)
            or not all(0 <= float(r[m]) <= 2e-5 for m in ('rel','component'))):
        raise ValueError('invalid total, duration or numerical check')
    return t


def block_rows(source, spec, names):
    """Fail closed on missing trials and route changes, including non-primary cells."""
    trials = {}
    paths = {}
    allowed = {(k, m): set(d.candidates(k,m)) if m in d.SCHEDULES else {m}
               for k in spec['widths'] for m in spec['methods']}
    for r in source:
        name,k,n,m,i = r['matrix'],int(r['k']),int(r['N']),r['method'],int(r['trial'])
        key = (name,k,n,m)
        path = r['chosen']
        if (name not in names or n not in spec['counts'] or not 0 <= i < d.REPEATS
                or path not in allowed.get((k,m),()) or paths.setdefault(key,path)!=path):
            raise ValueError(f'unsupported route or trial: {key}, {i}, {path}')
        vals = trials.setdefault(key,[None]*d.REPEATS)
        if vals[i] is not None:
            raise ValueError(f'duplicate trial: {key}, {i}')
        vals[i] = check_timing(r)
    if len(trials)*d.REPEATS != spec['raw'] or any(None in x for x in trials.values()):
        raise ValueError('incomplete trial grid; report coverage separately')
    for name in sorted(names):
        for k in spec['widths']:
            for n in spec['counts']:
                key = name,k,n
                if V in spec['methods'] and paths[key+(V,)] != paths[key+('v6_repeat',)]:
                    raise ValueError('independent repeat took a different route')
                yield key, {m:trials[key+(m,)] for m in spec['methods']}


def formal(folder):
    """Each evaluation block must match the locked input manifest."""
    folder = Path(folder)
    ids = d.identities()
    for phase in d.TEST:
        names = set(d.inventory(phase))
        for block in d.WIDTHS:
            spec = d.phase_spec(phase, block)
            stem = spec['phase']
            with (folder/(stem+'_matrices.csv')).open(encoding='utf8', newline='') as f:
                rows = list(csv.DictReader(f))
            if len(rows)!=len(names) or {r['matrix']:r['sha256'] for r in rows}!={m:ids[m] for m in names}:
                raise ValueError('unexpected evaluation fingerprints: '+stem)
            if json.loads((folder/(stem+'_skipped.json')).read_text(encoding='utf8')) != []:
                raise ValueError('skips in '+stem+'; retain the run for review')
            with (folder/(stem+'_raw.csv')).open(encoding='utf8', newline='') as f:
                yield from block_rows(csv.DictReader(f),spec,names)


def headroom(times, pool, old_pool):
    """Same-sample best and three held-trial folds, no online selection cost."""
    if not set(old_pool) <= set(pool) or not old_pool:
        raise ValueError('the old pool must be included in the new one')
    methods = list(pool) + [C,W,V]
    X = np.asarray([times[m] for m in methods],dtype=float)
    if X.shape != (len(methods),9) or not np.isfinite(X).all() or X.min() <= 0:
        raise ValueError('nine positive timings per method required')
    old_ids = [methods.index(m) for m in old_pool]
    def ratio(fit, score):
        choice = int(np.argmin(fit[:len(pool)]))
        prev = old_ids[int(np.argmin(fit[old_ids]))]
        return score[[-3,-2,-1,prev]] / score[choice]
    costs = np.median(X, axis=1)
    exact = ratio(costs,costs)
    scores = []
    for fold in range(3):
        held = np.arange(9)%3==fold
        scores.append(ratio(np.median(X[:,~held],axis=1),np.median(X[:,held],axis=1)))
    heldout = np.exp(np.log(scores).mean(axis=0))
    return {name+'_'+kind:float(x) for kind,arr in (('best',exact),('crossfit',heldout))
            for name,x in zip(('default','width','live','old_pool'),arr)}


@lru_cache(maxsize=6)
def _weights(n):
    return np.random.default_rng(4060).multinomial(n,[1/n]*n,size=20000)


def paired(base, candidate, labels):
    """The GM is cell-weighted. Resample entire independent units for the interval."""
    a,b = (np.asarray(x,dtype=float) for x in (base,candidate))
    if (a.ndim!=1 or a.shape!=b.shape or not len(a) or len(labels)!=len(a)
            or not np.isfinite([a,b]).all() or min(a.min(),b.min())<=0):
        raise ValueError('invalid matched samples')
    ratio = a/b
    units,idx = np.unique(labels,return_inverse=True)
    counts = np.bincount(idx)
    sums = np.bincount(idx, weights=np.log(ratio))
    weights = _weights(len(units))
    values = np.exp(np.einsum('ij,j->i',weights,sums)/np.einsum('ij,j->i',weights,counts))
    low,high = np.percentile(values,[2.5,97.5])
    return dict(matched=len(a),units=len(units),speedup=float(np.exp(np.log(ratio).mean())),
                lower=float(low),upper=float(high),wins=int((a>b).sum()),
                above_105=int((ratio>1.05).sum()),loss5=int((ratio<1/1.05).sum()),
                ge13=int((ratio>=1.3).sum()),ge15=int((ratio>=1.5).sum()),ge20=int((ratio>=2).sum()),
                sum_ratio=float(a.sum()/b.sum()),saved_ms=float((a-b).sum()))


def score(folder):
    units = {m:i for i,g in enumerate(d.test_units()) for m in g}
    items = defaultdict(list)
    for (name,k,n),times in formal(folder):
        label = d.scope(k,n)
        stats = {m:float(np.median(ts)) for m,ts in times.items()}
        space = headroom(times,d.candidates(k),d.old.candidates(k))
        entry = (units[name],stats,space)
        items[label].append(entry)
        if label=='primary':
            subset = ('public6' if name in d.PUBLIC else
                      'hold6' if name in d.inventory('hold6') else 'regression')
            items[subset].append(entry)
    pairs = [(C,m,'fixed_vs_default') for m in d.BASE if m!='packed_cusparse']
    pairs += [(W,V,'adaptive_vs_width'),(C,V,'adaptive_vs_default')]
    pairs += [(m,V,None) for m in d.SCHEDULES if m not in (W,V)]
    totals = d.plan()['totals']
    result = {}
    for label,rows in items.items():
        expected = (totals['evaluation'][label] if label in totals['evaluation'] else totals[label]['primary'])
        if len(rows)!=expected:
            raise ValueError('scope coverage mismatch: '+label)
        groups,values,spaces = zip(*rows)
        contrasts = []
        for a,b,goal in pairs:
            out = paired([v[a] for v in values],[v[b] for v in values],groups)
            if label=='primary' and goal:
                out.update(goal=goal,verdict=d.verdict(goal,out['speedup'],out['lower'],len(rows),expected))
            contrasts.append(dict(baseline=a,candidate=b,**out))
        result[label] = dict(expected=expected,comparisons=contrasts,
            offline={m:float(np.exp(np.log([s[m] for s in spaces]).mean())) for m in spaces[0]})
    return dict(source='raw', metric='total_ms', trials=d.REPEATS, targets=d.TARGETS, scopes=result)


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    print(json.dumps(score(cli.parse_args().folder),indent=2,allow_nan=False))
