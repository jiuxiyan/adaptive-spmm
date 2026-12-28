"""Independent R6 primary endpoint and headroom checks on a complete formal grid.

Use python3 -m spmm.round6_score RUN/full [--out DIR]. Use only raw trial
times, first calibration and then evaluation. The campaign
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

from . import round6_baselines as refs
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


def block_rows(source, spec, names, *, with_paths=False, design=d):
    """Fail closed on missing trials and route changes, including non-primary cells."""
    trials = {}
    paths = {}
    allowed = {(k, m): set(design.candidates(k,m)) if m in design.SCHEDULES else {m}
               for k in spec['widths'] for m in spec['methods']}
    for r in source:
        name,k,n,m,i = r['matrix'],int(r['k']),int(r['N']),r['method'],int(r['trial'])
        key = (name,k,n,m)
        path = r['chosen']
        if (name not in names or n not in spec['counts'] or not 0 <= i < design.REPEATS
                or path not in allowed.get((k,m),()) or paths.setdefault(key,path)!=path):
            raise ValueError(f'unsupported route or trial: {key}, {i}, {path}')
        vals = trials.setdefault(key,[None]*design.REPEATS)
        if vals[i] is not None:
            raise ValueError(f'duplicate trial: {key}, {i}')
        vals[i] = check_timing(r)
    if len(trials)*design.REPEATS != spec['raw'] or any(None in x for x in trials.values()):
        raise ValueError('incomplete trial grid; report coverage separately')
    for name in sorted(names):
        for k in spec['widths']:
            for n in spec['counts']:
                key = name,k,n
                live, repeat = getattr(design, 'REPEAT_PAIR', (V, 'v6_repeat'))
                if live in spec['methods'] and paths[key+(live,)] != paths[key+(repeat,)]:
                    raise ValueError('independent repeat took a different route')
                times = {m:trials[key+(m,)] for m in spec['methods']}
                if with_paths:
                    yield key, times, {m:paths[key+(m,)] for m in spec['adaptive']}
                else:
                    yield key, times


def _blocks(folder, phases, *, design=d):
    """Each calibration and evaluation block must match the locked input manifest."""
    folder = Path(folder)
    ids = design.identities()
    shapes = {}
    for phase in phases:
        names = set(design.inventory(phase))
        for block in design.WIDTHS:
            spec = design.phase_spec(phase, block)
            stem = spec['phase']
            with (folder/(stem+'_matrices.csv')).open(encoding='utf8', newline='') as f:
                rows = list(csv.DictReader(f))
            if len(rows)!=len(names) or {r['matrix']:r['sha256'] for r in rows}!={m:ids[m] for m in names}:
                raise ValueError('unexpected fingerprints: '+stem)
            for r in rows:
                shape = tuple(int(r[f]) for f in ('rows','cols','nnz'))
                if min(shape) <= 0 or shapes.setdefault(r['matrix'], shape) != shape:
                    raise ValueError('invalid or conflicting matrix metadata: '+stem)
            if json.loads((folder/(stem+'_skipped.json')).read_text(encoding='utf8')) != []:
                raise ValueError('skips in '+stem+'; retain the run for review')
            with (folder/(stem+'_raw.csv')).open(encoding='utf8', newline='') as f:
                for key, times, paths in block_rows(csv.DictReader(f),spec,names,with_paths=True,design=design):
                    yield key, times, paths, shapes[key[0]], phase


def formal(folder):
    """Compatibility iterator for raw evaluation timings."""
    for key, times, *_ in _blocks(folder, d.TEST):
        yield key, times


def calibration_plan(folder):
    units = {m:i for i,g in enumerate(d.calibration_units()) for m in g}
    cells = {}
    for (name,k,n), times, _, shape, _ in _blocks(folder, d.CAL):
        if d.scope(k,n) == 'primary':
            cells[name,k,n] = shape[0], {m:float(np.median(t)) for m,t in times.items()}
    return refs.fit(cells, units)


def headroom(times, pool, old_pool, fixed=None):
    """Same-sample best and three held-trial folds, no online selection cost."""
    if not set(old_pool) <= set(pool) or not old_pool:
        raise ValueError('the old pool must be included in the new one')
    methods = list(pool) + [C,W,V]
    X = np.asarray([times[m] for m in methods],dtype=float)
    if X.shape != (len(methods),9) or not np.isfinite(X).all() or X.min() <= 0:
        raise ValueError('nine positive timings per method required')
    old_ids = [methods.index(m) for m in old_pool]
    numerators = {'default':-3, 'width':-2, 'live':-1}
    if fixed is not None:
        numerators['global_fixed'] = list(pool).index(fixed)
    def ratio(fit, score):
        choice = int(np.argmin(fit[:len(pool)]))
        prev = old_ids[int(np.argmin(fit[old_ids]))]
        return score[[*numerators.values(),prev]] / score[choice]
    costs = np.median(X, axis=1)
    exact = ratio(costs,costs)
    scores = []
    for fold in range(3):
        held = np.arange(9)%3==fold
        scores.append(ratio(np.median(X[:,~held],axis=1),np.median(X[:,held],axis=1)))
    heldout = np.exp(np.log(scores).mean(axis=0))
    return {name+'_'+kind:float(x) for kind,arr in (('best',exact),('crossfit',heldout))
            for name,x in zip((*numerators,'old_pool'),arr)}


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


def _comparisons(rows, fixed, test_best, primary_size):
    """Give each target exactly one comparison, on the primary grid only."""
    goals = {(C,'compact'):'fixed_vs_default', (fixed,V):'adaptive_vs_global_fixed',
             (C,V):'adaptive_vs_default'}
    pairs = list(goals) + [(C,m) for m in d.FIXED]
    pairs += [(test_best,V), (C,W), (W,V), (W,'scale_v6'), (W,'budget_v6'),
              (W,'scale_budget_v6'), ('scale_v6','scale_budget_v6')]
    pairs += [(m,V) for m in d.SCHEDULES if m != V]
    pairs += [(fixed,m) for m in refs.ONLINE]
    labels = [r['unit'] for r in rows]
    for a,b in dict.fromkeys(pairs):
        out = paired([r['stats'][a] for r in rows], [r['stats'][b] for r in rows], labels)
        if primary_size and (a,b) in goals:
            goal = goals[a,b]
            out.update(goal=goal, verdict=d.verdict(goal,out['speedup'],out['lower'],len(rows),primary_size))
        yield dict(baseline=a, candidate=b, **out)


def _ablations(rows, plan, test_best):
    """Report measured schedules and matched fixed-path replays separately."""
    fixed = plan['selected']
    rules = refs.lookups(plan)
    labels = [r['unit'] for r in rows]
    costs = lambda m: [r['stats'][m] for r in rows]
    for r in rows:
        _,k,n = r['key']
        choices = {m: rules[m, refs.key(m, r['shape'][0], k, n)] for m in refs.FEATURES}
        # Verify the four metadata-only controls independently of V6.
        for m in refs.ONLINE:
            if m != V and choices[m] != r['paths'][m]:
                raise ValueError(f'calibration disagrees with online {m} at {r["key"]}')
        choices[V] = r['paths'][V]
        r['replay'] = {m:r['stats'][path] for m,path in choices.items()}
    for mode, policies in [('online',refs.ONLINE), ('replay',(*refs.FEATURES,V))]:
        field = 'stats' if mode == 'online' else 'replay'
        for m in policies:
            times = [r[field][m] for r in rows]
            result = paired(costs(fixed), times, labels)
            def speed(base):
                return refs.gm(x/y for x,y in zip(base,times))
            yield dict(policy=m, mode=mode, baseline=fixed, **result,
                       vs_default=speed(costs(C)), vs_test_best=speed(costs(test_best)),
                       v6_over_policy=refs.gm(t/r[field][V] for r,t in zip(rows,times)))


def _strata(rows, fixed, test_best):
    groups = defaultdict(list)
    for r in rows:
        _,k,n = r['key']
        count = r['shape'][0]
        size = ('small','medium','large')[refs.scale(count)]
        tags = ['primary',size,f'k={k}',f'N={n}',r['phase']]
        tags.append('regression' if r['phase'] in d.REGRESSION else 'new')
        if count >= 1_000_000:
            tags.append('million_rows')
        for tag in tags:
            groups[tag].append(r)
    for tag,subset in groups.items():
        labels = [r['unit'] for r in subset]
        def compare(base):
            return paired([r['stats'][base] for r in subset], [r['stats'][V] for r in subset], labels)
        yield dict(group=tag, matrices=len({r['key'][0] for r in subset}), baseline=fixed, candidate=V,
                   **compare(fixed), vs_test_best=compare(test_best)['speedup'],
                   vs_width=compare(W)['speedup'], vs_default=compare(C)['speedup'],
                   packed_cusparse=sum(r['paths'][V]=='packed_cusparse' for r in subset))


def _write(out, filename, rows):
    rows = list(rows)
    with (out/filename).open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
                                lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def export(out, result, rows):
    out.mkdir(parents=True, exist_ok=True)
    scopes = result['scopes']
    _write(out,'endpoints.csv',(dict(scope=label,**row) for label,part in scopes.items()
                                for row in part['comparisons']))
    _write(out,'headroom.csv',(dict(scope=k,**v['offline']) for k,v in scopes.items()))
    _write(out,'fixed_ranking.csv',result['fixed']['ranking'])
    _write(out,'rules.csv',result['fixed']['rules'])
    _write(out,'ablations.csv',result['ablations'])
    _write(out,'strata.csv',result['strata'])
    fixed = result['fixed']['selected']
    test_best = result['fixed']['test_best']
    def cases():
        for r in rows:
            name,k,n = r['key']
            t = r['stats']
            yield dict(matrix=name,k=k,N=n,rows=r['shape'][0],cols=r['shape'][1],nnz=r['shape'][2],
                       phase=r['phase'],unit=r['unit'],fixed=fixed,chosen=r['paths'][V],
                       fixed_ms=t[fixed],v6_ms=t[V],speedup=t[fixed]/t[V],saved_ms=t[fixed]-t[V],
                       vs_test_best=t[test_best]/t[V],vs_width=t[W]/t[V],vs_default=t[C]/t[V])
    cells = list(cases())
    _write(out,'cases.csv',cells)
    grouped = defaultdict(list)
    for cell in cells:
        grouped[cell['matrix']].append(cell)
    matrices = []
    for name, group in sorted(grouped.items()):
        meta = {k:group[0][k] for k in ('rows','cols','nnz','phase','unit','fixed')}
        ratios = {k:refs.gm(r[k] for r in group) for k in ('speedup','vs_test_best','vs_width','vs_default')}
        matrices.append(dict(matrix=name, **meta, **ratios, matched=len(group),
                             wins=sum(r['speedup']>1 for r in group),
                             ge13=sum(r['speedup']>=1.3 for r in group),
                             saved_ms=math.fsum(r['saved_ms'] for r in group)))
    _write(out,'matrices.csv',matrices)


def score(folder, out=None):
    folder = Path(folder)
    plan = calibration_plan(folder)
    design = json.loads((folder/'design.json').read_text(encoding='utf8'))
    status = refs.check_design(design,plan)
    fixed = plan['selected']
    units = {m:i for i,g in enumerate(d.test_units()) for m in g}
    items = defaultdict(list)
    for key,times,paths,shape,phase in _blocks(folder,d.TEST):
        name,k,n = key
        label = d.scope(k,n)
        stats = {m:float(np.median(ts)) for m,ts in times.items()}
        space = headroom(times,d.candidates(k),d.old.candidates(k),fixed)
        entry = dict(key=key, unit=units[name], phase=phase, shape=shape, stats=stats,
                     paths=paths, space=space)
        items[label].append(entry)
        if label=='primary':
            items['regression' if phase in d.REGRESSION else phase].append(entry)
    totals = d.plan()['totals']
    expected = {k:totals['evaluation'][k] for k in ('primary','single','reuse16')}
    expected.update({k:totals[k]['primary'] for k in ('regression','hold6','public6')})
    if {k:len(v) for k,v in items.items()} != expected:
        raise ValueError('scope coverage mismatch')
    primary = items['primary']
    # Post-hoc test ranking is for sensitivity only. It cannot change the plan.
    test = refs.ranking([r['stats'] for r in primary])
    test_best = next(iter(test))
    ranking = [dict(path=m,calibration_rank=i,calibration_gm_ms=ms,
                    test_rank=list(test).index(m)+1,test_gm_ms=test[m])
               for i,(m,ms) in enumerate(plan['calibration_ms'].items(),1)]
    scopes = {}
    for label in expected:
        rows = items[label]
        comparisons = list(_comparisons(rows,fixed,test_best,expected['primary'] if label=='primary' else 0))
        offline = {m:refs.gm(r['space'][m] for r in rows) for m in rows[0]['space']}
        scopes[label] = dict(expected=expected[label],comparisons=comparisons,offline=offline)
    result = dict(source='raw', metric='total_ms', trials=d.REPEATS, targets=d.TARGETS,
                  fixed=dict(**refs.freeze(plan),status=status,test_best=test_best,ranking=ranking),
                  scopes=scopes, ablations=list(_ablations(primary,plan,test_best)),
                  strata=list(_strata(primary,fixed,test_best)))
    if out is not None:
        out = Path(out).resolve()
        if out == folder.resolve() or folder.resolve() in out.parents:
            raise ValueError('choose an output directory outside the input archive')
        export(out,result,primary)
    return result


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--out',type=Path,help='also write review CSVs outside the run')
    args=cli.parse_args()
    print(json.dumps(score(args.folder,args.out),indent=2,allow_nan=False))
