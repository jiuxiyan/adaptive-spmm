"""Independent, read-only reanalysis of the R3 archive. No fitted routes are exported."""
from collections import defaultdict
import csv
from functools import lru_cache
from hashlib import sha256
import io
from itertools import product
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'benchmarks/rtx4060/RTX4060_R3_20261215T101134Z-421'
OUTPUT = ROOT / 'docs/round3-audit'
DIGESTS = {
    'test_raw': '48efbf3755d909bbe2bcce56dec7b9c17461917d9c348d70ed4cdadcc3e439d7',
    'test_matrices': '80bb2fdd0dc1aff573bd7b4215ec7a23726b153c651ff190af8f5fad355f8798',
    'solve_raw': '875f550bf8b9f83ea84c1327cabd80986b9a49da1be4d25e0866c42ba03a30ad',
    'solve_diagnostics': 'f76fbe8bf03e146707617c4391a359df8bf9e6e3d64635952cb2221f5f63220f',
    'resident': '06b13b396dcf3bf389ee733a73ed3a97632dcfd2a5288c9531232e5f7275815d',
    'test_events': '887b37d3dc8394d55605e3b50071d10de7c3257e53698338b59674316a423c78',
}
K = (1, 4, 16, 32, 64)
N = (1, 8, 32)
NEW = {'interp6', 'fanout8192', 'af23560', 'email-enron'}
SYNTH = {'upwind', 'coupled4', 'zipf', 'stencil19', 'cube8', 'rect_mixed',
         'interp6', 'fanout8192'}
POOL = ('csr', 'csr4', 'warp_row', 'packed_csr', 'packed_csr4', 'tile', 'stripe')
FIXED = POOL + ('split', 'ge_crc', 'cusparse', 'cusparse2', 'packed_cusparse', 'spmv')
ALL = FIXED + ('width_only', 'adaptive_v2', 'width_v3', 'budget_v3', 'v3_no_new', 'adaptive_v3')
V, W, C, P = 'adaptive_v3', 'width_v3', 'cusparse', 'packed_cusparse'


def raw(name):
    data = (SOURCE / (name + '.csv')).read_bytes().replace(b'\r\n', b'\n')
    if sha256(data).hexdigest() != DIGESTS[name]:
        raise ValueError('Archive changed: ' + name)
    yield from csv.DictReader(io.StringIO(data.decode()))


def save(name, records):
    with (OUTPUT / (name + '.csv')).open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator='\n')
        w.writeheader()
        for row in records:
            w.writerow({k: f'{v:.9g}' if isinstance(v, (float, np.floating)) else v
                        for k, v in row.items()})


def gm(x, axis=None):
    return np.exp(np.mean(np.log(x), axis=axis))


@lru_cache(None)
def draws(n):
    return np.random.default_rng(4060).multinomial(n, [1/n]*n, 20000)


def estimate(names, ratios):
    """Resample entire inputs. Unequal group sizes retain one vote per case."""
    if len(names) != len(ratios) or not np.all(np.isfinite(ratios) & (ratios > 0)):
        raise ValueError('Invalid ratios')
    ids, indices, counts = np.unique(names, return_inverse=True, return_counts=True)
    if len(ids) < 2:
        return gm(ratios), '', ''
    totals = np.bincount(indices, weights=np.log(ratios))
    weights = draws(len(ids))
    resampled = (weights*totals).sum(axis=1) / (weights*counts).sum(axis=1)
    return gm(ratios), *np.percentile(np.exp(resampled), [2.5, 97.5])


def load_operators():
    spec = {r['matrix']: r for r in raw('test_matrices')}
    keys = list(product(sorted(spec), K, N))
    index = {key: i for i, key in enumerate(keys)}
    measurements = {m: np.full((len(keys), 9, 3), np.nan) for m in ALL}
    selected = {}
    for r in raw('test_raw'):
        name, k, n = r['matrix'], int(r['k']), int(r['N'])
        i, m, t = index[name, k, n], r['method'], int(r['trial'])
        values = measurements[m][i, t]
        if not 0 <= t < 9 or np.isfinite(values[0]):
            raise ValueError('Repeated trial')
        values[:] = [float(r[field]) for field in ('total_ms', 'prepare_ms', 'call_ms')]
        if abs(values[0] - values[1] - n*values[2]) > 1e-8:
            raise ValueError('Timing mismatch')
        if selected.setdefault((i, m), r['chosen']) != r['chosen']:
            raise ValueError('Inconsistent route within case')
    if len(spec) != 24 or not all(np.all(np.isfinite(x) & (x > 0)) for x in measurements.values()):
        raise ValueError('Incomplete R3 design')
    routes = {m: np.array([selected[i, m] for i in range(len(keys))]) for m in ALL}
    if not np.all(routes[W] == routes['budget_v3']):
        raise ValueError('Budget ablation no longer controls for identical kernels')
    return spec, keys, measurements, routes


def oracle(raw_ms, pool):
    """Same-round minimum, then three disjoint folds per (matrix, k, N)."""
    x = np.stack([raw_ms[m][:, :, 0] for m in pool], axis=1)
    t = np.median(x, axis=2)
    winner = np.argmin(t, axis=1)
    folds = []
    for fold in range(3):
        held = np.arange(9) % 3 == fold
        fit = np.median(x[:, :, ~held], axis=2)
        score = np.median(x[:, :, held], axis=2)
        choice = score[np.arange(len(t)), fit.argmin(axis=1)]
        folds.append(np.median(raw_ms[W][:, held, 0], axis=1)/choice)
    return np.array(pool)[winner], t.min(axis=1), gm(folds, axis=0)


def operators():
    spec, keys, x, routes = load_operators()
    mat = np.array([m for m, _, _ in keys])
    width = np.array([k for _, k, _ in keys])
    reuse = np.array([n for _, _, n in keys])
    nnz = np.array([int(spec[m]['nnz']) for m in mat])
    rows = np.array([int(spec[m]['rows']) for m in mat])
    tail = np.array([float(spec[m]['cv']) >= 1.5 and float(spec[m]['longest']) >= 256 for m in mat])
    multi = width > 1
    switched = routes[V] != routes[W]
    med = {m: np.median(times, axis=1) for m, times in x.items()}
    total = {m: times[:, 0] for m, times in med.items()}
    winner, minimum, held = oracle(x, POOL)
    _, with_split, held_split = oracle(x, POOL + ('split',))
    _, with_lib, held_lib = oracle(x, POOL + ('split', P))
    cases = []
    for i, (m, k, n) in enumerate(keys):
        cases.append(dict(matrix=m, k=k, N=n, rows=rows[i], nnz=nnz[i], tail=int(tail[i]),
                          width=routes[W][i], v3=routes[V][i], best=winner[i],
                          width_vs_v3=total[W][i]/total[V][i], lib_vs_v3=total[C][i]/total[V][i],
                          v3_ms=total[V][i], width_ms=total[W][i], library_ms=total[C][i],
                          tile_ms=total['tile'][i], stripe_ms=total['stripe'][i],
                          split_ms=total['split'][i], packed_csr_ms=total['packed_csr'][i],
                          packed_lib_ms=total[P][i], best_ms=minimum[i],
                          offline=total[W][i]/minimum[i], held_out=held[i],
                          split_held_out=held_split[i], split_lib_held_out=held_lib[i]))
    save('cases', cases)

    masks = dict(multi=multi, single=~multi, public=~np.isin(mat, list(SYNTH)),
                 synthetic=np.isin(mat, list(SYNTH)), previous=~np.isin(mat, list(NEW)),
                 new=np.isin(mat, list(NEW)), tail=tail, other=~tail, changed=switched,
                 unchanged=~switched, rows_lt10k=rows<10000,
                 rows_10k_50k=(rows>=10000) & (rows<50000), rows_ge50k=rows>=50000,
                 nnz_lt100k=nnz<100000, nnz_100k_1m=(nnz>=100000) & (nnz<1000000),
                 nnz_ge1m=nnz>=1000000)
    for n in N:
        masks['N'+str(n)] = reuse==n
        masks['tail_N'+str(n)] = tail & (reuse==n)
    for k in K[1:]:
        masks['k'+str(k)] = width==k
        masks['tail_k'+str(k)] = tail & (width==k)
    for name in sorted(spec):
        masks['matrix_'+name] = mat==name
    pairs = [(C,'tile'), (C,'stripe'), (P,'tile'), (P,'stripe'), (C,P), (C,V), (P,V),
             (W,V), (W,'budget_v3'), ('budget_v3',V), ('width_only',V), ('adaptive_v2',V),
             ('v3_no_new',V), ('packed_csr4','tile'), ('packed_csr','stripe')]
    results, headroom = [], []
    for scope, which in masks.items():
        idx = which if scope=='single' else which & multi
        for a, b in pairs:
            ratios = total[a][idx]/total[b][idx]
            speed, lo, hi = estimate(mat[idx], ratios)
            results.append(dict(scope=scope, baseline=a, candidate=b, groups=len(ratios),
                matrices=len(set(mat[idx])), speedup=speed, low=lo, high=hi,
                wins=int(sum(ratios>1)), over_1_5=int(sum(ratios>=1.5)), over_2=int(sum(ratios>=2)),
                preparation=gm(med[a][idx,1]/med[b][idx,1]), call=gm(med[a][idx,2]/med[b][idx,2]),
                paired=gm(np.median(x[a][idx,:,0]/x[b][idx,:,0],axis=1)),
                sum_ratio=total[a][idx].sum()/total[b][idx].sum()))
        w, v, c = total[W][idx], total[V][idx], total[C][idx]
        v3_times = x[V][idx,:,0]
        spread = np.ptp(np.percentile(v3_times,[25,75],axis=1),axis=0)/v
        headroom.append(dict(scope=scope, matrices=len(set(mat[idx])), groups=len(w),
            switches=int(sum(switched[idx])), speedup=gm(w/v), offline=gm(w/minimum[idx]),
            held_out=gm(held[idx]), split_offline=gm(w/with_split[idx]), split_held_out=gm(held_split[idx]),
            split_lib_offline=gm(w/with_lib[idx]), split_lib_held_out=gm(held_lib[idx]),
            library_over_offline=gm(c/minimum[idx]), v3_over_offline=gm(v/minimum[idx]),
            v3_iqr_pct=100*np.median(spread), v3_setup_pct=100*np.median(x[V][idx,:,1]/v3_times)))
    save('operators', results)
    save('headroom', headroom)


def device():
    methods = (C,'cusparse2','tile','stripe','csr','csr4','warp_row')
    keyed = defaultdict(dict)
    for row in raw('resident'):
        key = row['matrix'], int(row['k']), row['method']
        t = int(row['trial'])
        if t in keyed[key] or not 0<=t<7:
            raise ValueError('Graph trial mismatch')
        keyed[key][t] = float(row['window_ms'])/(int(row['calls_per_graph'])*int(row['replays']))
    events = {}
    for row in raw('test_events'):
        key = row['matrix'], int(row['k']), row['method']
        intervals = json.loads(row['windows_ms'])
        if len(intervals)!=5 or key in events:
            raise ValueError('Event window mismatch')
        events[key] = np.median(intervals)
    names = sorted({r['matrix'] for r in raw('test_matrices')})
    if (set(keyed)!=set(product(names,K,methods)) or any(len(g)!=7 for g in keyed.values())
            or set(events)!=set(product(names,K,FIXED))):
        raise ValueError('Incomplete device timings')
    out = []
    for protocol, times in [('event',events),('graph',{k: np.median(list(v.values())) for k,v in keyed.items()})]:
        for label, widths in [('multi',K[1:]),('single',K[:1])]+[(f'k{k}',(k,)) for k in K[1:]]:
            for m in methods[2:]:
                ratio = np.array([times[a,k,C]/times[a,k,m] for a,k in product(names,widths)])
                value, lo, hi = estimate(np.repeat(names,len(widths)),ratio)
                out.append(dict(protocol=protocol,scope=label,method=m,groups=len(ratio),
                                speedup=value,low=lo,high=hi))
    save('device',out)


def application():
    methods = [m+':'+ls for m in (C,V,W,'adaptive_v2') for ls in ('svd','qr','hybrid')]
    names = ('coupled4','screened_upwind','sherman3','shifted_bcsstk17')
    cases = list(product(names,(1,4,16,32)))
    def load(file, rounds):
        result = {}
        for row in raw(file):
            key = row['matrix'],int(row['rhs']),row['method'],int(row['trial'])
            if (key in result or row['ok']!='True' or float(row['residual'])>1e-5
                    or int(row['steps'])!=int(row['calls'])):
                raise ValueError('Invalid solve')
            result[key] = row
        if set(result)!=set(product(names,(1,4,16,32),methods,range(rounds))):
            raise ValueError('Incomplete solver measurements')
        return result

    main, diag = load('solve_raw',9), load('solve_diagnostics',3)
    sample = {}
    for m in methods:
        def values(source, col, trials):
            return np.array([[float(source[case+(m,t)][col]) for t in range(trials)] for case in cases])
        sample[m] = {x:values(main,x,9) for x in ('total_ms','prepare_ms','av_ms','steps','rank_min',
                                                 'residual','solution_rel','ls_fallbacks')}
        sample[m]['plan_av_ms'] = sample[m]['prepare_ms']+sample[m]['av_ms']
        sample[m]['ls_ms'] = values(diag,'ls_ms',3)
        sample[m]['ls_pct'] = 100*sample[m]['ls_ms']/values(diag,'total_ms',3)
    pairs = [(C+':'+ls,V+':'+ls) for ls in ('svd','qr','hybrid')]
    pairs += [(C+':svd',V+':hybrid'),(C+':svd',C+':hybrid'),(V+':svd',V+':hybrid'),(W+':hybrid',V+':hybrid')]
    details, summary = [], []
    for a,b in pairs:
        base,cand=sample[a],sample[b]
        if not np.array_equal(base['steps'],cand['steps']) or not np.array_equal(base['rank_min'],cand['rank_min']):
            raise ValueError('Reconsider replacement model if step counts or ranks change')
        def med(x):
            return np.median(x,axis=1)
        metrics = {m:med(base[m])/med(cand[m]) for m in ('total_ms','av_ms','plan_av_ms','ls_ms')}
        t = base['total_ms']
        other = t-base['plan_av_ms']
        metrics.update(no_plan_av=med(t)/med(other), replace_plan_av=med(t)/med(other+cand['plan_av_ms']))
        for i,(m,rhs) in enumerate(cases):
            details.append(dict(matrix=m,rhs=rhs,baseline=a,candidate=b,steps=int(base['steps'][i,0]),
                                **{k:v[i] for k,v in metrics.items()}, base_ms=med(t)[i],
                                candidate_ms=med(cand['total_ms'])[i],diag_ls_pct=med(cand['ls_pct'])[i],
                                residual=max(cand['residual'][i]),solution_rel=max(cand['solution_rel'][i])))
        for scope in ('multi','single'):
            pick=np.array([(s>1)==(scope=='multi') for _,s in cases])
            _,lo,hi=estimate(np.array([m for m,_ in cases])[pick],metrics['total_ms'][pick])
            summary.append(dict(scope=scope,baseline=a,candidate=b,groups=sum(pick),
                                **{k:gm(v[pick]) for k,v in metrics.items()},low=lo,high=hi,
                                max_residual=np.max(cand['residual'][pick]),
                                max_solution_error=np.max(cand['solution_rel'][pick]),
                                retries=int(cand['ls_fallbacks'][pick].sum())))
    save('application',details)
    save('solvers',summary)


if __name__=='__main__':
    OUTPUT.mkdir(parents=True,exist_ok=True)
    operators()
    device()
    application()
