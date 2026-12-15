"""R3: fit robust latencies on calibration inputs, then compile cheap CSR routes.

No evaluation or solver data are used. The width-only and budget-only controls
receive the very same kernels, packing, calibration and statistics as V3.
"""
from collections import defaultdict
from math import log
from statistics import median, fmean

import numpy as np
from scipy import sparse
from .cpu_backend import canonical, native
from .datasets import random_rows
from .dispatch_v2 import default, FAMILIES
from .stats import read

PACKED = ('packed_csr', 'packed_csr4', 'tile', 'stripe')
DIRECT = ('csr', 'csr4', 'warp_row')
POOL = DIRECT + PACKED
MODES = ('width_v3', 'budget_v3', 'v3_no_new', 'adaptive_v3')
EXTRA = ('fit_small', 'fit_small_block', 'fit_short', 'fit_wide', 'fit_local',
         'fit_sparse', 'fit_block', 'fit_tail')
KINDS = ('small', 'small_dense', 'short', 'regular', 'dense', 'tail', 'big_short', 'big_regular',
         'big_dense', 'big_tail')
HORIZONS = (1, 8, 16, 32)


def extra_calibration():
    """Structure and scale references independent of public/held-out cases."""
    yield 'fit_small', random_rows(np.full(4096, 5), 4096, 301)
    block = np.random.default_rng(302).normal(size=(4, 4)).astype('f')
    def blocks(m, d, seed):
        return canonical(sparse.kron(random_rows(np.full(m, d), m, seed), block, format='csr'))
    yield 'fit_small_block', blocks(256, 10, 303)
    yield 'fit_short', random_rows(np.full(24000, 6), 24000, 304)
    yield 'fit_wide', random_rows(np.full(4800, 80), 4800, 305)
    yield 'fit_local', canonical(sparse.diags([1.] * 7, [-120,-3,-1,0,1,3,120],
                                              shape=(86016, 86016), format='csr'))
    yield 'fit_sparse', random_rows(np.full(54000, 20), 56000, 306)
    yield 'fit_block', blocks(4608, 18, 307)
    lengths = np.full(40000, 7)
    lengths[::101] = 2304
    lengths[1::12] = 0
    yield 'fit_tail', random_rows(lengths, 40000, 308)


def category(nnz, rows, tail=False):
    if nnz < 65536:
        return 'small_dense' if nnz>=28*rows else 'small'
    prefix = 'big_' if nnz >= 524288 else ''
    return prefix + ('tail' if tail else 'short' if nnz <= 8*rows else
                     'dense' if nnz >= 28*rows else 'regular')


def from_record(r):
    return category(int(r['nnz']), int(r['rows']),
                    float(r['longest']) >= 256 and float(r['cv']) >= 1.5)


def horizon(reuse):
    if reuse is None:
        return 1
    if reuse <= 0:
        raise ValueError('reuse must be positive or None')
    return 32 if reuse >= 32 else 16 if reuse >= 16 else 8 if reuse >= 8 else 1


def _estimate(group, events, n, candidates):
    """Reduce setup noise by pooling *only* plans with identical CSR transfer.

    Fit execution slope from long wall-clock runs and warmed events. Keep a
    common nonnegative barrier term from the single/short run. Anchor at 32
    for reuse=16 if available. No multiplication by unobserved test nnz.
    """
    methods = [m for m in candidates if m in group and m in events]
    if not methods:
        return {}
    horizons = set.intersection(*(set(group[m]) for m in methods))
    if not horizons:
        return {}
    longest, shortest = max(horizons), min(horizons)
    lat = {}
    for m in methods:
        wall = median(y for x,y in group[m][longest])
        device = events[m]
        lat[m] = (wall * device) ** .5
    barrier = max(0., median(shortest*(median(y for x,y in group[m][shortest])-lat[m])
                             for m in methods))
    costs = {}
    for family in (DIRECT, PACKED):
        subset = [m for m in methods if m in family]
        if not subset:
            continue
        prep = median(x for m in subset for trials in group[m].values() for x,y in trials)
        for m in subset:
            costs[m] = prep + barrier + n*lat[m]
    return costs


def _best(scores, base, margin):
    if not scores:
        return base
    winner = min(scores, key=scores.get)
    return winner if base not in scores or scores[winner] < scores[base]+log(1-margin) else base


class Table:
    """Column-only -> horizon -> structure. No per-test profiling or cached answer."""
    def __init__(self, samples, events, families, candidates=POOL):
        self.width = {}
        self.budget = {}
        self.local = {}
        self.candidates = candidates
        for k in sorted({w for _,w in samples}):
            by_n = {}
            for n in HORIZONS:
                local = defaultdict(dict)
                for (name, w), group in sorted(samples.items()):
                    if k != w:
                        continue
                    costs = _estimate(group, events[name,k], n, candidates)
                    if costs:
                        local[name] = {m:log(t) for m,t in costs.items()}
                by_n[n] = local
            # Admit only complete methods across this width, so a missed
            # calibration case cannot silently advantage a slow kernel.
            observed = [s for d in by_n.values() for s in d.values()]
            pool = [m for m in candidates if observed and all(m in s for s in observed)]
            scores = {m:fmean(s[m] for n in (1,8,32) for s in by_n[n].values()) for m in pool}
            self.width[k] = _best(scores, default(k), 0.)
            for n, local in by_n.items():
                prior = {m:fmean(s[m] for s in local.values()) for m in pool}
                budget = self.budget[k,n] = _best(prior, self.width[k], .02)
                table = {}
                for kind in KINDS:
                    subset = [s for name,s in local.items() if families[name] == kind]
                    # A single synthetic prototype need not generalize. Shrink
                    # estimates and require enough saving to justify a scan.
                    scores = {m:.85*fmean(s[m] for s in subset)+.15*prior[m]
                              for m in pool} if subset else {}
                    table[kind] = _best(scores, budget, .10 if kind.startswith('small') else .05)
                self.local[k,n] = table

    def select(self, A, k, reuse, mode='adaptive_v3'):
        h = horizon(reuse)
        if k not in self.width:
            return default(k)
        if mode == 'width_v3':
            return self.width[k]
        if mode == 'budget_v3':
            return self.budget[k,h]
        t = self.local[k,h]
        nnz, m = A.nnz, A.shape[0]
        normal = category(nnz, m)
        alt = category(nnz, m, True)
        if t[normal] != t[alt] and native().heavy_rows(m, A.indptr.ctypes.data):
            return t[alt]
        return t[normal]

    def entry(self, meta, k, reuse, mode):
        if mode == 'width_v3':
            return self.width[k]
        if mode == 'budget_v3':
            return self.budget[k,horizon(reuse)]
        return self.local[k,horizon(reuse)][from_record(meta)]

    def manifest(self):
        return [dict(k=k, reuse=n, width=self.width[k], budget=self.budget[k,n], **v)
                for (k,n),v in sorted(self.local.items())]


def calibrated(folder, phases=('cal','train'), candidates=POOL):
    """Load permitted calibration files only, checking raw timing provenance."""
    samples = defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    events = defaultdict(dict)
    families = {}
    for phase in phases:
        if phase not in ('cal','train'):
            raise ValueError('only calibration data are allowed')
        allowed = FAMILIES if phase == 'cal' else EXTRA
        for r in read(folder / (phase+'_matrices.csv')):
            if r['matrix'] not in allowed:
                raise ValueError('unknown calibration matrix')
            families[r['matrix']] = from_record(r)
        for r in read(folder / (phase+'_events.csv')):
            events[r['matrix'],int(r['k'])][r['method']] = float(r['device_ms'])
        for r in read(folder / (phase+'_raw.csv')):
            if r['matrix'] not in allowed or r['method'] != r['chosen']:
                raise ValueError('calibration must contain fixed kernel timings')
            if r['method'] in candidates:
                g = samples[r['matrix'],int(r['k'])][r['method']]
                g[int(r['N'])].append((float(r['prepare_ms']),float(r['call_ms'])))
    return Table(samples, events, families, candidates)
