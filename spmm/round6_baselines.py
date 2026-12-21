"""Calibration-only fixed reference and matched metadata ablations for R6.

A feature is usable only if it is in the grouping key. Without k a rule
must choose one path valid at every width. Use the original calibration
objective: equal-weight mean log time. Normalizing by a per-cell GM as
in dispatch_v6.Base subtracts the same constant from all candidates.
"""
from collections import defaultdict
from itertools import product
from math import exp, fsum, log

from . import round6_design as d
from .dispatch_v6 import MIN_UNITS, SCALES, scale

# Fields in each key: row class, k, N. The last four were also timed online.
FEATURES = {
    'scale_only': ('scale',),
    'reuse_only': ('N',),
    'scale_reuse_only': ('scale', 'N'),
    'width_v6': ('k',),
    'budget_v6': ('k', 'N'),
    'scale_v6': ('scale', 'k'),
    'scale_budget_v6': ('scale', 'k', 'N'),
}
ONLINE = tuple(m for m in FEATURES if m in d.SCHEDULES) + ('adaptive_v6',)
WIDTHS = tuple(k for ks in d.WIDTHS.values() for k in ks if k != 1)


def gm(values):
    logs = [log(x) for x in values]
    return exp(fsum(logs) / len(logs))


def ranking(cells, pool=d.FIXED):
    """Stable ties in declaration order, no best-of-subsets selection."""
    times = {m: gm(cell[m] for cell in cells) for m in pool}
    return dict(sorted(times.items(), key=lambda item: item[1]))


def key(policy, rows, k, n):
    fields = dict(scale=scale(rows), k=k, N=n)
    return tuple(fields[f] for f in FEATURES[policy])


def fit(cells, units):
    """Input: {(matrix, k, N): (rows, median costs)} on the primary calibration grid."""
    if not units or set(cells) != set(product(units, WIDTHS, d.PRIMARY_N)):
        raise ValueError('need exactly the primary calibration grid')
    costs = ranking([t for _, t in cells.values()])
    selected = next(iter(costs))
    rules = []
    for policy, features in FEATURES.items():
        bins = defaultdict(list)
        for (name, k, n), (rows, times) in cells.items():
            bins[key(policy, rows, k, n)].append((units[name], times))
        domain = dict(scale=range(len(SCALES) + 1), k=WIDTHS, N=d.PRIMARY_N)
        for bucket in product(*(domain[f] for f in features)):
            fields = dict(zip(features, bucket))
            pool = d.candidates(fields['k']) if 'k' in fields else d.BASE
            group = bins[bucket]
            count = len({unit for unit, _ in group})
            # As in Base.path, thin scale classes fall back to a rule
            # with the scale field removed, never to an unseen feature.
            fallback = 'scale' in fields and count < MIN_UNITS
            if fallback:
                group = [item for b, part in bins.items() if b[1:] == bucket[1:] for item in part]
            choice = next(iter(ranking([t for _, t in group], pool)))
            rules.append(dict(policy=policy, scale=fields.get('scale', ''), k=fields.get('k', ''),
                              N=fields.get('N', ''), units=count, fallback=fallback, path=choice))
    return dict(selected=selected, calibration_cells=len(cells), calibration_ms=costs, rules=rules)


def lookups(plan):
    return {(r['policy'], tuple(r[f] for f in FEATURES[r['policy']])): r['path']
            for r in plan['rules']}


def freeze(plan):
    """Store only discrete decisions so roundoff across hosts is harmless."""
    return {k: plan[k] for k in ('selected', 'calibration_cells', 'rules')}


def check_design(design, plan):
    """Allow the original archived design, which predated this comparison."""
    targets = design['planned']['targets']
    legacy = dict(fixed_vs_default=1.5, adaptive_vs_width=1.3, adaptive_vs_default=2.)
    if targets == legacy and 'global_fixed_calibration' not in design:
        return 'retrospective'
    if targets != d.TARGETS or design.get('global_fixed_calibration') != freeze(plan):
        raise ValueError('missing or inconsistent global fixed baseline or ablation table')
    return 'recorded_before_evaluation'
