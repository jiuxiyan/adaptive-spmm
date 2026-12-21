"""Prospective R6 grid and comparison contract. Does not launch GPU work."""
import argparse
import csv
import re
import json
from itertools import product
from math import isfinite

from . import round5_design as old
from . import round6_inputs as new

# Keep the original N distribution in the target, and measure N=16 separately.
TARGETS = {'fixed_vs_default': 1.5, 'adaptive_vs_global_fixed': 1.3, 'adaptive_vs_default': 2.0}
WIDTHS = old.WIDTHS
PRIMARY_N = old.REUSE
COUNTS = (1, 8, 16, 32)
REPEATS = 9
EVENTS = old.EVENTS
CAL = dict(old.CAL, fit6=len(new.FIT))
REGRESSION = dict(old.TEST)
NEW = {'hold6': len(new.HOLD), 'public6': 2}
TEST = {**REGRESSION, **NEW}
PUBLIC = ('web-Stanford', 'com-youtube')
# Every name denotes a complete path, including upload and conversion.
# direct_vec was a control in R5. Include it in both arms in R6.
NEW_ALL = ('tail_cta', 'merge4')
NEW_WIDE = ('direct_vec', 'sorted_vec')
BASE = old.BASE + NEW_ALL
# A single implementation must be legal at every width. Library paths are not in-house.
FIXED = tuple(m for m in BASE if m != "packed_cusparse")
WIDE = BASE + old.WIDE + NEW_WIDE
SAME_POOL = ('width_v6', 'budget_v6', 'scale_v6', 'scale_budget_v6',
             'adaptive_v6', 'v6_no_overlap', 'v6_no_tail', 'v6_always_probe', 'v6_repeat')
RESTRICTED = ('v6_no_new', 'v6_no_sort')
BASELINES = ('width_v5', 'adaptive_v5', 'v5_fixed', 'simple_v5')
SCHEDULES = SAME_POOL + RESTRICTED + BASELINES
SYSTEMS, RHS, LS = old.SYSTEMS, old.RHS, old.LS
BACKENDS = ('cusparse', 'adaptive_v5', 'v5_fixed', 'width_v6', 'scale_budget_v6', 'adaptive_v6')
SOLVERS = tuple(f'{b}:{ls}' for b, ls in product(BACKENDS, LS))


def candidates(k, schedule='adaptive_v6'):
    """Pool before any common, calibration-only eligibility exclusions."""
    if k not in WIDTHS['base'] + WIDTHS['wide'] or schedule not in SCHEDULES:
        raise ValueError('unknown width or schedule')
    if schedule == 'simple_v5':
        return old.candidates(k, schedule)
    if schedule in BASELINES or schedule == 'v6_no_new':
        return old.candidates(k)
    pool = WIDE if k in WIDTHS['wide'] else BASE
    if schedule == 'v6_no_sort':
        return tuple(m for m in pool if not m.startswith('sorted_'))
    return pool


def phase_spec(phase, block):
    if phase not in (*CAL, *TEST) or block not in WIDTHS:
        raise ValueError('unknown phase or width block')
    widths = WIDTHS[block]
    fixed = candidates(widths[0])
    adaptive = ()
    if phase in TEST:
        fixed += old.CONTROLS + (('union2',) if block == 'wide' else ())
        adaptive = SCHEDULES
    count = {**CAL, **TEST}[phase]
    methods = fixed + adaptive
    cells = count * len(widths)
    return dict(phase=f'{phase}_{block}', matrices=count, widths=widths, counts=COUNTS,
                methods=methods, adaptive=adaptive, raw=cells*len(COUNTS)*REPEATS*len(methods),
                events=cells*len(fixed))


def independent_units(names, paired):
    """Group all variants of a seeded family; reject accidental partial folds."""
    names = tuple(names)
    left = set(names)
    if len(left) != len(names):
        raise ValueError('duplicate matrix')
    units = []
    for group in paired:
        if not group or len(set(group)) != len(group) or not set(group) <= left:
            raise ValueError('missing, split or repeated family')
        units.append(tuple(group))
        left.difference_update(group)
    return tuple(units) + tuple((x,) for x in sorted(left))


def inventory(phase):
    """Metadata only: no CSR construction, download or timing files."""
    if phase == 'public6':
        return PUBLIC
    if phase in ('fit6', 'hold6'):
        return tuple(s.name for s in (new.FIT if phase == 'fit6' else new.HOLD))
    if phase in old.CAL or phase in old.TEST:
        from .round5 import names
        return tuple(names(phase, False))
    raise ValueError('unknown phase')


def calibration_units():
    from .dispatch_v5 import PAIRS
    return independent_units([x for p in CAL for x in inventory(p)], PAIRS + new.FIT_UNITS)


def test_units():
    return independent_units([x for p in TEST for x in inventory(p)], new.HOLD_UNITS)


def identities():
    """Verify the 87 locked names and fingerprints, without reading any timings."""
    from . import round6_public as public
    ids = {}
    for phase, count in {**CAL, **TEST}.items():
        path = (public.MANIFEST if phase == 'public6' else
                new.MANIFEST if phase in ('fit6', 'hold6') else
                new.HIST / (phase + '_base_matrices.csv'))
        with path.open(encoding='utf8', newline='') as fh:
            rows = [r for r in csv.DictReader(fh) if r.get('phase', phase) == phase]
        current = {r['matrix']: r['sha256'] for r in rows}
        if (len(current) != count or len(rows) != count or set(current) != set(inventory(phase))
                or set(ids).intersection(current)):
            raise ValueError('incorrect inventory in ' + phase)
        ids.update(current)
    if len(set(ids.values())) != len(ids) or not all(re.fullmatch('[a-f0-9]{64}', h) for h in ids.values()):
        raise ValueError('repeated or invalid CSR fingerprint')
    return ids


def scope(k, n):
    if k not in WIDTHS['base'] + WIDTHS['wide'] or n not in COUNTS:
        raise ValueError('not a formal cell')
    return 'single' if k == 1 else ('primary' if n in PRIMARY_N else 'reuse16')


def verdict(goal, estimate, lower, matched, expected):
    """Report performance separately from run validity. Compare before rounding."""
    target = TARGETS[goal]
    if not (0 <= matched <= expected and expected > 0):
        raise ValueError('invalid coverage')
    if matched != expected:
        return 'incomplete_coverage'
    if not (isfinite(estimate) and isfinite(lower) and 0 < lower <= estimate):
        raise ValueError('invalid estimate or interval')
    if lower >= target:
        return 'lower_bound_met'
    return 'point_only' if estimate >= target else 'below_target'


def plan():
    specs = [phase_spec(p,b) for p in (*CAL, *TEST) for b in WIDTHS]
    totals = {}
    for name, phases in (('calibration', CAL), ('regression', REGRESSION),
                         ('hold6', ('hold6',)), ('public6', ('public6',)), ('evaluation', TEST)):
        part = [phase_spec(p,b) for p in phases for b in WIDTHS]
        count = sum(r['matrices'] for r in part)//len(WIDTHS)
        entries = dict(matrices=count, raw=sum(r['raw'] for r in part),
                       events=sum(r['events'] for r in part))
        if name != 'calibration':
            for label in ('primary', 'reuse16', 'single'):
                entries[label] = count * sum(scope(k,n)==label for ks in WIDTHS.values()
                                             for k,n in product(ks, COUNTS))
        totals[name] = entries
    per_round = len(SYSTEMS)*len(RHS)*len(SOLVERS)
    return dict(status='planned_only', locked_matrices=len(identities()), targets=TARGETS, rounds=REPEATS, counts=COUNTS,
                primary_counts=PRIMARY_N, event_protocol=EVENTS, phases=specs, totals=totals,
                calibration_units=calibration_units(), test_units=test_units(), systems=SYSTEMS,
                rhs=RHS, solvers=SOLVERS, solver_raw=per_round*REPEATS, solver_diagnostics=per_round*3,
                single_step=45, rank_stress=18)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--full', action='store_true', help='include methods and grouped matrix names')
    args = cli.parse_args()
    obj = plan()
    if not args.full:
        for k in ('phases', 'solvers', 'systems', 'rhs'):
            obj.pop(k)
        for k in ('calibration_units', 'test_units'):
            obj[k] = len(obj[k])
    print(json.dumps(obj, indent=2))
