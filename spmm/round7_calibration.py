"""R7 calibration-only control: corrected nested V6 gates on the new grid.

This diagnostic shares the R7 inventory and candidate sets. It does not fit
the historical 40-matrix V6 control or implement the new V7 decision policy.
"""
import argparse
import json
from math import isfinite
from pathlib import Path

from . import dispatch_v6 as d6, round7_design as design


def records(folder):
    """Read only the fixed-path R7 calibration rectangles, rejecting holes."""
    folder = Path(folder)
    for phase in design.CAL:
        for block in design.WIDTHS:
            spec = design.phase_spec(phase, block)
            tag = spec['phase']
            run = json.loads((folder / (tag + '_run.json')).read_text(encoding='utf8'))
            if (run['phase'] != tag or run['rounds'] != spec['rounds']
                    or any(tuple(run[k]) != spec[k] for k in ('widths', 'counts', 'methods'))):
                raise ValueError('incorrect R7 calibration grid: ' + tag)
    rec = d6.records(folder, protocol=design)
    for k, cases in rec.items():
        pool = set(design.candidates(k))
        for name, case in cases.items():
            if (case['missing'] or set(case['times']) != pool or set(case['events']) != pool
                    or any(not isfinite(t) or t <= 0. for t in case['events'].values())
                    or any(len(trials.get(n, ())) != design.REPEATS
                           for trials in case['times'].values() for n in design.COUNTS)):
                raise ValueError(f'incomplete R7 calibration for {name}, k={k}')
            costs = [d6.cost_ms(case['row'], mode) for mode in d6.MODES]
            if any(not isfinite(t) or t <= 0. for t in costs):
                raise ValueError(f'invalid decision cost for {name}, k={k}')
    return rec


def fit(rec, *, pool=design.candidates, replay=True):
    """Fit an offline control on the complete calibration set and its groups."""
    groups = design.calibration_units()
    if set(rec) != set(design.WIDTHS['base'] + design.WIDTHS['wide']):
        raise ValueError('incomplete R7 calibration widths')
    names = sorted(name for group in groups for name in group)
    if any(sorted(v) != names for v in rec.values()):
        raise ValueError('R7 training must contain exactly the grouped calibration inputs')
    options = dict(unit_groups=groups, class_costs=True)
    info = {}
    if replay:
        info['nested'], info['nested_parameters'] = d6.nested(rec, pool=pool, **options)
    info['search'] = d6.search(rec, pool, names, **options)
    return d6.Model(rec, pool, info['search'], unit_groups=groups), info


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path, help='R7 folder containing all calibration rectangles')
    model, info = fit(records(cli.parse_args().folder))
    print(json.dumps(dict(control='corrected_v6_on_r7', parameters=info['search']['best'],
                          nested=d6.summary(info['nested']), paid_cells=len(model.cells)),
                     indent=2, allow_nan=False))
