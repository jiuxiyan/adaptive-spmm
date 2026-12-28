"""Guard against leakage across correlated matrices and across replay stages."""
import math
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from spmm import dispatch_v6 as d6, round7_calibration as r7


POOL = ('compact', 'tail_cta')
MODES = ('D0', 'DT')
GROUPS = (('pair_a', 'pair_b'),) + tuple((f'm{i}',) for i in range(9))


def records(poison=False, mixed=False):
    """The first unit can reverse a fit if its measurements leak into training."""
    recs = {}
    for i, name in enumerate(x for group in GROUPS for x in group):
        tail = i < 5
        large = mixed and i > 6
        row = dict(rows=250000 if large else 4000, nnz=7777 if i == 0 else 8000,
                   ptr_cv=2. if tail else 0., ptr_longest=1024 if tail else 8,
                   ultra_nnz=0., ptr_excess=float(tail))
        row.update({f'dec_{m.lower()}_ms': 0.7 if large else 0.02 for m in d6.MODES})
        durations = (1., 0.3 if tail else 3.)
        if i < 2 and poison:
            durations = (10000., 0.0001)
            row.update({f'dec_{m.lower()}_ms': 500. for m in d6.MODES})
        times = {m: {n: [(t/2, t/(2*n))] for n in d6.COUNTS} for m, t in zip(POOL, durations)}
        recs[name] = dict(row=row, times=times, counts=d6.COUNTS, trials=1,
                          events=dict.fromkeys(POOL, 1.), missing={})
    return {4: recs}


class Calibration(unittest.TestCase):
    def test_held_unit_can_change_its_score_but_not_its_model(self):
        def evaluate(poison):
            data = records(poison)
            rows, params = d6.nested(data, pool=POOL, modes=MODES, unit_groups=GROUPS,
                                     class_costs=True)
            self.assertEqual(len(params), len(GROUPS))
            held = [r for r in rows if r['unit'] == 'pair_a+pair_b']
            self.assertEqual(len(held), 2*len(d6.COUNTS))
            return params[0], [(r['default'], r['choice'], r['mode'], r['decision_ms'])
                               for r in held], [r['width_ms'] for r in held]

        clean, contaminated = evaluate(False), evaluate(True)
        self.assertEqual(clean[:2], contaminated[:2])
        self.assertNotEqual(clean[2], contaminated[2])
        # The modified input actually flips the all-data width winner.
        self.assertNotEqual(d6.Base(records(), POOL).width, d6.Base(records(True), POOL).width)

    def test_inner_predicts_from_training_only_and_uses_deployment_scan_cost(self):
        def decisions(poison):
            data = records(poison, mixed=True)
            observed = []
            predict = d6._picks

            def capture(stats, leaf, nnz, cost, default, **kwargs):
                result = predict(stats, leaf, nnz, cost, default, **kwargs)
                if nnz == 7777:
                    # Neither the pair's own decision time nor the large-matrix
                    # time belongs in its small-matrix training estimator.
                    self.assertAlmostEqual(cost, 0.02)
                    self.assertIsNone(kwargs.get('archive_ms'))
                    observed.append((default, result))
                return result

            with patch.object(d6, '_picks', side_effect=capture):
                d6.search(data, POOL, data[4], modes=MODES, unit_groups=GROUPS, class_costs=True)
            self.assertEqual(len(observed), len(d6.COUNTS))
            return observed

        self.assertEqual(decisions(False), decisions(True))

    def test_inner_switch_matches_deployed_rule_for_each_lambda(self):
        # The two leaves predict different costs for the same held-out nnz.
        stats = {lam: (np.array([[0., math.log(0.6)]]), np.full((1, 2), 0.04),
                       np.array([math.log(t/100.)])) for lam, t in zip(d6.LAMBDAS, (1., 0.1))}
        picks = d6._picks(stats, 0, 100, 0.2, 0)
        self.assertEqual(set(picks.values()), {0, 1})
        for (lam, kappa, tau), idx in picks.items():
            cell = d6.Cell('DT', [], *stats[lam], 0.2, kappa, tau, POOL[0], POOL)
            self.assertEqual(POOL[idx], cell.decide(np.zeros(1), 100)[0])

    def test_explicit_groups_must_be_nonempty_disjoint_and_complete(self):
        bad = (GROUPS[1:], GROUPS + (GROUPS[0],), GROUPS + ((),), GROUPS + (('test',),))
        for groups in bad:
            with self.subTest(groups=groups), self.assertRaisesRegex(ValueError, 'partition'):
                d6.nested(records(), pool=POOL, modes=MODES, unit_groups=groups)

    def test_r7_calibration_rejects_evaluation_names_and_incomplete_grid(self):
        with self.assertRaisesRegex(ValueError, 'widths'):
            r7.fit(records())
        widths = r7.design.WIDTHS['base'] + r7.design.WIDTHS['wide']
        names = [x for group in r7.design.calibration_units() for x in group]
        names[0] = r7.design.inventory('hold7')[0]
        with self.assertRaisesRegex(ValueError, 'training'):
            r7.fit({k: dict.fromkeys(names) for k in widths})

    def test_r7_records_reject_missing_trials_and_invalid_scan_cost(self):
        grid = r7.design.phase_spec('cal', 'base')
        data = records()[4]['pair_a']
        data.update(times={m: {n: [(1., 1.)]*r7.design.REPEATS for n in d6.COUNTS}
                           for m in grid['methods']}, events=dict.fromkeys(grid['methods'], 1.))
        with tempfile.TemporaryDirectory() as temp, patch.object(
                d6, 'records', return_value={4: {'pair_a': data}}):
            for phase in r7.design.CAL:
                for block in r7.design.WIDTHS:
                    spec = r7.design.phase_spec(phase, block)
                    (Path(temp)/(spec['phase']+'_run.json')).write_text(json.dumps(spec))
            self.assertIn(4, r7.records(temp))
            data['row']['dec_d0_ms'] = float('nan')
            with self.assertRaisesRegex(ValueError, 'decision cost'):
                r7.records(temp)
            data['row']['dec_d0_ms'] = 0.1
            data['times']['tail_cta'][16].pop()
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                r7.records(temp)

    def test_historical_rebuild_allows_roundoff_only(self):
        from spmm.round6_verify import _same_rebuild
        expected = dict(choice='compact', costs=[0.034, 1.0], units=2)
        self.assertTrue(_same_rebuild(expected, dict(expected, costs=[0.034+2e-17, 1.0])))
        for changes in (dict(choice='tile'), dict(costs=[0.034, 1.00001]),
                        dict(costs=[0.034]), dict(units=3), dict(extra=True)):
            self.assertFalse(_same_rebuild(expected, dict(expected, **changes)))

    def test_grouped_rows_do_not_inflate_minimum_leaf_population(self):
        data = records()
        names = tuple(data[4])
        base = d6.Base(data, POOL, unit_groups=(names[:5], names[5:]))
        self.assertEqual(base.default, {})
        self.assertEqual(len(set(base.unit.values())), 2)


if __name__ == '__main__':
    unittest.main()
