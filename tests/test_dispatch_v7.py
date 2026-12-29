"""R7 dispatch: free and paid modes, isolation of the held-out unit, replay."""
import inspect
import json
import unittest
from unittest.mock import patch

import numpy as np

from spmm import dispatch_v6 as d6, dispatch_v7 as d7, probe_v6, round7_design as design
from spmm.round7_score import Metadata


probe_v6.warmup()


POOL = ('compact', 'tail_cta')
MODES = ('D0', 'DB', 'DT')
GROUPS = (('pair_a', 'pair_b'),) + tuple((f'm{i}',) for i in range(9))


def records(poison=False, mixed=False):
    """Ten units; the first five have a long row that only DT can see. The
    pair can reverse a fit if its measurements leak into training."""
    recs = {}
    for i, name in enumerate(x for group in GROUPS for x in group):
        tail = i < 5
        large = mixed and i > 6
        row = dict(rows=250000 if large else 4000, nnz=7777 if i == 0 else 8000,
                   ptr_cv=2. if tail else 0., ptr_longest=1024 if tail else 8,
                   ultra_nnz=0., ptr_excess=float(tail),
                   v7_ptr_cv=2. if tail else 0., v7_ptr_longest=1024 if tail else 8,
                   v7_ptr_ultra=0., v7_ptr_long=float(tail), v7_ptr_excess=float(tail),
                   v7_ptr_empty=0., v7_ptr_mean=2., cols=1000, probe_overlap=1., probe_local_span=10.,
                   probe_first_col_span=100., probe_sampled_longest=8.)
        row.update({f'dec_{m.lower()}_ms': 0.7 if large else 0.02 for m in d6.MODES})
        row.update({f'v7_dec_{m.lower()}_ms': 0.7 if large else 0.02 for m in d7.MODES})
        row.update({f'v7_dec_{m.lower()}_p90_ms': 0.9 if large else 0.025 for m in d7.MODES})
        durations = (1., 0.3 if tail else 3.)
        if i < 2 and poison:
            durations = (10000., 0.0001)
            row.update({f'v7_dec_{m.lower()}_ms': 500. for m in d7.MODES})
        times = {m: {n: [(t/2, t/(2*n))]*design.REPEATS for n in d7.COUNTS} for m, t in zip(POOL, durations)}
        recs[name] = dict(row=row, times=times, counts=d7.COUNTS, trials=design.REPEATS,
                          events=dict.fromkeys(POOL, 1.), missing={})
    return {4: recs}


def features_of(a, mode):
    return d7.vector(a, mode)


class Features(unittest.TestCase):
    def test_online_features_equal_the_exported_record(self):
        from tests.test_round6 import grid
        a = grid()
        row = dict(rows=str(a.shape[0]), cols=str(a.shape[1]), nnz=str(int(a.nnz)))
        for key, value in d7.extra(a).items():
            row[key] = str(value)
        for mode in d7.MODES[1:]:
            np.testing.assert_array_equal(d7.vector(a, mode), d7.from_row(row, mode))
        self.assertEqual(d7.vector(a, 'DB').tolist(), [2.])       # mean length 126.7 > 16
        self.assertEqual(d7.mean_bin(100, 400), 0)
        self.assertEqual(d7.mean_bin(100, 401), 1)
        self.assertEqual(d7.mean_bin(100, 1600), 1)
        self.assertEqual(d7.mean_bin(100, 1601), 2)
        dt = d7.vector(a, 'DT')
        self.assertEqual(dt[0], 1.)                                # tail: longest >= 256 and cv >= 1.5
        self.assertEqual(dt[1], 1.)                                # ultra: longest >= 4096
        self.assertGreater(dt[2], 0.)                              # share of nnz in rows >= 4096
        # One pointer pass reproduces the R6 statistics and the ultra share.
        s = d7.pointer7(a)
        np.testing.assert_array_equal(s[:6], d6.d5.pointer(a))
        self.assertEqual(s[6], d6.ultra(a))
        self.assertEqual(s[7], float(a.nnz))
        self.assertEqual(d7.mean_bin(5, 0), 0)

    def test_record_keeps_every_r6_field_and_adds_the_v7_prefix(self):
        from tests.test_round6 import grid
        a = grid()
        old, new = d6.extra(a), d7.extra(a)
        steady = lambda rec: {k: v for k, v in rec.items() if not k.endswith('_ms') and not k.startswith('v7_')}
        self.assertEqual(steady(new), steady(old))
        self.assertTrue(all(k in new for k in old))
        self.assertEqual(sorted(k for k in new if k.startswith('v7_') and not k.startswith('v7_dec')),
                         ['v7_ptr_cv', 'v7_ptr_empty', 'v7_ptr_excess', 'v7_ptr_long', 'v7_ptr_longest',
                          'v7_ptr_mean', 'v7_ptr_ultra'])
        for mode in d7.MODES:
            first, median, p90 = (new[f'v7_dec_{mode.lower()}{suffix}'] for suffix in ('_first_ms', '_ms', '_p90_ms'))
            self.assertTrue(0 < median <= p90 and first > 0)
        self.assertEqual(d7.cost_ms(new, 'DT'), new['v7_dec_dt_ms'])
        self.assertEqual(d7.cost_ms(new, 'DT', 'p90'), new['v7_dec_dt_p90_ms'])


class Isolation(unittest.TestCase):
    def test_held_unit_can_change_its_score_but_not_its_model(self):
        def evaluate(poison):
            data = records(poison)
            rows, params = d7.nested(data, pool=POOL, modes=MODES, unit_groups=GROUPS)
            self.assertEqual(len(params), len(GROUPS))
            held = [r for r in rows if r['unit'] == 'pair_a+pair_b']
            self.assertEqual(len(held), 2*len(d7.COUNTS))
            return params[0], [(r['default'], r['choice'], r['mode'], r['decision_ms']) for r in held], [
                r['default_ms'] for r in held]
        clean, contaminated = evaluate(False), evaluate(True)
        self.assertEqual(clean[:2], contaminated[:2])
        self.assertNotEqual(clean[2], contaminated[2])
        self.assertNotEqual(d6.Base(records(), POOL).width, d6.Base(records(True), POOL).width)

    def test_inner_predicts_from_training_only(self):
        def decisions(poison):
            data = records(poison, mixed=True)
            observed = []
            predict = d7._picks

            def capture(stats, leaf, nnz, cost, default, **kwargs):
                result = predict(stats, leaf, nnz, cost, default, **kwargs)
                if nnz == 7777:
                    self.assertIn(round(cost, 6), (0.02, 0.025))      # median and P90 bases, training fold only
                    self.assertIsNone(kwargs.get('archive_ms'))
                    observed.append((default, result))
                return result
            with patch.object(d7, '_picks', side_effect=capture):
                d7.search(data, POOL, data[4], modes=MODES, unit_groups=GROUPS)
            self.assertEqual(len(observed), (len(MODES)-1)*len(d7.BASES)*len(d7.COUNTS))   # every reading mode and cost basis
            return observed
        self.assertEqual(decisions(False), decisions(True))

    def test_paid_cells_see_the_long_row_and_the_free_mode_reads_nothing(self):
        data = records()
        found = d7.search(data, POOL, data[4], modes=MODES, unit_groups=GROUPS)
        model = d7.Model(data, POOL, found, modes=MODES, unit_groups=GROUPS)
        self.assertIn(found['best']['basis'], d7.BASES)
        # Five of the ten units prefer tail_cta by a wide margin: the search must pay for DT.
        modes = {cell['mode'] for cell in model.manifest()['cells'].values()}
        self.assertTrue(modes & {'DT'}, modes)
        row = data[4]['m0']['row']
        trace = {}
        self.assertEqual(model.entry(row, 4, 32, d7.V, trace), 'tail_cta')
        self.assertEqual(trace['mode'], 'DT')
        self.assertEqual(trace['signals']['tail'], 1.)
        self.assertGreaterEqual(trace['leaf_units'], d7.MIN_UNITS)
        self.assertGreaterEqual(trace['informed_level'], 0)
        # D0 and DB are free: the same lookup cost and no array read.
        free = d7.search(data, POOL, data[4], modes=('D0', 'DB'), unit_groups=GROUPS)
        self.assertTrue(all(m == 'DB' for m in free['gate'].values()) or
                        all(m == 'D0' for m in free['gate'].values()))
        plain = d7.Model(data, POOL, free, modes=('D0', 'DB'), unit_groups=GROUPS)
        self.assertEqual(plain.costs[0, 'DB'], plain.costs[0, 'D0'])
        with patch.object(d7, 'vector', side_effect=AssertionError('no array may be read')) as read:
            trace = {}
            plain.entry(row, 4, 32, d7.V, trace)
        self.assertIn(trace['mode'], ('D0', 'DB'))

    def test_always_probe_measures_a_discarded_probe_once(self):
        data = records()
        found = d7.search(data, POOL, data[4], modes=('D0', 'DT'), unit_groups=GROUPS)
        forced = d7.Model(data, POOL, found, modes=('D0', 'DT'), unit_groups=GROUPS, always_probe=True)
        plain = d7.Model(data, POOL, found, modes=('D0', 'DT'), unit_groups=GROUPS)
        row = data[4]['m0']['row']
        calls = []
        def reader(mode):
            calls.append(mode)
            return d7.from_row(row, mode)
        a, b = {}, {}
        self.assertEqual(forced._route(int(row['rows']), int(row['nnz']), reader, 4, 0, a, True),
                         plain._route(int(row['rows']), int(row['nnz']), reader, 4, 0, b, True))
        self.assertEqual({k: a[k] for k in ('mode', 'default', 'final', 'switched')},
                         {k: b[k] for k in ('mode', 'default', 'final', 'switched')})
        self.assertEqual(calls.count('DP'), 1)
        self.assertEqual(calls.count('DT'), 2*(a['mode'] == 'DT'))   # both models read DT once

    def test_always_probe_shares_the_adaptive_table(self):
        # The forced probe is the caller's name on the shared adaptive_v7
        # table: same decision, one additional discarded DP read, and the
        # online cost refit reaches it because there is no second copy.
        data = records()
        found = d7.search(data, POOL, data[4], modes=('D0', 'DT'), unit_groups=GROUPS)
        model = d7.Model(data, POOL, found, modes=('D0', 'DT'), unit_groups=GROUPS)
        self.assertFalse(model.always_probe)
        row = data[4]['m0']['row']
        for n in range(4):
            calls = []
            def reader(mode):
                calls.append(mode)
                return d7.from_row(row, mode)
            a, b = {}, {}
            plain = model._route(int(row['rows']), int(row['nnz']), reader, 4, n, a, True, force=False)
            forced = model._route(int(row['rows']), int(row['nnz']), reader, 4, n, b, True, force=True)
            self.assertEqual(plain, forced)
            self.assertEqual({k: a[k] for k in ('mode', 'default', 'final', 'switched')},
                             {k: b[k] for k in ('mode', 'default', 'final', 'switched')})
            self.assertEqual(calls.count('DP'), 1 if a['mode'] not in ('DP', 'DPT') else 2)
        # d7.tables hands the same object to v7_always_probe and v7_repeat.
        source = inspect.getsource(d7.tables)
        self.assertIn("out['v7_always_probe']=out[V]", source)

    def test_unregistered_width_falls_back_to_tile_and_records_it(self):
        data = records()
        found = d7.search(data, POOL, data[4], modes=MODES, unit_groups=GROUPS)
        model = d7.Model(data, POOL, found, modes=MODES, unit_groups=GROUPS)
        trace = {}
        self.assertEqual(model.entry(data[4]['m0']['row'], 8, 16, d7.V, trace), 'tile')
        self.assertEqual((trace['fallback'], trace['final'], trace['decision_ms']), ('tile', 'tile', 0.))

    def test_manifest_is_hashable_and_lists_every_schedule(self):
        data = records()
        names = sorted(data[4])
        out = {}
        for schedule, variant in d7.VARIANTS.items():
            found = d7.search(data, variant.get('pool', design.candidates), names,
                              modes=variant.get('modes', d7.MODES), unit_groups=GROUPS)
            out[schedule] = d7.Model(data, variant.get('pool', design.candidates), found,
                                     modes=variant.get('modes', d7.MODES), unit_groups=GROUPS)
        out['v7_repeat'] = out[d7.V]
        self.assertEqual(out['v7_no_tail'].modes, ('D0', 'DB', 'DP'))
        self.assertEqual(out['v7_no_locality'].modes, ('D0', 'DB', 'DT'))
        self.assertNotIn('packed_cusparse', out['v7_no_library'].base.valid[4])
        self.assertTrue(set(out['v7_no_new'].base.valid[4]) <= set(design.prev.candidates(4)))
        self.assertEqual(d7.SHARED['v7_repeat'], d7.V)
        self.assertEqual(d7.SHARED['scale_budget_v7'], 'scale_budget_v7')
        self.assertEqual(set(d7.SHARED), set(design.SCHEDULES))

    def test_metadata_tables_share_the_frozen_rules(self):
        rules = {'rules': [dict(method='scale_budget_v7', key=[2, 4, 32], path='compact'),
                           dict(method='width_v7', key=[4], path='tile')]}
        table = Metadata(json.loads(json.dumps(rules)))
        self.assertEqual(table.entry({'rows': 300000}, 4, 32, 'scale_budget_v7'), 'compact')
        with self.assertRaises(ValueError):
            table.entry({'rows': 300000}, 8, 32, 'scale_budget_v7')


if __name__ == '__main__':
    unittest.main()
