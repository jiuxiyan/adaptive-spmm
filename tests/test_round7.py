import unittest

import numpy as np
from scipy.sparse import csr_matrix

from spmm import dispatch_v5 as d5, dispatch_v6 as d6, dispatch_v7 as d7, probe_v6
from spmm import round7 as p, round7_design as design, round7_solver as solver, round7_verify as verify
from spmm.round7_report import _tail, _tags
from spmm.round7_score import Metadata

probe_v6.warmup()


def grid(seed=3, rows=300, cols=5000, tail=True):
    """Short rows plus, with tail, eight rows of 4096 sorted unique columns."""
    rng = np.random.default_rng(seed)
    lengths = rng.integers(0, 9, rows)
    if tail:
        lengths[::37] = 4096
    parts = [np.sort(rng.choice(cols, int(d), replace=False)) for d in lengths]
    ptr = np.r_[0, np.cumsum(lengths)].astype(np.int32)
    cols_ = np.concatenate(parts).astype(np.int32)
    return csr_matrix((rng.uniform(-1, 1, len(cols_)).astype(np.float32), cols_, ptr), shape=(rows, cols))


class SeventhRound(unittest.TestCase):
    def test_grid_matches_the_task_book(self):
        plan = design.plan()
        totals = plan['totals']
        self.assertEqual((totals['calibration']['matrices'], totals['calibration']['raw'], totals['calibration']['events']),
                         (48, 214272, 5952))
        self.assertEqual((totals['evaluation']['raw'], totals['evaluation']['events']), (478062, 8470))
        self.assertEqual((totals['regression']['raw'], totals['regression']['events']), (416232, 7332))
        self.assertEqual((totals['synthetic']['raw'], totals['large']['raw']), (53136, 8694))
        self.assertEqual((totals['evaluation']['primary'], totals['regression']['primary'],
                          totals['synthetic']['primary'], totals['large']['primary']), (819, 705, 90, 24))
        self.assertEqual((len(design.calibration_units()), len(design.test_units())), (39, 48))
        base, wide = design.phase_spec('cal', 'base'), design.phase_spec('cal', 'wide')
        self.assertEqual((len(base['methods']), len(wide['methods'])), (len(design.BASE), len(design.WIDE)))
        # One calibration phase of four inputs; the totals above sum all six.
        self.assertEqual((base['raw'], wide['raw'], base['events']), (4*4*4*9*18, 4*2*4*9*26, 4*4*18))
        test = design.phase_spec('test', 'base')
        self.assertEqual(len(test['methods']), len(design.candidates(4))+len(design.prev.old.CONTROLS)+len(design.SCHEDULES))
        stress = design.phase_spec('public7', 'stress')
        self.assertEqual((stress['widths'], stress['counts'], stress['raw'], stress['events']),
                         ((128,), (1, 8, 32), 2538, 64))
        public = design.phase_spec('public7', 'base')
        self.assertEqual((public['widths'], public['counts']), ((4, 16, 32), (1, 8, 32)))

    def test_names_inputs_and_settings(self):
        self.assertEqual(sum(len(p.names(x, False)) for x in p.CAL), 48)
        self.assertEqual(sum(len(p.names(x, False)) for x in p.TEST), 55)
        for phase in (*p.CAL, *p.TEST):
            self.assertLessEqual(len(p.names(phase, True)), len(p.names(phase, False)))
            self.assertEqual(set(p.names(phase, True)), set(p.names(phase, False)[:len(p.names(phase, True))]))
        self.assertEqual(p.settings(False, 'base'), ((1, 4, 16, 32), (1, 8, 16, 32), 9, (8, 3, 16)))
        self.assertEqual(p.settings(False, 'stress'), ((128,), (1, 8, 32), 9, (8, 3, 16)))
        # Every formal rectangle runs exactly its registered grid: public7 has
        # its own, the first formal run (RTX4060_R7_20261229T000427Z-446) gave
        # it the cal grid (development record, section 7 item 23).
        for phase in (*p.CAL, *p.TEST):
            for block in (('base', 'wide', 'stress') if phase == 'public7' else ('base', 'wide')):
                spec = design.phase_spec(phase, block)
                self.assertEqual(p.settings(False, block, phase)[:2], (tuple(spec['widths']), tuple(spec['counts'])), (phase, block))
        self.assertEqual(p.settings(False, 'base', 'public7')[:2], ((4, 16, 32), (1, 8, 32)))
        self.assertEqual(p.settings(False, 'wide', 'public7')[:2], ((64,), (1, 8, 32)))
        self.assertEqual(p.settings(False, 'stress', 'public7')[:2], ((128,), (1, 8, 32)))
        self.assertEqual(p.settings(True, 'wide'), ((64, 128), (8,), 3, (2, 1, 4)))
        self.assertEqual(len(p.rectangles(False)), 2*len(p.CAL+p.TEST)+1)
        self.assertEqual(len(p.rectangles(True)), 2*len(p.CAL+p.TEST))
        self.assertEqual([n for n, _ in p.inputs('fit7', True)], list(p.names('fit7', True)))
        self.assertEqual(p.names('public7', False), design.XL)
        self.assertEqual(p.names('public7', True), ())

    def test_pools_of_every_schedule(self):
        self.assertTrue({'tail_cta', 'merge4', 'stream7', 'split_tail7'} < set(design.candidates(4)))
        self.assertTrue({'direct_vec', 'sorted_vec', 'wide7', 'bucket7', 'union4'} < set(design.candidates(128)))
        self.assertFalse({'stream7', 'split_tail7', 'wide7', 'bucket7'} & set(design.candidates(64, 'v7_no_new')))
        self.assertEqual(design.candidates(64, 'adaptive_v6'), design.prev.candidates(64))
        self.assertEqual(d7.SHARED['v7_repeat'], 'adaptive_v7')
        self.assertEqual(d7.SHARED['scale_budget_v7'], 'scale_budget_v7')
        self.assertEqual(d7.SHARED['v7_repeat'], 'adaptive_v7')
        self.assertEqual(d7.PAID, {'v7_repeat': 'adaptive_v7', 'v7_always_probe': 'adaptive_v7'})
        self.assertEqual(d7.READS, dict(D0=0, DB=0, DP=1, DT=1, DPT=2))
        self.assertEqual(set(design.SCHEDULES), set(design.FEATURES) | set(d7.VARIANTS) | set(d7.PAID) | {'adaptive_v6'})

    def test_online_features_equal_the_exported_record(self):
        a = grid()
        row = dict(rows=str(a.shape[0]), cols=str(a.shape[1]), nnz=str(int(a.nnz)), **d7.extra(a))
        for mode in d7.MODES[1:]:
            np.testing.assert_array_equal(d7.vector(a, mode), d7.from_row(row, mode))
        self.assertEqual(d7.vector(a, 'DT').tolist()[0], 1.)          # tail: longest >= 256 and cv >= 1.5
        self.assertGreater(d7.vector(a, 'DT')[2], 0.)                 # share of the nonzeros in rows >= 4096
        self.assertEqual(d7.vector(a, 'DB').tolist(), [2.])           # mean row length above 16
        self.assertEqual(d7.vector(csr_matrix(([1.]*20, ([0]*10+[1]*10, list(range(10))*2)), shape=(10, 10)), 'DB').tolist(), [0.])
        self.assertEqual(d7.mean_bin(100, 1600), 1)
        self.assertEqual(d7.mean_bin(100, 1601), 2)
        self.assertEqual(d7.units(['zzz_a', 'zzz_b']), (('zzz_a',), ('zzz_b',)))
        last = design.calibration_units()[-1]
        self.assertEqual(d7.units(list(last)), (last,))
        self.assertEqual(d7.units([last[0]]), ((last[0],),))

    def test_pointer_pass_repeats_the_r6_statistics(self):
        a = grid(seed=9, rows=500)
        extra = d7.extra(a)
        for new, old in (('v7_ptr_longest', 'ptr_longest'), ('v7_ptr_cv', 'ptr_cv'), ('v7_ptr_mean', 'ptr_mean'),
                         ('v7_ptr_excess', 'ptr_excess'), ('v7_ptr_long', 'ptr_long'), ('v7_ptr_empty', 'ptr_empty')):
            self.assertAlmostEqual(float(extra[new]), float(extra[old]), places=9)
        self.assertAlmostEqual(float(extra['v7_ptr_ultra']), float(d6.ultra(a)), places=9)
        for mode in d7.MODES:
            first, median, p90 = (extra[f'v7_dec_{mode.lower()}{s}'] for s in ('_first_ms', '_ms', '_p90_ms'))
            self.assertTrue(0 < median <= p90 and first > 0)

    def test_metadata_rules_cover_every_cell(self):
        rules = dict(scale=range(3), k=design.WIDTHS['base']+design.WIDTHS['wide'], N=design.COUNTS)
        frozen = dict(selected='tail_cta', ranking=[], calibration_cells=0, smoke=True, rules=[])
        for method, fields in design.FEATURES.items():
            from itertools import product
            for idx in product(*(rules[f] for f in fields)):
                pool = design.candidates(dict(zip(fields, idx)).get('k', 4), method)
                frozen['rules'].append(dict(method=method, key=list(idx), path=pool[0], units=3, fallback=False))
        table = Metadata(frozen)
        for k in rules['k']:
            for n in design.COUNTS:
                for rows in (10, 70000, 300000):
                    for method in design.FEATURES:
                        trace = {}
                        self.assertEqual(table.entry(dict(rows=rows), k, n, method, trace), table.lookup[method, tuple(
                            dict(scale=d6.scale(rows), k=k, N=n)[f] for f in design.FEATURES[method])])
                        self.assertEqual(trace['mode'], 'D0')
        with self.assertRaises(ValueError):
            table.entry(dict(rows=10), 8, 32, 'width_v7')

    def test_solver_plan(self):
        plan = solver.plan()
        self.assertEqual(plan['counts'], dict(formal=3456, diagnostic=1152, ablation=864))
        self.assertEqual((plan['primary_cells'], len(plan['systems'])), (24, 8))
        self.assertEqual(solver.options('optimized', 200704, 'jacobi', 'formal')['residual'], 'device')
        self.assertEqual(solver.options('optimized', 10974, 'jacobi', 'formal')['residual'], 'host')
        self.assertEqual(solver.options('gram_only', 200704, 'ilu', 'ablation')['reuse_gram'], True)
        with self.assertRaises(ValueError):
            solver.options('gram_only', 200704, 'ilu', 'diagnostic')
        self.assertEqual(solver.options('fused_only', 200704, 'ilu', 'ablation')['update'], 'fused')
        self.assertEqual(len(list(solver.trials('sherman3', 16, 'ablation'))), 36)
        self.assertEqual(list(solver.trials('sherman3', 1, 'ablation')), [])

    def test_clock_and_jitter_rules(self):
        states = [dict(moment=m, monotonic_over_wall=r, monotonic_over_host=1.0, monotonic_over_event=0.99)
                  for m, r in zip(verify.MOMENTS, (1.0, 1.03, 0.995, 1.0))]
        self.assertEqual(p.clock_verdict(states), ['middle: monotonic_over_wall=1.0300'])
        groups = {('m', 4, 32, d7.V, 'test', 'base'): [1.0]*5+[1.2]*4,
                  ('m', 4, 32, 'cusparse', 'test', 'base'): [1.0]*9,
                  ('m', 4, 32, 'v7_repeat', 'test', 'base'): [1.2]*9,
                  ('m', 4, 8, d7.V, 'test', 'base'): [1.0]*8+[3.0],
                  ('m', 4, 32, d7.V, 'test', 'wide'): [1.0]*4}
        self.assertEqual(p.jitter_flags(groups, False),
                         {('m', 4, 32, d7.V, 'test', 'base'), ('m', 4, 32, 'v7_repeat', 'test', 'base')})
        self.assertTrue(all(isinstance(x, str) for x in p.clock_verdict(states)))

    def test_strata_of_the_report(self):
        tail = dict(phase='test', rows='300000', ptr_longest='4096', ptr_cv='2.0', probe_overlap='1.5', ultra_nnz='0.5')
        self.assertTrue(_tail(tail))
        self.assertEqual(_tags(dict(m=tail), 'm', 64, 32), ['primary', 'regression', 'k=64', 'N=32', 'source=test',
                                                            'scale=2', 'tail', 'overlap', 'ultra', 'under_million',
                                                            'large_wide_reuse', 'tail_wide'])
        self.assertEqual(_tags(dict(m=dict(tail, rows='1000')), 'm', 64, 32)[-2:], ['under_million', 'tail_wide'])
        self.assertEqual(_tags(dict(m=dict(tail, rows='1000000')), 'm', 4, 32)[-1], 'million_rows')
        self.assertEqual(_tags(dict(m=tail), 'm', 64, 16), ['reuse16'])
        self.assertEqual(_tags(dict(m=tail), 'm', 1, 32), ['single'])

    def test_formal_tables_of_the_report(self):
        # Both crashed on the data of the first formal run (development
        # record, section 7 item 26): the solver table hands compare() the
        # field names it accepts, and public7 reads the four-part keys of
        # _load; the smoke archive has no public7 cell, so it never ran.
        import json, tempfile
        from pathlib import Path
        from unittest.mock import patch
        from spmm import round7_report as report
        accepted=('total_ms','av_ms','prepare_av_ms')
        self.assertTrue(all(field in accepted for _,field in report.METRICS))
        name=design.XL[0]
        fixed='tail_cta'
        values={}
        for method in {report.C,fixed,'scale_v7','scale_budget_v7',report.OLD_V6,report.V,*design.candidates(4)}:
            values[name,4,8,method]=dict(total_ms='1.0')
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/'metadata7.json').write_text(json.dumps(dict(selected=fixed)),encoding='utf8')
            p.write(folder/'selection.csv',[],p.SELECTION)
            with patch.object(report,'_load',return_value=({name:dict(phase='public7')},values)):
                rows=report.public7(folder)
        self.assertEqual([(r['matrix'],r['k'],r['N']) for r in rows],[(name,4,8)])
        self.assertEqual(rows[0]['g7'],fixed)
        self.assertIn(rows[0]['best_fixed'],design.candidates(4))

    def test_solver_ablations_pair_the_formal_host_profile(self):
        # The groups are keyed (file, matrix, width, profile); the lookups
        # used another order and the table stayed empty (development record,
        # section 7 item 28).
        import csv, tempfile
        from pathlib import Path
        from unittest.mock import patch
        from spmm import round7_report as report, round7_solver as solver
        fields=['matrix','rhs','stage','trial','backend','profile','status','total_ms','av_ms','prepare_ms']
        def row(matrix,rhs,stem,profile,trial,total):
            return dict(matrix=matrix,rhs=str(rhs),stage='formal' if stem=='solve_raw' else 'ablation',trial=str(trial),
                        backend=report.V,profile=profile,status='ok',total_ms=str(total),av_ms='1',prepare_ms='1')
        names=solver.SYSTEMS[:2]
        tables={}
        for stem in ('solve_raw','solve_ablation'):
            for profile in (('host',) if stem=='solve_raw' else solver.ABLATIONS):
                for name in names:
                    tables.setdefault(stem,[]).extend(
                        row(name,4,stem,profile,t,10+t if stem=='solve_raw' else 8+t) for t in range(solver.REPEATS))
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for stem,rows in tables.items():
                with (folder/f'{stem}.csv').open('w',newline='',encoding='utf8') as f:
                    w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n'); w.writeheader(); w.writerows(rows)
            with patch.object(solver,'SYSTEMS',names):
                out=report.ablations(folder)
        self.assertEqual({r['comparison'] for r in out},{f'host_vs_{profile}' for profile in solver.ABLATIONS})
        formal=[r for r in out if r['comparison']=='host_vs_device_only' and r['metric']=='full'][0]
        middle=(solver.REPEATS-1)/2
        self.assertEqual(float(formal['speedup']),(10+middle)/(8+middle))   # median 10+t over median 8+t
        self.assertEqual(formal['matched'],2)   # the two systems at width 4; the other widths are listed as missing


if __name__ == '__main__':
    unittest.main()
