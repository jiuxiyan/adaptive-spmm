import unittest

import numpy as np
from scipy.sparse import csr_matrix

from spmm import dispatch_v5 as d5
from spmm import dispatch_v6 as d6
from spmm import probe_v6
from spmm import round6 as p
from spmm import round6_design as design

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


class SixthRound(unittest.TestCase):
    def test_grid_matches_the_task_book(self):
        plan = design.plan()
        totals = plan['totals']
        self.assertEqual((totals['calibration']['raw'], totals['calibration']['events']), (155520, 4320))
        self.assertEqual((totals['evaluation']['raw'], totals['evaluation']['events']), (389160, 6580))
        self.assertEqual((totals['evaluation']['primary'], totals['evaluation']['reuse16'], totals['evaluation']['single']),
                         (705, 235, 188))
        self.assertEqual((plan['solver_raw'], plan['solver_diagnostics'], plan['single_step'], plan['rank_stress']),
                         (3888, 1296, 45, 18))
        self.assertEqual((len(plan['calibration_units']), len(plan['test_units']), plan['locked_matrices']), (33, 42, 87))
        base, wide = design.phase_spec('cal', 'base'), design.phase_spec('cal', 'wide')
        self.assertEqual((len(base['methods']), len(wide['methods'])), (len(design.BASE), len(design.WIDE)))
        # One calibration phase of four inputs; the totals above sum all five.
        self.assertEqual((base['raw'], wide['raw'], base['events']), (4*4*4*9*16, 4*2*4*9*22, 4*4*16))
        test = design.phase_spec('test', 'base')
        self.assertEqual((len(test['methods']), len(test['adaptive'])), (36, 15))
        self.assertEqual(len(design.phase_spec('public6', 'wide')['methods']), 43)
        self.assertEqual(design.SCHEDULES, p.SMOKE and design.SAME_POOL + design.RESTRICTED + design.BASELINES)

    def test_names_inputs_and_settings(self):
        self.assertEqual(sum(len(p.names(x, False)) for x in p.CAL), 40)
        self.assertEqual(sum(len(p.names(x, False)) for x in p.TEST), 47)
        for phase in (*p.CAL, *p.TEST):
            self.assertLessEqual(len(p.names(phase, True)), len(p.names(phase, False)))
            self.assertEqual(set(p.names(phase, True)), set(p.names(phase, False)[:len(p.names(phase, True))]))
        self.assertEqual(p.settings(False, 'base'), ((1, 4, 16, 32), (1, 8, 16, 32), 9, (8, 3, 16)))
        self.assertEqual(p.settings(True, 'wide'), ((64, 128), (8,), 3, (2, 1, 4)))
        self.assertEqual(len(p.rectangles(False)), 2*len(p.CAL+p.TEST))
        self.assertEqual([n for n, _ in p.inputs('fit6', True)], list(p.names('fit6', True)))
        self.assertEqual(p.names('public6', False), design.PUBLIC)

    def test_pools_of_every_schedule(self):
        self.assertTrue({'tail_cta', 'merge4'} < set(design.candidates(4)))
        self.assertTrue({'direct_vec', 'sorted_vec', 'tail_cta', 'merge4', 'union4'} < set(design.candidates(64)))
        self.assertFalse({'tail_cta', 'merge4', 'sorted_vec', 'direct_vec'} & set(design.candidates(64, 'v6_no_new')))
        self.assertFalse([m for m in design.candidates(64, 'v6_no_sort') if m.startswith('sorted_')])
        self.assertEqual(d6.SHARED['v6_repeat'], 'adaptive_v6')
        self.assertEqual(d6.SHARED['scale_budget_v6'], 'width_v6')

    def test_online_features_equal_the_exported_record(self):
        a = grid()
        s = d5.pointer(a)
        probe = probe_v6.probe(a)
        row = dict(rows=str(a.shape[0]), cols=str(a.shape[1]), nnz=str(int(a.nnz)), ultra_nnz=str(d6.ultra(a)),
                   ptr_longest=str(s[2]), ptr_cv=str(s[1]), ptr_excess=str(s[3]),
                   **{'probe_'+k: str(v) for k, v in probe.items()})
        for mode in ('DP', 'DT', 'DPT'):
            np.testing.assert_array_equal(d6.vector(a, mode), d6.from_row(row, mode))
            np.testing.assert_array_equal(d6.vector(a, mode, d6.NO_OVERLAP), d6.from_row(row, mode, d6.NO_OVERLAP))
        self.assertEqual(d6.vector(a, 'DT').tolist()[0], 1.)          # tail: longest >= 256 and cv >= 1.5
        self.assertGreater(d6.vector(a, 'DT')[2], 0.)                 # share of the nonzeros in rows >= 4096
        self.assertEqual(d6.scale(400), 0)
        self.assertEqual(d6.scale(65536), 1)
        self.assertEqual(d6.scale(196608), 2)
        last = d6.units()[-1]
        self.assertEqual(d6.units([last[0]]), (last,))
        self.assertEqual(d6.units([last[0], 'zzz_other']), (last, ('zzz_other',)))


if __name__ == '__main__':
    unittest.main()
