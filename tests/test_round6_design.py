import unittest
from itertools import product
import numpy as np
from spmm import round6_design as d
from spmm import round6_score as score


class Grid(unittest.TestCase):
    def test_counts(self):
        p=d.plan()
        self.assertEqual(p['status'],'planned_only')
        self.assertEqual(p['locked_matrices'],87)
        self.assertEqual(p['targets'],dict(fixed_vs_default=1.5,adaptive_vs_global_fixed=1.3,adaptive_vs_default=2.))
        self.assertEqual(p['totals']['evaluation'],dict(matrices=47,raw=389160,events=6580,
                                                       primary=705,reuse16=235,single=188))
        self.assertEqual(p['totals']['calibration'],dict(matrices=40,raw=155520,events=4320))
        self.assertEqual((p['solver_raw'],p['solver_diagnostics']),(3888,1296))
        self.assertEqual(d.scope(1,16),'single')
        self.assertEqual(d.scope(16,16),'reuse16')
        self.assertEqual(d.scope(16,32),'primary')
        self.assertEqual(p['totals']['regression']['primary'],555)

    def test_groups(self):
        fit,test=d.calibration_units(),d.test_units()
        self.assertEqual((len(fit),len(test)),(33,42))
        self.assertFalse(set(sum(fit,())) & set(sum(test,())))
        self.assertTrue(set(d.new.FIT_UNITS)<=set(fit))
        with self.assertRaises(ValueError):
            d.independent_units(('one',),(('one','absent'),))

    def test_pool(self):
        for phase,block in product((*d.CAL,*d.TEST),d.WIDTHS):
            r=d.phase_spec(phase,block)
            self.assertEqual(len(r['methods']),len(set(r['methods'])))
            self.assertEqual(bool(r['adaptive']),phase in d.TEST)
            for k in r['widths']:
                for s in d.SAME_POOL:
                    self.assertEqual(d.candidates(k,s),d.candidates(k,'width_v6'))
                self.assertEqual(d.candidates(k,'v6_no_new'),d.old.candidates(k))
                self.assertFalse(any(m.startswith('sorted_') for m in d.candidates(k,'v6_no_sort')))
                self.assertEqual('sorted_vec' in r['methods'],k>=64)
                self.assertTrue(set(d.candidates(k))<=set(r['methods']))


class Scoring(unittest.TestCase):
    def test_no_rounding_or_missing_groups(self):
        g='adaptive_vs_global_fixed'
        self.assertEqual(d.verdict(g,1.29999,1.28,705,705),'below_target')
        self.assertEqual(d.verdict(g,1.31,1.29,705,705),'point_only')
        self.assertEqual(d.verdict(g,1.31,1.3,705,705),'lower_bound_met')
        self.assertEqual(d.verdict(g,1.5,1.4,704,705),'incomplete_coverage')

    def test_disjoint_folds_use_held_numerators(self):
        # Fold 0 pays 100 for x even though selection saw six ones.
        t={'x':[100,1,1]*3,'y':[3]*9,score.W:[30,3,3]*3,score.C:[12]*9,score.V:[6]*9}
        a=score.headroom(t,('x','y'),('y',),fixed='y')
        self.assertAlmostEqual(a['global_fixed_crossfit'],.03**(1/3))
        self.assertAlmostEqual(a['width_best'],3)
        self.assertAlmostEqual(a['live_best'],6)
        self.assertAlmostEqual(a['width_crossfit'],.3**(1/3))
        self.assertAlmostEqual(a['live_crossfit'],(.06*2*2)**(1/3))
        with self.assertRaises(ValueError):
            score.headroom(dict(t,x=[0]*9),('x','y'),('y',))

    def test_block_rejects_missing_duplicate_route_and_bad_numeric(self):
        spec=dict(widths=[4],counts=[1],methods=['csr'],raw=9)
        rows=[dict(matrix='a',k=4,N=1,method='csr',chosen='csr',trial=i,
                   prepare_ms=.4,call_ms=.6,total_ms=1,rel=0,component=1e-6) for i in range(9)]
        def read(rs):
            return list(score.block_rows(rs,spec,{'a'}))
        self.assertEqual(len(read(rows)),1)
        for bad in [rows[1:],rows+[rows[1]]]+[rows[:-1]+[dict(rows[-1],**m)] for m in (
                dict(chosen='tile'),dict(rel='nan'),dict(component=3e-5),dict(total_ms=3))]:
            with self.assertRaises(ValueError):
                read(bad)

    def test_gm_and_cumulative_are_distinct(self):
        x=score.paired([8,5,1],[2,6,1],[0,0,1])
        self.assertEqual((x['units'],x['wins'],x['matched']),(2,1,3))
        self.assertAlmostEqual(x['speedup'],np.cbrt(20/6))
        self.assertAlmostEqual(x['sum_ratio'],14/9)


class FixedReference(unittest.TestCase):
    @staticmethod
    def calibration():
        from spmm import round6_baselines as b
        cells = {}
        units = {f'm{i}':i for i in range(9)}
        for name,k,n in product(units,b.WIDTHS,d.PRIMARY_N):
            size = units[name]//3
            row_count = (65535,65536,196608)[size]
            costs = dict.fromkeys(d.candidates(k), 10.)
            costs['tile'] = 4.
            # This self-developed path wins by GM (1,1,25) but not by sum.
            costs['compact'] = 25. if size == 2 else 1.
            costs['packed_cusparse'] = 3.5
            if k >= 64:
                costs['sorted_vec'] = .01
            cells[name,k,n] = (row_count, costs)
        return cells, units

    def test_only_one_full_width_in_house_winner(self):
        from spmm import round6_baselines as b
        cells, units = self.calibration()
        plan = b.fit(cells,units)
        self.assertEqual(plan['selected'],'compact')
        self.assertEqual(len(plan['calibration_ms']),15)
        self.assertNotIn('packed_cusparse',plan['calibration_ms'])
        self.assertNotIn('sorted_vec',plan['calibration_ms'])
        self.assertAlmostEqual(plan['calibration_ms']['compact'],np.cbrt(25))
        self.assertEqual([r['path'] for r in plan['rules'] if r['policy']=='scale_only'],
                         ['compact','compact','packed_cusparse'])
        self.assertEqual(b.lookups(plan)['width_v6',(128,)],'sorted_vec')
        for bad in (dict(list(cells.items())[1:]), {**cells,('m0',4,16):cells['m0',4,1]}):
            with self.assertRaises(ValueError):
                b.fit(bad,units)

    def test_only_declared_features_at_lookup(self):
        from spmm import round6_baselines as b
        self.assertEqual(b.key('scale_only',65535,4,1),b.key('scale_only',64,128,32))
        self.assertEqual(b.key('reuse_only',65535,4,1),b.key('reuse_only',196608,128,1))
        self.assertEqual(b.key('scale_reuse_only',65536,4,8), (1,8))
        self.assertEqual(b.key('scale_v6',196608,4,8), (2,4))
        self.assertEqual(b.key('budget_v6',196608,4,8), (4,8))
        cells, units = self.calibration()
        units['m8'] = units['m7']  # only two independent large-matrix families
        plan = b.fit(cells,units)
        self.assertTrue(all(r['fallback'] for r in plan['rules'] if r['scale']==2))
        self.assertEqual(b.lookups(plan)['scale_only',(2,)],'compact')

    def test_legacy_and_frozen_design(self):
        from spmm import round6_baselines as b
        plan = b.fit(*self.calibration())
        old = dict(planned=dict(targets=dict(fixed_vs_default=1.5,adaptive_vs_width=1.3,adaptive_vs_default=2.)))
        self.assertEqual(b.check_design(old,plan),'retrospective')
        new = dict(planned=dict(targets=d.TARGETS),global_fixed_calibration=b.freeze(plan))
        self.assertEqual(b.check_design(new,plan),'recorded_before_evaluation')
        for spec in [dict(planned=new['planned']),
                     dict(new,global_fixed_calibration=dict(b.freeze(plan),selected='tile'))]:
            with self.assertRaises(ValueError):
                b.check_design(spec,plan)

    def test_goal_and_replay_boundaries(self):
        from spmm import round6_baselines as b
        plan = b.fit(*self.calibration())
        fixed = plan['selected']
        t = dict.fromkeys(d.WIDE + d.SCHEDULES, 4.)
        t.update(cusparse=6.,compact=3.,tile=2.,adaptive_v6=2.5)
        paths = {m:b.lookups(plan)[m,b.key(m,10,128,1)] for m in b.ONLINE if m!=score.V}
        paths[score.V] = 'tile'
        rows = [dict(key=('abc',128,1),shape=(10,10,10),paths=paths,stats=t,unit=0)]
        pairs = list(score._comparisons(rows,fixed,'tile',1))
        goals = {r['goal']:(r['baseline'],r['candidate']) for r in pairs if 'goal' in r}
        self.assertEqual(goals,dict(fixed_vs_default=('cusparse','compact'),
                                    adaptive_vs_global_fixed=('compact',score.V),
                                    adaptive_vs_default=('cusparse',score.V)))
        self.assertFalse(any('goal' in r for r in score._comparisons(rows,fixed,'tile',0)))
        ab = {(r['policy'],r['mode']):r['speedup'] for r in score._ablations(rows,plan,'tile')}
        self.assertAlmostEqual(ab[score.V,'online'],3/2.5)
        self.assertAlmostEqual(ab[score.V,'replay'],3/2)
        self.assertNotIn(('scale_only','online'),ab)
        self.assertNotIn(('reuse_only','online'),ab)
        paths[score.W]='tile'
        with self.assertRaises(ValueError):
            list(score._ablations(rows,plan,'tile'))
