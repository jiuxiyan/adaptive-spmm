"""R5 scheduler: costs, candidates, shrinkage, margins, fallbacks and the V4 view."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

from spmm import dispatch_v4 as d4, dispatch_v5 as d5
from spmm.datasets import random_rows
from spmm.round5_design import CONTROLS, SCHEDULES, TEST, candidates, phase_spec

FIELDS=('matrix','rows','cols','nnz','sha256','longest','excess128','pair_match','narrow_share',
        's5_longest','s5_cv','scan_ms')


def matrix(kind,n=4096):
    lengths=np.full(n,7,np.int32)
    if kind=='tail':
        lengths[::64]=1536
    if kind=='extreme':
        lengths[::512]=8192
    a=random_rows(lengths,n,771)
    if kind=='pair':
        idx=a.indices.copy()
        ptr=a.indptr
        for r in range(0,n-1,2):
            share=min(ptr[r+1]-ptr[r],ptr[r+2]-ptr[r+1])
            idx[ptr[r+1]:ptr[r+1]+share]=idx[ptr[r]:ptr[r]+share]
        a=csr_matrix((a.data,idx,ptr),shape=a.shape)
        a.sort_indices()
    return a


def row(name,rows,nnz,longest,excess=0,pair=0.,narrow=1.):
    return dict(matrix=name,rows=rows,cols=rows,nnz=nnz,sha256='0'*64,longest=longest,
                excess128=excess,pair_match=pair,narrow_share=narrow,s5_longest=longest,
                s5_cv=1.,scan_ms=.05)


def record(name,spec,methods,counts=(1,8,32),trials=3,skipped=(),short=()):
    """spec[method]=(prepare, call). Deterministic pseudo trials around the medians."""
    times={}
    for m in methods:
        if m in skipped:
            continue
        p,c=spec[m]
        times[m]={n:[(p*(1+.01*t),c*(1+.02*t)) for t in range(trials-(1 if m in short else 0))]
                  for n in counts}
    return dict(times=times,events={m:spec[m][1] for m in times},row=None,trials=trials,counts=counts,
                missing={(name,16,m):'allocation_failed_in_validation' for m in skipped})


def specs(methods):
    out={m:(1.+.1*i,1.+.05*i) for i,m in enumerate(methods)}
    out.update(csr=(1.,1.03),csr4=(1.,1.04),warp_row=(1.,1.06),packed_csr=(1.,1.03),packed_csr4=(1.,1.04),
               stripe=(1.,1.2),packed_cusparse=(1.,1.3),tile=(1.,1.),direct_tile=(.5,1.05),
               balance=(.2,3.),compact=(1.,1.1),direct_compact=(.5,1.15))
    return out


class Features(unittest.TestCase):
    def test_features_match_the_v4_signature(self):
        for kind in ('regular','tail','extreme','pair'):
            a=matrix(kind)
            f=d5.features(a)
            self.assertEqual(set(d5.FEATURES),set(f))
            self.assertEqual(d4.kind_of(dict(f,rows=a.shape[0],nnz=a.nnz,longest=f['s5_longest'])),f['kind4'])
            self.assertEqual(d5.scan(a)['kind'],f['kind4'])
            self.assertGreaterEqual(f['union4_reuse'],1.)
            self.assertLessEqual(f['union4_fill'],4.)
            self.assertAlmostEqual(f['union4_fill'],4/f['union4_reuse'])
            self.assertLessEqual(f['overlap'],4.0001)

    def test_union_reuse_detects_shared_columns(self):
        self.assertGreater(d5.features(matrix('pair'))['union4_reuse'],
                           d5.features(matrix('regular'))['union4_reuse'])

    def test_bucket_and_units(self):
        self.assertEqual(d5.bucket(row('a',1000,7000,7),0),'mid')
        self.assertEqual(d5.bucket(row('a',300000,2100000,7),100),'large_hi')
        self.assertEqual(d5.bucket(row('a',196608,2100000,7),1e9),'large_lo')
        groups=list(d5.units(['fit5_local512','other','fit5_scatter512']))
        self.assertIn(('fit5_local512','fit5_scatter512'),groups)
        self.assertEqual(sum(map(len,groups)),3)


class Table(unittest.TestCase):
    def setUp(self):
        self.methods=candidates(16,'adaptive_v5')
        wide=candidates(128,'adaptive_v5')
        # a: mid local, b: large scatter, c: large tail where Balance is far better,
        # d: a large scatter input of the same scale as c (the same-scale prior).
        rows={'a':row('a',20000,140000,7),'b':row('b',300000,2100000,7,narrow=0.),
              'c':row('c',200000,1600000,1536,excess=60000,narrow=0.),
              'd':row('d',200000,1400000,7,narrow=0.)}
        self.assertEqual([d4.kind_of(rows[n]) for n in rows],['local','scatter','tail','scatter'])
        self.assertEqual([d5.bucket(rows[n],15_000_000) for n in rows],
                         ['mid','large_hi','large_lo','large_lo'])
        base=specs(self.methods)
        tail=dict(base,balance=(.2,.5))
        widebase=specs(wide)
        widetail=dict(widebase,balance=(.2,.5),union4=(4.,.3))
        self.records={16:{n:record(n,tail if n=='c' else base,self.methods) for n in rows},
                      128:{n:record(n,widetail if n=='c' else widebase,wide) for n in rows}}
        for k in self.records:
            for n in rows:
                self.records[k][n]['row']=rows[n]
        self.pool=lambda k:candidates(k,'adaptive_v5')

    def test_sixteen_interpolates_only_if_missing(self):
        times={'tile':{8:[(1.,1.)],32:[(1.,1.)]}}
        self.assertEqual(d5._total(times,'tile',16),17.)
        self.assertEqual(d5._total(times,'tile',16,archived=True),21.)
        times['tile'][16]=[(4.,2.),(5.,2.),(6.,2.)]
        self.assertEqual(d5._total(times,'tile',16),37.)

    def test_totals_and_normalization(self):
        t=d5.Table(self.records,self.pool)
        for k in (16,128):
            self.assertEqual(t.accepted[k],tuple(self.pool(k)))
            self.assertEqual(t.excluded[k],{})
            for name in self.records[k]:
                for n in d5.HORIZONS:
                    vals=list(t.cost[k][name,n].values())
                    self.assertAlmostEqual(sum(vals)/len(vals),0.,places=12)
        # direct_tile halves the prepare cost at a slightly slower call rate.
        self.assertEqual(t.width[16],'direct_tile')
        self.assertEqual(t.budget[16,1],'direct_tile')
        self.assertEqual(t.budget[16,32],'tile')

    def test_exclusion_reasons(self):
        methods=('csr4','tile','balance')
        spec=dict.fromkeys(methods,(1.,1.))
        recs={16:{'a':record('a',spec,methods,skipped=('balance',)),
                  'b':record('b',spec,methods,short=('tile',))}}
        recs[16]['a']['row']=row('a',20000,140000,7)
        recs[16]['b']['row']=row('b',300000,2100000,7)
        t=d5.Table(recs,lambda k:methods+('direct_tile',))
        self.assertEqual(t.excluded[16],{'balance':'allocation_failed_in_validation',
                                         'tile':'incomplete_trials',
                                         'direct_tile':'incomplete_calibration_coverage'})
        self.assertEqual(t.accepted[16],('csr4',))

    def test_shrinkage_and_margin(self):
        pure=d5.Table(self.records,self.pool,0.,0.)
        cell=pure.stats[16,8,'large_lo','tail']
        self.assertEqual((cell['local'],cell['blended'],cell['final']),('balance','balance','balance'))
        self.assertTrue(pure.scan[16][8])
        # A 5% margin is exceeded by the predicted gain, so the switch survives.
        kept=d5.Table(self.records,self.pool,0.,.05)
        self.assertEqual(kept.stats[16,8,'large_lo','tail']['final'],'balance')
        # Strong shrinkage towards the same-scale prior, which has no other tail
        # input: the predicted gain shrinks but the local sample still counts.
        shrunk=d5.Table(self.records,self.pool,3.,.05)
        cell=shrunk.stats[16,8,'large_lo','tail']
        self.assertEqual(cell['samples'],1)
        self.assertLess(cell['predicted_blend'],pure.stats[16,8,'large_lo','tail']['predicted_blend'])
        self.assertAlmostEqual(cell['predicted_local'],pure.stats[16,8,'large_lo','tail']['predicted_local'])
        # A small local advantage of 4.4% is below a 5% margin but above 2%.
        weak={16:dict(self.records[16]),128:dict(self.records[128])}
        for k in weak:
            weak[k]['c']=record('c',dict(specs(self.methods if k==16 else candidates(k,'adaptive_v5')),
                                          balance=(.6,1.)),tuple(self.pool(k)))
            weak[k]['c']['row']=self.records[k]['c']['row']
        for margin,expected in ((0.,'balance'),(.02,'balance'),(.05,'direct_tile')):
            self.assertEqual(d5.Table(weak,self.pool,0.,margin).stats[16,8,'large_lo','tail']['final'],expected)
        # No local sample: the same-scale prior decides and the budget stays.
        self.assertIsNone(pure.stats[16,8,'mid','tail']['local'])
        self.assertEqual(pure.stats[16,8,'mid','tail']['final'],pure.budget[16,8])
        self.assertEqual(pure.select(None,63,8),'tile')
        self.assertEqual(pure.entry(row('z',10,70,7),7,8),'tile')

    def test_old_prior_matches_r4_rule(self):
        old=d5.Table(self.records,self.pool,legacy=True)
        for k in (16,128):
            self.assertEqual(old.budget[k,8],d4._choice(
                {m:sum(old.cost[k][n,8][m] for n in self.records[k])/len(self.records[k]) for m in old.accepted[k]},
                old.width[k],.02))
        self.assertEqual(old.stats[16,8,'large_lo','tail']['samples'],1)
        self.assertIsNone(old.stats[16,8,'mid','tail']['local'])
        # The legacy rule still backs off to the family across the row boundary.
        self.assertEqual(old.stats[16,8,'mid','tail']['blended'],'balance')

    def test_online_decision_equals_exported_replay(self):
        t=d5.Table(self.records,self.pool,0.,0.)
        a=matrix('tail',20000)
        f=dict(d5.features(a),rows=a.shape[0],nnz=a.nnz,longest=int(np.diff(a.indptr).max()))
        for n in (1,8,16,32):
            trace={}
            online=t.select(a,16,n,'v5_initial',trace)
            self.assertEqual(online,t.entry(f,16,n,'v5_initial'))
            self.assertEqual(online,trace['final'])
        self.assertEqual(t.select(a,16,8,'width_v5'),t.width[16])
        self.assertEqual(t.select(a,16,8,'budget_v5'),t.budget[16,8])
        self.assertEqual(t.entry(f,16,8,'width_v5'),t.width[16])

    def test_manifest_hash_and_skip(self):
        t=d5.Table(self.records,self.pool,1.,.02)
        self.assertEqual(d5.digest(t.manifest()),d5.digest(json.loads(json.dumps(t.manifest()))))
        flat={16:{}}
        for name in ('a','b','c'):
            flat[16][name]=record(name,dict.fromkeys(self.methods,(1.,1.)),self.methods)
            flat[16][name]['row']=row(name,20000,140000,7)
        same=d5.Table(flat,self.pool)
        trace={}
        self.assertFalse(same.scan[16][8])
        self.assertEqual(same.select(matrix('regular'),16,8,'v5_initial',trace),same.budget[16,8])
        self.assertTrue(trace['skipped'])
        self.assertFalse(trace['scan'])


class Parameters(unittest.TestCase):
    def test_leave_one_out_ties_take_the_simpler_rule(self):
        methods=candidates(16,'adaptive_v5')
        recs={16:{}}
        for i,name in enumerate(('a','b','c','d')):
            spec={m:(2.,2.) for m in methods}
            spec['tile']=(1.,1.)
            spec['balance']=(1.5,.5) if name=='a' else (9.,9.)
            recs[16][name]=record(name,spec,methods)
            recs[16][name]['row']=row(name,20000*(i+1),140000*(i+1),7)
        best,objective=d5.select_parameters(recs,lambda k:methods)
        self.assertAlmostEqual(min(objective.values()),max(objective.values()))
        self.assertEqual(best,(3,.05))
        table=d5.Table(recs,lambda k:methods,0.,0.)
        # The fold cannot know that 'a' alone prefers balance; the shared cell keeps tile.
        self.assertEqual((table.stats[16,8,'mid','local']['local'],table.stats[16,8,'mid','local']['budget']),
                         ('tile','tile'))


class Simple(unittest.TestCase):
    def test_rule(self):
        s=d5.Simple()
        self.assertEqual(s.select(matrix('tail'),16,8),'balance')
        self.assertEqual(s.select(matrix('regular'),16,8),'tile')
        big=np.full(200000,7,np.int32)
        self.assertEqual(s.select(random_rows(big,200000,772),16,8),'csr4')
        for kind in ('regular','tail','extreme','pair'):
            a=matrix(kind)
            self.assertEqual(s.select(a,4,1),s.entry(dict(d5.features(a),rows=a.shape[0]),4,1))


class Views(unittest.TestCase):
    def test_r6_baselines_keep_original_pool_and_filter_measured_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            prefix='cal_base_'
            def table(name,header,rows):
                with (root/(prefix+name+'.csv')).open('w',newline='') as out:
                    writer=csv.writer(out)
                    writer.writerow(header.split())
                    writer.writerows(rows)
            paths=(*candidates(16),'extra_r6')
            table('matrices','matrix sha256',[('cal_tiny','x')])
            table('events','matrix k method device_ms',[('cal_tiny',16,m,1.) for m in paths])
            (root/(prefix+'skipped.json')).write_text('[]')
            spec=dict(rounds=2,widths=[16],counts=[1,8,16,32])
            (root/(prefix+'run.json')).write_text(json.dumps(spec))
            raw=[('cal_tiny',16,n,t,m,m,1.,2.,1.+2.*n)
                 for m in paths for n in spec['counts'] for t in range(2)]
            header='matrix k N trial method chosen prepare_ms call_ms total_ms'
            table('raw',header,raw)
            def load(counts):
                with patch.object(d5,'_inventory',return_value={'cal_tiny'}), \
                        patch.object(d5,'_reference_hashes',return_value={'cal_tiny':'x'}):
                    return d5.calibration(root,('cal',),{'base':(16,)},baseline_counts=counts)[16]['cal_tiny']
            for nset in ((1,8,32),(1,8,16,32)):
                rec=load(nset)
                self.assertEqual(set(rec['times']),set(paths[:-1]))
                self.assertEqual(set(rec['events']),set(paths[:-1]))
                self.assertEqual(set(rec['times']['tile']),set(nset))
            # A duplicate cannot make up for a missing trial.
            table('raw',header,raw[:5]+[raw[4]]+raw[6:])
            with self.assertRaisesRegex(ValueError,'duplicate'):
                load(d5.HORIZONS)
            table('raw',header,raw[:5]+raw[6:])
            with self.assertRaisesRegex(ValueError,'incomplete V5 baseline'):
                load(d5.HORIZONS)
            self.assertEqual(load((1,8,32))['counts'],(1,8,32))
            table('matrices','matrix sha256',[('cal_tiny','bad')])
            with self.assertRaisesRegex(ValueError,'original calibration'):
                load((1,8,32))

    def test_calibration_reader_and_v4_view(self):
        methods=('csr4','tile','balance','compact','packed_cusparse','direct_tile','union4')
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            def lines(name,header,rows):
                with (folder/name).open('w',newline='') as f:
                    w=csv.writer(f,lineterminator='\n')
                    w.writerow(header)
                    w.writerows(rows)
            raw,ev,meta=[],[],[]
            for name in ('cal_tiny','cal_random'):
                meta.append((name,1000,1000,7000,'a'*64,7,0,0.,1.,7,1.,.1))
                for m in methods:
                    ev.append((name,16,m,1.0,'[1.0]'))
                    for n in (1,8,32):
                        for t in range(2):
                            raw.append((name,16,n,t,m,m,1.0,1.0,1.0+n,1e-7,1e-7))
            lines('cal_base_raw.csv',('matrix','k','N','trial','method','chosen','prepare_ms','call_ms',
                                      'total_ms','rel','component'),raw)
            lines('cal_base_events.csv',('matrix','k','method','device_ms','windows_ms'),ev)
            lines('cal_base_matrices.csv',FIELDS,meta)
            (folder/'cal_base_run.json').write_text(json.dumps(dict(rounds=2,widths=[16],counts=[1,8,32])))
            (folder/'cal_base_skipped.json').write_text(json.dumps([
                dict(matrix='cal_tiny',k=16,method='direct_tile',reason='x')]))
            records=d5.calibration(folder,phases=('cal',),blocks={'base':(16,)})
            self.assertEqual(set(records[16]['cal_tiny']['times']),set(methods))
            self.assertEqual(records[16]['cal_tiny']['missing'][('cal_tiny',16,'direct_tile')],'x')
            view=d5.v4_view(folder,phases=('cal',),blocks={'base':(16,)})
            self.assertEqual(set(view[16]['cal_tiny'][0]),{'csr4','tile','balance','compact','packed_cusparse'})
            meta.append(('hold5_rect',1000,1000,7000,'a'*64,7,0,0.,1.,7,1.,.1))
            lines('cal_base_matrices.csv',FIELDS,meta)
            with self.assertRaises(ValueError):
                d5.calibration(folder,phases=('cal',),blocks={'base':(16,)})


class Inventory(unittest.TestCase):
    def test_names_match_the_calibration_generators(self):
        from spmm import large_inputs, round3, round5 as p
        for phase in ('cal','train','tune','fit5'):
            self.assertEqual({n for n,_ in p.inputs(phase,False)},set(p.names(phase,False)))
        self.assertEqual(set(p.names('test',False)),
                         {n for n,_ in round3.inputs(False)}|set(large_inputs.NAMES))
        self.assertEqual(len(p.names('hold5',False)),6)

    def test_rectangles_are_closed_grids(self):
        from spmm import round5 as p
        wide={'direct_wide','packed_wide','union4','direct_vec','union2','sorted_wide'}
        for phase,block in p.rectangles(False):
            methods=set(phase_spec(phase,block)['methods'])
            self.assertEqual(bool(wide&methods),block=='wide')
            self.assertEqual(bool(set(SCHEDULES)&methods),phase in TEST)
            self.assertEqual(bool(set(CONTROLS)&methods),phase in TEST)
            self.assertEqual(len(methods),(33 if block=='base' else 39) if phase in TEST
                             else (14 if block=='base' else 18))
            self.assertEqual(len(methods),len(phase_spec(phase,block)['methods']))
        self.assertEqual(SCHEDULES.count('adaptive_v5'),1)
        self.assertIn('v5_initial',SCHEDULES)


if __name__=='__main__':
    unittest.main()
