"""Numerical and protocol unit tests. Temporary fixtures are never GPU evidence."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import unittest
import numpy as np
from scipy import sparse

from spmm import datasets, dispatch_v3 as d, resident, round3 as p
from spmm.cpu_backend import CPU, analyze, canonical
from spmm.experiment import write_rows
from spmm.stats import read
from spmm.round3_report import goal, KERNEL_GOAL, SCHEDULER_GOAL
from spmm.round3_verify import validate, v2_entry
from spmm.selection_audit import evaluate
from scripts import export_round3


class DispatchV3(unittest.TestCase):
    def test_calibration_disjoint_and_covered(self):
        kinds=set()
        for _,a in list(datasets.calibration())+list(d.extra_calibration()):
            r=dict(rows=a.shape[0],nnz=a.nnz,**analyze(a))
            kinds.add(d.from_record(r))
        self.assertEqual(kinds,set(d.KINDS))
        self.assertTrue(set(p.TEST_NAMES).isdisjoint(d.FAMILIES+d.EXTRA))
        self.assertEqual((len(p.TEST_NAMES),len(p.TEST),len(p.SOLVERS)),(24,19,12))
        self.assertEqual((KERNEL_GOAL,SCHEDULER_GOAL),(1.5,2.))
        self.assertEqual(goal(dict(matched=4,eligible=5),1.5),'覆盖不足')
        self.assertEqual(goal(dict(matched=5,eligible=5,ci_low=1.45,speedup=1.51),1.5),'点估计达到')

    def test_width_horizon_structure(self):
        def samples(prep,call):
            return {n:[(prep,call)]*3 for n in (1,8,32)}
        # Same CSR layout redistributes upload noise, without erasing a real
        # preparation difference between the packed and direct families.
        regular={m:samples(1,.1) for m in d.DIRECT}
        regular.update({m:samples(.1,.3) for m in d.PACKED})
        heavy=dict(regular, stripe=samples(100,.005))
        families={'a':'regular','b':'regular','z':'tail'}
        groups={(name,16):(heavy if name=='z' else regular) for name in families}
        events={k:{m:values[32][0][1] for m,values in g.items()} for k,g in groups.items()}
        table=d.Table(groups,events,families)
        cal=dict(datasets.calibration())
        a,b=cal['cal_random'],cal['cal_hubs']
        self.assertIn(table.select(a,16,None),d.PACKED)
        self.assertEqual(table.select(a,16,32),'csr')
        self.assertEqual(table.select(b,16,32),'stripe')
        self.assertEqual(table.select(a,16,1,'width_v3'),table.select(b,16,32,'width_v3'))
        self.assertEqual(table.select(a,16,32,'budget_v3'),table.select(b,16,32,'budget_v3'))
        self.assertEqual(table.select(b,31,16),'csr')
        with self.assertRaises(ValueError):
            table.select(a,16,-1)
        with self.assertRaises(ValueError):
            d.calibrated(p.SECOND,phases=('test',))
        with patch.object(d,'native',side_effect=AssertionError('unnecessary scan')):
            self.assertEqual(table.select(cal['cal_tiny'],16,8),table.budget[16,8])
        expected=[1,1,1,8,8,16,16,32,32]
        self.assertEqual([d.horizon(x) for x in (None,1,7,8,15,16,31,32,400)],expected)

    def test_selection_diagnostic_uses_disjoint_trials(self):
        key=('round_split',16,8)
        def rows(costs):
            return {i:dict(total_ms=t,chosen='csr') for i,t in enumerate(costs)}
        runs={m:rows([3]*9) for m in ('width_only','width_v3','budget_v3','adaptive_v3')}
        runs['csr']=rows([1,1,10]*3)
        runs['csr4']=rows([2]*9)
        result=evaluate({key:runs},[key],9,pool=('csr','csr4'))[0]
        self.assertEqual(result['hindsight_kernel'],'csr')
        self.assertEqual(result['width_over_hindsight'],3)
        self.assertAlmostEqual(result['width_over_crossfit'],(1.5*1.5*.3)**(1/3))
        runs['csr'].pop(1)
        self.assertEqual(evaluate({key:runs},[key],9,pool=('csr','csr4')),[])

    def test_v2_audit_reproduces_actual_paths(self):
        meta={r['matrix']:r for r in read(p.SECOND/'test_matrices.csv')}
        table=p.dispatch_v2.calibrated(p.SECOND)
        for row in read(p.SECOND/'test_median.csv'):
            if row['method']=='adaptive_v2':
                choice=v2_entry(table,meta[row['matrix']],int(row['k']),int(row['N']))
                self.assertEqual(choice,row['chosen'])

    def test_archived_data_never_invents_new_kernel(self):
        table=d.calibrated(p.SECOND,phases=('cal',))
        self.assertTrue(all(x in d.DIRECT for v in table.local.values() for x in v.values()))
        for name,A in datasets.tests(public=False):
            record=dict(rows=A.shape[0],nnz=A.nnz,**analyze(A))
            for mode in ('adaptive_v3','budget_v3','width_v3'):
                for k,n in table.local:
                    self.assertEqual(table.entry(record,k,n,mode),table.select(A,k,n,mode))


class TemporaryProtocol(unittest.TestCase):
    def test_smoke_coverage_and_tamper(self):
        # Exercise orchestration with tiny deterministic CPU test doubles.
        # No export, persisted fixture, performance claim or real device needed.
        class Fixture:
            name='cuda'
            xp=np
            def metadata(self):
                return dict(device='UNIT-TEST-4060-FIXTURE',cusparse=1)
            def array(self,x):
                return np.asarray(x,dtype='f',order='C')
            def prepare(self,A,k,method):
                return lambda b:A@b
            def sync(self):
                pass
            def host(self,x):
                return x
            def event_ms(self,func,n):
                func()
                return 1.
        def tiny(names,start):
            return [(n,datasets.grid(start+i)) for i,n in enumerate(names)]
        def skip_graphs(folder,inputs,widths,smoke):
            (folder/'resident.csv').write_text(','.join(resident.FIELDS)+'\n')
            omitted=[dict(matrix=name,k=k,method=m,reason='capture_api_unavailable')
                     for name,a in inputs for k in widths for m in resident.METHODS]
            (folder/'resident_skipped.json').write_text(json.dumps(omitted))
        def systems(public):
            return [(name,canonical(a+2*sparse.eye(a.shape[0])),'jacobi')
                    for name,a in tiny(p.SYSTEMS[:2],12)]
        with TemporaryDirectory() as t, patch.object(datasets,'calibration',lambda:tiny(d.FAMILIES,3)), \
                patch.object(d,'extra_calibration',lambda:iter(tiny(d.EXTRA[:2],7))), \
                patch.object(p,'inputs',lambda smoke:tiny(p.LEGACY[:3],9)), \
                patch.object(p.application,'problems',systems), patch.object(resident,'measure',skip_graphs), \
                patch('builtins.print'):
            folder=Path(t)/'smoke'
            with self.assertRaises(ValueError):
                p.run(CPU(),folder,smoke=True)
            p.run(Fixture(),folder,smoke=True)
            status=validate(folder,smoke=True)
            self.assertEqual(status['counts']['test_timings'],3*2*3*len(p.TEST))
            self.assertEqual(status['counts']['solve_raw'],2*len(p.SOLVERS))
            self.assertEqual(status['skips'],42)
            self.assertIn('试跑',(folder/'summary.md').read_text())
            self.assertEqual(set(export_round3.FILES)-{x.name for x in folder.iterdir()},
                             {'projection_svd.csv','projection_qr.csv','projection_hybrid.csv','provenance.json'})
            records=read(folder/'test_raw.csv')
            next(r for r in records if r['method']=='adaptive_v3')['chosen']='bad'
            write_rows(folder/'test_raw.csv',records)
            with self.assertRaisesRegex(ValueError,'frozen route'):
                validate(folder,smoke=True)
            with self.assertRaises(ValueError):
                validate(folder,smoke=False)


if __name__=='__main__':
    unittest.main()
