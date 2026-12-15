"""Calibration boundaries and full R4 smoke path using temporary conformance fixtures."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
from scipy import sparse

from scripts import export_round4
from spmm import datasets, dispatch_v4 as d, round4 as p
from spmm.cpu_backend import CPU, analyze, canonical
from spmm.experiment import write_rows
from spmm.round4_verify import validate
from spmm.stats import read


class Selection(unittest.TestCase):
    @staticmethod
    def records():
        # Cost units are arbitrary. Short-horizon plans pay the full setup.
        def profile(kind,balance):
            row={'tile':(.1,.5),'balance':(2.,balance),'packed_cusparse':(.2,.75)}
            times={m:{n:[v]*3 for n in (1,8,32)} for m,v in row.items()}
            return times,{m:v[1] for m,v in row.items()},kind,'mid'
        return {16:{'u':profile('regular',1.),'v':profile('pair',1.),
                    'w':profile('extreme',.04)}}

    def test_prep_and_structure(self):
        table=d.Routes(self.records(),d.POOL)
        row=dict(rows=9000,nnz=220000,longest=8000,excess128=40500,pair_match=0,narrow_share=0)
        self.assertEqual(table.entry(row,16,1),'tile')
        self.assertEqual(table.entry(row,16,None),'tile')
        self.assertEqual(table.entry(row,16,32),'balance')
        other=dict(row,longest=90,excess128=0)
        self.assertEqual(table.entry(other,16,32),'tile')
        self.assertEqual(table.entry(row,16,32,'width_v4'),table.entry(other,16,1,'width_v4'))
        self.assertEqual(table.entry(row,16,32,'budget_v4'),table.entry(other,16,32,'budget_v4'))
        self.assertEqual(table.entry(row,8,1),'tile')
        with self.assertRaises(ValueError):
            table.entry(row,16,0)
        with self.assertRaises(ValueError):
            d.calibration(p.THIRD,('test',))
        with patch.object(d,'native',side_effect=AssertionError('small input scanned')):
            table.select(datasets.grid(7),16,32)

    def test_calibration_kinds_and_reconstruction(self):
        kinds=set()
        table=d.Routes(self.records(),d.POOL)
        for phase,names,_ in p.design(False)[:3]:
            seen=[]
            for name,A in p.inputs(phase,False):
                row=dict(rows=A.shape[0],nnz=A.nnz,**analyze(A),**d.features(A))
                self.assertEqual(row['kind4'],d.kind_of(row))
                self.assertEqual(row['excess128'],np.maximum(0,np.diff(A.indptr)-128).sum())
                kinds.add(row['kind4'])
                seen.append(name)
                for n in (1,8,16,32):
                    self.assertEqual(table.entry(row,16,n),table.select(A,16,n))
            self.assertEqual(set(seen),set(names))
        self.assertEqual(kinds,set(d.KINDS))
        self.assertEqual(len(p.TEST_NAMES),31)
        self.assertTrue(set(p.TEST_NAMES).isdisjoint(d.FAMILIES+d.EXTRA+d.FIT))
        self.assertEqual(len(p.FIXED),15)
        self.assertEqual(len(p.TEST),22)

    def test_unavailable_candidates(self):
        data=self.records()
        del data[16]['v'][1]['balance']
        table=d.Routes(data,d.POOL)
        self.assertNotIn('balance',table.accepted[16])
        self.assertNotIn('balance',table.plans[16,32,'mid'])
        with self.assertRaises(ValueError):
            d.Routes(data,('balance',))


class Pipeline(unittest.TestCase):
    def test_temporary_protocol(self):
        # Local schema fixture only. Discard all timing rows and forbid export.
        class Fixture:
            xp=np
            name='cuda'
            def metadata(self):
                return dict(device='UNIT-TEST-4060-FIXTURE',cusparse=1)
            def array(self,x):
                return np.asarray(x,dtype=np.float32,order='C')
            def host(self,x):
                return x
            def sync(self):
                pass
            def prepare(self,A,k,method):
                return lambda b:A@b
            def event_ms(self,fn,reps):
                fn()
                return 1.
        def tiny(phase,smoke):
            for i,(which,names,methods) in enumerate(p.design(True)):
                if which==phase:
                    for j,name in enumerate(names):
                        yield name,datasets.grid(4+4*i+j)
        def solve(smoke):
            for idx,name in enumerate(p.SYSTEMS[:2]):
                a=datasets.grid(6+idx)
                yield name,canonical(a+2*sparse.eye(a.shape[0])),'jacobi'
        with TemporaryDirectory() as tmp,patch.object(p,'inputs',tiny),patch.object(p,'systems',solve), \
                patch('builtins.print'):
            folder=Path(tmp)/'smoke'
            with self.assertRaises(ValueError):
                p.run(CPU(),folder,smoke=True)
            p.run(Fixture(),folder,smoke=True)
            info=validate(folder,smoke=True)
            self.assertEqual(info['counts']['test_timings'],3*2*3*len(p.TEST))
            self.assertEqual(info['counts']['solve_raw'],2*len(p.SOLVERS))
            self.assertEqual(info['skips'],0)
            self.assertIn('试跑',(folder/'summary.md').read_text())
            self.assertEqual(set(export_round4.FILES)-{x.name for x in folder.iterdir()},
                            {'projection_svd.csv','projection_guarded.csv','projection_hybrid.csv','provenance.json'})
            with self.assertRaises(ValueError):
                validate(folder)
            metadata=json.loads((folder/'routes.json').read_text())
            (folder/'routes.json').write_text(json.dumps(dict(metadata,v4=[])))
            with self.assertRaisesRegex(ValueError,'decisions'):
                validate(folder,smoke=True)
            (folder/'routes.json').write_text(json.dumps(metadata))
            rows=read(folder/'test_raw.csv')
            next(r for r in rows if r['method']=='adaptive_v4')['chosen']='bad'
            write_rows(folder/'test_raw.csv',rows)
            with self.assertRaisesRegex(ValueError,'frozen route'):
                validate(folder,smoke=True)


if __name__=='__main__':
    unittest.main()
