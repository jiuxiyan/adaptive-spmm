"""Round 4 reference equivalence, accounting and failure behavior on real CPU CSR."""
import json
from pathlib import Path
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from spmm import bounded, datasets, experiment
from spmm.cpu_backend import CPU, canonical
from spmm.stats import read
from verify import check_phase


class BoundedTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        rng = np.random.default_rng(720)
        self.a = canonical(sparse.random(99, 74, .15, random_state=rng))
        self.cpu = CPU()

    def run_phase(self, methods=('csr','scipy','adaptive'), widths=(1,4,31), backend=None):
        bounded.run(backend or self.cpu,self.folder,'test',2,widths,(1,3),False,
                    methods,[('small',self.a)],(1,1,2),('adaptive',),
                    extra_features=lambda a:dict(route_feature=a.shape[1]))
        check_phase(self.folder,'test')
        return read(self.folder/'test_raw.csv')

    def test_exact_dense_inputs_and_chunked_reference(self):
        # For each of the two X, force a short final column block. The
        # returned reference errors must agree with the original full checks.
        with patch.object(bounded,'_BLOCK',8*99*3):
            rows = self.run_phase(methods=('csr','scipy'))
        self.assertEqual(len(rows),2*2*2*3)
        self.assertEqual(read(self.folder/'test_matrices.csv')[0]['route_feature'],'74')
        for k in (1,4,31):
            gen=np.random.default_rng(42+k)
            x=[gen.standard_normal((74,k),dtype=np.float32) for _ in range(2)]
            for method in ('csr','scipy'):
                plan=self.cpu.prepare(self.a,k,method)
                f64=self.a.astype('d')
                expected=np.max([experiment.check(plan(b), f64@b, abs(f64)@abs(b)) for b in x], axis=0)
                for row in rows:
                    if int(row['k'])==k and row['method']==method:
                        np.testing.assert_allclose([float(row[t]) for t in ('rel','component')],
                                                   expected,rtol=1.e-12,atol=1.e-15)

    def test_global_frobenius_and_nonfinite(self):
        a = sparse.eye(7,format='csr')
        x = np.ones((7,5),dtype=np.float32)
        y = x.copy()
        y[-1,-1]+=1.e-5
        with patch.object(bounded,'_BLOCK',1):
            result=bounded._check_group(self.cpu,a,abs(a),x,{'csr':y})['csr']
            np.testing.assert_allclose(result,experiment.check(y,a@x,abs(a)@abs(x)))
            y[-1,-1]=np.nan
            with self.assertRaises(ArithmeticError):
                bounded._check_group(self.cpu,a,abs(a),x,{'csr':y})
            y[-1,-1]=1.00005
            with self.assertRaises(ArithmeticError):
                bounded._check_group(self.cpu,a,abs(a),x,{'csr':y})

    def test_shared_fixed_results_and_interleaving(self):
        # An adaptive plan is required to identify an already-validated path.
        rows=self.run_phase(widths=(1,))
        self.assertEqual(len(rows),12)
        self.assertEqual({r['chosen'] for r in rows if r['method']=='adaptive'},{'scipy'})
        self.assertEqual(len({r['rel'] for r in rows if r['chosen']=='scipy'}),1)
        meta=json.loads((self.folder/'test_run.json').read_text())
        self.assertEqual(meta['order_seed'],127)
        with TemporaryDirectory() as d:
            experiment.run(self.cpu,d,'test',2,(1,),(1,3),False,methods=meta['methods'],
                           inputs=[('small',self.a)],event_protocol=(1,1,2))
            other=read(Path(d)/'test_raw.csv')
            fields='matrix k N method chosen trial'.split()
            self.assertEqual([[r[x] for x in fields] for r in rows],[[r[x] for x in fields] for r in other])

    def test_timing_oom_removes_all_affected_trials(self):
        old=bounded._timed
        count=[]
        def exhaust(*args):
            if args[3]=='csr':
                count.append(1)
                if len(count)==3:
                    raise MemoryError('test')
            return old(*args)
        with patch.object(bounded,'_timed',exhaust):
            rows=self.run_phase(('csr','scipy'),(4,16))
        self.assertEqual(len(rows),12)
        self.assertFalse([r for r in rows if r['method']=='csr' and r['k']=='4'])
        skipped=json.loads((self.folder/'test_skipped.json').read_text())
        self.assertEqual(skipped,[dict(matrix='small',k=4,method='csr',reason='allocation_failed_in_timing')])

    def test_all_skipped_tables_have_headers(self):
        with patch.object(bounded,'_upload',side_effect=MemoryError):
            rows=self.run_phase(('csr','scipy'),(4,))
        self.assertFalse(rows)
        self.assertEqual(len(json.loads((self.folder/'test_skipped.json').read_text())),2)
        for kind in ('raw','median','events'):
            self.assertIn('method',(self.folder/('test_'+kind+'.csv')).read_text())

    def test_numerical_and_program_errors_are_fatal(self):
        with patch.object(bounded,'_output',side_effect=RuntimeError('invalid launch')), \
                self.assertRaisesRegex(RuntimeError,'invalid launch'):
            self.run_phase(('csr',),(4,))
        with patch.object(bounded,'_output',return_value=np.zeros((99,4),dtype='f')), \
                self.assertRaises(ArithmeticError):
            self.run_phase(('csr',),(4,))

    def test_failing_selected_path_and_invalid_alias(self):
        old=bounded._output
        def fail_one(*args):
            if args[3]=='scipy':
                raise MemoryError('test fixture')
            return old(*args)
        with patch.object(bounded,'_output',fail_one):
            rows=self.run_phase(widths=(1,))
        self.assertEqual({r['method'] for r in rows},{'csr'})
        skips=json.loads((self.folder/'test_skipped.json').read_text())
        self.assertEqual({r['method'] for r in skips},{'scipy','adaptive'})
        with self.assertRaisesRegex(ValueError,'non-benchmarked path'):
            self.run_phase(('csr','adaptive'),(1,))

    @unittest.skipUnless(os.environ.get('SPMM_REQUIRE_CUDA')=='1', 'CUDA-only chunked transfer')
    def test_gpu_full_grid_and_events(self):
        from spmm.cuda_backend import CUDA
        gpu=CUDA()
        methods=('csr','csr4','tile','stripe','cusparse','width_only')
        with patch.object(bounded,'_UPLOAD',256), patch.object(bounded,'_BLOCK',8*99*3), \
                patch.object(bounded,'_OUTPUTS',4*99*64):
            bounded.run(gpu,self.folder,'test',2,(4,64),(1,3),False,methods,
                        [('small',self.a)],(1,1,2),('width_only',))
        check_phase(self.folder,'test')
        self.assertEqual(len(read(self.folder/'test_events.csv')),10)
        self.assertEqual(len(read(self.folder/'test_raw.csv')),48)
        self.assertEqual(json.loads((self.folder/'test_skipped.json').read_text()),[])

    def test_large_working_set(self):
        # More than one million rows at k=128 must split the FP64 reference.
        self.assertLess(bounded._columns(1088092,1088092,128),128)
        size=bounded.budget(1088092,1088092,3083796,128)
        self.assertLess(size['host_bytes'],2*1024**3)
        self.assertLess(size['gpu_bytes'],5*1024**3)


if __name__=='__main__':
    unittest.main()
