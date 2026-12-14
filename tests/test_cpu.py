import unittest
from pathlib import Path
import tempfile
import numpy as np
from scipy import sparse
from spmm.cpu_backend import CPU,canonical,analyze
from spmm.policy import Operator,prepare,load_profile
from spmm.experiment import check
from spmm.datasets import calibration


class Host(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib=CPU()

    def test_native_and_reference(self):
        rng=np.random.default_rng(46)
        for m,n in [(1,2),(7,11),(37,5),(33,1030)]:
            X=rng.standard_normal((m,n),dtype=np.float32)
            X[X<.33]=0
            X[0]=0
            if n>500:
                X[1]=1
            A=canonical(sparse.csr_matrix(X))
            for k in [1,2,3,4,8,13,16,24,32,64,128]:
                B=rng.standard_normal((n,k),dtype=np.float32)
                for method in self.lib.methods:
                    with self.subTest(m=m,n=n,k=k,method=method):
                        fn=self.lib.prepare(A,k,method)
                        Y=fn(B)
                        Y2=fn(-B)
                        ref=np.einsum('ij,jk->ik',X.astype('d'),B)
                        scale=np.einsum('ij,jk->ik',abs(X.astype('d')),abs(B))
                        check(Y,ref,scale)
                        np.testing.assert_allclose(Y2,-Y,rtol=2e-5,atol=5e-6)
                        self.assertEqual(Y.dtype,np.float32)

    def test_canonical_features(self):
        raw=sparse.csr_matrix(([1.,3.,-1.,2.],[2,0,2,3],[0,3,3,4]),shape=(3,4))
        A=canonical(raw)
        self.assertEqual(A.nnz,2)
        self.assertEqual(analyze(A)['density4'],2/16)
        self.assertEqual(analyze(A)['empty'],1/3)
        self.assertEqual(analyze(A)['sell_ratio'],16)
        with self.assertRaises(ValueError):
            canonical(sparse.csr_matrix([[np.nan]]))
        with self.assertRaises(TypeError):
            canonical(sparse.csr_matrix([[1+2j]]))

    def test_cache_and_invalidations(self):
        A=canonical(sparse.eye(7,format='csr'))
        X=np.ones((7,4),'f')
        for method in ('reg','sell','split','bsr','adaptive'):
            op=Operator(self.lib,A,method)
            plan=op.plan(4)
            np.testing.assert_allclose(op(X),X)
            self.assertIs(op.plan(4),plan)
            np.testing.assert_allclose(op(X[:,:1]),X[:,:1])
            op.update_values(2*A.data)
            self.assertIsNot(op.plan(4),plan)
            np.testing.assert_allclose(op(X),2*X)
            op.replace(3*A)
            np.testing.assert_allclose(op(X),3*X)
            with self.assertRaises(ValueError):
                op(np.zeros((5,4)))
            with self.assertRaises(ValueError):
                op.update_values([1,2])

    def test_cost_and_reuse(self):
        from spmm.policy import choose
        lib=CPU()
        A=dict(calibration())['cal_clumps']
        lib.cal_widths=[16]
        lib.cal_sizes={'cal_clumps':A.nnz}
        lib.profile={('cal_clumps',16):{'bsr':(1,.1),'reg':(0,.2)}}
        self.assertEqual(choose(lib,A,16,1),'reg')
        self.assertEqual(choose(lib,A,16,6),'reg')
        self.assertEqual(choose(lib,A,16,32),'bsr')
        self.assertEqual(choose(lib,A,16,1,'no_cost'),'bsr')
        self.assertEqual(choose(lib,A,16,None),'reg')
        with self.assertRaises(ValueError):
            choose(lib,A,16,0)

if __name__=='__main__':
    unittest.main()
