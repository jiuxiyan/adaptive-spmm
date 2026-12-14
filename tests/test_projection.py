import unittest
import numpy as np
from scipy import sparse
from spmm.cpu_backend import CPU,canonical
from spmm.projection import projection_step,solve
from spmm.datasets import grid


class Formula312(unittest.TestCase):
    def setUp(self):
        self.cpu=CPU()
        self.A=grid(6)
        self.rng=np.random.default_rng(98)

    def test_direct_equivalence_and_orthogonality(self):
        # Nonzero X0, q independent of s, one or several RHS.
        a=self.A.astype('d')
        for q,s in [(1,1),(1,4),(7,3),(4,16)]:
            F=self.rng.normal(size=(36,s))
            X0=self.rng.normal(size=(36,s))
            V=self.rng.normal(size=(36,q)).astype('f')
            W=a@V
            R0=F-a@X0
            expected=X0+np.dot(V,np.linalg.solve(np.dot(W.T,W),np.dot(W.T,R0)))
            for met in ('adaptive','reg','split','bsr','sell','scipy','spmv'):
                x,r,rank,_=projection_step(self.A,F,X0,V,self.cpu,met)
                self.assertEqual(rank,q)
                np.testing.assert_allclose(x,expected,rtol=8e-6,atol=1e-6)
                np.testing.assert_allclose(r,F-a@x,rtol=4e-6,atol=4e-6)
                ortho=np.linalg.norm(np.dot(W.T,r))/(np.linalg.norm(W)*np.linalg.norm(R0))
                self.assertLess(ortho,3e-7)
                self.assertTrue(np.all(np.linalg.norm(r,axis=0)<=np.linalg.norm(R0,axis=0)+1e-9))

    def test_rank_deficient(self):
        v=self.rng.normal(size=(36,1))
        V=np.concatenate([v,v,0*v],axis=1)
        X0=np.zeros((36,3))
        F=self.rng.normal(size=X0.shape)
        x,r,rank,_=projection_step(self.A,F,X0,V,self.cpu)
        self.assertEqual(rank,1)
        self.assertTrue(np.all(np.isfinite(x)))
        self.assertLess(np.linalg.norm(r),np.linalg.norm(F))

    def test_solver_true_residual_and_stop(self):
        a=canonical(self.A+sparse.eye(36))
        b=a.astype('d')@self.rng.normal(size=(36,4))
        b[:,0]=0.
        x,r=solve(a,b,self.cpu,'reg')
        self.assertTrue(r['ok'])
        self.assertEqual(r['steps'],r['calls'])
        norms=np.linalg.norm(b,axis=0)
        errs=np.linalg.norm(b-a.astype('d')@x,axis=0)/np.where(norms>0,norms,1.)
        np.testing.assert_allclose(errs,r['residuals'],atol=1e-14)
        self.assertLessEqual(max(errs),1e-5)
        _,early=solve(a,b,self.cpu,'reg',maxiter=1)
        self.assertFalse(early['ok'])
        _,zero=solve(a,0*b,self.cpu,'reg')
        self.assertTrue(zero['ok'])
        self.assertEqual(zero['calls'],0)

    def test_singular_jacobi(self):
        a=canonical(sparse.csr_matrix([[0.,1.],[1.,1.]]))
        with self.assertRaises(ValueError):
            solve(a,np.ones((2,1)),self.cpu,'reg')


if __name__=='__main__':
    unittest.main()
