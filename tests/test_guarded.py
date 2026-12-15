"""Numerical guards for FP64 projected normal equations and SVD retry."""
import os
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest

import numpy as np
from scipy import sparse
from spmm.cpu_backend import CPU, canonical
from spmm.datasets import grid
from spmm.projection import _least_squares, projection_step, solve


class GuardedFit(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(40604)

    def test_transfer_sizes_and_fp64(self):
        for q,s in ((3,7),(8,2),(32,32)):
            w = self.rng.standard_normal((127, q), dtype='f')
            r = self.rng.standard_normal((127, s), dtype='f')
            r[:, 0] = 0.
            xp = SimpleNamespace(float64=np.float64, concatenate=np.concatenate,
                                 asnumpy=Mock(wraps=np.copy), asarray=Mock(wraps=np.asarray))
            stats = {'ls_fallbacks': 0}
            with patch('spmm.projection._product',lambda _, a,b:np.dot(a,b)):
                y,rank = _least_squares(xp,w,r,'guarded',stats)
            self.assertEqual((rank, stats['ls_fallbacks']), (q, 0))
            self.assertEqual(y.dtype, np.float64)
            for fn, shape in [(xp.asnumpy,(q,q+s)),(xp.asarray,(q,s))]:
                self.assertEqual(fn.call_count,1)
                self.assertEqual(fn.call_args.args[0].shape,shape)
                self.assertEqual(fn.call_args.args[0].dtype,np.float64)
            ref = np.linalg.lstsq(w.astype('d'),r.astype('d'),rcond=1e-7)[0]
            np.testing.assert_allclose(y,ref,atol=5e-14,rtol=2e-13)
            np.testing.assert_array_equal(y[:,0],0.)

    def test_guard_and_original_singular_cutoff(self):
        for n,ratio,rank,retries in [
                (64,0.,1,1),(64,.99e-7,1,1),(64,1.01e-7,2,1),
                (64,.009,2,1),(64,.02,2,0),(200000,.011,2,1)]:
            # The last case is sufficiently tall for the dot-product error
            # budget to reject a block that passes the condition-number test.
            w = np.zeros((n,2))
            w[0,0],w[1,1] = 1.,ratio
            r = self.rng.normal(size=(n,2))
            stats = {'ls_fallbacks':0}
            with patch.object(np.linalg,'lstsq',wraps=np.linalg.lstsq) as fit:
                y, actual = _least_squares(np,w,r,'guarded',stats)
            self.assertEqual((actual,stats['ls_fallbacks'],fit.call_count),(rank,retries,retries))
            if retries:
                self.assertIs(fit.call_args.args[0], w)
                self.assertEqual(fit.call_args.kwargs['rcond'],1.e-7)
            np.testing.assert_allclose(y,np.linalg.lstsq(w,r,rcond=1.e-7)[0],
                                       atol=3e-13,rtol=3e-13)

    def test_rank_defect_bad_condition_and_wide(self):
        v = self.rng.normal(size=(41,1))
        w = np.zeros((50,2))
        w[:2,:] = [[1.,1e6],[0.,1.]]
        for a in (w,np.hstack((v,v,0*v)),self.rng.normal(size=(4,7))):
            r = self.rng.normal(size=(len(a),3))
            stats = {'ls_fallbacks':0}
            y,rank = _least_squares(np,a,r,'guarded',stats)
            ref,_,actual,_ = np.linalg.lstsq(a,r,rcond=1e-7)
            self.assertEqual((rank,stats['ls_fallbacks']),(actual,1))
            np.testing.assert_allclose(y,ref,atol=5e-13,rtol=5e-13)

    def test_small_residual_rejects_single_bad_rhs(self):
        w = self.rng.normal(size=(64,4))
        r = self.rng.normal(size=(64,7))
        r[:,1] *= 1.e-7
        y = np.linalg.lstsq(w,r,rcond=1.e-7)[0]
        bad = y.copy()
        bad[0,1] += 5.e-16
        # This perturbation is tiny compared with the block norm but not
        # acceptable for the second right-hand side.
        for broken in (dict(return_value=bad),dict(return_value=y*np.nan),
                       dict(side_effect=np.linalg.LinAlgError('retry'))):
            stats = {'ls_fallbacks':0}
            with patch('spmm.projection.la.cho_solve',**broken):
                out,rank = _least_squares(np,w,r,'guarded',stats)
            self.assertEqual((rank,stats['ls_fallbacks']),(4,1))
            np.testing.assert_allclose(out,y,atol=1.e-16)

    def test_single_column_and_zero(self):
        w = self.rng.normal(size=(64,1))
        r = self.rng.normal(size=(64,4))
        with patch('spmm.projection.la.cho_factor') as fit:
            for a in (w,w*0):
                y,rank = _least_squares(np,a,r,'guarded')
                ref,_,actual,_ = np.linalg.lstsq(a,r,rcond=1.e-7)
                self.assertEqual(rank,actual)
                np.testing.assert_allclose(y,ref,atol=5e-14)
        fit.assert_not_called()

    def check_solver(self,backend):
        a = canonical(grid(16)+2*sparse.eye(256))
        f = a.astype('d')@self.rng.normal(size=(256,4))
        v = self.rng.normal(size=(256,7))
        x0 = self.rng.normal(size=f.shape)
        ref = projection_step(a,f,x0,v,backend,'csr',ls_mode='svd')
        got = projection_step(a,f,x0,v,backend,'csr',ls_mode='guarded')
        self.assertEqual(got[2:],ref[2:])
        for u,w in zip(got[:2],ref[:2]):
            np.testing.assert_allclose(u,w,rtol=5e-12,atol=5e-12)
        x,run = solve(a,f,backend,'csr',ls_mode='guarded',profile_ls=True)
        self.assertTrue(run['ok'])
        self.assertEqual(run['steps'],run['calls'])
        self.assertEqual(run['ls_fallbacks'],0)
        self.assertGreater(run['ls_ms'],0.)
        check = np.linalg.norm(f-a.astype('d')@x,axis=0)/np.linalg.norm(f,axis=0)
        np.testing.assert_allclose(check,run['residuals'],atol=1e-14)
        self.assertLessEqual(check.max(),1e-5)
        deficient = np.column_stack((f[:,0],f[:,0],0*f[:,0]))
        _,run = solve(canonical(sparse.eye(256)),deficient,backend,'csr',ls_mode='guarded')
        self.assertEqual((run['steps'],run['rank_last'],run['ls_fallbacks']),(1,1,1))

    def test_cpu(self):
        self.check_solver(CPU())

    @unittest.skipUnless(os.environ.get('SPMM_REQUIRE_CUDA')=='1','CUDA device required')
    def test_cuda(self):
        from spmm.cuda_backend import CUDA
        self.check_solver(CUDA())


if __name__=='__main__':
    unittest.main()
