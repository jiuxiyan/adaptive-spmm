import os
import unittest
from unittest.mock import patch
import numpy as np
from scipy import sparse
from spmm.cpu_backend import CPU,canonical
from spmm.projection import projection_step,solve,_least_squares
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


class ReducedLeastSquares(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(106)
        self.cpu = CPU()

    def test_qr_reduces_only_tall_basis(self):
        a = grid(6)
        for q, s in [(1, 1), (1, 7), (4, 4), (8, 16), (16, 3), (32, 32)]:
            with self.subTest(q=q, rhs=s):
                v = self.rng.normal(size=(36, q))
                x = self.rng.normal(size=(36, s))
                f = self.rng.normal(size=x.shape)
                ref = projection_step(a, f, x, v, self.cpu, 'csr', ls_mode='svd')
                with patch.object(np.linalg, 'lstsq', wraps=np.linalg.lstsq) as fit:
                    got = projection_step(a, f, x, v, self.cpu, 'csr', ls_mode='qr')
                self.assertEqual(got[2:], ref[2:])
                self.assertEqual(got[2], q)
                for i in (0, 1):
                    np.testing.assert_allclose(got[i], ref[i], atol=3e-12, rtol=3e-12)
                self.assertEqual(fit.call_count, int(q > 1))
                if q > 1:
                    self.assertEqual(fit.call_args.args[0].shape, (q, q))
                    self.assertEqual(fit.call_args.args[1].shape, (q, s))

    def test_cutoff_and_wide_minimum_norm(self):
        # Include values immediately on both sides of the relative 1e-7 cutoff.
        for ratio, rank, retries in [(0., 1, 1), (0.99e-7, 1, 1),
                                      (1.00000001e-7, 2, 1), (1.1e-7, 2, 0)]:
            w = np.zeros((37, 2))
            w[0, 0], w[1, 1] = 1., ratio
            r = self.rng.normal(size=(37, 3))
            stats = {'ls_fallbacks': 0}
            y, actual = _least_squares(np, w, r, 'qr', stats)
            ref, _, _, _ = np.linalg.lstsq(w, r, rcond=1e-7)
            self.assertEqual((actual, stats['ls_fallbacks']), (rank, retries))
            np.testing.assert_allclose(y, ref, atol=1e-13, rtol=1e-13)
        w = self.rng.normal(size=(4, 7))
        r = self.rng.normal(size=(4, 3))
        y, rank = _least_squares(np, w, r, 'qr')
        self.assertEqual(rank, 4)
        np.testing.assert_allclose(y, np.linalg.pinv(w, rcond=1e-7) @ r, atol=1e-13)

    def test_zero_direction_and_duplicate_columns(self):
        a = canonical(sparse.eye(36))
        f = self.rng.normal(size=(36, 1))
        x = np.zeros_like(f)
        for q in (1, 3):
            z, r, rank, _ = projection_step(a, f, x, np.zeros((36, q)),
                                            self.cpu, 'csr', ls_mode='qr')
            self.assertEqual(rank, 0)
            np.testing.assert_array_equal(z, x)
            np.testing.assert_array_equal(r, f)
        f = np.column_stack([f, f, 0*f])
        z, info = solve(a, f, self.cpu, 'csr', ls_mode='qr')
        self.assertTrue(info['ok'])
        self.assertEqual(info['ls_fallbacks'], 1)
        self.assertEqual(info['rank_last'], 1)
        np.testing.assert_allclose(z, f, atol=2e-7)
        _, info = solve(a, 0*f, self.cpu, 'csr', ls_mode='qr', profile_ls=True)
        self.assertEqual((info['calls'], info['ls_ms'], info['ls_fallbacks']), (0, 0., 0))

    def test_qr_failure_retries_full_svd(self):
        w = self.rng.normal(size=(15, 3))
        r = self.rng.normal(size=(15, 2))
        y, rank = _least_squares(np, w, r, 'svd')
        with patch.object(np.linalg, 'qr', side_effect=np.linalg.LinAlgError('QR failed')):
            stats = {'ls_fallbacks': 0}
            x, got = _least_squares(np, w, r, 'qr', stats)
        self.assertEqual((got, stats['ls_fallbacks']), (rank, 1))
        np.testing.assert_allclose(x, y, atol=1e-14)

    def check_iterations(self, backend, methods):
        a = canonical(grid(16) + 2*sparse.eye(256))
        for s in (1, 4, 16, 32):
            star = self.rng.normal(size=(256, s))
            f = a.astype('d') @ star
            for method in methods:
                with self.subTest(rhs=s, method=method):
                    x, svd = solve(a, f, backend, method, ls_mode='svd')
                    y, qr = solve(a, f, backend, method, ls_mode='qr', profile_ls=True)
                    self.assertEqual(qr['ls_mode'], 'qr')
                    self.assertNotIn('ls_ms', svd)
                    self.assertGreater(qr['ls_ms'], 0.)
                    self.assertLessEqual(qr['ls_ms']+qr['av_ms'], qr['total_ms'])
                    self.assertTrue(svd['ok'] and qr['ok'])
                    self.assertEqual(qr['steps'], svd['steps'])
                    self.assertEqual(qr['rank_min'], svd['rank_min'])
                    self.assertLessEqual(qr['residual'], 1e-5)
                    np.testing.assert_allclose(y, x, rtol=2e-5, atol=1e-6)
                    np.testing.assert_allclose(y, star, rtol=2e-4, atol=2e-4)

    def test_tall_block_losing_rank_during_iteration(self):
        # In this small system a wide residual block can lose independent
        # directions. FP32 rounding alters the path, so audit each final
        # residual directly and check solution agreement in relative norm.
        a = canonical(grid(8) + 2*sparse.eye(64))
        f = a.astype('d') @ self.rng.normal(size=(64, 32))
        x, svd = solve(a, f, self.cpu, 'csr', ls_mode='svd')
        y, qr = solve(a, f, self.cpu, 'csr', ls_mode='qr')
        for solution, info in ((x, svd), (y, qr)):
            err = np.linalg.norm(f-a.astype('d')@solution, axis=0)/np.linalg.norm(f, axis=0)
            self.assertTrue(info['ok'])
            self.assertLessEqual(max(err), 1e-5)
        self.assertLess(np.linalg.norm(x-y)/np.linalg.norm(x), 1e-5)

    def test_svd_and_qr(self):
        self.check_iterations(self.cpu, ('csr', 'scipy'))

    @unittest.skipUnless(os.environ.get('SPMM_REQUIRE_CUDA') == '1',
                         'set SPMM_REQUIRE_CUDA=1 for GPU validation')
    def test_svd_and_qr_on_gpu(self):
        from spmm.cuda_backend import CUDA
        self.check_iterations(CUDA(), ('csr', 'cusparse'))

    def test_default_schema_and_diagnostics(self):
        a = canonical(sparse.eye(11))
        f = self.rng.normal(size=(11, 2))
        with patch.object(self.cpu, 'sync', wraps=self.cpu.sync) as sync:
            _, legacy = solve(a, f, self.cpu, 'csr')
            original = sync.call_count
            sync.reset_mock()
            _, current = solve(a, f, self.cpu, 'csr', ls_mode='qr')
            self.assertEqual(sync.call_count, original)
            sync.reset_mock()
            _, profiled = solve(a, f, self.cpu, 'csr', ls_mode='qr', profile_ls=True)
            self.assertEqual(sync.call_count, original+2*profiled['calls'])
        self.assertEqual(set(current)-set(legacy), {'ls_mode', 'ls_fallbacks', 'rank_last'})
        self.assertEqual(set(profiled)-set(current), {'ls_ms'})
        self.assertEqual(current['ls_fallbacks'], 0)
        with self.assertRaisesRegex(ValueError, 'ls_mode'):
            solve(a, 0*f, self.cpu, 'csr', ls_mode='unknown')


if __name__=='__main__':
    unittest.main()
