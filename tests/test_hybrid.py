"""CPU numerical and transfer-shape checks, plus a real CUDA validation."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy import sparse

from spmm.cpu_backend import CPU, canonical
from spmm.datasets import grid
from spmm.projection import _least_squares, projection_step, solve


class HybridLeastSquares(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(40603)

    def test_small_problem_transfers_and_rank(self):
        # NumPy stand-in tests the data crossing the backend boundary.
        # Only the conditional CUDA test below actually uses the GPU.
        for q, s in ((3, 8), (7, 2), (32, 32)):
            with self.subTest(q=q, rhs=s):
                w = self.rng.normal(size=(97, q))
                r = self.rng.normal(size=(97, s))
                xp = SimpleNamespace(linalg=np.linalg, concatenate=np.concatenate,
                                     asnumpy=Mock(wraps=np.copy), asarray=Mock(wraps=np.asarray))
                ref = np.linalg.lstsq(w, r, rcond=1e-7)[0]
                # Keep the host mock on _product's NumPy dot implementation.
                with patch('spmm.projection._product', lambda _, a, b: np.dot(a, b)), \
                        patch.object(np.linalg, 'lstsq', wraps=np.linalg.lstsq) as fit:
                    y, rank = _least_squares(xp, w, r, 'hybrid')
                self.assertEqual(rank, q)
                self.assertEqual(fit.call_count, 1)
                self.assertEqual(fit.call_args.args[0].shape, (q, q))
                self.assertEqual(fit.call_args.args[1].shape, (q, s))
                self.assertEqual(fit.call_args.kwargs['rcond'], 1e-7)
                for fn, shape in ((xp.asnumpy, (q, q+s)), (xp.asarray, (q, s))):
                    self.assertEqual(fn.call_count, 1)
                    self.assertEqual(fn.call_args.args[0].shape, shape)
                    self.assertEqual(fn.call_args.args[0].dtype, np.float64)
                np.testing.assert_allclose(y, ref, atol=2e-13, rtol=2e-13)

    def test_single_direction_and_zero(self):
        r = self.rng.normal(size=(50, 3))
        w = self.rng.normal(size=(50, 1))
        ref = np.linalg.lstsq(w, r, rcond=1e-7)[0]
        with patch.object(np.linalg, 'qr') as qr, patch.object(np.linalg, 'lstsq') as fit:
            y, rank = _least_squares(np, w, r, 'hybrid')
            self.assertEqual(rank, 1)
            np.testing.assert_allclose(y, ref, atol=5e-15)
            z, rank = _least_squares(np, w * 0, r, 'hybrid')
            self.assertEqual(rank, 0)
            np.testing.assert_array_equal(z, np.zeros_like(y))
            qr.assert_not_called()
            fit.assert_not_called()

    def test_minimum_norm_and_guard_band(self):
        # Equal triangular diagonals can hide an almost singular operator.
        triangular = np.zeros((100, 2))
        triangular[:2] = [[1., 1e6], [0., 1.]]
        v = self.rng.normal(size=(100, 1))
        cases = [(triangular, 1, 1), (np.hstack((v, v, 0*v)), 1, 1),
                 (self.rng.normal(size=(5, 9)), 5, 1)]
        for scale, rank, retry in ((.9e-7, 1, 1), (1.0000001e-7, 2, 1), (2e-7, 2, 0)):
            w = np.zeros((100, 2))
            w[0, 0], w[1, 1] = 1., scale
            cases.append((w, rank, retry))
        for w, expected_rank, retry in cases:
            with self.subTest(shape=w.shape, rank=expected_rank, retry=retry):
                r = self.rng.normal(size=(len(w), 3))
                stats = {'ls_fallbacks': 0}
                y, rank = _least_squares(np, w, r, 'hybrid', stats)
                ref = np.linalg.lstsq(w, r, rcond=1e-7)[0]
                self.assertEqual((rank, stats['ls_fallbacks']), (expected_rank, retry))
                np.testing.assert_allclose(y, ref, atol=1e-12, rtol=1e-12)

    def test_failed_host_solve_retries_original_problem(self):
        w, r = self.rng.normal(size=(40, 3)), self.rng.normal(size=(40, 5))
        ref = np.linalg.lstsq(w, r, rcond=1e-7)
        for bad in (np.linalg.LinAlgError('did not converge'),
                    (np.full((3, 5), np.nan), [], 3, np.ones(3))):
            stats = {'ls_fallbacks': 0}
            with patch.object(np.linalg, 'lstsq', side_effect=[bad, ref]) as fit:
                y, rank = _least_squares(np, w, r, 'hybrid', stats)
            self.assertEqual((rank, stats['ls_fallbacks']), (3, 1))
            self.assertIs(fit.call_args.args[0], w)
            self.assertIs(fit.call_args.args[1], r)
            np.testing.assert_array_equal(y, ref[0])

    def check_backend(self, backend):
        a = canonical(grid(16) + 2*sparse.eye(256))
        f = a.astype('d') @ self.rng.normal(size=(256, 4))
        x0 = self.rng.normal(size=f.shape)
        v = self.rng.normal(size=(256, 7))
        ref = projection_step(a, f, x0, v, backend, 'csr', ls_mode='svd')
        got = projection_step(a, f, x0, v, backend, 'csr', ls_mode='hybrid')
        self.assertEqual(got[2:], ref[2:])
        np.testing.assert_allclose(got[0], ref[0], atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(got[1], ref[1], atol=1e-11, rtol=1e-11)
        x, info = solve(a, f, backend, 'csr', ls_mode='hybrid', profile_ls=True)
        self.assertEqual((info['ls_mode'], info['ok'], info['ls_fallbacks']), ('hybrid', True, 0))
        self.assertEqual(info['calls'], info['steps'])
        self.assertGreater(info['ls_ms'], 0.)
        self.assertLessEqual(sum(info[k] for k in ('ls_ms', 'av_ms', 'prepare_ms', 'verify_ms')),
                             info['total_ms'])
        err = np.linalg.norm(f - a.astype('d') @ x, axis=0) / np.linalg.norm(f, axis=0)
        np.testing.assert_allclose(err, info['residuals'], atol=1e-14)
        self.assertLessEqual(max(err), 1e-5)

    def test_cpu_projection_and_iterations(self):
        self.check_backend(CPU())

    @unittest.skipUnless(os.environ.get('SPMM_REQUIRE_CUDA') == '1',
                         'set SPMM_REQUIRE_CUDA=1 for GPU validation')
    def test_cuda_projection_and_iterations(self):
        from spmm.cuda_backend import CUDA
        self.check_backend(CUDA())


if __name__ == '__main__':
    unittest.main()
