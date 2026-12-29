"""Solver design, single host return, R7 beta=1 update and paired reporting."""
import os
import unittest
from unittest.mock import patch, Mock
from types import SimpleNamespace

import numpy as np
from scipy import sparse
from spmm import projection as proj, round7_solver as d
from spmm.cpu_backend import CPU, canonical
from spmm.datasets import grid


class Contract(unittest.TestCase):
    def test_manifest(self):
        info = d.plan()
        self.assertEqual(info['counts'], dict(formal=3456, diagnostic=1152, ablation=864))
        self.assertEqual(info['primary_cells'], 24)
        self.assertEqual(len(info['systems']), 8)
        rows = list(d.trials(d.NEW[0], 4, 'formal'))
        self.assertEqual(len(set(rows)), 108)
        self.assertEqual(rows, list(d.trials(d.NEW[0], 4, 'formal')))
        for n, expected in [(100, 'host'), (196608, 'device')]:
            cfg = d.options('optimized', n, 'jacobi', 'formal')
            self.assertEqual(cfg['residual'], expected)
            self.assertFalse(cfg['profile_ls'])
        self.assertTrue(d.options('host', 15000, 'ilu', 'diagnostic')['profile_parts'])
        with self.assertRaises(ValueError):
            d.options('device_only', 1, 'jacobi', 'formal')

    def test_shift_preserves_input_and_empty_rows(self):
        raw = canonical(sparse.csr_matrix([[1, 0, 0], [0, 0, 0], [1, 1, 0]]))
        result = d.shifted(raw)
        self.assertEqual(raw.nnz, 3)
        np.testing.assert_array_equal(result.toarray(), [[1, 0, 0], [0, 1, 0], [-.25, -.25, 1]])
        self.assertEqual(result.dtype, np.float32)

    def test_audit(self):
        left, right = ('cusparse', 'host'), ('adaptive_v7', 'optimized')
        case = d.NEW[0]
        rows = [dict(matrix=case, rhs=4, trial=t, backend=b, profile=p, stage='formal',
                     total_ms=2 if b == left[0] else 1, av_ms=.1, prepare_ms=.2,
                     status='ok', residuals=[1e-7]*4)
                for t, b, p in d.trials(case, 4, 'formal') if (b, p) in (left, right)]
        def check(records):
            return d.compare(records, left, right, systems=[case], rhs=[4])
        self.assertEqual(check(rows)['observed']['speedup'], 2.)
        self.assertFalse(check(rows[1:])['complete'])
        for status in ('oom', 'nonconverged', 'skipped'):
            self.assertIsNone(check([dict(rows[0], status=status)] + rows[1:])['observed'])
        for bad in (rows + rows[:1], rows[1:] + [dict(rows[0], residuals=[1.]*4)],
                    rows[1:] + [dict(rows[0], stage='diagnostic')],
                    rows[1:] + [dict(rows[0], total_ms=np.nan)]):
            with self.assertRaises(ValueError):
                check(bad)


class Solve(unittest.TestCase):
    def setUp(self):
        self.a = canonical(grid(8) + 2*sparse.eye(64))
        self.f = self.a.astype('d') @ np.random.default_rng(3).normal(size=(64, 4))

    def test_host_copy_count(self):
        # Simulate the GPU data movements, not the performance, using NumPy.
        xp = SimpleNamespace(**vars(np))
        xp.asnumpy = np.copy
        def add(_, g, u, y, alpha=1.):
            g += alpha * (u @ y)
        gpu = SimpleNamespace(xp=xp, sync=lambda: None, host=Mock(side_effect=np.copy),
                              array=lambda v: v.astype('f'))
        def prepare(_, a, *args):
            return 'csr', lambda v: a @ v
        with patch.object(proj, 'prepare', prepare), patch.object(proj, '_accumulate', add), \
             patch.object(proj, '_device_csr', lambda xp, a: a):
            host = None
            for mode, update in [('host', 'fused'), ('host', 'inplace'),
                                 ('device', 'fused'), ('device', 'inplace')]:
                gpu.host.reset_mock()
                x, r = proj.solve(self.a, self.f, gpu, residual=mode, update=update,
                                  reuse_gram=True, ls_mode='guarded', refresh=2, maxiter=5, report_copies=True)
                self.assertEqual(r['steps'], 5)
                # Host checks on steps 2,4,5 OR final device-only return.
                self.assertEqual(gpu.host.call_count, 3 if mode == 'host' else 1)
                self.assertEqual(r['solution_copies'], gpu.host.call_count)
                if host is None:
                    host = x
                np.testing.assert_allclose(x, host, atol=1e-12)
                true = np.linalg.norm(self.f-self.a.astype('d')@x, axis=0)/np.linalg.norm(self.f, axis=0)
                np.testing.assert_allclose(true, r['residuals'], atol=1e-14)
            gpu.host.reset_mock()
            with patch.object(xp, 'max', side_effect=[1., 1.e-5]):
                _, r = proj.solve(self.a, self.f, gpu, residual='device', ls_mode='guarded', maxiter=1)
                self.assertEqual(r['host_fallbacks'], 1)
                self.assertGreater(r['fallback_ms'], 0.)
                self.assertEqual(gpu.host.call_count, 1)

    def check_numerics(self, backend):
        for f in (self.f, np.tile(self.f[:, :1], (1, 4))):
            original = f.copy()
            ref, base = proj.solve(self.a, f, backend, 'csr', ls_mode='guarded')
            x, run = proj.solve(self.a, f, backend, 'csr', ls_mode='guarded', residual='device',
                                reuse_gram=True, update='inplace', refresh=12)
            np.testing.assert_array_equal(f, original)
            self.assertTrue(run['ok'])
            self.assertEqual(run['rank_min'], base['rank_min'])
            self.assertEqual(run['ls_fallbacks'], base['ls_fallbacks'])
            np.testing.assert_allclose(x, ref, atol=1e-6, rtol=1e-6)
            true = np.linalg.norm(f - self.a.astype('d') @ x, axis=0) / np.linalg.norm(f, axis=0)
            self.assertLessEqual(max(true), 1.e-5)
            np.testing.assert_allclose(true, run['residuals'], atol=1e-13)

    def test_cpu(self):
        self.check_numerics(CPU())

    @unittest.skipUnless(os.environ.get('SPMM_REQUIRE_CUDA') == '1', 'CUDA device required')
    def test_cuda(self):
        from spmm.cuda_backend import CUDA
        self.check_numerics(CUDA())

    def check_host_inplace(self, backend):
        """Host true residual with the in-place and fused updates (the R7
        profiles below DEVICE_ROWS): the refreshed residual is a host array
        and must be uploaded before it replaces R."""
        ref, base = proj.solve(self.a, self.f, backend, 'csr', ls_mode='guarded')
        for update in ('inplace', 'fused', 'separate'):
            x, run = proj.solve(self.a, self.f, backend, 'csr', ls_mode='guarded', residual='host',
                                update=update, refresh=2, report_copies=True)
            self.assertTrue(run['ok'])
            self.assertGreaterEqual(run['solution_copies'], 1)
            self.assertEqual(run['rank_min'], base['rank_min'])
            np.testing.assert_allclose(x, ref, atol=1e-6, rtol=1e-6)

    def test_cpu_host_inplace(self):
        self.check_host_inplace(CPU())

    @unittest.skipUnless(os.environ.get('SPMM_REQUIRE_CUDA') == '1', 'CUDA device required')
    def test_cuda_host_inplace(self):
        from spmm.cuda_backend import CUDA
        self.check_host_inplace(CUDA())
