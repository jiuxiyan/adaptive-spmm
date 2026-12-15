"""Protocol unit tests plus a hardware-only graph capture check."""
import csv
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

import numpy as np

from spmm import resident
from spmm.datasets import grid


class Resident(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.rows = [
            dict(matrix='m', k=4, method=method, trial=t, device_ms=.25,
                 window_ms=1., rel=0., component=0., calls_per_graph=2, replays=2)
            for method in resident.METHODS for t in range(2)
        ]

    def audit(self, rows, skipped=()):
        with (self.path / 'resident.csv').open('w', newline='') as f:
            out = csv.DictWriter(f, fieldnames=resident.FIELDS)
            out.writeheader()
            out.writerows(rows)
        (self.path / 'resident_skipped.json').write_text(json.dumps(skipped))
        return resident.validate(self.path, ['m'], [4], smoke=True)

    def test_audit(self):
        self.assertEqual(self.audit(self.rows), dict(resident_timings=14, resident_skips=0))
        for key, value in (('component', 3.e-5), ('rel', 'nan'), ('device_ms', .1),
                           ('window_ms', 'inf'), ('trial', 1), ('replays', 99)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.audit([dict(self.rows[0], **{key: value})] + self.rows[1:])
        with self.assertRaises(ValueError):
            self.audit(self.rows[:-1])

    def test_skips(self):
        skips = [dict(matrix='m', k=4, method=m, reason='capture_failed')
                 for m in resident.METHODS]
        self.assertEqual(self.audit(self.rows[2:], skips[:1])['resident_skips'], 1)
        self.assertEqual(self.audit([], skips)['resident_timings'], 0)
        for bad in ([skips[0]]*2, skips[:2], [dict(skips[0], reason='wrong_result')]):
            with self.assertRaises(ValueError):
                self.audit(self.rows[2:], bad)

    def test_capture_cleanup(self):
        stream = Mock()
        op = Mock()
        self.assertIs(resident._capture(stream, op, 16), stream.end_capture.return_value)
        self.assertEqual(op.call_count, 16)
        stream.reset_mock()
        op.side_effect = RuntimeError('unsupported')
        with self.assertRaises(RuntimeError):
            resident._capture(stream, op, 4)
        stream.end_capture.assert_called_once_with()

    def test_capture_failure_is_explicit(self):
        a = grid(4)
        stream = Mock()
        stream.begin_capture.side_effect = RuntimeError('unsupported')
        gpu = SimpleNamespace(xp=SimpleNamespace(empty=np.empty, float32=np.float32,
                                                 cuda=Mock()), stream=stream,
                              array=np.asarray, host=np.asarray, sync=lambda: None)
        def bind(gpu, method, data, b, c):
            return lambda: np.copyto(c, a @ b)
        skipped = []
        with patch.object(resident, '_bind', bind), patch('builtins.print'):
            rows = list(resident._case(gpu, 'm', a, (), 4, resident.SMOKE,
                                       Mock(), skipped))
        self.assertEqual(self.audit(rows, skipped), dict(resident_timings=0, resident_skips=7))
        stream.end_capture.assert_not_called()

    def test_invalid_graph_fails_even_if_eager_calculation_works(self):
        # In-memory unit fixture only. A no-op replay following a valid eager
        # multiply must be rejected before a timing event is recorded.
        a = grid(4)
        gpu = SimpleNamespace(xp=np, stream=Mock(), array=np.asarray,
                              host=np.asarray, sync=lambda: None)
        def bind(gpu, method, data, b, c):
            return lambda: np.copyto(c, a @ b)
        with patch.object(resident, '_bind', bind), self.assertRaises(ArithmeticError):
            list(resident._case(gpu, 'm', a, (), 4, resident.SMOKE, None, []))

    @unittest.skipUnless(os.environ.get('SPMM_REQUIRE_CUDA') == '1'
                         or importlib.util.find_spec('cupy'), 'CUDA device required')
    def test_gpu_capture(self):
        import cupy as cp
        original = cp.cuda.get_current_stream().ptr
        resident.measure(self.path, [('m', grid(19))], (4, 64), smoke=True)
        self.assertEqual(cp.cuda.get_current_stream().ptr, original)
        result = resident.validate(self.path, ['m'], (4, 64), smoke=True)
        self.assertEqual(result['resident_timings'] // 2 + result['resident_skips'], 14)
        if result['resident_skips']:
            print('CUDA graph diagnostic skips', result, flush=True)


if __name__ == '__main__':
    unittest.main()
