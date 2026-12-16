"""Pilot contract checks use only in-memory test fixtures and temporary folders."""
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from scripts import round5_pilot as p


def fixture():
    # Unitless values for testing arithmetic, never written as measurement files.
    rows = []
    events = []
    for matrix, k, m in product(p.NAMES, p.WIDTHS, p.METHODS):
        base = dict(matrix=matrix, k=k, method=m)
        events.append(dict(**base, windows_ms='[2, 1, 3]', device_ms=2))
        for n, trial in product(p.COUNTS, range(p.ROUNDS)):
            prep = (1 + trial) * (2 if m == 'packed_csr4' else 1)
            rows.append(dict(**base, N=n, trial=trial, chosen=m, prepare_ms=prep,
                             call_ms=1, total_ms=prep+n, rel=0, component=0))
    return rows, events


class TestRound5Pilot(unittest.TestCase):
    def test_grid_and_ratio_direction(self):
        rows, events = fixture()
        self.assertEqual((len(rows), len(events)), (504, 84))
        table = p.check_grid(rows, events)
        self.assertEqual(len(table), 24)
        for r in table:
            self.assertEqual(r['packed_over_direct_prepare'], 2)
            self.assertEqual(r['packed_over_direct_call'], 1)
            self.assertAlmostEqual(r['packed_over_direct_total'], (4+r['N'])/(2+r['N']))

    def test_incomplete_or_repeated_observation(self):
        rows, events = fixture()
        for sample, windows in [(rows[:-1], events), (rows+[rows[0]], events),
                                (rows, events[:-1]), (rows, events+[events[0]])]:
            with self.assertRaises(ValueError):
                p.check_grid(sample, windows)

    def test_bad_numerics_path_and_timing(self):
        rows, events = fixture()
        for change in [dict(rel=2.01e-5), dict(component='nan'), dict(chosen='tile'),
                       dict(total_ms=0.2), dict(call_ms='inf'), dict(trial=4)]:
            with self.assertRaises(ValueError):
                p.check_grid([{**rows[0], **change}]+rows[1:], events)
        for change in [dict(device_ms=3), dict(windows_ms='[1, 2]'),
                       dict(windows_ms='[0, 2, 3]')]:
            with self.assertRaises(ValueError):
                p.check_grid(rows, [{**events[0], **change}]+events[1:])

    def test_wrong_input_digest(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out/'pilot_skipped.json').write_text('[]')
            p.write_rows(out/'pilot_matrices.csv',
                         [dict(matrix=m, sha256='0'*64) for m in p.NAMES])
            with self.assertRaisesRegex(ValueError, 'inventory'):
                p.audit(out)

    def test_no_success_if_wrong_device_or_skipped(self):
        gpu = Mock(name='device')
        gpu.name = 'cuda'
        with patch.object(p, 'calibration') as calibration, \
                patch('spmm.cuda_backend.CUDA', return_value=gpu), \
                patch.object(p, 'revision', return_value={'dirty': False}), \
                patch.object(p.bounded, 'run') as measure, TemporaryDirectory() as tmp:
            out = Path(tmp)
            gpu.metadata.return_value = {'device': 'NVIDIA GeForce RTX 4060 Ti'}
            with self.assertRaises(RuntimeError):
                p.run(out)
            measure.assert_not_called()
            self.assertEqual(json.loads((out/'status.json').read_text())['status'], 'incomplete')
            gpu.metadata.return_value = {'device': 'NVIDIA GeForce RTX 4060 Laptop GPU'}
            (out/'pilot_skipped.json').write_text('[{"reason":"test_skip"}]')
            with self.assertRaisesRegex(ValueError, 'skips'):
                p.run(out)
            calibration.assert_called_once_with(names=p.NAMES)
            measure.assert_called_once_with(gpu, out, 'pilot', 3, (16, 64, 128), (1, 32),
                                            False, p.METHODS, calibration.return_value,
                                            (8, 3, 16), adaptive=())
            state = json.loads((out/'status.json').read_text())
            self.assertTrue(state['pilot_only'])
            self.assertEqual(state['status'], 'incomplete')
            self.assertFalse((out/'summary.md').exists())
